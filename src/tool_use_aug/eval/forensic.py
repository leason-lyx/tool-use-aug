"""Compare saved BFCL multi-turn runs and optional Single-Turn and Memory scores."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any, Protocol

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.eval.check_results import describe_inference_error, load_jsonl

LOGGER = logging.getLogger(__name__)
DEFAULT_TOKENIZER = PROJECT_ROOT / "model_checkpoints/Qwen3-1.7B"
REPEAT_THRESHOLD = 5
COMPLETION_CAP = 4096
PERCENTILES = (50, 90, 95)
CATEGORY_LABELS = {
    "multi_turn_base": "Base",
    "multi_turn_miss_func": "Miss Func",
    "multi_turn_miss_param": "Miss Param",
    "multi_turn_long_context": "Long Context",
}
MISS_FUNC = "multi_turn_miss_func"
FAILURE_LABELS = {
    "force_terminated": "Force terminated",
    "malformed_tool_call": "Malformed tool call",
    "context_exceeded": "Context exceeded",
    "state_mismatch": "State mismatch",
    "response_mismatch": "Response mismatch",
    "empty_required_turn": "Empty required turn",
    "other_failure": "Other failure",
}
SCORE_FAILURE_TYPES = {
    "force_terminated": "force_terminated",
    "instance_state_mismatch": "state_mismatch",
    "execution_response_mismatch": "response_mismatch",
    "empty_turn_model_response": "empty_required_turn",
}
EXCEPTION_TYPES = {"malformed_tool_call": "malformed_tool_call", "context_length_exceeded": "context_exceeded"}
RETENTION_METRICS = {
    "Non-live AST": ("Non-Live AST Acc", "data_non_live.csv", "AST Summary"),
    "Live AST": ("Live Acc", "data_live.csv", "AST Summary"),
    "Memory overall": ("Memory Acc", "data_agentic.csv", "Memory Summary"),
    "Memory KV": ("Memory KV", "data_agentic.csv", "Memory KV"),
    "Memory Vector": ("Memory Vector", "data_agentic.csv", "Memory Vector"),
    "Memory Recursive Summarization": (
        "Memory Recursive Summarization",
        "data_agentic.csv",
        "Memory Recursive Summarization",
    ),
}
MEMORY_METRICS = {
    "memory_kv": "Memory KV",
    "memory_vector": "Memory Vector",
    "memory_rec_sum": "Memory Recursive Summarization",
}
SCORE_NAME = re.compile(r"BFCL_v\d+_(.+)_score\.json")
JsonObject = dict[str, Any]


class ReasoningTokenizer(Protocol):
    """Local tokenizer interface used to reproduce BFCL reasoning token counts."""

    def encode(self, text: str, *, add_special_tokens: bool) -> Sequence[int]:
        """Encode text with explicit control over special tokens.

        Args:
            text: Recorded assistant reasoning.
            add_special_tokens: Whether to add model-specific header or end tokens.

        Returns:
            Token IDs.
        """
        ...


@dataclass(frozen=True)
class PairedOutcome:
    """Outcomes on a matched cohort.

    Attributes:
        total: Number of paired cases.
        baseline_passes: Cases passed by the baseline.
        passes: Cases passed by the compared run.
        pass_to_fail: Cases that passed only in the baseline.
        fail_to_pass: Cases that passed only in the compared run.
    """

    total: int
    baseline_passes: int
    passes: int
    pass_to_fail: int
    fail_to_pass: int

    @property
    def accuracy(self) -> Fraction:
        """Return the exact fraction of cases passed by the compared run."""
        return Fraction(self.passes, self.total)

    @property
    def both_pass(self) -> int:
        """Return the number of cases both runs passed."""
        return self.passes - self.fail_to_pass

    @property
    def both_fail(self) -> int:
        """Return the number of cases both runs failed."""
        return self.total - self.both_pass - self.pass_to_fail - self.fail_to_pass

    @property
    def mcnemar_p(self) -> float:
        """Return the two-sided exact p-value on discordant cases."""
        discordant = self.pass_to_fail + self.fail_to_pass
        tail = sum(comb(discordant, k) for k in range(min(self.pass_to_fail, self.fail_to_pass) + 1))
        return float(min(1, Fraction(2 * tail, 1 << discordant)))


@dataclass(frozen=True)
class ForensicComparison:
    """Computed evidence and paired outcomes for a set of named runs.

    Attributes:
        baseline: Label of the reference run.
        runs: Per-run trace, score, and retention evidence.
        paired: Outcomes by run label and category, with a pooled ``total`` entry.
        scenario_sign_flip: P-value and group count by run where scenario suffixes can be paired.
    """

    baseline: str
    runs: dict[str, RunMetrics]
    paired: dict[str, dict[str, PairedOutcome]]
    scenario_sign_flip: dict[str, tuple[float, int]]


@dataclass
class _Turn:
    tools: set[str]
    step_limit: bool


@dataclass
class ThinkingStats:
    """Trace observations used to summarize thinking and stopping.

    Attributes:
        reasoning_tokens: One token count per nonempty recorded reasoning step.
        steps_per_turn: Number of logged assistant steps per turn.
        repeat_turns: Turns with a decoded call batch repeated at least five times.
        cap_hits: Logged steps with exactly 4,096 output tokens.
        unclosed_think: Assistant outputs with an opening think tag and no closing tag.
    """

    reasoning_tokens: list[int] = field(default_factory=list)
    steps_per_turn: list[int] = field(default_factory=list)
    repeat_turns: int = 0
    cap_hits: int = 0
    unclosed_think: int = 0

    @property
    def logged_turns(self) -> int:
        """Return the number of recorded turns."""
        return len(self.steps_per_turn)

    @property
    def logged_steps(self) -> int:
        """Return the number of recorded steps."""
        return sum(self.steps_per_turn)

    @property
    def thinking_token_percentiles(self) -> tuple[int, ...]:
        """Return p50, p90 and p95 reasoning lengths, or an empty tuple."""
        return _percentiles(self.reasoning_tokens)

    @property
    def steps_per_turn_percentiles(self) -> tuple[int, ...]:
        """Return p50, p90 and p95 turn lengths, or an empty tuple."""
        return _percentiles(self.steps_per_turn)

    def _add(self, record: JsonObject, tokenizer: ReasoningTokenizer) -> list[_Turn]:
        turns: list[_Turn] = []
        for entry in record.get("inference_log") or []:
            if not isinstance(entry, dict) or "begin_of_turn_query" not in entry:
                continue
            steps = [events for key, events in entry.items() if key.startswith("step_") and key[5:].isdigit()]
            self.steps_per_turn.append(len(steps))
            batches: Counter[tuple[str, ...]] = Counter()
            step_limit = False
            for events in steps:
                for event in events:
                    if event["role"] == "assistant":
                        reasoning = str(event.get("reasoning_content") or "").strip("\n")
                        if reasoning.strip():
                            self.reasoning_tokens.append(len(tokenizer.encode(reasoning, add_special_tokens=False)))
                        content = str(event.get("content") or "")
                        self.unclosed_think += "<think>" in content and "</think>" not in content
                    elif event["role"] == "handler_log":
                        if decoded := event.get("model_response_decoded"):
                            batches[tuple(decoded)] += 1
                        step_limit |= "Model has been forced to quit after" in str(event.get("content", ""))
            self.repeat_turns += max(batches.values(), default=0) >= REPEAT_THRESHOLD
            turns.append(_Turn({call.partition("(")[0] for batch in batches for call in batch}, step_limit))
        if turns:
            self.cap_hits += sum(
                count == COMPLETION_CAP
                for counts in record.get("output_token_count") or []
                for count in (counts if isinstance(counts, list) else [counts])
            )
        return turns


@dataclass
class MissFuncFunnel:
    """Case counts by the stage reached in the Miss Func category.

    Attributes:
        inference_exception: Cases whose exception left their reveal stage unknown.
        stopped_before_reveal: Cases that hit the step limit before the first reveal.
        stopped_on_blocked_turn: Subset that stopped immediately before the reveal.
        reached_reveal: Cases with the reveal turn in their trace.
        called_revealed_tool: Cases with a decoded revealed tool call on the reveal turn.
        unobserved: Remaining cases without enough trace evidence to assign a stage.
        final_pass: Cases credited by the official score.
    """

    inference_exception: int = 0
    stopped_before_reveal: int = 0
    stopped_on_blocked_turn: int = 0
    reached_reveal: int = 0
    called_revealed_tool: int = 0
    unobserved: int = 0
    final_pass: int = 0

    def _add(self, turns: list[_Turn], reveal: int, tools: set[str], *, exception: bool) -> None:
        if len(turns) > reveal:
            self.reached_reveal += 1
            self.called_revealed_tool += bool(turns[reveal].tools & tools)
        elif any(turn.step_limit for turn in turns):
            self.stopped_before_reveal += 1
            self.stopped_on_blocked_turn += reveal > 0 and len(turns) == reveal and turns[-1].step_limit
        elif exception:
            self.inference_exception += 1
        else:
            self.unobserved += 1


@dataclass(frozen=True)
class ScoreCount:
    """Exact counts from a BFCL score header.

    Attributes:
        correct: Cases credited by the checker.
        total: Scored cases.
    """

    correct: int
    total: int

    def __add__(self, other: ScoreCount) -> ScoreCount:
        return ScoreCount(self.correct + other.correct, self.total + other.total)


@dataclass(frozen=True)
class RetentionSummary:
    """Optional Single-Turn and Memory results.

    Attributes:
        rates: Published percentages by metric.
        memory_counts: Available exact Memory counts by metric.
        single_turn: Pooled counts across available Single-Turn categories.
        live_irrelevance: Exact counts for Live Irrelevance when scored.
    """

    rates: dict[str, Decimal]
    memory_counts: dict[str, ScoreCount]
    single_turn: ScoreCount | None
    live_irrelevance: ScoreCount | None


@dataclass(frozen=True)
class RunMetrics:
    """Scored and logged evidence for one run.

    Attributes:
        passed: Passed IDs by category.
        case_ids: All scored result IDs by category.
        failures: One first-reported failure bucket per failed case.
        malformed_fields: Counts of missing fields in malformed calls.
        traces: Observations for thinking and stopping.
        miss_func: Reveal funnel when Miss Func was scored.
        retention: Single-Turn and Memory metrics when available.
    """

    passed: dict[str, set[str]]
    case_ids: dict[str, set[str]]
    failures: Counter[str]
    malformed_fields: Counter[str]
    traces: ThinkingStats
    miss_func: MissFuncFunnel | None
    retention: RetentionSummary | None

    @property
    def total_failed(self) -> int:
        """Return the total scored failures across categories."""
        return self.failures.total()


def _object(path: Path) -> JsonObject:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _run_config(run: Path) -> JsonObject:
    return _object(run / "config.resolved.json") or _object(run / "score/config.resolved.json")


def _score_model(run: Path, config: JsonObject) -> Path | None:
    folder = run / "score"
    if name := config.get("model", {}).get("bfcl_name"):
        return folder / name.replace("/", "_")
    candidates = sorted(path for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []
    if len(candidates) > 1:
        raise ValueError(f"{folder} has multiple model directories; set model.bfcl_name in config.resolved.json")
    return next(iter(candidates), None)


def _score_count(path: Path, header: JsonObject) -> ScoreCount:
    correct, total = header.get("correct_count"), header.get("total_count")
    if not isinstance(correct, int) or not isinstance(total, int) or not 0 <= correct <= total:
        raise ValueError(f"{path}: invalid BFCL score header")
    return ScoreCount(correct, total)


def _index_rows(path: Path) -> dict[str, JsonObject]:
    rows: dict[str, JsonObject] = {}
    for line, row in load_jsonl(path):
        case = row["id"]
        if case in rows:
            raise ValueError(f"{path}:{line}: duplicate case ID {case}")
        rows[case] = row
    return rows


def _category_score(path: Path) -> tuple[ScoreCount, dict[str, str]]:
    rows = load_jsonl(path)
    _, header = next(rows, (0, {}))
    counts = _score_count(path, header)
    failures: dict[str, str] = {}
    for line, row in rows:
        case = row["id"]
        if case in failures:
            raise ValueError(f"{path}:{line}: duplicate failed case ID {case}")
        error = row.get("error")
        failures[case] = row.get("error_type") or (error.get("error_type") if isinstance(error, dict) else None) or ""
    if counts.total - counts.correct != len(failures):
        raise ValueError(f"{path}: failed-case rows disagree with the score header")
    return counts, failures


def _miss_func_reveals(dataset: Path, filename: str) -> dict[str, tuple[int, set[str]]]:
    reveals = {}
    for case, row in _index_rows(dataset / filename).items():
        missed = row.get("missed_function") or {}
        if missed:
            first = min(missed, key=int)
            reveals[case] = (int(first), {tool["name"] if isinstance(tool, dict) else tool for tool in missed[first]})
    return reveals


def _dataset_directory(config: JsonObject, override: Path | None) -> Path:
    if override is not None:
        return override
    if directory := config.get("dataset", {}).get("directory"):
        return PROJECT_ROOT / directory
    from bfcl_eval.constants.eval_config import PROMPT_PATH

    return PROMPT_PATH


def _tally_failure(
    counts: Counter[str], missing: Counter[str], unknown: Counter[str], error_type: str, exception: JsonObject
) -> None:
    short_type = error_type.split(":")[-1]
    kind = SCORE_FAILURE_TYPES.get(short_type)
    if short_type == "inference_error":
        kind = EXCEPTION_TYPES.get(exception.get("kind", ""))
        if kind == "malformed_tool_call" and (missing_field := exception.get("missing_field")):
            missing[missing_field] += 1
    if kind is None:
        unknown[error_type or "unspecified"] += 1
        kind = "other_failure"
    counts[kind] += 1


def _csv_row(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) > 1:
        raise ValueError(f"{path}: expected one BFCL model row, got {len(rows)}")
    return rows[0] if rows else {}


def _retention(run: Path) -> RetentionSummary | None:
    score = run / "score"
    overall = _csv_row(score / "data_overall.csv")
    summaries = {filename: _csv_row(score / filename) for filename in {item[1] for item in RETENTION_METRICS.values()}}
    rates = {}
    for metric, (overall_column, filename, summary_column) in RETENTION_METRICS.items():
        value = summaries[filename].get(summary_column) or overall.get(overall_column, "")
        if value.endswith("%"):
            rates[metric] = Decimal(value.removesuffix("%"))

    model = _score_model(run, _run_config(run))
    single_turn: ScoreCount | None = None
    live_irrelevance = None
    memory: dict[str, ScoreCount] = {}
    if model is not None:
        for directory in ("live", "non_live", "agentic/memory"):
            for file in (model / directory).rglob("*_score.json"):
                if match := SCORE_NAME.fullmatch(file.name):
                    category = match[1]
                    _, header = next(load_jsonl(file), (0, {}))
                    count = _score_count(file, header)
                    if category in MEMORY_METRICS:
                        memory[MEMORY_METRICS[category]] = count
                    elif directory in ("live", "non_live"):
                        single_turn = count if single_turn is None else single_turn + count
                        if category == "live_irrelevance":
                            live_irrelevance = count

    # The overall CSV writes 0.00% even on runs with no Live AST categories.
    if (
        "AST Summary" not in summaries["data_live.csv"]
        and not any(
            overall.get(column, "").endswith("%")
            for column in ("Live Simple AST", "Live Multiple AST", "Live Parallel AST", "Live Parallel Multiple AST")
        )
        and rates.get("Live AST") == 0
    ):
        rates.pop("Live AST")
    if memory:
        memory["Memory overall"] = sum(memory.values(), ScoreCount(0, 0))
    return RetentionSummary(rates, memory, single_turn, live_irrelevance) if rates else None


def _load_run(run: Path, tokenizer: ReasoningTokenizer, dataset_dir: Path | None, retention_run: Path) -> RunMetrics:
    config = _run_config(run)
    model = _score_model(run, config)
    score_files = sorted((model / "multi_turn").glob("*_score.json")) if model is not None else []
    if not score_files or model is None:
        raise ValueError(f"{run}: no BFCL Multi-Turn score files found")
    manifest = _object(run / "test_case_ids_to_generate.json")
    errors = {
        (row["category"], row["id"]): row
        for row in _object(run / "score/inference_errors.json").get("cases", [])
        if row.get("scored", True)
    }

    passed: dict[str, set[str]] = {}
    case_ids: dict[str, set[str]] = {}
    failures: Counter[str] = Counter()
    malformed_fields: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    traces = ThinkingStats()
    funnel = None
    for path in score_files:
        match = SCORE_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path}: invalid BFCL score filename")
        category = match[1]
        totals, failed = _category_score(path)
        result = run / "result" / model.name / "multi_turn" / path.name.replace("_score.json", "_result.json")
        seen: set[str] = set()
        if category == MISS_FUNC:
            dataset = _dataset_directory(config, dataset_dir)
            reveals = _miss_func_reveals(dataset, path.name.replace("_score.json", ".json"))
            funnel = MissFuncFunnel(final_pass=totals.correct)
        for line, record in load_jsonl(result):
            case = record["id"]
            if case in seen:
                raise ValueError(f"{result}:{line}: duplicate case ID {case}")
            seen.add(case)
            exception = errors.get((category, case))
            if exception is None and "traceback" in record:
                exception = describe_inference_error(record, category, result, line, scored=True)
            if case in failed:
                _tally_failure(failures, malformed_fields, unknown, failed[case], exception or {})
            turns = traces._add(record, tokenizer)
            if category == MISS_FUNC and funnel is not None:
                if case not in reveals:
                    raise ValueError(f"{dataset}: missing Miss Func reveal metadata for {case}")
                reveal, tools = reveals[case]
                funnel._add(turns, reveal, tools, exception=exception is not None)
        if len(seen) != totals.total or not failed.keys() <= seen:
            raise ValueError(f"{result}: case IDs do not reconcile with {path}")
        if category in manifest and Counter(manifest[category]) != Counter(seen):
            raise ValueError(f"{result}: case IDs differ from the saved manifest")
        case_ids[category] = seen
        passed[category] = seen - failed.keys()
    if unknown:
        LOGGER.warning("%s has other scored failure types %s", run, dict(unknown))
    if funnel and funnel.unobserved:
        LOGGER.warning("%s has %d Miss Func cases without an observable reveal stage", run, funnel.unobserved)
    return RunMetrics(passed, case_ids, failures, malformed_fields, traces, funnel, _retention(retention_run))


def _paired(left: set[str], right: set[str], total: int) -> PairedOutcome:
    return PairedOutcome(total, len(left), len(right), len(left - right), len(right - left))


def _paired_runs(left: RunMetrics, right: RunMetrics, label: str) -> dict[str, PairedOutcome]:
    if left.case_ids != right.case_ids:
        mismatches = sorted(
            key
            for key in left.case_ids.keys() | right.case_ids.keys()
            if left.case_ids.get(key) != right.case_ids.get(key)
        )
        raise ValueError(f"{label}: cannot pair runs with different case IDs in {', '.join(mismatches)}")
    outcomes = {
        category: _paired(left.passed[category], right.passed[category], len(ids))
        for category, ids in left.case_ids.items()
        if ids
    }
    outcomes["total"] = PairedOutcome(
        sum(o.total for o in outcomes.values()),
        sum(o.baseline_passes for o in outcomes.values()),
        sum(o.passes for o in outcomes.values()),
        sum(o.pass_to_fail for o in outcomes.values()),
        sum(o.fail_to_pass for o in outcomes.values()),
    )
    if not outcomes["total"].total:
        raise ValueError(f"{label}: no scored cases to pair")
    return outcomes


def _scenario_sign_flip(left: RunMetrics, right: RunMetrics) -> tuple[float, int] | None:
    groups: Counter[int] = Counter()
    for category, ids in left.case_ids.items():
        for case in ids:
            suffix = case.rpartition("_")[2]
            if not suffix.isdecimal():
                return None
            groups[int(suffix)] += (case in right.passed[category]) - (case in left.passed[category])
    if len(groups) == sum(map(len, left.case_ids.values())):
        return None
    observed = abs(sum(groups.values()))
    distribution: Counter[int] = Counter({0: 1})
    for difference in filter(None, groups.values()):
        updated: Counter[int] = Counter()
        for total, ways in distribution.items():
            updated[total + difference] += ways
            updated[total - difference] += ways
        distribution = updated
    tail = sum(ways for total, ways in distribution.items() if abs(total) >= observed)
    return tail / distribution.total(), len(groups)


def compare_runs(
    baseline: str,
    runs: Mapping[str, Path],
    tokenizer: ReasoningTokenizer,
    *,
    dataset_dir: Path | None = None,
    retention_runs: Mapping[str, Path] | None = None,
) -> ForensicComparison:
    """Compare saved run artifacts on their exact shared scored cohort.

    Args:
        baseline: Reference label in ``runs``.
        runs: Labels mapped to BFCL evaluation run directories.
        tokenizer: Local tokenizer to use on all recorded reasoning.
        dataset_dir: Optional BFCL dataset path override for resolving Miss Func reveals.
        retention_runs: Companion Single-Turn and Memory run directories keyed by comparison label.

    Returns:
        Per-run evidence, paired outcomes, and optional grouped sensitivity results.

    Raises:
        ValueError: A run is missing scored evidence or its cohort differs from the baseline.
        OSError: A required input artifact cannot be opened.
    """
    if baseline not in runs:
        raise ValueError(f"Unknown baseline label {baseline!r}")
    retention = retention_runs or {}
    if unknown := retention.keys() - runs.keys():
        raise ValueError(f"Unknown retention labels: {', '.join(sorted(unknown))}")
    for path in retention.values():
        if not (path / "score").is_dir():
            raise ValueError(f"{path}: companion retention run has no score directory")
    ordered = {baseline: runs[baseline], **runs}
    metrics = {
        name: _load_run(path, tokenizer, dataset_dir, retention.get(name, path)) for name, path in ordered.items()
    }
    reference = metrics[baseline]
    paired = {name: _paired_runs(reference, metric, name) for name, metric in metrics.items()}
    scenario = {}
    for name, metric in metrics.items():
        if name != baseline and (test := _scenario_sign_flip(reference, metric)) is not None:
            scenario[name] = test
    return ForensicComparison(baseline, metrics, paired, scenario)


def _percentiles(values: list[int]) -> tuple[int, ...]:
    if not values:
        return ()
    ordered = sorted(values)
    # Report observed quantiles with the nearest-rank definition.
    return tuple(ordered[(len(ordered) * rank - 1) // 100] for rank in PERCENTILES)


def _accuracy(outcome: PairedOutcome) -> str:
    percent = f"{float(outcome.accuracy * 100):.6f}".rstrip("0").rstrip(".")
    whole, _, fraction = percent.partition(".")
    return f"{whole}.{fraction.ljust(2, '0')}%"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"

    return "\n".join([line(headers), line(["---", *["---:"] * (len(headers) - 1)]), *(line(row) for row in rows)])


def _outcome_table(report: ForensicComparison, labels: list[str]) -> str:
    baseline = report.paired[report.baseline]
    compared = labels[1:]
    category_order = [key for key in CATEGORY_LABELS if key in baseline]
    category_order.extend(sorted(baseline.keys() - CATEGORY_LABELS.keys() - {"total"}))
    rows = []
    for category in [*category_order, "total"]:
        paired = [report.paired[label][category] for label in compared]
        display = CATEGORY_LABELS.get(category, "Total" if category == "total" else category)
        rows.append(
            [
                display,
                str(baseline[category].passes),
                *(f"{item.passes} ({item.pass_to_fail} / {item.fail_to_pass})" for item in paired),
                *(f"{item.mcnemar_p:.6f}" for item in paired),
            ]
        )
    rows.append(
        ["Exact accuracy", *(_accuracy(report.paired[label]["total"]) for label in labels), *[""] * len(compared)]
    )
    return _table(
        ["Category", f"{report.baseline} passes", *compared, *(f"{label} exact p" for label in compared)], rows
    )


def _failure_table(report: ForensicComparison) -> str:
    fields = [
        key
        for key in FAILURE_LABELS
        if key != "other_failure" or any(run.failures[key] for run in report.runs.values())
    ]
    rows = [
        [label, *(str(run.failures[key]) for key in fields), str(run.total_failed)]
        for label, run in report.runs.items()
    ]
    return _table(["Run", *(FAILURE_LABELS[key] for key in fields), "Total failed"], rows)


def _thinking_table(report: ForensicComparison) -> str:
    rows = []
    for label, run in report.runs.items():
        traces = run.traces
        turns, steps = traces.logged_turns, traces.logged_steps
        step_percentiles = " / ".join(map(str, traces.steps_per_turn_percentiles))
        steps_per_turn = f"{steps / turns:.2f} ({step_percentiles})" if turns else "—"
        rows.append(
            [
                label,
                f"{turns:,} / {steps:,}",
                " / ".join(map(str, traces.thinking_token_percentiles)) or "—",
                steps_per_turn,
                str(traces.repeat_turns),
                str(traces.cap_hits),
                str(traces.unclosed_think),
            ]
        )
    return _table(
        [
            "Run",
            "Logged turns / steps",
            "Thinking tokens p50 / p90 / p95",
            "Steps/turn mean (p50 / p90 / p95)",
            f"≥{REPEAT_THRESHOLD} repeats, turns",
            f"{COMPLETION_CAP:,}-cap hits",
            "Unclosed `<think>`",
        ],
        rows,
    )


def _funnel_table(report: ForensicComparison) -> str | None:
    funnels = {label: run.miss_func for label, run in report.runs.items() if run.miss_func is not None}
    if not funnels:
        return None
    rows = [
        ["Inference exception, stage unknown", *(str(f.inference_exception) for f in funnels.values())],
        ["Step-limit stop before reveal", *(str(f.stopped_before_reveal) for f in funnels.values())],
        ["Of those, stop on blocked turn", *(str(f.stopped_on_blocked_turn) for f in funnels.values())],
        ["Reached reveal", *(str(f.reached_reveal) for f in funnels.values())],
        [
            "Called a revealed tool on reveal turn",
            *(
                f"{f.called_revealed_tool} ({f.called_revealed_tool / f.reached_reveal:.1%})"
                if f.reached_reveal
                else "0 (—)"
                for f in funnels.values()
            ),
        ],
        ["Final pass", *(str(f.final_pass) for f in funnels.values())],
    ]
    if any(f.unobserved for f in funnels.values()):
        rows.insert(1, ["Reveal stage unavailable", *(str(f.unobserved) for f in funnels.values())])
    return _table(["Stage", *funnels], rows)


def _retention_tables(report: ForensicComparison) -> str | None:
    available = {label: run.retention for label, run in report.runs.items() if run.retention is not None}
    if not available:
        return None
    reference = available.get(report.baseline)
    compared = [label for label in available if reference is not None and label != report.baseline]
    delta_headers = ["Δ pp"] if len(compared) == 1 else [f"{label} Δ pp" for label in compared]
    rows = []
    for metric in RETENTION_METRICS:
        cells = []
        for retention in available.values():
            rate = retention.rates.get(metric)
            count = retention.memory_counts.get(metric)
            suffix = f" ({count.correct}/{count.total})" if count else ""
            cells.append(f"{rate:.2f}%{suffix}" if rate is not None else "—")
        if all(cell == "—" for cell in cells):
            continue
        base_rate = reference.rates.get(metric) if reference else None
        for label in compared:
            rate = available[label].rates.get(metric)
            delta = rate - base_rate if rate is not None and base_rate is not None else None
            cells.append("—" if delta is None else f"{delta:+.2f}" if delta else "0.00")
        rows.append([metric, *cells])
    counts = []
    for kind, metric in (("single_turn", "All Single-Turn"), ("live_irrelevance", "Live irrelevance")):
        cohort = [getattr(retention, kind) for retention in available.values()]
        if any(cohort):
            counts.append([metric, *(f"{count.correct:,}/{count.total:,}" if count else "—" for count in cohort)])
    rates = _table(["Metric", *available, *delta_headers], rows)
    return f"{rates}\n\n{_table(['Scored cases', *available], counts)}" if counts else rates


def render_markdown(report: ForensicComparison) -> str:
    """Render the forensic comparison with its underlying counts and exact paired tests.

    Args:
        report: Validated comparison from ``compare_runs``.

    Returns:
        Markdown containing all tables for the available evidence.
    """
    labels = list(report.runs)
    paired_notes = []
    for label in labels[1:]:
        outcome = report.paired[label]["total"]
        note = f"{label} has {outcome.both_pass:,} both-pass and {outcome.both_fail:,} both-fail cases."
        if sensitivity := report.scenario_sign_flip.get(label):
            p, groups = sensitivity
            note += f" Flipping paired differences jointly by numeric scenario suffix gives exact p = {p:.6f} over {groups:,} groups."
        paired_notes.append(note)

    malformed = [
        f"{label} ({', '.join(f'{count} missing `{name}`' for name, count in sorted(run.malformed_fields.items()))})"
        for label, run in report.runs.items()
        if run.malformed_fields
    ]
    sections = [
        "# BFCL forensic comparison",
        "## 1. Paired outcomes against " + report.baseline,
        f"The runs share {report.paired[report.baseline]['total'].total:,} scored cases. "
        "Compared cells show passes (Pass→Fail / Fail→Pass). Exact McNemar uses the two-sided binomial tail.",
        _outcome_table(report, labels),
        *paired_notes,
        "## 2. Scored failure taxonomy",
        _failure_table(report),
    ]
    if malformed:
        sections.append("Missing fields in malformed calls were recorded for " + "; ".join(malformed) + ".")
    sections.extend(["## 3. Thinking and stopping", _thinking_table(report)])
    if funnel := _funnel_table(report):
        sections.extend(
            ["## 4. Miss Func funnel", funnel, "Revealed-tool call rates use reached reveals as the denominator."]
        )
    if retention := _retention_tables(report):
        sections.extend(["## 5. Single-Turn and Memory retention", retention])
    return "\n\n".join(sections) + "\n"


def _named_paths(values: Sequence[str], option: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name.strip() or not path:
            raise ValueError(f"{option} expects LABEL=DIRECTORY, got {value!r}")
        if name in paths:
            raise ValueError(f"{option} repeats label {name!r}")
        paths[name] = Path(path)
    return paths


def main() -> None:
    """Load named run artifacts and write a Markdown comparison."""
    from rich.console import Console
    from rich.logging import RichHandler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Hydra YAML with baseline, runs, and optional retention_runs")
    parser.add_argument("--baseline", help="Baseline label or LABEL=DIRECTORY")
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=DIRECTORY", help="Named run to compare")
    parser.add_argument(
        "--retention", action="append", default=[], metavar="LABEL=DIRECTORY", help="Companion retention run"
    )
    parser.add_argument("--tokenizer", type=Path, help=f"Local tokenizer directory (default {DEFAULT_TOKENIZER})")
    parser.add_argument("--dataset-dir", type=Path, help="Override the BFCL dataset directory for Miss Func")
    parser.add_argument("--output", type=Path, help="Write Markdown to this path instead of stdout")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="Hydra overrides for --config")
    args = parser.parse_intermixed_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=Console(stderr=True), show_path=False, markup=False)],
    )
    try:
        if args.overrides and args.config is None:
            raise ValueError("Hydra overrides require --config")
        cfg = load_config(args.config, args.overrides) if args.config is not None else {}
        runs = {name: Path(path) for name, path in cfg.get("runs", {}).items()}
        runs.update(_named_paths(args.run, "--run"))
        baseline = args.baseline or cfg.get("baseline")
        if isinstance(baseline, str) and "=" in baseline:
            named_baseline = _named_paths([baseline], "--baseline")
            runs.update(named_baseline)
            baseline = next(iter(named_baseline))
        if not isinstance(baseline, str) or baseline not in runs or len(runs) < 2:
            raise ValueError("Name a baseline and at least one comparison run")
        retention = {name: Path(path) for name, path in cfg.get("retention_runs", {}).items()}
        retention.update(_named_paths(args.retention, "--retention"))
        dataset_dir = args.dataset_dir or cfg.get("dataset_dir")
        output = args.output or cfg.get("output")

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer or cfg.get("tokenizer", DEFAULT_TOKENIZER), local_files_only=True
        )
        report = compare_runs(
            baseline, runs, tokenizer, dataset_dir=Path(dataset_dir) if dataset_dir else None, retention_runs=retention
        )
        markdown = render_markdown(report)
        if output:
            Path(output).write_text(markdown, encoding="utf-8")
        else:
            print(markdown, end="")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
