"""Audit the two published Wave-3 SFT mixes against their inputs and BFCL v4."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from array import array
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.synth.validate_dataset import load_official_bfcl_queries, normalize_text, word_ngrams
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row

LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/w3_dataset_audit.json"
DEFAULT_NATIVE_CONFIG = PROJECT_ROOT / "configs/sft_v3_w3_native.yaml"
OVERLAP_WORDS = 13
SAMPLE_LIMIT = 12


@dataclass(frozen=True)
class _AuditContext:
    tokenizer: Any
    im_start: int
    im_end: int
    user_role: int
    think_open: int
    think_close: int
    exact: set[str]
    ngrams: set[str]


@dataclass
class _Counts:
    totals: Counter[str] = field(
        default_factory=lambda: Counter(dict.fromkeys(("rows", "total_tokens", "assistant_tokens", "zero_active"), 0))
    )
    minimum: int | None = None
    maximum: int = 0

    def add(self, active: int, tokens: int) -> None:
        """Record the active labels and input tokens for a row."""
        self.totals["rows"] += 1
        self.totals["total_tokens"] += tokens
        self.totals["assistant_tokens"] += active
        self.totals["zero_active"] += active == 0
        self.minimum = active if self.minimum is None else min(self.minimum, active)
        self.maximum = max(self.maximum, active)

    def report(self) -> Row:
        """Return totals and the range of active labels."""
        return dict(self.totals, min_active=self.minimum, max_active=self.maximum)


def _json(path: Path) -> Row:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_context(tokenizer_path: Path) -> _AuditContext:
    from bfcl_eval.constants import eval_config
    from transformers import AutoTokenizer

    official_path = (eval_config.PACKAGE_ROOT / "data").resolve()
    if eval_config.PROMPT_PATH.resolve() != official_path:
        raise ValueError(f"Expected the official BFCL prompt directory {official_path}")
    exact, ngrams = load_official_bfcl_queries(OVERLAP_WORDS)
    if not exact or not ngrams:
        raise ValueError("Official BFCL overlap references are empty")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokens = ("<|im_start|>", "<|im_end|>", "user", "<think>", "</think>")
    ids = []
    for text in tokens:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Expected a single Qwen token for {text}")
        ids.append(encoded[0])
    im_start, im_end, user_role, think_open, think_close = ids
    return _AuditContext(tokenizer, im_start, im_end, user_role, think_open, think_close, exact, ngrams)


def _user_messages(ids: list[int], ctx: _AuditContext) -> tuple[list[str], int]:
    queries = []
    tool_messages = 0
    for index, token in enumerate(ids[:-1]):
        if token != ctx.im_start or ids[index + 1] != ctx.user_role:
            continue
        end = ids.index(ctx.im_end, index + 2)
        head = ctx.tokenizer.decode(ids[index + 2 : min(index + 12, end)], clean_up_tokenization_spaces=False)
        if head.startswith("\n<tool_response>"):
            tool_messages += 1
            continue
        message = ctx.tokenizer.decode(ids[index + 2 : end], clean_up_tokenization_spaces=False)
        queries.append(message.removeprefix("\n"))
    return queries, tool_messages


def _thinking_counts(labels: list[int], ctx: _AuditContext) -> tuple[int, int, int]:
    pending = 0
    paired = 0
    unclosed = 0
    unmatched_close = 0
    for label in labels:
        if label == ctx.think_open:
            pending += 1
        elif label == ctx.think_close:
            if pending:
                pending -= 1
                paired += 1
            else:
                unmatched_close += 1
        elif pending and label in (IGNORE_LABEL, ctx.im_end):
            unclosed += pending
            pending = 0
    return paired, unclosed + pending, unmatched_close


def _audit_split(path: Path, ctx: _AuditContext) -> Row:
    counts = _Counts()
    groups = {kind: _Counts() for kind in ("native_student", "teacher", "dagger_recovery")}
    sources: Counter[str] = Counter()
    by_case_category: Counter[str] = Counter()
    seen: set[bytes] = set()
    violations = []
    digest = hashlib.sha256()
    totals: Counter[str] = Counter(
        dict.fromkeys(
            (
                "exact_duplicate_rows",
                "official_bfcl_overlap_rows",
                "official_bfcl_exact_rows",
                "official_bfcl_13gram_rows",
                "missing_user_queries",
                "user_message_count_mismatch_rows",
                "user_message_occurrences",
                "tool_result_messages_excluded",
                "native_unclosed_think_tokens",
                "native_unmatched_close_think_tokens",
                "native_think_pair_mismatch_rows",
                "native_paired_think_blocks",
                "supervised_think_blocks",
                "teacher_rows_with_active_think_tags",
                "invalid_labels_or_mask_rows",
                "self_correction_turns",
                "masked_error_steps",
            ),
            0,
        )
    )
    with path.open("rb") as stream:
        for index, raw in enumerate(stream, start=1):
            digest.update(raw)
            row = json.loads(raw)
            ids, labels = row["input_ids"], row["labels"]
            mask = row.get("think_mask")
            active = sum(label != IGNORE_LABEL for label in labels[1:])
            counts.add(active, len(ids))
            native = row.get("source_kind") == "student"
            kind = "native_student" if native else row.get("source_kind") or "teacher"
            if kind not in groups:
                raise ValueError(f"{path}:{index}: unexpected source_kind {kind!r}")
            groups[kind].add(active, len(ids))
            sources[row["source_run"]] += 1
            by_case_category[row["category"]] += 1
            errors_masked = row.get("error_steps_masked", 0)
            totals["self_correction_turns"] += row.get("has_self_correction", False)
            totals["masked_error_steps"] += errors_masked

            # The length makes the delimiter between the two arrays unambiguous.
            row_hash = hashlib.sha256(array("q", [len(ids)]).tobytes())
            row_hash.update(array("q", ids).tobytes())
            row_hash.update(array("q", labels).tobytes())
            key = row_hash.digest()
            totals["exact_duplicate_rows"] += key in seen
            seen.add(key)

            invalid = len(ids) != len(labels) or any(
                label != IGNORE_LABEL and label != token for token, label in zip(ids, labels, strict=False)
            )
            if mask is not None:
                invalid |= len(mask) != len(labels) or any(
                    flag not in (0, 1) or (flag and label == IGNORE_LABEL)
                    for flag, label in zip(mask, labels, strict=False)
                )
            totals["invalid_labels_or_mask_rows"] += invalid

            queries, tool_messages = _user_messages(ids, ctx)
            totals["user_message_occurrences"] += len(queries)
            totals["tool_result_messages_excluded"] += tool_messages
            totals["missing_user_queries"] += not queries
            query_mismatch = len(queries) != row["turn_index"] + 1
            totals["user_message_count_mismatch_rows"] += query_mismatch
            exact = any(normalize_text(query) in ctx.exact for query in queries)
            ngram = any(word_ngrams(query, OVERLAP_WORDS) & ctx.ngrams for query in queries)
            totals["official_bfcl_exact_rows"] += exact
            totals["official_bfcl_13gram_rows"] += ngram
            totals["official_bfcl_overlap_rows"] += exact or ngram

            paired, unclosed, unmatched_close = _thinking_counts(labels, ctx)
            totals["supervised_think_blocks"] += paired
            mismatch = False
            if native:
                totals["native_paired_think_blocks"] += paired
                totals["native_unclosed_think_tokens"] += unclosed
                totals["native_unmatched_close_think_tokens"] += unmatched_close
                expected_pairs = row["num_steps"] - errors_masked
                mismatch = unclosed > 0 or unmatched_close > 0 or paired != expected_pairs or paired == 0
                totals["native_think_pair_mismatch_rows"] += mismatch
            else:
                totals["teacher_rows_with_active_think_tags"] += paired + unclosed + unmatched_close > 0

            if len(violations) < SAMPLE_LIMIT and (
                not active or invalid or query_mismatch or exact or ngram or mismatch
            ):
                violations.append(
                    {
                        "line": index,
                        "case_id": row["case_id"],
                        "turn_index": row["turn_index"],
                        "source_run": row["source_run"],
                        "zero_active": active == 0,
                        "invalid_labels_or_mask": invalid,
                        "user_message_count_mismatch": query_mismatch,
                        "official_exact": exact,
                        "official_13gram": ngram,
                        "native_thinking_mismatch": mismatch,
                    }
                )
    native = groups["native_student"].totals
    native_rows = native["rows"]
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": digest.hexdigest(),
        **counts.report(),
        **totals,
        "distinct_token_label_pairs": len(seen),
        "native_rows": native_rows,
        "native_share": native_rows / counts.totals["rows"] if counts.totals["rows"] else 0.0,
        "native_row_pct": 100 * native_rows / counts.totals["rows"] if counts.totals["rows"] else 0.0,
        "native_input_tokens": native["total_tokens"],
        "native_input_token_pct": (
            100 * native["total_tokens"] / counts.totals["total_tokens"] if counts.totals["total_tokens"] else 0.0
        ),
        "native_assistant_loss_tokens": native["assistant_tokens"],
        "native_assistant_loss_token_pct": (
            100 * native["assistant_tokens"] / counts.totals["assistant_tokens"]
            if counts.totals["assistant_tokens"]
            else 0.0
        ),
        "native_thinking_pair_rate": (
            (native_rows - totals["native_think_pair_mismatch_rows"]) / native_rows if native_rows else None
        ),
        "categories": dict(sorted(by_case_category.items())),
        "source_runs": dict(sorted(sources.items())),
        "by_source_kind": {kind: group.report() for kind, group in groups.items()},
        "violation_examples": violations,
    }


def _audit_mix(config_path: Path, ctx: _AuditContext) -> Row:
    cfg = load_config(config_path)
    directory = PROJECT_ROOT / cfg["output_dir"]
    prep = _json(directory / "preparation.json")
    if prep["config"] != cfg:
        raise ValueError(f"{directory}: preparation.json does not match the current mix config")
    splits = {}
    for split in ("train", "validation"):
        result = _audit_split(directory / f"{split}.jsonl", ctx)
        report = prep["splits"][split]
        result["matches_preparation"] = (
            result["sha256"] == prep["sha256"][split]
            and result["rows"] == report["turn_examples"]
            and result["assistant_tokens"] == report["assistant_loss_tokens"]
            and result["total_tokens"] == report["total_tokens"]
        )
        result["inputs"] = report["inputs"]
        result["masked_think_blocks"] = report["masked_think_blocks"]
        splits[split] = result
    train = splits["train"]
    train["native_rows_from_inputs"] = sum(
        item["turn_examples"]
        for item in train["inputs"]
        if not item["mask_think_block"] and item["think_weight_override"] == 1.0
    )
    checks = {
        "matches_preparation": all(split["matches_preparation"] for split in splits.values()),
        "native_counts_reconcile": train["native_rows"] == train["native_rows_from_inputs"],
        "zero_active": all(split["zero_active"] == 0 and (split["min_active"] or 0) > 0 for split in splits.values()),
        "native_thinking": train["native_rows"] > 0 and train["native_thinking_pair_rate"] == 1.0,
        "teacher_thinking_mask": train["teacher_rows_with_active_think_tags"] == 0,
        "official_bfcl_overlap": not any(split["official_bfcl_overlap_rows"] for split in splits.values()),
        "label_integrity": not any(split["invalid_labels_or_mask_rows"] for split in splits.values()),
        "prompt_coverage": not any(
            split["missing_user_queries"] or split["user_message_count_mismatch_rows"] for split in splits.values()
        ),
        "exact_deduplication": not any(split["exact_duplicate_rows"] for split in splits.values()),
    }
    LOGGER.info(
        "%s has %d train rows, %d validation rows and %d native rows (%.2f%%). Checks %s",
        directory.name,
        train["rows"],
        splits["validation"]["rows"],
        train["native_rows"],
        100 * train["native_share"],
        "passed" if all(checks.values()) else {key: value for key, value in checks.items() if not value},
    )
    return {"config_path": str(config_path), "output_dir": cfg["output_dir"], "checks": checks, "splits": splits}


def _native_yields(anchor: Row) -> list[Row]:
    yields = []
    for source in anchor["splits"]["train"]["inputs"]:
        if source["mask_think_block"] or source["think_weight_override"] != 1.0:
            continue
        path = Path(source["path"])
        preparation = _json(path.parent / "preparation.json")
        train = preparation["splits"]["train"]
        config = preparation["config"]
        if source["sha256"] != preparation["sha256"]["train"] or source["input_rows"] != train["turn_examples"]:
            raise ValueError(f"{path}: input hash or row count differs from the original preparation report")
        yields.append(
            {
                "name": source["name"],
                "path": str(path.relative_to(PROJECT_ROOT)),
                "sha256": source["sha256"],
                "packaged_rows": source["input_rows"],
                "retained_rows": source["turn_examples"],
                "selected_trajectories": train["selected_trajectories"],
                "self_correction_turns": train["self_correction_turns"],
                "masked_error_steps": train["masked_error_steps"],
                "filter_stats": train["filter_stats"],
                "max_trajectories_per_case": config["max_trajectories_per_case"],
                "per_turn_thinking_filter": config.get("per_turn_thinking_filter", False),
                "runs": train["runs"],
            }
        )
    return yields


def _rollout_scores(native_cfg: Row) -> Row:
    runs = dict.fromkeys(run for package in native_cfg["packages"].values() for run in package["runs"])
    summaries = {}
    for run in runs:
        path = PROJECT_ROOT / run / "score/data_multi_turn.csv"
        summaries[run] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(path),
            "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "summary": path.read_text(encoding="utf-8").splitlines(),
        }
    return summaries


def _mix_ratio(anchor: Row, alt: Row, yields: list[Row]) -> Row:
    low = anchor["splits"]["train"]
    upper = alt["splits"]["train"]
    native = low["native_rows"]
    other = low["rows"] - native
    eligible_high = sum(item["retained_rows"] for item in yields if item["name"].startswith(("v2_", "v3_")))
    non_native = {item["name"] for item in upper["inputs"] if item["mask_think_block"]}
    pure = non_native == {"dagger_v2_recovery", "v3_obstacle_masked"}
    alternative = {
        "actual": upper["native_share"],
        "variant": "on_policy_plus_dagger_and_obstacle" if pure else "higher_native_seeded_teacher_subsample",
    }
    if pure:
        alternative["target_met"] = low["native_share"] >= 0.35
    else:
        alternative["target_bounds"] = [0.45, 0.55]
        alternative["target_met"] = 0.45 <= upper["native_share"] <= 0.55
    return {
        "anchor": {
            "target_bounds": [0.30, 0.45],
            "actual": low["native_share"],
            "target_met": 0.30 <= low["native_share"] <= 0.45,
        },
        "alt": alternative,
        "native_rows_with_repeat_one": native,
        "other_rows_with_repeat_one": other,
        "pure_dagger_eligible": low["native_share"] >= 0.35,
        "max_share_if_all_native_rows_were_doubled": 2 * native / (other + 2 * native),
        "max_share_if_v2_v3_native_rows_were_doubled": (native + eligible_high) / (other + native + eligible_high),
        "deduplication": "The mixer deduplicates final input_ids and labels after repeats, so repeats cannot raise the unique native share.",
        "same_train_bytes": low["sha256"] == upper["sha256"],
    }


def main() -> None:
    """Verify the two mix artifacts and write their complete audit as JSON.

    Raises:
        ValueError: An input artifact differs from the recorded configuration or hash.
        SystemExit: One or more row-level quality checks fail after writing evidence.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("alt", type=Path)
    parser.add_argument("--native-config", type=Path, default=DEFAULT_NATIVE_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    configure_logging()
    native_cfg = load_config(args.native_config)
    config = load_config(args.anchor)
    tokenizer_path = PROJECT_ROOT / config["tokenizer_path"]
    ctx = _load_context(tokenizer_path)
    anchor = _audit_mix(args.anchor, ctx)
    alt = _audit_mix(args.alt, ctx)
    yields = _native_yields(anchor)
    from bfcl_eval.constants import eval_config

    passed = all(all(mix["checks"].values()) for mix in (anchor, alt))
    report = {
        "status": "complete" if passed else "failed",
        "anchor_dataset_dir": anchor["output_dir"],
        "alt_dataset_dir": alt["output_dir"],
        "verification": {
            "script": "scripts/audit_w3_datasets.py",
            "native_config": str(args.native_config),
            "tokenizer": str(tokenizer_path.relative_to(PROJECT_ROOT)),
            "tokenizer_json_sha256": _sha256(tokenizer_path / "tokenizer.json"),
            "thinking_token_ids": {"open": ctx.think_open, "close": ctx.think_close},
            "active_definition": "labels[1:] not equal to -100, after causal shift",
            "native_thinking_definition": "Paired supervised thinking tags per step, except previously masked error steps.",
            "overlap_definition": "Exact normalized query or shared contiguous 13-gram in any rendered user query. "
            "The query scan excludes tool-response wrappers.",
            "official_bfcl_prompt_path": str(eval_config.PROMPT_PATH),
            "bfcl_eval_version": version("bfcl-eval"),
            "official_exact_query_count": len(ctx.exact),
            "official_exact_query_sha256": hashlib.sha256("\n".join(sorted(ctx.exact)).encode("utf-8")).hexdigest(),
            "official_13gram_count": len(ctx.ngrams),
            "official_13gram_sha256": hashlib.sha256("\n".join(sorted(ctx.ngrams)).encode("utf-8")).hexdigest(),
        },
        "rollout_scores": _rollout_scores(native_cfg),
        "native_yields": yields,
        "mix_ratio": _mix_ratio(anchor, alt, yields),
        "datasets": {"anchor": anchor, "alt": alt},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_suffix(".json.tmp")
    staging.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(args.output)
    if not passed:
        raise SystemExit(f"Wave-3 audit failures recorded in {args.output}")


if __name__ == "__main__":
    main()
