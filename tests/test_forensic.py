"""Tests for forensic comparison of saved BFCL artifacts."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from tool_use_aug.eval import forensic

_BASE = "multi_turn_base"
_MISS_FUNC = "multi_turn_miss_func"
_MODEL_DIR = "fixture_model"
JsonObject = dict[str, object]


class _CharTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> Sequence[int]:
        if add_special_tokens:
            raise AssertionError("Reasoning should be tokenized without special tokens")
        return list(map(ord, text))


def _write_rows(path: Path, rows: list[JsonObject]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _score(path: Path, correct: int, total: int, failures: list[JsonObject] | None = None) -> None:
    _write_rows(path, [{"correct_count": correct, "total_count": total}, *(failures or [])])


def _category(
    run: Path,
    category: str,
    results: list[JsonObject],
    failures: dict[str, str],
) -> None:
    filename = f"BFCL_v4_{category}"
    relative = Path(_MODEL_DIR) / "multi_turn"
    _write_rows(run / "result" / relative / f"{filename}_result.json", results)
    _score(
        run / "score" / relative / f"{filename}_score.json",
        len(results) - len(failures),
        len(results),
        [{"id": case, "error": {"error_type": reason}} for case, reason in failures.items()],
    )


def _case_ids(category: str, count: int) -> list[str]:
    return [f"{category}_{idx}" for idx in range(count)]


def _step(text: str, *, reasoning: str = "", call: str = "", stopped: bool = False) -> list[JsonObject]:
    events: list[JsonObject] = [{"role": "assistant", "content": text, "reasoning_content": reasoning}]
    if call:
        events.append(
            {"role": "handler_log", "content": "Successfully decoded model response.", "model_response_decoded": [call]}
        )
    if stopped:
        events.append({"role": "handler_log", "content": "Model has been forced to quit after 20 steps."})
    return events


def _turn(*steps: list[JsonObject]) -> JsonObject:
    return {
        "begin_of_turn_query": [{"role": "user", "content": "Use the required function."}],
        **{f"step_{index}": events for index, events in enumerate(steps)},
    }


def _write_summary(run: Path, name: str, rates: dict[str, str]) -> None:
    path = run / "score" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rates))
        writer.writeheader()
        writer.writerow(rates)


class ForensicTests(unittest.TestCase):
    """Verify paired scores, trace statistics, and optional retention reporting."""

    def test_paired_outcomes_use_exact_case_sets_and_binomial_tail(self) -> None:
        """Reconcile failures with headers and compute exact paired metrics."""
        with tempfile.TemporaryDirectory() as tmp:
            reference, candidate = Path(tmp) / "base", Path(tmp) / "other"
            ids = _case_ids(_BASE, 10)
            _category(
                reference, _BASE, [{"id": case} for case in ids], dict.fromkeys(ids[4:], "multi_turn:force_terminated")
            )
            _category(
                candidate,
                _BASE,
                [{"id": case} for case in ids[::-1]],
                dict.fromkeys([ids[3], *ids[8:]], "multi_turn:force_terminated"),
            )
            report = forensic.compare_runs(
                "Reference", {"Candidate": candidate, "Reference": reference}, _CharTokenizer()
            )

        result = report.paired["Candidate"][_BASE]
        self.assertEqual(list(report.runs), ["Reference", "Candidate"])
        self.assertEqual((result.total, result.baseline_passes, result.passes), (10, 4, 7))
        self.assertEqual((result.pass_to_fail, result.fail_to_pass), (1, 4))
        self.assertEqual((result.both_pass, result.both_fail), (3, 2))
        self.assertEqual(result.accuracy, Fraction(7, 10))
        self.assertEqual(result.mcnemar_p, 0.375)
        self.assertEqual(report.paired["Reference"]["total"].mcnemar_p, 1.0)
        self.assertNotIn("Candidate", report.scenario_sign_flip)
        markdown = forensic.render_markdown(report)
        self.assertIn("| Base | 4 | 7 (1 / 4) | 0.375000 |", markdown)
        self.assertIn("| Exact accuracy | 40.00% | 70.00% |", markdown)
        self.assertIn("3 both-pass and 2 both-fail cases", markdown)
        self.assertNotIn("Memory retention", markdown)

    def test_identical_scenario_suffixes_share_a_sign_flip(self) -> None:
        """Flip numeric suffix groups jointly across categories."""
        with tempfile.TemporaryDirectory() as tmp:
            reference, candidate = Path(tmp) / "base", Path(tmp) / "other"
            for category in (_BASE, "multi_turn_miss_param"):
                ids = _case_ids(category, 2)
                rows: list[JsonObject] = [{"id": case} for case in ids]
                _category(reference, category, rows, dict.fromkeys(ids, "multi_turn:force_terminated"))
                _category(candidate, category, rows, {})

            report = forensic.compare_runs("Base", {"Base": reference, "Other": candidate}, _CharTokenizer())
        self.assertEqual(report.paired["Other"]["total"].mcnemar_p, 0.125)
        self.assertEqual(report.scenario_sign_flip["Other"], (0.5, 2))
        self.assertIn("p = 0.500000 over 2 groups", forensic.render_markdown(report))

    def test_rejects_inconsistent_score_and_pairing_evidence(self) -> None:
        """Reject mismatched cohorts, unknown failed IDs, duplicates, and bad headers."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, other = root / "base", root / "other"
            first, second = _case_ids(_BASE, 2)
            _category(base, _BASE, [{"id": first}], {})

            _category(other, _BASE, [{"id": second}], {})
            with self.assertRaisesRegex(ValueError, "different case IDs"):
                forensic.compare_runs("Base", {"Base": base, "Other": other}, _CharTokenizer())

            _category(other, _BASE, [{"id": first}], {second: "multi_turn:force_terminated"})
            with self.assertRaisesRegex(ValueError, "case IDs do not reconcile"):
                forensic.compare_runs("Other", {"Other": other}, _CharTokenizer())

            _category(other, _BASE, [{"id": first}, {"id": first}], {})
            with self.assertRaisesRegex(ValueError, "duplicate case ID"):
                forensic.compare_runs("Other", {"Other": other}, _CharTokenizer())

            _category(other, _BASE, [{"id": first}], {})
            manifest = other / "test_case_ids_to_generate.json"
            manifest.write_text(json.dumps({_BASE: [second]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differ from the saved manifest"):
                forensic.compare_runs("Other", {"Other": other}, _CharTokenizer())

            score = other / "score" / _MODEL_DIR / "multi_turn" / f"BFCL_v4_{_BASE}_score.json"
            _score(score, 0, 1)
            with self.assertRaisesRegex(ValueError, "failed-case rows disagree"):
                forensic.compare_runs("Other", {"Other": other}, _CharTokenizer())

    def test_failure_taxonomy_combines_scored_types_and_inference_evidence(self) -> None:
        """Refine only scored inference failures and retain unknown categories."""
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ids = _case_ids(_BASE, 9)
            rows: list[JsonObject] = [{"id": case} for case in ids]
            rows[2] |= {"result": "input exceeds the context length", "traceback": "BadRequestError"}
            rows[6]["traceback"] = "File qwen_fc.py\nKeyError: 'name'"
            rows[7]["traceback"] = "SomeError: unscored for the taxonomy"
            reasons = [
                "force_terminated",
                "inference_error",
                "inference_error",
                "instance_state_mismatch",
                "execution_response_mismatch",
                "empty_turn_model_response",
                "inference_error",
                "new_failure",
            ]
            _category(
                run, _BASE, rows, {case: f"multi_turn:{kind}" for case, kind in zip(ids[:8], reasons, strict=True)}
            )
            (run / "score/inference_errors.json").write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "id": ids[1],
                                "category": _BASE,
                                "kind": "malformed_tool_call",
                                "missing_field": "arguments",
                            },
                            {
                                "id": ids[8],
                                "category": _BASE,
                                "kind": "malformed_tool_call",
                                "missing_field": "arguments",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertLogs(forensic.LOGGER, level="WARNING"):
                report = forensic.compare_runs("Run", {"Run": run}, _CharTokenizer())

        metrics = report.runs["Run"]
        self.assertEqual(
            metrics.failures,
            {
                "force_terminated": 1,
                "malformed_tool_call": 2,
                "context_exceeded": 1,
                "state_mismatch": 1,
                "response_mismatch": 1,
                "empty_required_turn": 1,
                "other_failure": 1,
            },
        )
        self.assertEqual(metrics.malformed_fields, {"arguments": 1, "name": 1})
        self.assertEqual(metrics.total_failed, 8)
        self.assertIn("| Run | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 8 |", forensic.render_markdown(report))

    def test_thinking_and_miss_func_funnel_use_logged_evidence(self) -> None:
        """Count caps, loops, reasoning, and decoded revealed calls on their exact turns."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, dataset = root / "run", root / "dataset"
            ids = _case_ids(_MISS_FUNC, 5)
            repeat = _step("Call.", reasoning="abcd", call="revealed()")
            close = _step("Done.", reasoning="abcdefghijkl")
            simple = _turn(_step("Need the tool", reasoning="\nabc\n"))
            cases: list[JsonObject] = [
                {
                    "id": ids[0],
                    "inference_log": [simple, _turn(*([repeat] * 5), close)],
                    "output_token_count": [[4095], [4096, 4097, 20, 20, 20, 20]],
                },
                {
                    "id": ids[1],
                    "inference_log": [simple, _turn(_step("<think>revealed()", reasoning=""))],
                    "output_token_count": [[10], [4096]],
                },
                {"id": ids[2], "traceback": "Timeout", "output_token_count": [[4096]]},
                {"id": ids[3], "inference_log": [_turn(_step("Stopped.", stopped=True))]},
                {"id": ids[4], "inference_log": [_turn(_step("Stopped earlier.", stopped=True))]},
            ]
            _category(run, _MISS_FUNC, cases, dict.fromkeys(ids[1:], "multi_turn:force_terminated"))
            _write_rows(
                dataset / f"BFCL_v4_{_MISS_FUNC}.json",
                [
                    {"id": case, "missed_function": {str(2 if idx == 4 else 1): ["revealed"]}}
                    for idx, case in enumerate(ids)
                ],
            )
            (run / "config.resolved.json").write_text(
                json.dumps({"dataset": {"directory": str(dataset)}}), encoding="utf-8"
            )
            report = forensic.compare_runs("Model", {"Model": run}, _CharTokenizer())

        metrics = report.runs["Model"]
        stats = metrics.traces
        self.assertEqual((stats.logged_turns, stats.logged_steps), (6, 11))
        self.assertEqual((stats.repeat_turns, stats.cap_hits, stats.unclosed_think), (1, 2, 1))
        self.assertEqual(sorted(stats.reasoning_tokens), [3, 3, 4, 4, 4, 4, 4, 12])
        self.assertEqual(stats.thinking_token_percentiles, (4, 12, 12))
        self.assertEqual(stats.steps_per_turn_percentiles, (1, 6, 6))
        funnel = metrics.miss_func
        assert funnel is not None
        self.assertEqual(
            (funnel.inference_exception, funnel.stopped_before_reveal, funnel.stopped_on_blocked_turn), (1, 2, 1)
        )
        self.assertEqual((funnel.reached_reveal, funnel.called_revealed_tool, funnel.final_pass), (2, 1, 1))
        markdown = forensic.render_markdown(report)
        self.assertIn("| Model | 6 / 11 | 4 / 12 / 12 | 1.83 (1 / 6 / 6) | 1 | 2 | 1 |", markdown)
        self.assertIn("| Called a revealed tool on reveal turn | 1 (50.0%) |", markdown)

    def test_retention_uses_published_rates_and_companion_score_counts(self) -> None:
        """Read retention CSVs where available and use score headers for exact counts."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, candidate, companion = root / "base", root / "candidate", root / "companion"
            for run in (base, candidate):
                _category(run, _BASE, [{"id": _case_ids(_BASE, 1)[0]}], {})
            _write_summary(candidate, "data_overall.csv", {"Live Acc": "0.00%", "Non-Live AST Acc": "N/A"})
            for path, live, memory, single_count, irr_count in (
                (base, "74.46%", "10.97%", 8, 4),
                (companion, "75.06%", "12.26%", 7, 3),
            ):
                _write_summary(path, "data_overall.csv", {"Live Acc": live, "Memory Acc": memory})
                _write_summary(path, "data_live.csv", {"AST Summary": live})
                score = path / "score" / _MODEL_DIR
                _score(score / "live/BFCL_v4_live_irrelevance_score.json", irr_count, 5)
                _score(score / "non_live/BFCL_v4_simple_python_score.json", single_count, 10)
                _score(score / "agentic/memory/kv/BFCL_v4_memory_kv_score.json", 5, 155)
            runs = {"Base": base, "Other": candidate}
            direct = forensic.compare_runs("Base", runs, _CharTokenizer())
            self.assertIsNone(direct.runs["Other"].retention)
            with self.assertRaisesRegex(ValueError, "companion retention run has no score directory"):
                forensic.compare_runs("Base", runs, _CharTokenizer(), retention_runs={"Other": root / "missing"})
            report = forensic.compare_runs("Base", runs, _CharTokenizer(), retention_runs={"Other": companion})

        retained = report.runs["Other"].retention
        assert retained is not None
        self.assertEqual(retained.rates["Live AST"], Decimal("75.06"))
        self.assertIn("| Live AST | 74.46% | 75.06% | +0.60 |", forensic.render_markdown(report))
        self.assertIn("| Memory overall | 10.97% (5/155) | 12.26% (5/155) | +1.29 |", forensic.render_markdown(report))
        self.assertIn("| All Single-Turn | 12/15 | 10/15 |", forensic.render_markdown(report))
        self.assertIn("| Live irrelevance | 4/5 | 3/5 |", forensic.render_markdown(report))

    def test_cli_accepts_hydra_config_and_uses_local_tokenizer(self) -> None:
        """Write a Markdown report from a Hydra file with named runs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, other = root / "base", root / "other"
            for run in (base, other):
                _category(run, _BASE, [{"id": _case_ids(_BASE, 1)[0]}], {})
            output, config = root / "report.md", root / "forensic.yaml"
            config.write_text(
                json.dumps(
                    {
                        "baseline": "Original",
                        "runs": {"Original": str(base), "New": str(other)},
                        "output": str(output),
                        "tokenizer": str(root / "tokenizer"),
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(sys, "argv", ["forensic", "--config", str(config)]),
                patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()) as tokenizer,
            ):
                forensic.main()
            tokenizer.assert_called_once_with(str(root / "tokenizer"), local_files_only=True)
            self.assertIn("| Total | 1 | 1 (0 / 0) | 1.000000 |", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
