"""Verify optional turn-level thinking filtering for native Student rollouts."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import cast
from unittest.mock import patch

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

from tool_use_aug.synth import build_thinking_sft as sft
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, read_jsonl, write_jsonl

_CATEGORY = "multi_turn_base"
_CASE_ID = f"{_CATEGORY}_0"
_TOOL_CALL: Row = {"name": "lookup_title", "arguments": {"shelf": 3}}
_OTHER_CALL: Row = {"name": "read_catalog_entry", "arguments": {"entry": "B3"}}
_FUNCTIONS: list[Row] = [{"name": _TOOL_CALL["name"]}, {"name": _OTHER_CALL["name"]}]
_TOOL_RESULT = '{"entry": "B3"}'
_OTHER_RESULT = '{"title": "A Guide to Field Notes"}'
_DROP_STAT = "dropped_unclosed_thinking_turns"


class _CharTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError("The QwenFCHandler prompt already contains special tokens")
        return list(map(ord, text))


def _native_step(content: str, *, reasoning: str = "", result: str | None = None) -> list[Row]:
    events = [
        {"role": "inference_input", "content": {"formatted_prompt": "Saved QwenFCHandler prompt"}},
        {"role": "assistant", "content": content, "reasoning_content": reasoning},
    ]
    if result is not None:
        events.append({"role": "tool", "content": result})
    return events


def _tool_content(call: Row) -> str:
    return "<tool_call>\n" + json.dumps(call) + "\n</tool_call>"


def _user(index: int) -> Row:
    return {"role": "user", "content": f"Look up item {index}."}


def _record(*turns: list[list[Row]]) -> tuple[Row, Row]:
    questions = [[_user(index)] for index in range(len(turns))]
    entries = [
        {"begin_of_turn_query": question, **{f"step_{index}": step for index, step in enumerate(steps)}}
        for question, steps in zip(questions, turns, strict=True)
    ]
    return (
        {"id": _CASE_ID, "inference_log": entries},
        {"id": _CASE_ID, "question": questions, "function": _FUNCTIONS},
    )


def _candidate(record: Row, prompt: Row) -> sft.CaseCandidate:
    turns, errors = sft.extract_turn_traces(
        record, prompt, require_thinking=True, max_steps_per_turn=5, per_turn_thinking_filter=True
    )
    return sft.CaseCandidate(
        run_name="fixture",
        category=_CATEGORY,
        case_id=_CASE_ID,
        turns=turns,
        functions=_FUNCTIONS,
        tool_error_count=errors,
        total_steps=sum(len(turn.steps) for turn in turns),
        total_output_tokens=0,
    )


class BuildThinkingSFTTests(unittest.TestCase):
    """Check strict defaults, safe history recovery, and per-source reports."""

    def test_default_still_rejects_student_unclosed_thinking(self) -> None:
        """Preserve the legacy exception and rejection order with the option omitted."""
        content = "<think>\n" + _tool_content(_TOOL_CALL)
        for reasoning, error in (("", "missing_thinking"), ("Recorded reasoning.", "unclosed_think")):
            with self.subTest(reasoning=reasoning), self.assertRaisesRegex(ValueError, f"^{error}$"):
                record, prompt = _record(
                    [
                        _native_step(content, reasoning=reasoning, result=_TOOL_RESULT),
                        _native_step("Found it.", reasoning="Summarize the result."),
                    ]
                )
                sft.extract_turn_traces(record, prompt, require_thinking=True, max_steps_per_turn=5)

    def test_skipped_turn_is_exact_tag_free_context_for_next_turn(self) -> None:
        """Keep valid prior tool activity in the exact QwenFCHandler prefix."""
        record, prompt = _record(
            [
                _native_step("<think>\nAn unfinished thought.\n" + _tool_content(_TOOL_CALL), result=_TOOL_RESULT),
                _native_step("Found B3.", reasoning="Report what was found."),
            ],
            [_native_step("The item is B3.", reasoning="Use the lookup result.")],
        )
        candidate = _candidate(record, prompt)
        self.assertEqual(
            candidate.turns[0].steps[0],
            sft.StepTrace("", "", [_TOOL_CALL], [_TOOL_RESULT], "tool_calls", "student"),
        )
        stats: Counter[str] = Counter()
        rows, overlength = sft.build_turn_sft_rows(
            candidate, _CharTokenizer(), max_length=5000, require_clean_thinking_per_turn=True, filter_stats=stats
        )

        self.assertEqual(overlength, 0)
        self.assertEqual(stats, {_DROP_STAT: 1})
        self.assertEqual([row["turn_index"] for row in rows], [1])
        expected_prefix = QwenFCHandler._format_prompt(
            cast(QwenFCHandler, None),
            [
                _user(0),
                {"role": "assistant", "content": "", "tool_calls": [_TOOL_CALL]},
                {"role": "tool", "content": _TOOL_RESULT},
                {"role": "assistant", "content": "Found B3.", "reasoning_content": "Report what was found."},
                _user(1),
            ],
            _FUNCTIONS,
        )
        target = "<think>\nUse the lookup result.\n</think>\n\nThe item is B3.<|im_end|>"
        self.assertNotIn("<think>", expected_prefix)
        self.assertNotIn("</think>", expected_prefix)
        self.assertNotIn("An unfinished thought.", expected_prefix)
        self.assertEqual("".join(map(chr, rows[0]["input_ids"])), expected_prefix + target)
        self.assertEqual(rows[0]["labels"], [IGNORE_LABEL] * len(expected_prefix) + list(map(ord, target)))

    def test_leaked_think_in_prior_final_reply_still_rejects_trajectory(self) -> None:
        """Reject raw think markers in final replies and their logged reasoning."""
        for content, reasoning in (
            ("<think>\nunfinished", ""),
            ("A reply with </think> in it.", ""),
            ("A reply.", "<think>unfinished reasoning"),
        ):
            with (
                self.subTest(content=content, reasoning=reasoning),
                self.assertRaisesRegex(ValueError, "^unclosed_think$"),
            ):
                record, prompt = _record(
                    [_native_step(content, reasoning=reasoning)],
                    [_native_step("A clean answer.", reasoning="Process the later question.")],
                )
                _candidate(record, prompt)

    def test_salvage_rejects_malformed_tool_tail(self) -> None:
        """Require the entire tail to contain valid executable calls."""
        for tail in ("<tool_call>\n{bad JSON}\n</tool_call>", _tool_content(_TOOL_CALL) + " extra text"):
            with self.subTest(tail=tail), self.assertRaisesRegex(ValueError, "^malformed_tool_call$"):
                record, prompt = _record(
                    [
                        _native_step("<think>\n" + tail, result=_TOOL_RESULT),
                        _native_step("A result.", reasoning="Use the tool response."),
                    ]
                )
                _candidate(record, prompt)

    def test_cli_drops_mixed_turn_and_reports_source_and_split_counts(self) -> None:
        """Apply both filters from config while preserving all prior calls for the later clean turn."""
        record, prompt = _record(
            [
                _native_step(_tool_content(_TOOL_CALL), reasoning="First look up the entry.", result=_TOOL_RESULT),
                _native_step("<think>\n" + _tool_content(_OTHER_CALL), result=_OTHER_RESULT),
                _native_step("Found the title.", reasoning="Report the catalog entry."),
            ],
            [_native_step("A Guide to Field Notes.", reasoning="Read the title from the previous result.")],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir, dataset, output = root / "run", root / "dataset", root / "sft"
            model = "Qwen/Qwen3-1.7B-FC"
            model_path = Path(model.replace("/", "_")) / "multi_turn"
            stem = f"BFCL_v4_{_CATEGORY}"
            write_jsonl(run_dir / "result" / model_path / f"{stem}_result.json", [record])
            write_jsonl(run_dir / "score" / model_path / f"{stem}_score.json", [{"accuracy": 1.0}])
            (run_dir / "config.resolved.json").write_text(json.dumps({"model": {"bfcl_name": model}}))
            source = {"dataset_dir": str(dataset), "runs": [str(run_dir)]}
            cfg = {
                "thinking": True,
                "require_thinking": True,
                "per_turn_thinking_filter": True,
                "seed": 42,
                "max_length": 5000,
                "model_path": str(root),
                "prepared_dir": str(output),
                "train_sources": [source],
                "dev_sources": [dict(source, per_turn_thinking_filter=False)],
            }
            path = root / "test.yaml"
            path.write_text(json.dumps(cfg))
            loaded = {_CATEGORY: {_CASE_ID: (prompt, [["lookup_title()", "read_catalog_entry()"], []])}}
            with (
                patch.object(sys, "argv", ["build_thinking_sft", "--config", str(path)]),
                patch.object(sft, "configure_logging"),
                patch.object(sft, "load_official_bfcl_queries", return_value=(set(), set())),
                patch.object(sft, "_load_split_dataset", return_value=loaded),
                patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()),
                self.assertLogs(sft.LOGGER, level="WARNING"),
            ):
                sft.main()
            rows = read_jsonl(output / "train.jsonl")
            self.assertEqual(read_jsonl(output / "validation.jsonl"), [])
            report = json.loads((output / "preparation.json").read_text())["splits"]

        self.assertEqual([row["turn_index"] for row in rows], [1])
        context = "".join(
            chr(token)
            for token, label in zip(rows[0]["input_ids"], rows[0]["labels"], strict=True)
            if label == IGNORE_LABEL
        )
        for call in (_TOOL_CALL, _OTHER_CALL):
            self.assertIn(_tool_content(call), context)
        self.assertNotIn("<think>", context)
        self.assertEqual(report["train"]["filter_stats"][_DROP_STAT], 1)
        self.assertEqual(report["train"]["sources"][0]["filter_stats"][_DROP_STAT], 1)
        self.assertEqual(report["validation"]["filter_stats"]["rejected:missing_thinking"], 1)
        self.assertNotIn(_DROP_STAT, report["validation"]["filter_stats"])
