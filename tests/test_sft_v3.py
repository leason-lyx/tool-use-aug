"""Regression tests for V3 thinking SFT packaging and training."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

from tool_use_aug.synth import build_thinking_sft as packager
from tool_use_aug.train import train_lora
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, read_jsonl, write_jsonl

_CATEGORY = "multi_turn_base"
_CASE_ID = f"{_CATEGORY}_0"
_TOOL = "lookup"
_ERROR = '{"error": "unknown item"}'
_FIRST_CALL: Row = {"name": _TOOL, "arguments": {"item": "missing", "limit": 1}}
_CORRECTION: Row = {"name": _TOOL, "arguments": {"item": "present"}}


class _CharTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError("QwenFCHandler already supplied its special tokens")
        return list(map(ord, text))


def _student_step(content: str, reasoning: str = "Check the item.", results: tuple[str, ...] = ()) -> list[Row]:
    return [
        {"role": "inference_input", "content": {"formatted_prompt": "Qwen prompt"}},
        {"role": "assistant", "content": content, "reasoning_content": reasoning},
        {"role": "handler_log", "content": "Successfully decoded model response."},
        *({"role": "tool", "content": result} for result in results),
    ]


def _teacher_step(call: Row) -> list[Row]:
    return [
        {
            "role": "inference_input",
            "content": {
                "response": {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "I'll find the item.",
                        "reasoning_content": "Call lookup.",
                        "tool_calls": [
                            {"function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
                        ],
                    },
                },
            },
        },
        {"role": "tool", "content": "{}"},
    ]


def _call_step(calls: list[Row], results: tuple[str, ...], *, reasoning: str = "Use lookup.") -> list[Row]:
    return _student_step(packager.format_qwen_tool_calls(calls), reasoning, results)


def _prompt(turns: int = 1) -> Row:
    return {
        "id": _CASE_ID,
        "question": [[{"role": "user", "content": f"Find item {turn}."}] for turn in range(turns)],
        "function": [{"name": _TOOL, "description": "Find an item."}],
    }


def _record(*turns: list[list[Row]]) -> Row:
    questions = _prompt(len(turns))["question"]
    return {
        "id": _CASE_ID,
        "inference_log": [
            {"begin_of_turn_query": messages, **{f"step_{idx}": step for idx, step in enumerate(steps)}}
            for messages, steps in zip(questions, turns, strict=True)
        ],
        "output_token_count": [[25] * len(steps) for steps in turns],
    }


def _extract(record: Row, **options: object) -> tuple[list[packager.TurnTrace], int]:
    settings: Row = {"require_thinking": True, "max_steps_per_turn": 5} | options
    return packager.extract_turn_traces(record, _prompt(len(record["inference_log"])), **settings)


def _candidate(run_name: str, record: Row) -> packager.CaseCandidate:
    turns, error_count = _extract(record)
    return packager.CaseCandidate(
        run_name=run_name,
        category=_CATEGORY,
        case_id=_CASE_ID,
        turns=turns,
        functions=_prompt()["function"],
        tool_error_count=error_count,
        total_steps=sum(len(turn.steps) for turn in turns),
        total_output_tokens=sum(map(sum, record["output_token_count"])),
    )


def _write_run(run_dir: Path, record: Row) -> str:
    model_name = "test/model"
    model_subdir = Path(model_name.replace("/", "_")) / "multi_turn"
    model_cfg = {"model": {"bfcl_name": model_name}}
    write_jsonl(run_dir / "result" / model_subdir / f"BFCL_v4_{_CATEGORY}_result.json", [record])
    write_jsonl(run_dir / "score" / model_subdir / f"BFCL_v4_{_CATEGORY}_score.json", [{"accuracy": 1.0}])
    (run_dir / "config.resolved.json").write_text(json.dumps(model_cfg))
    return str(run_dir)


class SFTV3Tests(unittest.TestCase):
    """Exercise Qwen trace ingestion, recovery curation, and weighted or full training."""

    def test_student_and_teacher_steps_are_auto_detected(self) -> None:
        """Read both event shapes in the same record and normalize tool calls."""
        call = '{"arguments": {"item": "present", "text": "</tool_call>"}, "name": "lookup"}'
        record = _record(
            [_teacher_step(_FIRST_CALL), _student_step("Found it.")],
            [
                _student_step(f" \n<tool_call>\n{call}\n</tool_call>\n ", "  Search for it.  ", ("{}",)),
                _student_step("Done."),
            ],
        )
        turns, errors = _extract(record)
        self.assertEqual(errors, 0)
        self.assertEqual([step.source_kind for step in turns[0].steps], ["teacher", "student"])
        self.assertEqual(turns[0].steps[0].tool_calls, [_FIRST_CALL])
        self.assertEqual(turns[0].steps[0].content, "")
        self.assertEqual(turns[1].steps[0].reasoning, "Search for it.")
        self.assertEqual(turns[1].steps[0].tool_calls, [json.loads(call)])
        rows, _ = packager.build_turn_sft_rows(_candidate("mixed", record), _CharTokenizer(), max_length=3000)
        self.assertEqual([row["source_kind"] for row in rows], ["teacher", "student"])

    def test_student_step_validation(self) -> None:
        """Reject missing or leaked thinking, malformed calls, and unmatched tool results."""
        call_text = packager.format_qwen_tool_calls([_CORRECTION])
        unknown_call = packager.format_qwen_tool_calls([{"name": "unknown", "arguments": {}}])
        outcomes = [
            ("Reply.", "", (), "missing_thinking"),
            ("Reply. </think>", "Reason.", (), "unclosed_think"),
            ("Reply.", "<think> Reason.", (), "unclosed_think"),
            (call_text + "\nCommentary.", "Reason.", ("{}",), "malformed_tool_call"),
            ("Commentary.\n" + call_text, "Reason.", ("{}",), "malformed_tool_call"),
            (call_text + "\n<tool_call>", "Reason.", ("{}",), "malformed_tool_call"),
            ("<tool_cal", "Reason.", (), "malformed_tool_call"),
            ("</tool_call>", "Reason.", (), "malformed_tool_call"),
            ("<tool_call>\n{broken}\n</tool_call>", "Reason.", (), "malformed_tool_call"),
            ('<tool_call>\n{"name": 1, "arguments": {}}\n</tool_call>', "Reason.", (), "malformed_tool_call"),
            ('<tool_call>\n{"name": "lookup", "arguments": []}\n</tool_call>', "Reason.", (), "malformed_tool_call"),
            (call_text, "Reason.", (), "tool_result_count_mismatch"),
            ("Reply.", "Reason.", ("{}",), "tool_result_count_mismatch"),
            (unknown_call, "Reason.", ("{}",), "unavailable_tool_call"),
        ]
        for content, reasoning, results, error in outcomes:
            with self.subTest(content=content, error=error), self.assertRaisesRegex(ValueError, error):
                _extract(_record([_student_step(content, reasoning, results), _student_step("Done.")]))

        record = _record([_call_step([_CORRECTION], ("{}",), reasoning=""), _student_step("Done.")])
        turns, _ = _extract(record, require_thinking=False)
        self.assertEqual(turns[0].steps[0].reasoning, "")
        candidate = packager.CaseCandidate("optional", _CATEGORY, _CASE_ID, turns, _prompt()["function"], 0, 2, 50)
        rows, _ = packager.build_turn_sft_rows(candidate, _CharTokenizer(), max_length=3000)
        text = "".join(map(chr, rows[0]["input_ids"]))
        self.assertIn("<|im_start|>assistant\n<tool_call>", text)

    def test_student_truncation_uses_the_exact_turn_and_step_index(self) -> None:
        """Apply the configured inclusive limit to student counts and keep teacher finish reasons."""
        record = _record(
            [_teacher_step(_FIRST_CALL), _student_step("Done.")],
            [_call_step([_CORRECTION], ("{}",)), _student_step("Done.")],
        )
        record["output_token_count"] = [[4096, 100], [100, 4089]]
        _extract(record)
        with self.assertRaisesRegex(ValueError, "truncated_length"):
            _extract(record, max_step_output_tokens=4089)
        record["output_token_count"][1][1] = 4096
        with self.assertRaisesRegex(ValueError, "truncated_length"):
            _extract(record)
        record["inference_log"][0]["step_0"][0]["content"]["response"]["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "truncated_length"):
            _extract(record, max_step_output_tokens=5000)

    def test_recovery_must_follow_each_error_within_its_own_turn(self) -> None:
        """Distinguish valid recovery, cross-turn success, and runs with recovery checks disabled."""
        failure = _call_step([_FIRST_CALL], (_ERROR,))
        success = _call_step([_CORRECTION], ("{}",))
        final = _student_step("Done.")
        record = _record([failure, success, final], [failure, success, final])
        self.assertEqual(_extract(record, max_tool_errors_per_case=2, max_tool_errors_per_turn=1)[1], 2)
        with self.assertRaisesRegex(ValueError, "excessive_tool_errors"):
            _extract(record, max_tool_errors_per_case=1)
        with self.assertRaisesRegex(ValueError, "excessive_turn_tool_errors"):
            _extract(record, max_tool_errors_per_case=2, max_tool_errors_per_turn=0)
        with self.assertRaisesRegex(ValueError, "excessive_turn_tool_errors"):
            _extract(record, max_tool_errors_per_case=0)

        for invalid in (_record([failure, final], [success, final]), _record([success, failure, final])):
            with self.subTest(record=invalid):
                with self.assertRaisesRegex(ValueError, "unrecovered_tool_error"):
                    _extract(invalid)
                self.assertEqual(_extract(invalid, require_error_recovery=False)[1], 1)

    def test_repeated_failed_call_rejects_subsets_with_reordered_arguments(self) -> None:
        """Catch repeated failed actions even when the next batch has a different size."""
        repeat = {"name": _TOOL, "arguments": {"limit": 1, "item": "missing"}}
        failed_batch = _call_step([_FIRST_CALL, _CORRECTION], ("Error during execution: failed", "{}"))
        record = _record([failed_batch, _call_step([repeat], ("{}",)), _student_step("Done.")])
        with self.assertRaisesRegex(ValueError, "repeated_failed_call"):
            _extract(record)

    def test_masking_keeps_failed_calls_and_tool_errors_in_the_exact_prefix(self) -> None:
        """Mask the whole failed assistant target and preserve the corrective target and context."""
        failure = _call_step([_FIRST_CALL], (_ERROR,), reasoning="Try the first item.")
        correction = _call_step([_CORRECTION], ("{}",), reasoning="Use the corrected item.")
        candidate = _candidate("student", _record([failure, correction, _student_step("Done.")]))
        rows, dropped = packager.build_turn_sft_rows(
            candidate, _CharTokenizer(), max_length=3000, mask_error_steps=True, think_weight=0.25
        )
        original_rows, _ = packager.build_turn_sft_rows(candidate, _CharTokenizer(), max_length=3000)
        row = rows[0]
        self.assertEqual(dropped, 0)
        self.assertEqual(row["input_ids"], original_rows[0]["input_ids"])
        self.assertNotIn("think_weight", original_rows[0])
        self.assertTrue(row["has_self_correction"])
        self.assertEqual((row["turn_tool_errors"], row["error_steps_masked"], row["think_weight"]), (1, 1, 0.25))

        prefix = QwenFCHandler._format_prompt(
            cast(QwenFCHandler, None),
            [
                _prompt()["question"][0][0],
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_FIRST_CALL],
                    "reasoning_content": "Try the first item.",
                },
                {"role": "tool", "content": _ERROR},
            ],
            candidate.functions,
        )
        all_text = "".join(map(chr, row["input_ids"]))
        self.assertTrue(all_text.startswith(prefix + "<think>\nUse the corrected item."))
        self.assertEqual(row["labels"][: len(prefix)], [IGNORE_LABEL] * len(prefix))
        self.assertEqual(row["think_mask"][: len(prefix)], [0] * len(prefix))
        self.assertGreater(sum(row["think_mask"]), 0)
        self.assertIn(
            packager.format_qwen_tool_calls([_CORRECTION]),
            "".join(chr(token) for token in row["labels"] if token != IGNORE_LABEL),
        )

    def test_selection_deduplicates_and_prioritizes_recovered_variant(self) -> None:
        """Keep one canonical duplicate and prioritize recovery after the best clean trajectory."""
        final = _student_step("Done.")
        reordered = {"name": _TOOL, "arguments": {"limit": 1, "item": "missing"}}
        clean = _candidate("clean", _record([_call_step([_FIRST_CALL], ("{}",)), final]))
        duplicate = _candidate("duplicate", _record([_call_step([reordered], ("{}",)), final]))
        alternate = _candidate("alternate", _record([_call_step([_CORRECTION], ("{}",)), final]))
        recovered = _candidate(
            "recovered",
            _record([_call_step([_FIRST_CALL], (_ERROR,)), _call_step([_CORRECTION], ("{}",)), final]),
        )
        candidates = [clean, duplicate, alternate, recovered]
        self.assertEqual(packager._select_case_candidates(candidates, 2, False), [clean, alternate])
        self.assertEqual(packager._select_case_candidates(candidates, 2, True), [clean, recovered])
        self.assertEqual(packager._select_case_candidates(candidates, 1, True), [clean])
        self.assertEqual(packager._select_case_candidates(candidates, 5, True), [clean, recovered, alternate])

    def test_packaging_combines_sources_and_reads_legacy_split(self) -> None:
        """Keep repeated case IDs per source, apply overrides, and report emitted recovery rows."""
        final = _student_step("Done.")
        clean = _record([_teacher_step(_FIRST_CALL), final])
        recovered = _record([_call_step([_FIRST_CALL], (_ERROR,)), _call_step([_CORRECTION], ("{}",)), final])
        unrecovered = _record([_call_step([_FIRST_CALL], (_ERROR,)), final])
        dataset = {_CATEGORY: {_CASE_ID: (_prompt(), [["lookup()"]])}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_run = _write_run(root / "old-teacher", clean)
            new_run = _write_run(root / "new-teacher", clean)
            student_run = _write_run(root / "student", recovered)
            unrecovered_run = _write_run(root / "unrecovered", unrecovered)
            cfg = {
                "thinking": True,
                "seed": 42,
                "max_length": 3000,
                "model_path": str(root),
                "prepared_dir": str(root / "prepared"),
                "max_tool_errors_per_case": 0,
                "think_weight": 0.25,
                "train_sources": [
                    {"dataset_dir": str(root / "v2"), "runs": [old_run], "source_kind": "teacher"},
                    {"dataset_dir": str(root / "v3"), "runs": [new_run], "source_kind": "teacher"},
                    {
                        "dataset_dir": str(root / "v3"),
                        "runs": [student_run, new_run, unrecovered_run],
                        "source_kind": "student",
                        "think_weight": 1.0,
                        "max_tool_errors_per_case": 2,
                        "max_tool_errors_per_turn": 1,
                        "require_error_recovery": False,
                        "only_self_correction": True,
                        "mask_error_steps": True,
                    },
                ],
                "dev_runs": [old_run],
                "dev_dataset_dir": str(root / "v2"),
            }
            path = root / "config.yaml"
            path.write_text(json.dumps(cfg))
            with (
                patch.object(sys, "argv", ["build_thinking_sft", "--config", str(path)]),
                patch.object(packager, "configure_logging"),
                patch.object(packager, "load_official_bfcl_queries", return_value=(set(), set())),
                patch.object(packager, "_load_split_dataset", return_value=dataset),
                patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()),
                self.assertLogs(packager.LOGGER, level="WARNING"),
            ):
                packager.main()
            output = root / "prepared"
            rows = {row["source_run"]: row for row in read_jsonl(output / "train.jsonl")}
            self.assertEqual(set(rows), {"old-teacher", "new-teacher", "student"})
            self.assertEqual({row["case_id"] for row in rows.values()}, {_CASE_ID})
            self.assertEqual(
                [rows[run]["think_weight"] for run in ("old-teacher", "new-teacher", "student")], [0.25, 0.25, 1.0]
            )
            self.assertEqual(rows["student"]["source_kind"], "student")
            self.assertEqual(rows["student"]["error_steps_masked"], 1)
            self.assertEqual(rows["new-teacher"]["source_kind"], "teacher")
            self.assertEqual(len(read_jsonl(output / "validation.jsonl")), 1)
            report = json.loads((output / "preparation.json").read_text())["splits"]
            train = report["train"]
            self.assertEqual(train["selected_trajectories"], 3)
            self.assertEqual(train["self_correction_trajectories"], 1)
            self.assertEqual(train["self_correction_turns"], 1)
            self.assertEqual(train["masked_error_steps"], 1)
            self.assertEqual(train["sources"][2]["filter_stats"]["rejected:not_self_correction"], 2)
            self.assertEqual(report["validation"]["dataset_dir"], str(root / "v2"))

    def test_collator_and_weighted_loss_mix_legacy_and_explicit_weights(self) -> None:
        """Broadcast weights per row after the causal shift and exclude ignored labels."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            write_jsonl(
                path,
                [
                    {"input_ids": [0, 1, 0], "labels": [IGNORE_LABEL, 1, 0], "think_mask": [0, 1, 0]},
                    {"input_ids": [0, 1], "labels": [IGNORE_LABEL, 1], "think_mask": [0, 1], "think_weight": 1.0},
                    {
                        "input_ids": [0, 0],
                        "labels": [IGNORE_LABEL, IGNORE_LABEL],
                        "think_mask": [0, 1],
                        "think_weight": 0.0,
                    },
                ],
            )
            examples = train_lora.Examples(path, include_think_mask=True)
            self.assertTrue(examples.has_non_unit_think_weight)
            collator = train_lora.Collator(0, padding_multiple=1, include_think_mask=True, think_loss_weight=0.25)
            batch = collator([examples[index] for index in range(len(examples))])

        torch.testing.assert_close(batch["think_weights"], torch.tensor([0.25, 1.0, 0.0]))
        self.assertEqual(batch["think_mask"].tolist(), [[0, 1, 0], [0, 1, 0], [0, 1, 0]])
        logits = torch.tensor([[[3.0, 0.0], [2.0, 0.0], [0.0, 0.0]]] * 3, requires_grad=True)
        weights = batch["think_weights"]
        labels = batch["labels"]
        mask = batch["think_mask"]
        loss = train_lora.compute_weighted_causal_lm_loss(logits, labels, mask, weights)
        thinking_loss, action_loss = torch.nn.functional.cross_entropy(logits[0, :2], labels[0, 1:], reduction="none")
        torch.testing.assert_close(loss, (1.25 * thinking_loss + action_loss) / 2.25)
        torch.testing.assert_close(
            train_lora.compute_weighted_causal_lm_loss(logits, labels, mask, 0.25),
            train_lora.compute_weighted_causal_lm_loss(logits, labels, mask, torch.full((3,), 0.25)),
        )
        loss.backward()
        self.assertIsNotNone(logits.grad)
        torch.testing.assert_close(logits.grad[2], torch.zeros((3, 2)))

    def test_full_mode_uses_base_model_and_validation_weight_activates_trainer(self) -> None:
        """Train the unwrapped BF16 model through the weighted path and save to the full-model directory."""
        from transformers.trainer import Trainer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            example = {"input_ids": [0, 1], "labels": [IGNORE_LABEL, 1], "think_mask": [0, 1]}
            write_jsonl(root / "train.jsonl", [example])
            write_jsonl(root / "validation.jsonl", [example | {"think_weight": 0.25}])
            model = torch.nn.Linear(2, 2)
            model.config = SimpleNamespace(use_cache=True)
            model.requires_grad_(False)
            tokenizer = Mock(pad_token_id=0)
            for merged in (None, root / "merged"):
                with self.subTest(merged=merged):
                    output = root / ("configured" if merged else "default")
                    cfg = {
                        "train_mode": "full",
                        "model_path": str(root),
                        "prepared_dir": str(root),
                        "output_dir": str(output),
                        "seed": 42,
                        "epochs": 1,
                        "micro_batch_size": 1,
                        "gradient_accumulation_steps": 1,
                        "learning_rate": 0.00002,
                    }
                    if merged:
                        cfg["merged_output_dir"] = str(merged)
                    state = SimpleNamespace(best_model_checkpoint="checkpoint-1", best_metric=0.5)
                    with (
                        patch.object(sys, "argv", ["train_lora"]),
                        patch.object(train_lora, "configure_logging"),
                        patch.object(train_lora, "load_config", return_value=cfg),
                        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
                        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model) as load_model,
                        patch("transformers.TrainingArguments") as arguments,
                        patch("peft.get_peft_model") as get_peft,
                        patch.object(Trainer, "__init__", autospec=True, return_value=None) as init_trainer,
                        patch.object(Trainer, "state", state, create=True),
                        patch.object(Trainer, "evaluate", return_value={"eval_loss": 0.5}),
                        patch.object(Trainer, "train", return_value=SimpleNamespace(metrics={})),
                        patch.object(Trainer, "save_model") as save_model,
                        patch.object(Trainer, "save_state"),
                        patch.object(torch.cuda, "get_device_name", return_value="test"),
                        patch.object(torch, "set_num_threads"),
                    ):
                        train_lora.main()

                    destination = merged or (output / "model")
                    get_peft.assert_not_called()
                    self.assertIs(load_model.call_args.kwargs["torch_dtype"], torch.bfloat16)
                    self.assertTrue(arguments.call_args.kwargs["gradient_checkpointing"])
                    self.assertTrue(arguments.call_args.kwargs["load_best_model_at_end"])
                    self.assertFalse(arguments.call_args.kwargs["remove_unused_columns"])
                    trainer = init_trainer.call_args.args[0]
                    self.assertFalse(trainer.model_accepts_loss_kwargs)
                    self.assertIs(init_trainer.call_args.kwargs["model"], model)
                    self.assertTrue(all(param.requires_grad for param in model.parameters()))
                    self.assertFalse(model.config.use_cache)
                    save_model.assert_called_once_with(str(destination))
                    tokenizer.save_pretrained.assert_called_with(destination)
                    result = json.loads((output / "training_summary.json").read_text())
                    self.assertEqual(result["train_mode"], "full")
                    self.assertEqual(result["model_output_dir"], str(destination))
                    self.assertEqual(result["trainable_parameters"], result["total_parameters"])
