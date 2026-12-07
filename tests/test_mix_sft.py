"""Test deterministic mixing and accounting of prepared SFT examples."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tool_use_aug.synth import mix_sft
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, read_jsonl, write_jsonl

THINK_START = 151667
THINK_END = 151668
DOUBLE_NEWLINE = 271
TAB = 197
TOOL_CALL = 151657
IM_END = 151645


class _QwenThinkTokenizer:
    def encode(self, tag: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError("Think tags must be encoded on their own")
        return [{"<think>": THINK_START, "</think>": THINK_END}[tag]]

    def decode(self, ids: list[int], *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool) -> str:
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Decode standalone tokens without altering their text")
        return {
            THINK_START: "<think>",
            THINK_END: "</think>",
            DOUBLE_NEWLINE: "\n\n",
            TAB: "\t",
            TOOL_CALL: "<tool_call>",
            IM_END: "<|im_end|>",
            42: " Reply",
        }[ids[0]]


def _row(number: int, **metadata: object) -> Row:
    return {
        "id": number,
        "input_ids": [number, number + 500],
        "labels": [IGNORE_LABEL, number + 500],
        **metadata,
    }


class MixSFTTests(unittest.TestCase):
    """Verify sampling, metadata, deduplication, and artifact hashes."""

    def setUp(self) -> None:
        """Create an isolated directory for source and output files."""
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "prepared"

    def _write_source(self, name: str, rows: list[Row]) -> str:
        path = self.root / name
        write_jsonl(path, rows)
        return str(path)

    def _config(self, train: list[Row], validation: str | list[str], **options: object) -> Row:
        return {
            "output_dir": str(self.output),
            "seed": 42,
            "train_inputs": train,
            "validation_source": validation,
            **options,
        }

    def test_mix_preserves_metadata_and_reports_repeated_rows(self) -> None:
        """Combine filtered teacher, recovery, and legacy rows with exact counts and weights."""
        clean = _row(1, source_kind="teacher", has_tool_call=False, think_weight=0.25, custom={"text": "中文"})
        recovery = _row(
            2,
            source_kind="dagger_recovery",
            has_tool_call=True,
            has_self_correction=True,
            error_steps_masked=2,
            think_weight=0.8,
            think_mask=[0, 1],
            attribution=["Source A"],
        )
        no_call = _row(3, kind="no_call")
        unknown = _row(4)
        teacher = self._write_source("teacher.jsonl", [clean, recovery])
        student = self._write_source("recovery.jsonl", [no_call, recovery])
        legacy = self._write_source("legacy.jsonl", [no_call, unknown])
        validation_row = _row(5, has_tool_call=True, source_kind="student")
        validation = self._write_source("val.jsonl", [validation_row])
        cfg = self._config(
            [
                {"path": teacher, "name": "Clean", "exclude_self_correction": True},
                {
                    "path": student,
                    "name": "Recovery",
                    "only_self_correction": True,
                    "repeat": 2,
                    "think_weight_override": 0,
                },
                {"path": legacy, "name": "Legacy"},
            ],
            validation,
        )
        with self.assertLogs(mix_sft.LOGGER, level="WARNING"):
            report = mix_sft.mix_sft(cfg)
        train = read_jsonl(self.output / "train.jsonl")
        self.assertEqual(Counter(row["id"] for row in train), {1: 1, 2: 2, 3: 1, 4: 1})
        self.assertEqual(next(row for row in train if row["id"] == 1), clean)
        for row in train:
            if row["id"] == 2:
                self.assertEqual(row, dict(recovery, think_weight=0.0))
        self.assertEqual(read_jsonl(student), [no_call, recovery])
        self.assertEqual(read_jsonl(self.output / "validation.jsonl"), [validation_row])
        self.assertEqual(json.loads((self.output / "preparation.json").read_text(encoding="utf-8")), report)

        counts = report["splits"]["train"]
        self.assertEqual(counts["turn_examples"], 5)
        self.assertEqual(counts["self_correction_turns"], 2)
        self.assertEqual(counts["masked_error_steps"], 4)
        self.assertEqual(counts["without_tool_call"], 2)
        self.assertEqual(counts["unknown_tool_call"], 1)
        self.assertEqual(counts["with_tool_call"], 2)
        self.assertEqual(counts["total_tokens"], 10)
        self.assertEqual(counts["assistant_loss_tokens"], 5)
        clean_stats, recovery_stats, legacy_stats = counts["inputs"]
        self.assertEqual(
            (clean_stats["input_rows"], clean_stats["filtered_rows"], clean_stats["turn_examples"]), (2, 1, 1)
        )
        self.assertEqual(
            (recovery_stats["input_rows"], recovery_stats["selected_rows"], recovery_stats["turn_examples"]), (2, 1, 2)
        )
        self.assertEqual(legacy_stats["sha256"], hashlib.sha256(Path(legacy).read_bytes()).hexdigest())
        for name in ("train", "validation"):
            path = self.output / f"{name}.jsonl"
            self.assertEqual(report["sha256"][name], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_seed_controls_sampling_and_output_bytes(self) -> None:
        """Apply each cap before repeat and keep the validation shuffle independent."""
        train = self._write_source(
            "source.jsonl", [_row(index, has_self_correction=index % 2 == 0) for index in range(30)]
        )
        validation_a = self._write_source("validation-a.jsonl", [_row(index) for index in range(40, 47)])
        validation_b = self._write_source("validation-b.jsonl", [_row(index) for index in range(50, 55)])
        sources = [{"path": train, "name": "Sampled", "max_rows": 5, "repeat": 2, "only_self_correction": True}]
        cfg = self._config(sources, [validation_a, validation_b])
        with self.assertLogs(mix_sft.LOGGER, level="WARNING"):
            first = mix_sft.mix_sft(cfg)
            original = {path.name: path.read_bytes() for path in self.output.iterdir()}
            second = mix_sft.mix_sft(cfg)
        self.assertEqual(first, second)
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, original)
        selected = Counter(row["id"] for row in read_jsonl(self.output / "train.jsonl"))
        self.assertEqual(len(selected), 5)
        self.assertTrue(all(index % 2 == 0 and count == 2 for index, count in selected.items()))
        input_report = first["splits"]["train"]["inputs"][0]
        self.assertEqual((input_report["filtered_rows"], input_report["sampled_out_rows"]), (15, 10))
        self.assertEqual([item["turn_examples"] for item in first["splits"]["validation"]["inputs"]], [7, 5])
        with self.assertLogs(mix_sft.LOGGER, level="WARNING"):
            changed_seed = mix_sft.mix_sft(dict(cfg, seed=25))
            changed_cap = mix_sft.mix_sft(dict(cfg, train_inputs=[dict(sources[0], max_rows=3)]))
        self.assertNotEqual(changed_seed["sha256"]["train"], first["sha256"]["train"])
        self.assertEqual(first["sha256"]["validation"], changed_cap["sha256"]["validation"])

    def test_deduplication_uses_exact_tokens_and_labels_within_each_split(self) -> None:
        """Keep the first source's metadata and deduplicate expanded repeats."""
        first = _row(1, source_kind="teacher", think_weight=0.25, source="first")
        duplicate = dict(first, id=2, source="duplicate", think_mask=[0, 1])
        different_labels = dict(first, id=3, labels=[1, 501])
        different_tokens = dict(first, id=4, input_ids=[100, 501])
        a = self._write_source("a.jsonl", [first, duplicate])
        b = self._write_source("b.jsonl", [duplicate, different_labels, different_tokens])
        cfg = self._config(
            [{"path": a, "name": "First", "repeat": 3}, {"path": b, "name": "Second", "think_weight_override": 1}],
            [a, b],
            deduplicate=True,
        )
        with self.assertLogs(mix_sft.LOGGER, level="WARNING"):
            report = mix_sft.mix_sft(cfg)
        train = {row["id"]: row for row in read_jsonl(self.output / "train.jsonl")}
        self.assertEqual(set(train), {1, 3, 4})
        self.assertEqual(train[1], first)
        self.assertEqual(train[3], dict(different_labels, think_weight=1.0))
        validation = {row["id"]: row for row in read_jsonl(self.output / "validation.jsonl")}
        self.assertEqual(validation, {1: first, 3: different_labels, 4: different_tokens})
        left, right = report["splits"]["train"]["inputs"]
        self.assertEqual((left["rows_before_deduplication"], left["duplicate_rows"]), (6, 5))
        self.assertEqual((right["rows_before_deduplication"], right["duplicate_rows"]), (3, 1))

    def test_failed_input_keeps_existing_outputs_and_rejects_source_aliases(self) -> None:
        """Validate both splits before replacing artifacts or writing over source files."""
        source = self._write_source("source.jsonl", [_row(1)])
        validation = self._write_source("val.jsonl", [_row(2)])
        cfg = self._config([{"path": source, "name": "Source"}], validation)
        mix_sft.mix_sft(cfg)
        original = {path.name: path.read_bytes() for path in self.output.iterdir()}
        Path(validation).write_text('\n{"input_ids":[2],"labels":[]}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"val\.jsonl:2: input_ids and labels"):
            mix_sft.mix_sft(cfg)
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, original)
        with self.assertRaisesRegex(ValueError, "Output aliases an input file"):
            mix_sft.mix_sft(dict(cfg, validation_source=str(self.output / "validation.jsonl")))
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, original)

    def test_think_mask_removes_only_supervised_blocks_for_enabled_inputs(self) -> None:
        """Mask both tags and whitespace while keeping all tool and reply target tokens."""
        context = [THINK_START, 7, THINK_END, DOUBLE_NEWLINE]
        first = [THINK_START, 8, THINK_END, DOUBLE_NEWLINE, TAB]
        tool = [TOOL_CALL, 301, IM_END]
        second = [THINK_START, 9, THINK_END, DOUBLE_NEWLINE]
        reply = [42, IM_END]
        mask = [0] * len(context) + [0, 1, 0, 0, 0] + [0] * len(tool) + [0, 1, 0, 0] + [0] * len(reply)
        row = {
            "input_ids": context + first + tool + second + reply,
            "labels": [IGNORE_LABEL] * len(context) + first + tool + second + reply,
            "think_mask": mask,
            "has_tool_call": True,
            "case_id": "first",
        }
        source = self._write_source("source.jsonl", [row])
        cfg = self._config(
            [
                {"path": source, "name": "Masked", "mask_think_block": True, "repeat": 2},
                {"path": source, "name": "Original"},
            ],
            source,
            tokenizer_path=str(self.root / "tokenizer"),
        )
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=_QwenThinkTokenizer()) as load:
            report = mix_sft.mix_sft(cfg)
        load.assert_called_once_with(self.root / "tokenizer", local_files_only=True)
        masked = dict(
            row,
            labels=[IGNORE_LABEL] * (len(context) + len(first)) + tool + [IGNORE_LABEL] * len(second) + reply,
            think_mask=[0] * len(mask),
        )
        train = read_jsonl(self.output / "train.jsonl")
        self.assertEqual(train.count(masked), 2)
        self.assertEqual(train.count(row), 1)
        self.assertEqual(read_jsonl(self.output / "validation.jsonl"), [row])
        self.assertEqual(read_jsonl(source), [row])
        self.assertEqual(report["masked_think_blocks"], 4)
        self.assertEqual(report["splits"]["train"]["masked_think_blocks"], 4)
        self.assertEqual(report["splits"]["validation"]["masked_think_blocks"], 0)
        masked_source, original_source = report["splits"]["train"]["inputs"]
        self.assertEqual(masked_source["masked_think_blocks"], 4)
        self.assertEqual(masked_source["assistant_loss_tokens"], 2 * (len(tool) + len(reply)))
        self.assertEqual(original_source["masked_think_blocks"], 0)

    def test_think_mask_counts_only_retained_complete_blocks(self) -> None:
        """Deduplicate after masking and preserve unmatched tags across ignored positions."""
        context = [THINK_START, 7, 999, THINK_END, DOUBLE_NEWLINE, 42]
        complete = [THINK_START, 8, THINK_START, 9, THINK_END, THINK_END, TAB, 42, IM_END]
        row = {"input_ids": context + complete, "labels": [*context[:2], IGNORE_LABEL, *context[3:], *complete]}
        source = self._write_source("source.jsonl", [row, row])
        cfg = self._config(
            [{"path": source, "name": "Mask", "mask_think_block": True, "repeat": 3}],
            source,
            deduplicate=True,
        )
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=_QwenThinkTokenizer()) as load,
            self.assertLogs(mix_sft.LOGGER, level="WARNING"),
        ):
            report = mix_sft.mix_sft(cfg)
        load.assert_called_once_with(
            (mix_sft.PROJECT_ROOT / "model_checkpoints/Qwen3-1.7B").resolve(), local_files_only=True
        )
        mixed = read_jsonl(self.output / "train.jsonl")
        self.assertEqual(
            mixed,
            [
                dict(
                    row,
                    labels=[*row["labels"][: len(context)], *([IGNORE_LABEL] * 7), 42, IM_END],
                    think_mask=[0] * len(row["labels"]),
                )
            ],
        )
        source_report = report["splits"]["train"]["inputs"][0]
        self.assertEqual(source_report["duplicate_rows"], 5)
        self.assertEqual(source_report["masked_think_blocks"], 2)
        self.assertEqual(report["masked_think_blocks"], 2)

    def test_default_does_not_load_a_tokenizer(self) -> None:
        """Retain thinking labels when no input opts into masking."""
        ids = [THINK_START, 7, THINK_END, DOUBLE_NEWLINE, 42, IM_END]
        row = {"input_ids": ids, "labels": ids}
        source = self._write_source("source.jsonl", [row])
        cfg = self._config([{"path": source, "name": "Default"}], source)
        with patch("transformers.AutoTokenizer.from_pretrained") as load:
            report = mix_sft.mix_sft(cfg)
        load.assert_not_called()
        self.assertEqual(read_jsonl(self.output / "train.jsonl"), [row])
        self.assertEqual(report["masked_think_blocks"], 0)

    def test_cli_loads_hydra_config_and_overrides(self) -> None:
        """Resolve Hydra interpolations and preserve independently prepared validation."""
        source = self._write_source("source.jsonl", [_row(1)])
        validation = self._write_source("val.jsonl", [_row(2)])
        cfg = self._config([{"path": source, "name": "Source", "repeat": 2}], validation, root=str(self.root))
        cfg["output_dir"] = "${root}/prepared"
        path = self.root / "mix.yaml"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        argv = ["mix_sft", "--config", str(path), "seed=17"]
        with patch.object(sys, "argv", argv), patch.object(mix_sft, "configure_logging"):
            mix_sft.main()
        report = json.loads((self.output / "preparation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["config"]["seed"], 17)
        self.assertEqual(report["config"]["output_dir"], str(self.output))
        self.assertEqual(read_jsonl(self.output / "train.jsonl"), [_row(1), _row(1)])
        self.assertEqual(read_jsonl(self.output / "validation.jsonl"), [_row(2)])


if __name__ == "__main__":
    unittest.main()
