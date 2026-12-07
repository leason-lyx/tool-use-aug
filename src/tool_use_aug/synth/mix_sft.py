"""Mix prepared SFT JSONL splits with a reproducible Hydra configuration."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from tool_use_aug.config import PROJECT_ROOT, load_config
from tool_use_aug.logging import configure_logging
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, write_jsonl

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "validation")
REPORT_NAME = "preparation.json"
DEFAULT_TOKENIZER_PATH = "model_checkpoints/Qwen3-1.7B"
OUTPUT_FILES = (*(f"{split}.jsonl" for split in SPLITS), REPORT_NAME)
ROW_METRICS = (
    "turn_examples",
    "self_correction_turns",
    "masked_error_steps",
    "with_tool_call",
    "without_tool_call",
    "unknown_tool_call",
    "total_tokens",
    "assistant_loss_tokens",
    "masked_think_blocks",
)
RowKey = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class _Input:
    path: Path
    name: str
    repeat: int = 1
    max_rows: int | None = None
    think_weight_override: float | None = None
    only_self_correction: bool = False
    exclude_self_correction: bool = False
    mask_think_block: bool = False


class _ThinkBlockMasker:
    def __init__(self, tokenizer_path: Path) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.open_id = self._tag_id("<think>")
        self.close_id = self._tag_id("</think>")
        self._whitespace: dict[int, bool] = {}

    def _tag_id(self, tag: str) -> int:
        ids = self.tokenizer.encode(tag, add_special_tokens=False)
        if len(ids) != 1 or self._decode(ids[0]) != tag:
            raise ValueError(f"tokenizer_path must encode {tag} as a single reversible token")
        return ids[0]

    def _decode(self, token: int) -> str:
        return self.tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def _is_whitespace(self, token: int) -> bool:
        if token not in self._whitespace:
            self._whitespace[token] = self._decode(token).isspace()
        return self._whitespace[token]

    def apply(self, row: Row) -> int:
        labels = row["labels"]
        starts: list[int] = []
        spans: list[tuple[int, int]] = []
        for index, token in enumerate(labels):
            if token == self.open_id:
                starts.append(index)
            elif token == IGNORE_LABEL:
                # An incomplete target must not consume a later assistant step's closing tag.
                starts.clear()
            elif token == self.close_id and starts:
                end = index + 1
                while end < len(labels) and labels[end] != IGNORE_LABEL and self._is_whitespace(labels[end]):
                    end += 1
                spans.append((starts.pop(), end))
        if not spans:
            return 0
        think_mask = row.get("think_mask")
        if not think_mask:
            think_mask = row["think_mask"] = [0] * len(labels)
        if not isinstance(think_mask, list) or len(think_mask) != len(labels):
            raise ValueError("think_mask must align with labels when masking think blocks")
        for start, end in spans:
            labels[start:end] = [IGNORE_LABEL] * (end - start)
            think_mask[start:end] = [0] * (end - start)
        return len(spans)


def _path(value: object, setting: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{setting} must be a path")
    return (PROJECT_ROOT / value).resolve()


def _nonnegative_int(value: object, setting: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{setting} must be a nonnegative integer")
    return value


def _bool(value: object, setting: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{setting} must be a boolean")
    return value


def _train_inputs(values: object) -> list[_Input]:
    if not isinstance(values, list):
        raise ValueError("train_inputs must be a list of mappings")
    inputs = []
    for index, value in enumerate(values):
        setting = f"train_inputs[{index}]"
        if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not value["name"].strip():
            raise ValueError(f"{setting} must provide a nonempty name")
        path = _path(value.get("path"), f"{setting}.path")
        repeat = _nonnegative_int(value.get("repeat", 1), f"{setting}.repeat")
        limit = value.get("max_rows")
        if limit is not None:
            limit = _nonnegative_int(limit, f"{setting}.max_rows")
        weight = value.get("think_weight_override")
        if weight is not None:
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ValueError(f"{setting}.think_weight_override must be finite and nonnegative")
            weight = float(weight)
        only = _bool(value.get("only_self_correction", False), f"{setting}.only_self_correction")
        exclude = _bool(value.get("exclude_self_correction", False), f"{setting}.exclude_self_correction")
        if only and exclude:
            raise ValueError(f"{setting} cannot both require and exclude self-correction")
        mask_think = _bool(value.get("mask_think_block", False), f"{setting}.mask_think_block")
        inputs.append(_Input(path, value["name"], repeat, limit, weight, only, exclude, mask_think))
    return inputs


def _validation_inputs(values: object) -> list[_Input]:
    paths = values if isinstance(values, list) else [values]
    sources = [_path(value, "validation_source") for value in paths]
    return [_Input(path, str(path)) for path in sources]


def _parse_row(raw: bytes, location: str) -> Row:
    try:
        row = json.loads(raw)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"{location}: invalid JSONL row") from error
    if not isinstance(row, dict):
        raise ValueError(f"{location}: expected an SFT row mapping")
    ids, labels = row.get("input_ids"), row.get("labels")
    if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels):
        raise ValueError(f"{location}: input_ids and labels must be lists of equal length")
    if any(type(token) is not int for tokens in (ids, labels) for token in tokens):
        raise ValueError(f"{location}: input_ids and labels must contain integer tokens")
    if (errors := row.get("error_steps_masked")) is not None:
        _nonnegative_int(errors, f"{location}: error_steps_masked")
    return row


def _row_metrics(rows: list[Row], masked_think_blocks: int) -> Counter[str]:
    metrics: Counter[str] = Counter(dict.fromkeys(ROW_METRICS, 0))
    metrics["turn_examples"] = len(rows)
    metrics["masked_think_blocks"] = masked_think_blocks
    for row in rows:
        metrics["self_correction_turns"] += row.get("has_self_correction") is True
        metrics["masked_error_steps"] += row.get("error_steps_masked") or 0
        metrics["total_tokens"] += len(row["input_ids"])
        metrics["assistant_loss_tokens"] += sum(label != IGNORE_LABEL for label in row["labels"])
        has_tool_call = row.get("has_tool_call")
        if has_tool_call is None and row.get("kind") in ("call", "no_call"):
            has_tool_call = row["kind"] == "call"
        if has_tool_call is True:
            metrics["with_tool_call"] += 1
        elif has_tool_call is False:
            metrics["without_tool_call"] += 1
        else:
            metrics["unknown_tool_call"] += 1
    return metrics


def _prepare_input(
    source: _Input, rng: random.Random, seen: set[RowKey] | None, masker: _ThinkBlockMasker | None
) -> tuple[list[Row], Row]:
    eligible = []
    read = 0
    digest = hashlib.sha256()
    with source.path.open("rb") as stream:
        for line, raw in enumerate(stream, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            row = _parse_row(raw, f"{source.path}:{line}")
            read += 1
            has_correction = row.get("has_self_correction") is True
            if (source.only_self_correction and not has_correction) or (
                source.exclude_self_correction and has_correction
            ):
                continue
            eligible.append(row)
    if source.max_rows is not None and source.max_rows < len(eligible):
        indexes = sorted(rng.sample(range(len(eligible)), source.max_rows))
        selected = [eligible[index] for index in indexes]
    else:
        selected = eligible
    candidate_count = len(selected) * source.repeat
    rows: list[Row] = []
    masked_think_blocks = 0
    for row in selected if source.repeat else ():
        if source.think_weight_override is not None:
            row["think_weight"] = source.think_weight_override
        blocks = masker.apply(row) if masker is not None and source.mask_think_block else 0
        if seen is not None:
            # Deduplication compares the labels actually emitted to the training split.
            key = (tuple(row["input_ids"]), tuple(row["labels"]))
            if key in seen:
                continue
            seen.add(key)
        rows.append(row)
        masked_think_blocks += blocks
    if seen is None:
        rows *= source.repeat
        masked_think_blocks *= source.repeat
    stats = {
        "name": source.name,
        "path": str(source.path),
        "sha256": digest.hexdigest(),
        "repeat": source.repeat,
        "max_rows": source.max_rows,
        "think_weight_override": source.think_weight_override,
        "only_self_correction": source.only_self_correction,
        "exclude_self_correction": source.exclude_self_correction,
        "mask_think_block": source.mask_think_block,
        "input_rows": read,
        "filtered_rows": read - len(eligible),
        "eligible_rows": len(eligible),
        "sampled_out_rows": len(eligible) - len(selected),
        "selected_rows": len(selected),
        "rows_before_deduplication": candidate_count,
        "duplicate_rows": candidate_count - len(rows),
        **_row_metrics(rows, masked_think_blocks),
    }
    return rows, stats


def _prepare_split(
    sources: list[_Input], seed: int, split: str, *, deduplicate: bool, masker: _ThinkBlockMasker | None
) -> tuple[list[Row], Row]:
    rng = random.Random(f"{seed}:{split}")
    seen: set[RowKey] | None = set() if deduplicate else None
    rows: list[Row] = []
    inputs = []
    counts = Counter(dict.fromkeys(ROW_METRICS, 0))
    for source in sources:
        source_rows, stats = _prepare_input(source, rng, seen, masker)
        rows.extend(source_rows)
        inputs.append(stats)
        counts.update({metric: stats[metric] for metric in ROW_METRICS})
        if stats["filtered_rows"] or stats["sampled_out_rows"] or stats["duplicate_rows"]:
            LOGGER.warning(
                "%s input %s skipped %d filtered, %d sampled-out, and %d duplicate rows",
                split,
                source.name,
                stats["filtered_rows"],
                stats["sampled_out_rows"],
                stats["duplicate_rows"],
            )
    rng.shuffle(rows)
    return rows, {"inputs": inputs, **counts}


def _write_outputs(directory: Path, splits: dict[str, list[Row]], report: Row) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    # Lock the output directory itself so concurrent writers share a stable lock without adding a file.
    lock = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in OUTPUT_FILES:
            if (directory / name).is_dir():
                raise IsADirectoryError(f"Output path is a directory: {directory / name}")
        with TemporaryDirectory(dir=directory, prefix=".mix-sft-") as scratch:
            staging = Path(scratch)
            hashes = {}
            for split, rows in splits.items():
                path = staging / f"{split}.jsonl"
                write_jsonl(path, rows)
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for line in stream:
                        digest.update(line)
                hashes[split] = digest.hexdigest()
            report["sha256"] = hashes
            (staging / REPORT_NAME).write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            for name in OUTPUT_FILES:
                (staging / name).replace(directory / name)
    finally:
        os.close(lock)


def mix_sft(config: Row) -> Row:
    """Combine prepared SFT files and write the two splits and their report.

    Relative paths resolve from the project root. Filters apply before seeded
    sampling and repeats. Exact deduplication, when enabled, applies to the
    final rows within each split, including repeats. The first selected
    occurrence in configuration and source order supplies the metadata.
    The optional mask_think_block input setting uses tokenizer_path to mask
    complete supervised thinking blocks before deduplication.

    Args:
        config: Resolved Hydra settings with output_dir, seed, validation_source,
            train_inputs, and optional deduplicate and tokenizer_path.

    Returns:
        The report written to preparation.json, including source and output hashes.

    Raises:
        ValueError: A setting or input record is invalid, or an output aliases a source.
        OSError: An input or output file cannot be opened or written.
    """
    output = _path(config.get("output_dir"), "output_dir")
    seed = config.get("seed")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    deduplicate = _bool(config.get("deduplicate", False), "deduplicate")
    configured = {
        "train": _train_inputs(config.get("train_inputs")),
        "validation": _validation_inputs(config.get("validation_source")),
    }
    destinations = {(output / name).resolve() for name in OUTPUT_FILES}
    for sources in configured.values():
        for source in sources:
            if source.path in destinations:
                raise ValueError(f"Output aliases an input file: {source.path}")
    tokenizer_path = _path(config.get("tokenizer_path", DEFAULT_TOKENIZER_PATH), "tokenizer_path")
    masker = (
        _ThinkBlockMasker(tokenizer_path) if any(source.mask_think_block for source in configured["train"]) else None
    )
    splits = {}
    stats = {}
    for name, sources in configured.items():
        splits[name], stats[name] = _prepare_split(sources, seed, name, deduplicate=deduplicate, masker=masker)
    report = {
        "config": config,
        "deduplicate": deduplicate,
        "tokenizer_path": str(tokenizer_path),
        "masked_think_blocks": sum(split["masked_think_blocks"] for split in stats.values()),
        "splits": stats,
    }
    _write_outputs(output, splits, report)
    LOGGER.info("Mixed %d train and %d validation rows in %s", len(splits["train"]), len(splits["validation"]), output)
    return report


def main() -> None:
    """Read a Hydra YAML configuration and write the prepared SFT mix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Hydra YAML settings")
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="Override a Hydra setting")
    args = parser.parse_intermixed_args()
    configure_logging()
    mix_sft(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
