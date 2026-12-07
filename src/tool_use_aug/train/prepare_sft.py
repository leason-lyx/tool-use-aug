"""Prepare first-decision SFT examples, split by unique query, exclude BFCL overlaps."""

import argparse
import ast
import hashlib
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

import jsonschema

from tool_use_aug.logging import configure_logging
from tool_use_aug.train.sft_common import (
    DEFAULT_SFT_CONFIG,
    IGNORE_LABEL,
    Row,
    config_arguments,
    load_config,
    make_prompt,
    read_jsonl,
    write_jsonl,
)

LOGGER = logging.getLogger(__name__)


def normalize(text: str) -> str:
    """Return the case-folded word sequence used for duplicate detection.

    Args:
        text: Candidate user query.
    """
    return " ".join(re.findall(r"\w+", text.casefold()))


def grams(text: str, length: int) -> set[str]:
    """Return contiguous word spans for checking benchmark overlap.

    Args:
        text: User query.
        length: Number of words in each span.
    """
    words = normalize(text).split()
    return {" ".join(words[i : i + length]) for i in range(len(words) - length + 1)}


def parse_example(row: Row) -> tuple[str, list[Row], str, str]:
    """Extract the first tool decision from a Glaive conversation.

    Args:
        row: Original Glaive record with system and chat text.

    Returns:
        User query, tools, assistant target, and decision kind.

    Raises:
        ValueError: The conversation has no unambiguous tool decision.
        jsonschema.ValidationError: The selected tool arguments violate its schema.
    """
    system = row["system"]
    if "{" not in system:
        raise ValueError("no_tools")
    source = system[system.index("{") :].strip()
    tools = []
    decoder = json.JSONDecoder()
    while source:
        tool, end = decoder.raw_decode(source)
        assert isinstance(tool, dict) and "name" in tool and "parameters" in tool
        tools.append(tool)
        source = source[end:].strip()
    match = re.match(r"^USER:\s*(.*?)\n+ASSISTANT:\s*(.*?)\s*<\|endoftext\|>", row["chat"], re.S)
    if not match:
        raise ValueError("invalid_first_turn")
    query, reply = (part.strip() for part in match.groups())
    # Glaive sometimes emits prose and a call in consecutive assistant messages
    # before a tool response. Treat those as one decision, not a no-call label.
    remainder = row["chat"][match.end() :].lstrip()
    continuations = [reply]
    while remainder.startswith("ASSISTANT:"):
        next_reply = re.match(r"ASSISTANT:\s*(.*?)\s*<\|endoftext\|>", remainder, re.S)
        if not next_reply:
            raise ValueError("invalid_assistant_continuation")
        continuations.append(next_reply[1].strip())
        remainder = remainder[next_reply.end() :].lstrip()
    call_replies = [text for text in continuations if "<functioncall>" in text]
    if len(call_replies) > 1:
        raise ValueError("multiple_call_continuations")
    if call_replies:
        reply = call_replies[0]
    if not query or not reply:
        raise ValueError("empty")
    kind = "no_call"
    if "<functioncall>" in reply:
        # Only retain unambiguous first decisions, without mixing prose and calls.
        if not reply.startswith("<functioncall>"):
            raise ValueError("mixed_prose_call")
        raw = reply.removeprefix("<functioncall>").strip()
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            call = ast.literal_eval(raw)
        if isinstance(call["arguments"], str):
            call["arguments"] = json.loads(call["arguments"])
        assert isinstance(call["arguments"], dict)
        candidates = {tool["name"]: tool for tool in tools}
        if call["name"] not in candidates:
            raise ValueError("unknown_function")
        schema = candidates[call["name"]]["parameters"]
        if set(call["arguments"]) - set(schema.get("properties", {})):
            raise ValueError("unknown_argument")
        if set(schema.get("required", [])) - set(call["arguments"]):
            raise ValueError("missing_required")
        jsonschema.validate(call["arguments"], schema)
        reply = (
            "<tool_call>\n"
            + json.dumps({"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False)
            + "\n</tool_call>"
        )
        kind = "call"
    elif any(marker in reply for marker in ["FUNCTION RESPONSE:", "USER:", "ASSISTANT:", "<tool_call>"]):
        raise ValueError("invalid_response")
    elif "?" not in reply and not re.search(r"\b(sorry|cannot|can't|unable|don't have|do not have)\b", reply, re.I):
        raise ValueError("ambiguous_no_call_preamble")
    return query, tools, reply, kind


def main() -> None:
    """Prepare the base LoRA train/validation split."""
    parser = argparse.ArgumentParser(description=__doc__)
    config_arguments(parser, DEFAULT_SFT_CONFIG)
    args = parser.parse_intermixed_args()
    configure_logging()
    cfg = load_config(args.config, args.overrides)
    if cfg["thinking"] is not False:
        raise ValueError("prepare_sft for Glaive first-turn data requires thinking=false")
    from transformers import AutoTokenizer

    overlap_words = int(cfg.get("overlap_ngram_words", 13))
    progress_interval = int(cfg.get("progress_interval", 20000))
    rng = random.Random(cfg["seed"])
    root = Path(cfg["prepared_dir"])
    root.mkdir(parents=True, exist_ok=True)
    bfcl = Path(cfg["bfcl_data"])
    eval_queries: set[str] = set()
    eval_grams: set[str] = set()
    for path in bfcl.glob("BFCL_v4_*.json"):
        if path.name == "BFCL_v4_format_sensitivity.json":
            continue
        for row in read_jsonl(path):
            for turn in row.get("question", []):
                for message in turn:
                    if (
                        isinstance(message, dict)
                        and message.get("role") == "user"
                        and isinstance(message.get("content"), str)
                    ):
                        eval_queries.add(normalize(message["content"]))
                        eval_grams.update(grams(message["content"], overlap_words))
    raw = json.loads(Path(cfg["raw_training_data"]).read_text())
    stats = Counter()
    pools: dict[str, list[Row]] = {"call": [], "no_call": []}
    seen: set[str] = set()
    for index, row in enumerate(raw):
        if index % progress_interval == 0:
            LOGGER.info("Parsing %d/%d", index, len(raw))
        try:
            query, tools, reply, kind = parse_example(row)
        except (
            AssertionError,
            KeyError,
            SyntaxError,
            TypeError,
            ValueError,
            jsonschema.SchemaError,
            jsonschema.ValidationError,
        ) as error:
            reason = str(error).splitlines()
            stats["filtered:" + (reason[0][:90] if reason else type(error).__name__)] += 1
            continue
        key = normalize(query)
        if key in eval_queries or grams(query, overlap_words) & eval_grams:
            stats[f"bfcl_exact_or_{overlap_words}gram_overlap"] += 1
            continue
        if key in seen:
            stats["duplicate_query"] += 1
            continue
        seen.add(key)
        pools[kind].append({"source_id": index, "query": query, "tools": tools, "target": reply, "kind": kind})
    rejected = sum(count for reason, count in stats.items() if reason.startswith("filtered:"))
    if rejected:
        LOGGER.warning("Filtered %d invalid or ambiguous records. See preparation.json for counts by reason.", rejected)
    LOGGER.info("Eligible pools: %s", {key: len(value) for key, value in pools.items()})
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True)
    splits: dict[str, list[Row]] = {"train": [], "validation": []}
    for kind, pool in pools.items():
        rng.shuffle(pool)
        fraction = cfg["call_fraction"] if kind == "call" else 1 - cfg["call_fraction"]
        needs = {name: round(cfg[name + "_size"] * fraction) for name in splits}
        for row in pool:
            prompt = make_prompt([{"role": "user", "content": row["query"]}], row["tools"])
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            target = tokenizer.encode(row["target"] + "<|im_end|>", add_special_tokens=False)
            if len(prefix) + len(target) > cfg["max_length"]:
                stats["overlength"] += 1
                continue
            split = next((name for name in splits if needs[name] > 0), None)
            if split is None:
                break
            needs[split] -= 1
            row.update(input_ids=prefix + target, labels=[IGNORE_LABEL] * len(prefix) + target)
            splits[split].append(row)
        assert not any(needs.values()), (kind, needs)
    for name, rows in splits.items():
        rng.shuffle(rows)
        write_jsonl(root / f"{name}.jsonl", rows)
    train_queries = {normalize(row["query"]) for row in splits["train"]}
    assert not train_queries & {normalize(row["query"]) for row in splits["validation"]}
    report = {
        "config": cfg,
        "raw_rows": len(raw),
        "filters": dict(stats),
        "eligible_pool": {key: len(value) for key, value in pools.items()},
        "splits": {
            name: {
                "size": len(rows),
                "kinds": dict(Counter(row["kind"] for row in rows)),
                "tokens": sum(len(row["input_ids"]) for row in rows),
            }
            for name, rows in splits.items()
        },
        "dedup_rule": f"Unique normalized first user query across train/validation; exclude exact or shared {overlap_words}-word contiguous overlaps with all BFCL top-level user queries.",
        "sha256": {name: hashlib.sha256((root / f"{name}.jsonl").read_bytes()).hexdigest() for name in splits},
    }
    (root / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("Prepared examples written to %s", root)


if __name__ == "__main__":
    main()
