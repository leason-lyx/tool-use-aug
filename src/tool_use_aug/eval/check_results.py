"""Validate BFCL result IDs and classify failures alongside the native scores."""

import argparse
import json
import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tool_use_aug.logging import configure_logging

LOGGER = logging.getLogger(__name__)


def load_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Read nonempty records in a JSON Lines file.

    Args:
        path: JSON Lines source.

    Yields:
        One-based source line and its decoded object.
    """
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                yield number, json.loads(line)


def describe_inference_error(
    row: dict[str, Any], category: str, path: Path, line: int, *, scored: bool
) -> dict[str, Any]:
    """Classify an inference exception and retain its source location.

    Args:
        row: BFCL result record containing the exception.
        category: Official case category.
        path: Result file path relative to the run directory.
        line: One-based source line.
        scored: Whether BFCL scores this case.

    Returns:
        Exception classification, matching details, and source location.
    """
    traceback = str(row.get("traceback") or "").rstrip()
    exception = traceback.splitlines()[-1] if traceback else ""
    message = str(row.get("result", exception))
    details = {}
    problem = message.lower()
    if "context length" in problem or "context_length_exceeded" in problem:
        kind = "context_length_exceeded"
        lengths = re.search(r"input \((\d+) tokens\).*context length \((\d+) tokens\)", message)
        if lengths:
            details = {"input_tokens": int(lengths[1]), "context_limit": int(lengths[2])}
    elif "qwen_fc.py" in traceback and exception in ("KeyError: 'arguments'", "KeyError: 'name'"):
        kind = "malformed_tool_call"
        details = {"missing_field": exception.split("'")[1]}
    elif "out of memory" in problem or "OutOfMemoryError" in exception:
        kind = "out_of_memory"
    elif "timeout" in problem or "timed out" in problem or "Timeout" in exception:
        kind = "timeout"
    elif "APIConnectionError" in exception or "ConnectionError" in exception:
        kind = "connection_error"
    elif status := re.search(r"Error code: (\d{3})\b", message):
        kind = "rate_limit" if status[1] == "429" else "http_error"
        details = {"http_status": int(status[1])}
    else:
        kind = "other_inference_error"
    return {
        "id": row["id"],
        "category": category,
        "scored": scored,
        "kind": kind,
        "message": message,
        "exception": exception,
        "source_file": str(path),
        "source_line": line,
        **details,
    }


def check_results(run: Path, model: str, manifest: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Verify result IDs against the manifest and collect inference errors.

    Args:
        run: Run directory containing raw result files.
        model: Registered BFCL model name.
        manifest: Expected scored cases grouped by category.

    Returns:
        Inference errors in scored cases and memory prerequisites.

    Raises:
        ValueError: A result file has missing, unexpected, or duplicate IDs.
    """
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category, is_memory

    result_dir = run / "result" / model.replace("/", "_")
    errors = []
    for category, selected in manifest.items():
        folder = result_dir / get_directory_structure_by_category(category)
        path = folder / get_file_name_by_category(category, is_result_file=True)
        seen = Counter()
        for line, row in load_jsonl(path):
            seen[row["id"]] += 1
            if "traceback" in row:
                errors.append(describe_inference_error(row, category, path.relative_to(run), line, scored=True))
        if seen != Counter(selected):
            raise ValueError(f"{category}: result IDs differ from the expected set (including duplicates)")
        LOGGER.info("%s: %s responses", category, sum(seen.values()))

        if is_memory(category):
            prereqs = folder / get_file_name_by_category(f"{category}_prereq", is_result_file=True)
            if prereqs.is_file():
                for line, row in load_jsonl(prereqs):
                    if "traceback" in row:
                        errors.append(
                            describe_inference_error(row, category, prereqs.relative_to(run), line, scored=False)
                        )
    if errors:
        by_kind = Counter(error["kind"] for error in errors)
        groups = ", ".join(f"{kind}: {count}" for kind, count in sorted(by_kind.items()))
        LOGGER.warning("Recorded %s inference errors (%s)", len(errors), groups)
    return errors


def write_error_report(
    score_dir: Path, model: str, manifest: dict[str, list[str]], errors: list[dict[str, Any]]
) -> None:
    """Write inference errors alongside the outcomes assigned by BFCL.

    Args:
        score_dir: Directory containing the official score files.
        model: Registered BFCL model name.
        manifest: Expected scored cases grouped by category.
        errors: Inference exceptions to associate with official outcomes.
    """
    from bfcl_eval.utils import get_directory_structure_by_category, get_file_name_by_category

    model_scores = score_dir / model.replace("/", "_")
    bfcl_failure_types = Counter()
    failures = {}
    scored_cases = 0
    for category in manifest:
        path = (
            model_scores
            / get_directory_structure_by_category(category)
            / get_file_name_by_category(category, is_score_file=True)
        )
        rows = load_jsonl(path)
        _, header = next(rows)
        scored_cases += header["total_count"]
        for _, row in rows:
            error = row.get("error")
            nested_type = error.get("error_type") if isinstance(error, dict) else None
            kind = row.get("error_type") or nested_type or "unspecified"
            failures[category, row["id"]] = kind
            bfcl_failure_types[kind] += 1

    for error in errors:
        if error["scored"]:
            failure = failures.get((error["category"], error["id"]))
            error["bfcl_outcome"] = "incorrect" if failure is not None else "correct"
            if failure is not None:
                error["bfcl_error_type"] = failure

    report = {
        "model": model,
        "expected_scoreable_cases": sum(map(len, manifest.values())),
        "bfcl_scored_cases": scored_cases,
        "inference_error_count": len(errors),
        "scoreable_inference_error_count": sum(error["scored"] for error in errors),
        "memory_prerequisite_error_count": sum(not error["scored"] for error in errors),
        "inference_errors_credited_by_bfcl": sum(error.get("bfcl_outcome") == "correct" for error in errors),
        "inference_errors_by_kind": dict(sorted(Counter(error["kind"] for error in errors).items())),
        "inference_errors_by_category": dict(sorted(Counter(error["category"] for error in errors).items())),
        "bfcl_failures_by_type": dict(sorted(bfcl_failure_types.items())),
        "cases": errors,
    }
    path = score_dir / "inference_errors.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if report["inference_errors_credited_by_bfcl"]:
        LOGGER.warning(
            "BFCL credited %s inference errors. See %s.", report["inference_errors_credited_by_bfcl"], path.name
        )


def main() -> None:
    """Check a run with a saved or user-supplied BFCL manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cases-file", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B-FC")
    args = parser.parse_args()
    configure_logging()
    from bfcl_eval.utils import is_memory_prereq

    run = args.run_dir
    cases_file = args.cases_file or run / "test_case_ids_to_generate.json"
    manifest = json.loads(cases_file.read_text())
    score_ids = {key: [case for case in ids if not is_memory_prereq(case)] for key, ids in manifest.items()}
    check_results(run, args.model, score_ids)


if __name__ == "__main__":
    main()
