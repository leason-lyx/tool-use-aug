"""Load the configured BFCL questions and reproduce saved verdicts offline."""

import argparse
import importlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any
from unittest.mock import patch

from tool_use_aug.config import PROJECT_ROOT as ROOT
from tool_use_aug.logging import configure_logging
from tool_use_aug.traceboard.index import connect, read_span, rebuild
from tool_use_aug.traceboard.settings import settings

LOGGER = logging.getLogger(__name__)
DATA_LOCK = Lock()
RULES = {
    "ast": "BFCL 解析函数调用，并按工具、参数及允许值校验。",
    "relevance": "BFCL 检查输出中是否存在可解析的函数调用。",
    "irrelevance": "BFCL 检查输出中是否没有可解析的函数调用。",
    "multi_turn": "BFCL 在模拟工具环境中校验每轮的状态与工具执行结果。",
    "agentic": "BFCL 检查最后一条非工具调用回复是否包含任一可接受答案。",
}


def rule_for(category: str) -> str:
    """Select the BFCL checker's rubric for a category.

    Args:
        category: BFCL category.

    Returns:
        A rubric key in RULES.
    """
    if "multi_turn" in category:
        return "multi_turn"
    if "memory" in category or "web_search" in category:
        return "agentic"
    if "irrelevance" in category:
        return "irrelevance"
    if "relevance" in category:
        return "relevance"
    return "ast"


@lru_cache(maxsize=48)
def dataset_entries(directory: str | None, category: str) -> dict[str, tuple[dict[str, Any], Any]]:
    """Load and cache dataset inputs and expected answers.

    Args:
        directory: An optional BFCL data directory override.
        category: BFCL category, including prerequisite groups.

    Returns:
        Prompts and expected answers indexed by case ID.
    """
    from bfcl_eval import utils

    from tool_use_aug.synth.registry import register_custom_envs

    register_custom_envs()

    group = category.removesuffix("_prereq")
    with DATA_LOCK:
        path = Path(directory) if directory else utils.PROMPT_PATH
        with patch.multiple(
            utils,
            PROMPT_PATH=path,
            POSSIBLE_ANSWER_PATH=path / "possible_answer",
            MULTI_TURN_FUNC_DOC_PATH=path / "multi_turn_func_doc",
            MEMORY_PREREQ_CONVERSATION_PATH=path / "memory_prereq_conversation",
            FORMAT_SENSITIVITY_IDS_PATH=path / f"{utils.VERSION_PREFIX}_format_sensitivity.json",
            load_file=partial(utils.load_file, use_lock=False),
        ):
            if category.endswith("_prereq"):
                prompts = utils.load_dataset_entry(group, include_prereq=True)
                return {entry["id"]: (entry, None) for entry in prompts if utils.is_memory_prereq(entry["id"])}
            prompts = utils.load_dataset_entry(group, include_prereq=False, include_language_specific_hint=False)
            if utils.is_relevance_or_irrelevance(group):
                return {entry["id"]: (entry, None) for entry in prompts}
            try:
                answers = utils.load_ground_truth_entry(group)
            except FileNotFoundError as error:
                LOGGER.warning("Ground truth unavailable for %s: %s", category, error)
                answers = []
    if len(prompts) != len(answers):
        return {entry["id"]: (entry, None) for entry in prompts}
    return {entry["id"]: (entry, answer.get("ground_truth")) for entry, answer in zip(prompts, answers, strict=True)}


def dataset_case(directory: str | None, category: str, case_id: str) -> tuple[dict[str, Any] | None, Any]:
    """Locate the dataset evidence for a run's case.

    Args:
        directory: An optional BFCL data directory override.
        category: BFCL category.
        case_id: Case ID recorded in the run.

    Returns:
        The prompt metadata and ground truth when available.
    """
    try:
        return dataset_entries(directory, category).get(case_id, (None, None))
    except (OSError, ValueError, KeyError) as error:
        LOGGER.warning("Cannot load dataset entry %s/%s: %s", category, case_id, error)
        return None, None


def diagnosis(score: dict[str, Any] | None) -> Any:
    """Extract the message from a BFCL judgment.

    Args:
        score: Stored checker output, if available.

    Returns:
        A checker message or the original error value.
    """
    if not score:
        return None
    error = score.get("error")
    if isinstance(error, dict):
        return error.get("error_message") or error.get("error_type")
    return error


def failed_turn(score: dict[str, Any] | None) -> int | None:
    """Find the turn the checker rejected.

    Args:
        score: Stored checker output, if available.

    Returns:
        The zero-based turn index when it can be determined.
    """
    if not score or not isinstance(error := score.get("error"), dict):
        return None
    message = error.get("error_message")
    if isinstance(message, str) and (matched := re.search(r"\bturn (\d+)\b", message)):
        return int(matched[1])
    details = error.get("details", {})
    execution = error.get("execution_result") or (
        details.get("execution_result") if isinstance(details, dict) else None
    )
    if isinstance(execution, list) and execution:
        return len(execution) - 1
    return None


def replay(
    handler: Any, category: str, case_id: str, model_name: str, result: Any, prompt: dict[str, Any], expected: Any
) -> dict[str, Any]:
    """Collect evidence from the official BFCL checker.

    Args:
        handler: The registered BFCL decoder.
        category: BFCL category to evaluate.
        case_id: The stored evaluation case ID.
        model_name: Name of the registered BFCL model.
        result: Raw model output from the run.
        prompt: Dataset question and simulator metadata.
        expected: The expected checker input.

    Returns:
        The reproduced verdict with parsed calls and checker details.
    """
    from bfcl_eval.eval_checker import eval_runner as official

    kind = rule_for(category)
    actual: dict[str, Any] = {}
    checks = {}

    def ast_checker(functions: Any, calls: Any, acceptable: Any, *args: Any, **kwargs: Any) -> Any:
        actual["parsed_calls"] = calls
        return reference_ast(functions, calls, acceptable, *args, **kwargs)

    def agentic_checker(reply: Any, acceptable: Any) -> Any:
        actual["last_reply"] = reply
        actual["matched_answers"] = [answer for answer in acceptable if reference_agentic(reply, [answer])["valid"]]
        return reference_agentic(reply, acceptable)

    def response_checker(model: Any, reference: Any, turn: int) -> Any:
        verdict = reference_response(model, reference, turn)
        checks[turn] = {
            "turn": turn,
            "state_matches": True,
            "tool_outputs_match": verdict["valid"],
        }
        return verdict

    def multi_turn_checker(calls: Any, expected_calls: Any, *args: Any, **kwargs: Any) -> Any:
        actual["parsed_calls_by_turn"] = calls
        with patch.object(multi_turn_module, "response_checker", response_checker):
            verdict = reference_multi(calls, expected_calls, *args, **kwargs)
        if verdict["valid"]:
            for index, expected_turn in enumerate(expected_calls):
                if not expected_turn:
                    checks[index] = {"turn": index, "expected_calls": 0}
        return verdict

    reference_ast, reference_agentic = official.ast_checker, official.agentic_checker
    reference_multi = official.multi_turn_checker
    multi_turn_module = importlib.import_module(reference_multi.__module__)
    reference_response = multi_turn_module.response_checker
    common = (handler, case_id, result)
    suffix = (deepcopy(prompt), model_name, category)
    if kind in ("relevance", "irrelevance"):
        verdict = official._evaluate_single_relevance_entry(*common, *suffix)
        if verdict["valid"]:
            actual["decodable_tool_call"] = kind == "relevance"
    elif kind == "agentic":
        with patch.object(official, "agentic_checker", agentic_checker):
            verdict = official._evaluate_single_agentic_entry(*common, expected, *suffix)
    elif kind == "multi_turn":
        with patch.object(official, "multi_turn_checker", multi_turn_checker):
            verdict = official._evaluate_single_multi_turn_entry(*common, expected, *suffix)
    else:
        language, return_format = official.Language.PYTHON, official.ReturnFormat.PYTHON
        tag = False
        if official.is_java(category):
            language, return_format = official.Language.JAVA, official.ReturnFormat.JAVA
        elif official.is_js(category):
            language, return_format = (
                official.Language.JAVASCRIPT,
                official.ReturnFormat.JAVASCRIPT,
            )
        elif official.is_format_sensitivity(category):
            variation, tag, *_ = official.parse_prompt_variation_params(case_id.split(":")[1])
            return_format = official.ReturnFormat(variation)
        with patch.object(official, "ast_checker", ast_checker):
            verdict = official._evaluate_single_ast_entry(
                *common,
                expected,
                *suffix,
                language=language,
                return_format=return_format,
                has_tool_call_tag=tag,
            )
    return {
        "passed": verdict["valid"],
        "actual": actual,
        "turn_checks": [checks[index] for index in sorted(checks)],
        "message": diagnosis(verdict),
        "failed_turn": failed_turn(verdict),
    }


def evidence_path(cache: Path, revision: str) -> Path:
    """Resolve the replay database for a source revision.

    Args:
        cache: Dashboard cache directory.
        revision: Fingerprint of the artifacts underlying the index.

    Returns:
        Path to the revision-specific evidence database.
    """
    return cache / f"evidence-{revision}.sqlite3"


def make_evidence(root: Path, cache: Path, run_id: str) -> int:
    """Replay passing cases and atomically publish their evidence.

    Args:
        root: Directory containing evaluation runs.
        cache: Directory holding the index and replay evidence.
        run_id: Indexed run identifier.

    Returns:
        The count of missing or mismatched verdicts.

    Raises:
        ValueError: The run does not exist or has no confirmed passing traces.
    """
    from bfcl_eval.eval_checker.eval_runner import get_handler

    from tool_use_aug.eval.local_chat import register_local_models
    from tool_use_aug.synth.registry import register_custom_envs

    register_local_models()
    register_custom_envs()

    database = cache / "index.sqlite3"
    rebuild(root, database)
    with connect(database) as connection:
        run = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            raise ValueError(f"Unknown evaluation: {run_id}")
        cases = connection.execute(
            """SELECT * FROM cases WHERE run_id = ? AND verdict = 1 AND inference_kind IS NULL
               ORDER BY category, case_id""",
            (run_id,),
        ).fetchall()
    if not cases:
        raise ValueError("This evaluation has no confirmed successful traces to replay.")

    handler = get_handler(run["model"])
    output = evidence_path(cache, run["revision"])
    failures = []
    with NamedTemporaryFile(dir=cache, prefix="evidence-", suffix=".sqlite3", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with closing(sqlite3.connect(staging)) as connection:
            connection.execute(
                """CREATE TABLE evidence (category TEXT, case_id TEXT, payload TEXT,
                   PRIMARY KEY (category, case_id))"""
            )
            for case in cases:
                category, case_id = case["category"], case["case_id"]
                prompt, expected = dataset_case(run["dataset"], category, case_id)
                if prompt is None or (expected is None and rule_for(category) not in ("relevance", "irrelevance")):
                    LOGGER.warning("Cannot replay %s without its dataset evidence", case_id)
                    failures.append(case_id)
                    continue
                row = read_span(root, case["result_span"])
                try:
                    if row is None:
                        raise ValueError("Missing result record for indexed passing case")
                    proof = replay(
                        handler,
                        category,
                        case_id,
                        run["model"],
                        row["result"],
                        prompt,
                        expected,
                    )
                except Exception as error:
                    LOGGER.warning("Replay failed for %s: %s", case_id, error)
                    failures.append(case_id)
                    continue
                if not proof["passed"]:
                    failures.append(case_id)
                connection.execute(
                    "INSERT INTO evidence VALUES (?, ?, ?)",
                    (
                        category,
                        case_id,
                        json.dumps(proof, ensure_ascii=False, default=str),
                    ),
                )
            connection.commit()
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    LOGGER.info("BFCL replay matched %d/%d passes", len(cases) - len(failures), len(cases))
    if failures:
        LOGGER.warning("Missing or mismatched evidence: %s", ", ".join(failures[:30]))
    return len(failures)


def main() -> None:
    """Reproduce saved passing verdicts from the specified run."""
    configure_logging()
    cfg = settings()
    parser = argparse.ArgumentParser(description="Replay passing cases with the installed BFCL checker.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / cfg["runs"])
    parser.add_argument("--cache", type=Path, default=ROOT / cfg["cache"])
    args = parser.parse_args()
    raise SystemExit(bool(make_evidence(args.runs.resolve(), args.cache.resolve(), args.run)))


if __name__ == "__main__":
    main()
