"""Load the configured BFCL questions and reproduce saved verdicts offline."""

import argparse
import importlib
import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from unittest.mock import patch

from .index import connect, read_span, rebuild


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "analyze/traceboard/.cache"
DATA_LOCK = Lock()
RULES = {
    "ast": "BFCL 解析函数调用，并按工具、参数及允许值校验。",
    "relevance": "BFCL 检查输出中是否存在可解析的函数调用。",
    "irrelevance": "BFCL 检查输出中是否没有可解析的函数调用。",
    "multi_turn": "BFCL 在模拟工具环境中校验每轮的状态与工具执行结果。",
    "agentic": "BFCL 检查最后一条非工具调用回复是否包含任一可接受答案。",
}


def rule_for(category):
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
def dataset_entries(directory, category):
    from bfcl_eval import utils

    group = category.removesuffix("_prereq")
    with DATA_LOCK:
        path = Path(directory) if directory else utils.PROMPT_PATH
        with patch.multiple(
            utils, PROMPT_PATH=path, POSSIBLE_ANSWER_PATH=path / "possible_answer",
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
            except FileNotFoundError:
                answers = []
    if len(prompts) != len(answers):
        return {entry["id"]: (entry, None) for entry in prompts}
    return {entry["id"]: (entry, answer.get("ground_truth")) for entry, answer in zip(prompts, answers)}


def dataset_case(directory, category, case_id):
    try:
        return dataset_entries(directory, category).get(case_id, (None, None))
    except (OSError, ValueError, KeyError):
        return None, None


def diagnosis(score):
    if not score:
        return None
    error = score.get("error")
    if isinstance(error, dict):
        return error.get("error_message") or error.get("error_type")
    return error


def failed_turn(score):
    if not score or not isinstance(error := score.get("error"), dict):
        return None
    message = error.get("error_message")
    if isinstance(message, str) and (matched := re.search(r"\bturn (\d+)\b", message)):
        return int(matched[1])
    details = error.get("details", {})
    execution = error.get("execution_result") or (details.get("execution_result") if isinstance(details, dict) else None)
    if isinstance(execution, list) and execution:
        return len(execution) - 1
    return None


def replay(handler, category, case_id, model_name, result, prompt, expected):
    from bfcl_eval.eval_checker import eval_runner as official

    kind = rule_for(category)
    actual = {}
    checks = {}

    def ast_checker(functions, calls, acceptable, *args, **kwargs):
        actual["parsed_calls"] = calls
        return reference_ast(functions, calls, acceptable, *args, **kwargs)

    def agentic_checker(reply, acceptable):
        actual["last_reply"] = reply
        actual["matched_answers"] = [answer for answer in acceptable if reference_agentic(reply, [answer])["valid"]]
        return reference_agentic(reply, acceptable)

    def response_checker(model, reference, turn):
        verdict = reference_response(model, reference, turn)
        checks[turn] = {
            "turn": turn, "state_matches": True, "tool_outputs_match": verdict["valid"],
        }
        return verdict

    def multi_turn_checker(calls, expected_calls, *args, **kwargs):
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
            language, return_format = official.Language.JAVASCRIPT, official.ReturnFormat.JAVASCRIPT
        elif official.is_format_sensitivity(category):
            variation, tag, *_ = official.parse_prompt_variation_params(case_id.split(":")[1])
            return_format = official.ReturnFormat(variation)
        with patch.object(official, "ast_checker", ast_checker):
            verdict = official._evaluate_single_ast_entry(
                *common, expected, *suffix, language=language, return_format=return_format,
                has_tool_call_tag=tag,
            )
    return {
        "passed": verdict["valid"], "actual": actual,
        "turn_checks": [checks[index] for index in sorted(checks)],
        "message": diagnosis(verdict), "failed_turn": failed_turn(verdict),
    }


def evidence_path(cache, revision):
    return cache / f"evidence-{revision}.sqlite3"


def make_evidence(root, cache, run_id):
    from bfcl_eval.eval_checker.eval_runner import get_handler

    database = cache / "index.sqlite3"
    rebuild(root, database)
    with connect(database) as connection:
        run = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            raise ValueError(f"Unknown evaluation: {run_id}")
        cases = connection.execute(
            """SELECT * FROM cases WHERE run_id = ? AND verdict = 1 AND inference_kind IS NULL
               ORDER BY category, case_id""", (run_id,)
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
                    failures.append(case_id)
                    continue
                row = read_span(root, case["result_span"])
                try:
                    proof = replay(handler, category, case_id, run["model"], row["result"], prompt, expected)
                except Exception as error:
                    print(f"{case_id}: {type(error).__name__}: {error}", flush=True)
                    failures.append(case_id)
                    continue
                if not proof["passed"]:
                    failures.append(case_id)
                connection.execute(
                    "INSERT INTO evidence VALUES (?, ?, ?)",
                    (category, case_id, json.dumps(proof, ensure_ascii=False, default=str)),
                )
            connection.commit()
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"BFCL replay matched {len(cases) - len(failures)}/{len(cases)} passes", flush=True)
    if failures:
        print(f"Missing or mismatched evidence: {', '.join(failures[:30])}", flush=True)
    return len(failures)


def main():
    parser = argparse.ArgumentParser(description="Replay passing cases with the installed BFCL checker.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    raise SystemExit(bool(make_evidence(args.runs.resolve(), args.cache.resolve(), args.run)))


if __name__ == "__main__":
    main()
