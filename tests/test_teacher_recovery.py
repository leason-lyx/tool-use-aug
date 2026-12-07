"""Exercise DAgger recovery with real Train simulators and a mocked Teacher endpoint."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from openai.types.chat import ChatCompletion

from tool_use_aug.synth import teacher_recovery as recovery
from tool_use_aug.synth.build_thinking_sft import format_qwen_tool_calls
from tool_use_aug.synth.envs.library_api import LibraryAPI
from tool_use_aug.synth.registry import load_env_func_docs
from tool_use_aug.train.sft_common import IGNORE_LABEL, Row, read_jsonl, write_jsonl

_BASE = "multi_turn_base"
_MISS_FUNC = "multi_turn_miss_func"
_LIBRARY = "LibraryAPI"
_LOGIN: Row = {"name": "library_login", "arguments": {"member_id": "MEM101", "pin": "4821"}}
_BAD_LOGIN: Row = {"name": "library_login", "arguments": {"member_id": "MEM101", "pin": "wrong"}}
_STATUS: Row = {"name": "library_get_login_status", "arguments": {}}
_LOGOUT: Row = {"name": "library_logout", "arguments": {}}
_FIRST_QUERY = "Please open my library account with member card MEM101 and PIN 4821."
_SECOND_QUERY = "Which library account is signed in?"


class _CharTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError("The QwenFC template already contains special tokens")
        return list(map(ord, text))


def _call_string(call: Row) -> str:
    arguments = ", ".join(f"{name}={value!r}" for name, value in call["arguments"].items())
    return f"{call['name']}({arguments})"


def _dataset(
    path: Path,
    questions: list[str | None],
    gold: list[list[Row]],
    *,
    category: str = _BASE,
    holdouts: dict[str, list[str]] | None = None,
    involved: str = _LIBRARY,
) -> str:
    case_id = f"{category}_0"
    name = f"BFCL_v4_{category}.json"
    write_jsonl(
        path / name,
        [
            {
                "id": case_id,
                "question": [[{"role": "user", "content": query}] if query is not None else [] for query in questions],
                "involved_classes": [involved],
                "initial_config": {involved: {}},
                "missed_function": holdouts or {},
            }
        ],
    )
    write_jsonl(
        path / "possible_answer" / name,
        [{"id": case_id, "ground_truth": [[_call_string(call) for call in turn] for turn in gold]}],
    )
    write_jsonl(path / "multi_turn_func_doc/library_api.json", load_env_func_docs(_LIBRARY))
    return case_id


def _library() -> LibraryAPI:
    instance = LibraryAPI()
    instance._load_scenario({})
    return instance


def _snapshot(instance: LibraryAPI) -> list[Row]:
    state = {key: deepcopy(value) for key, value in vars(instance).items() if not key.startswith("_")}
    return [{"role": "state_info", "class_name": _LIBRARY, "content": state}]


def _outputs(instance: LibraryAPI, calls: list[Row]) -> list[str]:
    return [json.dumps(getattr(instance, call["name"])(**call["arguments"])) for call in calls]


def _tool_calls(calls: list[Row]) -> list[Row]:
    return [
        {
            "id": f"test_call_{index}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
        }
        for index, call in enumerate(calls)
    ]


def _student_step(
    instance: LibraryAPI, calls: list[Row], reasoning: str = "Try the recorded Student action."
) -> list[Row]:
    return [
        {"role": "inference_input", "content": {"formatted_prompt": "Recorded Student prompt"}},
        {"role": "assistant", "content": format_qwen_tool_calls(calls), "reasoning_content": reasoning},
        *({"role": "tool", "content": output} for output in _outputs(instance, calls)),
    ]


def _student_final(content: str = "I still need to sign in.") -> list[Row]:
    return [{"role": "assistant", "content": content, "reasoning_content": "No login yet."}]


def _teacher_step(instance: LibraryAPI, calls: list[Row], content: str = "") -> list[Row]:
    return [
        {
            "role": "inference_input",
            "content": {
                "request": {"messages": [{"role": "user", "content": "A large saved original prompt"}]},
                "response": {
                    "finish_reason": "tool_calls" if calls else "stop",
                    "message": {
                        "reasoning_content": "Past thinking.",
                        "content": content,
                        "tool_calls": _tool_calls(calls),
                    },
                },
            },
        },
        *({"role": "tool", "content": output} for output in _outputs(instance, calls)),
    ]


def _turn(query: str, *steps: list[Row]) -> Row:
    return {
        "begin_of_turn_query": [{"role": "user", "content": query}],
        **{f"step_{index}": step for index, step in enumerate(steps)},
    }


def _write_run(
    path: Path,
    dataset: Path,
    case_id: str,
    log: list[Row | list[Row]],
    *,
    teacher: bool = False,
    passed: bool = True,
) -> None:
    model_name = "Qwen/Qwen3.8-27B-FC" if teacher else recovery.STUDENT_BFCL_NAME
    category = case_id.rsplit("_", 1)[0]
    model = Path(model_name.replace("/", "_")) / "multi_turn"
    path.mkdir(parents=True)
    (path / "config.resolved.json").write_text(
        json.dumps({"model": {"bfcl_name": model_name}, "dataset": {"directory": str(dataset)}}), encoding="utf-8"
    )
    write_jsonl(path / "result" / model / f"BFCL_v4_{category}_result.json", [{"id": case_id, "inference_log": log}])
    if teacher:
        score = [{"total_count": 1, "correct_count": int(passed)}]
        if not passed:
            score.append({"id": case_id})
        write_jsonl(path / "score" / model / f"BFCL_v4_{category}_score.json", score)


def _completion(
    calls: list[Row] | None = None,
    *,
    reasoning: str = "Determine how to correct the Student action.",
    content: str = "The requested action is complete.",
    finish: str | None = None,
) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "fixture",
            "created": 0,
            "object": "chat.completion",
            "model": "teacher",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish or ("tool_calls" if calls else "stop"),
                    "message": {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": None if calls else content,
                        "tool_calls": _tool_calls(calls or []),
                    },
                }
            ],
        }
    )


class TeacherRecoveryTests(unittest.TestCase):
    """Validate provenance, BFCL execution, and masked prompt alignment."""

    def setUp(self) -> None:
        """Create isolated BFCL artifacts and a nonempty official-overlap index."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "train"
        self.student = self.root / "student"
        self.settings = recovery.RecoverySettings(model_path="teacher", threads=1, overlap_words=3)
        official = patch.object(
            recovery,
            "load_official_bfcl_queries",
            return_value=({"official benchmark question"}, {"verbatim official fragment"}),
        )
        official.start()
        self.addCleanup(official.stop)

    def _client(self, *responses: ChatCompletion) -> Mock:
        client = Mock()
        client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id=self.settings.model_path)])
        client.chat.completions.create.side_effect = list(responses)
        return client

    def _single_turn(self, gold: list[Row], *student_batches: list[Row]) -> list[Row | list[Row]]:
        case_id = _dataset(self.dataset, [_FIRST_QUERY], [gold])
        instance = _library()
        log: list[Row | list[Row]] = [
            _snapshot(instance),
            _turn(_FIRST_QUERY, *(_student_step(instance, calls) for calls in student_batches)),
        ]
        _write_run(self.student, self.dataset, case_id, log)
        return log

    def _generate(
        self, client: Mock, *, teachers: tuple[Path, ...] = (), settings: recovery.RecoverySettings | None = None
    ) -> tuple[list[Row], Row]:
        return recovery.generate_recovery_rows(
            self.dataset,
            [self.student],
            client,
            _CharTokenizer(),
            teacher_runs=teachers,
            settings=settings or self.settings,
        )

    def test_end_to_end_replays_and_masks_real_library_failure(self) -> None:
        """Verify simulator error recovery, exact Qwen prefixes, and deduplication."""
        log = self._single_turn([_LOGIN], [_STATUS], [_BAD_LOGIN])
        copy = self.root / "student-copy"
        _write_run(copy, self.dataset, f"{_BASE}_0", log)
        client = self._client(
            _completion([_LOGIN], reasoning="Correct the PIN from the user."),
            _completion(reasoning="Confirm the successful login."),
        )
        rows, report = recovery.generate_recovery_rows(
            self.dataset, [self.student, copy], client, _CharTokenizer(), settings=self.settings
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["source_run"], row["source_kind"], row["turn_index"]), ("student", "dagger_recovery", 0))
        self.assertEqual(
            (row["num_steps"], row["tool_error_count"], row["turn_tool_errors"], row["error_steps_masked"]),
            (4, 1, 1, 1),
        )
        self.assertTrue(row["has_tool_call"])
        self.assertTrue(row["has_self_correction"])
        self.assertEqual(row["think_weight"], 0.25)
        self.assertEqual((report["harvested_triggers"], report["attempted"], report["recovered_verified"]), (1, 1, 1))
        self.assertEqual(report["dropped_reasons"], {"duplicate_trigger": 1})
        self.assertEqual(report["per_env"][_LIBRARY]["recovery_rate"], 1.0)

        expected_history: list[Row] = [{"role": "user", "content": _FIRST_QUERY}]
        instance = _library()
        for action, reasoning in (
            (_STATUS, "Try the recorded Student action."),
            (_BAD_LOGIN, "Try the recorded Student action."),
            (_LOGIN, "Correct the PIN from the user."),
        ):
            expected_history.extend(
                [
                    {"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [action]},
                    {"role": "tool", "content": _outputs(instance, [action])[0]},
                ]
            )
        from bfcl_eval import utils as bfcl_utils

        with patch.multiple(
            bfcl_utils, PROMPT_PATH=self.dataset, MULTI_TURN_FUNC_DOC_PATH=self.dataset / "multi_turn_func_doc"
        ):
            funcs = bfcl_utils.load_dataset_entry(_BASE)[0]["function"]
        formatter = cast(QwenFCHandler, None)
        teacher_prefix = QwenFCHandler._format_prompt(formatter, expected_history[:-2], funcs)
        reply_prefix = QwenFCHandler._format_prompt(formatter, expected_history, funcs)
        text = "".join(map(chr, row["input_ids"]))
        self.assertTrue(text.startswith(teacher_prefix + "<think>\nCorrect the PIN from the user."))
        self.assertTrue(text.startswith(reply_prefix + "<think>\nConfirm the successful login."))
        self.assertEqual(row["labels"][: len(teacher_prefix)], [IGNORE_LABEL] * len(teacher_prefix))
        self.assertEqual(row["think_mask"][: len(teacher_prefix)], [0] * len(teacher_prefix))
        trained = "".join(chr(token) for token in row["labels"] if token != IGNORE_LABEL)
        self.assertNotIn("wrong", trained)
        self.assertIn(format_qwen_tool_calls([_LOGIN]), trained)
        self.assertIn("The requested action is complete.", trained)

        request = client.chat.completions.create.call_args_list[0].kwargs
        self.assertEqual(request["model"], "teacher")
        self.assertEqual(request["temperature"], 0.001)
        self.assertEqual(request["max_tokens"], 4096)
        self.assertEqual(
            request["extra_body"], {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}}
        )
        failed_call, error_result = request["messages"][-2:]
        self.assertEqual(failed_call["tool_calls"][0]["id"], error_result["tool_call_id"])
        self.assertEqual(json.loads(failed_call["tool_calls"][0]["function"]["arguments"]), _BAD_LOGIN["arguments"])
        self.assertEqual(json.loads(error_result["content"]), {"error": "Invalid member ID or PIN."})
        next_requests = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        self.assertEqual(json.loads(next_requests[-1]["content"])["logged_in"], True)

    def test_rejects_mutating_failed_batches_without_contacting_teacher(self) -> None:
        """Discard errors whose earlier successful sibling already changed simulator state."""
        self._single_turn([_LOGIN], [_LOGIN, _BAD_LOGIN])
        client = self._client()
        rows, report = self._generate(client)
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped_reasons"], {"student_mutated_state": 1})
        self.assertEqual(report["attempted"], 0)
        self.assertFalse(client.mock_calls)

    def test_later_turn_uses_aligned_student_history_without_prior_thinking(self) -> None:
        """Reuse the recorded Student prefix when its target-start snapshot matches gold."""
        case_id = _dataset(self.dataset, [_FIRST_QUERY, _SECOND_QUERY], [[_LOGIN], [_STATUS]])
        student = _library()
        prior_reply = "  I still need to sign in.  "
        log = [
            _snapshot(student),
            _turn(_FIRST_QUERY, _student_step(student, [_LOGIN]), _student_final(prior_reply)),
            _snapshot(student),
            _turn(_SECOND_QUERY, _student_step(student, [_BAD_LOGIN])),
        ]
        _write_run(self.student, self.dataset, case_id, log)
        client = self._client(_completion([_STATUS]), _completion())
        rows, _ = self._generate(client)
        self.assertEqual(rows[0]["turn_index"], 1)
        request = client.chat.completions.create.call_args_list[0].kwargs["messages"]
        prior = request[:4]
        self.assertEqual([message["role"] for message in prior], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(prior[-1]["content"], prior_reply)
        self.assertIn(prior_reply + "<|im_end|>", "".join(map(chr, rows[0]["input_ids"])))
        self.assertTrue(all("reasoning_content" not in message for message in prior))
        self.assertIn("reasoning_content", request[-2])

    def test_requires_aligned_history_or_passing_teacher_fallback(self) -> None:
        """Use a passing Teacher prefix when the Student diverged before the target turn."""
        case_id = _dataset(self.dataset, [_FIRST_QUERY, _SECOND_QUERY], [[_LOGIN], [_STATUS]])
        student = _library()
        student_log = [
            _snapshot(student),
            _turn(_FIRST_QUERY, _student_final()),
            _snapshot(student),
            _turn(_SECOND_QUERY, _student_step(student, [_BAD_LOGIN])),
        ]
        _write_run(self.student, self.dataset, case_id, student_log)

        teacher = _library()
        teacher_log = [
            _snapshot(teacher),
            _turn(_FIRST_QUERY, _teacher_step(teacher, [_LOGIN]), _teacher_step(teacher, [], "Prior Teacher reply.")),
            _snapshot(teacher),
            _turn(_SECOND_QUERY, _teacher_step(teacher, [_STATUS]), _teacher_step(teacher, [], "Final Teacher reply.")),
        ]
        failing = self.root / "teacher-failing"
        _write_run(failing, self.dataset, case_id, teacher_log, teacher=True, passed=False)
        client = self._client()
        rows, report = self._generate(client, teachers=(failing,))
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped_reasons"], {"no_state_aligned_history": 1})
        self.assertFalse(client.mock_calls)

        passing = self.root / "teacher-passing"
        _write_run(passing, self.dataset, case_id, teacher_log, teacher=True)
        client = self._client(_completion([_STATUS]), _completion())
        rows, report = self._generate(client, teachers=(passing,))
        self.assertEqual(rows[0]["turn_index"], 1)
        self.assertEqual(report["recovered_verified"], 1)
        messages = client.chat.completions.create.call_args_list[0].kwargs["messages"]
        self.assertTrue(any(message["content"] == "Prior Teacher reply." for message in messages))
        self.assertTrue(all(message.get("content") != "Final Teacher reply." for message in messages))

    def test_live_verification_rejects_state_response_and_generation_failures(self) -> None:
        """Reject recovery that fails execution, finishing, state, or response validation."""
        self._single_turn([_STATUS], [_BAD_LOGIN])
        scenarios = {
            "response_mismatch": (_completion(),),
            "state_mismatch": (_completion([_LOGIN]), _completion()),
            "teacher_tool_error": (_completion([_BAD_LOGIN]),),
            "teacher_repeated_no_progress_batch": (_completion([_STATUS]), _completion([_STATUS])),
            "teacher_truncated_length": (_completion(finish="length"),),
            "teacher_missing_thinking": (_completion(reasoning=""),),
            "teacher_unclosed_think": (_completion(reasoning="<think>unfinished"),),
            "unavailable_tool_call": (_completion([{"name": "open", "arguments": {}}]),),
            "official_bfcl_overlap": (_completion(reasoning="This is a verbatim official fragment here."),),
        }
        for reason, responses in scenarios.items():
            with self.subTest(reason=reason):
                rows, report = self._generate(self._client(*responses))
                self.assertEqual(rows, [])
                self.assertEqual((report["attempted"], report["recovered_verified"]), (1, 0))
                self.assertEqual(report["dropped_reasons"], {reason: 1})
        rows, report = self._generate(self._client(_completion([_LOGIN]), _completion([_LOGIN])))
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped_reasons"], {"teacher_repeated_no_progress_batch": 1})
        settings = replace(self.settings, max_recovery_steps=1)
        rows, report = self._generate(self._client(_completion([_STATUS])), settings=settings)
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped_reasons"], {"teacher_step_limit": 1})

    def test_empty_gt_and_unrevealed_tools_are_excluded(self) -> None:
        """Skip blocked turns and prevent Teacher access to a tool before its reveal."""
        blocked = "Wait if the library login tool has not been released yet."
        case_id = _dataset(
            self.dataset,
            [_SECOND_QUERY, blocked, None],
            [[_STATUS], [], [_LOGIN]],
            category=_MISS_FUNC,
            holdouts={"2": [_LOGIN["name"]]},
        )
        student = _library()
        log = [
            _snapshot(student),
            _turn(_SECOND_QUERY, _student_step(student, [_LOGOUT]), _student_final()),
            _snapshot(student),
            _turn(blocked, _student_step(student, [_BAD_LOGIN])),
        ]
        _write_run(self.student, self.dataset, case_id, log)
        client = self._client(_completion([_LOGIN]))
        rows, report = self._generate(client)
        self.assertEqual(rows, [])
        self.assertEqual(report["dropped_reasons"], {"empty_ground_truth": 1, "unavailable_tool_call": 1})
        tools = client.chat.completions.create.call_args.kwargs["tools"]
        self.assertNotIn(_LOGIN["name"], {entry["function"]["name"] for entry in tools})

    def test_rejects_official_overlap_dev_cases_and_cross_split_run(self) -> None:
        """Fail provenance and leakage checks before making a request."""
        client = self._client()
        self._single_turn([_LOGIN], [_BAD_LOGIN])
        _dataset(self.dataset, ["Official benchmark question!"], [[_LOGIN]])
        with self.assertRaisesRegex(ValueError, "official_bfcl_overlap"):
            self._generate(client)

        _dataset(self.dataset, [_FIRST_QUERY], [[_LOGIN]], involved="WarehouseAPI")
        with self.assertRaisesRegex(ValueError, "outside the registered Train split"):
            self._generate(client)

        _dataset(self.dataset, [_FIRST_QUERY], [[_LOGIN]])
        config = self.student / "config.resolved.json"
        data = json.loads(config.read_text())
        data["dataset"]["directory"] = str(self.root / "dev")
        config.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not linked to the selected Train dataset"):
            self._generate(client)
        self.assertFalse(client.mock_calls)

    def test_length_limit_and_unmasked_option(self) -> None:
        """Track verified overlength trajectories and allow explicit Student error supervision."""
        self._single_turn([_LOGIN], [_BAD_LOGIN])
        rows, report = self._generate(
            self._client(_completion([_LOGIN]), _completion()), settings=replace(self.settings, max_length=10)
        )
        self.assertEqual(rows, [])
        self.assertEqual((report["recovered_verified"], report["emitted_rows"]), (1, 0))
        self.assertEqual(report["dropped_reasons"], {"overlength": 1})

        rows, _ = self._generate(
            self._client(_completion([_LOGIN]), _completion()), settings=replace(self.settings, mask_error_steps=False)
        )
        self.assertEqual(rows[0]["error_steps_masked"], 0)
        self.assertIn(
            format_qwen_tool_calls([_BAD_LOGIN]), "".join(chr(x) for x in rows[0]["labels"] if x != IGNORE_LABEL)
        )

    def test_cli_writes_rows_and_summary_through_loopback_client(self) -> None:
        """Exercise CLI options, local tokenizer loading, and both output files."""
        self._single_turn([_LOGIN], [_BAD_LOGIN])
        output, report = self.root / "artifacts/rows.jsonl", self.root / "artifacts/report.json"
        model_path = self.root / "teacher"
        client = self._client(_completion([_LOGIN]), _completion())
        client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id=str(model_path))])
        argv = [
            "teacher_recovery",
            "--dataset-dir",
            str(self.dataset),
            "--student-runs",
            str(self.student),
            "--output-path",
            str(output),
            "--report-path",
            str(report),
            "--model-path",
            str(model_path),
            "--port",
            "18007",
            "--threads",
            "1",
            "--mask-error-steps",
            "true",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(recovery, "configure_logging"),
            patch("openai.OpenAI") as openai,
            patch("transformers.AutoTokenizer.from_pretrained", return_value=_CharTokenizer()) as tokenizer,
        ):
            openai.return_value.__enter__.return_value = client
            recovery.main()
        self.assertEqual(openai.call_args.kwargs["base_url"], "http://127.0.0.1:18007/v1")
        self.assertTrue(tokenizer.call_args.kwargs["local_files_only"])
        self.assertEqual(read_jsonl(output)[0]["source_kind"], "dagger_recovery")
        self.assertEqual(json.loads(report.read_text())["emitted_rows"], 1)


if __name__ == "__main__":
    unittest.main()
