"""Unit tests for held-out environments, BFCL registration, and thinking SFT formatting."""

from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path

from tool_use_aug.synth.build_thinking_sft import (
    CaseCandidate,
    StepTrace,
    TurnTrace,
    build_turn_sft_rows,
    extract_turn_traces,
)
from tool_use_aug.synth.envs.box_office_api import BoxOfficeAPI
from tool_use_aug.synth.envs.campus_lab_api import CampusLabAPI
from tool_use_aug.synth.envs.compute_grid_api import ComputeGridAPI
from tool_use_aug.synth.envs.incident_desk_api import IncidentDeskAPI
from tool_use_aug.synth.envs.itinerary_desk_api import ItineraryDeskAPI
from tool_use_aug.synth.envs.lab_rig_api import LabRigAPI
from tool_use_aug.synth.envs.ledger_calc_api import LedgerCalcAPI
from tool_use_aug.synth.envs.project_board_api import ProjectBoardAPI
from tool_use_aug.synth.envs.repo_workspace_api import RepoWorkspaceAPI
from tool_use_aug.synth.envs.team_chat_api import TeamChatAPI
from tool_use_aug.synth.envs.warehouse_api import WarehouseAPI
from tool_use_aug.synth.generate_v3_expand import _make_case as _make_expansion_case
from tool_use_aug.synth.generate_v3_expand import _verify_handoff
from tool_use_aug.synth.generate_v3_obstacle import _make_case, _replay, _score
from tool_use_aug.synth.hard_workflows import BOARD, Scenario
from tool_use_aug.synth.registry import (
    DEV_ENV_NAMES,
    ENV_SPECS,
    OFFICIAL_BFCL_ENV_NAMES,
    TRAIN_ENV_NAMES,
    V1_ENV_NAMES,
    V2_ENV_NAMES,
    V3_EXPAND_ENV_NAMES,
    V3_TRAIN_ENV_NAMES,
    export_func_docs,
    load_env_func_docs,
    register_custom_envs,
    verify_env_contracts,
)
from tool_use_aug.synth.v3_workflows import LEDGER, REPO
from tool_use_aug.train.sft_common import IGNORE_LABEL


class _CharTokenizer:
    """Minimal deterministic tokenizer for verifying exact string alignment and label masks."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(val) for val in ids)


class SynthPipelineTests(unittest.TestCase):
    """Verify held-out environment isolation, BFCL hooks, and Qwen3 thinking template parity."""

    def test_env_contracts_and_split_disjointness(self) -> None:
        verify_env_contracts()
        self.assertFalse(TRAIN_ENV_NAMES & DEV_ENV_NAMES)
        self.assertFalse((TRAIN_ENV_NAMES | DEV_ENV_NAMES) & OFFICIAL_BFCL_ENV_NAMES)
        self.assertEqual(len(TRAIN_ENV_NAMES), 18)
        self.assertEqual(len(V3_TRAIN_ENV_NAMES), 13)
        self.assertFalse(V3_TRAIN_ENV_NAMES & V3_EXPAND_ENV_NAMES)
        self.assertEqual(V3_TRAIN_ENV_NAMES | V3_EXPAND_ENV_NAMES, TRAIN_ENV_NAMES)
        self.assertEqual(len(ENV_SPECS), 22)
        self.assertEqual(len(DEV_ENV_NAMES), 4)
        self.assertEqual(len(V1_ENV_NAMES), 6)
        self.assertEqual(len(V2_ENV_NAMES), 8)
        new_envs = {spec.class_name for spec in ENV_SPECS if spec.introduced_in == 3}
        self.assertEqual(
            new_envs - V3_EXPAND_ENV_NAMES,
            {
                "RepoWorkspaceAPI",
                "LedgerCalcAPI",
                "TeamChatAPI",
                "ItineraryDeskAPI",
                "LabRigAPI",
                "IncidentDeskAPI",
                "ComputeGridAPI",
                "BoxOfficeAPI",
                "CampusLabAPI",
            },
        )
        self.assertEqual(
            V3_EXPAND_ENV_NAMES, {"BioBenchAPI", "ShipDockAPI", "EnergyGridAPI", "MediaStudioAPI", "LegalDocketAPI"}
        )
        self.assertTrue(new_envs >= V3_EXPAND_ENV_NAMES)
        self.assertEqual(new_envs & DEV_ENV_NAMES, {"CampusLabAPI"})
        for env in new_envs:
            with self.subTest(environment=env):
                self.assertIn(len(load_env_func_docs(env)), range(10, 15))
        for env in V3_EXPAND_ENV_NAMES:
            with self.subTest(expansion_environment=env):
                self.assertIn(len(load_env_func_docs(env)), range(10, 14))
        self.assertGreaterEqual(sum(len(load_env_func_docs(env)) for env in TRAIN_ENV_NAMES), 210)
        self.assertIn("ProjectBoardAPI", TRAIN_ENV_NAMES)
        self.assertIn("WarehouseAPI", DEV_ENV_NAMES)

    def test_workspace_paths_stay_inside_virtual_tree(self) -> None:
        """Relative files resolve against the current directory and reject upward traversal."""
        workspace = RepoWorkspaceAPI()
        workspace._load_scenario({})
        self.assertIn("error", workspace.repo_enter("../drafts"))
        self.assertIn("error", workspace.repo_read("notes.txt"))
        workspace.repo_enter("drafts")
        workspace.repo_enter("proofs")
        self.assertEqual(workspace.repo_pwd()["path"], "/drafts/proofs")
        self.assertIn("error", workspace.repo_move("notes.txt", "missing/notes.txt"))
        self.assertIn("east ramp", workspace.repo_read("notes.txt")["text"])
        workspace.repo_move("notes.txt", "../notes.txt")
        self.assertIn("error", workspace.repo_read("notes.txt"))
        self.assertIn("east ramp", workspace.repo_read("../notes.txt")["text"])

    def test_expansion_obstacles_recover_and_pass_receipts_to_a_companion(self) -> None:
        """Replay one atomic failure and a receipt-based board action for each new simulator."""
        register_custom_envs()
        for env in sorted(V3_EXPAND_ENV_NAMES):
            with self.subTest(environment=env):
                item = _make_expansion_case(
                    "base",
                    0,
                    Scenario(7310, "Gannet Wharf", "routing rehearsal", "2034-04-20", 0),
                    (env, BOARD, REPO),
                    obstacle=True,
                    archive_records={},
                )
                docs = {name: load_env_func_docs(name) for name in item.case.environments}
                self.assertEqual(len(item.attempts), 1)
                _verify_handoff(item.case, docs)
                _replay(item, docs, _CharTokenizer())
                _score(item)

    def test_ledger_transfer_freeze_overdraft_and_fx(self) -> None:
        """Failed transfers preserve balances and successful transfers settle at the FX rate."""
        ledger = LedgerCalcAPI()
        ledger._load_scenario({})
        self.assertIn("error", ledger.ledger_transfer("ACC01", "ACC02", 11.0))
        ledger.ledger_unfreeze("ACC01")
        self.assertIn("error", ledger.ledger_transfer("ACC01", "ACC02", 261.0))
        self.assertEqual(ledger.ledger_get_account("ACC01")["balance"], 260.0)
        self.assertEqual(ledger.ledger_transfer("ACC01", "ACC02", 11.0)["credited"], 10.0)
        self.assertEqual(ledger.ledger_get_account("ACC02")["balance"], 100.0)

    def test_obstacle_frozen_transfer_preserves_state_and_scores_after_retry(self) -> None:
        """Replay the authored frozen-account obstacle and score recovery with BFCL."""
        register_custom_envs()
        item = _make_case(
            "base",
            0,
            Scenario(3100, "Osprey Annex", "winter model", "2033-03-08", 0),
            LEDGER,
            BOARD,
            [REPO],
            {},
            second_obstacle=False,
        )
        turn_index, attempt = next(iter(item.attempts.items()))
        gold = item.case.answer_row()["ground_truth"][turn_index]
        self.assertEqual(gold[-1], attempt.call)
        self.assertNotIn(attempt.call, gold[:-1])
        self.assertTrue(gold[-2].startswith("ledger_unfreeze("))
        docs = {env: load_env_func_docs(env) for env in item.case.environments}
        _replay(item, docs, _CharTokenizer())
        _score(item)

    def test_chat_membership_and_pinning_permissions(self) -> None:
        """Posting and pinning require the correct session, membership and role."""
        chat = TeamChatAPI()
        chat._load_scenario({})
        self.assertIn("error", chat.chat_list_channels())
        chat.chat_login("U302", "paper-46")
        self.assertIn("error", chat.chat_post_message("CH301", "Proof ready."))
        chat.chat_join_channel("CH301")
        message_id = chat.chat_post_message("CH301", "Proof ready.")["message_id"]
        self.assertIn("error", chat.chat_pin_message("CH301", message_id))
        chat.chat_login("U301", "cotton-33")
        self.assertTrue(chat.chat_pin_message("CH301", message_id)["pinned"])

    def test_itinerary_hold_confirmation_and_refund(self) -> None:
        """A hold is consumed once and a cancellation refunds only the fare."""
        itinerary = ItineraryDeskAPI()
        itinerary._load_scenario({})
        self.assertIn("error", itinerary.trip_confirm("no-hold", "Teal Wynn"))
        hold = itinerary.trip_hold_seat("RTE101", 1)["hold_id"]
        self.assertEqual(itinerary.trip_quote(hold)["fee"], 4.0)
        booking = itinerary.trip_confirm(hold, "Teal Wynn")["booking_id"]
        self.assertIn("error", itinerary.trip_confirm(hold, "Teal Wynn"))
        self.assertEqual(itinerary.trip_cancel(booking)["refund"], 36.0)
        self.assertIn("error", itinerary.trip_cancel(booking))
        self.assertEqual(itinerary.trip_search_routes("Harbour")["routes"][0]["available"], 5)

    def test_rig_requires_calibration_and_closed_latch(self) -> None:
        """The rig starts only after the full interlock sequence."""
        rig = LabRigAPI()
        rig._load_scenario({})
        rig.rig_power_on("R301")
        self.assertIn("error", rig.rig_calibrate("R301"))
        rig.rig_unlock_latch("R301")
        rig.rig_calibrate("R301")
        self.assertIn("error", rig.rig_start("R301"))
        rig.rig_lock_latch("R301")
        rig.rig_set_mode("R301", "survey")
        self.assertTrue(rig.rig_start("R301")["running"])
        self.assertIn("error", rig.rig_unlock_latch("R301"))
        self.assertFalse(rig.rig_stop("R301")["running"])

    def test_incident_requires_escalation_and_postmortem(self) -> None:
        """A high-severity incident must progress in order before closing."""
        desk = IncidentDeskAPI()
        desk._load_scenario({})
        desk.inc_login("desk", "iris-ops")
        incident = desk.inc_open("Preview outage", "high", "RB101")["incident_id"]
        self.assertIn("error", desk.inc_escalate(incident))
        desk.inc_acknowledge(incident)
        self.assertIn("error", desk.inc_mitigate(incident, "Reopened the display queue."))
        desk.inc_escalate(incident)
        desk.inc_mitigate(incident, "Reopened the display queue.")
        self.assertIn("error", desk.inc_close(incident))
        desk.inc_add_postmortem(incident, "Review the capacity estimate.")
        self.assertEqual(desk.inc_close(incident)["status"], "closed")

    def test_grid_cancellation_releases_quota(self) -> None:
        """A queued job consumes slots until cancelled, after which a submission fits."""
        grid = ComputeGridAPI()
        grid._load_scenario({})
        grid.grid_login("dispatch", "shade-queue")
        self.assertIn("error", grid.grid_submit("GRID31", "Updated preview", 2))
        grid.grid_cancel("JOB701")
        self.assertEqual(grid.grid_submit("GRID31", "Updated preview", 2)["status"], "queued")
        self.assertIn("error", grid.grid_retry("JOB701"))

    def test_box_office_expired_promo_leaves_hold_intact(self) -> None:
        """An expired promo leaves the seats held for a valid fallback purchase."""
        box = BoxOfficeAPI()
        box._load_scenario({})
        box.box_login("P301", "cedar-box")
        hold = box.box_hold_seats("SHOW301", ["A1"])["hold_id"]
        self.assertFalse(box.box_validate_promo("EARLY15")["active"])
        self.assertIn("error", box.box_purchase(hold, "EARLY15"))
        self.assertEqual(box.box_purchase(hold, "FLOOR10")["total"], 28.80)
        self.assertIn("error", box.box_purchase(hold, "FLOOR10"))

    def test_campus_certification_and_exclusive_reservations(self) -> None:
        """Only certified members can reserve, and each bench time has one reservation."""
        campus = CampusLabAPI()
        campus._load_scenario({"members": {"visitor": {"name": "Terry Hale", "pin": "5077", "certifications": []}}})
        campus.lab_login("visitor", "5077")
        self.assertIn("error", campus.lab_reserve("EQ301", "2028-01-12", "09:00"))
        campus._load_scenario({})
        campus.lab_login("BDG301", "7653")
        reservation = campus.lab_reserve("EQ301", "2028-01-12", "09:00")["reservation_id"]
        self.assertIn("error", campus.lab_reserve("EQ301", "2028-01-12", "09:00"))
        campus.lab_cancel(reservation)
        self.assertIn("09:00", campus.lab_availability("EQ301", "2028-01-12")["slots"])

    def test_project_board_issue_lifecycle(self) -> None:
        board = ProjectBoardAPI()
        board._load_scenario({})
        self.assertIn("error", board.board_list_projects())
        self.assertIn("error", board.board_login("missing@board.example", "paper-lantern"))
        self.assertEqual(board.board_login("mira@board.example", "paper-lantern"), {"email": "mira@board.example"})
        issue = board.board_create_issue("PRJ801", "Measure the supports", "Mark the footing locations.")["issue"]
        issue_id = issue["issue_id"]
        self.assertEqual(board.board_search_issues(keyword="supports")["issues"], [issue])
        self.assertIn("error", board.board_archive_issue(issue_id))
        self.assertIn("error", board.board_move_to_sprint(issue_id, "Unknown"))
        board.board_move_to_sprint(issue_id, "Proof")
        board.board_assign_issue(issue_id, "ian@board.example")
        board.board_comment_issue(issue_id, "Measurements recorded.")
        saved = board.board_update_issue(issue_id, "Drawings on file.", "resolved")["issue"]
        self.assertEqual(saved["comments"], [{"author": "mira@board.example", "text": "Measurements recorded."}])
        self.assertEqual(saved["assignee"], "ian@board.example")
        self.assertEqual(board.board_list_sprint("PRJ801", "Proof")["issues"], [saved])
        self.assertTrue(board.board_archive_issue(issue_id)["issue"]["archived"])
        self.assertFalse(board.board_search_issues(keyword="supports")["issues"])
        self.assertTrue(board.board_get_issue(issue_id)["issue"]["archived"])

    def test_warehouse_dispatches_consume_or_release_stock_once(self) -> None:
        warehouse = WarehouseAPI()
        warehouse._load_scenario({})
        self.assertIn("error", warehouse.warehouse_list_zones())
        self.assertIn("error", warehouse.warehouse_login("missing", "iris-dock"))
        self.assertEqual(warehouse.warehouse_login("operator", "iris-dock"), {"operator": "operator"})
        self.assertEqual(warehouse.warehouse_search_skus("pallet", "Bulk")["items"][0]["sku"], "WH801")
        warehouse.warehouse_receive_stock("WH801", "Bulk", 2)
        warehouse.warehouse_transfer_stock("WH801", "Bulk", "Staging", 3)
        reservation = warehouse.warehouse_reserve_stock("WH801", "Staging", 6)["reservation"]["reservation_id"]
        self.assertEqual(warehouse.warehouse_get_stock("WH801", "Staging")["stock"]["available"], 1)
        self.assertIn("error", warehouse.warehouse_transfer_stock("WH801", "Staging", "Bulk", 2))
        self.assertIn("error", warehouse.warehouse_create_dispatch(reservation, "Evening run", " "))
        dispatch = warehouse.warehouse_create_dispatch(reservation, "Evening run", "East ramp")["dispatch"]
        self.assertIn("error", warehouse.warehouse_create_dispatch(reservation, "Duplicate", "East ramp"))
        self.assertEqual(warehouse.warehouse_list_dispatches("Evening run")["dispatches"], [dispatch])
        self.assertEqual(
            warehouse.warehouse_cancel_dispatch(dispatch["dispatch_id"])["dispatch"]["status"], "cancelled"
        )
        self.assertIn("error", warehouse.warehouse_ship_dispatch(dispatch["dispatch_id"]))
        self.assertEqual(warehouse.warehouse_get_stock("WH801", "Staging")["stock"]["available"], 7)
        res = warehouse.warehouse_reserve_stock("WH801", "Staging", 5)["reservation"]["reservation_id"]
        ship = warehouse.warehouse_create_dispatch(res, "Morning run", "West ramp")["dispatch"]["dispatch_id"]
        self.assertEqual(warehouse.warehouse_ship_dispatch(ship)["dispatch"]["status"], "shipped")
        self.assertEqual(warehouse.warehouse_get_stock("WH801", "Staging")["stock"]["on_hand"], 2)
        self.assertIn("error", warehouse.warehouse_ship_dispatch(ship))
        self.assertIn("error", warehouse.warehouse_cancel_dispatch(ship))

    def test_rich_context_profiles_leave_default_replay_intact(self) -> None:
        for spec in ENV_SPECS:
            with self.subTest(environment=spec.class_name):
                env = getattr(importlib.import_module(spec.module_path), spec.class_name)()
                env._load_scenario({})
                ordinary_state = json.dumps(vars(env), sort_keys=True)
                env._load_scenario({"rich_context_records": 3})
                self.assertEqual(json.dumps(vars(env), sort_keys=True), ordinary_state)
                env._load_scenario({}, long_context=True)
                default_context = json.dumps(vars(env), sort_keys=True)
                self.assertNotEqual(default_context, ordinary_state)
                if spec.class_name in V1_ENV_NAMES:
                    self.assertIn(
                        {
                            "CalendarAPI": "EVTLC001",
                            "ClinicAPI": "DOCLC001",
                            "LibraryAPI": "BKLC001",
                            "NoteVaultAPI": "historical_logs",
                            "OrderHubAPI": "SKULC001",
                            "SmartHomeAPI": "SENLC001",
                        }[spec.class_name],
                        default_context,
                    )
                env._load_scenario({"rich_context_records": 3}, long_context=True)
                rich_context = json.dumps(vars(env), sort_keys=True)
                self.assertNotEqual(rich_context, default_context)
                self.assertNotEqual(rich_context, ordinary_state)

    def test_register_and_export_docs(self) -> None:
        from bfcl_eval.constants import executable_backend_config

        register_custom_envs()
        for spec in ENV_SPECS:
            self.assertEqual(executable_backend_config.CLASS_FILE_PATH_MAPPING[spec.class_name], spec.module_path)
            self.assertEqual(
                executable_backend_config.MULTI_TURN_FUNC_DOC_FILE_MAPPING[spec.class_name], spec.doc_filename
            )
        with tempfile.TemporaryDirectory() as tmp:
            doc_dir = export_func_docs(Path(tmp), sorted(TRAIN_ENV_NAMES))
            exported = {path.name for path in doc_dir.glob("*.json")}
            self.assertEqual(len(exported), len(TRAIN_ENV_NAMES))

    def test_build_turn_sft_rows_matches_qwen_fc_template_and_masks_non_assistant(self) -> None:
        tokenizer = _CharTokenizer()
        functions = load_env_func_docs("LibraryAPI")[:3]
        candidate = CaseCandidate(
            run_name="test-run",
            category="multi_turn_base",
            case_id="multi_turn_base_0",
            functions=functions,
            tool_error_count=0,
            total_steps=3,
            total_output_tokens=100,
            turns=[
                TurnTrace(
                    turn_index=0,
                    user_content="Log me in as MEM101 with PIN 4821.",
                    steps=[
                        StepTrace(
                            reasoning="I should authenticate MEM101 using library_login.",
                            content="",
                            tool_calls=[{"name": "library_login", "arguments": {"member_id": "MEM101", "pin": "4821"}}],
                            tool_results=['{"logged_in": true, "member_name": "Elena Park"}'],
                            finish_reason="tool_calls",
                        ),
                        StepTrace(
                            reasoning="Login succeeded for Elena Park, so I can confirm.",
                            content="You are now logged in as Elena Park.",
                            tool_calls=[],
                            tool_results=[],
                            finish_reason="stop",
                        ),
                    ],
                ),
                TurnTrace(
                    turn_index=1,
                    user_content="Please check my login status.",
                    steps=[
                        StepTrace(
                            reasoning="Check current status with library_get_login_status.",
                            content="",
                            tool_calls=[{"name": "library_get_login_status", "arguments": {}}],
                            tool_results=['{"logged_in": true, "member_id": "MEM101"}'],
                            finish_reason="tool_calls",
                        ),
                        StepTrace(
                            reasoning="Status confirms MEM101 is active.",
                            content="You are logged in as MEM101.",
                            tool_calls=[],
                            tool_results=[],
                            finish_reason="stop",
                        ),
                    ],
                ),
            ],
        )

        rows, dropped = build_turn_sft_rows(candidate, tokenizer, max_length=100000)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(rows), 2)

        # Turn 0 trains on both step 0 (tool call) and step 1 (final text) with thinking preserved.
        turn0 = rows[0]
        supervised_0 = tokenizer.decode(
            [tid for tid, lbl in zip(turn0["input_ids"], turn0["labels"], strict=True) if lbl != IGNORE_LABEL]
        )
        self.assertIn(
            "<think>\nI should authenticate MEM101 using library_login.\n</think>\n\n<tool_call>", supervised_0
        )
        self.assertIn(
            "<think>\nLogin succeeded for Elena Park, so I can confirm.\n</think>\n\nYou are now logged in as Elena Park.<|im_end|>",
            supervised_0,
        )
        self.assertNotIn("<tool_response>", supervised_0)

        # Turn 1 prefix omits Turn 0's <think> blocks per QwenFCHandler._format_prompt, while Turn 1 supervises <think>.
        turn1 = rows[1]
        full_1 = tokenizer.decode(turn1["input_ids"])
        self.assertNotIn("I should authenticate MEM101", full_1)
        self.assertIn("<think>\nCheck current status with library_get_login_status.\n</think>", full_1)

    def test_extract_turn_traces_miss_func_uses_prompting_holdout_message(self) -> None:
        holdout_doc = load_env_func_docs("LibraryAPI")[5:6]
        prompt_entry = {
            "id": "multi_turn_miss_func_0",
            "question": [[{"role": "user", "content": "Borrow BK001."}], []],
            "missed_function": {"1": holdout_doc},
        }
        record = {
            "id": "multi_turn_miss_func_0",
            "inference_log": [
                {
                    "begin_of_turn_query": [{"role": "user", "content": "Borrow BK001."}],
                    "step_0": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "No borrow tool is currently available.",
                                        "content": "I do not currently have a borrowing tool.",
                                    },
                                }
                            },
                        }
                    ],
                },
                {
                    "begin_of_turn_query": [
                        {
                            "role": "user",
                            "content": "I have updated some more functions you can choose from. What about now?",
                        }
                    ],
                    "step_0": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Now borrow_book is available.",
                                        "content": "Borrowing now.",
                                        "tool_calls": [
                                            {
                                                "function": {
                                                    "name": "borrow_book",
                                                    "arguments": json.dumps({"book_id": "BK001"}),
                                                }
                                            }
                                        ],
                                    },
                                }
                            },
                        },
                        {"role": "tool", "content": '{"status": "Borrowed", "due_days": 14}'},
                    ],
                    "step_1": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Borrow succeeded.",
                                        "content": "Borrowed BK001 for 14 days.",
                                    },
                                }
                            },
                        }
                    ],
                },
            ],
        }
        turns, err_count = extract_turn_traces(record, prompt_entry, require_thinking=True, max_steps_per_turn=5)
        self.assertEqual(err_count, 0)
        self.assertEqual(len(turns), 2)
        self.assertIn("borrow_book", turns[1].user_content)
        self.assertEqual(turns[1].steps[0].content, "")

    def test_configure_data_updates_bfcl_utils_after_local_chat_import(self) -> None:
        from bfcl_eval import utils as bfcl_utils
        from bfcl_eval.constants import eval_config

        from tool_use_aug.eval.bfcl_cli import configure_data
        from tool_use_aug.eval.local_chat import register_local_models

        original = eval_config.PROMPT_PATH
        try:
            register_local_models()
            with tempfile.TemporaryDirectory() as tmp:
                custom = Path(tmp)
                configure_data(custom)
                self.assertEqual(eval_config.PROMPT_PATH, custom)
                self.assertEqual(bfcl_utils.PROMPT_PATH, custom)
                self.assertEqual(bfcl_utils.MULTI_TURN_FUNC_DOC_PATH, custom / "multi_turn_func_doc")
        finally:
            configure_data(original)

    def test_extract_turn_traces_rejects_premature_mutation_and_unavailable_tool(self) -> None:
        base_prompt = {
            "id": "multi_turn_miss_param_0",
            "function": load_env_func_docs("LibraryAPI")[:3],
            "question": [[{"role": "user", "content": "Do something unclear."}]],
        }
        mutated_record = {
            "id": "multi_turn_miss_param_0",
            "inference_log": [
                [{"role": "state_info", "class_name": "LibraryAPI", "content": {"current_member": None}}],
                {
                    "begin_of_turn_query": [{"role": "user", "content": "Do something unclear."}],
                    "step_0": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Clarifying.",
                                        "content": "Which card?",
                                    },
                                }
                            },
                        }
                    ],
                },
                [{"role": "state_info", "class_name": "LibraryAPI", "content": {"current_member": "MEM101"}}],
            ],
        }
        with self.assertRaisesRegex(ValueError, "premature_state_mutation"):
            extract_turn_traces(
                mutated_record,
                base_prompt,
                ground_truth=[[]],
                require_thinking=True,
                max_steps_per_turn=5,
            )

        hallucinated_record = {
            "id": "multi_turn_miss_param_0",
            "inference_log": [
                {
                    "begin_of_turn_query": [{"role": "user", "content": "Do something."}],
                    "step_0": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Try fake tool.",
                                        "tool_calls": [{"function": {"name": "nonexistent_tool", "arguments": "{}"}}],
                                    },
                                }
                            },
                        },
                        {"role": "tool", "content": "Error during execution: bad"},
                    ],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "unavailable_tool_call"):
            extract_turn_traces(
                hallucinated_record,
                base_prompt,
                ground_truth=[["library_login(member_id='M', pin='1')"]],
                require_thinking=True,
                max_steps_per_turn=5,
            )

    def test_build_turn_sft_rows_handles_identical_parallel_calls(self) -> None:
        tokenizer = _CharTokenizer()
        functions = load_env_func_docs("LibraryAPI")[:3]
        dup_call = {"name": "library_get_login_status", "arguments": {}}
        candidate = CaseCandidate(
            run_name="test-run",
            category="multi_turn_base",
            case_id="multi_turn_base_dup",
            functions=functions,
            tool_error_count=0,
            total_steps=2,
            total_output_tokens=20,
            turns=[
                TurnTrace(
                    turn_index=0,
                    user_content="Check status twice.",
                    steps=[
                        StepTrace(
                            reasoning="Call status.",
                            content="",
                            tool_calls=[dup_call, dup_call],
                            tool_results=['{"logged_in": false}', '{"logged_in": false}'],
                            finish_reason="tool_calls",
                        ),
                        StepTrace(
                            reasoning="Done.",
                            content="Not logged in.",
                            tool_calls=[],
                            tool_results=[],
                            finish_reason="stop",
                        ),
                    ],
                )
            ],
        )
        rows, dropped = build_turn_sft_rows(candidate, tokenizer, max_length=100000)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(len(row["think_mask"]), len(row["input_ids"]))
        masked_chars = "".join(chr(tok) for tok, flag in zip(row["input_ids"], row["think_mask"], strict=True) if flag)
        self.assertEqual(masked_chars, "Call status.\nDone.\n")

    def test_extract_turn_traces_rejects_repeated_no_progress_batch(self) -> None:
        base_prompt = {
            "id": "multi_turn_base_loop",
            "question": [[{"role": "user", "content": "Check status."}]],
            "function": load_env_func_docs("LibraryAPI")[:3],
        }
        step_payload = [
            {
                "role": "inference_input",
                "content": {
                    "response": {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Check status again.",
                            "tool_calls": [{"function": {"name": "library_get_login_status", "arguments": "{}"}}],
                        },
                    }
                },
            },
            {"role": "tool", "content": '{"logged_in": false}'},
        ]
        loop_record = {
            "id": "multi_turn_base_loop",
            "inference_log": [
                {
                    "begin_of_turn_query": [{"role": "user", "content": "Check status."}],
                    "step_0": step_payload,
                    "step_1": step_payload,
                    "step_2": [
                        {
                            "role": "inference_input",
                            "content": {
                                "response": {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "reasoning_content": "Stop.",
                                        "content": "Not logged in.",
                                    },
                                }
                            },
                        }
                    ],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "repeated_no_progress_batch"):
            extract_turn_traces(
                loop_record,
                base_prompt,
                ground_truth=[["library_get_login_status()"]],
                require_thinking=True,
                max_steps_per_turn=5,
            )

    def test_compute_weighted_causal_lm_loss_scales_interior_think_tokens(self) -> None:
        import torch

        from tool_use_aug.train.train_lora import compute_weighted_causal_lm_loss

        logits = torch.tensor(
            [
                [
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [0.0, 4.0],
                    [0.0, 0.0],
                ]
            ],
            dtype=torch.float32,
        )
        labels = torch.tensor([[IGNORE_LABEL, 1, 0, 1]])
        think_mask = torch.tensor([[0, 1, 0, 0]])
        full_loss = compute_weighted_causal_lm_loss(logits, labels, think_mask, think_loss_weight=1.0)
        weighted_loss = compute_weighted_causal_lm_loss(logits, labels, think_mask, think_loss_weight=0.25)
        self.assertNotAlmostEqual(float(full_loss), float(weighted_loss), places=4)
        # Position 1 (predicting label 1 from [0,0]) is think_mask=1; positions 2 & 3 have higher/lower CE.
        zero_think = compute_weighted_causal_lm_loss(logits, labels, think_mask, think_loss_weight=0.0)
        expected_action_only = torch.nn.functional.cross_entropy(logits[0, 1:3], labels[0, 2:4])
        self.assertAlmostEqual(float(zero_think), float(expected_action_only), places=5)


if __name__ == "__main__":
    unittest.main()
