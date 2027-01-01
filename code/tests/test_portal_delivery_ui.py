from __future__ import annotations

import json
import sqlite3
import unittest
import contextlib
import io
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from app import data_tools, ui
from app import __main__ as cli
from app.agents.email_understanding.agent import EmailRequest
from app.agents.customer_order.agent import CustomerOrderFacts, CustomerOrderRequestFacts, OrderItemFacts
from app.agents.resolution_policy.agent import RequestResolution
from app.agents.response_drafting.agent import (
    ResponseDraftError,
    _product_conflict,
    _validate_reply_quality,
    _validate_segment,
)


class PortalDeliveryAndUITests(unittest.TestCase):
    def test_evaluation_scores_request_and_customer_response_criteria(self) -> None:
        expected = {
            "decision": "reply",
            "reason_code": ["RESOLVED"],
            "amount": None,
            "needs_human": False,
            "request_count": 1,
            "request_categories": ["ORDER_INFORMATION"],
            "draft_must_contain": ["TRK12345"],
            "draft_must_not_contain": ["guaranteed delivery"],
        }
        result = {
            "decision": "reply",
            "reason_code": "RESOLVED",
            "amount": None,
            "needs_human": False,
            "requests": [{"category": "ORDER_INFORMATION"}],
            "draft_reply": "Tracking number TRK12345 is available. We cannot guarantee delivery.",
        }
        self.assertEqual(cli.score_case(result, expected), 1.0)
        changed = {**result, "requests": [], "draft_reply": "We guarantee delivery."}
        self.assertLess(cli.score_case(changed, expected), 1.0)

    def test_portal_staff_verification_persists_and_rechecks_sender(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            verification = root / "verification.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", verification), patch.object(
                ui, "match_customer_sender", return_value=SimpleNamespace(status="ok")
            ):
                item = ui.save_customer_submission("member@example.test", "Help", "Please help with my order.", path=submissions)
                self.assertFalse(ui._portal_submission_is_verified(item))
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "Reviewer", outcome="verified", comment="Reviewed", independently_checked=False)
                event = ui._record_portal_verification(
                    item["email_id"], "Support Reviewer", outcome="verified", comment="Checked independent evidence", independently_checked=True
                )
                self.assertEqual(event["status"], "approved")
                self.assertTrue(ui._portal_submission_is_verified(item))
                changed_sender = {**item, "sender": "other@example.test"}
                self.assertFalse(ui._portal_submission_is_verified(changed_sender))
                stored = json.loads(verification.read_text(encoding="utf-8"))
                self.assertEqual(stored["reviewer"], "Support Reviewer")
                self.assertEqual(stored["review_comment"], "Checked independent evidence")
                self.assertEqual(stored["decision"], "approved")
                self.assertEqual(stored["sender_email"], "member@example.test")
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "Other Reviewer", outcome="rejected", comment="Change decision")

    def test_reviewer_name_and_comment_are_both_required(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", root / "verification.jsonl"), patch.object(
                ui, "match_customer_sender", return_value=SimpleNamespace(status="identity_mismatch")
            ):
                item = ui.save_customer_submission("unknown@example.test", "Help", "Please help with my order.", path=submissions)
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "", outcome="rejected", comment="Reviewed")
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "Reviewer", outcome="rejected", comment="")
                event = ui._record_portal_verification(item["email_id"], "Reviewer", outcome="rejected", comment="No matching customer record")
                self.assertEqual(event["decision"], "rejected")
                self.assertFalse(ui._portal_submission_is_verified(item))

    def test_unmatched_portal_sender_cannot_be_staff_verified(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", root / "verification.jsonl"), patch.object(
                ui, "match_customer_sender", return_value=SimpleNamespace(status="identity_mismatch")
            ):
                item = ui.save_customer_submission("unknown@example.test", "Help", "Please help with my order.", path=submissions)
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "Reviewer", outcome="verified", comment="Checked identity", independently_checked=True)

    def test_ambiguous_and_failed_identity_checks_do_not_allow_verification(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", root / "verification.jsonl"), patch.object(
                ui, "match_customer_sender", return_value=SimpleNamespace(status="ambiguous_data")
            ):
                item = ui.save_customer_submission("member@example.test", "Help", "Please help with my order.", path=submissions)
                with self.assertRaises(ValueError):
                    ui._record_portal_verification(item["email_id"], "Reviewer", outcome="verified", comment="Checked identity", independently_checked=True)
            with patch.object(ui, "match_customer_sender", side_effect=data_tools.DataToolError("database unavailable")):
                self.assertEqual(ui._portal_identity_status("member@example.test"), "unavailable")

    def test_unverified_portal_cannot_reach_workflow_or_order_lookup(self) -> None:
        calls = []

        class MustNotRun:
            def __init__(self):
                calls.append("created")

        item = {
            "kind": "portal_submission",
            "email_id": "PORTAL-UNVERIFIED",
            "sender": "member@example.test",
            "subject": "Question",
            "body": "Please help with my order.",
            "case": {"case_id": "LOCAL", "input": {"email_id": "PORTAL-UNVERIFIED"}},
        }
        with patch.object(ui, "_portal_submission_is_verified", return_value=False):
            result, trace, error = ui._process_inbox_item(item, workflow_factory=MustNotRun)
        self.assertIsNone(result)
        self.assertEqual(trace, [])
        self.assertEqual(error, "PortalIdentityVerificationRequired")
        self.assertEqual(calls, [])

    def test_verified_portal_uses_scoped_existing_email_tool_adapter(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", root / "verification.jsonl"), patch.object(
                ui, "match_customer_sender", return_value=SimpleNamespace(status="ok")
            ), patch.object(data_tools, "match_customer_sender", return_value=data_tools.ToolResult("ok", data_tools.IdentityInfo("Member"))):
                item = ui.save_customer_submission("member@example.test", "Portal question", "Please help with this issue.", path=submissions)
                ui._record_portal_verification(item["email_id"], "Reviewer", outcome="verified", comment="Checked independently", independently_checked=True)
                item.update(kind="portal_submission", case={"case_id": "LOCAL", "input": {"email_id": item["email_id"]}})

                class FakeWorkflow:
                    last_trace = []

                    def run_case(self, case, auto_approve):
                        current = data_tools.read_email(item["email_id"])
                        assert current.status == "ok" and current.data.body == item["message"]
                        identity = data_tools.verify_customer_identity(item["email_id"])
                        assert identity.status == "ok"
                        assert auto_approve is False
                        self.last_trace = [{"event": "identity_minimal_check", "status": "ok"}]
                        return {
                            "case_id": "LOCAL",
                            "decision": "reply",
                            "reason_code": "RESOLVED",
                            "amount": None,
                            "citations": [],
                            "needs_human": False,
                            "trace_id": "portal-offline",
                            "draft_reply": "Subject: Re: Portal question\\n\\nHello,\\nWe can help.\\n\\nRegards,\\nTeam Lumora Home",
                        }

                with patch.object(cli, "configure_logging"):
                    result, trace, error = ui._process_inbox_item(item, workflow_factory=FakeWorkflow)
                self.assertIsNotNone(result)
                self.assertIsNone(error)
                self.assertEqual(trace[0]["status"], "ok")
                self.assertEqual(data_tools.read_email(item["email_id"]).status, "not_found")

    def test_delivery_integration_and_send_controls_are_absent(self) -> None:
        source = Path(ui.__file__).read_text(encoding="utf-8")
        self.assertFalse((Path(ui.__file__).parent / "email_service.py").exists())
        self.assertNotIn("send_email", source)
        self.assertNotIn("EMAIL_DELIVERY_FILE", source)
        self.assertNotIn("Send Email", source)
        env_template = (Path(ui.__file__).parent.parent / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("SMTP_", env_template)

    def test_ready_to_send_requires_verified_recipient_and_validated_completion(self) -> None:
        trace = [
            {"event": "validation_passed", "agent": "response_drafting"},
            {"event": "final_schema_validation", "status": "passed"},
            {"event": "identity_minimal_check", "status": "ok"},
        ]
        record = {
            "status": "draft_ready", "recipient_verified": True, "trace": trace,
            "result": {"reason_code": "RESOLVED", "draft_reply": "Subject: Help\\n\\nHello,\\nDone.\\n\\nRegards,\\nTeam"},
        }
        self.assertEqual(ui._processing_status(record), "Ready to Send")
        self.assertEqual(ui._processing_status({**record, "recipient_verified": False}), "Awaiting Verification")
        self.assertEqual(ui._processing_status({**record, "trace": trace[:1]}), "Awaiting Human Review")
        self.assertEqual(ui._processing_status({**record, "status": "failed"}), "Processing Failed")

    def test_ready_to_send_draft_displays_verified_recipient_subject_and_body(self) -> None:
        displayed: dict[str, object] = {}

        class FakeStreamlit:
            session_state: dict[str, object] = {}

            @staticmethod
            def caption(value: str) -> None:
                displayed.setdefault("captions", []).append(value)

            @staticmethod
            def success(value: str) -> None:
                displayed["success"] = value

            @staticmethod
            def info(value: str) -> None:
                displayed["info"] = value

            @staticmethod
            def warning(value: str) -> None:
                displayed["warning"] = value

            @staticmethod
            def markdown(value: str) -> None:
                displayed["heading"] = value

            @staticmethod
            def text_input(label: str, **kwargs: object) -> None:
                displayed[label] = kwargs.get("value")

            @staticmethod
            def text_area(label: str, **kwargs: object) -> None:
                displayed[label] = kwargs.get("value")

            @staticmethod
            def button(*args: object, **kwargs: object) -> bool:
                return False

        entry = {
            "email_id": "EM-OFFLINE", "run_id": "RUN-OFFLINE", "recipient": "verified@example.test",
            "recipient_verified": True, "source_kind": "assignment",
            "trace": [
                {"event": "validation_passed", "agent": "response_drafting"},
                {"event": "final_schema_validation", "status": "passed"},
            ],
            "result": {"draft_reply": "Subject: Order update\n\nHello,\nYour order is in transit.\n\nRegards,\nSupport Team"},
        }
        with patch.object(ui, "st", FakeStreamlit()):
            ui._render_draft_controls(entry)
        self.assertEqual(displayed["Subject"], "Order update")
        self.assertEqual(displayed["Message"], "Hello,\nYour order is in transit.\n\nRegards,\nSupport Team")
        self.assertTrue(any("verified@example.test" in text for text in displayed["captions"]))
        self.assertIn("not sent", str(displayed["success"]))

    def test_draft_quality_checks_duplicate_greeting_signature_and_sentences(self) -> None:
        _validate_reply_quality("\n".join(["Hello,", "Thank you for writing.", "", "Team Lumora Home"]))
        duplicate_greeting = "\n".join(["Hello,", "Hi Dipali,", "Thank you.", "", "Team Lumora Home"])
        missing_greeting = "\n".join(["Thank you for writing.", "", "Team Lumora Home"])
        duplicate_signoff = "\n".join(["Hello,", "Thank you.", "", "Regards,", "Team Lumora Home"])
        repeated_sentence = "\n".join([
            "Hello,", "Thank you for reaching out. We received your message. We received your message.",
            "", "Team Lumora Home",
        ])
        for body in (duplicate_greeting, missing_greeting, duplicate_signoff, repeated_sentence):
            with self.assertRaises(ResponseDraftError):
                _validate_reply_quality(body)

    def test_response_segments_reject_greetings_and_signoffs_before_composition(self) -> None:
        request = EmailRequest(request_id="REQ-01", intent="general_inquiry", summary="A question", confidence=0.9)
        resolution = RequestResolution(request_id="REQ-01", category="ANSWER_FROM_POLICY", explanation="Answer the question.")
        order = CustomerOrderRequestFacts(request_id="REQ-01", order_id=None, lookup_status="not_needed")
        original = data_tools.EmailRecord(
            email_id="EM-OFFLINE", sender="member@example.test", recipient="support@example.test",
            date="2026-01-01", subject="Question", body="Can you help?",
        )
        for segment in (
            "Hi Dipali, I can help with that.",
            "I can help with that.\n\nTeam Lumora Home",
        ):
            with self.assertRaisesRegex(ResponseDraftError, "segments must not contain"):
                _validate_segment(request, resolution, order, segment, original)

    def test_unsupported_refund_promise_is_rejected(self) -> None:
        request = EmailRequest(request_id="REQ-01", intent="refund", summary="Refund request", order_id="ORD-1", confidence=0.9)
        resolution = RequestResolution(
            request_id="REQ-01", category="REFUND_ELIGIBLE", explanation="Subject to approval.",
            requires_human_approval=True, refund_amount=100.0,
        )
        facts = CustomerOrderFacts(
            order_id="ORD-1", order_date="2026-01-01", status="delivered", items=(), shipments=(), refunds=()
        )
        order = CustomerOrderRequestFacts(request_id="REQ-01", order_id="ORD-1", lookup_status="ok", facts=facts)
        original = data_tools.EmailRecord(
            email_id="EM-OFFLINE", sender="member@example.test", recipient="support@example.test",
            date="2026-01-01", subject="Refund", body="Please refund my order.",
        )
        with self.assertRaisesRegex(ResponseDraftError, "refund was processed or approved"):
            _validate_segment(request, resolution, order, "Your refund has been approved.", original)

    def test_ambiguous_request_requires_a_clarification_question(self) -> None:
        request = EmailRequest(request_id="REQ-01", intent="refund", summary="Refund request", confidence=0.8)
        resolution = RequestResolution(
            request_id="REQ-01", category="NEEDS_MORE_INFORMATION", explanation="Order ID is missing.",
            missing_information=("order_id",),
        )
        order = CustomerOrderRequestFacts(request_id="REQ-01", order_id=None, lookup_status="missing_order_id")
        original = data_tools.EmailRecord(
            email_id="EM-OFFLINE", sender="member@example.test", recipient="support@example.test",
            date="2026-01-01", subject="Refund", body="I need help with my refund.",
        )
        with self.assertRaisesRegex(ResponseDraftError, "does not ask the customer to clarify"):
            _validate_segment(request, resolution, order, "We cannot check this yet.", original)
        _validate_segment(
            request, resolution, order,
            "Could you share the order number so we can check this accurately?", original,
        )

    def test_conflicting_product_name_is_flagged_for_clarification(self) -> None:
        request = EmailRequest(
            request_id="REQ-01",
            intent="product_issue",
            summary="Question about a curtain rod",
            product_name="Curtain Rod",
            confidence=0.95,
        )
        facts = CustomerOrderFacts(
            order_id="ORD-1001",
            order_date="2026-01-01",
            status="delivered",
            items=(OrderItemFacts(
                sku="SKU-1", product_name="Tri-ply Kadai", quantity=1, unit_price=100.0,
                listed_price=100.0, category="Cookware", returnable=True,
            ),),
            shipments=(),
            refunds=(),
        )
        self.assertTrue(_product_conflict(request, facts))

    def test_synthetic_customer_database_match_is_explicit_and_has_no_order(self) -> None:
        result = data_tools.lookup_customer_record("  DIPALITOMPE820@gmail.com  ")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.data.customer_name, "Dipali Tompe")
        with data_tools._database() as connection:
            customer = connection.execute(
                "SELECT customer_id, is_synthetic FROM customers WHERE lower(trim(email)) = ?",
                ("dipalitompe820@gmail.com",),
            ).fetchone()
            order_count = connection.execute(
                "SELECT COUNT(*) FROM orders WHERE customer_id = ?", (customer["customer_id"],)
            ).fetchone()[0]
        self.assertEqual(customer["is_synthetic"], 1)
        self.assertEqual(order_count, 0)

    def test_portal_matching_and_executive_decisions_drive_inbox_status(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            submissions = root / "submissions.jsonl"
            verification = root / "verification.jsonl"
            with patch.object(ui, "SUBMISSIONS_FILE", submissions), patch.object(ui, "VERIFICATION_FILE", verification), patch.object(
                ui, "HISTORY_FILE", root / "history.jsonl"
            ):
                matched = ui.save_customer_submission(
                    "dipalitompe820@gmail.com", "Record-match test", "Please help with this test question.", path=submissions
                )
                self.assertEqual(matched["matching_result"], "CUSTOMER_RECORD_MATCHED")
                self.assertEqual(matched["status"], "Awaiting Executive Verification")
                pending = next(item for item in ui._load_inbox() if item["email_id"] == matched["email_id"])
                self.assertEqual(pending["matching_result"], "CUSTOMER_RECORD_MATCHED")
                self.assertEqual(pending["customer_record_name"], "Dipali Tompe")
                self.assertEqual(pending["status"], "Awaiting Executive Verification")
                ui._record_portal_verification(
                    matched["email_id"], "Executive Reviewer", outcome="approved",
                    comment="Identity checked independently", independently_checked=True,
                )
                approved = next(item for item in ui._load_inbox() if item["email_id"] == matched["email_id"])
                self.assertEqual(approved["status"], "Identity Approved by Executive")

                unknown = ui.save_customer_submission(
                    "no-customer@example.test", "Unknown test", "Please help with this separate question.", path=submissions
                )
                pending_unknown = next(item for item in ui._load_inbox() if item["email_id"] == unknown["email_id"])
                self.assertEqual(pending_unknown["matching_result"], "VERIFICATION_REQUIRED")
                self.assertEqual(pending_unknown["status"], "Verification Required")
                ui._record_portal_verification(
                    unknown["email_id"], "Executive Reviewer", outcome="rejected",
                    comment="No customer record matched",
                )
                rejected = next(item for item in ui._load_inbox() if item["email_id"] == unknown["email_id"])
                self.assertEqual(rejected["status"], "Verification Rejected")

    def test_portal_submission_persists_database_lookup_failure_state(self) -> None:
        with TemporaryDirectory() as directory:
            submissions = Path(directory) / "submissions.jsonl"
            with patch.object(ui, "lookup_customer_record", side_effect=data_tools.DataToolError("offline db error")):
                item = ui.save_customer_submission(
                    "member@example.test", "Local failure test", "Please help with this test question.", path=submissions
                )
            self.assertEqual(item["matching_result"], "VERIFICATION_CHECK_FAILED")
            self.assertEqual(item["status"], "Verification Check Failed")

    def test_customer_record_lookup_reports_missing_ambiguous_and_database_failure(self) -> None:
        self.assertEqual(data_tools.lookup_customer_record("unknown@example.test").status, "identity_mismatch")
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute("CREATE TABLE customers (customer_id TEXT, name TEXT, email TEXT)")
        connection.executemany(
            "INSERT INTO customers VALUES (?, ?, ?)",
            [("C-1", "First Person", "same@example.test"), ("C-2", "Second Person", "same@example.test")],
        )

        @contextmanager
        def database():
            yield connection

        with patch.object(data_tools, "_database", database):
            self.assertEqual(data_tools.lookup_customer_record("same@example.test").status, "ambiguous_data")
        with patch.object(data_tools, "_database", side_effect=data_tools.DataToolError("db failure")):
            with self.assertRaises(data_tools.DataToolError):
                data_tools.lookup_customer_record("same@example.test")
        connection.close()

    def test_existing_customer_order_ownership_check_still_blocks_other_owner(self) -> None:
        email = data_tools.read_email("EM-0211")
        self.assertEqual(email.status, "ok")
        with data_tools._database() as connection:
            own_customer = data_tools._identity_rows_for_sender(connection, email.data.sender)[0]["customer_id"]
            other_order = connection.execute(
                "SELECT order_id FROM orders WHERE customer_id <> ? ORDER BY order_id LIMIT 1", (own_customer,)
            ).fetchone()["order_id"]
        result = data_tools.get_order_bundle("EM-0211", other_order)
        self.assertEqual(result.status, "ownership_mismatch")

    def test_cli_approval_contract_cannot_execute_refund(self) -> None:
        with self.assertRaises(NotImplementedError):
            cli.approve("RUN-OFFLINE", "approve")

    def test_dashboard_source_has_no_raw_json_renderer_and_statuses_are_consistent(self) -> None:
        source = Path(ui.__file__).read_text(encoding="utf-8")
        self.assertNotIn("st.json(", source)
        trace = [
            {"event": "identity_minimal_check", "status": "ok"},
            {"event": "validation_passed", "agent": "response_drafting"},
            {"event": "final_schema_validation", "status": "passed"},
        ]
        self.assertEqual(
            ui._processing_status({
                "status": "draft_ready", "recipient_verified": True, "trace": trace,
                "result": {"reason_code": "RESOLVED", "draft_reply": "A complete response"},
            }),
            "Ready to Send",
        )
        self.assertEqual(ui._processing_status({"status": "failed", "result": None}), "Processing Failed")
        self.assertEqual(ui._processing_status({"status": "draft_ready", "recipient_verified": True, "trace": trace, "result": {"reason_code": "RESOLVED", "trace_id": "R"}}), "Awaiting Human Review")

    def test_customer_portal_and_executive_navigation_render_offline(self) -> None:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(ui.__file__)), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Customer Portal", app.radio[0].options)
        app.radio[0].set_value("Executive Dashboard").run()
        self.assertEqual(len(app.exception), 0)
        for section in ("Inbox", "Needs Attention", "Drafts", "Processing History", "Agent Activity", "Evaluation", "Overview"):
            key = f"exec_nav_{section.casefold().replace(' ', '_')}"
            app.button(key=key).click().run()
            self.assertEqual(len(app.exception), 0, section)

    def test_cli_run_custom_output_and_eval_continues_after_failure(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            case_path = root / "one.json"
            out_path = root / "custom" / "result.json"
            case = {"case_id": "OFFLINE-ONE", "input": {"email_id": "EM-OFFLINE"}}
            case_path.write_text(json.dumps(case), encoding="utf-8")
            valid_result = {
                "case_id": "OFFLINE-ONE", "decision": "reply", "reason_code": "RESOLVED",
                "amount": None, "citations": [], "needs_human": False, "trace_id": "offline-run",
            }
            with patch.object(cli, "run_case", return_value=valid_result):
                cli.cmd_run(SimpleNamespace(case=str(case_path), out=str(out_path), auto_approve=False))
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), valid_result)

            cases_dir = root / "cases"
            expected_dir = cases_dir / "expected"
            expected_dir.mkdir(parents=True)
            for name in ("good", "bad"):
                payload = {"case_id": name, "input": {"email_id": "EM-OFFLINE"}}
                (cases_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
                (expected_dir / f"{name}.json").write_text(
                    json.dumps({"decision": "reply", "reason_code": "RESOLVED"}), encoding="utf-8"
                )
            temp_code_dir = root / "code"
            temp_code_dir.mkdir()
            result_good = {**valid_result, "case_id": "good"}

            def fake_run(case, auto_approve):
                if case["case_id"] == "bad":
                    raise RuntimeError("offline simulated failure")
                return result_good

            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch.object(cli, "CODE_DIR", temp_code_dir), patch.object(cli, "run_case", side_effect=fake_run), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                cli.cmd_eval(SimpleNamespace(cases=str(cases_dir)))
            self.assertIn("good  1.00", stdout.getvalue())
            self.assertIn("bad  0.00", stdout.getvalue())
            self.assertIn("Score: 50.0% over 2 cases", stdout.getvalue())
            self.assertIn("bad: failed", stderr.getvalue())

    def test_cli_malformed_json_returns_controlled_error(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            case_path = root / "malformed.json"
            out_path = root / "result.json"
            case_path.write_text("{not-json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                cli.cmd_run(SimpleNamespace(case=str(case_path), out=str(out_path), auto_approve=False))
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
