from __future__ import annotations

import json
import logging
import sqlite3
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import BaseModel
from openai import APIError

from app import data_tools
from app import ui
from app import __main__ as cli
from app.model_client import (
    LLMConfigurationError,
    ModelClient,
    StructuredOutputError,
    load_config,
    model_call_context,
)
from app.agents.email_understanding.agent import EmailRequest, EmailUnderstandingResult
from app.agents.customer_order.agent import CustomerOrderResult
from app.agents.resolution_policy.agent import RequestResolution, ResolutionPolicyResult
from app.agents.response_drafting.agent import RequestCoverage, ResponseDraftResult
from app.orchestrator import Orchestrator


class ModelPayload(BaseModel):
    label: str
    count: int


class _CompletionQueue:
    def __init__(self, contents: list[str]):
        self.contents = iter(contents)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        content = next(self.contents)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=None,
        )


class RuntimeHardeningTests(unittest.TestCase):
    def _model_client(self, completions: _CompletionQueue) -> ModelClient:
        config = load_config(
            env={
                "PRIMARY_LLM_PROVIDER": "groq",
                "FALLBACK_LLM_PROVIDER": "gemini",
                "GROQ_API_KEY": "offline-placeholder",
                "GROQ_MODEL": "openai/gpt-oss-120b",
                "GEMINI_API_KEY": "",
                "GEMINI_MODEL": "",
            }
        )
        return ModelClient(
            config,
            client_factory=lambda _settings: SimpleNamespace(
                chat=SimpleNamespace(completions=completions)
            ),
            sleep=lambda _seconds: None,
        )

    def test_config_reads_groq_and_allows_missing_optional_gemini(self) -> None:
        config = load_config(
            env={
                "PRIMARY_LLM_PROVIDER": "groq",
                "FALLBACK_LLM_PROVIDER": "gemini",
                "GROQ_API_KEY": "offline-placeholder",
                "GROQ_MODEL": "openai/gpt-oss-120b",
                "GROQ_BASE_URL": "https://api.groq.com/openai/v1",
                "GEMINI_API_KEY": "",
                "GEMINI_MODEL": "",
            }
        )
        self.assertEqual(config.primary_provider, "groq")
        self.assertFalse(config.providers["gemini"].is_configured)
        self.assertTrue(config.providers["groq"].is_configured)

    def test_real_env_loads_selected_model_without_showing_key(self) -> None:
        config = load_config()
        self.assertEqual(config.primary_provider, "groq")
        self.assertEqual(config.providers["groq"].model, "openai/gpt-oss-120b")
        self.assertTrue(bool(config.providers["groq"].api_key))

    def test_json_mode_and_pydantic_parsing(self) -> None:
        queue = _CompletionQueue(['{"label":"ok","count":2}'])
        with model_call_context("RUN-TEST", "email_understanding", 1), self.assertLogs(
            "app.model_client", level="INFO"
        ) as captured:
            response = self._model_client(queue).complete(
                "Return JSON", "PRIVATE CUSTOMER BODY sentinel", response_model=ModelPayload
            )
        self.assertEqual(response.parsed, ModelPayload(label="ok", count=2))
        self.assertEqual(queue.calls[0]["model"], "openai/gpt-oss-120b")
        self.assertEqual(queue.calls[0]["response_format"], {"type": "json_object"})
        messages = "\n".join(captured.output)
        self.assertIn("LLM call started", messages)
        self.assertIn("LLM call succeeded", messages)
        self.assertIn("run_id=RUN-TEST", messages)
        self.assertIn("agent=email_understanding", messages)
        self.assertIn("provider=groq", messages)
        self.assertIn("model=openai/gpt-oss-120b", messages)
        self.assertNotIn("PRIVATE CUSTOMER BODY", messages)

    @staticmethod
    def _offline_api_error() -> APIError:
        error = APIError.__new__(APIError)
        Exception.__init__(error, "offline provider failure; do not log this detail")
        return error

    def test_failed_provider_attempts_are_logged_without_exception_details(self) -> None:
        failure = self._offline_api_error()

        class FailingCompletion:
            def create(self, **kwargs: object) -> object:
                raise failure

        config = load_config(env={
            "PRIMARY_LLM_PROVIDER": "groq",
            "FALLBACK_LLM_PROVIDER": "",
            "GROQ_API_KEY": "secret-placeholder-do-not-log",
            "GROQ_MODEL": "test-groq-model",
        })
        client = ModelClient(
            config,
            client_factory=lambda _settings: SimpleNamespace(
                chat=SimpleNamespace(completions=FailingCompletion())
            ),
            sleep=lambda _seconds: None,
        )
        with patch("app.model_client._failure_category", return_value="rate_limit"):
            with model_call_context("RUN-FAIL", "response_drafting", 2), self.assertLogs(
                "app.model_client", level="INFO"
            ) as captured:
                with self.assertRaises(Exception):
                    client.complete("PRIVATE PROMPT", "PRIVATE EMAIL BODY")
        messages = "\n".join(captured.output)
        self.assertIn("LLM call started", messages)
        self.assertIn("LLM call failed", messages)
        self.assertIn("attempt=2", messages)
        self.assertIn("category=rate_limit", messages)
        self.assertIn("agent_attempt=2", messages)
        self.assertNotIn("secret-placeholder", messages)
        self.assertNotIn("PRIVATE EMAIL BODY", messages)
        self.assertNotIn("do not log this detail", messages)

    def test_provider_fallback_logs_only_actual_attempts(self) -> None:
        failure = self._offline_api_error()

        class FailingCompletion:
            def create(self, **kwargs: object) -> object:
                raise failure

        primary = FailingCompletion()
        fallback = _CompletionQueue(['{"label":"fallback","count":1}'])
        config = load_config(env={
            "PRIMARY_LLM_PROVIDER": "groq",
            "FALLBACK_LLM_PROVIDER": "gemini",
            "GROQ_API_KEY": "secret-placeholder-do-not-log",
            "GROQ_MODEL": "test-groq-model",
            "GEMINI_API_KEY": "secret-gemini-placeholder-do-not-log",
            "GEMINI_MODEL": "test-gemini-model",
        })
        client = ModelClient(
            config,
            client_factory=lambda settings: SimpleNamespace(
                chat=SimpleNamespace(completions=primary if settings.name == "groq" else fallback)
            ),
            sleep=lambda _seconds: None,
        )
        with patch("app.model_client._failure_category", return_value="rate_limit"):
            with model_call_context("RUN-FALLBACK", "resolution_policy", 1), self.assertLogs(
                "app.model_client", level="INFO"
            ) as captured:
                response = client.complete("PRIVATE PROMPT", "PRIVATE EMAIL BODY", response_model=ModelPayload)
        messages = "\n".join(captured.output)
        self.assertEqual(response.provider, "gemini")
        self.assertIn("LLM fallback activated", messages)
        self.assertIn("provider=groq", messages)
        self.assertIn("provider=gemini", messages)
        self.assertIn("LLM call succeeded", messages)
        self.assertNotIn("secret-placeholder", messages)
        self.assertNotIn("PRIVATE EMAIL BODY", messages)

    def test_model_call_logging_tracks_orchestrator_correction_retry(self) -> None:
        queue = _CompletionQueue(["not-json", '{"label":"corrected","count":2}'])
        model_client = self._model_client(queue)

        def runner(
            email_id: str,
            *,
            model_client: ModelClient,
            correction_instruction: str | None = None,
        ) -> str:
            response = model_client.complete(
                "Return a payload", "PRIVATE CUSTOMER EMAIL BODY", response_model=ModelPayload
            )
            return response.parsed.label

        orchestrator = Orchestrator(model_client=model_client, email_runner=runner)
        with self.assertLogs("app.model_client", level="INFO") as captured:
            result, events = orchestrator._invoke(
                {"trace_id": "RUN-CORRECTION"},
                "email_understanding",
                runner,
                "EM-PRIVATE",
            )
        self.assertEqual(result, "corrected")
        self.assertEqual([event["event"] for event in events], [
            "agent_started", "agent_error", "agent_started", "agent_completed"
        ])
        messages = "\n".join(captured.output)
        self.assertIn("agent_attempt=1", messages)
        self.assertIn("agent_attempt=2", messages)
        self.assertEqual(messages.count("LLM call started"), 2)
        self.assertNotIn("PRIVATE CUSTOMER EMAIL BODY", messages)

    def test_invalid_json_and_schema_errors_are_safe_and_repairable(self) -> None:
        queue = _CompletionQueue(["not-json"])
        with self.assertRaises(StructuredOutputError) as caught:
            self._model_client(queue).complete("system", "user", response_model=ModelPayload)
        self.assertIn("valid JSON", str(caught.exception))
        self.assertIn("JSON object", caught.exception.repair_instruction)

        queue = _CompletionQueue(['{"label":"present"}'])
        with self.assertRaises(StructuredOutputError) as caught:
            self._model_client(queue).complete("system", "user", response_model=ModelPayload)
        self.assertIn("count", caught.exception.repair_instruction)
        self.assertNotIn("present", str(caught.exception))

    def test_provider_config_rejects_no_configured_provider(self) -> None:
        with self.assertRaises(LLMConfigurationError):
            load_config(
                env={
                    "PRIMARY_LLM_PROVIDER": "groq",
                    "FALLBACK_LLM_PROVIDER": "gemini",
                    "GROQ_API_KEY": "",
                    "GROQ_MODEL": "openai/gpt-oss-120b",
                    "GEMINI_API_KEY": "",
                    "GEMINI_MODEL": "",
                }
            )

    def test_orchestrator_retry_sends_correction_only_once(self) -> None:
        calls: list[str | None] = []

        def runner(email_id: str, *, model_client: object, correction_instruction: str | None = None) -> str:
            calls.append(correction_instruction)
            if len(calls) == 1:
                raise StructuredOutputError(
                    "schema mismatch",
                    repair_instruction="Return one matching JSON object.",
                )
            return email_id

        orchestrator = Orchestrator(email_runner=runner)
        with self.assertLogs("app.orchestrator", level="WARNING") as captured:
            result, events = orchestrator._invoke({}, "email_understanding", runner, "EM-OFFLINE")
        self.assertEqual(result, "EM-OFFLINE")
        self.assertEqual(calls, [None, "Return one matching JSON object."])
        self.assertEqual(
            [event["event"] for event in events],
            ["agent_started", "agent_error", "agent_started", "agent_completed"],
        )
        self.assertTrue(events[1]["correction_scheduled"])
        self.assertTrue(any("WARNING" in line and "retry=True" in line for line in captured.output))

    def test_agent_routing_and_final_schema_validation(self) -> None:
        from app.orchestrator import _has_order_need

        no_order = EmailUnderstandingResult(
            email_id="EM-OFFLINE",
            subject="Question",
            requests=[EmailRequest(request_id="REQ-01", intent="general_inquiry", summary="Question", confidence=0.9)],
        )
        order_needed = EmailUnderstandingResult(
            email_id="EM-OFFLINE",
            subject="Order question",
            requests=[EmailRequest(request_id="REQ-01", intent="order_status", summary="Status", confidence=0.9)],
        )
        self.assertFalse(_has_order_need(no_order))
        self.assertTrue(_has_order_need(order_needed))
        Orchestrator._validate_schema_shape(
            {
                "case_id": "UC4-OFFLINE",
                "decision": "reply",
                "reason_code": "RESOLVED",
                "amount": None,
                "citations": [],
                "needs_human": False,
                "trace_id": "offline",
            }
        )

    def test_sender_match_and_nonmatch_use_parameterized_shared_tool(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.execute("CREATE TABLE customers (customer_id TEXT, name TEXT, email TEXT)")
        connection.execute(
            "INSERT INTO customers VALUES (?, ?, ?)",
            ("C-1", "Example Customer", "member@example.test"),
        )

        @contextmanager
        def database():
            yield connection

        with patch.object(data_tools, "_database", database):
            matched = data_tools.match_customer_sender("MEMBER@example.test")
            unmatched = data_tools.match_customer_sender("unknown@example.test")
            self.assertEqual(ui._portal_identity_status("member@example.test"), "ok")
            self.assertEqual(ui._portal_identity_status("unknown@example.test"), "identity_mismatch")
        self.assertEqual(matched.status, "ok")
        self.assertEqual(unmatched.status, "identity_mismatch")
        connection.close()

    def test_assignment_identity_tool_preserves_match_and_mismatch_outcomes(self) -> None:
        self.assertEqual(data_tools.verify_customer_identity("EM-0211").status, "ok")
        self.assertEqual(data_tools.verify_customer_identity("EM-0306").status, "identity_mismatch")

    def test_portal_submission_is_local_and_not_processing_authorized(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "submissions.jsonl"
            submitted = ui.save_customer_submission(
                "unknown@example.test", "Help", "Please help with a demo issue.", path=path
            )
            self.assertEqual(submitted["status"], "Verification Required")
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)
            self.assertNotIn("case", submitted)

    def test_ui_backend_contract_and_persistence_use_auto_approve_false(self) -> None:
        class FakeWorkflow:
            last_trace = ({"event": "agent_completed", "agent": "email_understanding", "attempt": 1},)

            def __init__(self) -> None:
                self.arguments: tuple[dict[str, object], bool] | None = None

            def run_case(self, case: dict[str, object], auto_approve: bool) -> dict[str, object]:
                self.arguments = (case, auto_approve)
                return {
                    "case_id": "UC4-OFFLINE",
                    "decision": "reply",
                    "reason_code": "RESOLVED",
                    "amount": None,
                    "citations": [],
                    "needs_human": False,
                    "trace_id": "offline-trace",
                    "draft_reply": "Offline response draft.",
                }

        case = {"case_id": "UC4-OFFLINE", "input": {"email_id": "EM-OFFLINE"}}
        item = {"email_id": "EM-OFFLINE", "case": case, "subject": "Offline"}
        workflow = FakeWorkflow()
        with TemporaryDirectory() as directory:
            history_path = Path(directory) / "history.jsonl"
            with patch.object(ui, "HISTORY_FILE", history_path), patch.object(cli, "configure_logging"):
                result, trace, error = ui._process_assignment_case(case, workflow_factory=lambda: workflow)
                entry = ui._store_processing(item, result=result, trace=trace, error_type=error)
                persisted = json.loads(history_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(workflow.arguments, (case, False))
        self.assertIsNone(error)
        self.assertEqual(entry["status"], "draft_ready")
        self.assertEqual(persisted["result"]["trace_id"], "offline-trace")

    def test_ui_views_and_official_case_mapping_render_offline(self) -> None:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(ui.__file__)), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        app.radio[0].set_value("Executive Dashboard").run()
        app.button(key="exec_nav_inbox").click().run()
        official = next(item for item in ui._load_inbox() if item.get("official_case_id") == "UC4-S01")
        app.button(key=f"email_row_{official['email_id']}").click().run()
        self.assertEqual(app.session_state["inbox_selected"], official["email_id"])
        self.assertEqual(len(app.exception), 0)

    def test_failure_message_uses_trace_category_without_raw_details(self) -> None:
        item = {"email_id": "EM-OFFLINE", "case": {"case_id": "UC4-OFFLINE"}, "subject": "Offline"}
        with TemporaryDirectory() as directory, patch.object(ui, "HISTORY_FILE", Path(directory) / "history.jsonl"):
            entry = ui._store_processing(
                item,
                result=None,
                trace=[
                    {"event": "agent_error", "agent": "email_understanding", "category": "StructuredOutputError", "attempt": 2, "retry": False},
                ],
                error_type="OrchestrationError",
            )
        self.assertEqual(entry["status"], "failed")
        self.assertIn("one correction attempt", entry["error_message"])
        self.assertNotIn("email body", entry["error_message"].casefold())

    def test_execution_log_records_real_lifecycle_and_saved_decision_without_pii(self) -> None:
        from app.data_tools import IdentityInfo, ToolResult

        request = EmailRequest(
            request_id="REQ-01", intent="general_inquiry", summary="A general question", confidence=0.95
        )

        def email_runner(email_id: str, **kwargs: object) -> ToolResult[EmailUnderstandingResult]:
            return ToolResult("ok", EmailUnderstandingResult(email_id=email_id, subject="Support question", requests=[request]))

        def resolution_runner(understanding: EmailUnderstandingResult, customer_order: ToolResult[CustomerOrderResult], **kwargs: object) -> ToolResult[ResolutionPolicyResult]:
            return ToolResult("ok", ResolutionPolicyResult(
                email_id=understanding.email_id,
                requests=(RequestResolution(request_id="REQ-01", category="ANSWER_FROM_POLICY", explanation="Answer from source."),),
            ))

        def response_runner(understanding: EmailUnderstandingResult, customer_order: ToolResult[CustomerOrderResult], resolution: ToolResult[ResolutionPolicyResult], **kwargs: object) -> ToolResult[ResponseDraftResult]:
            return ToolResult("ok", ResponseDraftResult(
                email_id=understanding.email_id,
                subject="Re: Support question",
                body="Hello,\\nThank you for reaching out.\\n\\nRegards,\\nSupport Team",
                coverage=(RequestCoverage(request_id="REQ-01", addressed=True),),
            ))

        workflow = Orchestrator(
            email_runner=email_runner,
            resolution_runner=resolution_runner,
            response_runner=response_runner,
            identity_verifier=lambda email_id: ToolResult("ok", IdentityInfo(customer_name="Private Name")),
        )
        case = {"case_id": "UC4-LOG-01", "input": {"email_id": "EM-LOG-01"}}
        item = {
            "email_id": "EM-LOG-01", "case_id": "UC4-LOG-01", "case": case,
            "subject": "Support question", "sender": "private.customer@example.test",
        }
        application_logger = logging.getLogger("app")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(cli, "CODE_DIR", root), patch.object(ui, "HISTORY_FILE", root / "history.jsonl"):
                try:
                    cli.configure_logging("run")
                    result = workflow.run_case(case, auto_approve=False)
                    entry = ui._store_processing(item, result=result, trace=list(workflow.last_trace))
                    log_text = (root / "out" / "logs" / "agent_execution.log").read_text(encoding="utf-8")
                finally:
                    for handler in tuple(application_logger.handlers):
                        if getattr(handler, "_az4c_execution_handler", False):
                            application_logger.removeHandler(handler)
                            handler.close()
        for expected in (
            "workflow_started", "agent_started", "agent_completed", "validation_passed",
            "event=route", "to=identity_only", "final_schema_validation", "workflow_completed", "final_decision_saved",
        ):
            self.assertIn(expected, log_text)
        self.assertIn(" | INFO | ", log_text)
        self.assertEqual(entry["status"], "draft_ready")
        self.assertNotIn("private.customer@example.test", log_text)
        self.assertNotIn("Private Name", log_text)
        self.assertNotIn("PRIVATE BODY", log_text)

    def test_provider_failure_trace_distinguishes_rate_limit(self) -> None:
        error = __import__("app.model_client", fromlist=["_provider_error"])._provider_error(
            [("groq", "rate_limit"), ("gemini", "configuration_missing")]
        )
        self.assertEqual(error.failures, (("groq", "rate_limit"), ("gemini", "configuration_missing")))
        summary = ui._agent_trace_summary(
            [{"event": "agent_error", "agent": "email_understanding", "category": "LLMProviderError", "provider_failures": list(error.failures)}]
        )
        self.assertIn("rate-limited", summary[0]["error"])


if __name__ == "__main__":
    unittest.main()
