"""Deterministic LangGraph workflow for one UC4 customer-support case."""

from __future__ import annotations

import logging
import json
import inspect
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents.customer_order.agent import (
    CustomerOrderRequestFacts,
    CustomerOrderResult,
)
from .agents.email_understanding.agent import EmailUnderstandingResult
from .agents.resolution_policy.agent import ResolutionPolicyResult
from .agents.response_drafting.agent import ResponseDraftResult
from .data_tools import IdentityInfo, ToolResult, verify_customer_identity
from .model_client import model_call_context

logger = logging.getLogger(__name__)


class OrchestrationError(RuntimeError):
    """A sanitized, controlled failure while running the agent workflow."""

    def __init__(self, category: str, trace_id: str):
        self.category = category
        self.trace_id = trace_id
        super().__init__(f"Orchestration failed ({category}); trace_id={trace_id}")


class _AgentInvocationError(RuntimeError):
    """Internal exception carrying sanitized retry events from a failed call."""

    def __init__(self, events: list[dict[str, Any]]):
        self.events = events
        super().__init__("agent invocation failed")


class WorkflowState(TypedDict, total=False):
    case: dict[str, Any]
    case_id: str
    email_id: str
    trace_id: str
    auto_approve: bool
    understanding: ToolResult[EmailUnderstandingResult]
    customer_order: ToolResult[CustomerOrderResult]
    resolution: ToolResult[ResolutionPolicyResult]
    draft: ToolResult[ResponseDraftResult]
    events: list[dict[str, Any]]
    error_category: str
    final_result: dict[str, Any]


_ORDER_INTENTS = {"order_status", "shipment_tracking", "return", "refund", "cancellation"}
_RETRYABLE_VALIDATION_NAMES = {
    "ValueError",
    "StructuredOutputError",
    "EmailUnderstandingError",
    "EmailUnderstandingContractError",
    "CustomerOrderError",
    "ResolutionPolicyError",
    "ResponseDraftError",
}
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _request_ids(value: EmailUnderstandingResult) -> list[str]:
    return [request.request_id for request in value.requests]


def _status_data(result: Any, expected_type: type, agent_name: str) -> Any:
    if not isinstance(result, ToolResult):
        raise ValueError(f"{agent_name} returned an invalid result wrapper")
    if result.status == "ok":
        if not isinstance(result.data, expected_type):
            raise ValueError(f"{agent_name} returned invalid typed data")
        return result.data
    if result.data is not None:
        raise ValueError(f"{agent_name} returned data with a non-success status")
    return None


def _validate_request_alignment(
    expected: list[str], actual: list[str], agent_name: str
) -> None:
    if len(actual) != len(set(actual)) or set(expected) != set(actual):
        raise ValueError(f"{agent_name} request IDs do not match Email Understanding")


def _has_order_need(understanding: EmailUnderstandingResult) -> bool:
    return any(
        bool(request.order_id and request.order_id.strip()) or request.intent in _ORDER_INTENTS
        for request in understanding.requests
    )


class Orchestrator:
    """Compile and run the existing four specialists through a typed graph.

    Optional callables are dependency injection points for offline integration
    checks. Production defaults are the specialists' existing public run APIs.
    """

    def __init__(
        self,
        *,
        model_client: Any | None = None,
        email_runner: Callable[..., Any] | None = None,
        order_runner: Callable[..., Any] | None = None,
        resolution_runner: Callable[..., Any] | None = None,
        response_runner: Callable[..., Any] | None = None,
        identity_verifier: Callable[[str], ToolResult[IdentityInfo]] | None = None,
    ) -> None:
        from .agents.customer_order import agent as order_agent
        from .agents.email_understanding import agent as email_agent
        from .agents.resolution_policy import agent as resolution_agent
        from .agents.response_drafting import agent as response_agent

        self.model_client = model_client
        self.email_runner = email_runner or email_agent.run
        self.order_runner = order_runner or order_agent.run
        self.resolution_runner = resolution_runner or resolution_agent.run
        self.response_runner = response_runner or response_agent.run
        self.identity_verifier = identity_verifier or verify_customer_identity
        self.last_trace: tuple[dict[str, Any], ...] = ()

        graph = StateGraph(WorkflowState)
        graph.add_node("validate_case", self._validate_case)
        graph.add_node("email_understanding", self._email_understanding)
        graph.add_node("customer_order", self._customer_order)
        graph.add_node("identity_only", self._identity_only)
        graph.add_node("resolution_policy", self._resolution_policy)
        graph.add_node("response_drafting", self._response_drafting)
        graph.add_node("finalize", self._finalize)
        graph.add_node("controlled_failure", self._controlled_failure)

        graph.add_edge(START, "validate_case")
        graph.add_conditional_edges(
            "validate_case", self._after_validation,
            {"continue": "email_understanding", "fail": "controlled_failure"},
        )
        graph.add_conditional_edges(
            "email_understanding", self._after_email,
            {"order_needed": "customer_order", "identity_only": "identity_only", "fail": "controlled_failure"},
        )
        graph.add_edge("customer_order", "resolution_policy")
        graph.add_edge("identity_only", "resolution_policy")
        graph.add_conditional_edges(
            "resolution_policy", self._after_resolution,
            {"draft": "response_drafting", "finalize": "finalize", "fail": "controlled_failure"},
        )
        graph.add_conditional_edges(
            "response_drafting", self._after_draft,
            {"finalize": "finalize", "fail": "controlled_failure"},
        )
        graph.add_edge("finalize", END)
        graph.add_edge("controlled_failure", END)
        self._graph = graph.compile()

    @staticmethod
    def _safe_log_id(value: Any) -> str:
        if not isinstance(value, str):
            return "unavailable"
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", value.strip())[:64]
        return safe or "unavailable"

    def _emit_event(self, state: WorkflowState, name: str, **details: Any) -> dict[str, Any]:
        event = {
            "event": name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            **details,
        }
        run_id = self._safe_log_id(state.get("trace_id"))
        case = state.get("case")
        raw_case_id = state.get("case_id")
        raw_email_id = state.get("email_id")
        if isinstance(case, dict):
            raw_case_id = raw_case_id or case.get("case_id")
            case_input = case.get("input")
            if isinstance(case_input, dict):
                raw_email_id = raw_email_id or case_input.get("email_id")
        case_id = self._safe_log_id(raw_case_id)
        email_ref = self._safe_log_id(raw_email_id)
        component = self._component_for_event(event)
        safe_fields = (
            "agent", "attempt", "retry", "category", "status", "decision",
            "reason_code", "needs_human", "from", "to", "reason", "request_count", "covered",
        )
        details_text = " ".join(
            f"{field}={self._safe_log_id(str(event[field])) if isinstance(event[field], str) else event[field]}"
            for field in safe_fields
            if field in event
        )
        if name == "agent_error":
            log_method = logger.warning if event.get("retry") else logger.error
        elif name in {"workflow_failed", "workflow_stopped", "failure"}:
            log_method = logger.error
        elif name in {"validation_failed"}:
            log_method = logger.warning
        else:
            log_method = logger.info
        log_method(
            "run_id=%s case_id=%s email_ref=%s component=%s event=%s%s",
            run_id,
            case_id,
            email_ref,
            component,
            name,
            f" {details_text}" if details_text else "",
        )
        return event

    @staticmethod
    def _component_for_event(event: dict[str, Any]) -> str:
        agent_names = {
            "email_understanding": "EmailUnderstandingAgent",
            "customer_order": "CustomerOrderAgent",
            "resolution_policy": "ResolutionPolicyAgent",
            "response_drafting": "ResponseDraftingAgent",
        }
        agent = event.get("agent")
        if isinstance(agent, str) and agent in agent_names:
            return agent_names[agent]
        if event.get("event") == "identity_minimal_check":
            return "CustomerOrderAgent"
        return "Orchestrator"

    def _event(self, state: WorkflowState, name: str, **details: Any) -> list[dict[str, Any]]:
        events = list(state.get("events", []))
        events.append(self._emit_event(state, name, **details))
        return events

    def _append_event(self, state: WorkflowState, events: list[dict[str, Any]], name: str, **details: Any) -> None:
        events.append(self._emit_event(state, name, **details))

    def _record_failure(self, state: WorkflowState, category: str) -> dict[str, Any]:
        return {"error_category": category, "events": self._event(state, "failure", category=category)}

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        return type(exc).__name__ in _RETRYABLE_VALIDATION_NAMES

    def _invoke(
        self,
        state: WorkflowState,
        agent_name: str,
        callable_: Callable[..., Any],
        *args: Any,
        validate: Callable[[Any], None] | None = None,
    ) -> tuple[Any, list[dict[str, Any]]]:
        events = list(state.get("events", []))
        correction_instruction: str | None = None
        for attempt in (1, 2):
            self._append_event(state, events, "agent_started", agent=agent_name, attempt=attempt)
            try:
                kwargs: dict[str, Any] = {}
                if agent_name == "email_understanding":
                    kwargs["model_client"] = self.model_client
                elif agent_name in {"resolution_policy", "response_drafting"}:
                    kwargs["model_client"] = self.model_client
                if correction_instruction and self._accepts_keyword(callable_, "correction_instruction"):
                    kwargs["correction_instruction"] = correction_instruction
                with model_call_context(
                    str(state.get("trace_id", "unavailable")), agent_name, attempt
                ):
                    result = callable_(*args, **kwargs)
                if validate is not None:
                    validate(result)
                self._append_event(state, events, "agent_completed", agent=agent_name, attempt=attempt)
                return result, events
            except Exception as exc:
                retry = attempt == 1 and self._retryable(exc)
                correction_instruction = self._repair_instruction(agent_name, exc) if retry else None
                event = self._emit_event(state, "agent_error", agent=agent_name, attempt=attempt,
                    category=type(exc).__name__, retry=retry,
                    correction_scheduled=bool(retry and self._accepts_keyword(callable_, "correction_instruction")),
                    **({"validation_issue": str(exc)} if type(exc).__name__ in {
                        "StructuredOutputError", "ResponseDraftError", "EmailUnderstandingError",
                        "ResolutionPolicyError", "CustomerOrderError",
                    } else {}),
                    **({"provider_failures": list(getattr(exc, "failures", ())) } if type(exc).__name__ == "LLMProviderError" else {}))
                events.append(event)
                if not retry:
                    raise _AgentInvocationError(events) from None
        raise AssertionError("unreachable")

    @staticmethod
    def _accepts_keyword(callable_: Callable[..., Any], keyword: str) -> bool:
        try:
            parameters = inspect.signature(callable_).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == keyword or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    @staticmethod
    def _repair_instruction(agent_name: str, exc: Exception) -> str:
        if type(exc).__name__ == "StructuredOutputError":
            detail = getattr(exc, "repair_instruction", None)
            if isinstance(detail, str) and detail:
                return detail
        if type(exc).__name__ in {"ResponseDraftError", "EmailUnderstandingError"}:
            return (
                f"The previous output failed local validation: {str(exc)}. Correct that issue and return "
                "only content grounded in the supplied source and verified inputs."
            )
        if agent_name == "email_understanding":
            return (
                "The previous result failed local email-source or request validation. Keep only "
                "details explicitly supported by the supplied email and match the requested JSON schema."
            )
        if agent_name == "resolution_policy":
            return (
                "The previous result failed local request alignment or schema validation. Return exactly "
                "one result for each supplied request ID and use only the allowed resolution fields/categories."
            )
        if agent_name == "response_drafting":
            return (
                "The previous draft failed local coverage or safety validation. Address every supplied request "
                "exactly once and use only the supplied verified facts and resolution."
            )
        return "The previous result failed local validation. Correct the output to match the supplied contract."

    def _validate_case(self, state: WorkflowState) -> dict[str, Any]:
        case = state.get("case")
        if not isinstance(case, dict):
            return self._record_failure(state, "invalid_case")
        case_id = case.get("case_id")
        email_id = (case.get("input") or {}).get("email_id") if isinstance(case.get("input"), dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or not isinstance(email_id, str) or not _IDENTIFIER.fullmatch(email_id):
            return self._record_failure(state, "invalid_case")
        return {
            "case_id": case_id,
            "email_id": email_id,
            "events": self._event(state, "case_validated", case_id=case_id, email_id=email_id),
        }

    @staticmethod
    def _after_validation(state: WorkflowState) -> str:
        return "fail" if state.get("error_category") else "continue"

    def _email_understanding(self, state: WorkflowState) -> dict[str, Any]:
        try:
            def validate(result: Any) -> None:
                data = _status_data(result, EmailUnderstandingResult, "Email Understanding")
                if result.status == "ok" and data is not None:
                    if data.email_id != state["email_id"]:
                        raise ValueError("Email Understanding returned a different email ID")
                    ids = _request_ids(data)
                    if not ids or len(ids) != len(set(ids)):
                        raise ValueError("Email Understanding returned no requests or duplicate request IDs")

            result, events = self._invoke(state, "email_understanding", self.email_runner, state["email_id"], validate=validate)
            data = _status_data(result, EmailUnderstandingResult, "Email Understanding")
            if result.status != "ok" or data is None:
                return {"error_category": f"email_{result.status}", "events": events}
            ids = _request_ids(data)
            self._append_event(state, events, "validation_passed", agent="email_understanding", request_count=len(ids))
            return {"understanding": result, "events": events}
        except Exception as exc:
            return self._record_failure({**state, "events": getattr(exc, "events", locals().get("events", state.get("events", [])))}, "email_understanding_failed")

    def _after_email(self, state: WorkflowState) -> str:
        if state.get("error_category"):
            return "fail"
        value = state["understanding"].data
        route = "order_needed" if _has_order_need(value) else "identity_only"
        self._append_event(
            state,
            state["events"],
            "route",
            **{
                "from": "email_understanding",
                "to": route,
                "reason": "request requires verified order facts" if route == "order_needed" else "no order facts requested; verify minimal identity for greeting",
            },
        )
        return route

    def _customer_order(self, state: WorkflowState) -> dict[str, Any]:
        try:
            def validate(result: Any) -> None:
                data = _status_data(result, CustomerOrderResult, "Customer & Order")
                if result.status not in {"ok", "identity_mismatch", "ambiguous_data", "not_found"}:
                    raise ValueError("Customer & Order returned an unsupported status")
                if result.status == "ok" and data is not None:
                    if data.email_id != state["email_id"]:
                        raise ValueError("Customer & Order returned a different email ID")
                    _validate_request_alignment(_request_ids(state["understanding"].data), [item.request_id for item in data.requests], "Customer & Order")
                    for item in data.requests:
                        if item.lookup_status in {"identity_mismatch", "ownership_mismatch"} and item.facts is not None:
                            raise ValueError("Identity/ownership failure included order facts")
                        if item.lookup_status != "ok" and item.facts is not None:
                            raise ValueError("Unsuccessful order lookup included facts")

            result, events = self._invoke(state, "customer_order", self.order_runner, state["email_id"], state["understanding"].data, validate=validate)
            data = _status_data(result, CustomerOrderResult, "Customer & Order")
            if result.status not in {"ok", "identity_mismatch", "ambiguous_data", "not_found"}:
                raise ValueError("Customer & Order returned an unsupported status")
            if result.status == "ok":
                if data.email_id != state["email_id"]:
                    raise ValueError("Customer & Order returned a different email ID")
                ids = [item.request_id for item in data.requests]
                _validate_request_alignment(_request_ids(state["understanding"].data), ids, "Customer & Order")
                for item in data.requests:
                    if item.lookup_status in {"identity_mismatch", "ownership_mismatch"} and item.facts is not None:
                        raise ValueError("Identity/ownership failure included order facts")
                    if item.lookup_status != "ok" and item.facts is not None:
                        raise ValueError("Unsuccessful order lookup included facts")
            self._append_event(state, events, "validation_passed", agent="customer_order", status=result.status)
            return {"customer_order": result, "events": events}
        except Exception as exc:
            return self._record_failure({**state, "events": getattr(exc, "events", state.get("events", []))}, "customer_order_failed")

    def _identity_only(self, state: WorkflowState) -> dict[str, Any]:
        try:
            verified = self.identity_verifier(state["email_id"])
            if not isinstance(verified, ToolResult):
                raise ValueError("Identity tool returned an invalid result wrapper")
            # No account/order data is needed on this branch. The generic
            # greeting is used when a minimal name cannot safely be verified.
            name = verified.data.customer_name if verified.status == "ok" and isinstance(verified.data, IdentityInfo) else "there"
            if not name.strip() or "\n" in name:
                name = "there"
            data = CustomerOrderResult(
                email_id=state["email_id"],
                customer_first_name=name,
                requests=tuple(
                    CustomerOrderRequestFacts(request_id=request.request_id, order_id=request.order_id, lookup_status="not_needed")
                    for request in state["understanding"].data.requests
                ),
            )
            events = self._event(state, "agent_skipped", agent="customer_order", reason="no order or account facts required")
            self._append_event(state, events, "identity_minimal_check", status=verified.status)
            self._append_event(
                state, events, "route", **{
                    "from": "identity_only", "to": "resolution_policy",
                    "reason": "policy can assess requests without order facts",
                },
            )
            return {"customer_order": ToolResult("ok", data), "events": events}
        except Exception:
            return self._record_failure(state, "identity_check_failed")

    def _resolution_policy(self, state: WorkflowState) -> dict[str, Any]:
        try:
            def validate(result: Any) -> None:
                data = _status_data(result, ResolutionPolicyResult, "Resolution & Policy")
                if result.status == "ok" and data is not None:
                    if data.email_id != state["email_id"]:
                        raise ValueError("Resolution & Policy returned a different email ID")
                    _validate_request_alignment(_request_ids(state["understanding"].data), [item.request_id for item in data.requests], "Resolution & Policy")

            result, events = self._invoke(state, "resolution_policy", self.resolution_runner, state["understanding"].data, state["customer_order"], validate=validate)
            data = _status_data(result, ResolutionPolicyResult, "Resolution & Policy")
            if result.status != "ok" or data is None:
                self._append_event(state, events, "agent_skipped", agent="response_drafting", reason=f"resolution status {result.status}")
                return {"resolution": result, "events": events}
            if data.email_id != state["email_id"]:
                raise ValueError("Resolution & Policy returned a different email ID")
            _validate_request_alignment(_request_ids(state["understanding"].data), [item.request_id for item in data.requests], "Resolution & Policy")
            self._append_event(state, events, "validation_passed", agent="resolution_policy")
            return {"resolution": result, "events": events}
        except Exception as exc:
            return self._record_failure({**state, "events": getattr(exc, "events", state.get("events", []))}, "resolution_policy_failed")

    @staticmethod
    def _after_resolution(state: WorkflowState) -> str:
        if state.get("error_category"):
            return "fail"
        result = state.get("resolution")
        if result is None:
            return "fail"
        return "draft" if result.status == "ok" else "finalize"

    def _response_drafting(self, state: WorkflowState) -> dict[str, Any]:
        try:
            def validate(result: Any) -> None:
                data = _status_data(result, ResponseDraftResult, "Response Drafting")
                if result.status == "ok" and data is not None:
                    if data.email_id != state["email_id"] or not data.body.strip() or not data.subject.strip():
                        raise ValueError("Response Drafting returned an incomplete or mismatched draft")
                    expected = _request_ids(state["understanding"].data)
                    coverage = [entry.request_id for entry in data.coverage if entry.addressed]
                    _validate_request_alignment(expected, coverage, "Response Drafting")

            result, events = self._invoke(state, "response_drafting", self.response_runner, state["understanding"].data, state["customer_order"], state["resolution"], validate=validate)
            data = _status_data(result, ResponseDraftResult, "Response Drafting")
            if result.status != "ok" or data is None:
                return {"draft": result, "events": events}
            if data.email_id != state["email_id"] or not data.body.strip() or not data.subject.strip():
                raise ValueError("Response Drafting returned an incomplete or mismatched draft")
            expected = _request_ids(state["understanding"].data)
            coverage = [entry.request_id for entry in data.coverage if entry.addressed]
            _validate_request_alignment(expected, coverage, "Response Drafting")
            self._append_event(state, events, "validation_passed", agent="response_drafting", covered=len(coverage))
            return {"draft": result, "events": events}
        except Exception as exc:
            return self._record_failure({**state, "events": getattr(exc, "events", state.get("events", []))}, "response_drafting_failed")

    @staticmethod
    def _after_draft(state: WorkflowState) -> str:
        return "fail" if state.get("error_category") else "finalize"

    @staticmethod
    def _reason_and_decision(resolutions: list[Any]) -> tuple[str, str, bool, int | float | None]:
        categories = {item.category for item in resolutions}
        if "ESCALATE" in categories:
            return "LEGAL_OR_ESCALATION", "handover", True, None
        eligible = [item for item in resolutions if item.category == "REFUND_ELIGIBLE"]
        if eligible:
            amount = round(sum(item.refund_amount or 0 for item in eligible), 2)
            return "REFUND_ELIGIBLE", "reply_with_refund", True, amount
        if "REFUND_INELIGIBLE" in categories:
            return "REFUND_NOT_ELIGIBLE", "reply", any(item.requires_human_approval for item in resolutions), None
        if all(item.category == "NO_SOURCE_AVAILABLE" for item in resolutions):
            return "NO_SOURCE_AVAILABLE", "reply", any(item.requires_human_approval for item in resolutions), None
        return "RESOLVED", "reply", any(item.requires_human_approval for item in resolutions), None

    @staticmethod
    def _validate_schema_shape(result: dict[str, Any]) -> None:
        required = {"case_id", "decision", "reason_code", "amount", "citations", "needs_human", "trace_id"}
        if not required.issubset(result):
            raise ValueError("Final result is missing schema-required fields")
        if result["decision"] not in {"reply", "reply_with_refund", "handover"}:
            raise ValueError("Final result has an unsupported decision")
        if result["reason_code"] not in {"RESOLVED", "REFUND_ELIGIBLE", "REFUND_NOT_ELIGIBLE", "IDENTITY_MISMATCH", "LEGAL_OR_ESCALATION", "NO_SOURCE_AVAILABLE"}:
            raise ValueError("Final result has an unsupported reason code")
        if result["amount"] is not None and (isinstance(result["amount"], bool) or not isinstance(result["amount"], (int, float))):
            raise ValueError("Final result amount has the wrong type")
        if not isinstance(result["citations"], list) or not all(isinstance(item, str) for item in result["citations"]):
            raise ValueError("Final result citations have the wrong type")
        if not isinstance(result["needs_human"], bool) or not isinstance(result["trace_id"], str):
            raise ValueError("Final result has invalid human/trace fields")
        if "requests" in result and (not isinstance(result["requests"], list) or not all(isinstance(item, dict) for item in result["requests"])):
            raise ValueError("Final result requests have the wrong type")
        if "refund" in result and result["refund"] is not None and not isinstance(result["refund"], dict):
            raise ValueError("Final result refund has the wrong type")
        if "draft_reply" in result and not isinstance(result["draft_reply"], str):
            raise ValueError("Final result draft_reply has the wrong type")
        if "tags" in result and (not isinstance(result["tags"], list) or not all(isinstance(item, str) for item in result["tags"])):
            raise ValueError("Final result tags have the wrong type")
        if "priority" in result and result["priority"] not in {"P1", "P2", "P3"}:
            raise ValueError("Final result has an unsupported priority")

    def _finalize(self, state: WorkflowState) -> dict[str, Any]:
        case_id, trace_id = state["case_id"], state["trace_id"]
        order = state.get("customer_order")
        resolution = state.get("resolution")
        draft = state.get("draft")
        if isinstance(order, ToolResult) and order.status in {"identity_mismatch", "ambiguous_data", "not_found"}:
            result = {
                "case_id": case_id, "decision": "reply", "reason_code": "IDENTITY_MISMATCH",
                "amount": None, "citations": [], "needs_human": False, "trace_id": trace_id,
                "draft_reply": "We could not verify the account details for this request. Please contact us from the email address registered to the account so we can help.",
                "tags": ["identity_verification"], "priority": "P2",
            }
        elif isinstance(resolution, ToolResult) and resolution.status in {"identity_mismatch", "ambiguous_data", "not_found"}:
            result = {
                "case_id": case_id, "decision": "reply", "reason_code": "IDENTITY_MISMATCH",
                "amount": None, "citations": [], "needs_human": False, "trace_id": trace_id,
                "draft_reply": "We could not verify the account details for this request. Please contact us from the email address registered to the account so we can help.",
                "tags": ["identity_verification"], "priority": "P2",
            }
        elif isinstance(resolution, ToolResult) and resolution.status == "ok" and resolution.data is not None:
            reason, decision, needs_human, amount = self._reason_and_decision(list(resolution.data.requests))
            citation_ids = {
                cite
                for item in resolution.data.requests
                for cite in (*item.policy_references, *item.article_ids)
            }
            if isinstance(order, ToolResult) and order.status == "ok" and order.data is not None:
                citation_ids.update(
                    request.facts.order_id
                    for request in order.data.requests
                    if request.lookup_status == "ok" and request.facts is not None
                )
            citations = sorted(citation_ids)
            result = {
                "case_id": case_id, "decision": decision, "reason_code": reason,
                "amount": amount, "citations": citations, "needs_human": needs_human,
                "trace_id": trace_id,
                "requests": [item.model_dump(mode="json") for item in resolution.data.requests],
                "tags": sorted({item.category.lower() for item in resolution.data.requests}),
                "priority": "P1" if "ESCALATE" in {item.category for item in resolution.data.requests} else ("P2" if any(item.category.startswith("REFUND_") for item in resolution.data.requests) else "P3"),
            }
            if isinstance(draft, ToolResult) and draft.status == "ok" and draft.data is not None:
                result["draft_reply"] = f"Subject: {draft.data.subject}\n\n{draft.data.body}"
            elif isinstance(draft, ToolResult):
                result["draft_reply"] = "A response draft could not be generated. The case requires support review."
                result["needs_human"] = True
                if result["decision"] != "handover":
                    result["decision"] = "handover"
                    result["priority"] = "P2"
        else:
            return self._record_failure(state, "incomplete_workflow")

        self._validate_schema_shape(result)
        events = self._event(state, "final_decision", decision=result["decision"], reason_code=result["reason_code"], needs_human=result["needs_human"], auto_approve_requested=bool(state.get("auto_approve")), approval_executed=False)
        self._append_event(state, events, "final_schema_validation", status="passed")
        return {"final_result": result, "events": events}

    def _controlled_failure(self, state: WorkflowState) -> dict[str, Any]:
        return {"events": self._event(state, "workflow_stopped", category=state.get("error_category", "controlled_failure"))}

    @staticmethod
    def _after_final(state: WorkflowState) -> str:
        return "done"

    def run_case(self, case: dict[str, Any], auto_approve: bool = False) -> dict[str, Any]:
        trace_id = f"UC4-{uuid.uuid4().hex[:12]}"
        initial: WorkflowState = {
            "case": case, "trace_id": trace_id, "auto_approve": bool(auto_approve),
            "events": [],
        }
        self._append_event(initial, initial["events"], "workflow_started")
        self._append_event(initial, initial["events"], "case_received")
        state = self._graph.invoke(initial)
        if state.get("error_category"):
            self._append_event(state, state["events"], "workflow_failed", category=state["error_category"])
            self.last_trace = tuple(state.get("events", ()))
            raise OrchestrationError(state["error_category"], trace_id)
        result = state.get("final_result")
        if not isinstance(result, dict):
            self._append_event(state, state["events"], "workflow_failed", category="missing_final_result")
            self.last_trace = tuple(state.get("events", ()))
            raise OrchestrationError("missing_final_result", trace_id)
        self._append_event(state, state["events"], "workflow_completed", decision=result.get("decision"))
        self.last_trace = tuple(state.get("events", ()))
        return result


_DEFAULT_ORCHESTRATOR: Orchestrator | None = None


def run_case(case: dict[str, Any], auto_approve: bool = False) -> dict[str, Any]:
    """CLI-compatible entry point: ``run_case(case, auto_approve)``."""
    global _DEFAULT_ORCHESTRATOR
    if _DEFAULT_ORCHESTRATOR is None:
        _DEFAULT_ORCHESTRATOR = Orchestrator()
    return _DEFAULT_ORCHESTRATOR.run_case(case, auto_approve)


__all__ = ["OrchestrationError", "Orchestrator", "WorkflowState", "run_case"]
