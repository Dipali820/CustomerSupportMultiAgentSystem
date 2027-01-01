"""Local Lumora AI Support portal and executive dashboard."""

from __future__ import annotations

import json
import html
import hashlib
import logging
import os
import re
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from email.utils import parseaddr
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from app import __main__ as cli
from app.data_tools import (
    DataToolError,
    EmailRecord,
    lookup_customer_record,
    match_customer_sender,
    portal_email_context,
    read_email,
)
from app.orchestrator import Orchestrator


CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent
DATA_DIR = Path(cli.DATA_DIR)
LOCAL_DIR = CODE_DIR / "out"
SUBMISSIONS_FILE = LOCAL_DIR / "customer_portal_submissions.jsonl"
HISTORY_FILE = LOCAL_DIR / "ui_processing_history.jsonl"
EXECUTION_LOG_FILE = LOCAL_DIR / "logs" / "agent_execution.log"
VERIFICATION_FILE = LOCAL_DIR / "portal_verification_events.jsonl"
_EMAIL_ADDRESS = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_SAMPLE_CASES: dict[str, dict[str, Any]] | None = None


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    entries.append(value)
    except (OSError, UnicodeError):
        return []
    return entries


def _append_json_line(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")


def _sample_cases() -> dict[str, dict[str, Any]]:
    global _SAMPLE_CASES
    if _SAMPLE_CASES is None:
        cases: dict[str, dict[str, Any]] = {}
        for path in sorted((REPO_DIR / "samples").glob("UC4-S*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict) and isinstance(value.get("input"), dict):
                email_id = value["input"].get("email_id")
                if isinstance(email_id, str):
                    cases[email_id] = value
        _SAMPLE_CASES = cases
    return _SAMPLE_CASES


def _history_for_email() -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for item in _read_json_lines(HISTORY_FILE):
        email_id = item.get("email_id")
        if isinstance(email_id, str):
            latest[email_id] = item
    return latest


def _latest_by_key(path: Path, key: str) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for item in _read_json_lines(path):
        identifier = item.get(key)
        if isinstance(identifier, str):
            latest[identifier] = item
    return latest


def _entry_run_id(record: dict[str, Any]) -> str | None:
    if isinstance(record.get("run_id"), str):
        return record["run_id"]
    result = record.get("result")
    return result.get("trace_id") if isinstance(result, dict) and isinstance(result.get("trace_id"), str) else None


def _portal_identity_status(sender: str) -> str:
    """Report record matching without treating it as portal authentication."""
    try:
        return match_customer_sender(sender).status
    except (DataToolError, ValueError):
        return "unavailable"


def _portal_customer_match(sender: str) -> tuple[str, str | None]:
    """Return a normalized data-match state and a safe matched name only."""
    try:
        result = lookup_customer_record(sender)
    except (DataToolError, ValueError):
        return "unavailable", None
    if result.status == "ok" and result.data is not None:
        return "ok", result.data.customer_name
    return result.status, None


def _matching_result_label(status: str) -> str:
    return {
        "ok": "CUSTOMER_RECORD_MATCHED",
        "identity_mismatch": "VERIFICATION_REQUIRED",
        "ambiguous_data": "AMBIGUOUS_CUSTOMER",
        "unavailable": "VERIFICATION_CHECK_FAILED",
    }.get(status, "VERIFICATION_CHECK_FAILED")


def _verified_recipient_from_trace(trace: list[dict[str, Any]]) -> bool:
    if not isinstance(trace, list):
        return False
    if any(event.get("event") == "identity_minimal_check" and event.get("status") == "ok" for event in trace):
        return True
    return any(
        event.get("event") == "validation_passed"
        and event.get("agent") == "customer_order"
        and event.get("status") == "ok"
        for event in trace
    )


def _processing_status(record: dict[str, Any]) -> str:
    if record.get("status") == "failed" or not isinstance(record.get("result"), dict):
        return "Processing Failed"
    result = record["result"]
    verified_recipient = record.get("recipient_verified")
    if not isinstance(verified_recipient, bool):
        verified_recipient = _verified_recipient_from_trace(record.get("trace", []))
    if result.get("reason_code") == "IDENTITY_MISMATCH" or not verified_recipient:
        return "Awaiting Verification"
    if result.get("needs_human"):
        return "Awaiting Approval" if result.get("reason_code") == "REFUND_ELIGIBLE" else "Awaiting Human Review"
    draft = result.get("draft_reply")
    trace = record.get("trace", [])
    if not isinstance(trace, list):
        trace = []
    drafting_validated = any(
        event.get("event") == "validation_passed" and event.get("agent") == "response_drafting"
        for event in trace if isinstance(event, dict)
    )
    final_validated = any(
        event.get("event") == "final_schema_validation" and event.get("status") == "passed"
        for event in trace if isinstance(event, dict)
    )
    if isinstance(draft, str) and draft.strip() and drafting_validated and final_validated:
        return "Ready to Send"
    return "Awaiting Human Review"


def _load_assignment_inbox() -> list[dict[str, Any]]:
    email_dir = DATA_DIR / "docs" / "emails"
    sample_cases = _sample_cases()
    items: list[dict[str, Any]] = []
    if not email_dir.is_dir():
        return items
    for path in sorted(email_dir.glob("*.md")):
        result = read_email(path.stem)
        if result.status != "ok" or not isinstance(result.data, EmailRecord):
            continue
        record = result.data
        official_case = sample_cases.get(record.email_id)
        case = official_case or {
            "case_id": f"LOCAL-{record.email_id}",
            "input": {"email_id": record.email_id},
        }
        items.append(
            {
                "kind": "assignment",
                "email_id": record.email_id,
                "sender": record.sender,
                "subject": record.subject,
                "received_at": record.date,
                "body": record.body,
                "official_case_id": official_case.get("case_id") if official_case else None,
                "case": case,
            }
        )
    return items


def _load_inbox() -> list[dict[str, Any]]:
    assignment_items = _load_assignment_inbox()
    latest = _history_for_email()
    verification_by_id = _latest_by_key(VERIFICATION_FILE, "submission_id")
    submission_items: list[dict[str, Any]] = []
    for item in _read_json_lines(SUBMISSIONS_FILE):
        if not isinstance(item.get("email_id"), str):
            continue
        identity_status, customer_name = _portal_customer_match(item.get("sender", ""))
        verification = verification_by_id.get(item["email_id"], {})
        decision = verification.get("decision")
        if decision not in {"approved", "rejected"}:
            decision = {"verified": "approved", "unable_to_verify": "rejected"}.get(verification.get("status"))
        portal_case = {
            "case_id": f"LOCAL-{item['email_id']}",
            "input": {"email_id": item["email_id"]},
        }
        portal = {
                **item,
                "kind": "portal_submission",
                "official_case_id": None,
                "sender_matches_customer": identity_status == "ok",
                "identity_match_status": identity_status,
                "matching_result": _matching_result_label(identity_status),
                "customer_record_name": customer_name if identity_status == "ok" else None,
                "verification_status": decision or "pending",
                "verification_timestamp": verification.get("timestamp"),
                "reviewer": verification.get("reviewer"),
                "reviewer_comment": verification.get("review_comment", verification.get("comment")),
                "case": portal_case,
            }
        processed = latest.get(item["email_id"])
        if processed is not None and _portal_submission_is_verified(portal):
            portal["status"] = _processing_status(processed)
        elif decision == "rejected":
            portal["status"] = "Verification Rejected"
        elif decision == "approved" and identity_status != "ok":
            portal["status"] = "Verification Check Failed"
        elif identity_status == "unavailable":
            portal["status"] = "Verification Check Failed"
        elif decision == "approved" and _portal_submission_is_verified(portal):
            portal["status"] = "Identity Approved by Executive"
        elif identity_status == "ambiguous_data":
            portal["status"] = "AMBIGUOUS_CUSTOMER"
        elif identity_status == "ok":
            portal["status"] = "Awaiting Executive Verification"
        else:
            portal["status"] = "Verification Required"
        submission_items.append(portal)
    for item in assignment_items:
        record = latest.get(item["email_id"])
        if record is None:
            item["status"] = "New Email"
        else:
            item["status"] = _processing_status(record)
    return sorted(
        [*submission_items, *assignment_items],
        key=lambda item: str(item.get("received_at", "")),
        reverse=True,
    )


def _new_submission(sender: str, subject: str, message: str) -> dict[str, Any]:
    sender = sender.strip()
    subject = subject.strip()
    message = message.strip()
    if not _EMAIL_ADDRESS.fullmatch(sender):
        raise ValueError("Enter a valid email address.")
    if not subject or len(subject) > 200:
        raise ValueError("Enter a subject of 1 to 200 characters.")
    if len(message) < 10 or len(message) > 12000:
        raise ValueError("Enter a message of 10 to 12,000 characters.")
    return {
        "email_id": f"PORTAL-{uuid.uuid4().hex[:12].upper()}",
        "sender": sender,
        "subject": subject,
        "message": message,
        "body": message,
        "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "Awaiting Verification",
    }


def _sender_fingerprint(sender: str) -> str:
    return hashlib.sha256(sender.strip().casefold().encode("utf-8")).hexdigest()


def _recipient_address(sender: str) -> str:
    return parseaddr(sender)[1].strip()


def _record_portal_verification(
    submission_id: str,
    reviewer: str,
    *,
    outcome: str,
    comment: str = "",
    independently_checked: bool = False,
) -> dict[str, Any]:
    outcome = {"verified": "approved", "unable_to_verify": "rejected"}.get(outcome, outcome)
    if outcome not in {"approved", "rejected"}:
        raise ValueError("Unsupported identity verification outcome")
    reviewer = " ".join(reviewer.split())
    if not reviewer or len(reviewer) > 100:
        raise ValueError("Enter a reviewer name or local reviewer label")
    comment = " ".join(comment.split())
    if not comment or len(comment) > 1000:
        raise ValueError("Enter a review comment of 1 to 1,000 characters")
    submission = next(
        (item for item in _read_json_lines(SUBMISSIONS_FILE) if item.get("email_id") == submission_id),
        None,
    )
    if submission is None:
        raise ValueError("Portal submission was not found")
    identity_status = _portal_identity_status(submission.get("sender", ""))
    if outcome == "approved" and (identity_status != "ok" or not independently_checked):
        raise ValueError("Identity cannot be verified without a matching record and independent staff check")
    event = {
        "submission_id": submission_id,
        "status": outcome,
        "decision": outcome,
        "outcome": outcome,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sender_email": submission.get("sender", ""),
        "matching_result": _matching_result_label(identity_status),
        "reviewer": reviewer,
        "review_comment": comment,
        "sender_fingerprint": _sender_fingerprint(submission.get("sender", "")),
        "identity_match_status": identity_status,
        "independently_checked": bool(independently_checked) if outcome == "approved" else False,
    }
    lock_path = VERIFICATION_FILE.with_name(VERIFICATION_FILE.name + ".lock")
    try:
        lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError("Another Executive review is being saved; refresh before trying again") from None
    try:
        existing = _latest_by_key(VERIFICATION_FILE, "submission_id").get(submission_id)
        if existing is not None:
            raise ValueError("A verification decision is already recorded for this submission")
        _append_json_line(VERIFICATION_FILE, event)
    finally:
        os.close(lock_descriptor)
        try:
            lock_path.unlink()
        except OSError:
            pass
    return event


def _portal_submission_is_verified(item: dict[str, Any]) -> bool:
    event = _latest_by_key(VERIFICATION_FILE, "submission_id").get(item.get("email_id", ""))
    return bool(
        event
        and (event.get("decision") == "approved" or event.get("status") == "verified")
        and event.get("independently_checked") is True
        and event.get("sender_fingerprint") == _sender_fingerprint(item.get("sender", ""))
        and _portal_identity_status(item.get("sender", "")) == "ok"
    )


def save_customer_submission(
    sender: str,
    subject: str,
    message: str,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Persist a local message plus its current customer-record match outcome."""
    item = _new_submission(sender, subject, message)
    identity_status, customer_name = _portal_customer_match(sender)
    item["matching_result"] = _matching_result_label(identity_status)
    item["customer_record_name"] = customer_name if identity_status == "ok" else None
    item["status"] = {
        "ok": "Awaiting Executive Verification",
        "identity_mismatch": "Verification Required",
        "ambiguous_data": "AMBIGUOUS_CUSTOMER",
        "unavailable": "Verification Check Failed",
    }.get(identity_status, "Verification Check Failed")
    _append_json_line(path or SUBMISSIONS_FILE, item)
    return item


def _process_assignment_case(
    case: dict[str, Any],
    *,
    workflow_factory: Callable[[], Any] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    """Call the existing orchestrator contract and return its genuine trace."""
    cli.configure_logging("run")
    workflow = None
    try:
        workflow = (workflow_factory or Orchestrator)()
        result = workflow.run_case(case, auto_approve=False)
        cli._validate_result(result)
        return result, list(workflow.last_trace), None
    except Exception as exc:
        trace = list(workflow.last_trace) if workflow is not None else []
        return None, trace, type(exc).__name__


def _process_inbox_item(
    item: dict[str, Any],
    *,
    workflow_factory: Callable[[], Any] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    """Process an assignment email or an independently staff-verified portal item."""
    if item.get("kind") != "portal_submission":
        return _process_assignment_case(item["case"], workflow_factory=workflow_factory)
    if not _portal_submission_is_verified(item):
        return None, [], "PortalIdentityVerificationRequired"
    received_at = str(item.get("received_at", ""))
    portal_record = EmailRecord(
        email_id=item["email_id"],
        sender=item["sender"],
        recipient="support@lumorahome.example",
        date=received_at.split("T", 1)[0],
        subject=item["subject"],
        body=item.get("body", item.get("message", "")),
    )
    with portal_email_context(portal_record):
        return _process_assignment_case(item["case"], workflow_factory=workflow_factory)


def _store_processing(
    item: dict[str, Any],
    *,
    result: dict[str, Any] | None,
    trace: list[dict[str, Any]],
    error_type: str | None = None,
) -> dict[str, Any]:
    status = "failed" if result is None else ("needs_attention" if result.get("needs_human") else "draft_ready")
    error_category = next(
        (event.get("category") for event in reversed(trace) if event.get("event") == "agent_error"),
        error_type,
    )
    failure_messages = {
        "LLMConfigurationError": "The model provider is not configured. Check the local Groq model and API-key settings.",
        "LLMProviderError": "The configured model provider could not complete the request. Check provider availability and try again later.",
        "LLMRequestError": "The provider rejected the request format. Check the selected model's JSON-mode compatibility.",
        "StructuredOutputError": "The model response failed JSON or field validation after one correction attempt. Review the agent trace and model configuration.",
        "ResponseDraftError": "The generated draft did not pass local safety checks. No customer reply was produced.",
        "EmailUnderstandingError": "The email analysis included details that could not be verified against the source email.",
    }
    error_message = failure_messages.get(error_category) if result is None else None
    error_event = next((event for event in reversed(trace) if event.get("event") == "agent_error"), {})
    provider_failures = error_event.get("provider_failures", [])
    provider_categories = {
        str(item[1]) for item in provider_failures
        if isinstance(item, (list, tuple)) and len(item) == 2
    }
    if result is None and error_category == "LLMProviderError" and "rate_limit" in provider_categories:
        error_message = "The primary model provider is rate-limited; the optional Gemini fallback is not configured. Try again later or configure Gemini."
    if result is None and error_category in {
        "StructuredOutputError", "ResponseDraftError", "EmailUnderstandingError",
        "ResolutionPolicyError", "CustomerOrderError",
    }:
        validation_issue = next(
            (event.get("validation_issue") for event in reversed(trace) if event.get("event") == "agent_error"),
            None,
        )
        if isinstance(validation_issue, str) and validation_issue:
            error_message = f"{error_message} {validation_issue}"
    if result is None and error_message is None:
        error_message = "The workflow stopped during validation. Review the execution trace for the failing step."
    run_id = (
        result.get("trace_id")
        if isinstance(result, dict) and isinstance(result.get("trace_id"), str)
        else next((event.get("trace_id") for event in trace if isinstance(event.get("trace_id"), str)), None)
    ) or f"LOCAL-RUN-{uuid.uuid4().hex[:12].upper()}"
    recipient_verified = _verified_recipient_from_trace(trace) and not (
        isinstance(result, dict) and result.get("reason_code") == "IDENTITY_MISMATCH"
    )
    entry = {
        "email_id": item["email_id"],
        "case_id": item["case"].get("case_id"),
        "subject": item["subject"],
        "recipient": _recipient_address(item.get("sender", "")),
        "recipient_verified": recipient_verified,
        "source_kind": item.get("kind", "assignment"),
        "run_id": run_id,
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "result": result,
        "trace": trace,
        "error_type": error_type,
        "error_message": error_message,
    }
    _append_json_line(HISTORY_FILE, entry)
    safe_id = re.compile(r"[^A-Za-z0-9_-]")
    logging.getLogger("app.ui").info(
        "run_id=%s case_id=%s email_ref=%s component=UI event=final_decision_saved status=%s decision=%s reason_code=%s",
        safe_id.sub("_", str(run_id))[:64] or "unavailable",
        safe_id.sub("_", str(entry.get("case_id") or "unavailable"))[:64] or "unavailable",
        safe_id.sub("_", str(entry.get("email_id") or "unavailable"))[:64] or "unavailable",
        status,
        safe_id.sub("_", str((result or {}).get("decision") or "unavailable"))[:64] or "unavailable",
        safe_id.sub("_", str((result or {}).get("reason_code") or "unavailable"))[:64] or "unavailable",
    )
    return entry


def _status_color(status: str) -> str:
    return {
        "New Email": "#2563A6",
        "Ready for Processing": "#2563A6",
        "Awaiting Verification": "#996515",
        "Awaiting Executive Verification": "#996515",
        "Verification Required": "#996515",
        "AMBIGUOUS_CUSTOMER": "#996515",
        "Identity Approved by Executive": "#24724B",
        "Verification Rejected": "#B42318",
        "Verification Check Failed": "#B42318",
        "Unable to Verify": "#B42318",
        "Ready to Send": "#24724B",
        "Awaiting Approval": "#996515",
        "Awaiting Human Review": "#996515",
        "Processing Failed": "#B42318",
    }.get(status, "#52657A")


def _split_saved_draft(value: str) -> tuple[str, str]:
    if value.startswith("Subject: ") and "\n\n" in value:
        subject, body = value.split("\n\n", 1)
        return subject.removeprefix("Subject: ").strip(), body.strip()
    return "Re: Your Lumora Home support request", value.strip()


def _save_draft_edit(entry: dict[str, Any], subject: str, body: str) -> dict[str, Any]:
    subject = subject.strip()
    body = body.strip()
    if not subject or "\n" in subject or "\r" in subject or not body:
        raise ValueError("Enter a one-line subject and a non-empty message")
    if not isinstance(entry.get("result"), dict):
        raise ValueError("There is no validated draft to edit")
    updated = deepcopy(entry)
    updated["result"]["draft_reply"] = f"Subject: {subject}\n\n{body}"
    updated["draft_edited_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _append_json_line(HISTORY_FILE, updated)
    return updated


def _has_verified_recipient(entry: dict[str, Any]) -> bool:
    result = entry.get("result")
    recipient_verified = entry.get("recipient_verified")
    if not isinstance(recipient_verified, bool):
        recipient_verified = _verified_recipient_from_trace(entry.get("trace", []))
    if not recipient_verified or not entry.get("recipient"):
        return False
    if isinstance(result, dict) and result.get("reason_code") == "IDENTITY_MISMATCH":
        return False
    if entry.get("source_kind") == "portal_submission":
        submission = next(
            (item for item in _read_json_lines(SUBMISSIONS_FILE) if item.get("email_id") == entry.get("email_id")),
            None,
        )
        return bool(submission and _portal_submission_is_verified(submission))
    return True


def _render_draft_controls(entry: dict[str, Any], source_item: dict[str, Any] | None = None) -> None:
    result = entry.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("draft_reply"), str):
        return
    subject, body = _split_saved_draft(result["draft_reply"])
    recipient = entry.get("recipient") or _recipient_address(str((source_item or {}).get("sender", "")))
    run_id = _entry_run_id(entry) or "missing"
    suffix = re.sub(r"[^A-Za-z0-9_-]", "_", run_id)
    recipient_verified = _has_verified_recipient({**entry, "recipient": recipient})
    status = _processing_status(entry)
    if recipient_verified:
        st.caption(f"Verified recipient: {recipient}")
    else:
        st.info("Recipient identity has not been verified; this draft is not ready to send.")
    if status == "Ready to Send":
        st.success("Ready to Send · prepared and validated, but not sent")
    elif status == "Awaiting Approval":
        st.warning("Awaiting Approval · this response is not ready to send")
    elif status == "Awaiting Human Review":
        st.warning("Awaiting Human Review · this response is not ready to send")
    st.markdown("**Customer response draft**")
    st.text_input("Subject", value=subject, key=f"draft_subject_{suffix}", disabled=True)
    st.text_area("Message", value=body, height=200, key=f"draft_body_{suffix}", disabled=True)

    if st.button("Edit Draft", key=f"draft_edit_{suffix}", disabled=not recipient_verified):
        st.session_state[f"draft_editing_{suffix}"] = True
        st.rerun()
    if st.session_state.get(f"draft_editing_{suffix}"):
        with st.form(f"draft_edit_form_{suffix}"):
            edited_subject = st.text_input("Edit subject", value=subject, max_chars=200)
            edited_body = st.text_area("Edit message", value=body, height=220, max_chars=12000)
            save = st.form_submit_button("Save Draft", type="primary")
            cancel = st.form_submit_button("Cancel")
        if cancel:
            st.session_state.pop(f"draft_editing_{suffix}", None)
            st.rerun()
        if save:
            try:
                updated = _save_draft_edit(entry, edited_subject, edited_body)
            except ValueError as exc:
                st.error(str(exc))
            else:
                latest_entry = st.session_state.get("latest_processing")
                if isinstance(latest_entry, dict) and _entry_run_id(latest_entry) == run_id:
                    st.session_state["latest_processing"] = updated
                st.session_state.pop(f"draft_editing_{suffix}", None)
                st.success("Draft changes saved for review.")
                st.rerun()


def _render_portal() -> None:
    st.markdown('<div class="eyebrow">LUMORA HOME · CUSTOMER CARE</div>', unsafe_allow_html=True)
    st.title("Welcome to Lumora Home Support")
    st.write("Send a message to our support team. Your message will be saved locally for this demonstration; it will not be sent as an email.")
    with st.container(border=True):
        with st.form("customer_message_form", clear_on_submit=True):
            sender = st.text_input("Your email address", placeholder="you@example.com")
            subject = st.text_input("Subject", max_chars=200)
            message = st.text_area("How can we help?", height=180, max_chars=12000)
            submitted = st.form_submit_button("Send Message", type="primary", width="stretch")
    if submitted:
        try:
            item = save_customer_submission(sender, subject, message)
            st.session_state["portal_confirmation"] = item["email_id"]
        except ValueError as exc:
            st.error(str(exc))
        except OSError:
            st.error("We could not save your message locally. Please try again.")
    confirmation = st.session_state.get("portal_confirmation")
    if confirmation:
        st.success(f"Your message was saved for the local support demo. Reference: {confirmation}")
        st.caption("We will first check whether this email matches a customer record. A match alone does not confirm who sent the message, so the message will remain unprocessed until identity can be safely verified.")


_AGENTS = (
    ("email_understanding", "Email Understanding Agent"),
    ("customer_order", "Customer & Order Agent"),
    ("resolution_policy", "Resolution & Policy Agent"),
    ("response_drafting", "Response Drafting Agent"),
)


def _agent_trace_summary(
    trace: list[dict[str, Any]], final_result: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Translate actual trace events into concise business activity."""
    workflow_stopped = any(event.get("event") == "workflow_stopped" for event in trace)
    summaries: list[dict[str, Any]] = []
    for key, name in _AGENTS:
        events = [event for event in trace if event.get("agent") == key]
        completed = [event for event in events if event.get("event") == "agent_completed"]
        failures = [event for event in events if event.get("event") == "agent_error"]
        skipped = [event for event in events if event.get("event") == "agent_skipped"]
        started = [event for event in events if event.get("event") == "agent_started"]
        if completed:
            status = "Completed"
        elif failures:
            status = "Failed"
        elif skipped:
            status = "Skipped"
        elif started:
            status = "Started"
        elif workflow_stopped:
            status = "Not reached"
        else:
            status = "No event recorded"

        validation = next((event for event in reversed(events) if event.get("event") == "validation_passed"), None)
        activities = {
            "email_understanding": (
                f"Analyzed the source email and identified {validation.get('request_count')} customer request(s)."
                if validation and isinstance(validation.get("request_count"), int)
                else "Reviewed the source email; the request analysis did not complete."
            ),
            "customer_order": (
                "Checked customer identity and retrieved only requested, owner-scoped order facts."
                if completed else "No order lookup was run."
            ),
            "resolution_policy": (
                "Reviewed the applicable policy and support sources for the identified requests."
                if completed else "Policy review did not complete."
            ),
            "response_drafting": (
                "Prepared a customer response draft; it was not sent."
                if completed else "No validated response draft was produced."
            ),
        }
        result_detail = ""
        if key == "resolution_policy" and isinstance(final_result, dict):
            requests = final_result.get("requests")
            if isinstance(requests, list):
                categories = sorted({str(item.get("category")) for item in requests if isinstance(item, dict) and item.get("category")})
                result_detail = "Business outcome: " + (", ".join(_human_category(item) for item in categories) if categories else "not recorded")
        elif key == "customer_order" and validation and validation.get("status") == "identity_mismatch":
            result_detail = "Customer identity did not match; no order details were returned."
        elif key == "customer_order" and validation and validation.get("status") == "ambiguous_data":
            result_detail = "Customer records were ambiguous; no order details were returned."
        elif key == "customer_order" and skipped:
            reason = str(skipped[-1].get("reason", ""))
            result_detail = "Skipped because no account or order facts were needed." if "no order or account facts required" in reason else "Skipped by workflow routing."

        error = failures[-1] if failures else None
        error_category = error.get("category") if error else None
        validation_issue = error.get("validation_issue") if error else None
        if error_category == "StructuredOutputError":
            error_message = "The model response did not match required fields after a correction attempt. Downstream agents were not run."
        elif error_category == "LLMConfigurationError":
            error_message = "Provider configuration is unavailable. Check the local provider key and model settings."
        elif error_category == "LLMProviderError":
            failures_for_agent = error.get("provider_failures", []) if error else []
            provider_categories = {
                str(item[1]) for item in failures_for_agent
                if isinstance(item, (list, tuple)) and len(item) == 2
            }
            error_message = (
                "The primary model provider is rate-limited; the optional Gemini fallback is not configured. Try again later or configure Gemini."
                if "rate_limit" in provider_categories
                else "Configured model providers did not return a usable response. Check provider availability and try again later."
            )
        elif error_category:
            error_message = {
                "ResponseDraftError": "The draft did not pass safety checks after one correction attempt.",
                "EmailUnderstandingError": "The email analysis included a detail not supported by the source email.",
                "ResolutionPolicyError": "The policy result did not align with the verified request information.",
                "CustomerOrderError": "Customer or order verification could not complete safely.",
            }.get(error_category, "This step stopped because it could not complete safely.")
        elif skipped:
            error_message = str(skipped[-1].get("reason", "Skipped by the workflow."))
        elif status == "Not reached":
            error_message = "The workflow stopped before this agent executed; no agent event was recorded."
        else:
            error_message = None

        durations = [
            float(event["duration_seconds"])
            for event in events
            if isinstance(event.get("duration_seconds"), (int, float))
        ]
        summaries.append(
            {
                "key": key,
                "name": name,
                "status": status,
                "activity": activities[key],
                "error": error_message,
                "retry_count": sum(bool(event.get("retry")) for event in failures),
                "duration_seconds": sum(durations) if durations else None,
                "result_detail": result_detail,
            }
        )
    return summaries


def _human_category(category: str) -> str:
    return {
        "ANSWER_FROM_POLICY": "Policy-based response",
        "ORDER_INFORMATION": "Order information",
        "REFUND_ELIGIBLE": "Refund eligible; approval required",
        "REFUND_INELIGIBLE": "Refund not eligible",
        "NEEDS_MORE_INFORMATION": "More information needed",
        "ESCALATE": "Support-team review required",
        "NO_SOURCE_AVAILABLE": "No supported source available",
    }.get(category, "Outcome recorded")


def _human_decision(decision: str, reason_code: str = "", needs_human: bool = False) -> str:
    if reason_code == "IDENTITY_MISMATCH":
        return "Identity verification required"
    if reason_code == "REFUND_ELIGIBLE":
        return "Refund eligible — awaiting approval"
    if decision == "handover":
        return "Support-team review required"
    return "Customer response prepared"


def _status_tone(status: str) -> str:
    if status == "Completed":
        return "success"
    if status in {"Failed"}:
        return "failure"
    if status in {"Started", "Not reached", "Skipped"}:
        return "pending"
    return "neutral"


def _render_trace(trace: list[dict[str, Any]], final_result: dict[str, Any] | None = None) -> None:
    if not trace:
        st.info("No execution trace was returned for this item.")
        return
    st.markdown("#### Agent workflow")
    for summary in _agent_trace_summary(trace, final_result):
        tone = _status_tone(summary["status"])
        with st.container(border=True):
            st.markdown(
                f"<div class='agent-heading'><strong>{html.escape(summary['name'])}</strong> "
                f"<span class='agent-status {tone}'>{html.escape(summary['status'])}</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(summary["activity"])
            if summary["error"]:
                st.caption(summary["error"])
            if summary["retry_count"]:
                st.caption(f"A validation correction was attempted {summary['retry_count']} time(s).")
            if summary["duration_seconds"] is not None:
                st.caption(f"Recorded execution duration: {summary['duration_seconds']:.3f}s")
            if summary["result_detail"]:
                st.caption(summary["result_detail"])

    st.markdown("#### Workflow timeline")
    timeline_events = [
        event for event in trace
        if event.get("event") in {"run_started", "case_validated", "route", "identity_minimal_check", "final_decision", "final_schema_validation", "workflow_stopped", "failure"}
    ]
    for event in timeline_events:
        kind = event.get("event")
        if kind == "route":
            text = {
                "order_needed": "Checked customer identity and relevant order facts",
                "identity_only": "No account or order details were needed",
                "resolution_policy": "Moved to policy review",
                "draft": "Moved to response drafting",
                "finalize": "Prepared final decision",
                "fail": "Stopped after validation or execution failure",
            }.get(str(event.get("to")), "Workflow selected the next step")
        elif kind == "final_decision":
            text = "A customer response draft was prepared." if event.get("decision") in {"reply", "reply_with_refund"} else "The case was referred for support-team review."
        elif kind in {"workflow_stopped", "failure"}:
            text = "Workflow stopped safely; no unsupported customer response was produced."
        elif kind == "identity_minimal_check":
            text = "Customer identity check completed." if event.get("status") == "ok" else "Customer identity could not be verified."
        elif kind == "final_schema_validation":
            text = "Final decision passed output validation." if event.get("status") == "passed" else "Final decision did not pass output validation."
        else:
            text = kind.replace("_", " ").title()
        st.markdown(
            f"<div class='timeline-row'><span class='timeline-mark'></span>{html.escape(str(text))}</div>",
            unsafe_allow_html=True,
        )


def _render_result(entry: dict[str, Any], source_item: dict[str, Any] | None = None) -> None:
    result = entry.get("result")
    st.subheader("Processing result")
    if not isinstance(result, dict):
        st.error(entry.get("error_message") or "Processing failed. No customer reply was produced.")
    else:
        decision = _human_decision(str(result.get("decision", "")), str(result.get("reason_code", "")), bool(result.get("needs_human")))
        status = _processing_status(entry)
        st.markdown(
            f"<div class='decision-card'><span class='eyebrow'>BUSINESS OUTCOME</span><h3>{html.escape(decision)}</h3><span>{html.escape(status)}</span></div>",
            unsafe_allow_html=True,
        )
        request_items = result.get("requests", [])
        categories = sorted({str(item.get("category")) for item in request_items if isinstance(item, dict) and item.get("category")}) if isinstance(request_items, list) else []
        if categories:
            st.caption("Request outcome: " + ", ".join(_human_category(category) for category in categories))
        action = (
            "Complete Executive identity verification before preparing a send-ready response."
            if status == "Awaiting Verification"
            else "Obtain support-lead approval. No refund has been processed, and this response is not ready to send."
            if status == "Awaiting Approval"
            else "Review the case before treating the response as ready to send."
            if status == "Awaiting Human Review"
            else "The validated response is prepared and has not been sent."
            if status == "Ready to Send"
            else "No additional staff action is currently recorded."
        )
        st.info(f"Next action: {action}")
        if result.get("amount") is not None:
            st.metric("Refund amount under review", f"INR {result['amount']:,.2f}")
        citations = result.get("citations", [])
        if citations:
            source_types = []
            if any(str(value).startswith(("RP", "EP")) for value in citations):
                source_types.append("policy sources")
            if any(str(value).startswith("HA-") for value in citations):
                source_types.append("help articles")
            if any(re.fullmatch(r"[A-Z]{1,12}-\d{3,}", str(value)) for value in citations):
                source_types.append("verified order references")
            if source_types:
                st.caption("Grounded in " + ", ".join(source_types) + ".")
        _render_draft_controls(entry, source_item)
    with st.expander("Agent activity", expanded=True):
        _render_trace(entry.get("trace", []), result if isinstance(result, dict) else None)


def _body_preview(body: str, max_chars: int = 105) -> str:
    compact = " ".join(body.split())
    return compact if len(compact) <= max_chars else compact[: max_chars - 1].rstrip() + "…"


def _render_portal_verification(item: dict[str, Any]) -> None:
    status = item.get("identity_match_status")
    st.markdown("#### Customer Identity Verification")
    st.text(f"Sender email: {item.get('sender', 'Unavailable')}")
    st.caption(f"Database result: {item.get('matching_result', _matching_result_label(status or 'unavailable'))}")
    if status == "ok" and item.get("customer_record_name"):
        st.text(f"Matched customer record: {item['customer_record_name']}")

    decision = item.get("verification_status")
    if decision in {"approved", "rejected"}:
        if decision == "approved" and _portal_submission_is_verified(item):
            st.success("Identity Approved by Executive. The existing workflow will still check identity and order ownership.")
        else:
            st.error("Verification Rejected" if decision == "rejected" else "Verification Check Failed")
        st.text(f"Reviewer: {item.get('reviewer') or 'Unavailable'}")
        st.text(f"Review comment: {item.get('reviewer_comment') or 'No comment recorded'}")
        st.caption(f"Reviewed at {item.get('verification_timestamp') or 'time unavailable'}.")
        return
    if status == "ok":
        st.info("A customer record matches this email address. This does not prove who controls the address. Executive review is required before processing.")
        with st.form(f"verify_identity_form_{item['email_id']}"):
            reviewer = st.text_input("Executive reviewer name", placeholder="Name or local reviewer label")
            comment = st.text_area("Review comment", placeholder="Record how identity was independently checked.", max_chars=1000)
            independently_checked = st.checkbox("I independently checked the customer's identity outside this form.")
            verify = st.form_submit_button("Verify Customer", type="primary")
        if verify:
            try:
                _record_portal_verification(
                    item["email_id"], reviewer, outcome="approved", comment=comment,
                    independently_checked=independently_checked,
                )
            except (ValueError, DataToolError) as exc:
                st.error(str(exc))
            except OSError:
                st.error("The verification decision could not be saved locally.")
            else:
                st.success("Executive verification decision was saved locally.")
                st.rerun()
    elif status == "ambiguous_data":
        st.warning("Multiple customer records match this address. Do not process or access order details; reject this verification and investigate the records.")
    elif status == "identity_mismatch":
        st.warning("No customer record matches this sender. Processing and order access remain disabled.")
    else:
        st.error("The customer record check failed. No verification action is available until the data check works.")
    if status in {"identity_mismatch", "ambiguous_data"}:
        with st.form(f"unable_verify_form_{item['email_id']}"):
            reviewer = st.text_input("Executive reviewer name", placeholder="Name or local reviewer label", key=f"reject_reviewer_{item['email_id']}")
            comment = st.text_area("Review comment", placeholder="Explain why the identity could not be verified.", max_chars=1000, key=f"reject_comment_{item['email_id']}")
            reviewed = st.checkbox("I confirm this verification is rejected.", key=f"reject_confirm_{item['email_id']}")
            reject = st.form_submit_button("Reject Verification")
        if reject:
            if not reviewed:
                st.error("Confirm the rejection before saving this decision.")
            else:
                try:
                    _record_portal_verification(
                        item["email_id"], reviewer, outcome="rejected", comment=comment,
                        independently_checked=False,
                    )
                except (ValueError, DataToolError) as exc:
                    st.error(str(exc))
                except OSError:
                    st.error("The verification decision could not be saved locally.")
                else:
                    st.rerun()


def _render_inbox(view: str = "Inbox") -> None:
    st.subheader(view)
    all_items = _load_inbox()
    if view == "Needs Attention":
        all_items = [item for item in all_items if item.get("status") in {
            "Awaiting Verification", "Awaiting Executive Verification", "Verification Required",
            "AMBIGUOUS_CUSTOMER", "Verification Rejected", "Verification Check Failed", "Awaiting Approval",
            "Awaiting Human Review", "Processing Failed",
        }]

    mailbox, preview = st.columns([0.92, 1.65], gap="large")
    with mailbox:
        search_col, refresh_col = st.columns([4, 1])
        query = search_col.text_input("Search", placeholder="Sender, subject, or email ID", key="inbox_search")
        if refresh_col.button("Refresh", key="inbox_refresh", help="Reload local inbox and status records"):
            st.rerun()
        query_folded = query.strip().casefold()
        items = [
            item for item in all_items
            if not query_folded or query_folded in " ".join((item.get("sender", ""), item.get("subject", ""), item.get("email_id", ""))).casefold()
        ]
        st.caption(f"{len(items)} local message{'s' if len(items) != 1 else ''}")
        if not items:
            st.info("No local messages match this view or search.")
        else:
            with st.container(height=690, border=False):
                for item in items:
                    selected = st.session_state.get("inbox_selected") == item["email_id"]
                    with st.container(border=True):
                        st.text(f"{item.get('sender', 'Sender unavailable')} · {item.get('received_at', 'Date unavailable')}")
                        if st.button(
                            item.get("subject") or "(no subject)",
                            key=f"email_row_{item['email_id']}",
                            type="primary" if selected else "secondary",
                            width="stretch",
                        ):
                            st.session_state["inbox_selected"] = item["email_id"]
                            st.rerun()
                        st.text(_body_preview(item.get("body", item.get("message", ""))))
                        badge = f"<span class='status-badge' style='--badge-color:{_status_color(item['status'])}'>{html.escape(item['status'])}</span>"
                        if item.get("official_case_id"):
                            badge += f" <span class='official-badge'>Official UC4 sample</span>"
                        st.markdown(badge, unsafe_allow_html=True)

    selected_id = st.session_state.get("inbox_selected")
    item = next((value for value in items if value["email_id"] == selected_id), None)
    with preview:
        if item is None:
            st.markdown("### Message preview")
            st.info("Select a message from the list to review its details and available actions.")
            return
        st.markdown("### Message preview")
        st.markdown(f"<span class='status-badge' style='--badge-color:{_status_color(item['status'])}'>{html.escape(item['status'])}</span>", unsafe_allow_html=True)
        if item.get("official_case_id"):
            st.markdown("<span class='official-badge'>Official UC4 sample</span>", unsafe_allow_html=True)
        elif item["kind"] == "assignment":
            st.caption("Assignment email ? not one of the five official UC4 samples")
        st.subheader(item.get("subject") or "(no subject)")
        st.text(f"From: {item.get('sender', 'Unavailable')}\nReceived: {item.get('received_at', 'Unavailable')}\nEmail ID: {item['email_id']}")
        with st.container(border=True):
            st.text(item.get("body", item.get("message", "")))

        if item["kind"] == "portal_submission":
            _render_portal_verification(item)
            verified = _portal_submission_is_verified(item)
            if st.button("Proceed with AI", type="primary", disabled=not verified, key=f"proceed_{item['email_id']}"):
                with st.spinner("Running identity and ownership checks, policy review, and response drafting..."):
                    result, trace, error_type = _process_inbox_item(item)
                    history_entry = _store_processing(item, result=result, trace=trace, error_type=error_type)
                    st.session_state["latest_processing"] = history_entry
                st.rerun()
        else:
            if st.button("Proceed with AI", type="primary", key=f"proceed_{item['email_id']}"):
                with st.spinner("Running the existing multi-agent workflow..."):
                    result, trace, error_type = _process_inbox_item(item)
                    history_entry = _store_processing(item, result=result, trace=trace, error_type=error_type)
                    st.session_state["latest_processing"] = history_entry
                st.rerun()

        latest = st.session_state.get("latest_processing")
        if isinstance(latest, dict) and latest.get("email_id") == item["email_id"]:
            _render_result(latest, item)
        else:
            previous = next((entry for entry in reversed(_read_json_lines(HISTORY_FILE)) if entry.get("email_id") == item["email_id"]), None)
            if previous is not None:
                _render_result(previous, item)


def _render_history() -> None:
    st.subheader("Processing History")
    records = list(reversed(_read_json_lines(HISTORY_FILE)))
    if not records:
        st.info("No processing records have been saved yet.")
        return
    for entry in records:
        result = entry.get("result") if isinstance(entry.get("result"), dict) else None
        status = _processing_status(entry)
        decision = _human_decision(str(result.get("decision", "")), str(result.get("reason_code", "")), bool(result.get("needs_human"))) if result else "Processing failed"
        with st.container(border=True):
            st.text(f"{entry.get('subject', '(no subject)')} · {entry.get('email_id', '')}")
            st.caption(f"{entry.get('processed_at', 'Unknown time')} · {status} · {decision}")
            if entry.get("error_message"):
                st.warning(entry["error_message"])
            if result and result.get("draft_reply"):
                st.caption("A saved draft is available for authorized review.")


def _render_drafts() -> None:
    st.subheader("Drafts")
    records = list(reversed(list(_history_for_email().values())))
    inbox_items = {item.get("email_id"): item for item in _load_inbox()}
    records = [
        entry for entry in records
        if isinstance(entry.get("result"), dict)
        and isinstance(entry["result"].get("draft_reply"), str)
        and _has_verified_recipient({
            **entry,
            "recipient": entry.get("recipient") or (inbox_items.get(entry.get("email_id")) or {}).get("sender"),
        })
    ]
    if not records:
        st.info("No identity-verified customer drafts are ready for review.")
        return
    for entry in records:
        with st.container(border=True):
            st.text(f"{entry.get('subject', '(no subject)')} · {entry.get('email_id', '')}")
            st.caption(f"Saved {entry.get('processed_at', 'Unknown time')} ? {_processing_status(entry)}")
            source_item = inbox_items.get(entry.get("email_id"))
            _render_draft_controls(entry, source_item)


def _render_agent_activity() -> None:
    st.subheader("Agent Activity")
    st.caption(f"Execution log: {EXECUTION_LOG_FILE}")
    if EXECUTION_LOG_FILE.is_file():
        with st.expander("Recent execution log", expanded=False):
            try:
                with EXECUTION_LOG_FILE.open("r", encoding="utf-8") as handle:
                    lines = handle.readlines()[-80:]
            except (OSError, UnicodeError):
                st.info("The execution log could not be read.")
            else:
                safe_lines = []
                for line in lines:
                    parts = line.rstrip().split(" | ", 2)
                    if len(parts) != 3 or parts[1] not in {"INFO", "WARNING", "ERROR"}:
                        continue
                    if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:,\d{3})?", parts[0]):
                        continue
                    fields = parts[2].split()
                    if not fields or any(
                        not re.fullmatch(r"[A-Za-z_]+=[A-Za-z0-9_.-]+", field)
                        for field in fields
                    ):
                        continue
                    if not {"run_id", "case_id", "email_ref", "component", "event"}.issubset(
                        field.split("=", 1)[0] for field in fields
                    ):
                        continue
                    safe_lines.append(line)
                st.code("".join(safe_lines).rstrip() or "No safe execution events recorded yet.", language="text")
    else:
        st.caption("No execution log has been written yet.")
    records = [item for item in reversed(list(_history_for_email().values())) if item.get("trace")]
    if not records:
        st.info("No actual agent execution traces are available yet.")
        return
    for item in records:
        with st.expander(f"{item.get('email_id')} · {item.get('processed_at')}"):
            result = item.get("result") if isinstance(item.get("result"), dict) else None
            _render_trace(item["trace"], result)


def _render_evaluation() -> None:
    st.subheader("Evaluation")
    latest_by_case = _latest_by_key(HISTORY_FILE, "case_id")
    official_ids = {case.get("case_id") for case in _sample_cases().values()}
    history = [item for case_id, item in latest_by_case.items() if case_id in official_ids and isinstance(item.get("result"), dict)]
    if not history:
        st.info("No official UC4 sample case has a saved result to score yet.")
        st.caption("Evaluation uses saved results only; this screen will not trigger model calls.")
        return
    expected_dir = REPO_DIR / "samples" / "expected"
    rows = []
    for item in sorted(history, key=lambda value: str(value.get("case_id", ""))):
        case_id = item["case_id"]
        try:
            expected = json.loads((expected_dir / f"{case_id}.json").read_text(encoding="utf-8"))
            score = cli.score_case(item["result"], expected)
        except (OSError, UnicodeError, json.JSONDecodeError):
            score = 0.0
        rows.append({"Case": case_id, "Score": round(score, 2), "Status": _processing_status(item)})
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_overview() -> None:
    st.markdown('<div class="eyebrow">OPERATIONS SNAPSHOT</div>', unsafe_allow_html=True)
    st.title("Overview")
    items = _load_inbox()
    statuses = [item.get("status") for item in items]
    latest_history = list(_history_for_email().values())
    drafts = sum(
        isinstance(item.get("result"), dict)
        and bool(item["result"].get("draft_reply"))
        and _verified_recipient_from_trace(item.get("trace", []))
        and _processing_status(item) == "Ready to Send"
        for item in latest_history
    )
    counts = (
        ("Total emails", len(items)),
        ("Awaiting verification", sum(status in {"Awaiting Verification", "Awaiting Executive Verification", "Verification Required", "AMBIGUOUS_CUSTOMER", "Verification Check Failed"} for status in statuses)),
        ("Ready to Send", drafts),
        ("Awaiting review", sum(status == "Awaiting Human Review" for status in statuses)),
        ("Failed processing", sum(status == "Processing Failed" for status in statuses)),
        ("Refund approvals pending", sum(status == "Awaiting Approval" for status in statuses)),
    )
    columns = st.columns(len(counts))
    for column, (label, value) in zip(columns, counts):
        column.metric(label, value)
    st.caption("Counts reflect local inbox records and saved processing history. Prepared responses are not sent by this application.")
    latest = sorted(latest_history, key=lambda item: str(item.get("processed_at", "")), reverse=True)[:5]
    if latest:
        st.markdown("### Recent processing")
        for entry in latest:
            result = entry.get("result") if isinstance(entry.get("result"), dict) else None
            outcome = _human_decision(str(result.get("decision", "")), str(result.get("reason_code", "")), bool(result.get("needs_human"))) if result else "Processing failed"
            with st.container(border=True):
                st.text(f"{entry.get('subject', '(no subject)')} · {entry.get('email_id', '')}")
                st.caption(f"{entry.get('processed_at', 'Unknown time')} ? {_processing_status(entry)} ? {outcome}")
    else:
        st.info("Select Inbox to review a local email or one of the five official UC4 samples.")


def _sidebar_item(label: str, selected: str) -> None:
    if st.sidebar.button(
        label,
        key=f"exec_nav_{label.casefold().replace(' ', '_')}",
        type="primary" if label == selected else "secondary",
        width="stretch",
    ):
        st.session_state["executive_section"] = label
        st.rerun()


def _render_executive_dashboard() -> None:
    sections = ("Overview", "Inbox", "Processing History", "Drafts", "Needs Attention", "Agent Activity", "Evaluation")
    selected = st.session_state.get("executive_section", "Overview")
    if selected not in sections:
        selected = "Overview"
        st.session_state["executive_section"] = selected
    with st.sidebar:
        st.markdown("<div class='sidebar-brand'>LUMORA<br><span>AI SUPPORT</span></div>", unsafe_allow_html=True)
        st.markdown("<div class='sidebar-group'>Operations</div>", unsafe_allow_html=True)
        for label in ("Overview", "Inbox", "Needs Attention", "Drafts"):
            _sidebar_item(label, selected)
        st.markdown("<div class='sidebar-group'>Records</div>", unsafe_allow_html=True)
        for label in ("Processing History", "Agent Activity", "Evaluation"):
            _sidebar_item(label, selected)

    st.markdown('<div class="eyebrow">INTERNAL WORKSPACE</div>', unsafe_allow_html=True)
    st.title("Lumora Home Support")
    if selected == "Overview":
        _render_overview()
    elif selected in {"Inbox", "Needs Attention"}:
        _render_inbox(selected)
    elif selected == "Processing History":
        _render_history()
    elif selected == "Drafts":
        _render_drafts()
    elif selected == "Agent Activity":
        _render_agent_activity()
    else:
        _render_evaluation()


def main() -> None:
    st.set_page_config(page_title="Lumora AI Support", page_icon="✦", layout="wide")
    st.markdown(
        """
        <style>
        :root { color-scheme: light; }
        .stApp { background: #F3F7FB; color: #17365D; }
        [data-testid="stHeader"] { background: rgba(243,247,251,.96); }
        .block-container { max-width: 1440px; padding-top: 1.65rem; padding-bottom: 2rem; }
        h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] { color: #17365D; }
        h1, h2, h3 { letter-spacing: -.025em; }
        .eyebrow { color: #456789; font-size: .72rem; font-weight: 750; letter-spacing: .16em; margin-bottom: .45rem; }
        .sidebar-brand { color: #FFFFFF; font-size: 1.15rem; font-weight: 800; letter-spacing: .08em; line-height: 1.2; padding: .5rem .35rem 1.2rem; }
        .sidebar-brand span { color: #BFD8F2; font-size: .72rem; letter-spacing: .2em; }
        .sidebar-group { color: #BFD8F2; font-size: .72rem; font-weight: 750; letter-spacing: .12em; margin: 1.1rem .55rem .35rem; text-transform: uppercase; }
        section[data-testid="stSidebar"] { background: #17365D; }
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p { color: #EAF3FC; }
        section[data-testid="stSidebar"] button[kind="secondary"] { background: transparent; border-color: transparent; color: #FFFFFF !important; text-align: left; }
        section[data-testid="stSidebar"] button[kind="secondary"] p { color: #FFFFFF !important; }
        section[data-testid="stSidebar"] button[kind="secondary"]:hover { background: #244A76; border-color: #5681AD; }
        section[data-testid="stSidebar"] button[kind="primary"] { background: #D5E8FA; border-color: #D5E8FA; color: #17365D !important; text-align: left; }
        section[data-testid="stSidebar"] button[kind="primary"] p { color: #17365D !important; font-weight: 700; }
        button[kind="primary"] { background: #2563A6; border-color: #2563A6; color: #FFFFFF; }
        button[kind="primary"] p { color: #FFFFFF; }
        button[kind="secondary"] { color: #17365D; border-color: #B8CDE1; background: #FFFFFF; }
        button[kind="secondary"] p { color: #17365D; }
        button:focus-visible { outline: 3px solid #8CB8E2 !important; outline-offset: 2px; }
        div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] { border-color: #D5E3F0; background-color: #FFFFFF; border-radius: 14px; }
        div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D5E3F0; border-radius: 12px; padding: .9rem 1rem; }
        .status-badge, .official-badge { display: inline-block; border: 1px solid #C9D9E8; border-radius: 999px; padding: .22rem .62rem; margin: .15rem .25rem .55rem 0; font-size: .76rem; font-weight: 650; }
        .status-badge { color: var(--badge-color); background: #FFFFFF; }
        .official-badge { color: #17365D; background: #EAF3FC; border-color: #BFD8F2; }
        .decision-card { background: #EAF3FC; border: 1px solid #BFD8F2; border-radius: 14px; padding: 1rem 1.25rem; margin: .5rem 0 1rem; }
        .decision-card h3 { color: #17365D; margin: .15rem 0; }
        .agent-heading { display: flex; align-items: center; justify-content: space-between; gap: .75rem; color: #17365D; }
        .agent-status { border-radius: 999px; padding: .2rem .6rem; font-size: .74rem; font-weight: 750; white-space: nowrap; }
        .agent-status.success { background: #E5F4EA; color: #17643A; }
        .agent-status.failure { background: #FDE8E7; color: #A12622; }
        .agent-status.pending { background: #FFF3D6; color: #805400; }
        .agent-status.neutral { background: #EAF3FC; color: #435C77; }
        .timeline-row { border-left: 2px solid #B8CDE1; margin: .15rem 0 .15rem .5rem; padding: .45rem .75rem; color: #17365D; background: #FFFFFF; }
        .timeline-mark { display: inline-block; width: .45rem; height: .45rem; border-radius: 50%; background: #2563A6; margin-right: .6rem; vertical-align: .08rem; }
        .email-preview { color: #455E78; font-size: .86rem; }
        footer { visibility: hidden; height: 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div class='eyebrow'>LUMORA HOME</div>", unsafe_allow_html=True)
    role = st.radio("Choose workspace", ["Customer Portal", "Executive Dashboard"], horizontal=True, key="workspace")
    if role == "Customer Portal":
        _render_portal()
    else:
        _render_executive_dashboard()


if __name__ == "__main__":
    main()
