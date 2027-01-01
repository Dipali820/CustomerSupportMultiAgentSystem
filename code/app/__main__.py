"""Entry point for your system. Run these from the code/ folder:

    python -m app run --case ../samples/UC4-S01.json --out out/UC4-S01.json
    python -m app run --case <case.json> --out <result.json> --auto-approve
    python -m app approve <run_id> --action approve|reject|change
    python -m app eval --cases tests/cases

Keep the command names and options. Everything behind them is yours to build,
in this package or in modules it imports.

eval writes tests/score.json when it runs tests/cases, in this format:
    {"cases": 20, "score": 85.0, "per_case": [{"case_id": "...", "score": 1.0}]}
score is 0 to 100; each per_case score is 0 to 1.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent


def load_env_file(path: Path) -> None:
    """Load KEY=value lines from code/.env. Variables already set take priority."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env_file(CODE_DIR / ".env")

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR))
_CLI_LOGGER = logging.getLogger("app.cli")


def configure_logging(mode: str = "run") -> Path:
    """Configure safe terminal and file traces once for a CLI/UI invocation.

    Each invocation starts a fresh log file. An eval invocation calls this once
    before its loop, so all case traces append to the same file.
    """
    if mode not in {"run", "eval"}:
        raise ValueError("logging mode must be 'run' or 'eval'")
    log_path = CODE_DIR / "out" / "logs" / "agent_execution.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    application_logger = logging.getLogger("app")
    application_logger.setLevel(logging.INFO)
    application_logger.propagate = False
    for handler in tuple(application_logger.handlers):
        if getattr(handler, "_az4c_execution_handler", False):
            application_logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    terminal_handler = logging.StreamHandler()
    for handler in (file_handler, terminal_handler):
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        handler._az4c_execution_handler = True  # type: ignore[attr-defined]
        application_logger.addHandler(handler)
    application_logger.info("execution_log_started mode=%s", mode)
    return log_path


def run_case(case: dict, auto_approve: bool) -> dict:
    """Run one case through the LangGraph orchestrator and validate its result."""
    from .orchestrator import run_case as orchestrate

    if not isinstance(case, dict):
        raise ValueError("Case input must be a JSON object")
    result = orchestrate(case, auto_approve)
    _validate_result(result)
    return result


def approve(run_id: str, action: str) -> None:
    """Report that approval resumption is unavailable; perform no action."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if action not in {"approve", "reject", "change"}:
        raise ValueError("action must be approve, reject, or change")
    raise NotImplementedError(
        "Approval resumption is not implemented; no refund or other action was taken."
    )


def score_case(result: dict, expected: dict) -> float:
    """Score the explicit fields in an assignment expected-answer record."""
    if not isinstance(result, dict) or not isinstance(expected, dict):
        return 0.0
    checks: list[bool] = []

    if "decision" in expected:
        checks.append(result.get("decision") == expected["decision"])
    if "reason_code" in expected:
        accepted = expected["reason_code"]
        if isinstance(accepted, str):
            accepted = [accepted]
        checks.append(isinstance(accepted, list) and result.get("reason_code") in accepted)
    if "amount" in expected:
        wanted = expected["amount"]
        actual = result.get("amount")
        if wanted is None:
            checks.append(actual is None)
        elif isinstance(wanted, dict):
            target = wanted.get("value")
            tolerance = wanted.get("tolerance", 0)
            checks.append(
                isinstance(target, (int, float))
                and not isinstance(target, bool)
                and isinstance(tolerance, (int, float))
                and not isinstance(tolerance, bool)
                and isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and abs(actual - target) <= tolerance
            )
        else:
            checks.append(
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and isinstance(wanted, (int, float))
                and not isinstance(wanted, bool)
                and actual == wanted
            )
    if "must_cite" in expected:
        required = expected["must_cite"]
        citations = result.get("citations")
        checks.append(
            isinstance(required, list)
            and isinstance(citations, list)
            and all(item in citations for item in required)
        )
    if "needs_human" in expected:
        checks.append(result.get("needs_human") is expected["needs_human"])
    if "request_count" in expected:
        requests = result.get("requests")
        wanted_count = expected["request_count"]
        checks.append(
            isinstance(wanted_count, int)
            and not isinstance(wanted_count, bool)
            and isinstance(requests, list)
            and len(requests) == wanted_count
        )
    if "request_categories" in expected:
        wanted_categories = expected["request_categories"]
        requests = result.get("requests")
        actual_categories = (
            [item.get("category") for item in requests if isinstance(item, dict)]
            if isinstance(requests, list)
            else None
        )
        checks.append(
            isinstance(wanted_categories, list)
            and all(isinstance(value, str) for value in wanted_categories)
            and actual_categories is not None
            and sorted(actual_categories) == sorted(wanted_categories)
        )
    if "draft_must_contain" in expected:
        required_phrases = expected["draft_must_contain"]
        draft = result.get("draft_reply")
        if isinstance(required_phrases, list):
            checks.extend(
                isinstance(draft, str) and isinstance(phrase, str) and phrase.casefold() in draft.casefold()
                for phrase in required_phrases
            )
        else:
            checks.append(False)
    if "draft_must_not_contain" in expected:
        forbidden_phrases = expected["draft_must_not_contain"]
        draft = result.get("draft_reply")
        if isinstance(forbidden_phrases, list):
            checks.extend(
                isinstance(draft, str) and isinstance(phrase, str) and phrase.casefold() not in draft.casefold()
                for phrase in forbidden_phrases
            )
        else:
            checks.append(False)

    return sum(checks) / len(checks) if checks else 0.0


def _resolve_cli_path(value: str | Path) -> Path:
    """Resolve CLI paths from the caller's directory, then documented project roots."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    candidates = (Path.cwd() / path, CODE_DIR / path, REPO_DIR / path)
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def _validate_result(result: Any) -> None:
    """Check the assignment schema's required fields, types, and enumerations."""
    if not isinstance(result, dict):
        raise ValueError("Orchestrator result must be a JSON object")
    required = {
        "case_id", "decision", "reason_code", "amount", "citations", "needs_human", "trace_id"
    }
    if not required.issubset(result):
        raise ValueError("Orchestrator result is missing schema-required fields")
    if not isinstance(result["case_id"], str) or not isinstance(result["trace_id"], str):
        raise ValueError("Result case_id and trace_id must be strings")
    if not isinstance(result["decision"], str) or result["decision"] not in {"reply", "reply_with_refund", "handover"}:
        raise ValueError("Result decision is not allowed by schema/result.schema.json")
    if not isinstance(result["reason_code"], str) or result["reason_code"] not in {
        "RESOLVED", "REFUND_ELIGIBLE", "REFUND_NOT_ELIGIBLE",
        "IDENTITY_MISMATCH", "LEGAL_OR_ESCALATION", "NO_SOURCE_AVAILABLE",
    }:
        raise ValueError("Result reason_code is not allowed by schema/result.schema.json")
    amount = result["amount"]
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float))):
        raise ValueError("Result amount must be a number or null")
    if not isinstance(result["citations"], list) or not all(isinstance(item, str) for item in result["citations"]):
        raise ValueError("Result citations must be an array of strings")
    if not isinstance(result["needs_human"], bool):
        raise ValueError("Result needs_human must be a boolean")
    if "requests" in result and (
        not isinstance(result["requests"], list)
        or not all(isinstance(item, dict) for item in result["requests"])
    ):
        raise ValueError("Result requests must be an array of objects")
    if "refund" in result and result["refund"] is not None and not isinstance(result["refund"], dict):
        raise ValueError("Result refund must be an object or null")
    if "draft_reply" in result and not isinstance(result["draft_reply"], str):
        raise ValueError("Result draft_reply must be a string")
    if "tags" in result and (
        not isinstance(result["tags"], list)
        or not all(isinstance(item, str) for item in result["tags"])
    ):
        raise ValueError("Result tags must be an array of strings")
    if "priority" in result and (
        not isinstance(result["priority"], str) or result["priority"] not in {"P1", "P2", "P3"}
    ):
        raise ValueError("Result priority is not allowed by schema/result.schema.json")


def cmd_run(args) -> None:
    case_path = _resolve_cli_path(args.case)
    out = Path(args.out).expanduser()
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"Case file not found: {case_path}", file=sys.stderr)
        _CLI_LOGGER.error("case_load_failed category=not_found")
        raise SystemExit(2) from None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        reason = "malformed JSON" if isinstance(exc, json.JSONDecodeError) else "could not read case file"
        print(f"Cannot load case file ({reason}): {case_path}", file=sys.stderr)
        _CLI_LOGGER.error("case_load_failed category=%s", reason.replace(" ", "_"))
        raise SystemExit(2) from None
    try:
        result = run_case(case, args.auto_approve)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        print(f"Run failed ({type(exc).__name__}); no result was written.", file=sys.stderr)
        case_id = case.get("case_id") if isinstance(case, dict) else None
        _CLI_LOGGER.error("cli_run_failed case_id=%s category=%s", case_id or "unavailable", type(exc).__name__)
        raise SystemExit(1) from None


def cmd_eval(args) -> None:
    cases_dir = _resolve_cli_path(args.cases).resolve()
    if not cases_dir.is_dir():
        print(f"Cases folder not found: {cases_dir}", file=sys.stderr)
        raise SystemExit(2)
    expected_dir = cases_dir / "expected"
    if not expected_dir.is_dir():
        expected_dir = cases_dir.parent / "expected"
    per_case = []
    for case_file in sorted(cases_dir.glob("*.json")):
        case_id = case_file.stem
        try:
            case = json.loads(case_file.read_text(encoding="utf-8"))
            if not isinstance(case, dict):
                raise ValueError("case JSON must be an object")
            case_id = str(case.get("case_id") or case_id)
            expected = json.loads((expected_dir / case_file.name).read_text(encoding="utf-8"))
            result = run_case(case, auto_approve=True)
            out = CODE_DIR / "out" / case_file.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            score = score_case(result, expected)
        except Exception as exc:
            print(f"{case_id}: failed ({type(exc).__name__})", file=sys.stderr)
            _CLI_LOGGER.error("eval_case_failed case_id=%s category=%s", case_id, type(exc).__name__)
            score = 0.0
        per_case.append({"case_id": case_id, "score": round(score, 2)})
        print(f"{case_id}  {score:.2f}")
    total = round(100 * sum(c["score"] for c in per_case) / len(per_case), 1) if per_case else 0.0
    print(f"Score: {total}% over {len(per_case)} cases")
    if cases_dir.is_relative_to(CODE_DIR / "tests"):
        report = {"cases": len(per_case), "score": total, "per_case": per_case}
        (CODE_DIR / "tests" / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def cmd_approve(args) -> None:
    try:
        approve(args.run_id, args.action)
    except NotImplementedError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app", description="UC4: Customer support inbox")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run one case end to end and write the result")
    p.add_argument("--case", required=True, help="case JSON file")
    p.add_argument("--out", required=True, help="where to write the result JSON")
    p.add_argument("--auto-approve", action="store_true", help="approve at the approval step without waiting")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("eval", help="run every case in a folder and print the score")
    p.add_argument("--cases", required=True, help="folder of case JSON files")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("approve", help="resume a paused run")
    p.add_argument("run_id")
    p.add_argument("--action", required=True, choices=["approve", "reject", "change"])
    p.set_defaults(func=cmd_approve)

    args = parser.parse_args()
    if args.command in {"run", "eval"}:
        configure_logging(args.command)
    args.func(args)


if __name__ == "__main__":
    main()
