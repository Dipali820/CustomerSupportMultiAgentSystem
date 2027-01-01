# Customer Support Multi-Agent System

A local customer-support inbox workflow for the fictional Lumora Home store.
The application reads a customer email, identifies each active request,
retrieves verified customer/order facts, applies policy and help sources,
prepares one validated response draft, and saves a structured decision.

## Problem statement

Support emails may contain several requests and quoted history. A general
single-prompt workflow can miss separate requests, apply order details to the
wrong request, or make unsupported business promises. This project assigns
focused tasks to specialist agents and uses a deterministic orchestrator to
select the required path, validate each handoff, and preserve the final result.

## Key features

- Four specialist agents coordinated by a LangGraph workflow.
- Conditional order lookup: order facts are retrieved only when needed.
- Shared, read-only SQLite and Markdown data tools.
- Parameterized queries, customer identity checks, and order ownership checks.
- Groq primary provider with an optional Gemini fallback.
- Structured JSON output, local Pydantic validation, bounded provider retry,
  and one correction attempt for eligible agent validation failures.
- Streamlit Customer Portal and Executive Dashboard with local manual identity
  verification.
- CLI run and evaluation commands.
- Safe execution and model-call metadata logging.
- Draft-only response workflow: it does not send email or execute refunds,
  cancellations, replacements, or approvals.

## Architecture

```mermaid
flowchart LR
  Portal["Customer Portal"] --> UI["Streamlit UI"]
  Executive["Executive Dashboard"] --> UI
  UI --> Orch["LangGraph Orchestrator"]
  Orch --> Email["Email Understanding Agent"]
  Email --> Route{"Order facts needed?"}
  Route -->|yes| Order["Customer & Order Agent"]
  Route -->|no| Identity["Minimal identity check; skip order agent"]
  Order --> Policy["Resolution & Policy Agent"]
  Identity --> Policy
  Policy --> Draft["Response Drafting Agent"]
  Draft --> Final["Final output validation"]
  Final --> Save["CLI JSON / local UI history"]
  Email --> MC["Shared ModelClient"]
  Policy --> MC
  Draft --> MC
  MC --> Groq["Groq primary"]
  MC -. configured fallback .-> Gemini["Gemini fallback"]
  Email --> Tools["Shared read-only data tools"]
  Order --> Tools
  Policy --> Tools
  Draft --> Tools
  Tools --> DB[("SQLite: customers, products, orders, shipments, refunds")]
  Tools --> EmailDocs["Markdown customer emails"]
  Tools --> Help["Markdown help articles"]
  Tools --> Rules["Refund/escalation policies and tone guide"]
  Orch --> Logs["Execution log"]
  MC --> Logs
```

The full architecture and routing notes are in docs/architecture.md.

## Multi-agent workflow

1. The CLI or Executive Dashboard provides a case ID and email ID.
2. The orchestrator validates the case and invokes Email Understanding.
3. If a request needs order data, Customer & Order verifies identity and
   ownership before returning order facts. Otherwise the order agent is skipped
   and the orchestrator uses the minimal identity check.
4. Resolution & Policy applies deterministic policy rules, consults help
   articles, and uses the model only for ambiguous escalation interpretation.
5. Response Drafting receives the original email context and grounded upstream
   results, then returns one structured complete draft.
6. Agent contracts and final output are validated. Eligible validation failures
   receive one correction attempt.
7. The CLI writes the result to --out. The UI appends a local processing
   history entry. Workflow metadata is logged.

## Agent responsibilities

### Email Understanding Agent

Reads the complete source email through shared tools, separates current,
independent requests from resolved quoted history, classifies intent, and
extracts only explicitly supported details.

### Customer & Order Agent

Verifies the sender against the customer record. It retrieves an order bundle
only through shared tools and only when ownership matches. It does not decide
eligibility or take action.

### Resolution & Policy Agent

Applies the supplied refund and escalation rules and returns one resolution per
request. It cites source policy sections and returned help-article IDs.
Refund-eligible results require human approval.

### Response Drafting Agent

Loads the supplied tone guide and prepares one customer-facing response based
only on verified facts and resolutions. It checks request coverage, greeting
and sign-off structure, unsupported details, and unapproved promises.

## Technology stack

- Python 3.12.
- LangGraph 1.3.6 for deterministic conditional orchestration.
- Pydantic 2.14.4 for agent and final structured validation.
- OpenAI Python SDK 3.77.0 for both OpenAI-compatible providers.
- python-dotenv 1.2.5 for local environment loading.
- Streamlit 1.69.0 for the local portal and dashboard.
- SQLite via Python's standard-library sqlite3 module; Markdown documents
  accessed through shared tools.

All packages and transitive dependencies are pinned in requirements.txt.
Model IDs are configurable locally; no model ID is hardcoded in agent logic.

## Project directory structure

```text
code/
  .env.example
  AI_USAGE.md
  README.md
  requirements.txt
  app/
    __main__.py
    data_tools.py
    model_client.py
    orchestrator.py
    ui.py
    agents/
      email_understanding/
      customer_order/
      resolution_policy/
      response_drafting/
  docs/
    architecture.md
  tests/
    cases/       ten case inputs
    expected/    scored expectations
```

The assignment data pack remains alongside code: data/, docs/, samples/, and
schema/. Source data files are not modified by the application.

## Prerequisites

- Python 3.12.
- Access to the AZ4C assignment data pack.
- A Groq API key and a Groq model available to that account for live runs.
- Gemini is optional and requires its own key and model to serve as fallback.
- Internet access is required only for runtime provider calls, not for offline
  tests or local data tools.

## Virtual environment setup

From PowerShell:

```powershell
cd C:\\path\\to\\AZ4C_CustomerSupportInbox\\code
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

For Linux or macOS:

```bash
cd /path/to/AZ4C_CustomerSupportInbox/code
python3.12 -m venv .venv
source .venv/bin/activate
```

This workspace already has a Python 3.12.2 environment at code/.venv.

## Install dependencies

```bash
python -m pip install -r requirements.txt
```

The local dependency check is:

```bash
python -m pip check
```

## Environment variables

For a fresh local setup, copy .env.example to .env and enter credentials only
in that local ignored file:

```powershell
Copy-Item .env.example .env
```

The required variable names are:

| Variable | Purpose |
| --- | --- |
| PRIMARY_LLM_PROVIDER | Set to groq for the primary provider. |
| FALLBACK_LLM_PROVIDER | Set to gemini to enable fallback selection. |
| GROQ_API_KEY | Groq credential; keep local and private. |
| GROQ_MODEL | Model ID available to the Groq account. |
| GROQ_BASE_URL | OpenAI-compatible Groq endpoint. |
| GEMINI_API_KEY | Optional Gemini credential. |
| GEMINI_MODEL | Gemini model ID available to the account. |
| GEMINI_BASE_URL | OpenAI-compatible Gemini endpoint. |

The example file uses the configured endpoints:

- Groq: https://api.groq.com/openai/v1
- Gemini: https://generativelanguage.googleapis.com/v1beta/openai

Model names and keys in .env.example are blank. A missing Gemini key does not
block a configured Groq primary. Gemini is only operational when its key and
model are both configured. No live Gemini behavior is claimed here.

## Provider configuration

The shared OpenAI SDK is used for both providers. Groq is attempted first.
For provider transport/rate-limit failures, the client performs its bounded
retry and then attempts Gemini if Gemini is configured. Request/schema errors
are not treated as provider outages. Each actual provider attempt logs the
run, agent, provider, model, attempt, safe outcome/category, and duration.
Prompts and model response text are excluded from logs.

## Start Streamlit UI

From the code directory with the virtual environment active:

```powershell
streamlit run app\\ui.py
```

Open the local URL printed by Streamlit. The Customer Portal saves submissions
locally. A customer-record match alone does not verify the sender; Executive
review is required before a portal submission can enter AI processing.

## CLI usage

Run one case from code/:

```powershell
python -m app run --case ..\\samples\\UC4-S01.json --out out\\UC4-S01.json
```

The result JSON follows schema/result.schema.json.

Optional DATA_DIR override from code/:

```powershell
$env:DATA_DIR = ".."
python -m app run --case ..\\samples\\UC4-S01.json --out out\\UC4-S01.json
Remove-Item Env:DATA_DIR
```

DATA_DIR defaults to the project root resolved from the application location,
so the override is not needed for the supplied layout.

The CLI approval command retains its assignment interface but returns a
controlled unsupported response. It does not resume a workflow or perform a
refund.

## Evaluation

Ten case files are kept in tests/cases/ and their expected criteria in
tests/expected/. From code/:

```powershell
python -m app eval --cases tests/cases
```

Each case is scored independently against its expected decision, reason,
amount/tolerance, required citations, human-review flag, request count and
categories, plus configured draft-content checks. A failed case receives
0.00; the overall percentage is the average of individual case scores.
Evaluation calls the configured LLM providers and may consume API quota.

## Running tests

Offline tests use mocked model and tool responses:

```powershell
python -m unittest discover -s tests -v
```

The tests do not make provider API requests.

## Execution logging

The log path is:

```text
out/logs/agent_execution.log
```

Each CLI run starts a fresh log. An eval invocation truncates the log once and
appends all case events. UI processing uses the same logging configuration.
Events cover workflow and case start, routing, agent start/completion/failure,
validation, retries, final decisions, and saved UI decisions. Provider-call
events include actual-call metadata. Email bodies, credentials, prompts, and
raw provider responses are not logged. The Executive Dashboard's Agent
Activity view exposes the log location and a filtered view of safe events.

## Customer identity verification

Assignment emails are checked against the customer table through shared
read-only tools. Order details are returned only after identity and ownership
checks. A database email match is not proof that a person controls the address.
Portal submissions therefore require a locally recorded Executive manual
verification before processing; the UI has no staff login or authentication.

## Human review and approval

The support policy requires a support lead to approve eligible refunds. Legal
and other escalation policy triggers require human handover. This project
records those outcomes and drafts appropriate communication; it does not
execute refunds or cancellations, send email, or resume an approval through
the CLI. The Customer Portal and dashboard are local demonstration features.

## Example workflow

An incoming shipment question is identified by Email Understanding. Because it
needs order facts, the orchestrator routes it to Customer & Order. That agent
verifies the sender and order ownership, then returns shipment facts through
shared tools. Resolution & Policy checks the relevant source rules and
articles. Response Drafting prepares one grounded email, and the orchestrator
validates and saves the final JSON decision. The UI labels a fully validated
draft Ready to Send while clearly showing that it has not been sent.

## Evaluation dataset

The ten evaluation IDs and their focus are:

| Case | Purpose |
| --- | --- |
| UC4-S01 | Policy/help answer with a required article citation. |
| UC4-S02 | Refund eligibility with support-lead approval and amount. |
| UC4-S03 | Order inquiry with a verified order citation. |
| UC4-S04 | Three independent requests with distinct outcomes and citations. |
| UC4-S05 | Sender identity mismatch with no order disclosure. |
| UC4-S06 | Cancellation request while a verified shipment is pending. |
| UC4-S07 | Shipment status and verified tracking number. |
| UC4-S08 | Return/refund request inside the policy window; approval required. |
| UC4-S09 | Electronics refund request outside the 14-day policy window. |
| UC4-S10 | Quoted return request withdrawn; answer only the current shipment question. |

UC4-S01 through UC4-S05 preserve the official input and expected files in
samples/ and samples/expected/. Matching copies are placed in tests/ for the
single ten-case evaluation command. UC4-S06 through UC4-S10 reference existing
assignment emails and verified data; no new customer, order, or policy facts
are invented.

## Known limitations

- The exact provider model and structured JSON compatibility must be verified
  for the account used to run the evaluation.
- Gemini fallback requires a key and model and has not been live-tested here.
- Provider-generated evaluation results can vary; run the evaluation with the
  intended credentials and retain its actual score output.
- The UI's Executive verification is a local workflow, not a staff identity
  system.
- Approval resumption and actual business actions are not implemented.
- The application does not create an email ticket in an external helpdesk.

## Demo instructions (3–5 minutes)

1. Start Streamlit and open Executive Dashboard → Inbox.
2. Select official case UC4-S04 and show its email preview.
3. Click Proceed with AI and narrate the recorded route and agent activity.
4. Review the final decision, citations, approval state, and complete draft.
5. Show that the draft is prepared but unsent, then open Agent Activity and
   point to out/logs/agent_execution.log.
6. If time remains, open Evaluation to show saved case results; do not claim
   scores unless a real evaluation was run with the configured provider.
