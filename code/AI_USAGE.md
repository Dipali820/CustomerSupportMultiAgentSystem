# AI Usage

## AI-assisted development

OpenAI Codex in the IDE was used during this work to inspect the assignment
pack and application, plan changes, edit Python and documentation, and help
design and run offline tests. The developer reviewed the changes and test
results. No Claude Code, Cursor, or GitHub Copilot work is claimed here; add
any other tools used independently before submission.

The supplied AZ4C activity-tracking configuration was preserved. It records
assignment activity according to the provided tracking script and editor
settings. This file does not replace those records.

## Runtime language models

The application uses the shared OpenAI Python SDK against OpenAI-compatible
provider endpoints:

- Groq is the configured primary provider.
- Gemini is an optional fallback when its API key and model are configured.

Provider names, model IDs, and base URLs are read from local environment
variables. The committed .env.example contains blank key and model
placeholders. No credential is stored in application source or this document.
The configuration supports both providers; this document does not claim that
Gemini was live-tested.

## Agent and orchestration responsibilities

- **Email Understanding** reads the source email through read_email(),
  separates independent requests, and returns validated structured output.
- **Customer & Order** verifies identity and retrieves only owned order facts
  through shared data tools.
- **Resolution & Policy** applies the supplied refund and escalation policies,
  deterministic checks, and sourced help articles to each request.
- **Response Drafting** prepares one grounded customer reply and validates
  request coverage, greetings/sign-off, citations leakage, unsupported claims,
  and policy-sensitive promises.
- **The LangGraph Orchestrator** validates stage contracts, conditionally routes
  to order lookup or a minimal identity check, retries eligible validation
  failures once, and validates the final JSON result.

Specialists do not access SQLite or source CSV files directly. The shared
data-access layer reads the local SQLite database and Markdown email, help,
policy, and tone documents.

## Validation, retries, and persistence

Provider transport retries and fallback are separate from agent validation
correction. Provider requests log safe metadata only: run, agent, provider,
model, attempt, outcome/category, and duration where available. Prompts,
response text, credentials, and customer email bodies are not logged.

Agent output is validated locally with Pydantic and deterministic checks. An
eligible correction failure may trigger one agent retry with a correction
instruction. Invalid structured output does not cause provider fallback.

The CLI saves each successful result to the path provided with --out.
Evaluation saves case outputs under out/. Streamlit stores local processing
history under out/ui_processing_history.jsonl. Workflow events are written
to out/logs/agent_execution.log.

## Identity and human boundaries

A database email match is not proof that a person controls that address.
Customer Portal submissions remain local and require an Executive's manual
verification record before they can enter the workflow. The application still
checks sender identity and order ownership during processing.

Refund eligibility is a recommendation that requires support-lead approval.
The project does not execute refunds, cancellations, replacements, or outbound
email delivery. Its approve CLI command reports that resuming an approval is
unsupported and performs no action. --auto-approve does not execute a
business action.

## Synthetic data and mocked behavior

The supplied Lumora Home customers, orders, products, shipments, emails, and
policies are fictional assignment data. Offline tests mock model responses and
selected tools; those tests do not represent live provider behavior. Customer
Portal verification is a local demonstration workflow, not an authenticated
staff identity service.

## Limitations

- The local UI has no staff login or authorization layer.
- Provider compatibility depends on the chosen account's model access and
  structured JSON support; actual provider configuration must be tested with
  the submitter's credentials.
- Gemini fallback remains unavailable until its local key and model are set.
- Approval resumption and actual business actions are intentionally not
  implemented.
- Live model evaluation scores can vary with model output and provider
  availability; offline unit tests use fakes and do not produce assignment
  evaluation scores.
