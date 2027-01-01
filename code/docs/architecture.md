# Customer Support Multi-Agent Architecture

The diagram shows the implemented Part A workflow and the local Executive
verification path. Refund approval is represented as a human-required result;
no refund or email action is executed.

```mermaid
flowchart LR
    subgraph Views["Streamlit UI"]
        Portal["Customer Portal<br/>local submission"]
        Exec["Executive Dashboard<br/>verification, inbox, activity"]
    end

    Portal --> Exec
    Exec -->|verified case; auto_approve=false| Orch

    subgraph Workflow["LangGraph Orchestrator"]
        Orch["Validate case"]
        Route{"Conditional routing"}
        EmailAgent["Email Understanding Agent"]
        OrderAgent["Customer & Order Agent"]
        Identity["Minimal identity check"]
        PolicyAgent["Resolution & Policy Agent"]
        DraftAgent["Response Drafting Agent"]
        FinalCheck["Final schema validation"]
        Decision["Final decision"]
        Orch --> EmailAgent --> Route
        Route -->|order facts needed| OrderAgent --> PolicyAgent
        Route -->|no order facts needed; skip order agent| Identity --> PolicyAgent
        PolicyAgent -->|supported response| DraftAgent --> FinalCheck --> Decision
        PolicyAgent -->|non-success tool result| Decision
        EmailAgent -. validation correction, at most once .-> EmailAgent
        OrderAgent -. validation correction, at most once .-> OrderAgent
        PolicyAgent -. validation correction, at most once .-> PolicyAgent
        DraftAgent -. validation correction, at most once .-> DraftAgent
    end

    EmailAgent --> ModelClient
    PolicyAgent -->|ambiguous escalation interpretation only| ModelClient
    DraftAgent --> ModelClient
    subgraph Providers["OpenAI-compatible model client"]
        ModelClient["Provider selection, bounded retry,<br/>structured JSON parsing"]
        Groq["Groq primary"]
        Gemini["Gemini optional fallback"]
        ModelClient -->|primary| Groq
        ModelClient -->|provider outage, if configured| Gemini
    end

    subgraph Tools["Shared read-only data tools"]
        ToolsAPI["app.data_tools"]
        SQLite[("data/store.sqlite")]
        Emails["docs/emails/*.md"]
        Articles["docs/help_articles/*.md"]
        Policies["docs/policies/*.md"]
        Tone["docs/tone_guide.md"]
        ToolsAPI --> SQLite
        ToolsAPI --> Emails
        ToolsAPI --> Articles
        ToolsAPI --> Policies
        ToolsAPI --> Tone
    end
    EmailAgent --> ToolsAPI
    OrderAgent --> ToolsAPI
    PolicyAgent --> ToolsAPI
    DraftAgent --> ToolsAPI

    Decision -->|CLI --out JSON| ResultFile["code/out/<case>.json"]
    Decision -->|UI history| History["code/out/ui_processing_history.jsonl"]
    Orch --> Logs["code/out/logs/agent_execution.log"]
    ModelClient --> Logs
    Exec --> Logs
```

## Notes

- Email Understanding, Resolution & Policy, and Response Drafting use the
  shared ModelClient. Customer & Order uses deterministic shared data tools.
- The order agent is conditionally skipped when the requests do not need order
  facts; the orchestrator still performs a minimal identity check on that path.
- Provider transport retry/fallback and orchestrator validation correction are
  independent. Fallback is attempted only when configured.
- Source data is read locally. The tools do not write to the source database or
  documents.
- CLI and UI decisions are saved locally. Approval resumption, refunds,
  cancellations, and outbound email delivery are not implemented.
