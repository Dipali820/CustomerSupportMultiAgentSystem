# Customer Support Multi-Agent System

An AI-powered customer support inbox built with **Python, LangGraph, and LLMs** to understand customer emails, retrieve relevant customer and order information, evaluate resolution policies, and generate structured response drafts.

The system uses a coordinated multi-agent workflow to automate support-ticket analysis while maintaining human control over final decisions.

## Project Overview

Customer support teams handle large volumes of emails involving order inquiries, delivery issues, product concerns, and refund requests. Manually understanding each request, retrieving relevant information, and preparing consistent responses can be time-consuming.

This project addresses that challenge through a **multi-agent AI workflow** that processes incoming support emails, gathers relevant context, applies business policies, and generates structured response drafts.

The application is built around a fictional company, **Lumora Home**, and provides a local customer-support inbox with an executive dashboard.

## Key Features

- **Multi-Agent Architecture:** Four specialized agents coordinated through LangGraph.
- **Email Understanding:** Identifies customer intent, issue category, and relevant information.
- **Customer & Order Lookup:** Retrieves customer and order details from a shared SQLite database.
- **Policy-Based Resolution:** Evaluates support requests against business rules and policies.
- **AI Response Drafting:** Generates structured, context-aware customer response drafts.
- **Configurable LLM Providers:** Supports Groq and Google Gemini configuration with provider fallback.
- **Structured Output Validation:** Uses Pydantic models to validate agent outputs.
- **Retry & Correction:** Implements bounded retry and correction handling for invalid outputs.
- **Customer Support Portal:** Streamlit interface for processing support emails.
- **Executive Dashboard:** Provides an overview of support operations.
- **Evaluation Framework:** Includes sample test cases for validating workflow behavior.
- **Execution Logging:** Records model calls and workflow execution details.

## Multi-Agent Architecture

The workflow consists of four specialized agents coordinated by LangGraph.

| Agent | Responsibility |
|---|---|
| Email Understanding Agent | Understands the incoming email and extracts customer intent and issue details. |
| Customer & Order Agent | Retrieves relevant customer and order information when required. |
| Resolution & Policy Agent | Evaluates the issue using available business policies and determines an appropriate resolution recommendation. |
| Response Drafting Agent | Generates a structured, customer-friendly response draft. |

### Workflow

1. Receive an incoming customer email.
2. Analyze the email and identify the customer's intent.
3. Determine whether customer or order information is required.
4. Retrieve relevant information using controlled database and document access.
5. Evaluate the request against applicable policies.
6. Generate a structured response draft.
7. Validate the output using Pydantic.
8. Apply bounded correction or retry handling when required.
9. Display the result for human review.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Agent Orchestration | LangGraph |
| LLM Integration | Groq, Google Gemini |
| Data Validation | Pydantic |
| Database | SQLite |
| User Interface | Streamlit |
| Configuration | python-dotenv |
| Data Sources | SQLite database, Markdown policy documents |
| Testing | Python test framework, evaluation samples |

## Project Structure

```text
CustomerSupportMultiAgentSystem/
│
├── code/
│   ├── app/
│   ├── tests/
│   ├── docs/
│   ├── .streamlit/
│   ├── .env.example
│   ├── requirements.txt
│   ├── README.md
│   └── AI_USAGE.md
│
├── data/
├── docs/
├── samples/
│   ├── expected/
│   └── UC4-S01.json ... UC4-S10.json
│
├── schema/
│   └── result.schema.json
│
├── COMMON.md
├── START_HERE.md
├── USE_CASE.md
├── README.md
└── check_setup.py
```

## LLM Provider Configuration

The application supports configurable LLM providers:

- **Groq:** Can be configured as the primary provider.
- **Google Gemini:** Can be configured as an alternative provider.

Provider selection and fallback behavior are controlled through environment configuration rather than hardcoding a single provider.

Add the required API keys to your local `.env` file using the variable names documented in `code/.env.example`.

**Important:** Never commit actual API keys or other secrets to GitHub.

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Groq API key and/or Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/Dipali820/CustomerSupportMultiAgentSystem.git
cd CustomerSupportMultiAgentSystem
```

### 2. Navigate to the Application

```bash
cd code
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file using `.env.example` as the reference and add your provider API keys and required configuration.

### 6. Run the Application

Follow the application-specific run instructions in `code/README.md`.

## Testing & Evaluation

The project includes sample evaluation scenarios to validate the multi-agent workflow and its structured outputs.

Evaluation coverage includes:

- Email understanding and intent extraction
- Customer and order information retrieval
- Policy-based resolution recommendations
- Response draft generation
- Structured output validation
- Error handling and correction behavior

Sample evaluation files are available in the `samples/` directory, with expected outputs in `samples/expected/`.

## Security & Responsible AI

The system follows a human-in-the-loop approach.

- Uses parameterized SQL queries for database access.
- Applies customer identity and order ownership checks.
- Uses controlled, read-only access to customer and order data.
- Validates structured outputs before using them.
- Keeps API keys outside source control.
- Maintains execution and model-call logs.

### Human Approval & Limitations

The application generates response drafts for human review.

It does **not** automatically:
- Send customer emails.
- Execute refunds or cancellations.
- Process replacements.
- Approve financial or operational decisions.

Final actions remain under human control.

## Future Enhancements

- Integration with real customer-support email platforms.
- Advanced ticket prioritization and sentiment analysis.
- Human approval and feedback workflows.
- Expanded evaluation datasets and automated quality metrics.
- Production deployment with monitoring and observability.

## Author

**Dipali Tompe**

Python Software Engineer | AI/ML | Generative AI | LLMs & Agentic AI

- [GitHub](https://github.com/Dipali820)
- [LinkedIn](https://linkedin.com/in/dipali-tompe-b57323268)
- [Portfolio](https://dipali-portfolio-rouge.vercel.app)

---

*Built as a practical demonstration of multi-agent orchestration, LLM integration, structured data retrieval, and AI-assisted customer support workflows.*
