## Parking Chatbot

Minimal retrieval-augmented generation (RAG) chatbot for parking information and reservations.

This document contains:
- Architecture overview
- Agent and server logic (what each component does and how they interact)
- Setup and deployment guidelines (dev quick-start and suggestions for production)

## Architecture (high level)

The system is composed of several cooperating services and libraries:

- Chat API (FastAPI) — exposes REST endpoints for clients to start/continue conversations and for admin decisions. Implemented in `src/parking_chatbot/app.py`.
- Chatbot Agent (LangGraph + LangChain-style components) — implemented in `src/parking_chatbot/chatbot.py`. It contains a stateful conversation graph, tool bindings, and orchestration for reservation flows.
- RAG retrieval chain (`RAGChain`) — wraps a vector store retriever + LLM to answer general information queries (see `src/parking_chatbot/rag.py`). Uses a local Milvus store by default.
- Guardrail / Safety checker — a lightweight LLM-based filter that validates assistant outputs before they are returned (see `src/parking_chatbot/guardrail.py`).
- Mock Administrator service — a small FastAPI app that receives admin notifications and posts an approval/rejection decision (see `src/admin/app.py`).
- MCP writer — a minimal MCP server/agent that persists approved reservations (under `src/mcp/`).

The main runtime flow:

1. Client calls POST /chat with a `thread_id` and message.
2. The Chat API forwards the message to the Chatbot agent, which appends the user's message to the conversation state.
3. The agent runs through a LangGraph StateGraph: assistant -> tools -> (collect reservation info) -> admin notification -> wait for admin decision -> reservation finalization.
4. For general knowledge, the agent calls the RAGChain which retrieves supporting documents from the Milvus vector store and answers using the LLM.
5. When the reservation is ready the agent notifies the admin service; the admin posts back a decision which resumes the graph and triggers finalization (writing reservation via MCP if approved).

## Components and responsibilities

- `src/parking_chatbot/app.py` (API)
  - Instantiates the vector store and services (RAGChain, Guardrail, Chatbot).
  - Exposes endpoints:
    - POST /chat — forward user messages to the Chatbot.
    - GET /chat/{thread_id} — fetch a conversation's persisted messages.
    - POST /admin/decision — admin callback to update reservation state (APPROVE / REJECT).

- `src/parking_chatbot/chatbot.py` (Chatbot agent)
  - Builds a stateful conversation graph using LangGraph's StateGraph and MessagesState.
  - System prompt defines assistant role: answer parking questions and collect reservation details.
  - Tools:
    - `get_current_date()` — returns today's date (tool).
    - `generate_info(question)` — uses `RAGChain.ask` to answer informational queries.
    - `collect_reservation_info(reservation)` — a tool to capture reservation fields into the state.
  - Graph nodes:
    - assistant — ask the LLM for next message (tools are available to the LLM).
    - tools — run tool calls (if the assistant asked for them).
    - safety_guard — run Guardrail to prevent leaks/unsafe answers.
    - admin_notification — POST a notification to the admin service and add an AI message acknowledging notification.
    - admin_approval — an interrupt point where the graph waits for the admin decision.
    - reservation_finalization — either calls an external MCP writer agent or returns a rejection message.

- `src/parking_chatbot/rag.py` (RAGChain)
  - Wraps a LangChain RetrievalQA chain. Configured with an OpenAI chat LLM and a Milvus retriever.
  - Method: `ask(question)` returns an answer string.

- `src/parking_chatbot/guardrail.py` (Guardrail)
  - Issues a short safety prompt to an LLM to decide if the assistant's output is safe.
  - Returns boolean; if unsafe, the assistant response is replaced with a short refusal.

- `src/admin/app.py` (mock admin service)
  - Receives admin notifications at `/admin/notification` and schedules a delayed (5s) callback to the main app `/admin/decision` with APPROVE/REJECT.
  - Useful for local development and integration tests.

- `src/mcp/writer_mcp.py` (reservation writer)
  - Implements a simple MCP writer that persists approved reservations to disk (used by the writer agent).

## Agent & Server Logic (detailed flow)

1. Incoming message
   - POST /chat with JSON {"thread_id": "<id>", "message": "..."}.
   - The API creates a HumanMessage and calls `chatbot.chat(thread_id, message)`.

2. Assistant node
   - The LLM is invoked with tools bound (LangChain-style). The LLM may:
     - Reply directly (regular assistant response).
     - Call a tool: `generate_info`, `get_current_date`, or `collect_reservation_info`.

3. Tools node
   - If the assistant triggered tools, the graph executes the tool node. For reservation collection, `collect_reservation_info` updates the state with reservation fields.

4. Safety guard
   - Before finishing the graph run, `safety_guard` inspects the last AI message using `Guardrail.is_safe`. Unsafe responses are redacted.

5. Admin notification & approval
   - When reservation data is complete, the graph invokes `admin_notification`, which POSTs to the admin service `/admin/notification` and appends an AI message "Admin has been notified...".
   - The graph is compiled with `interrupt_before=["admin_approval"]`, so execution stops and waits for an external callback.
   - The admin service posts a decision to POST /admin/decision which calls `chatbot.update_reservation(thread_id, status)`.
   - The chatbot updates the state (`admin_response`, `approval_time`) and invokes the graph from the `admin_approval` node.

6. Reservation finalization
   - If `admin_response == 'APPROVE'`, a writer agent is created (via MCP tools) and is invoked to persist the reservation. The user receives a confirmation message.
   - If rejected, an AI message informs the user of the rejection.

## Setup & Quick start (development)

Prerequisites
- Python 3.12
- OpenAI API key (set `OPENAI_API_KEY` in your shell)

Create a virtual environment and install dependencies (zsh)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
export OPENAI_API_KEY="sk-..."
```

Run services (recommended order)

1) Start the chatbot API (FastAPI / Uvicorn)

```bash
python src/parking_chatbot/app.py
```

2) Start the mock admin service (optional for dev)

```bash
python src/admin/app.py
```

3) Run the MCP writer

```bash
python src/mcp/writer_mcp.py
```

Example Flow
```bash
curl -X POST "http://127.0.0.1:8000/chat" \
	-H "Content-Type: application/json" \
	-d '{
		"thread_id": "1",
		"message": "My name and surname is Kadir Yildirim. My car number is ABC123. Today 8am to 10 am"
	}'
```
Response
```json
{
  "messages": [
    {
      "content": "My name and surname is Kadir Yildirim. My car number is ABC123. Today 8am to 10 am",
      "type": "human"
    },
    {
      "content": "Admin has been notified about the reservation request.",
      "type": "ai"
    }
  ]
}
```
After 5 seconds
```bash
curl -X GET "http://127.0.0.1:8000//chat/1"
```
```json
{
  "messages": [
    {
      "content": "My name and surname is Kadir Yildirim. My car number is ABC123. Today 8am to 10 am",
      "type": "human"
    },
    {
      "content": "Admin has been notified about the reservation request.",
      "type": "ai"
    },
    {
      "content": "Your reservation has been approved by the admin.",
      "type": "ai"
    }
  ]
}
```

Notes on vector store
- By default the project uses a local Milvus-based store (`milvus_example.db`). See `src/parking_chatbot/setup_utils.py` to configure a different host/port or replace with a different vector store implementation.

## Troubleshooting and common issues

- Milvus connection errors: either run a local Milvus instance (`milvus-lite`) or modify `setup_utils.py` to connect to a hosted vector DB.
- OpenAI API errors: ensure `OPENAI_API_KEY` is set and the account has access to the model in use.
- Long LLM latency: consider reducing retrieval k, using a smaller model, or adding caching.

## Tests

- Location: integration tests are in `tests/integration` (notably `tests/integration/test_chatbot_workflow.py`) and exercise the chatbot workflow using a fake LLM

- Run all tests:

```bash
pytest
```

- Run only the integration tests:

```bash
pytest tests/integration
```

## Load testing

This project includes simple Locust load tests under the `load_tests/` directory:

- `load_tests/chatbot.py` — simulates users posting chat messages to `http://localhost:8000/chat`.
- `load_tests/admin.py` — simulates admin notifications to `http://localhost:8001/admin/notification`.
- `load_tests/writer_mcp.py` — simulates MCP client calls to the MCP writer at `http://localhost:8080/mcp`.

Run Locust locally:

```bash
# install locust if not already installed
pip install locust

# Run a specific locust file (example: chatbot load test)
locust --headless -f load_tests/chatbot.py --users 50 --run-time 2m

```

Notes
- Start the services you want to load test first (API, admin, MCP) so requests receive valid responses.
- The Locust files target the default ports used in development (8000, 8001, 8080). Change the host arg or edit the script if your services run on different ports.

## Evaluation

A simple RAG evaluation script is provided at `eval/rag_evaluation.py`. It:

- Defines a small set of ground-truth Q/A pairs.
- Uses the project's `RAGChain` to retrieve context and produce answers.
- Uses an LLM (OpenAI) to score relevance, similarity and faithfulness for each example.

Run the evaluation script (ensure services and `OPENAI_API_KEY` are available):

```bash
python eval/rag_evaluation.py
```
