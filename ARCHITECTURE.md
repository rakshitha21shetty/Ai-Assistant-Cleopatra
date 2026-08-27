# Cleopatra Assistant — Architecture & Concepts Deep Dive

This document explains, end-to-end, what happens when a user sends a message,
and the reasoning behind every technique used in this codebase: what an LLM
is and which one this project uses, LangChain vs. LangGraph, what an agent
harness is and which one this project uses, the agent design, MCP, the
RAG/chunking pipeline, the caching used, and the retrieval/search method.
It's written to be a standalone reference — you shouldn't need to read the
source to follow it, though file references are included so you can jump
straight to the relevant code.

> Scope note: this describes what's actually implemented in this repo, not a
> generic best-practices list. Where the project deliberately does **not** use
> a technique (e.g. hybrid search, a response cache), that's called out
> explicitly so nothing is overstated.

---

## Table of contents

1. [High-level architecture](#1-high-level-architecture)
2. [End-to-end request flow (diagram)](#2-end-to-end-request-flow-diagram)
3. [What is an LLM — and which one does this project use?](#3-what-is-an-llm--and-which-one-does-this-project-use)
4. [LangChain — what it is, how it's used here](#4-langchain--what-it-is-how-its-used-here)
5. [LangGraph — what it is, how it differs from LangChain, how it's used here](#5-langgraph--what-it-is-how-it-differs-from-langchain-how-its-used-here)
6. [What is an "agent harness" — and what does this project use as one?](#6-what-is-an-agent-harness--and-what-does-this-project-use-as-one)
7. [The agentic design of this project](#7-the-agentic-design-of-this-project)
8. [MCP (Model Context Protocol)](#8-mcp-model-context-protocol)
9. [RAG pipeline: loading, chunking, embeddings, retrieval](#9-rag-pipeline-loading-chunking-embeddings-retrieval)
10. [Search strategy — why not BM25 / hybrid search](#10-search-strategy--why-not-bm25--hybrid-search)
11. [Caching techniques actually used in this project](#11-caching-techniques-actually-used-in-this-project)
12. [Guardrails (safety layer)](#12-guardrails-safety-layer)
13. [Conversation memory](#13-conversation-memory)
14. [Supporting pieces: Calendar OAuth, weather API, invoices, eval harness](#14-supporting-pieces-calendar-oauth-weather-api-invoices-eval-harness)
15. [Tech stack reference](#15-tech-stack-reference)
16. [Possible future improvements](#16-possible-future-improvements)

---

## 1. High-level architecture

The app is a Flask backend serving a single-page chat-style UI. There is no
single monolithic "agent" — there's an **orchestrator** that runs a safety
check and then hands the message to one of **four domain-specific agents**,
each built the same way (LLM + a fixed set of tools + memory) but with
different tools and system prompts.

```
Browser (templates/index.html + static/app.js)
        │  POST /api/chat  { agent, message }
        ▼
Flask app.py
        │
        ▼
agents/orchestrator.py  ── guardrails.py (safety check)
        │
        ├── agents/supermarket_agent.py  → tools/supermarket_tools.py, tools/calendar_tools.py
        ├── agents/reminder_agent.py     → tools/calendar_tools.py (Google Calendar OAuth)
        ├── agents/weather_agent.py      → MCP client → mcp_server.py → tools/weather_tools.py
        └── agents/qa_agent.py           → tools/qa_tools.py (FAISS RAG + Wikipedia/DuckDuckGo)
```

All four handlers funnel through the same **`agents/agent_factory.py::run_agent`**,
which is the one place that builds a LangGraph ReAct agent and manages
per-session message history.

---

## 2. End-to-end request flow (diagram)

This is what happens, in order, from the moment a user types a message to the
moment a reply appears — including the two branches that look different
(the RAG/Q&A path and the MCP weather path), and the guardrail short-circuit.

```mermaid
flowchart TD
    A["User types a message in the browser<br/>(static/app.js)"] --> B["POST /api/chat<br/>{agent, message} — app.py"]
    B --> C["Get/create session_id<br/>(Flask session cookie)"]
    C --> D["orchestrator.route_message()"]
    D --> E["get_shared_llm()<br/>(cached singleton LLM client)"]
    E --> F{"check_guardrails()"}
    F -->|"1. regex keyword blocklist"| G{"matches unsafe pattern?"}
    G -->|yes| Z["Return refusal message<br/>blocked = true — NO agent runs"]
    G -->|no| H["2. LLM-as-classifier:<br/>ask the LLM SAFE or UNSAFE"]
    H -->|UNSAFE| Z
    H -->|SAFE| I{"Which agent did the<br/>user pick on the menu?"}

    I -->|a. supermarket| J1["supermarket_agent.py"]
    I -->|b. reminder| J2["reminder_agent.py"]
    I -->|c. weather| J3["weather_agent.py"]
    I -->|d. qa| J4["qa_agent.py"]

    J1 --> K["agent_factory.run_agent()"]
    J2 --> K
    J3 --> K
    J4 --> K

    K --> L["memory.get_history(session_id, agent)<br/>load last MAX_TURNS=12 messages"]
    L --> M["Build message list:<br/>SystemMessage + history + new HumanMessage"]
    M --> N["LangGraph create_react_agent(llm, tools)<br/>.invoke({messages})"]

    N --> O{"LLM (ReAct loop):<br/>answer directly, or call a tool?"}
    O -->|answers directly| P["Final AIMessage"]

    O -->|"calls a tool"| Q{"which tool / agent?"}
    Q -->|"qa: search_local_documents"| R1["FAISS similarity_search(question, k=4)<br/>over cached vector_store/ index<br/>(dense embedding search, see §9)"]
    Q -->|"qa: search_web (fallback)"| R2["Wikipedia summary,<br/>else DuckDuckGo text search<br/>(4s hard timeout)"]
    Q -->|"supermarket: search_menu / add_to_cart / ..."| R3["Plain Python functions over<br/>in-memory MENU + session cart"]
    Q -->|"reminder: add_reminder"| R4["tools/calendar_tools.py<br/>Google Calendar OAuth2 (see §14)"]
    Q -->|"weather: get_weather"| R5["MCP client → stdio subprocess →<br/>mcp_server.py (FastMCP) →<br/>tools/weather_tools.py → Open-Meteo API<br/>(see §8)"]

    R1 --> O
    R2 --> O
    R3 --> O
    R4 --> O
    R5 --> O

    P --> S["agent_factory extracts plain text<br/>from the AIMessage"]
    S --> T["memory.add_message()<br/>saves user + assistant turn,<br/>trims to last 12"]
    T --> U{"supermarket agent AND<br/>reply contains ORDER_PLACED?"}
    U -->|yes| V["Regex-parse address/total/items,<br/>create a Google Calendar delivery<br/>reminder, rewrite reply text"]
    U -->|no| W
    V --> W["Return {reply, blocked=false}"]
    W --> X["Flask returns JSON"]
    X --> Y["Browser renders the reply"]
    Z --> X
```

Key things this diagram makes explicit:

- **The guardrail runs before agent routing**, not inside each agent — one
  choke point, two independent checks (fast regex, then an LLM opinion) that
  both have to agree the message is safe.
- **Every agent shares the exact same execution shape** (`run_agent`): only
  the tool list and system prompt differ per agent. This is why adding a 5th
  agent is cheap — you write tools + a prompt, not a new control-flow path.
- **The "tool call" step is a loop, not a single step.** LangGraph's ReAct
  agent can call a tool, look at the result, and decide to call *another*
  tool (e.g. QA agent: try `search_local_documents`, and only if that comes
  back empty, call `search_web`) before producing a final answer.
- **The weather path is structurally different under the hood** (goes out to
  a separate OS process over stdio via MCP) but looks identical from the
  ReAct loop's point of view — it's just another tool with a name and a
  docstring. That's the point of MCP (see §8).

---

## 3. What is an LLM — and which one does this project use?

A **Large Language Model (LLM)** is a neural network (almost always a
Transformer) trained on huge amounts of text to predict the next token in a
sequence. That one training objective, at large enough scale, turns out to
produce a model that can follow instructions, hold a conversation, summarize
text, and — the capability this entire project is built around — decide
*which function/tool to call and with what arguments* when it's given a
description of the tools available to it (see §7, "agentic design"). An LLM
on its own is stateless and its knowledge is frozen at training time; nearly
everything else in this app (tools, RAG, memory, guardrails) exists
specifically to work around those two limits — giving it fresh, real
information (RAG over `data/`, live web search, a live weather API) and
letting it actually *take actions* (add to a cart, create a calendar event)
that plain text generation can't do by itself.

**Which LLM this project actually uses:** it's provider-agnostic by design.
`get_llm()` in [`config.py`](config.py) builds one LangChain chat-model
object from whichever provider `LLM_PROVIDER` selects in `.env`, and every
agent uses that same object without knowing or caring which underlying model
it is:

| `LLM_PROVIDER` | Model class | Default model | Configured via |
|---|---|---|---|
| `openrouter` | `ChatOpenAI`, pointed at OpenRouter's OpenAI-compatible API | `minimax/minimax-m3:free` (falls back to `meta-llama/llama-3.1-8b-instruct:free` if `OPENROUTER_MODEL` is unset) | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` in `.env` |
| `gemini` | `ChatGoogleGenerativeAI` | `gemini-3.6-flash` | `GOOGLE_API_KEY`, `GEMINI_MODEL` in `.env` |

Both are constructed with `temperature=0.2` (low — this app needs reliable
tool-calling and consistent answers, not creative variety), a 20-second
timeout, and 2 retries. Only one provider needs a key configured at a time;
**both are free-tier models, chosen specifically so the whole project runs
at zero ongoing cost.** See [`.env.example`](.env.example) for the exact
variables to set.

**One LLM instance, two different jobs.** The same shared client
(`get_shared_llm()` in [`agents/orchestrator.py`](agents/orchestrator.py))
is used both to actually answer the user — inside whichever agent's ReAct
loop handled the message — *and* as the safety classifier in the guardrail
layer (§12). It's one model doing double duty as both the "worker" and a
cheap "judge," rather than paying for/running a second model just for
moderation.

---

## 4. LangChain — what it is, how it's used here

**LangChain** is a framework of composable building blocks for LLM apps:
chat-model wrappers (so the same code can call OpenAI, Gemini, OpenRouter,
etc.), a `@tool` decorator that turns a plain Python function into something
an LLM can call via native function/tool calling, document loaders, text
splitters, vector-store integrations, and standard message types
(`HumanMessage`, `AIMessage`, `SystemMessage`).

In this project, LangChain supplies:

| LangChain piece | Where it's used | Purpose |
|---|---|---|
| `ChatOpenAI` / `ChatGoogleGenerativeAI` | [`config.py`](config.py) | Wraps whichever free LLM provider (OpenRouter or Gemini) is configured, behind one common interface |
| `@tool` decorator | every file in [`tools/`](tools/) | Turns Python functions (`search_menu`, `get_weather`, `search_local_documents`, `add_reminder`, ...) into callable tools with an auto-generated schema from the docstring/type hints |
| `HuggingFaceEmbeddings` | [`tools/qa_tools.py`](tools/qa_tools.py) | Wraps the local `sentence-transformers/all-MiniLM-L6-v2` embedding model |
| `RecursiveCharacterTextSplitter` | [`tools/qa_tools.py`](tools/qa_tools.py) | Splits loaded documents into chunks before embedding (see §9) |
| `FAISS` vector store wrapper | [`tools/qa_tools.py`](tools/qa_tools.py) | In-process similarity search index over the embedded chunks |
| `HumanMessage` / `AIMessage` / `SystemMessage` | [`agents/agent_factory.py`](agents/agent_factory.py) | Typed chat message objects passed into the agent |

LangChain here is the **library layer** — it does not decide *how* an agent
reasons or loops. That's LangGraph's job.

---

## 5. LangGraph — what it is, how it differs from LangChain, how it's used here

**LangGraph** is a lower-level orchestration library (built by the same team,
on top of LangChain's primitives) for building an agent's control flow as an
explicit **graph of nodes and edges**, with persisted state passed between
them. Where classic LangChain agents ("AgentExecutor") hid the reasoning loop
inside one black-box class, LangGraph makes each step (call the model,
execute a tool, decide whether to loop or stop) a visible node you could, in
principle, rewire, add branches to, or checkpoint mid-run.

This project doesn't hand-build a custom graph — it uses LangGraph's
**prebuilt `create_react_agent`** helper
([`agents/agent_factory.py`](agents/agent_factory.py)), which wires up the
canonical **ReAct** ("Reasoning + Acting") loop for you:

```
┌─────────────┐        wants to call a tool        ┌──────────────┐
│  LLM node   │ ─────────────────────────────────▶ │  Tool node   │
│ (reasons,   │                                     │ (executes the│
│  decides)   │ ◀───────────────────────────────── │  chosen tool)│
└─────────────┘        returns tool result          └──────────────┘
      │
      │ has a final answer (no more tool calls)
      ▼
   done — return the last message
```

Concretely, in `run_agent`:

```python
agent = create_react_agent(llm, tools)
...
result = agent.invoke({"messages": messages})
```

`create_react_agent` builds that whole graph internally. Each call to
`agent.invoke` runs the loop until the LLM stops requesting tools and returns
plain text — which is why the QA agent can call `search_local_documents`,
inspect the result, and *then* decide to call `search_web`, all inside a
single `run_agent()` call from the orchestrator's point of view.

**Why LangGraph instead of just LangChain's older agent executor here:**
tool-calling loops with a "try tool A, fall back to tool B" decision (the QA
agent) or a "don't call the tool yet, ask a follow-up question first" decision
(the reminder agent, when the date/title is missing) are exactly the kind of
multi-step, stateful reasoning LangGraph is designed to express cleanly, and
it's also the actively maintained path going forward in the LangChain
ecosystem.

---

## 6. What is an "agent harness" — and what does this project use as one?

An **agent harness** is the surrounding runtime that actually *runs* an
LLM-based agent — everything that isn't the model weights themselves. A
model only ever does one raw thing: take a list of messages in, produce one
message out. A harness is what turns that single call into an actual
multi-step, tool-using agent — feeding it the right tools and system prompt,
executing whichever tool it asks for, feeding the result back in, deciding
when to stop looping, and carrying memory across turns. Separately, an
**evaluation harness** is the piece of infrastructure that drives an agent
with fixed inputs and checks the outputs, so you can tell whether a change
broke something.

This project has one of each, at two different layers:

1. **The runtime agent harness** — `agent_factory.run_agent()`
   ([`agents/agent_factory.py`](agents/agent_factory.py)), built on top of
   LangGraph's `create_react_agent` (§5). This is the scaffolding that:
   loads stored conversation history and turns it plus the new message into
   a proper message list, hands the LLM its tools and system prompt, runs
   the tool-call loop via LangGraph until the model produces a final answer,
   normalizes that answer into plain text, and writes the new turn back into
   session memory (§13). Every one of the four agents is *the same LLM* run
   through *this same harness*, differing only in tool list and system
   prompt — the harness is exactly why each agent file
   ([`agents/qa_agent.py`](agents/qa_agent.py), etc.) is barely 20 lines
   long: it's just a prompt plus a list of tools handed to a shared runner.
2. **The evaluation harness** — [`eval/evaluate_agents.py`](eval/evaluate_agents.py),
   literally named that in its own module docstring ("Lightweight agent
   evaluation harness"). It doesn't call the LLM directly — it drives the
   *whole stack above* (orchestrator → guardrails → agent harness → tools)
   with a fixed list of test messages (`TEST_CASES`) and checks simple,
   automatable assertions per case: was the message correctly blocked or
   allowed by the guardrail, and does the reply contain an expected keyword.
   It requires no paid service to run, with optional free LangSmith tracing
   (§14) if you want to inspect each individual step of a run.

The distinction in one line: #1 is what makes an agent *work* at all; #2 is
what tells you whether it's *still working* after you change something.

---

## 7. The agentic design of this project

This is a **multi-agent system with explicit (non-LLM) top-level routing**,
not a single autonomous agent that decides everything itself. Concretely:

1. **Routing is a menu choice, not an LLM decision.** The user picks one of
   4 options (`a`/`b`/`c`/`d`) in the UI; `app.py` passes that literal
   `agent` key straight to `orchestrator.route_message`, which does a plain
   dict lookup (`AGENT_HANDLERS[agent]` in
   [`agents/orchestrator.py`](agents/orchestrator.py)). There's no
   "supervisor LLM" guessing intent between agents — that's a deliberate
   simplification that removes a whole class of routing mistakes.
2. **Each domain agent is a ReAct tool-calling agent** (§5), run through the
   shared agent harness (§6), scoped to a narrow toolset and a
   task-specific system prompt. This is the "agents as specialists" pattern:
   the supermarket agent only knows about cart/menu/order tools, the QA
   agent only knows about document/web search, etc. None of them can call
   another agent's tools.
3. **A lightweight guardrail "agent" gates all of them.** `check_guardrails`
   in [`agents/guardrails.py`](agents/guardrails.py) is itself a tiny
   two-stage classifier (regex, then one LLM call asking "SAFE or UNSAFE") —
   architecturally it's a moderation agent that runs *before* any domain
   agent, not a tool one of them can call.
4. **Tool use = function calling**, not a text-parsing ReAct prompt written
   by hand. Every tool is a Python function decorated with `@tool`; LangGraph
   uses the LLM provider's native tool/function-calling API to let the model
   pick a tool and its arguments as structured JSON, not by asking it to
   emit `Action: ...` text that then gets regex-parsed.

| Agent | File | Tools | Notable behavior |
|---|---|---|---|
| Supermarket | [`agents/supermarket_agent.py`](agents/supermarket_agent.py) | `search_menu`, `list_categories`, `add_to_cart`, `view_cart`, `calculate_price`, `place_order` | On a successful order, auto-creates a Google Calendar "delivery arriving" reminder as a side effect |
| Reminder | [`agents/reminder_agent.py`](agents/reminder_agent.py) | `add_reminder` | Prompt injects the current date/time so the LLM can resolve "tomorrow at 5pm" itself before calling the tool |
| Weather | [`agents/weather_agent.py`](agents/weather_agent.py) | `get_weather` (via MCP, or direct LangChain tool as fallback) | Only agent that talks to a *separate process* for its tool (§8) |
| Q&A | [`agents/qa_agent.py`](agents/qa_agent.py) | `search_local_documents`, `search_web` | Explicit instruction to try local RAG first, web second, and to skip tools entirely for obvious trivia |

---

## 8. MCP (Model Context Protocol)

**MCP** is an open protocol (originated by Anthropic) that standardizes how
an LLM application talks to a *separate* process exposing tools/resources —
instead of a tool being an in-process Python function, it's a small server
speaking a JSON-RPC-like protocol over a transport (stdio, or HTTP/SSE). The
point is decoupling: the tool provider doesn't need to be written in the same
language, imported into the same process, or even trusted with the same
privileges as the calling app — the app just needs an MCP *client*.

This project implements **both sides** of MCP for the weather tool, as a
deliberate demonstration of the pattern (not because weather specifically
needed a separate process):

- **Server** — [`mcp_server.py`](mcp_server.py) uses `mcp.server.fastmcp.FastMCP`
  to expose a single tool, `get_weather`, over **stdio transport**. It's a
  thin wrapper around the same `get_weather_for_place` function used
  elsewhere (see [`tools/weather_tools.py`](tools/weather_tools.py)) — the
  MCP layer doesn't change the weather logic, only how it's *reached*.
- **Client** — [`agents/weather_agent.py`](agents/weather_agent.py) uses
  `langchain_mcp_adapters.client.MultiServerMCPClient` to spawn
  `python mcp_server.py` as a **subprocess**, perform the MCP handshake over
  its stdin/stdout, and fetch the tool list. Those MCP tools are then handed
  to `create_react_agent` exactly like any native LangChain tool — the ReAct
  loop can't tell the difference.
- **Fallback for robustness** — if spawning the subprocess or the MCP
  handshake fails for any reason, `_get_tools()` catches the exception and
  falls back to the plain in-process `make_weather_tools()` from
  `tools/weather_tools.py`, so the weather agent still works without MCP.
- **Why cache the tool list** (`_CACHED_TOOLS` global) — fetching MCP tools
  means spawning a process and doing a protocol handshake, which is far too
  slow to repeat on every chat message. It's fetched once per server process
  and reused; each individual tool *call* still opens its own short-lived
  MCP session under the hood, so this caching doesn't share state across
  calls unsafely (see §11 for the full caching picture).

---

## 9. RAG pipeline: loading, chunking, embeddings, retrieval

The Q&A agent's `search_local_documents` tool
([`tools/qa_tools.py`](tools/qa_tools.py)) implements a classic
**Retrieval-Augmented Generation (RAG)** pipeline over everything in
[`data/`](data/):

**1. Document loading** — one loader per file extension, each returning plain
text:

| Extension | Loader | Library |
|---|---|---|
| `.txt`, `.md` | plain read | built-in |
| `.pdf` | extract text per page, join with `\n` | `pypdf` |
| `.docx` | join all paragraph text | `python-docx` |
| `.pptx` | join text from every shape on every slide | `python-pptx` |

**2. Chunking** — `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`.

- **Why "recursive" splitting, not fixed-size slicing:** it tries a
  prioritized list of separators (paragraph breaks, then line breaks, then
  sentences, then words) and only falls back to a hard character cut if
  nothing else fits — so chunks tend to end on a natural boundary instead of
  mid-sentence, which keeps each chunk semantically coherent for the
  embedding model and for the LLM reading it later.
- **Why `chunk_size=800`:** the source documents here are short FAQ/policy
  files (`company_faq.txt`, `return_policy.docx`, `loyalty_program.pdf`,
  etc.), not long technical manuals. 800 characters (roughly 120–150 words)
  is enough to hold a full FAQ answer or policy clause in one chunk without
  padding the prompt with irrelevant surrounding text, and it keeps the
  `all-MiniLM-L6-v2` embedding model (which is tuned for shortish passages)
  operating well within its comfort zone.
- **Why `chunk_overlap=100`:** without overlap, an answer that straddles a
  chunk boundary can get silently split in half and neither chunk alone
  answers the question. A 100-character overlap (~12.5% of the chunk) means
  the sentence right at a cut point is very likely to appear fully in at
  least one of the two adjacent chunks.

**3. Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` via
`HuggingFaceEmbeddings`, run **locally, for free, with no API key** (as
opposed to calling an embeddings API). It's a small (384-dimension), fast
model well-suited to short-passage semantic similarity — a good fit given
the chunk sizes above.

**4. Vector store** — **FAISS** (`langchain_community.vectorstores.FAISS`),
built once from the embedded chunks and then **persisted to disk** at
`vector_store/` via `save_local` / `load_local`, so the (relatively slow)
embedding step only happens the first time, not on every process start (see
§11 for why this matters for caching).

**5. Retrieval** — `store.similarity_search(question, k=4)`: the question is
embedded with the same model, and FAISS returns the **4 nearest chunks by
vector distance**. Those 4 chunks (with their source filename) are handed
back to the LLM as the tool's return value; the LLM then writes the actual
answer grounded in that retrieved text.

**6. Fallback** — if local retrieval doesn't have the answer, the QA agent's
system prompt tells it to call `search_web`, which tries Wikipedia's summary
API first, then DuckDuckGo text search, each bounded by a 4-second hard
timeout so a hung web call never stalls the response.

---

## 10. Search strategy — why not BM25 / hybrid search

To be precise about what's actually implemented: **this project uses plain
dense-vector similarity search only** — there is no BM25, no keyword/sparse
retrieval, no hybrid fusion, and no re-ranking step anywhere in the pipeline.
Two different, unrelated "search" mechanisms exist and it's worth not
conflating them:

- **RAG document search** (`search_local_documents`) — pure dense retrieval:
  embed the query, do a FAISS nearest-neighbor lookup, return top-`k`. No
  keyword matching is involved at all.
- **Supermarket menu search** (`search_menu` in
  [`tools/supermarket_tools.py`](tools/supermarket_tools.py)) — this is a
  completely separate, much simpler mechanism: a plain case-insensitive
  **substring match** against item name/category (`query_l in m["name"].lower()`).
  It's not vector search and not BM25 either — it's direct string
  containment, which is appropriate for a small, fixed, ~100-item catalog
  where users type near-exact product names.

**Why dense-only (no hybrid/BM25) was enough here:** the knowledge base in
`data/` is a handful of short FAQ/policy documents, not a large heterogeneous
corpus. At that scale, dense embedding similarity alone comfortably captures
the kind of paraphrased, natural-language questions this app expects (e.g.
"when do refunds happen" matching "return policy" text), and the complexity
of a hybrid pipeline (running BM25 in parallel, fusing/re-ranking two ranked
lists, tuning fusion weights) buys little at this corpus size while adding a
real dependency and latency cost.

**When you'd actually want hybrid/BM25 here:** if `data/` grew to hundreds of
documents, or started containing exact identifiers dense embeddings are bad
at matching verbatim (SKUs, order IDs, error codes, exact policy clause
numbers), a hybrid approach — BM25 (keyword/exact-term matching) run
alongside the existing FAISS dense search, with results merged via
Reciprocal Rank Fusion or a cross-encoder re-ranker — would meaningfully
improve recall on those exact-match cases without hurting the paraphrase
cases dense search already handles well. That's a natural next step, not
something this size of project currently needs.

---

## 11. Caching techniques actually used in this project

There is **no LLM response cache** (nothing like GPTCache or a
prompt→response key-value cache) and **no external cache store** (no Redis,
no Memcached) anywhere in this codebase. What *is* present is a set of
lightweight, **in-process memoization / persistence patterns**, each solving
a specific, real latency problem that was hit during development:

| What's cached | Where | Mechanism | Why |
|---|---|---|---|
| The LLM client itself | `get_shared_llm()` in [`agents/orchestrator.py`](agents/orchestrator.py) | Module-level singleton (`_LLM` global, built once) | Constructing a `ChatOpenAI`/`ChatGoogleGenerativeAI` client on every single message would be wasteful; one client is reused for the whole process |
| The embedded FAISS index | [`tools/qa_tools.py`](tools/qa_tools.py) | **Disk persistence**: `FAISS.save_local()` on first build, `FAISS.load_local()` on every subsequent run, into `vector_store/` | Loading/embedding every document in `data/` on every process start would be slow and pointless if the files haven't changed; the index is built once and reused across restarts, with `rebuild_vectorstore()` provided to invalidate it manually after editing `data/` |
| The loaded FAISS object, in-memory | `_VECTORSTORE` global in `tools/qa_tools.py` | Lazy-loaded singleton, checked before touching disk at all | Avoids re-reading the (already-cached-on-disk) index from disk on every single QA message within the same running process |
| The Hugging Face Hub "is there a newer model" network check | `os.environ.setdefault("HF_HUB_OFFLINE", "1")` in `tools/qa_tools.py` | Environment-flag-gated skip, only set once an index already exists locally | This one came from a real measured problem: `HuggingFaceEmbeddings` does an unauthenticated network round-trip to the HF Hub on every load to check for model updates, which alone was making every local-doc lookup take 1–2+ minutes. Once the model is already cached locally, that check is pure overhead, so it's skipped |
| The MCP tool list / subprocess handshake | `_CACHED_TOOLS` global in [`agents/weather_agent.py`](agents/weather_agent.py) | Fetched once per process, reused after | Spawning `mcp_server.py` as a subprocess and doing the MCP protocol handshake is far too slow to repeat per chat message; the tool *definitions* are stable for the life of the process even though each tool *call* still opens its own short MCP session |
| Conversation history per session | [`agents/memory.py`](agents/memory.py) | In-memory dict, capped at `MAX_TURNS = 12` | Not a "cache" in the classic sense, but the same idea: avoid re-deriving context by keeping recent turns around, bounded so memory doesn't grow unboundedly for a long-running process |

The common thread: everything cached here is either **expensive to
build/fetch and rarely-to-never changing** (embeddings model check, MCP
handshake, LLM client) or **explicitly persisted across restarts on purpose**
(the FAISS index). Nothing caches an *LLM-generated answer* — every chat
message still gets a fresh model call, so answers stay current and
personalized to the conversation.

---

## 12. Guardrails (safety layer)

[`agents/guardrails.py`](agents/guardrails.py) implements a **two-layer,
both-must-pass** safety check, run once in the orchestrator before any agent
sees the message:

1. **Fast regex/keyword blocklist** (`keyword_check`) — a fixed list of
   patterns for clearly unsafe categories (weapons/explosives, hacking/
   malware, illegal drug synthesis, self-harm, CSAM). Cheap, deterministic,
   catches the obvious cases with zero latency and no LLM call.
2. **LLM-as-classifier second opinion** (`llm_check`) — only reached if step
   1 passes. A single prompt asks the already-loaded LLM to answer exactly
   `SAFE` or `UNSAFE` for the message, to catch paraphrased or indirect
   requests the regex layer would miss. **Fails open to SAFE** if the LLM
   call itself errors, so a transient API issue degrades to "no LLM opinion,
   trust the regex layer" rather than crashing the whole request.

Both layers have to agree the message is safe; either one blocking is enough
to short-circuit straight to a refusal message, before any domain agent or
tool ever runs.

---

## 13. Conversation memory

[`agents/memory.py`](agents/memory.py) is a deliberately simple **in-process,
per-session, per-agent** message history: a nested dict
(`session_id -> agent_name -> list[{role, content}]`), capped at the last
`MAX_TURNS = 12` messages per (session, agent) pair.

Notable design choices:

- **Keyed by both session *and* agent** — switching from the supermarket
  agent to the QA agent doesn't leak that conversation's history into the
  new agent; each agent's context is independent even within one session.
- **In-memory, not backed by a database** — acceptable because this is a
  single-process demo app. The module's own docstring notes that
  LangGraph ships a **checkpointer** abstraction that can persist this same
  kind of state to Redis/a database for a multi-process/production
  deployment — that's a drop-in upgrade path, not a rewrite, if this app
  needed to survive restarts or run behind multiple workers.
- The same module also holds the **shopping cart** (`_CARTS`) and small
  scratch **state** dict (`_STATE`) per session, using the same pattern.

---

## 14. Supporting pieces: Calendar OAuth, weather API, invoices, eval harness

- **Google Calendar integration** ([`tools/calendar_tools.py`](tools/calendar_tools.py))
  uses the standard OAuth2 **"installed app" flow**: on first use,
  `InstalledAppFlow.from_client_secrets_file` opens a browser for the user to
  log in and approve calendar access; the resulting token is cached to
  `credentials/token.json` and silently refreshed after that, so the login
  only happens once. See [`.env.example`](.env.example) and
  [`credentials/credentials.json.example`](credentials/credentials.json.example)
  for how to set up your own credentials (never commit the real files —
  they're git-ignored on purpose).
- **Weather lookup** ([`tools/weather_tools.py`](tools/weather_tools.py)) uses
  **Open-Meteo**, a free, no-API-key weather API: geocode the place name to
  lat/lon, then fetch current conditions for those coordinates.
- **Invoices** ([`tools/invoice_pdf.py`](tools/invoice_pdf.py)) render a PDF
  receipt for a placed order using `reportlab`, served as a downloadable
  response from `/api/supermarket/invoice/pdf`.
- **Evaluation harness** ([`eval/evaluate_agents.py`](eval/evaluate_agents.py))
  — see §6 for what a harness is generally; this is a small, fully
  local/free regression check: it runs a fixed set of test messages through
  the real orchestrator and asserts simple things (expected keyword present,
  guardrail blocked/allowed correctly). If `LANGCHAIN_API_KEY` +
  `LANGCHAIN_TRACING_V2=true` are set, the same runs are also traced for
  free on LangSmith so each step (tool calls, retries, latencies) can be
  inspected in their UI — but tracing is optional and nothing else in the
  app depends on it.

---

## 15. Tech stack reference

| Layer | Choice | Why (as used here) |
|---|---|---|
| Web framework | Flask + Flask-CORS | Small, simple JSON API + server-rendered chat page |
| LLM | OpenRouter *or* Google Gemini free-tier models (user's choice via `.env`) | Free to run, provider-agnostic via one `get_llm()` factory (§3) |
| LLM orchestration | LangChain + LangGraph (`create_react_agent`) | Tool-calling agents with a real reasoning/acting loop (§4, §5) |
| Agent harness | `agent_factory.run_agent()` (custom, on top of LangGraph) + `eval/evaluate_agents.py` | Shared runtime loop for all 4 agents, plus a regression-check harness (§6) |
| Agent-to-tool protocol (weather) | MCP (`mcp`, `langchain-mcp-adapters`) | Demonstrates the MCP client/server pattern (§8) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` | Free, local, fast, good for short-passage semantic search |
| Vector store | FAISS (`faiss-cpu`) | Free, local, no server to run, persists to disk |
| Document parsing | `pypdf`, `python-docx`, `python-pptx` | One loader per format actually present in `data/` |
| Web fallback search | `wikipedia`, `duckduckgo-search` | Free, no API key, used only when local RAG doesn't answer |
| Calendar | `google-api-python-client` + `google-auth-oauthlib` | Standard Google OAuth2 installed-app flow |
| PDF generation | `reportlab` | Invoice rendering |

---

## 16. Possible future improvements

These are explicitly **not implemented** today — listed here so the gap is a
documented decision, not an oversight:

- **Hybrid search / re-ranking** for the RAG pipeline (BM25 + dense, fused or
  re-ranked) — would help once `data/` grows past a handful of short FAQ
  documents, or needs exact-match recall on IDs/codes (§10).
- **A real LLM response cache** (e.g. semantic caching of prompt→response
  pairs) — would cut latency/cost on repeated or near-duplicate questions;
  currently every message gets a fresh model call (§11).
- **Persistent, cross-restart conversation memory** — swapping the in-memory
  dict in `agents/memory.py` for LangGraph's checkpointer backed by
  Redis/Postgres, so history survives a server restart or works across
  multiple worker processes (§13).
- **LLM-based (or hybrid) top-level routing** instead of the fixed menu
  choice — would allow free-text "I want to order milk" without the user
  first clicking a menu option, at the cost of routing accuracy risk that
  the current explicit menu avoids entirely (§7).
