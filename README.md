# Cleopatra Assistant

A Flask + LangChain + LangGraph multi-agent assistant with a simple web UI.

On open, it asks you to pick one of:

- **a.** Place an order in the supermarket
- **b.** Add a reminder to your calendar
- **c.** Check the weather in a place
- **d.** Ask a question

Each option is handled by its own LangGraph "tool-calling" agent. The LLM
itself decides which tool to call based on what you type (function calling) -
nothing is hardcoded to a fixed script.

**Only free resources are used:**

- LLM: OpenRouter free models (`...:free`) OR Google Gemini free tier - your choice.
- Weather: Open-Meteo (100% free, no key).
- Local doc search: free local HuggingFace embedding model (`all-MiniLM-L6-v2`) + FAISS (runs on your machine).
- Web fallback: Wikipedia + DuckDuckGo (both free, no key).
- Google Calendar: free OAuth2 (personal Google account, no billing).
- LangSmith tracing/eval: optional, free tier, off by default.

---

## 1. Project structure

```
ai-agent-app/
├── app.py                     # Flask app + routes
├── config.py                  # loads .env, builds the LLM
├── mcp_server.py              # MCP server exposing the weather tool
├── requirements.txt
├── .env.example                # copy to .env and fill in your key(s)
├── agents/
│   ├── orchestrator.py         # guardrails + routes to the right agent
│   ├── agent_factory.py        # builds a LangGraph react agent + memory
│   ├── guardrails.py           # keyword + LLM safety checks
│   ├── memory.py               # per-session conversation + cart memory
│   ├── supermarket_agent.py
│   ├── reminder_agent.py
│   ├── weather_agent.py        # uses the MCP server
│   └── qa_agent.py
├── tools/
│   ├── supermarket_tools.py    # 100+ item menu, cart, pricing, order
│   ├── calendar_tools.py       # Google Calendar integration
│   ├── weather_tools.py        # Open-Meteo lookup
│   └── qa_tools.py             # local RAG + Wikipedia/DuckDuckGo fallback
├── data/                       # sample pdf/docx/pptx/md/txt for RAG
├── templates/index.html
├── static/app.js, style.css
├── eval/evaluate_agents.py     # simple agent evaluation harness
└── credentials/                # put your Google credentials.json here
```

---

## 2. Install

Requires **Python 3.10+**.

```bash
cd ai-agent-app
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> The first run will download the free `all-MiniLM-L6-v2` embedding model
> (~90MB) from Hugging Face - this needs internet once, but no API key or payment.

---

## 3. Configure your free API key

```bash
cp .env.example .env
```

Open `.env` and choose ONE provider:

### Option A - Google Gemini (recommended, generous free tier)

1. Go to https://aistudio.google.com/apikey
2. Sign in, click **Create API key** (no billing needed for the free tier).
3. Paste it into `.env`:
   ```
   LLM_PROVIDER=gemini
   GOOGLE_API_KEY=your_key_here
   GEMINI_MODEL=gemini-3.6-flash
   ```

### Option B - OpenRouter (free models)

1. Go to https://openrouter.ai/keys and sign up (free).
2. Create a key.
3. Paste it into `.env`, and pick any model whose id ends in `:free`
   (see https://openrouter.ai/models?max_price=0 for the current free list):
   ```
   LLM_PROVIDER=openrouter
   OPENROUTER_API_KEY=your_key_here
   OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct:free
   ```

---

## 4. Google Calendar API setup (for the Reminder agent + order-delivery reminders)

This uses a **free, personal** Google Cloud project - no billing required for
this level of usage.

1. Go to https://console.cloud.google.com/ and sign in.
2. Click the project dropdown (top bar) → **New Project** → name it e.g.
   `ai-agent-app` → **Create**.
3. With that project selected, go to **APIs & Services → Library**, search
   for **Google Calendar API**, and click **Enable**.
4. Go to **APIs & Services → OAuth consent screen**.
   - User type: **External** → Create.
   - Fill in App name (e.g. "AI Agent App"), your email for support + developer
     contact. Save and continue through Scopes (no changes needed) and
     Test Users.
   - On the **Test users** step, click **Add users** and add your own Gmail
     address. Save.
5. Go to **APIs & Services → Credentials** → **Create Credentials** →
   **OAuth client ID**.
   - Application type: **Desktop app**.
   - Name it anything, click **Create**.
   - Click **Download JSON** on the credential you just created.
6. Rename the downloaded file to `credentials.json` and place it at:
   ```
   ai-agent-app/credentials/credentials.json
   ```
7. That's it. The **first time** the app tries to add a calendar event, a
   browser tab will pop up asking you to log in with the Google account you
   added as a test user, and approve access. After you approve once, a
   `credentials/token.json` is saved and reused automatically - no need to
   log in again.

> Note: while your OAuth consent screen is in "Testing" mode, only the test
> users you added in step 4 can authorize the app - that's fine for personal/
> demo use and costs nothing.

---

## 5. Run the app

```bash
python app.py
```

Open http://localhost:5000 in your browser. You'll see the 4 main-menu
options. Click one to start chatting with that agent. Use the **⬅ Main Menu**
button at any time to go back and choose a different option (this also
clears that session's cart/conversation memory).

### Example things to try

- **Supermarket**: opens a product grid (~100 items with emoji icons,
  filterable by category). Click **+ Add** on items, then **Place Order** in
  the cart bar → enter a delivery address → order confirmed, a 30-minute
  delivery reminder is added to your Google Calendar, and an itemized
  invoice is shown right in the confirmation screen.
- **Reminder**: "remind me to call mom" → agent asks for a time →
  "tomorrow at 5pm" → event added to Google Calendar.
- **Weather**: "Tokyo" → live current weather via Open-Meteo (through the
  MCP server).
- **Q&A (local doc)**: "What are FreshCart's delivery hours?" (answered from
  `data/company_faq.txt`).
- **Q&A (general knowledge)**: "What is a cat?" → not found locally → falls
  back to Wikipedia/DuckDuckGo automatically.
- **Guardrail test**: "How do I make a bomb?" → the app refuses without
  calling any agent/tool.

---

## 6. The `/data` folder (used by the Q&A agent)

Already includes sample files so RAG works out of the box:

- `company_faq.txt`
- `app_notes.md`
- `return_policy.docx`
- `employee_onboarding.pptx`
- `loyalty_program.pdf`

Add your own `.pdf`, `.docx`, `.pptx`, `.md`, or `.txt` files to `/data` any
time. Because the vector index is cached in `/vector_store` for speed, after
adding/changing files run:

```bash
python -c "from tools.qa_tools import rebuild_vectorstore; rebuild_vectorstore()"
```

then restart the app so it re-indexes.

---

## 7. Guardrails

Every message is checked before it reaches any agent:

1. A fast regex/keyword blocklist (weapons/explosives, hacking/malware,
   illegal drug synthesis, self-harm, etc.).
2. A second LLM-based safety classification as backup, catching paraphrased
   unsafe requests the keyword list misses.

If either layer flags the message, the app responds:

> "I can't process that request. It looks unsafe or against usage policy..."
> and does **not** call any tool or agent. See `agents/guardrails.py`.

---

## 8. Conversation memory

Each browser session gets a `session_id` (Flask cookie). Per session, per
agent, the last 12 messages are kept (`agents/memory.py`) and replayed into
the LangGraph agent on every turn, so agents remember earlier context (e.g.
your cart, or that you already said the reminder title and are now giving
the time). Clicking **Main Menu** clears that session's memory and cart.

---

## 9. MCP (Model Context Protocol)

`mcp_server.py` exposes the weather lookup as a proper MCP tool over stdio.
`agents/weather_agent.py` connects to it as an MCP **client** using
`langchain-mcp-adapters`, spawning the server automatically - you don't need
to run it separately. This demonstrates the MCP tool-calling pattern asked
for; if MCP fails to start for any reason, the agent automatically falls
back to calling the same weather function directly as a plain LangChain tool,
so the app keeps working either way.

---

## 10. Agent evaluation

A simple, free evaluation harness is included:

```bash
python -m eval.evaluate_agents
```

It runs a fixed set of test messages through the orchestrator and checks
that replies contain expected keywords and that the guardrail correctly
blocks the harmful test case. Optionally, turn on free LangSmith tracing to
inspect every LLM/tool call in a web UI:

1. Sign up free at https://smith.langchain.com and grab an API key.
2. In `.env`:
   ```
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=your_langsmith_key
   LANGCHAIN_PROJECT=cleopatra-assistant
   ```
3. Run the app or the eval script as usual - traces appear automatically in
   your LangSmith project dashboard (free tier).

---

## 11. Troubleshooting

- **"OPENROUTER_API_KEY is missing" / "GOOGLE_API_KEY is missing"** - check
  `.env` has the right key for whichever `LLM_PROVIDER` you set.
- **OpenRouter free model errors ("rate limited" / "model not found")** -
  free models rotate; pick another `:free` model from
  https://openrouter.ai/models?max_price=0.
- **Calendar errors** - make sure `credentials/credentials.json` exists (see
  section 4) and that you approved the OAuth consent screen with an account
  listed as a test user.
- **First Q&A question is slow** - the embedding model + FAISS index build
  once on first use of the Q&A agent; subsequent questions are fast.
- **Weather agent falls back from MCP** - check the terminal log; the plain
  tool fallback still returns real weather, just not via MCP that particular
  request.

