# FinWise AI
👉 🔗 Try Live Demo: FineWise AI — Live Demo 
👉 🔗 View Presentation: FineWise AI — Prezi Presentation

AI-Powered Personal Financial Analysis & Smart Budget Assistant — a
Streamlit + LangChain educational prototype.

> ⚠️ **Educational use only.** FinWise AI does not provide guaranteed
> investment advice, does not execute financial transactions, and is not
> connected to any real bank account. Consult a qualified, licensed
> financial professional before making real financial decisions.

## What it does

1. You enter monthly income, up to ten expense categories, current
   savings, and a financial goal.
2. Python (`src/financial_calculator.py`) deterministically computes total
   expenses, remaining income, savings ratio, expense ratio, and a
   preliminary 0–100 score. This math never touches the LLM.
3. Those numbers are inserted into LangChain prompts
   (`src/prompts.py`) and sent to OpenAI via a reusable chain
   (`src/chains.py`).
4. The model returns structured JSON (summary, health score, risk level,
   spending analysis, priorities, budget tips, savings strategy, and a
   next-month action plan), which is safely parsed
   (`src/utils.py`) and rendered as a dashboard.
5. A separate narrative recommendation is **streamed** live into the UI
   with `llm.stream()` + `st.write_stream()`.

## Getting your own key in

The app opens on a **"Connect your OpenAI key"** screen. Paste an OpenAI
API key (`sk-...`) and click **Start Assistant**. The key is kept only in
`st.session_state` for that browser session — it is never written to
disk, `.env`, or any database, and disappears when you close or reload
the tab.

If you're developing locally and don't want to paste a key every time,
you can instead copy `.env.example` to `.env` and set `OPENAI_API_KEY`
there — but this is for local development only; never commit a real key.

## Setup

```bash
# 1. Clone / unzip the project, then:
cd finwise_ai
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional, local dev only) set up a .env for a default key
cp .env.example .env
# edit .env and add your key

# 4. Run the app
streamlit run app.py
```

Then open the local URL Streamlit prints (usually
`http://localhost:8501`), paste your OpenAI API key on the setup screen,
and click **Start Assistant**.

## Caching: In-memory vs SQLite

LangChain checks the globally-registered cache before every LLM call. If
the exact same prompt was sent before, it returns the cached response
instead of calling OpenAI again — faster, and no extra API cost.

| | In-memory cache | SQLite cache |
|---|---|---|
| Stored | RAM | `.cache/finwise_cache.db` on disk |
| Speed | Fastest | Fast, slightly slower (disk I/O) |
| Survives restart? | No | Yes |
| Best for | One session | Reusing across app restarts |

Switch between them (or turn caching off) from the sidebar — the choice
is applied immediately via `set_llm_cache()` in `src/cache_manager.py`.

## Python vs. AI — what's deterministic, what's generative

- **Deterministic (Python only, `financial_calculator.py`):** total
  expenses, remaining income, savings ratio, expense ratio, debt ratio,
  and a preliminary heuristic score. Same inputs always give the same
  outputs — no API call involved.
- **Generative (LangChain + OpenAI):** the written summary, spending
  observations/recommendations, risk level, priorities, budget tips,
  savings strategy, and action plan. These are educational, qualitative
  interpretations of the Python numbers — not guaranteed outcomes, and
  they can vary between runs (controlled by the temperature slider).

## Project structure

```
finwise_ai/
├── app.py                    # Streamlit UI (run this)
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── config.py              # settings + form options
│   ├── prompts.py              # PromptTemplate + ChatPromptTemplate + JSON schema
│   ├── financial_calculator.py # deterministic maths - no AI
│   ├── chains.py                # ChatOpenAI, chain, streaming
│   ├── cache_manager.py         # in-memory + SQLite caching
│   └── utils.py                  # safe JSON parsing + helpers
└── docs/
    └── FinTech_AI_Assignment.pdf
```

## Test scenarios

| # | Input | Expected calculation | Expected AI response |
|---|---|---|---|
| 1 | Income 8000, expenses ~2000 | Large positive remaining; high savings ratio | High score; LOW risk; growth-focused tips |
| 2 | Income 2000, expenses ~2600 | Negative remaining; expense ratio >100% | Low score; HIGH risk; urgent cost-cutting |
| 3 | Income 5000, debt 2500 | High debt share of income | MEDIUM/HIGH risk; debt-reduction priorities |
| 4 | Income 4000, savings 1200 | Savings ratio ~30% | High score; LOW risk; reinforce good habits |
| 5 | Income 3000, expenses 3000 | Remaining = 0 | MEDIUM/HIGH risk; find room to save |

## Disclaimer

Every screen in this app repeats the same reminder: FinWise AI is an
educational prototype. It is not financial advice and must not be used
to make real investment or money decisions.
