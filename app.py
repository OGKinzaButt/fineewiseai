"""
app.py — FinWise AI
--------------------
Streamlit entry point.

Run with:
    streamlit run app.py

Flow:
  1. "Connect your key" gate screen (styled like the provided mockup) —
     the user pastes their own OpenAI API key. It lives only in
     st.session_state for this browser session; it is never written to
     disk and never leaves this process except to call OpenAI directly.
  2. Once connected, the full FinWise AI dashboard unlocks: income /
     expense form -> Python calculations -> LangChain analysis -> JSON
     dashboard + streamed narrative recommendation.
"""

import time
import streamlit as st

from src import config
from src.financial_calculator import FinancialCalculation
from src.cache_manager import apply_cache
from src.chains import build_llm, run_financial_analysis, stream_recommendations
from src.prompts import build_message_demo
from src.utils import format_currency

st.set_page_config(
    page_title="FinWise AI",
    page_icon="💚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ============================================================================
# GLOBAL STYLE
# ============================================================================
st.markdown(
    """
    <style>
        html, body, [class*="css"]  {
            font-family: -apple-system, "Segoe UI", Inter, sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 50% 0%, #f4f2ea 0%, #eeece3 60%, #e9e6db 100%);
        }
        #MainMenu, footer, header {visibility: hidden;}

        /* ---- Gate card ---- */
        .fw-card {
            max-width: 460px;
            margin: 3.5rem auto 0 auto;
            background: #ffffff;
            border-radius: 20px;
            padding: 40px 40px 32px 40px;
            box-shadow: 0 20px 45px rgba(30, 30, 20, 0.12);
        }
        .fw-icon-box {
            width: 44px; height: 44px;
            background: linear-gradient(160deg, #2e6b52, #1f4d3c);
            border-radius: 12px;
            display: flex; align-items: center; justify-content: center;
            font-size: 22px;
            margin-bottom: 18px;
        }
        .fw-eyebrow {
            color: #2e6b52;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }
        .fw-heading {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 28px;
            line-height: 1.25;
            font-weight: 700;
            color: #1c1c1a;
            margin-bottom: 14px;
        }
        .fw-body {
            color: #666359;
            font-size: 14.5px;
            line-height: 1.6;
            margin-bottom: 22px;
        }
        .fw-label {
            color: #1c1c1a;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .fw-helper {
            color: #8a8676;
            font-size: 12.5px;
            margin-top: 8px;
        }
        .fw-helper a { color: #2e6b52; text-decoration: underline; }
        .fw-footer {
            display: flex; gap: 8px; align-items: flex-start;
            color: #9a9788; font-size: 12px; line-height: 1.55;
            border-top: 1px dashed #e4e1d5;
            padding-top: 18px; margin-top: 22px;
        }

        /* Text input styling */
        div[data-testid="stTextInput"] input {
            border: 1.5px solid #2e6b52 !important;
            border-radius: 10px !important;
            padding: 12px 14px !important;
            background: #fbfbf8 !important;
            font-size: 14px !important;
        }

        /* Primary CTA button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(180deg, #d68a2a, #c1720f);
            border: none;
            border-radius: 10px;
            padding: 12px 0;
            font-weight: 700;
            font-size: 15px;
            width: 100%;
            box-shadow: 0 8px 18px rgba(193, 114, 15, 0.28);
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(180deg, #e0952f, #c97c18);
        }

        /* secondary (show/hide) button */
        div.stButton > button[kind="secondary"] {
            background: transparent;
            border: none;
            color: #2e6b52;
            font-weight: 600;
            font-size: 13px;
            padding: 0;
        }

        .fw-error {
            background: #fbe9e9;
            color: #b3413a;
            border-radius: 10px;
            padding: 12px 14px;
            font-size: 13.5px;
            margin: 6px 0 16px 0;
        }

        /* Main dashboard header */
        .fw-dash-header {
            display: flex; align-items: center; gap: 12px; margin-bottom: 4px;
        }
        .fw-badge {
            display: inline-block; background: #eaf3ee; color: #1f4d3c;
            font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
            padding: 3px 9px; border-radius: 999px; text-transform: uppercase;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# SESSION STATE DEFAULTS
# ============================================================================
defaults = {
    "openai_api_key": "",
    "key_connected": False,
    "show_key": False,
    "key_error": "",
    "cache_choice": "No cache",
    "cache_status": "",
    "last_calc": None,
    "last_ai_result": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_session():
    for k, v in defaults.items():
        st.session_state[k] = v


# ============================================================================
# SCREEN 1 — CONNECT YOUR OPENAI KEY (styled like the provided mockup)
# ============================================================================
def render_key_gate():
    st.markdown('<div class="fw-card">', unsafe_allow_html=True)

    st.markdown('<div class="fw-icon-box">💰</div>', unsafe_allow_html=True)
    st.markdown('<div class="fw-eyebrow">FINWISE AI · SETUP</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="fw-heading">Connect your OpenAI key<br>to begin</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="fw-body">FinWise AI runs on your own OpenAI account. '
        "Drop in your API key below — it stays in this browser session only, "
        "and is never saved to disk or sent anywhere except OpenAI.</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="fw-label">OpenAI API Key</div>', unsafe_allow_html=True)

    col_input, col_toggle = st.columns([5, 1])
    with col_input:
        key_value = st.text_input(
            "OpenAI API Key",
            value=st.session_state.openai_api_key,
            type="default" if st.session_state.show_key else "password",
            placeholder="sk-...",
            label_visibility="collapsed",
            key="key_input_field",
        )
    with col_toggle:
        st.write("")
        if st.button("Show" if not st.session_state.show_key else "Hide", key="toggle_show", type="secondary"):
            st.session_state.show_key = not st.session_state.show_key
            st.rerun()

    st.markdown(
        '<div class="fw-helper">Don\'t have a key? Create one at '
        '<a href="https://platform.openai.com/api-keys" target="_blank">platform.openai.com</a>.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.key_error:
        st.markdown(f'<div class="fw-error">{st.session_state.key_error}</div>', unsafe_allow_html=True)

    st.write("")
    if st.button("Start Assistant", type="primary", key="start_assistant"):
        candidate = (key_value or "").strip()
        if not candidate:
            st.session_state.key_error = "Please enter your OpenAI API key."
        elif not candidate.startswith("sk-") or len(candidate) < 20:
            st.session_state.key_error = "That doesn't look like a valid OpenAI API key. Keys start with 'sk-'."
        else:
            st.session_state.openai_api_key = candidate
            st.session_state.key_connected = True
            st.session_state.key_error = ""
            st.rerun()

    st.markdown(
        '<div class="fw-footer">🔒&nbsp;<span>Your key lives only in this session\'s memory — '
        "it disappears the moment you close or reload the tab. FinWise AI never stores it in a "
        "database, file, or environment variable.</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# SCREEN 2 — MAIN DASHBOARD
# ============================================================================
def render_sidebar():
    with st.sidebar:
        st.markdown("### 💚 FinWise AI")
        st.caption(config.APP_TAGLINE)
        st.info(config.DISCLAIMER_TEXT)

        st.markdown("---")
        st.markdown("**Model settings**")
        model = st.selectbox("Model", config.AVAILABLE_MODELS, index=0)
        temperature = st.slider("Creativity (temperature)", 0.0, 1.0, config.DEFAULT_TEMPERATURE, 0.05)

        st.markdown("**Caching**")
        cache_choice = st.selectbox("Cache mode", config.CACHE_OPTIONS,
                                     index=config.CACHE_OPTIONS.index(st.session_state.cache_choice))
        if cache_choice != st.session_state.cache_choice or not st.session_state.cache_status:
            st.session_state.cache_choice = cache_choice
            st.session_state.cache_status = apply_cache(cache_choice)
        st.caption(st.session_state.cache_status)

        st.markdown("---")
        if st.button("🔄 Reset session", use_container_width=True):
            reset_session()
            st.rerun()

        st.markdown("---")
        st.caption(
            f"Key connected: `sk-...{st.session_state.openai_api_key[-4:]}` "
            "(session-only, never persisted)."
        )

    return model, temperature


def render_form():
    st.subheader("📋 Your Monthly Financial Snapshot")
    st.caption(config.DISCLAIMER_TEXT)

    with st.form("financial_form"):
        col1, col2 = st.columns(2)
        with col1:
            monthly_income = st.number_input("Monthly income", min_value=0.0, step=50.0, value=4000.0)
            savings = st.number_input("Current monthly savings", min_value=0.0, step=25.0, value=400.0)
        with col2:
            financial_goal = st.selectbox("Financial goal", config.FINANCIAL_GOALS)
            currency = st.selectbox("Currency", config.CURRENCIES)

        st.markdown("**Monthly expenses**")
        expenses = {}
        with st.expander("Expand to enter all expense categories", expanded=True):
            e_cols = st.columns(3)
            for i, (key, label) in enumerate(config.EXPENSE_CATEGORIES):
                with e_cols[i % 3]:
                    expenses[key] = st.number_input(label, min_value=0.0, step=10.0, value=0.0, key=f"exp_{key}")

        submitted = st.form_submit_button("Analyze my finances ➜", type="primary", use_container_width=True)

    if submitted:
        return FinancialCalculation(
            monthly_income=monthly_income,
            expenses=expenses,
            savings=savings,
            financial_goal=financial_goal,
            currency=currency,
        )
    return None


def render_overview(calc: FinancialCalculation):
    st.markdown("### 📊 Financial Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monthly income", format_currency(calc.monthly_income, calc.currency))
    c2.metric("Total expenses", format_currency(calc.total_expenses, calc.currency))
    c3.metric("Remaining income", format_currency(calc.remaining_income, calc.currency))
    c4.metric("Current savings", format_currency(calc.savings, calc.currency))

    c5, c6, c7 = st.columns(3)
    c5.metric("Savings ratio", f"{calc.savings_ratio}%")
    c6.metric("Expense ratio", f"{calc.expense_ratio}%")
    c7.metric("Preliminary score (Python)", f"{calc.preliminary_score}/100")


def render_ai_dashboard(result: dict, calc: FinancialCalculation, llm, prompt_dict):
    st.markdown("### 🤖 AI Financial Analysis")

    score = result.get("financial_health_score", 0)
    label, color = config.score_band(score)
    st.markdown(f"**Financial health score: {score}/100 — {label}**")
    st.progress(score / 100)

    risk = result.get("risk_level", "unknown")
    risk_lower = str(risk).lower()
    if "high" in risk_lower:
        st.error(f"Risk level: {risk}")
    elif "medium" in risk_lower or "moderate" in risk_lower:
        st.warning(f"Risk level: {risk}")
    else:
        st.success(f"Risk level: {risk}")

    st.write(result.get("financial_summary", ""))

    tabs = st.tabs([
        "Spending analysis", "Priorities", "Budget tips",
        "Savings strategy", "Next month plan", "Live recommendation", "Raw messages demo",
    ])

    with tabs[0]:
        for item in result.get("spending_analysis", []):
            with st.expander(f"📁 {item.get('category', 'Category')}"):
                st.write(f"**Observation:** {item.get('observation', '')}")
                st.write(f"**Recommendation:** {item.get('recommendation', '')}")

    with tabs[1]:
        for p in result.get("top_priorities", []):
            st.write(f"- {p}")

    with tabs[2]:
        for b in result.get("budget_recommendations", []):
            st.write(f"- {b}")

    with tabs[3]:
        for s in result.get("savings_strategy", []):
            st.write(f"- {s}")

    with tabs[4]:
        for a in result.get("next_month_action_plan", []):
            st.write(f"- {a}")

    with tabs[5]:
        st.caption("Streamed live from `llm.stream()` via `st.write_stream()`.")
        if st.button("▶️ Generate live recommendation"):
            st.write_stream(stream_recommendations(llm, prompt_dict))

    with tabs[6]:
        st.caption("Demonstration of raw SystemMessage / HumanMessage / AIMessage objects.")
        demo_messages = build_message_demo(prompt_dict, sample_ai_reply=result.get("financial_summary", ""))
        for m in demo_messages:
            st.code(f"{type(m).__name__}: {m.content}", language="text")

    st.info(config.DISCLAIMER_TEXT)


def render_dashboard():
    model, temperature = render_sidebar()

    st.markdown('<span class="fw-badge">Educational Prototype</span>', unsafe_allow_html=True)
    st.title("💚 FinWise AI")
    st.caption(config.APP_TAGLINE)

    calc = render_form()
    if calc is not None:
        st.session_state.last_calc = calc
        st.session_state.last_ai_result = None

    calc = st.session_state.last_calc
    if calc is None:
        st.info("Fill in the form above and click **Analyze my finances** to get started.")
        return

    render_overview(calc)

    llm = build_llm(st.session_state.openai_api_key, model=model, temperature=temperature)
    prompt_dict = calc.as_prompt_dict()

    if st.session_state.last_ai_result is None:
        with st.spinner("FinWise AI is analyzing your finances..."):
            try:
                st.session_state.last_ai_result = run_financial_analysis(llm, prompt_dict)
            except Exception as e:
                st.error(f"Couldn't reach OpenAI: {e}")
                return

    render_ai_dashboard(st.session_state.last_ai_result, calc, llm, prompt_dict)


# ============================================================================
# ROUTER
# ============================================================================
if not st.session_state.key_connected:
    render_key_gate()
else:
    render_dashboard()
