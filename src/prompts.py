"""
prompts.py
----------
All prompt engineering lives here: the reusable PromptTemplate, the
ChatPromptTemplate (system + human), the JSON output schema, and the
narrative/streaming template used for the live-typed recommendation.
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ----------------------------------------------------------------------
# JSON schema the model must return (kept as a string to embed in prompts)
# ----------------------------------------------------------------------
JSON_SCHEMA = """{
  "financial_summary": "",
  "financial_health_score": 0,
  "spending_analysis": [
    { "category": "", "observation": "", "recommendation": "" }
  ],
  "risk_level": "",
  "top_priorities": [],
  "budget_recommendations": [],
  "savings_strategy": [],
  "next_month_action_plan": []
}"""

# LangChain's default PromptTemplate/ChatPromptTemplate formatting treats
# single curly braces as variable placeholders. Since the JSON schema above
# is full of literal braces, we need an escaped copy (doubled braces) to
# safely embed it inside template strings without it being parsed as
# format variables.
JSON_SCHEMA_ESCAPED = JSON_SCHEMA.replace("{", "{{").replace("}", "}}")

# ----------------------------------------------------------------------
# System role: the safety + persona instructions (used by both the JSON
# chain and the streaming/narrative chain).
# ----------------------------------------------------------------------
SYSTEM_INSTRUCTIONS = """You are FinWise AI, an educational personal-finance assistant.

SAFETY RULES (never break these):
- You are NOT a licensed financial advisor. You must never claim to guarantee
  any financial outcome.
- You do not execute transactions, move money, or access real bank accounts.
- Frame everything as general education, not personalized financial advice.
- Always imply the user should consult a qualified financial professional for
  real decisions.
- Base every observation strictly on the numbers provided. Do not invent
  figures that were not given to you.
- financial_health_score bands (educational only): 80-100 strong,
  60-79 generally healthy, 40-59 needs improvement, below 40 high attention.

Your job: analyse the user's monthly income, expenses, savings, and goal,
identify high-expense areas and savings potential, flag risk patterns, and
produce a clear, encouraging, structured summary."""

# ----------------------------------------------------------------------
# 1) PromptTemplate — single reusable string template (LLMChain use)
# ----------------------------------------------------------------------
FINANCIAL_ANALYSIS_PROMPT = PromptTemplate(
    input_variables=[
        "monthly_income",
        "total_expenses",
        "remaining_income",
        "savings",
        "savings_ratio",
        "expense_ratio",
        "financial_goal",
        "expense_breakdown",
    ],
    template=f"""{SYSTEM_INSTRUCTIONS}

Analyse the following user's finances:

Monthly income: {{monthly_income}}
Total expenses: {{total_expenses}}
Remaining income after expenses: {{remaining_income}}
Current monthly savings: {{savings}}
Savings ratio: {{savings_ratio}}%
Expense ratio: {{expense_ratio}}%
Financial goal: {{financial_goal}}

Expense breakdown:
{{expense_breakdown}}

Respond with ONLY valid JSON matching exactly this schema (no markdown
fences, no commentary before or after):

{JSON_SCHEMA_ESCAPED}
""",
)

# ----------------------------------------------------------------------
# 2) ChatPromptTemplate — System + Human messages, same data, chat-style
# ----------------------------------------------------------------------
JSON_CHAT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTIONS + "\n\nAlways reply with ONLY valid JSON "
                   "matching the exact schema you are given. No markdown fences."),
        (
            "human",
            """Here is my financial data for this month:

Monthly income: {monthly_income}
Total expenses: {total_expenses}
Remaining income: {remaining_income}
Current savings: {savings}
Savings ratio: {savings_ratio}%
Expense ratio: {expense_ratio}%
Financial goal: {financial_goal}

Expense breakdown:
{expense_breakdown}

Return ONLY JSON matching this schema:
""" + JSON_SCHEMA_ESCAPED,
        ),
    ]
)

# ----------------------------------------------------------------------
# 3) Narrative / streaming template — used with .stream() for the
#    "typing" recommendation shown live in the UI (plain text, not JSON).
# ----------------------------------------------------------------------
NARRATIVE_CHAT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTIONS + "\n\nWrite a warm, encouraging, plain-text "
                   "narrative recommendation (4-6 short paragraphs, no JSON, no markdown "
                   "headers) that a real person would enjoy reading."),
        (
            "human",
            """My monthly income is {monthly_income}, total expenses are
{total_expenses}, leaving {remaining_income} remaining. I currently save
{savings} per month (a savings ratio of {savings_ratio}%, expense ratio of
{expense_ratio}%). My goal is: {financial_goal}.

Expense breakdown:
{expense_breakdown}

Write me a short, personalized narrative recommendation.""",
        ),
    ]
)


# ----------------------------------------------------------------------
# Demo helper: shows how SystemMessage / HumanMessage / AIMessage form a
# raw conversation, as required by the assignment (section 10).
# ----------------------------------------------------------------------
def build_message_demo(prompt_dict: dict, sample_ai_reply: str | None = None):
    """
    Returns a list of LangChain message objects illustrating the raw
    System -> Human -> (optional AI) conversation shape, independent of
    any prompt template. Useful for a "Message Objects Demo" tab in the UI.
    """
    messages = [
        SystemMessage(content=SYSTEM_INSTRUCTIONS),
        HumanMessage(
            content=(
                f"My income is {prompt_dict['monthly_income']}, total expenses "
                f"{prompt_dict['total_expenses']}, remaining "
                f"{prompt_dict['remaining_income']}, savings "
                f"{prompt_dict['savings']}, goal: {prompt_dict['financial_goal']}."
            )
        ),
    ]
    if sample_ai_reply:
        messages.append(AIMessage(content=sample_ai_reply))
    return messages
