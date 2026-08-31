"""
utils.py
--------
Small, dependency-light helpers: safe JSON parsing/validation for the
LLM's structured output, plus a couple of formatting helpers for the UI.
"""

import json
import re
from typing import Any, Dict, Optional

REQUIRED_KEYS = [
    "financial_summary",
    "financial_health_score",
    "spending_analysis",
    "risk_level",
    "top_priorities",
    "budget_recommendations",
    "savings_strategy",
    "next_month_action_plan",
]

FALLBACK_RESULT: Dict[str, Any] = {
    "financial_summary": (
        "We couldn't parse a structured response from the AI this time. "
        "Your calculated numbers above are still accurate (they come "
        "directly from Python, not the AI). Please try again."
    ),
    "financial_health_score": 0,
    "spending_analysis": [],
    "risk_level": "unknown",
    "top_priorities": [],
    "budget_recommendations": [],
    "savings_strategy": [],
    "next_month_action_plan": [],
}


def _strip_markdown_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def safe_parse_json(raw_text: str) -> Dict[str, Any]:
    """
    Attempts to parse the model's raw text into the expected schema.
    Falls back to a safe placeholder dict (never raises) so the Streamlit
    UI can always render something instead of crashing.
    """
    if not raw_text:
        return dict(FALLBACK_RESULT)

    cleaned = _strip_markdown_fences(raw_text)

    # First attempt: direct parse
    parsed: Optional[dict] = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Second attempt: extract the first {...} block, in case the model
        # added stray commentary around the JSON.
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return dict(FALLBACK_RESULT)

    # Fill in any missing keys so the UI never KeyErrors.
    result = dict(FALLBACK_RESULT)
    result.update(parsed)
    for key in REQUIRED_KEYS:
        if key not in result:
            result[key] = FALLBACK_RESULT[key]

    # Clamp score into 0-100 int
    try:
        result["financial_health_score"] = max(0, min(100, int(result["financial_health_score"])))
    except (ValueError, TypeError):
        result["financial_health_score"] = 0

    return result


def format_currency(amount: float, currency_label: str) -> str:
    symbol = currency_label.split("(")[-1].replace(")", "") if "(" in currency_label else ""
    return f"{symbol}{amount:,.2f}"
