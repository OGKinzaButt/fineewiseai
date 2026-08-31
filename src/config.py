"""
config.py
---------
Central place for app settings, constants, and Streamlit form options.
No AI logic lives here — just configuration.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ----------------------------------------------------------------------
# App metadata
# ----------------------------------------------------------------------
APP_NAME = "FinWise AI"
APP_TAGLINE = "AI-Powered Personal Financial Analysis & Smart Budget Assistant"
APP_ICON = "💚"

DISCLAIMER_TEXT = (
    "FinWise AI is an **educational prototype**. It does not provide guaranteed "
    "investment advice, does not execute financial transactions, and is not "
    "connected to any real bank account. Nothing shown here is a guaranteed "
    "financial outcome. Always consult a qualified, licensed financial "
    "professional before making real financial decisions."
)

# ----------------------------------------------------------------------
# Model / LangChain settings
# ----------------------------------------------------------------------
DEFAULT_MODEL = "gpt-4o-mini"
AVAILABLE_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"]
DEFAULT_TEMPERATURE = 0.4

# The key can come from a local .env (developer/testing use) OR be supplied
# by the user at runtime through the "Connect your key" screen. The
# runtime key (session-only) always takes priority.
ENV_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ----------------------------------------------------------------------
# Caching
# ----------------------------------------------------------------------
CACHE_OPTIONS = ["No cache", "In-memory cache", "SQLite cache (persistent)"]
SQLITE_CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", ".cache", "finwise_cache.db")

# ----------------------------------------------------------------------
# Form options
# ----------------------------------------------------------------------
EXPENSE_CATEGORIES = [
    ("housing", "Housing / Rent"),
    ("food", "Food & Groceries"),
    ("transportation", "Transportation"),
    ("utilities", "Utilities"),
    ("education", "Education"),
    ("healthcare", "Healthcare"),
    ("entertainment", "Entertainment"),
    ("debt", "Loan / Debt Payments"),
    ("other", "Other"),
]
# NOTE: assignment lists 9 named categories + allows a 10th custom one if
# needed; "other" doubles as the flexible 9th/10th bucket.

FINANCIAL_GOALS = [
    "Save money",
    "Build an emergency fund",
    "Pay off debt",
    "Save for a vacation",
    "Start a business",
    "Improve budgeting",
]

CURRENCIES = ["USD ($)", "PKR (Rs)", "EUR (€)", "GBP (£)", "INR (₹)", "AED (د.إ)"]

# ----------------------------------------------------------------------
# Financial health score bands (educational only)
# ----------------------------------------------------------------------
SCORE_BANDS = [
    (80, 100, "Strong", "#1f8a5f"),
    (60, 79, "Generally healthy", "#2f9e44"),
    (40, 59, "Needs improvement", "#e8850c"),
    (0, 39, "High attention", "#c92a2a"),
]


def score_band(score: int):
    for low, high, label, color in SCORE_BANDS:
        if low <= score <= high:
            return label, color
    return "Unknown", "#888888"
