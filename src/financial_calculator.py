"""
financial_calculator.py
------------------------
Pure, deterministic Python math. No LangChain, no OpenAI, no randomness.
Same inputs -> same outputs, every time. The LLM never does arithmetic;
it only interprets the numbers this module produces.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class FinancialCalculation:
    monthly_income: float
    expenses: Dict[str, float]
    savings: float
    financial_goal: str
    currency: str

    total_expenses: float = field(init=False)
    remaining_income: float = field(init=False)
    savings_ratio: float = field(init=False)
    expense_ratio: float = field(init=False)
    debt_ratio: float = field(init=False)
    preliminary_score: int = field(init=False)

    def __post_init__(self):
        self.total_expenses = self._total_expenses()
        self.remaining_income = self._remaining_income()
        self.savings_ratio = self._savings_ratio()
        self.expense_ratio = self._expense_ratio()
        self.debt_ratio = self._debt_ratio()
        self.preliminary_score = self._preliminary_score()

    # ------------------------------------------------------------------
    def _total_expenses(self) -> float:
        return round(sum(self.expenses.values()), 2)

    def _remaining_income(self) -> float:
        return round(self.monthly_income - self.total_expenses, 2)

    def _savings_ratio(self) -> float:
        if self.monthly_income <= 0:
            return 0.0
        return round((self.savings / self.monthly_income) * 100, 2)

    def _expense_ratio(self) -> float:
        if self.monthly_income <= 0:
            return 0.0
        return round((self.total_expenses / self.monthly_income) * 100, 2)

    def _debt_ratio(self) -> float:
        if self.monthly_income <= 0:
            return 0.0
        debt = self.expenses.get("debt", 0.0)
        return round((debt / self.monthly_income) * 100, 2)

    # ------------------------------------------------------------------
    def _preliminary_score(self) -> int:
        """
        Weighted 0-100 heuristic combining:
          - savings ratio      (up to 35 pts)
          - leftover income    (up to 30 pts)
          - expense ratio      (up to 20 pts, penalises overspending)
          - debt burden        (up to 15 pts, penalises high debt share)
        This is a *preliminary* score computed purely in Python before the
        LLM ever sees the data. The LLM produces its own
        `financial_health_score`, which may refine this using qualitative
        context (goal, category mix, etc.).
        """
        if self.monthly_income <= 0:
            return 0

        score = 0.0

        # Savings ratio: 0% -> 0 pts, 20%+ -> full 35 pts
        score += min(self.savings_ratio / 20, 1.0) * 35

        # Leftover income as % of income: 0% -> 0 pts, 25%+ -> full 30 pts
        leftover_pct = (self.remaining_income / self.monthly_income) * 100
        leftover_pct = max(leftover_pct, 0)
        score += min(leftover_pct / 25, 1.0) * 30

        # Expense ratio penalty: <=50% -> full 20 pts, >=120% -> 0 pts
        if self.expense_ratio <= 50:
            score += 20
        elif self.expense_ratio >= 120:
            score += 0
        else:
            score += (1 - (self.expense_ratio - 50) / 70) * 20

        # Debt ratio penalty: 0% -> full 15 pts, >=40% -> 0 pts
        score += max(1 - (self.debt_ratio / 40), 0) * 15

        return int(round(max(0, min(score, 100))))

    # ------------------------------------------------------------------
    def expense_breakdown_text(self) -> str:
        """Human-readable breakdown used inside LLM prompts."""
        lines = []
        for key, amount in self.expenses.items():
            pct = (amount / self.total_expenses * 100) if self.total_expenses > 0 else 0
            lines.append(f"- {key}: {amount:.2f} ({pct:.1f}% of expenses)")
        return "\n".join(lines)

    def as_prompt_dict(self) -> dict:
        """Flat dict matching the PromptTemplate variables exactly."""
        return {
            "monthly_income": self.monthly_income,
            "total_expenses": self.total_expenses,
            "remaining_income": self.remaining_income,
            "savings": self.savings,
            "savings_ratio": self.savings_ratio,
            "expense_ratio": self.expense_ratio,
            "financial_goal": self.financial_goal,
            "expense_breakdown": self.expense_breakdown_text(),
        }
