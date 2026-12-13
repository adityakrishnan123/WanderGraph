"""Human approval: what the user can decide, and what they must be told first."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from wandergraph.choices import ChoiceGroup
from wandergraph.planning import TripPlan, medical_needs
from wandergraph.schemas import TripRequest

MAX_REVISIONS = 3
MAX_FEEDBACK_CHARS = 500


class Approval(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    CANCELLED = "cancelled"


class Decision(BaseModel):
    action: Literal["approve", "pick", "change", "cancel"]
    choice: str = ""  # key of the option to pick
    feedback: str = ""  # what to change
    accept_concerns: bool = False  # must be true to approve a plan that has concerns


class DecisionError(ValueError):
    """The decision isn't allowed. The plan stays as it was."""


def find_concerns(
    plan: TripPlan,
    request: TripRequest,
    problems: list[str],
    budget_checked: bool,
    weather_known: bool,
) -> list[str]:
    """Reasons a person should look closely. These come from code, not from the LLM."""
    concerns = [*problems, *plan.warnings]
    if request.total_budget and not budget_checked:
        concerns.append("The exchange rate is unavailable, so your budget was not checked.")
    if not weather_known:
        concerns.append("Weather data is missing for part of the trip.")
    if plan.unpriced:
        concerns.append(
            f"No price was found for: {'; '.join(plan.unpriced)}. The total leaves it out."
        )
    if medical := medical_needs(request):
        concerns.append(
            f"Food ideas were not checked for: {', '.join(medical)}. "
            "Confirm with each restaurant before eating."
        )
    return concerns


def check_decision(
    decision: Decision, concerns: list[str], revisions: int, options: list[ChoiceGroup]
) -> None:
    if decision.action == "pick":
        picked = {c.key: c for group in options for c in group.choices}.get(decision.choice)
        if picked is None:
            raise DecisionError("That isn't one of the options.")
        if picked.in_plan:
            raise DecisionError("That is already in the plan.")
        if picked.rewrites_days and revisions >= MAX_REVISIONS:
            raise DecisionError(
                "That option needs the days to be rewritten, and no changes are left."
            )
    if decision.action == "approve" and concerns and not decision.accept_concerns:
        raise DecisionError("This plan has concerns. Accept them to approve it.")
    if decision.action == "change":
        if revisions >= MAX_REVISIONS:
            raise DecisionError(f"A plan can be changed {MAX_REVISIONS} times. Approve or cancel.")
        if not decision.feedback.strip():
            raise DecisionError("Say what you would like to change.")
        if len(decision.feedback) > MAX_FEEDBACK_CHARS:
            raise DecisionError(f"Please keep changes under {MAX_FEEDBACK_CHARS} characters.")
