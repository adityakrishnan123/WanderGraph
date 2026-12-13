"""Human approval, change requests and usage limits."""

import httpx
import pytest
from test_agent import RESEARCHED, ScriptedLLM, draft, request, web

from wandergraph import cli
from wandergraph.agent import PlanningSession, PlanStatus
from wandergraph.llm import UsageLimitError
from wandergraph.review import MAX_REVISIONS, Approval, Decision, DecisionError
from wandergraph.travel_options import SampleTravelProvider

APPROVE = Decision(action="approve")
NICER_HOTEL = draft(stays=[{"hotel_id": "H2", "nights": 2}])


def change(feedback="A nicer hotel") -> Decision:
    return Decision(action="change", feedback=feedback)


def session(drafts, trip=None, handler=web) -> PlanningSession:
    llm = ScriptedLLM(RESEARCHED, drafts)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    made = PlanningSession(trip or request(), llm, SampleTravelProvider(), client)
    made.llm = llm
    return made


def test_a_finished_plan_waits_for_approval():
    trip = session([draft()])
    result = trip.start()
    assert result.approval is Approval.PENDING
    assert result.concerns == []
    assert trip.decide(APPROVE).approval is Approval.APPROVED


def test_cancelling():
    trip = session([draft()])
    trip.start()
    assert trip.decide(Decision(action="cancel")).approval is Approval.CANCELLED


def test_nothing_can_be_decided_before_a_plan_or_after_a_decision():
    trip = session([draft()])
    with pytest.raises(DecisionError):
        trip.decide(APPROVE)
    trip.start()
    trip.decide(Decision(action="cancel"))
    with pytest.raises(DecisionError):
        trip.decide(APPROVE)


def test_failed_plans_cannot_be_approved():
    trip = session([draft(flight_ids=["F1"])])
    assert trip.start().approval is None
    with pytest.raises(DecisionError):
        trip.decide(APPROVE)


def test_concerns_must_be_accepted():
    tight = request(total_budget={"amount": 9_000, "currency": "INR"})
    trip = session([draft()], tight)
    assert trip.start().status is PlanStatus.OVER_BUDGET
    with pytest.raises(DecisionError, match="concerns"):
        trip.decide(APPROVE)
    accepted = Decision(action="approve", accept_concerns=True)
    assert trip.decide(accepted).approval is Approval.APPROVED


@pytest.mark.parametrize(
    ("diet", "raised"),
    [("severe peanut allergy", True), ("gluten free", True), ("coeliac", True), ("vegan", False)],
)
def test_medical_diets_are_a_concern(diet, raised):
    result = session([draft()], request(dietary_needs=[diet])).start()
    assert any("Food ideas were not checked" in c for c in result.concerns) is raised


def test_unverified_allergy_claims_are_rejected():
    """The live model called a food court "peanut-free" for someone with a severe allergy."""
    claim = draft(summary="Dinner at a peanut\u2011free hawker centre.")
    trip = session([claim, draft()], request(dietary_needs=["severe peanut allergy"]))
    assert trip.start().status is PlanStatus.PLANNED
    assert "unverified" in trip.llm.briefs[1]["problems_to_fix"][0]
    # Without a medical need the wording is harmless.
    assert session([claim]).start().plan.summary.startswith("Dinner at a peanut")


def test_missing_live_data_is_a_concern(monkeypatch):
    monkeypatch.setattr("wandergraph.live_data.time.sleep", lambda seconds: None)
    result = session([draft()], handler=lambda r: httpx.Response(503)).start()
    assert any("budget was not checked" in c for c in result.concerns)
    assert any("Weather data is missing" in c for c in result.concerns)


def test_a_change_request_revises_the_plan():
    trip = session([draft(), NICER_HOTEL])
    trip.start()
    result = trip.decide(change())
    brief = trip.llm.briefs[1]
    assert brief["changes_requested"] == ["A nicer hotel"]
    assert brief["current_plan"]["stays"][0]["hotel_id"] == "H1"
    assert result.approval is Approval.PENDING  # the new version needs its own approval
    assert result.plan.stays[0].hotel.id == "H2"
    assert result.notice.startswith("Revised.")


def test_earlier_changes_are_kept_in_later_ones():
    other = draft(stays=[{"hotel_id": "H3", "nights": 2}])
    trip = session([draft(), NICER_HOTEL, other])
    trip.start()
    trip.decide(change("one"))
    trip.decide(change("two"))
    assert trip.llm.briefs[2]["changes_requested"] == ["one", "two"]


def test_an_unchanged_plan_is_not_reported_as_revised():
    trip = session([draft()])
    trip.start()
    assert "came back unchanged" in trip.decide(change()).notice


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (draft(stays=[{"hotel_id": "H1", "nights": 9}]), "need 2 nights"),
        (UsageLimitError("AI usage limit"), "AI usage limit"),
    ],
)
def test_a_failed_change_keeps_the_earlier_plan(reply, reason):
    trip = session([draft(), reply])
    before = trip.start()
    after = trip.decide(change())
    assert after.plan == before.plan
    assert after.status is PlanStatus.PLANNED
    assert reason in after.notice
    assert trip.decide(APPROVE).approval is Approval.APPROVED


def test_change_requests_are_limited():
    trip = session([draft()])
    trip.start()
    for bad in ("  ", "x" * 501):
        with pytest.raises(DecisionError):
            trip.decide(change(bad))
    for _ in range(MAX_REVISIONS):
        result = trip.decide(change())
    assert result.revisions_left == 0
    with pytest.raises(DecisionError, match="3 times"):
        trip.decide(change())
    assert trip.decide(APPROVE).approval is Approval.APPROVED


# The command line


def answer(monkeypatch, *answers):
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))


def test_unclear_answers_never_approve(monkeypatch):
    result = session([draft()]).start()
    answer(monkeypatch, "", "ok", "approve it but cheaper", "cancel")
    assert cli._ask_decision(result).action == "cancel"


def test_concerns_need_a_typed_yes(monkeypatch):
    result = session([draft()], request(dietary_needs=["nut allergy"])).start()
    answer(monkeypatch, "approve", "", "approve", "yes")
    decision = cli._ask_decision(result)
    assert decision.action == "approve" and decision.accept_concerns


def test_change_can_be_typed_on_one_line(monkeypatch):
    result = session([draft()]).start()
    answer(monkeypatch, "change a nicer hotel")
    assert cli._ask_decision(result).feedback == "a nicer hotel"
