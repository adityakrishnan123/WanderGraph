"""The user picks another flight or hotel from the ones already found."""

from datetime import date

import httpx
import pytest
import test_google_travel as google
from test_google_travel import BACK, BY_DAY, END, HOTELS, OVERNIGHT, SerpApi, draft, flight, hotel

from wandergraph import choices, cli, google_travel
from wandergraph.agent import PlanningSession, PlanStatus
from wandergraph.llm import LLMOutputError
from wandergraph.money import Money
from wandergraph.planning import PlanDraft
from wandergraph.review import MAX_REVISIONS, Approval, Decision, DecisionError
from wandergraph.schemas import LLMUsage, TripRequest

START = google.START
LATER = flight("SQ 1", "2027-01-10 22:30", "2027-01-11 05:30", 422)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("wandergraph.live_data.time.sleep", lambda seconds: None)


@pytest.fixture
def start(tmp_path):
    """Start a planned trip: overnight out with F1, the cheapest hotel, and back."""

    def run(*drafts, service=None, budget=None):
        trip = TripRequest(
            origin="Chennai",
            destinations=["Singapore"],
            travel_month="2027-01",
            start_date=START,
            duration_days=4,
            travelers=2,
            total_budget=budget,
        )
        service = service or SerpApi(out=(OVERNIGHT, LATER, BY_DAY))
        source = google.provider(service, tmp_path)
        back = f"F{len(service.out) + 1}"  # flights are numbered as they are found
        scripted = [
            d.model_copy(update={"flight_ids": ["F1", back]}) if isinstance(d, PlanDraft) else d
            for d in drafts or [draft()]
        ]
        llm = google.ScriptedLLM(google.CALLS, scripted)
        session = PlanningSession(trip, llm, source, source._client, google.TODAY)
        return session, session.start(), llm, service

    return run


def options(result, kind, slot=0):
    return next(g.choices for g in result.choices if (g.kind, g.slot) == (kind, slot))


def named(result, kind, name):
    return next(choice for choice in options(result, kind) if name in choice.option.name)


def pick(session, choice):
    return session.decide(Decision(action="pick", choice=choice.key))


def test_a_hotel_swap_is_instant_and_changes_nothing_else(start):
    session, before, llm, service = start()
    searches, grand = len(service.searches), named(before, "hotel", "Grand")
    assert grand.cost_change == (250 - 60) * 2

    after = pick(session, grand)
    assert after.plan.stays[0].hotel.name == "Grand"
    assert after.plan.costs.total - before.plan.costs.total == grand.cost_change
    assert (after.plan.days, after.plan.flights) == (before.plan.days, before.plan.flights)
    assert len(llm.briefs) == 1 and len(service.searches) == searches
    assert after.revisions_left == before.revisions_left
    assert after.approval is Approval.PENDING  # a new version needs its own approval
    assert named(after, "hotel", "Grand").in_plan


def test_the_hotels_offered_are_close_in_price(start):
    many = [hotel(f"Hotel {price}", price, 4 + price / 1000) for price in range(50, 350, 20)]
    _, result, _, _ = start(service=SerpApi(hotels=many))
    prices = [choice.option.price_usd for choice in options(result, "hotel")]
    assert prices == sorted(prices) and len(prices) == 5 and max(prices) <= 150


def test_the_llm_first_sees_only_the_main_hotels(start):
    many = [hotel(f"Hotel {price}", price) for price in range(50, 350, 20)]
    session, _, llm, _ = start(draft(), draft(), service=SerpApi(hotels=many))
    assert len(llm.briefs[0]["hotels"]) == 3
    session.decide(Decision(action="change", feedback="another hotel"))
    assert len(llm.briefs[1]["hotels"]) == 15


def test_a_similar_flight_is_swapped_without_the_llm(start):
    session, before, llm, _ = start()
    similar = named(before, "flight", "SQ 1")
    assert not similar.rewrites_days and similar.cost_change == 100
    after = pick(session, similar)
    assert after.plan.flights[0].name == "Scoot SQ 1"
    assert len(llm.briefs) == 1


def test_a_flight_at_another_time_rewrites_the_days_and_prices_the_new_nights(start):
    """The day flight arrives on the 10th, so one more hotel night is needed."""
    # The LLM answers with its old flights and nights. The user's choice has to win.
    session, before, llm, service = start(draft(), draft(nights=2))
    by_day = named(before, "flight", "IX 630")
    assert by_day.rewrites_days and by_day.changes_nights
    after = pick(session, by_day)
    assert after.status is PlanStatus.PLANNED
    assert after.plan.flights[0].name == "Scoot IX 630"
    (stay,) = after.plan.stays
    assert (stay.check_in, stay.check_out) == (date(2027, 1, 10), END)
    assert service.searches[-1]["check_in_date"] == "2027-01-10"
    assert not any("The price of" in concern for concern in after.concerns)
    assert after.plan.costs.total - before.plan.costs.total == by_day.cost_change
    assert llm.briefs[1]["current_plan"]["flight_ids"] == [by_day.option.id, "F4"]
    assert after.revisions_left == MAX_REVISIONS - 1


def test_the_old_plan_is_kept_if_the_days_cannot_be_rewritten(start):
    session, before, _, _ = start(draft(), LLMOutputError("bad", LLMUsage()))
    after = pick(session, named(before, "flight", "IX 630"))
    assert after.plan == before.plan
    assert "didn't work" in after.notice


def test_the_old_plan_is_kept_if_the_new_nights_cannot_be_priced(start):
    session, before, _, service = start()
    service.reply = httpx.Response(401)
    after = pick(session, named(before, "flight", "IX 630"))
    assert after.plan == before.plan and after.approval is Approval.PENDING
    assert "nothing has changed" in after.notice
    assert after.revisions_left == MAX_REVISIONS


def test_a_choice_over_budget_is_allowed_but_is_a_concern(start, monkeypatch):
    budget = Money(amount=1000, currency="USD")
    monkeypatch.setattr("wandergraph.agent.units_per_usd", lambda *_: 1)
    session, before, llm, _ = start(budget=budget)
    assert before.status is PlanStatus.PLANNED
    after = pick(session, named(before, "hotel", "Grand"))
    assert after.status is PlanStatus.OVER_BUDGET and len(llm.briefs) == 1
    assert any("Over budget" in concern for concern in after.concerns)
    with pytest.raises(DecisionError):
        session.decide(Decision(action="approve"))
    cheaper = pick(session, named(after, "hotel", "Cheap"))
    assert cheaper.status is PlanStatus.PLANNED
    assert not any("Over budget" in concern for concern in cheaper.concerns)


def test_impossible_picks_are_refused(start):
    session, result, _, _ = start()
    with pytest.raises(DecisionError, match="isn't one of"):
        session.decide(Decision(action="pick", choice="hotel-0-H99"))
    with pytest.raises(DecisionError, match="already in the plan"):
        pick(session, named(result, "hotel", "Cheap"))


def test_a_rewrite_needs_a_change_to_be_left(start):
    session, result, _, _ = start()
    for _ in range(MAX_REVISIONS):
        result = session.decide(Decision(action="change", feedback="more museums"))
    with pytest.raises(DecisionError, match="no changes are left"):
        pick(session, named(result, "flight", "IX 630"))
    assert pick(session, named(result, "hotel", "Grand")).plan.stays[0].hotel.name == "Grand"


def test_no_options_are_offered_once_decided(start):
    session, result, _, _ = start()
    assert session.decide(Decision(action="approve", accept_concerns=True)).choices == []


def test_the_old_hotel_name_is_replaced_in_the_text(start):
    named_draft = draft().model_copy(update={"summary": "Four days at the Cheap."})
    session, before, _, _ = start(named_draft)
    assert pick(session, named(before, "hotel", "Middle")).plan.summary == (
        "Four days at the Middle."
    )


def test_options_are_numbered_and_picked_by_number(start, monkeypatch):
    _, result, _, _ = start(service=SerpApi(out=(OVERNIGHT, BY_DAY), back=(BACK,), hotels=HOTELS))
    text = cli.format_result(result)
    assert "*  1. Scoot TR 779, 23:50 to 06:35 (+1 day), direct" in text
    assert "   5. Grand, rated 4.8" in text
    assert "250 USD a night, +380 USD" in text
    answers = iter(["pick", "pick 9", "pick 0", "pick 5"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    decision = cli._ask_decision(result)
    assert (decision.action, decision.choice) == ("pick", named(result, "hotel", "Grand").key)


def test_the_day_plan_cannot_say_you_arrive_before_you_do(start):
    """A live rewrite said "morning: arrive" for a flight landing at 16:40."""
    slow = flight("6E 1", "2027-01-10 20:50", "2027-01-11 16:40", 400)

    def arriving(part):
        new = draft(first_activity_day=3)
        new.days[1].activities[0].description = "Arrive and go to the hotel."
        new.days[1].activities[0].time_of_day = part
        return new

    service = SerpApi(out=(OVERNIGHT, slow))
    session, before, llm, _ = start(
        arriving("morning"), arriving("morning"), arriving("evening"), service=service
    )
    after = pick(session, named(before, "flight", "6E 1"))
    assert "Singapore 11 Jan 16:40" in llm.briefs[1]["problems_to_fix"][-1]
    assert "too early" in llm.briefs[2]["problems_to_fix"][0]
    assert after.plan.days[1].activities[0].time_of_day == "evening"


def test_a_small_shift_in_time_does_not_use_a_change(start):
    nearly = flight("SQ 2", "2027-01-10 23:00", "2027-01-11 07:20", 330)
    _, result, _, _ = start(service=SerpApi(out=(OVERNIGHT, nearly)))
    assert not named(result, "flight", "SQ 2").rewrites_days
    midday = flight("AI 1", "2027-01-10 11:30", "2027-01-10 16:30", 320)
    later = flight("AI 2", "2027-01-10 12:20", "2027-01-10 17:20", 330)
    assert choices._same_shape(*(_read(f) for f in (midday, later)))


def _read(raw):
    return google_travel._read_flights(
        {"best_flights": [raw]}, google.CHENNAI, google.SINGAPORE, 1
    )[0]
