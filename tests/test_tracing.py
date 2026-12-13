"""Trip records, cost tracking and the report."""

import json
from datetime import date

import pytest
from test_google_travel import BACK, OVERNIGHT, SerpApi, draft, provider

from wandergraph import report
from wandergraph.agent import PlanningSession
from wandergraph.review import Decision
from wandergraph.schemas import TripRequest
from wandergraph.tracing import Trace, cost_usd


def call(**changes) -> dict:
    usual = {
        "provider": "Gemini",
        "model": "m",
        "purpose": "PlanDraft",
        "input_tokens": 1000,
        "output_tokens": 200,
        "usd": 0.001,
        "seconds": 2.0,
        "error": "",
    }
    return usual | changes


def test_events_are_saved_as_they_happen(tmp_path):
    trace = Trace(tmp_path)
    trace.add("llm", **call())
    trace.add("search", engine="google", saved=False, error="")
    trace.add("search", engine="google", saved=True, error="")
    (name,) = report.read_traces(tmp_path)
    assert name == trace.id
    assert report.read_traces(tmp_path)[name] == trace.events
    total = trace.summary()
    assert (total.llm_calls, total.tokens, total.usd) == (1, 1200, 0.001)
    assert (total.searches, total.saved_searches) == (1, 1)


def test_a_trip_goes_on_if_its_record_cannot_be_saved(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    trace = Trace(blocked)
    trace.add("plan", status="planned", problems=[])
    assert len(trace.events) == 1


def test_cost_of_a_call():
    assert cost_usd("gemini-3.5-flash-lite", 1_000_000, 100_000) == pytest.approx(0.55)
    assert cost_usd("another-model", 1000, 1000) is None


def test_a_cut_off_line_is_skipped(tmp_path):
    (tmp_path / "x.jsonl").write_text('{"at": 1, "kind": "plan"}\n{"at": 2, "ki', "utf-8")
    assert len(report.read_traces(tmp_path)["x"]) == 1


def test_a_whole_trip_is_recorded_without_the_users_words(tmp_path, monkeypatch):
    from test_agent import ScriptedLLM
    from test_google_travel import CALLS, TODAY

    monkeypatch.setattr("wandergraph.live_data.time.sleep", lambda seconds: None)
    trip = TripRequest(
        origin="Chennai",
        destinations=["Singapore"],
        travel_month="2027-01",
        start_date=date(2027, 1, 10),
        duration_days=4,
        travelers=2,
    )
    source = provider(SerpApi(out=(OVERNIGHT,), back=(BACK,)), tmp_path / "cache")
    trace = source._trace = Trace(tmp_path / "traces")
    first, second = draft(nights=3), draft()
    for plan in (first, second):
        plan.flight_ids = ["F1", "F2"]
    llm = ScriptedLLM(CALLS, [first, second])
    session = PlanningSession(trip, llm, source, source._client, TODAY, trace=trace)
    session.start()
    session.decide(Decision(action="change", feedback="my secret surprise"))

    kinds = [event["kind"] for event in trace.events]
    assert kinds.count("tool") == 3 and kinds.count("draft") == 3
    total = trace.summary()
    assert (total.drafts, total.rejected_drafts) == (3, 1)
    assert "my secret surprise" not in json.dumps(trace.events)

    text = report.overview({"id": trace.events})
    assert "First result: planned 1" in text and "Last decision: change 1" in text
    assert "Accepted on the first draft: 0 of 1" in text
    assert "1  Wrong hotel nights" in text
    assert "6 new searches" in report.timeline(trace.events)


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("Over budget by 450 USD for the group (travel 822 USD).", "Over budget"),
        ("Remove the activity on day 1 morning, as F1 lands at ...", "Activity while travelling"),
        ("Zoo is not open on day 2 evening. Its hours ...", "Place closed at that time"),
        ("F3 leaves too soon after F1 arrives.", "Broken route"),
        ("These ids don't exist: H99.", "Unknown option id"),
        ("Something new", "Other"),
    ],
)
def test_rejections_are_grouped(problem, reason):
    assert report.reason_for(problem) == reason


def test_the_report_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "TRACE_FOLDER", tmp_path)
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **kw: None, raising=False)
    monkeypatch.setattr("sys.argv", ["wandergraph-report"])
    assert report.main() == 0
    assert "No trips recorded" in capsys.readouterr().out
    trace = Trace(tmp_path)
    trace.add("llm", **call(error="RateLimitError"))
    trace.add("plan", status="failed", problems=[])
    assert report.main() == 0
    assert "Gemini: RateLimitError" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["wandergraph-report", trace.id[:10]])
    assert report.main() == 0
    assert "1 AI calls, 1,200 tokens" in capsys.readouterr().out
