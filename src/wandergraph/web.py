"""The web page: wandergraph-web, then open http://127.0.0.1:8000

Planning takes up to a minute, so each trip works in the background and the page asks how it is
going. A trip stops and waits whenever the user has to answer, pick or approve something.

Trips are kept in memory only and are deleted after two hours.
"""

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib.resources import files
from secrets import token_urlsafe
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wandergraph.agent import PlanningSession, PlanResult, PlanStatus
from wandergraph.config import Settings, get_settings
from wandergraph.google_travel import start_date_problem
from wandergraph.intake import MAX_MESSAGE_CHARS, run_intake
from wandergraph.live_data import new_client
from wandergraph.llm import LLMUnavailableError
from wandergraph.review import Approval, Decision, DecisionError
from wandergraph.schemas import IntakeResult, IntakeStatus
from wandergraph.setup import new_llm, new_provider
from wandergraph.tracing import TRACE_FOLDER, Trace
from wandergraph.views import plan_view, step_view, trace_view

KEEP_SECONDS = 2 * 3600
MAX_OPEN_TRIPS = 50
MAX_ROUNDS = 5  # how often the request can be answered or corrected
STATIC = files("wandergraph") / "static"

log = logging.getLogger("wandergraph")


class NewTrip(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class Reply(BaseModel):
    """Answers to questions, or a confirmation with an optional correction and date."""

    answers: dict[str, str] = Field(default={}, max_length=10)
    correction: str = Field(default="", max_length=500)
    start_date: date | None = None


Stage = Literal["working", "questions", "confirm", "plan", "done", "failed"]


class Trip:
    """One visitor's trip. Only one thing happens at a time: working, or waiting for the user."""

    def __init__(self, message: str, settings: Settings, client: httpx.Client, workers):
        self.id = token_urlsafe(16)  # hard to guess, as it is all that protects a trip
        self.used = time.monotonic()
        self.stage: Stage = "working"
        self._message = message
        self._settings = settings
        self._client = client
        self._workers = workers
        self._trace = Trace(TRACE_FOLDER)
        self._llm = new_llm(settings, self._trace, self._step)
        self._steps: list[str] = []
        self._error = ""
        self._rounds = 0
        self._intake: IntakeResult | None = None
        self._session: PlanningSession | None = None
        self._result: PlanResult | None = None
        self._lock = threading.Lock()
        self._start(self._read)

    # What the user does

    def reply(self, reply: Reply) -> None:
        if self._claim("questions"):
            for item in self._intake.clarifications:
                if answer := reply.answers.get(item.field, "").strip()[:500]:
                    self._message += f"\n{item.field}: {answer}"
            self._start(self._read)
        elif self._claim("confirm"):
            if correction := reply.correction.strip():
                self._message += f"\ncorrection: {correction}"
                self._start(self._read)
                return
            trip = self._intake.request
            start = reply.start_date or trip.start_date
            if self._needs_date(start):
                self.stage, self._error = "confirm", self._date_problem(start)
                return
            if start:
                month = start.strftime("%Y-%m")
                trip = trip.model_copy(update={"start_date": start, "travel_month": month})
                self._intake.request = trip
            self._start(self._plan)
        else:
            raise DecisionError("Nothing is waiting for an answer.")

    def decide(self, decision: Decision) -> None:
        if not self._claim("plan"):
            raise DecisionError("There is no plan waiting for a decision.")
        self._start(lambda: self._show(self._session.decide(decision)))

    # Work in the background

    def _claim(self, stage: Stage) -> bool:
        """Move from a waiting stage to working. Only one of two quick clicks can succeed."""
        with self._lock:
            if self.stage != stage:
                return False
            self.stage, self._error = "working", ""
            return True

    def _start(self, work: Callable[[], None]) -> None:
        self._workers.submit(self._guard, work)

    def _guard(self, work: Callable[[], None]) -> None:
        """Nothing may be lost in a background thread: every problem ends up on the page."""
        back: Stage = "plan" if self._result and self._result.plan else "failed"
        try:
            work()
        except (DecisionError, LLMUnavailableError) as error:
            self._error, self.stage = str(error), back
        except Exception:
            log.exception("A trip failed")
            self._error, self.stage = "Something went wrong. Please start again.", "failed"

    def _read(self) -> None:
        self._rounds += 1
        self._step("Reading your request")
        result = self._intake = run_intake(self._message[:MAX_MESSAGE_CHARS], self._llm)
        self._trace.add("intake", status=result.status.value, removed=len(result.ignored_text))
        if result.status is IntakeStatus.OUT_OF_SCOPE:
            self._error, self.stage = "I can only help with planning trips.", "failed"
        elif result.status is IntakeStatus.READY:
            unsure = result.assumptions or result.ignored_text
            if unsure or self._needs_date(result.request.start_date):
                if result.request.start_date:
                    self._error = self._date_problem(result.request.start_date)
                self.stage = "confirm"
            else:
                self._plan()
        elif self._rounds >= MAX_ROUNDS:
            self._error = "I couldn't settle the details. Please start again."
            self.stage = "failed"
        else:
            self.stage = "questions"

    def _plan(self) -> None:
        self._session = PlanningSession(
            self._intake.request,
            self._llm,
            new_provider(self._settings, self._client, self._trace),
            self._client,
            on_step=self._step,
            trace=self._trace,
        )
        self._show(self._session.start())

    def _show(self, result: PlanResult) -> None:
        self._result = result
        if result.status is PlanStatus.FAILED:
            self._error, self.stage = " ".join(result.problems), "failed"
        else:
            self.stage = "plan" if result.approval is Approval.PENDING else "done"

    def _needs_date(self, start: date | None) -> bool:
        return bool(self._settings.serpapi_api_key) and bool(self._date_problem(start))

    def _date_problem(self, start: date | None) -> str:
        if not self._settings.serpapi_api_key:
            return ""
        if start is None:
            return "Choose the day you leave, as real prices need an exact date."
        return start_date_problem(start, self._intake.request.duration_days, date.today())

    def _step(self, text: str) -> None:
        self._steps.append(step_view(text))

    # What the page sees

    def view(self) -> dict:
        self.used = time.monotonic()
        stage = self.stage  # read first, as it is set last
        view = {"id": self.id, "stage": stage, "steps": self._steps[:], "error": self._error}
        if stage == "questions":
            view["questions"] = [item.model_dump() for item in self._intake.clarifications]
        if stage == "confirm":
            request = self._intake.request
            view["confirm"] = {
                "trip": request.model_dump(mode="json"),
                "assumptions": self._intake.assumptions,
                "ignored": self._intake.ignored_text,
                "needs_date": self._needs_date(request.start_date),
            }
        if self._result and self._result.plan and stage != "failed":
            view["plan"] = plan_view(self._result, self._session.rate, self._intake.request)
            view["work"] = trace_view(self._trace.summary())
        return view


class Trips:
    """All open trips, and the limits that keep visitors from using up the free API plans."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._trips: dict[str, Trip] = {}
        self._started: deque[tuple[float, str]] = deque()  # in the last 24 hours
        self._client = new_client()
        self._workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="trip")
        self._lock = threading.Lock()

    def start(self, message: str, visitor: str) -> Trip:
        with self._lock:
            now = time.monotonic()
            self._forget_old(now)
            in_last_hour = sum(who == visitor and now - at < 3600 for at, who in self._started)
            if in_last_hour >= self._settings.max_trips_per_visitor_per_hour:
                raise HTTPException(429, "You have planned a lot of trips. Try again in an hour.")
            if len(self._started) >= self._settings.max_trips_per_day:
                raise HTTPException(429, "Today's free trips are used up. Try again tomorrow.")
            if len(self._trips) >= MAX_OPEN_TRIPS:
                raise HTTPException(503, "Too many people are planning. Try again soon.")
            self._started.append((now, visitor))
            trip = Trip(message, self._settings, self._client, self._workers)
            self._trips[trip.id] = trip
            return trip

    def get(self, trip_id: str) -> Trip:
        trip = self._trips.get(trip_id)
        if trip is None:
            raise HTTPException(404, "This trip has expired. Please start again.")
        return trip

    def _forget_old(self, now: float) -> None:
        while self._started and now - self._started[0][0] > 24 * 3600:
            self._started.popleft()
        self._trips = {
            key: trip for key, trip in self._trips.items() if now - trip.used < KEEP_SECONDS
        }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    trips = Trips(settings)
    app = FastAPI(title="WanderGraph", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def add_safety_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(DecisionError)
    async def refuse(request: Request, error: DecisionError):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def page():
        return FileResponse(str(STATIC / "index.html"))

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/api/info")
    def info():
        example = (STATIC / "example.json").is_file()
        return {"live": bool(settings.serpapi_api_key), "example": example}

    @app.post("/api/trips", status_code=201)
    def new_trip(body: NewTrip, request: Request):
        visitor = request.client.host if request.client else "unknown"
        return trips.start(body.message, visitor).view()

    @app.get("/api/trips/{trip_id}")
    def get_trip(trip_id: str):
        return trips.get(trip_id).view()

    @app.post("/api/trips/{trip_id}/reply")
    def reply(trip_id: str, body: Reply):
        trip = trips.get(trip_id)
        trip.reply(body)
        return trip.view()

    @app.post("/api/trips/{trip_id}/decision")
    def decide(trip_id: str, body: Decision):
        trip = trips.get(trip_id)
        trip.decide(body)
        return trip.view()

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


def main() -> None:
    import uvicorn

    # Only this computer can reach it unless HOST is set, as the Docker image does.
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
