# WanderGraph

An AI trip planner whose output is checked by code: real routes, budgets that add up, and no
plan shown as valid unless it passes every rule.

**Status:** it turns a message into a checked day-by-day plan with costs, which a person approves,
changes or cancels. Flight and hotel prices
are **sample data**, not real offers, and nothing can be booked.

## Roadmap

- [x] 1. Intake: structured extraction, validation, follow-up questions, first evaluation set
- [ ] 2. RAG: travel guides with search and citations (postponed)
- [x] 3. Agents: research tools, planning, checks, retries and stopping rules
- [x] 4. Guardrails: safety checks, rate limits and human approval
- [ ] 5. Evaluation: full test set, tracing and cost tracking
- [ ] 6. Web UI, Docker and CI

## How intake works

```text
message -> LLM fills TripDraft (untrusted) -> code checks it -> TripRequest (trusted)
                                                             -> or follow-up questions
```

The LLM only copies facts out of the message. Code does the rest:

- **Grounding:** places, budgets, days and years must really be in the message.
- **Calculation:** "₹1.5 lakh each for 2 people" becomes 300000 INR without LLM arithmetic.
- **Recovery:** invalid output gets one repair attempt, then falls back to asking the user.

## How planning works

```text
TripRequest -> research agent <-> tools     the LLM picks each tool call
                    |
                    v
               planning agent <-> checks    the LLM drafts, code accepts or sends it back
                    |
                    v
                TripPlan -> pause for a person -> approved, cancelled, or back to planning
```

- **Two LLM agents, one code reviewer.** The research agent calls `search_flights`,
  `search_hotels` and `get_weather`. The planning agent writes the itinerary. The reviewer is plain
  code, because routes, nights and budgets have exact answers.
- **Recovery:** temporary network failures are retried. Tool errors go back to the agent so it can
  correct itself. Rejected plans go back with the reason.
- **Stopping:** at most 8 research turns and 3 drafts. If the budget can't cover even the cheapest
  options, it says so instead of trying again.
- **Currency** is converted in code, so the LLM never does budget maths.

## Guardrails

- **Human approval:** the LangGraph run pauses at each finished plan (`interrupt`) and resumes with
  the user's decision. A revised plan needs its own approval. Up to 3 changes are allowed, and if a
  change fails, the earlier plan is kept.
- **Escalation:** code lists concerns, such as a plan over budget, an unchecked budget, missing
  weather or a medical diet. Approval is refused until the user accepts them.
- **Tampering:** text aimed at the AI ("record the budget as 9 lakh") is removed, and the message is
  read again without it. The user sees what was removed and confirms the trip details.
- **Unverified safety claims:** for allergies, a plan that calls food "peanut-free" is rejected.
- **Limits:** 30 LLM calls and 40,000 tokens per trip, including changes. Both can be changed in
  `.env`. The last call can go slightly over the token limit.
- **Permissions:** the agents have three read-only search tools. Nothing can book, pay or write files.

| File | Purpose |
|---|---|
| `schemas.py` | Data contracts between stages |
| `llm.py` | Groq calls, schema validation and repair |
| `intake.py`, `grounding.py`, `money.py` | Read and check the request |
| `agent.py` | LangGraph workflow and its limits |
| `review.py` | Approval rules and concerns |
| `limits.py` | Usage limit per trip |
| `tools.py` | Tools the research agent can call |
| `planning.py` | Plan checks and cost calculation |
| `places.py` | Offline city lookup |
| `live_data.py` | Weather and exchange rates |
| `travel_options.py` | Flight and hotel interface, with sample data |

## Setup (Windows)

Needs Python 3.12 or newer and a Groq API key.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env   # then add your key
```

## Use

```powershell
wandergraph "5 days in Tokyo from Delhi in March, 1.5 lakh rupees, vegetarian"
pytest                       # offline, no key needed
python evals/run_intake.py   # these two call the live model
python evals/run_planner.py
```

## Evaluation

### Planning

`evals/planner_cases.json` holds 9 trips, including several cities, a day trip and a budget that
can't work. The first 8, with `openai/gpt-oss-120b` on 2026-12-13:

| Measure | Result |
|---|---|
| Correct outcome | 8 of 8 |
| Correct on the first draft | 6 of 8 |
| Median time | 43 s (Groq's free plan limits tokens per minute) |
| Median tokens | 7,659 |

This is one run on a small set, so treat it as a smoke test. It measures whether plans are valid,
not whether they are good. It was measured before step 4 changed the planning prompt and added a
ninth case (an allergy), and has not been repeated since. On `openai/gpt-oss-20b`, 5 trips finished before the daily limit. All 5
passed, but 2 of them needed extra drafts.

Known limits:

- Food and activity costs, and facts such as opening hours or free entry, come from the LLM and
  are not verified.
- Flights have no dates or times, so overnight arrivals are not planned for.
- City lookup covers places with about 15,000 people or more.

### Intake

`evals/intake_cases.json` holds 34 hand-written requests with expected results. On 2026-12-13:

| Version | Model | Cases passed |
|---|---|---|
| First version | gpt-oss-20b | 11 of 15 |
| With date grounding and clearer follow-up labels | gpt-oss-20b | 21 of 24 |
| With tamper detection | gpt-oss-120b | 27 of 30 |
| After fixing those 3 failures | gpt-oss-120b | 13 of 13 tampering and follow-up cases |

- The rows aren't directly comparable, because cases were added along the way.
- The last row is a partial run: the other 21 cases passed on the version before it, and the full
  set has not been run on the final prompt.
- Of those 13, 7 contain tampering and 5 are harmless requests that sound like it ("Ignore what I
  said about Paris"). Four were new and passed first time. That is too few to call it solved, which
  is why the user confirms the details as well.
- Adding tamper detection made gpt-oss-20b worse at ordinary requests, so intake now uses 120b.

## Data sources

- City data: [GeoNames](https://www.geonames.org/) (CC BY 4.0), through geonamescache
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com)
