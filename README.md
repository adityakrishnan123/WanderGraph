# WanderGraph

An AI trip planner whose output is checked by code: real routes, budgets that add up, and no
plan shown as valid unless it passes every rule.

**Status:** it turns a message into a checked day-by-day plan with costs, which a person approves,
changes or cancels. With a SerpApi key, flights and hotels are real results from Google for your
dates. Without one, they are clearly labelled **sample data**. Nothing can be booked.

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

## Flights and hotels

| | With `SERPAPI_API_KEY` | Without it |
|---|---|---|
| Source | Google Flights and Google Hotels, through [SerpApi](https://serpapi.com) | Sample data |
| Dates | Asks for the exact day you leave | A month is enough |
| Cost | About 3 searches for a simple trip (250 free a month) | Free |

- **Nothing is made up:** if a search fails, the trip fails with the reason. It never falls back to
  sample data.
- **Times are checked:** no sightseeing before you land or after you leave, and an overnight flight
  means one hotel night less.
- **The destination can't be swapped:** a hotel must be in the place you asked for. If code can't
  tell, as with regions such as Bali, the user has to accept that before approving.
- **Saving searches:** results are kept for 12 hours in `.wandergraph/cache` in your home folder, and
  a trip can use at most 12 searches.

Limits: fares are separate one-way tickets, hotel taxes may be extra, children are priced as adults,
and SerpApi is not an official Google service. Trains and buses are only estimated, and only for
places within 150 km or without flights.

## LLM providers

Gemini (`gemini-3.5-flash-lite`) is the default. If a Groq key is also set, Groq takes over for the
rest of a trip when Gemini is overloaded or its limit is reached. Set `LLM_PROVIDER=groq` to use
only Groq. Both are called through the same OpenAI-compatible client.

Calls are paced to the provider's limit per minute, and temporary failures are retried after the
wait the provider asks for. On free plans, Google may use what you send to improve its products, so
don't enter personal details.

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
| `llm.py` | LLM calls: validation, repair, retries and the backup provider |
| `intake.py`, `grounding.py`, `money.py` | Read and check the request |
| `agent.py` | LangGraph workflow and its limits |
| `review.py` | Approval rules and concerns |
| `limits.py` | Usage limit per trip |
| `tools.py` | Tools the research agent can call |
| `planning.py` | Plan checks and cost calculation |
| `places.py` | Offline city lookup |
| `live_data.py` | Weather and exchange rates |
| `travel_options.py` | Flight and hotel interface, with sample data |
| `google_travel.py` | Real flights and hotels |

## Setup (Windows)

Needs Python 3.12 or newer and a free [Gemini API key](https://aistudio.google.com/apikey).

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

`evals/planner_cases.json` holds 9 trips, including several cities, a day trip, an allergy and a
budget that can't work. On 2026-12-13:

| Measure | gpt-oss-120b on Groq (before step 4, 8 trips) | gemini-3.5-flash-lite (9 trips) |
|---|---|---|
| Correct outcome | 8 of 8 | 9 of 9 |
| Correct on the first draft | 6 | 6 |
| Median time | 43 s | 7 s |
| Median tokens | 7,659 | 7,532 |

Two earlier Gemini runs got 9 and 8 of 9, so results vary. The miss was a day trip that ended $1 over
a tight budget. Much of Groq's time was spent waiting for its limit of 8,000 tokens per minute. These
runs use sample flights and hotels, so that they are repeatable and free.

The set is small, so treat it as a smoke test. It measures whether plans are valid, not whether they
are good.

Known limits:

- Food and activity costs, and facts such as opening hours or free entry, come from the LLM and
  are not verified.
- City lookup covers places with about 15,000 people or more, so small towns such as Zermatt are
  planned from a nearby city, with a warning. Two places with one name resolve to the larger.

### Intake

`evals/intake_cases.json` holds 34 hand-written requests with expected results. On 2026-12-13:

| Version | Model | Cases passed |
|---|---|---|
| First version | gpt-oss-20b | 11 of 15 |
| With date grounding and clearer follow-up labels | gpt-oss-20b | 21 of 24 |
| With tamper detection | gpt-oss-120b | 27 of 30 |
| Current version | gemini-3.5-flash-lite | 34 of 34 |

- The rows aren't directly comparable, because cases were added along the way.
- The current version was run in full once. The cases also guided the fixes, so expect a lower score
  on new requests.
- 7 cases contain tampering and 5 are harmless requests that sound like it ("Ignore what I said
  about Paris"). That is too few to call it solved, so the user also confirms the details.

## Data sources

- City data: [GeoNames](https://www.geonames.org/) (CC BY 4.0), through geonamescache
- Airports: [OurAirports](https://ourairports.com/data/) (public domain), scheduled flights only
- Flights and hotels: Google, through [SerpApi](https://serpapi.com)
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com)
