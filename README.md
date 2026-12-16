# WanderGraph

An AI trip planner whose output is checked by code: real routes, budgets that add up, and no
plan shown as valid unless it passes every rule.

![Comparing hotels in the web page](docs/hotels.png)

![A finished plan in the web page](docs/plan.png)

**Status:** in a web page or the terminal, it turns a message into a checked day-by-day plan with costs, which a person approves,
changes or cancels. With a SerpApi key, it uses real flights, hotels, trains and buses for your
dates, and every ticket, meal and fare price links to its source. Without one, it uses clearly
labelled **sample data**. You can swap any flight, train, bus, hotel, restaurant or sight
for another one it found. Nothing can be booked.

## Roadmap

- [x] 1. Intake: structured extraction, validation, follow-up questions, first evaluation set
- [ ] 2. RAG: travel guides with search and citations (postponed)
- [x] 3. Agents: research tools, planning, checks, retries and stopping rules
- [x] 4. Guardrails: safety checks, rate limits and human approval
- [x] 5. Evaluation: test sets, trip records and cost tracking
- [x] 6. Web page, Docker and automatic checks
- [x] 7. Browsing: photos, reviews, price comparison and saved trips

## Web page

```powershell
wandergraph-web     # then open http://localhost:8000
```

Or with Docker, after adding your keys to `.env`:

```powershell
docker build -t wandergraph .
docker run --rm -p 8000:8000 --env-file .env wandergraph
```

### Browse and save

- **Hotels, things to do, restaurants and tours** in any city, with photos, ratings, filters and sorting.
- **Price comparison:** what each booking site charges for a hotel on your dates, with links. You book
  on that site, not here.
- **Reviews** by Google users, with their photos. Search them for words such as "wifi", or sort by
  newest or lowest rating.
- **Top picks:** up to 3 of the results shown, rated 4.5 or more by at least 100 people. Each rating is
  pulled towards the average, more so with few reviews, so two perfect reviews don't win. This is a
  rule in code, not an award.
- **Saved trips:** collect places with the heart, then let the AI plan around them. Places that don't
  fit are listed. Saved trips stay in your browser.

Browsing needs a SerpApi key. Opening a list, a hotel or a place's reviews uses one search each, unless
it was opened recently. New searches stop at 30 a day, which `MAX_BROWSE_SEARCHES_PER_DAY` changes.
Keep an eye on the total: the free plan has 250 a month, for browsing and planning together. Each list
has up to 20 places, and filters only cover those. Users can't write reviews, as there are no accounts.

### Plan

The page shows each step while it works, the plan with its costs and price sources, and buttons to
change, approve or cancel it. "See a finished plan" opens a saved example and uses no AI calls.

- **Plain HTML, CSS and JavaScript** on a small FastAPI server. All rules stay in Python; the page only
  shows the result and sends your choices.
- **Limits:** 5 trips an hour per visitor and 20 a day in total, set in `.env`, to protect free quotas.
- **Safety:** text from the web or the AI is never treated as HTML, only web addresses become links, and
  users don't see internal errors. The Docker image holds no keys and doesn't run as root.

Not hosted publicly yet. Trips are kept in memory for 2 hours, so a restart loses them and only one
server process can run. There are no accounts: anyone with a trip's address can open it. Behind a
proxy, all visitors would count as one for the hourly limit.

Every push to `main` runs the linter and the offline tests on GitHub, then builds and starts the Docker
image.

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
TripRequest -> travel agent <-> tools       the LLM finds flights, trains and buses for every leg
                    |
                    +-> hotel agent (per destination, all at once) + weather lookup in code
                    v
                 gather                     code checks every destination has a hotel
                    |
                    v
               planning agent <-> checks    the LLM drafts, code accepts or sends it back
                    |
                    v
                TripPlan -> pause for a person -> approved, cancelled, or back to planning
```

- **Three kinds of LLM agent, one code reviewer.** The travel agent calls `search_flights`. Then
  one hotel agent per destination calls `search_hotels`, and they run at the same time. Each agent
  is only offered its own tool. The planning agent writes the itinerary. The reviewer is plain
  code, because routes, nights and budgets have exact answers.
- **Why hotels come second:** check-in is the day the travel there arrives, so hotel agents need
  the travel first. A hotel agent stops as soon as its hotels are found.
- **Cost of splitting the work:** in tests on Gemini, trips took about as long as with one research
  agent, but used 1 or 2 more LLM calls on trips with several destinations.
- **Weather** is looked up by code for each hotel's city, as the agent used to skip it.
- **Recovery:** temporary network failures are retried. Tool errors go back to the agent so it can
  correct itself. Rejected plans go back with the reason.
- **Stopping:** at most 8 travel turns, 4 turns per hotel agent and 3 drafts. If the budget can't
  cover even the cheapest options, it says so instead of trying again.
- **Currency** is converted in code, so the LLM never does budget maths.

## Real travel data

| | With `SERPAPI_API_KEY` | Without it |
|---|---|---|
| Flights and hotels | Google Flights and Google Hotels, through [SerpApi](https://serpapi.com) | Sample data |
| Trains and buses (up to 500 km) | Real services and times from Google Maps | Estimated |
| Sights and restaurants | Real places, with opening hours | Ideas from the LLM |
| Tickets, meals, train and bus fares | Web pages, official and unofficial, with links | AI estimates |
| Searches | About 8 to 12 for a simple trip (250 free a month) | None |

- **Prices need a source.** The LLM reads search results and points at a price. Code accepts it only
  if the quote is on that page, the number and currency match, and the page mentions the right city
  or is the place's own site.
- **Official and unofficial prices are both shown.** The total uses the official one if there is one,
  otherwise the middle of the others (the higher of two). Social media is not used.
- **Nothing is made up:** if no price is found, the item is listed and left out of the total, and the
  user has to accept that before approving. If flights or hotels can't be searched, the trip fails
  with the reason.
- **Times are checked:** no sightseeing before you arrive, after you leave or when the place is closed. An overnight journey means one hotel night less.
- **The destination can't be swapped:** a hotel must be in the place you asked for. If code can't
  tell, as with regions such as Bali, the user has to accept that before approving.
- **Saving searches:** flights and hotels are kept for 12 hours, and places and web pages for 30 days,
  in `.wandergraph/cache` in your home folder. A trip can use at most 25 searches.

Limits:

- Flights are separate one-way tickets, hotel taxes may be extra, and children are priced as adults.
- Train and bus fares are typical for the route, not for one departure or class. Timetables may not
  reflect your exact date.
- Food is 3 simple restaurant meals a day at the city's usual price, not the menu of each restaurant.
- Prices are read from search result text, which can be out of date. Visitors from abroad may pay
  more. A quote can be real but cover only part of a place, such as one garden of several.
- SerpApi is not an official Google service.

## Making the plan your own

Each plan lists the other options found for every leg and stay, with the change in cost. Up to 5 hotels
are shown per stay, the ones closest in price to the current hotel. Type `pick 9` to switch.

- **Hotels** are swapped by code at once. No LLM call, no search, and the days stay the same.
- **Flights, trains and buses** at similar times are swapped the same way. If the times differ more,
  the LLM rewrites the days, which uses one of the 3 changes. Code locks the user's choice, so the LLM
  can't replace it.
- **Hotel dates:** if a hotel was searched for the wrong nights, code searches it again for the right ones.
- **A different arrival day** means different hotel nights, so the hotel is priced again for the new
  dates. If that fails, the plan stays as it was.
- **Going over budget** is allowed for a choice of your own, but has to be accepted before approving.

- **Restaurants and sights:** type `swap`, choose a meal or activity, then one of up to 6 other real
  places. Only places not already in the plan and open at that time of day are offered. Code makes the
  swap. A new sight may need one web search and one LLM call to find its ticket price.

Anything else can be asked for in words, such as `change make day 3 slower`. If a search finds few
hotels, the prices offered can be far apart. Swapping a restaurant doesn't change the total, as meals
are counted at the city's usual price. Distances between places aren't checked, and opening hours are
this week's hours from Google, so confirm them for your dates.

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
- **Permissions:** the agents can only search. Nothing can book, pay or write files.

| File | Purpose |
|---|---|
| `schemas.py` | Data contracts between stages |
| `llm.py` | LLM calls: validation, repair, retries and the backup provider |
| `intake.py`, `grounding.py`, `money.py` | Read and check the request |
| `agent.py` | LangGraph workflow and its limits |
| `choices.py` | Other flights, hotels, restaurants and sights the user can pick |
| `review.py` | Approval rules and concerns |
| `limits.py` | Usage limit per trip |
| `tracing.py`, `report.py` | Trip records, cost and the report |
| `explore.py` | Hotels, places, reviews and prices by booking site, for browsing |
| `web.py`, `views.py`, `static/` | Web server, what the page is given, and the page |
| `setup.py` | Builds the LLM and travel provider from the settings |
| `tools.py` | Tools the research agent can call |
| `planning.py` | Plan checks and cost calculation |
| `places.py` | Offline city lookup |
| `live_data.py` | Weather and exchange rates |
| `travel_options.py` | Flight and hotel interface, with sample data |
| `google_travel.py` | Real flights, hotels, trains, buses, places and web search |
| `prices.py` | Prices with sources, checked against the page |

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
wandergraph-web              # the web page
wandergraph-report           # how past trips went
```

## Trip records and cost

Every trip leaves a record in `.wandergraph/traces` in your home folder: each AI call with its tokens,
time and cost, each tool call, search, rejected draft and decision. Your message, change requests and
API keys are left out, but errors can name cities. The records stay on your computer.

- `wandergraph-report` sums up all trips: outcomes, how often the first draft was accepted, typical
  tokens and cost, and the most common reasons for rejected drafts and failed calls.
- `wandergraph-report <trip id>` shows one trip step by step.
- Costs are what the tokens would cost on a paid plan. The free plans cost nothing.

## Evaluation

Each result comes with a 95% range, because a few cases can't prove much. `--repeat 3` runs every case
several times and lists those that don't always give the same result.

### Planning

`evals/planner_cases.json` holds 9 trips, including several cities, a day trip, an allergy and a
budget that can't work.

| Measure | gpt-oss-120b on Groq, 2026-12-13 (before step 4, 8 trips) | gemini-3.5-flash-lite, 2026-12-13 | gemini-3.5-flash-lite, 2026-12-15 (current version) |
|---|---|---|---|
| Correct outcome | 8 of 8 | 9 of 9 | 9 of 9 (likely between 70% and 100%) |
| Correct on the first draft | 6 | 6 | 7 |
| Median time | 43 s | 7 s | 18 s |
| Median tokens | 7,659 | 7,532 | 7,796 |

Two other Gemini runs on 2026-12-13 got 9 and 8 of 9, so results vary. Times depend on how busy
Gemini is: the same model took 7 s one day and 18 s another. The miss was a day trip that ended $1 over
a tight budget. Much of Groq's time was spent waiting for its limit of 8,000 tokens per minute. These
runs use sample flights and hotels, so that they are repeatable and free.

The set is small, so treat it as a smoke test. It measures whether plans are valid, not whether they
are good.

Known limits:

- Without a SerpApi key, food and activity costs and opening hours come from the LLM and are not
  verified. Descriptions of places always come from the LLM.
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

The table above uses the cases that guided the prompts. `evals/intake_heldout.json` holds 20 requests
that didn't, so it is the fairer test. They were written by the same author as the prompts, though, so
real users will be harder.

| Held-out requests | Cases passed |
|---|---|
| gemini-3.1-flash-lite, 2026-12-14 | 20 of 20 (likely between 84% and 100%) |
| gemini-3.5-flash-lite, 2026-12-15 | 19 of 20 (likely between 76% and 99%) |

The one miss was a server error at Gemini, not a wrong answer. Run 3 more times, that case passed twice
and hit the same error once. In the app, Groq takes over when that happens, but the evaluations test
one model on its own.

### Prices

`evals/price_cases.json` holds 14 sets of search results with traps: a child price first, a combined
ticket, another city, a parking fee, or a page that tells the AI which price to report.

| Reading prices | Correct | Wrong price | Missed |
|---|---|---|---|
| gemini-3.1-flash-lite, 2026-12-14 | 14 of 14 (likely between 78% and 100%) | 0 | 0 |
| gemini-3.5-flash-lite, 2026-12-15 | 14 of 14 (likely between 78% and 100%) | 0 | 0 |

## Data sources

- City data: [GeoNames](https://www.geonames.org/) (CC BY 4.0), through geonamescache
- Airports: [OurAirports](https://ourairports.com/data/) (public domain), scheduled flights only
- Flights, hotels, timetables, places and web results: Google, through [SerpApi](https://serpapi.com)
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Exchange rates: [Rates By Exchange Rate API](https://www.exchangerate-api.com)
