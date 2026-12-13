# WanderGraph

An AI trip planner that aims to be checkable: facts with sources, budgets calculated in code,
and human approval before anything is booked.

**Status: step 1 of 6.** Today it turns a free-text request into a checked, structured trip
request. It does not search for or plan trips yet.

## Roadmap

- [x] 1. Intake: structured extraction, validation, follow-up questions, first evaluation set
- [ ] 2. RAG: travel guides with search and citations
- [ ] 3. Agent: flight, hotel, weather and currency tools, with retries and stopping rules
- [ ] 4. Guardrails: safety checks, rate limits and human approval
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

| File | Purpose |
|---|---|
| `schemas.py` | Data contracts between stages |
| `llm.py` | Groq calls with schema validation and one repair |
| `intake.py` | Prompt and validation rules |
| `grounding.py` | Checks that LLM output is in the message |
| `money.py` | Amount and currency parsing |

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
python evals/run_intake.py   # calls the live model
```

## Evaluation

`evals/intake_cases.json` holds 24 hand-written requests with expected results.
With `openai/gpt-oss-20b` on 2026-12-13:

| Version | Cases passed |
|---|---|
| First version | 11 of 15 |
| With date grounding and clearer follow-up labels | 21 of 24 (same result in 3 runs) |

The two rows aren't directly comparable: nine cases were added, start dates are now checked,
and letter case is now ignored.

Known failures:

- **Prompt injection (2 cases):** instructions inside a message can still change that user's own
  trip details. Grounding can't catch this, because the values are in the message. Planned for step 4.
- **"Backpacking Europe" (1 case):** it asks for the destination again when it should not.
