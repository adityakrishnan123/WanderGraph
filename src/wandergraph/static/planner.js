// Plan a trip with AI. The server makes the plan and checks every choice. This only draws it.

import {
  bullets, call, clock, count, day, dialog, h, info, link, main, money, openDialog, photo, problem, show,
} from "./ui.js";
import { keepPlan } from "./saved.js";

// Example requests for next month, so that their dates are always in the future.
const nextMonth = new Date(new Date().getFullYear(), new Date().getMonth() + 1, 10);
const on = (date) => {
  const day = new Date(nextMonth.getFullYear(), nextMonth.getMonth(), date);
  return day.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
};
const IDEAS = [
  `4 days in Singapore from Chennai leaving ${on(10)}, 2 people, 1.5 lakh rupees in total, vegetarian`,
  `2 days in Pune from Mumbai leaving ${on(9)}, 2 people, 15000 rupees in total`,
  `4 days in Manali from Delhi leaving ${on(12)}, 2 people, 40000 rupees in total`,
];
let trip = null;
let readOnly = false; // true for the example and saved copies
let saved = []; // places to plan around

const SCREENS = {
  working: drawWorking,
  questions: drawQuestions,
  confirm: drawConfirm,
  plan: drawPlan,
  done: drawPlan,
  failed: drawFailed,
};

const problemBox = () => problem(trip.error);

async function send(path, body) {
  const url = `/api/trips/${trip.id}`;
  try {
    draw(await call(`${url}/${path}`, body));
  } catch (error) {
    if (error.status !== 409) return showStart(error.message);
    draw({ ...(await call(url)), error: error.message });
  }
}

function draw(next) {
  const newScreen = trip?.stage !== next.stage;
  trip = next;
  if (location.hash !== `#/trip/${trip.id}`) history.replaceState(null, "", `#/trip/${trip.id}`);
  SCREENS[trip.stage]();
  if (newScreen) {
    main.focus({ preventScroll: true });
    scrollTo({ top: 0 });
  }
  if (trip.stage === "working") setTimeout(refresh, 900);
}

/** Continue a trip, after a reload for example. */
export function openTrip(id) {
  trip = { id };
  readOnly = false;
  refresh();
}

/** Stop following the trip, as another screen is shown. */
export function leave() {
  trip = null;
}

export function planWith(items) {
  saved = items.map(({ name, kind, city }) => ({ name, kind, city }));
  location.hash = "#/plan";
}

async function refresh() {
  const id = trip?.id;
  if (!id) return;
  try {
    const next = await call(`/api/trips/${id}`);
    if (trip?.id === id) draw(next);
  } catch (error) {
    if (trip?.id === id) showStart(error.message);
  }
}

// Screens before the plan

export function showStart(wrong = "", text = "") {
  trip = null;
  readOnly = false;
  if (location.hash !== "#/plan") history.replaceState(null, "", "#/plan");
  const cities = [...new Set(saved.map((item) => item.city))].join(" and ");
  const box = h("textarea", {
    id: "message",
    required: true,
    maxlength: 4000,
    placeholder: "5 days in Tokyo from Delhi in March, 1.5 lakh rupees, vegetarian",
  });
  box.value = text || (cities && `4 days in ${cities} from `);
  const chips = h("div", { class: "box info", hidden: !saved.length });
  const drawChips = () => {
    chips.hidden = !saved.length;
    chips.replaceChildren(h("strong", {}, "Your saved places"),
      h("p", { class: "small" }, "The AI includes the ones that fit. Remove any you don't want."),
      h("div", { class: "chips" }, saved.map((item) => h("button", {
        class: "chip", type: "button", "aria-label": `Remove ${item.name}`,
        onclick: () => {
          saved = saved.filter((each) => each !== item);
          drawChips();
        },
      }, `${item.name} ×`))));
  };
  drawChips();
  const button = h("button", { class: "main" }, "Plan my trip");
  const start = async (event) => {
    event.preventDefault();
    button.disabled = true;
    try {
      const places = saved.slice(0, 15).map(({ name, kind }) => ({ name: name.slice(0, 150), kind }));
      draw(await call("/api/trips", { message: box.value, saved: places }));
      saved = [];
    } catch (error) {
      showStart(error.message, box.value);
    }
  };
  const sample = h("p", { class: "box warn small", hidden: true },
    "This server has no travel search key, so flights and hotels are sample data.");
  const example = h("a", { href: "#/example", hidden: true }, "See a finished plan");
  const idea = (words) => h("button", {
    type: "button",
    onclick: () => {
      box.value = words;
      box.focus();
    },
  }, words);

  show("Plan with AI", h("div", { class: "narrow" },
    h("h1", {}, "Trip plans you can check"),
    h("p", { class: "muted" },
      "Describe your trip in a sentence. You get travel options, a day-by-day plan, and links to ",
      "where the prices come from."),
    problem(wrong),
    chips,
    h("form", { class: "card", onsubmit: start },
      h("label", { for: "message" }, "Where do you want to go?"),
      box,
      h("p", { class: "muted small" },
        "Say where from, how long, when, how many people, and your budget if you have one. ",
        "Please leave out personal details."),
      h("div", { class: "row" }, button, example)),
    sample,
    h("div", { class: "ideas" },
      h("p", { class: "muted small" }, "Or start from one of these:"), IDEAS.map(idea))));

  info().then((data) => {
    sample.hidden = data.live;
    example.hidden = !data.example;
  }).catch(() => {});
}

export async function showExample() {
  showCopy(await call("/static/example.json"));
}

/** Show a finished plan that can't be changed any more. */
export function showCopy(copy) {
  trip = copy;
  readOnly = true;
  drawPlan();
  scrollTo({ top: 0 });
}

function drawWorking() {
  const steps = trip.steps.length ? trip.steps : ["Starting"];
  const items = steps.map((step, i) => h("li", { class: i === steps.length - 1 && "now" }, step));
  const list = document.getElementById("steps");
  if (list) {
    if (list.children.length !== items.length) list.replaceChildren(...items);
    return;
  }
  show("Working", h("div", { class: "narrow" },
    h("h1", {}, "Working on your trip"),
    h("p", { class: "muted" }, "This usually takes 20 to 60 seconds."),
    h("div", { class: "card" },
      h("ol", { class: "steps", id: "steps", "aria-live": "polite" }, items))));
}

function drawQuestions() {
  const answer = (event) => {
    event.preventDefault();
    send("reply", { answers: Object.fromEntries(new FormData(event.target)) });
  };
  const fields = trip.questions.map(({ field, question }) =>
    h("label", {}, question,
      h("input", { name: field, required: true, maxlength: 500, autocomplete: "off" })));
  show("A few details", h("div", { class: "narrow" },
    h("h1", {}, "A few details are missing"),
    h("form", { class: "card", onsubmit: answer },
      problemBox(), fields, h("div", { class: "row" }, h("button", { class: "main" }, "Continue")))));
}

function drawConfirm() {
  const { trip: asked, assumptions, ignored, needs_date: needsDate } = trip.confirm;
  const budget = asked.total_budget;
  const month = new Date(`${asked.travel_month}-01T00:00`).toLocaleDateString("en-GB", {
    month: "long",
    year: "numeric",
  });
  const facts = {
    From: asked.origin,
    To: asked.destinations.join(", "),
    When: asked.start_date ? day(asked.start_date) : month,
    Length: count(asked.duration_days, "day", "days"),
    Travellers: asked.travelers,
    Budget: budget ? `${money(Number(budget.amount), budget.currency)} in total` : "None given",
    Food: asked.dietary_needs.join(", "),
    Interests: asked.interests.join(", "),
  };
  const confirm = (event) => {
    event.preventDefault();
    const data = new FormData(event.target);
    send("reply", {
      correction: data.get("correction"),
      start_date: data.get("start_date") || null,
    });
  };
  const tomorrow = new Date(Date.now() + 864e5).toLocaleDateString("sv"); // as 2027-01-31
  show("Is this right?", h("div", { class: "narrow" },
    h("h1", {}, "Is this right?"),
    h("form", { class: "card", onsubmit: confirm },
      problemBox(),
      factList(facts),
      assumptions.length > 0 && h("div", { class: "box info" }, bullets(assumptions)),
      ignored.length > 0 && h("div", { class: "box warn" },
        "This was left out, as it looks like an instruction to the AI:", bullets(ignored)),
      needsDate && h("label", {}, "Which day do you leave?",
        h("input", {
          type: "date",
          name: "start_date",
          required: true,
          min: tomorrow,
          value: asked.start_date || `${asked.travel_month}-10`,
        })),
      h("label", {}, "Anything to correct? (optional)",
        h("input", {
          name: "correction",
          maxlength: 500,
          autocomplete: "off",
          placeholder: "Make it 3 people",
        })),
      h("div", { class: "row" }, h("button", { class: "main" }, "Continue")))));
}

function factList(facts, style = "facts") {
  const given = Object.entries(facts).filter(([, value]) => value !== "");
  return h("dl", { class: style },
    given.map(([name, value]) => [h("dt", {}, name), h("dd", {}, String(value))]));
}

function drawFailed() {
  show("No plan", h("div", { class: "narrow" },
    h("h1", {}, "I couldn't plan this trip"),
    h("div", { class: "box bad", role: "alert" }, trip.error || "Something went wrong."),
    h("div", { class: "row" },
      h("button", { class: "main", onclick: () => showStart() }, "Try another trip"))));
}

// The plan

function drawPlan() {
  const { plan } = trip;
  const open = trip.stage === "plan" && !readOnly;
  const approved = plan.approval === "approved";
  const keep = h("button", { onclick: () => {
    const name = keepPlan(trip);
    keep.disabled = true;
    keep.textContent = `Saved in ${name}`;
  } }, "Save a copy");
  const left = plan.saved_left_out || [];
  show(plan.title, h("div", { class: "plan" },
    h("div", { class: "head" },
      readOnly && h("div", { class: "box info" },
        `This plan was saved on ${trip.saved_on}. Prices and times will have changed.`,
        h("div", {}, h("button", { onclick: () => showStart() }, "Plan your own trip"))),
      h("div", { class: "title" }, h("h1", {}, plan.title), !readOnly && keep),
      h("p", { class: "muted" }, plan.summary),
      problemBox(),
      plan.notice && h("div", { class: "box info", role: "status" }, plan.notice),
      left.length > 0 && h("div", { class: "box info" },
        `These saved places didn't make it into the plan: ${left.join(", ")}. You can ask for a change.`),
      trip.stage === "done" && !readOnly && h("div", { class: "box info", role: "status" },
        approved
          ? "You approved this plan. Nothing has been booked, so use the links to book each part."
          : "You cancelled this plan.",
        h("div", {}, h("button", { onclick: () => showStart() }, "Plan another trip")))),
    h("div", { class: "stop" },
      h("ol", { class: "route" }, routeStops(plan, open)),
      sourcesCard(plan),
      notesCard(plan)),
    h("aside", { class: "side" },
      costCard(plan), open && decisionCard(plan), trip.work && workCard(trip.work))));
}

/** Put legs, stays and days in the order they happen. */
function routeStops(plan, open) {
  const stops = [];
  const add = (at, rank, node) => stops.push({ at: at.slice(0, 10), rank, node });
  plan.travel.forEach((leg, i) => {
    const goingHome = i > 0 && i === plan.travel.length - 1;
    add(leg.departs, goingHome ? 3 : 0, legStop(leg, plan, open));
  });
  plan.stays.forEach((stay) => add(stay.check_in, 1, stayStop(stay, plan, open)));
  plan.days.forEach((each) => add(each.date, 2, dayStop(each, plan, open)));
  stops.sort((a, b) => a.at.localeCompare(b.at) || a.rank - b.rank);
  return stops.map((stop) => stop.node);
}

function price(value, plan) {
  if (!value) return h("span", {}, "No price found");
  return h("span", { class: "num" }, `${money(value.amount, plan.currency)} a ${value.per}`);
}

function changeButton(label, title, options, plan, open) {
  if (!open || options.length < 2) return null;
  return h("button", {
    class: "small",
    "aria-label": `${label} ${title}`,
    onclick: () => choose(title, options, plan),
  }, label);
}

function legStop(leg, plan, open) {
  const title = `${leg.from} to ${leg.to}`;
  const later = leg.departs.slice(0, 10) !== leg.arrives.slice(0, 10);
  return h("li", {}, h("div", { class: "card" },
    h("div", { class: "title" },
      h("h2", {}, title), changeButton("Change", title, leg.options, plan, open)),
    leg.exact_times && h("p", { class: "times num" },
      h("span", {}, h("b", {}, clock(leg.departs)), ` ${leg.from_code}`),
      h("span", { class: "muted" }, "to"),
      h("span", {}, h("b", {}, clock(leg.arrives)), ` ${leg.to_code}`),
      later && h("span", { class: "small muted" }, `on ${day(leg.arrives)}`)),
    h("p", {}, leg.name),
    h("p", { class: "row small muted" },
      h("span", {}, day(leg.departs)),
      h("span", {}, `${leg.hours} h`),
      h("span", {}, leg.stops),
      price(leg.price, plan),
      link(leg.link, "See on Google"))));
}

function stayStop(stay, plan, open) {
  return h("li", {}, h("div", { class: stay.photo ? "card stay" : "card" },
    stay.photo && photo(stay.photo, "stay-photo"),
    h("div", { class: "title" },
      h("h2", {}, stay.name), changeButton("Change", stay.name, stay.options, plan, open)),
    h("p", {},
      `${day(stay.check_in)} to ${day(stay.check_out)}, ${count(stay.nights, "night", "nights")}`),
    h("p", { class: "row small muted" },
      stay.details.map((text) => h("span", {}, text)),
      price(stay.price, plan),
      link(stay.link, "See on Google"))));
}

function dayStop(each, plan, open) {
  const row = (item) => {
    const named = item.text.toLowerCase().includes(item.place.toLowerCase());
    return h("li", {},
      h("span", { class: "when" }, item.time),
      h("span", { class: "what" }, item.photo && photo(item.photo, "thumb"),
        h("span", {}, item.text, !named && h("span", { class: "muted" }, ` (${item.place})`))),
      changeButton("Swap", item.place || item.text, item.options, plan, open));
  };
  return h("li", { class: "day" }, h("div", { class: "stop" },
    h("div", { class: "row" },
      h("h2", {}, `Day ${each.day}`),
      h("span", { class: "muted small" }, `${day(each.date)}, ${each.city}`)),
    h("div", { class: "card" }, h("ul", { class: "items" }, each.items.map(row)))));
}

function choose(title, options, plan) {
  const effect = (option) => {
    if (option.in_plan) return "In your plan";
    if (option.change === null) return "";
    if (Math.round(option.change) === 0) return "Same cost";
    return money(Math.round(option.change), plan.currency, true);
  };
  const choice = (option) => h("button", {
    class: option.photo ? "choice with-photo" : "choice",
    disabled: option.in_plan,
    onclick: () => {
      dialog.close();
      send("decision", { action: "pick", choice: option.key });
    },
  },
    option.photo && photo(option.photo, "choice-photo"),
    h("strong", {}, option.name),
    h("span", { class: "price num" }, effect(option)),
    h("span", { class: "small muted" }, option.details.join(" · ")),
    option.price && h("span", { class: "small muted price num" },
      `${money(option.price.amount, plan.currency)} a ${option.price.per}`),
    option.notes.length > 0 && h("span", { class: "small wide" }, `${option.notes.join(". ")}.`));

  openDialog(title, h("div", { class: "choices" }, options.map(choice)));
}

function costCard(plan) {
  const names = { travel: "Travel", hotels: "Hotels", food: "Food", activities: "Activities" };
  const cost = (amount) => money(amount, plan.currency);
  const row = (name, amount, style) => h("tr", { class: style },
    h("th", { scope: "row" }, name), h("td", {}, cost(amount)));
  return h("section", { class: "card" },
    h("h2", {}, `Cost for ${count(plan.travelers, "person", "people")}`),
    h("table", {}, h("tbody", {},
      Object.entries(names).map(([key, name]) => row(name, plan.costs[key])),
      row("Total", plan.total, "total"))),
    plan.budget !== null && budgetMeter(plan, cost));
}

function budgetMeter(plan, cost) {
  const over = plan.total > plan.budget;
  const bar = h("i");
  bar.style.width = `${Math.min(100, (plan.total / plan.budget) * 100)}%`;
  return [
    h("div", { class: over ? "meter over" : "meter", "aria-hidden": "true" }, bar),
    h("p", { class: "small" }, over
      ? `${cost(plan.total - plan.budget)} over your budget of ${cost(plan.budget)}`
      : `${cost(plan.budget - plan.total)} left of your ${cost(plan.budget)} budget`),
  ];
}

function decisionCard(plan) {
  const worries = plan.concerns.length > 0;
  const accept = h("input", { type: "checkbox" });
  const approve = h("button", {
    class: "main",
    disabled: worries,
    onclick: () => send("decision", { action: "approve", accept_concerns: accept.checked }),
  }, "Approve plan");
  accept.addEventListener("change", () => {
    approve.disabled = !accept.checked;
  });
  const change = (event) => {
    event.preventDefault();
    send("decision", { action: "change", feedback: new FormData(event.target).get("feedback") });
  };
  const none = plan.revisions_left === 0;
  return h("section", { class: "card" },
    h("h2", {}, "Happy with it?"),
    worries && h("div", { class: "box warn small" },
      h("strong", {}, "Please check first"),
      bullets(plan.concerns),
      h("label", { class: "check" }, accept, "I have read these and accept them")),
    h("div", { class: "row" },
      approve,
      h("button", { onclick: () => send("decision", { action: "cancel" }) }, "Cancel trip")),
    h("p", { class: "small muted" }, "Approving books nothing. It only marks the plan as final."),
    h("form", { class: "stop", onsubmit: change },
      h("label", {}, "Ask for a change", h("input", {
        name: "feedback",
        required: true,
        maxlength: 500,
        autocomplete: "off",
        disabled: none,
        placeholder: "Make day 3 slower",
      })),
      h("div", { class: "row" },
        h("button", { disabled: none }, "Change plan"),
        h("span", { class: "small muted" }, `${plan.revisions_left} left`))));
}

function workCard(work) {
  const facts = {
    "AI calls": work.llm_calls,
    Tokens: work.tokens.toLocaleString("en"),
    "AI time": `${Math.round(work.llm_seconds)} s`,
    "New searches": work.searches,
    "Drafts sent back": work.rejected_drafts,
    "Cost on a paid plan": `$${work.usd.toFixed(4)}`,
  };
  return h("details", { class: "card" },
    h("summary", {}, "How this plan was made"),
    factList(facts, "facts small num"),
    h("ol", { class: "steps small" }, trip.steps.map((step) => h("li", {}, step))));
}

function sourcesCard(plan) {
  if (!plan.sources.length) return null;
  const row = (source) => {
    const amount = source.amount ? money(source.amount, source.currency) : "Free";
    const kind = source.official ? "Official" : "Unofficial";
    return h("li", {},
      h("span", { class: "num" }, source.used ? [h("strong", {}, amount), " used"] : amount),
      h("span", {},
        h("span", { class: source.official ? "tag official" : "tag" }, kind), " ",
        link(source.link, source.site) || source.site, " ",
        h("q", {}, source.quote)));
  };
  return h("section", { class: "card" },
    h("h2", {}, "Where the prices come from"),
    h("p", { class: "small muted" },
      "Per person. The total uses the official price if there is one."),
    plan.sources.map((item) => h("div", { class: "source" },
      h("h3", {}, item.label), h("ul", { class: "small" }, item.sources.map(row)))));
}

function notesCard(plan) {
  return h("details", { class: "card" },
    h("summary", {}, "Good to know"), h("div", { class: "small" }, bullets(plan.notes)));
}
