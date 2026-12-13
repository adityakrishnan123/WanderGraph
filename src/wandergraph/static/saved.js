// Saved trips. They are kept in this browser only, so no account is needed.

import { count, h, openDialog, dialog, photo, rating, show } from "./ui.js";
import { planWith, showCopy } from "./planner.js";

const KEY = "wandergraph.trips";

function load() {
  try {
    const trips = JSON.parse(localStorage.getItem(KEY));
    return Array.isArray(trips) ? trips : [];
  } catch {
    return [];
  }
}

function store(trips) {
  try {
    localStorage.setItem(KEY, JSON.stringify(trips));
  } catch {
    alert("This browser has no room left for saved trips.");
  }
  showCount();
}

/** Change one saved trip and store the result. */
function update(id, change) {
  const trips = load();
  const trip = trips.find((each) => each.id === id);
  if (trip) change(trip);
  store(trips);
}

const isSame = (one, other) => one.kind === other.kind && one.id === other.id;
const isSaved = (item) => load().some((trip) => trip.items.some((each) => isSame(each, item)));
const newTrip = (name, items = []) => ({ id: crypto.randomUUID(), name, items, plans: [] });

export function showCount() {
  const total = load().reduce((sum, trip) => sum + trip.items.length + trip.plans.length, 0);
  document.getElementById("saved-count").textContent = total ? ` (${total})` : "";
}

/** A heart that saves a place to a trip, or opens the trips it is in. */
export function saveButton(item, style = "") {
  const button = h("button", { class: `save ${style}`, type: "button" });
  const refresh = () => {
    const saved = isSaved(item);
    button.replaceChildren(h("span", { "aria-hidden": "true" }, saved ? "♥" : "♡"),
      style.includes("wide") ? (saved ? " Saved" : " Save") : "");
    button.classList.toggle("on", saved);
    button.setAttribute("aria-label", `${saved ? "Saved" : "Save"}: ${item.name}`);
  };
  button.addEventListener("click", () => chooseTrip(item, refresh));
  refresh();
  return button;
}

function chooseTrip(item, refresh) {
  const done = () => {
    refresh();
    chooseTrip(item, refresh);
  };
  const row = (trip) => {
    const inTrip = trip.items.some((each) => isSame(each, item));
    const toggle = () => {
      update(trip.id, (each) => {
        each.items = inTrip ? each.items.filter((one) => !isSame(one, item)) : [...each.items, item];
      });
      done();
    };
    return h("button", { class: "choice", "aria-pressed": String(inTrip), onclick: toggle },
      h("strong", {}, trip.name), h("span", { class: "price" }, inTrip ? "♥ Saved" : "Add"),
      h("span", { class: "small muted" }, count(trip.items.length, "place", "places")));
  };
  const create = (event) => {
    event.preventDefault();
    const name = new FormData(event.target).get("name").trim();
    store([...load(), newTrip(name, [item])]);
    refresh();
    dialog.close();
  };
  const trips = load();
  openDialog(`Save ${item.name}`,
    h("div", { class: "choices" }, trips.map(row)),
    h("form", { class: "stop new-trip", onsubmit: create },
      h("label", {}, trips.length ? "Or start a new trip" : "Name your trip",
        h("input", { name: "name", required: true, maxlength: 60, value: `${item.city} trip` })),
      h("div", { class: "row" }, h("button", { class: "main" }, "Create and save"))));
}

/** Keep a copy of an AI plan, as the server forgets trips after two hours. */
export function keepPlan(trip) {
  const copy = {
    stage: "done",
    steps: trip.steps,
    work: trip.work,
    error: "",
    plan: JSON.parse(JSON.stringify(trip.plan)),
    saved_on: new Date().toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }),
  };
  for (const part of [...copy.plan.travel, ...copy.plan.stays]) part.options = [];
  for (const item of copy.plan.days.flatMap((each) => each.items)) item.options = [];
  const trips = load();
  const name = `${copy.plan.days.at(-1).city} trip`;
  let target = trips.find((each) => each.name === name);
  if (!target) trips.push(target = newTrip(name));
  target.plans.push(copy);
  store(trips);
  return name;
}

export function showSaved() {
  const trips = load();
  const create = () => {
    store([...load(), newTrip("New trip")]);
    showSaved();
  };
  show("Saved trips", h("div", { class: "wide-page" },
    h("div", { class: "title" }, h("h1", {}, "Saved trips"),
      h("button", { onclick: create }, "New trip")),
    h("p", { class: "muted" }, "Saved in this browser only. Clearing its data removes them."),
    trips.length ? trips.map(tripCard) : h("div", { class: "card empty" },
      h("h2", {}, "Nothing saved yet"),
      h("p", {}, "Tap the heart on a hotel, restaurant or sight to collect ideas for a trip."),
      h("div", { class: "row" }, h("a", { class: "button main", href: "#/" }, "Find places")))));
}

function tripCard(trip) {
  const rename = (event) => {
    const name = event.target.value.trim();
    if (name) update(trip.id, (each) => { each.name = name; });
  };
  const remove = () => {
    if (!confirm(`Delete "${trip.name}" and everything saved in it?`)) return;
    store(load().filter((each) => each.id !== trip.id));
    showSaved();
  };
  const removeItem = (item) => {
    update(trip.id, (each) => { each.items = each.items.filter((one) => !isSame(one, item)); });
    showSaved();
  };
  const removePlan = (index) => {
    if (!confirm("Delete this copy of the plan?")) return;
    update(trip.id, (each) => { each.plans.splice(index, 1); });
    showSaved();
  };
  return h("section", { class: "card" },
    h("div", { class: "title" },
      h("input", {
        class: "trip-name", value: trip.name, maxlength: 60, "aria-label": "Trip name", onchange: rename,
      }),
      h("button", { class: "small", onclick: remove, "aria-label": `Delete ${trip.name}` }, "Delete")),
    trip.plans.map((copy, index) => h("div", { class: "saved-plan" },
      h("div", {}, h("strong", {}, copy.plan.title),
        h("p", { class: "small muted" }, `AI plan, ${count(copy.plan.days.length, "day", "days")}, `
          + `saved on ${copy.saved_on}`)),
      h("div", { class: "row" },
        h("button", { class: "small", onclick: () => showCopy(copy) }, "Open"),
        h("button", { class: "small", onclick: () => removePlan(index) }, "Delete")))),
    trip.items.length > 0 && h("ul", { class: "tiles" }, trip.items.map((item) => h("li", { class: "tile" },
      h("a", { href: item.href }, photo(item.photo, "tile-photo"), h("strong", {}, item.name)),
      rating(item.rating, item.reviews),
      h("span", { class: "small muted" }, `${item.type ? `${item.type}, ` : ""}${item.city}`),
      h("button", { class: "small", onclick: () => removeItem(item), "aria-label": `Remove ${item.name}` },
        "Remove")))),
    !trip.items.length && !trip.plans.length
      && h("p", { class: "muted" }, "Empty so far. Tap the heart on a place to add it."),
    trip.items.length > 0 && h("div", { class: "row" },
      h("button", { class: "main", onclick: () => planWith(trip.items) }, "Plan this trip with AI")));
}
