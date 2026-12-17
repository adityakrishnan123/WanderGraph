// Find hotels, sights, tours and restaurants, and see the details of one.

import {
  CURRENCIES, call, count, currentCurrency, day, daysFromNow, h, info, link, loadRate, openDialog,
  photo, problem, rating, setCurrency, show, usd,
} from "./ui.js";
import { reviewsSection } from "./reviews.js";
import { saveButton } from "./saved.js";

const KINDS = {
  hotels: { tab: "Hotels", title: "Hotels in" },
  sights: { tab: "Things to do", title: "Things to do in" },
  restaurants: { tab: "Restaurants", title: "Restaurants in" },
  tours: { tab: "Tours", title: "Tours in" },
};
const POPULAR = [
  ["Goa", "IN", "India"], ["Jaipur", "IN", "India"], ["Manali", "IN", "India"],
  ["Singapore", "SG", "Singapore"], ["Dubai", "AE", "United Arab Emirates"], ["Bangkok", "TH", "Thailand"],
];
const FIRST_OFFERS = 6;

const results = new Map(); // what was found, by address, so that going back is instant
const filters = new Map(); // the filters used on each results page
const defaults = { in: daysFromNow(30), out: daysFromNow(32), guests: "2" };

export function address(kind, city, extra = {}) {
  const query = new URLSearchParams(extra).toString();
  return `#/${kind}/${encodeURIComponent(city)}${query ? `?${query}` : ""}`;
}

async function find(url) {
  if (!results.has(url)) results.set(url, await call(url));
  return results.get(url);
}

const listUrl = (kind, city, query) => `/api/explore/${kind}?${new URLSearchParams(
  kind === "hotels" ? { city, ...stay(query) } : { city, topic: query.topic || "" })}`;
const stay = (query) => ({
  check_in: query.in || defaults.in,
  check_out: query.out || defaults.out,
  guests: query.guests || defaults.guests,
});

// Search

/** The search box with its tabs. "now" holds what is being shown, if anything. */
function searchBox(now = { kind: "hotels", city: "", query: {} }) {
  let kind = now.kind;
  let chosen = now.city;
  const places = h("datalist", { id: "cities" });
  const where = h("input", {
    name: "where", list: "cities", required: true, autocomplete: "off", placeholder: "Goa, Singapore, Paris",
    value: now.label || "",
  });
  const dates = h("div", { class: "dates" },
    h("label", {}, "Check in", h("input", {
      type: "date", name: "in", min: daysFromNow(0), value: now.query.in || defaults.in, required: true,
    })),
    h("label", {}, "Check out", h("input", {
      type: "date", name: "out", min: daysFromNow(1), value: now.query.out || defaults.out, required: true,
    })),
    h("label", {}, "Guests", h("select", { name: "guests" }, [1, 2, 3, 4, 5, 6].map((number) =>
      h("option", { selected: String(number) === (now.query.guests || "2") }, String(number))))));
  const tabs = h("div", { class: "tabs" });
  const message = h("div", {});
  const drawTabs = () => {
    dates.hidden = kind !== "hotels";
    for (const field of dates.querySelectorAll("input")) field.disabled = dates.hidden;
    tabs.replaceChildren(...Object.entries(KINDS).map(([key, { tab }]) => h("button", {
      type: "button", class: "tab", "aria-pressed": String(key === kind),
      onclick: () => {
        kind = key;
        drawTabs();
      },
    }, tab)));
  };
  drawTabs();

  const label = (city) => `${city.name}, ${city.country}`;
  let suggested = [];
  let waiting;
  const suggest = async () => {
    suggested = await call(`/api/cities?q=${encodeURIComponent(where.value)}`).catch(() => []);
    places.replaceChildren(...suggested.map((city) => h("option", { value: label(city) })));
  };
  where.addEventListener("input", () => {
    chosen = "";
    const match = suggested.find((city) => label(city) === where.value);
    if (match) chosen = `${match.name},${match.code}`;
    clearTimeout(waiting);
    if (!match) waiting = setTimeout(suggest, 150);
  });

  const submit = async (event) => {
    event.preventDefault();
    const form = new FormData(event.target);
    if (!chosen) {
      clearTimeout(waiting);
      const typed = where.value.split(",")[0].trim();
      try {
        suggested = await call(`/api/cities?q=${encodeURIComponent(typed)}`);
      } catch (error) {
        // Say what went wrong, such as the server being down, not that the place is unknown.
        message.replaceChildren(problem(error.message));
        return;
      }
      if (!suggested.length) {
        message.replaceChildren(problem("I don't know that place. Try a city name, such as Jaipur."));
        return;
      }
      chosen = `${suggested[0].name},${suggested[0].code}`;
    }
    if (kind === "hotels" && form.get("out") <= form.get("in")) {
      message.replaceChildren(problem("Check-out has to be after check-in."));
      return;
    }
    const extra = kind === "hotels"
      ? { in: form.get("in"), out: form.get("out"), guests: form.get("guests") } : {};
    location.hash = address(kind, chosen, extra);
  };
  return h("form", { class: "search", onsubmit: submit }, tabs,
    h("div", { class: "search-row" }, h("label", { class: "where" }, "Where to?", where), dates,
      h("button", { class: "main" }, "Search")),
    places, message);
}

export function showHome() {
  const note = h("p", { class: "box warn small", hidden: true },
    "This server has no SerpApi key, so browsing is off and plans use sample data.");
  show("",
    h("section", { class: "hero" },
      h("h1", {}, "Find places worth the trip"),
      h("p", {}, "Compare hotel prices, read real reviews, and let AI turn your favourites into a day-by-day plan."),
      searchBox()),
    note,
    h("section", { class: "home-grid" },
      h("div", { class: "card" },
        h("h2", {}, "Plan a whole trip with AI"),
        h("p", { class: "muted" }, "Describe it in a sentence. You get travel options, a plan for each day, and links to "
          + "where the prices come from."),
        h("div", { class: "row" },
          h("a", { class: "button main", href: "#/plan" }, "Plan with AI"),
          h("a", { class: "button", href: "#/example" }, "See a finished plan"))),
      h("div", { class: "card" },
        h("h2", {}, "Popular places"),
        h("ul", { class: "popular" }, POPULAR.map(([name, code, country]) => h("li", {},
          h("strong", {}, name), h("span", { class: "muted small" }, name === country ? "" : country),
          h("span", { class: "links" },
            h("a", { href: address("hotels", `${name},${code}`), "aria-label": `Hotels in ${name}` }, "Hotels"),
            h("a", { href: address("sights", `${name},${code}`), "aria-label": `Things to do in ${name}` }, "Things to do"),
            h("a", { href: address("restaurants", `${name},${code}`), "aria-label": `Restaurants in ${name}` }, "Food"))))))));
  info().then((data) => { note.hidden = data.live; }).catch(() => {});
}

// Results

const SORTS = {
  best: ["Google's order", () => 0],
  rating: ["Highest rated", (a, b) => (b.rating || 0) - (a.rating || 0) || b.reviews - a.reviews],
  reviews: ["Most reviewed", (a, b) => b.reviews - a.reviews],
  price: ["Lowest price", (a, b) => (priceOf(a) ?? Infinity) - (priceOf(b) ?? Infinity)],
  centre: ["Closest to the centre", (a, b) => (a.km_from_centre ?? 999) - (b.km_from_centre ?? 999)],
};
const priceOf = (item) => item.night_usd ?? item.price_from;
const label = (city) => city.split(",")[0];

export async function showResults(kind, city, query, isCurrent) {
  const name = label(city);
  const title = `${KINDS[kind].title} ${name}`;
  const area = h("div", { class: "results" }, h("p", { class: "muted loading" }, "Searching"));
  const topics = h("nav", { class: "chips", "aria-label": "Categories" });
  show(title, searchBox({ kind, city, query, label: name }),
    h("h1", { class: "page-title" }, title), topics, area);
  info().then((data) => {
    const names = data.topics[kind] || [];
    const current = query.topic || names[0];
    topics.replaceChildren(...names.map((topic) => h("a", {
      class: "chip", href: address(kind, city, { topic }), "aria-current": topic === current && "page",
    }, topic)));
  }).catch(() => {});
  try {
    const [items] = await Promise.all([find(listUrl(kind, city, query)), loadRate()]);
    if (isCurrent()) drawResults(area, items, kind, city, query);
  } catch (error) {
    if (isCurrent()) area.replaceChildren(problem(error.message));
  }
}

function drawResults(area, items, kind, city, query) {
  if (!items.length) {
    area.replaceChildren(h("div", { class: "card empty" }, h("h2", {}, "Nothing found"),
      h("p", {}, "Try other dates, another category or a bigger city nearby.")));
    return;
  }
  const key = listUrl(kind, city, query);
  const now = filters.get(key) || { sort: "best", rating: 0, price: null, types: [], stars: [], amenities: [], top: false };
  filters.set(key, now);
  const list = h("ul", { class: "cards" });
  const total = h("p", { class: "muted", role: "status" });
  const prices = items.map(priceOf).filter((value) => value !== null && value !== undefined);

  const update = () => {
    const fits = (item) => (item.rating || 0) >= now.rating
      && (now.price === null || (priceOf(item) ?? Infinity) <= now.price)
      && (!now.types.length || now.types.includes(item.type))
      && (!now.stars.length || now.stars.includes(item.stars))
      && now.amenities.every((each) => item.amenities.includes(each))
      && (!now.top || item.top_pick);
    const found = items.filter(fits).sort(SORTS[now.sort][1]);
    total.textContent = found.length === items.length
      ? `${count(items.length, "place", "places")} found`
      : `${found.length} of ${items.length} places match your filters`;
    list.replaceChildren(...found.map((item) => resultCard(item, city, query)));
    if (!found.length) {
      list.replaceChildren(h("li", { class: "card empty" }, h("p", {}, "No place matches all of these filters."),
        h("div", { class: "row" }, h("button", { onclick: () => {
          filters.delete(key);
          drawResults(area, items, kind, city, query);
        } }, "Clear filters"))));
    }
  };

  const sort = h("select", { onchange: (event) => {
    now.sort = event.target.value;
    update();
  } }, Object.entries(SORTS)
    .filter(([name]) => name !== "price" || prices.length)
    .map(([name, [text]]) => h("option", { value: name, selected: name === now.sort }, text)));
  const currency = h("select", { onchange: async (event) => {
    setCurrency(event.target.value);
    await loadRate();
    drawResults(area, items, kind, city, query);
  } }, CURRENCIES.map((code) => h("option", { selected: code === currentCurrency() }, code)));

  area.replaceChildren(
    filterPanel(items, prices, now, kind, update),
    h("div", { class: "found" },
      h("div", { class: "title tools" }, total, h("div", { class: "row" },
        kind === "hotels" && h("label", { class: "inline" }, "Currency", currency),
        h("label", { class: "inline" }, "Sort by", sort))),
      list,
      h("p", { class: "small muted" },
        "Results from Google. ",
        kind === "hotels" && "Prices are per night for the room, with taxes when Google knows them. ",
        items.some((item) => item.top_pick) && "Top pick marks up to 3 of these results: rated 4.5 or more by at least "
          + "100 people, and best once the number of reviews is taken into account.")));
  update();
}

function filterPanel(items, prices, now, kind, update) {
  const tally = (values) => Object.entries(values.reduce((all, value) => {
    if (value) all[value] = (all[value] || 0) + 1;
    return all;
  }, {})).sort((a, b) => b[1] - a[1]);
  const group = (title, name, options) => options.length > 1 && h("fieldset", {}, h("legend", {}, title),
    options.map(([value, number, text]) => h("label", { class: "check" }, h("input", {
      type: "checkbox", checked: now[name].includes(value),
      onchange: (event) => {
        now[name] = event.target.checked ? [...now[name], value] : now[name].filter((each) => each !== value);
        update();
      },
    }), h("span", {}, text || value, h("span", { class: "muted" }, ` ${number}`)))));

  const low = Math.floor(Math.min(...prices));
  const high = Math.ceil(Math.max(...prices));
  const currency = items.find((item) => item.price_from)?.price_text.match(/^\D*/)[0].trim();
  const priceText = (value) => (kind === "hotels" ? usd(value) : `${currency} ${value}`);
  const shown = h("output", {}, `Up to ${priceText(now.price ?? high)}`);
  const slider = prices.length > 2 && high > low && h("fieldset", {},
    h("legend", {}, kind === "hotels" ? "Price a night" : "Price from, per person"), shown,
    h("input", {
      type: "range", min: low, max: high, value: now.price ?? high, "aria-label": "Highest price",
      oninput: (event) => {
        const value = Number(event.target.value);
        now.price = value >= high ? null : value;
        shown.textContent = `Up to ${priceText(value)}`;
        update();
      },
    }));
  const rated = h("fieldset", {}, h("legend", {}, "Rating"), [[0, "Any"], [4, "4.0 or more"], [4.5, "4.5 or more"]]
    .map(([value, text]) => h("label", { class: "check" }, h("input", {
      type: "radio", name: "rating", checked: now.rating === value,
      onchange: () => {
        now.rating = value;
        update();
      },
    }), text)));
  const top = items.some((item) => item.top_pick) && h("label", { class: "check" }, h("input", {
    type: "checkbox", checked: now.top,
    onchange: (event) => {
      now.top = event.target.checked;
      update();
    },
  }), "Top picks only");
  const classes = tally(items.map((item) => item.stars))
    .map(([value, number]) => [Number(value), number, `${value} stars`]).sort((a, b) => b[0] - a[0]);

  const panel = h("details", { class: "card filters" }, h("summary", {}, "Filters"), top, rated, slider,
    group("Hotel class", "stars", classes),
    group("Amenities", "amenities", tally(items.flatMap((item) => item.amenities)).slice(0, 7)),
    group("Type", "types", tally(items.map((item) => item.type)).slice(0, 8)));
  panel.open = matchMedia("(min-width: 901px)").matches;
  return panel;
}

const placeAddress = (item, city, query) => {
  const extra = item.kind === "hotels"
    ? { in: query.in || defaults.in, out: query.out || defaults.out, guests: query.guests || defaults.guests }
    : { topic: query.topic || "" };
  return `#/place/${item.kind}/${encodeURIComponent(item.id)}?${new URLSearchParams({ city, ...extra })}`;
};

const toSave = (item, city, query) => ({
  kind: item.kind, id: item.id, name: item.name, type: item.type, photo: item.photo, rating: item.rating,
  reviews: item.reviews, city: label(city), href: placeAddress(item, city, query),
});

function resultCard(item, city, query) {
  const facts = [
    item.stars ? `${item.stars}-star ${item.type.toLowerCase()}` : item.type,
    item.km_from_centre !== null && `${item.km_from_centre} km from the centre`,
  ].filter(Boolean).join(" · ");
  return h("li", { class: "result" },
    h("div", { class: "photo-box" }, photo(item.photo, "result-photo"),
      item.top_pick && h("span", { class: "badge" }, "Top pick"),
      saveButton(toSave(item, city, query))),
    h("div", { class: "result-text" },
      h("h2", {}, h("a", { href: placeAddress(item, city, query) }, item.name)),
      rating(item.rating, item.reviews),
      h("p", { class: "small muted" }, facts),
      item.description && h("p", { class: "small clamp" }, item.description),
      item.amenities.length > 0 && h("p", { class: "small muted clamp" }, item.amenities.slice(0, 5).join(" · "))),
    h("div", { class: "result-price" },
      item.night_usd ? [h("strong", {}, usd(item.night_usd)), h("span", { class: "small muted" }, "a night")]
        : item.price_text && [h("strong", {}, item.price_text), h("span", { class: "small muted" }, "per person")],
      item.kind === "hotels" && h("a", { class: "button small", href: placeAddress(item, city, query) }, "Compare prices")));
}

// One place

export async function showPlace(kind, id, query, isCurrent) {
  const { city } = query;
  const back = h("a", { class: "back", href: address(kind, city, kind === "hotels"
    ? { in: query.in, out: query.out, guests: query.guests } : query.topic ? { topic: query.topic } : {}) },
  `All ${KINDS[kind].tab.toLowerCase()} in ${label(city)}`);
  show("Loading", back, h("p", { class: "muted loading" }, "Loading"));
  try {
    if (kind === "hotels") {
      const url = `/api/explore/hotels/${encodeURIComponent(id)}?${new URLSearchParams({ city, ...stay(query) })}`;
      const [hotel] = await Promise.all([find(url), loadRate()]);
      if (isCurrent()) drawHotel(hotel, id, city, query, back);
    } else {
      const item = (await find(listUrl(kind, city, query))).find((each) => each.id === id);
      if (!item) throw new Error("This place is no longer in the results.");
      if (isCurrent()) drawPlace(item, city, query, back);
    }
  } catch (error) {
    if (isCurrent()) show("Not found", back, problem(error.message));
  }
}

function heading(item, city, query, facts) {
  return h("div", { class: "place-head" },
    h("div", {}, h("h1", {}, item.name),
      h("p", { class: "row" }, rating(item.rating, item.reviews),
        facts.filter(Boolean).map((fact) => h("span", { class: "muted" }, fact)))),
    saveButton(toSave(item, city, query), "wide"));
}

function gallery(photos, name) {
  if (!photos.length) return null;
  const open = (start) => {
    let at = start;
    const frame = h("div", { class: "frame" });
    const position = h("span", { class: "muted small" });
    const move = (step) => {
      at = (at + step + photos.length) % photos.length;
      frame.replaceChildren(photo(photos[at], "large-photo", `${name}, photo ${at + 1}`));
      position.textContent = `${at + 1} of ${photos.length}`;
    };
    move(0);
    openDialog(name, frame, photos.length > 1 && h("div", { class: "title" },
      h("button", { onclick: () => move(-1) }, "Previous"), position,
      h("button", { onclick: () => move(1) }, "Next")));
  };
  const shown = photos.slice(0, 5);
  return h("div", { class: `gallery g${shown.length}` }, shown.map((src, i) => h("button", {
    onclick: () => open(i), "aria-label": `Open photo ${i + 1} of ${photos.length}`,
  }, photo(src, "gallery-photo"), i === 4 && photos.length > 5 && h("span", { class: "more" }, `${photos.length} photos`))));
}

const mapsLink = (id) => link(`https://www.google.com/maps?cid=${id}`, "Open in Google Maps");

function drawHotel(hotel, id, city, query, back) {
  const item = {
    ...hotel, id, kind: "hotels", type: hotel.type || "Hotel", photo: hotel.photos[0] || "",
  };
  const dates = stay(query);
  show(hotel.name, back, heading(item, city, query, [hotel.type, hotel.address]), gallery(hotel.photos, hotel.name),
    h("div", { class: "place" },
      h("div", { class: "stop" },
        hotel.description && h("section", { class: "card" }, h("h2", {}, "About"), h("p", {}, hotel.description),
          h("p", { class: "row small muted" },
            hotel.check_in_time && `Check in from ${hotel.check_in_time}`,
            hotel.check_out_time && h("span", {}, `Check out by ${hotel.check_out_time}`))),
        hotel.amenities.length > 0 && h("section", { class: "card" }, h("h2", {}, "Amenities"),
          h("ul", { class: "columns" }, hotel.amenities.map((each) => h("li", {}, each)))),
        ratingCard(hotel),
        hotel.place_id && reviewsSection(hotel.place_id, hotel.name)),
      h("aside", { class: "side" }, offersCard(hotel, dates),
        h("section", { class: "card" }, h("h2", {}, "Details"),
          hotel.address && h("p", {}, hotel.address),
          hotel.place_id && mapsLink(hotel.place_id), link(hotel.website, "Hotel website")))));
}

function offersCard(hotel, dates) {
  const nights = Math.round((new Date(dates.check_out) - new Date(dates.check_in)) / 864e5);
  const when = `${day(dates.check_in)} to ${day(dates.check_out)}, ${count(Number(dates.guests), "guest", "guests")}`;
  if (!hotel.offers.length) {
    return h("section", { class: "card" }, h("h2", {}, "Compare prices"), h("p", { class: "muted" }, when),
      h("p", {}, "No booking site showed a price for these dates."));
  }
  const row = (offer, i) => h("li", {},
    h("div", {}, h("strong", {}, offer.site),
      h("div", {}, i === 0 && h("span", { class: "tag official" }, "Lowest"), " ",
        offer.official && h("span", { class: "tag" }, "Hotel's own site"))),
    h("div", { class: "offer-price num" }, h("strong", {}, usd(offer.total_usd)),
      h("span", { class: "small muted" }, `${usd(offer.night_usd)} a night`)),
    link(offer.link, "View", "button small"));
  const list = h("ul", { class: "offers" }, hotel.offers.slice(0, FIRST_OFFERS).map(row));
  const official = hotel.offers.findIndex((offer) => offer.official);
  if (official >= FIRST_OFFERS) list.append(row(hotel.offers[official], official));
  const all = h("button", { onclick: () => {
    list.replaceChildren(...hotel.offers.map(row));
    all.remove();
  } }, `Show all ${hotel.offers.length} sites`);
  return h("section", { class: "card" }, h("h2", {}, "Compare prices"),
    h("p", { class: "muted small" }, `${when}. Total for ${count(nights, "night", "nights")}, with taxes when known.`),
    list, hotel.offers.length > list.children.length && all,
    h("p", { class: "small muted" },
      "Prices were checked in the last 12 hours and can change. You book on the other site, not here. "
        + "Check the room and cancellation rules, as a low price may be for a different room."));
}

function ratingCard(hotel) {
  const total = Object.values(hotel.rating_counts).reduce((sum, number) => sum + number, 0);
  const topics = hotel.topics.filter((topic) => topic.mentions >= 10).slice(0, 8);
  if (!total && !topics.length) return null;
  const bar = (name, share, text) => {
    const fill = h("i");
    fill.style.width = `${share * 100}%`;
    return h("li", {}, h("span", {}, name), h("span", { class: "meter", "aria-hidden": "true" }, fill),
      h("span", { class: "muted small num" }, text));
  };
  return h("section", { class: "card" }, h("h2", {}, "What guests say"),
    h("div", { class: "two" },
      total > 0 && h("ul", { class: "bars" }, [5, 4, 3, 2, 1].map((stars) => {
        const number = hotel.rating_counts[stars] || 0;
        return bar(count(stars, "star", "stars"), number / total, number.toLocaleString("en"));
      })),
      topics.length > 0 && h("ul", { class: "bars" }, topics.map((topic) => {
        const share = topic.positive / topic.mentions;
        return bar(topic.name, share, `${Math.round(share * 100)}% positive`);
      }))));
}

function drawPlace(item, city, query, back) {
  const bookable = item.kind === "sights" || item.kind === "tours";
  const words = encodeURIComponent(`${item.name} ${label(city)}`);
  show(item.name, back, heading(item, city, query, [item.type, item.price_text && `${item.price_text} per person`]),
    h("div", { class: "place" },
      h("div", { class: "stop" },
        item.photo && photo(item.photo, "cover", item.name),
        item.description && h("section", { class: "card" },
          h("h2", {}, item.description.startsWith('"') ? "From a review" : "About"), h("p", {}, item.description)),
        reviewsSection(item.id, item.name)),
      h("aside", { class: "side" },
        h("section", { class: "card" }, h("h2", {}, "Details"),
          item.address && h("p", {}, item.address),
          item.km_from_centre !== null && h("p", { class: "muted" }, `${item.km_from_centre} km from the centre`),
          mapsLink(item.id), link(item.website, "Website")),
        bookable && h("section", { class: "card" }, h("h2", {}, "Tickets and tours"),
          h("p", { class: "small muted" }, "These open a search on another site. Check that it is the right place."),
          h("div", { class: "row" },
            link(`https://www.viator.com/searchResults/all?text=${words}`, "Search Viator", "button"),
            link(`https://www.getyourguide.com/s/?q=${words}`, "Search GetYourGuide", "button"))))));
}
