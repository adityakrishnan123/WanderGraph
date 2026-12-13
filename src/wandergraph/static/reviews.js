// Traveller reviews with photos. They can be sorted, and searched for words such as "wifi".

import { call, count, h, link, openDialog, photo, rating } from "./ui.js";

const SORTS = {
  relevant: "Most helpful",
  newest: "Newest",
  highest: "Highest rating",
  lowest: "Lowest rating",
};

/** A reviews section. Each new view uses a search, so it loads once the reader gets there. */
export function reviewsSection(placeId, name) {
  let state = { words: "", sort: "relevant" };
  let topics = [];
  let latest = 0; // so that a slow answer can't replace a newer one
  const summary = h("div", { class: "row" });
  const chips = h("div", { class: "chips" });
  const list = h("div", { class: "reviews", "aria-live": "polite" });
  const more = h("div", { class: "row" });
  const box = h("input", {
    type: "search", name: "words", maxlength: 60, placeholder: "wifi, breakfast, view",
    "aria-label": "Search the reviews",
  });
  const sort = h("select", { "aria-label": "Sort reviews" },
    Object.entries(SORTS).map(([key, label]) => h("option", { value: key }, label)));

  async function load(page = "") {
    const turn = ++latest;
    if (!page) list.replaceChildren(h("p", { class: "muted" }, "Loading reviews"));
    more.replaceChildren();
    try {
      const query = new URLSearchParams({ ...state, page });
      const data = await call(`/api/reviews/${placeId}?${query}`);
      if (turn !== latest) return;
      draw(data, page);
    } catch (error) {
      if (turn !== latest) return;
      const note = h("p", { class: "box warn" }, error.message);
      if (page) more.replaceChildren(note);
      else list.replaceChildren(note);
    }
  }

  function draw(data, page) {
    if (data.rating && !page) {
      summary.replaceChildren(rating(data.rating), h("span", { class: "muted" },
        `from ${count(data.total, "review", "reviews")} on Google`));
    }
    if (data.topics?.length && !topics.length) topics = data.topics.slice(0, 8);
    drawChips();
    const cards = (data.reviews || []).map((review) => card(review, state.words));
    if (page) list.append(...cards);
    else if (cards.length) list.replaceChildren(...cards);
    else {
      list.replaceChildren(h("p", { class: "muted" },
        state.words ? `No reviews mention "${state.words}".` : "No reviews found."));
    }
    if (data.next_page) {
      more.replaceChildren(h("button", { onclick: () => load(data.next_page) }, "Show more reviews"));
    }
  }

  function drawChips() {
    const chip = (text, words) => h("button", {
      class: "chip", type: "button", "aria-pressed": String(state.words === words),
      onclick: () => search(words),
    }, text);
    chips.replaceChildren(...(topics.length || state.words ? [chip("All reviews", "")] : []),
      ...topics.map((topic) => chip(`${topic.name} (${topic.mentions})`, topic.name)));
  }

  function search(words) {
    state = { ...state, words };
    box.value = words;
    sort.disabled = words !== ""; // Google orders search results itself
    load();
  }

  sort.addEventListener("change", () => {
    state = { ...state, sort: sort.value };
    load();
  });
  const section = h("section", { class: "card", id: "reviews" },
    h("h2", {}, "Reviews"), summary,
    h("form", { class: "review-tools", onsubmit: (event) => {
      event.preventDefault();
      search(box.value.trim());
    } }, box, h("button", {}, "Search"), sort),
    chips, list, more,
    h("p", { class: "small muted" }, `Written by Google users about ${name}. WanderGraph doesn't check them.`));

  const seen = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    seen.disconnect();
    load();
  });
  seen.observe(section);
  return section;
}

function card(review, words) {
  const open = (src) => openDialog(`Photo by ${review.author}`, photo(src, "large-photo", ""));
  const text = h("p", { class: "review-text" }, marked(review.text, words));
  const long = review.text.length > 420;
  const toggle = h("button", { class: "text", onclick: () => {
    toggle.textContent = text.classList.toggle("short") ? "Read more" : "Show less";
  } }, "Read more");
  if (long) text.classList.add("short");
  return h("article", { class: "review" },
    h("div", { class: "title" },
      h("div", {}, h("strong", {}, review.author), h("div", { class: "small muted" }, review.when)),
      rating(review.rating)),
    review.text && text,
    long && toggle,
    review.photos.length > 0 && h("div", { class: "review-photos" }, review.photos.map((src, i) =>
      h("button", { onclick: () => open(src), "aria-label": `Open photo ${i + 1} by ${review.author}` },
        photo(src, "thumb")))),
    h("p", { class: "row small muted" },
      review.likes > 0 && count(review.likes, "person found this helpful", "people found this helpful"),
      link(review.link, "Read on Google")));
}

/** Highlight the searched words. */
function marked(text, words) {
  if (!words) return text;
  const escaped = words.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return text.split(new RegExp(`(${escaped})`, "gi")).map((part, i) => (i % 2 ? h("mark", {}, part) : part));
}
