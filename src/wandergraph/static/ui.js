// Small helpers shared by every screen.
// All text goes in as text, never as HTML, because much of it comes from the web or an AI.

export const main = document.getElementById("main");
export const dialog = document.getElementById("dialog");

export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === false || value === null || value === undefined) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.className = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  const wanted = (child) => ![null, undefined, false, ""].includes(child);
  node.append(...children.flat(9).filter(wanted));
  return node;
}

export function show(title, ...nodes) {
  document.title = title ? `${title} - WanderGraph` : "WanderGraph";
  main.replaceChildren(...nodes);
}

export const bullets = (lines) => h("ul", {}, lines.map((line) => h("li", {}, line)));
export const link = (href, text, style) =>
  href ? h("a", { href, class: style, target: "_blank", rel: "noopener noreferrer" }, text) : null;
export const count = (number, one, many) =>
  `${number.toLocaleString("en")} ${number === 1 ? one : many}`;
export const problem = (text) => text && h("div", { class: "box bad", role: "alert" }, text);

export function money(amount, currency, sign = false) {
  const digits = Math.abs(amount) < 100 && amount % 1 !== 0 ? 2 : 0;
  return new Intl.NumberFormat(currency === "INR" ? "en-IN" : "en", {
    style: "currency",
    currency,
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: sign ? "exceptZero" : "auto",
  }).format(amount);
}

export const clock = (iso) => iso.slice(11, 16);
export const day = (iso) =>
  new Date(`${iso.slice(0, 10)}T00:00`).toLocaleDateString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
  });
/** A date some days from now, written like 2027-01-31. */
export const daysFromNow = (days) => {
  const date = new Date();
  date.setDate(date.getDate() + days);
  return date.toLocaleDateString("sv");
};

/** A photo, or a plain tile if there is none or its address has expired. */
export function photo(src, style, alt = "") {
  const tile = () => h("div", { class: `${style} no-photo`, "aria-hidden": "true" });
  if (!src) return tile();
  const image = h("img", { src, class: style, alt, loading: "lazy" });
  image.addEventListener("error", () => image.replaceWith(tile()), { once: true });
  return image;
}

/** Stars filled to the exact rating, with the number next to them. */
export function rating(value, reviews = 0) {
  if (!value) return h("span", { class: "muted small" }, "No rating given");
  const filled = h("i", {}, "★★★★★");
  filled.style.width = `${(value / 5) * 100}%`;
  return h("span", { class: "rating" },
    h("span", { class: "stars", "aria-hidden": "true" }, "★★★★★", filled),
    h("b", { "aria-label": `Rated ${value} of 5` }, value.toFixed(1)),
    reviews > 0 && h("span", { class: "muted small" }, `(${reviews.toLocaleString("en")})`));
}

export function openDialog(title, ...content) {
  dialog.replaceChildren(
    h("div", { class: "title" },
      h("h2", { id: "dialog-title" }, title),
      h("button", { class: "small", onclick: () => dialog.close() }, "Close")),
    ...content);
  if (!dialog.open) dialog.showModal();
}

export async function call(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server can't be reached. Check that it is running.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const known = typeof data.detail === "string";
    const error = new Error(known ? data.detail : "That didn't work. Check what you entered.");
    error.status = response.status;
    throw error;
  }
  return data;
}

// What this server can do. Asked once.
let asked;
export const info = () => (asked ??= call("/api/info").catch((error) => {
  asked = undefined;
  throw error;
}));

// Prices are converted here, so that changing the currency needs no new search.
export const CURRENCIES = ["INR", "USD", "EUR", "GBP", "AED", "SGD", "AUD", "JPY"];
let currency = localStorage.getItem("wandergraph.currency") || "INR";
let perUsd = null;

export const currentCurrency = () => currency;
export function setCurrency(code) {
  currency = code;
  perUsd = null;
  localStorage.setItem("wandergraph.currency", code);
}
/** Load the exchange rate. Without it, prices are shown in US dollars. */
export async function loadRate() {
  if (perUsd !== null) return;
  try {
    perUsd = (await call(`/api/rate/${currency}`)).per_usd;
  } catch {
    perUsd = null;
  }
}
export const usd = (amount) =>
  perUsd === null ? money(Math.round(amount), "USD") : money(Math.round(amount * perUsd), currency);
