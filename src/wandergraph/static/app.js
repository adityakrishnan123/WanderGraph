// Shows the screen that belongs to the address, such as #/hotels/Singapore,SG

import { dialog, main } from "./ui.js";
import { leave, openTrip, showExample, showStart } from "./planner.js";
import { showHome, showPlace, showResults } from "./explore.js";
import { showCount, showSaved } from "./saved.js";

const scrolls = new Map(); // how far down each page was, for going back
let shown = "";

function route() {
  const current = location.hash;
  const [path, search = ""] = current.replace(/^#\/?/, "").split("?");
  const [page, ...parts] = path.split("/").map(decodeURIComponent);
  const query = Object.fromEntries(new URLSearchParams(search));
  const isCurrent = () => location.hash === current;

  leave();
  if (dialog.open) dialog.close();
  shown = current;
  for (const item of document.querySelectorAll("nav.pages a")) {
    const here = item.getAttribute("href") === `#/${page}`;
    if (here) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }

  let ready;
  if (["hotels", "sights", "tours", "restaurants"].includes(page) && parts[0]) {
    ready = showResults(page, parts[0], query, isCurrent);
  } else if (page === "place" && parts.length === 2 && query.city) {
    ready = showPlace(parts[0], parts[1], query, isCurrent);
  } else if (page === "trip" && parts[0]) openTrip(parts[0]);
  else if (page === "example") ready = showExample();
  else if (page === "saved") showSaved();
  else if (page === "plan") showStart();
  else showHome();

  main.focus({ preventScroll: true });
  scrollTo(0, 0);
  Promise.resolve(ready).then(() => {
    if (isCurrent()) scrollTo(0, scrolls.get(current) || 0);
  }).catch(() => showHome());
}

addEventListener("scroll", () => {
  if (location.hash === shown) scrolls.set(shown, scrollY);
}, { passive: true });
addEventListener("hashchange", route);
addEventListener("storage", showCount);
showCount();
route();
