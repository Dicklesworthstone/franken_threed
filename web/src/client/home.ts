/** The front page's behaviour: entrances, the chapter marker, and figures that load as they come near. */

import { figures } from "virtual:figures";

async function mount(el: HTMLElement) {
  const load = figures[el.dataset.fig!];
  if (!load) return;
  try {
    await (await load()).default(el);
    el.dataset.ready = "";
  } catch (error) {
    console.error(`Figure ${el.dataset.fig} did not start`, error);
    const note = document.createElement("p");
    note.className = "failed";
    note.textContent = "The controls for this figure didn’t load. Reloading the page usually brings them back.";
    (el.querySelector(".fig-body") ?? el).append(note);
  }
}

let waiting = [...document.querySelectorAll<HTMLElement>("[data-fig]")];
const start = (el: HTMLElement) => {
  if (!waiting.includes(el)) return;
  waiting = waiting.filter((w) => w !== el);
  near.unobserve(el);
  void mount(el);
};
const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) if (e.isIntersecting) start(e.target as HTMLElement);
  },
  { rootMargin: "900px 0px" },
);
for (const el of waiting) near.observe(el);
// A page's main figure starts at once: a link may open the page scrolled far below it.
for (const el of document.querySelectorAll<HTMLElement>("[data-fig][data-eager]")) start(el);

const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
for (const el of document.querySelectorAll(".reveal")) shown.observe(el);

// Marks the chapter being read in the header.
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
let current = "";
let queued = 0;
// A jump or a fast fling can carry an element past the observers between frames; catch up on anything already reached.
let pending = [...document.querySelectorAll<HTMLElement>(".reveal")];
const reached = () => {
  for (const el of waiting) if (el.getBoundingClientRect().top < innerHeight + 900) start(el);
  pending = pending.filter((el) => {
    if (el.classList.contains("seen")) return false;
    if (el.getBoundingClientRect().top > innerHeight) return true;
    el.classList.add("seen");
    shown.unobserve(el);
    return false;
  });
};
const spy = () => {
  queued = 0;
  reached();
  const line = innerHeight * 0.42;
  const hit = chapters.find((c) => {
    const box = c.getBoundingClientRect();
    return box.top <= line && box.bottom > line;
  });
  const id = hit?.dataset.chapter ?? "";
  if (id === current) return;
  current = id;
  for (const a of spies) {
    if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
};
addEventListener("scroll", () => (queued ||= requestAnimationFrame(spy)), { passive: true });
spy();

// Copy buttons sit beside commands.
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-copy]"))
  button.addEventListener("click", async () => {
    const label = button.querySelector("span")!;
    const before = label.textContent;
    try {
      await navigator.clipboard.writeText(button.dataset.copy!);
      label.textContent = "Copied";
    } catch {
      label.textContent = "Select the text to copy";
    }
    setTimeout(() => (label.textContent = before), 1800);
  });
