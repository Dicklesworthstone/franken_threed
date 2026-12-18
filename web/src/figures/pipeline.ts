/**
 * The five steps of one real build. Pointing at a step lights up the lines of the terminal and the report
 * that belong to it. Until someone does, the steps take turns, while the figure is on screen.
 */
import { $$, reduced } from "./lib";

export default function pipeline(root: HTMLElement) {
  const steps = $$<HTMLButtonElement>(root, "[data-key]");
  let pinned = "";
  let touched = false;
  let turn = 0;

  const light = (key: string) => {
    if (key) root.dataset.on = key;
    else delete root.dataset.on;
    for (const s of steps) s.setAttribute("aria-pressed", String(s.dataset.key === key));
  };

  for (const s of steps) {
    s.addEventListener("pointerenter", (e) => {
      if (e.pointerType !== "mouse") return;
      touched = true;
      light(s.dataset.key!);
    });
    s.addEventListener("focus", () => {
      touched = true;
      light(s.dataset.key!);
    });
    s.addEventListener("click", () => {
      touched = true;
      pinned = pinned === s.dataset.key ? "" : s.dataset.key!;
      light(pinned);
    });
  }
  root.querySelector(".pipe")!.addEventListener("pointerleave", () => light(pinned));

  if (reduced) return;
  let visible = false;
  new IntersectionObserver(([e]) => (visible = e!.isIntersecting), { threshold: 0.35 }).observe(root);
  const timer = setInterval(() => {
    if (touched) return clearInterval(timer);
    if (!visible || document.hidden) return;
    light(steps[turn % steps.length]!.dataset.key!);
    turn++;
  }, 2200);
}
