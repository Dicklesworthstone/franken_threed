/** The 279 examples: point, tap or arrow through the squares to read each result. */
import { $, $$, clamp } from "./lib";

export default function examples(root: HTMLElement) {
  const grid = $(root, "[data-grid]");
  const cells = $$(grid, "i");
  const name = $(root, ".ex-name");
  const value = $(root, "[data-val]");
  const summary = [name.textContent, value.textContent] as const;
  let at = -1;

  const show = (i: number) => {
    if (cells[at]) cells[at]!.classList.remove("on");
    at = i;
    const cell = cells[i];
    if (!cell) {
      [name.textContent, value.textContent] = summary;
      return;
    }
    cell.classList.add("on");
    const mean = Number(cell.dataset.m);
    const max = Number(cell.dataset.x);
    name.textContent = cell.dataset.n!;
    value.textContent =
      max === 0 ? "Identical to stock: no pixel differs at all" : `${mean.toFixed(2)} levels on average · largest single difference ${max}`;
  };
  const index = (e: Event) => cells.indexOf((e.target as Element).closest("i") as HTMLElement);

  grid.addEventListener("pointerover", (e) => {
    const i = index(e);
    if (i >= 0) show(i);
  });
  grid.addEventListener("pointerleave", (e) => {
    if ((e as PointerEvent).pointerType === "mouse" && document.activeElement !== grid) show(-1);
  });
  grid.addEventListener("click", (e) => {
    const i = index(e);
    if (i >= 0) show(i);
  });

  // Arrow keys walk the grid by rows and columns, as it is laid out right now.
  const columns = () => {
    const top = cells[0]!.offsetTop;
    const k = cells.findIndex((c) => c.offsetTop !== top);
    return k < 0 ? cells.length : k;
  };
  grid.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns(), ArrowUp: -columns(), Home: -cells.length, End: cells.length }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    show(clamp((at < 0 ? 0 : at) + (at < 0 ? 0 : step), 0, cells.length - 1));
  });
  grid.addEventListener("focus", () => at < 0 && show(0));
  grid.addEventListener("blur", () => show(-1));
}
