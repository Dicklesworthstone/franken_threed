/** The 279 examples: point, tap or arrow through the squares to read each result. */
import { $, $$, clamp } from "./lib";

export default function examples(root: HTMLElement) {
  const grid = $(root, "[data-grid]");
  const cells = $$(grid, "i");
  const out = {
    kind: $(root, "[data-kind]"),
    name: $(root, ".ex-name"),
    mean: $(root, "[data-mean]"),
    max: $(root, "[data-max]"),
    mark: $(root, "[data-mark]"),
    val: $(root, "[data-val]"),
    link: $<HTMLAnchorElement>(root, "[data-link]"),
  };
  const worst = Math.max(...cells.map((c) => Number(c.dataset.m)));
  // At rest the panel shows the example the page names in data-rest.
  const resting = Math.max(0, cells.findIndex((c) => c.dataset.n === grid.dataset.rest));
  let at = -1;

  const show = (i: number) => {
    if (cells[at]) cells[at]!.classList.remove("on");
    at = i;
    const cell = cells[i] ?? cells[resting]!;
    if (cells[i]) cell.classList.add("on");
    const mean = Number(cell.dataset.m);
    const max = Number(cell.dataset.x);
    const rank = cells.indexOf(cell) + 1;
    out.kind.textContent = cells[i] ? `${rank} of ${cells.length}, sorted by difference` : "For example";
    out.name.textContent = cell.dataset.n!;
    out.mean.textContent = mean.toFixed(2);
    out.max.textContent = String(max);
    // A square-root scale, so the many small differences don't all sit on the left edge.
    out.mark.style.left = `${Math.sqrt(mean / worst) * 100}%`;
    out.val.textContent =
      max === 0 ? "Identical to stock: not one pixel differs." : mean < 1 ? "Under one level per channel on average." : `${mean.toFixed(1)} levels per channel on average.`;
    out.link.href = `https://threejs.org/examples/#${cell.dataset.n}`;
    root.dataset.cls = cell.className.replace("on", "").trim();
  };
  const index = (e: Event) => cells.indexOf((e.target as Element).closest("i") as HTMLElement);

  grid.addEventListener("pointerover", (e) => {
    const i = index(e);
    if (i >= 0) show(i);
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
  show(-1);
}
