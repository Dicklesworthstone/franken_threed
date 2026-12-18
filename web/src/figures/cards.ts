/**
 * The example cards: a mouse or pen moves each card's seam; a card opens its example in the viewer.
 * On the examples page the grid can also be filtered by renderer and put in another order.
 */
import { $, $$, clamp, seg } from "./lib";

export default function cards(root: HTMLElement) {
  const grid = $(root, ".xgrid");
  const items = $$<HTMLLIElement>(grid, ".xcard");

  /* ---------- Scrubbing ---------- */
  for (const box of $$(grid, ".xmini")) {
    box.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") return;
      const r = box.getBoundingClientRect();
      box.classList.remove("settle");
      box.style.setProperty("--cut", `${clamp(((e.clientX - r.left) / r.width) * 100, 0, 100)}%`);
    });
    box.addEventListener("pointerleave", () => {
      box.classList.add("settle");
      box.style.setProperty("--cut", "50%");
    });
  }

  /* ---------- Opening one ---------- */
  const viewer = document.querySelector<HTMLElement>('[data-fig="gallery"]');
  if (viewer) {
    grid.addEventListener("click", (e) => {
      const link = (e.target as Element).closest<HTMLAnchorElement>(".xcard-link");
      if (!link || e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      dispatchEvent(new CustomEvent("f3d:show", { detail: link.closest<HTMLElement>(".xcard")!.dataset.slug }));
    });
  }

  /* ---------- Filter and order ---------- */
  const shown = root.querySelector<HTMLElement>("[data-shown]");
  if (!shown) return;
  let show = "all";
  let order = "changed";
  const apply = () => {
    const sorted = items.toSorted((a, b) =>
      order === "name" ? a.dataset.title!.localeCompare(b.dataset.title!) : Number(b.dataset.changed) - Number(a.dataset.changed),
    );
    let count = 0;
    for (const li of sorted) {
      const visible = show === "all" || li.dataset.ours === String(show === "ours");
      li.hidden = !visible;
      if (visible) count++;
      grid.append(li);
    }
    const which = show === "all" ? "" : show === "ours" ? " on FrankenThreeD’s renderer" : " on their own Three.js renderer";
    shown.textContent = `${count} examples${which}, ${order === "name" ? "A to Z" : "most changed first"}`;
  };
  seg(root, "show", (v) => {
    show = v;
    apply();
  });
  seg(root, "sort", (v) => {
    order = v;
    apply();
  });
}
