/**
 * The close-ups on the Studio pattern cards. Each has a range input laid over it, so dragging, tapping and
 * the arrow keys all move the seam; a mouse moves it just by pointing.
 */
import { $$, clamp } from "./lib";

export default function patterns(root: HTMLElement) {
  for (const mini of $$(root, ".mini")) {
    const range = mini.querySelector<HTMLInputElement>("input")!;
    const set = (v: number) => {
      mini.style.setProperty("--cut", `${v}%`);
      range.value = String(Math.round(v));
    };
    range.addEventListener("input", () => set(Number(range.value)));
    mini.addEventListener("pointermove", (e) => {
      if (e.pointerType !== "mouse") return;
      const box = mini.getBoundingClientRect();
      set(clamp(((e.clientX - box.left) / box.width) * 100, 0, 100));
    });
    mini.addEventListener("pointerleave", (e) => {
      if (e.pointerType === "mouse") mini.style.setProperty("--cut", `${range.value}%`);
    });
  }
}
