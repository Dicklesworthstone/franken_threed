/** Small shared pieces for the figures. */

// Tests import the figures too, where there is no window.
export const reduced = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export const $ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T => {
  const el = root.querySelector<T>(selector);
  if (!el) throw Error("Missing " + selector);
  return el;
};
export const $$ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T[] => [...root.querySelectorAll<T>(selector)];
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Binds a segmented control: exactly one button is pressed at a time. */
export function seg(root: ParentNode, name: string, onPick: (v: string) => void) {
  const group = $(root, `[data-seg="${name}"]`);
  const buttons = $$<HTMLButtonElement>(group, "button");
  const state = {
    value: buttons.find((b) => b.getAttribute("aria-pressed") === "true")?.dataset.v ?? "",
    set(v: string) {
      state.value = v;
      for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.v === v));
    },
  };
  group.addEventListener("click", (event) => {
    const button = (event.target as Element).closest<HTMLButtonElement>("button");
    if (!button || button.dataset.v === state.value) return;
    state.set(button.dataset.v!);
    onPick(state.value);
  });
  return state;
}
