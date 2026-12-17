/**
 * Runs the real kernel through FrankenThreeD's real runtime. Ten numbers, y fixed over the first four,
 * x a window of four that the reader slides. Overlap trips KERNEL_ARRAY_ALIAS and the original runs.
 */
import { instantiateNumericKernel as untyped } from "../../../tools/ingest/numeric_kernel_runtime.mjs";
import { $, $$ } from "./lib";

interface Kernel {
  run(...args: unknown[]): void;
  diagnostics: { wasmCalls: number; fallbackCalls: number; copiedBytes: number; lastGuardFailure: string | null };
}
// The runtime is JavaScript; TypeScript infers its options from their defaults, which is too narrow.
const instantiateNumericKernel = untyped as unknown as (bytes: Uint8Array, options: { fallback: (...args: never[]) => void }) => Kernel;

const WIDTH = 4;
const start = () => new Float64Array(Array.from({ length: 10 }, (_, i) => i + 1));
function shift(x: Float64Array, y: Float64Array, dt: number) {
  for (let i = 0; i < x.length; i++) x[i]! += y[i]! * dt;
}

export default async function guard(root: HTMLElement) {
  const lane = $(root, "[data-lane]");
  const slider = $<HTMLInputElement>(root, "[data-at]");
  const row = (k: string) => $$(root, `[data-${k}] span`);
  const before = row("before");
  const after = row("after");
  const naive = row("naive");
  const naiveRow = $(root, "[data-naive-row]");
  const verdict = $(root, "[data-path] [data-verdict]");
  const count = $(root, "[data-count]");

  const bytes = new Uint8Array(await (await fetch(lane.dataset.src!)).arrayBuffer());
  let fallbacks = 0;
  const engine = instantiateNumericKernel(bytes, {
    fallback(x: Float64Array, y: Float64Array, dt: number) {
      fallbacks++;
      return shift(x, y, dt);
    },
  });

  const run = () => {
    const at = Number(slider.value);
    lane.style.setProperty("--x", String(at));
    slider.setAttribute("aria-valuetext", `x starts at element ${at + 1}${at < WIDTH ? ", overlapping y" : ""}`);
    const storage = start();
    const wasmBefore = engine.diagnostics.wasmCalls;
    engine.run(storage.subarray(at, at + WIDTH), storage.subarray(0, WIDTH), 1);
    const usedWasm = engine.diagnostics.wasmCalls > wasmBefore;

    // A kernel that copied its inputs first and never checked would write this instead.
    const ignored = start();
    const y = ignored.slice(0, WIDTH);
    for (let i = 0; i < WIDTH; i++) ignored[at + i]! += y[i]!;

    const overlap = at < WIDTH;
    before.forEach((c, i) => {
      c.classList.toggle("in-y", i < WIDTH);
      c.classList.toggle("in-x", i >= at && i < at + WIDTH);
    });
    after.forEach((c, i) => {
      c.textContent = String(storage[i]);
      c.classList.toggle("changed", storage[i] !== i + 1);
    });
    naive.forEach((c, i) => {
      c.textContent = String(ignored[i]);
      c.classList.toggle("wrong", ignored[i] !== storage[i]);
    });
    naiveRow.hidden = !overlap;
    root.dataset.path = usedWasm ? "wasm" : "fallback";
    verdict.innerHTML = usedWasm
      ? `<b>Wasm kernel ran.</b> The windows don’t overlap, so it copied ${engine.diagnostics.copiedBytes} bytes in and out and did the work.`
      : `<b>Guard tripped: <code>${engine.diagnostics.lastGuardFailure}</code>.</b> Your JavaScript ran once instead, before anything was written.`;
    count.textContent = `So far: ${engine.diagnostics.wasmCalls} Wasm runs, ${fallbacks} fallbacks`;
  };
  slider.addEventListener("input", run);
  // Clicking a cell moves x there, as far as it can go.
  lane.addEventListener("click", (e) => {
    const i = before.indexOf((e.target as Element).closest("span") as HTMLElement);
    if (i < 0) return;
    slider.value = String(Math.min(i, 10 - WIDTH));
    run();
  });
  run();
}
