import { describe, expect, test } from "bun:test";
import { instantiateNumericKernel } from "../../tools/ingest/numeric_kernel_runtime.mjs";
import facts from "./data/facts.json";
import { fernLevels } from "./coverage";
import { compile } from "./kernel";
import { floorSample, rimVisibility } from "./figures/highlights";
import { decide } from "./figures/route";
import { copy, title } from "./parts";

describe("routing figure", () => {
  test("follows the build's precedence: a refusal beats a look fallback", () => {
    expect(decide(new Set())).toMatchObject({ routed: true, studio: true });
    expect(decide(new Set(["anisotropy"]))).toMatchObject({ routed: true, studio: true });
    expect(decide(new Set(["hud"])).reason).toContain("manual-composition");
    expect(decide(new Set(["hud", "copy"])).reason).toContain("framebuffer-copy");
    expect(decide(new Set(["hud", "context"]))).toMatchObject({ routed: false, studio: false });
    expect(decide(new Set(["maxTextures"])).reason).toContain("gl-context-state-read");
    expect(decide(new Set(["picking"])).reason).toContain("webgl-integer-render-target");
  });
});

describe("evidence on the page", () => {
  const list = facts.examples.list;
  test("the uniform floor requests only the filter levels its finish can reach", () => {
    expect([0.05, 0.12, 0.13, 0.21, 0.22, 0.39].map(r => floorSample(r).levels)).toEqual([1, 1, 2, 2, 3, 3]);
    expect(floorSample(0.2).coverage).toBeCloseTo(1, 6);
    expect(floorSample(0.3).coverage).toBeCloseTo(0.5, 6);
    expect(floorSample(0.4).coverage).toBe(0);
  });
  test("the reflection at the silhouette fades continuously from the original normal", () => {
    expect(rimVisibility(0)).toBe(1);
    expect(rimVisibility(0.00001)).toBeCloseTo(1, 6);
    expect(rimVisibility(2.3)).toBeCloseTo(0.5, 2);
    expect(rimVisibility(5)).toBe(0);
    for (let i = 1; i <= 60; i++) expect(rimVisibility(i / 10)).toBeLessThanOrEqual(rimVisibility((i - 1) / 10));
  });
  test("each corrected fern is closer to the original area at the same cutoff", () => {
    const { original, levels } = fernLevels();
    expect(levels.map(level => level.size)).toEqual([64, 32, 16, 8]);
    for (const { plain, studio } of levels) {
      const error = Math.abs(studio.coverage - original.coverage);
      expect(error).toBeLessThan(Math.abs(plain.coverage - original.coverage));
      expect(error).toBeLessThan(0.001);
    }
  });
  test("every example is counted once, and the bins add up", () => {
    expect(facts.examples.unique).toBe(facts.examples.total);
    expect(list.length).toBe(facts.examples.total);
    expect(facts.examples.clean).toBe(facts.examples.total);
    expect(facts.examples.routed).toBe(facts.examples.total);
    const same = list.filter((e) => e.max === 0).length;
    const rest = list.filter((e) => e.max > 0).length;
    expect(same + rest).toBe(list.length);
    expect(facts.examples.identical).toBe(same);
  });
  test("the strict suites keep their misses in the denominator", () => {
    for (const r of [facts.strict.webgpu, facts.strict.webgl]) expect(r.pass + r.outside.length).toBe(r.total);
  });
});

describe("guard figure", () => {
  const bytes = compile();
  const run = (at: number) => {
    const storage = new Float64Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    let fallbacks = 0;
    const engine = instantiateNumericKernel(bytes, {
      fallback(x: Float64Array, y: Float64Array, dt: number) {
        fallbacks++;
        for (let i = 0; i < x.length; i++) x[i]! += y[i]! * dt;
      },
    } as never) as unknown as { run(...a: unknown[]): void; diagnostics: { wasmCalls: number; lastGuardFailure: string | null } };
    engine.run(storage.subarray(at, at + 4), storage.subarray(0, 4), 1);
    return { storage: [...storage], fallbacks, ...engine.diagnostics };
  };
  test("overlapping windows trip the alias guard and run the original once", () => {
    const r = run(1);
    expect(r.storage.slice(0, 5)).toEqual([1, 3, 6, 10, 15]);
    expect(r).toMatchObject({ fallbacks: 1, wasmCalls: 0, lastGuardFailure: "KERNEL_ARRAY_ALIAS" });
  });
  test("separate windows run the Wasm", () => {
    const r = run(5);
    expect(r.storage.slice(4, 10)).toEqual([5, 7, 9, 11, 13, 10]);
    expect(r).toMatchObject({ fallbacks: 0, wasmCalls: 1 });
  });
});

describe("markup helpers", () => {
  test("escape before they format", () => {
    expect(title("A <b> *phrase*.")).toBe('A &lt;b&gt; <em class="g">phrase</em>.');
    expect(copy("`--flag` and [x](/y)")).toBe('<code>--flag</code> and <a class="txt" href="/y">x</a>');
  });
});
