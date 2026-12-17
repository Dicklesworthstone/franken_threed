/**
 * Turns the recorded evidence into the data the page shows, so that no figure is typed by hand.
 *
 *   bun src/facts.ts
 *
 * ../evidence is not in git. What the page needs from it is written to src/data/facts.json, which is.
 */
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const web = resolve(import.meta.dir, "..");
const repo = resolve(web, "..");
const evidence = join(repo, "evidence");
const json = (path: string) => JSON.parse(readFileSync(join(evidence, path), "utf8"));

/* ---------- Official examples on the new renderer ---------- */
const round = (n: number) => Math.round(n * 1000) / 1000;
const runs = readdirSync(join(evidence, "flagships"))
  .filter((f) => f.endsWith(".json"))
  .map((f) => json(`flagships/${f}`));
const examples = runs
  .map((r) => ({ name: r.tag as string, mean: round(r.diff.mae), max: r.diff.maxChannelDiff as number }))
  .sort((a, b) => a.mean - b.mean || a.name.localeCompare(b.name));
const clean = runs.filter(
  (r) =>
    r.candidate.ok &&
    r.diff.comparable &&
    r.candidate.webglContextCalls === 0 &&
    !r.candidate.gpuErrors.length &&
    !r.candidate.scopedGpuErrors.length &&
    !r.candidate.pageErrors.length,
).length;

/* ---------- Scenarios against the strict limit ---------- */
function strict(file: string) {
  const text = readFileSync(join(evidence, file), "utf8");
  const [, pass, total] = text.match(/(\d+)\/(\d+) scenarios within budget/)!;
  const lines = text.split("\n").filter((l) => l.startsWith("{")).map((l) => JSON.parse(l));
  return {
    pass: Number(pass),
    total: Number(total),
    outside: lines.filter((l) => l.status !== "pass").map((l) => ({ name: l.scenario, status: l.status, share: l.mismatched ?? null })),
  };
}

/* ---------- Speed, including the results that go against us ---------- */
const cubes = json("jmpe/results.json");
const h2 = readFileSync(join(evidence, "03.8/h2_metal3_analysis.md"), "utf8");

const facts = {
  examples: {
    total: examples.length,
    unique: new Set(examples.map((e) => e.name)).size,
    clean,
    routed: runs.filter((r) => r.build.routed).length,
    identical: examples.filter((e) => e.max === 0).length,
    underOne: examples.filter((e) => e.mean < 1).length,
    agents: [...new Set(runs.map((r) => (r.candidate.userAgent.match(/Chrome\/\d+/) ?? ["?"])[0]))],
    list: examples,
  },
  strict: { webgpu: strict("parity_metal3_webgpu_strict.log"), webgl: strict("parity_metal3_webgl_strict.log") },
  cubes: {
    host: cubes.host,
    scene: cubes.scene.split(",")[0],
    size: cubes.results.jmNative.size,
    stock: cubes.results.jmNative.A.median,
    studio: cubes.results.jmNative.B.median,
    ratio: cubes.results.jmNative.pairedRatioAndBootstrap95,
  },
  h2: h2.split("\n").filter((l) => /geomean|geometric|0\.98|verdict|BelowTarget|95/i.test(l)).slice(0, 12),
};
mkdirSync(join(web, "src/data"), { recursive: true });
writeFileSync(join(web, "src/data/facts.json"), JSON.stringify(facts, null, 1) + "\n");
const { list, ...summary } = facts.examples;
console.log(JSON.stringify({ ...facts, examples: summary, worst: list.slice(-8) }, null, 1));
