/**
 * Builds the live pages behind /examples/: each example exactly as Three.js r186 publishes it, and the same
 * page after `f3d build` with its automatic defaults. The site build links web/live/ into out/live/.
 *
 *   bun src/live.ts [slug ...]      # builds what is missing; move a build and its report aside to build it again
 *
 * Studio pages come from tools/ingest/application_command.mjs, the program `f3d build` runs, and are
 * self-contained folders. Stock pages need the files each example fetches from the pinned checkout: every
 * example runs once in Chrome from live/three/, and each file it asks for is copied there from the checkout
 * the first time, at the same path. Each Studio page then runs once too. Anything either page fails to load
 * or throws is written to src/data/live.json, and the viewer keeps the stills for that example.
 */
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, normalize, relative, resolve, sep } from "node:path";
import { chromium, type Browser } from "playwright-core";
import studio40 from "./data/studio40.json";

const web = resolve(import.meta.dir, "..");
const repo = resolve(web, "..");
const upstream = join(repo, "upstream/three.js");
const live = join(web, "live");
const PIN = "148ef33ecb6d2502ff796d4554abd1549c95d519";

const git = (dir: string, ...args: string[]) => spawnSync("git", ["-C", dir, ...args], { encoding: "utf8" }).stdout.trim();
if (git(upstream, "rev-parse", "HEAD") !== PIN) throw Error(`upstream/three.js is not at the r186 pin ${PIN}`);

const wanted = process.argv.slice(2);
const slugs = wanted.length ? wanted : studio40.scenes.map((s) => s.slug);
for (const slug of slugs) if (!studio40.scenes.some((s) => s.slug === slug)) throw Error(`${slug} is not one of the 40 examples`);

/**
 * Serves live/ as the site serves out/live/, so each page fetches exactly what it will in production.
 * A stock file not copied yet comes from the pinned checkout on first request; nothing else is filled in.
 */
const stockRoot = join(live, "three");
function serveLive() {
  return Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch(request) {
      const missing = new Response("missing", { status: 404 });
      const target = normalize(join(live, decodeURIComponent(new URL(request.url).pathname)));
      if (!target.startsWith(live + sep)) return missing;
      if (!existsSync(target) && target.startsWith(stockRoot + sep)) {
        const source = join(upstream, relative(stockRoot, target));
        if (existsSync(source) && statSync(source).isFile()) {
          mkdirSync(dirname(target), { recursive: true });
          copyFileSync(source, target);
        }
      }
      if (!existsSync(target) || !statSync(target).isFile()) return missing;
      return new Response(Bun.file(target));
    },
  });
}

/** Opens a page, lets it load and run, and reports what it asked for, with the bytes it took from other sites. */
async function run(browser: Browser, url: string) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const fetched = new Set<string>();
  const missing: string[] = [];
  const errors: string[] = [];
  const elsewhere: Promise<[string, number]>[] = [];
  const home = new URL(url).origin;
  page.on("response", (r) => {
    if (r.status() >= 400) return missing.push(`${r.status()} ${r.url()}`);
    fetched.add(r.url());
    // Some examples fetch models from elsewhere at run time, as they do on threejs.org.
    if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== home)
      elsewhere.push(r.request().sizes().then((s) => [r.url(), s.responseBodySize] as [string, number], () => [r.url(), 0] as [string, number]));
  });
  page.on("requestfailed", (r) => missing.push(`${r.failure()?.errorText} ${r.url()}`));
  page.on("pageerror", (e) => errors.push(String(e).slice(0, 300)));
  await page.goto(url, { waitUntil: "load", timeout: 60_000 }).catch((e) => errors.push(String(e).slice(0, 300)));
  await page.waitForLoadState("networkidle", { timeout: 30_000 }).catch(() => {});
  await page.waitForTimeout(4000);
  const drew = await page.evaluate(() => !!document.querySelector("canvas")).catch(() => false);
  const external = new Map(await Promise.all(elsewhere));
  await page.close();
  return { fetched: [...fetched], missing, errors, drew, external };
}

/**
 * `bytes` is what each page downloads: studio and stock from this site, elsewhere from other sites, both pages
 * together. `steer` says the example has camera controls a drag works (orbit-style or first-person).
 */
type Entry = {
  route: "ours" | "theirs";
  studio: string;
  stock: string;
  steer: boolean;
  bytes: { studio: number; stock: number; elsewhere: number };
  problems: string[];
};
const manifestPath = join(web, "src/data/live.json");
const previous = existsSync(manifestPath) ? (JSON.parse(readFileSync(manifestPath, "utf8")) as { scenes: Record<string, Entry> }).scenes : {};
const scenes: Record<string, Entry> = { ...previous };

/* ---------- Studio: one f3d build per example ---------- */
// The report is written last, so a build without one did not finish.
mkdirSync(join(live, "studio"), { recursive: true });
for (const slug of slugs) {
  const out = join(live, "studio", slug);
  const report = `${out}.f3d-report.json`;
  if (existsSync(report)) continue;
  delete scenes[slug];
  if (existsSync(out)) {
    console.error(`${slug}: ${out} has no build report, so the build did not finish. Move it aside to build again.`);
    continue;
  }
  const built = spawnSync("node", [join(repo, "tools/ingest/application_command.mjs"), "build", "json", join(upstream, "examples", `${slug}.html`), "--out", out], { encoding: "utf8" });
  if (built.status !== 0) {
    console.error(`${slug}: f3d build failed\n${built.stderr.slice(-1500)}`);
    continue;
  }
  // In json mode the build report comes on stdout.
  writeFileSync(report, built.stdout);
  console.log(`${slug}: built`);
}

/* ---------- Both pages in Chrome, from the folder that ships ---------- */
mkdirSync(stockRoot, { recursive: true });
copyFileSync(join(upstream, "LICENSE"), join(stockRoot, "LICENSE"));
/** Bytes of the files under `under` that a page took from the local server, each file once whatever its query. */
const downloaded = (fetched: string[], origin: string, under: string) => {
  const paths = new Set<string>();
  for (const url of fetched) {
    const u = new URL(url);
    if (u.protocol === "http:" && u.origin === origin && u.pathname.startsWith(under)) paths.add(decodeURIComponent(u.pathname));
  }
  return [...paths].reduce((n, path) => n + statSync(join(live, path)).size, 0);
};

const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"] });
const server = serveLive();
const origin = server.url.origin;
try {
  for (const slug of slugs) {
    const report = join(live, "studio", `${slug}.f3d-report.json`);
    if (!existsSync(report)) continue;
    const problems: string[] = [];

    const stockPage = `three/examples/${slug}.html`;
    const stock = await run(browser, server.url.href + stockPage);
    for (const m of stock.missing) problems.push(`stock: ${m}`);
    for (const e of stock.errors) problems.push(`stock: ${e}`);
    if (!stock.drew) problems.push("stock: no canvas");

    const studioPage = `studio/${slug}/${slug}.html`;
    const studio = await run(browser, server.url.href + studioPage);
    for (const m of studio.missing) problems.push(`studio: ${m}`);
    for (const e of studio.errors) problems.push(`studio: ${e}`);
    if (!studio.drew) problems.push("studio: no canvas");
    for (const url of studio.fetched) {
      const u = new URL(url);
      if (u.protocol === "http:" && u.origin === origin && !u.pathname.startsWith(`/studio/${slug}/`)) problems.push(`studio: reaches outside its folder for ${u.pathname}`);
    }

    const source = readFileSync(join(upstream, "examples", `${slug}.html`), "utf8");
    const routed = JSON.parse(readFileSync(report, "utf8")).application?.renderer_route?.routed === true;
    scenes[slug] = {
      route: routed ? "ours" : "theirs",
      studio: `/live/${studioPage}`,
      stock: `/live/${stockPage}`,
      steer: /\b(?:Orbit|Map|Trackball|Arcball|FirstPerson)Controls\b/.test(source),
      bytes: {
        studio: downloaded(studio.fetched, origin, `/studio/${slug}/`),
        stock: downloaded(stock.fetched, origin, "/three/"),
        // Both pages ask other sites for the same files, which the browser fetches once.
        elsewhere: [...new Map([...stock.external, ...studio.external]).values()].reduce((a, b) => a + b, 0),
      },
      problems,
    };
    console.log(`${slug}: ${routed ? "FrankenThreeD renderer" : "Three.js renderer"}, ${problems.length ? problems.join(" | ") : "loads cleanly"}`);
  }
} finally {
  await browser.close();
  server.stop(true);
}

// When and where this run checked the pages. A Studio folder keeps the build it was given until moved aside, so
// this dates the check, not the builds.
const head = git(repo, "rev-parse", "HEAD");
const dirty = git(repo, "status", "--porcelain", "--", "tools", "crates").split("\n").filter(Boolean).length;
const checked = { commit: head, uncommitted: dirty, date: new Date().toISOString().slice(0, 10), three: `r186 at ${PIN}` };
writeFileSync(manifestPath, `${JSON.stringify({ checked, scenes }, null, 1)}\n`);
console.log(`live.json: ${Object.keys(scenes).length} examples, ${Object.values(scenes).filter((s) => !s.problems.length).length} load cleanly`);
