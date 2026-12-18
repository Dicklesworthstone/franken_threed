/**
 * Builds the live pages behind /examples/: each example exactly as Three.js r186 publishes it, and the same
 * page after `f3d build` with its automatic defaults. The site build links web/live/ into out/live/.
 *
 *   bun src/live.ts [slug ...]      # builds what is missing; move a folder aside to build it again
 *
 * Studio pages come from tools/ingest/application_command.mjs, the program `f3d build` runs, and are
 * self-contained folders. Stock pages need the files each example fetches from the pinned checkout, so
 * every example runs once in Chrome and the files it asked for are copied into live/three/ at the same
 * paths. Each Studio page then runs once too: anything it fails to load is written to src/data/live.json,
 * and the viewer keeps the stills for that example.
 */
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, normalize, resolve, sep } from "node:path";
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

/** Serves a folder the way the site does, so pages fetch exactly what they would in production. */
function serveDir(root: string) {
  return Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch(request) {
      const target = normalize(join(root, decodeURIComponent(new URL(request.url).pathname)));
      if (!target.startsWith(root + sep) || !existsSync(target) || !statSync(target).isFile()) return new Response("missing", { status: 404 });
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
  const elsewhere: Promise<number>[] = [];
  const home = new URL(url).origin;
  page.on("response", (r) => {
    if (r.status() >= 400) return missing.push(`${r.status()} ${r.url()}`);
    fetched.add(r.url());
    // Some examples fetch models from elsewhere at run time, as they do on threejs.org.
    if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== home)
      elsewhere.push(r.request().sizes().then((s) => s.responseBodySize, () => 0));
  });
  page.on("requestfailed", (r) => missing.push(`${r.failure()?.errorText} ${r.url()}`));
  page.on("pageerror", (e) => errors.push(String(e).slice(0, 300)));
  await page.goto(url, { waitUntil: "load", timeout: 60_000 }).catch((e) => errors.push(String(e).slice(0, 300)));
  await page.waitForLoadState("networkidle", { timeout: 30_000 }).catch(() => {});
  await page.waitForTimeout(4000);
  const drew = await page.evaluate(() => !!document.querySelector("canvas")).catch(() => false);
  const external = (await Promise.all(elsewhere)).reduce((a, b) => a + b, 0);
  await page.close();
  return { fetched: [...fetched], missing, errors, drew, external };
}

/* ---------- Studio: one f3d build per example ---------- */
mkdirSync(join(live, "studio"), { recursive: true });
for (const slug of slugs) {
  const out = join(live, "studio", slug);
  if (existsSync(out)) continue;
  const built = spawnSync("node", [join(repo,"tools/ingest/application_command.mjs"), "build", "json", join(upstream, "examples", `${slug}.html`), "--out", out], { encoding: "utf8" });
  if (built.status !== 0) {
    console.error(`${slug}: f3d build failed\n${built.stderr.slice(-1500)}`);
    continue;
  }
  // In json mode the build report comes on stdout.
  writeFileSync(`${out}.f3d-report.json`, built.stdout);
  console.log(`${slug}: built`);
}

/* ---------- Stock: copy what each example fetches, then check both sides in Chrome ---------- */
/** `bytes` is what each page downloads: studio and stock from this site, elsewhere from other sites, both pages together. */
type Entry = { route: "ours" | "theirs"; studio: string; stock: string; bytes: { studio: number; stock: number; elsewhere: number }; problems: string[] };
const manifestPath = join(web, "src/data/live.json");
const previous = existsSync(manifestPath) ? (JSON.parse(readFileSync(manifestPath, "utf8")) as { scenes: Record<string, Entry> }).scenes : {};
const scenes: Record<string, Entry> = { ...previous };

mkdirSync(join(live, "three"), { recursive: true });
copyFileSync(join(upstream, "LICENSE"), join(live, "three/LICENSE"));

const browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"] });
const upstreamServer = serveDir(upstream);
const liveServer = serveDir(live);
try {
  for (const slug of slugs) {
    const report = join(live, "studio", `${slug}.f3d-report.json`);
    if (!existsSync(report)) continue;
    const problems: string[] = [];

    const stock = await run(browser, `${upstreamServer.url.href}examples/${slug}.html`);
    let stockBytes = 0;
    for (const url of stock.fetched) {
      const u = new URL(url);
      if (u.protocol !== "http:" || u.origin !== upstreamServer.url.origin) continue;
      const path = decodeURIComponent(u.pathname).slice(1);
      const to = join(live, "three", path);
      if (!existsSync(to)) {
        mkdirSync(dirname(to), { recursive: true });
        copyFileSync(join(upstream, path), to);
      }
      stockBytes += statSync(to).size;
    }
    for (const m of stock.missing) problems.push(`stock: ${m}`);

    const page = `studio/${slug}/${slug}.html`;
    const studio = await run(browser, liveServer.url.href + page);
    for (const m of studio.missing) problems.push(`studio: ${m}`);
    let studioBytes = 0;
    for (const url of studio.fetched) {
      const u = new URL(url);
      if (u.protocol !== "http:" || u.origin !== liveServer.url.origin) continue;
      if (!u.pathname.startsWith(`/studio/${slug}/`)) problems.push(`studio: reaches outside its folder for ${u.pathname}`);
      else studioBytes += statSync(join(live, decodeURIComponent(u.pathname))).size;
    }
    for (const e of studio.errors) problems.push(`studio: ${e}`);
    if (!studio.drew) problems.push("studio: no canvas");

    const routed = JSON.parse(readFileSync(report, "utf8")).application?.renderer_route?.routed === true;
    scenes[slug] = {
      route: routed ? "ours" : "theirs",
      studio: `/live/${page}`,
      stock: `/live/three/examples/${slug}.html`,
      bytes: { studio: studioBytes, stock: stockBytes, elsewhere: stock.external + studio.external },
      problems,
    };
    console.log(`${slug}: ${routed ? "FrankenThreeD renderer" : "Three.js renderer"}, ${problems.length ? problems.join(" | ") : "loads cleanly"}`);
  }
} finally {
  await browser.close();
  upstreamServer.stop(true);
  liveServer.stop(true);
}

const head = git(repo, "rev-parse", "HEAD");
const dirty = git(repo, "status", "--porcelain", "--", "tools", "crates").split("\n").filter(Boolean).length;
writeFileSync(manifestPath, `${JSON.stringify({ built: { commit: head, uncommitted: dirty, date: new Date().toISOString().slice(0, 10), three: `r186 at ${PIN}` }, scenes }, null, 1)}\n`);
console.log(`live.json: ${Object.keys(scenes).length} examples, ${Object.values(scenes).filter((s) => !s.problems.length).length} load cleanly`);
