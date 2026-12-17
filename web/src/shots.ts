/**
 * Photographs both versions of every live scene from the same camera, for the comparisons on the page.
 *
 *   bun src/shots.ts [scene/version ...]     # after bun src/scenes.ts
 *
 * Waits on frames drawn, never on the clock: Studio's room lighting converges over rendered frames.
 * PNGs stay beside the build in .scenes/; the page's WebP files go to media/scenes/.
 */
import { $ } from "bun";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, normalize, resolve, sep } from "node:path";
import { chromium, type Browser } from "playwright-core";
import manifest from "../scenes/manifest.json";

const web = resolve(import.meta.dir, "..");
const root = join(web, ".scenes", manifest.build);
const raw = join(root, "shots");
const media = join(web, "media/scenes");
mkdirSync(raw, { recursive: true });
mkdirSync(media, { recursive: true });

const server = Bun.serve({
  port: 0,
  hostname: "127.0.0.1",
  fetch(request) {
    const path = decodeURIComponent(new URL(request.url).pathname).replace(/^\/scenes\//, "/");
    const file = normalize(join(root, path));
    if (!file.startsWith(root + sep) || !existsSync(file) || !statSync(file).isFile()) return new Response("Not found", { status: 404 });
    return new Response(Bun.file(file));
  },
});

const VIEWS: Record<string, number> = { "high-street": 4, "winter-baths": 4 };
const FRAMES = 260;
const SIZES = { wide: [1920, 1080], tall: [900, 1200] } as const;
const FLAT = 0.02;
const wanted = process.argv.slice(2);

/** How much a picture varies: 0 for a single flat colour. */
const spread = async (png: string) => Number(await $`magick ${png} -format ${"%[fx:standard_deviation]"} info:`.text());

interface Result {
  scene: string;
  version: string;
  shape: string;
  contexts: string[];
  right: boolean;
  problems: string[];
  files: string[];
}

async function shoot(browser: Browser, scene: string, version: "stock" | "studio", shape: keyof typeof SIZES): Promise<Result> {
  const [width, height] = SIZES[shape];
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const problems: string[] = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text().slice(0, 240)));
  page.on("pageerror", (e) => problems.push(String(e).slice(0, 240)));
  page.on("response", (r) => r.status() >= 400 && problems.push(`${r.status()} ${new URL(r.url()).pathname}`));
  await page.addInitScript(() => {
    const contexts: string[] = ((window as any).__contexts = []);
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
      const context = (original as any).call(this, kind, ...rest);
      if (context && kind !== "2d" && !contexts.includes(kind)) contexts.push(kind);
      return context;
    } as typeof original;
  });
  await page.goto(`${server.url}scenes/${scene}/${version}.html`, { waitUntil: "load" });
  await page.waitForFunction(() => (window as any).__contexts.length > 0 && !!document.querySelector("body > canvas"), null, { timeout: 90_000 });
  const frames = (n: number) =>
    page.evaluate(
      (count) =>
        new Promise<void>((done) => {
          const tick = () => (count-- > 0 ? requestAnimationFrame(tick) : done());
          requestAnimationFrame(tick);
        }),
      n,
    );
  // Pipelines compile after the canvas exists, so count frames only once something has been drawn.
  const probe = join(raw, `probe-${scene}-${version}-${shape}.png`);
  let drawn = false;
  for (let i = 0; i < 60 && !drawn; i++) {
    await frames(30);
    await page.screenshot({ path: probe });
    drawn = (await spread(probe)) > FLAT;
  }
  if (!drawn) throw Error(`${scene} ${version} ${shape}: nothing was drawn`);
  const files: string[] = [];
  for (let view = 0; view < VIEWS[scene]!; view++) {
    if (view) await page.keyboard.press("ArrowRight");
    await frames(FRAMES);
    const name = `${scene}-${view + 1}-${version}-${shape}`;
    const png = join(raw, `${name}.png`);
    const webp = join(media, `${name}.webp`);
    await page.screenshot({ path: png });
    if ((await spread(png)) < FLAT) throw Error(`${name} is blank`);
    await $`cwebp -quiet -q 80 -m 6 -sharp_yuv ${png} -o ${webp}`;
    files.push(`${name} ${Math.round(statSync(webp).size / 1024)} KB`);
  }
  const contexts = await page.evaluate(() => (window as any).__contexts as string[]);
  await page.close();
  const right = version === "studio" ? contexts.includes("webgpu") : contexts.every((c) => c.startsWith("webgl"));
  return { scene, version, shape, contexts, right, problems, files };
}

/** One GPU: the two scenes side by side, each scene's own pages in turn. */
async function shootScene(browser: Browser, scene: string) {
  const all: Result[] = [];
  for (const shape of ["wide", "tall"] as const)
    for (const version of ["stock", "studio"] as const)
      if (!wanted.length || wanted.includes(`${scene}/${version}`)) all.push(await shoot(browser, scene, version, shape));
  return all;
}

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"],
});
let results: Result[];
try {
  results = (await Promise.all(Object.keys(VIEWS).map((scene) => shootScene(browser, scene)))).flat();
} finally {
  await browser.close();
  await server.stop(true);
}
const log = join(raw, "results.json");
const key = (r: Result) => `${r.scene} ${r.version} ${r.shape}`;
const kept = existsSync(log) ? (JSON.parse(readFileSync(log, "utf8")) as Result[]).filter((r) => !results.some((n) => key(n) === key(r))) : [];
writeFileSync(log, JSON.stringify([...kept, ...results], null, 2) + "\n");
for (const r of results) console.log(`${key(r)}: ${r.contexts} ${r.files.map((f) => f.split(" ").slice(1).join(" ")).join(", ")}${r.problems.length ? `\n  ${r.problems.join("\n  ")}` : ""}`);
const wrong = results.filter((r) => !r.right);
if (wrong.length) {
  console.error(`The wrong renderer drew: ${wrong.map((r) => `${r.scene} ${r.version} (${r.contexts})`).join(", ")}`);
  process.exit(1);
}
