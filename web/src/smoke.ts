/**
 * Drives the built site in Chrome on a desktop and a phone viewport: every figure must start, the
 * interactive ones must answer, nothing may scroll sideways, and the console must stay clean. With
 * --live it also runs both scenes in the hero and opens the packed files straight from disk.
 *
 *   bun src/smoke.ts [--live] [--shots]      # after bun run build
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";
import { serve } from "./serve";

const web = resolve(import.meta.dir, "..");
const shots = join(web, ".preview");
const live = process.argv.includes("--live");
const capture = process.argv.includes("--shots");
mkdirSync(shots, { recursive: true });
const server = serve(0);
// BASE=https://frankenthreed.com/ checks the deployed site instead, identifying itself as the repository asks.
const url = process.env.BASE ?? server.url.href;
const userAgent = process.env.BASE ? "OpenAI File Downloader, XaiImageApiFetch/1.0" : undefined;
const failures: string[] = [];
const fail = (s: string) => failures.push(s);

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu"],
});

async function visit(name: string, viewport: { width: number; height: number }, mobile: boolean) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: mobile ? 2 : 1, isMobile: mobile, hasTouch: mobile, userAgent });
  const page = await context.newPage();
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
  await page.goto(url, { waitUntil: "load" });

  // Scroll through so every figure mounts and every entrance plays.
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < height; y += viewport.height * 0.8) {
    await page.evaluate((top) => scrollTo(0, top), y);
    await page.waitForTimeout(60);
  }
  await page.waitForFunction(() => [...document.querySelectorAll("[data-fig]")].every((f) => !(f as HTMLElement).dataset.fig || "ready" in (f as HTMLElement).dataset || ["source", "terminal", "bytes"].includes((f as HTMLElement).dataset.fig!)), null, { timeout: 15_000 }).catch(() => fail(`${name}: not every figure started`));

  const wide = await page.evaluate(() => {
    const out: string[] = [];
    const limit = document.documentElement.clientWidth;
    for (const el of document.querySelectorAll("body *")) {
      const box = el.getBoundingClientRect();
      if (box.width && box.right > limit + 1 && !el.closest(".scroll, pre, .seg, .ex-grid, .all, .live, details:not([open])")) out.push(`${el.tagName.toLowerCase()}.${(el as HTMLElement).className}`);
    }
    return { scroll: document.documentElement.scrollWidth > limit, out: out.slice(0, 6) };
  });
  if (wide.scroll || wide.out.length) fail(`${name}: wider than the screen: ${wide.out.join(", ")}`);

  await checkFigures(page, name);
  if (capture) {
    await page.evaluate(() => scrollTo(0, 0));
    await page.waitForTimeout(300);
    await page.screenshot({ path: join(shots, `${name}-top.png`) });
    if (mobile) {
      await page.locator(".menu summary").click();
      await page.screenshot({ path: join(shots, `${name}-menu.png`) });
      await page.keyboard.press("Escape");
      if (await page.locator(".menu[open]").count()) fail(`${name}: Escape left the menu open`);
    }
    // Chrome tiles tall full-page captures badly under phone emulation, so take the phone a screen at a time.
    if (!mobile) await page.screenshot({ path: join(shots, `${name}-full.png`), fullPage: true });
    else
      for (let y = 0, i = 0; y < height; y += viewport.height - 60, i++) {
        await page.evaluate((top) => scrollTo(0, top), y);
        await page.waitForTimeout(250);
        await page.screenshot({ path: join(shots, `${name}-${String(i).padStart(2, "0")}.png`) });
      }
  }
  if (live && !mobile) await runLive(page, name);
  await rustFigures(page, name);
  if (errors.length) fail(`${name}: console: ${errors.slice(0, 4).join(" | ")}`);
  await context.close();
}

async function checkFigures(page: Page, name: string) {
  // Relight: step through the cached spotlight sequence, then switch to depth rejection.
  const studio = page.locator("#fig-rendering");
  for (const [frame, count] of [3, 0, 2, 1].entries()) {
    await studio.locator('[data-seg="frame"] button').nth(frame).click();
    const redraws = await studio.locator("[data-frame]:visible text").filter({ hasText: "REDRAW" }).count();
    if (redraws !== count || !(await studio.locator(`[data-caption="${frame}"]`).isVisible()))
      fail(`${name}: shadow step ${frame} shows ${redraws} redraws`);
  }
  for (const [topic, nameOfControl] of [["water", "glance"], ["lens", "angle"], ["motion", "history"]] as const) {
    await studio.locator(`button[data-v="${topic}"]`).click();
    const group = studio.locator(`[data-seg="${nameOfControl}"]`);
    for (const step of [0, 1, 2, 3]) {
      const button = group.locator("button").nth(step);
      if (step === 1) await button.press("Space");
      else await button.click();
      const art = studio.locator(`[data-study="${nameOfControl}"]:visible`);
      const legend = studio.locator(`[data-legend="${nameOfControl}"]:visible`);
      if (topic === "motion" && (await art.locator("text").nth(1).textContent()) !== ["100%", "100%", "50%", "0%"][step])
        fail(`${name}: unexpected history weight at step ${step}`);
      if (await art.getAttribute("data-step") !== String(step) || await legend.getAttribute("data-step") !== String(step)
        || await button.getAttribute("aria-pressed") !== "true") fail(`${name}: ${topic} step ${step} out of sync`);
    }
  }
  await studio.locator('button[data-v="motion"]').click();
  if (!(await studio.locator('[data-topic="motion"]').isVisible()) || await studio.locator('[data-topic="shadows"]').isVisible())
    fail(`${name}: the motion diagram did not replace the shadows`);
  await studio.locator('button[data-v="shadows"]').click();
  await studio.locator('[data-seg="frame"] button[data-v="2"]').click();

  // Both sliders must drive the illustration and the numerical readout.
  const highlights = page.locator("#fig-highlights");
  const floor = highlights.locator("#floor-finish");
  for (const [key, count] of [["End", 3], ["Home", 1]] as const) {
    await floor.press(key);
    const opacity = Number(await highlights.locator("[data-reflection]").getAttribute("opacity"));
    if (await highlights.locator("[data-resolution].lit").count() !== count + 1 ||
        await highlights.locator("[data-levels]").textContent() !== `${count} of 3 filters` ||
        (key === "End" ? opacity > 0.01 : opacity < 0.75)) fail(`${name}: floor finish at ${key}`);
  }
  await floor.fill("0.1");
  await highlights.locator('button[data-v="metal"]').press("Space");
  const tilt = highlights.locator("#rim-tilt");
  for (const [key, kept] of [["End", 0], ["Home", 1]] as const) {
    await tilt.press(key);
    if (await highlights.locator("[data-glint]").getAttribute("opacity") !== String(kept) ||
        await highlights.locator("[data-reflected]").textContent() !== `${kept * 100}%`)
      fail(`${name}: rim visibility at ${key}`);
  }
  await tilt.fill("1.5");
  await highlights.locator('button[data-v="hdr"]').click();
  if (!(await highlights.locator(".hl-hdr").isVisible()) || await tilt.isVisible() ||
      (await highlights.locator(".glint-bar b:visible").allTextContents()).join("/") !== "9,992/16,384/9,992/65,504")
    fail(`${name}: HDR comparison out of sync`);
  await highlights.locator('button[data-v="floor"]').click();

  // Verify the readouts against the actual decoded images at every size.
  const cutouts = page.locator("#fig-coverage");
  for (const size of [64, 32, 16, 8]) {
    await cutouts.locator(`button[data-v="${size}"]`).click();
    const matches = await cutouts.locator(".leaf:visible").evaluateAll(async (tiles, size) => {
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) throw Error("Could not read the fern masks");
      for (const tile of tiles) {
        if (tile.hasAttribute("data-size") && tile.getAttribute("data-size") !== String(size)) return false;
        const image = tile.querySelector("img");
        if (!image) return false;
        await image.decode();
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        ctx.drawImage(image, 0, 0);
        const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
        let visible = 0;
        for (let i = 3; i < data.length; i += 4) if (data[i]) visible++;
        const fraction = visible / (canvas.width * canvas.height);
        if (tile.querySelector("b")?.textContent !== (100 * fraction).toFixed(2) + "%") return false;
      }
      return tiles.length === 3;
    }, size);
    if (!matches) fail(`${name}: cutout readout at ${size} does not match the masks`);
  }
  await cutouts.locator('button[data-v="32"]').click();

  // The guard: overlapping windows fall back, separate ones run the Wasm.
  const guard = page.locator("#fig-guard");
  await guard.scrollIntoViewIfNeeded();
  const slider = guard.locator("[data-at]");
  await slider.fill("1");
  const overlap = await guard.getAttribute("data-path");
  const after = await guard.locator("[data-after] span").allTextContents();
  await slider.fill("5");
  const apart = await guard.getAttribute("data-path");
  if (overlap !== "fallback" || after.slice(0, 5).join() !== "1,3,6,10,15") fail(`${name}: guard overlap gave ${overlap} ${after}`);
  if (apart !== "wasm") fail(`${name}: guard with separate windows gave ${apart}`);

  // Routing: a refusal beats a look fallback.
  const route = page.locator("#fig-route");
  await route.locator('label:has([data-rule="hud"])').click();
  const hud = await route.locator("[data-reason]").textContent();
  await route.locator('label:has([data-rule="context"])').click();
  const kept = await route.locator("[data-renderer]").textContent();
  if (!hud?.includes("manual-composition") || kept !== "Your original renderer") fail(`${name}: routing gave ${hud} / ${kept}`);

  // The examples answer a tap.
  const grid = page.locator("[data-grid] i").last();
  await grid.scrollIntoViewIfNeeded();
  await grid.click();
  const read = await page.locator(".ex-name").textContent();
  if (read !== "webgl_mesh_batch") fail(`${name}: the last example reads ${read}`);

  // The comparison swaps views together.
  await page.locator('[data-seg="view"] button').nth(2).click();
  await page.waitForFunction(() => !document.querySelector(".stage")!.classList.contains("loading"));
  const srcs = await page.locator(".stage img").evaluateAll((imgs) => imgs.map((i) => (i as HTMLImageElement).currentSrc));
  if (!srcs.every((s) => s.includes("-3-"))) fail(`${name}: the view buttons left ${srcs}`);
  await page.locator('[data-seg="view"] button').first().click();
}

async function runLive(page: Page, name: string) {
  await page.evaluate(() => scrollTo(0, 0));
  await page.locator("[data-live]").click();
  await page.waitForFunction(() => document.querySelector(".stage")!.classList.contains("is-live"), null, { timeout: 60_000 }).catch(() => fail(`${name}: live never started`));
  await page.waitForTimeout(6000);
  await page.screenshot({ path: join(shots, `${name}-live.png`) });
  const said = await page.locator("[data-status]").textContent();
  if (!said?.startsWith("Live")) fail(`${name}: live status says ${said}`);
}

/** Both Rust figures must start, run frames, and still agree with Three.js. */
async function rustFigures(page: Page, name: string) {
  for (const id of ["cubes", "graph"]) {
    await page.evaluate((id) => document.getElementById(`fig-${id}`)!.scrollIntoView({ block: "center" }), id);
    const box = `#fig-${id} .rs`;
    const ran = await page
      .waitForFunction((box) => document.querySelector<HTMLElement>(box)?.dataset.same !== undefined, box, { timeout: 60_000 })
      .then(() => true)
      .catch(() => false);
    if (!ran) {
      fail(`${name}: the ${id} figure never ran a frame`);
      continue;
    }
    await page.waitForTimeout(1500);
    const same = await page.locator(box).getAttribute("data-same");
    if (same !== "true") fail(`${name}: the ${id} figure says Rust and Three.js differ`);
  }
}

/** The examples page: the viewer opens on the linked example, steps, switches modes and filters the cards. */
async function examples(name: string, viewport: { width: number; height: number }, mobile: boolean) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: mobile ? 2 : 1, isMobile: mobile, hasTouch: mobile, userAgent });
  const page = await context.newPage();
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && errors.push(`${r.status()} ${r.url()}`));
  await page.goto(new URL("examples/#webgl_shadowmap", url).href, { waitUntil: "load" });
  const title = () => page.locator("#viewer-title").textContent();
  await page.waitForFunction(() => "ready" in document.querySelector<HTMLElement>('[data-fig="gallery"]')!.dataset, null, { timeout: 15_000 }).catch(() => fail(`${name} examples: the viewer never started`));
  if ((await title()) !== "Shadows in WebGL") fail(`${name} examples: #webgl_shadowmap opened ${await title()}`);

  const first = await page.locator("[data-count]").textContent();
  await page.locator('[data-step="1"]').click();
  if ((await page.locator("[data-count]").textContent()) === first) fail(`${name} examples: Next did not move`);
  for (const mode of ["pair", "flip", "wipe"]) {
    await page.locator(`[data-seg="mode"] [data-v="${mode}"]`).click();
    if ((await page.locator(".xstage").getAttribute("data-mode")) !== mode) fail(`${name} examples: ${mode} did not take`);
  }
  await page.locator("[data-expand]").click();
  await page.keyboard.press("Escape");
  if (await page.evaluate(() => document.body.classList.contains("expanded"))) fail(`${name} examples: Escape left full screen open`);

  // Live: a desktop starts both pages by itself, a phone on the button. Both frames must draw, and a drag must reach both.
  await page.evaluate(() => document.getElementById("viewer")!.scrollIntoView());
  // Sponza fetches about 56 MB from GitHub, so it waits for Run live instead of loading as the viewer steps onto it.
  if ((await title()) === "Sponza atrium" && (await page.locator(".xstage .live iframe").count())) fail(`${name} examples: Sponza loaded live without being asked`);
  await page.locator('[data-step="1"]').click();
  if (mobile) await page.locator("[data-live]").click();
  const liveOk = await page
    .waitForFunction(() => document.querySelector(".xstage")!.classList.contains("is-live"), null, { timeout: 90_000 })
    .then(() => true)
    .catch(() => false);
  if (!liveOk) fail(`${name} examples: live never started (${await page.locator("[data-status]").textContent()})`);
  else {
    await page.waitForTimeout(3000);
    const drawn = await page.locator(".xstage .live iframe").evaluateAll((frames) =>
      frames.map((f) => {
        const w = (f as HTMLIFrameElement).contentWindow as Window & { relayed?: number };
        w.relayed = 0;
        w.addEventListener("pointerdown", () => w.relayed!++, true);
        w.addEventListener("pointerup", () => w.relayed!++, true);
        return !!w.document.querySelector("canvas");
      }),
    );
    if (drawn.length !== 2 || !drawn.every(Boolean)) fail(`${name} examples: live frames ${JSON.stringify(drawn)}`);
    await page.locator(".xstage").evaluate((el) => el.scrollIntoView({ block: "center", behavior: "instant" }));
    await page.waitForTimeout(300);
    const box = (await page.locator(".xstage").boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.25, box.y + box.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.45, { steps: 8 });
    await page.mouse.up();
    const relayed = await page.locator(".xstage .live iframe").evaluateAll((frames) => frames.map((f) => ((f as HTMLIFrameElement).contentWindow as Window & { relayed?: number }).relayed));
    if (!relayed.every((n) => n === 2)) fail(`${name} examples: the drag reached the frames ${JSON.stringify(relayed)} times`);
    if (capture) await page.screenshot({ path: join(shots, `${name}-examples-live.png`) });
    await page.locator("[data-live]").click();
    if (await page.locator(".xstage .live iframe").count()) fail(`${name} examples: Stop live left frames running`);
  }

  await page.locator("#all").scrollIntoViewIfNeeded();
  await page.waitForFunction(() => "ready" in document.querySelector<HTMLElement>("#all [data-fig]")!.dataset, null, { timeout: 15_000 }).catch(() => fail(`${name} examples: the cards never started`));
  await page.locator('[data-seg="show"] [data-v="theirs"]').click();
  const shown = await page.locator(".xgrid .xcard:not([hidden])").count();
  const theirs = await page.locator('.xgrid .xcard[data-ours="false"]').count();
  if (!shown || shown !== theirs) fail(`${name} examples: the filter shows ${shown} of ${theirs}`);

  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y < height; y += viewport.height * 0.8) await page.evaluate((top) => scrollTo(0, top), y);
  const wide = await page.evaluate(() => {
    const limit = document.documentElement.clientWidth;
    const out = [...document.querySelectorAll("body *")].filter((el) => el.getBoundingClientRect().right > limit + 1 && !el.closest(".film, details:not([open])"));
    return { scroll: document.documentElement.scrollWidth > limit, out: out.slice(0, 6).map((el) => `${el.tagName.toLowerCase()}.${(el as HTMLElement).className}`) };
  });
  if (wide.scroll || wide.out.length) fail(`${name} examples: wider than the screen: ${wide.out.join(", ")}`);
  if (capture) await page.screenshot({ path: join(shots, `${name}-examples.png`) });
  if (errors.length) fail(`${name} examples: console: ${errors.slice(0, 4).join(" | ")}`);
  await context.close();
}

/** The packed files must start from disk and ask the network for nothing. */
async function fromDisk(id: string) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const requests: string[] = [];
  const errors: string[] = [];
  page.on("request", (r) => !/^(file|blob|data):/.test(r.url()) && requests.push(r.url()));
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`file://${join(web, "out/scenes", id, "studio.html")}`);
  const drew = await page
    .waitForFunction(() => !!document.querySelector("canvas"), null, { timeout: 60_000 })
    .then(() => page.waitForTimeout(5000))
    .then(() => true)
    .catch(() => false);
  if (capture) await page.screenshot({ path: join(shots, `disk-${id}.png`) });
  await page.close();
  if (!drew || errors.length) fail(`${id} from disk: ${drew ? errors.join(" | ") : "no canvas"}`);
  if (requests.length) fail(`${id} from disk asked the network for ${requests.slice(0, 3).join(", ")}`);
  return { id, drew, requests: requests.length };
}

try {
  await visit("desktop", { width: 1440, height: 900 }, false);
  await visit("phone", { width: 390, height: 844 }, true);
  await examples("desktop", { width: 1440, height: 900 }, false);
  await examples("phone", { width: 390, height: 844 }, true);
  if (live) for (const id of ["high-street", "winter-baths"]) console.log(await fromDisk(id));
} finally {
  await browser.close();
  await server.stop(true);
}
if (failures.length) {
  console.error(failures.map((f) => `  ✗ ${f}`).join("\n"));
  process.exit(1);
}
console.log(`smoke: desktop and phone pass on both pages${live ? ", live scenes and files from disk too" : ""}`);
