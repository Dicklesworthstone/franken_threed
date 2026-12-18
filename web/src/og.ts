/**
 * Renders the share cards in Chrome from one template: 1200×630 for most sites, 1200×600 for X.
 * Everything on them is the site's own: its fonts, colours, numbers and a real pair of stills.
 *
 *   bun src/og.ts            writes media/share/{home,examples}.jpg and their -x.jpg versions for X
 */
import { readFileSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import facts from "./data/facts.json";
import studio40 from "./data/studio40.json";
import { mark } from "./layout";

const root = resolve(import.meta.dir, "..");
const data = (path: string, type: string) => `data:${type};base64,${readFileSync(join(root, path)).toString("base64")}`;
const inter = data("node_modules/@fontsource-variable/inter/files/inter-latin-opsz-normal.woff2", "font/woff2");
const mono = data("node_modules/@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2", "font/woff2");

const ex = facts.examples;
const strict = facts.strict.webgpu.pass + facts.strict.webgl.pass;
const strictTotal = facts.strict.webgpu.total + facts.strict.webgl.total;

/** What changes from one card to the next; the frame, type and seam stay the same. */
type Card = { pill: string; title: string; sub: string; stats: string; stock: string; studio: string };

const home: Card = {
  pill: "WebGPU build step · Three.js r186",
  title: "Three.js, <em>rebuilt</em> for WebGPU.",
  sub: "One command moves the page you already have onto a new renderer. No source edits.",
  stats: `<div><b>${ex.routed}<small>/${ex.total}</small></b><span>examples routed</span></div>
<div><b>${strict}<small>/${strictTotal}</small></b><span>strict scenarios</span></div>
<div class="ok"><b>0<small> bits apart</small></b><span>Rust vs Three.js</span></div>`,
  stock: "media/scenes/high-street-1-stock-tall.webp",
  studio: "media/scenes/high-street-1-studio-tall.webp",
};

const n = studio40.scenes.length;
const ours = studio40.scenes.filter((s) => s.route !== "retained-materials").length;
const examples: Card = {
  pill: "Studio on the Three.js examples · r186",
  title: `${n} Three.js examples, <em>relit</em>.`,
  sub: "Each official example as published, then after <code>f3d build</code>, from the same camera.",
  stats: `<div><b>${n}</b><span>examples</span></div>
<div><b>${n + studio40.scenes.filter((s) => s.orbit).length}</b><span>viewpoints</span></div>
<div class="ok"><b>${ours}<small>/${n}</small></b><span>on our renderer</span></div>`,
  stock: "media/examples/webgl_animation_keyframes-stock.webp",
  studio: "media/examples/webgl_animation_keyframes-studio.webp",
};

function card(width: number, height: number, c: Card) {
  const stock = data(c.stock, "image/webp");
  const studio = data(c.studio, "image/webp");
  const panelW = Math.round(height * 0.74);
  return `<!doctype html><html><head><meta charset="utf-8"><style>
@font-face{font-family:Inter;src:url(${inter}) format("woff2");font-weight:100 900}
@font-face{font-family:Mono;src:url(${mono}) format("woff2");font-weight:100 800}
*{box-sizing:border-box;margin:0}
html,body{width:${width}px;height:${height}px;background:#07080b;overflow:hidden}
body{position:relative;font-family:Inter,sans-serif;color:#eef0f4;-webkit-font-smoothing:antialiased;font-feature-settings:"cv11","ss03"}
.glow{position:absolute;inset:0;background:
  radial-gradient(520px 340px at 4% 0%,rgb(255 84 112/.26),transparent 70%),
  radial-gradient(460px 300px at 52% 110%,rgb(110 164 255/.16),transparent 70%),
  radial-gradient(380px 300px at 100% 10%,rgb(255 176 86/.14),transparent 70%)}
.grid{position:absolute;inset:0;background-image:linear-gradient(rgb(255 255 255/.05) 1px,transparent 1px),linear-gradient(90deg,rgb(255 255 255/.05) 1px,transparent 1px);background-size:48px 48px;-webkit-mask-image:radial-gradient(ellipse 70% 90% at 20% 40%,#000 20%,transparent 75%)}
.copy{position:absolute;left:64px;top:${Math.round(height * 0.095)}px;bottom:${Math.round(height * 0.095)}px;width:${width - panelW - 64 - 64 - 40}px;display:flex;flex-direction:column}
.brand{display:flex;align-items:center;gap:14px;font-weight:800;font-size:27px;letter-spacing:-.03em;color:#fff}
.brand svg{width:40px;height:40px;overflow:visible;fill:none;stroke-linecap:round;stroke-linejoin:round;stroke-width:2.4}
.brand .cube{stroke:#8b92a3}.brand .x{stroke:#ff5470}.brand .y{stroke:#88e05a}.brand .z{stroke:#6ea4ff}.brand .stitch{stroke:#fff;stroke-width:1.7}
.pill{align-self:flex-start;margin-top:${Math.round(height * 0.06)}px;display:flex;align-items:center;gap:10px;padding:8px 16px 8px 12px;border:1.5px solid rgb(200 212 240/.2);border-radius:999px;background:rgb(255 255 255/.04);font:600 15px/1 Mono,monospace;letter-spacing:.12em;text-transform:uppercase;color:#c5cad6}
.pill i{width:9px;height:9px;border-radius:50%;background:#88e05a;box-shadow:0 0 12px #88e05a}
h1{margin-top:${Math.round(height * 0.04)}px;font-weight:850;font-size:${height > 610 ? 82 : 78}px;line-height:.95;letter-spacing:-.055em;color:#fff}
h1 em{font-style:normal;background:linear-gradient(95deg,#ff5470,#ff8a5b 45%,#ffc66e);-webkit-background-clip:text;background-clip:text;color:transparent}
p.sub{margin-top:${Math.round(height * 0.035)}px;font-size:23px;line-height:1.38;color:#c5cad6;letter-spacing:-.01em}
p.sub code{white-space:nowrap;font:600 .9em Mono,monospace;color:#fff;background:rgb(255 255 255/.08);padding:2px 8px;border-radius:7px}
.stats{margin-top:auto;display:flex;gap:12px}
.stats div{flex:1;padding:13px 15px 14px;border:1.5px solid rgb(200 212 240/.16);border-radius:16px;background:linear-gradient(180deg,rgb(22 26 35/.92),rgb(11 13 18/.92))}
.stats b{display:block;font-weight:850;font-size:32px;line-height:1;letter-spacing:-.04em;color:#fff}
.stats b small{font-size:.5em;font-weight:650;color:#9ba2b3;letter-spacing:0}
.stats span{display:block;margin-top:8px;font:500 12.5px/1.25 Mono,monospace;letter-spacing:.08em;text-transform:uppercase;color:#9ba2b3}
.stats .ok b{color:#88e05a}
.panel{position:absolute;right:64px;top:50%;transform:translateY(-50%);width:${panelW}px;height:${Math.round(height * 0.86)}px;border-radius:26px;overflow:hidden;border:1.5px solid rgb(200 212 240/.22);box-shadow:0 40px 90px -30px #000,0 0 90px -20px rgb(255 84 112/.45)}
.panel img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.panel .before{clip-path:inset(0 50% 0 0)}
.seam{position:absolute;top:0;bottom:0;left:50%;width:3px;transform:translateX(-1.5px);background:#fff;box-shadow:0 0 20px rgb(0 0 0/.6)}
.seam::before{content:"";position:absolute;inset:0 -9px;background:repeating-linear-gradient(180deg,transparent 0 16px,rgb(255 255 255/.95) 16px 19px,transparent 19px 30px)}
.knot{position:absolute;top:50%;left:50%;width:58px;height:58px;transform:translate(-50%,-50%);border-radius:50%;border:3px solid #fff;background:rgb(7 8 11/.75);display:grid;place-items:center}
.knot svg{width:30px;height:30px;fill:none;stroke:#fff;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round}
.tag{position:absolute;top:18px;padding:8px 12px;border-radius:10px;background:rgb(7 8 11/.72);font:600 13px/1 Mono,monospace;letter-spacing:.12em;text-transform:uppercase;color:#c5cad6}
.tag.l{left:18px}.tag.r{right:18px;color:#fff}
.tag.r::before{content:"";display:inline-block;width:8px;height:8px;margin-right:8px;border-radius:50%;background:#ff5470;vertical-align:1px}
</style></head><body><div class="glow"></div><div class="grid"></div>
<div class="copy">
<div class="brand">${mark}FrankenThreeD</div>
<div class="pill"><i></i>${c.pill}</div>
<h1>${c.title}</h1>
<p class="sub">${c.sub}</p>
<div class="stats">
${c.stats}
</div></div>
<div class="panel"><img src="${studio}" alt=""><img class="before" src="${stock}" alt=""><span class="tag l">Stock r186</span><span class="tag r">f3d build</span><span class="seam"></span><span class="knot"><svg viewBox="0 0 24 24"><path d="M9 7l-5 5 5 5M15 7l5 5-5 5"/></svg></span></div>
</body></html>`;
}

if (import.meta.main) {
  const out = join(root, "media/share");
  mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ channel: "chrome" });
  for (const [name, width, height, c] of [
    ["home.jpg", 1200, 630, home],
    ["home-x.jpg", 1200, 600, home],
    ["examples.jpg", 1200, 630, examples],
    ["examples-x.jpg", 1200, 600, examples],
  ] as const) {
    const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
    await page.setContent(card(width, height, c), { waitUntil: "load" });
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: join(out, name), type: "jpeg", quality: 92 });
    await page.close();
    console.log(`${name}: ${width}×${height}`);
  }
  await browser.close();
}
