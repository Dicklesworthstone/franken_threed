/**
 * The 40 examples page: stock Three.js r186 against the same pages after `f3d build` with Studio, and the
 * teaser for it on the front page. Captures and measurements come from src/data/studio40.json (src/studio40.ts).
 */
import data from "./data/studio40.json";
import liveData from "./data/live.json";
import { escape } from "./layout";
import { copy, icon, seg, title } from "./parts";

type Asset = (file: string) => string;
type Scene = (typeof data.scenes)[number];

/** Where each build drew from, as the build report names it. */
const ROUTES: Record<string, { short: string; long: string; ours: boolean }> = {
  "forward-studio": { short: "FrankenThreeD renderer", long: "FrankenThreeD WebGPU renderer, forward Studio pipeline", ours: true },
  "webgpu-materials": { short: "FrankenThreeD renderer", long: "FrankenThreeD WebGPU renderer, Studio materials", ours: true },
  "retained-materials": { short: "Three.js renderer + Studio", long: "The example’s own Three.js renderer, with Studio’s lighting", ours: false },
};
for (const s of data.scenes) if (!ROUTES[s.route]) throw Error(`${s.slug}: unknown route ${s.route}`);

/** Most changed first: the share of pixels that moved by a visible amount. */
const ranked = data.scenes.toSorted((a, b) => b.changed - a.changed);
const ours = data.scenes.filter((s) => ROUTES[s.route]!.ours).length;
const orbits = data.scenes.filter((s) => s.orbit).length;
const views = data.scenes.length + orbits;
const OPEN = "webgl_animation_keyframes";
const TEASER = ["webgl_animation_keyframes", "webgl_shadowmap", "webgl_loader_gltf_avif", "webgl_loader_gltf_compressed", "webgl_lightprobes_sponza", "webgpu_postprocessing_lensflare"];
const teaserScenes = TEASER.map((slug) => data.scenes.find((s) => s.slug === slug)!);
if (teaserScenes.some((s) => !s) || !data.scenes.some((s) => s.slug === OPEN)) throw Error("A featured example is missing from studio40.json");

/** The two real pages for an example (src/live.ts), when both loaded cleanly in Chrome. */
type Live = { route: string; studio: string; stock: string; steer: boolean; bytes: { studio: number; stock: number; elsewhere: number }; problems: string[] };
const lives = liveData.scenes as Record<string, Live>;
const live = (slug: string) => {
  const l = lives[slug];
  if (!l || l.problems.length) return undefined;
  const mb = Math.max(1, Math.round((l.bytes.stock + l.bytes.studio + l.bytes.elsewhere) / 1e6));
  return { stock: l.stock, studio: l.studio, steer: l.steer, mb, size: `${mb} MB` };
};
const liveCount = data.scenes.filter((s) => live(s.slug)).length;

const img = (a: Asset, slug: string, version: "stock" | "studio", small = false, orbit = false) =>
  a(`/media/examples/${slug}${orbit ? "-orbit" : ""}-${version}${small ? "-sm" : ""}.webp`);
const example = (slug: string) => `https://threejs.org/examples/#${slug}`;
const pct = (v: number) => (v >= 10 ? Math.round(v) : v.toFixed(1)).toString();

/** A card: the two captures split at the middle, scrubbed by the pointer where there is one. */
const card = (a: Asset, s: Scene, href: string) => {
  const r = ROUTES[s.route]!;
  return `<li class="xcard"${href.startsWith("#") ? ` id="${s.slug}"` : ""} data-slug="${s.slug}" data-ours="${r.ours}" data-changed="${s.changed}" data-title="${escape(s.title)}"><a href="${href}" class="xcard-link" aria-label="${escape(`${s.title}: compare stock Three.js with Studio`)}"><div class="mini xmini" style="--cut:50%"><img class="after" src="${img(a, s.slug, "studio", true)}" width="720" height="450" loading="lazy" decoding="async" alt=""><img class="before" src="${img(a, s.slug, "stock", true)}" width="720" height="450" loading="lazy" decoding="async" alt=""><span class="mini-seam" aria-hidden="true"></span><span class="mini-tag l" aria-hidden="true">Stock</span><span class="mini-tag r" aria-hidden="true">Studio</span></div><div class="xcard-body"><h3>${escape(s.title)}</h3><p class="xcard-file">${escape(s.slug)}</p><p class="xcard-meta"><span class="route${r.ours ? " ours" : ""}">${escape(r.short)}</span>${s.orbit ? `<span class="route orbit">+ orbit view</span>` : ""}</p><div class="xcard-change"><span class="meter" aria-hidden="true"><i style="width:${Math.max(2, s.changed)}%"></i></span><span class="num">${pct(s.changed)}%</span><span class="sr">of pixels changed</span></div></div></a></li>`;
};

/* ---------- The page ---------- */
const strip = () => `<ul class="strip xstrip reveal" aria-label="In numbers">
<li><a href="#all"><span class="micro">Official examples</span><b class="num">${data.scenes.length}</b><span class="meter" aria-hidden="true"><i style="width:100%"></i></span><span class="sub">From three.js r186, as published</span></a></li>
<li><a href="#viewer"><span class="micro">Viewpoints</span><b class="num">${views}</b><span class="meter" aria-hidden="true"><i style="width:100%"></i></span><span class="sub">${orbits} examples also from a second angle</span></a></li>
<li><a href="#all"><span class="micro">On our renderer</span><b class="num">${ours}<small>/${data.scenes.length}</small></b><span class="meter" aria-hidden="true"><i style="width:${(ours / data.scenes.length) * 100}%"></i></span><span class="sub">The rest keep Three.js and gain Studio light</span></a></li>
<li><a href="#method"><span class="micro">Build command</span><b class="num">1</b><span class="meter files" aria-hidden="true"><i></i></span><span class="sub"><code>f3d build</code>, default settings</span></a></li>
</ul>`;

function viewer(a: Asset) {
  const open = data.scenes.find((s) => s.slug === OPEN)!;
  const r = ROUTES[open.route]!;
  // The figure reads every address from here, so the hashes in the names stay right.
  const list = ranked.map((s) => ({
    slug: s.slug,
    title: s.title,
    route: ROUTES[s.route]!.long,
    ours: ROUTES[s.route]!.ours,
    changed: s.changed,
    href: example(s.slug),
    main: { stock: img(a, s.slug, "stock"), studio: img(a, s.slug, "studio") },
    ...(s.orbit ? { orbit: { stock: img(a, s.slug, "stock", false, true), studio: img(a, s.slug, "studio", false, true) } } : {}),
    ...(live(s.slug) ? { live: live(s.slug) } : {}),
  }));
  const openLive = live(open.slug);
  return `<figure class="xview reveal" data-fig="gallery" data-eager aria-label="Stock Three.js and Studio, one example at a time">
<header class="xview-head"><div class="xview-name"><p class="micro"><span data-count>${String(ranked.indexOf(open) + 1).padStart(2, "0")} / ${data.scenes.length}</span> · <span data-route>${escape(r.long)}</span></p><h2 class="d3" id="viewer-title" data-title>${escape(open.title)}</h2><p class="xview-links"><a class="txt xview-file" data-link href="${example(open.slug)}">${escape(open.slug)}.html${icon("out")}</a><a class="txt xview-file" data-studio href="${openLive?.studio ?? "#viewer"}" target="_blank" rel="noopener"${openLive ? "" : " hidden"}>Open the Studio build${icon("out")}</a></p></div>
<div class="xview-nav"><button type="button" class="btn sm icon" data-step="-1" aria-label="Previous example">${icon("left")}</button><button type="button" class="btn sm icon" data-step="1" aria-label="Next example">${icon("right")}</button></div></header>
<div class="stage xstage" data-mode="wipe" style="--cut:50%"><picture class="after"><img src="${img(a, open.slug, "studio")}" width="1440" height="900" alt="${escape(`${open.title} after f3d build with Studio`)}" fetchpriority="high" decoding="async"></picture><picture class="before"><img src="${img(a, open.slug, "stock")}" width="1440" height="900" alt="${escape(`${open.title} drawn by stock Three.js r186`)}" fetchpriority="high" decoding="async"></picture><div class="live" hidden></div>
<span class="side l" aria-hidden="true">Stock Three.js r186</span><span class="side r" aria-hidden="true">f3d build · Studio</span>
<div class="seam" role="slider" tabindex="0" aria-label="Seam between stock Three.js and Studio" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-valuetext="Seam in the middle"><span class="thread" aria-hidden="true"></span><span class="knot" aria-hidden="true">${icon("left")}${icon("right")}</span></div>
<button type="button" class="flip-hit" aria-label="Show the other version" hidden></button></div>
<div class="console xconsole"><div class="pick">${seg("mode", "How to compare", [["wipe", "Wipe"], ["pair", "Side by side"], ["flip", "Flip"]], "wipe")}<span data-angles ${open.orbit ? "" : "hidden"}>${seg("angle", "Viewpoint", [["main", "Main view"], ["orbit", "Orbit view"]], "main")}</span></div><div class="xconsole-go"><button type="button" class="btn sm" data-live aria-pressed="false">${icon("play")}${icon("stop")}<span>Run live</span></button><button type="button" class="btn sm" data-expand aria-pressed="false">${icon("out")}${icon("cross")}<span>Full screen</span></button></div></div>
<p class="status" role="status" data-status>Drag the seam, or press ← and → to move through all ${data.scenes.length}.</p>
<ol class="film" aria-label="All ${data.scenes.length} examples, most changed first">${ranked
    .map(
      (s) =>
        `<li><button type="button" data-pick="${s.slug}"${s.slug === OPEN ? ' aria-current="true"' : ""} aria-label="${escape(s.title)}"><img src="${img(a, s.slug, "studio", true)}" width="720" height="450" loading="lazy" decoding="async" alt=""><span>${escape(s.title)}</span></button></li>`,
    )
    .join("")}</ol>
<script type="application/json" data-scenes>${JSON.stringify(list).replaceAll("<", "\\u003c")}</script></figure>`;
}

export const examplesNav = `<a href="/">Front page</a><a href="#viewer">Viewer</a><a href="#all">All ${data.scenes.length}</a><a href="#method">Method</a>`;

// What the page says about running live follows src/data/live.json: every pair, some of them, or none.
export const examplesDescription =
  liveCount === data.scenes.length
    ? `${data.scenes.length} official Three.js r186 examples, live in your browser as published and again after f3d build with Studio, with matched captures.`
    : `${data.scenes.length} official Three.js r186 examples as published and again after f3d build with Studio, with matched captures${liveCount ? ` and ${liveCount} of them live in your browser` : ""}.`;
const liveLede =
  liveCount === data.scenes.length
    ? "Both versions of every one run live right here, under one seam, and captures from the same camera stand in while they load."
    : liveCount
      ? `${liveCount} of them run live right here, both versions under one seam, and captures from the same camera stand in while they load.`
      : "The viewer sets each pair under one seam, both captured from the same camera.";

export function examplesPage(a: Asset) {
  return `
<section class="hero xhero" aria-labelledby="hero-title"><div class="hero-bg" aria-hidden="true"></div><div class="wrap">
<div class="hero-copy"><p class="pill"><span class="pulse" aria-hidden="true"></span>Studio on the Three.js examples<span class="sep" aria-hidden="true"></span><span class="warn">r186${liveCount ? " · live" : ""}</span></p>
<h1 class="d1" id="hero-title">${title(`${words(data.scenes.length)} Three.js examples, *relit*.`)}</h1>
<div class="hero-side"><p class="lede">We took ${data.scenes.length} of the official Three.js examples and ran each one through <code>f3d build</code> with its default Studio look. ${liveLede}</p>
<div class="cta"><a class="btn go" href="#viewer">Open the viewer${icon("down")}</a><a class="btn" href="#all">See all ${data.scenes.length}</a></div></div></div>
${strip()}
</div></section>
<section class="sec xsec" id="viewer" aria-labelledby="viewer-title"><div class="wrap">${viewer(a)}</div></section>
<section class="sec" id="all" aria-labelledby="all-title"><div class="wrap"><div class="sec-head reveal"><h2 class="d3" id="all-title">${title(`All ${data.scenes.length}, *most changed first*.`)}</h2><p class="kicker">${copy(`Open any card to compare it full size. The bar shows how much of the frame Studio changed: the share of pixels where a color channel moved by 12 or more out of 255.`)}</p></div>
<div class="xall" data-fig="cards"><div class="xtools">${seg("show", "Show", [["all", `All ${data.scenes.length}`], ["ours", `FrankenThreeD renderer · ${ours}`], ["theirs", `Three.js renderer · ${data.scenes.length - ours}`]], "all")}${seg("sort", "Order", [["changed", "Most changed"], ["name", "A to Z"]], "changed")}<p class="xcount" role="status" data-shown>${data.scenes.length} examples, most changed first</p></div>
<ul class="xgrid">${ranked.map((s) => card(a, s, `#${s.slug}`)).join("")}</ul></div></div></section>
<section class="sec" id="method" aria-labelledby="method-title"><div class="wrap"><div class="sec-head reveal"><h2 class="d3" id="method-title">${title("How these were *made*.")}</h2></div>
<ul class="xmethod reveal">
<li><b>The pages</b><span>${copy(`Each example is the page Three.js publishes at r186 (\`${data.three.split(" at ")[1]!.slice(0, 8)}\`). The Studio side is the same page after \`f3d build\` with its automatic defaults.`)}</span></li>
<li><b>Live</b><span>${copy(`The viewer loads both real pages from this site: the example exactly as published, and the folder \`f3d build\` wrote for it, as built. A drag in the picture reaches both at the same spot, so in an example with camera controls the two cameras turn together. Live runs where WebGPU does: recent Chrome, Edge and Safari.`)}</span></li>
<li><b>The captures</b><span>${copy(`For the main views both sides run on a fixed clock with seeded randomness, so each pair shows the same moment from the same camera. Orbit views come from running pages that repeat one pointer gesture on both sides.`)}</span></li>
<li><b>The machine</b><span>${copy(`Captured on ${data.machine}, ${data.size[0]} × ${data.size[1]} at a device pixel ratio of 1, on ${new Date(`${data.captured}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })}.`)}</span></li>
<li><b>The renderer</b><span>${copy(`${ours} examples draw through FrankenThreeD’s WebGPU renderer. The other ${data.scenes.length - ours} keep their own Three.js renderer, and Studio relights them there. Each card says which. [Explore the latest Studio changes](/#rendering) or [try the cutout filter](/#coverage).`)}</span></li>
<li><b>The credits</b><span>${copy(`The examples and their models belong to their authors. Each one links to its page on [threejs.org](https://threejs.org/examples/), where the credits are.`)}</span></li>
</ul></div></section>`;
}

const WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];
function words(n: number) {
  if (n <= 10) return WORDS[n]!;
  const tens = ["", "", "Twenty", "Thirty", "Forty", "Fifty"][Math.floor(n / 10)];
  if (!tens) return String(n);
  return n % 10 ? `${tens}-${WORDS[n % 10]!.toLowerCase()}` : tens;
}

/** The front page's window onto the page: six pairs and the way in. */
export const teaser = (a: Asset) =>
  `<div class="xall" data-fig="cards"><ul class="xgrid six">${teaserScenes.map((s) => card(a, s, `/examples/#${s.slug}`)).join("")}</ul><div class="xmore"><a class="btn go" href="/examples/">Compare all ${data.scenes.length} examples${icon("right")}</a><p>${views} viewpoints, each captured from the same camera in stock Three.js r186 and in Studio.</p></div></div>`;

/**
 * The front page's way in from the hero: a small wipe of the example the viewer opens on, sweeping by itself.
 * On a phone it comes before the lede, so it names stock Three.js and `f3d build` rather than Studio. Its pictures
 * load at low priority, behind the hero's own comparison.
 */
export const promo = (a: Asset) => {
  const all = liveCount === data.scenes.length;
  const pic = (v: "stock" | "studio") =>
    `<img class="${v === "stock" ? "before" : "after"}" src="${img(a, OPEN, v, true)}" width="720" height="450" alt="" decoding="async" fetchpriority="low">`;
  return `<a class="xpromo" href="/examples/"><span class="mini" aria-hidden="true">${pic("studio")}${pic("stock")}<span class="mini-seam"></span></span><span class="xpromo-text"><span class="micro" aria-hidden="true">${all ? `<span class="pulse"></span>Live · ` : ""}r186</span><b>${words(data.scenes.length)} Three.js examples, relit</b><span>Stock Three.js next to the f3d build, ${all ? "both running live in your browser." : "from the same camera."}</span></span><span class="xpromo-go" aria-hidden="true">${icon("right")}</span></a>`;
};

export const studioCount = data.scenes.length;
export const liveNote =
  liveCount === studioCount ? " Open one to run both versions live." : liveCount ? ` ${liveCount} of them run both versions live.` : "";
