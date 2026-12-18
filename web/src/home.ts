import facts from "./data/facts.json";
import manifest from "../scenes/manifest.json";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { escape, plan, repo } from "./layout";
import { chapter, copy, figure, icon, section, seg, title } from "./parts";
import { download, kb, mb, modules } from "./sizes";
import { source as kernelSource } from "./kernel";
import { code, session } from "./highlight";
import { visualPresetProvenance } from "../../tools/ingest/visual_preset.mjs";
import { liveNote, promo, studioCount, teaser } from "./examples";
import { renderingSection } from "./relight";
import { highlightsSection } from "./highlights";

type Asset = (file: string) => string;

const C = {
  build: { id: "build", n: "01", short: "Build", colour: "#6ea4ff" },
  relight: { id: "relight", n: "02", short: "Relight", colour: "#ff5470" },
  match: { id: "match", n: "03", short: "Match", colour: "#88e05a" },
  rust: { id: "rust", n: "04", short: "Rust", colour: "#ff8547" },
  guard: { id: "guard", n: "05", short: "Guard", colour: "#46d4e6" },
  ship: { id: "ship", n: "06", short: "Ship", colour: "#ffb056" },
  proof: { id: "proof", n: "07", short: "Proof", colour: "#b9a2ff" },
} as const;

export const homeNav = Object.values(C)
  .map((c) => `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${c.short}</a>`)
  .join("");

const n = (v: number) => v.toLocaleString("en-US");
const pct = (part: number, whole: number, digits = 1) => `${((part / whole) * 100).toFixed(digits)}%`;
// Identical results first, then by mean difference, so the grid reads in the order of its legend.
const ex = { ...facts.examples, list: facts.examples.list.toSorted((a, b) => Number(a.max > 0) - Number(b.max > 0) || a.mean - b.mean || a.max - b.max) };
const bins = {
  same: ex.list.filter((e) => e.max === 0).length,
  under: ex.list.filter((e) => e.max > 0 && e.mean < 1).length,
  some: ex.list.filter((e) => e.mean >= 1 && e.mean < 3).length,
  far: ex.list.filter((e) => e.mean >= 3).length,
};
const worst = ex.list.at(-1)!;
// The example the readout shows before anyone points at a square: SSAO, drawn identically.
const featured = ex.list.find((e) => e.name === "webgl_postprocessing_ssao" && e.max === 0);
if (!featured) throw Error("webgl_postprocessing_ssao is no longer identical; pick another example for the readout.");
const strict = { pass: facts.strict.webgpu.pass + facts.strict.webgl.pass, total: facts.strict.webgpu.total + facts.strict.webgl.total };

/* ---------- The High Street build report: every value below comes from it ---------- */
const report = JSON.parse(readFileSync(join(import.meta.dir, "..", ".scenes", manifest.build, "high-street.json"), "utf8"));
const decision = report.rendererRoute.decisions[0];
const single = report.singleHtml;
const street = download("high-street");
const baths = download("winter-baths");

/* ---------- Scenes ---------- */
const SCENES = {
  "high-street": {
    name: "High Street",
    views: ["Street", "Rooftops", "Evening", "Fog"],
    alt: "A street of terraced buildings with towers at the end",
  },
  "winter-baths": {
    name: "Winter Baths",
    views: ["Loungers", "Length", "Ladder", "Cedar wall"],
    alt: "An indoor pool under a vaulted roof, with snowy woods outside the windows",
  },
} as const;
type SceneId = keyof typeof SCENES;
const shot = (a: Asset, id: SceneId, view: number, version: string, shape: string) =>
  a(`/media/scenes/${id}-${view}-${version}-${shape}.webp`);

function picture(a: Asset, id: SceneId, view: number, version: "stock" | "studio", eager: boolean) {
  const s = SCENES[id];
  const alt = `${s.alt}, ${version === "stock" ? "drawn by stock Three.js" : "after f3d build"}.`;
  return `<picture class="${version === "stock" ? "before" : "after"}"><source media="(max-width: 699px)" srcset="${shot(a, id, view, version, "tall")}" width="900" height="1200"><img src="${shot(a, id, view, version, "wide")}" width="1920" height="1080" alt="${escape(alt)}" decoding="async"${eager ? ' fetchpriority="high"' : ' loading="lazy"'}></picture>`;
}

function wipe(a: Asset) {
  const sizes = Object.fromEntries(
    (Object.keys(SCENES) as SceneId[]).map((id) => {
      const d = download(id);
      return [id, mb(d.studioGzip + d.stockGzip)];
    }),
  );
  // The figure reads every still's address from here, so the hashes in the names stay right.
  const data = Object.fromEntries(
    (Object.keys(SCENES) as SceneId[]).map((id) => [
      id,
      {
        name: SCENES[id].name,
        views: SCENES[id].views,
        live: sizes[id]!,
        shots: SCENES[id].views.map((_, i) =>
          Object.fromEntries(
            (["stock", "studio"] as const).flatMap((v) => (["wide", "tall"] as const).map((s) => [`${v}-${s}`, shot(a, id, i + 1, v, s)])),
          ),
        ),
      },
    ]),
  );
  return `<figure class="wipe reveal" data-fig="wipe" id="fig-wipe" aria-label="Before and after comparison">
<div class="stage" style="--cut:50%">${picture(a, "high-street", 1, "studio", true)}${picture(a, "high-street", 1, "stock", true)}<div class="live" hidden></div>
<span class="side l" aria-hidden="true">Stock Three.js r186</span><span class="side r" aria-hidden="true">After f3d build</span>
<div class="seam" role="slider" tabindex="0" aria-label="Seam between stock Three.js and FrankenThreeD" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-valuetext="Seam in the middle"><span class="thread" aria-hidden="true"></span><span class="knot" aria-hidden="true">${icon("left")}${icon("right")}</span></div></div>
<div class="console"><div class="pick"><span class="micro">Scene</span>${seg("scene", "Scene", (Object.keys(SCENES) as SceneId[]).map((id) => [id, SCENES[id].name]), "high-street")}<span class="micro">View</span>${seg(
    "view",
    "View",
    SCENES["high-street"].views.map((v, i) => [String(i + 1), v]),
    "1",
  )}</div><div class="go-live"><button type="button" class="btn sm" data-live aria-pressed="false">${icon("play")}${icon("stop")}<span>Run both live</span><small data-size>${sizes["high-street"]!}</small></button></div></div>
<p class="status" role="status" data-status>Stock Three.js on the left, the FrankenThreeD build on the right.</p>
<script type="application/json" data-scenes>${JSON.stringify(data).replaceAll("<", "\\u003c")}</script></figure>`;
}

/* ---------- Hero ---------- */
const meters = () => `<ul class="strip reveal" aria-label="In numbers">
<li><a href="#examples"><span class="micro">Examples routed</span><b class="num">${ex.routed}<small>/${ex.total}</small></b><span class="meter" aria-hidden="true"><i style="width:${pct(ex.routed, ex.total)}"></i></span><span class="sub">No page or GPU errors</span></a></li>
<li><a href="#examples"><span class="micro">Pixel-identical</span><b class="num">${bins.same}</b><span class="meter mix" aria-hidden="true"><i class="s" style="flex:${bins.same}"></i><i class="u" style="flex:${bins.under}"></i><i class="m" style="flex:${bins.some}"></i><i class="f" style="flex:${bins.far}"></i></span><span class="sub">${ex.underOne} of ${ex.total} within 1 level</span></a></li>
<li><a href="#strict"><span class="micro">Strict scenarios</span><b class="num">${strict.pass}<small>/${strict.total}</small></b><span class="meter" aria-hidden="true"><i style="width:${pct(strict.pass, strict.total)}"></i></span><span class="sub">≤ 0.10% of pixels off</span></a></li>
<li><a href="#inside"><span class="micro">Output</span><b class="num">1<small> file</small></b><span class="meter files" aria-hidden="true"><i></i></span><span class="sub">${mb(street.studio)} · ${mb(street.studioGzip)} gzip</span></a></li>
<li><a href="#rust"><span class="micro">Rust against Three.js</span><b class="num">0<small> bits apart</small></b><span class="pips on" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span><span class="sub">Checked live on this page</span></a></li>
</ul>`;

const hero = (a: Asset) => `
<section class="hero" aria-labelledby="hero-title"><div class="hero-bg" aria-hidden="true"></div><div class="wrap">
<div class="hero-copy">
<p class="pill"><span class="pulse" aria-hidden="true"></span>A WebGPU build step for Three.js r186<span class="sep" aria-hidden="true"></span><span class="warn">Rust · WebGPU · open source</span></p>
<div class="hero-head"><h1 class="d1" id="hero-title">Three.js, <em class="g">rebuilt</em> for&nbsp;WebGPU.</h1>${promo(a)}</div>
<div class="hero-side"><p class="lede"><code>f3d build</code> takes the Three.js page you already have and writes a new one on FrankenThreeD’s own WebGPU renderer. Keep the frame you wrote, or let <a class="txt" href="#rendering">Studio</a> relight the scenes it recognises. You don’t edit a line.</p>
<div class="cta"><a class="btn go" href="#build">See how it works${icon("down")}</a><a class="btn" href="#rust">${icon("play")}Watch the Rust run</a></div></div>
</div>
${wipe(a)}
<p class="credit">High Street and Winter Baths are demo scenes in this repository, built to show Studio at work. Both sides: same camera and frame count, Chrome 159 on an Apple M5 Ultra.</p>
${meters()}
</div></section>`;

/* ---------- 01 Build ---------- */
/** JSON laid out the way a person would: small objects and arrays on one line. */
function flat(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(flat).join(", ")}]`;
  if (v && typeof v === "object") return `{ ${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${flat(x)}`).join(", ")} }`;
  return JSON.stringify(v);
}
function pretty(v: unknown, width: number, pad = "", lead = 0): string {
  const f = flat(v);
  if (!v || typeof v !== "object" || pad.length + lead + f.length <= width) return f;
  const inner = pad + "  ";
  if (Array.isArray(v)) return `[\n${v.map((x) => inner + pretty(x, width, inner)).join(",\n")}\n${pad}]`;
  return `{\n${Object.entries(v)
    .map(([k, x]) => `${inner}${JSON.stringify(k)}: ${pretty(x, width, inner, k.length + 4)}`)
    .join(",\n")}\n${pad}}`;
}

/** Three parts of the report, each with the step of the build its lines belong to. */
const reportParts: Record<string, unknown> = {
  rendererRoute: {
    routed: report.rendererRoute.routed,
    reason: report.rendererRoute.reason,
    decisions: [
      {
        constructorName: decision.constructorName,
        route: decision.route,
        reasons: decision.reasons,
        line: decision.sourceSpan.start.line,
      },
    ],
  },
  visualPreset: {
    name: report.visualPreset.name,
    pipeline: report.visualPreset.pipeline,
    isParity: report.visualPreset.isParity,
    allowParityBenchmarkClaim: report.visualPreset.allowParityBenchmarkClaim,
  },
  singleHtml: {
    sourceFileCount: single.sourceFileCount,
    moduleCount: single.moduleCount,
    outputBytes: single.outputBytes,
    runtimeNetworking: single.runtimeNetworking,
  },
};
const partStep: Record<string, string> = { rendererRoute: "route", visualPreset: "look", singleHtml: "pack" };
const report3 = () =>
  `<div class="report"><p class="pane-head">${icon("file")}<span class="micro">high-street.f3d-report.json, abridged</span></p>${code(
    `"entryPoint": "…/high-street/index.html"`,
    "json",
    { label: "The report’s entry point", groups: { 1: "read" }, className: "entry" },
  )}<div class="parts">${Object.entries(reportParts)
    .map(([key, value]) => {
      const text = pretty(value, 52);
      const groups: Record<number, string> = {};
      text.split("\n").forEach((line, i) => {
        groups[i + 1] = line.includes('"sourceFileCount"') ? "read" : line.includes('"moduleCount"') ? "bundle" : partStep[key]!;
      });
      return `<div class="part" data-step="${partStep[key]}"><p class="micro">.${key}</p>${code(text, "json", { label: `The report’s ${key}`, groups })}</div>`;
    })
    .join("")}</div></div>`;

const buildLog = `$ f3d build high-street/index.html --standalone --out high-street.html
standalone (browser, 1 file)
Output high-street.html
Report high-street.f3d-report.json`;

const stages: [key: string, name: string, text: string, value: string][] = [
  ["read", "Read", "Your page and every module it imports", `${single.sourceFileCount} source files`],
  ["route", "Route", "Takes over `WebGLRenderer` if it can see every use", `routed · line ${decision.sourceSpan.start.line}`],
  ["look", "Look", "Studio by default, or the frame you wrote", report.visualPreset.pipeline],
  ["bundle", "Bundle", "Your code, the renderer and its WGSL", `${single.moduleCount} modules`],
  ["pack", "Pack", "`--standalone` puts it all in one HTML file", mb(single.outputBytes)],
];

const routeRules: [key: string, label: string][] = [
  ["context", "Reads `renderer.getContext()`"],
  ["maxTextures", "Reads `capabilities.maxTextures`"],
  ["picking", "Renders into an integer target for picking"],
  ["inspector", "Loads Three.js’s Inspector"],
  ["anisotropy", "Calls `capabilities.getMaxAnisotropy()`"],
  ["copy", "Copies the framebuffer into a texture"],
  ["composer", "Runs its own post-processing passes"],
  ["hud", "Sets `autoClear = false` to draw a HUD"],
];

const build = () =>
  chapter(
    {
      ...C.build,
      title: "One command, *a new page*.",
      thesis: "`f3d build` reads your page and everything it imports, decides what its renderer can take over, and writes a new page with a JSON report that says what changed and why.",
      chips: [
        ["pipeline", "The five steps"],
        ["qualify", "Will your app qualify?"],
      ],
    },
    section({
      id: "pipeline",
      body: figure({
        name: "pipeline",
        live: true,
        title: "One real build of High Street, step by step",
        badge: "real",
        className: "pipeline",
        body: `<ol class="pipe">${stages
          .map(
            ([k, name, text, value], i) =>
              `<li><button type="button" data-key="${k}" aria-pressed="false"><span class="pipe-n num">${i + 1}</span><span class="pipe-name">${name}</span><span class="pipe-text">${copy(text)}</span><span class="pipe-val num">${escape(value)}</span></button></li>`,
          )
          .join("")}</ol>
<div class="panes"><div class="pane"><p class="pane-head"><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span class="micro">Terminal</span></p>${session(buildLog, {
          label: "The build, in the terminal",
          groups: { 1: "read", 2: "pack", 3: "pack bundle", 4: "look route" },
        })}</div>${report3()}</div>`,
        note: "Point at a step to see where it shows up. Paths shortened; the full report also lists every chunk, its hash and the page’s Content-Security-Policy sources.",
      }),
    }) +
      section({
        id: "qualify",
        title: "Will your app *qualify*?",
        kicker: "The build takes over a renderer only when it can see everything your code does with it. Tick what yours does.",
        body: figure({
          name: "route",
          live: true,
          title: "Your app creates a `WebGLRenderer` and…",
          badge: "interactive",
          className: "route",
          body: `<fieldset class="checks"><legend class="sr">What your app does with its renderer</legend>${routeRules
            .map(([k, l]) => `<label><input type="checkbox" data-rule="${k}"><span class="box" aria-hidden="true">${icon("check")}</span><span>${copy(l)}</span></label>`)
            .join("")}</fieldset>
<div class="verdict" data-verdict aria-live="polite"><div class="flow" aria-hidden="true"><span class="node">WebGLRenderer</span><span class="wire"><i></i></span><span class="node dst" data-dst>FrankenThreeD</span></div><div class="vv"><div><p class="micro">Renderer</p><p class="v" data-renderer>FrankenThreeD WebGPU</p></div><div><p class="micro">Look</p><p class="v" data-look>Studio</p></div></div><div class="why"><p class="micro">The report says</p><p class="reason"><code data-reason><span class="t-key">"reason":</span> <span class="t-str">"routed"</span></code></p><p class="explain" data-explain>Nothing stands in the way, so the build routes the renderer and Studio relights the scene.</p></div></div>`,
          note: "These are the rules the build applies, as `renderer_route_build.test.mjs` states them. `--visual-preset parity` leaves your renderer alone entirely.",
        }),
      }),
  );

/* ---------- 02 Relight ---------- */
const streetFile = readFileSync(join(import.meta.dir, "..", "scenes/high-street/index.html"), "utf8");
const streetFacts = manifest.scenes["high-street"];
const routedLine = decision.sourceSpan.start.line;
// The notes on the source sit on fixed lines; stop the build if the file moves under them.
const streetLines = streetFile.split("\n");
if (!streetLines[routedLine - 1]!.includes("WebGLRenderer")) throw Error(`The report's line ${routedLine} is not the renderer line any more.`);
if (!/DirectionalLight.*HemisphereLight/.test(streetLines[6]!)) throw Error("High Street's line 7 no longer holds its two lights.");
if (!streetLines[73]!.includes("scene.background")) throw Error("High Street's line 74 no longer sets the background.");

const asks = ["3,099 boxes", "16 flat colours", "1 sun", "1 hemisphere light", "a flat blue background"];
const gets = ["masonry", "wet paving", "reflections", "a sky with clouds", "automatic exposure"];

type Pattern = { key: string; when: string; trigger: string; adds: string; alt: string };
const PATTERNS: Pattern[] = [
  {
    key: "street",
    when: "An outdoor street",
    trigger: "Daylight from one sun, matte neutral walls, one broad dark slab of ground",
    adds: "Courses of masonry on the walls, wet paving that reflects the buildings, and a sky.",
    alt: "High Street’s road",
  },
  {
    key: "water",
    when: "Water",
    trigger: "A flat, see-through `MeshStandardMaterial` named water, ocean, lake or pond, or with an IOR of 1.333",
    adds: "Refraction, rippling reflections, caustics in the pool and on the room around it, and wakes.",
    alt: "the vault over the pool in Winter Baths",
  },
  {
    key: "room",
    when: "A room",
    trigger: "Two or more meshes built from rectangles, such as walls and a floor",
    adds: "Lightmaps with up to five bounces and 128 to 768 samples per texel. In a dry room, dimming a fixed lamp can reuse its bounce. Glowing panels keep their own light. Moving a wall rebuilds the affected lighting.",
    alt: "the changing-room doors along Winter Baths",
  },
  {
    key: "floor",
    when: "A glossy floor",
    trigger: "One rectangular floor with roughness under 0.4",
    adds: "A planar reflection of the rigid objects above it, blurred by its roughness.",
    alt: "the floor beside the pool in Winter Baths",
  },
  {
    key: "tile",
    when: "Tiles",
    trigger: "A repeating texture; tile, ceramic or porcelain in its name",
    adds: "Bevelled edges, recessed joints and small changes in the glaze.",
    alt: "the pool tiles by the ladder in Winter Baths",
  },
];

const mini = (a: Asset, p: Pattern) => `<div class="mini" style="--cut:50%"><img class="after" src="${a(`/media/crops/${p.key}-studio.webp`)}" width="800" height="500" loading="lazy" decoding="async" alt="Close-up of ${escape(p.alt)} with Studio"><img class="before" src="${a(`/media/crops/${p.key}-stock.webp`)}" width="800" height="500" loading="lazy" decoding="async" alt="The same close-up drawn by stock Three.js"><span class="mini-seam" aria-hidden="true"></span><span class="mini-tag l" aria-hidden="true">Stock</span><span class="mini-tag r" aria-hidden="true">Studio</span><input type="range" min="0" max="100" value="50" aria-label="Compare stock Three.js with Studio: ${escape(p.when.toLowerCase())}"></div>`;

const patternCards = (a: Asset) =>
  `<ul class="patterns">${PATTERNS.map(
    (p) =>
      `<li class="pat">${mini(a, p)}<div class="pat-body"><h4>${escape(p.when)}</h4><p class="trigger">${copy(p.trigger)}</p><p class="adds">${copy(p.adds)}</p></div></li>`,
  ).join("")}<li class="pat base"><div class="curve" aria-hidden="true"><svg viewBox="0 0 160 100" preserveAspectRatio="none"><path class="grid" d="M0 25h160M0 50h160M0 75h160M40 0v100M80 0v100M120 0v100"/><path class="lin" d="M0 100 L160 0"/><path class="ease" d="M0 100 C 46 92, 70 40, 160 6"/><circle cx="160" cy="6" r="3.5"/></svg><span class="micro">Exposure and tone</span></div><div class="pat-body"><h4>Through the lens</h4><p class="trigger">Eligible views in forward Studio</p><p class="adds">Exposure and tone follow the light. When sustained frame delays change the budget, optional contact shading, glare and lens detail fade over eight frames.</p></div></li></ul>`;

// Studio against parity, from the module the build itself uses. The report must agree with it.
const parity = visualPresetProvenance("parity", false) as Record<string, unknown>;
const studio = visualPresetProvenance("studio", true) as Record<string, unknown>;
for (const [k, v] of Object.entries(studio)) {
  if (JSON.stringify(report.visualPreset[k]) !== JSON.stringify(v)) throw Error(`The report's visualPreset.${k} differs from visual_preset.mjs`);
}
const word = (v: unknown): string =>
  ({
    "pcf3x3": "PCF 3×3",
    pcss: "PCSS",
    lambert: "Lambert",
    eon: "EON",
    source: "as written",
    multiple: "multiple",
    "kaplanyan-hill": "Kaplanyan–Hill",
    "blue-noise-triangular": "blue noise",
    none: "none",
    true: "on",
    false: "off",
  })[String(v)] ?? String(v);
const SETTINGS: [label: string, what: string, read: (p: Record<string, unknown>) => string][] = [
  ["Exposure", "Brightness follows the view, weighted to the centre", (p) => (p.autoExposure ? (p.centerWeightedExposure ? "auto, centre" : "auto") : "fixed")],
  ["Shadow filter", "Soft shadows that harden near contact", (p) => word(p.shadowFilter)],
  ["Diffuse", "Rough surfaces scatter light without losing energy", (p) => word(p.diffuseModel)],
  ["Multiple scattering", "Rough metals keep light a single bounce loses", (p) => word(p.multiScattering)],
  ["Specular anti-aliasing", "Fewer sparkles on small shiny bumps", (p) => word(p.specularAA)],
  ["Horizon occlusion", "Reflections fade where a normal dips under the horizon", (p) => word(p.horizonSpecularOcclusion)],
  ["Bounce albedo cap", "Bounced light uses at most this much of a colour", (p) => Number(p.indirectAlbedoCap).toFixed(2)],
  ["Anisotropy floor", "Textures stay sharp at grazing angles", (p) => `${p.minAnisotropy}×`],
  ["Dither", "Hides banding in smooth gradients", (p) => word(p.dither)],
];

const relight = (a: Asset, coverage: string) =>
  chapter(
    {
      ...C.relight,
      title: "Studio lights what the file *leaves out*.",
      thesis: "Studio is the default look. It reads what your scene is made of and adds the light it would have in the real world: wet stone and a sky on a street, caustics around a pool, bounced light in a room.",
      chips: [
        ["source", "The whole file"],
        ["forty", `${studioCount} Three.js examples`],
        ["patterns", "What it looks for"],
        ["rendering", "What’s new in Studio"],
        ["highlights", "Inside a reflection"],
        ["coverage", "Cutouts at a distance"],
        ["settings", "Studio against parity"],
      ],
    },
    section({
      id: "source",
      body: figure({
        name: "source",
        title: `All ${streetFile.trimEnd().split("\n").length} lines of High Street, and the picture the build made from them`,
        badge: "source",
        className: "split",
        body: `<div class="code-wrap">${code(streetFile, "html", {
          numbers: true,
          label: "High Street source",
          className: "scroll-y",
          mark: { 7: "One sun and one sky light: the only lights in the file", 74: "A flat background colour", [routedLine]: `The report routes this renderer: “${decision.reasons[0]}”` },
        })}</div><div class="shot"><img src="${shot(a, "high-street", 3, "studio", "tall")}" width="900" height="1200" loading="lazy" decoding="async" alt="High Street at evening after f3d build: stone fronts, lit shop windows and a wet road reflecting the towers."><div class="asks"><p class="micro">The file asks for</p><p class="tags">${asks.map((t) => `<span>${t}</span>`).join("")}</p><p class="micro">Studio adds</p><p class="tags hot">${gets.map((t) => `<span>${t}</span>`).join("")}</p></div></div>`,
        note: `${kb(streetFacts.sourceBytes)} of source, built in ${streetFacts.buildSeconds} seconds. No textures, no shadow maps, no environment map.`,
      }),
    }) +
      section({
        id: "forty",
        title: `${studioCount} Three.js examples, *relit*.`,
        kicker: `The official r186 examples as Three.js publishes them, and again after \`f3d build\`: same camera, same frame.${liveNote}`,
        body: figure({ name: "forty", title: "Six of the forty, stock Three.js against Studio", badge: "real", body: teaser(a) }),
      }) +
      section({
        id: "patterns",
        title: "Six things Studio *looks for*.",
        kicker: "Each card is one rule. Drag across a picture to compare stock Three.js with Studio.",
        body: figure({ name: "patterns", live: true, title: "If the scene has this, Studio adds that", badge: "interactive", body: patternCards(a) }),
      }) +
      renderingSection +
      highlightsSection +
      coverage +
      section({
        id: "settings",
        title: "Studio against parity, *setting by setting*.",
        kicker: "Read from `visual_preset.mjs` when this page was built, and checked against the High Street report.",
        body: figure({
          name: "settings",
          title: "What changes between `--visual-preset parity` and Studio",
          badge: "real",
          body: `<div class="diffs">${[SETTINGS.slice(0, 5), SETTINGS.slice(5)]
            .map(
              (rows, half) =>
                `<div class="diff" role="table" aria-label="Parity and Studio settings, part ${half + 1} of 2"><div class="diff-row head" role="row"><span role="columnheader">Setting</span><span role="columnheader">Parity</span><span role="columnheader">Studio</span></div>${rows
                  .map(
                    ([label, what, read]) =>
                      `<div class="diff-row" role="row"><span role="rowheader"><b>${label}</b><small>${what}</small></span><span role="cell" class="was num">${escape(read(parity))}</span><span role="cell" class="now num">${escape(read(studio))}</span></div>`,
                  )
                  .join("")}</div>`,
            )
            .join("")}</div>`,
          note: "On eligible scenes the default build uses forward Studio. Explicit Studio and Cinematic presets add the full effects pipeline. Parity keeps the look you authored.",
        }),
      }),
  );

/* ---------- 03 Match ---------- */
const cls = (e: { mean: number; max: number }) => (e.max === 0 ? "s" : e.mean < 1 ? "u" : e.mean < 3 ? "m" : "f");
const DIST: [cls: string, label: string, count: number][] = [
  ["s", "Identical", bins.same],
  ["u", "Under 1 level", bins.under],
  ["m", "1 to 3 levels", bins.some],
  ["f", "3 or more", bins.far],
];

const ring = (pass: number, total: number) => {
  const c = 2 * Math.PI * 52;
  return `<svg class="ring" viewBox="0 0 120 120" aria-hidden="true"><circle class="track" cx="60" cy="60" r="52"/><circle class="val" cx="60" cy="60" r="52" stroke-dasharray="${((pass / total) * c).toFixed(1)} ${c.toFixed(1)}"/></svg>`;
};
const suite = (label: string, r: typeof facts.strict.webgpu, what: string) =>
  `<div class="suite"><div class="dial">${ring(r.pass, r.total)}<p class="dial-num num"><b>${r.pass}</b><span>/${r.total}</span></p></div><div class="suite-body"><p class="micro">${label}</p><p class="suite-pct num">${pct(r.pass, r.total)} pass</p><p class="suite-what">${copy(what)}</p></div></div>`;

const match = () =>
  chapter(
    {
      ...C.match,
      title: "Or keep the look and *swap the renderer*.",
      thesis: "Build with `--route-webgl-renderer`, or `--route-webgpu-renderer` for apps on `WebGPURenderer`, and the new renderer aims to draw the frame stock Three.js draws. We checked that against the official examples.",
      chips: [
        ["examples", `${ex.total} examples`],
        ["strict", "The strict suite"],
      ],
    },
    section({
      id: "examples",
      body: figure({
        name: "examples",
        live: true,
        title: `${ex.total} official Three.js examples, each against the same example on stock r186`,
        badge: "interactive",
        body: `<div class="dist" role="img" aria-label="${DIST.map(([, l, c]) => `${c} ${l.toLowerCase()}`).join(", ")}">${DIST.map(
          ([c, l, k]) => `<span class="${c}" style="flex:${Math.max(k, 9)}"><b>${k}</b><small>${l}</small></span>`,
        ).join("")}</div><ul class="legend">${DIST.map(([c, l, k]) => `<li><i class="${c}"></i>${l}<b class="num">${k}</b></li>`).join("")}</ul>
<div class="ex-wrap"><div class="ex-grid" data-grid data-rest="${featured.name}" tabindex="0" role="group" aria-label="${ex.total} examples, sorted from identical to most different. Use the arrow keys to move between them.">${ex.list
          .map((e) => `<i class="${cls(e)}" data-n="${e.name}" data-m="${e.mean}" data-x="${e.max}"></i>`)
          .join("")}</div>
<aside class="ex-read" data-read aria-live="polite"><p class="micro" data-kind>For example</p><p class="ex-name">${featured.name}</p><div class="ex-figs"><div><span class="micro">Mean</span><b class="num" data-mean>${featured.mean.toFixed(2)}</b></div><div><span class="micro">Largest</span><b class="num" data-max>${featured.max}</b></div></div><div class="ex-scale" aria-hidden="true"><span class="track"><i data-mark style="left:0%"></i></span><span class="ends num"><span>0</span><span>${worst.mean.toFixed(1)} levels</span></span></div><p class="ex-val" data-val>Identical to stock: not one pixel differs.</p><a class="ex-link" data-link href="https://threejs.org/examples/#${featured.name}">Open on threejs.org${icon("out")}</a></aside></div>
<details class="all"><summary>All ${ex.total} results as a list</summary><ol>${ex.list
          .map((e) => `<li><a href="https://threejs.org/examples/#${e.name}">${e.name}</a><span class="num">${e.mean.toFixed(2)}</span></li>`)
          .join("")}</ol></details>`,
        note: `Headless ${ex.agents.map((a) => a.replace("/", " ")).join(", ")} on an Apple M5 Ultra. None of the ${ex.total} pages created a WebGL context, so every frame came from the new renderer. Point at a square, tap it, or use the arrow keys.`,
      }),
    }) +
      section({
        id: "strict",
        title: "A stricter *test*.",
        kicker: "A scenario passes only if no more than 0.10% of its pixels differ by more than 4 levels out of 255.",
        body: figure({
          name: "strict",
          title: "The scenario suite against both stock renderers",
          badge: "measured",
          className: "suites",
          body:
            suite("Against Three.js’s WebGPURenderer", facts.strict.webgpu, "Each scenario drawn by FrankenThreeD and by stock `WebGPURenderer`, then compared pixel by pixel.") +
            suite("Against Three.js’s WebGLRenderer", facts.strict.webgl, "Each scenario drawn by FrankenThreeD and by stock `WebGLRenderer`, then compared pixel by pixel."),
          note: "Chrome 158 on an Apple M5 Ultra.",
        }),
      }),
  );

/* ---------- 04 Ship ---------- */
const ship = () => {
  const parts = modules("high-street");
  const rows = [...parts.groups, { label: "Loader and helpers", bytes: parts.other }];
  const sum = rows.reduce((s, r) => s + r.bytes, 0);
  const shortHash = (h: string) => `${h.slice(0, 10)}…`;
  const files: [id: SceneId, name: string, d: ReturnType<typeof download>, sha: string][] = [
    ["high-street", "high-street.html", street, manifest.scenes["high-street"].studioSha256],
    ["winter-baths", "winter-baths.html", baths, manifest.scenes["winter-baths"].studioSha256],
  ];
  // The sources as the report has them, with each hash shortened to its first twelve characters.
  const sources = Object.entries(single.cspSources as Record<string, string[]>);
  const clip = (s: string) => (s.startsWith("'sha256-") ? `${s.slice(0, 20)}…'` : s);
  const csp = `$ jq -c '.singleHtml.cspSources' high-street.f3d-report.json\n${sources
    .map(([k, v], i) => `${i ? " " : "{"}${JSON.stringify(k)}: [${v.map((s) => JSON.stringify(clip(s))).join(", ")}]${i === sources.length - 1 ? "}" : ","}`)
    .join("\n")}`;
  return chapter(
    {
      ...C.ship,
      title: "The whole app in *one file*.",
      thesis: "Add `--standalone` and the build packs the renderer, its shaders, your code and your images into a single HTML file. It fetches nothing at startup, so any static host can serve it, or nobody: it opens from disk.",
      chips: [
        ["inside", "What’s inside"],
        ["files", "Download both"],
      ],
    },
    section({
      id: "inside",
      body: figure({
        name: "bytes",
        title: `Inside High Street’s ${mb(street.studio)} file, by module`,
        badge: "measured",
        body: `<div class="stack" role="img" aria-label="${rows.map((r) => `${r.label} ${pct(r.bytes, sum)}`).join(", ")}">${rows
          .map((r, i) => `<i style="flex:${Math.max(r.bytes / sum, 0.006)}" class="k${i}">${r.bytes / sum > 0.2 ? `<span>${r.label} · ${pct(r.bytes, sum)}</span>` : ""}</i>`)
          .join("")}</div><ul class="keys">${rows
          .map(
            (r, i) =>
              `<li${r.label === "Your page" ? ' class="you"' : ""}><i class="dot k${i}" aria-hidden="true"></i><span>${r.label}</span><b class="num">${r.bytes > 1e5 ? mb(r.bytes, 2) : kb(r.bytes)}</b><small class="num">${pct(r.bytes, sum, r.bytes / sum < 0.01 ? 2 : 1)}</small></li>`,
          )
          .join("")}</ul>`,
        note: `Your page is ${kb(rows.find((r) => r.label === "Your page")!.bytes)} of it. The rest is the renderer and everything Studio draws with, inside the same file.`,
      }),
    }) +
      section({
        id: "files",
        title: "Open them *from disk*.",
        kicker: "Both files below are the builds this page shows. In our test, opened from disk, each made 0 network requests.",
        body: `<div class="files reveal">${files
          .map(
            ([id, name, d, sha]) =>
              `<a class="file" href="/scenes/${id}/studio.html" download="${name}"><span class="file-icon">${icon("file")}</span><span class="file-name">${name}</span><span class="file-meta num">${mb(d.studio)} · ${mb(d.studioGzip)} gzip</span><span class="file-sha num">sha256 ${shortHash(sha)}</span><span class="file-go">${icon("save")}Download</span></a>`,
          )
          .join("")}<div class="file csp"><p class="micro">The report lists the CSP sources the file needs</p>${session(csp, { label: "CSP sources from the report" })}</div></div>`,
      }),
  );
};

/* ---------- 05 Guard ---------- */
const cells = (k: string) => `<div class="cells" data-${k}>${Array.from({ length: 10 }, (_, i) => `<span class="num">${i + 1}</span>`).join("")}</div>`;
const guard = (kernelUrl: string, kernelBytes: number) =>
  chapter(
    {
      ...C.guard,
      title: "Compiled loops that *check first*.",
      thesis: "With `--specialize-numeric`, the build compiles the plain array loops in your code to WebAssembly. Before a compiled loop writes anything it checks its inputs, and anything it can’t prove safe goes back to your JavaScript, so the answer never changes.",
      chips: [["kernel", "Try the guard"]],
    },
    section({
      id: "kernel",
      body: figure({
        name: "guard",
        live: true,
        title: "A real Wasm kernel, compiled when this site was built",
        badge: "interactive",
        body: `<ol class="chain" aria-label="How the kernel came to be"><li><span class="micro">Your loop</span><b>JavaScript</b></li><li><span class="micro">Compiler</span><b>numeric_kernel.mjs</b></li><li><span class="micro">Output</span><b class="num">${kernelBytes} bytes of Wasm</b></li><li class="fork"><span class="micro">At run time</span><b>Guard: Wasm, or your JS</b></li></ol>
${code(kernelSource, "javascript", { label: "The loop the kernel was compiled from", className: "line-code" })}
<div class="lane" data-lane data-src="${kernelUrl}"><div class="wins"><span class="win y" data-y>y</span><span class="win x" data-x>x</span></div>${cells("before")}</div>
<label class="slide"><span class="micro">Slide <code>x</code> along the array</span><input type="range" min="0" max="6" step="1" value="1" data-at aria-valuetext="x starts at element 2"></label>
<div class="out"><div><p class="micro">After <code>shift(x, y, 1)</code></p>${cells("after")}</div><div class="naive" data-naive-row><p class="micro">What a kernel that ignored the overlap would write</p>${cells("naive")}</div></div>
<div class="path" data-path aria-live="polite"><p class="v" data-verdict>This figure runs a real Wasm kernel, so it needs JavaScript.</p><p class="count num" data-count></p></div>`,
        note: "Where `x` overlaps `y`, the loop reads values it has just written, so the kernel steps aside and your JavaScript runs once. The guard and fallback are FrankenThreeD’s runtime, unmodified.",
      }),
    }),
  );

/* ---------- 04 Rust ---------- */
export type Runtime = { url: string; bytes: number; gzip: number };
const slider = (name: string, label: string, min: number, max: number, value: number) =>
  `<label class="ctl"><span class="ctl-top"><span class="micro">${label}</span><output class="num" data-o="${name}">${value}</output></span><input type="range" min="${min}" max="${max}" value="${value}" data-${name}></label>`;
const readout = (name: string, label: string) => `<div><dt class="micro">${label}</dt><dd class="num" data-r="${name}">–</dd></div>`;
const viewport = (label: string, tag: string) =>
  `<div class="rs-view"><canvas role="img" aria-label="${escape(label)}"></canvas><span class="rs-tag"><span class="pulse" aria-hidden="true"></span>${tag}</span><button type="button" class="btn sm rs-play" data-play aria-pressed="true">${icon("pause")}${icon("play")}<span>Pause</span></button><p class="rs-wait">Starting FrankenThreeD’s Rust…</p></div>`;
const verdict = (text: string) => `<p class="rs-verdict">${icon("check")}${icon("cross")}<b data-r="same">${text}</b></p>`;
const TREE = 1023;
const SWINGS: [node: string, label: string][] = [
  ["0", "Trunk"],
  ["1", "Bough"],
  ["5", "Branch"],
  ["40", "Twig"],
  ["-1", "Still"],
];

const rustChapter = (rt: Runtime) =>
  chapter(
    {
      ...C.rust,
      title: "Rust that matches Three.js *bit for bit*.",
      thesis: "FrankenThreeD’s core is eleven Rust crates. Two of them are running in this page, compiled to WebAssembly, while Three.js r186 does the same work beside them and the page compares every number they produce.",
      chips: [
        ["cubes", "Marching cubes"],
        ["graph", "Scene graph"],
      ],
    },
    section({
      id: "cubes",
      title: "Three.js’s metaballs, *built in Rust*.",
      kicker: "The motion is three.js’s own webgl_marchingcubes example. FrankenThreeD’s marching cubes builds the mesh you see. Three.js’s `MarchingCubes.js` builds it again from the same field, and the page compares every position, normal and colour as raw bits.",
      body: figure({
        name: "cubes",
        live: true,
        title: "Rust builds the mesh, Three.js checks it",
        badge: "rust",
        className: "rust-fig",
        body: `<div class="rs" data-wasm="${rt.url}" data-res="28">${viewport("Metaballs whose mesh FrankenThreeD’s Rust builds every frame", "f3d-runtime · Wasm")}<div class="rs-side">
<div class="rs-ctls">${slider("blobs", "Metaballs", 1, 24, 12)}${slider("iso", "Isolation", 20, 240, 80)}<div class="ctl"><span class="micro">Grid</span>${seg("res", "Grid size", [
          ["28", "28³"],
          ["40", "40³"],
          ["56", "56³"],
        ], "28")}</div><label class="tog"><input type="checkbox" data-floor><span class="tog-ui" aria-hidden="true"></span><span>Floor plane, as in the example</span></label></div>
<dl class="rs-reads">${readout("tris", "Triangles")}${readout("ms", "Rust, per frame")}</dl>
<div class="rs-check">${verdict("Waiting for the first frame")}<p class="micro" data-r="frames">0 frames compared</p><div class="rs-hash"><span><small>Rust hash</small><code data-r="hr">--------</code></span><span><small>Three.js hash</small><code data-r="hj">--------</code></span></div></div>
</div></div>`,
        note: `The Rust is f3d-runtime’s browser package, ${mb(rt.bytes)} of Wasm (${kb(rt.gzip)} gzipped), fetched when you scroll here. The hashes are FNV-1a over every position, normal and colour of the frame.`,
      }),
    }) +
      section({
        id: "graph",
        title: "A scene graph that *only redoes what moved*.",
        kicker: `f3d-scene keeps the world matrices of a ${n(TREE)}-node tree and knows which ones went stale. Pick what swings, or tap a branch: Rust re-solves that part of the tree and skips the rest, and every matrix still equals what Three.js’s \`updateMatrixWorld\` computes for the whole tree.`,
        body: figure({
          name: "graph",
          live: true,
          title: "Tap a branch to swing it",
          badge: "rust",
          className: "rust-fig",
          body: `<div class="rs" data-wasm="${rt.url}" data-start="5">${viewport(`A tree of ${n(TREE)} nodes whose world matrices FrankenThreeD’s Rust solves`, "f3d-scene · Wasm")}<div class="rs-side">
<div class="ctl"><span class="micro">What swings</span>${seg("node", "What swings", SWINGS, "5")}</div>
<div class="rs-big"><p class="micro">Recomputed this frame</p><p><b class="num" data-r="visited">–</b><span class="num">of ${n(TREE)} nodes</span></p><span class="rs-bar" aria-hidden="true"><i data-bar></i></span><p class="rs-which" data-r="which"></p></div>
<dl class="rs-reads">${readout("skipped", "Skipped")}${readout("diff", "Largest difference")}</dl>
<div class="rs-check">${verdict("Waiting for the first frame")}<p class="micro" data-r="frames">0 frames compared</p></div>
</div></div>`,
          note: "Orange segments are the ones Rust recomputed this frame. The check covers all 16 numbers of every world matrix, as 64-bit floats, on every frame.",
        }),
      }),
  );

const CRATES: [name: string, role: string][] = [
  ["f3d-core", "Typed IDs, layouts, capability records, errors"],
  ["f3d-math", "3D math with r186’s f64 semantics"],
  ["f3d-scene", "Packed scene state and transform propagation"],
  ["f3d-graph", "Pass graph and hazard analysis"],
  ["f3d-shader", "Build-time WGSL specialization and checks"],
  ["f3d-gpu", "Megabuffers, staging ring, cull planning"],
  ["f3d-assets", "glTF validation and vertex packing"],
  ["f3d-compiler", "Route analysis and specialization"],
  ["f3d-runtime", "Asupersync browser execution"],
  ["f3d-conformance", "Four-promises manifest auditor"],
  ["f3d-cli", "The `f3d` command"],
];

const SHIPS: [what: string, how: string, cols: [boolean, boolean, boolean]][] = [
  ["Renderer", "JavaScript and WGSL on WebGPU", [true, true, true]],
  ["Numeric kernels", "Wasm from a JavaScript compiler", [false, true, false]],
  ["Rust core", "Rust compiled to Wasm", [false, false, true]],
];

// Suites the repository's README reports, each run live in Chrome 159 and Safari 27.0.1, with the test that runs them.
const PROOFS: [value: string, label: string, detail: string, test: string][] = [
  ["41/41", "ShaderLib programs compiled", "All 18 of r186’s ShaderLib files, expanded into 41 programs and 82 WGSL modules. Zero compile errors in either browser.", "tests/e2e/shaders/essl_corpus_probe.mjs"],
  [n(39603), "Marching-cubes vertices, bit for bit", "Rust against r186’s `MarchingCubes.js` on grids of 28, 40 and 56, hashed and sampled bit by bit.", "tests/e2e/h2/marching_cubes_wasm.mjs"],
  ["0", "Largest scene-graph difference", "1,024-node trees with negative scale, shear and singular matrices, against `Object3D.updateMatrixWorld`.", "tests/e2e/scene/hierarchy.mjs"],
  ["13/13", "Camera and output conventions", "Projection, depth, viewport, cube cameras and alpha, each matched to r186 with an error of 0.", "tests/e2e/output/conventions.mjs"],
  ["6/6", "Render-bundle checks", "Cached GPU command bundles redrawn and compared, with a pixel difference of 0.", "tests/e2e/bundles/bundles.mjs"],
  ["5/5", "Device-loss drills", "The GPU taken away during compile, upload and submit, and the renderer handling each case.", "tests/e2e/fault/device-loss.mjs"],
];
for (const [, , , test] of PROOFS) if (!existsSync(join(import.meta.dir, "../..", test))) throw Error(`${test} is gone; update the proof cards.`);

const proof = () =>
  chapter(
    {
      ...C.proof,
      title: "Tested in *Chrome and Safari*.",
      thesis: "Every result on this page comes from a test that runs in real browsers on a real GPU, and each one leaves its evidence in the repository.",
      chips: [
        ["suites", "The suites"],
        ["ships", "One flag each"],
        ["crates", "The Rust"],
      ],
    },
    section({
      id: "suites",
      body: `<ul class="proofs reveal">${PROOFS.map(
        ([v, l, d, e]) =>
          `<li><b class="num">${v}</b><h3>${l}</h3><p>${copy(d)}</p><p class="ok">${icon("check")}Chrome 159 · Safari 27</p><a class="proof-link" href="${repo}/blob/main/${e}"><code>${e.split("/").at(-1)}</code>${icon("out")}</a></li>`,
      ).join("")}</ul>`,
    }) +
      section({
        id: "ships",
        title: "Add the Rust *with one flag*.",
        kicker: "The default build is JavaScript and WGSL. `--specialize-numeric` adds compiled loops, and `--specialize-rust-core` adds the Rust runtime running above. The report records which.",
        body: `<div class="matrix reveal" role="table" aria-label="What each build ships"><div class="mx-row head" role="row"><span role="columnheader"></span><span role="columnheader"><code>f3d build</code></span><span role="columnheader"><code><span>--specialize-</span><span>numeric</span></code></span><span role="columnheader"><code><span>--specialize-</span><span>rust-core</span></code></span></div>${SHIPS.map(
          ([what, how, cols]) =>
            `<div class="mx-row" role="row"><span role="rowheader"><b>${what}</b><small>${how}</small></span>${cols
              .map((on) => `<span role="cell" class="${on ? "yes" : "no"}">${on ? icon("check") : "<i></i>"}<span class="sr">${on ? "Included" : "Not included"}</span></span>`)
              .join("")}</div>`,
        ).join("")}</div>`,
      }) +
      section({
        id: "crates",
        title: "Eleven crates, *no unsafe*.",
        kicker: "At build time the Rust workspace reads your app and writes the report. Every crate forbids `unsafe`.",
        body: `<ul class="crates reveal">${CRATES.map(([c, r]) => `<li><code>${c}</code><span>${copy(r)}</span></li>`).join("")}</ul><ul class="facts reveal"><li><span class="micro">Three.js pin</span><b class="num">r186 · 148ef33</b><small>The exact upstream commit every test runs against</small></li><li><span class="micro">Public symbols tracked</span><b class="num">${n(3647)}</b><small>Every export of r186, each with its status</small></li><li><span class="micro">Unsafe Rust</span><b class="num">0 lines</b><small><code>unsafe_code = "forbid"</code> for the whole workspace</small></li></ul>`,
      }),
  );

/* ---------- Closing ---------- */
const steps = `git clone ${repo}
cd franken_threed
npm ci --prefix tools
cargo build -p f3d-cli --locked
target/debug/f3d build ./app/index.html --out ./dist
target/debug/f3d serve ./dist --port 8080`;
const PATHS: [title: string, text: string, cmd: string][] = [
  ["Relight it", "The default: the new renderer and Studio.", "$ f3d build ./app/index.html --out ./dist"],
  ["Keep your frame", "The new renderer, drawing what you wrote.", "$ f3d build ./app/index.html --route-webgl-renderer --out ./dist"],
  ["Ship one file", "Everything packed into a single HTML file.", "$ f3d build ./app/index.html --standalone --out app.html"],
  ["Leave it alone", "Your renderer untouched, for comparisons.", "$ f3d build ./app/index.html --visual-preset parity --out ./dist"],
];
const closing = () => `
<section class="close" id="start" aria-labelledby="start-title"><div class="wrap"><div class="close-grid"><div class="close-copy reveal">
<p class="eyebrow"><span class="joint on" aria-hidden="true"></span>Try it</p><h2 class="d2" id="start-title">${title("Point it at *your* scene.")}</h2>
<p class="lede">FrankenThreeD targets Three.js r186. You need Rust, Node and a Chrome with WebGPU. Build the CLI, then hand it the page you already have.</p>
<div class="cta"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="${plan}">${icon("book")}Read the design plan</a></div></div>
<div class="steps reveal"><p class="pane-head"><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span class="micro">From a clean checkout</span><button type="button" class="btn sm copy" data-copy="${escape(steps)}">${icon("copy")}<span>Copy</span></button></p>${session(
  steps
    .split("\n")
    .map((l) => `$ ${l}`)
    .join("\n"),
  { label: "Commands" },
)}</div></div>
<ul class="paths reveal">${PATHS.map(([t, x, c]) => `<li><h3>${t}</h3><p>${x}</p>${session(c, { label: t })}</li>`).join("")}</ul></div></section>`;

export function home(a: Asset, kernel: { url: string; bytes: number }, rt: Runtime, coverage: string) {
  return hero(a) + build() + relight(a, coverage) + match() + rustChapter(rt) + guard(kernel.url, kernel.bytes) + ship() + proof() + closing();
}
