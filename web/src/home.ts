import facts from "./data/facts.json";
import manifest from "../scenes/manifest.json";
import { escape, repo } from "./layout";
import { chapter, copy, figure, icon, section, seg, title, type Chapter } from "./parts";
import { download, kb, mb, modules } from "./sizes";
import { source as kernelSource } from "./kernel";
import { readFileSync } from "node:fs";
import { join } from "node:path";

type Asset = (file: string) => string;

const C = {
  relight: { id: "relight", label: "01 · Relight", short: "Relight", colour: "#ff5470" },
  match: { id: "match", label: "02 · Match", short: "Match", colour: "#88e05a" },
  build: { id: "build", label: "03 · Build", short: "Build", colour: "#6ea4ff" },
  ship: { id: "ship", label: "04 · Ship", short: "Ship", colour: "#ffb056" },
  guard: { id: "guard", label: "05 · Guard", short: "Guard", colour: "#46d4e6" },
  status: { id: "status", label: "06 · Status", short: "Status", colour: "#b9a2ff" },
} as const;

export const homeNav = Object.values(C)
  .map((c) => `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${c.short}</a>`)
  .join("");

const n = (v: number) => v.toLocaleString("en-US");
const ex = facts.examples;
const bins = {
  same: ex.list.filter((e) => e.max === 0).length,
  under: ex.list.filter((e) => e.max > 0 && e.mean < 1).length,
  some: ex.list.filter((e) => e.mean >= 1 && e.mean < 3).length,
  far: ex.list.filter((e) => e.mean >= 3).length,
};
const worst = ex.list.at(-1)!;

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
      return [id, { live: mb(d.studioGzip + d.stockGzip), file: mb(d.studio) }];
    }),
  );
  // The figure reads every still's address from here, so the hashes in the names stay right.
  const data = Object.fromEntries(
    (Object.keys(SCENES) as SceneId[]).map((id) => [
      id,
      {
        name: SCENES[id].name,
        views: SCENES[id].views,
        live: sizes[id]!.live,
        shots: SCENES[id].views.map((_, i) =>
          Object.fromEntries(
            (["stock", "studio"] as const).flatMap((v) => (["wide", "tall"] as const).map((s) => [`${v}-${s}`, shot(a, id, i + 1, v, s)])),
          ),
        ),
      },
    ]),
  );
  return `<figure class="wipe" data-fig="wipe" id="fig-wipe" aria-label="Before and after comparison">
<div class="stage" style="--cut:50%">${picture(a, "high-street", 1, "studio", true)}${picture(a, "high-street", 1, "stock", true)}<div class="live" hidden></div>
<span class="side l" aria-hidden="true">Stock Three.js r186</span><span class="side r" aria-hidden="true">After f3d build</span>
<div class="seam" role="slider" tabindex="0" aria-label="Seam between stock Three.js and FrankenThreeD" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50" aria-valuetext="Seam in the middle"><span class="thread" aria-hidden="true"></span><span class="knot" aria-hidden="true">${icon("left")}${icon("right")}</span></div></div>
<div class="console"><div class="pick">${seg("scene", "Scene", (Object.keys(SCENES) as SceneId[]).map((id) => [id, SCENES[id].name]), "high-street")}${seg(
    "view",
    "View",
    SCENES["high-street"].views.map((v, i) => [String(i + 1), v]),
    "1",
  )}</div><div class="go-live"><button type="button" class="btn sm" data-live aria-pressed="false">${icon("play")}${icon("stop")}<span>Run both live</span><small data-size>${sizes["high-street"]!.live}</small></button></div></div>
<p class="status" role="status" data-status>Stock Three.js on the left, the FrankenThreeD build on the right.</p>
<script type="application/json" data-scenes>${JSON.stringify(data).replaceAll("<", "\\u003c")}</script></figure>`;
}

/* ---------- Hero ---------- */
const stats: [value: string, text: string][] = [
  ["0", "lines of your code change. The build reads your page and writes a new one beside it."],
  [n(ex.total), `of the official Three.js examples drawn by the new renderer, all without page or GPU errors.`],
  [n(bins.same), `of them match stock Three.js pixel for pixel. ${n(ex.underOne)} are within one level on average.`],
  ["1", "HTML file holds the renderer, its shaders, your code and your images, with `--standalone`."],
  ["0 of 5", "kill gates in the project plan have closed. It isn’t faster than stock Three.js yet."],
];

const hero = (a: Asset) => `
<section class="hero" aria-labelledby="hero-title"><div class="wrap">
<div class="hero-copy"><p class="kick"><span class="joint on" aria-hidden="true"></span>A WebGPU build step for Three.js</p>
<h1 class="d1" id="hero-title">${title("Your Three.js scene, *relit*.")}</h1>
<p class="lede">FrankenThreeD rebuilds an ordinary Three.js page for its own WebGPU renderer, and you don’t edit a line of it. Rooms get bounced light, polished floors and water get reflections, streets get wet paving and a sky, and every frame gets automatic exposure.</p>
<div class="cta"><a class="btn go" href="#relight">See what changes${icon("down")}</a><a class="btn" href="${repo}">Source on GitHub${icon("out")}</a></div></div>
${wipe(a)}
<p class="credit">Left of the seam, stock Three.js r186 draws the file as written. Right of it, the same file after <code>f3d build</code>. Same camera and frame count, both shot in Chrome 159 on an Apple M5 Ultra.</p>
<ul class="stats" aria-label="In numbers">${stats.map(([v, t]) => `<li><b class="num">${v}</b><span>${copy(t)}</span></li>`).join("")}</ul>
</div></section>`;

/* ---------- 01 Relight ---------- */
const street = readFileSync(join(import.meta.dir, "..", "scenes/high-street/index.html"), "utf8");
const streetScript = street.match(/<script type="module">\n?([\s\S]*?)<\/script>/)![1]!.trimEnd();
const streetFacts = manifest.scenes["high-street"];

const rules: [when: string, adds: string][] = [
  ["Any scene the build routes", "Automatic exposure, a tone curve that eases in as views get darker, and contact shading in creases."],
  ["A room: at least two rectangular meshes and no more than 32 faces", "Progressive lightmaps with up to five diffuse bounces, 128 to 768 samples per texel, built up over frames. Moving the camera keeps the bake."],
  ["One rectangular floor in `MeshStandardMaterial` or `MeshPhysicalMaterial` with roughness below 0.4", "A planar reflection of the rigid objects above it, filtered by the floor’s roughness."],
  ["A transparent horizontal plane named `Water`", "Refraction, caustics on the pool floor and walls, and wakes."],
  ["A repeating texture on a material or texture named `Tile`, `Tiles`, `Porcelain` or `Ceramic`", "Bevelled edges, recessed joints and small variations in the glaze."],
  ["An outdoor street", "Weathered masonry, wet paving that reflects the buildings, and a sky."],
];

const relight = (a: Asset) =>
  chapter(
    {
      ...C.relight,
      title: "Studio lights what the file *leaves out*.",
      thesis: `Stock Three.js draws exactly what a page asks for. High Street asks for ${n(3099)} boxes in 16 flat colours, a sun and a pale blue background, so that’s what it gets. FrankenThreeD’s default look, called Studio, reads the same scene and fills in what it can infer, such as bounced light, reflections and a sky that matches the sun.`,
    },
    section({
      id: "source",
      title: "All of *High Street*.",
      kicker: `The page is ${streetFacts.sourceLines} lines of script and ${kb(streetFacts.sourceBytes)}. It builds the street from instanced boxes, lights it with one sun and one hemisphere light, and draws it with \`WebGLRenderer\`. There are no textures, no shadow maps and no environment map.`,
      body: figure({
        name: "source",
        todo: "Scroll the source. This is the whole file; the picture beside it is what `f3d build` made of it.",
        tag: "Source",
        className: "split",
        body: `<pre class="code" tabindex="0" aria-label="High Street source"><code>${escape(streetScript)}</code></pre><div class="shot"><img src="${shot(a, "high-street", 3, "studio", "tall")}" width="900" height="1200" loading="lazy" decoding="async" alt="High Street at evening after f3d build: stone fronts, lit shop windows and a wet road reflecting the towers."><p class="micro">Evening view, after <code>f3d build</code></p></div>`,
        note: "The masonry, the wet road and the clouds come from Studio. The source asks for none of them.",
      }),
    }) +
      section({
        id: "when",
        title: "What Studio adds, *and when*.",
        kicker: "Studio looks for a handful of patterns. Each one turns on a specific effect, and a scene that matches none of them still gets exposure and contact shading.",
        body: `<div class="rules reveal" role="table" aria-label="What Studio adds"><div class="row head" role="row"><span role="columnheader">Your scene has</span><span role="columnheader">Studio adds</span></div>${rules
          .map(([w, x]) => `<div class="row" role="row"><span role="cell">${copy(w)}</span><span role="cell">${copy(x)}</span></div>`)
          .join("")}</div><p class="aside reveal">These are guesses about what you meant, and a guess can be wrong. When you’d rather keep the look you wrote, build for <a class="txt" href="#match">matching</a> instead. Studio adapts published techniques, and the <a class="txt" href="${repo}#readme">README</a> credits each source.</p>`,
      }),
  );

/* ---------- 02 Match ---------- */
const cls = (e: { mean: number; max: number }) => (e.max === 0 ? "s" : e.mean < 1 ? "u" : e.mean < 3 ? "m" : "f");
const strictRow = (label: string, r: typeof facts.strict.webgpu) => `
<div class="meter"><p class="micro">${label}</p><p class="big num">${r.pass}<span> of ${r.total}</span></p><div class="gauge" aria-hidden="true"><i style="width:${((r.pass / r.total) * 100).toFixed(1)}%"></i></div><ul>${r.outside
  .map((o) => `<li><code>${o.name}</code> ${o.status === "reference-error" ? "the reference page itself failed to render" : `${(o.share! * 100).toFixed(2)}% of pixels over`}</li>`)
  .join("")}</ul></div>`;

const match = () =>
  chapter(
    {
      ...C.match,
      title: "Or keep the look and *swap the renderer*.",
      thesis: "Build with `--route-webgl-renderer`, or `--route-webgpu-renderer` for apps on `WebGPURenderer`, and you get the new renderer without Studio. It then aims to draw the frame stock Three.js draws. We checked that across the official examples.",
    },
    `<section class="sec" id="examples" aria-label="Official examples"><div class="wrap">${figure({
      name: "examples",
      todo: `Point at a square, or tap it. Each is one official example drawn by the new renderer and compared with the same example on stock Three.js r186.`,
      tag: `${ex.total} examples`,
      body: `<div class="ex-read" data-read aria-live="polite"><p class="ex-name">Mean difference per channel, in levels out of 255</p><p class="ex-val num" data-val>${bins.same} identical · ${ex.underOne} under one level</p></div>
<div class="ex-grid" data-grid tabindex="0" role="group" aria-label="${ex.total} examples, sorted from identical to most different. Use the arrow keys to move between them.">${ex.list
        .map((e) => `<i class="${cls(e)}" data-n="${e.name}" data-m="${e.mean}" data-x="${e.max}"></i>`)
        .join("")}</div>
<ul class="legend">${[
        ["s", "Identical", bins.same],
        ["u", "Under 1 level", bins.under],
        ["m", "1 to 3 levels", bins.some],
        ["f", "3 levels or more", bins.far],
      ]
        .map(([c, t, k]) => `<li><i class="${c}"></i>${t}<b class="num">${k}</b></li>`)
        .join("")}</ul>
<details class="all"><summary>All ${ex.total} results as a list</summary><ol>${ex.list
        .map((e) => `<li><a href="https://threejs.org/examples/#${e.name}">${e.name}</a><span class="num">${e.mean.toFixed(2)}</span></li>`)
        .join("")}</ol></details>`,
      note: `Headless ${ex.agents.join(", ").replace("/", " ")} on an Apple M5 Ultra. None of the ${ex.total} pages created a WebGL context, so every frame came from the new renderer. The largest gap is \`${worst.name}\`, at ${worst.mean.toFixed(1)} levels on average.`,
    })}</div></section>` +
      section({
        id: "strict",
        title: "A stricter *test*.",
        kicker: "The scenario suite passes a frame only if no more than 0.10% of its pixels differ by more than 4 levels. Here is every scenario that missed.",
        body: `<div class="meters reveal">${strictRow("Against Three.js’s WebGPURenderer", facts.strict.webgpu)}${strictRow("Against Three.js’s WebGLRenderer", facts.strict.webgl)}</div><p class="aside reveal">Chrome 158 on an Apple M5 Ultra.</p>`,
      }),
  );

/* ---------- 03 Build ---------- */
const term = `<span class="p">$</span> f3d build high-street/index.html --standalone --out high-street.html
standalone (browser, 1 file)
Output high-street.html
Report high-street.f3d-report.json
Substituted the general WebGPU renderer. Compiled 0 numeric kernels. No acceleration verified.
<span class="p">$</span> jq '.application.renderer_route | {routed, reason}' high-street.f3d-report.json
{
  "routed": true,
  "reason": "routed"
}`;

const routeRules: [key: string, label: string][] = [
  ["context", "Reads `renderer.getContext()`"],
  ["maxTextures", "Reads `renderer.capabilities.maxTextures`"],
  ["picking", "Renders into an integer target for picking"],
  ["inspector", "Loads Three.js’s Inspector"],
  ["anisotropy", "Calls `capabilities.getMaxAnisotropy()`"],
  ["copy", "Copies the framebuffer into a texture"],
  ["composer", "Runs its own post-processing passes"],
  ["hud", "Sets `autoClear = false` to draw a HUD on top"],
];

const build = () =>
  chapter(
    {
      ...C.build,
      title: "Build it with *one command*.",
      thesis: "`f3d build` reads your page and everything it imports, decides what the new renderer can take over, and writes a new page. A JSON report beside it says what changed and why, so a CI job can read it.",
    },
    `<section class="sec" id="terminal" aria-label="A real build"><div class="wrap">${figure({
      name: "terminal",
      todo: "A real build of High Street, recorded on 17 December 2026.",
      tag: "Terminal",
      className: "term",
      body: `<div class="term-bar" aria-hidden="true"><i></i><i></i><i></i></div><pre tabindex="0" aria-label="Terminal output"><code>${term}</code></pre>`,
      note: "Paths shortened. The CLI prints “No acceleration verified” on every build, because nothing has been shown to be faster yet.",
    })}</div></section>` +
      section({
        id: "route",
        title: "Will your app *qualify*?",
        kicker: "The build takes over a renderer only when it can see everything your code does with it. Code that reaches past Three.js into WebGL keeps your original renderer, and code that composes its own frames keeps the look it wrote.",
        body: figure({
          name: "route",
          todo: "Tick what your app does. These are the rules the build applies, as its tests state them.",
          tag: "Interactive",
          className: "route",
          body: `<fieldset class="checks"><legend class="micro">Your app creates a <code>WebGLRenderer</code> and…</legend>${routeRules
            .map(([k, l]) => `<label><input type="checkbox" data-rule="${k}"><span class="box" aria-hidden="true">${icon("check")}</span><span>${copy(l)}</span></label>`)
            .join("")}</fieldset>
<div class="verdict" data-verdict aria-live="polite"><div><p class="micro">Renderer</p><p class="v" data-renderer>FrankenThreeD WebGPU</p></div><div><p class="micro">Look</p><p class="v" data-look>Studio</p></div><div class="why"><p class="micro">The report says</p><p><code data-reason>"reason": "routed"</code></p><p class="explain" data-explain>Nothing stands in the way, so the build routes the renderer and Studio relights the scene.</p></div></div>`,
          note: "Want stock Three.js untouched? `--visual-preset parity` leaves your renderer alone.",
        }),
      }),
  );

/* ---------- 04 Ship ---------- */
const ship = () => {
  const street = download("high-street");
  const baths = download("winter-baths");
  const parts = modules("high-street");
  const sum = parts.groups.reduce((s, g) => s + g.bytes, parts.other);
  const rows = [...parts.groups, { label: "Loader and scene helpers", bytes: parts.other }];
  return chapter(
    {
      ...C.ship,
      title: "The whole app in *one file*.",
      thesis: "Add `--standalone` and the build packs the renderer, its shaders, your code and your images into a single HTML file. It needs no server logic and fetches nothing at startup, so any static host can serve it.",
    },
    section({
      id: "file",
      title: "What’s inside *High Street*.",
      kicker: `The packed file is ${mb(street.studio)}, or ${mb(street.studioGzip)} compressed. Nearly all of it is the renderer, which every app shares; the page itself is a rounding error.`,
      body: figure({
        name: "bytes",
        todo: "The modules in the High Street build, by size.",
        tag: "Measured",
        body: `<div class="stack" aria-hidden="true">${rows
          .map((r, i) => `<i style="flex:${Math.max(r.bytes / sum, 0.004)}" class="k${i}"></i>`)
          .join("")}</div><table class="data"><thead><tr><th scope="col">Module</th><th scope="col">Size</th><th scope="col">Share</th></tr></thead><tbody>${rows
          .map(
            (r, i) =>
              `<tr><th scope="row"><i class="dot k${i}" aria-hidden="true"></i>${r.label}</th><td class="num">${r.bytes > 1e5 ? mb(r.bytes, 2) : kb(r.bytes)}</td><td class="num">${((r.bytes / sum) * 100).toFixed(r.bytes / sum < 0.01 ? 2 : 1)}%</td></tr>`,
          )
          .join("")}</tbody></table>
<div class="csp"><p class="micro">The report also lists the Content-Security-Policy sources the file needs</p><pre tabindex="0"><code><span class="p">$</span> jq -c '.application.single_html.cspSources' high-street.f3d-report.json
{"script-src":["'sha256-ltkwe5Rn/ORQ…'","'wasm-unsafe-eval'","blob:","data:"],
 "style-src":["'sha256-VCrUbAnk07ds…'"]}</code></pre></div>
<div class="cta"><a class="btn" href="/scenes/high-street/studio.html" download="high-street.html">${icon("save")}Download High Street<small>${mb(street.studio)}</small></a><a class="btn" href="/scenes/winter-baths/studio.html" download="winter-baths.html">${icon("save")}Download Winter Baths<small>${mb(baths.studio)}</small></a></div>`,
        note: `Hashes shortened. Winter Baths carries ${mb(baths.images)} of photographs as well. Both files run when opened straight from disk in a browser with WebGPU.`,
      }),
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
      thesis: "With `--specialize-numeric`, the build compiles plain array loops into WebAssembly. Before a compiled loop writes anything it checks its inputs, and if a check fails your original JavaScript runs instead, exactly once. This is opt-in, and it hasn’t been shown to be faster.",
    },
    `<section class="sec" id="kernel" aria-label="A guarded kernel"><div class="wrap">${figure({
      name: "guard",
      todo: "Slide `x` along the array. Where it overlaps `y`, the loop reads values it has just written, so the Wasm kernel steps aside.",
      tag: "Real Wasm",
      body: `<pre class="line"><code>${escape(kernelSource)}</code></pre>
<div class="lane" data-lane data-src="${kernelUrl}"><div class="wins"><span class="win y" data-y>y</span><span class="win x" data-x>x</span></div>${cells("before")}</div>
<label class="slide"><span class="micro">Where <code>x</code> starts</span><input type="range" min="0" max="6" step="1" value="1" data-at aria-valuetext="x starts at element 2"></label>
<div class="out"><div><p class="micro">After <code>shift(x, y, 1)</code></p>${cells("after")}</div><div class="naive" data-naive-row><p class="micro">What a kernel that ignored the overlap would write</p>${cells("naive")}</div></div>
<div class="path" data-path aria-live="polite"><p class="v" data-verdict>This figure runs a real Wasm kernel, so it needs JavaScript.</p><p class="count num" data-count></p></div>`,
      note: `The kernel is ${kernelBytes} bytes, compiled from the line above by FrankenThreeD’s numeric compiler when this site was built. The guard and fallback are its runtime, unmodified. That compiler is JavaScript; none of this is Rust.`,
    })}</div></section>`,
  );

/* ---------- 06 Status ---------- */
const gates: [name: string, text: string][] = [
  ["Foundation", "Real task execution, wakeups and cancellation in Safari and Chrome, and a legal WebGPU bridge."],
  ["Bridge", "The chosen way of driving WebGPU has to win on matched workloads after paying its own overhead."],
  ["First product", "Two complete examples transformed with every control intact, at 2× or better on a phone and on the M5."],
  ["Generalization", "The same again on applications held out from development, and on a discrete GPU."],
  ["Final", "Every upstream and integration test, every performance condition."],
];
const cubes = facts.cubes;
const h2 = facts.h2.find((l) => l.startsWith("| `H2`"))!.split("|").map((s) => s.trim());

const status = () =>
  chapter(
    {
      ...C.status,
      title: "Early, and *not faster yet*.",
      thesis: "The project’s plan sets five kill gates that decide whether it continues as a faster renderer. None has closed. Both speed results so far are below 1×, and both came from a shared machine.",
    },
    section({
      id: "speed",
      title: "Speed, *measured*.",
      kicker: "Frames per second, median, stock Three.js r186 against the FrankenThreeD build of the same page.",
      body: `<div class="scroll reveal" tabindex="0" role="region" aria-label="Speed results"><table class="data"><thead><tr><th scope="col">Page</th><th scope="col">Stock</th><th scope="col">FrankenThreeD</th><th scope="col">Ratio, 95% interval</th></tr></thead><tbody>
<tr><th scope="row">Interactive Cubes, ${cubes.size.join("×")}, Studio look</th><td class="num" data-label="Stock">${cubes.stock.toFixed(1)}</td><td class="num" data-label="FrankenThreeD">${cubes.studio.toFixed(1)}</td><td class="num" data-label="Ratio">${cubes.ratio[0]!.toFixed(2)}× (${cubes.ratio[1]!.toFixed(2)}–${cubes.ratio[2]!.toFixed(2)})</td></tr>
<tr><th scope="row">Marching Cubes, 192×144</th><td class="num" data-label="Stock">${Number(h2[3]).toFixed(1)}</td><td class="num" data-label="FrankenThreeD">${Number(h2[4]).toFixed(1)}</td><td class="num" data-label="Ratio">0.98× (0.95–1.03)</td></tr>
</tbody></table></div><p class="aside reveal">Apple M5 Ultra, Chrome, with other work running. Studio draws far more than stock in the first row, so that row measures its cost rather than a like-for-like race. There are no phone or discrete-GPU timings yet.</p>`,
    }) +
      section({
        id: "gates",
        title: "Five gates, *none closed*.",
        kicker: "If these fail, the project doesn’t launch as a performance replacement. The first one can stop it long before full compatibility.",
        body: `<ol class="gates reveal">${gates.map(([g, t], i) => `<li><span class="num">${i + 1}</span><div><h4>${g}</h4><p>${t}</p></div><em>Open</em></li>`).join("")}</ol>`,
      }) +
      section({
        id: "rust",
        title: "What’s Rust, and *what isn’t*.",
        kicker: "The workspace has 11 Rust crates, none of which use `unsafe`. At build time they read your app and write the report.",
        body: `<div class="two reveal"><p>The page a default build writes contains no Rust. Its renderer is JavaScript and WGSL on WebGPU, and the numeric kernels above come from a compiler written in JavaScript.</p><p>Rust compiled to WebAssembly ships only when you ask for it with <code>--specialize-rust-core</code>. Three.js stays pinned at r186, commit <code>148ef33</code>, and the census of its ${n(3647)} public symbols is an inventory, not a coverage score.</p></div>`,
      }),
  );

/* ---------- Closing ---------- */
const steps = `git clone ${repo}
cd franken_threed
npm ci --prefix tools
cargo build -p f3d-cli --locked
target/debug/f3d build ./app/index.html --out ./dist
target/debug/f3d serve ./dist --port 8080`;
const closing = () => `
<section class="close" id="start" aria-labelledby="start-title"><div class="wrap"><div class="close-copy reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span>Try it</p><h2 class="d2" id="start-title">${title("Point it at *your* scene.")}</h2>
<p class="lede">FrankenThreeD targets Three.js r186. You need Rust, Node and a Chrome with WebGPU. Build the CLI from the repository, then give it the page you already have.</p></div>
<div class="steps reveal"><pre tabindex="0" aria-label="Commands"><code>${escape(steps)}</code></pre><button type="button" class="btn sm copy" data-copy="${escape(steps)}">${icon("copy")}<span>Copy</span></button></div>
<div class="cta reveal"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="${repo}/blob/main/COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENTHREED.md">Read the design plan${icon("out")}</a></div></div></section>`;

export function home(a: Asset, kernel: { url: string; bytes: number }) {
  return hero(a) + relight(a) + match() + build() + ship() + guard(kernel.url, kernel.bytes) + status() + closing();
}
