/**
 * Builds the static site into out/.
 *
 * Each run writes a new folder and swaps it in, moving the old one to .previous/. A build that fails
 * half way leaves the last good site in place, and nothing is ever deleted.
 */
import { cpSync, existsSync, linkSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import manifest from "../scenes/manifest.json";
import { home, homeNav } from "./home";
import { coverageSection } from "./coverage";
import { examplesDescription, examplesNav, examplesPage } from "./examples";
import { origin, shell, type Shell } from "./layout";
import { icon } from "./parts";
import { compile } from "./kernel";

const root = resolve(import.meta.dir, "..");
const repo = resolve(root, "..");
const destination = resolve(root, process.env.OUT_DIR ?? "out");
const stamp = `${Date.now()}-${process.pid}`;
const out = join(root, ".previous", `building-${stamp}`);

function emit(path: string, data: string | Uint8Array) {
  const dest = join(out, path);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, data);
}
const hash = (data: string | Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);
const versions = new Map<string, string>();
/** A file's address with its content hash: /site.css from static/, /media/… from media/. */
function asset(file: string) {
  if (!versions.has(file)) {
    const disk = file.startsWith("/media/") ? join(root, file) : join(root, "static", file);
    versions.set(file, `${file}?v=${hash(readFileSync(disk))}`);
  }
  return versions.get(file)!;
}

/* ---------- The live scenes ---------- */
const scenes = join(root, ".scenes", manifest.build);
if (!existsSync(scenes)) throw Error(`${scenes} is missing: run \`bun run scenes\` first.`);
for (const name of [...Object.keys(manifest.scenes), "three"]) cpSync(join(scenes, name), join(out, "scenes", name), { recursive: true });
// Both projects ask for their licence to travel with their code.
emit("scenes/LICENSE.txt", readFileSync(join(repo, "LICENSE")));
emit("scenes/three/LICENSE.txt", readFileSync(join(repo, "upstream/three.js/LICENSE")));
// The Rust figures check FrankenThreeD's kernels against these stock addons, unmodified apart from where they find Three.js.
for (const [name, from] of [
  ["MarchingCubes", "objects/MarchingCubes.js"],
  ["RoomEnvironment", "environments/RoomEnvironment.js"],
] as const) {
  const text = readFileSync(join(repo, "upstream/three.js/examples/jsm", from), "utf8");
  if (!text.includes("from 'three';")) throw Error(`${from} no longer imports 'three' the way the copy expects.`);
  emit(`scenes/three/addons/${name}.js`, text.replaceAll("from 'three';", "from '../three.module.js';"));
}

/* ---------- FrankenThreeD's Rust runtime, compiled to Wasm ---------- */
// The wasm-bindgen package `f3d-runtime` builds for the browser (AGENTS.md: out/browser-probe). The figures
// bundle its JavaScript glue; the binary is served as it is.
const runtimeDir = join(repo, "out/browser-probe");
if (!existsSync(join(runtimeDir, "f3d_runtime_bg.wasm"))) throw Error(`${runtimeDir} has no f3d_runtime_bg.wasm: build the f3d-runtime browser package first.`);
const runtimeWasm = readFileSync(join(runtimeDir, "f3d_runtime_bg.wasm"));
const runtime = { url: `/assets/f3d-runtime.${hash(runtimeWasm)}.wasm`, bytes: runtimeWasm.length, gzip: Bun.gzipSync(runtimeWasm, { level: 9 }).length };
emit(runtime.url, runtimeWasm);

/* ---------- Styles and scripts ---------- */
const css = readFileSync(join(root, "static/home.css"), "utf8");
const homeCss = `/home.${hash(css)}.css`;
emit(homeCss, css);

const figureDir = join(root, "src/figures");
const figures = readdirSync(figureDir)
  .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts") && f !== "lib.ts")
  .map((f) => f.slice(0, -3))
  .sort();
const bundle = await Bun.build({
  plugins: [
    {
      name: "figures",
      setup(b) {
        b.onResolve({ filter: /^virtual:figures$/ }, () => ({ path: "virtual:figures", namespace: "figures" }));
        b.onLoad({ filter: /.*/, namespace: "figures" }, () => ({
          contents: `export const figures = {${figures
            .map((n) => `${JSON.stringify(n)}: () => import(${JSON.stringify(join(figureDir, `${n}.ts`))})`)
            .join(",")}};`,
          loader: "js",
        }));
      },
    },
  ],
  entrypoints: [join(root, "src/client/home.ts")],
  // Three.js and its addons are files on the site, loaded by the Rust figures at run time.
  external: ["/scenes/*"],
  target: "browser",
  format: "esm",
  splitting: true,
  minify: true,
  naming: { entry: "[name]-[hash].[ext]", chunk: "[name]-[hash].[ext]" },
});
if (!bundle.success) throw new AggregateError(bundle.logs, "The figures did not bundle");
let client = "";
for (const file of bundle.outputs) {
  const path = `/assets/${file.path.replace(/^\.?\//, "")}`;
  if (file.kind === "entry-point") client = path;
  emit(path, new Uint8Array(await file.arrayBuffer()));
}

/* ---------- The guard figure's kernel, compiled by FrankenThreeD itself ---------- */
const wasm = compile();
const kernel = { url: `/assets/shift.${hash(wasm)}.wasm`, bytes: wasm.length };
emit(kernel.url, wasm);

/* ---------- Pages ---------- */
const js = `<script>document.documentElement.classList.add("js")</script>`;
const share = {
  src: asset("/media/share/home.jpg"),
  x: asset("/media/share/home-x.jpg"),
  alt: "FrankenThreeD: Three.js, rebuilt for WebGPU. A street scene split by a stitched seam, flat stock Three.js on the left and the f3d build with wet stone and a sky on the right.",
};
const page = (path: string, o: Omit<Shell, "version" | "share"> & { share?: Shell["share"] }) => emit(path, shell({ share, ...o, version: asset }));
const coverage = await coverageSection((png) => {
  const url = `/assets/fern.${hash(png)}.png`;
  emit(url, png);
  return url;
});
page("index.html", {
  path: "/",
  title: "FrankenThreeD · Three.js, rebuilt for WebGPU",
  body: home(asset, kernel, runtime, coverage),
  nav: homeNav,
  // If the script fails to load, the page falls back to what it shows without one.
  head: `${js}<link rel="stylesheet" href="${homeCss}"><link rel="modulepreload" href="${client}"><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`,
});
page("examples/index.html", {
  path: "/examples/",
  title: "Forty Three.js examples, relit",
  description: examplesDescription,
  body: examplesPage(asset),
  nav: examplesNav,
  share: {
    src: asset("/media/share/examples.jpg"),
    x: asset("/media/share/examples-x.jpg"),
    alt: "Forty Three.js examples, relit. Littlest Tokyo split by a stitched seam, stock Three.js r186 on the left and the f3d build with Studio on the right.",
  },
  head: `${js}<link rel="stylesheet" href="${homeCss}"><link rel="modulepreload" href="${client}"><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`,
});
page("404.html", {
  path: "/404/",
  title: "Page not found",
  body: `<section class="missing"><div class="wrap"><p class="kick"><span class="joint on" aria-hidden="true"></span>404</p><h1 class="d2">Nothing to <em class="g">render</em> here.</h1><p class="lede">This address has no page behind it. The scenes and the documentation are all on the front page.</p><div class="cta"><a class="btn go" href="/">Go to the front page${icon("right")}</a></div></div></section>`,
  head: `${js}<link rel="stylesheet" href="${homeCss}">`,
  solid: true,
});

/* ---------- Files ---------- */
cpSync(join(root, "static"), out, { recursive: true, filter: (from) => !from.endsWith("home.css") });
cpSync(join(root, "media"), join(out, "media"), { recursive: true });
// The forty live example pairs (src/live.ts) run to hundreds of megabytes, so each build links them in place.
const liveFiles = join(root, "live");
if (!existsSync(liveFiles)) throw Error(`${liveFiles} is missing: run \`bun src/live.ts\` first.`);
for (const name of new Bun.Glob("**/*").scanSync({ cwd: liveFiles, onlyFiles: true, dot: false })) {
  if (name.endsWith(".f3d-report.json")) continue;
  const dest = join(out, "live", name);
  mkdirSync(dirname(dest), { recursive: true });
  linkSync(join(liveFiles, name), dest);
}
emit("live/studio/LICENSE.txt", readFileSync(join(repo, "LICENSE")));
for (const [font, pkg, file] of [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
] as const) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  emit(`fonts/${font}.woff2`, readFileSync(join(dir, "files", `${file}.woff2`)));
  emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
}
emit("sitemap.xml", `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>${origin}/</loc></url><url><loc>${origin}/examples/</loc></url></urlset>`);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);

const previous = join(root, ".previous", `out-${stamp}`);
const had = existsSync(destination);
if (had) renameSync(destination, previous);
try {
  renameSync(out, destination);
} catch (error) {
  if (had && !existsSync(destination)) renameSync(previous, destination);
  throw error;
}
console.log(`Built ${destination} with scenes from ${manifest.build}${manifest.edited.length ? ` (${manifest.edited.length} uncommitted source files)` : ""}; client ${client}.`);
