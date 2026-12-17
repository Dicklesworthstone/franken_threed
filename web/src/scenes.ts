/**
 * Builds the live scenes. Each comes from one ordinary Three.js page, published twice:
 *
 *   stock.html   the page as written, running the pinned Three.js r186 from its own files
 *   studio.html  the same page through FrankenThreeD's default build, packed as one file
 *
 *   bun src/scenes.ts            # needs the pinned checkout in ../upstream/three.js
 *
 * Every run writes a new folder under .scenes/ and then points scenes/manifest.json at it. Nothing is cleared.
 */
import { $ } from "bun";
import { copyFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";

const web = resolve(import.meta.dir, "..");
const repo = resolve(web, "..");
const three = join(repo, "upstream/three.js/build");
const MAP = /(<script type="importmap">)\{[^<]*\}(<\/script>)/;
const mapped = (to: string) => `$1{"imports":{"three":"${to}"}}$2`;

interface Scene {
  id: string;
  source: string;
  /** Photographs the page loads, with the largest width it can use and a JPEG quality. */
  images: [file: string, width: number, quality: number][];
}
const scenes: Scene[] = [
  { id: "high-street", source: join(web, "scenes/high-street"), images: [] },
  {
    id: "winter-baths",
    source: join(repo, "examples/winter-baths"),
    images: [
      // The page draws the panorama into a 4096 px canvas, so a larger file adds only download time.
      ["snowy_forest_path_01.jpg", 4096, 80],
      ["granite_tile_03_diff_1k.jpg", 1024, 80],
      ["granite_tile_03_nor_gl_1k.jpg", 1024, 88],
      ["japanese_cedar_planks_diff_1k.jpg", 1024, 80],
    ],
  },
];

const sha = (file: string) => new Bun.CryptoHasher("sha256").update(readFileSync(file)).digest("hex");
const commit = (await $`git -C ${repo} rev-parse HEAD`.text()).trim();
// The compiler and renderer live in tools/ and crates/. Uncommitted work there makes the build unrepeatable.
const edited = (await $`git -C ${repo} status --porcelain -- tools crates examples`.text())
  .split("\n")
  .filter(Boolean)
  .map((l) => l.slice(3));
const id = `${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "")}-${commit.slice(0, 8)}`;
const root = join(web, ".scenes", id);

async function build(scene: Scene) {
  const staged = join(root, "source", scene.id);
  const out = join(root, scene.id);
  mkdirSync(staged, { recursive: true });
  mkdirSync(out, { recursive: true });
  const html = readFileSync(join(scene.source, "index.html"), "utf8");
  if (!MAP.test(html)) throw Error(`${scene.id}: no import map to point at Three.js`);
  writeFileSync(join(staged, "index.html"), html.replace(MAP, mapped("/upstream/three.js/build/three.module.js")));
  for (const [file, width, quality] of scene.images) {
    await $`sips -s format jpeg -s formatOptions ${quality} --resampleWidth ${width} ${join(scene.source, file)} --out ${join(staged, file)}`.quiet();
    copyFileSync(join(staged, file), join(out, file));
  }
  writeFileSync(join(out, "stock.html"), html.replace(MAP, mapped("/scenes/three/three.module.js")));
  const entry = relative(repo, join(staged, "index.html"));
  const studio = join(out, "studio.html");
  const report = join(root, `${scene.id}.json`);
  const started = performance.now();
  await $`node tools/ingest/cli.mjs ${entry} --document-root . --package-root upstream/three.js --build-app ${join(root, "app", scene.id)} --pack-html ${studio} --output ${report}`
    .cwd(repo)
    .quiet();
  const seconds = (performance.now() - started) / 1000;
  const script = html.match(/<script type="module">([\s\S]*?)<\/script>/)![1]!;
  return {
    id: scene.id,
    sourceBytes: Buffer.byteLength(html),
    sourceLines: script.trim().split("\n").length,
    imageBytes: scene.images.reduce((n, [file]) => n + statSync(join(out, file)).size, 0),
    studioBytes: statSync(studio).size,
    studioSha256: sha(studio),
    buildSeconds: Math.round(seconds * 10) / 10,
  };
}

const built = await Promise.all(scenes.map(build));
mkdirSync(join(root, "three"), { recursive: true });
for (const file of ["three.module.js", "three.core.js"]) copyFileSync(join(three, file), join(root, "three", file));
const manifest = { build: id, commit, edited, scenes: Object.fromEntries(built.map((s) => [s.id, s])) };
writeFileSync(join(web, "scenes/manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
console.log(JSON.stringify(manifest, null, 2));
