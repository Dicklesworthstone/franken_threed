/**
 * Takes the 40-example Studio review (stock Three.js r186 against the latest Studio build) into the site.
 *
 *   bun src/studio40.ts <gallery.html> <measurements.csv>
 *
 * The gallery embeds every capture as a PNG in its `deck`: src[0] stock, src[1] the current Studio build,
 * src[2] the previous one; `alt` holds a second viewpoint for some scenes. This writes the stock and current
 * pair for each viewpoint to media/examples/ as WebP, full size and as a thumbnail, and the scene list with
 * its measurements to src/data/studio40.json. The gallery itself stays out of the repository.
 */
import { $ } from "bun";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { tmpdir } from "node:os";

const [galleryPath, csvPath] = process.argv.slice(2);
if (!galleryPath || !csvPath) throw Error("usage: bun src/studio40.ts <gallery.html> <measurements.csv>");
const root = resolve(import.meta.dir, "..");
const media = join(root, "media/examples");
mkdirSync(media, { recursive: true });

const html = readFileSync(galleryPath, "utf8");
const start = html.indexOf("const deck=");
const end = html.indexOf("];\nconst el=", start);
if (start < 0 || end < 0) throw Error("No `deck` array in the gallery");
interface Entry { slug: string; title: string; route: string; src: string[]; alt?: string[]; note?: string }
const deck: Entry[] = JSON.parse(html.slice(start + "const deck=".length, end + 1));
const labels = html.match(/const labels=(\[[^\]]+\])/)?.[1];
if (labels !== '["Stock Three.js","Studio · Key Light","Studio · Horizon"]') throw Error(`Unexpected capture order ${labels}`);

/* ---------- Measurements ---------- */
const rows = readFileSync(csvPath, "utf8").trim().split("\n").map((line) => [...line.matchAll(/"([^"]*)"/g)].map((m) => m[1]!));
const head = rows[0]!;
const col = (name: string) => {
  const i = head.indexOf(name);
  if (i < 0) throw Error(`No ${name} column`);
  return i;
};
const byFile = new Map(rows.slice(1).map((r) => [r[col("Example")]!.replace(/\.html$/, ""), r]));

/* ---------- Captures ---------- */
const scratch = join(tmpdir(), `studio40-${process.pid}`);
mkdirSync(scratch, { recursive: true });
let bytes = 0;
async function write(png64: string, name: string) {
  const png = join(scratch, `${name}.png`);
  const buffer = Buffer.from(png64, "base64");
  if (buffer.readUInt32BE(16) !== 1440 || buffer.readUInt32BE(20) !== 900) throw Error(`${name} is not 1440×900`);
  writeFileSync(png, buffer);
  for (const [suffix, size] of [["", []], ["-sm", ["-resize", "720", "450"]]] as const) {
    const to = join(media, `${name}${suffix}.webp`);
    await $`cwebp -quiet -q 80 -m 6 -sharp_yuv ${size} ${png} -o ${to}`;
    bytes += statSync(to).size;
  }
}

const scenes = [];
for (const d of deck) {
  const row = byFile.get(d.slug);
  if (!row) throw Error(`${d.slug} has no row in the measurements`);
  if (row[col("Studio route")] !== d.route || row[col("Scene")] !== d.title) throw Error(`${d.slug}: the CSV and gallery disagree`);
  await write(d.src[0]!, `${d.slug}-stock`);
  await write(d.src[1]!, `${d.slug}-studio`);
  if (d.alt) {
    await write(d.alt[0]!, `${d.slug}-orbit-stock`);
    await write(d.alt[1]!, `${d.slug}-orbit-studio`);
  }
  scenes.push({
    slug: d.slug,
    title: d.title,
    route: d.route,
    orbit: Boolean(d.alt),
    mean: Number(row[col("Mean absolute RGB channel difference vs stock 0-255")]),
    changed: Number(row[col("Pixels with channel difference >=12 vs stock (%)")]),
  });
  process.stdout.write(".");
}
if (scenes.length !== 40) throw Error(`${scenes.length} scenes, expected 40`);

const sha = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");
writeFileSync(
  join(root, "src/data/studio40.json"),
  `${JSON.stringify(
    {
      source: { gallery: basename(galleryPath), gallerySha256: sha(galleryPath), measurements: basename(csvPath), measurementsSha256: sha(csvPath) },
      captured: "2026-12-17",
      build: "Studio, Key Light iteration (f3d-01-upstream-pin-and-census-nmf9)",
      three: "r186 at 148ef33ecb6d2502ff796d4554abd1549c95d519",
      machine: "Apple M5 Ultra, headless Chrome 159, Metal",
      size: [1440, 900],
      scenes,
    },
    null,
    1,
  )}\n`,
);
console.log(`\n${scenes.length} scenes, ${scenes.filter((s) => s.orbit).length} second viewpoints, ${Math.round(bytes / 1024 / 1024)} MB of WebP in media/examples`);
