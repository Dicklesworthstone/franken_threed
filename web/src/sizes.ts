/**
 * Byte counts for the page, measured from the scene builds rather than typed in.
 */
import { gzipSync } from "bun";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import manifest from "../scenes/manifest.json";

const root = join(resolve(import.meta.dir, ".."), ".scenes", manifest.build);
const size = (path: string) => statSync(join(root, path)).size;
const gzip = (...paths: string[]) => paths.reduce((n, p) => n + gzipSync(readFileSync(join(root, p)), { level: 9 }).length, 0);

/** What the browser downloads to run one scene both ways, compressed the way a server would. */
export function download(id: keyof typeof manifest.scenes) {
  const scene = manifest.scenes[id];
  const images = scene.imageBytes;
  return {
    studio: size(`${id}/studio.html`),
    studioGzip: gzip(`${id}/studio.html`),
    stockGzip: gzip(`${id}/stock.html`, "three/three.module.js", "three/three.core.js") + images,
    images,
  };
}

const GROUPS: [label: string, test: RegExp][] = [
  ["Renderer core", /^f3d-renderer-runtime/],
  ["Environment, sky and background", /environment|background|pmrem/],
  ["Lighting, culling and fog", /lighting|cull|fog/],
  ["Your page", /^inline_|\.html$/],
];

/** The High Street build, module by module, grouped the way the page explains it. */
export function modules(id: keyof typeof manifest.scenes) {
  const dir = join(root, "app", id);
  const walk = (d: string): string[] =>
    readdirSync(d).flatMap((n) => (statSync(join(d, n)).isDirectory() ? walk(join(d, n)) : [join(d, n)]));
  const totals = new Map<string, number>(GROUPS.map(([g]) => [g, 0]));
  let other = 0;
  for (const file of walk(dir)) {
    const name = file.slice(dir.length + 1).split("/").pop()!;
    const group = GROUPS.find(([, t]) => t.test(name))?.[0];
    if (group) totals.set(group, totals.get(group)! + statSync(file).size);
    else other += statSync(file).size;
  }
  return { groups: [...totals].map(([label, bytes]) => ({ label, bytes })), other };
}

export const mb = (bytes: number, digits = 1) => `${(bytes / 1e6).toFixed(digits)} MB`;
export const kb = (bytes: number) => `${(bytes / 1e3).toFixed(1)} KB`;
