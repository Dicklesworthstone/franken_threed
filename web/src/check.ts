/**
 * Checks the built site before it ships: every page has one h1, a title and a description, no template
 * leaked `undefined` or `NaN`, ids are unique, anchors have targets, local links and images resolve,
 * every image reserves its space, and the live scenes carry their licences.
 */
import { existsSync, readdirSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, process.env.OUT_DIR ?? "out");
const problems: string[] = [];

const walk = (dir: string): string[] =>
  readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? walk(path) : [path];
  });

const files = walk(out);
// The scenes are applications in their own right, built elsewhere. The checks below are about our pages.
const ours = (f: string) => !/^(?:scenes|live)\//.test(relative(out, f));
const pages = files.filter((f) => f.endsWith(".html") && ours(f));
const local = (url: string) => !/^(?:[a-z]+:|\/\/|#|data:)/i.test(url);
const resolves = (url: string) => {
  const path = decodeURI(url.split(/[?#]/)[0]!);
  if (path === "" || path === "/") return existsSync(join(out, "index.html"));
  const target = join(out, path);
  return existsSync(target) && (statSync(target).isFile() || existsSync(join(target, "index.html")));
};

for (const page of pages) {
  const html = await Bun.file(page).text();
  const name = relative(out, page);
  const markup = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/g, "");
  const text = markup.replace(/<[^>]+>/g, " ");
  const h1 = markup.match(/<h1\b/g)?.length ?? 0;
  if (h1 !== 1) problems.push(`${name}: ${h1} h1 elements`);
  if (!/<title>[^<]+<\/title>/.test(html)) problems.push(`${name}: no title`);
  if (!/<meta name="description" content="[^"]{40,170}"/.test(html)) problems.push(`${name}: the description should run 40 to 170 characters`);
  for (const bad of ["undefined", "NaN", "[object Object]"])
    if (text.includes(bad) || markup.includes(`="${bad}"`)) problems.push(`${name}: "${bad}" in the markup`);
  if (text.includes("—")) problems.push(`${name}: an em dash in the copy, near "${text.slice(text.indexOf("—") - 40, text.indexOf("—") + 20).trim()}"`);
  let level = 0;
  for (const [, n] of markup.matchAll(/<h([1-6])\b/g)) {
    if (Number(n) > level + 1) problems.push(`${name}: h${n} follows h${level}`);
    level = Number(n);
  }
  const ids = [...markup.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]!);
  const seen = new Set<string>();
  for (const id of ids) {
    if (seen.has(id)) problems.push(`${name}: duplicate id #${id}`);
    seen.add(id);
  }
  for (const [, list] of markup.matchAll(/\saria-(?:labelledby|controls|describedby)="([^"]+)"/g))
    for (const id of list!.split(" ")) if (!seen.has(id)) problems.push(`${name}: aria reference #${id} has no target`);
  for (const [, url] of markup.matchAll(/\s(?:href|src|data-src|data-live|data-stock)="([^"]+)"/g)) {
    if (url!.startsWith("#")) {
      if (url!.length > 1 && !seen.has(url!.slice(1))) problems.push(`${name}: anchor ${url} has no target`);
    } else if (local(url!) && !resolves(url!)) problems.push(`${name}: ${url} does not resolve`);
  }
  // The viewer reads its pictures and live pages from JSON, which the pass above strips with the scripts.
  for (const [, json] of html.matchAll(/<script type="application\/json" data-scenes>([\s\S]*?)<\/script>/g))
    for (const [, url] of json!.matchAll(/"(\/[^"]*)"/g)) if (!resolves(url!)) problems.push(`${name}: ${url} in the viewer data does not resolve`);
  for (const [, set] of markup.matchAll(/\ssrcset="([^"]+)"/g))
    for (const part of set!.split(",")) if (!resolves(part.trim().split(" ")[0]!)) problems.push(`${name}: ${part.trim()} does not resolve`);
  for (const [tag] of markup.matchAll(/<img\b[^>]*>/g)) {
    if (!/\salt="/.test(tag)) problems.push(`${name}: an image without alt text: ${tag.slice(0, 90)}`);
    if (!/\swidth="\d+"/.test(tag) || !/\sheight="\d+"/.test(tag)) problems.push(`${name}: an image that reserves no space: ${tag.slice(0, 90)}`);
  }
}

for (const css of files.filter((f) => f.endsWith(".css") && ours(f))) {
  const text = (await Bun.file(css).text()).replace(/url\((["'])data:[\s\S]*?\1\)/g, "");
  for (const [, url] of text.matchAll(/url\(["']?([^"')]+)["']?\)/g))
    if (local(url!) && !resolves(url!.startsWith("/") ? url! : `/${relative(out, join(css, "..", url!))}`))
      problems.push(`${relative(out, css)}: ${url} does not resolve`);
}

for (const needed of ["scenes/LICENSE.txt", "scenes/three/LICENSE.txt", "live/studio/LICENSE.txt", "live/three/LICENSE", "robots.txt", "sitemap.xml", "icon.svg"])
  if (!existsSync(join(out, needed))) problems.push(`${needed} is missing`);
// Workers static assets refuse files over 25 MiB.
for (const f of files) if (statSync(f).size > 25 * 1024 ** 2) problems.push(`${relative(out, f)} is over 25 MiB`);

if (problems.length) {
  console.error(problems.map((p) => `  ✗ ${p}`).join("\n"));
  console.error(`check: ${problems.length} problem${problems.length > 1 ? "s" : ""} in ${relative(root, out)}/`);
  process.exit(1);
}
console.log(`check: ${pages.length} pages, ${files.length} files, all links, ids and images resolve`);
