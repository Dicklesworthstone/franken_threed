import assert from "node:assert/strict";
import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { runInNewContext } from "node:vm";
import test from "node:test";
import { parse } from "acorn";
import { packHtml } from "./pack_html.mjs";

function fixture(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-pack-html-"));
  for (const [name, bytes] of Object.entries(files)) {
    const file = path.join(root, name);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, bytes);
  }
  return { root, entry: path.join(root, "index.html"), out: path.join(root, "packed.html") };
}
function build(files, options) {
  const f = fixture(files),
    result = packHtml(f.entry, f.out, options);
  return { ...f, result, html: fs.readFileSync(f.out, "utf8") };
}
const dataText = (url) => Buffer.from(url.split(",")[1].split("#")[0], "base64").toString("utf8");
const mapOf = (html) =>
  JSON.parse(/<script type="importmap">([\s\S]*?)<\/script>/.exec(html)[1]).imports;
const cspHash = body => "'sha256-" + createHash("sha256").update(body).digest("base64") + "'";

test("large modules decode in bounded chunks without splitting UTF-8 or merging URL identities", async () => {
  // The emoji crosses the first byte boundary. Exercise every padding length.
  const prefix = "/*" + "x".repeat(65532) + "🌙" + "y".repeat(480000) + "*/export default 1;";
  const files = {"index.html": '<script type="module">import "./a.js";import "./a.js";import "./a.js?q";import "./b.js";import "./c.js";</script>',
    "a.js": prefix, "b.js": prefix + " ", "c.js": prefix + "  "};
  const {html, result} = build(files);
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)[1];
  assert.deepEqual(result.cspSources["script-src"], [cspHash(script), "blob:", "data:"]);
  assert.deepEqual(result.importMapBootstrap, {requiresResponseNonce: true, scriptHash: cspHash(script)});
  const call = parse(script, {ecmaVersion: "latest"}).body[0].expression;
  const payload = call.arguments[1];
  const modules = JSON.parse(script.slice(payload.start, payload.end));
  assert.equal(modules.length, 4);
  assert.equal(new Set(modules.map(([keys]) => keys[0])).size, 4);
  let decodedBytes = 0, base64Bytes = 0, chunkCount = 0;
  const sources = [];
  for (const [, mime, size, chunks] of modules) {
    assert.equal(mime, "text/javascript");
    const parts = chunks.map(chunk => Buffer.from(chunk, "base64"));
    assert.ok(parts.every(part => part.length > 0 && part.length <= 65536));
    const source = Buffer.concat(parts);
    assert.equal(source.length, size);
    sources.push(source.toString("utf8"));
    decodedBytes += size;
    base64Bytes += source.toString("base64").length;
    chunkCount += chunks.length;
  }
  assert.deepEqual(sources.sort(), [prefix, prefix, prefix + " ", prefix + "  "]);
  assert.deepEqual(result.blobModules, {moduleCount: 4, decodedBytes, base64Bytes, chunkCount, largestChunkBytes: 65535});
  assert.equal(result.outputBytes, Buffer.byteLength(html));
  const {payload: costs, estimatedPeakPayloadBytes, measuredPeakBytes} = result.startupMemory;
  assert.equal(costs.documentUtf16Bytes, 2 * html.length);
  assert.equal(costs.inlineSourceUtf16Bytes, 2 * script.length);
  assert.equal(costs.blobBase64Utf16Bytes, 2 * base64Bytes);
  assert.equal(costs.decodeScratchBytes, 65535);
  assert.equal(costs.atobStringUtf16Bytes, 131070);
  assert.equal(estimatedPeakPayloadBytes, Object.values(costs).reduce((a, b) => a + b));
  assert.equal(measuredPeakBytes, null);

  // Execute the emitted prelude with real Blob storage. Inspect the backing
  // buffer, since a tiny subarray could still retain a multi-MiB allocation.
  for (const fallback of [false, true]) {
    let imports;
    const allocations = [];
    const context = {
      Blob, URL, atob,
      Uint8Array: class extends Uint8Array {
        static get [Symbol.species]() { return Uint8Array; }
        constructor(length) {
          super(length);
          allocations.push(this.buffer.byteLength);
          if (fallback) this.setFromBase64 = undefined;
        }
      },
      document: {createElement: () => ({}), write() {},
        currentScript: {after(map) { imports = JSON.parse(map.textContent).imports; }}},
    };
    runInNewContext(script, context);
    const urls = modules.map(([keys]) => imports[keys[0]]);
    try {
      assert.deepEqual(allocations, [costs.decodeScratchBytes]);
      assert.equal(new Set(urls).size, 4);
      for (const [i, [keys, mime, size, chunks]] of modules.entries()) {
        const blob = resolveObjectURL(urls[i]);
        assert.ok(keys.every(key => imports[key] === urls[i]));
        assert.equal(blob.type, mime);
        assert.equal(blob.size, size);
        assert.deepEqual(Buffer.from(await blob.arrayBuffer()), Buffer.from(chunks.join(""), "base64"));
      }
    } finally {
      for (const url of urls) URL.revokeObjectURL(url);
    }
    const first = modules[0][3][0];
    for (const invalid of [first.slice(0, -2) + "==", first + "AAAA"])
      assert.throws(() => runInNewContext(script.replace(first, invalid), context), /Invalid packed module chunk/);
  }
});

test("large textual modules fit the byte limit without wrapping embedded Base64 again", async () => {
  const source = '/* </script><script>throw 1</script> <!-- 🌙\r\n\u2028\u2029 */\r\n' +
    'export const data = "data:application/wasm;base64,' + "AGFzbQEA".repeat(68000) + '";';
  const {html, result} = build({
    "index.html": '<script type="module">import "./runtime.js";</script>', "runtime.js": source,
  }, {maxBytes: 600000});
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)[1];
  const payloadNode = parse(script, {ecmaVersion: "latest"}).body[0].expression.arguments[1];
  assert.doesNotMatch(script.slice(payloadNode.start, payloadNode.end), /</);
  // A standalone file without an encoding declaration can open as Windows-1252.
  assert.equal(Buffer.byteLength(script), script.length);
  assert.equal(result.importMapBootstrap.scriptHash, cspHash(script));
  const payload = result.startupMemory.payload;
  assert.equal(result.blobModules.base64Bytes, 0);
  assert.equal(result.blobModules.textBytes, Buffer.byteLength(source));
  assert.equal(payload.blobTextUtf16Bytes, 2 * source.length);
  assert.equal(payload.decodeScratchBytes + payload.atobStringUtf16Bytes, 0);
  let imports;
  const context = {Blob, URL, document: {createElement: () => ({}), write() {},
    currentScript: {after(map) { imports = JSON.parse(map.textContent).imports; }}}};
  runInNewContext(script, context);
  const url = Object.values(imports).find(value => value.startsWith("blob:"));
  try {
    const blob = resolveObjectURL(url);
    assert.equal(blob.type, "text/javascript");
    assert.deepEqual(Buffer.from(await blob.arrayBuffer()), Buffer.from(source));
  } finally {
    URL.revokeObjectURL(url);
  }
  assert.throws(() => runInNewContext(script.replace("AGFzbQEA", "AGFz"), context), /Invalid packed module chunk/);
});

test("a mixed graph keeps Base64 for escape-heavy text and accounts for both representations", () => {
  const escaped = "/*" + "<".repeat(525000) + "*/", plain = "/*" + "a".repeat(525000) + "*/";
  const {result} = build({
    "index.html": '<script type="module">import "./escaped.js";import "./plain.js";</script>',
    "escaped.js": escaped, "plain.js": plain,
  });
  assert.equal(result.blobModules.base64Bytes, Buffer.from(escaped).toString("base64").length);
  assert.equal(result.blobModules.textBytes, plain.length);
  assert.equal(result.blobModules.decodedBytes, escaped.length + plain.length);
  assert.equal(result.startupMemory.payload.decodeScratchBytes, 65535);
});

test("an existing Blob bootstrap carries imported text without encoding its data URLs twice", async () => {
  const table = 'export default "data:application/octet-stream;base64,' + "AQID".repeat(50000) + '";';
  const main = 'import "./table.js";import "./table.js?other";/*' + "x".repeat(525000) + "*/";
  const {html, result} = build({"index.html": '<script type="module" src="main.js"></script>',
    "main.js": main, "table.js": table}, {maxBytes: 960000});
  assert.equal(result.blobModules.moduleCount, 3);
  assert.equal(result.blobModules.base64Bytes, 0);
  assert.equal(result.startupMemory.payload.blobTextUtf16Bytes, 2 * result.blobModules.textBytes);
  assert.equal(result.startupMemory.payload.decodeScratchBytes, 0);
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)[1];
  assert.equal(result.importMapBootstrap.scriptHash, cspHash(script));
  let imports;
  runInNewContext(script, {Blob, URL, document: {createElement: () => ({}), write() {},
    currentScript: {after(map) { imports = JSON.parse(map.textContent).imports; }}}});
  const urls = Object.values(imports);
  try {
    assert.equal(new Set(urls).size, 3);
    const bodies = await Promise.all(urls.map(url => resolveObjectURL(url).text()));
    assert.equal(bodies.filter(body => body === table).length, 2);
  } finally {
    for (const url of urls) URL.revokeObjectURL(url);
  }
});

test("late preloads and direct tags share the original data URL with imports beside a large module", () => {
  const dep = 'export default "' + "a".repeat(92000) + '";';
  const main = 'import "./dep.js";/*' + "x".repeat(525000) + "*/";
  const {html, result} = build({"index.html": '<script type="module" src="main.js"></script>' +
    '<link rel="modulepreload" href="dep.js"><script type="module" src="dep.js"></script>',
    "main.js":main, "dep.js":dep});
  assert.equal(result.blobModules.moduleCount, 1);
  const url = /rel="modulepreload" href="([^"]+)"/.exec(html)[1];
  assert.equal(dataText(url), dep);
  assert.equal(html.split(url).length - 1, 3);
});

test("equal text at distinct module URLs shares one payload with independent URL lifetimes", async () => {
  const source = 'export const token = {};/*' + "q".repeat(525000) + '*/';
  const {html, result} = build({
    "index.html": '<script type="module">import "./id.js?a";import "./id.js?b";import "./copy.js";</script>',
    "id.js": source, "copy.js": source,
  }, {maxBytes: 1100000});
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)[1];
  assert.equal(result.blobModules.moduleCount, 3);
  assert.equal(result.blobModules.textBytes, source.length);
  assert.equal(result.startupMemory.payload.blobTextUtf16Bytes, 2 * source.length);
  assert.ok(result.startupMemory.payload.decodedModuleBytes >= 3 * source.length);
  let imports;
  runInNewContext(script, {Blob, URL, document: {createElement: () => ({}), write() {},
    currentScript: {after(map) { imports = JSON.parse(map.textContent).imports; }}}});
  const urls = Object.values(imports).filter(url => url.startsWith("blob:"));
  try {
    assert.equal(new Set(urls).size, 3);
    for (const url of urls) assert.equal(await resolveObjectURL(url).text(), source);
    URL.revokeObjectURL(urls[0]);
    assert.equal(await resolveObjectURL(urls[1]).text(), source);
  } finally {
    for (const url of urls) URL.revokeObjectURL(url);
  }
});

test("direct module entries keep one payload even below the Blob threshold", () => {
  const entry = 'export const body = "' + "x".repeat(90000) + '";';
  const {html} = build({"index.html": '<script type="module" src="entry.js"></script>', "entry.js": entry},
    {maxBytes: 140000});
  const src = /<script type="module" src="([^"]+)"/.exec(html)[1];
  assert.equal(dataText(src), entry);
  assert.equal(html.split(src).length, 2);
});

test("large data entries avoid a second copy unless an import needs the same identity", () => {
  const entry = 'export const value = "' + "x".repeat(240000) + '";';
  const page = '<script type="module" src="entry.js"></script>';
  const direct = build({"index.html": page, "entry.js": entry});
  const src = /<script type="module" src="([^"]+)"/.exec(direct.html)[1];
  assert.ok(dataText(src) === entry);
  assert.equal(direct.html.split(src).length, 2);
  assert.ok(direct.result.cspSources["script-src"].includes("data:"));
  for (const backEdge of ['import "./entry.js";', 'export const lazy = () => import("./entry.js");']) {
    const {html} = build({"index.html": page, "entry.js": 'import "./child.js";' + entry, "child.js": backEdge});
    const entryUrl = /<script type="module" src="([^"]+)"/.exec(html)[1];
    const map = mapOf(html);
    const child = Object.values(map).find(url => url !== entryUrl);
    const key = /f3d-packed\/[a-f0-9]+/.exec(dataText(child))[0];
    assert.ok(map[key] === entryUrl);
  }
});

test("standalone CSP admits qualified Wasm hosts without granting JavaScript eval", () => {
  for (const [source, required] of [
    ["globalThis.WebAssembly", true], ['self["WebAssembly"]', true], ["window?.WebAssembly", true],
    ["metadata.WebAssembly", false], ["(globalThis => globalThis.WebAssembly)({})", false],
    ['"globalThis.WebAssembly"', false],
  ]) {
    const {result} = build({"index.html": '<script type="module" src="main.js"></script>',
      "main.js": `export default ${source};`});
    const scripts = result.cspSources["script-src"];
    assert.equal(scripts.includes("'wasm-unsafe-eval'"), required, source);
    assert.ok(!scripts.includes("'unsafe-eval'"), source);
  }
});

test("standalone CSP covers native fetch of module assets and pre-embedded GETs", () => {
  for (const source of [
    "const url = new URL('./mesh.bin', import.meta.url); fetch(url, {signal});",
    "fetch(new URL(flag ? './mesh.bin' : './b.bin', import.meta.url), {signal});",
    "fetch(new Request('data:text/plain,hello', {signal}));",
  ]) {
    const {result} = build({"index.html": '<script type="module" src="main.js"></script>',
      "main.js": "const signal = AbortSignal.timeout(10000), flag = true;" + source,
      "mesh.bin": "mesh", "b.bin": "other"});
    assert.deepEqual(result.cspSources["connect-src"], ["data:"], source);
    assert.deepEqual(result.cspSources["script-src"].filter(s => !s.startsWith("'sha256-")), ["data:"]);
  }
  const {result} = build({"index.html": '<img src="image.png">', "image.png": "image"});
  assert.equal(result.cspSources["connect-src"], undefined);
});

test("module GET integrity covers the original bytes through Request aliases and fetch overrides", async () => {
  const model = '{"asset":{"version":"2.0"}, "buffers":[{"uri":"sidecar.bin","byteLength":4}]}\n';
  const integrity = "sha256-" + createHash("sha256").update(model).digest("base64");
  const {html, result} = build({
    "index.html": '<base href="other/"><script type="module" src="../src/main.mjs"></script>',
    "src/model.gltf": model, "src/other.gltf": model, "src/sidecar.bin": "data",
    "src/main.mjs": `export async function load(flag, integrity, signal) {
      const log = [];
      const request = new Request((log.push("url"), new URL(flag ? "./model.gltf" : "./other.gltf", import.meta.url)),
        (log.push("options"), {integrity, signal}));
      const alias = request;
      const first = await fetch(alias, {signal});
      const again = await fetch(request, {signal});
      const direct = await fetch(new URL("./model.gltf", import.meta.url).href, {integrity, signal});
      const outer = await fetch(new Request(new URL("./model.gltf", import.meta.url)), {integrity, signal});
      const url = new URL("./model.gltf", import.meta.url), copy = url;
      const viaURL = await fetch(copy, {integrity, signal});
      const nested = new Request(url.href, {integrity, signal});
      const viaRequest = await fetch(nested, {signal});
      return [log, ...await Promise.all([first, again, direct, outer, viaURL, viaRequest].map(r => r.text()))];
    }`,
  });
  const app = await import(Object.values(mapOf(html))[0]);
  const signal = AbortSignal.timeout(10000);
  const [effects, ...bodies] = await app.load(true, integrity, signal);
  assert.deepEqual(effects, ["url", "options"]);
  assert.equal(bodies.length, 6);
  for (const body of bodies) assert.equal(body, model);
  assert.equal(result.assetCount, 2, "integrity-checked bodies do not recursively consume sidecars");
  await assert.rejects(app.load(false, "sha256-" + Buffer.alloc(32).toString("base64"), signal), TypeError);
});

test("module-relative requests require native GET ownership before packing", () => {
  const url = "new URL('./body.bin',import.meta.url)";
  for (const source of [
    `fetch(${url},{method:'POST', signal});`,
    `fetch(new Request(${url},options),{signal});`,
    `const request=new Request(${url}); observe(request); fetch(request,{signal});`,
    `const model=${url}; model.pathname='other'; fetch(model,{integrity, signal});`,
    `const model=${url}; useModel(model); fetch(model,{integrity, signal});`,
    `import './shim.js'; fetch(${url},{signal});`,
  ]) {
    assert.throws(() => build({"index.html": '<script type="module" src="main.js"></script>',
      "main.js": source, "body.bin": "data", "shim.js": "globalThis.fetch=shim;"}), {code: "FETCH_URL"});
  }
});

test("CSP hashes cover the final parser-visible scripts and styles without changing the host policy", () => {
  const {html, result} = build({
    "index.html": '<head><style>p{background:url("a.png")}</style></head>' +
      '<script type="application/json">"metadata"</script><script>\r\nfetch("a.wasm")\r</script>' +
      '<script type="module" src="a.js"></script>',
    "a.js": "export default 1;", "a.png": "image", "a.wasm": "resource",
  });
  const script = /<script>([\s\S]*?)<\/script>/.exec(html)[1].replace(/\r\n?/g, "\n");
  assert.match(script, /data:application\/wasm/);
  const map = /<script type="importmap">([\s\S]*?)<\/script>/.exec(html)[1];
  assert.deepEqual(result.cspSources, {
    "connect-src": ["data:"], "img-src": ["data:"],
    "script-src": [cspHash(script), cspHash(map), "'wasm-unsafe-eval'", "data:"].sort(),
    "style-src": [cspHash(/<style>(.*?)<\/style>/.exec(html)[1])],
  });
  assert.doesNotMatch(html, /content-security-policy/i);
  assert.equal(result.importMapBootstrap, undefined);
  const {payload} = result.startupMemory;
  assert.equal(payload.decodeScratchBytes + payload.atobStringUtf16Bytes, 0);
  assert.equal(payload.decodedModuleBytes, Buffer.byteLength("export default 1;"));
  assert.equal(payload.decodedAssetBytes, Buffer.byteLength("image"));
  assert.equal(payload.decodedWasmAssetBytes, Buffer.byteLength("resource"));
});

test("packed documents suppress the implicit favicon request and keep authored icons", () => {
  const page = '<!doctype html><HEAD><!-- <link rel="icon" href="missing.ico"> --></HEAD>';
  assert.match(build({"index.html": page}).html, /<HEAD><link rel="icon" href="data:,">/);
  const explicit = build({"index.html": '<head><link rel="shortcut ICON" href="app.ico"></head>', "app.ico": "icon"});
  assert.match(explicit.html, /href="data:image\/x-icon;f3d-resource=[a-f0-9]{64};base64,aWNvbg=="/);
  assert.ok(!explicit.html.includes('href="data:,"'));
});

test("direct packing reads only the build map and applies the same byte and file limits", () => {
  const f = fixture({"index.html": "stale", "file.png": "unrelated"});
  const outputFiles = new Map([["index.html", '<img src="file.png">']]);
  assert.throws(() => packHtml(f.entry, f.out, {outputFiles}), {code: "MISSING_RESOURCE"});
  outputFiles.set("file.png", new Uint8Array([0, 255]));
  assert.throws(() => packHtml(f.entry, f.out, {outputFiles, maxFiles: 1}), {code: "PACK_LIMIT"});
  assert.throws(() => packHtml(f.entry, f.out, {outputFiles, maxBytes: 21}), {code: "PACK_LIMIT"});
  const result = packHtml(f.entry, f.out, {outputFiles});
  assert.equal(result.inputBytes, 22);
  assert.match(fs.readFileSync(f.out, "utf8"), /data:image\/png;f3d-resource=[a-f0-9]{64};base64,AP8=/);
  assert.equal(fs.readFileSync(f.entry, "utf8"), "stale");
});

test("networked exports keep native absolute imports, their options and the original document maps", () => {
  const sourceMap = '<script type="importmap">{"imports":{"shared":"./shared.mjs"},"scopes":{"./plugins/":{"shared":"./plugin-shared.mjs"}}}</script>';
  const source = "export async function load(spec, options) {return import(new URL(spec, document.baseURI).href, options);}";
  const files = {"index.html": sourceMap + '<script type="module" src="./entry.mjs"></script>', "entry.mjs": source};
  const packed = build(files, {networkedImports: true});
  assert.equal(packed.result.liveImportSites, 1);
  assert.ok(packed.html.includes(sourceMap));
  assert.ok(Object.values(mapOf(packed.html)).map(dataText).includes(source));
  assert.throws(() => build(files));
  for (const code of ["export const load = name => import(name);",
    "export const load = (URL, name) => import(new URL(name).href);",
    "export const load = name => import(new URL(name, import.meta.url).href);"]) {
    assert.throws(() => build({...files, "entry.mjs": code}, {networkedImports: true}));
  }
});

test("networked HTML keeps static, mapped and lazy HTTP modules on their original host", () => {
  const cdn = "https://cdn.example.org/editor.mjs?q=1#one";
  const imports = {editor: "./local.js", [cdn]: null};
  const scopes = {"./plugins/": {editor: cdn}};
  const files = {
    "index.html": `<script type="importmap">${JSON.stringify({imports, scopes})}</script>
      <script type="module" src="plugins/entry.js"></script>`,
    "plugins/entry.js": `import {open} from "editor"; export {open};
      export * from "http://localhost:8000/extra.mjs";
      export const lazy = full => import(full ? "editor" : "http://localhost:8000/extra.mjs");
      export const load = () => import("https://cdn.example.org/data.json", {with:{type:"json"}});`,
  };
  assert.throws(() => build(files), {code: "EXTERNAL_RESOURCE"});
  const {html, result} = build(files, {networkedImports: true});
  const map = mapOf(html), entry = dataText(Object.values(map).find(value => value.startsWith("data:")));
  const keys = Object.keys(map).filter(key => map[key] === cdn);
  assert.equal(keys.length, 1);
  assert.equal(entry.split(JSON.stringify(keys[0])).length, 3, "both sites resolve once with the source scope");
  assert.match(entry, /\{with:\{type:"json"\}\}/);
  assert.equal(result.liveImportSites, 4); assert.equal(result.moduleCount, 1);
  for (const origin of ["https://cdn.example.org", "http://localhost:8000"])
    assert.ok(result.cspSources["script-src"].includes(origin));
  assert.throws(() => build({...files, "plugins/entry.js": `import "${cdn}";`}, {networkedImports: true}),
    {code: "BLOCKED_IMPORT"});
});

test("packs circular native ESM, live bindings, finite lazy imports and shared roots", () => {
  const f = build({
    "index.html":
      '<!doctype html><title>App</title><script type="module" src="./entry.mjs"></script><script type="module" src="./entry.mjs"></script>',
    "entry.mjs": `import { get } from './a.mjs'; export {get}; export const lazy=flag=>import(flag?'./a.mjs':'./b.mjs');`,
    "a.mjs": `import { value } from './b.mjs'; export function get(){return value;}`,
    "b.mjs": `import {get} from './a.mjs'; export let value=3; export const read=()=>get();`,
  });
  assert.equal(f.result.moduleCount, 3);
  const imports = mapOf(f.html);
  assert.equal(Object.keys(imports).length, 3);
  for (const url of Object.values(imports)) {
    assert.ok(url.startsWith("data:text/javascript;base64,"));
    assert.ok(!dataText(url).includes("'./"));
  }
  const roots = [...f.html.matchAll(/type="module" src="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(roots[0], roots[1]);
  assert.ok(f.html.startsWith("<!doctype html><title>App</title>"));
});

test("same-byte modules and query/fragment variants remain distinct identities", () => {
  const f = build({
    "index.html": '<script type="module" src="a.mjs"></script>',
    "a.mjs": `import './same.mjs?one'; import './same.mjs?two'; import './same.mjs#other'; import './copy.mjs';`,
    "same.mjs": "export const value={};",
    "copy.mjs": "export const value={};",
  });
  assert.equal(f.result.moduleCount, 5);
  assert.equal(new Set(Object.values(mapOf(f.html))).size, 5);
});

test("packed imports distinguish encoded filenames, query and fragment delimiters, and empty suffixes", async () => {
  const f = fixture({});
  const outputFiles = new Map([
    ["index.html", '<script type="module" src="entry.mjs"></script>'],
    ["entry.mjs", `import './m.mjs'; import './m.mjs?'; import './m.mjs#';
      import './m.mjs?x.mjs'; import './m.mjs%3Fx.mjs'; import './m.mjs#x.mjs'; import './m.mjs%23x.mjs';
      import './sub/../m.mjs';`],
    ["m.mjs", 'export default "regular";'],
    ["m.mjs?x.mjs", 'export default "question";'],
    ["m.mjs#x.mjs", 'export default "hash";'],
  ]);
  const result = packHtml(f.entry, f.out, {outputFiles});
  const html = fs.readFileSync(f.out, "utf8"), imports = mapOf(html);
  assert.equal(result.moduleCount, 8);
  assert.equal(Object.keys(imports).length, 8);
  const source = dataText(/<script type="module" src="([^"]+)"/.exec(html)[1]);
  const nodes = parse(source, {sourceType: "module", ecmaVersion: "latest"}).body;
  const modules = await Promise.all(nodes.map(node => import(imports[node.source.value])));
  assert.deepEqual(modules.map(m => m.default),
    ["regular", "regular", "regular", "regular", "question", "regular", "hash", "regular"]);
  assert.equal(new Set(modules).size, 7);
  assert.equal(modules[0], modules.at(-1));
});

test("a matching external URL cannot capture the inline module's identity", async () => {
  const {html, result} = build({
    "index.html": '<base href="./app.mjs"><script type="module">import {other} from "./app.mjs#f3d-inline-0";export default other;</script>',
    "app.mjs": "export const other=42;",
  });
  assert.equal(result.moduleCount, 2);
  const source = dataText(/<script type="module" src="([^"]+)"/.exec(html)[1]);
  const [node] = parse(source, {sourceType: "module", ecmaVersion: "latest"}).body;
  assert.equal((await import(mapOf(html)[node.source.value])).other, 42);
});

test("resolves source import-map scopes and aliases before assigning embedded identities", () => {
  const f = build({
    "index.html": `<script type="importmap">{"imports":{"shared":"./shared.mjs"},"scopes":{"./nested/":{"shared":"./special.mjs"}}}</script><script type="module" src="entry.mjs"></script>`,
    "entry.mjs": `import 'shared'; import './nested/child.mjs';`,
    "nested/child.mjs": `import 'shared';`,
    "shared.mjs": 'export const tag="normal";',
    "special.mjs": 'export const tag="special";',
  });
  assert.equal(f.result.moduleCount, 4);
  assert.equal((f.html.match(/type="importmap"/g) ?? []).length, 1);
  const sources = Object.values(mapOf(f.html)).map(dataText);
  assert.ok(sources.includes('export const tag="normal";'));
  assert.ok(sources.includes('export const tag="special";'));
});

for (const href of ["./assets/", "./assets/current.html?edition=2&amp;view=all#selected"])
  test(`local base ${href} closes resources while preserving the original base elements`, () => {
    const bases = `<base target="_self"><base href="${href}"><base href="https://ignored.invalid/">`;
    const f = build({
      "index.html": `${bases}<script type="importmap">{"imports":{"shared":"./shared.mjs"},"scopes":{"./nested/":{"shared":"./special.mjs"}}}</script>
        <link rel="stylesheet" href="./main.css"><img src="./image.svg#view">
        <script src="./classic.js"></script><script type="module" src="./nested/entry.mjs"></script>
        <script type="module">import 'shared'; import './nested/entry.mjs'; export const bytes=new URL('./bytes.bin',import.meta.url);</script>
        <a href="next.html">Next</a>`,
      "assets/main.css": `@import './theme.css';body{background:url('./image.svg')}`,
      "assets/theme.css": "body{color:rgb(12,34,56)}",
      "assets/image.svg": '<svg xmlns="http://www.w3.org/2000/svg"/>',
      "assets/classic.js": "globalThis.loaded=true;",
      "assets/nested/entry.mjs": "import 'shared';",
      "assets/shared.mjs": "export const tag='normal';",
      "assets/special.mjs": "export const tag='scoped';",
      "assets/bytes.bin": Buffer.from([3, 1, 4]),
    });
    assert.ok(f.html.startsWith(bases), 'target-only and ignored duplicate bases retain their exact markup');
    assert.equal(f.result.moduleCount, 4);
    assert.equal(f.result.startupMemory.payload.classicScriptBytes, Buffer.byteLength("globalThis.loaded=true;"));
    const sources = Object.values(mapOf(f.html)).map(dataText);
    assert.ok(sources.includes("export const tag='normal';"));
    assert.ok(sources.includes("export const tag='scoped';"));
    assert.match(sources.join('\n'), /data:application\/octet-stream;base64,AwEE/);
    assert.match(f.html, /<a href="next.html">Next<\/a>/, 'navigation remains browser-owned');
    assert.match(dataText(/rel="stylesheet" href="([^"]+)"/.exec(f.html)[1]), /data:text\/css;base64,/);
    assert.match(dataText(/<script src="([^"]+)"/.exec(f.html)[1]), /globalThis.loaded=true/);
    assert.ok(!f.html.includes(f.root));
  });

test("root-relative bases require the declared origin and retain relative worker and fetch resolution", () => {
  const f = fixture({
    "pages/index.html": '<base href="/assets/"><script type="module" src="/scripts/entry.mjs"></script>',
    "scripts/entry.mjs": `export const worker=new Worker('./worker.mjs',{type:'module'}); export const settings=fetch('./settings.json');`,
    "assets/worker.mjs": "self.postMessage('from-base');",
    "assets/settings.json": '{"base":true}',
  });
  const entry = path.join(f.root, 'pages/index.html');
  assert.throws(() => packHtml(entry, f.out, {rootDir: f.root}), {code: 'BASE_URL'});
  const result = packHtml(entry, f.out, {rootDir: f.root, documentRoot: f.root});
  const html = fs.readFileSync(f.out, 'utf8'), sources = Object.values(mapOf(html)).map(dataText);
  assert.ok(html.startsWith('<base href="/assets/">'));
  assert.equal(result.workerCount, 1);
  assert.equal(result.startupMemory.payload.workerScriptBytes, Buffer.byteLength("self.postMessage('from-base');"));
  assert.match(sources.join('\n'), /data:application\/json;base64,eyJiYXNlIjp0cnVlfQ==/);
});

test("empty and query-only first bases still take precedence over later hrefs", () => {
  for (const href of ['', '?edition=2#view', '#view']) {
    const f = build({
      'index.html': `<base href="${href}"><base href="./ignored/"><script type="module">import './entry.mjs';</script>`,
      'entry.mjs': 'export const value=42;',
    });
    assert.equal(f.result.moduleCount, 2);
    assert.ok(Object.values(mapOf(f.html)).map(dataText).includes('export const value=42;'));
    assert.ok(f.html.startsWith(`<base href="${href}"><base href="./ignored/">`));
  }
});

test("inline modules keep exact query/fragment import-map scopes separate from their identities", () => {
  const f = build({
    'index.html': `<base href="./assets/current.html?edition=2#selected">
      <script type="importmap">{"imports":{"shared":"./default.mjs"},"scopes":{
        "./current.html?edition=2#selected":{"shared":"./scoped.mjs"}}}</script>
      <script type="module">import 'shared'; export const instance={};</script>
      <script type="module">import 'shared'; export const instance={};</script>`,
    'assets/default.mjs': "export const scope='default';",
    'assets/scoped.mjs': "export const scope='document';",
  });
  const sources = Object.values(mapOf(f.html)).map(dataText);
  assert.equal(f.result.moduleCount, 3, 'inline modules remain distinct while sharing the scoped module');
  assert.ok(sources.includes("export const scope='document';"));
  assert.ok(!sources.includes("export const scope='default';"));
  assert.equal(new Set(Object.values(mapOf(f.html))).size, 3);
});

test("late or escaping effective bases fail before producing a standalone artifact", () => {
  for (const prefix of ['<script>globalThis.base=document.baseURI;</script>', '<script type="importmap">{}</script>',
    '<link rel="stylesheet" href="before.css">', '<style>body{background:url(before.png)}</style>', '<img src="before.png">']) {
    const f = fixture({"index.html": `${prefix}<base href="./assets/">`});
    assert.throws(() => packHtml(f.entry, f.out), {code: 'BASE_URL'});
    assert.equal(fs.existsSync(f.out), false);
  }
  for (const href of ['../outside/', 'https://example.invalid/', '//example.invalid/', 'file:///tmp/', '/\\example.invalid/']) {
    const f = fixture({"index.html": `<base href="${href}"><title>unclosed</title>`});
    assert.throws(() => packHtml(f.entry, f.out), error => ['BASE_URL', 'F3D_DOCUMENT_ROOT_ESCAPE'].includes(error.code));
    assert.equal(fs.existsSync(f.out), false);
  }
  const f = fixture({"document/index.html": '<base href="./linked/">', "outside/value.txt": 'outside'});
  const root = path.join(f.root, 'document');
  fs.symlinkSync(path.join(f.root, 'outside'), path.join(root, 'linked'));
  assert.throws(() => packHtml(path.join(root, 'index.html'), f.out, {rootDir: root}), {code: 'F3D_DOCUMENT_ROOT_ESCAPE'});
  assert.equal(fs.existsSync(f.out), false);
});

test("explicit document roots close nested HTML, rooted import maps, stylesheets and resource URLs", () => {
  const f = fixture({
    "pages/demo/index.html": `<script type="importmap">${JSON.stringify({
      imports: {shared: "/modules/shared.mjs?one#view", "/modules/alias.mjs": "/modules/shared.mjs?one#view", "pkg/": "/modules/"},
      scopes: {"/modules/nested/": {shared: "/modules/scoped.mjs"}},
    })}</script><link rel="stylesheet" href="/styles/main.css"><link rel="modulepreload" href="/modules/main.mjs?entry#view">
      <img src="/assets/pixel.png?one#image" srcset="/assets/pixel.png?two 2x, /assets/pixel.png?three 3x">
      <script type="module" src="/modules/main.mjs?entry#view"></script>
      <script type="module">import '/modules/main.mjs?entry#view';</script>`,
    "modules/main.mjs": `import 'shared'; import '/modules/alias.mjs'; import 'pkg/nested/child.mjs';
      export const resource=new URL('/assets/mesh.bin?cache=1#mesh',import.meta.url);`,
    "modules/nested/child.mjs": "import 'shared';",
    "modules/shared.mjs": 'export const tag="ordinary";',
    "modules/scoped.mjs": 'export const tag="scoped";',
    "styles/main.css": `@import '/styles/other.css';body{background:url('/assets/pixel.png');}`,
    "styles/other.css": `@font-face{font-family:packed;src:url('/assets/font.woff2');}`,
    "assets/pixel.png": Buffer.from([1, 2, 3]),
    "assets/font.woff2": Buffer.from([4, 5, 6]),
    "assets/mesh.bin": Buffer.from([7, 8, 9]),
  });
  const entry = path.join(f.root, "pages/demo/index.html");
  assert.throws(() => packHtml(entry, f.out, {rootDir: f.root}), {code: "ROOT_ESCAPE"},
    'root-relative URLs do not acquire a guessed local origin by default');
  const result = packHtml(entry, f.out, {rootDir: f.root, documentRoot: f.root});
  const html = fs.readFileSync(f.out, 'utf8'), sources = Object.values(mapOf(html)).map(dataText);
  assert.equal(result.moduleCount, 5);
  assert.ok(sources.includes('export const tag="ordinary";'));
  assert.ok(sources.includes('export const tag="scoped";'));
  assert.match(sources.join('\n'), /data:application\/octet-stream;base64,BwgJ#mesh/);
  const stylesheet = dataText(/rel="stylesheet" href="([^"]+)"/.exec(html)[1]);
  const imported = dataText(/@import url\("([^"]+)"\)/.exec(stylesheet)[1]);
  assert.match(stylesheet, /data:image\/png;f3d-resource=[0-9a-f]+;base64,AQID/);
  assert.match(imported, /data:font\/woff2;base64,BAUG/);
  const image = /<img src="([^"]+)" srcset="([^"]+)"/.exec(html);
  assert.ok(image[1].endsWith('#image'));
  const candidates = image[2].split(', ');
  assert.ok(candidates[0].endsWith(' 2x'));
  assert.ok(candidates[1].endsWith(' 3x'));
  assert.notEqual(candidates[0].slice(0, -3), candidates[1].slice(0, -3), 'query variants keep resource identity');
  assert.ok(!html.includes(f.root));
});

test("document origin mapping does not widen the packer's separately declared read root", () => {
  const f = fixture({
    "pages/index.html": '<script type="module" src="/shared.mjs"></script>',
    "shared.mjs": 'export const value=42;',
  });
  const entry = path.join(f.root, 'pages/index.html');
  assert.throws(() => packHtml(entry, f.out, {documentRoot: f.root}), {code: 'ROOT_ESCAPE'});
  assert.equal(fs.existsSync(f.out), false);
  assert.equal(packHtml(entry, f.out, {rootDir: f.root, documentRoot: f.root}).moduleCount, 1);
});

test("rooted import-map prefix expansion cannot follow symlinks outside the declared document root", () => {
  for (const map of [{imports: {"pkg/": "/mapped/"}}, {scopes: {"/": {"pkg/": "/mapped/"}}}]) {
    const f = fixture({
      "document/index.html": `<script type="importmap">${JSON.stringify(map)}</script><script type="module">import 'pkg/escape/module.mjs?cache=1#view';</script>`,
      "document/mapped/inside.mjs": "export const inside=true;",
      "outside/module.mjs": "export const outside=true;",
    });
    const documentRoot = path.join(f.root, "document"), entry = path.join(documentRoot, "index.html");
    fs.symlinkSync(path.join(f.root, "outside"), path.join(documentRoot, "mapped/escape"));
    assert.throws(() => packHtml(entry, f.out, {rootDir: f.root, documentRoot}), {code: "F3D_DOCUMENT_ROOT_ESCAPE"});
    assert.equal(fs.existsSync(f.out), false);
    assert.equal(fs.readFileSync(path.join(f.root, "outside/module.mjs"), "utf8"), "export const outside=true;");
  }
});

test("explicit relative and file import-map targets keep the independent packer read-root scope", () => {
  const f = fixture({"document/index.html": "", "shared/module.mjs": "export const outside=42;"});
  const documentRoot = path.join(f.root, "document"), entry = path.join(documentRoot, "index.html");
  const targets = ["../shared/", pathToFileURL(path.join(f.root, "shared") + path.sep).href];
  for (const [index, target] of targets.entries()) {
    fs.writeFileSync(entry, `<script type="importmap">${JSON.stringify({imports: {"pkg/": target}})}</script><script type="module">import 'pkg/module.mjs';</script>`);
    const output = path.join(f.root, `packed-${index}.html`);
    assert.equal(packHtml(entry, output, {rootDir: f.root, documentRoot}).moduleCount, 2);
    assert.ok(Object.values(mapOf(fs.readFileSync(output, "utf8"))).map(dataText).includes("export const outside=42;"));
  }
});

test("a declared document root contains the HTML entry even when the read root is wider", () => {
  const f = fixture({"index.html": "<title>outside origin</title>", "document/inside.html": "<title>inside</title>"});
  const documentRoot = path.join(f.root, "document"), alias = path.join(documentRoot, "escape.html");
  fs.symlinkSync(f.entry, alias);
  for (const entry of [f.entry, alias]) {
    assert.throws(() => packHtml(entry, f.out, {rootDir: f.root, documentRoot}), {code: "F3D_DOCUMENT_ROOT_ESCAPE"});
    assert.equal(fs.existsSync(f.out), false);
  }
  assert.equal(packHtml(f.entry, f.out, {rootDir: f.root}).moduleCount, 0);
});

test("document roots do not reinterpret remote or protocol-relative resource addresses as local files", () => {
  for (const src of ['https://example.invalid/app.mjs', '//example.invalid/app.mjs', '/\\example.invalid/app.mjs']) {
    const f = fixture({'index.html': `<script type="module" src="${src}"></script>`});
    let original;
    assert.throws(() => packHtml(f.entry, f.out), error => { original = error.code; return true; });
    assert.throws(() => packHtml(f.entry, f.out, {documentRoot: f.root}), error => error.code === original);
    assert.equal(fs.existsSync(f.out), false);
  }
});

test("embeds transitive CSS, image assets, module-relative Wasm and original script attributes", () => {
  const hash = (bytes) => createHash("sha384").update(bytes).digest("base64");
  const js = `export const resource = new URL('./mesh.bin?cache=1#mesh', import.meta.url);`;
  const css = `@import './other.css' screen; body {background:url('./pixel.png');content:"url(fake.png)";}`;
  const f = build({
    "index.html": `<link rel="stylesheet" href="main.css" integrity="sha384-${hash(css)}"><img src="pixel.png"><script type="module" src="app.mjs" nonce="abc" data-label='a"b' integrity="sha384-${hash(js)}"></script>`,
    "main.css": css,
    "other.css": "p{color:rgb(10,20,30)}",
    "pixel.png": Buffer.from([1, 2, 3]),
    "mesh.bin": Buffer.from([0, 255, 3]),
    "app.mjs": js,
  });
  assert.equal(f.result.assetCount, 4);
  assert.ok(f.html.includes('nonce="abc"'));
  assert.ok(f.html.includes(`data-label='a"b'`));
  assert.ok(!f.html.includes(`sha384-${hash(js)}`));
  assert.ok(!f.html.includes(`sha384-${hash(css)}`));
  const source = Object.values(mapOf(f.html)).map(dataText)[0];
  assert.match(source, /new URL\("data:application\/octet-stream;base64,AP8D#mesh"\)/);
});

test("standalone CSS embeds escaped and responsive resources while preserving candidate descriptors", () => {
  const f = build({
    "index.html": `<style>@import './the\\\r\nme.css' layer(theme) screen;
      .scene {background:image-set("./small.png" type("image/png") 1x, url('./large.png') 2x);
        mask:url("./con\\\ntinued.png");}
      .label {content:'image-set("missing.png" 1x)';}
      .fallback {background:-webkit-image-set('./space\\20 name.png' 1x, './\\01f680.png' 2x);}
      .local {mask:url(\\23 local);background:url(\\64 ata:image/png;base64,AQID);}</style>`,
    "theme.css": '.theme {background:image-set("./theme.png" 1x)}',
    "small.png": Buffer.from([1]), "large.png": Buffer.from([2]),
    "continued.png": Buffer.from([3]), "space name.png": Buffer.from([4]),
    "🚀.png": Buffer.from([5]), "theme.png": Buffer.from([6]),
  });
  assert.equal(f.result.assetCount, 7);
  assert.match(f.html, /\) layer\(theme\) screen;/);
  assert.match(f.html, /type\("image\/png"\) 1x/);
  assert.match(f.html, /content:'image-set\("missing.png" 1x\)'/);
  assert.ok(f.html.includes('url(\\23 local)'), "decoded fragment references stay source-authored");
  assert.ok(f.html.includes('url(\\64 ata:image/png;base64,AQID)'), "already embedded resources are not reinterpreted as files");
  for (const byte of [1, 2, 3, 4, 5]) assert.ok(f.html.includes(`;base64,${Buffer.from([byte]).toString("base64")}`));
  const stylesheet = /@import url\("([^"]+)"\)/.exec(f.html)[1];
  assert.match(dataText(stylesheet), /image-set\("data:image\/png;f3d-resource=[^,]+;base64,Bg==" 1x\)/);
});

test("standalone image-set does not silently retain remote, missing or escaping images", () => {
  for (const reference of ["https://example.invalid/live.png", "missing.png", "../outside.png"]) {
    const f = fixture({"index.html": `<style>body{background:image-set("${reference}" 1x)}</style>`});
    assert.throws(() => packHtml(f.entry, f.out));
    assert.equal(fs.existsSync(f.out), false);
  }
});

test("HTML srcset keeps descriptor spelling and ignored candidates while preserving image URL identity", () => {
  const f = build({
    "index.html": '<img srcset=" a.png\t1x , b.png 2x, missing.png 0w, invalid.png 1x 2x, data:image/png;base64,AQ== 3x ">',
    "a.png": Buffer.from([1]), "b.png": Buffer.from([1]),
  });
  assert.equal(f.result.assetCount, 2);
  assert.match(f.html, /\t1x , data:image\/png/);
  assert.ok(f.html.includes('missing.png 0w, invalid.png 1x 2x, data:image/png;base64,AQ== 3x '));
  const embedded = [...f.html.matchAll(/data:image\/png;f3d-resource=[^,]+;base64,AQ==/g)].map(match => match[0]);
  assert.equal(embedded.length, 2);
  assert.notEqual(embedded[0], embedded[1], 'different source URLs must retain distinct image density identities');
});

test("HTML raw text and comments are not scanned as resource tags; closing script text is encoded", () => {
  const f = build({
    "index.html": `<!doctype html><!-- <img src="missing.png"> --><textarea><img src="missing.png"></textarea><script>const fake='<img src="missing.png">';</script><script type="module" src="app.mjs"></script>`,
    "app.mjs": `export const text = '</script><script>window.bad=true</script>';`,
  });
  assert.ok(f.html.includes(`const fake='<img src="missing.png">';`));
  assert.equal((f.html.match(/window.bad/g) ?? []).length, 0);
});

test("inline module bodies, classic dynamic imports and comments are preserved without eval", () => {
  const f = build({
    "index.html": `<script>globalThis.run=()=>import('./lazy.mjs');</script><script type="module">import {value} from './lazy.mjs'; globalThis.value=value;</script>`,
    "lazy.mjs": "export const value=7;",
  });
  assert.equal(f.result.moduleCount, 2);
  assert.match(f.html, /globalThis.run=\(\)=>import\("f3d-packed\//);
  assert.match(f.html, /<script type="module" src="data:text\/javascript;base64,/);
});

test("percent-encoded filenames and HTML entities resolve to actual local bytes", () => {
  const f = build({
    "index.html":
      '<img src="hello%20world.png?q=a&amp;b=c"><script type="module" src="app.mjs"></script>',
    "hello world.png": Buffer.from([1, 2]),
    "app.mjs": "export const x=1;",
  });
  assert.match(f.html, /data:image\/png;f3d-resource=[0-9a-f]+;base64,AQI=/);
});

for (const [label, files, code] of [
  [
    "dynamic imports",
    { "app.mjs": `export const load=name=>import(name);` },
    "DYNAMIC_IMPORT_OPEN",
  ],
  [
    "module URL reflection",
    { "app.mjs": `export const source=import.meta.url;` },
    "MODULE_URL_OBSERVATION",
  ],
  [
    "remote modules",
    { "app.mjs": `import 'https://example.com/module.mjs';` },
    "EXTERNAL_RESOURCE",
  ],
  ["shared worker realm", { "app.mjs": `new SharedWorker('./worker.mjs');` }, "HOST_RESOURCE"],
  ["live POST request", { "app.mjs": `fetch('./bytes.bin', {method:'POST'});` }, "FETCH_URL"],
  [
    "external base URL",
    {
      "index.html": '<base href="https://example.invalid/"><script type="module" src="app.mjs"></script>',
      "app.mjs": "",
    },
    "BASE_URL",
  ],
  [
    "CSP",
    {
      "index.html":
        '<meta http-equiv="Content-Security-Policy" content="script-src \'self\'"><script type="module" src="app.mjs"></script>',
      "app.mjs": "",
    },
    "CSP_POLICY",
  ],
  [
    "blocked import",
    {
      "index.html":
        '<script type="importmap">{"imports":{"blocked":null}}</script><script type="module" src="app.mjs"></script>',
      "app.mjs": `import 'blocked';`,
    },
    "BLOCKED_IMPORT",
  ],
  [
    "bad integrity",
    {
      "index.html": '<script type="module" src="app.mjs" integrity="sha384-wrong"></script>',
      "app.mjs": "export const x=1;",
    },
    "INTEGRITY",
  ],
  [
    "CSS cycle",
    {
      "index.html": '<link rel="stylesheet" href="a.css">',
      "a.css": '@import "b.css";',
      "b.css": '@import "a.css";',
    },
    "CSS_CYCLE",
  ],
])
  test(`${label}: refuses before creating output and leaves the normal application intact`, () => {
    const f = fixture({ "index.html": '<script type="module" src="app.mjs"></script>', ...files });
    const before = fs.readFileSync(f.entry);
    assert.throws(() => packHtml(f.entry, f.out), { code });
    assert.equal(fs.existsSync(f.out), false);
    assert.deepEqual(fs.readFileSync(f.entry), before);
  });

test("path and symlink escapes cannot read outside the application root", () => {
  const f = fixture({ "index.html": '<script type="module" src="../secret.mjs"></script>' });
  const outside = path.join(f.root, "..", "secret.mjs");
  // Use a unique outside path rather than overwriting an existing file.
  const other = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-pack-outside-"));
  fs.writeFileSync(path.join(other, "private.mjs"), 'throw new Error("not read");');
  fs.writeFileSync(
    f.entry,
    `<script type="module" src="${path.relative(f.root, path.join(other, "private.mjs"))}"></script>`,
  );
  assert.throws(() => packHtml(f.entry, f.out), { code: "ROOT_ESCAPE" });
  fs.symlinkSync(path.join(other, "private.mjs"), path.join(f.root, "link.mjs"));
  fs.writeFileSync(f.entry, '<script type="module" src="link.mjs"></script>');
  assert.throws(() => packHtml(f.entry, f.out), { code: "ROOT_ESCAPE" });
});

test("output collisions and packing limits never overwrite or partially publish", () => {
  const f = fixture({
    "index.html": '<script type="module" src="app.mjs"></script>',
    "app.mjs": "export const x=1;",
  });
  assert.throws(() => packHtml(f.entry, f.out, { maxBytes: 2 }), { code: "PACK_LIMIT" });
  assert.equal(fs.existsSync(f.out), false);
  assert.throws(() => packHtml(f.entry, f.out, { maxFiles: 1 }), { code: "PACK_LIMIT" });
  fs.writeFileSync(f.out, "existing");
  assert.throws(() => packHtml(f.entry, f.out), { code: "OUTPUT_EXISTS" });
  assert.equal(fs.readFileSync(f.out, "utf8"), "existing");
});

test("a directory alias preserves packed bytes and distinct module URLs without admitting escaping bases", () => {
  const files = {
    "index.html": '<base href="./assets/page.html?edition=1#view"><script type="module" src="app.mjs"></script>',
    "assets/app.mjs": "import './side.mjs?v=1'; import './side.mjs?v=2'; import './side.mjs?v=2#extra';",
    "assets/side.mjs": "export const value = {};",
  };
  const f = fixture(files), physical = fs.realpathSync(f.root), other = fixture({});
  const alias = path.join(other.root, "published");
  fs.symlinkSync(physical, alias, "dir");
  const packed = (dir, name, options) => {
    const out = path.join(other.root, name + ".html");
    const result = packHtml(path.join(dir, "index.html"), out, options);
    assert.equal(result.moduleCount, 4);
    return fs.readFileSync(out, "utf8");
  };
  const original = packed(physical, "direct");
  assert.equal(packed(alias, "alias"), original);
  assert.equal(packed(physical, "mixed", {rootDir: alias}), original);
  const virtual = path.join(other.root, "unwritten");
  const outputFiles = new Map(Object.entries(files));
  assert.equal(packed(virtual, "memory", {outputFiles}), original);
  assert.equal(fs.existsSync(virtual), false);
  outputFiles.set("index.html", '<base href="../">');
  assert.throws(() => packHtml(path.join(virtual, "index.html"), other.out, {outputFiles}),
    {code: "F3D_DOCUMENT_ROOT_ESCAPE"});
  fs.mkdirSync(path.join(other.root, "outside"));
  fs.symlinkSync(path.join(other.root, "outside"), path.join(physical, "outside"), "dir");
  fs.writeFileSync(path.join(physical, "bad.html"), '<base href="./outside/missing/">', {flag: "wx"});
  assert.throws(() => packHtml(path.join(alias, "bad.html"), other.out), {code: "F3D_DOCUMENT_ROOT_ESCAPE"});
  assert.equal(fs.existsSync(other.out), false);
});

test("same logical application in two directories has byte-identical output", () => {
  const files = {
    "index.html": '<script type="module" src="app.mjs"></script>',
    "app.mjs": `import './side.mjs';`,
    "side.mjs": "export const value=1;",
  };
  assert.equal(build(files).html, build(files).html);
});

test("the generated import map precedes module preloads as well as script execution", () => {
  const f = build({
    "index.html":
      '<head><link rel="modulepreload" href="a.mjs"></head><body><script type="module" src="a.mjs"></script></body>',
    "a.mjs": `import './b.mjs';`,
    "b.mjs": "export const x=1;",
  });
  assert.ok(f.html.indexOf('type="importmap"') < f.html.indexOf('rel="modulepreload"'));
});

test("unused external source import mappings do not create a false network dependency", () => {
  const f = build({
    "index.html":
      '<script type="importmap">{"imports":{"unused":"https://example.com/not-loaded.mjs"}}</script><script type="module" src="a.mjs"></script>',
    "a.mjs": "export const x=1;",
  });
  assert.equal(f.result.moduleCount, 1);
  assert.ok(!f.html.includes("example.com"));
});
