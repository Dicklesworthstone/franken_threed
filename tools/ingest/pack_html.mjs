/**
 * Export an emitted HTML application as one portable HTML file. Modules remain
 * native ESM: an import map addresses embedded data modules, including cycles,
 * live bindings, lazy imports and distinct query/fragment module identities.
 * No eval, source execution, runtime archive loader or network fetch at build time.
 *
 * This closes the static module/markup/CSS/new-URL resource graph, not arbitrary
 * application networking or dynamically created DOM. Such host behavior remains
 * the application's responsibility. Unsupported static routes fail before output;
 * the ordinary multi-file application is never changed or removed.
 */

import { isUtf8 } from "node:buffer";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as acorn from "acorn";
import * as walk from "acorn-walk";
import { audioWorkletImports, audioWorkletMethod, findAudioWorkletCalls, mayMutateAudioWorklet } from "./audio_worklets.mjs";
import { embedGltfAssets, readGltfAssets } from "./pack_gltf.mjs";
import { fbxLoaderAssets } from "./pack_fbx.mjs";
import { createDynamicImportClassifier } from "./ast_analyzer.mjs";
import { createImportedStringResolver } from "./module_string_constants.mjs";
import { readThreeLoaderResourceModule, isThreeWorkerLoaderResourceModule } from "./three_loader_resources.mjs";
import { analyzeDocumentFetch, isLocalDocumentFetchUrl, modelFetchUri } from "./document_fetch_assets.mjs";
import { analyzeDocumentMedia } from "./document_media_assets.mjs";
import { analyzeDocumentFonts, rewriteFontSource } from "./document_font_assets.mjs";
import { analyzeDocumentStylesheets, rewriteStylesheetSource } from "./document_stylesheet_assets.mjs";
import { documentRelativePath, isRootRelativeDocumentUrl, normalizeDocumentRoot, resolveDocumentUrl } from "./document_urls.mjs";
import { cssResources } from "./css_resources.mjs";
import { htmlContextTags, parseSrcsetCandidates } from "./html_parser.mjs";

export class HtmlPackingError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "HtmlPackingError";
    this.code = code;
  }
}
const fail = (code, message) => {
  throw new HtmlPackingError(code, message);
};
const digest = (text) => createHash("sha256").update(text).digest("hex");
const quote = (text) =>
  String(text).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
const text = (bytes) => new TextDecoder("utf-8", { fatal: true }).decode(bytes);
const dataUrl = (bytes, mime) => `data:${mime};base64,${Buffer.from(bytes).toString("base64")}`;
// A multi-megabyte renderer chunk made Chromium crash while linking its
// data: URL. Keep source bytes in the document and module URLs short.
const LARGE_MODULE_BYTES = 512 * 1024;
// Match f3d-assets' 64 KiB raw bound. Align to whole Base64 groups so
// padding occurs only in the final chunk.
const MODULE_CHUNK_BYTES = Math.floor(65536 / 3) * 3;
// Standalone files can open with a legacy document encoding. Escape UTF-16
// code units separately so even surrogate pairs round-trip through ASCII.
const scriptJson = value => JSON.stringify(value).replace(/[<\u0080-\uffff]/g,
  unit => "\\u" + unit.charCodeAt(0).toString(16).padStart(4, "0"));
const cspHash = body => "'sha256-" + createHash("sha256").update(body.replace(/\r\n?/g, "\n")).digest("base64") + "'";

// String Blob parts are UTF-8 encoded independently. A split code point would
// become replacement characters, so retain the byte path for that module.
function compactTextChunks(bytes, overhead = ",true".length) {
  const chunks = [];
  let remaining = 4 * Math.ceil(bytes.length / 3) - overhead;
  for (let start = 0; start < bytes.length; start += MODULE_CHUNK_BYTES) {
    const part = bytes.subarray(start, start + MODULE_CHUNK_BYTES);
    if (!isUtf8(part)) return null;
    const value = part.toString("utf8");
    remaining -= scriptJson(value).length - 2;
    if (remaining <= 0) return null;
    chunks.push(value);
  }
  return chunks;
}

// Serialized into standalone HTML. Each source identity receives its own
// document-lifetime URL, shared by imports, module scripts and preloads.
function installModuleBlobs(entries, modules, chunkBytes) {
  const imports = Object.fromEntries(entries);
  let scratch;
  for (const [keys, mime, size, chunks, utf8, copies = []] of modules) {
    const parts = [];
    let offset = 0;
    for (let i = 0; i < chunks.length; i++) {
      const length = Math.min(size - offset, chunkBytes);
      if (utf8) {
        const part = new Blob([chunks[i]]);
        if (length <= 0 || part.size !== length) throw new Error("Invalid packed module chunk");
        parts.push(part);
        chunks[i] = null;
        offset += length;
        continue;
      }
      if (length <= 0 || chunks[i].length !== Math.ceil(length / 3) * 4)
        throw new Error("Invalid packed module chunk");
      scratch ??= new Uint8Array(chunkBytes);
      if (typeof scratch.setFromBase64 === "function") {
        const {read, written} = scratch.setFromBase64(chunks[i]);
        if (read !== chunks[i].length || written !== length) throw new Error("Invalid packed module chunk");
      } else {
        const binary = atob(chunks[i]);
        if (binary.length !== length) throw new Error("Invalid packed module chunk");
        for (let j = 0; j < length; j++) scratch[j] = binary.charCodeAt(j);
      }
      // Blob snapshots these bytes now. Saving views would alias the next
      // chunk, and decoding to text here could split a UTF-8 sequence.
      parts.push(new Blob([scratch.subarray(0, length)]));
      chunks[i] = null;
      offset += length;
    }
    if (offset !== size) throw new Error("Incomplete packed module");
    const body = new Blob(parts, {type: mime});
    for (const aliases of [keys, ...copies]) {
      const url = URL.createObjectURL(body);
      for (const key of aliases) Object.defineProperty(imports, key, {value: url, enumerable: true, configurable: true});
    }
  }
  const map = document.createElement("script");
  map.type = "importmap";
  // The map contains per-document Blob URLs. Only the serving host can
  // authorize its unpredictable contents with a fresh response nonce.
  if (document.currentScript.nonce) map.nonce = document.currentScript.nonce;
  map.textContent = JSON.stringify({imports});
  document.currentScript.after(map);
  // Direct src/href attributes do not consult import maps. Insert the actual
  // tag at its original parser position, retaining async, integrity and events.
  const write = document.write.bind(document);
  return (key, before, after) => {
    const marker = document.currentScript;
    write(before + imports[key] + after);
    marker.remove();
  };
}
const MIME = {
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".json": "application/json",
  ".css": "text/css",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".avif": "image/avif",
  ".ico": "image/x-icon",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".otf": "font/otf",
  ".mp4": "video/mp4",
  ".webm": "video/webm",
  ".mp3": "audio/mpeg",
  ".ogg": "audio/ogg",
  ".wav": "audio/wav",
  ".txt": "text/plain",
  ".gltf": "model/gltf+json",
  ".glb": "model/gltf-binary",
};
const within = (root, file) => {
  const rel = path.relative(root, file);
  return rel !== ".." && !rel.startsWith(".." + path.sep) && !path.isAbsolute(rel);
};
function entities(value) {
  return value.replace(/&(#x[0-9a-f]+|#\d+|[a-z][a-z0-9]+);/gi, (whole, key) => {
    if (key[0] === "#") {
      const n = key[1].toLowerCase() === "x" ? parseInt(key.slice(2), 16) : Number(key.slice(1));
      if (n > 0 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff)) return String.fromCodePoint(n);
      fail("HTML_ENTITY", `Invalid character reference ${whole}`);
    }
    const known = { amp: "&", quot: '"', apos: "'", lt: "<", gt: ">" };
    if (!Object.hasOwn(known, key.toLowerCase()))
      fail("HTML_ENTITY", `Unsupported URL character reference ${whole}`);
    return known[key.toLowerCase()];
  });
}
const ATTR = /(?:^|\s+)([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
function attributes(raw) {
  const result = Object.create(null);
  for (const m of raw.matchAll(ATTR)) {
    const name = m[1].toLowerCase();
    if (!Object.hasOwn(result, name)) result[name] = m[2] ?? m[3] ?? m[4] ?? "";
  }
  return result;
}
function replaceAttributes(raw, changes) {
  const done = new Set();
  let output = raw.replace(ATTR, (whole, key) => {
    key = key.toLowerCase();
    if (!Object.hasOwn(changes, key)) return whole;
    if (done.has(key)) return ""; // HTML uses the first attribute; do not revive duplicates.
    done.add(key);
    return changes[key] === null ? "" : ` ${key}="${quote(changes[key])}"`;
  });
  for (const [key, value] of Object.entries(changes))
    if (!done.has(key) && value !== null) output += ` ${key}="${quote(value)}"`;
  return output;
}
const JS_TYPES = new Set([
  "",
  "text/javascript",
  "application/javascript",
  "text/ecmascript",
  "application/ecmascript",
]);
function edits(source, replacements) {
  replacements.sort((a, b) => b.start - a.start || b.end - a.end);
  let end = source.length;
  for (const item of replacements) {
    if (item.end > end) fail("OVERLAPPING_EDITS", "Overlapping source transformations");
    source = source.slice(0, item.start) + item.value + source.slice(item.end);
    end = item.start;
  }
  return source;
}

// Bounded abstract evaluation, never execution of application code. Besides
// literal choices, admit Rollup's emitted `(s => s === 'a' ? 'chunk-a' : ...)(choice)`
// dispatch expressions. The original expression still executes once at runtime.
function finiteImports(node, environment = new Map(), depth = 0, classify = null) {
  if (!node || depth > 64)
    fail("DYNAMIC_IMPORT_OPEN", "Dynamic import analysis exceeded its bound");
  if (node.type === "Literal" && typeof node.value === "string") return new Set([node.value]);
  if (node.type === "TemplateLiteral" && !node.expressions.length)
    return new Set([node.quasis[0].value.cooked]);
  if (node.type === "Identifier" && environment.has(node.name))
    return new Set([environment.get(node.name)]);
  if (node.type === "SequenceExpression")
    return finiteImports(node.expressions.at(-1), environment, depth + 1, classify);
  if (node.type === "ConditionalExpression") {
    const test = node.test;
    let known;
    if (test.type === "BinaryExpression" && ["===", "!=="].includes(test.operator)) {
      const atom = (value) =>
        value.type === "Identifier" && environment.has(value.name)
          ? environment.get(value.name)
          : value.type === "Literal" && typeof value.value === "string"
            ? value.value
            : undefined;
      const a = atom(test.left),
        b = atom(test.right);
      if (a !== undefined && b !== undefined) known = test.operator === "===" ? a === b : a !== b;
    }
    if (known !== undefined)
      return finiteImports(known ? node.consequent : node.alternate, environment, depth + 1, classify);
    const result = new Set([
      ...finiteImports(node.consequent, environment, depth + 1, classify),
      ...finiteImports(node.alternate, environment, depth + 1, classify),
    ]);
    if (result.size > 64) fail("DYNAMIC_IMPORT_OPEN", "Too many dynamic import targets");
    return result;
  }
  if (
    node.type === "CallExpression" &&
    !node.optional &&
    node.arguments.length <= 1 &&
    node.callee.type === "ArrowFunctionExpression" &&
    !node.callee.async &&
    node.callee.expression &&
    node.callee.params.length === 1 &&
    node.callee.params[0].type === "Identifier"
  ) {
    if (!node.arguments.length) {
      // Rollup can remove an effect-free constant selector after folding the
      // dispatch body. Its missing parameter must still shadow outer values.
      const nested = new Map(environment);
      nested.delete(node.callee.params[0].name);
      return finiteImports(node.callee.body, nested, depth + 1, classify);
    }
    const values = finiteImports(node.arguments[0], environment, depth + 1, classify),
      result = new Set();
    for (const value of values) {
      const nested = new Map(environment);
      nested.set(node.callee.params[0].name, value);
      for (const target of finiteImports(node.callee.body, nested, depth + 1, classify)) result.add(target);
      if (result.size > 64) fail("DYNAMIC_IMPORT_OPEN", "Too many mapped import targets");
    }
    return result;
  }
  const classified = classify?.(node);
  if (classified?.classification === "finite_set" && classified.candidates.length <= 64)
    return new Set(classified.candidates);
  fail("DYNAMIC_IMPORT_OPEN", "Dynamic import target is not a bounded literal expression");
}

function rewriteSrcset(source, embed) {
  // Share discovery's browser descriptor validation. Invalid candidates remain
  // ignored rather than causing missing-file errors or becoming valid output.
  return edits(source, parseSrcsetCandidates(source).map(({start, end, url}) =>
    ({start, end, value: embed(url)})));
}

/**
 * @param {string} entryPath HTML entry in an already-emitted application tree.
 * @param {string} outputPath Fresh single-file destination, never overwritten.
 * @param {{rootDir?: string, documentRoot?: string | URL, maxBytes?: number, maxFiles?: number,
 *   networkedImports?: boolean, outputFiles?: Map<string, string | Uint8Array>,
 *   onWasmAsset?: (file: string, bytes: number) => void}} options
 */
export function packHtml(
  entryPath,
  outputPath,
  {
    rootDir = path.dirname(path.resolve(entryPath)),
    documentRoot = null,
    outputFiles = null,
    networkedImports = false,
    onWasmAsset,
    maxBytes = 64 * 1024 * 1024,
    maxFiles = 4096,
  } = {},
) {
  if (
    !Number.isSafeInteger(maxBytes) ||
    maxBytes < 1 ||
    !Number.isSafeInteger(maxFiles) ||
    maxFiles < 1
  )
    throw new RangeError("Positive integer packing limits are required");
  // URL origin mapping never widens the separate file-read containment root.
  const documentBaseRoot = normalizeDocumentRoot(documentRoot);
  const entry = path.resolve(entryPath),
    destination = path.resolve(outputPath),
    logicalRoot = path.resolve(rootDir),
    root = outputFiles ? logicalRoot : fs.realpathSync(rootDir);
  // A URL resolved against the entry keeps its spelling (e.g. /var on
  // macOS). Use one coordinate system for module keys across the whole graph.
  const urlRoot = within(logicalRoot, entry) ? logicalRoot : root;
  const rootPrefix = pathToFileURL(urlRoot.endsWith(path.sep) ? urlRoot : urlRoot + path.sep).href;
  if (documentBaseRoot) documentRelativePath(entry, documentBaseRoot);
  try {
    fs.lstatSync(destination);
    fail("OUTPUT_EXISTS", `Refusing to overwrite ${destination}`);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  const documentUrl = pathToFileURL(entry).href;
  const files = new Map(),
    modules = new Map(),
    assets = new Map(),
    cssActive = new Set();
  const workers = new Map(),
    workerModules = new Map(),
    workerClassics = new Map(),
    workerActive = new Set();
  const documentFactories = new Map(), documentNames = new Set(),
    documentBindings = new Set(), documentWorkerUses = new Set();
  let inputBytes = 0, workerBytes = 0, documentFetchUsed = false, documentFetchMutated = false;
  let decodedLoaderAssetBytes = 0, decodedWasmAssetBytes = 0;
  let liveImportSites = 0;
  const liveModules = new Map();
  // Publish source expressions for packed content. The host still owns the
  // policy for application-created elements, event handlers and live services.
  const csp = new Map();
  function usesSource(directive, value) {
    if (!csp.has(directive)) csp.set(directive, new Set());
    csp.get(directive).add(value);
  }
  function inlineStyleAttribute(value) {
    usesSource("style-src-attr", "'unsafe-hashes'");
    usesSource("style-src-attr", cspHash(value));
  }
  // SVGLoader reads CSS from a DOMParser document under the page's CSP.
  // Hash the decoded XML values without reserializing the source model.
  function svgStyles(bytes) {
    const xml = new TextDecoder().decode(bytes).replace(/\r\n?/g, "\n");
    for (const tag of htmlContextTags(xml)) {
      if (tag.closing || tag.comment) continue;
      const style = attributes(tag.attributes).style;
      // WebKit checks even style="" in a parsed SVG document.
      if (style !== undefined) inlineStyleAttribute(entities(style.replace(/[\t\n]/g, " ")));
      if (tag.rawName === "style" && tag.body) {
        const cssText = tag.body.split(/(<!\[CDATA\[[\s\S]*?\]\]>)/g)
          .map((part, i) => i % 2 ? part.slice(9, -3) : entities(part)).join("");
        usesSource("style-src", cspHash(cssText));
      }
    }
  }
  function usesAssetSource(mime, raw = false) {
    if (raw || mime === "application/wasm") usesSource("connect-src", "data:");
    if (mime === "application/wasm") usesSource("script-src", "'wasm-unsafe-eval'");
    if (raw) return;
    if (mime.startsWith("image/")) usesSource("img-src", "data:");
    if (/^(font\/|application\/font-woff)/.test(mime)) usesSource("font-src", "data:");
    if (/^(audio|video)\//.test(mime)) usesSource("media-src", "data:");
    if (mime === "text/css") usesSource("style-src", "data:");
  }
  function embeddedSource(url, raw) {
    const data = /^data:([^;,]*)[;,]/i.exec(url);
    if (data) usesAssetSource(data[1].toLowerCase(), raw);
    return !!data;
  }
  function gltfImageSources(images = []) {
    // r186 GLTFLoader creates a Blob URL for each bufferView image. Depending
    // on host capabilities, ImageBitmapLoader fetches it or ImageLoader sets src.
    for (const image of images) {
      if (image.bufferView !== undefined) {
        usesSource("connect-src", "blob:");
        usesSource("img-src", "blob:");
      } else if (/^data:/i.test(image.uri)) usesSource("img-src", "data:");
    }
  }
  function rawGltfImageSources(bytes, binary) {
    // Signed responses and FileLoader tables bypass model rewriting. Even a
    // malformed model is a valid opaque response and must reach the caller.
    try {
      gltfImageSources(readGltfAssets(bytes, binary, fail).model.images);
    } catch (error) {
      if (!(error instanceof HtmlPackingError)) throw error;
    }
  }
  let documentRequestUsed = false, documentRequestMutated = false;
  let documentResponseUsed = false, documentResponseMutated = false;
  const documentMediaUsed = new Set(), documentMediaMutations = new Set();
  const documentFontHosts = new Set(), documentFontMutations = new Set();
  const documentStylesheetMutations = new Set();
  let documentStylesheetsUsed = false;
  function chargeWorker(encoded) {
    const size = Buffer.byteLength(encoded);
    if (size > maxBytes - workerBytes)
      fail("PACK_LIMIT", "Realm-expanded worker graphs exceed packing limit");
    workerBytes += size;
  }
  function read(url) {
    const parsed = new URL(url);
    if (parsed.protocol !== "file:") fail("EXTERNAL_RESOURCE", `A local file is required: ${url}`);
    const file = fileURLToPath(parsed);
    if (!within(logicalRoot, file) && !within(root, file)) fail("ROOT_ESCAPE", `Resource escapes application root: ${url}`);
    // A build map is the entire application. A missing entry must never be
    // satisfied by a stale chunk or unrelated file in the destination directory.
    const real = outputFiles ? file : fs.realpathSync(file);
    if (!within(root, real)) fail("ROOT_ESCAPE", `Resource escapes application root: ${url}`);
    if (!files.has(real)) {
      const source = outputFiles?.get(path.relative(root, file).split(path.sep).join("/"));
      if (outputFiles && source === undefined) fail("MISSING_RESOURCE", `Resource absent from build: ${url}`);
      const stat = outputFiles ? null : fs.statSync(real);
      if (stat && !stat.isFile()) fail("NOT_A_FILE", `Resource is not a file: ${url}`);
      const size = stat ? stat.size : Buffer.byteLength(source);
      if (files.size >= maxFiles || inputBytes + size > maxBytes)
        fail("PACK_LIMIT", "Static resource graph exceeds packing limits");
      const bytes = outputFiles ? Buffer.from(source) : fs.readFileSync(real);
      inputBytes += bytes.length;
      if (inputBytes > maxBytes)
        fail("PACK_LIMIT", "Static resources grew beyond the packing limit");
      files.set(real, bytes);
    }
    return files.get(real);
  }
  function local(value, base) {
    let url;
    try {
      url = new URL(resolveDocumentUrl(value, base, documentBaseRoot));
    } catch (error) {
      if (error.code !== "ERR_INVALID_URL") throw error;
      fail("RESOURCE_URL", `Unresolvable resource ${JSON.stringify(value)}`);
    }
    if (url.protocol !== "file:" && url.protocol !== "data:")
      fail("EXTERNAL_RESOURCE", `Resource requires the normal networked build: ${url.href}`);
    return url.href;
  }
  const html = text(read(documentUrl));
  const tags = [...htmlContextTags(html)].filter(tag => !tag.closing);
  let base = documentUrl,
    executableSeen = false,
    baseSeen = false,
    baseDependentSeen = false;
  const sourceMaps = [],
    mapRanges = [], publicNames = new Set(), publicMapRanges = [];
  for (const tag of tags) {
    const name = tag.name, attrs = attributes(tag.attributes);
    if (name === "script" && !tag.closed) continue;
    if (name === "base") {
      // HTML uses the first href, independently of the first target. Keep all
      // source base elements intact so DOM reflection and navigation keep their
      // native meaning after the standalone document is relocated.
      if (!baseSeen && Object.hasOwn(attrs, "href")) {
        if (baseDependentSeen)
          fail("BASE_URL", "A base href after scripts or URL-bearing markup requires the normal build");
        const href = entities(attrs.href).replace(/^[\u0000-\u0020]+|[\u0000-\u0020]+$/g, "").replace(/[\t\n\r]/g, "");
        if (/^[a-z][\w+.-]*:/i.test(href) || href.includes("\\") ||
            href.startsWith("/") && (!documentBaseRoot || !isRootRelativeDocumentUrl(href)))
          fail("BASE_URL", "A standalone base href must be local; origin-root bases require documentRoot");
        const resolved = new URL(resolveDocumentUrl(href, documentUrl, documentBaseRoot));
        if (resolved.protocol !== "file:" || resolved.hostname)
          fail("BASE_URL", "External base URLs require the normal networked build");
        // A base need not name an existing file, but its existing ancestors
        // cannot escape either the declared origin or the file-read boundary.
        const baseFile = fileURLToPath(resolved);
        if (outputFiles) {
          // Virtual entries exist only in the build map, including when
          // the destination directory has not been created yet.
          if (!within(logicalRoot, baseFile)) fail("F3D_DOCUMENT_ROOT_ESCAPE", "Base escapes application root");
        } else {
          documentRelativePath(resolved, within(logicalRoot, baseFile) ? logicalRoot : root);
        }
        if (documentBaseRoot) documentRelativePath(resolved, documentBaseRoot);
        base = resolved.href;
        baseSeen = true;
      }
      continue;
    }
    // Earlier script execution, import-map registration, stylesheet parsing or
    // resource fetches can observe the old base. Do not silently move those
    // observation boundaries by applying a later base to the complete graph.
    if (name === "script" || name === "style" ||
        ["src", "href", "srcset", "poster", "style", "xlink:href"].some(key => Object.hasOwn(attrs, key)))
      baseDependentSeen = true;
    if (
      name === "meta" &&
      entities(attrs["http-equiv"] ?? "").toLowerCase() === "content-security-policy"
    ) {
      fail(
        "CSP_POLICY",
        "A single-file export requires a separate CSP review; the source policy is not weakened",
      );
    }
    if (["template", "noscript"].includes(name))
      fail("INERT_MARKUP", "Conditional/inert markup requires the normal build in this exporter");
    if (["iframe", "frame", "object", "embed"].includes(name))
      fail("DOCUMENT_RESOURCE", `Nested ${name} documents require the normal build`);
    if (name !== "script") continue;
    const type = entities(attrs.type ?? "")
      .trim()
      .toLowerCase();
    if (type === "importmap") {
      if (executableSeen)
        fail("LATE_IMPORT_MAP", "Import maps after executable scripts require the normal build");
      if (attrs.src !== undefined) fail("IMPORT_MAP", "External import maps are not supported");
      let map;
      try {
        map = JSON.parse(tag.body);
      } catch {
        fail("IMPORT_MAP", "Invalid import-map JSON");
      }
      if (!map || Array.isArray(map) || typeof map !== "object")
        fail("IMPORT_MAP", "Import map must be an object");
      if (map.integrity && Object.keys(map.integrity).length)
        fail("IMPORT_MAP_INTEGRITY", "Integrity-pinned import maps require the normal build");
      sourceMaps.push(map);
      const range = { start: tag.start, end: tag.end, value: "" };
      mapRanges.push(range);
      if (networkedImports && Object.hasOwn(attrs, "data-f3d-public-modules")) {
        for (const key of Object.keys(map.imports ?? {})) publicNames.add(key);
        publicMapRanges.push(range);
      }
    } else if (type === "module" || JS_TYPES.has(type)) executableSeen = true;
  }
  // Import maps are resolved in the source environment before any URLs change.
  const imports = new Map(),
    scopes = new Map();
  function merge(target, source) {
    if (source === undefined) return;
    if (!source || typeof source !== "object" || Array.isArray(source))
      fail("IMPORT_MAP", "Specifier mappings must be objects");
    for (let [key, value] of Object.entries(source)) {
      if (!key || (value !== null && typeof value !== "string"))
        fail("IMPORT_MAP", "Invalid import-map entry");
      // Keep the original target's origin mapping after canonical URL normalization.
      const rooted = Boolean(documentBaseRoot && value !== null && isRootRelativeDocumentUrl(value));
      if (/^(\.?\.?\/|[a-z][\w+.-]*:)/i.test(key)) key = resolveDocumentUrl(key, base, documentBaseRoot);
      if (value !== null) value = resolveDocumentUrl(value, base, documentBaseRoot);
      if (!target.has(key)) target.set(key, { value, rooted }); // Earlier import maps win.
    }
  }
  for (const map of sourceMaps) {
    merge(imports, map.imports);
    if (
      map.scopes !== undefined &&
      (!map.scopes || typeof map.scopes !== "object" || Array.isArray(map.scopes))
    )
      fail("IMPORT_MAP", "Scopes must be an object");
    for (const [scope, entries] of Object.entries(map.scopes ?? {})) {
      const url = resolveDocumentUrl(scope, base, documentBaseRoot);
      if (!scopes.has(url)) scopes.set(url, new Map());
      merge(scopes.get(url), entries);
    }
  }
  function resolveModule(specifier, from, urlSemantics = false) {
    const urlLike = urlSemantics || /^(\.?\.?\/|[a-z][\w+.-]*:)/i.test(specifier);
    const normalized = urlLike ? resolveDocumentUrl(specifier, from, documentBaseRoot) : specifier;
    function match(map) {
      for (const key of [...map.keys()].sort((a, b) => b.length - a.length)) {
        if (key !== normalized && !(key.endsWith("/") && normalized.startsWith(key))) continue;
        const { value, rooted } = map.get(key);
        if (value === null) fail("BLOCKED_IMPORT", `Import map blocks ${specifier}`);
        if (key === normalized) return value;
        if (!value.endsWith("/")) fail("IMPORT_MAP", "Prefix mappings require a trailing slash");
        const mapped = new URL(normalized.slice(key.length), value).href;
        if (!mapped.startsWith(value))
          fail("IMPORT_MAP", "Mapped package import backtracks above its prefix");
        if (rooted) documentRelativePath(mapped, documentBaseRoot);
        return mapped;
      }
      return null;
    }
    for (const [scope, map] of [...scopes].sort((a, b) => b[0].length - a[0].length)) {
      if (from === scope || (scope.endsWith("/") && from.startsWith(scope))) {
        const found = match(map);
        if (found) return found;
      }
    }
    const mapped = match(imports);
    if (mapped) return mapped;
    if (!urlLike)
      fail("UNRESOLVED_IMPORT", `Bare import ${JSON.stringify(specifier)} has no closed mapping`);
    if (networkedImports && /^https?:/.test(normalized)) return normalized;
    return local(normalized, from);
  }
  const importedStrings = createImportedStringResolver({
    readModule: url => JS_TYPES.has(moduleMime(url)) ? text(read(url)) : null,
    resolveModule,
  });
  const workerImportedStrings = createImportedStringResolver({
    readModule: url => JS_TYPES.has(moduleMime(url)) ? text(read(url)) : null,
    resolveModule: (specifier, from) => /^(\.?\.?\/|[a-z][\w+.-]*:)/i.test(specifier)
      ? local(specifier, from) : null,
  });
  function keyFor(url) {
    // Strip only the deployment prefix. Decoding a filename first would
    // confuse %3F and %23 with URL delimiters and merge distinct imports.
    const logical = url.startsWith(rootPrefix) ? url.slice(rootPrefix.length) : url;
    return "f3d-packed/" + digest(logical);
  }
  // Workers have their own module map, NOT the document's import map. Resolve
  // their static graph to absolute data module URLs before creating a same-origin
  // Blob entry. Native Worker owns messaging, transferable storage and lifetime.
  function moduleMime(url) {
    const mime = MIME[path.extname(new URL(url).pathname).toLowerCase()];
    if (!mime) fail("MODULE_MIME", `Module needs a known emitted MIME suffix: ${url}`);
    return mime;
  }
  function packAudioWorklet(source, url, realm) {
    const ast = acorn.parse(source, {ecmaVersion: "latest", sourceType: "module"});
    const replacements = [];
    let bytes = Buffer.byteLength(source);
    for (const node of audioWorkletImports(ast, fail)) {
      const specifier = node.source.value;
      if (!/^(\.?\.?\/|[a-z][\w+.-]*:)/i.test(specifier))
        fail("WORKLET_IMPORT", "Bare worklet imports need the original host route");
      const dependency = workerModuleFor(local(specifier, url), "javascript", realm);
      const value = JSON.stringify(dependency.data);
      bytes += Buffer.byteLength(value) - (node.source.end - node.source.start);
      if (bytes > maxBytes) fail("PACK_LIMIT", "Expanded audio worklet exceeds packing limit");
      replacements.push({start: node.source.start, end: node.source.end, value});
    }
    return edits(source, replacements);
  }
  function workerModuleFor(url, kind, worker) {
    const key = JSON.stringify([worker.kind, worker.entryUrl, kind, url]);
    if (workerActive.has(key))
      fail("WORKER_MODULE_CYCLE", "Bundle cyclic worker modules before single-file export");
    if (workerModules.has(key)) return workerModules.get(key);
    if (
      workerModules.size + workerClassics.size + modules.size >= maxFiles ||
      workerActive.size >= 64
    )
      fail("PACK_LIMIT", "Worker graph exceeds the identity/depth limit");
    if (url.startsWith("data:"))
      fail("DATA_MODULE", "Pre-encoded worker module sources require the normal build");
    workerActive.add(key);
    const original = read(url),
      record = { source: null, data: null, mime: moduleMime(url) };
    workerModules.set(key, record);
    try {
      // Requested type and response MIME are separate. Never turn a missing
      // JSON attribute or a JSON import of JavaScript into a successful load.
      // JSON and MIME-mismatched resources retain exact bytes and native errors.
      if (worker.kind === "audio-worklet" && !JS_TYPES.has(record.mime))
        fail("WORKLET_MIME", "Packed audio worklets require JavaScript MIME");
      record.source = worker.kind === "audio-worklet" ? packAudioWorklet(text(original), url, worker)
        : kind === "javascript" && JS_TYPES.has(record.mime)
        ? javascript(text(original), url, "module", worker) : original;
      record.data =
        dataUrl(record.source, record.mime) +
        "#" +
        digest(JSON.stringify([worker.kind, keyFor(worker.entryUrl), kind, keyFor(url)]));
      chargeWorker(record.data);
      return record;
    } finally {
      workerActive.delete(key);
    }
  }
  function workerClassicFor(url, worker) {
    // importScripts and fetch resolve relative to the worker's entry URL even
    // when the call lives in an imported classic script, NOT relative to that
    // imported script. The same source can therefore have several closures.
    const key = `classic:${worker.entryUrl}:${url}`;
    if (workerActive.has(key))
      fail("WORKER_SCRIPT_CYCLE", "Recursive classic imports require the normal build");
    if (workerClassics.has(key)) return workerClassics.get(key);
    if (
      workerModules.size + workerClassics.size + modules.size >= maxFiles ||
      workerActive.size >= 64
    )
      fail("PACK_LIMIT", "Worker graph exceeds the identity/depth limit");
    if (url.startsWith("data:"))
      fail("DATA_MODULE", "Pre-encoded worker scripts require the normal build");
    workerActive.add(key);
    try {
      const source = javascript(text(read(url)), url, "script", worker);
      const data =
        dataUrl(source, "text/javascript") + "#" + digest(keyFor(worker.entryUrl) + keyFor(url));
      chargeWorker(data);
      const record = { source, data };
      workerClassics.set(key, record);
      return record;
    } finally {
      workerActive.delete(key);
    }
  }
  function workerFactory(url, kind) {
    const key = kind + ":" + url;
    if (workers.has(key)) return workers.get(key);
    const active = "worker:" + key;
    if (workerActive.has(active))
      fail("WORKER_NESTING_CYCLE", "Cyclic worker construction requires the normal build");
    if (workerActive.size >= 64) fail("PACK_LIMIT", "Nested workers exceed the depth limit");
    const worker = {
      entryUrl: url, kind, factories: new Map(), names: new Set(),
      bindings: new Set(), hostUses: new Set(), preludeOffset: 0,
    };
    workerActive.add(active);
    let entry;
    try {
      entry = kind === "classic" ? workerClassicFor(url, worker) : workerModuleFor(url, "javascript", worker);
      if (worker.fetchUsed && worker.fetchMutated || worker.requestUsed && worker.requestMutated)
        fail("WORKER_BINDING", "Worker modules replace native fetch/Request; keep the normal networked build");
      if (worker.responseUsed && worker.responseMutated)
        fail("WORKER_BINDING", "Worker modules replace native Response behavior");
      for (const name of worker.hostUses)
        if (worker.bindings.has(name))
          fail("WORKER_BINDING", `Classic worker scripts rebind the host name ${name}`);
      if (worker.factories.size) {
        const declarations = [];
        for (const [name, expression] of worker.factories) {
          if (worker.names.has(name)) fail("WORKER_BINDING", "Classic worker factory name collision");
          declarations.push(`const ${name} = ${expression};`);
        }
        // Only the entry gets a prelude, after its original directive prologue.
        // importScripts remains repeatable and shares these private lexical
        // bindings without wrapping scripts or exposing new global properties.
        const offset = worker.preludeOffset;
        entry = { ...entry, source: entry.source.slice(0, offset) + "\n" +
          declarations.join("\n") + "\n" + entry.source.slice(offset) };
      }
    } finally { workerActive.delete(active); }
    if (typeof entry.source !== "string")
      fail("WORKER_MIME", "Module worker entry requires JavaScript MIME");
    // One cached URL per worker entry per creating realm, not one allocation per
    // constructor call. Do not revoke on terminate or pagehide: another worker,
    // a later invocation, or bfcache restoration may still need the same entry.
    // The File API releases this bounded URL table when the creating global dies.
    // Factory ESM scope prevents application locals from shadowing Blob or URL.
    const fields = `const source = ${JSON.stringify(entry.source)};\nlet cached;\n`;
    const getURL = `return cached ??= URL.createObjectURL(new Blob([source], {type:'text/javascript'}));`;
    const source = `// ${kind === "classic" ? "classic:" : ""}${keyFor(url)}\n` + fields +
      `export default function workerURL() {\n` +
      `  ${getURL}\n}\n`;
    const factory = dataUrl(source, "text/javascript");
    chargeWorker(factory);
    const record = { factory, classic: `(()=>{${fields}return function workerURL(){${getURL}};})()` };
    workers.set(key, record);
    return record;
  }
  function javascript(source, from, sourceType = "module", worker = false) {
    let ast;
    try {
      ast = acorn.parse(source, { ecmaVersion: "latest", sourceType });
    } catch (error) {
      fail("SCRIPT_PARSE", `${from}: ${error.message}`);
    }
    const fetchAnalysis = analyzeDocumentFetch(ast, {
      resolveImportedString: sourceType === "module" ? (worker ? workerImportedStrings : importedStrings)(from) : null,
      readWorkerModel: worker ? value => read(local(value, worker.entryUrl)) : null,
    });
    const documentFetch = worker ? {sites: []} : fetchAnalysis;
    const documentFetchSites = new Map(documentFetch.sites.map(site => [site.node, site]));
    const documentFetchArguments = new Set();
    // Every use of a confined Request shares its original URL. If any GET
    // checks integrity, preserve those exact bytes even for structured assets.
    const integrityURLs = new Set();
    for (const site of documentFetch.moduleUrlSites ?? []) {
      if (!site.admitted)
        fail("FETCH_URL", `${from}: ${site.reason} requires the normal networked build`);
      documentFetchUsed = true;
      documentRequestUsed ||= Boolean(site.request);
      if (site.integrity) integrityURLs.add(site.url);
    }
    const workerRequestSites = new Map((worker ? fetchAnalysis.requestSites : []).map(site => [site.node, site]));
    const workerRequestArguments = new Set();
    if (worker) {
      // Every imported module shares these globals, although its lexical
      // declarations remain private. Check the complete realm after traversal.
      worker.fetchMutated ||= fetchAnalysis.hostMutated;
      worker.requestMutated ||= fetchAnalysis.requestMutated;
      worker.responseMutated ||= fetchAnalysis.responseMutated;
    }
    documentFetchMutated ||= Boolean(documentFetch.hostMutated);
    documentRequestMutated ||= Boolean(documentFetch.requestMutated);
    documentResponseMutated ||= Boolean(documentFetch.responseMutated);
    const documentMedia = worker ? {sites: [], mutations: []} : analyzeDocumentMedia(ast, {
      resolveImportedString: sourceType === "module" ? importedStrings(from) : null,
    });
    for (const name of documentMedia.mutations) documentMediaMutations.add(name);
    const documentFonts = worker ? {sites: [], mutations: []} : analyzeDocumentFonts(ast, {
      resolveImportedString: sourceType === "module" ? importedStrings(from) : null,
    });
    for (const name of documentFonts.mutations) documentFontMutations.add(name);
    const documentStylesheets = worker ? {sites: [], mutations: []} : analyzeDocumentStylesheets(ast, {
      resolveImportedString: sourceType === "module" ? importedStrings(from) : null, documentBaseUrl: base,
    });
    for (const name of documentStylesheets.mutations) documentStylesheetMutations.add(name);
    const replacements = [],
      allowedMeta = new Set(),
      workerURLs = new Set(),
      workerImports = [];
    for (const sheet of documentStylesheets.sites) {
      if (!sheet.admitted)
        fail("STYLESHEET_URL", `${from}: ${sheet.reason} requires the normal networked build`);
      if (!sheet.resources.length) continue;
      if (sheet.resources.some(value => !isLocalDocumentFetchUrl(value, {documentRoot: documentBaseRoot})))
        fail("STYLESHEET_URL", `${from}: external or unmapped stylesheet resources require the normal networked build`);
      documentStylesheetsUsed = true;
      const mapping = sheet.candidates.map(value => [value, rewriteStylesheetSource(value, url => {
        const target = local(url, base), ext = path.extname(new URL(target).pathname).toLowerCase();
        return assetFor(target, false, !MIME[ext]?.startsWith("image/"));
      })]);
      const dispatch = mapping.map(([value, target]) =>
        `s===${JSON.stringify(value)}?${JSON.stringify(target)}:`).join("");
      // Resolve the native method before evaluating the original argument.
      // Its return value (including replace()'s native Promise) is untouched.
      replacements.push({start: sheet.argument.start, end: sheet.argument.start, value: `(s=>${dispatch}s)((`},
        {start: sheet.argument.end, end: sheet.argument.end, value: "))"});
    }
    for (const font of documentFonts.sites) {
      if (!font.admitted)
        fail("FONT_URL", `${from}: ${font.reason} requires the normal networked build`);
      if (font.binary) {
        documentFontHosts.add(font.binaryHost);
        continue;
      }
      if (font.moduleRelative) {
        documentFontHosts.add("FontFace"); documentFontHosts.add("URL");
        continue;
      }
      if (!font.resources.length || font.resources.every(value => value.startsWith("data:"))) continue;
      if (font.resources.some(value => !value.startsWith("data:") &&
          !isLocalDocumentFetchUrl(value, {documentRoot: documentBaseRoot})))
        fail("FONT_URL", `${from}: external or unmapped document-root fonts require the normal networked build`);
      documentFontHosts.add("FontFace");
      const mapping = font.candidates.map(value => [value,
        rewriteFontSource(value, url => assetFor(local(url, base), false, true))]);
      const dispatch = mapping.map(([value, target]) =>
        `s===${JSON.stringify(value)}?${JSON.stringify(target)}:`).join("");
      // Keep family/source/descriptors evaluation at the native constructor.
      // A FontFace does not expose its source string, so its object, methods,
      // loading promises and FontFaceSet membership need no wrapper or mirror.
      replacements.push({start: font.argument.start, end: font.argument.start, value: `(s=>${dispatch}s)((`},
        {start: font.argument.end, end: font.argument.end, value: "))"});
    }
    for (const media of documentMedia.sites) {
      const resources = media.resources ?? media.candidates;
      if (media.candidates.length && resources.every(value => value.startsWith("data:"))) continue;
      if (!media.admitted)
        fail("MEDIA_URL", `${from}: ${media.reason} requires the normal networked build`);
      if (resources.some(value => !value.startsWith("data:") &&
          !isLocalDocumentFetchUrl(value, {documentRoot: documentBaseRoot})))
        fail("MEDIA_URL", `${from}: external or unmapped document-root media requires the normal networked build`);
      documentMediaUsed.add(media.host);
      const embed = value => assetFor(local(value, base));
      const mapping = media.candidates.map(value => [value,
        media.field === "srcset" ? rewriteSrcset(value, embed) : embed(value)]);
      const dispatch = mapping.map(([value, target]) =>
        `s===${JSON.stringify(value)}?${JSON.stringify(target)}:`).join("");
      if (media.node.type === "AssignmentExpression") {
        // A setter receives the physical URL, but the assignment expression
        // still returns its original logical string. Evaluate its receiver
        // before the RHS, once each, and preserve nested resource edits.
        const receiver = media.node.left.object;
        replacements.push({start: media.node.start, end: receiver.start,
          value: `((r,s)=>(r[${JSON.stringify(media.field)}]=${dispatch}s,s))((`},
        {start: receiver.end, end: media.argument.start, value: "),("},
        {start: media.argument.end, end: media.node.end, value: "))"});
      } else {
        // Native Audio construction/calls retain all arguments and their
        // order; only the URL operand changes at its original evaluation.
        replacements.push({start: media.argument.start, end: media.argument.start, value: `(s=>${dispatch}s)((`},
          {start: media.argument.end, end: media.argument.end, value: "))"});
      }
    }
    const workerSites = [],
      names = new Set(),
      bindings = new Set();
    const sourceLoaderRuntime = !worker && sourceType === "module" && readThreeLoaderResourceModule(source, ast);
    // FileLoader and ImageBitmapLoader fetch these URLs. ImageLoader also
    // assigns image URLs directly to a DOM image, independently of fetch.
    if (sourceLoaderRuntime) {
      // A payload may be shared with another logical URL of a different type.
      const threeMf = new Set(), fbx = new Set();
      for (const [name, value] of sourceLoaderRuntime.entries) {
        const key = Array.isArray(value) ? value[0] : name;
        if (/\.3mf(?:[?#]|$)/i.test(name)) threeMf.add(key);
        if (/\.fbx(?:[?#]|$)/i.test(name)) fbx.add(key);
      }
      for (const [key, {data: url, uses}] of sourceLoaderRuntime.payloads) {
        // One literal can supply several independently retained responses.
        const header = /^data:[^,]*;base64,/.exec(url);
        if (header) {
          const bytes = Buffer.byteLength(url.slice(header[0].length), "base64") * uses;
          if (url.startsWith("data:application/wasm;")) decodedWasmAssetBytes += bytes;
          else decodedLoaderAssetBytes += bytes;
          if (url.startsWith("data:image/svg+xml;")) svgStyles(Buffer.from(url.slice(header[0].length), "base64"));
          if (threeMf.has(key)) {
            // ThreeMFLoader creates Blob image URLs for these ZIP entries.
            const zip = Buffer.from(url.slice(header[0].length), "base64");
            if (zip.includes("3D/Texture/") || zip.includes("3D/Textures/")) usesSource("img-src", "blob:");
          }
          if (fbx.has(key)) {
            const model = Buffer.from(url.slice(header[0].length), "base64");
            for (const scheme of fbxLoaderAssets(model, fail).imageSources) usesSource("img-src", scheme);
          }
        }
        embeddedSource(url, true);
        if (/^data:image\//i.test(url)) usesSource("img-src", "data:");
        const model = /^data:model\/gltf(-binary|\+json);[^,]*;base64,/.exec(url);
        if (model) rawGltfImageSources(Buffer.from(url.slice(model[0].length), "base64"), model[1] === "-binary");
      }
      if (sourceLoaderRuntime.usdImages) usesSource("img-src", "blob:");
    }
    const workerLoaderRuntime = worker && sourceType === "module" && isThreeWorkerLoaderResourceModule(source, ast);
    const ancestorsByNode = new WeakMap(), scopedBindings = new WeakMap(), hostWrites = new Set(), writes = [];
    const functions = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
    const strictScope = node => ["ClassDeclaration", "ClassExpression", "StaticBlock"].includes(node.type) ||
      (node.type === "Program" ? node.body : functions.has(node.type) ? node.body.body : [])?.some(statement => statement.directive === "use strict");
    const scopeTypes = new Set(["Program", "BlockStatement", "StaticBlock", "SwitchStatement", "CatchClause",
      "ForStatement", "ForInStatement", "ForOfStatement", "ClassDeclaration", "ClassExpression", ...functions]);
    const scopeFor = (ancestors, variable = false) => {
      const scope = [...ancestors].reverse().find(node => variable
        ? node.type === "Program" || node.type === "StaticBlock" || functions.has(node.type) : scopeTypes.has(node.type));
      // Body vars are hoisted through body blocks, but are not visible while
      // default parameters (or closures created there) are evaluated.
      return variable && functions.has(scope?.type) ? scope.body : scope;
    };
    const literal = (node) =>
      node?.type === "Literal" && typeof node.value === "string"
        ? node.value
        : node?.type === "TemplateLiteral" && !node.expressions.length
          ? node.quasis[0].value.cooked
          : null;
    const add = (node, value) => replacements.push({ start: node.start, end: node.end, value });
    const result = (node) => {
      let depth = 0;
      while (node?.type === "SequenceExpression") {
        if (++depth > 64) fail("IMPORT_ATTRIBUTES", `${from}: attribute analysis exceeds its bound`);
        node = node.expressions.at(-1);
      }
      return node;
    };
    function importKind(node) {
      const invalid = () => fail("IMPORT_ATTRIBUTES", `${from}: imports need a statically known plain type dictionary`);
      function dictionary(value) {
        value = result(value);
        if (value?.type !== "ObjectExpression" || value.properties.some((p) =>
          p.type !== "Property" || p.computed || p.method || p.kind !== "init" ||
          (p.key.name ?? p.key.value) === "__proto__")) invalid();
        return value.properties;
      }
      let attributes = node.attributes ?? [];
      if (node.type === "ImportExpression") {
        if (!node.options) return "javascript";
        const options = dictionary(node.options);
        const maps = options.filter((p) => (p.key.name ?? p.key.value) === "with");
        if (maps.length > 1) invalid();
        attributes = maps.length ? dictionary(maps[0].value) : [];
      }
      const types = attributes.filter((p) => (p.key.name ?? p.key.value) === "type");
      if (!types.length) return "javascript";
      const kind = types.length === 1 ? literal(result(types[0].value)) : null;
      if (kind !== "json" && kind !== "css") invalid();
      // All original options/attribute expressions remain, including side
      // effects and unsupported extra keys that the native importer rejects.
      return kind;
    }
    function bind(node, target = bindings) {
      if (!node) return;
      if (node.type === "Identifier") target.add(node.name);
      else if (node.type === "RestElement") bind(node.argument, target);
      else if (node.type === "AssignmentPattern") bind(node.left, target);
      else if (node.type === "ArrayPattern") node.elements.forEach(value => bind(value, target));
      else if (node.type === "ObjectPattern")
        node.properties.forEach((p) => bind(p.type === "RestElement" ? p.argument : p.value, target));
      else if (node.type === "MemberExpression" && node.object.type === "Identifier" &&
          ["globalThis", "self", "window"].includes(node.object.name)) {
        const name = node.computed ? literal(node.property) : node.property.name;
        if (name !== null) target.add(name);
        else ["Worker", "URL", "Blob", "fetch", "importScripts", "AudioContext", "OfflineAudioContext"].forEach((n) => target.add(n));
      }
    }
    function bindIn(scope, pattern) {
      if (!scopedBindings.has(scope)) scopedBindings.set(scope, new Set());
      bind(pattern, scopedBindings.get(scope));
    }
    const locallyBound = (node, name) => {
      const ancestors = ancestorsByNode.get(node) ?? [];
      return ancestors.some((scope, index) => scopedBindings.get(scope)?.has(name) &&
        // A switch discriminant runs before entering the case lexical scope.
        !(scope.type === "SwitchStatement" && ancestors[index + 1] === scope.discriminant));
    };
    function recordHostWrite(node) {
      if (!node) return;
      if (node.type === "Identifier") { if (!locallyBound(node, node.name)) hostWrites.add(node.name); }
      else if (node.type === "MemberExpression") bind(node, hostWrites);
      else if (node.type === "RestElement") recordHostWrite(node.argument);
      else if (node.type === "AssignmentPattern") recordHostWrite(node.left);
      else if (node.type === "ArrayPattern") node.elements.forEach(recordHostWrite);
      else if (node.type === "ObjectPattern") node.properties.forEach(p => recordHostWrite(p.type === "RestElement" ? p.argument : p.value));
    }
    // Bundled addons may contain an unrelated local `URL` (GLTFLoader does).
    // Resolve document-module host uses in their lexical scope. Keep classic
    // worker realm checks conservative across scripts and imported modules.
    const boundAt = (node, name) => (ancestorsByNode.get(node) ?? []).some(parent => parent.type === "WithStatement") ||
      (worker ? bindings.has(name) : hostWrites.has(name) || locallyBound(node, name));
    function writtenHost(node) {
      // Module locals are isolated; direct writes to a classic realm's host
      // globals are not. Track writes even in ESM helpers of that realm.
      if (!node || worker?.kind !== "classic") return;
      if (node.type === "Identifier") {
        if (["Worker", "URL", "Blob", "fetch", "importScripts", "self", "globalThis"].includes(node.name))
          worker.bindings.add(node.name);
      } else if (node.type === "MemberExpression" &&
          ["globalThis", "self"].includes(node.object.name)) {
        const name = node.computed ? literal(node.property) : node.property.name;
        if (name !== null) worker.bindings.add(name);
        else ["Worker", "URL", "Blob", "fetch", "importScripts"].forEach((n) => worker.bindings.add(n));
      } else if (node.type === "ArrayPattern") node.elements.forEach(writtenHost);
      else if (node.type === "ObjectPattern") node.properties.forEach((p) => writtenHost(p.type === "RestElement" ? p.argument : p.value));
      else if (node.type === "RestElement") writtenHost(node.argument);
      else if (node.type === "AssignmentPattern") writtenHost(node.left);
    }
    walk.fullAncestor(ast, (node, _state, ancestors) => {
      ancestorsByNode.set(node, ancestors.slice());
      const parents = ancestors.slice(0, -1);
      if (node.type === "Identifier") names.add(node.name);
      if (node.type === "VariableDeclarator") {
        bind(node.id);
        bindIn(scopeFor(parents, parents.at(-1)?.kind === "var"), node.id);
      }
      if (functions.has(node.type)) {
        bind(node.id);
        node.params.forEach(parameter => { bind(parameter); bindIn(node, parameter); });
        if (node.id) bindIn(node, node.id);
        if (node.type === "FunctionDeclaration") {
          bindIn(scopeFor(parents), node.id);
          if (sourceType === "script" && !parents.some(strictScope)) bindIn(scopeFor(parents, true), node.id);
        }
      }
      if (node.type === "ClassDeclaration" || node.type === "ClassExpression") {
        bind(node.id);
        if (node.id) bindIn(node, node.id);
        if (node.type === "ClassDeclaration") bindIn(scopeFor(parents), node.id);
      }
      if (/^Import.*Specifier$/.test(node.type)) { bind(node.local); bindIn(ast, node.local); }
      if (node.type === "CatchClause") { bind(node.param); bindIn(node, node.param); }
      if (node.type === "AssignmentExpression") { bind(node.left); writtenHost(node.left); writes.push(node.left); }
      if (node.type === "UpdateExpression" || (node.type === "UnaryExpression" && node.operator === "delete")) {
        bind(node.argument); writtenHost(node.argument); writes.push(node.argument);
      }
      if (node.type === "ForInStatement" || node.type === "ForOfStatement") { bind(node.left); writtenHost(node.left); writes.push(node.left); }
      if (
        node.type === "NewExpression" &&
        node.callee.type === "Identifier" &&
        node.callee.name === "Worker"
      )
        workerSites.push(node);
      if (
        worker &&
        ((node.type === "Identifier" && node.name === "location") ||
          (node.type === "MemberExpression" &&
            (node.property.name ?? node.property.value) === "location"))
      )
        fail("WORKER_LOCATION", "Worker location observation requires the normal build");
    });
    writes.forEach(recordHostWrite);
    if (!worker) {
      if (mayMutateAudioWorklet(ast)) documentBindings.add(audioWorkletMethod);
      for (const name of names) documentNames.add(name);
      for (const name of hostWrites) documentBindings.add(name);
      if (sourceType === "script")
        for (const name of scopedBindings.get(ast) ?? []) documentBindings.add(name);
    }
    if (worker && sourceType === "script") {
      for (const name of names) worker.names.add(name);
      for (const name of bindings) worker.bindings.add(name);
      if (from === worker.entryUrl) {
        worker.preludeOffset = source.startsWith("#!") ? source.indexOf("\n") + 1 : 0;
        for (const node of ast.body) {
          if (node.type !== "ExpressionStatement" || node.directive === undefined) break;
          worker.preludeOffset = node.end;
        }
      }
    }
    if (names.has("WebAssembly")) usesSource("script-src", "'wasm-unsafe-eval'");
    function uses(...names) {
      if (worker?.kind === "classic") for (const name of names) worker.hostUses.add(name);
      else if (!worker) for (const name of names) documentWorkerUses.add(name);
    }
    const classifyImport = createDynamicImportClassifier(ast,
      (worker ? workerImportedStrings : importedStrings)(from));
    function classifyWorkerFetch(node) {
      const sidecar = fetchAnalysis.workerUri(node);
      if (sidecar) worker.responseUsed = true;
      return sidecar ?? classifyImport(node);
    }
    // Rewrite finite URL results at their use, keeping declarations, selectors,
    // native URL construction and caller options in their original order.
    function rewriteURLs(node, origin, emit, code, depth = 0, budget = { count: 0 }) {
      if (!node || depth > 64 || budget.count >= 64) fail(code, `${from}: URL choices exceed their bound`);
      const value = literal(node);
      if (value !== null) {
        if (!value) fail(code, `${from}: URL must be nonempty`);
        budget.count++;
        add(node, emit(value, origin));
      } else if (node.type === "SequenceExpression") {
        rewriteURLs(node.expressions.at(-1), origin, emit, code, depth + 1, budget);
      } else if (node.type === "ConditionalExpression") {
        rewriteURLs(node.consequent, origin, emit, code, depth + 1, budget);
        rewriteURLs(node.alternate, origin, emit, code, depth + 1, budget);
      } else if (node.type === "NewExpression" && node.callee.type === "Identifier" && node.callee.name === "URL") {
        const [ref, base] = node.arguments;
        if (boundAt(node, "URL") || node.arguments.length !== 2 ||
            base?.type !== "MemberExpression" || base.computed ||
            base.object.type !== "MetaProperty" || base.property.name !== "url")
          fail(code, `${from}: expected an unshadowed module-relative URL`);
        uses("URL");
        allowedMeta.add(base.object);
        workerURLs.add(node);
        rewriteURLs(ref, from, emit, code, depth + 1, budget);
      } else {
        let targets;
        try { targets = [...finiteImports(node, new Map(), 0, code === "WORKER_FETCH" ? classifyWorkerFetch : classifyImport)]; }
        catch (error) {
          if (error instanceof HtmlPackingError && error.code === "DYNAMIC_IMPORT_OPEN")
            fail(code, `${from}: URL must have finite string results`);
          throw error;
        }
        if (!targets.length || targets.some(value => !value) || budget.count + targets.length > 64)
          fail(code, `${from}: URL choices exceed their bound or contain an empty URL`);
        budget.count += targets.length;
        const chain = targets.map(value =>
          `v === ${JSON.stringify(value)} ? ${emit(value, origin)} : `).join("");
        // Insertion edits preserve any nested source effects that have their
        // own import/resource/worker edits. The original value is read once.
        replacements.push({start: node.start, end: node.start, value: `((v) => ${chain}v)(`});
        replacements.push({start: node.end, end: node.end, value: ")"});
      }
    }
    if (!worker && source.includes("audioWorklet")) {
      // The same processor dependency loaded through two entry points must
      // evaluate once in each AudioContext. Share its URL across these entries.
      const realm = {kind: "audio-worklet", entryUrl: documentUrl};
      for (const {node, host} of findAudioWorkletCalls(ast, boundAt, () =>
        fail("WORKLET_BINDING", "An unknown or customized audio worklet needs the normal build"))) {
        uses(host, audioWorkletMethod);
        rewriteURLs(node.arguments[0], base, (value, origin) =>
          JSON.stringify(workerModuleFor(local(value, origin), "javascript", realm).data), "WORKLET_URL");
      }
    }
    for (const site of workerSites) {
      // This exact emitted module is the host boundary for hash-proven source
      // codec sites. Retain native construction of their source-created Blob
      // URLs; never infer this permission from an import/export or class name.
      if (sourceLoaderRuntime) {
        usesSource("worker-src", "blob:");
        continue;
      }
      if (boundAt(site, "Worker") || boundAt(site, "URL"))
        fail("WORKER_BINDING", "Shadowed Worker/URL bindings require the normal build");
      if (site.arguments.length < 1 || site.arguments.length > 2)
        fail("WORKER_OPTIONS", "Worker requires a static URL and optional static type");
      const [argument, expression] = site.arguments;
      const options = result(expression);
      if (options && !(options.type === "Literal" && options.value === null) && options.type !== "ObjectExpression")
        fail("WORKER_OPTIONS", "Worker type must be a static option");
      let kind = "classic";
      for (const prop of options?.properties ?? []) {
        if (prop.type !== "Property" || prop.computed || prop.method || prop.kind !== "init" ||
            (prop.key.name ?? prop.key.value) === "__proto__")
          fail("WORKER_OPTIONS", "Worker options must have plain noncomputed properties");
        if ((prop.key.name ?? prop.key.value) === "type") kind = literal(result(prop.value));
      }
      if (!["classic", "module"].includes(kind))
        fail("WORKER_OPTIONS", "Explicit Worker options require a literal classic/module type");
      uses("Worker", "URL", "Blob");
      rewriteURLs(argument, worker ? worker.entryUrl : base, (value, origin) => {
        const childUrl = local(value, origin), record = workerFactory(childUrl, kind);
        if (sourceType === "script") {
          const name = "__f3d_worker_" + digest(kind + ":" + keyFor(childUrl));
          (worker ? worker.factories : documentFactories).set(name, record.classic);
          return `${name}()`;
        }
        let name = `__f3d_packed_worker_${workerImports.length}`;
        while (names.has(name) || bindings.has(name)) name += "_";
        names.add(name);
        workerImports.push(`import ${name} from ${JSON.stringify(record.factory)};`);
        return `${name}()`;
      }, "WORKER_URL");
    }
    // A single import expression may select several live URLs.
    let liveSite = false;
    function importSite(node) {
      liveSite = false;
      importSource(node.source, importKind(node));
      if (liveSite) liveImportSites++;
    }
    const importTarget = (value, kind, urlSemantics) => {
      if (!worker) {
        const url = urlSemantics && !networkedImports ? local(value, from) : resolveModule(value, from, urlSemantics);
        if (networkedImports && /^https?:/.test(url)) {
          // A packed module loses its source URL scope. Map an absolute alias
          // to the once-resolved URL so a second map cannot redirect it.
          const alias = "f3d-packed:" + keyFor(url).slice(11);
          liveModules.set(alias, url);
          usesSource("script-src", new URL(url).origin);
          liveSite = true;
          return alias;
        }
        const record = moduleFor(url, null, kind);
        // A URL constructor needs an absolute alias, not a bare map key. The
        // map resolves it after traversal, so document cycles still close.
        if (urlSemantics) return record.urlKey ??= "f3d-packed:" + record.key.slice(11);
        record.importedByKey = true;
        return record.key;
      }
      // A page's import map must not give a bare worker import invented meaning.
      if (!urlSemantics && !/^(\.?\.?\/|[a-z][\w+.-]*:)/i.test(value))
        fail("WORKER_IMPORT", "Bare worker imports must be bundled before export");
      // Chrome checks the module worker's imported data URLs against
      // worker-src too. A worker with no such imports needs only blob:.
      usesSource("worker-src", "data:");
      return workerModuleFor(local(value, from), kind, worker).data;
    };
    function importSource(node, kind, urlSemantics = false, depth = 0) {
      if (depth > 64) fail("DYNAMIC_IMPORT_OPEN", `${from}: import analysis exceeds its bound`);
      const value = literal(node);
      if (value !== null) {
        add(node, JSON.stringify(importTarget(value, kind, urlSemantics)));
        return;
      }
      if (node.type === "SequenceExpression") {
        importSource(node.expressions.at(-1), kind, urlSemantics, depth + 1);
        return;
      }
      if (node.type === "ConditionalExpression") {
        importSource(node.consequent, kind, urlSemantics, depth + 1);
        importSource(node.alternate, kind, urlSemantics, depth + 1);
        return;
      }
      if (node.type === "NewExpression" && node.callee.type === "Identifier" && node.callee.name === "URL") {
        const [ref, base] = node.arguments;
        if (boundAt(node, "URL") || node.arguments.length !== 2 ||
            base?.type !== "MemberExpression" || base.computed ||
            base.object.type !== "MetaProperty" || base.property.name !== "url")
          fail("IMPORT_URL", `${from}: imports need an unshadowed module-relative URL`);
        uses("URL");
        allowedMeta.add(base.object);
        // Rewrite result leaves to absolute data URLs (workers) or absolute
        // map aliases (documents), retaining construction and selector effects.
        importSource(ref, kind, true, depth + 1);
        return;
      }
      const targets = [...finiteImports(node, new Map(), 0, classifyImport)];
      const chain = targets
        .map(
          (target) =>
            `v === ${JSON.stringify(target)} ? ${JSON.stringify(importTarget(target, kind, urlSemantics))} : `,
        )
        .join("");
      // Insert wrappers rather than replace the expression: nested imports in
      // a selector retain their own edits and original evaluation ordering.
      replacements.push({ start: node.start, end: node.start, value: `((v) => ${chain}v)(` });
      replacements.push({ start: node.end, end: node.end, value: ")" });
    }
    // Mark executable URL operands before bottom-up traversal can mistake them
    // for ordinary binary assets. Do not mark URLs in selector side effects.
    function markImportURLs(node, depth = 0) {
      if (!node) return;
      if (depth > 64) fail("DYNAMIC_IMPORT_OPEN", `${from}: import analysis exceeds its bound`);
      if (node.type === "NewExpression" && node.callee.name === "URL") workerURLs.add(node);
      else if (node.type === "SequenceExpression") markImportURLs(node.expressions.at(-1), depth + 1);
      else if (node.type === "ConditionalExpression") {
        markImportURLs(node.consequent, depth + 1);
        markImportURLs(node.alternate, depth + 1);
      }
    }
    function hostCall(node, name) {
      return node.callee.type === "Identifier" && node.callee.name === name ||
        node.callee.type === "MemberExpression" && !node.callee.computed &&
        ["self", "globalThis"].includes(node.callee.object.name) && node.callee.property.name === name;
    }
    function hostBinding(node, name) {
      return bindings.has(name) || node.callee.type === "MemberExpression" && bindings.has(node.callee.object.name);
    }
    function useHost(node, name) {
      uses(name);
      if (node.callee.type === "MemberExpression") uses(node.callee.object.name);
    }
    // Bundled controls (including r186 lil-gui) install a literal stylesheet
    // through an immediately invoked function. Authorize just that CSS text.
    function inlineStylesheet(call) {
      const fn = call.callee;
      if (worker || !["FunctionExpression", "ArrowFunctionExpression"].includes(fn.type) ||
          fn.body.type !== "BlockStatement" || fn.params.length !== 1 || fn.params[0].type !== "Identifier" ||
          call.arguments.length !== 1 || typeof call.arguments[0].value !== "string") return;
      const [declaration, statement] = fn.body.body;
      if (declaration?.type !== "VariableDeclaration" || declaration.declarations.length !== 1) return;
      const {id, init} = declaration.declarations[0];
      const create = init?.callee, set = statement?.expression;
      if (id.type !== "Identifier" || init?.type !== "CallExpression" ||
          create.type !== "MemberExpression" || create.computed || create.object.name !== "document" ||
          boundAt(create.object, "document") || create.property.name !== "createElement" ||
          init.arguments[0]?.value !== "style" || set?.type !== "AssignmentExpression" || set.operator !== "=" ||
          set.left.type !== "MemberExpression" || set.left.computed || set.left.object.name !== id.name ||
          !["innerHTML", "textContent"].includes(set.left.property.name) || set.right.name !== fn.params[0].name) return;
      const cssText = call.arguments[0].value;
      usesSource("style-src", cspHash(cssText));
      for (const {url} of cssResources(cssText)) embeddedSource(url);
    }
    walk.simple(ast, {
      // Acorn skips noncomputed property names in the Identifier walk.
      // The numeric runtime reads globalThis.WebAssembly on first use.
      MemberExpression(node) {
        const host = node.object;
        if (host.type === "Identifier" && ["globalThis", "self", "window"].includes(host.name) &&
            (node.computed ? literal(node.property) : node.property.name) === "WebAssembly" &&
            !locallyBound(host, host.name))
          usesSource("script-src", "'wasm-unsafe-eval'");
      },
      ImportExpression(node) { markImportURLs(node.source); },
      CallExpression(node) {
        inlineStylesheet(node);
        if (worker?.kind === "classic" && hostCall(node, "importScripts"))
          node.arguments.forEach((argument) => markImportURLs(argument));
        if (worker && hostCall(node, "fetch"))
          markImportURLs(workerRequestSites.get(node)?.argument ?? node.arguments[0]);
      },
    });
    walk.simple(ast, {
      ImportDeclaration: importSite,
      ExportNamedDeclaration(node) {
        if (node.source) importSite(node);
      },
      ExportAllDeclaration: importSite,
      ImportExpression(node) {
        // On the explicitly networked route the absolute URL returned by the
        // native URL constructor can still be imported from a Blob/data module.
        // A bare or relative open string would lose its original referrer.
        const ref = node.source;
        if (networkedImports && !worker && ref.type === "MemberExpression" &&
            !ref.computed && ref.property.name === "href" && ref.object.type === "NewExpression" &&
            ref.object.callee.type === "Identifier" && ref.object.callee.name === "URL" &&
            !boundAt(ref.object, "URL") && !ref.object.arguments.some(arg => arg.type === "SpreadElement") &&
            ref.object.arguments.length >= 1 && ref.object.arguments.length <= 2 &&
            !ref.object.arguments.some(arg => arg.type === "MemberExpression" && arg.object.type === "MetaProperty")) {
          uses("URL");
          liveImportSites++;
          return;
        }
        importSite(node);
      },
      NewExpression(node) {
        if (workerURLs.has(node) || workerSites.includes(node)) return;
        if (
          node.callee.type === "MemberExpression" &&
          ["Worker", "SharedWorker"].includes(node.callee.property.name ?? literal(node.callee.property))
        )
          fail("WORKER_BINDING", "Qualified worker constructors require the normal build");
        if (
          node.callee.type === "Identifier" &&
          ["Worker", "SharedWorker", "XMLHttpRequest", "WebSocket", "EventSource"].includes(
            node.callee.name,
          )
        ) {
          fail("HOST_RESOURCE", `${node.callee.name} needs the ordinary application build`);
        }
        if (node.callee.type !== "Identifier" || node.callee.name !== "URL") return;
        const [ref, origin] = node.arguments;
        const isMetaUrl =
          origin?.type === "MemberExpression" &&
          origin.object.type === "MetaProperty" &&
          origin.object.meta.name === "import" && origin.object.property.name === "meta" &&
          (origin.computed ? literal(origin.property) === "url" : origin.property.name === "url");
        if (!isMetaUrl) return;
        const value = literal(ref);
        if (node.arguments.length !== 2)
          fail("DYNAMIC_ASSET", `${from}: asset URL needs one selector and its module base`);
        if (boundAt(node, "URL")) fail("WORKER_BINDING", `${from}: shadowed asset URL constructor`);
        uses("URL");
        allowedMeta.add(origin.object);
        // The resulting URL can be fetched in a different module, including
        // by Three's FileLoader. Mark this use even on an asset cache hit.
        usesSource("connect-src", "data:");
        const raw = Boolean(workerLoaderRuntime) || integrityURLs.has(node);
        if (value !== null) {
          add(node, `new URL(${JSON.stringify(assetFor(local(value, from), false, raw))})`);
        } else {
          let candidates;
          try { candidates = [...finiteImports(ref, new Map(), 0, classifyImport)]; }
          catch { fail("DYNAMIC_ASSET", `${from}: asset URL is not a bounded string expression`); }
          const chain = candidates.map(candidate =>
            `s === ${JSON.stringify(candidate)} ? ${JSON.stringify(assetFor(local(candidate, from), false, raw))} : `).join("");
          // Wrappers preserve selector side effects, TDZ and nested URL/import
          // edits while keeping the original native URL constructor and base.
          replacements.push({start: ref.start, end: ref.start, value: `(s => ${chain}s)((`},
            {start: ref.end, end: ref.end, value: "))"});
        }
      },
      CallExpression(node) {
        if (worker && hostCall(node, "importScripts")) {
          if (node.optional || hostBinding(node, "importScripts")) {
            fail("WORKER_BINDING", "Shadowed/optional importScripts requires the normal build");
          }
          // A module worker's native importScripts throws, even with no args.
          // Do not read its string targets or turn the call into an ESM import.
          if (worker.kind !== "classic") return;
          useHost(node, "importScripts");
          for (const argument of node.arguments) {
            rewriteURLs(argument, worker.entryUrl, (value, origin) =>
              JSON.stringify(workerClassicFor(local(value, origin), worker).data), "WORKER_SCRIPT_URL");
          }
          return; // Keep the native call, order, repeated evaluation and throws.
        }
        if (worker && hostCall(node, "fetch")) {
          const request = workerRequestSites.get(node);
          const options = result(node.arguments[1]);
          if (node.arguments.length > 2 || node.optional || hostBinding(node, "fetch") ||
              options && !(options.type === "Literal" && options.value === null) &&
              (options.type !== "ObjectExpression" || options.properties.some((p) =>
                p.type !== "Property" || p.computed || p.method || p.kind !== "init" ||
                (p.key.name ?? p.key.value) === "__proto__")))
            fail("WORKER_FETCH", "Only unshadowed static GET worker fetches are packaged");
          const methods = options?.properties?.filter((p) => (p.key.name ?? p.key.value) === "method") ?? [];
          if (methods.length && literal(result(methods.at(-1).value))?.toUpperCase() !== "GET")
            fail("WORKER_FETCH", "Only static GET worker fetches are packaged");
          if (request && (!request.admitted || hostBinding(request.request, "Request")))
            fail("WORKER_FETCH", `${from}: Request ${request.reason} requires the normal networked build`);
          useHost(node, "fetch");
          worker.fetchUsed = true;
          if (request) {
            useHost(request.request, "Request");
            worker.requestUsed = true;
            // Several native fetch calls can consume one confined Request.
            // Embed its URL once at construction, never reconstruct at a use.
            if (workerRequestArguments.has(request.argument)) return;
            workerRequestArguments.add(request.argument);
          }
          rewriteURLs(request?.argument ?? node.arguments[0], worker.entryUrl, (value, origin) => {
            if (!value.startsWith("data:") && new URL(value, origin).protocol !== "file:")
              fail("FETCH_URL", "External worker fetches require the normal networked build");
            // A GET response is an opaque body, even with a CSS/model suffix.
            return JSON.stringify(assetFor(local(value, origin), false, true));
          }, "WORKER_FETCH");
          return;
        }
        if (
          node.callee.type === "Identifier" &&
          ["eval", "importScripts"].includes(node.callee.name)
        )
          fail("DYNAMIC_CODE", "Dynamic code cannot establish a closed module graph");
        let request = documentFetchSites.get(node);
        if (request?.modelRead) {
          if (!request.admitted) fail("FETCH_URL", `${from}: ${request.reason} requires the normal networked build`);
          const uri = modelFetchUri(request.modelRead, value => read(local(value, base)));
          if (!uri)
            fail("FETCH_URL", `${from}: an unproved glTF response URI needs the normal networked build`);
          documentResponseUsed = true;
          request = {...request, candidates: [uri]};
        }
        if (request && request.candidates.every(value => value.startsWith("data:"))) {
          for (const value of request.candidates) embeddedSource(value, true);
          return;
        }
        if (request) {
          if (!request.admitted)
            fail("FETCH_URL", `${from}: ${request.reason} requires the normal networked build`);
          if (request.candidates.some(value => !value.startsWith("data:") &&
              !isLocalDocumentFetchUrl(value, {documentRoot: documentBaseRoot})))
            fail("FETCH_URL", `${from}: external or unmapped document-root fetches require the normal networked build`);
          documentFetchUsed = true;
          documentRequestUsed ||= Boolean(request.request);
          // Several fetches can consume one private const Request. Its URL
          // still evaluates once, at the original constructor, not per use.
          if (documentFetchArguments.has(request.argument)) return;
          documentFetchArguments.add(request.argument);
          const mapping = request.candidates.map(value =>
            [value, assetFor(local(value, base), false, true)]);
          // Only the argument changes. Keep its effects/TDZ behavior, the
          // native callee/receiver, options, response streams and abort signal.
          const dispatch = mapping.map(([value, target]) =>
            `s===${JSON.stringify(value)}?${JSON.stringify(target)}:`).join("");
          replacements.push({start: request.argument.start, end: request.argument.start, value: `(s=>${dispatch}s)((`},
            {start: request.argument.end, end: request.argument.end, value: "))"});
        }
      },
    });
    walk.simple(ast, {
      MetaProperty(node) {
        if (!allowedMeta.has(node))
          fail(
            "MODULE_URL_OBSERVATION",
            "Observable import.meta outside a static asset URL requires the normal build",
          );
      },
    });
    if (workerImports.length) {
      const offset = source.startsWith("#!") ? source.indexOf("\n") + 1 : 0;
      replacements.push({
        start: offset,
        end: offset,
        value: "\n" + workerImports.join("\n") + "\n",
      });
    }
    return edits(source, replacements);
  }
  function moduleFor(url, inline = null, kind = "javascript", referrer = url) {
    // A real import can name the same fragment we assign to an inline script.
    const identityKind = inline === null ? kind : "inline";
    const identity = JSON.stringify([identityKind, url]);
    if (modules.has(identity)) return modules.get(identity);
    if (modules.size >= maxFiles) fail("PACK_LIMIT", "Module identity count exceeds packing limit");
    if (url.startsWith("data:"))
      fail("DATA_MODULE", "Pre-encoded module sources require the normal build");
    const record = {
      key: keyFor(url) + (identityKind === "javascript" ? "" : `/${identityKind}`),
      source: null,
      original: inline === null ? read(url) : Buffer.from(inline),
      mime: inline === null ? moduleMime(url) : "text/javascript",
    };
    modules.set(identity, record); // Register before traversal, so cycles close by identity.
    record.source = kind === "javascript" && JS_TYPES.has(record.mime)
      ? javascript(text(record.original), referrer)
      : kind === "css" && record.mime === "text/css"
        ? css(text(record.original), url, {ignoreImports: true}) : record.original;
    record.byteLength = Buffer.byteLength(record.source);
    if (record.byteLength >= LARGE_MODULE_BYTES) {
      const bytes = Buffer.from(record.source);
      record.chunks = typeof record.source === "string" && compactTextChunks(bytes);
      if (record.chunks) record.utf8 = true;
      else {
        record.chunks = [];
        for (let start = 0; start < bytes.length; start += MODULE_CHUNK_BYTES)
          record.chunks.push(bytes.toString("base64", start, start + MODULE_CHUNK_BYTES));
      }
    }
    return record;
  }
  function moduleDataUrl(record) {
    // The suffix prevents same-byte modules at different source URLs coalescing.
    return record.data ??= dataUrl(record.source, record.mime) + "#" + record.key.slice("f3d-packed/".length);
  }
  function css(source, from, options = {}) {
    const replacements = [];
    for (const { start, end, url, kind } of cssResources(source, options)) {
      if (!url || url.startsWith("#") || embeddedSource(url)) continue;
      const embedded = assetFor(local(url, from), kind === "import");
      replacements.push({ start, end, value: kind === "image-set" ? `"${embedded}"`
        : `${kind === "import" ? "@import " : ""}url("${embedded}")` });
    }
    return edits(source, replacements);
  }
  function assetFor(url, stylesheet = false, raw = false) {
    if (embeddedSource(url, raw)) return url;
    const key = (raw ? "fetch:" : stylesheet ? "css:" : "asset:") + url;
    if (assets.has(key)) return assets.get(key).data;
    if (cssActive.has(key))
      fail(stylesheet ? "CSS_CYCLE" : "ASSET_CYCLE", "Cyclic resources require the ordinary build");
    const parsed = new URL(url),
      bytes = read(url),
      ext = path.extname(parsed.pathname).toLowerCase();
    if (raw && (ext === ".gltf" || ext === ".glb")) rawGltfImageSources(bytes, ext === ".glb");
    if (!raw && ext === ".svg") {
      // These formats may contain their own external resource graphs. Retain
      // rather than claim a closed graph after embedding only the outer file.
      const source = text(bytes);
      if (ext === ".svg" && /(?:href\s*=\s*["'](?!#|data:)|url\(\s*(?!#|data:))/i.test(source))
        fail("NESTED_ASSET", "External SVG references need the normal build");
    }
    cssActive.add(key);
    let output;
    try {
      output =
        raw ? bytes : ext === ".gltf" || ext === ".glb"
          ? embedGltfAssets(bytes, ext === ".glb", (uri) => assetFor(local(uri, url)), fail, gltfImageSources)
          : stylesheet || ext === ".css"
            ? Buffer.from(css(text(bytes), url))
            : bytes;
    } finally {
      cssActive.delete(key);
    }
    // Distinct source URLs must not coalesce solely because their bytes match:
    // browsers associate image density with the selected srcset resource URL.
    // A MIME parameter retains identity without altering an SVG fragment target.
    const mime = stylesheet ? "text/css" : (MIME[ext] ?? "application/octet-stream");
    usesAssetSource(mime, raw);
    const identity = keyFor(url).slice("f3d-packed/".length);
    // Wasm streaming requires the exact application/wasm content type.
    const data =
      dataUrl(output, !raw && mime.startsWith("image/") ? mime + ";f3d-resource=" + identity : mime) +
      parsed.hash;
    assets.set(key, { data, original: bytes, output, mime });
    if (mime === "application/wasm") onWasmAsset?.(fileURLToPath(parsed), output.byteLength);
    return data;
  }
  function integrity(value, original, output) {
    const parts = value.trim().split(/\s+/);
    const supported = parts.map((part) => /^(sha256|sha384|sha512)-([^?]+)(?:\?.*)?$/.exec(part));
    if (supported.some((part) => !part))
      fail("INTEGRITY", "Unsupported integrity metadata is not removed");
    const strongest = supported.reduce((a, b) =>
      Number(a[1].slice(3)) >= Number(b[1].slice(3)) ? a : b,
    )[1];
    if (
      !supported.some(
        (part) =>
          part[1] === strongest &&
          createHash(strongest).update(original).digest("base64") === part[2],
      )
    )
      fail("INTEGRITY", "Source integrity verification failed");
    return supported
      .map((part) => `${part[1]}-${createHash(part[1]).update(output).digest("base64")}`)
      .join(" ");
  }
  // Live plugins can themselves import bare names through the document's
  // original maps and scopes. Install the packed map first and retain those
  // original maps in parser order on the networked profile.
  const replacements = networkedImports ? [...publicMapRanges] : [...mapRanges], blobTags = [];
  let classicScriptBytes = 0, classicSourceUtf16Bytes = 0;
  let hasIcon = false, firstScript = html.length,
    inlineId = 0;
  for (const tag of tags) {
    const name = tag.name,
      raw = tag.attributes,
      attrs = attributes(raw),
      changes = {};
    if (!name || name === "base" || name === "script" && !tag.closed) continue;
    let body = tag.body,
      changedBody = false;
    let blobTag;
    const moduleUrl = record => {
      if (!record.chunks) return moduleDataUrl(record);
      let marker = "__f3d_module_url__";
      while (tag.text.includes(marker)) marker += "_";
      blobTag = {key: record.key, marker};
      return marker;
    };
    const get = (key) => (attrs[key] === undefined ? null : entities(attrs[key]));
    const rewriteResource = (key, stylesheet = false, module = false) => {
      const value = get(key);
      if (value === null || value.startsWith("#")) return;
      if (value.startsWith("data:")) {
        if (module) fail("DATA_MODULE", "Pre-encoded module sources require the normal build");
        embeddedSource(value);
        return;
      }
      if (!value)
        fail(
          "EMPTY_RESOURCE",
          `Empty ${name}.${key} keeps browser-specific error behavior; retain the normal build`,
        );
      const url = local(value, base);
      if (module) {
        const record = moduleFor(url);
        changes[key] = moduleUrl(record);
        if (attrs.integrity)
          changes.integrity = integrity(
            get("integrity"),
            record.original,
            Buffer.from(record.source),
          );
      } else {
        changes[key] = assetFor(url, stylesheet);
        if (attrs.integrity) {
          const record = assets.get((stylesheet ? "css:" : "asset:") + url);
          changes.integrity = integrity(get("integrity"), record.original, record.output);
        }
      }
    };
    if (name === "script") {
      const type = (get("type") ?? "").trim().toLowerCase();
      if (type === "importmap") continue;
      if (type !== "module" && !JS_TYPES.has(type)) continue;
      firstScript = Math.min(firstScript, tag.start);
      if (type === "module") {
        if (attrs.src !== undefined) rewriteResource("src", false, true);
        else {
          const inlineUrl = new URL(base);
          inlineUrl.hash = `f3d-inline-${inlineId++}`;
          // Identity distinguishes inline scripts; import-map scope selection
          // and relative imports still use the real source document base.
          const record = moduleFor(inlineUrl.href, body, "javascript", base);
          changes.src = moduleUrl(record);
          body = "";
          changedBody = true;
        }
      } else if (attrs.src !== undefined) {
        const url = local(get("src"), base),
          original = read(url),
          transformed = javascript(text(original), url, "script");
        classicScriptBytes += Buffer.byteLength(transformed);
        classicSourceUtf16Bytes += 2 * transformed.length;
        changes.src = dataUrl(transformed, "text/javascript");
        if (attrs.integrity)
          changes.integrity = integrity(get("integrity"), original, Buffer.from(transformed));
      } else {
        body = javascript(body, base, "script");
        changedBody = body !== tag.body;
      }
    } else if (name === "style") {
      body = css(body, base);
      changedBody = body !== tag.body;
    } else if (name === "link") {
      const rel = (get("rel") ?? "").toLowerCase().split(/\s+/);
      if (rel.includes("icon") && get("href")) {
        hasIcon = true;
        if (get("href").startsWith("data:")) usesSource("img-src", "data:");
      }
      if (rel.includes("stylesheet")) rewriteResource("href", true);
      else if (rel.includes("modulepreload")) {
        firstScript = Math.min(firstScript, tag.start);
        rewriteResource("href", false, true);
      } else if (rel.some((value) => ["icon", "preload"].includes(value))) rewriteResource("href");
      else if (attrs.href !== undefined)
        fail("LINK_RESOURCE", `Unclosed link relation ${rel.join(" ")}`);
    } else if (["img", "audio", "video", "source", "track", "input"].includes(name)) {
      rewriteResource("src");
      rewriteResource("poster");
    }
    if (
      ["image", "use"].includes(name) &&
      (attrs.href !== undefined || attrs["xlink:href"] !== undefined)
    ) {
      const key = attrs.href !== undefined ? "href" : "xlink:href";
      if (!get(key).startsWith("#")) {
        if (name === "use")
          fail("SVG_REFERENCE", "External SVG use elements require the normal build");
        rewriteResource(key);
      }
    }
    if (attrs.srcset !== undefined)
      changes.srcset = rewriteSrcset(get("srcset"), (value) => assetFor(local(value, base)));
    if (attrs.style !== undefined) {
      changes.style = css(get("style"), base);
      // CSP sees the decoded attribute, including any newly embedded URLs.
      if (changes.style) inlineStyleAttribute(changes.style);
    }
    if (Object.keys(changes).length || changedBody) {
      const open = `<${tag.rawName}${replaceAttributes(raw, changes)}>`;
      replacements.push({
        start: tag.start,
        end: tag.end,
        value: body === undefined ? open : open + body +
          tag.text.slice(tag.bodyStart - tag.start + tag.body.length),
      });
      if (blobTag) blobTags.push({...blobTag, replacement: replacements.at(-1)});
    }
  }
  const publicKeys = new Map();
  for (const name of publicNames) {
    const url = imports.get(name)?.value;
    if (!url?.startsWith("file:")) fail("IMPORT_MAP", "A bundled public namespace needs a local module");
    const record = moduleFor(url);
    if (!publicKeys.has(record)) publicKeys.set(record, []);
    publicKeys.get(record).push(name);
  }
  if (documentFetchUsed && documentFetchMutated)
    fail("FETCH_URL", "A document script replaces fetch; keep its original networked host route");
  if (documentRequestUsed && documentRequestMutated)
    fail("FETCH_URL", "A document script replaces Request; keep its original networked host route");
  if (documentResponseUsed && documentResponseMutated)
    fail("FETCH_URL", "A document script changes response parsing; keep its original networked host route");
  for (const name of documentMediaUsed) if (documentMediaMutations.has(name))
    fail("MEDIA_URL", `A document script replaces ${name} or its native media behavior; keep its original networked host route`);
  for (const name of documentFontHosts) if (documentFontMutations.has(name))
    fail("FONT_URL", `A document script replaces ${name} or its native font behavior; keep its original networked host route`);
  if (documentStylesheetsUsed && documentStylesheetMutations.size)
    fail("STYLESHEET_URL", "A document script changes the stylesheet host or document base; keep its original networked host route");
  for (const name of documentWorkerUses)
    if (documentBindings.has(name))
      fail("WORKER_BINDING", `Document scripts rebind the host name ${name}`);
  const declarations = [];
  for (const [name, expression] of documentFactories) {
    if (documentNames.has(name)) fail("WORKER_BINDING", "Document worker factory name collision");
    declarations.push(`const ${name} = ${expression};`);
  }
  // Emit one map before executable code. All identities are now known; circular
  // modules refer to stable keys, never recursively nested data URLs.
  const map = Object.create(null), blobs = [], textBodies = new Map();
  for (const [alias, url] of liveModules) map[alias] = url;
  const hasBootstrap = [...modules.values()].some(record => record.chunks);
  let blobCount = 0, decodedBytes = 0, base64Bytes = 0, textBytes = 0, textUnits = 0, chunkCount = 0;
  let moduleBytes = 0, moduleSourceUtf16Bytes = 0;
  for (const record of modules.values()) {
    moduleBytes += record.byteLength;
    if (typeof record.source === "string") moduleSourceUtf16Bytes += 2 * record.source.length;
    const keys = [record.key, ...(record.urlKey ? [record.urlKey] : []), ...(publicKeys.get(record) ?? [])];
    // Once every tag has been visited, an unreferenced data URL is safe to
    // avoid. In particular, loader tables already contain Base64 bodies.
    // Only use an existing bootstrap and charge for the entry and chunk syntax.
    if (hasBootstrap && !record.chunks && record.data === undefined &&
        record.byteLength >= MODULE_CHUNK_BYTES && typeof record.source === "string") {
      const overhead = scriptJson([keys, record.mime, record.byteLength, [], true]).length +
        3 * Math.ceil(record.byteLength / MODULE_CHUNK_BYTES);
      record.chunks = compactTextChunks(Buffer.from(record.source), overhead);
      if (record.chunks) record.utf8 = true;
    }
    if (record.chunks) {
      blobCount++;
      const entry = [keys, record.mime, record.byteLength, record.chunks];
      if (record.utf8) {
        // Share only byte-identical transformed text of the same type. Each
        // key group still gets its own URL, evaluation and revocation lifetime.
        if (!textBodies.has(record.mime)) textBodies.set(record.mime, new Map());
        const bodies = textBodies.get(record.mime), owner = bodies.get(record.source);
        if (owner) {
          (owner[5] ??= []).push(keys);
          continue;
        }
        bodies.set(record.source, entry);
        entry.push(true);
        textBytes += record.byteLength;
        textUnits += record.source.length;
      } else {
        for (const chunk of record.chunks) base64Bytes += chunk.length;
      }
      blobs.push(entry);
      decodedBytes += record.byteLength;
      chunkCount += record.chunks.length;
    } else {
      // A direct script/preload already carries its data URL. Keep the compact
      // module index for small pages, but avoid a large duplicate payload.
      // Decide after traversal: even a late back-edge may need the bare key.
      const data = moduleDataUrl(record);
      const duplicate = !record.importedByKey && data.length >= MODULE_CHUNK_BYTES;
      for (const key of keys) {
        if (!duplicate || key !== record.key) map[key] = data;
      }
    }
  }
  const insertion = mapRanges.length ? Math.min(firstScript, mapRanges[0].start) : firstScript;
  // A single parser-ordered classic prelude shares lazy URL factories across
  // inline, repeated external, async and deferred classic scripts. It adds no
  // window properties and leaves every source script's directive/global scope.
  let importMap = modules.size ? `<script type="importmap">${scriptJson({imports: map})}</script>\n` : "";
  let importMapBootstrap;
  if (blobs.length) {
    let writer = "__f3d_write_module";
    while (documentNames.has(writer)) writer += "_";
    const binding = blobTags.length ? `const ${writer} = ` : "";
    const bootstrap = `${binding}(${installModuleBlobs})(${scriptJson(Object.entries(map))},${scriptJson(blobs)},${MODULE_CHUNK_BYTES});`;
    importMapBootstrap = {scriptHash: cspHash(bootstrap), requiresResponseNonce: true};
    importMap = `<script>${bootstrap}</script>\n`;
    for (const {key, marker, replacement} of blobTags) {
      const [before, after] = replacement.value.split(marker);
      replacement.value = `<script>${writer}(${scriptJson(key)},${scriptJson(before)},${scriptJson(after)});</script>`;
    }
  }
  const prelude = importMap +
    (declarations.length ? `<script src="${dataUrl(declarations.join("\n"), "text/javascript")}"></script>\n` : "");
  if (prelude)
    replacements.push({
      start: insertion,
      end: insertion,
      value: prelude,
    });
  // Without an icon Chrome requests /favicon.ico on first navigation, even
  // when every authored resource is embedded. Preserve explicit icons.
  const head = tags.find(tag => tag.name === "head");
  if (head && !hasIcon) {
    usesSource("img-src", "data:");
    replacements.push({start: head.end, end: head.end, value: '<link rel="icon" href="data:,">'});
  }
  const output = edits(html, replacements);
  const outputBytes = Buffer.byteLength(output);
  if (outputBytes > maxBytes)
    fail("PACK_LIMIT", "Encoded HTML exceeds packing limit");
  if (modules.size || workers.size) usesSource("script-src", "data:");
  if (blobs.length) usesSource("script-src", "blob:");
  if (workers.size) usesSource("worker-src", "blob:");
  // Hash the final parser-visible bodies, including rewritten classic scripts,
  // import maps and the Blob bootstrap. HTML normalizes CRLF and lone CR.
  let inlineSourceUtf16Bytes = 0;
  for (const tag of htmlContextTags(output)) {
    if (tag.closing || (tag.name !== "script" && tag.name !== "style")) continue;
    if (tag.name === "script") {
      const attrs = attributes(tag.attributes);
      const type = (attrs.type ?? "").trim().toLowerCase();
      if (!JS_TYPES.has(type) && type !== "module" && type !== "importmap") continue;
      if (attrs.src !== undefined) {
        if (attrs.src.startsWith("data:")) usesSource("script-src", "data:");
        continue;
      }
    }
    if (!tag.body) continue;
    inlineSourceUtf16Bytes += 2 * tag.body.length;
    usesSource(tag.name + "-src", cspHash(tag.body));
  }
  // Model simultaneous retention of the document, inline scripts/styles,
  // Blob literals, decoded modules, JS/CSS source and local file payloads.
  // Count each resource identity once, even for lazy imports. Browser storage
  // sharing, native copies and application allocations are host-dependent.
  let decodedAssetBytes = 0;
  for (const asset of assets.values()) {
    if (asset.mime === "application/wasm") decodedWasmAssetBytes += asset.output.byteLength;
    else decodedAssetBytes += asset.output.byteLength;
  }
  let workerScriptBytes = 0, workerSourceUtf16Bytes = 0;
  for (const group of [workerModules, workerClassics]) for (const {source} of group.values()) {
    workerScriptBytes += Buffer.byteLength(source);
    if (typeof source === "string") workerSourceUtf16Bytes += 2 * source.length;
  }
  const decodeScratchBytes = base64Bytes ? MODULE_CHUNK_BYTES : 0;
  const payload = {
    documentUtf16Bytes: 2 * output.length, inlineSourceUtf16Bytes, moduleSourceUtf16Bytes,
    blobBase64Utf16Bytes: 2 * base64Bytes, blobTextUtf16Bytes: 2 * textUnits, decodedModuleBytes: moduleBytes,
    classicScriptBytes, classicSourceUtf16Bytes, workerScriptBytes, workerSourceUtf16Bytes,
    decodedAssetBytes, decodedLoaderAssetBytes, decodedWasmAssetBytes, decodeScratchBytes, atobStringUtf16Bytes: 2 * decodeScratchBytes,
  };
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.writeFileSync(destination, output, { flag: "wx" });
  return {
    entryPoint: entry,
    outputFile: destination,
    moduleCount: modules.size,
    assetCount: assets.size,
    sourceFileCount: files.size,
    inputBytes,
    outputBytes,
    startupMemory: {
      payload,
      estimatedPeakPayloadBytes: Object.values(payload).reduce((sum, bytes) => sum + bytes, 0),
      measuredPeakBytes: null,
      unmeasured: ["binaries-inside-scripts", "wasm-linear-memory", "image-and-transcode-staging", "gpu-resources", "browser-overhead"],
    },
    outputSha256: digest(output),
    cspSources: Object.fromEntries([...csp.keys()].sort().map(name => [name, [...csp.get(name)].sort()])),
    ...(importMapBootstrap ? {importMapBootstrap} : {}),
    // Payload counts only. The browser can retain script text and Blob storage.
    ...(blobs.length ? {blobModules: {moduleCount: blobCount, decodedBytes, base64Bytes, ...(textBytes ? {textBytes} : {}),
      chunkCount, largestChunkBytes: MODULE_CHUNK_BYTES}} : {}),
    ...(workers.size
      ? { workerCount: workers.size, workerScriptCount: workerModules.size + workerClassics.size }
      : {}),
    staticResourceClosure: networkedImports ? "embedded-static-resources-with-live-module-imports" :
      "modules-markup-css-static-module-assets-and-finite-document-fetches",
    ...(networkedImports ? {deployment: "networked-html", liveImportSites} : {}),
    runtimeNetworking: "unchanged-not-analyzed",
  };
}
