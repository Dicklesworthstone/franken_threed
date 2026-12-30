/**
 * Application build emitter for FrankenThreeD (f3d-04).
 *
 * Takes an HTML or ESM entry point, bundles module dependencies using the existing
 * W3C import-map backed Rollup pipeline, and emits a runnable multi-entry application
 * to a fresh destination directory.
 *
 * For HTML entries:
 * - Preserves all original non-module content (DOCTYPE, DOM structure, styles,
 *   non-module scripts, import maps, comments, and meta tags).
 * - Replaces active module script entries in exact source document order with
 *   relative module script references to emitted entry chunks.
 * - Uses quote-aware tag matching so attributes containing ">" (e.g. data-selector="div > span")
 *   are never truncated prematurely.
 * - Uses attribute-aware anchored token matching so attributes like data-src or
 *   data-integrity are never confused with src or integrity, preserving unrelated
 *   attributes with complex quotes (e.g. data-label='a"b') verbatim.
 * - Honestly recomputes Subresource Integrity (SRI) attributes for emitted chunks.
 * - Positively supports local relative <base href="..."> within application root (directories and file-shaped bases),
 *   rewriting emitted entry chunks and preloads relative to the effective base directory to preserve document.baseURI semantics.
 * - Supports root-relative document resources under an explicit documentRoot;
 *   rejects remote or escaping bases before output to preserve document.baseURI semantics.
 * - Rewrites <link rel="modulepreload"> hrefs to point to emitted chunks instead of raw
 *   source files, updating SRI integrity and skipping static asset copies for bundled modules.
 * - Enforces bounded asset closure by copying relative assets (stylesheets, images,
 *   non-module scripts, and referenced CSS url/@import children) or explicitly rejecting
 *   unresolved relative resources before output.
 * - Enforces entry count equality in both directions between HTML module scripts and emitted chunks.
 * - Strictly rejects collisions, race overwrites, and symlinks using exclusive 'wx' write flags.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as acorn from "acorn";
import * as walk from "acorn-walk";
import { analyzeModuleAst, classifyDynamicImportArgument, classifyImportType, createDynamicImportClassifier, isIdentifierShadowedAtAncestors, moduleUrlAsset, parseModuleSource } from "./ast_analyzer.mjs";
import { verifiedInspectorExtensionImports } from "./inspector_extension_imports.mjs";
import { bundleWithRollup, RUST_CORE_BINARY, RUST_CORE_ENTRY } from "./bundler.mjs";
import {
  parseHtmlEntries,
  parseSrcsetUrls,
  parseTagAttributes,
  htmlContextTags,
  rewriteHtmlContextTags,
} from "./html_parser.mjs";
import { normalizeSpecifierKey, resolveModuleSpecifier, urlToFilePath, withCanonicalPackageRoot } from "./resolver.mjs";
import { buildModuleGraph } from "./module_graph.mjs";
import { isCanvasCaptureMethod } from "./startup_boundary.mjs";
import { numericRuntimeModules } from "./marching_cubes_rollup.mjs";
import { hasOnlyControlVectorTransforms, inspectorRendererContract } from "./renderer_consumer_contracts.mjs";
import { IngestionParseError } from "./types.mjs";
import { moduleSourcesFor } from "./module_sources.mjs";
import { assertUnbundledModule, commonjsFormat } from "./commonjs_modules.mjs";
import { createImportedStringResolver } from "./module_string_constants.mjs";
import { moduleWorkerRollupPlugin, workerGlobalBindings } from "./module_workers.mjs";
import { analyzeDocumentFetch, collectDocumentFetchAssets } from "./document_fetch_assets.mjs";
import { analyzeDocumentMedia } from "./document_media_assets.mjs";
import { analyzeDocumentFonts } from "./document_font_assets.mjs";
import { analyzeDocumentStylesheets } from "./document_stylesheet_assets.mjs";
import { cssResources } from "./css_resources.mjs";
import { collectThreeLoaderAssets, createThreeLoaderDiscovery, findThreeLoaderRequests } from "./three_loader_assets.mjs";
import { gltfImageDimensions } from "./gltf_textures.mjs";
import { prepareUsdAssetUris } from "./pack_usd.mjs";
export { CSS_RESOURCE_REGEX } from "./css_resources.mjs";
import { gltfAssetUris } from "./pack_gltf.mjs";
import { evaluateGraphRoutes, isInternalLibraryModule } from "./route_bridge.mjs";
import { createCoreLoaderBuildCheck, isPinnedRendererSource, pinnedRendererBuilds } from "./pinned_renderer_builds.mjs";
import { resolveClosedRendererGroups } from "./renderer_resource_groups.mjs";
import { decideRendererRoute } from "../compat/route_decider.mjs";
import { transformThreeGpuComputation } from "./gpu_computation_contracts.mjs";
import { normalizeDocumentRoot, resolveDocumentUrl, documentRelativePath, isRootRelativeDocumentUrl } from "./document_urls.mjs";
import { resolveVisualPreset, resolveVisualStaging, resolveAgxLook, resolveVisualDofOption, resolveRenderScale, resolveVisualIdleRefine, visualPresetProvenance } from "./visual_preset.mjs";

/** Keep the generated binding paired with its own Wasm. Never fall back from an explicit package. */
export function resolveRustWasmPackage(directory, outputRoot = fileURLToPath(new URL("../../out/", import.meta.url))) {
  const selections = directory == null ? ["browser-application", "browser-probe"] : ["explicit"];
  for (const selection of selections) {
    const root = directory == null ? path.join(outputRoot, selection) : path.resolve(directory);
    const js = path.join(root, "f3d_runtime.js"), binary = path.join(root, "f3d_runtime_bg.wasm");
    if (fs.existsSync(js) && fs.existsSync(binary))
      return {selection, moduleUrl: pathToFileURL(js).href, js: fs.readFileSync(js), binary: fs.readFileSync(binary)};
  }
  return null;
}

/**
 * Recomputes Subresource Integrity (SRI) string for modified or bundled content,
 * matching the algorithm(s) specified in the original integrity attribute.
 *
 * @param {string} originalIntegrity - e.g. "sha384-..." or "sha256-... sha384-..."
 * @param {string | Buffer} content - The actual emitted chunk content
 * @returns {string}
 */
export function computeIntegrityForContent(originalIntegrity, content) {
  if (!originalIntegrity || typeof originalIntegrity !== "string") {
    return "";
  }
  const buffer = typeof content === "string" ? Buffer.from(content, "utf-8") : content;
  const tokens = originalIntegrity.trim().split(/\s+/);
  const updatedTokens = [];

  for (const token of tokens) {
    const dashIdx = token.indexOf("-");
    if (dashIdx === -1) {
      throw new Error(`Invalid integrity attribute token format: "${token}"`);
    }
    const algo = token.slice(0, dashIdx).toLowerCase();
    if (!["sha256", "sha384", "sha512"].includes(algo)) {
      throw new Error(`Unsupported integrity hash algorithm: "${algo}"`);
    }
    const hash = crypto.createHash(algo).update(buffer).digest("base64");
    updatedTokens.push(`${algo}-${hash}`);
  }

  return updatedTokens.join(" ");
}

/**
 * Determines whether a URL string is a relative local file path.
 * Returns false for scheme-qualified (http:, https:, data:, blob:, mailto:, javascript:),
 * protocol-relative (//), root-relative (/), or hash-only (#) references.
 *
 * @param {string} url
 * @returns {boolean}
 */
export function isRelativeUrl(url) {
  if (!url || typeof url !== "string") return false;
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("#") || trimmed.startsWith("//") || trimmed.startsWith("/")) {
    return false;
  }
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) {
    return false;
  }
  return true;
}

function isDocumentResourceUrl(url, documentRoot) {
  return isRelativeUrl(url) || Boolean(documentRoot && typeof url === "string" && isRootRelativeDocumentUrl(url));
}

/**
 * Checks whether a URL string has a canonical external scheme (http:, https:, data:).
 * Does not misclassify root-relative (/...) or local file paths.
 *
 * @param {string} url
 * @returns {boolean}
 */
export function isExternalUrl(url) {
  if (!url || typeof url !== "string") return false;
  try {
    const protocol = new URL(url, "file:///").protocol;
    return protocol === "http:" || protocol === "https:" || protocol === "data:";
  } catch {
    return false;
  }
}

/**
 * Normalizes a Rollup module ID or filesystem path into a canonical URL string.
 * Preserves existing URL schemes (e.g. file://, http://, https://) and query/fragment identities.
 *
 * @param {string} id
 * @returns {string | null} Canonical URL string, or null if invalid
 */
export function toCanonicalPreloadUrl(id) {
  if (!id || typeof id !== "string") return null;
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(id)) {
    return id;
  }
  try {
    return pathToFileURL(path.resolve(id)).href;
  } catch {
    return null;
  }
}

/**
 * Looks up whether a modulepreload raw href corresponds to an emitted chunk in preloadChunkMap.
 * Uses exact canonical URL resolution (preserving ?query and #fragment as distinct ES module identities)
 * against the referrer directory URL, without stripping query or fragment.
 *
 * @param {string} rawHref
 * @param {string} referrerDir
 * @param {Map<string, string>} [preloadChunkMap]
 * @returns {string | null} Emitted chunk file name if matched, else null
 */
export function findChunkForPreload(rawHref, referrerDir, preloadChunkMap, documentRoot = null) {
  if (!rawHref || typeof rawHref !== "string" || !preloadChunkMap) return null;
  const trimmed = rawHref.trim();
  if (!trimmed) return null;

  // 1. Canonical URL resolution against referrer directory URL (preserving ?query and #fragment)
  if (referrerDir) {
    try {
      const baseUrl = referrerDir.startsWith("file://")
        ? new URL(referrerDir)
        : pathToFileURL(referrerDir.endsWith(path.sep) ? referrerDir : referrerDir + path.sep);
      const canonicalUrl = resolveDocumentUrl(trimmed, baseUrl.href, documentRoot);
      if (preloadChunkMap.has(canonicalUrl)) {
        return preloadChunkMap.get(canonicalUrl);
      }
    } catch {
      // Ignore invalid URL resolution
    }
  }

  // 2. Direct match for scheme-qualified URLs (when referrerDir is absent or rawHref is absolute)
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed)) {
    if (preloadChunkMap.has(trimmed)) {
      return preloadChunkMap.get(trimmed);
    }
  }

  return null;
}

/**
 * Scans HTML content for relative asset references in attributes (e.g. stylesheets,
 * icons, images, non-module scripts, media, unbundled modulepreloads) and inline CSS.
 *
 * Uses quote-aware tag scanners so attributes containing ">" are never truncated.
 *
 * @param {string} rawHtmlContent
 * @param {Map<string, string>} [preloadChunkMap] - Mapped bundle chunks to exclude from static copy
 * @param {string} [referrerDir=''] - Base directory for resolving relative URLs
 * @param {boolean} [skipModulePreloads=false] - Defer preloads until bundle chunks are known
 * @returns {string[]} Deduplicated list of relative resource URLs
 */
export function extractRelativeAssetUrls(
  rawHtmlContent,
  preloadChunkMap = null,
  referrerDir = "",
  skipModulePreloads = false,
  documentRoot = null,
) {
  const tags = [...htmlContextTags(rawHtmlContent)].filter(tag => !tag.closing);
  const assets = new Set();

  // 1. <link ...> quote-aware
  for (const tag of tags.filter(tag => tag.name === "link")) {
    const attrs = parseTagAttributes(tag.attributes);
    if (attrs.href && isDocumentResourceUrl(attrs.href, documentRoot)) {
      // If this is a modulepreload matching an emitted chunk, it is handled by Rollup bundle emission
      if (
        attrs.rel &&
        attrs.rel.toLowerCase() === "modulepreload" &&
        (skipModulePreloads ||
          (preloadChunkMap && findChunkForPreload(attrs.href, referrerDir, preloadChunkMap, documentRoot)))
      ) {
        continue;
      }
      assets.add(attrs.href);
    }
  }

  // 2. <img ...> quote-aware
  for (const tag of tags.filter(tag => tag.name === "img")) {
    const attrs = parseTagAttributes(tag.attributes);
    if (attrs.src && isDocumentResourceUrl(attrs.src, documentRoot)) {
      assets.add(attrs.src);
    }
    if (attrs.srcset) {
      const srcsetUrls = parseSrcsetUrls(attrs.srcset);
      for (const u of srcsetUrls) {
        if (isDocumentResourceUrl(u, documentRoot)) {
          assets.add(u);
        }
      }
    }
  }

  // 3. <script ...> where type != 'module' quote-aware
  for (const tag of tags.filter(tag => tag.name === "script")) {
    const attrs = parseTagAttributes(tag.attributes);
    const type = (attrs.type || "text/javascript").toLowerCase();
    if (type !== "module" && attrs.src && isDocumentResourceUrl(attrs.src, documentRoot)) {
      assets.add(attrs.src);
    }
  }

  // 4. <video>, <audio>, <source>, <track> quote-aware
  for (const tag of tags.filter(tag => ["video", "audio", "source", "track"].includes(tag.name))) {
    const attrs = parseTagAttributes(tag.attributes);
    if (attrs.src && isDocumentResourceUrl(attrs.src, documentRoot)) {
      assets.add(attrs.src);
    }
    if (attrs.poster && isDocumentResourceUrl(attrs.poster, documentRoot)) {
      assets.add(attrs.poster);
    }
    if (attrs.srcset) {
      const srcsetUrls = parseSrcsetUrls(attrs.srcset);
      for (const u of srcsetUrls) {
        if (isDocumentResourceUrl(u, documentRoot)) {
          assets.add(u);
        }
      }
    }
  }

  // Inline styles share the document's effective base with markup resources.
  // Consume complete raw-text elements and quoted tags so markup-looking source
  // strings, comments and attribute values cannot create phantom dependencies.
  for (const tag of tags) {
    const name = tag.name;
    if (!name) continue;
    const attrs = parseTagAttributes(tag.attributes);
    if (attrs.style !== undefined) {
      for (const url of extractRelativeCssUrls(decodeHtmlAssetAttribute(attrs.style), documentRoot)) {
        assets.add(url);
      }
    }
    if (name === "style" && ["", "text/css"].includes((attrs.type ?? "").trim().toLowerCase())) {
      // Unlike attributes, a style element's raw text does not decode HTML entities.
      for (const url of extractRelativeCssUrls(tag.body ?? "", documentRoot)) assets.add(url);
    }
    const resource = name === "image"
      ? attrs.href ?? attrs["xlink:href"]
      : name === "input" && (attrs.type ?? "").toLowerCase() === "image"
        ? attrs.src
        : undefined;
    if (resource !== undefined) {
      const url = decodeHtmlAssetAttribute(resource);
      if (isDocumentResourceUrl(url, documentRoot)) assets.add(url);
    }
  }

  return Array.from(assets);
}

// Decode the XML-compatible named references and numeric character references
// used in resource-bearing attributes. Source HTML remains byte-for-byte intact.
function decodeHtmlAssetAttribute(value) {
  const named = { amp: "&", AMP: "&", quot: '"', QUOT: '"', apos: "'", lt: "<", LT: "<", gt: ">", GT: ">" };
  return value.replace(/&(?:#([xX][\da-fA-F]+|\d+);?|([a-zA-Z][\da-zA-Z]+);|(amp|AMP|quot|QUOT|lt|LT|gt|GT)(?![=\da-zA-Z]))/g,
    (whole, number, name, legacy) => {
      if (number === undefined) return named[name ?? legacy] ?? whole;
      const codePoint = /^[xX]/.test(number) ? Number.parseInt(number.slice(1), 16) : Number(number);
      return codePoint === 0 || codePoint > 0x10ffff || (codePoint >= 0xd800 && codePoint <= 0xdfff)
        ? "\uFFFD"
        : String.fromCodePoint(codePoint);
    });
}

/**
 * Strips comments from CSS content while preserving comment-like text
 * inside single- or double-quoted strings (e.g. url("image/slash-star-not-a-comment-star-slash.png")).
 *
 * @param {string} css
 * @returns {string}
 */
export function stripCssComments(css) {
  if (!css || typeof css !== "string") return "";
  return css.replace(
    /(\/\*[\s\S]*?\*\/)|("(?:[^"\\]|\\.)*")|('(?:[^'\\]|\\.)*')/g,
    (match, comment) => {
      if (comment) {
        return comment.replace(/[^\r\n]/g, " ");
      }
      return match;
    },
  );
}

/**
 * Extracts relative resource URLs (url(...), @import and image-set) from CSS content.
 * Skips url(...) occurrences inside single- or double-quoted CSS strings and comments.
 *
 * @param {string} cssContent
 * @returns {string[]} Deduplicated list of relative URLs
 */
export function extractRelativeCssUrls(cssContent, documentRoot = null, options = {}) {
  if (!cssContent || typeof cssContent !== "string") return [];
  const urls = new Set();
  for (const { url } of cssResources(cssContent, options)) {
    if (isDocumentResourceUrl(url, documentRoot)) urls.add(url);
  }

  return Array.from(urls);
}

const CLASSIC_JS_MIME_TYPES = new Set([
  "text/javascript",
  "application/javascript",
  "text/ecmascript",
  "application/ecmascript",
  "text/jscript",
  "text/livescript",
  "application/x-javascript",
  "application/x-ecmascript",
  "text/javascript1.0",
  "text/javascript1.1",
  "text/javascript1.2",
  "text/javascript1.3",
  "text/javascript1.4",
  "text/javascript1.5",
]);

/**
 * Checks whether a <script> element's type attribute represents classic JavaScript.
 * Returns true if type is omitted, empty, or a standard JavaScript MIME type.
 * Returns false for 'module', 'importmap', or data blocks ('application/json', shaders, templates, etc.).
 *
 * @param {string | null | undefined} typeAttr
 * @returns {boolean}
 */
export function isClassicJavaScriptType(typeAttr) {
  if (!typeAttr || typeof typeAttr !== "string") {
    return true;
  }
  const trimmed = typeAttr.trim().toLowerCase();
  if (!trimmed) {
    return true;
  }
  return CLASSIC_JS_MIME_TYPES.has(trimmed);
}

/**
 * Scans JavaScript code (module or classic script) to discover static and dynamic
 * module specifiers as well as static asset references (new URL(..., import.meta.url)).
 *
 * Uses the module resource classifier for ESM, falling back to Acorn AST parsing
 * with sourceType: 'script' and acorn-walk ImportExpression visitor for classic scripts.
 * Never uses regex on JavaScript code.
 * Propagates the actual parse error if neither module nor script parses.
 *
 * @param {string} code - Script or module source code
 * @param {string} [contextUrl='script.js'] - File URL or identifier for error reporting
 * @param {Function | null} [resolveImportedString] - String export lookup for the importing ES module
 * @returns {{ moduleSpecifiers: string[], moduleRequests: {specifier: string, moduleType: string}[], assetSpecifiers: string[], runtimeImports?: boolean }}
 */
export function extractJsModuleDependencies(code, contextUrl = "script.js", resolveImportedString = null) {
  if (!code || typeof code !== "string") {
    return { moduleSpecifiers: [], moduleRequests: [], assetSpecifiers: [] };
  }

  const moduleSpecifiers = new Set();
  const moduleRequests = new Map();
  let runtimeImports = false;
  const addModule = (specifier, moduleType = "javascript") => {
    moduleSpecifiers.add(specifier);
    moduleRequests.set(JSON.stringify([specifier, moduleType]), {specifier, moduleType});
  };
  const assetSpecifiers = new Set();

  let moduleError, ast;
  try {
    ast = parseModuleSource(code, contextUrl, {}, false);
  } catch (err) {
    moduleError = err;
  }
  if (ast) {
    // Retained scripts need the same resource decisions as emitted chunks.
    // Keep static imports before reexports, preserving discovery order.
    for (const node of ast.body) {
      if (node.type === "ImportDeclaration" && node.source.value) addModule(node.source.value, classifyImportType(node));
    }
    for (const node of ast.body) {
      if ((node.type === "ExportNamedDeclaration" || node.type === "ExportAllDeclaration") && node.source?.value)
        addModule(node.source.value, classifyImportType(node));
    }
    const classify = createDynamicImportClassifier(ast, resolveImportedString);
    const inspectorImports = verifiedInspectorExtensionImports(code, ast);
    walk.ancestor(ast, {
      ImportExpression(node) {
        const request = inspectorImports.get(node.start) ?? classify(node.source);
        const type = classifyImportType(node);
        if (request.classification === "nonliteral" || type === "unknown") runtimeImports = true;
        for (const specifier of request.candidates ?? [request.specifier]) {
          if (specifier) addModule(specifier, type);
        }
      },
      NewExpression(node, ancestors) {
        const asset = moduleUrlAsset(node, ancestors, classify);
        if (asset) for (const specifier of asset.candidates ?? [asset.specifier]) {
          if (specifier) assetSpecifiers.add(specifier);
        }
      },
    });
    return {moduleSpecifiers: [...moduleSpecifiers], moduleRequests: [...moduleRequests.values()],
      assetSpecifiers: [...assetSpecifiers], runtimeImports};
  }

  // Fallback: parse as classic script (sourceType: 'script') via Acorn AST
  // Never regex JS.
  let scriptAst;
  try {
    scriptAst = acorn.parse(code, {
      ecmaVersion: "latest",
      sourceType: "script",
      locations: true,
      ranges: true,
    });
  } catch (scriptErr) {
    throw moduleError || scriptErr;
  }

  walk.simple(scriptAst, {
    ImportExpression(node) {
      const request = classifyDynamicImportArgument(node.source);
      const moduleType = classifyImportType(node);
      if (request.classification === "nonliteral" || moduleType === "unknown") runtimeImports = true;
      for (const specifier of request.candidates ?? [request.specifier]) {
        if (typeof specifier === "string") addModule(specifier, moduleType);
      }
    },
  });

  return {
    moduleSpecifiers: Array.from(moduleSpecifiers),
    moduleRequests: Array.from(moduleRequests.values()),
    assetSpecifiers: Array.from(assetSpecifiers),
    runtimeImports,
  };
}

/**
 * Resolves base href details and calculates the chunk prefix relative to the effective base directory.
 * The output root is documentRoot when declared, otherwise the HTML entry directory.
 * Root-relative bases require that explicit root; remote or escaping bases are rejected.
 * The prefix keeps emitted chunks reachable from the unchanged source base href.
 *
 * @param {string | null} baseHref
 * @param {string} [entryDir='']
 * @param {string} [documentUrl='']
 * @returns {{ effectiveBaseUrl: string, effectiveBaseDir: string, chunkPrefix: string }}
 */
export function resolveBaseDetails(baseHref, entryDir = "", documentUrl = "", documentRoot = null) {
  const effectiveDocUrl =
    documentUrl ||
    (entryDir ? pathToFileURL(path.join(entryDir, "index.html")).href : "file:///app/index.html");
  const effectiveEntryDir = entryDir
    ? path.resolve(entryDir)
    : fileURLToPath(new URL("./", effectiveDocUrl));
  const declaredRoot = normalizeDocumentRoot(documentRoot);
  const applicationRoot = declaredRoot ?? effectiveEntryDir;
  const trimmed = typeof baseHref === "string" ? baseHref.trim() : "";

  // Reject explicit URL schemes (e.g. file:, http:, https:), protocol-relative (//),
  // and filesystem-only forms. An origin-root base requires its declared local root.
  if (
    (!declaredRoot && trimmed.startsWith("/")) ||
    trimmed.startsWith("\\") ||
    trimmed.startsWith("//") ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)
  ) {
    throw new Error(
      `Explicit rejection: <base href="${baseHref}"> is not currently supported in application build emitter to preserve document.baseURI semantics; base href support remains open.`,
    );
  }

  let resolvedBaseUrl;
  try {
    resolvedBaseUrl = new URL(trimmed ? resolveDocumentUrl(trimmed, effectiveDocUrl, declaredRoot) : effectiveDocUrl);
  } catch {
    throw new Error(
      `Explicit rejection: <base href="${baseHref}"> is not currently supported in application build emitter to preserve document.baseURI semantics; base href support remains open.`,
    );
  }

  if (resolvedBaseUrl.protocol !== "file:") {
    throw new Error(
      `Explicit rejection: <base href="${baseHref}"> is not currently supported in application build emitter to preserve document.baseURI semantics; base href support remains open.`,
    );
  }

  const baseDir = trimmed ? fileURLToPath(new URL("./", resolvedBaseUrl)) : effectiveEntryDir;
  if (declaredRoot) documentRelativePath(baseDir, declaredRoot);
  const relFromEntry = path.relative(applicationRoot, baseDir);

  if (
    relFromEntry === ".." ||
    relFromEntry.startsWith(".." + path.sep) ||
    path.isAbsolute(relFromEntry)
  ) {
    throw new Error(
      `Explicit rejection: <base href="${baseHref}"> is not currently supported in application build emitter to preserve document.baseURI semantics; base href support remains open.`,
    );
  }

  const relFromBase = path.relative(baseDir, applicationRoot).split(path.sep).join("/");
  let chunkPrefix = "./";
  if (relFromBase && relFromBase !== ".") {
    chunkPrefix = relFromBase.endsWith("/") ? relFromBase : relFromBase + "/";
  }

  return {
    effectiveBaseUrl: resolvedBaseUrl.href,
    effectiveBaseDir: baseDir,
    chunkPrefix,
  };
}

/**
 * Rewrites attributes of an active <script type="module"> tag.
 *
 * Uses an attribute-aware anchored token match consistent with html_parser.mjs:
 * Requires (?:^|\s+) anchor and [a-zA-Z0-9_:-]+ token name so attributes like data-src
 * or data-integrity are never confused with src or integrity.
 * Preserves exact original quotes, formatting, and values of all unrelated attributes.
 *
 * @param {string} attrString - Raw attribute text between `<script` and `>`
 * @param {string} chunkFileName - Emitted chunk file name to point to
 * @param {string | Buffer} [chunkCode=''] - Emitted chunk content for SRI hashing
 * @param {string} [chunkPrefix='./'] - Relative directory prefix from base to output root
 * @returns {string}
 */
export function rewriteScriptTagAttributes(
  attrString,
  chunkFileName,
  chunkCode = "",
  chunkPrefix = "./",
) {
  const attrRegex = /(?:^|\s+)([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;

  let match;
  let hasSrc = false;
  let lastIndex = 0;
  const pieces = [];

  while ((match = attrRegex.exec(attrString)) !== null) {
    const fullMatch = match[0];
    const name = match[1].toLowerCase();
    const val =
      match[2] !== undefined
        ? match[2]
        : match[3] !== undefined
          ? match[3]
          : match[4] !== undefined
            ? match[4]
            : "";

    // Preserve any whitespace/characters between last token and current match
    if (match.index > lastIndex) {
      pieces.push(attrString.slice(lastIndex, match.index));
    }
    lastIndex = attrRegex.lastIndex;

    if (name === "src") {
      hasSrc = true;
      pieces.push(` src="${chunkPrefix}${chunkFileName}"`);
    } else if (name === "integrity") {
      const newIntegrity = computeIntegrityForContent(val, chunkCode);
      pieces.push(` integrity="${newIntegrity}"`);
    } else {
      // Unrelated attribute (data-src, data-integrity, id, async, etc.) preserved verbatim
      pieces.push(fullMatch);
    }
  }

  // Preserve any trailing characters
  if (lastIndex < attrString.length) {
    pieces.push(attrString.slice(lastIndex));
  }

  // Inject src if not previously present (e.g. inline module script)
  if (!hasSrc) {
    pieces.push(` src="${chunkPrefix}${chunkFileName}"`);
  }

  return pieces.join("");
}

/**
 * Rewrites attributes of a <link rel="modulepreload"> tag that matches an emitted chunk.
 * Points href to "${chunkPrefix}${chunkFileName}" and recomputes SRI integrity honestly while preserving
 * unrelated attributes (e.g. data-href, data-integrity, as, crossorigin).
 *
 * @param {string} attrString
 * @param {string} chunkFileName
 * @param {string | Buffer} [chunkCode='']
 * @param {string} [chunkPrefix='./']
 * @returns {string}
 */
export function rewriteLinkTagAttributes(
  attrString,
  chunkFileName,
  chunkCode = "",
  chunkPrefix = "./",
) {
  const attrRegex = /(?:^|\s+)([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let match;
  let lastIndex = 0;
  const pieces = [];

  while ((match = attrRegex.exec(attrString)) !== null) {
    const fullMatch = match[0];
    const name = match[1].toLowerCase();
    const val =
      match[2] !== undefined
        ? match[2]
        : match[3] !== undefined
          ? match[3]
          : match[4] !== undefined
            ? match[4]
            : "";

    if (match.index > lastIndex) {
      pieces.push(attrString.slice(lastIndex, match.index));
    }
    lastIndex = attrRegex.lastIndex;

    if (name === "href") {
      pieces.push(` href="${chunkPrefix}${chunkFileName}"`);
    } else if (name === "integrity") {
      if (chunkCode) {
        const newIntegrity = computeIntegrityForContent(val, chunkCode);
        pieces.push(` integrity="${newIntegrity}"`);
      } else {
        pieces.push(fullMatch);
      }
    } else {
      pieces.push(fullMatch);
    }
  }

  if (lastIndex < attrString.length) {
    pieces.push(attrString.slice(lastIndex));
  }

  return pieces.join("");
}

/**
 * Rewrites raw HTML content, replacing active <script type="module"> tags in document
 * order with references to emitted entry chunks while strictly preserving all comments,
 * DOM elements, styles, non-module scripts, attribute formatting, and import maps.
 *
 * - Uses quote-aware tag regex so attributes containing ">" (e.g. data-selector="div > span")
 *   are never truncated.
 * - Positively supports local relative <base href="..."> within application root (directories and file-shaped bases),
 *   rewriting emitted entry chunks and modulepreloads relative to the effective base directory.
 * - Root-relative bases require an explicit documentRoot; remote or escaping bases are rejected.
 * - Rewrites <link rel="modulepreload"> hrefs to emitted chunks and updates SRI integrity.
 * - Enforces entry count equality in both directions.
 *
 * @param {string} rawHtmlContent
 * @param {string[]} entryFiles - Emitted entry chunk file names in document order
 * @param {Record<string, string>} [chunkFilesMap={}] - Mapping of chunk file name to emitted code
 * @param {Object} [options={}]
 * @param {Map<string, string>} [options.preloadChunkMap] - Mapping of module URL/path to emitted chunk
 * @param {string} [options.entryDir=''] - Directory of the entry HTML file
 * @param {string} [options.documentUrl=''] - URL of the entry HTML document
 * @returns {string}
 */
export function rewriteHtmlForBuild(rawHtmlContent, entryFiles, chunkFilesMap = {}, options = {}) {
  let moduleScriptIndex = 0;
  let sourceModuleIndex = 0;
  let publicMapEmitted = false;
  const preloadChunkMap = options.preloadChunkMap || null;
  const entryDir = options.entryDir || "";
  const documentUrl =
    options.documentUrl ||
    (entryDir ? pathToFileURL(path.join(entryDir, "index.html")).href : "file:///app/index.html");

  // Discover effective first base href via parseHtmlEntries and validate base containment up front
  const parsedHtml = parseHtmlEntries(rawHtmlContent, documentUrl, {documentRoot: options.documentRoot});
  const { effectiveBaseDir, chunkPrefix } = resolveBaseDetails(
    parsedHtml.baseHref,
    entryDir,
    documentUrl,
    options.documentRoot,
  );

  const rewritten = rewriteHtmlContextTags(rawHtmlContent, tag => {
      const match = tag.text;
      if (tag.closing) return match;

      // Handle <script> tags
      if (tag.name === "script" && tag.closed) {
        const scriptAttrs = tag.attributes, scriptBody = tag.body;
        if (options.classicScriptRewrites?.has(match)) return options.classicScriptRewrites.get(match);
        const attrs = parseTagAttributes(scriptAttrs);
        const scriptType = (attrs.type || "text/javascript").toLowerCase();

        if (scriptType === "importmap" && Object.keys(options.publicImports ?? {}).length) {
          const encode = map => JSON.stringify(map).replace(/</g, "\\u003c");
          const sourceMap = JSON.parse(scriptBody);
          const names = Object.keys(sourceMap.imports ?? {}).filter(name => Object.hasOwn(options.publicImports, name));
          for (const name of names) delete sourceMap.imports[name];
          const original = names.length ? `<script${scriptAttrs}>${encode(sourceMap)}</script>` : match;
          if (publicMapEmitted) return original;
          publicMapEmitted = true;
          const imports = Object.fromEntries(Object.entries(options.publicImports).map(([name, file]) => [name, chunkPrefix + file]));
          return `<script type="importmap" data-f3d-public-modules>${encode({imports})}</script>\n${original}`;
        }
        if (scriptType === "module") {
          const sourceScript = parsedHtml.moduleScripts[sourceModuleIndex++];
          const retained = options.retainedHtmlModules?.get(sourceScript.id);
          if (retained !== undefined) {
            if (sourceScript.inlineContent !== null) {
              // Inline imports use the document's native base and import-map
              // scope. Moving this code into a chunk changes runtime imports.
              if (/<\/script[\t\n\f\r />]/i.test(retained))
                throw new Error("A transformed retained inline module contains an HTML script end tag");
              return `<script${scriptAttrs}>${retained}</script>`;
            }
            if (!options.changedRetainedModules?.has(sourceScript.id)) return match;
            return `<script${rewriteScriptTagAttributes(scriptAttrs, attrs.src, retained, "")}>${scriptBody}</script>`;
          }
          // Keep the browser's empty-src error and ignored body, including handlers.
          if (attrs.src === "") return match;
          if (attrs.src && isExternalUrl(attrs.src)) {
            // External module root script (http:, https:, data:) preserved verbatim with original attributes
            return match;
          }

          if (moduleScriptIndex >= entryFiles.length) {
            throw new Error(
              `Module script at index ${moduleScriptIndex} exceeds emitted entry chunk count (${entryFiles.length})`,
            );
          }

          const chunkFileName = entryFiles[moduleScriptIndex++];
          const chunkCode = chunkFilesMap[chunkFileName] || "";

          const updatedAttrString = rewriteScriptTagAttributes(
            scriptAttrs,
            chunkFileName,
            chunkCode,
            chunkPrefix,
          );

          return `<script${updatedAttrString}></script>`;
        }

        // Non-module scripts (including type="importmap") are preserved verbatim
        return match;
      }

      // Handle <base> tags: preserved verbatim in emitted HTML to keep document.baseURI semantics
      if (tag.name === "base") {
        return match;
      }

      // Handle <link> tags: if modulepreload matches an emitted chunk, rewrite href and update SRI integrity
      if (tag.name === "link") {
        const linkAttrs = tag.attributes;
        const parsedLink = parseTagAttributes(linkAttrs);
        if (
          parsedLink.rel &&
          parsedLink.rel.toLowerCase() === "modulepreload" &&
          parsedLink.href &&
          preloadChunkMap
        ) {
          const chunkFileName = findChunkForPreload(
            parsedLink.href,
            effectiveBaseDir,
            preloadChunkMap,
            options.documentRoot,
          );
          if (chunkFileName) {
            const chunkCode = chunkFilesMap[chunkFileName] || "";
            const updatedLink = rewriteLinkTagAttributes(
              linkAttrs,
              chunkFileName,
              chunkCode,
              chunkPrefix,
            );
            return `<link${updatedLink}>`;
          }
        }
        return match;
      }

      return match;
    });

  // Enforce entry count equality in both directions
  if (moduleScriptIndex !== entryFiles.length) {
    throw new Error(
      `Module script count in HTML (${moduleScriptIndex}) does not match emitted entry chunk count (${entryFiles.length})`,
    );
  }

  return rewritten;
}

/**
 * Checks if a path exists or is an existing symlink (valid or broken).
 * @param {string} targetPath
 * @returns {boolean}
 */
function pathExistsOrSymlink(targetPath) {
  try {
    fs.lstatSync(targetPath);
    return true;
  } catch {
    return false;
  }
}

/**
 * Builds a runnable application package from an HTML or ESM entry point.
 * Module-only output carries its own ESM package scope for relocatable .js chunks.
 *
 * @param {string} entryPath - Path to HTML or JavaScript entry file
 * @param {string} outDir - Destination directory for emitted application (must be fresh)
 * @param {Object} [options]
 * @param {'browser'|'node'} [options.target='browser'] - Deployment host; Node emits a cold ESM package
 * @param {string} [options.packageRootUrl] - Base URL or directory for package fallback
 * @param {Function} [options.transformModule] - Synchronous project frontend: (source, {url, sourceType}) => code | {code} | null
 * @param {boolean} [options.prepareStandaloneLoaders] - Embed finite pinned-loader resources for a following packHtml call; unknown routes remain networked
 * @param {boolean} [options.prepareStandaloneWorkers] - Coalesce closed synchronous module-worker cycles for a following packHtml call
 * @param {boolean} [options.inMemory] - Return the output map for direct packing without writing intermediate files
 * @param {boolean} [options.includeGraph] - Share the normalized source graph with the native compiler
 * @returns {Promise<{
 *   entryPoint: string,
 *   outDir: string,
 *   isHtml: boolean,
 *   htmlFile: string | null,
 *   entryFiles: string[],
 *   emittedFiles: string[],
 *   outputFiles?: Map<string, string | Uint8Array>,
 *   isMultiChunk: boolean,
 *   chunks: import('./bundler.mjs').EmittedChunk[],
 *   packageType: string
 * }>}
 */
export async function buildApplication(entryPath, outDir, options = {}) {
  options = withCanonicalPackageRoot(options);
  const moduleSources = moduleSourcesFor(options);
  const target = moduleSources.target ?? 'browser';
  if (!entryPath || typeof entryPath !== "string") {
    throw new Error("buildApplication requires a valid entryPath string");
  }
  if (!outDir || typeof outDir !== "string") {
    throw new Error("buildApplication requires a valid outDir string");
  }

  let resolvedEntryAbs = path.resolve(entryPath);
  if (!fs.existsSync(resolvedEntryAbs)) {
    throw new Error(`Entry path does not exist: ${entryPath}`);
  }
  if (target === 'node') resolvedEntryAbs = fs.realpathSync(resolvedEntryAbs);

  const resolvedOutDir = path.resolve(outDir);
  const isHtml = entryPath.endsWith(".html") || entryPath.endsWith(".htm");
  const entryDir = path.dirname(resolvedEntryAbs);
  const documentRoot = normalizeDocumentRoot(options.documentRoot);
  if (target === 'node' && (isHtml || documentRoot || options.routeWebGPURenderer ||
      options.routeWebGLRenderer || options.prepareStandaloneLoaders || options.prepareStandaloneWorkers))
    throw new TypeError('The Node target requires a JavaScript entry without browser document, packing or renderer options');
  const applicationRoot = documentRoot ?? entryDir;
  const htmlFileName = isHtml ? documentRoot ? documentRelativePath(resolvedEntryAbs, documentRoot) : path.basename(resolvedEntryAbs) : null;

  if (isHtml) {
    const rawHtml = fs.readFileSync(resolvedEntryAbs, "utf-8");
    const entryBaseUrl = pathToFileURL(resolvedEntryAbs).href;
    const parsedHtml = parseHtmlEntries(rawHtml, entryBaseUrl, {documentRoot});
    if (parsedHtml.baseHref !== null) {
      resolveBaseDetails(parsedHtml.baseHref, entryDir, entryBaseUrl, documentRoot);
    }
  }

  const targetFiles = new Map(); // relativePath -> string | Buffer
  const loaderDiscovery = createThreeLoaderDiscovery();
  if (!isHtml) {
    // .js chunks must keep their ESM semantics even when deployed beneath a
    // CommonJS package. Reserve the scope file before merging emitted resources
    // so it follows the same collision and exclusive-write rules as the chunks.
    targetFiles.set("package.json", JSON.stringify({ type: "module" }, null, 2) + "\n");
  }
  const retainedModuleUrls = new Map(); // exact source URL -> relative output URL
  const retainedHtmlModules = new Map(), runtimeModuleUrls = new Set(), changedRetainedModules = new Set();
  let hasRuntimeImports = false;
  // Both native import maps and renderer routing inspect the same normalized
  // source graph. Keep it local to this build, including its frontend options.
  let moduleGraphPromise;
  const getModuleGraph = () => moduleGraphPromise ??= buildModuleGraph(resolvedEntryAbs, {
    target, documentRoot, _moduleSources: moduleSources, packageRootUrl: options.packageRootUrl,
    _numericRuntime: options.specializeNumeric ? numericRuntimeModules : null,
  });
  if (options.includeGraph) await getModuleGraph();
  let nativeMapRouting = false;
  const classicWorkerSources = new Map(), classicScriptRewrites = new Map(), classicScriptFiles = new Set();
  const dualScriptErrors = new Map();
  const documentWorkerGlobals = new Set();
  const workerNumericUnits = new Map();

  if (isHtml) {
    // Opaque runtime imports retain their source URL: bundling into a different
    // directory changes relative imports and scoped import-map selection. This
    // is a networked route, not a proof that the dynamic module graph closes.
    const parsed = parseHtmlEntries(fs.readFileSync(resolvedEntryAbs, "utf8"), pathToFileURL(resolvedEntryAbs).href, {documentRoot});
    if (Object.keys(parsed.importMap.imports ?? {}).length || Object.keys(parsed.importMap.scopes ?? {}).length) {
      const graph = await getModuleGraph();
      // Keep compiler-only package inputs on the established bundler path.
      // A conservative document-wide check also covers parents later retained
      // to avoid resolving an import-map target a second time.
      nativeMapRouting = Object.values(graph.modules).every(node => {
        if (node.source_format && node.source_format !== 'module') return false;
        const requests = [...node.static_imports, ...node.dynamic_imports.flatMap(request => request.resolved_targets ?? [request])];
        return requests.every(request => {
          if (!request.resolved_url) return true;
          try { return resolveModuleSpecifier(request.specifier, node.is_inline ? parsed.baseUrl : node.source_url,
            parsed.importMap, {mapBaseUrl: parsed.baseUrl, documentRoot, _nativeImportsOnly: true}) === request.resolved_url; }
          catch { return false; }
        });
      });
      if (nativeMapRouting) {
        const inline = new Map(parsed.moduleScripts.filter(script => script.inlineContent !== null).map(script => [script.id, script]));
        for (const node of Object.values(graph.modules)) {
          if (!node.dynamic_imports.some(request => request.classification === "nonliteral" || request.module_type === "unknown")) continue;
          if (node.is_inline) retainedHtmlModules.set(node.id, moduleSources.read(node.id, {source: inline.get(node.id).inlineContent}).code);
          else runtimeModuleUrls.add(node.source_url);
        }
      }
    }
  }

  if (isHtml) {
    const rawHtml = fs.readFileSync(resolvedEntryAbs, "utf8"), documentUrl = pathToFileURL(resolvedEntryAbs).href;
    const parsed = parseHtmlEntries(rawHtml, documentUrl, {documentRoot}), scripts = [];
    for (const tag of htmlContextTags(rawHtml)) {
      if (tag.name !== "script" || tag.closing || !tag.closed) continue;
      const attrs = parseTagAttributes(tag.attributes);
      const sourceType = attrs.type?.trim().toLowerCase() === "module" ? "module" : "script";
      if ((sourceType === "script" && !isClassicJavaScriptType(attrs.type)) || attrs.src === "") continue;
      let source = tag.body, file = null, scriptUrl = null, original = Buffer.from(source);
      if (attrs.src !== undefined) {
        const url = new URL(resolveDocumentUrl(attrs.src, parsed.baseUrl, documentRoot));
        if (url.protocol !== "file:" || !isDocumentResourceUrl(attrs.src, documentRoot)) {
          // An uninspected external script can replace document globals or
          // access the same loader/manager instances as retained app modules.
          loaderDiscovery.exposeManagers();
          for (const host of ["Worker", "SharedWorker", "AudioContext", "OfflineAudioContext"]) documentWorkerGlobals.add(host);
          continue;
        }
        scriptUrl = url.href;
        file = fileURLToPath(url);
        const relative = documentRoot ? documentRelativePath(file, documentRoot) : path.relative(entryDir, file);
        if (relative.startsWith("..") || path.isAbsolute(relative)) continue; // Existing asset closure reports this.
        if (!fs.existsSync(file) || !fs.statSync(file).isFile()) continue;
        original = fs.readFileSync(file);
        source = moduleSources.read(scriptUrl, {sourceType}).code;
      }
      try {
        for (const name of workerGlobalBindings(source, {sourceType})) documentWorkerGlobals.add(name);
      } catch (error) {
        // One URL can appear as both a module and a classic script. Only
        // Rollup knows if its emitted chunk will shadow the classic resource.
        // Keep the syntax error fatal, but check that collision first.
        if (!file || sourceType !== "script" || error.code !== "F3D_WORKER_PARSE" ||
            !parsed.moduleScripts.some(s => s.src && s.id === scriptUrl)) throw error;
        dualScriptErrors.set(file, error);
        continue;
      }
      if (sourceType === "script") {
        if (file) classicScriptFiles.add(file);
        scripts.push({tag, attrs, source, file, original});
      }
    }
    const plugin = moduleWorkerRollupPlugin({_moduleSources: moduleSources, sourceType: "script",
      specializeNumeric: options.specializeNumeric, _workerNumericUnits: workerNumericUnits,
      prepareStandaloneWorkers: options.prepareStandaloneWorkers,
      documentUrl, documentBaseUrl: parsed.baseUrl, documentRoot, unavailableGlobals: documentWorkerGlobals,
      resolveModule: (specifier, from) => resolveModuleSpecifier(specifier, from, {}, {
        packageRootUrl: options.packageRootUrl, _moduleSources: moduleSources, documentRoot})});
    const context = {emitFile(asset) {
      const previous = targetFiles.get(asset.fileName);
      if (previous !== undefined && !Buffer.from(previous).equals(Buffer.from(asset.source)))
        throw new Error(`Worker resource bytes disagree for ${JSON.stringify(asset.fileName)}`);
      targetFiles.set(asset.fileName, asset.source); return asset.fileName;
    }};
    plugin.buildStart();
    for (const {tag, attrs, source, file, original} of scripts) {
      // Preserve an original SRI failure instead of turning it into a working
      // script while rewriting its URLs. Supported digests use their strongest
      // algorithm, matching the browser's choice among multiple metadata tokens.
      const tokens = (file ? attrs.integrity ?? "" : "").trim().split(/\s+/).filter(Boolean);
      const known = tokens.map(token => /^(sha(?:256|384|512))-([^?]+)(?:\?.*)?$/.exec(token)).filter(Boolean);
      const strongest = Math.max(0, ...known.map(token => Number(token[1].slice(3))));
      if (strongest && !known.some(token => Number(token[1].slice(3)) === strongest &&
          crypto.createHash(token[1]).update(original).digest("base64") === token[2])) continue;
      const transformed = plugin.transform.call(context, source, file ? pathToFileURL(file).href : documentUrl);
      if (!transformed) continue;
      if (file) {
        classicWorkerSources.set(file, {before: Buffer.from(source), after: Buffer.from(transformed.code)});
        if (known.length) {
          const metadata = tokens.map(token => /^(sha(?:256|384|512))-/.test(token)
            ? computeIntegrityForContent(token, transformed.code) : token).join(" ");
          const updated = tag.attributes.replace(/(?:^|\s+)([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?/g,
            (attribute, name) => name.toLowerCase() === "integrity"
              ? attribute.replace(/integrity[\s\S]*/i, `integrity="${metadata}"`) : attribute);
          classicScriptRewrites.set(tag.text, `<script${updated}>${tag.body}</script>`);
        }
      } else classicScriptRewrites.set(tag.text, `<script${tag.attributes}>${transformed.code}</script>`);
    }
    for (const file of await plugin.api.prepareStandalone()) targetFiles.set(file.fileName, file.source);
  }

  // The same closure walk runs before bundling to establish retained module identity,
  // then afterward to validate chunk collisions and collect unbundled preloads.
  function collectHtmlAssets(preloadChunkMap, emittedChunkNames, skipModulePreloads = false) {
    if (!isHtml) return;

    const rawHtmlContent = fs.readFileSync(resolvedEntryAbs, "utf-8");
    const entryBaseUrl = pathToFileURL(resolvedEntryAbs).href;
    const parsedHtml = parseHtmlEntries(rawHtmlContent, entryBaseUrl, {documentRoot});
    const importMap = parsedHtml.importMap;
    const { effectiveBaseDir } = resolveBaseDetails(parsedHtml.baseHref, entryDir, entryBaseUrl, documentRoot);
    const importedStrings = createImportedStringResolver({
      readModule: url => url.startsWith("file:") && ![".json", ".css"].includes(path.extname(urlToFilePath(url)).toLowerCase()) &&
        commonjsFormat(url, moduleSources) === "module" ? moduleSources.read(url).code : null,
      resolveModule: (specifier, from) => resolveModuleSpecifier(specifier, from, importMap, {
        target, mapBaseUrl: parsedHtml.baseUrl, documentRoot,
        _moduleSources: moduleSources, packageRootUrl: options.packageRootUrl,
      }),
    });
    const resolveLoaderModule = (specifier, from) => resolveModuleSpecifier(specifier, from, importMap, {
      target, mapBaseUrl: parsedHtml.baseUrl, documentRoot, _moduleSources: moduleSources,
      packageRootUrl: options.packageRootUrl,
    });
    const ownsInstalledLoaders = createCoreLoaderBuildCheck(
      id => moduleSources.read(id).contentHash,
      (id, specifier) => resolveLoaderModule(specifier, id),
    );
    const discoverLoaderResources = (source, sourceType, moduleUrl, referrerUrl = moduleUrl) => {
      let ast;
      try { ast = acorn.parse(source, {ecmaVersion: "latest", sourceType}); }
      catch { return; } // A retained script that cannot parse never evaluates its loaders.
      loaderDiscovery.add(ast, {source, sourceType, moduleUrl, ownsInstalledLoaders,
        packageRootUrl: options.packageRootUrl,
        resolveImportedString: sourceType === "module" ? importedStrings(referrerUrl) : null,
        resolveModule: specifier => resolveLoaderModule(specifier, referrerUrl),
      });
    };
    const copyDocumentResources = (source, sourceType, moduleUrl = parsedHtml.baseUrl) => {
      const discovery = {sourceType, documentBaseUrl: parsedHtml.baseUrl,
        resolveImportedString: sourceType === "module" ? importedStrings(moduleUrl) : null};
      const sites = [
        ...(source.includes("fetch") ? analyzeDocumentFetch(source, discovery).sites : []),
        ...(/Image|Audio|createElement/.test(source) ? analyzeDocumentMedia(source, discovery).sites : []),
        ...(source.includes("FontFace") ? analyzeDocumentFonts(source, discovery).sites : []),
        ...(source.includes("CSSStyleSheet") ? analyzeDocumentStylesheets(source, discovery).sites : []),
      ];
      for (const [name, asset] of collectDocumentFetchAssets(sites, {
        documentUrl: entryBaseUrl, documentBaseUrl: parsedHtml.baseUrl, documentRoot,
      })) {
        if (emittedChunkNames.has(name))
          throw new Error(`Document resource ${JSON.stringify(name)} collides with an emitted chunk or HTML entry`);
        const previous = targetFiles.get(name);
        if (previous !== undefined && !Buffer.from(previous).equals(asset.source))
          throw new Error(`Document bytes disagree with retained resource ${JSON.stringify(name)}`);
        targetFiles.set(name, asset.source);
      }
    };

    // Extract relative assets referenced by the HTML (stylesheets, images, media, non-module scripts)
    // Excludes modulepreloads that map to bundled chunks
    const relativeAssetUrls = extractRelativeAssetUrls(
      rawHtmlContent,
      preloadChunkMap,
      effectiveBaseDir,
      skipModulePreloads,
      documentRoot,
    );

    // Bounded asset processing queue: handles direct HTML assets, transitive CSS/model children,
    // and literal dynamic imports in retained classic scripts and modules.
    const assetQueue = [];
    const enqueueModuleAssets = (specifiers, referrerDir, referrerPath, runtimeModule = false) => {
      for (const relUrl of specifiers) {
        // Host URLs and references to the module itself keep their native URL.
        if (isDocumentResourceUrl(relUrl.split(/[?#]/, 1)[0], documentRoot))
          assetQueue.push({relUrl, referrerDir, referrerPath, runtimeModule, executes: false});
      }
    };
    const runtimeTargetsQueued = new Set();
    const retainRuntimeTargets = (executes = true) => {
      if (runtimeTargetsQueued.has(executes) || !nativeMapRouting) return;
      runtimeTargetsQueued.add(executes);
      hasRuntimeImports ||= executes;
      // Exact import-map addresses are finite even when the selected name is
      // supplied by a user or live data. Prefix mappings remain open routes.
      for (const entries of [importMap.imports, ...Object.values(importMap.scopes ?? {})]) {
        if (!entries || typeof entries !== "object") continue;
        const keys = new Set(Object.keys(entries).map(key => normalizeSpecifierKey(key, parsedHtml.baseUrl, documentRoot)));
        for (const key of keys) {
          if (key === null || key.endsWith("/")) continue;
          let url;
          try {
            url = resolveModuleSpecifier(key, parsedHtml.baseUrl, {imports: entries}, {
              mapBaseUrl: parsedHtml.baseUrl, documentRoot, _moduleSources: moduleSources, allowCommonJS: true});
          } catch (error) {
            if (error.code?.startsWith("F3D_DOCUMENT_") || error.code === "F3D_SOURCE_TRANSFORM") throw error;
            // Blocked, invalid and missing targets must still reject at the
            // native import() boundary, rather than failing an unused branch.
            continue;
          }
          if (url.startsWith("file:")) assetQueue.push({specifier: key, resolvedUrl: url,
            referrerUrl: parsedHtml.baseUrl, isModuleSpecifier: true, runtimeModule: true, executes});
        }
      }
    };
    for (const url of runtimeModuleUrls) assetQueue.push({specifier: url, resolvedUrl: url,
      referrerUrl: parsedHtml.baseUrl, isModuleSpecifier: true, runtimeModule: true, executes: true});
    for (const [id, source] of retainedHtmlModules) {
      const script = parsedHtml.moduleScripts.find(script => script.id === id);
      if (script?.inlineContent === null) continue;
      const {moduleRequests, assetSpecifiers, runtimeImports} = extractJsModuleDependencies(source, id, importedStrings(parsedHtml.baseUrl));
      if (runtimeImports) loaderDiscovery.exposeManagers();
      for (const {specifier, moduleType} of moduleRequests) assetQueue.push({specifier, moduleType,
        referrerUrl: parsedHtml.baseUrl, isModuleSpecifier: true, runtimeModule: true, executes: true});
      enqueueModuleAssets(assetSpecifiers, effectiveBaseDir, resolvedEntryAbs, true);
      copyDocumentResources(source, "module");
      discoverLoaderResources(source, "module", id, parsedHtml.baseUrl);
    }
    if (runtimeModuleUrls.size || retainedHtmlModules.size) retainRuntimeTargets();
    for (const relUrl of relativeAssetUrls) {
      assetQueue.push({
        relUrl,
        referrerDir: effectiveBaseDir,
        referrerPath: resolvedEntryAbs,
        isModuleSpecifier: false,
      });
    }

    // Scan inline classic scripts in HTML for static literal dynamic imports
    for (const tag of htmlContextTags(rawHtmlContent)) {
      if (tag.name !== "script" || !tag.closed || tag.closing) continue;
      const attrs = parseTagAttributes(tag.attributes);
      if (attrs.src !== undefined || !isClassicJavaScriptType(attrs.type)) {
        continue;
      }
      const scriptBody = tag.body;
      if (!scriptBody || !scriptBody.trim()) continue;
      copyDocumentResources(scriptBody, "script");
      discoverLoaderResources(scriptBody, "script", `${entryBaseUrl}#classic-${tag.start}`, parsedHtml.baseUrl);

      const { moduleRequests, assetSpecifiers, runtimeImports } = extractJsModuleDependencies(
        scriptBody,
        parsedHtml.baseUrl,
      );
      if (runtimeImports) { loaderDiscovery.exposeManagers(); retainRuntimeTargets(); }
      for (const {specifier, moduleType} of moduleRequests) {
        assetQueue.push({
          specifier,
          moduleType,
          referrerUrl: parsedHtml.baseUrl,
          referrerDir: effectiveBaseDir,
          referrerPath: resolvedEntryAbs,
          isModuleSpecifier: true,
          executes: true,
        });
      }
      enqueueModuleAssets(assetSpecifiers, effectiveBaseDir, resolvedEntryAbs);
    }

    const visitedCssPaths = new Set();
    const visitedJsUrls = new Set();
    const visitedModelPaths = new Set();
    const runtimeFiles = new Set();
    let runtimeBytes = 0;

    while (assetQueue.length > 0) {
      const item = assetQueue.shift();
      let srcAssetAbs;
      let relFromEntryDir;
      let moduleUrl;
      const referrerPath = item.referrerPath || resolvedEntryAbs;

      if (item.isModuleSpecifier) {
        if (!item.specifier || typeof item.specifier !== "string") continue;
        const trimmedSpecifier = item.specifier.trim();
        if (!trimmedSpecifier) continue;

        let resolvedUrl;
        try {
          resolvedUrl = item.resolvedUrl ?? resolveModuleSpecifier(trimmedSpecifier, item.referrerUrl, importMap, {
            mapBaseUrl: parsedHtml.baseUrl,
            _moduleSources: moduleSources,
            packageRootUrl: options.packageRootUrl,
            documentRoot,
            allowCommonJS: item.runtimeModule === true,
          });
        } catch (err) {
          if (err.code === "F3D_SOURCE_TRANSFORM") throw err;
          if (item.runtimeModule && !err.code?.startsWith("F3D_DOCUMENT_")) continue;
          let context = "";
          if (referrerPath !== resolvedEntryAbs) {
            context = referrerPath.endsWith(".css")
              ? ` in CSS referenced from "${referrerPath}"`
              : ` referenced from "${referrerPath}"`;
          }
          throw new Error(
            `Unresolved module specifier${context}: "${trimmedSpecifier}" (${err.message})`,
          );
        }

        if (!resolvedUrl.startsWith("file://")) {
          // Its code can share the document's managers, but is not in the
          // inspected local graph. Keep loader URLs on their authored route.
          if (item.executes !== false) loaderDiscovery.exposeManagers();
          continue;
        }

        srcAssetAbs = urlToFilePath(resolvedUrl);
        relFromEntryDir = documentRoot ? documentRelativePath(srcAssetAbs, documentRoot) : path.relative(entryDir, srcAssetAbs);
        moduleUrl = resolvedUrl;
        // File copies share bytes, but query/fragment variants remain distinct modules.
        const entryDirectoryUrl = pathToFileURL(applicationRoot + path.sep).href;
        retainedModuleUrls.set(resolvedUrl, "./" + resolvedUrl.slice(entryDirectoryUrl.length));
      } else {
        const { relUrl, referrerDir } = item;
        if (!relUrl || typeof relUrl !== "string") continue;
        const trimmedRelUrl = relUrl.trim();
        if (!trimmedRelUrl || documentRoot && !isDocumentResourceUrl(trimmedRelUrl, documentRoot)) continue;

        // Browser URI semantics: resolve against referrer directory URL using new URL,
        // then convert file: URL object directly to decoded filesystem path via fileURLToPath.
        // Preserves %20 and other percent-encodings as actual filename bytes on disk.
        // Wrapped in try/catch to safely handle asset paths containing unencoded literal '%'
        // not followed by two hex digits (e.g. <img src="./100%_sale.png">).
        try {
          const referrerDirSlash = referrerDir.endsWith(path.sep)
            ? referrerDir
            : referrerDir + path.sep;
          const referrerBaseUrl = pathToFileURL(referrerDirSlash);
          const resolvedUrl = resolveDocumentUrl(trimmedRelUrl, referrerBaseUrl.href, documentRoot);
          srcAssetAbs = fileURLToPath(resolvedUrl);
        } catch {
          const cleanRelPath = trimmedRelUrl.split(/[?#]/)[0];
          srcAssetAbs = documentRoot && cleanRelPath.startsWith("/")
            ? path.resolve(documentRoot, cleanRelPath.slice(1)) : path.resolve(referrerDir, cleanRelPath);
        }

        relFromEntryDir = documentRoot ? documentRelativePath(srcAssetAbs, documentRoot) : path.relative(entryDir, srcAssetAbs);
      }

      // Verify that a copied resource stays within the selected application root.
      if (relFromEntryDir.startsWith("..") || path.isAbsolute(relFromEntryDir)) {
        const target = item.isModuleSpecifier ? item.specifier : item.relUrl;
        let context = "";
        if (referrerPath !== resolvedEntryAbs) {
          context = referrerPath.endsWith(".css")
            ? ` in CSS "${referrerPath}"`
            : ` in "${referrerPath}"`;
        }
        throw new Error(
          `Relative resource${context} escapes application root directory: "${target}"`,
        );
      }

      // Pre-emission collision check: a classic script, stylesheet, module, or asset must NOT collide
      // with or silently overwrite/shadow an emitted chunk or the entry HTML file.
      if (emittedChunkNames.has(relFromEntryDir)) {
        const target = item.isModuleSpecifier ? item.specifier : item.relUrl;
        let context = "";
        if (referrerPath !== resolvedEntryAbs) {
          context = referrerPath.endsWith(".css")
            ? ` referenced from "${referrerPath}"`
            : ` referenced from "${referrerPath}"`;
        }
        throw new Error(
          `Collision detected: relative resource "${target}"${context} collides with emitted bundle chunk or entry file "${relFromEntryDir}". Source assets must not collide with emitted chunk names.`,
        );
      }

      // A failed classic parse has no executable dependencies to discover.
      if (!item.isModuleSpecifier && dualScriptErrors.has(srcAssetAbs)) continue;

      // Explicitly reject unresolved relative resources before output
      if (!fs.existsSync(srcAssetAbs) || !fs.statSync(srcAssetAbs).isFile()) {
        if (item.runtimeModule) continue;
        const target = item.isModuleSpecifier ? item.specifier : item.relUrl;
        let context = "";
        if (referrerPath !== resolvedEntryAbs) {
          context = referrerPath.endsWith(".css")
            ? ` in CSS referenced from "${referrerPath}"`
            : ` referenced from "${referrerPath}"`;
        }
        throw new Error(
          `Unresolved relative resource${context}: "${target}" not found at "${srcAssetAbs}"`,
        );
      }

      if (item.runtimeModule && !runtimeFiles.has(srcAssetAbs)) {
        documentRelativePath(srcAssetAbs, applicationRoot);
        if (runtimeFiles.size >= 4096 || (runtimeBytes += fs.statSync(srcAssetAbs).size) > 256 * 1024 * 1024)
          throw new Error("F3D_RUNTIME_IMPORT_LIMIT: retained import-map closure exceeds its file/byte bound");
        runtimeFiles.add(srcAssetAbs);
      }

      const executes = item.executes ?? classicScriptFiles.has(srcAssetAbs);
      const javascript = !item.modelResource && !["json", "css"].includes(item.moduleType) &&
        ![".json", ".css"].includes(path.extname(srcAssetAbs).toLowerCase()) &&
        (item.isModuleSpecifier || classicScriptFiles.has(srcAssetAbs) || /\.(?:mjs|cjs|js)$/.test(srcAssetAbs));
      // Retained scripts must use the same frontend output as bundled imports.
      // URL variants can share a physical output only when their bytes agree.
      if (javascript && item.isModuleSpecifier && !item.runtimeModule) assertUnbundledModule(moduleUrl, moduleSources);
      let assetData = javascript ? moduleSources.read(moduleUrl || pathToFileURL(srcAssetAbs).href,
        {sourceType: item.isModuleSpecifier ? "module" : "script"}).bytes : fs.readFileSync(srcAssetAbs);
      const workerSource = classicWorkerSources.get(srcAssetAbs);
      if (!item.modelResource && workerSource && assetData.equals(workerSource.before)) assetData = workerSource.after;
      const previous = targetFiles.get(relFromEntryDir);
      if (previous !== undefined && !Buffer.from(previous).equals(assetData))
        throw new Error(`Source transforms disagree for retained resource ${JSON.stringify(relFromEntryDir)}`);
      targetFiles.set(relFromEntryDir, assetData);

      // Retained modules bypass the bundler's model emitter. Their models still
      // need every core buffer/image URI, resolved from the model rather than
      // the referring module. Keep model and sidecar bytes and URI strings intact.
      const modelExtension = path.extname(srcAssetAbs).toLowerCase();
      if (!javascript && !item.modelResource && [".gltf", ".glb"].includes(modelExtension) &&
          !visitedModelPaths.has(srcAssetAbs)) {
        visitedModelPaths.add(srcAssetAbs);
        const fail = (code, message) => {
          const error = new Error(`${code}: ${message} (model ${JSON.stringify(srcAssetAbs)})`);
          error.code = code;
          throw error;
        };
        for (const uri of gltfAssetUris(assetData, modelExtension === ".glb", fail)) {
          if (!isDocumentResourceUrl(uri, documentRoot)) continue;
          assetQueue.push({
            relUrl: uri,
            referrerDir: path.dirname(srcAssetAbs),
            referrerPath: srcAssetAbs,
            isModuleSpecifier: false,
            modelResource: true,
            runtimeModule: item.runtimeModule,
          });
        }
      }

      // A CSS module keeps its native constructed-sheet behavior: @import is
      // never a fetched dependency. A separate ordinary stylesheet use of the
      // same URL still traverses its complete stylesheet graph.
      const cssIdentity = `${item.isModuleSpecifier ? "module:" : "stylesheet:"}${srcAssetAbs}`;
      const cssGoal = !item.isModuleSpecifier || !item.moduleType || ["css", "unknown"].includes(item.moduleType);
      if (!item.modelResource && cssGoal && path.extname(srcAssetAbs).toLowerCase() === ".css" && !visitedCssPaths.has(cssIdentity)) {
        visitedCssPaths.add(cssIdentity);
        const cssContent = assetData.toString("utf-8");
        const childUrls = extractRelativeCssUrls(cssContent, documentRoot, {ignoreImports: item.isModuleSpecifier === true});
        const cssDir = path.dirname(srcAssetAbs);
        for (const childUrl of childUrls) {
          assetQueue.push({
            relUrl: childUrl,
            referrerDir: cssDir,
            referrerPath: srcAssetAbs,
            isModuleSpecifier: false,
            runtimeModule: item.runtimeModule,
          });
        }
      }

      // If resource is a module or JS/MJS/CJS file (retained classic script),
      // scan for transitive module dependencies (static/dynamic imports, exports) and asset references
      if (javascript) {
        const fileUrl = moduleUrl || pathToFileURL(srcAssetAbs).href;
        const sourceType = item.isModuleSpecifier ? "module" : "script";
        const identity = `${sourceType}:${executes}:${fileUrl}`;
        if (visitedJsUrls.has(identity)) continue;
        visitedJsUrls.add(identity);
        const jsContent = assetData.toString("utf-8");
        let dependencies;
        try {
          dependencies = extractJsModuleDependencies(jsContent, fileUrl,
            item.isModuleSpecifier ? importedStrings(fileUrl) : null);
        } catch (error) {
          if (!item.runtimeModule || !(error instanceof IngestionParseError)) throw error;
          continue; // Preserve a lazy module's native syntax rejection.
        }
        copyDocumentResources(jsContent, sourceType, fileUrl);
        if (executes) discoverLoaderResources(jsContent, sourceType, fileUrl);
        const {moduleRequests, assetSpecifiers, runtimeImports} = dependencies;
        if (runtimeImports) { if (executes) loaderDiscovery.exposeManagers(); retainRuntimeTargets(executes); }
        const jsDir = path.dirname(srcAssetAbs);

        for (const {specifier, moduleType} of moduleRequests) {
          assetQueue.push({
            specifier,
            moduleType,
            referrerUrl: fileUrl,
            referrerDir: jsDir,
            referrerPath: srcAssetAbs,
            isModuleSpecifier: true,
            runtimeModule: item.runtimeModule,
            executes,
          });
        }

        enqueueModuleAssets(assetSpecifiers, jsDir, srcAssetAbs, item.runtimeModule);
      }
    }
  }

  collectHtmlAssets(null, new Set(htmlFileName ? [htmlFileName] : []), true);
  if (isHtml && hasRuntimeImports) {
    const parsed = parseHtmlEntries(fs.readFileSync(resolvedEntryAbs, "utf8"), pathToFileURL(resolvedEntryAbs).href, {documentRoot});
    const { modules } = await getModuleGraph();
    const nodes = new Map(Object.values(modules).map(node => [node.source_url, node]));
    const incoming = new Map(), children = new Map();
    for (const node of nodes.values()) {
      const targets = [...node.static_imports, ...node.dynamic_imports.flatMap(request => request.resolved_targets ?? [request])]
        .map(request => request.resolved_url).filter(Boolean);
      children.set(node.source_url, targets);
      for (const url of targets) {
        if (!incoming.has(url)) incoming.set(url, new Set());
        incoming.get(url).add(node.source_url);
      }
    }
    const entries = [parsed.importMap.imports, ...Object.values(parsed.importMap.scopes ?? {})].filter(Boolean);
    const remapped = new Map();
    const needsOriginalImport = url => {
      if (!remapped.has(url)) {
        // A generated canonical URL can match a second map key after an alias
        // was already resolved. Output chunks also have different scopes, so
        // conservatively keep the source importer if any scope can remap it.
        try { remapped.set(url, entries.some(imports => resolveModuleSpecifier(url, parsed.baseUrl, {imports}, {
          mapBaseUrl: parsed.baseUrl, documentRoot, _moduleSources: moduleSources, allowCommonJS: true,
          packageRootUrl: options.packageRootUrl,
        }) !== url)); } catch (error) {
          if (error.code === "F3D_SOURCE_TRANSFORM") throw error;
          remapped.set(url, true);
        }
      }
      return remapped.get(url);
    };
    const pending = [...retainedModuleUrls.keys(), ...retainedHtmlModules.keys()], visited = new Set();
    let expanded = false;
    while (pending.length) {
      const url = pending.pop();
      if (visited.has(url)) continue;
      visited.add(url);
      const node = nodes.get(url);
      if (node) {
        if (node.is_inline && !retainedHtmlModules.has(url)) {
          const script = parsed.moduleScripts.find(script => script.id === node.id);
          retainedHtmlModules.set(url, moduleSources.read(url, {source: script.inlineContent}).code);
          expanded = true;
        } else if (!node.is_inline && !runtimeModuleUrls.has(url)) {
          runtimeModuleUrls.add(url); expanded = true;
        }
        // Reuse proved graph edges too: imported finite selectors can name
        // dependencies that a source-local retained-resource scan cannot see.
        pending.push(...children.get(url));
      }
      if (needsOriginalImport(url)) pending.push(...incoming.get(url) ?? []);
    }
    if (expanded) collectHtmlAssets(null, new Set(htmlFileName ? [htmlFileName] : []), true);
    for (const script of parsed.moduleScripts) if (script.inlineContent === null && retainedModuleUrls.has(script.id)) {
      retainedHtmlModules.set(script.id, moduleSources.read(script.id).code);
      if (moduleSources.changed(script.id)) changedRetainedModules.add(script.id);
    }
  }
  // The ordinary browser build lights the display in the forward pass.
  // Explicit backend selections also serve raw, ungraded benchmark builds.
  const automatic = target === "browser" && options.visualPreset === undefined &&
    options.routeWebGPURenderer === undefined && options.routeWebGLRenderer === undefined;
  const requestedPreset = resolveVisualPreset(options.visualPreset ?? (automatic ? "studio" : "parity"));
  const rustWasmPackage = options.specializeRustCore ? resolveRustWasmPackage(options.rustWasmPkgDir) : null;
  // A look needs a renderer. Only infer the request when callers left both
  // switches unset. The normal whole-graph checks still decide each target.
  const routeForPreset = target === "browser" && !requestedPreset.isParity &&
    options.routeWebGPURenderer === undefined && options.routeWebGLRenderer === undefined;
  const rendererRoute =
    routeForPreset || options.routeWebGPURenderer || options.routeWebGLRenderer
      ? decideRendererRoutes(await getModuleGraph(), resolvedEntryAbs, options.packageRootUrl, {
          automatic,
          rustNumeric: Boolean(options.specializeNumeric && rustWasmPackage),
          webgpu: routeForPreset || Boolean(options.routeWebGPURenderer),
          webgl: routeForPreset || Boolean(options.routeWebGLRenderer),
        }, moduleSources, documentRoot)
      : null;
  const automaticFallback = !automatic ? null :
    !rendererRoute?.routed ? "source-renderer" :
    rendererRoute.inspectorBundle ? "inspector-bundle-cost" :
    rendererRoute.webglFramebufferCopy ? "framebuffer-copy" :
    rendererRoute.postprocessingTransforms?.length || rendererRoute.mixedPipelineOutput ? "authored-postprocessing" :
    rendererRoute.webglManualComposition ? "manual-composition" : null;
  // A source display transform is independent of material lighting. Never
  // grade a composer's output or route around a native backend requirement.
  const surfaceLighting = automaticFallback && !rendererRoute.mixedPipelineOutput &&
    !options.networkedImports && !retainedModuleUrls.size &&
    !rendererRoute.readsImageData &&
    (automaticFallback === "authored-postprocessing" || automaticFallback === "manual-composition" ||
      (automaticFallback === "source-renderer" && rendererRoute.surfaceModule));
  const forwardStudio = automatic && !automaticFallback &&
    !options.dof && !options.motionBlur && !options.adaptiveGovernor && !options.skyBackdrop &&
    options.renderScale === undefined && options.visualStaging === undefined && options.agxLook === undefined &&
    options.idleRefine === undefined && options.shaderF16 === undefined && options.hizCulling === undefined;
  const resolvedPreset = automaticFallback ? resolveVisualPreset("parity") : requestedPreset;
  let enabledLibraryKernels = null;
  const includeAllLibKernels =
    typeof options.specializeNumeric === "object" &&
    options.specializeNumeric !== null &&
    options.specializeNumeric.includeLibraryChunks === true;
  if (options.specializeNumeric && !includeAllLibKernels) {
    const graph = await getModuleGraph();
    enabledLibraryKernels = inferReachableLibraryKernels(graph, resolvedEntryAbs, moduleSources, documentRoot);
  }
  const fixedMaterials = [];
  const pretranslatedShaders = rendererRoute?.routed && rendererRoute.targets.some(t => t.exportName === "WebGLRenderer")
    ? await prepareShaderLibrary(await getModuleGraph(), moduleSources, resolvedPreset.isParity, rendererRoute.materialSets, fixedMaterials, forwardStudio) : [];
  const resolvedStaging = resolveVisualStaging(options.visualStaging, resolvedPreset);
  const resolvedAgxLook = resolveAgxLook(options.agxLook, resolvedPreset);
  const resolvedDof = resolveVisualDofOption(options.dof, resolvedPreset);
  const resolvedScale = resolveRenderScale(options.renderScale, resolvedPreset);
  const resolvedIdleRefine = resolveVisualIdleRefine(options.idleRefine, resolvedPreset);
  if (resolvedPreset.isParity && options.renderScale !== undefined && Number(options.renderScale) !== 1.0) {
    throw new RangeError(`F3D_RENDER_SCALE_PRESET: renderScale ${options.renderScale} requires a non-parity visualPreset`);
  }
  if (resolvedPreset.isParity && options.visualStaging !== undefined && String(options.visualStaging).trim().toLowerCase() !== "none") {
    throw new RangeError(`F3D_STAGING_PRESET: visualStaging "${options.visualStaging}" requires a non-parity visualPreset`);
  }
  if (resolvedPreset.isParity && options.agxLook !== undefined && String(options.agxLook).trim().toLowerCase() !== "none") {
    throw new RangeError(`F3D_AGX_LOOK_PRESET: agxLook "${options.agxLook}" requires a non-parity visualPreset`);
  }
  if (resolvedPreset.isParity && options.dof && options.dof.enabled !== false) {
    throw new RangeError("F3D_DOF_PRESET: dof requires a non-parity visualPreset");
  }
  if (resolvedPreset.isParity && (options.adaptiveGovernor === true || (options.motionBlur !== undefined && options.motionBlur !== false && options.motionBlur !== 0))) {
    throw new RangeError("F3D_VISUAL_OPT_PRESET: adaptiveGovernor and motionBlur require a non-parity visualPreset");
  }
  if (resolvedPreset.isParity && options.shaderF16 !== undefined && options.shaderF16 !== false && options.shaderF16 !== "off") {
    throw new RangeError("F3D_SHADER_F16_PRESET: shaderF16 requires a non-parity visualPreset");
  }
  if (resolvedPreset.isParity && options.hizCulling === true) {
    throw new RangeError("F3D_HIZ_CULL_PRESET: hizCulling requires a non-parity visualPreset");
  }
  let rustDevice = false, rustEuler = false, rustInstanceBounds = false, rustInstanceRaycast = false, rustActionSamples = false;
  if (options.specializeRustCore) {
    // Check our own binary before publication without evaluating the binding.
    // The renderer still checks the actual JS ABI at lazy initialization.
    if (rustWasmPackage) {
      try {
        const module = new WebAssembly.Module(rustWasmPackage.binary);
        const exports = WebAssembly.Module.exports(module);
        rustDevice = exports.some(e => e.kind === "function" && e.name === "f3d_request_device");
        rustEuler = exports.some(e => e.kind === "function" && e.name === "f3d_euler_quaternions_into");
        rustActionSamples = Boolean(options.specializeNumeric) &&
          (!enabledLibraryKernels || enabledLibraryKernels.has("animationActions")) &&
          exports.some(e => e.kind === "function" && e.name === "f3d_action_samples_into");
        rustInstanceBounds = Boolean(options.specializeNumeric) &&
          (!enabledLibraryKernels || enabledLibraryKernels.has("instanceBounds")) &&
          exports.some(e => e.kind === "function" && e.name === "f3d_instance_sphere_prefix");
        rustInstanceRaycast = rustInstanceBounds &&
          (!enabledLibraryKernels || enabledLibraryKernels.has("instanceRaycast")) &&
          exports.some(e => e.kind === "function" && e.name === "f3d_instance_ray_prefix");
      } catch (cause) {
        const binary = fileURLToPath(new URL("./f3d_runtime_bg.wasm", rustWasmPackage.moduleUrl));
        throw new Error(`RUST_CORE_WASM_INVALID: ${binary} failed WebAssembly validation on the build host`, {cause});
      }
    }
    if (!rustWasmPackage && options.requireRustWasm) {
      const location = options.rustWasmPkgDir ?? "out/browser-application or out/browser-probe";
      throw new Error(
        `RUST_CORE_WASM_MISSING: --specialize-rust-core requires built f3d_runtime.js and f3d_runtime_bg.wasm in ${location}`,
      );
    }
  }
  const integrateRustCore = Boolean(rendererRoute?.routed && rustWasmPackage);
  if (options.skyBackdrop !== undefined && typeof options.skyBackdrop !== "boolean") {
    throw new TypeError("F3D_SKY_BACKDROP_INVALID: options.skyBackdrop must be a boolean");
  }
  const skyBackdrop = options.skyBackdrop === true;
  if (skyBackdrop && !resolvedPreset.atmosphere.enabled) {
    throw new RangeError(
      `F3D_SKY_BACKDROP_PRESET: skyBackdrop requires a visual preset with atmosphere enabled (e.g. "cinematic"), got "${resolvedPreset.name}"`,
    );
  }
  const bundleResult = await bundleWithRollup(resolvedEntryAbs, {
    target,
    _moduleSources: moduleSources,
    _loaderDiscovery: loaderDiscovery,
    packageRootUrl: options.packageRootUrl,
    documentRoot,
    workerHostBindings: documentWorkerGlobals,
    retainedModuleUrls,
    retainedHtmlModules,
    specializeNumeric: options.specializeNumeric,
    marchingCubesKernels: options.marchingCubesKernels,
    enabledLibraryKernels,
    _workerNumericUnits: workerNumericUnits,
    prepareStandaloneLoaders: options.prepareStandaloneLoaders,
    prepareStandaloneWorkers: options.prepareStandaloneWorkers,
    networkedImports: options.networkedImports,
    surfaceModule: surfaceLighting && !rendererRoute.routed ? rendererRoute.surfaceModule : undefined,
    ...(rendererRoute?.routed ? { rendererRoute: { targets: rendererRoute.targets, exactSites: rendererRoute.exactSites,
      applicationModules: (await getModuleGraph()).modules,
      pretranslatedShaders, fixedMaterials,
      postprocessingTransforms: rendererRoute.postprocessingTransforms,
      gpuComputationTransforms: rendererRoute.gpuComputationTransforms,
      ...(integrateRustCore ? {rustCoreModuleUrl: rustWasmPackage.moduleUrl, rustDevice, rustInstanceBounds, rustInstanceRaycast, rustActionSamples} : {}),
      visualPreset: resolvedPreset.name,
      forwardStudio,
      surfaceLighting: Boolean(surfaceLighting),
      probeAdapter: rendererRoute.probeAdapter && !options.networkedImports && !retainedModuleUrls.size,
      ...(options.visualStaging !== undefined ? { visualStaging: resolvedStaging } : {}),
      ...(options.agxLook !== undefined ? { agxLook: resolvedAgxLook } : {}),
      ...(resolvedDof ? { dof: resolvedDof } : {}),
      ...(options.renderScale !== undefined ? { renderScale: resolvedScale } : {}),
      ...(options.idleRefine !== undefined ? { idleRefine: resolvedIdleRefine } : {}),
      ...(options.shaderF16 !== undefined && !resolvedPreset.isParity ? { shaderF16: options.shaderF16 } : {}),
      ...(options.adaptiveGovernor !== undefined && !resolvedPreset.isParity ? { adaptiveGovernor: Boolean(options.adaptiveGovernor) } : {}),
      ...(options.motionBlur !== undefined && !resolvedPreset.isParity ? { motionBlur: options.motionBlur } : {}),
      ...(options.hizCulling !== undefined && !resolvedPreset.isParity ? { hizCulling: Boolean(options.hizCulling) } : {}),
      webglFramebufferCopy: rendererRoute.webglFramebufferCopy,
      visualWasm: Boolean(rustWasmPackage && !integrateRustCore && !resolvedPreset.isParity),
      requireRustWasm: Boolean(options.requireRustWasm),
      ...(skyBackdrop ? { skyBackdrop: true } : {}) } } : {}),
  });
  if (rendererRoute?.routed && bundleResult.routedRendererModules.length === 0) {
    throw new Error("A renderer route was decided but no pinned three build import was substituted");
  }
  const emittedChunkNames = new Set(bundleResult.chunks.map((chunk) => chunk.fileName));
  if (htmlFileName) emittedChunkNames.add(htmlFileName);

  const preloadChunkMap = new Map();
  for (const chunk of bundleResult.chunks) {
    for (const modId of [chunk.facadeModuleId, ...chunk.modules]) {
      const canonicalKey = toCanonicalPreloadUrl(modId);
      if (canonicalKey) preloadChunkMap.set(canonicalKey, chunk.fileName);
    }
  }
  collectHtmlAssets(preloadChunkMap, emittedChunkNames);
  if (dualScriptErrors.size) throw dualScriptErrors.values().next().value;

  if (isHtml) {
    // Classic-only documents have no Rollup entry or generateBundle hook.
    // Finalize the same admission decision after the full retained walk.
    const documentUrl = pathToFileURL(resolvedEntryAbs).href;
    const {baseUrl} = parseHtmlEntries(fs.readFileSync(resolvedEntryAbs, "utf8"), documentUrl, {documentRoot});
    for (const {requests, id} of loaderDiscovery.entries({unemitted: true})) {
      const usdAssetUris = await prepareUsdAssetUris(requests, {packageRootUrl: options.packageRootUrl,
        strict: options.prepareStandaloneLoaders === true});
      for (const [name, asset] of collectThreeLoaderAssets(requests, {
        usdAssetUris, documentUrl, documentBaseUrl: baseUrl, documentRoot,
        fail(code, message) { const error = new Error(`${code}: ${message} (loader in ${JSON.stringify(id)})`); error.code = code; throw error; },
      })) {
        if (emittedChunkNames.has(name))
          throw new Error(`Document loader resource ${JSON.stringify(name)} collides with an emitted chunk or HTML entry`);
        const previous = targetFiles.get(name);
        if (previous !== undefined && !Buffer.from(previous).equals(asset.source))
          throw new Error(`Document loader bytes disagree with retained resource ${JSON.stringify(name)}`);
        targetFiles.set(name, asset.source);
      }
    }
  }

  for (const [fileName, code] of Object.entries(bundleResult.files)) {
    const existing = targetFiles.get(fileName);
    if (existing !== undefined && !Buffer.from(existing).equals(Buffer.from(code))) {
      throw new Error(`Collision detected: relative resource ${JSON.stringify(fileName)} differs from an emitted bundle asset`);
    }
    targetFiles.set(fileName, code);
  }
  if (isHtml) {
    const entryBaseUrl = pathToFileURL(resolvedEntryAbs).href;
    targetFiles.set(
      htmlFileName,
      rewriteHtmlForBuild(
        fs.readFileSync(resolvedEntryAbs, "utf-8"),
        bundleResult.entryFiles,
        bundleResult.files,
        { preloadChunkMap, entryDir, documentUrl: entryBaseUrl, documentRoot, classicScriptRewrites,
          retainedHtmlModules, changedRetainedModules, publicImports: bundleResult.publicImports },
      ),
    );
  }

  if (!resolvedPreset.isParity && !forwardStudio) {
    const ingestDir = path.dirname(fileURLToPath(import.meta.url));
    const visualModules = [
      "visual_preset.mjs",
      "gpu_device_loss.mjs",
      "gpu_xegtao.mjs",
      "gpu_taa_rcas.mjs",
      "gpu_hiz_ssr.mjs",
      "gpu_visual_bindings.mjs",
      "animation_environment.mjs",
      "animation_dfg.mjs",
      "gpu_compute_pmrem.mjs",
      "gpu_auto_exposure.mjs",
      "gpu_gbuffer.mjs",
      "gpu_probe_gi.mjs",
      "gpu_reflection_probes.mjs",
      "gpu_hiz_cull.mjs",
      "gpu_texture_visual_pipeline.mjs",
      "animation_bloom.mjs",
      "animation_output.mjs",
      "gpu_penner_sss.mjs",
      "asset_conditioning.mjs",
      "asset_gi_bake.mjs",
      "idle_refinement.mjs",
      "gpu_vq_f16_governor.mjs",
      "gpu_svgf_motion_blur.mjs",
      ...(resolvedStaging === "ground" ? ["studio_cyclorama.mjs"] : []),
      ...(resolvedDof ? ["gpu_bokeh_dof.mjs"] : []),
      // The buffer pipeline and its postprocessor statically import sky/fog.
      // Studio only uses the texture pipeline and cannot request a sky backdrop.
      ...(resolvedPreset.atmosphere.enabled ? [
        "gpu_atmosphere_froxel.mjs", "gpu_visual_pipeline.mjs", "animation_postprocess.mjs",
      ] : []),
    ];
    for (const fileName of visualModules) {
      const destRel = `f3d_visual/${fileName}`;
      if (!targetFiles.has(destRel)) {
        targetFiles.set(destRel, fs.readFileSync(path.join(ingestDir, fileName), "utf8"));
      }
    }
  }

  let rustCoreReport = null;
  if (options.specializeRustCore) {
    const bridgeSrcPath = path.join(path.dirname(fileURLToPath(import.meta.url)), "rust_core_bridge.mjs");
    const bridgeCode = fs.readFileSync(bridgeSrcPath, "utf8");
    const publish = (name, bytes) => {
      const existing = targetFiles.get(name);
      if (existing !== undefined && !Buffer.from(existing).equals(Buffer.from(bytes)))
        throw new Error(`Collision detected: Rust core package conflicts with ${JSON.stringify(name)}`);
      if (existing === undefined) targetFiles.set(name, bytes);
    };
    publish("f3d_rust_core_bridge.mjs", bridgeCode);

    if (rustWasmPackage) {
      // Routed code already includes Rollup's relocated module. Keep its
      // imports and asset references intact. Other routes ship the raw pair.
      if (!bundleResult.chunks.some(chunk => chunk.fileName === RUST_CORE_ENTRY &&
          chunk.facadeModuleId === rustWasmPackage.moduleUrl)) publish(RUST_CORE_ENTRY, rustWasmPackage.js);
      publish(RUST_CORE_BINARY, rustWasmPackage.binary);
    }
    const kernels = bundleResult.numericSpecialization?.libraryKernels;
    const cubes = kernels?.marchingCubes;
    rustCoreReport = {
      enabled: true,
      wasmBundled: Boolean(rustWasmPackage),
      runtimeIntegrated: integrateRustCore,
      initialization: integrateRustCore ? "renderer-init" : "not-injected",
      singleWasmInstance: integrateRustCore,
      ...(integrateRustCore ? {
        instanceScope: "routed-renderers", component: "program-uniform-allocation",
        newDevicePreparation: rustDevice ? "rust-wasm-asupersync" : "javascript-host",
      } : {}),
      ...(integrateRustCore && kernels?.transformBatches?.compiledModules > 0 ? {transformBatches: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-scene-when-export-present",
          fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && rustEuler && kernels?.eulerUpdates?.compiledModules > 0 &&
        kernels.eulerUpdates.compiledLoops > 0 ? {eulerQuaternions: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-math-when-export-present",
          operation: "quaternion-from-host-half-angles", retainedMath: ["cos", "sin"],
          fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && rustInstanceBounds && kernels?.geometryBounds?.modules.some(
        m => m.compiledMethods?.includes("InstancedMesh.computeBoundingSphere")) ? {instanceBounds: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-math",
          operation: "ordered-instance-sphere-prefix", fallback: "retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && rustInstanceRaycast && kernels?.geometryBounds?.modules.some(
        m => m.compiledMethods?.includes("InstancedMesh.raycast")) ? {instanceRaycast: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-math",
          operation: "ordered-instance-sphere-miss-prefix", hitTesting: "retained-js",
          fallback: "retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && cubes?.compiledBallLoops > 0 &&
        cubes.modules.some(m => m.compiledBallBatch) ? {marchingCubesFields: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-scene-when-export-present",
          operation: "ordered-ball-and-plane-field-transaction",
          fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && cubes?.compiledPolygonizers > 0
        ? {marchingCubesPolygonization: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-scene-when-export-present",
          operation: "guarded-live-grid-update", fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && rustActionSamples && kernels?.animationInterpolants?.modules.some(m => m.actionSamples) ? {actionSamples: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-runtime-when-export-present",
          operation: "shared-timeline-linear-vec3-and-quaternion", retainedMath: ["acos", "sin"],
          fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      ...(integrateRustCore && kernels?.skeletonUpdates?.compiledModules > 0 ? {skeletonPalettes: {
          initialization: "renderer-init", implementationOwner: "rust-wasm-f3d-runtime-when-export-present",
          operation: "float32-bone-palette", fallback: "source-derived-wasm-or-retained-js", accelerationClaim: false,
        }} : {}),
      implementationOwner: integrateRustCore ? "rust-wasm-program-uniform-allocation"
        : rustWasmPackage ? "packaged-wasm-not-executed" : "host-bridge-awaiting-wasm",
      bridgeEntry: "f3d_rust_core_bridge.mjs",
      ...(rustWasmPackage
        ? {
            packageSelection: rustWasmPackage.selection,
            wasmEntry: RUST_CORE_ENTRY,
            wasmBinary: RUST_CORE_BINARY,
            wasmBytes: rustWasmPackage.binary.byteLength,
          }
        : {}),
    };
  }

  // The single-document packer consumes the complete map, including loader
  // resources, without staging a second application beside the public HTML.
  const filesToWrite = options.inMemory ? new Map() : targetFiles;
  for (const relPath of filesToWrite.keys()) {
    const destPath = path.join(resolvedOutDir, relPath);
    if (pathExistsOrSymlink(destPath)) {
      throw new Error(
        `Refusing to overwrite existing destination file: ${destPath}. Destination must be fresh; collisions are rejected.`,
      );
    }
  }

  // Ensure output directory structure exists
  if (!options.inMemory && !fs.existsSync(resolvedOutDir)) {
    fs.mkdirSync(resolvedOutDir, { recursive: true });
  }

  // Emit all artifacts to disk using exclusive 'wx' flag to prevent race overwrites and symlink attacks
  const emittedFiles = [];
  for (const [relPath, content] of filesToWrite) {
    const destPath = path.join(resolvedOutDir, relPath);
    const destDir = path.dirname(destPath);
    if (!fs.existsSync(destDir)) {
      fs.mkdirSync(destDir, { recursive: true });
    }
    try {
      fs.writeFileSync(destPath, content, { flag: "wx" });
    } catch (err) {
      if (err.code === "EEXIST") {
        throw new Error(
          `Refusing to overwrite existing destination file: ${destPath}. Destination must be fresh; collisions are rejected.`,
        );
      }
      throw err;
    }
    emittedFiles.push(relPath);
  }

  return {
    target,
    entryPoint: resolvedEntryAbs,
    outDir: resolvedOutDir,
    isHtml,
    htmlFile: htmlFileName,
    entryFiles: bundleResult.entryFiles,
    emittedFiles,
    ...(options.inMemory ? { outputFiles: targetFiles } : {}),
    ...(options.includeGraph ? { moduleGraph: await moduleGraphPromise } : {}),
    isMultiChunk: bundleResult.isMultiChunk,
    chunks: bundleResult.chunks,
    packageType: "module",
    ...(bundleResult.numericSpecialization
      ? { numericSpecialization: bundleResult.numericSpecialization }
      : {}),
    ...(!resolvedPreset.isParity || options.visualPreset !== undefined || skyBackdrop || options.visualStaging !== undefined || options.agxLook !== undefined || resolvedDof || options.renderScale !== undefined || options.idleRefine !== undefined || options.shaderF16 !== undefined || options.adaptiveGovernor !== undefined || options.motionBlur !== undefined || options.hizCulling !== undefined
      ? {
          visualPreset: {
            ...visualPresetProvenance(resolvedPreset, forwardStudio),
            ...(skyBackdrop ? { skyBackdrop: true } : {}),
            ...(options.visualStaging !== undefined ? { visualStaging: resolvedStaging } : {}),
            ...(options.agxLook !== undefined ? { agxLook: resolvedAgxLook } : {}),
            ...(resolvedDof ? { dof: resolvedDof } : {}),
            ...(options.renderScale !== undefined ? { renderScale: resolvedScale } : {}),
            ...(options.idleRefine !== undefined ? { idleRefine: resolvedIdleRefine } : {}),
            ...(options.shaderF16 !== undefined && !resolvedPreset.isParity ? { shaderF16: options.shaderF16 } : {}),
            ...(options.adaptiveGovernor !== undefined && !resolvedPreset.isParity ? { adaptiveGovernor: Boolean(options.adaptiveGovernor) } : {}),
            ...(options.motionBlur !== undefined && !resolvedPreset.isParity ? { motionBlur: options.motionBlur } : {}),
            ...(options.hizCulling !== undefined && !resolvedPreset.isParity ? { hizCulling: Boolean(options.hizCulling) } : {}),
          },
        }
      : {}),
    ...(rustCoreReport ? { rustCore: rustCoreReport } : {}),
    ...(rendererRoute
      ? {
          rendererRoute: {
            routed: rendererRoute.routed,
            reason: rendererRoute.reason,
            visualRequest: automatic ? "automatic" : requestedPreset.name,
            visualPipeline: surfaceLighting ? "surface-lighting" : !rendererRoute.routed ? "source" :
              forwardStudio ? "forward-studio" : resolvedPreset.name,
            ...(automaticFallback ? {visualFallback: automaticFallback} : {}),
            ...(surfaceLighting ? {surfaceEnhancement: rendererRoute.routed ? 'webgpu-materials' : 'retained-materials'} : {}),
            decisions: rendererRoute.decisions,
            targets: rendererRoute.targets,
            exactConstructionSites: rendererRoute.exactSites.map(({moduleId, sourceSpan}) => ({moduleId, sourceSpan})),
            substitutedModules: bundleResult.routedRendererModules ?? [],
            ...(fixedMaterials.length ? {fixedMaterials} : {}),
            ...(pretranslatedShaders.length ? {pretranslatedShaders: pretranslatedShaders.map(({name, variants, materialSites}) =>
              ({name, materialSites, outputColorSpace: resolvedPreset.isParity ? "srgb" : "srgb-linear",
                modes: variants.map(({forwardMrt, program}) => ({forwardMrt, rows: program.reflection.rows}))}))} : {}),
          },
        }
      : {}),
  };
}

// These are candidates, never a replacement for application constructors.
// The renderer compares both fully expanded sources after hooks and all
// layout modes before use, even if a binding was shadowed or a light moved.
async function prepareShaderLibrary(graph, moduleSources, parity, materialSets, fixedMaterials, forwardStudio) {
  const hash = "sha256:650cf00e7309e8721218e1cb92c1f1a5870a6161151e1cb54865dfaaa5de5014";
  const modules = Object.values(graph.modules);
  const addon = modules.find(m => m.content_hash === hash);
  if (!addon && !materialSets.length) return [];
  // Only static bindings warrant eager device work. Bare imports have no
  // bindings, and dynamic consumers can still translate on first use.
  const requested = new Set();
  const isLibrary = edge => graph.modules[edge.resolved_id]?.content_hash === hash;
  if (addon) for (const m of modules) {
    for (const edge of m.static_imports) {
      if (isLibrary(edge)) for (const binding of edge.imported_bindings) requested.add(binding.imported ?? "*");
    }
    for (const edge of m.static_exports) {
      if (!isLibrary(edge)) continue;
      if (edge.type === "all") requested.add("*");
      else for (const binding of edge.specifiers) requested.add(binding.local ?? "*");
    }
  }
  if (!requested.size && !materialSets.length) return [];
  // Only the compiler's verified r186 library may run here. Application
  // modules (including the addon) are data, regardless of their import maps.
  for (const file of ["three.module.js", "three.core.js"]) {
    const url = new URL("../../upstream/three.js/build/" + file, import.meta.url);
    if (!fs.existsSync(url) || !isPinnedRendererSource(url.href, fs.readFileSync(url))) return [];
  }
  const T = await import("../../upstream/three.js/build/three.module.js");
  const {threeProgramSources, studioStandardFragment} = await import("./three_program.mjs");
  const {webglLights} = await import("./three_webgl_program.mjs");
  const {compileEsslProgram, EsslError} = await import("./essl_wgsl.mjs");
  const programs = [];
  const geometry = new T.BoxGeometry();
  const outputColorSpace = parity ? T.SRGBColorSpace : T.LinearSRGBColorSpace;
  function prepare(name, material, context = {}, materialSites) {
    const {vertex, fragment: source} = threeProgramSources(T, material, new T.Mesh(geometry, material), {outputColorSpace, ...context});
    const reflections = !parity && context.envMap != null && context.lights?.directional.length > 0;
    const fragment = (forwardStudio || reflections) && material.isMeshStandardMaterial && context.lights
      ? studioStandardFragment(source, context.lights) : source;
    const existing = programs.find(p => p.vertex === vertex && p.fragment === fragment);
    if (existing) {
      if (materialSites) existing.materialSites += materialSites;
      return;
    }
    // Parity can render directly or use a bottom-up GL drawing buffer.
    // HDR stays top-down, with a device-dependent attachment plan.
    const variants = [];
    for (const alternate of forwardStudio ? [false] : [false, true]) {
      const forwardMrt = !parity && alternate;
      const rows = parity && alternate ? "gl" : "webgpu";
      try {
        variants.push({forwardMrt, program: compileEsslProgram(vertex, fragment, {forwardMrt, rows})});
      } catch (error) {
        // This layout may never be requested. A real draw still runs the
        // live compiler on a miss, including its usual error handling.
        if (!(error instanceof EsslError)) throw error;
      }
    }
    if (variants.length) programs.push({name, vertex, fragment, variants, materialSites});
  }
  for (const {lights, materials, atlasHeight} of materialSets) {
    const lighting = webglLights(T);
    lighting.setup(lights.map(type => new T[type]()));
    for (const {type, map, vertexColors, environment} of materials) {
      const name = type + (map ? ".map" : "") + (vertexColors ? ".vertexColors" : "");
      if (!environment) {
        // Ordinary lit materials use the fixed WGSL renderer, not ShaderLib.
        // Its actual vertex layout and device attachments arrive at registration.
        const match = fixedMaterials.find(m => m.name === name);
        if (match) match.materialSites++;
        else fixedMaterials.push({name, phong: type === "MeshPhongMaterial", map, vertexColors, materialSites: 1});
        continue;
      }
      const material = new T[type]({vertexColors, map: map ? new T.Texture() : null});
      const context = {lights: lighting.state};
      if (type === "MeshStandardMaterial") {
        // r186 uses no environment until the cube has loaded and PMREM is ready.
        prepare(name, material, context, atlasHeight ? 0 : 1);
        if (!atlasHeight) continue;
        context.envMap = new T.Texture({height: atlasHeight}, T.CubeUVReflectionMapping);
        prepare(name + ".cubeUV", material, context, 1);
      } else {
        context.envMap = new T.CubeTexture([], T[environment]);
        prepare(name + "." + environment, material, context, 1);
      }
    }
  }
  if (!requested.size) return programs;
  const source = moduleSources.read(addon.id);
  if (source.contentHash !== hash) return programs;
  const ast = acorn.parse(source.code, {ecmaVersion: "latest", sourceType: "module"});
  for (const node of ast.body) {
    if (node.type !== "VariableDeclaration") continue;
    for (const {id, init} of node.declarations) {
      if (init?.type !== "ObjectExpression" || !(requested.has("*") || requested.has(id.name))) continue;
      const shader = key => init.properties.find(p => p.key.name === key).value.quasis[0].value.cooked;
      const material = new T.ShaderMaterial({vertexShader: shader("vertexShader"), fragmentShader: shader("fragmentShader")});
      prepare(id.name, material);
    }
  }
  return programs;
}

/**
 * Build-time renderer route decision for the opt-in general new-backend
 * renderers (three_renderer.mjs). The whole-application module graph and the
 * existing route decider choose. A renderer class is substituted only when every
 * construction site of it routes to GENERAL_WEBGPU or explicitly selects the
 * source WebGL backend, and every graph import of its build file is the admitted
 * pinned build. WebGLRenderer additionally requires that no application module
 * reads GL-context state (capabilities/extensions/context attributes/loss), which
 * this route cannot provide. A retained renderer can still receive built-in
 * material changes if the application does not depend on the original pixels.
 */
function decideRendererRoutes(graph, entryAbs, packageRootUrl, enabled, moduleSources, documentRoot) {
  let routingGraph = graph;
  let inspectorBundle = false;
  const inspector = enabled.webgpu && inspectorRendererContract(graph);
  if (inspector) {
    const {entry, callers, contract} = inspector;
    const input = moduleSources.read(entry.id);
    if (input.contentHash === entry.content_hash) {
      const facts = analyzeModuleAst(input.code, entry.id, {}, contract).routing_facts;
      inspectorBundle = enabled.automatic && facts.constructsBundleGroup;
      callers.set(entry.id, {...entry, routing_facts: facts, routingFacts: facts});
      routingGraph = {...graph, modules: Object.fromEntries(callers)};
    }
  }
  let decisions = evaluateGraphRoutes(routingGraph, decideRendererRoute, {
    packageRootUrl,
    requireConstructionSite: true,
    generalWebGPUAvailable: enabled.webgpu,
    generalWebGLAvailable: enabled.webgl,
    hostCapabilities: { hasWebGPU: true, hasWebGL: true },
  }).map(({ moduleId, constructorName, decision }) => ({
    moduleId,
    constructorName,
    route: decision.route,
    reasons: routingGraph !== graph && decision.route === 'general-webgpu'
      ? [...decision.reasons, 'inspector-backend-at-construction'] : [...decision.reasons],
    sourceSpan: decision.sourceSpan,
  }));
  const fileIds = Object.keys(graph.modules).filter((id) => id.startsWith("file:"));
  if (inspectorBundle && decisions.length === 1 && decisions[0].route === 'general-webgpu') {
    // Keep the source bundle by default. A requested Rust numeric owner needs
    // the admitted renderer's init boundary, but does not request Studio grading.
    if (enabled.rustNumeric) decisions[0].reasons.push('requested-rust-numeric');
    else {
      decisions[0].route = 'exact-backend';
      decisions[0].reasons = ['inspector-bundle-cost'];
    }
  }
  const buildFile = (name) => fileIds.filter((id) => new URL(id).pathname.endsWith(`/build/${name}`));
  const candidates = [
    enabled.webgpu && { exportName: "WebGPURenderer", urls: buildFile("three.webgpu.js") },
    enabled.webgl && { exportName: "WebGLRenderer", urls: buildFile("three.module.js") },
  ].filter(Boolean);
  const pinned = pinnedRendererBuilds(Object.values(graph.modules));
  const targets = [];
  const reasons = [];
  const glUsage = {materialSets: []};
  let contextRead;
  const inspectUsage = () => contextRead ??= readsGlContextState(
    graph, entryAbs, packageRootUrl, moduleSources, documentRoot, glUsage);
  // A frontend may change a library as well as application code. The source
  // path alone cannot authorize replacing that changed implementation. Keep
  // the actual normalized library on its ordinary route, including core edits.
  const changedThree = fileIds.some(id => isInternalLibraryModule(id, packageRootUrl) && moduleSources.changed(id));
  // An explicit source selection can coexist with native sites: the bundler
  // preserves its original constructor call without reading any options first.
  // A native site is still required to prove the global escape/closure guards.
  const sourceSelected = decision => decision.constructorName === "WebGPURenderer" &&
    decision.route === "exact-backend" && decision.reasons.length === 1 &&
    decision.reasons[0] === "explicit-source-selection";
  // A separate exact renderer need not force a closed native renderer onto its
  // backend. Only a proved local allocation graph may replace that global veto;
  // shared or unknown resource ownership continues to choose the source route.
  const mixed = decisions.some(decision => decision.route === 'general-webgpu') &&
    decisions.some(decision => decision.route === 'exact-backend');
  const grouped = mixed ? resolveClosedRendererGroups(graph, moduleSources, decisions) : null;
  if (grouped) decisions = grouped;
  const keepSource = decision => sourceSelected(decision) || Boolean(grouped &&
    decision.constructorName === 'WebGPURenderer' && decision.route === 'exact-backend');
  for (const { exportName, urls } of candidates) {
    const gl = exportName === "WebGLRenderer";
    const sites = decisions.filter((d) => d.constructorName === exportName);
    let reason = null;
    if (changedThree) reason = "transformed-three-module";
    else if (urls.length && !urls.every(id => pinned.has(id)))
      reason = gl ? "unpinned-three-module" : "unpinned-three-webgpu-module";
    else if (mixed && !grouped) reason = 'mixed-renderer-resource-ownership-unproved';
    else if (sites.length === 0) reason = gl ? "no-webgl-renderer-construction" : "no-webgpu-renderer-construction";
    else if (sites[0].reasons.includes('inspector-bundle-cost')) reason = 'inspector-bundle-cost';
    else if (!sites.some((d) => d.route === "general-webgpu") ||
        sites.some((d) => d.route !== "general-webgpu" && (gl || !keepSource(d))))
      reason = "construction-site-not-general-webgpu";
    else if (!grouped && decisions.some((d) => d.route === "exact-backend" && (gl || !sourceSelected(d))))
      reason = "exact-backend-renderer-present";
    else if (urls.length === 0) reason = gl ? "no-three-module-import" : "no-three-webgpu-import";
    // Both renderers allow an immediate canvas snapshot after render().
    // Even after init(), deferred preparation can leave the old image visible.
    else if (inspectUsage() && gl) reason = "gl-context-state-read";
    // Only the native WebGPU texture owner can retain a caller's VideoFrame
    // across deferred draws. Keep WebGL on its source component from creation.
    else if (glUsage.canvasCapture || gl && glUsage.videoFrameTexture) {
      reason = !glUsage.canvasCapture ? "webgl-video-frame-texture" :
        gl ? "webgl-canvas-capture" : "webgpu-canvas-capture";
      for (const site of sites) if (site.route === "general-webgpu") {
        site.route = "exact-backend";
        site.reasons = [reason];
      }
    }
    else if (gl && glUsage.integerTarget) reason = "webgl-integer-render-target";
    else if (gl && enabled.automatic && (glUsage.sharedCapture || (glUsage.composers > 1 && glUsage.viewport &&
        (sites.length !== 1 || sites[0].moduleId !== glUsage.composerLoop ||
          !graph.modules[glUsage.composerLoop].static_imports.some(edge =>
            graph.modules[edge.resolved_id]?.postprocessing_transform?.name === 'EffectComposer.js'))))) {
      // Only the renderer's own loop groups deferred viewport presentations.
      // External frame boundaries and shared PMREM inputs stay source-owned.
      reason = glUsage.sharedCapture ? "webgl-pmrem-shared-geometry" : "webgl-composer-viewports";
      for (const site of sites) {
        site.route = "exact-backend";
        site.reasons = [reason];
      }
    }
    if (reason) reasons.push(reason);
    else for (const url of urls) targets.push({ url, exportName });
  }
  const exactSites = targets.some(target => target.exportName === "WebGPURenderer")
    ? decisions.filter(keepSource).map(decision => {
      const module = graph.modules[decision.moduleId];
      const siteIndex = module.renderer_construction_sites.findIndex(site =>
        site.source_span.start.offset === decision.sourceSpan.start.offset &&
        site.source_span.end.offset === decision.sourceSpan.end.offset);
      if (siteIndex < 0) throw new Error("Source-selected renderer construction lost its original site");
      return {moduleId: decision.moduleId, sourceSpan: decision.sourceSpan, siteIndex, sourceHash: module.content_hash,
        ...(grouped && !sourceSelected(decision) ? {connectedGroup: decision.groupId} : {})};
    }) : [];
  const routedWebGL = targets.some(target => target.exportName === 'WebGLRenderer');
  // Studio lights canvas draws but leaves render-target inputs alone. Keep
  // the authored look throughout a transition between those two paths.
  const mixedPipelineOutput = targets.some(target => target.exportName === 'WebGPURenderer') &&
    Object.values(routingGraph.modules).some(mod => mod.routing_facts?.mixedPipelineOutput);
  const postprocessingTransforms = routedWebGL
    ? Object.entries(graph.modules).filter(([, mod]) => mod.postprocessing_transform)
      .map(([id, mod]) => ({id, ...mod.postprocessing_transform})) : [];
  const gpuComputationTransforms = routedWebGL
    ? Object.entries(graph.modules).filter(([, mod]) => mod.gpu_computation_transform)
      .map(([id, mod]) => ({id, ...mod.gpu_computation_transform})) : [];
  const native = candidates.find(c => c.exportName === decisions[0]?.constructorName);
  const surfaceModule = enabled.automatic && !changedThree && !targets.length && decisions.length === 1 &&
    native?.urls.length === 1 && pinned.has(native.urls[0]) &&
    decisions[0].reasons.length === 1 && (['opaque-gl-escape', 'inspector-bundle-cost', 'webgl-composer-viewports'].includes(decisions[0].reasons[0]) ||
      (native.exportName === 'WebGLRenderer' && decisions[0].reasons[0] === 'explicit-source-selection'))
      ? native.urls[0] : null;
  // The construction-site check can retain either renderer before WebGL
  // routing inspects application calls. Check those calls before modifying
  // materials, including native WebGPU async readback.
  const readsImageData = (surfaceModule && inspectUsage()) || glUsage.imageReadback || glUsage.canvasCapture ||
    glUsage.integerTarget || glUsage.framebufferCopy || Object.values(graph.modules).some(mod => {
    if (pinned.has(mod.id) || /\/examples\/jsm\//.test(mod.id)) return false;
    const facts = mod.routing_facts;
    return facts?.has_native_context_access || facts?.has_unresolved_context_access ||
      facts?.escapes?.some(e => e.type === 'opaque_gl_method_call' && e.method === 'readPixels');
  });
  return { routed: targets.length > 0, reason: targets.length ? "routed" : reasons.join(","), decisions, targets, exactSites, surfaceModule, readsImageData,
    inspectorBundle, mixedPipelineOutput,
    probeAdapter: enabled.automatic && targets.length === 1 && targets[0].exportName === 'WebGLRenderer' &&
      glUsage.singleEntry === true && !glUsage.observesStartup,
    postprocessingTransforms, gpuComputationTransforms, materialSets: glUsage.materialSets,
    webglManualComposition: routedWebGL && glUsage.manualComposition === true,
    webglFramebufferCopy: routedWebGL && glUsage.framebufferCopy === true };
}

const GL_CONTEXT_STATE = new Set(["capabilities", "extensions", "getContextAttributes", "forceContextLoss", "forceContextRestore"]);
// Fields the routed WebGLRenderer serves truthfully (three_renderer.mjs).
const SERVED_CAPABILITIES = new Set(["getMaxAnisotropy", "logarithmicDepthBuffer", "reversedDepthBuffer", "precision", "getMaxPrecision", "isWebGL2"]);
// Recognize small literal material palettes, not individual constructors
// scattered across a project. Only inspect syntax. Never invoke user options.
function materialPalette(ast, mod, pinned, source, document) {
  const imports = new Map();
  for (const edge of mod.static_imports ?? []) if (pinned.has(edge.resolved_id))
    for (const {local, imported} of edge.imported_bindings) imports.set(local, imported);
  if (!imports.size) return;
  const member = node => node.type === "Identifier" ? imports.get(node.name) :
    node.type === "MemberExpression" && !node.computed && imports.get(node.object.name) === "*" ? node.property.name : null;
  const materials = [], lights = [], refractions = new Set();
  const collect = values => {
    if (values.length < 2 || values.length > 64 || materials.length > 16) return;
    const choices = [];
    for (const node of values) {
      if (node?.type !== "NewExpression") continue;
      const type = member(node.callee);
      if (!["MeshStandardMaterial", "MeshPhongMaterial", "MeshLambertMaterial"].includes(type)) continue;
      const options = node.arguments[0];
      if (node.arguments.length && options?.type !== "ObjectExpression") continue;
      const props = options?.properties ?? [];
      if (props.some(p => p.type !== "Property" || p.computed || p.kind !== "init" ||
        !["color", "specular", "shininess", "roughness", "metalness", "refractionRatio", "map", "envMap", "vertexColors"].includes(p.key.name ?? p.key.value))) continue;
      const get = key => props.find(p => (p.key.name ?? p.key.value) === key)?.value;
      const colors = get("vertexColors");
      if (colors && typeof colors.value !== "boolean") continue;
      choices.push({type, map: !!get("map"), vertexColors: colors?.value === true, env: get("envMap")});
    }
    if (choices.length > 1) materials.push(...choices);
  };
  walk.simple(ast, {
    ObjectExpression: node => collect(node.properties.map(p => p.value)),
    ArrayExpression: node => collect(node.elements),
    NewExpression(node) {
      const type = member(node.callee);
      if (["DirectionalLight", "PointLight", "SpotLight", "HemisphereLight"].includes(type)) lights.push(type);
    },
    AssignmentExpression({left, right}) {
      if (left.property?.name === "mapping" && member(right) === "CubeRefractionMapping") refractions.add(left.object.name);
    },
  });
  if (!materials.length || materials.length > 16 || lights.length > 8) return;
  for (const m of materials) {
    if (m.env) m.environment = refractions.has(m.env.name) ? "CubeRefractionMapping" : "CubeReflectionMapping";
  }
  let atlasHeight;
  if (document && materials.some(m => m.env && m.type === "MeshStandardMaterial")) {
    // r186 PMREMGenerator sizes its atlas from the first cube face. Use
    // the ordinary loader resolver, and leave unknown sizes to live translation.
    try {
      const face = findThreeLoaderRequests(ast, {moduleUrl: mod.id, source, packageRootUrl: document.packageRootUrl,
        ownsInstalledLoaders: id => pinned.has(id),
        resolveModule: specifier => mod.static_imports.find(e => e.specifier === specifier)?.resolved_id})
        .find(request => request.loader === "CubeTextureLoader");
      if (face) {
        const [image] = collectThreeLoaderAssets([face], {...document, readResource(filename) {
          // This hint needs only the image header, not a second full decode.
          const bytes = Buffer.alloc(65536), fd = fs.openSync(filename, "r");
          try { return bytes.subarray(0, fs.readSync(fd, bytes)); }
          finally { fs.closeSync(fd); }
        }}).values();
        if (image) {
          const {width} = gltfImageDimensions(image.source, /\.png$/i.test(face.url) ? "image/png" : "image/jpeg");
          atlasHeight = 4 * 2 ** Math.floor(Math.log2(width));
        }
      }
    } catch { /* Unresolved URLs or image headers supply no build-time hint. */ }
  }
  return {materials, lights, atlasHeight};
}

// A split display can submit across host turns only inside setAnimationLoop.
// Admit a synchronous module function, optionally called by a single local
// wrapper. Any additional caller (including a resize handler) keeps WebGL.
function ownsComposerFrame(ast, sourceNames) {
  if (ast.body.some(n => n.type.startsWith('Export'))) return false;
  const receivers = new Set(), frames = new Set(), uses = new Map(), reassigned = new Set();
  let constructed = false;
  const functions = new Set(ast.body.filter(n => n.type === 'FunctionDeclaration' && !n.async && !n.generator));
  const names = new Set([...functions].map(fn => fn.id.name));
  walk.fullAncestor(ast, (node, _, parents) => {
    const parent = parents.at(-2);
    const enclosing = () => parents.findLast(n => /Function/.test(n.type));
    const owner = id => receivers.add(id?.type === 'Identifier' &&
      !isIdentifierShadowedAtAncestors(id.name, parents.slice(1)) ? id.name : null);
    if (node.type === 'NewExpression') {
      const types = sourceNames(node.callee);
      if (types?.includes('WebGLRenderer')) {
        constructed = true;
        owner(parent.init === node ? parent.id : parent.right === node && parent.operator === '=' ? parent.left : null);
      }
      if (types?.includes('EffectComposer')) owner(node.arguments[0]);
    } else if (node.type === 'AssignmentExpression' && node.left.type === 'Identifier' &&
        !(node.right.type === 'NewExpression' && sourceNames(node.right.callee)?.includes('WebGLRenderer'))) {
      reassigned.add(node.left.name);
    } else if (node.type === 'MemberExpression') {
      const keys = sourceNames(node);
      if (keys?.includes('setViewport')) owner(node.object);
      const called = parent.type === 'CallExpression' && parent.callee === node;
      // RenderPass.clear is an option. Only a clear call can submit work.
      if (keys?.some(k => k === 'render' || k === 'setViewport' || (called && k === 'clear')))
        frames.add(called ? enclosing() : null);
    } else if (node.type === 'Identifier' && names.has(node.name) && parent.id !== node) {
      const call = parent.type === 'CallExpression' ? parent : null;
      const loop = call && call.arguments.length === 1 && call.arguments[0] === node &&
        call.callee.type === 'MemberExpression' && !call.callee.computed && call.callee.property.name === 'setAnimationLoop';
      if (loop) owner(call.callee.object);
      const ambiguous = uses.has(node.name) || isIdentifierShadowedAtAncestors(node.name, parents.slice(1));
      uses.set(node.name, ambiguous ? null : loop ? 'loop' : call?.callee === node ? enclosing() : null);
    }
  });
  const [renderer] = receivers;
  if (!constructed || frames.size !== 1 || receivers.size !== 1 || !renderer || reassigned.has(renderer)) return false;
  const [draw] = frames;
  const caller = functions.has(draw) && uses.get(draw.id.name);
  return caller === 'loop' || (functions.has(caller) && uses.get(caller.id.name) === 'loop');
}

/** True when an application (non-pinned-library) module reads GL-context state. */
export function readsGlContextState(graph, entryAbs, packageRootUrl, moduleSources, documentRoot, usage = {}) {
  const pinned = pinnedRendererBuilds(Object.values(graph.modules));
  const inline = new Map();
  let readsContext = false;
  let document;
  if (/\.html?$/.test(entryAbs)) {
    const entryUrl = pathToFileURL(entryAbs).href;
    const html = fs.readFileSync(entryAbs, "utf-8");
    const page = parseHtmlEntries(html, entryUrl, {documentRoot});
    // Only a lone module with no neighboring scripts or document lifecycle
    // observers can wait for a browser adapter before application startup.
    const scripts = [...htmlContextTags(html)].filter(tag => !tag.closing && tag.name === 'script' &&
      parseTagAttributes(tag.attributes).type?.toLowerCase() !== 'importmap');
    usage.singleEntry = scripts.length === 1 && page.moduleScripts.length === 1 &&
      !/\son\w+\s*=|\b(?:DOMContentLoaded|readystatechange|readyState)\b/i.test(html);
    document = {documentUrl: entryUrl, documentBaseUrl: page.baseUrl, documentRoot, packageRootUrl};
    for (const script of page.moduleScripts)
      if (script.inlineContent !== null) inline.set(script.id, script.inlineContent);
  }
  for (const id of Object.keys(graph.modules)) {
    if (!id.startsWith("file:") || pinned.has(id)) continue;
    // Pinned upstream addons are library code that receives the renderer
    // explicitly; their own GL-specific paths are guarded inside upstream.
    if (/\/upstream\/three\.js\/(examples\/jsm|src)\//.test(new URL(id).pathname)) continue;
    if (graph.modules[id].routing_facts?.readsCanvasImage) usage.canvasCapture = true;
    if (graph.modules[id].routing_facts?.usesVideoFrameTexture) usage.videoFrameTexture = true;
    let ast, source;
    try {
      source = moduleSources.read(id, {source: inline.get(id)}).code;
      if (/\b(?:DOMContentLoaded|readystatechange|readyState|onload|requestAdapter)\b|['"`]load['"`]/.test(source))
        usage.observesStartup = true;
      if (graph.modules[id].gpu_computation_transform)
        source = transformThreeGpuComputation(source, graph.modules[id].gpu_computation_transform);
      ast = acorn.parse(source, { ecmaVersion: "latest", sourceType: "module" });
    } catch {
      readsContext = true; // Unparseable application code cannot be cleared.
      continue;
    }
    // Include constant aliases and finite computed keys without executing
    // application code. Object patterns can also extract a method for later use.
    const classifyKey = createDynamicImportClassifier(ast);
    const propertyNames = node => {
      const property = node.property ?? node.key;
      if (!node.computed) return [property.name ?? property.value];
      const key = classifyKey(property);
      return key.classification === "literal" ? [key.specifier] : key.candidates;
    };
    // Integer picking attachments require native GL on the WebGL facade
    // (three_render_targets rejects integer storage with flipped rows).
    // Choose the owner before the application binds its canvas.
    const aliases = new Map();
    for (const statement of ast.body) if (statement.type === "ImportDeclaration") {
      for (const spec of statement.specifiers) if (spec.type === "ImportSpecifier")
        aliases.set(spec.local.name, spec.imported.name);
    }
    const sourceNames = node => node.type === "MemberExpression" ? propertyNames(node) :
      node.type === "Identifier" ? [aliases.get(node.name) ?? node.name] : [];
    // A same-named user constructor can return a shared object. Verify the
    // imported implementation, then exclude bindings below module scope.
    const pinnedConstructor = (node, ancestors, name, hash) =>
      node?.type === 'NewExpression' && !node.arguments.length && node.callee.type === 'Identifier' &&
      graph.modules[id].static_imports?.some(edge =>
        graph.modules[edge.resolved_id]?.content_hash === hash &&
        edge.imported_bindings.some(b => b.imported === name && b.local === node.callee.name)) &&
      !isIdentifierShadowedAtAncestors(node.callee.name, ancestors.slice(1));
    const freshRoom = (node, ancestors) => pinnedConstructor(node, ancestors, 'RoomEnvironment',
      'sha256:55f466192cc84298755a424c5e040345006b2ee1455589b3b54126c2ea4123f4');
    // The pinned Sky constructs its own box. Only admit a direct, top-level
    // capture before any live draw, with no escape of its geometry.
    function sharedSky(root, call, ancestors) {
      if (root?.type !== 'Identifier' || !call || call.arguments.length !== 1 ||
          ancestors.some(n => /Function|BlockStatement/.test(n.type))) return false;
      const declaration = ast.body.find(n => n.type === 'VariableDeclaration' && n.kind === 'const' &&
        n.declarations.some(d => d.id.name === root.name))?.declarations.find(d => d.id.name === root.name);
      const init = declaration?.init;
      if (!pinnedConstructor(init, ancestors, 'Sky',
          'sha256:34121b60a3bd9adc004a5a637f6135e9d2b72757eeb9e476ae1988fe2db6a9fb')) return false;
      let safe = true;
      walk.ancestor(ast, {
        Identifier(node, _, parents) {
          if (node.name !== root.name || node === root) return;
          const parent = parents.at(-2);
          if (parent.type === 'MemberExpression' && parent.object === node && !parent.computed &&
              ['scale', 'material'].includes(parent.property.name)) return;
          if (parent.type === 'CallExpression' && parent.callee.property?.name === 'add' &&
              parent.arguments.includes(node)) return;
          safe = false;
        },
        MemberExpression(node) {
          if (node.start < call.start && propertyNames(node)?.some(k => ['render','renderAsync','compile','compileAsync'].includes(k)))
            safe = false;
        }
      });
      return safe;
    }
    function privateCapture(root, ancestors) {
      if (freshRoom(root, ancestors)) return true;
      if (root?.type !== "Identifier") return false;
      const scope = ancestors.findLast(node => node.type === "BlockStatement" || node.type === "Program");
      if (!scope?.body.some(stmt => stmt.type === "VariableDeclaration" && stmt.kind === "const" &&
          stmt.declarations.some(d => d.id.name === root.name && freshRoom(d.init, ancestors)))) return false;
      // Count both the declaration and the capture. An alias, another use
      // or even an ambiguous shadowing declaration keeps the source route.
      let mentions = 0;
      walk.full(scope, node => { if (node.type === "Identifier" && node.name === root.name) mentions++; });
      return mentions === 2;
    }
    let viewport = false, composers = 0;
    walk.ancestor(ast, {
      NewExpression(node) {
        const constructors = sourceNames(node.callee);
        if (constructors?.includes('EffectComposer')) composers++;
        // Blending an ungraded shadow or overlay into the display buffer
        // differs from multiplying linear HDR and applying one final curve.
        const material = node.arguments[0];
        if (material?.type === "ObjectExpression" && constructors?.some(name => name.endsWith("Material"))) {
          let display = false, blend = false;
          for (const p of material.properties) {
            if (p.type !== "Property" || p.kind !== "init" || p.computed && p.key.type !== "Literal") continue;
            const key = p.key.name ?? p.key.value;
            if (key === "toneMapped" && p.value.type === "Literal" && p.value.value === false) display = true;
            if (key === "blending" && sourceNames(p.value)?.some(name =>
                ["MultiplyBlending", "SubtractiveBlending", "AdditiveBlending", "CustomBlending"].includes(name))) blend = true;
          }
          if (display && blend) usage.manualComposition = true;
        }
        if (!constructors?.some(name => name === "WebGLRenderTarget" || name === "RenderTarget")) return;
        const options = node.arguments[2];
        if (options?.type !== "ObjectExpression") return;
        for (const p of options.properties) {
          if (p.type !== "Property" || p.kind !== "init" || p.computed && p.key.type !== "Literal") continue;
          const key = p.key.name ?? p.key.value;
          if (key === "internalFormat" && p.value.type === "Literal" && typeof p.value.value === "string" &&
              /^(?:R|RG|RGB|RGBA)(?:8|16|32)U?I$/.test(p.value.value)) usage.integerTarget = true;
          if (key === "type" && sourceNames(p.value)?.some(name =>
              name === "IntType" || name === "UnsignedIntType")) usage.integerTarget = true;
          if (key === "format" && sourceNames(p.value)?.some(name =>
              ["RedIntegerFormat", "RGIntegerFormat", "RGBAIntegerFormat"].includes(name))) usage.integerTarget = true;
        }
      },
      ObjectPattern(node) {
        if (node.properties.some(p => p.type === "Property" && propertyNames(p)?.some(isCanvasCaptureMethod)))
          usage.canvasCapture = true;
      },
      MemberExpression(node, _state, ancestors) {
        const names = propertyNames(node);
        if (names?.some(isCanvasCaptureMethod)) usage.canvasCapture = true;
        // A WebGL copy can read the encoded drawing buffer. Keep that output
        // contract from construction, before any HDR scene has been submitted.
        if (names?.includes("copyFramebufferToTexture")) usage.framebufferCopy = true;
        if (names?.includes('setViewport')) viewport = true;
        if (names?.some(name => name === 'readRenderTargetPixels' || name === 'readRenderTargetPixelsAsync'))
          usage.imageReadback = true;
        const parent = ancestors.at(-2);
        // A capture root may also be drawn (for example a sky added to
        // the main scene). Only accept a fresh, private environment here.
        if (names?.some(name => name === "fromScene" || name === "fromSceneAsync")) {
          const root = parent?.type === "CallExpression" && parent.callee === node && parent.arguments[0];
          if (!privateCapture(root, ancestors) && !sharedSky(root, parent, ancestors)) usage.sharedCapture = true;
        }
        // A scene and its overlay can share a drawing buffer. Metering each
        // render/clear independently would expose the same pixels repeatedly.
        if (names?.some(name => name === "autoClear" || name === "autoClearColor") &&
            parent?.type === "AssignmentExpression" && parent.left === node &&
            !(parent.operator === "=" && parent.right.type === "Literal" && parent.right.value === true))
          usage.manualComposition = true;
        if (!names?.some(name => GL_CONTEXT_STATE.has(name))) return;
        // renderer.capabilities.<served field> describes this route, not a GL context.
        if (names.every(name => name === "capabilities") && parent?.type === "MemberExpression" && parent.object === node &&
            propertyNames(parent)?.every(name => SERVED_CAPABILITIES.has(name))) return;
        readsContext = true;
      },
    });
    // Later modules can still observe a native WebGPU canvas even when an
    // earlier context property has already ruled out WebGL substitution.
    if (readsContext) continue;
    if (composers || viewport) {
      usage.composerLoop = usage.composerLoop === undefined && composers > 1 && viewport &&
        ownsComposerFrame(ast, sourceNames) ? id : null;
      usage.composers = (usage.composers ?? 0) + composers;
      usage.viewport ||= viewport;
    }
    if (usage.materialSets && source.includes("Material") && usage.materialSets.length < 4) {
      const palette = materialPalette(ast, graph.modules[id], pinned, source, document);
      if (palette) usage.materialSets.push(palette);
    }
  }
  return readsContext;
}

const MONOLITHIC_THREE_BUILD_RE = /\/(?:upstream\/three\.js|node_modules\/three)\/build\/three\.(?:core|module|webgpu|tsl)(?:\.min)?\.js(?:[?#]|$)/;
// r186 PolyhedronGeometry and its subclasses generate flat or smooth
// normals internally. ExtrudeGeometry computes flat normals after extrusion.
const NORMAL_CONSTRUCTORS = ["PolyhedronGeometry", "DodecahedronGeometry", "IcosahedronGeometry",
  "OctahedronGeometry", "TetrahedronGeometry", "ExtrudeGeometry"];
const GEOMETRY_TRANSFORM_METHOD = /^(?:rotate[XYZ]|translate|scale|lookAt)$/;
const LIBRARY_KERNEL_TRIGGERS = [
  // Update helpers can receive the owner as an argument. The loop pass
  // checks the call shape and its runtime guard checks the actual owner.
  ["marchingCubes", /\b(?:MarchingCubes|addBall)\b/],
  ["geometryNormals", /\b(?:computeVertexNormals|normalizeNormals)\b/],
  ["geometryTangents", /\bcomputeTangents\b/],
  ["geometryBounds", /\bcomputeBoundingSphere\b/],
  ["geometryTransforms", /\b(?:applyMatrix[34]|applyNormalMatrix|transformDirection|applyQuaternion|BufferGeometryUtils|mergeGeometries)\b/],
  ["skeletonUpdates", /\b(?:Skeleton|SkinnedMesh|Bone|GLTFLoader|FBXLoader|ColladaLoader)\b/],
  ["skinnedBounds", /\bSkinnedMesh\b/],
  ["animationInterpolants", /\b(?:AnimationAction|AnimationMixer|clipAction|AnimationClip|(?:Number|Vector|Color|Quaternion)?KeyframeTrack|(?:Linear|Cubic|Bezier|QuaternionLinear)?Interpolant|GLTFLoader|FBXLoader|USDZLoader)\b/],
  ["animationActions", /\b(?:AnimationAction|AnimationMixer|clipAction)\b/],
  ["propertyMixers", /\b(?:AnimationMixer|PropertyMixer|KeyframeTrack|GLTFLoader|FBXLoader)\b/],
];

/**
 * Infer which pinned Three.js library Wasm kernel families are reachable from
 * non-monolithic application and addon modules, avoiding compiling multi-megabyte
 * unused geometry/skinning Wasm variants into small builds. All original JS
 * methods in Three.js remain intact regardless of whether a Wasm variant is emitted.
 */
export function inferReachableLibraryKernels(graph, entryAbs, moduleSources, documentRoot) {
  const enabled = new Set([
    "matrixMultiplication",
    "transformBatches",
    "quaternionFlat",
  ]);
  let constructedNormals = false, indirectTransforms = false, instanceTranslation = false;
  let boxScan = false, radiusScan = false, instanceMesh = false, rayScan = false;
  const inline = new Map();
  if (/\.html?$/.test(entryAbs)) {
    const entryUrl = pathToFileURL(entryAbs).href;
    for (const script of parseHtmlEntries(fs.readFileSync(entryAbs, "utf-8"), entryUrl, { documentRoot }).moduleScripts) {
      if (script.inlineContent !== null) inline.set(script.id, script.inlineContent);
    }
  }
  for (const id of Object.keys(graph.modules || {})) {
    const requested = numericRuntimeModules.kernelForUrl(id);
    if (requested) enabled.add(requested);
    // Update dispatch only runs at rewritten loop sites. The graph has
    // already run the emitter's matcher on each normalized source module.
    const mod = graph.modules[id];
    if (mod.analysis_complete === false || mod.update_candidates?.some(site => site.kind === "euler"))
      enabled.add("eulerUpdates");
    if (mod.analysis_complete === false) enabled.add("instancedMatrixUpdates");
    for (const site of mod.update_candidates ?? []) {
      if (site.kind !== "instanced-matrix") continue;
      if (site.mode === "translation") {
        instanceTranslation = true;
        if (site.writes?.some(field => field.endsWith(".instanceColor.array"))) enabled.add("instanceTint");
      } else enabled.add("instancedMatrixUpdates");
    }
    if (!id.startsWith("file:") || MONOLITHIC_THREE_BUILD_RE.test(id)) continue;
    let source = "";
    try {
      source = moduleSources.read(id, { source: inline.get(id) }).code;
    } catch {
      continue;
    }
    if (!instanceMesh && /\bInstancedMesh\b/.test(source)) instanceMesh = true;
    const control = hasOnlyControlVectorTransforms(graph.modules[id].content_hash);
    for (const [kernelName, pattern] of LIBRARY_KERNEL_TRIGGERS) {
      if (control && kernelName === "geometryTransforms") continue;
      if (!enabled.has(kernelName) && pattern.test(source)) {
        enabled.add(kernelName);
      }
    }
    // r186 BufferGeometry.center() scans the box and then translates the
    // attributes. XYZLoader documents this call even when the app never makes
    // it, so don't ship both families on the strength of a comment.
    const checkBounds = (!enabled.has("geometryBounds") || !enabled.has("geometryTransforms")) &&
      /\b(?:center|computeBoundingBox|setFromBufferAttribute|setFromObject|expandByObject|intersectObjects?|intersectsObject|intersectsFrustum)\b/.test(source);
    const checkNormals = !constructedNormals && !enabled.has("geometryNormals") && source.includes("new") &&
      NORMAL_CONSTRUCTORS.some(name => source.includes(name));
    const checkTransforms = !control && !indirectTransforms && !enabled.has("geometryTransforms") &&
      /[gG]eometry/.test(source) &&
      /\b(?:rotate[XYZ]|translate|scale|lookAt)\b/.test(source);
    const checkPicking = !rayScan && /\bintersectObjects?\b/.test(source);
    if (!checkBounds && !checkNormals && !checkTransforms && !checkPicking) continue;
    let ast;
    try { ast = acorn.parse(source, { ecmaVersion: "latest", sourceType: "module" }); }
    catch { continue; }
    const constructors = new Map(), namespaces = new Set();
    if (checkNormals || checkTransforms) for (const node of ast.body) {
      if (node.type !== "ImportDeclaration") continue;
      const specifier = node.source.value;
      if (specifier !== "three" && specifier !== "three/webgpu" &&
          !graph.modules[id].static_imports?.some(edge => edge.specifier === specifier &&
            MONOLITHIC_THREE_BUILD_RE.test(edge.resolved_id))) continue;
      for (const spec of node.specifiers) {
        if (spec.type === "ImportNamespaceSpecifier") namespaces.add(spec.local.name);
        if (spec.imported?.name?.endsWith("Geometry")) constructors.set(spec.local.name, spec.imported.name);
      }
    }
    const member = node => node.computed ? node.property.value : node.property.name;
    const geometryNames = new Set(), geometries = new WeakSet();
    walk.simple(ast, {
      NewExpression(node) {
        const {callee} = node;
        const name = callee.type === "Identifier" ? constructors.get(callee.name) :
          callee.type === "MemberExpression" && namespaces.has(callee.object.name) ? member(callee) : null;
        if (NORMAL_CONSTRUCTORS.includes(name)) constructedNormals = true;
        if (typeof name === "string" && name.endsWith("Geometry")) geometries.add(node);
      },
      VariableDeclarator({id, init}) {
        if (id.type === "Identifier" && geometries.has(init)) geometryNames.add(id.name);
      },
      MemberExpression(node) {
        // Preserve discovery when the public method is passed to a helper.
        if (member(node) === "computeBoundingBox") boxScan = true;
      },
      CallExpression({callee, arguments: args}) {
        if (callee.type !== "MemberExpression") return;
        const method = member(callee), owner = callee.object;
        // Object3D and canvas APIs share these names. Only select a bulk
        // attribute transform for a geometry construction or .geometry.
        if (checkTransforms && GEOMETRY_TRANSFORM_METHOD.test(method) &&
            (geometries.has(owner) || geometryNames.has(owner.name) ||
              (owner.type === "MemberExpression" && member(owner) === "geometry"))) {
          indirectTransforms = true;
        }
        if (method === "setFromBufferAttribute" || method === "setFromObject" || method === "expandByObject") boxScan = true;
        // r186 frustum and ray tests lazily populate missing geometry spheres.
        if (method === "intersectObject" || method === "intersectObjects") rayScan = radiusScan = true;
        if (method === "intersectsObject" || method === "intersectsFrustum") radiusScan = true;
        if (method === "center" && !args.length) {
          boxScan = true;
          enabled.add("geometryTransforms");
        }
      },
    });
  }
  // A direct request in ANY module, including an adapter import, wins.
  // Translation has its own site kernel. It needs the mesh and scratch
  // identities but never dispatches the base matrix multiply kernel.
  if (instanceTranslation && !enabled.has("instancedMatrixUpdates")) {
    enabled.add("instancedMatrixUpdates");
    enabled.add("instanceTranslationOnly");
  }
  // All instance updates consume Euler witnesses, independently of whether
  // an Object3D rotation loop actually calls the Euler arithmetic.
  if (enabled.has("instancedMatrixUpdates") && !enabled.has("eulerUpdates")) {
    enabled.add("eulerUpdates");
    enabled.add("eulerWitnessesOnly");
  }
  if ((boxScan || radiusScan) && !enabled.has("geometryBounds")) {
    enabled.add("geometryBounds");
    enabled.add(radiusScan ? "ordinaryRadiusOnly" : "boxBoundsOnly");
  }
  // InstancedMesh.raycast and Frustum.intersectsObject both populate a
  // missing instance sphere, even without an explicit computeBoundingSphere.
  if (instanceMesh && enabled.has("geometryBounds") && !enabled.has("boxBoundsOnly")) {
    enabled.add("instanceBounds");
    if (rayScan) enabled.add("instanceRaycast");
  }
  if (constructedNormals && !enabled.has("geometryNormals")) {
    enabled.add("geometryNormals");
    enabled.add("constructorNormalsOnly");
  }
  if (indirectTransforms && !enabled.has("geometryTransforms")) {
    enabled.add("geometryTransforms");
    enabled.add("indirectTransformsOnly");
  }
  return enabled;
}
