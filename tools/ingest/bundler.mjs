/**
 * Rollup integration for FrankenThreeD module ingestion (f3d-04).
 * Provides a Rollup plugin backed by our W3C import-map resolver,
 * enabling real Rollup bundle creation and round-trip re-emission.
 */

import { createHash } from "node:crypto";
import { deflateRawSync } from "node:zlib";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { tokenizer } from "acorn";
import * as walk from "acorn-walk";
import { rollup } from "rollup";

import { analyzeModuleAst, createDynamicImportClassifier, classifyImportType, moduleUrlAsset, parseModuleSource } from "./ast_analyzer.mjs";
import { verifiedInspectorExtensionImports } from "./inspector_extension_imports.mjs";
import { adaptInspectorReadback, adaptLightProbeGridBake, LIGHT_PROBE_GRID, pinnedClusteredLighting } from "./renderer_consumer_contracts.mjs";
import { htmlContextTags, parseHtmlEntries, parseTagAttributes } from "./html_parser.mjs";
import { normalizeDocumentRoot, resolveDocumentUrl, documentRelativePath, isRootRelativeDocumentUrl } from "./document_urls.mjs";
import { numericKernelRollupPlugin } from "./numeric_rollup.mjs";
import { marchingCubesRollupPlugin } from "./marching_cubes_rollup.mjs";
import { resolveModuleSpecifier, urlToFilePath } from "./resolver.mjs";
import { moduleWorkerRollupPlugin, findWorkerUrlOperands, findNodeWorkerUrlOperands, workerNumericReport } from "./module_workers.mjs";
import { moduleSourcesFor } from "./module_sources.mjs";
import { createImportedStringResolver } from "./module_string_constants.mjs";
import { commonjsEntry, commonjsPlugins, commonjsSourceUrl, commonjsJsonSourceUrl, commonjsFormat, commonjsError } from "./commonjs_modules.mjs";
import { transformThreePostProcessing } from "./postprocessing_contracts.mjs";
import { transformThreeGpuComputation } from "./gpu_computation_contracts.mjs";
import { analyzeDocumentFetch, collectDocumentFetchAssets } from "./document_fetch_assets.mjs";
import { analyzeDocumentMedia } from "./document_media_assets.mjs";
import { analyzeDocumentFonts } from "./document_font_assets.mjs";
import { analyzeDocumentStylesheets } from "./document_stylesheet_assets.mjs";
import { gltfAssetUris } from "./pack_gltf.mjs";
import { cssResources } from "./css_resources.mjs";
import { createCoreLoaderBuildCheck, FFLATE_SHA256, isPinnedRendererSource } from "./pinned_renderer_builds.mjs";
import { createSurfaceBackdrop, surfaceLightingEdits } from "./visual_preset.mjs";
import { PASS_CONTACT_WGSL } from "./animation_output.mjs";
import { collectThreeLoaderAssets, createThreeLoaderDiscovery } from "./three_loader_assets.mjs";
import { prepareUsdAssetUris } from "./pack_usd.mjs";
import {
  LOADER_RESOURCES_IMPORT, LOADER_RESOURCES_FILE,
  threeLoaderResourceEdits, createThreeLoaderResourceModule,
} from "./three_loader_resources.mjs";

/**
 * Resolves the directory of a module on disk given its Rollup module ID.
 * Handles file:// URLs, absolute OS paths, inline HTML module IDs, and query/fragment suffixes.
 * @param {string} id
 * @param {string} [fallbackBaseUrl]
 * @returns {string}
 */
function getModuleDir(id, fallbackBaseUrl) {
  for (const value of [id, fallbackBaseUrl]) {
    if (!value) continue;
    // An inline module inherits the document base, which can already be a
    // directory. fileURLToPath drops search and hash but keeps its final slash.
    const local = value.startsWith("file://") ? urlToFilePath(value) : value.split(/[?#]/, 1)[0];
    if (path.isAbsolute(local)) {
      return local.endsWith(path.sep) || local.endsWith("/") ? local : path.dirname(local);
    }
  }
  return process.cwd();
}

/**
 * Checks whether a specifier is a relative local file path.
 * @param {string} url
 * @returns {boolean}
 */
function isRelativeUrl(url) {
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

/**
 * Checks whether a URL is an external runtime route (http:, https:, or data:).
 * @param {string} url
 * @returns {boolean}
 */
function isExternalUrl(url) {
  if (!url || typeof url !== "string") return false;
  try {
    const protocol = new URL(url, "file:///").protocol;
    return protocol === "http:" || protocol === "https:" || protocol === "data:" || protocol === "node:";
  } catch {
    return false;
  }
}

// A trusted compiler transform may change a pinned module while leaving its
// loader's complete lexical owner intact. Retain the existing whole-source pin
// and anchor approved hooks to that owner, never to stale module offsets.
function loaderHookAnchors(source, ast, id, packageRootUrl) {
  const edits = threeLoaderResourceEdits(source, ast, id, packageRootUrl, {readAsset: fs.readFileSync}), anchors = [];
  for (const edit of edits) {
    if (edit.type === 'insert' && edit.pos === 0) { anchors.push({edit}); continue; }
    const owner = ast.body.find(node => node.start <= edit.pos && node.end >= edit.end);
    if (!owner || edit.type !== 'replace') return [];
    anchors.push({edit, type: owner.type, source: source.slice(owner.start, owner.end),
      start: edit.pos - owner.start, end: edit.end - owner.start});
  }
  return anchors;
}

function relocateLoaderHooks(source, ast, anchors) {
  const edits = [];
  for (const anchor of anchors) {
    if (anchor.source === undefined) { edits.push(anchor.edit); continue; }
    const owners = ast.body.filter(node => node.type === anchor.type &&
      source.slice(node.start, node.end) === anchor.source);
    if (owners.length !== 1) return [];
    edits.push({...anchor.edit, pos: owners[0].start + anchor.start, end: owners[0].start + anchor.end});
  }
  return edits;
}

// Only the production bundle pipeline can attest a compiler's before/after
// pair. The exported resolver must not treat a caller-supplied Map as a pin.
const compilerResourceSnapshots = new WeakSet();

/**
 * Creates a Rollup plugin utilizing FrankenThreeD's W3C import-map resolver,
 * static module asset emission (new URL(..., import.meta.url)), and executable
 * finite dynamic import chunk emission (import(flag ? './a.js' : './b.js')).
 * @param {Object} options
 * @param {{ imports?: Record<string, string | null>, scopes?: Record<string, Record<string, string | null>> }} [options.importMap]
 * @param {string} options.mapBaseUrl
 * @param {Map<string, string>} [options.inlineModules]
 * @param {Map<string, string>} [options.retainedModuleUrls] - Exact source URLs mapped to copied output URLs
 * @param {boolean} [options.preserveRandom] - Keep random draws during application tree shaking
 * @param {string} [options.packageRootUrl]
 * @param {string} [options.documentUrl] - HTML document owning relative loader URLs
 * @returns {import('rollup').Plugin}
 */
const INGEST_RUNTIME_PREFIX = new URL("./", import.meta.url).href;
const COMPAT_RUNTIME_PREFIX = new URL("../compat/", import.meta.url).href;

export function f3dRollupPlugin(options = {}) {
  const documentRoot = normalizeDocumentRoot(options.documentRoot);
  const moduleSources = moduleSourcesFor(options);
  const target = moduleSources.target ?? 'browser';
  const importMap = options.importMap || { imports: {}, scopes: {} };
  const mapBaseUrl = options.mapBaseUrl;
  const inlineModules = options.inlineModules || new Map();
  const retainedModuleUrls = options.retainedModuleUrls || new Map();
  const resourceSnapshots = compilerResourceSnapshots.has(options._resourceSourceSnapshots)
    ? options._resourceSourceSnapshots : null;
  const importedStrings = createImportedStringResolver({
    readModule: url => url.startsWith('file:') && !['.json', '.css'].includes(path.extname(urlToFilePath(url)).toLowerCase()) &&
      commonjsFormat(url, moduleSources) === 'module' ? moduleSources.read(url).code : null,
    resolveModule: (specifier, from) => resolveModuleSpecifier(specifier, inlineModules.has(from) ? mapBaseUrl : from, importMap, {
      target, mapBaseUrl, documentRoot, _moduleSources: moduleSources, packageRootUrl: options.packageRootUrl,
    }),
  });
  const ownsInstalledLoaders = createCoreLoaderBuildCheck(
    id => moduleSources.read(id).contentHash,
    (id, specifier) => resolveModuleSpecifier(specifier, id, importMap, {
      target, mapBaseUrl, documentRoot, packageRootUrl: options.packageRootUrl, _moduleSources: moduleSources,
    }),
  );
  const emittedAssetsByPath = new Map();
  const emittedChunksByUrl = new Map();
  const emittedJsonByUrl = new Map();
  const emittedJsonTargets = new Set();
  const emittedCssByUrl = new Map();
  const emittedCssTargets = new Set();
  const emittedCssAssets = new Map();
  const dynamicChunkRefIds = new Set();
  const moduleAssetRefIds = new Set();
  const documentAssets = new Map();
  let occlusionTable = null;
  const dracoModules = new Set();
  const randomKeys = new Map();
  const rootedModuleAssets = new Map();
  const documentResourceURLs = new Map();
  const loaderDiscovery = options._loaderDiscovery ?? createThreeLoaderDiscovery();
  let entryDiscovery, opaqueImport = false;
  const documentFetchSites = [];
  const documentMediaSites = [];
  const documentFontSites = [];
  const documentStylesheetSites = [];
  let loaderResourceCalls = false, usdImages = false, codecWorkers = false;

  function discoverDocumentResources(context, code, id, referrerUrl, ast = null) {
    if (!options.documentUrl) return;
    if (!ast) {
      try { ast = context.parse(code); } catch { return; }
    }
    if (code.includes("fetch"))
      documentFetchSites.push(...analyzeDocumentFetch(ast, {resolveImportedString: importedStrings(referrerUrl)}).sites);
    if (/Image|Audio|createElement/.test(code))
      documentMediaSites.push(...analyzeDocumentMedia(ast, {resolveImportedString: importedStrings(referrerUrl)}).sites);
    if (code.includes("FontFace"))
      documentFontSites.push(...analyzeDocumentFonts(ast, {resolveImportedString: importedStrings(referrerUrl)}).sites);
    if (code.includes("CSSStyleSheet"))
      documentStylesheetSites.push(...analyzeDocumentStylesheets(ast, {
        resolveImportedString: importedStrings(referrerUrl), documentBaseUrl: mapBaseUrl,
      }).sites);
    // The compiler-owned facade forwards the pinned namespace to its known
    // renderer factory; it contains no application loader calls or escapes.
    if (!id.startsWith(ROUTED_RENDERER_PREFIX) && (code.includes("load") || code.includes("LoadingManager") || code.includes("import") ||
        ast.body.some(node => node.type === "ImportDeclaration" &&
          node.specifiers.some(specifier => specifier.type === "ImportNamespaceSpecifier") ||
          ["ExportNamedDeclaration", "ExportAllDeclaration"].includes(node.type) && node.source))) {
      const discover = (unconsumedEntry = false) => loaderDiscovery.add(ast, {
        unconsumedEntry,
        // Multi-file HTML still resolves authored loader URLs over HTTP.
        // Only a closed single-file pack needs to rule out live Inspector extensions.
        networkedHtml: !options.prepareStandaloneLoaders || options.networkedImports,
        ownsInstalledLoaders, moduleUrl: id, source: code, resolveImportedString: importedStrings(referrerUrl),
        resolveModule: (specifier) => resolveModuleSpecifier(specifier, referrerUrl, importMap, {
          target, mapBaseUrl, documentRoot, packageRootUrl: options.packageRootUrl, _moduleSources: moduleSources,
        }),
        packageRootUrl: options.packageRootUrl,
      });
      // The browser discards a module script's exports. Wait for Rollup's
      // complete importer graph before treating its namespace as unobserved.
      if (id === options.soleModuleScript && ast.body.some(node =>
          node.type === "ImportDeclaration" && node.specifiers.some(s => s.type === "ImportNamespaceSpecifier")))
        entryDiscovery = discover;
      else discover();
    }
  }

  function emitJsonModule(context, url) {
    if (emittedJsonByUrl.has(url)) return emittedJsonByUrl.get(url);
    const filename = urlToFilePath(url), source = fs.readFileSync(filename);
    // Distinct URLs must never share a JSON module instance merely because
    // their bytes match. Keep raw bytes, including BOM/duplicate keys/-0 and
    // malformed lazy input, for the host's native JSON parsing and errors.
    const hash = createHash("sha256").update(url).update("\0").update(source).digest("hex");
    // Preserve the source extension/MIME boundary: `type: 'json'` must not
    // relabel JavaScript (or another resource type) into a valid JSON import.
    const fileName = `assets/f3d-json-${hash}${path.extname(filename)}`;
    context.emitFile({type: "asset", fileName, source, originalFileName: filename});
    const target = "./" + fileName.split("/").map(encodeURIComponent).join("/");
    emittedJsonByUrl.set(url, target);
    emittedJsonTargets.add(target);
    return target;
  }

  function emitCssModule(context, url, processCss = true) {
    const identity = JSON.stringify([url, processCss]);
    if (emittedCssByUrl.has(identity)) return emittedCssByUrl.get(identity);
    const filename = urlToFilePath(url), original = fs.readFileSync(filename);
    let source = original;
    // Keep a MIME mismatch native: type:'css' cannot turn a .js/.json resource
    // into a stylesheet. Correct CSS modules retain browser parsing, adoption,
    // mutable sheet identity, and ignored @import rules. A known non-CSS goal
    // fails before stylesheet parsing, so its assets must not be traversed.
    if (processCss && path.extname(filename).toLowerCase() === '.css') {
      const css = original.toString('utf8'), replacements = [];
      for (const resource of cssResources(css, {ignoreImports: true})) {
        if (!isRelativeUrl(resource.url) && !(documentRoot && isRootRelativeDocumentUrl(resource.url))) continue;
        const assetUrl = resolveDocumentUrl(resource.url, url, documentRoot);
        if (!assetUrl.startsWith('file:')) continue;
        let target = emittedCssAssets.get(assetUrl);
        if (!target) {
          const assetPath = urlToFilePath(assetUrl), bytes = fs.readFileSync(assetPath);
          const hash = createHash('sha256').update(assetUrl).update('\0').update(bytes).digest('hex');
          const fileName = `assets/f3d-css-resource-${hash}${path.extname(assetPath)}`;
          context.emitFile({type: 'asset', fileName, source: bytes, originalFileName: assetPath});
          const parsed = new URL(assetUrl);
          target = './' + encodeURIComponent(path.posix.basename(fileName)) + parsed.search + parsed.hash;
          emittedCssAssets.set(assetUrl, target);
        }
        replacements.push({...resource, value: resource.kind === 'image-set'
          ? JSON.stringify(target) : `url(${JSON.stringify(target)})`});
      }
      let output = css;
      for (const {start, end, value} of replacements.reverse()) output = output.slice(0, start) + value + output.slice(end);
      if (replacements.length) source = Buffer.from(output);
    }
    // Rollup keys external modules by ID, without the native module goal. Keep
    // conflicting static goals separate even when their resource bytes match.
    const hash = createHash('sha256').update(identity).update('\0').update(source).digest('hex');
    const fileName = `assets/f3d-css-${hash}${path.extname(filename)}`;
    const target = './' + fileName.split('/').map(encodeURIComponent).join('/');
    if (!emittedCssTargets.has(target)) context.emitFile({type: 'asset', fileName, source, originalFileName: filename});
    emittedCssByUrl.set(identity, target);
    emittedCssTargets.add(target);
    return target;
  }

  function emitModuleAsset(context, assetPath) {
    if (emittedAssetsByPath.has(assetPath)) return emittedAssetsByPath.get(assetPath);
    const source = fs.readFileSync(assetPath);
    const extension = path.extname(assetPath).toLowerCase();
    if (extension !== ".gltf" && extension !== ".glb") {
      const refId = context.emitFile({
        type: "asset", name: path.basename(assetPath), source, originalFileName: assetPath,
        ...(assetPath === options.rustCoreBinaryPath ? {fileName: RUST_CORE_BINARY} : {}),
      });
      emittedAssetsByPath.set(assetPath, refId);
      moduleAssetRefIds.add(refId);
      return refId;
    }

    // A model's resource base is its URL, not the importing module's URL. Keep
    // the model and local sidecars in one directory tree so original URI strings,
    // query/fragment suffixes and GLB binary chunks remain byte-identical.
    const resources = new Map([[assetPath, source]]);
    const fail = (code, message) => context.error({
      code, message: `${message} (model ${JSON.stringify(assetPath)})`,
    });
    for (const uri of gltfAssetUris(source, extension === ".glb", fail)) {
      // Rooted sidecars retain their origin-relative URL inside the original
      // model bytes, so they must be emitted at the declared document root.
      const rooted = documentRoot && isRootRelativeDocumentUrl(uri);
      if (!isRelativeUrl(uri) && !rooted) continue;
      let dependency;
      try { dependency = fileURLToPath(resolveDocumentUrl(uri, pathToFileURL(assetPath), documentRoot)); }
      catch (error) {
        if (error.code?.startsWith("F3D_DOCUMENT_")) throw error;
        fail("GLTF_RESOURCE_URL", `Invalid local glTF resource URI ${JSON.stringify(uri)}`);
      }
      if (!rooted && resources.has(dependency)) continue;
      let content;
      try {
        if (!fs.statSync(dependency).isFile()) throw new Error("not a regular file");
        content = fs.readFileSync(dependency);
      } catch (error) {
        fail("GLTF_RESOURCE_MISSING", `Cannot read glTF resource ${JSON.stringify(uri)}: ${error.message}`);
      }
      if (rooted) rootedModuleAssets.set(documentRelativePath(dependency, documentRoot), {
        source: content, originalFileName: dependency,
      });
      else resources.set(dependency, content);
    }

    let resourceRoot = path.dirname(assetPath);
    for (const filename of resources.keys()) {
      for (;;) {
        const relative = path.relative(resourceRoot, filename);
        if (relative !== ".." && !relative.startsWith(".." + path.sep) && !path.isAbsolute(relative)) break;
        const parent = path.dirname(resourceRoot);
        if (parent === resourceRoot) fail("GLTF_RESOURCE_ROOT", "Model resources have no common local root");
        resourceRoot = parent;
      }
    }
    const localName = (filename) => path.relative(resourceRoot, filename).split(path.sep).join("/");
    const ordered = [...resources].sort(([a], [b]) => localName(a) < localName(b) ? -1 : localName(a) > localName(b) ? 1 : 0);
    // Include logical location and relative dependencies, so identically named models
    // do not collide and a changed image/buffer invalidates the model URL too.
    const hash = createHash("sha256");
    hash.update(path.relative(getModuleDir(mapBaseUrl ?? assetPath), assetPath).split(path.sep).join("/"));
    for (const [filename, bytes] of ordered) {
      hash.update("\0" + localName(filename) + "\0" + bytes.length + "\0");
      hash.update(bytes);
    }
    const directory = `assets/gltf-${hash.digest("hex").slice(0, 24)}/`;
    let modelRefId;
    for (const [filename, bytes] of ordered) {
      const refId = context.emitFile({
        type: "asset", fileName: directory + localName(filename), source: bytes, originalFileName: filename,
      });
      if (filename === assetPath) modelRefId = refId;
    }
    emittedAssetsByPath.set(assetPath, modelRefId);
    moduleAssetRefIds.add(modelRefId);
    return modelRefId;
  }

  return {
    name: "f3d-ingest-resolver",

    resolveDynamicImport(specifier) {
      if (typeof specifier !== "string") opaqueImport = true;
      return null;
    },

    moduleParsed({id, meta}) {
      if (meta?.f3dDracoOcclusion) dracoModules.add(id);
      // An extension can read any export, including exports unused by the
      // initial page. Publish the real module's complete namespace lazily.
      const peer = options.publicPeers?.get(id);
      if (peer) this.emitFile({type: "chunk", id, fileName: peer.fileName, preserveSignature: "strict"});
    },

    // Close the loader's asset graph before Rollup hashes the chunks so a
    // changed model also changes the embedded private occlusion table.
    async renderStart() {
      if (entryDiscovery) {
        const info = this.getModuleInfo(options.soleModuleScript);
        entryDiscovery(info?.isEntry && !opaqueImport && !info.importers.length && !info.dynamicImporters.length);
        entryDiscovery = undefined;
      }
      for (const { requests, id } of loaderDiscovery.entries()) {
        const usdAssetUris = await prepareUsdAssetUris(requests, {
          packageRootUrl: options.packageRootUrl, strict: options.prepareStandaloneLoaders === true,
        });
        for (const [fileName, asset] of collectThreeLoaderAssets(requests, {
          usdAssetUris,
          documentUrl: options.documentUrl,
          documentBaseUrl: mapBaseUrl,
          documentRoot,
          onResource: (filename, url) => {
            const root = documentRoot ? pathToFileURL(documentRoot + path.sep).href : new URL("./", options.documentUrl).href;
            if (!documentResourceURLs.has(filename)) documentResourceURLs.set(filename, new Set());
            documentResourceURLs.get(filename).add(url.slice(root.length));
          },
          fail: (code, message) => this.error({ code, message: `${message} (loader in ${JSON.stringify(id)})` }),
        })) documentAssets.set(fileName, asset);
      }
      if (dracoModules.size && documentAssets.size) {
        const {prepareDracoOcclusion} = await import("./draco_occlusion_build.mjs");
        const table = await prepareDracoOcclusion(documentAssets);
        if (Object.keys(table).length) occlusionTable = JSON.stringify(table);
      }
    },

    resolveImportMeta(property, {moduleId}) {
      // Remove only the synthetic callee. Its parentheses keep the original
      // key expression grouped. Rollup treats an empty string as no override.
      if (property && randomKeys.get(moduleId) === property) return " ";
      return property === "f3dDracoOcclusion" && dracoModules.has(moduleId) ? occlusionTable ?? "null" : null;
    },

    async generateBundle(_outputOptions, bundle) {
      loaderDiscovery.markEmitted();
      const resources = new Map(documentAssets);
      for (const [name, asset] of rootedModuleAssets) {
        if (resources.has(name) && !Buffer.from(resources.get(name).source).equals(asset.source))
          this.error(`Rooted model bytes disagree with document resource ${JSON.stringify(name)}`);
        resources.set(name, asset);
      }
      if (options.documentUrl) for (const [name, asset] of collectDocumentFetchAssets([
        ...documentFetchSites, ...documentMediaSites, ...documentFontSites, ...documentStylesheetSites,
      ], {
        documentUrl: options.documentUrl, documentBaseUrl: mapBaseUrl, documentRoot,
      })) {
        if (resources.has(name) && !Buffer.from(resources.get(name).source).equals(asset.source))
          this.error(`Document bytes disagree with loader resource ${JSON.stringify(name)}`);
        resources.set(name, asset);
      }
      for (const [fileName, asset] of resources) {
        if (options.documentUrl && fileName === (documentRoot
          ? documentRelativePath(options.documentUrl, documentRoot) : path.basename(fileURLToPath(options.documentUrl)))) {
          this.error(`Document resource ${JSON.stringify(fileName)} collides with the emitted HTML entry`);
        }
        const existing = bundle[fileName];
        if (existing) {
          if (existing.type === "asset" && Buffer.from(existing.source).equals(asset.source)) continue;
          this.error(`Document resource ${JSON.stringify(fileName)} collides with an emitted bundle file`);
        }
        this.emitFile({ type: "asset", fileName, ...asset });
      }
      if (loaderResourceCalls) {
        if (bundle[LOADER_RESOURCES_FILE] || documentAssets.has(LOADER_RESOURCES_FILE))
          this.error("Embedded loader resolver collides with an emitted application resource");
        this.emitFile({ type: "asset", fileName: LOADER_RESOURCES_FILE,
          source: createThreeLoaderResourceModule(documentAssets, { logicalURLs: documentResourceURLs, usdImages, codecWorkers,
            documentPath: documentRoot ? documentRelativePath(options.documentUrl, documentRoot) : null }) });
      }
    },

    resolveFileUrl({ referenceId, relativePath }) {
      if (moduleAssetRefIds.has(referenceId)) {
        // Explicit filenames preserve decoded source names, including literal
        // spaces, percent signs, '?' and '#'; encode each path segment as a URL.
        const url = relativePath.split("/").map(encodeURIComponent).join("/");
        // Keep the original URL constructor and base. Relative string targets
        // also let standalone packing close emitted finite selector dispatches.
        return JSON.stringify(url);
      }
      if (dynamicChunkRefIds.has(referenceId)) {
        const rel =
          relativePath.startsWith("./") || relativePath.startsWith("../")
            ? relativePath
            : `./${relativePath}`;
        return JSON.stringify(rel);
      }
      return null;
    },

    resolveId(source, importer, {attributes = {}} = {}) {
      if (emittedJsonTargets.has(source) || emittedCssTargets.has(source)) return {id: source, external: true, attributes};
      // The require boundary already selected and validated this exact JSON
      // URL. Reapplying browser/import-map replacements could select a second
      // file and break its shared identity with an ordinary ESM import.
      const requiredJson = commonjsJsonSourceUrl(importer);
      if (requiredJson === source)
        return {id: emitJsonModule(this, requiredJson), external: true, attributes};
      if (source === LOADER_RESOURCES_IMPORT && options.prepareStandaloneLoaders)
        return { id: "./" + LOADER_RESOURCES_FILE, external: true, moduleSideEffects: false };
      if (inlineModules.has(source)) {
        return source;
      }

      const referrerUrl = inlineModules.has(importer) ? mapBaseUrl : importer
        ? importer.startsWith("file://")
          ? importer
          : pathToFileURL(path.resolve(importer)).href
        : mapBaseUrl;

      const resolvedUrl = resolveModuleSpecifier(source, referrerUrl, importMap, {
        target,
        mapBaseUrl,
        documentRoot,
        _moduleSources: moduleSources,
        allowCommonJS: options.commonJS === true,
        packageRootUrl: options.packageRootUrl,
      });
      if (importer && retainedModuleUrls.has(resolvedUrl)) {
        // Both retained imports and bundled imports must reach the same browser module.
        // These URLs keep their query/fragment identity and are relative to output chunks.
        const cssResource = path.extname(urlToFilePath(resolvedUrl)).toLowerCase() === '.css';
        if (attributes.type === 'css' && !cssResource)
          return {id: emitCssModule(this, resolvedUrl), external: true, attributes};
        if (cssResource && attributes.type !== 'css')
          return {id: emitCssModule(this, resolvedUrl, false), external: true, attributes};
        return { id: retainedModuleUrls.get(resolvedUrl), external: true };
      }
      if (isExternalUrl(resolvedUrl)) {
        return { id: resolvedUrl, external: true };
      }
      if (importer && attributes.type === "css")
        return {id: emitCssModule(this, resolvedUrl), external: true, attributes};
      if (importer && (attributes.type === "json" || path.extname(urlToFilePath(resolvedUrl)).toLowerCase() === ".json")) {
        // Untyped .json imports also stay native so missing/invalid attributes
        // cannot accidentally become a successful JavaScript module import.
        return {id: emitJsonModule(this, resolvedUrl), external: true, attributes};
      }
      if (importer && path.extname(urlToFilePath(resolvedUrl)).toLowerCase() === ".css")
        return {id: emitCssModule(this, resolvedUrl, false), external: true, attributes};
      return options.commonJS ? commonjsEntry(resolvedUrl, moduleSources) : resolvedUrl;
    },

    load(id) {
      if (inlineModules.has(id)) {
        const source = moduleSources.read(id, {source: inlineModules.get(id)}).code;
        if (commonjsFormat(id, moduleSources, {inline: true}) !== 'module')
          throw commonjsError('MIXED_MODULE', 'Inline ESM with free CommonJS bindings needs a project frontend', id);
        return source;
      }

      if (id.startsWith("file://")) {
        const source = moduleSources.read(id).code;
        if (retainedModuleUrls.has(id)) {
          // Rollup entry points cannot be external. Forward an HTML entry to its
          // retained module without evaluating a second copy of its body.
          const hasDefault = this.parse(source).body.some(
            (node) =>
              node.type === "ExportDefaultDeclaration" ||
              (node.type === "ExportAllDeclaration" &&
                (node.exported?.name ?? node.exported?.value) === "default") ||
              (node.type === "ExportNamedDeclaration" &&
                node.specifiers.some(
                  (spec) => (spec.exported.name ?? spec.exported.value) === "default",
                )),
          );
          return (
            `export * from ${JSON.stringify(id)};\n` +
            (hasDefault ? `export { default } from ${JSON.stringify(id)};\n` : "")
          );
        }
        return source;
      }

      return null;
    },

    transform(code, id) {
      if (!code || typeof code !== "string") return null;

      // FrankenThreeD's own injected renderer/runtime modules (never user entries
      // or test fixtures) do not contain authored document/loader/URL-asset calls
      // to rewrite; skipping redundant Acorn AST reparsing avoids multi-second
      // overhead on every routed application build.
      if (
        (id === RUST_CORE_LOADER_ID || id.startsWith(INGEST_RUNTIME_PREFIX) || id.startsWith(COMPAT_RUNTIME_PREFIX) ||
          id.startsWith(ROUTED_RENDERER_PREFIX)) &&
        !inlineModules.has(id) &&
        !options.entryUrls?.has(id) &&
        !id.includes(".test.") &&
        !id.includes("_test_") &&
        !resourceSnapshots?.has(id)
      ) {
        return null;
      }

      const moduleDir = getModuleDir(id, mapBaseUrl);
      const referrerUrl = inlineModules.has(id) ? mapBaseUrl : id.startsWith("file://")
        ? id
        : path.isAbsolute(id)
          ? pathToFileURL(id).href
          : mapBaseUrl;

      // Trusted compiler instrumentation can wrap source arrays with private
      // witnesses. Discover resources from its exact input so those wrappers
      // cannot erase fresh-array/escape proofs. This analysis emits no edits:
      // every source-span rewrite below still belongs to the current code.
      const resourceWitness = resourceSnapshots?.get(id);
      const resourceSource = resourceWitness?.after === code ? resourceWitness : undefined;
      if (resourceWitness !== undefined) resourceSnapshots.delete(id);
      let loaderHooks = [];
      if (resourceSource !== undefined && options.documentUrl) {
        // Release this AST before parsing the instrumented module below. Large
        // linked sources need only the small unchanged owner anchors afterward.
        let originalAst;
        try { originalAst = this.parse(resourceSource.before); } catch { originalAst = null; }
        if (originalAst) {
          discoverDocumentResources(this, resourceSource.before, id, referrerUrl, originalAst);
          if (options.prepareStandaloneLoaders && options.documentUrl && id.startsWith('file:'))
            loaderHooks = loaderHookAnchors(resourceSource.before, originalAst, id, options.packageRootUrl);
        }
      }

      const edits = [];

      // 1. Asset reference replacements: new URL(..., import.meta.url)
      // Emission needs module requests and asset offsets. Renderer ownership is
      // decided separately on the original graph, before Rollup instruments it.
      // Only discard documentation from byte-pinned distribution builds.
      // Acorn distinguishes real comments from shader text and template data.
      // Keep notices, token separation and line breaks significant for ASI.
      const pinned = isPinnedRendererSource(id, code);
      const pinnedCore = pinned && ownsInstalledLoaders(id);
      // Renderer uses this module's private Scene for all non-Scene roots.
      // Share its identity with the facade without adding a public export or
      // constructing another Scene (observable IDs, UUIDs and DevTools).
      // The compiler's numeric pass may already have instrumented the
      // library. Its original bytes apply only to that exact emitted text.
      if (/\/three\.webgpu(?:\.nodes)?\.js$/.test(id) &&
          options.rendererTargets?.some(t => t.url === id && t.exportName === "WebGPURenderer") &&
          (pinnedCore || resourceSource && isPinnedRendererSource(id, resourceSource.before) && ownsInstalledLoaders(id))) {
        edits.push({type: "insert", pos: code.length, text:
          `\nimport { registerThreeDispatchScene } from ${JSON.stringify(THREE_RENDERER_URL)};\nregisterThreeDispatchScene(Renderer, _scene);\n`});
      }
      const omitDocs = pinned ? (block, body, pos, end) => {
        // r186 annotates module-level mesh, camera, material and texture
        // construction and node factories as pure. These consume public
        // IDs and UUID draws. Require the same verified core as the loaders.
        if (!block || /@license|@preserve|copyright|SPDX/i.test(body)) return;
        if (!body.startsWith("*") && !(pinnedCore && /^[@#]__PURE__$/.test(body))) return;
        edits.push({type: "replace", pos, end, priority: 2,
          text: /[\r\n\u2028\u2029]/.test(body) ? "\n" : " "});
      } : null;
      if (omitDocs && id === options.surfaceModule) addSurfaceLighting(code, id, edits);
      const ast = parseModuleSource(code, id, {}, false, omitDocs);
      const classifyImport = createDynamicImportClassifier(ast, importedStrings(referrerUrl));
      const assetRefs = [];
      // Rollup treats Math.random() as pure, even through imported aliases.
      // Keep the property key unknown until rendering, then emit the original
      // key. This retains the original receiver, evaluation order and draws
      // without a runtime wrapper or suppressing tree shaking for the module.
      function randomKey(node) {
        if (!options.preserveRandom) return;
        const key = node.property ?? node.key;
        const name = !node.computed && key.type === "Identifier" ? key.name : key.value;
        if (name !== "random" && !(node.computed && key.type !== "Literal" &&
            (node.object?.name === "Math" || node.object?.property?.name === "Math"))) return;
        let marker = randomKeys.get(id);
        if (!marker) {
          marker = "f3dRandomKey_" + createHash("sha256").update(code).digest("hex").slice(0, 16);
          randomKeys.set(id, marker);
        }
        const ref = "import.meta." + marker;
        if (node.computed) {
          edits.push({type: "insert", pos: key.start, priority: 1, text: ref + "("},
            {type: "insert", pos: key.end, priority: 3, text: ")"});
          return;
        }
        if (node.type === "MemberExpression" && !node.optional) {
          // Parentheses and comments (including dots) can follow the receiver.
          const gap = code.slice(node.object.end, key.start);
          for (const token of tokenizer(gap, {ecmaVersion: "latest"})) {
            if (token.type.label !== ".") continue;
            const pos = node.object.end + token.start;
            edits.push({type: "replace", pos, end: pos + 1, text: ""});
          }
        }
        edits.push({type: "replace", pos: key.start, end: key.end,
          text: `[${ref}("random")]` + (node.shorthand ? ":random" : "")});
      }
      walk.ancestor(ast, {
        NewExpression(node, ancestors) {
          const asset = moduleUrlAsset(node, ancestors, classifyImport);
          if (asset) assetRefs.push(asset);
        },
        MemberExpression: randomKey,
        ObjectPattern(node) {
          for (const prop of node.properties) if (prop.type === "Property") randomKey(prop);
        },
      });
      const workerUrls = new Set(target === 'node' && code.includes('worker_threads')
        ? findNodeWorkerUrlOperands(code).map(node => node.start)
        : documentRoot && code.includes("Worker")
          ? findWorkerUrlOperands(code, {unavailableGlobals: options.workerHostBindings}).map(node => node.start) : []);

      for (const ref of assetRefs) {
        // A root worker endpoint left on its host route is executable source,
        // never an ordinary raw URL asset for this second transform to copy.
        if (workerUrls.has(ref.source_span.start.offset)) continue;
        const mapping = new Map();
        for (const rawSpecifier of ref.candidates ?? [ref.specifier]) {
          if (!rawSpecifier || typeof rawSpecifier !== "string") continue;
          const suffixIndex = rawSpecifier.search(/[?#]/);
          const cleanPath = suffixIndex < 0 ? rawSpecifier : rawSpecifier.slice(0, suffixIndex);
          const suffix = suffixIndex < 0 ? "" : rawSpecifier.slice(suffixIndex);
          const rooted = documentRoot && isRootRelativeDocumentUrl(cleanPath);
          if (!isRelativeUrl(cleanPath) && !rooted) continue;

          let assetAbsPath;
          try {
            const dirSlash = moduleDir.endsWith(path.sep) ? moduleDir : moduleDir + path.sep;
            assetAbsPath = fileURLToPath(resolveDocumentUrl(cleanPath, pathToFileURL(dirSlash), documentRoot));
          } catch (error) {
            if (rooted || error.code?.startsWith("F3D_DOCUMENT_")) throw error;
            assetAbsPath = path.resolve(moduleDir, cleanPath);
          }
          if (!fs.existsSync(assetAbsPath) || !fs.statSync(assetAbsPath).isFile()) {
            throw new Error(
              `Unresolved module asset: "${rawSpecifier}" not found at "${assetAbsPath}" referenced from "${id}"`,
            );
          }
          const refId = emitModuleAsset(this, assetAbsPath);
          mapping.set(rawSpecifier, `import.meta.ROLLUP_FILE_URL_${refId}` +
            (suffix ? ` + ${JSON.stringify(suffix)}` : ""));
        }
        if (!mapping.size) continue;

        const span = ref.argument_span;
        const start = span.start.offset;
        const end = span.end.offset;
        if (ref.classification === "literal") {
          edits.push({type: "replace", pos: start, end, priority: 2, text: mapping.get(ref.specifier)});
        } else {
          const chain = [...mapping].map(([candidate, target]) =>
            `s === ${JSON.stringify(candidate)} ? ${target} : `).join("");
          // Evaluate the original selector once, retaining its effects, TDZ
          // failures and nested transformations. Unmapped host routes stay live.
          edits.push({type: "insert", pos: start, priority: 1, text: `(s => ${chain}s)((`},
            {type: "insert", pos: end, priority: 3, text: "))"});
        }
      }

      // 2. Finite dynamic import replacements: import(flag ? './a.js' : './b.js')
      // Emits candidate branches as separate chunks (with preserveSignature: 'strict')
      // and wraps the dynamic argument with a safe own-key runtime specifier mapping.
      {
        // Rollup merges static requests by specifier before resolveId sees
        // their attributes. Isolate conflicting CSS requests first, including
        // wrong-MIME URLs, so their native type errors cannot become successes.
        const staticRequests = ast.body.filter(node => node.source &&
          ['ImportDeclaration', 'ExportNamedDeclaration', 'ExportAllDeclaration'].includes(node.type));
        const otherSpecifiers = new Set(staticRequests.filter(node => classifyImportType(node) !== 'css')
          .map(node => node.source.value));
        for (const node of staticRequests) {
          const specifier = node.source.value;
          if (!otherSpecifiers.has(specifier) || classifyImportType(node) !== 'css') continue;
          const resolvedUrl = resolveModuleSpecifier(specifier, referrerUrl, importMap, {
            target, mapBaseUrl, documentRoot, _moduleSources: moduleSources,
            allowCommonJS: options.commonJS === true, packageRootUrl: options.packageRootUrl,
          });
          if (isExternalUrl(resolvedUrl)) continue;
          const targetUrl = emitCssModule(this, resolvedUrl);
          edits.push({type: 'replace', pos: node.source.start, end: node.source.end,
            priority: 2, text: JSON.stringify(targetUrl)});
        }
        if (resourceSource === undefined) discoverDocumentResources(this, code, id, referrerUrl, ast);
        if (options.documentUrl && /fetch|Image|Audio|createElement|FontFace|CSSStyleSheet/.test(code)) {
          const wrapped = new Set();
          const discovery = {resolveImportedString: importedStrings(referrerUrl), documentBaseUrl: mapBaseUrl};
          for (const request of [...analyzeDocumentFetch(ast, discovery).sites, ...analyzeDocumentMedia(ast, discovery).sites,
            ...analyzeDocumentFonts(ast, discovery).sites, ...analyzeDocumentStylesheets(ast, discovery).sites]) {
            if (!request.admitted || !request.candidates.length || wrapped.has(request.argument) || request.argument.type === "Literal") continue;
            wrapped.add(request.argument);
            // Rollup may materialize an escaped ESM namespace as a frozen
            // object, losing the source proof of its immutable URL members.
            // Preserve that already-proved value set at the original read.
            // The total selector returns the same string and keeps the input's
            // effects/TDZ once; no authored frozen object becomes trusted.
            const values = request.candidates;
            const result = values.slice(0, -1).map(value =>
              `s === ${JSON.stringify(value)} ? ${JSON.stringify(value)} : `).join("") + JSON.stringify(values.at(-1));
            edits.push({type: "insert", pos: request.argument.start, priority: 1, text: `(s => ${result})((`},
              {type: "insert", pos: request.argument.end, priority: 3, text: "))"});
          }
        }
        const inspectorImports = verifiedInspectorExtensionImports(code, ast);
        if (options.prepareStandaloneLoaders && options.documentUrl && id.startsWith("file:")) {
          const loaderEdits = loaderHooks.length ? relocateLoaderHooks(code, ast, loaderHooks)
            : threeLoaderResourceEdits(code, ast, id, options.packageRootUrl, {readAsset: fs.readFileSync});
          if (loaderEdits.length) {
            edits.push(...loaderEdits);
            loaderResourceCalls = true;
            usdImages ||= loaderEdits.some(edit => edit.usdImage);
            codecWorkers ||= loaderEdits.some(edit => edit.codecWorker);
          }
        }
        walk.simple(ast, {
          ImportExpression: (node) => {
            if (!node.source) return;
            const classified = inspectorImports.get(node.start) ?? classifyImport(node.source);
            const moduleType = classifyImportType(node);
            const candidates = classified.classification === "literal"
              ? [classified.specifier] : classified.classification === "finite_set" ? classified.candidates : null;
            if (
              !candidates || candidates.length === 0
            ) {
              return;
            }

            const uniqueBranches = Array.from(new Set(candidates));
            if (classified.runtime_fallback && options.networkedImports && options.documentUrl) {
              // A Blob chunk cannot supply the authored Settings module base.
              // Capture its logical URL once, keep the original selector and URL
              // normalization, and give Rollup real lazy edges for the built-ins.
              const documentPath = new URL(options.documentUrl).pathname;
              const sourceUrl = new URL(referrerUrl);
              const relative = path.posix.relative(path.posix.dirname(documentPath), sourceUrl.pathname);
              const sourcePath = "./" + relative + sourceUrl.search + sourceUrl.hash;
              const base = "__f3dInspectorModuleURL"; // unique in the hash-verified source
              edits.push({type: "insert", pos: 0, priority: 1,
                text: `const ${base} = new URL(${JSON.stringify(sourcePath)}, document.URL).href;\n`});
              edits.push({type: "replace", pos: classified.url_base_span.start, end: classified.url_base_span.end,
                priority: 2, text: base});
              const href = node.source.name;
              const builtins = uniqueBranches.map(value => {
                const specifier = JSON.stringify(value);
                return `${href} === new URL(${specifier}, ${base}).href ? import(${specifier}) : `;
              }).join("");
              edits.push({type: "replace", pos: node.start, end: node.end, priority: 2,
                text: `(${builtins}import(new URL(${href}).href))`});
              return;
            }
            const specifierMap = new Map();

            for (const cand of uniqueBranches) {
              // Literal adapters go through Rollup's resolveId. Finite choices
              // need the same private ID when emitting a lazy chunk below.
              const runtimeId = options._numericRuntime?.resolveId(cand, id);
              const resolvedUrl = runtimeId ?? resolveModuleSpecifier(cand, referrerUrl, importMap, {
                target,
                mapBaseUrl,
                documentRoot,
                _moduleSources: moduleSources,
                allowCommonJS: options.commonJS === true,
                packageRootUrl: options.packageRootUrl,
              });
              // Untyped data modules also need an opaque native import expression:
              // Rollup otherwise merges its attributes with a typed import of
              // the same external asset and suppresses the host's error.
              const extension = runtimeId || isExternalUrl(resolvedUrl) ? "" : path.extname(urlToFilePath(resolvedUrl)).toLowerCase();
              if (classified.classification === "literal" && !node.options && !["json", "css"].includes(moduleType) &&
                  ![".json", ".css"].includes(extension))
                return;

              if (retainedModuleUrls.has(resolvedUrl)) {
                specifierMap.set(cand, JSON.stringify(retainedModuleUrls.get(resolvedUrl)));
              } else if (isExternalUrl(resolvedUrl)) {
                specifierMap.set(cand, JSON.stringify(resolvedUrl));
              } else if (!runtimeId && moduleType === "css") {
                specifierMap.set(cand, JSON.stringify(emitCssModule(this, resolvedUrl)));
              } else if (!runtimeId && (moduleType === "json" || extension === ".json")) {
                specifierMap.set(cand, JSON.stringify(emitJsonModule(this, resolvedUrl)));
              } else if (extension === ".css") {
                specifierMap.set(cand, JSON.stringify(emitCssModule(this, resolvedUrl, moduleType === "unknown")));
              } else {
                let chunkRefId = emittedChunksByUrl.get(resolvedUrl);
                if (!chunkRefId) {
                  chunkRefId = this.emitFile({
                    type: "chunk",
                    id: resolvedUrl,
                    preserveSignature: "strict",
                  });
                  emittedChunksByUrl.set(resolvedUrl, chunkRefId);
                  dynamicChunkRefIds.add(chunkRefId);
                }
                specifierMap.set(cand, `import.meta.ROLLUP_FILE_URL_${chunkRefId}`);
              }
            }

            if (specifierMap.size > 0) {
              if (node.options && node.options.type !== "SequenceExpression") {
                // Keep options as a runtime expression. Reconstructing static
                // options in pinned Rollup also removes parentheses between
                // source.end and the comma of a grouped import operand.
                edits.push({type: "insert", pos: node.options.start, priority: 1, text: "(0, "});
                edits.push({type: "insert", pos: node.options.end, priority: 3, text: ")"});
              }
              if (classified.classification === "literal") {
                // Replacing a literal has no selector effects. The packable
                // identity call keeps every site's native options independent
                // of Rollup's shared attributes for an external asset.
                const target = specifierMap.get(classified.specifier);
                edits.push({type: "replace", pos: node.source.start, end: node.source.end,
                  priority: 2, text: `(s => s)(${target})`});
                return;
              }
              const chain = Array.from(specifierMap.entries())
                .map(([cand, targetExpr]) => `s === ${JSON.stringify(cand)} ? ${targetExpr} : `)
                .join("");

              // A sequence is one selector value, not multiple call arguments.
              const prefix = `(s => ${chain}s)((`;
              const suffix = `))`;
              const argument = classified.url_argument_span ?? node.source;

              // Composable insertions wrapping the argument preserve child edits inside the argument
              edits.push({
                type: "insert",
                pos: argument.start,
                priority: 1,
                text: prefix,
              });
              edits.push({
                type: "insert",
                pos: argument.end,
                priority: 3,
                text: suffix,
              });
            }
          },
        });
      }

      if (edits.length === 0) return null;

      // Sort descending by position; for coincident positions: suffix (end) before replace before prefix (start)
      edits.sort((a, b) => {
        if (b.pos !== a.pos) return b.pos - a.pos;
        return (b.priority || 0) - (a.priority || 0);
      });

      // Source offsets stay relative to the unedited module. Copy each span
      // once, even for thousands of documentation blocks in one build.
      const pieces = [];
      let cursor = code.length;
      for (const e of edits) {
        const end = e.type === "insert" ? e.pos : e.end;
        if (end > cursor) throw new Error(`Overlapping source edits in ${id} at ${e.pos}`);
        pieces.push(code.slice(end, cursor), e.text);
        cursor = e.pos;
      }
      pieces.push(code.slice(0, cursor));

      return {
        code: pieces.reverse().join(""),
        map: null,
      };
    },
  };
}

/**
 * @typedef {Object} EmittedChunk
 * @property {string} fileName - Emitted relative file name
 * @property {string} code - Generated JavaScript source code
 * @property {string[]} modules - Module IDs included in this chunk
 * @property {boolean} isEntry - True if this chunk corresponds to a root entry point
 * @property {boolean} isDynamicEntry - True if generated from a dynamic import()
 * @property {string[]} imports - Static dependency chunk file names
 * @property {string[]} dynamicImports - Dynamic dependency chunk file names
 * @property {string | null} facadeModuleId - Module ID for entry chunks
 */

/**
 * Executes an actual Rollup build for an HTML or ESM entry point,
 * producing bundled output code.
 *
 * @param {string} entryPath
 * @param {Object} [options]
 * @returns {Promise<{
 *   code: string,
 *   modules: string[],
 *   isMultiChunk: boolean,
 *   entryFiles: string[],
 *   files: Record<string, string>,
 *   outputChunks: EmittedChunk[],
 *   chunks: EmittedChunk[]
 * }>}
 */
const ROUTED_RENDERER_PREFIX = "\0f3d-renderer-route:";
const RUST_CORE_LOADER_ID = "\0f3d-rust-core-loader";
export const RUST_CORE_ENTRY = "f3d_wasm/f3d_runtime.js";
export const RUST_CORE_BINARY = "f3d_wasm/f3d_runtime_bg.wasm";
const THREE_RENDERER_URL = new URL("./three_renderer.mjs", import.meta.url).href;
const HDR_CANVAS_URL = new URL("./gpu_hdr_canvas.mjs", import.meta.url).href;

// In a parity or forward-only facade neither renderer initialization nor its
// HDR canvas can request a texture pipeline. Drop only the guarded acquisition
// and its private import. Preserve exposure, tone mapping and the canvas itself.
function omitTextureSetup(code, id, ast) {
  const binding = 'createGpuTextureVisualPipeline';
  const source = ast.body.find(node => node.type === 'ImportDeclaration' &&
    node.source.value === './gpu_texture_visual_pipeline.mjs');
  if (source?.specifiers.length !== 1 || source.specifiers[0].local.name !== binding) return null;
  let branch, uses = 0;
  walk.ancestor(ast, {Identifier(node, parents) {
    if (node.name !== binding || node.start < source.end) return;
    uses++;
    if (parents.at(-2)?.callee !== node) return;
    branch = parents.find(parent => parent.type === 'IfStatement' && !parent.alternate &&
      (id === HDR_CANVAS_URL ? parent.test.name === 'activePreset' :
        code.startsWith('!forwardStudio && !resolvedVisualPreset.isParity &&', parent.test.start)));
  }});
  if (!branch || uses !== 1 || branch.start < source.end) return null;
  return {code: code.slice(0, source.start) + code.slice(source.end, branch.start) + code.slice(branch.end), map: null};
}

// These anchors operate on a verified r186 renderer build in the emitted
// bundle only. Preserve public ShaderChunk strings, native objects, renderer
// construction, render passes, color management and the app's effect chain.
function addSurfaceLighting(code, id, edits) {
  function replace(anchor, text) {
    const pos = code.indexOf(anchor);
    if (pos < 0 || pos !== code.lastIndexOf(anchor)) throw Error('Unexpected pinned material source in ' + id);
    // Leave unchanged anchor text (including purity comments on neighboring
    // initializers) available to the independent edits at its source offsets.
    let start = 0, end = anchor.length, stop = text.length;
    while (start < end && anchor[start] === text[start]) start++;
    while (end > start && stop > start && anchor[end - 1] === text[stop - 1]) { end--; stop--; }
    edits.push({type:'replace', pos:pos+start, end:pos+end, priority:2, text:text.slice(start, stop)});
  }
  if (new URL(id).pathname.endsWith('/three.module.js')) {
    const background = 'function WebGLBackground( renderer, environments, state, objects, alpha, premultipliedAlpha ) {';
    replace(background, background + `
      let f3dStage;
      ${createSurfaceBackdrop.toString()}`);
    const list = 'function addToRenderList( renderList, scene ) {';
    replace(list, `function addToRenderList( renderList, scene, camera, lights ) {
      if (scene.background?.isColor && (scene.environment || scene.fog?.isFog) && !scene.overrideMaterial &&
          !alpha && renderer.autoClearColor && !renderer.xr.isPresenting && renderer.getRenderTarget()===null &&
          !renderer.getScissorTest() && !renderList.transmissive.length) {
        f3dStage ??= createSurfaceBackdrop({Mesh,PlaneGeometry,ShaderMaterial,Vector3,Vector4});
        const mesh = f3dStage.update(scene,camera,renderList.opaque,renderList.transparent,lights);
        if (mesh) {
          objects.update(mesh);
          renderList.unshift(mesh,mesh.geometry,mesh.material,0,0,null);
        }
      }`);
    replace('background.addToRenderList( currentRenderList, scene );',
      'background.addToRenderList( currentRenderList, scene, camera, shadowMap.enabled ? currentRenderState.state.shadowsArray : [] );');
    const dispose = 'if ( boxMesh !== undefined ) {';
    replace(dispose, `if (f3dStage) {
        f3dStage.mesh.geometry.dispose();
        f3dStage.mesh.material.dispose();
        f3dStage = undefined;
      }
      ${dispose}`);
    const expand = 'fragmentShader = resolveIncludes( fragmentShader );';
    replace(expand, expand + `
      if ( (parameters.shaderID === 'physical' || parameters.shaderID === 'phong' || parameters.shaderID === 'lambert')
        && parameters.vertexShader === ShaderLib[parameters.shaderID].vertexShader
        && parameters.fragmentShader === ShaderLib[parameters.shaderID].fragmentShader ) {
        for (const [source, shaded] of ${JSON.stringify(surfaceLightingEdits)})
          fragmentShader = fragmentShader.replace(source, shaded);
      }`);
    return;
  }
  // Reuse one TSL function. A graph can combine several
  // scene passes and WGSL forbids redeclaring a helper in the same module.
  const native = "const wgslFn = ( code, includes ) => nativeFn( code, includes, 'wgsl' );";
  replace(native, native + `
const f3dContact = /*@__PURE__*/ wgslFn(${JSON.stringify(PASS_CONTACT_WGSL)});`);
  // Attach the gather only to the default full-frame color lookup. The
  // render target itself, history textures, reference bindings and offset
  // samples (blur taps, reprojection, etc.) keep their original values.
  // MSAA resolves color but leaves depth multisampled. Avoid forcing a
  // depth store or matching the resolved color to just one coverage sample.
  const passSetup = 'this.updateTexture();\n\n\t\treturn super.setup( builder );';
  replace(passSetup, `this.updateTexture();
    const result = super.setup(builder);
    const pass = this.passNode;
    if (this.textureName === 'output' && !this.previousTexture && pass.constructor === PassNode &&
        pass._textureNodes.output === this && pass.scope === PassNode.COLOR &&
        !pass.overrideMaterial && !pass.scene?.overrideMaterial && pass._resolutionScale === 1 &&
        !pass._viewport && !pass._scissor && !pass._previousTextures.output &&
        (!pass._mrt || pass._mrt.outputNodes?.output === output) &&
        pass.camera?.isPerspectiveCamera && !pass.camera.isArrayCamera && !builder.renderer.xr?.isPresenting &&
        (pass.options.samples ?? builder.renderer.samples) <= 1 && pass.renderTarget.samples <= 1 &&
        pass.renderTarget.depthTexture && !pass.options.depthTexture && this.value.format === RGBAFormat &&
        builder.object?.isQuadMesh && builder.shaderStage === 'fragment' &&
        (builder.material.name === 'RenderPipeline' || builder.material.name === 'RTT') &&
        builder.renderer.backend?.isWebGPUBackend && !builder.renderer.logarithmicDepthBuffer &&
        !builder.renderer.reversedDepthBuffer && !builder.renderer.backend.device?.adapterInfo?.isFallbackAdapter &&
        !builder.context.getUV && !builder.context.getTextureLevel && !this.uvNode && !this.levelNode &&
        !this.biasNode && !this.gradNode && !this.compareNode && !this.offsetNode && !this.gatherNode &&
        !this.depthNode && !this.updateMatrix && this.sampler) {
      const image = this.clone();
      const depth = texture(pass.renderTarget.depthTexture);
      const project = uniform(pass.camera.projectionMatrix).onRenderUpdate(() => pass.camera.projectionMatrix);
      const properties = builder.getNodeProperties(this);
      properties.f3dLight = f3dContact(image,image,depth,properties.uvNode,project,screenCoordinate);
    }
    return result;
  }

  generate( builder, output ) {
    const light = builder.getNodeProperties(this).f3dLight;
    if (light && !builder.isReference(output) && !/^sampler/.test(output)) return light.build(builder,output);
    return super.generate(builder,output);`);
  // Mirror the GLSL direct-light factor in the built-in node models. The
  // Lambert node shares Phong's diffuse branch. Toon has its own ramp.
  for (const [albedo, width] of [['diffuseColor.rgb', 'float(0.14)'], ['diffuseContribution', 'roughness.pow2().pow2().mul(0.28)']]) {
    const direct = 'reflectedLight.directDiffuse.addAssign( irradiance.mul( BRDF_Lambert( { diffuseColor: ' + albedo + ' } ) )';
    const anchor = albedo === 'diffuseColor.rgb' ? direct + ' );\n\n\t\tif ( this.specular === true )' : direct;
    replace(anchor, `const nv = normalView.dot(positionViewDirection).clamp();
      const s = lightDirection.dot(positionViewDirection).sub(dotNL.mul(nv));
      const r = ${width};
      const t = dotNL.max(nv).max(1e-5);
      const response = r.mul(s.min(0).add(s.max(0).div(t))).add(1).div(r.mul(0.2877934).add(1));
      ${anchor.replace(direct, direct + '.mul(response)')}`);
  }
  const curvature = 'const getRoughness = /*@__PURE__*/ Fn( ( inputs ) => {';
  replace(curvature, `const getRoughness = /*@__PURE__*/ Fn( ( inputs, builder ) => {
    let footprint = float(0);
    if (builder.geometry.hasAttribute('normal') && !builder.isFlatShading()) {
      const dx = normalViewGeometry.dFdx(), dy = normalViewGeometry.dFdy();
      footprint = dx.dot(dx).add(dy.dot(dy)).mul(0.16).min(0.0081).sqrt().sqrt();
    }`);
  replace('roughnessFactor = roughnessFactor.add( geometryRoughness );',
    'roughnessFactor = roughnessFactor.add( geometryRoughness ).max(footprint);');
  // Same incoming-light edit as studioEnvironmentEdit. Change the two
  // accumulators only after all environment nodes have contributed, before
  // the physical model integrates the material and applies its AO.
  const ibl = 'const { radiance, iblIrradiance, reflectedLight } = builder.context;';
  replace(ibl, ibl + `
    if ((builder.environmentNode || builder.material.envMap) && !builder.material.envNode &&
        !builder.material.lightMap && !this.transmission) {
      const probe = iblIrradiance.mul(1 / Math.PI).max(0).toVar();
      const panelLight = probe.div(probe.add(0.65));
      const key = normalView.dot(vec3(-0.706,0.620,0.342)).clamp();
      const rim = normalView.dot(vec3(0.840,0.200,-0.504)).clamp();
      iblIrradiance.mulAssign(vec3(0.36,0.42,0.54).add(vec3(1.55,1.26,0.92).mul(key)).add(vec3(0.64,1.24,2.15).mul(rim)));
      const ray = positionViewDirection.negate().reflect(normalView).toVar();
      const over = vec2(ray.x,ray.y.mul(0.6).sub(ray.z.mul(0.8))).abs().sub(vec2(0.64,0.095)).max(0);
      const strip = vec2(ray.x.mul(0.28).add(ray.z.mul(0.96)),ray.y).abs().sub(vec2(0.048,0.63)).max(0);
      const alpha = roughness.pow2();
      const span = vec2(0.042,0.026).add(alpha).pow2();
      const lobe = span.div(span.add(vec2(over.dot(over),strip.dot(strip))));
      const facing = vec2(ray.y.mul(0.8).add(ray.z.mul(0.6)),ray.x.mul(0.96).sub(ray.z.mul(0.28)));
      const panels = lobe.pow2().mul(facing.clamp()).div(vec2(12,20).mul(alpha).add(1)).toVar();
      const flag = smoothstep(-0.30,0.25,ray.y).mul(smoothstep(0.44,0.86,ray.y).oneMinus());
      const metal = metalness.mul(alpha.oneMinus());
      radiance.mulAssign(metal.mul(flag.mul(0.42).sub(0.58)).add(1));
      radiance.addAssign(metal.mul(panelLight).mul(flag).mul(vec3(0.62,0.65,0.71)));
      radiance.addAssign(panelLight.mul(vec3(12,10.9,9.6).mul(panels.x).add(vec3(6.2,10,16).mul(panels.y))));
      // A low strip behind the subject shows up on grazing floors and
      // rolled edges which never see either of the front softboxes.
      const level = probe.dot(vec3(0.2126,0.7152,0.0722)).toVar();
      const night = level.div(level.add(0.025)).div(level.mul(8).add(1)).toVar();
      const back = ray.z.negate().clamp();
      const width = alpha.add(0.12);
      const height = ray.y.sub(0.24).add(ray.x.mul(0.085)).abs().sub(0.046).max(0);
      const band = height.div(width).pow2().add(1).reciprocal();
      const edge = band.pow2().mul(back.pow2()).div(alpha.mul(10).add(1));
      const sky = normalWorld.y.clamp();
      const bounce = normalView.dot(vec3(0.73,-0.33,0.60)).clamp();
      iblIrradiance.addAssign(night.mul(vec3(0.06,0.44,0.87)).mul(bounce.add(sky.mul(0.34))));
      radiance.addAssign(vec3(1.1,2.7,4.9).mul(night.add(panelLight.mul(0.34))).mul(edge));
      const roll = ray.y.add(0.36).sub(ray.x.mul(0.21)).div(alpha.add(0.068)).pow2().toVar();
      const line = roll.add(1).reciprocal().pow2().mul(5.6);
      const card = line.add(roll.mul(0.045).add(1).reciprocal().mul(1.05))
        .mul(smoothstep(-0.45,0.45,ray.z)).div(alpha.mul(9).add(1));
      const polish = smoothstep(0.15,0.48,roughness).oneMinus();
      radiance.addAssign(vec3(1,0.93,0.84).mul(panelLight.add(night.mul(0.5))).mul(card).mul(polish));
      // Leave headroom for the actual screen-space reflection on upward
      // facing satin metal. A blown-out base hides the reflected subject.
      const base = smoothstep(0.95,0.999,sky).mul(smoothstep(0.77,1,metalness)).mul(smoothstep(0.16,0.37,roughness));
      const brightness = radiance.dot(vec3(0.2126,0.7152,0.0722)).max(0);
      radiance.divAssign(vec3(8.2,6.6,5.2).mul(base.mul(brightness)).add(1));
      if (this.clearcoat) {
        const coat = positionViewDirection.negate().reflect(clearcoatNormalView);
        const blur = clearcoatRoughness.pow2();
        const line = coat.y.add(coat.x.mul(0.09)).sub(0.44).abs().sub(0.032).max(0).div(blur.add(0.038));
        const silk = line.pow2().add(1).reciprocal();
        this.clearcoatRadiance.addAssign(panelLight.mul(vec3(6,6.6,7.2)).mul(silk.pow2()).div(blur.mul(20).add(1)));
      }
    }`);
  // Model the difference between open skylight and light bounced from the
  // ground. Retain the light's shadow visibility and all source albedos.
  const skylight = `
    // The incoming light and falloff belong to the r186 light nodes. Reuse
    // them here, before composition. Leave custom shadow samplers alone.
    if (builder.object.receiveShadow && builder.camera?.isPerspectiveCamera &&
        builder.camera.parent?.type !== 'CubeCamera' && builder.renderer.backend?.isWebGPUBackend &&
        builder.renderer.shadowMap.enabled && !builder.renderer.shadowMap.transmitted &&
        !builder.material.lightMap && !builder.material.transparent && !this.transmission &&
        !builder.material.receivedShadowNode && !builder.context.getShadow &&
        !builder.renderer.highPrecision && !builder.renderer.logarithmicDepthBuffer &&
        !builder.renderer.backend.device?.adapterInfo?.isFallbackAdapter) {
      const lamps = builder.lightsNode.getLightNodes(builder).filter(n =>
        (n.constructor === PointLightNode || n.constructor === SpotLightNode) && n.light.castShadow && n.baseColorNode && n.shadowNode &&
        !n.light.shadow.filterNode && !n.light.shadow.shadowNode && !n.light.map);
      if (lamps.length === 1) {
        const lamp = lamps[0], reflected = builder.context.reflectedLight;
        const origin = lightViewPosition(lamp.light);
        const powerAt = d => getDistanceAttenuation({lightDistance:d, cutoffDistance:lamp.cutoffDistanceNode,
          decayExponent:lamp.decayExponentNode}).mul(lamp.baseColorNode);
        if (lamp.constructor === SpotLightNode && builder.renderer.shadowMap.type === PCFShadowMap &&
            !builder.renderer.reversedDepthBuffer && !builder.context.shadowPositionWorld) {
          // Four stratified points on the view ray. Keep the projector's
          // perspective divide and reject coordinates beyond the shadow map.
          const beam = Fn(() => {
            const map = lamp.shadowNode.shadowMap?.depthTexture;
            if (!map || map.isArrayTexture || map.compareFunction == null) return vec3(0);
            const transform = lightShadowMatrix(lamp.light);
            const start = transform.mul(vec4(cameraPosition,1)).toVar();
            const line = transform.mul(vec4(positionWorld.sub(cameraPosition),0)).toVar();
            // Neighboring lanes evaluate complementary strata. Both lanes
            // reconstruct the same eight-point mean without a noise texture.
            const seed = screenCoordinate.x.mul(0.5).fract();
            const sum = vec3(0).toVar();
            for (let i=0;i<4;i++) {
              const t = seed.add(i).div(4);
              const at = start.add(line.mul(t)).toVar();
              const q = at.xyz.div(at.w.max(1e-5)).toVar();
              const edge = q.sub(0.5).abs();
              const mask = smoothstep(0.435,0.5,edge.x.max(edge.y).max(edge.z)).oneMinus().mul(at.w.greaterThan(0).select(1,0));
              const lit = texture(map,vec2(q.x,q.y.oneMinus())).compare(q.z);
              const ray = origin.sub(positionView.mul(t)).toVar();
              const d = ray.length().max(0.001);
              const cosine = ray.dot(lightTargetDirection(lamp.light)).div(d);
              const cone = cosine.sub(lamp.coneCosNode).div(lamp.penumbraCosNode.sub(lamp.coneCosNode).max(1e-5)).clamp();
              const flux = powerAt(d).max(0);
              sum.addAssign(flux.div(flux.add(4)).mul(mask.mul(lit).mul(cone)));
            }
            const mean = sum.add(sum.dFdx().mul(seed.sub(0.5).mul(-2))).max(0);
            return mean.mul(positionView.length().div(origin.length().max(0.01)).min(1.5).mul(0.17));
          })().toVar('f3dSpotBeam');
          reflected.indirectDiffuse.addAssign(beam);
        } else if (lamp.constructor === PointLightNode && !builder.environmentNode && !builder.material.envNode) {
          // A colored lamp can illuminate a wall hidden from its direct
          // rays via nearby surfaces. Bound this return by the actual
          // distance to the lamp and the diffuse reflectance of the wall.
          const power = powerAt(origin.sub(positionView).length()).max(0).toVar();
          const bounce = power.div(power.add(0.48)).toVar('f3dPointReturn');
          const up = normalWorld.y.mul(0.5).add(0.5).clamp();
          const edge = normalView.dot(positionViewDirection).abs().oneMinus().clamp().pow2();
          const tint = vec3(0.025,0.23,1.2).mul(up).add(bounce.mul(vec3(1.5,0.8,1.0)));
          const returnLight = bounce.r.max(bounce.g).max(bounce.b).mul(up.mul(0.31).add(edge.mul(0.65)).add(0.08));
          const albedo = this instanceof PhysicalLightingModel ? diffuseContribution : diffuseColor.rgb;
          // Soft, grazing return towards the source. Keep shadowed areas
          // dim and do not multiply the specular or emissive terms.
          const ray = origin.sub(positionView).toVar();
          const cosine = ray.dot(positionViewDirection.negate().reflect(normalView)).div(ray.length().max(1e-5));
          const spread = cosine.clamp().pow2().pow2().pow2();
          const lit = tint.mul(returnLight).add(bounce.mul(spread).mul(edge.add(0.08)).mul(3.4));
          reflected.indirectDiffuse.addAssign(albedo.mul(lit).mul(builder.context.ambientOcclusion));
        }
      }
    }
    if (!builder.material.lightMap && !builder.material.transparent && !this.transmission &&
        builder.lightsNode?.getLights?.().some(light => light.isDirectionalLight || light.isSunLight)) {
      const reflected = builder.context.reflectedLight;
      const up = normalWorld.y.mul(0.5).add(0.5).clamp();
      const sky = mix(vec3(0.43,0.26,0.19),vec3(0.58,0.84,1.22),up.pow2());
      const skyRim = positionViewDirection.dot(normalView).abs().oneMinus().clamp().pow2();
      const rim = skyRim.mul(up).mul(smoothstep(0.9,1,up).oneMinus());
      reflected.indirectDiffuse.mulAssign(sky.add(rim.mul(vec3(0.56,0.95,1.48))));
      reflected.directDiffuse.mulAssign(mix(vec3(1.30,1.12,0.91),vec3(1.04,1.0,0.94),up.pow2()));
    }`;
  const phong = 'reflectedLight.indirectDiffuse.mulAssign( ambientOcclusion );\n\n\t}\n\n}\n\nconst _defaultValues$8 = /*@__PURE__*/ new MeshLambertMaterial();';
  replace(phong, phong.replace(';',';' + skylight));
  const ambient = 'this.ambientOcclusion( builder );';
  replace(ambient, ambient + skylight + `
    if (builder.geometry.hasAttribute('normal') && !builder.isFlatShading() &&
        !builder.material.aoMap && !builder.material.aoNode && !builder.material.lightMap) {
      const dx = positionView.dFdx(), dy = positionView.dFdy();
      const normal = negateOnBackSide(normalViewGeometry);
      const bend = normal.dFdx().dot(dx).add(normal.dFdy().dot(dy)).negate();
      const size = dx.dot(dx).add(dy.dot(dy)).max(1e-12).sqrt();
      builder.context.reflectedLight.indirectDiffuse.mulAssign(smoothstep(0.001, 0.028, bend.div(size)).mul(0.24).oneMinus());
    }
    // A shadowed sun with sky lighting provides both a light probe and
    // an orthographic visibility field. Integrate single scattering on
    // the eye ray using the *existing* comparison sampler. The shadow
    // node creates its map lazily, when the direct term is built.
    if (builder.environmentNode && !builder.material.envNode && !builder.material.lightMap && builder.camera?.isPerspectiveCamera &&
        builder.camera.parent?.type !== 'CubeCamera' && !builder.renderer.highPrecision &&
        !this.transmission && !builder.material.transparent && builder.object.receiveShadow &&
        builder.renderer.backend?.isWebGPUBackend && builder.renderer.shadowMap.enabled &&
        builder.renderer.shadowMap.type === PCFShadowMap && !builder.renderer.shadowMap.transmitted &&
        !builder.material.receivedShadowNode && !builder.material.receivedShadowPositionNode &&
        !builder.context.getShadow && !builder.context.shadowPositionWorld) {
      const sun = builder.lightsNode.getLightNodes(builder).find(n => n.light?.isDirectionalLight &&
        n.light.castShadow && n.light.shadow.camera.isOrthographicCamera && !n.light.shadow.filterNode &&
        !n.light.shadow.shadowNode && n.shadowNode && n.baseColorNode);
      if (sun) {
        const color = sun.baseColorNode;
        const shadow = sun.shadowNode;
        const air = Fn(() => {
          const map = shadow.shadowMap?.depthTexture;
          if (!map || map.isArrayTexture || map.compareFunction == null) return vec4(0);
          const projection = lightShadowMatrix(sun.light);
          const origin = projection.mul(vec4(cameraPosition,1)).xyz.toVar();
          const line = projection.mul(vec4(positionWorld.sub(cameraPosition),0)).xyz.toVar();
          const phase = positionViewDirection.negate().dot(lightTargetDirection(sun.light)).clamp();
          const phaseWeight = float(0.040).add(float(0.022).div(phase.oneMinus().add(0.021)));
          const noise = screenCoordinate.xy.dot(vec2(0.06711056,0.00583715)).fract().mul(52.9829189).fract();
          const light = float(0).toVar();
          for (let i=0;i<2;i++) {
            const q = origin.add(line.mul(noise.add(i).mul(0.5))).toVar();
            const edge = q.sub(0.5).abs();
            const inside = smoothstep(0.43,0.50,edge.x.max(edge.y).max(edge.z)).oneMinus();
            const lit = texture(map,vec2(q.x,q.y.oneMinus())).compare(q.z);
            light.addAssign(inside.mul(lit));
          }
          // Use the other two axial lanes of the fragment quad as well.
          // Only visibility is shared. Helper lanes extrapolate this
          // primitive at silhouettes, so a sky pixel cannot leak into a roof.
          // r186 lowers dFdy to -dpdy, while screenCoordinate is Y down.
          const lane = screenCoordinate.xy.mul(0.5).fract().sub(0.5).mul(vec2(-4,4));
          const delta = vec2(light.dFdx(),light.dFdy()).dot(lane);
          const visibility = light.mul(0.5).add(delta.mul(1/6)).clamp();
          const distance = line.length().min(1.5);
          const power = color.r.max(color.g).max(color.b).max(0);
          const veil = distance.mul(-0.31).exp().oneMinus().mul(power.div(power.add(2)));
          const sky = vec3(0.007,0.039,0.104).mul(power);
          const haze = sky.add(color.mul(phaseWeight).mul(visibility)).div(power.mul(0.055).add(1));
          return vec4(haze.mul(veil),veil);
        })().toVar('f3dSunAir');
        const reflected = builder.context.reflectedLight;
        reflected.directDiffuse.mulAssign(air.w.oneMinus());
        reflected.indirectDiffuse.mulAssign(air.w.oneMinus()).addAssign(air.rgb);
        reflected.directSpecular.mulAssign(air.w.oneMinus());
        reflected.indirectSpecular.mulAssign(air.w.oneMinus());
      }
    }`);
  replace('const fw = coord.fwidth().mul( 0.5 );', 'const fw = coord.fwidth().mul( 0.75 ).max(1e-5);');
  // Separate the two stock toon bands, preserving custom ramps and
  // letting lightColor, including the shadow factor, weight both.
  const toon = 'return mix( vec3( 0.7 ), vec3( 1.0 ), smoothstep( float( 0.7 ).sub( fw.x ), float( 0.7 ).add( fw.x ), coord.x ) );';
  replace(toon, `const band = smoothstep( float(0.7).sub(fw.x),float(0.7).add(fw.x),coord.x );
    const facing = normal.dot(positionViewDirection).abs();
    const rim = smoothstep(0.12,0.24,facing).oneMinus();
    return mix(vec3(0.31,0.35,0.50),vec3(1.04,0.98,0.91),band).add(vec3(0.19,0.35,0.54).mul(rim));`);
  // Grazing views of repeated image maps (water, paving) lose detail with
  // isotropic filtering. Keep the public Texture and all data samplers
  // untouched. Two otherwise identical samplers must not share a cache key
  // when only one qualifies for the higher filtering level.
  const key = 'const samplerKey = texture.minFilter';
  replace(key, `const image = texture.source?.data;
    const surfaceAnisotropy = texture.anisotropy === 1 && texture.generateMipmaps &&
      texture.mapping === UVMapping && texture.type === UnsignedByteType &&
      texture.minFilter === LinearMipmapLinearFilter && texture.magFilter === LinearFilter &&
      (texture.wrapS === RepeatWrapping || texture.wrapT === RepeatWrapping) &&
      !texture.isRenderTargetTexture && !texture.isDepthTexture && !texture.isStorageTexture &&
      ((typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap) ||
       (typeof HTMLImageElement !== 'undefined' && image instanceof HTMLImageElement)) &&
      !backend.device.adapterInfo?.isFallbackAdapter ? 4 : texture.anisotropy;
    ${key}`);
  replace("texture.anisotropy + '-' + ( texture.isDepthTexture", "surfaceAnisotropy + '-' + ( texture.isDepthTexture");
  replace('_samplerDescriptor.maxAnisotropy = texture.anisotropy;', '_samplerDescriptor.maxAnisotropy = surfaceAnisotropy;');
}

const RENDERER_FACTORIES = {
  WebGPURenderer: "createWebGPURendererClass",
  WebGLRenderer: "createWebGLRendererClass",
};

/**
 * Renderer-construction route substitution for an already decided build.
 *
 * Every import that resolves to a target URL (an admitted pinned build such as
 * `build/three.webgpu.js` or `build/three.module.js`) is redirected to a facade
 * module that re-exports the complete upstream namespace -- every class keeps its
 * upstream module identity -- and replaces only the named renderer binding with
 * the general new-backend implementation from three_renderer.mjs. Requests the
 * new backend cannot own (forceWebGL, a supplied context) construct the unchanged
 * upstream renderer. The caller decided the route; this plugin decides nothing.
 *
 * @param {{ targets: Array<{ url: string, exportName: 'WebGPURenderer' | 'WebGLRenderer' }> }} options
 * @returns {import('rollup').Plugin}
 */
export function rendererRoutePlugin({ targets, exactSites = [], postprocessingTransforms = [], gpuComputationTransforms = [], visualPreset = "parity", forwardStudio = false, visualStaging, agxLook, dof = null, renderScale, idleRefine, shaderF16, adaptiveGovernor, motionBlur, hizCulling, skyBackdrop = false,
  privateForwardCanvas = false, applicationModules,
  rustCoreModuleUrl = null, rustDevice = false, rustTransformBatches = false, rustMarchingCubesFields = false, rustSkeletonPalettes = false,
  rustActionSamples = false,
  eulerUpdates = false, instancedMatrixUpdates = false, rustInstanceBounds = false, marchingCubes = false,
  visualWasm = false, requireRustWasm = false, webglFramebufferCopy = false, pretranslatedShaders = [], fixedMaterials = [],
  probeAdapter = false, surfaceLighting = false }) {
  const runtime = "./" + RUST_CORE_ENTRY;
  // Expanded ShaderLib sources repeat entire chunks. Decode a large table
  // once, synchronously, so the first draw still has no async boundary.
  const codecId = "\0f3d:shader-inflate";
  let codec, shaderTable = JSON.stringify(pretranslatedShaders);
  if (shaderTable.length > 128 * 1024) {
    const path = new URL("../../upstream/three.js/examples/jsm/libs/fflate.module.js", import.meta.url);
    const bytes = fs.existsSync(path) && fs.readFileSync(path);
    if (bytes && createHash("sha256").update(bytes).digest("hex") === FFLATE_SHA256) {
      codec = bytes.toString("utf8");
      const data = deflateRawSync(shaderTable, {level: 9}).toString("base64");
      shaderTable = `JSON.parse(new TextDecoder().decode(inflateSync(Uint8Array.from(atob("${data}"), c => c.charCodeAt(0)))))`;
    }
  }
  const byUrl = new Map(targets.map((t) => [t.url, t.exportName]));
  if (byUrl.size === 0) throw new Error("rendererRoutePlugin requires target modules");
  for (const name of byUrl.values())
    if (!RENDERER_FACTORIES[name]) throw new Error(`Unsupported routed renderer export: ${name}`);
  const routed = new Set();
  const passes = new Map(postprocessingTransforms.map(record => [record.id, record]));
  const computations = new Map(gpuComputationTransforms.map(record => [record.id, record]));
  const sourceSites = new Map();
  for (const site of exactSites) {
    if (!sourceSites.has(site.moduleId)) sourceSites.set(site.moduleId, []);
    sourceSites.get(site.moduleId).push(site);
  }
  return {
    name: "f3d-renderer-route",
    transform(code, id) {
      if (privateForwardCanvas && (id === THREE_RENDERER_URL || id === HDR_CANVAS_URL))
        return omitTextureSetup(code, id, this.parse(code));
      // Only the pinned r186 loader owns this async publication site.
      // Leave application-defined decoders and the screen-space AO route alone.
      if (forwardStudio && code.includes("function DRACOWorker()") &&
          createHash("sha256").update(code).digest("hex") ===
            "fdafdf4aa11bbc65d89adb338efd844bedf94073702f9049240ff1f1ea48ad5f") {
        const helper = new URL("./asset_gi_bake.mjs", import.meta.url).href;
        return {meta: {f3dDracoOcclusion: true}, map: null,
          code: `import { attachDracoOcclusion } from ${JSON.stringify(helper)};
const f3dOcclusion = import.meta.f3dDracoOcclusion;
` + code.replace("=> this._createGeometry( message.geometry )", `=> {
            const geometry = this._createGeometry( message.geometry );
            return f3dOcclusion && taskConfig.useUniqueIDs && this._createGeometry === DRACOLoader.prototype._createGeometry
              ? attachDracoOcclusion(geometry, f3dOcclusion) : geometry;
          }`)};
      }
      const inspector = adaptInspectorReadback(code);
      if (inspector !== null) return {code: inspector, map: null};
      const gridBake = adaptLightProbeGridBake(code);
      if (gridBake !== null) return {code: gridBake, map: null};
      if (pinnedClusteredLighting(applicationModules, id, code)) {
        const programs = new URL("./three_node_program.mjs", import.meta.url).href;
        return {code: code + `\nimport { registerClusteredLighting } from ${JSON.stringify(programs)};
registerClusteredLighting(ClusteredLighting, ClusteredLightsNode);\n`, map: null};
      }
      if (passes.has(id)) return {code: transformThreePostProcessing(code, passes.get(id)), map: null};
      if (computations.has(id)) return {code: transformThreeGpuComputation(code, computations.get(id)), map: null};
      const sites = sourceSites.get(id);
      if (!sites?.length) return null;
      const hash = 'sha256:' + createHash('sha256').update(code).digest('hex');
      if (sites.some(site => site.sourceHash !== hash))
        throw new Error(`Source-selected renderer module changed before emission: ${id}`);
      const analysis = analyzeModuleAst(code, id), ast = this.parse(code), spans = new Map();
      for (const site of sites) {
        const current = analysis.renderer_construction_sites[site.siteIndex];
        if (current?.constructor_name !== 'WebGPURenderer' ||
            current.force_webgl !== true && typeof site.connectedGroup !== 'string')
          throw new Error(`Source-selected renderer construction changed before emission: ${id}`);
        spans.set(current.source_span.start.offset, current.source_span.end.offset);
      }
      const names = new Set();
      walk.full(ast, node => { if (node.type === 'Identifier') names.add(node.name); });
      let helper = '__f3dSourceRenderer';
      while (names.has(helper)) helper += '_';
      const edits = [];
      walk.simple(ast, {NewExpression(node) {
        if (spans.get(node.start) !== node.end) return;
        // Evaluate the original callee once, before its untouched argument list.
        // The private registry selects the actual source constructor belonging
        // to this facade, even with multiple independent Three module copies.
        edits.push({start: node.callee.start, end: node.callee.end,
          text: `(${helper}(${code.slice(node.callee.start, node.callee.end)}))`});
      }});
      if (edits.length !== sites.length) throw new Error(`Source-selected renderer sites were not emitted: ${id}`);
      for (const edit of edits.sort((a, b) => b.start - a.start))
        code = code.slice(0, edit.start) + edit.text + code.slice(edit.end);
      code += `\nimport { sourceThreeRendererConstructor as ${helper} } from ${JSON.stringify(THREE_RENDERER_URL)};\n`;
      return {code, map: null};
    },
    async resolveId(source, importer, resolveOptions) {
      if (codec && source === codecId && importer?.startsWith(ROUTED_RENDERER_PREFIX)) return codecId;
      if (rustCoreModuleUrl && source === RUST_CORE_LOADER_ID) return source;
      if (source.startsWith(ROUTED_RENDERER_PREFIX)) return source;
      // Resolve facade imports from the backing module's URL. Passing the
      // virtual ID to the ingestion resolver turns its NUL prefix into an
      // invalid filesystem path during package browser-map inspection. Skip
      // this plugin so the facade reaches the real upstream module once.
      if (importer?.startsWith(ROUTED_RENDERER_PREFIX)) {
        if (visualWasm && source === runtime) return {id: runtime, external: true};
        return this.resolve(source, importer.slice(ROUTED_RENDERER_PREFIX.length), {
          ...resolveOptions, skipSelf: true,
        });
      }
      if (importer === RUST_CORE_LOADER_ID) {
        return this.resolve(source, rustCoreModuleUrl, { ...resolveOptions, skipSelf: true });
      }
      const resolved = await this.resolve(source, importer, { ...resolveOptions, skipSelf: true });
      if (!resolved || resolved.external || !byUrl.has(resolved.id)) return null;
      routed.add(resolved.id);
      return ROUTED_RENDERER_PREFIX + resolved.id;
    },
    load(id) {
      if (rustCoreModuleUrl && id === RUST_CORE_LOADER_ID) {
        // One lazy edge and one initialization promise serve every routed
        // renderer in this graph. Constructor/import evaluation stays sync;
        // renderer.init() owns both initialization and ABI failures.
        const imports = [
          rustTransformBatches && 'import {installRustTransformBatch} from "\\u0000f3d-transform-batch-adapter";',
          eulerUpdates && 'import {installRustEulerUpdate} from "\\u0000f3d-euler-update-adapter";',
          rustInstanceBounds && 'import {installRustInstanceBounds} from "\\u0000f3d-geometry-bounds-adapter";',
          rustMarchingCubesFields && 'import {installRustMarchingCubesField} from "\\u0000f3d-marching-cubes-adapter";',
          rustSkeletonPalettes && 'import {installRustSkeletonPalette} from "\\u0000f3d-skeleton-update-adapter";',
          rustActionSamples && 'import {installRustActionSamples} from "\\u0000f3d-animation-interpolants-adapter";',
        ];
        return `${imports.filter(Boolean).join('\n')}
let pending;
export function loadRustCore() {
  return pending ??= import(${JSON.stringify(rustCoreModuleUrl)}).then(async module => {
    if (typeof module.default !== 'function' || typeof module.WasmUniformPageAllocator !== 'function')
      throw new Error('RUST_CORE_ABI: expected wasm-bindgen initializer and WasmUniformPageAllocator');
    await module.default();
    ${rustTransformBatches ? 'installRustTransformBatch(module);' : ''}
    ${eulerUpdates ? 'installRustEulerUpdate(module);' : ''}
    ${rustInstanceBounds ? 'installRustInstanceBounds(module);' : ''}
    ${rustMarchingCubesFields ? 'installRustMarchingCubesField(module);' : ''}
    ${rustSkeletonPalettes ? 'installRustSkeletonPalette(module);' : ''}
    ${rustActionSamples ? 'installRustActionSamples(module);' : ''}
    return module;
  });
}
`;
      }
      if (codec && id === codecId) return codec;
      if (!id.startsWith(ROUTED_RENDERER_PREFIX)) return null;
      const url = id.slice(ROUTED_RENDERER_PREFIX.length);
      const upstream = JSON.stringify(url), name = byUrl.get(url), factory = RENDERER_FACTORIES[name];
      const presetArg = forwardStudio ? ', visualPreset: "studio", forwardStudio: true' : visualPreset && visualPreset !== "parity"
        ? `, visualPreset: ${JSON.stringify(visualPreset)}${skyBackdrop ? ", skyBackdrop: true" : ""}${visualStaging !== undefined ? `, visualStaging: ${JSON.stringify(visualStaging)}` : ""}${agxLook !== undefined ? `, agxLook: ${JSON.stringify(agxLook)}` : ""}${dof ? `, dof: ${JSON.stringify(dof)}` : ""}${renderScale !== undefined ? `, renderScale: ${JSON.stringify(renderScale)}` : ""}${idleRefine !== undefined ? `, idleRefine: ${JSON.stringify(Boolean(idleRefine))}` : ""}${shaderF16 !== undefined ? `, shaderF16: ${JSON.stringify(shaderF16)}` : ""}${adaptiveGovernor !== undefined ? `, adaptiveGovernor: ${JSON.stringify(Boolean(adaptiveGovernor))}` : ""}${motionBlur !== undefined ? `, motionBlur: ${JSON.stringify(motionBlur)}` : ""}${hizCulling !== undefined ? `, hizCulling: ${JSON.stringify(Boolean(hizCulling))}` : ""}`
        : surfaceLighting && name === "WebGLRenderer" ? ", surfaceLighting: true" : "";
      const encodedCopy = name === "WebGLRenderer" && presetArg && webglFramebufferCopy;
      const shaderArg = name === "WebGLRenderer" ?
        (pretranslatedShaders.length ? `, pretranslatedShaders: ${shaderTable}` : "") +
        (fixedMaterials.length ? `, fixedMaterials: ${JSON.stringify(fixedMaterials)}` : "") +
        (visualPreset === "parity" && postprocessingTransforms.some(pass => pass.name === "EffectComposer.js")
          ? ", webglComposer: true" : "") : "";
      const runtimeArg = encodedCopy ? ", webglFramebufferCopy: true" : visualWasm && presetArg
        ? `, loadVisualWasm: () => import(${JSON.stringify(runtime)}), requireRustWasm: ${Boolean(requireRustWasm)}` : "";
      // Both routed constructors acquire WebGPU devices. Exact WebGL returns
      // its source renderer before either the device or the core is requested.
      const rustArg = rustCoreModuleUrl ? ", loadRustCore: F3D_LOAD_RUST_CORE" +
        (rustDevice ? ", rustDevice: true" : "") : "";
      const counters = [];
      if (rustTransformBatches) counters.push(['transformBatchDiagnostics', 'transform-batch']);
      if (eulerUpdates) counters.push(['eulerUpdateDiagnostics', 'euler-update']);
      if (instancedMatrixUpdates) counters.push(['instancedMatrixUpdateDiagnostics', 'instanced-matrix-update']);
      if (rustInstanceBounds) counters.push(['geometryBoundsDiagnostics', 'geometry-bounds']);
      if (rustSkeletonPalettes) counters.push(['skeletonUpdateDiagnostics', 'skeleton-update']);
      if (rustActionSamples) counters.push(['animationActionDiagnostics', 'animation-interpolants']);
      if (marchingCubes) counters.push(['marchingCubesDiagnostics', 'marching-cubes']);
      const counterArgs = counters.map(([read]) => read === 'animationActionDiagnostics'
        ? 'animationActionDiagnostics: (Action = F3D_THREE.AnimationAction) => animationActionDiagnostics(Action), '
        : read + ', ').join('');
      const probe = probeAdapter && name === "WebGLRenderer";
      // Use the scene bridge's 128 MiB geometry budget throughout the
      // packaged WebGPU path, including accepted images for later draws.
      const geometryArg = name === "WebGPURenderer" ? "maxGeometryBytes: 128 * 1024 * 1024, " : "";
      // At 12³, six faces and one projection per probe plus atlas padding
      // and shadows exceed the regular FIFO. Keep capture byte limits intact.
      const gridArg = name === "WebGPURenderer" && Object.values(applicationModules ?? {})
        .some(mod => mod.content_hash === LIGHT_PROBE_GRID) ? ", maxPendingRenders: 16384" : "";
      return (
        (codec && name === "WebGLRenderer" ? `import { inflateSync } from ${JSON.stringify(codecId)};\n` : "") +
        `export * from ${upstream};\n` +
        `import * as F3D_THREE from ${upstream};\n` +
        `import { ${factory}, createPMREMGeneratorClass } from ${JSON.stringify(THREE_RENDERER_URL)};\n` +
        (rustCoreModuleUrl ? `import { loadRustCore as F3D_LOAD_RUST_CORE } from ${JSON.stringify(RUST_CORE_LOADER_ID)};\n` : "") +
        counters.map(([read, adapter]) => `import { ${read} } from "\\u0000f3d-${adapter}-adapter";\n`).join('') +
        (probe ? `import { probeWebGLHost } from ${JSON.stringify(THREE_RENDERER_URL)};
const firstAdapter = await probeWebGLHost();
` : "") +
        `export const ${name} = ${probe ? "firstAdapter === null ? F3D_THREE.WebGLRenderer : " : ""}${factory}(F3D_THREE, { ${probe ? "firstAdapter, " : ""}${counterArgs}exactBackend: F3D_THREE.${name}, scene: { ${geometryArg}texture: { maxTextureBytes: 1024 * 1024 * 1024 } }${gridArg}${presetArg}${rustArg}${runtimeArg}${shaderArg} });\n` +
        // PMREM needs renderer internals; new-backend renderers get the
        // environment-capture substitute, any other renderer the upstream class.
        `export const PMREMGenerator = createPMREMGeneratorClass(F3D_THREE, { exactBackend: F3D_THREE.PMREMGenerator });\n`
      );
    },
    api: {
      get routedModules() {
        return [...routed];
      },
    },
  };
}

export async function bundleWithRollup(entryPath, options = {}) {
  const documentRoot = normalizeDocumentRoot(options.documentRoot);
  const moduleSources = moduleSourcesFor(options);
  const target = moduleSources.target ?? 'browser';
  const specialization = options.specializeNumeric;
  if (options.marchingCubesKernels !== undefined && !specialization)
    throw new TypeError("marchingCubesKernels requires specializeNumeric");
  const rustCoreModule = options.rendererRoute?.rustCoreModuleUrl;
  const numericPlugin =
    specialization === undefined || specialization === false
      ? null
      : numericKernelRollupPlugin(specialization === true ? {} : specialization, rustCoreModule);
  const workerNumericUnits = options._workerNumericUnits ?? new Map();
  const withWorkerReport = report => {
    if (!numericPlugin || !workerNumericUnits.size) return report;
    const workers = workerNumericReport(workerNumericUnits);
    return {...report, scope: 'guarded-numeric-calls-in-document-chunks-and-worker-esm', workers,
      compiledKernels: report.compiledKernels + workers.compiledKernels,
      rewrittenCalls: report.rewrittenCalls + workers.rewrittenCalls,
      registeredKernels: (report.registeredKernels ?? 0) + workers.registeredKernels,
      compiledLoopIslands: (report.compiledLoopIslands ?? 0) + workers.compiledLoopIslands};
  };
  // The existing application opt-in covers source-pinned library kernels too.
  // Both passes share caller budgets, but retain their own default ceilings.
  // Library kernels are accounted separately from generic inferred functions.
  const marchingPlugin = numericPlugin
    ? marchingCubesRollupPlugin({
        rustInstanceBounds: options.rendererRoute?.rustInstanceBounds,
        rustInstanceRaycast: options.rendererRoute?.rustInstanceRaycast,
        rustActionSamples: options.rendererRoute?.rustActionSamples,
        marchingCubesKernels: options.marchingCubesKernels,
        maxMemoryPages: specialization === true ? undefined : specialization.maxMemoryPages,
        maxIterations: specialization === true ? undefined : specialization.maxIterations,
        ...(options.enabledLibraryKernels ? { enabledKernels: options.enabledLibraryKernels } : {}),
      })
    : null;
  const resourceSourceSnapshots = new Map();
  const inlineOrigins = new Map();
  const asynchronousModules = new Set();
  compilerResourceSnapshots.add(resourceSourceSnapshots);
  if (marchingPlugin) {
    const transform = marchingPlugin.transform;
    marchingPlugin.transform = function(code, id) {
      // These source transforms add ESM imports. Keep opaque CJS intact until
      // its compiler has established wrappers and require initialization.
      if (id.startsWith('file:') && commonjsFormat(id, moduleSources) !== 'module') return null;
      // A project transform or earlier plugin can move code within a script.
      // Only the exact inline input has a known offset in the HTML document.
      if (inlineOrigins.has(id) && inlineOrigins.get(id).inlineContent !== code) inlineOrigins.delete(id);
      const preserve = result => {
        if ((isHtml || options.rendererRoute?.targets.some(t => t.url === id)) &&
            typeof result?.code === 'string' && result.code !== code)
          resourceSourceSnapshots.set(id, {before: code, after: result.code});
        return result;
      };
      const result = transform.call(this, code, id);
      return result?.then ? result.then(preserve) : preserve(result);
    };
  }
  const resolvedEntryAbs = target === 'node' ? fs.realpathSync(path.resolve(entryPath)) : path.resolve(entryPath);
  const entryUrl = pathToFileURL(resolvedEntryAbs).href;
  if (documentRoot) documentRelativePath(entryUrl, documentRoot);
  const isHtml = entryPath.endsWith(".html") || entryPath.endsWith(".htm");
  if (target === 'node' && (isHtml || documentRoot || options.rendererRoute || options.prepareStandaloneLoaders || options.prepareStandaloneWorkers))
    throw new TypeError('The Node target requires a JavaScript entry without browser document or renderer options');

  let importMap = { imports: {}, scopes: {} };
  let mapBaseUrl = entryUrl;
  const inlineModules = new Map();
  let soleModuleScript;
  let input;
  const orderedEntryIds = [];

  if (isHtml) {
    const htmlContent = fs.readFileSync(resolvedEntryAbs, "utf-8");
    const parsed = parseHtmlEntries(htmlContent, entryUrl, { documentRoot });
    importMap = parsed.importMap;
    mapBaseUrl = parsed.baseUrl;

    // Empty src is a browser script error, never an inline module or an HTML import.
    const localModuleScripts = parsed.moduleScripts.filter(
      (s) => s.src !== "" && !isExternalUrl(s.id) && !options.retainedHtmlModules?.has(s.id),
    );
    if (options.prepareStandaloneLoaders && !options.networkedImports && !options.retainedModuleUrls?.size &&
        localModuleScripts.length === 1) {
      const scripts = [...htmlContextTags(htmlContent)].filter(tag => tag.name === "script" && !tag.closing &&
        parseTagAttributes(tag.attributes).type?.toLowerCase() !== "importmap");
      if (scripts.length === 1) soleModuleScript = localModuleScripts[0].id;
    }

    // Classic-only documents use the retained script/resource closure in the
    // application builder. External and empty-src modules also emit no chunks.
    if (localModuleScripts.length === 0) {
      // Classic document scripts may have emitted specialized module workers.
      // They have no Rollup entry chunk but still need the ordinary build report.
      const numericReport = numericPlugin && workerNumericUnits.size ? withWorkerReport({
        version: 1, enabled: true, accelerated: false, compiledKernels: 0,
        rewrittenCalls: 0, units: [], runtimeAssets: [], reportFile: 'f3d-numeric-specialization.json',
      }) : null;
      const reportSource = numericReport ? JSON.stringify(numericReport, null, 2) + '\n' : null;
      return {
        code: "",
        modules: [],
        isMultiChunk: false,
        entryFiles: [],
        files: numericReport ? {[numericReport.reportFile]: reportSource} : {},
        outputChunks: [],
        chunks: [],
        assets: numericReport ? [{fileName: numericReport.reportFile, source: reportSource}] : [],
        ...(numericReport ? {numericSpecialization: numericReport} : {}),
      };
    }

    for (const s of localModuleScripts) {
      if (s.inlineContent !== null) {
        inlineModules.set(s.id, s.inlineContent);
        if (marchingPlugin) inlineOrigins.set(s.id, s);
      }
      orderedEntryIds.push(s.id);
    }

    // Deduplicate Rollup input IDs by exact canonical resolved URL id only.
    // Preserves query strings (?query) and fragments (#fragment) as distinct ES module identities.
    const seenInputIds = new Set();
    const uniqueInputScripts = [];

    for (const s of localModuleScripts) {
      if (!seenInputIds.has(s.id)) {
        seenInputIds.add(s.id);
        uniqueInputScripts.push(s);
      }
    }

    if (uniqueInputScripts.length === 1 && uniqueInputScripts[0].src) {
      input = uniqueInputScripts[0].id;
    } else {
      input = {};
      uniqueInputScripts.forEach((s, idx) => {
        let name;
        if (s.src) {
          const cleanSrc = s.src.split("?")[0].split("#")[0];
          name = path.basename(cleanSrc).replace(/\.[^/.]+$/, "") || "script";
        } else {
          name = `inline_${idx}`;
        }
        let entryKey = name;
        let counter = 1;
        while (Object.hasOwn(input, entryKey)) {
          entryKey = `${name}_${counter++}`;
        }
        input[entryKey] = s.id;
      });
    }
  } else {
    input = entryUrl;
    orderedEntryIds.push(entryUrl);
  }

  const includesKernel = name => Boolean(marchingPlugin && (!options.enabledLibraryKernels || options.enabledLibraryKernels.has(name)));
  const cubeStages = includesKernel('marchingCubes') ? marchingPlugin.api.getReport().requestedStages : [];
  const route = options.rendererRoute;
  const privateForwardCanvas = route?.applicationModules && (route.visualPreset === 'parity' || route.forwardStudio) &&
    [THREE_RENDERER_URL, HDR_CANVAS_URL].every(id => !Object.hasOwn(route.applicationModules, id) &&
      !moduleSources.read(id).changed);
  const routePlugin = route ? rendererRoutePlugin({...route, privateForwardCanvas,
    rustTransformBatches: includesKernel('transformBatches'),
    // Individual field methods use source-derived Wasm. Only a batch or
    // the grid update can call the application's Rust exports.
    marchingCubes: cubeStages.length > 0,
    rustMarchingCubesFields: cubeStages.includes('batch') || cubeStages.includes('polygonize'),
    rustSkeletonPalettes: includesKernel('skeletonUpdates'),
    eulerUpdates: includesKernel('eulerUpdates') && !options.enabledLibraryKernels?.has('eulerWitnessesOnly'),
    instancedMatrixUpdates: includesKernel('instancedMatrixUpdates'),
  }) : null;
  const publicPeers = new Map();
  if (options.networkedImports && isHtml) {
    for (const [name, value] of Object.entries(importMap.imports ?? {})) {
      if (!name || name.endsWith("/") || name.startsWith("f3d-packed/") || /^(?:[./]|[a-z][\w+.-]*:)/i.test(name) ||
          typeof value !== "string" || !/^(?:\.\.?\/|\/)/.test(value)) continue;
      const url = resolveDocumentUrl(value, mapBaseUrl, documentRoot);
      if (!url.startsWith("file:") || !/\.m?js$/i.test(new URL(url).pathname)) continue;
      const id = options.rendererRoute?.targets.some(target => target.url === url) ? ROUTED_RENDERER_PREFIX + url : url;
      if (!publicPeers.has(id)) {
        const digest = createHash("sha256").update(name).digest("hex").slice(0, 16);
        publicPeers.set(id, {fileName: `f3d-public-${digest}.js`, names: []});
      }
      publicPeers.get(id).names.push(name);
    }
  }
  let bundle;
  try {
    bundle = await rollup({
      input,
      plugins: [
        {
          name: "f3d-async-module-boundaries",
          moduleParsed({ id, ast }) {
            // The generated renderer already has a dedicated chunk. Its
            // adapter probe cannot import application code or wait on an
            // application cycle. Keep the ordinary chunk layout unless a
            // real source module also has asynchronous evaluation.
            if (options.rendererRoute?.probeAdapter && id.startsWith(ROUTED_RENDERER_PREFIX)) return;
            // Await inside an async function does not suspend module evaluation.
            // Use Rollup's transformed AST so project/library transforms share
            // the same boundary as the code actually being emitted.
            walk.recursive(ast, null, {
              FunctionDeclaration() {},
              FunctionExpression() {},
              ArrowFunctionExpression() {},
              AwaitExpression() { asynchronousModules.add(id); },
              ForOfStatement(node, state, visit) {
                if (node.await) asynchronousModules.add(id);
                walk.base.ForOfStatement(node, state, visit);
              },
            });
          },
          buildEnd(error) {
            if (error) return;
            // Static importers also await an asynchronous dependency. Keeping
            // only the module containing `await` separate can still fold a
            // dependent lazy module into an earlier synchronous helper chunk.
            // Set iteration visits newly added importers, including cycles.
            for (const id of asynchronousModules)
              for (const importer of this.getModuleInfo(id)?.importers ?? [])
                asynchronousModules.add(importer);
          },
        },
        ...(routePlugin ? [routePlugin] : []),
        // Resolve the compiler-owned virtual modules before the import-map
        // resolver sees them; they are not application package/asset paths.
        ...(marchingPlugin ? [marchingPlugin] : []),
        ...commonjsPlugins({moduleSources, resolveModule: (specifier, from, request) =>
          resolveModuleSpecifier(specifier, from, importMap, {
            target, mapBaseUrl, documentRoot, packageRootUrl: options.packageRootUrl, _moduleSources: moduleSources, ...request,
          })}),
        // A worker is an independent ESM realm, not a raw URL asset and not a
        // document chunk. Do not apply the page import map or renderer route.
        moduleWorkerRollupPlugin({
          target,
          _moduleSources: moduleSources,
          prepareStandaloneWorkers: options.prepareStandaloneWorkers,
          specializeNumeric: specialization,
          _workerNumericUnits: workerNumericUnits,
          documentRoot,
          unavailableGlobals: options.workerHostBindings,
          ...(isHtml ? { documentUrl: entryUrl, documentBaseUrl: mapBaseUrl } : {}),
          resolveSourceModule: (specifier, from) => resolveModuleSpecifier(specifier, from, importMap, {
            target, mapBaseUrl, documentRoot, packageRootUrl: options.packageRootUrl, _moduleSources: moduleSources,
          }),
          resolveModule: (specifier, from) => resolveModuleSpecifier(specifier, from, {}, {
            target,
            packageRootUrl: options.packageRootUrl,
            documentRoot,
            _moduleSources: moduleSources,
          }),
        }),
        f3dRollupPlugin({
          target,
          preserveRandom: true,
          rendererTargets: route?.targets,
          rustCoreBinaryPath: rustCoreModule && fileURLToPath(new URL("./f3d_runtime_bg.wasm", rustCoreModule)),
          surfaceModule: options.surfaceModule,
          soleModuleScript,
          _numericRuntime: marchingPlugin,
          entryUrls: new Set(orderedEntryIds),
          _moduleSources: moduleSources,
          _resourceSourceSnapshots: resourceSourceSnapshots,
          _loaderDiscovery: options._loaderDiscovery,
          commonJS: true,
          importMap,
          mapBaseUrl,
          documentRoot,
          inlineModules,
          packageRootUrl: options.packageRootUrl,
          retainedModuleUrls: options.retainedModuleUrls,
          prepareStandaloneLoaders: options.prepareStandaloneLoaders,
          networkedImports: options.networkedImports,
          publicPeers,
          workerHostBindings: options.workerHostBindings,
          ...(isHtml ? { documentUrl: entryUrl } : {}),
        }),
        ...(numericPlugin ? [numericPlugin] : []),
      ],
      onwarn(warning, warn) {
        // Suppress known non-fatal warnings (e.g. eval in 3rd party libs or circular deps)
        if (warning.code === "CIRCULAR_DEPENDENCY" || warning.code === "THIS_IS_UNDEFINED") {
          return;
        }
        // Forward all other warnings honestly
        warn(warning);
      },
    });

    const { output } = await bundle.generate({
      format: "es",
      // Keep generated default-export bindings immutable so a subsequent pack
      // can prove their resource selectors without admitting authored var/let.
      generatedCode: { constBindings: true },
      // r186 applications use native import attributes; Rollup's default
      // legacy `assert` syntax is rejected by current supported hosts.
      importAttributesKey: "with",
      // Use the public module URL for the renderer's lazy import as well.
      // Two URLs would give wasm-bindgen two independent instance caches.
      ...(rustCoreModule ? {chunkFileNames: chunk =>
        chunk.facadeModuleId === rustCoreModule ? RUST_CORE_ENTRY : "[name]-[hash].js"} : {}),
      // A library called during module evaluation can import a lazy module
      // sharing one of its static helpers. Merging that helper into the caller's
      // async chunk makes the lazy module wait for the caller that awaits it.
      // Keep actual async evaluation units separate, without pulling their
      // dependencies into the same chunk. The host still owns TLA, live bindings,
      // errors and genuine source cycles; no Promise/bootstrap shim is needed.
      ...(asynchronousModules.size ? {
        onlyExplicitManualChunks: true,
        manualChunks: (id) => asynchronousModules.has(id)
          ? `f3d-async-${createHash("sha256").update(id).digest("hex").slice(0, 16)}`
          : routePlugin && id.startsWith(ROUTED_RENDERER_PREFIX) ? "f3d-renderer-runtime" : undefined,
      } : routePlugin ? {
        // Keep the renderer's optional modules independent of the application
        // entry even when startup is awaited by an external module consumer.
        manualChunks: (id) => id.startsWith(ROUTED_RENDERER_PREFIX)
          ? "f3d-renderer-runtime" : undefined,
      } : {}),
      entryFileNames: (chunk) =>
        options.retainedModuleUrls?.has(chunk.facadeModuleId)
          ? "f3d-entry-[name]-[hash].js"
          : "[name].js",
    });

    let numericReport = withWorkerReport(numericPlugin?.api.getReport());
    if (numericReport && marchingPlugin) {
      numericReport = {
        ...numericReport,
        libraryKernels: { marchingCubes: marchingPlugin.api.getReport(),
          geometryNormals: marchingPlugin.api.getGeometryNormalsReport(),
          geometryTangents: marchingPlugin.api.getGeometryTangentsReport(),
          geometryTransforms: marchingPlugin.api.getGeometryTransformsReport(),
          geometryBounds: marchingPlugin.api.getGeometryBoundsReport(),
          matrixMultiplication: marchingPlugin.api.getMatrixMultiplicationReport(),
          quaternionFlat: marchingPlugin.api.getQuaternionFlatReport(),
          animationInterpolants: marchingPlugin.api.getAnimationInterpolantsReport(),
          propertyMixers: marchingPlugin.api.getPropertyMixerReport(),
          skeletonUpdates: marchingPlugin.api.getSkeletonUpdatesReport(),
          skinnedBounds: marchingPlugin.api.getSkinnedBoundsReport(),
          transformBatches: marchingPlugin.api.getTransformBatchesReport(),
          eulerUpdates: marchingPlugin.api.getEulerUpdatesReport(),
          instancedMatrixUpdates: marchingPlugin.api.getInstancedMatrixUpdatesReport() },
      };
      const {eulerUpdates, instancedMatrixUpdates, marchingCubes} = numericReport.libraryKernels;
      for (const unit of [...eulerUpdates.modules, ...instancedMatrixUpdates.modules, ...marchingCubes.ballLoopModules]) {
        const script = inlineOrigins.get(unit.id);
        if (!script) continue;
        for (const loop of unit.loops ?? []) {
          const {start, end, line, column} = loop.sourceSpan;
          loop.documentSpan = {
            url: entryUrl, start: script.startOffset + start, end: script.startOffset + end,
            line: script.startLine + line - 1, column: line === 1 ? script.startColumn + column - 1 : column,
          };
        }
      }
      const reportAsset = output.find(
        (item) => item.type === "asset" && item.fileName === numericReport.reportFile,
      );
      if (!reportAsset) throw new Error("Numeric specialization report asset is missing");
      // This explicitly named JSON asset is not executable and has no content
      // hash in its filename. Keep emitted JSON and the build manifest identical.
      reportAsset.source = JSON.stringify(numericReport, null, 2) + "\n";
    }

    const chunks = output.filter((chunk) => chunk.type === "chunk");
    const assets = output.filter((item) => item.type === "asset");

    // Match entry chunks in exact HTML document order.
    // If an HTML document contains repeated module script references with identical URL
    // (e.g. two <script type="module" src="./same.mjs"> tags), entryFiles preserves the exact
    // 1:1 document-order mapping with duplicate file references so HTML re-emission
    // keeps both script tags pointing to the same emitted chunk, while underlying
    // chunks and files remain unique. Distinct URLs (including query variants) map to
    // their own distinct emitted chunks.
    const entryFiles = [];
    const entryChunks = [];
    const seenEntryChunks = new Set();

    for (const entryId of orderedEntryIds) {
      const chunk = chunks.find((c) => commonjsSourceUrl(c.facadeModuleId) === entryId);

      if (!chunk) {
        throw new Error(`Failed to find emitted chunk for entry module: ${entryId}`);
      }

      entryFiles.push(chunk.fileName);
      if (!seenEntryChunks.has(chunk)) {
        entryChunks.push(chunk);
        seenEntryChunks.add(chunk);
      }
    }

    const primaryChunk = entryChunks[0] || chunks[0] || null;

    // Collect all modules across all emitted chunks
    const allModules = [];
    const seenModules = new Set();
    for (const chunk of chunks) {
      for (const mod of Object.keys(chunk.modules || {})) {
        if (!seenModules.has(mod)) {
          seenModules.add(mod);
          allModules.push(mod);
        }
      }
    }

    const outputChunks = chunks.map((c) => ({
      fileName: c.fileName,
      code: c.code,
      modules: Object.keys(c.modules || {}),
      isEntry: Boolean(c.isEntry),
      isDynamicEntry: Boolean(c.isDynamicEntry),
      imports: c.imports || [],
      dynamicImports: c.dynamicImports || [],
      facadeModuleId: commonjsSourceUrl(c.facadeModuleId) || null,
    }));

    const outputAssets = assets.map((a) => ({
      fileName: a.fileName,
      name: a.name,
      source: a.source,
    }));

    const files = Object.fromEntries([
      ...chunks.map((c) => [c.fileName, c.code]),
      ...assets.map((a) => [
        a.fileName,
        typeof a.source === "string" ? a.source : Buffer.from(a.source),
      ]),
    ]);

    return {
      // Backward compatibility for single-chunk callers
      code: primaryChunk ? primaryChunk.code : "",
      modules: allModules,

      // Multi-chunk & dynamic chunk support
      isMultiChunk: chunks.length > 1,
      entryFiles,
      ...(publicPeers.size ? {publicImports: Object.fromEntries([...publicPeers].flatMap(([id, peer]) =>
        chunks.some(chunk => chunk.fileName === peer.fileName && chunk.facadeModuleId === id)
          ? peer.names.map(name => [name, peer.fileName]) : []))} : {}),
      files,
      outputChunks,
      chunks: outputChunks,
      assets: outputAssets,
      ...(numericReport ? { numericSpecialization: numericReport } : {}),
      ...(routePlugin ? { routedRendererModules: routePlugin.api.routedModules } : {}),
    };
  } finally {
    if (bundle) {
      await bundle.close();
    }
  }
}
