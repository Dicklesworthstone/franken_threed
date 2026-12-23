/**
 * Module Graph Builder.
 * Traverses module dependencies starting from HTML or JS entry points,
 * enforces canonical URL identity (preserving distinct instances for identical bytes),
 * resolves cycles and live bindings, classifies dynamic imports,
 * and serializes a versioned structured graph consumed by route analysis.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { analyzeModuleAst } from "./ast_analyzer.mjs";
import { verifiedRendererConsumerContracts } from "./renderer_consumer_contracts.mjs";
import { closeRendererModuleOwnership } from "./renderer_module_ownership.mjs";
import { transformThreePostProcessing } from "./postprocessing_contracts.mjs";
import { transformThreeGpuComputation } from "./gpu_computation_contracts.mjs";
import { parseHtmlEntries } from "./html_parser.mjs";
import { getBaseUrl, resolveModuleSpecifier, urlToFilePath, withCanonicalPackageRoot } from "./resolver.mjs";
import { IngestionResolutionError, SCHEMA_VERSION } from "./types.mjs";
import { moduleSourcesFor } from "./module_sources.mjs";
import { createImportedStringResolver } from "./module_string_constants.mjs";
import { commonjsFormat } from "./commonjs_modules.mjs";
import { normalizeDocumentRoot, documentRelativePath } from "./document_urls.mjs";

/**
 * Computes SHA-256 hash of a string.
 * @param {string} content
 * @returns {string}
 */
function sha256(content) {
  return crypto.createHash("sha256").update(content, "utf8").digest("hex");
}

/**
 * Checks if a URL string has an external (non-filesystem) scheme.
 * @param {string} url
 * @returns {boolean}
 */
function isExternalUrl(url) {
  if (typeof url !== "string") return false;
  return url.startsWith("http://") || url.startsWith("https://") || url.startsWith("data:") || url.startsWith("node:");
}

// A module map is keyed by URL AND import type. Keep ordinary JavaScript IDs
// stable; native data modules get a typed namespace and retain their actual URL.
function moduleIdentity(url, type) {
  return ["json", "css"].includes(type) && !isExternalUrl(url) ? `${type}:${url}` : url;
}

/**
 * Finds all elementary cycles in a directed graph using DFS.
 * @param {Map<string, string[]>} adj
 * @returns {string[][]}
 */
function findCycles(adj) {
  const cycles = [];
  const visited = new Set();
  const onStack = new Set();
  const stack = [];

  function dfs(node) {
    visited.add(node);
    onStack.add(node);
    stack.push(node);

    const neighbors = adj.get(node) || [];
    for (const neighbor of neighbors) {
      if (!visited.has(neighbor)) {
        dfs(neighbor);
      } else if (onStack.has(neighbor)) {
        // Cycle detected
        const cycleStartIndex = stack.indexOf(neighbor);
        if (cycleStartIndex !== -1) {
          const cyclePath = stack.slice(cycleStartIndex);
          cyclePath.push(neighbor); // Close cycle
          cycles.push(cyclePath);
        }
      }
    }

    stack.pop();
    onStack.delete(node);
  }

  for (const node of adj.keys()) {
    if (!visited.has(node)) {
      dfs(node);
    }
  }

  return cycles;
}

/**
 * Ingests an application entry point (HTML or ESM module) and builds the complete module graph.
 *
 * @param {string} entryPath - Path to entry file (HTML or JS)
 * @param {Object} [options]
 * @param {string} [options.packageRootUrl] - Base URL for Three.js fallback
 * @param {'browser'|'node'} [options.target='browser'] - Runtime module-resolution host
 * @returns {Promise<Object>} The versioned module graph bundle
 */
export async function buildModuleGraph(entryPath, options = {}) {
  options = withCanonicalPackageRoot(options);
  const documentRoot = normalizeDocumentRoot(options.documentRoot);
  const moduleSources = moduleSourcesFor(options);
  const target = moduleSources.target ?? 'browser';
  let resolvedEntryAbs = path.resolve(entryPath);
  if (!fs.existsSync(resolvedEntryAbs)) {
    throw new Error(`Entry file does not exist: "${resolvedEntryAbs}"`);
  }
  if (target === 'node') resolvedEntryAbs = fs.realpathSync(resolvedEntryAbs);

  const entryUrl = pathToFileURL(resolvedEntryAbs).href;
  if (documentRoot) documentRelativePath(entryUrl, documentRoot);
  const isHtml = entryPath.endsWith(".html") || entryPath.endsWith(".htm");
  if (target === 'node' && (isHtml || documentRoot))
    throw new TypeError('The Node target requires a JavaScript entry without a browser document root');

  let importMap = { imports: {}, scopes: {} };
  let mapBaseUrl = entryUrl;
  const rootEntryIds = [];
  const queue = [];

  // Map of canonical URL -> ModuleNode
  const modules = new Map();
  // Keep source text only for the graph-local proof pass; it is never emitted.
  const sourceInputs = new Map();
  // Map of sha256 -> Array of canonical URLs with identical bytes
  const contentHashMap = new Map();
  // Set of canonical external URLs (http:, https:, data:)
  const externalModules = new Set();

  if (isHtml) {
    const htmlContent = fs.readFileSync(resolvedEntryAbs, "utf-8");
    const parsedHtml = parseHtmlEntries(htmlContent, entryUrl, { documentRoot });
    importMap = parsedHtml.importMap;
    mapBaseUrl = parsedHtml.baseUrl;

    for (const script of parsedHtml.moduleScripts) {
      // Preserve the script element in emitted HTML; it has no executable module.
      if (script.src === "") continue;
      rootEntryIds.push(script.id);
      queue.push({
        id: script.id,
        isInline: script.inlineContent !== null,
        inlineContent: script.inlineContent,
        offsets: script.inlineContent !== null ? {
          lineOffset: script.startLine - 1,
          columnOffset: script.startColumn - 1,
          charOffset: script.startOffset,
        } : {},
        referrerUrl: entryUrl,
      });
    }

    // Classic-only documents have no ESM roots. Their scripts and resources
    // remain source-owned and are collected by the application builder.
  } else {
    rootEntryIds.push(entryUrl);
    queue.push({
      id: entryUrl,
      isInline: false,
      inlineContent: null,
      offsets: {},
      referrerUrl: entryUrl,
    });
  }

  // Kernel selection runs before Rollup. Use the same private IDs and sources
  // for direct diagnostic imports and for the adapters' own relative imports.
  // Keep them distinct from ordinary application files with the same names.
  const runtime = options._numericRuntime;
  const runtimeIds = new Map();
  function resolveRequest(specifier, from, span, allowCommonJS = true) {
    const importer = runtimeIds.get(from);
    if (runtime && (importer || specifier.startsWith("\0"))) {
      const id = runtime.resolveId(specifier, importer);
      if (id) {
        const url = runtime.graphUrl(id);
        runtimeIds.set(url, id);
        return url;
      }
    }
    return resolveModuleSpecifier(specifier, from, importMap, {
      target, mapBaseUrl, documentRoot, _moduleSources: moduleSources,
      packageRootUrl: options.packageRootUrl, span, allowCommonJS,
    });
  }
  const importedStrings = createImportedStringResolver({
    readModule: url => url.startsWith('file:') && !['.json', '.css'].includes(path.extname(urlToFilePath(url)).toLowerCase()) &&
      commonjsFormat(url, moduleSources) === 'module' ? moduleSources.read(url).code : null,
    resolveModule: (specifier, from) => resolveRequest(specifier, from, undefined, false),
  });

  // Process module queue
  while (queue.length > 0) {
    const item = queue.shift();
    const moduleId = item.id;
    const sourceUrl = item.sourceUrl ?? moduleId;
    // Synthetic fragments distinguish inline source/cache entries. The HTML
    // document's effective base, without that fragment, is its import referrer.
    const resolutionBaseUrl = item.isInline ? mapBaseUrl : sourceUrl;
    const moduleType = item.moduleType ?? "javascript";

    if (modules.has(moduleId) || externalModules.has(moduleId)) {
      continue;
    }

    if (isExternalUrl(sourceUrl)) {
      externalModules.add(sourceUrl);
      continue;
    }

    // Keep the requested module type separate from the resource's format.
    // An untyped JSON import must still reach the host's missing-attribute
    // error, rather than a JavaScript frontend or eager syntax failure here.
    const runtimeId = runtimeIds.get(sourceUrl);
    const nativeResource = ["json", "css"].includes(moduleType) || (!item.isInline && !runtimeId &&
      [".json", ".css"].includes(path.extname(urlToFilePath(sourceUrl)).toLowerCase()));

    let sourceCode;
    let sourcePath = null;

    if (runtimeId) {
      sourceCode = runtime.load(runtimeId);
      sourcePath = sourceUrl;
    } else if (item.isInline) {
      sourceCode = moduleSources.read(sourceUrl, {source: item.inlineContent}).code;
      sourcePath = resolvedEntryAbs;
    } else {
      sourcePath = urlToFilePath(sourceUrl);
      try {
        sourceCode = nativeResource ? fs.readFileSync(sourcePath, "utf-8")
          : moduleSources.read(sourceUrl).code;
      } catch (err) {
        if (err.code === "F3D_SOURCE_TRANSFORM") throw err;
        throw new IngestionResolutionError(
          `Failed to read module source file "${sourcePath}": ${err.message}`,
          moduleId,
          item.referrerUrl,
        );
      }
    }

    const hash = sha256(sourceCode);

    // Track identical content across distinct URLs (never merge them!)
    const duplicateWith = [];
    if (contentHashMap.has(hash)) {
      const existingUrls = contentHashMap.get(hash);
      for (const existingUrl of existingUrls) {
        duplicateWith.push(existingUrl);
        // Link reciprocally
        const existingNode = modules.get(existingUrl);
        if (existingNode && !existingNode.duplicate_content_with.includes(moduleId)) {
          existingNode.duplicate_content_with.push(moduleId);
        }
      }
      existingUrls.push(moduleId);
    } else {
      contentHashMap.set(hash, [moduleId]);
    }

    // Native JSON/CSS is data, not executable JavaScript. Keep even invalid lazy
    // input unparsed: its rejection belongs to the original import() boundary.
    const sourceFormat = !nativeResource && !runtimeId ? commonjsFormat(sourceUrl, moduleSources, {inline: item.isInline}) : 'module';
    const commonJS = sourceFormat !== 'module';
    const analysis = analyzeModuleAst(nativeResource || commonJS ? "" : sourceCode, sourceUrl,
      item.offsets || {}, null, importedStrings(resolutionBaseUrl));
    if (!nativeResource && !commonJS) sourceInputs.set(moduleId, {code: sourceCode, sourceUrl, offsets: item.offsets || {}});
    if (["json", "css"].includes(moduleType)) analysis.staticExports.push({type: "default", local_name: null, localName: null});

    // Every source-bearing export is also a static module request. Keep it in
    // the same edge list used by route analysis, closure propagation and cycle
    // discovery, without inventing a local binding for a reexport.
    const staticRequests = [
      ...analysis.staticImports,
      ...analysis.staticExports
        .filter(exp => typeof exp.specifier === "string")
        .map(exp => ({
          specifier: exp.specifier,
          module_type: exp.module_type,
          sourceSpan: exp.sourceSpan,
          imported_bindings: [],
          reexport: exp,
        })),
    ].sort((a, b) => a.sourceSpan.start.offset - b.sourceSpan.start.offset);
    const resolvedStaticImports = [];
    for (const imp of staticRequests) {
      const targetType = imp.module_type ?? "javascript";
      const resolvedUrl = resolveRequest(imp.specifier, resolutionBaseUrl, imp.sourceSpan);
      const resolvedTarget = moduleIdentity(resolvedUrl, targetType);

      resolvedStaticImports.push({
        specifier: imp.specifier,
        resolved_id: resolvedTarget,
        resolved_url: resolvedUrl,
        module_type: targetType,
        source_span: imp.sourceSpan,
        imported_bindings: imp.imported_bindings ?? imp.importedBindings ?? [],
        ...(imp.reexport ? { is_reexport: true } : {}),
      });
      if (imp.reexport) {
        imp.reexport.resolved_id = resolvedTarget;
        imp.reexport.resolvedId = resolvedTarget;
      }

      // Queue target if not already visited
      if (!modules.has(resolvedTarget)) {
        queue.push({
          id: resolvedTarget,
          sourceUrl: resolvedUrl,
          moduleType: targetType,
          isInline: false,
          inlineContent: null,
          offsets: {},
          referrerUrl: moduleId,
        });
      }
    }

    // Resolve dynamic imports
    const resolvedDynamicImports = [];
    for (const dyn of analysis.dynamicImports) {
      const targetType = dyn.module_type ?? "javascript";
      if (targetType === "unknown") {
        resolvedDynamicImports.push({...dyn, resolved_id: null, resolvedId: null,
          unresolved: true, claims_closure: false, claimsClosure: false,
          error: "The dynamic import's module type is not statically known"});
        continue;
      }
      if (dyn.classification === "literal" && dyn.specifier) {
        let resolvedTarget = null;
        let resolvedUrl = null;
        try {
          resolvedUrl = resolveRequest(dyn.specifier, resolutionBaseUrl, dyn.sourceSpan);
          resolvedTarget = moduleIdentity(resolvedUrl, targetType);
        } catch (err) {
          // If literal dynamic import cannot be resolved, mark unresolved with error
          resolvedDynamicImports.push({
            classification: "literal",
            specifier: dyn.specifier,
            resolved_id: null,
            resolvedId: null,
            unresolved: true,
            claims_closure: false,
            claimsClosure: false,
            error: err.message,
            source_span: dyn.sourceSpan,
            sourceSpan: dyn.sourceSpan,
          });
          continue;
        }

        resolvedDynamicImports.push({
          classification: "literal",
          specifier: dyn.specifier,
          resolved_id: resolvedTarget,
          resolvedId: resolvedTarget,
          resolved_url: resolvedUrl,
          module_type: targetType,
          unresolved: false,
          claims_closure: true,
          claimsClosure: true,
          source_span: dyn.sourceSpan,
          sourceSpan: dyn.sourceSpan,
        });

        if (!modules.has(resolvedTarget)) {
          queue.push({
            id: resolvedTarget,
            sourceUrl: resolvedUrl,
            moduleType: targetType,
            isInline: false,
            inlineContent: null,
            offsets: {},
            referrerUrl: moduleId,
          });
        }
      } else if (dyn.classification === "finite_set" && (dyn.finite_set || dyn.specifiers)) {
        const candidates = dyn.finite_set || dyn.specifiers;
        const resolvedTargets = [];
        let allResolved = true;

        for (const cand of candidates) {
          try {
            const resolvedUrl = resolveRequest(cand, resolutionBaseUrl, dyn.sourceSpan);
            const resolvedTarget = moduleIdentity(resolvedUrl, targetType);
            resolvedTargets.push({
              specifier: cand,
              resolved_id: resolvedTarget,
              resolvedId: resolvedTarget,
              resolved_url: resolvedUrl,
              module_type: targetType,
            });
            if (!modules.has(resolvedTarget)) {
              queue.push({
                id: resolvedTarget,
                sourceUrl: resolvedUrl,
                moduleType: targetType,
                isInline: false,
                inlineContent: null,
                offsets: {},
                referrerUrl: moduleId,
              });
            }
          } catch (err) {
            allResolved = false;
            resolvedTargets.push({
              specifier: cand,
              resolved_id: null,
              resolvedId: null,
              error: err.message,
            });
          }
        }

        resolvedDynamicImports.push({
          classification: "finite_set",
          module_type: targetType,
          specifier: null,
          specifiers: candidates,
          candidates,
          finite_set: candidates,
          finiteSet: candidates,
          resolved_targets: resolvedTargets,
          resolvedTargets,
          resolved_ids: resolvedTargets.map((t) => t.resolved_id).filter(Boolean),
          resolvedIds: resolvedTargets.map((t) => t.resolvedId).filter(Boolean),
          ...(dyn.runtime_fallback ? {runtime_fallback: true, url_argument_span: dyn.url_argument_span} : {}),
          unresolved: !allResolved || dyn.runtime_fallback === true,
          claims_closure: allResolved && dyn.runtime_fallback !== true,
          claimsClosure: allResolved && dyn.runtime_fallback !== true,
          source_span: dyn.sourceSpan,
          sourceSpan: dyn.sourceSpan,
        });
      } else {
        // Nonliteral dynamic import: classify and preserve as unresolved without claiming closure
        resolvedDynamicImports.push({
          classification: dyn.classification,
          specifier: null,
          resolved_id: null,
          resolvedId: null,
          unresolved: true,
          claims_closure: false,
          claimsClosure: false,
          source_span: dyn.sourceSpan,
          sourceSpan: dyn.sourceSpan,
        });
      }
    }

    const node = {
      id: moduleId,
      source_url: sourceUrl,
      module_type: moduleType,
      ...(commonJS ? {source_format: sourceFormat, analysis_complete: false} : {}),
      content_hash: `sha256:${hash}`,
      is_inline: item.isInline,
      source_path: sourcePath,
      duplicate_content_with: duplicateWith,
      static_imports: resolvedStaticImports,
      static_exports: analysis.staticExports,
      dynamic_imports: resolvedDynamicImports,
      asset_references: analysis.assetReferences,
      classes: analysis.classDeclarations,
      ...(analysis.updateCandidates.length ? {update_candidates: analysis.updateCandidates} : {}),
      ...(analysis.updateRefusals.length ? {update_refusals: analysis.updateRefusals} : {}),
      prototype_writes: analysis.prototypeWrites,
      has_top_level_side_effects: commonJS || analysis.hasTopLevelSideEffects,
      has_live_bindings: analysis.hasLiveBindings,
      mutable_exported_bindings: analysis.mutableExportedBindings,
      renderer_construction_sites: analysis.renderer_construction_sites,
      rendererConstructionSites: analysis.renderer_construction_sites,
      routing_facts: analysis.routing_facts,
      routingFacts: analysis.routing_facts,
    };

    modules.set(moduleId, node);
  }

  // Determine tainted modules that reach external or unresolved code using a reverse-edge worklist
  const tainted = new Set();
  const incoming = new Map();

  for (const id of modules.keys()) {
    incoming.set(id, new Set());
  }

  const worklist = [];

  for (const [id, node] of modules.entries()) {
    const hasExternalStatic = node.static_imports.some((imp) => isExternalUrl(imp.resolved_id));
    const hasExternalDyn = node.dynamic_imports.some((dyn) => {
      if (dyn.unresolved) return true;
      if (dyn.resolved_id && isExternalUrl(dyn.resolved_id)) return true;
      if (dyn.resolved_targets && dyn.resolved_targets.some((t) => isExternalUrl(t.resolved_id)))
        return true;
      return false;
    });

    if (node.analysis_complete === false || hasExternalStatic || hasExternalDyn) {
      tainted.add(id);
      worklist.push(id);
    }

    for (const imp of node.static_imports) {
      if (modules.has(imp.resolved_id)) {
        incoming.get(imp.resolved_id).add(id);
      }
    }
    for (const dyn of node.dynamic_imports) {
      if (dyn.resolved_id && modules.has(dyn.resolved_id)) {
        incoming.get(dyn.resolved_id).add(id);
      }
      if (dyn.resolved_targets) {
        for (const t of dyn.resolved_targets) {
          if (t.resolved_id && modules.has(t.resolved_id)) {
            incoming.get(t.resolved_id).add(id);
          }
        }
      }
    }
  }

  while (worklist.length > 0) {
    const curr = worklist.pop();
    const dependents = incoming.get(curr) || [];
    for (const dep of dependents) {
      if (!tainted.has(dep)) {
        tainted.add(dep);
        worklist.push(dep);
      }
    }
  }

  for (const node of modules.values()) {
    for (const dyn of node.dynamic_imports) {
      if (dyn.unresolved) {
        dyn.claims_closure = false;
        dyn.claimsClosure = false;
        continue;
      }
      if (dyn.classification === "literal") {
        const target = dyn.resolved_id;
        const claims = Boolean(target && !isExternalUrl(target) && !tainted.has(target));
        dyn.claims_closure = claims;
        dyn.claimsClosure = claims;
      } else if (dyn.classification === "finite_set") {
        const targets = (dyn.resolved_targets || []).map((t) => t.resolved_id);
        const allClosed =
          targets.length > 0 && targets.every((t) => t && !isExternalUrl(t) && !tainted.has(t));
        dyn.claims_closure = allClosed;
        dyn.claimsClosure = allClosed;
      }
    }
  }

  // Only a verified dependency closure can close an imported canvas consumer.
  // Reanalyze its callers with the retained-instance contract; all other escape
  // facts and source spans are recomputed, never suppressed graph-wide.
  const consumerContracts = verifiedRendererConsumerContracts(modules, {externalModules});
  for (const [id, contract] of consumerContracts) {
    const input = sourceInputs.get(id);
    if (!input) continue;
    const analysis = analyzeModuleAst(input.code, input.sourceUrl, input.offsets, contract);
    const node = modules.get(id);
    node.routing_facts = node.routingFacts = analysis.routing_facts;
  }
  for (const [id, record] of consumerContracts.postprocessingSources ?? []) {
    if (!record.transform) continue;
    const input = sourceInputs.get(id), node = modules.get(id);
    const code = transformThreePostProcessing(input.code, record);
    node.routing_facts = node.routingFacts = analyzeModuleAst(code, input.sourceUrl).routing_facts;
    node.postprocessing_transform = record;
  }
  for (const [id, record] of consumerContracts.gpuComputationSources ?? []) {
    const input = sourceInputs.get(id), node = modules.get(id);
    const code = transformThreeGpuComputation(input.code, record);
    const contract = {bindings: new Map(), namespaces: new Map(), reexports: new Set(), sourceConsumer: 'gpu-computation'};
    node.routing_facts = node.routingFacts = analyzeModuleAst(code, input.sourceUrl, {}, contract).routing_facts;
    node.gpu_computation_transform = record;
  }

  await closeRendererModuleOwnership(modules, sourceInputs, rootEntryIds, {
    packageRootUrl: options.packageRootUrl, externalModules,
  });

  // Build adjacency map for cycle detection
  const adjacency = new Map();
  for (const [id, node] of modules.entries()) {
    const targets = node.static_imports.map((i) => i.resolved_id);
    adjacency.set(id, targets);
  }

  const cycles = findCycles(adjacency);

  // Compute summary stats
  let totalStaticImports = 0;
  let totalDynamicImports = 0;
  let unresolvedDynamicImports = 0;
  let identicalContentPairs = 0;
  let totalRendererConstructionSites = 0;
  let totalUnresolvedNativeContextAccess = 0;
  let totalUnresolvedForceWebGL = 0;

  for (const node of modules.values()) {
    totalStaticImports += node.static_imports.length;
    totalDynamicImports += node.dynamic_imports.length;
    unresolvedDynamicImports += node.dynamic_imports.filter((d) => d.unresolved).length;
    totalRendererConstructionSites += node.renderer_construction_sites
      ? node.renderer_construction_sites.length
      : 0;
    const facts = node.routing_facts || node.routingFacts;
    if (facts && (facts.has_unresolved_context_access || facts.hasUnresolvedContextAccess)) {
      totalUnresolvedNativeContextAccess++;
    }
    const sites = node.renderer_construction_sites || node.rendererConstructionSites;
    if (sites) {
      for (const site of sites) {
        if (
          site.forceWebGL === "unresolved" ||
          site.force_webgl === "unresolved" ||
          site.forceWebGLUnresolved ||
          site.force_webgl_unresolved
        ) {
          totalUnresolvedForceWebGL++;
        }
      }
    }
    if (node.duplicate_content_with.length > 0) {
      identicalContentPairs += node.duplicate_content_with.length;
    }
  }

  // Deduplicate pair count (each pair counted twice)
  identicalContentPairs = Math.floor(identicalContentPairs / 2);

  const bundle = {
    schema_version: SCHEMA_VERSION,
    ...(options.packageRootUrl ? {package_root_url: options.packageRootUrl} : {}),
    target,
    entry_type: isHtml ? "html" : "module",
    entry_path: resolvedEntryAbs,
    root_entries: rootEntryIds,
    import_map: importMap,
    external_modules: Array.from(externalModules).sort(),
    modules: Object.fromEntries(modules.entries()),
    cycles,
    summary: {
      total_modules: modules.size,
      total_external_modules: externalModules.size,
      total_static_imports: totalStaticImports,
      total_dynamic_imports: totalDynamicImports,
      unresolved_dynamic_imports: unresolvedDynamicImports,
      cycles_count: cycles.length,
      identical_content_pairs: identicalContentPairs,
      total_renderer_construction_sites: totalRendererConstructionSites,
      total_unresolved_native_context_access: totalUnresolvedNativeContextAccess,
      totalUnresolvedNativeContextAccess,
      total_unresolved_force_webgl: totalUnresolvedForceWebGL,
      totalUnresolvedForceWebGL,
    },
  };

  return bundle;
}
