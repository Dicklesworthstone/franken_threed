/**
 * @file route_bridge.mjs
 * Bridge connecting module ingestion graph facts (f3d-04.1) to renderer construction routing (f3d-04.4).
 *
 * Traverses the module graph bundle emitted by buildModuleGraph to aggregate
 * application-wide static routing facts (opaque GL escapes, native context access)
 * and extract renderer construction sites into structured RouteAnalysisInput objects
 * consumed by decideRendererRoute and RendererConstructionRouter.
 */

import {pinnedRendererBuilds} from "./renderer_build_identity.mjs";

const DEFAULT_PINNED_ROOT = new URL("../../upstream/three.js/", import.meta.url).href;

const ADMITTED_BUILD_FILES = new Set([
  "build/three.cjs",
  "build/three.core.js",
  "build/three.module.js",
  "build/three.tsl.js",
  "build/three.webgpu.js",
  "build/three.webgpu.nodes.js",
]);

/**
 * Canonicalize an absolute path or URL using browser-compatible URL operations.
 * Resolves path traversals (such as `..`) in the URL pathname.
 * @param {string | null | undefined} input
 * @param {boolean} [isDirectory=false]
 * @returns {string | null} Canonical URL string without search/hash
 */
function canonicalizeUrl(input, isDirectory = false) {
  if (!input || typeof input !== "string") return null;
  let u;
  try {
    u = new URL(input);
  } catch {
    // Graph IDs are URLs or absolute filesystem paths. Do not guess a working
    // directory for relative IDs. Setting pathname escapes literal ? and #;
    // escape % first so a filename containing percent escapes stays literal.
    if (!input.startsWith("/")) return null;
    u = new URL("file:///");
    u.pathname = input.replaceAll("%", "%25");
  }
  u.search = "";
  u.hash = "";
  let href = u.href;
  if (isDirectory && !href.endsWith("/")) {
    href += "/";
  }
  return href;
}

/**
 * Check if a module URL belongs to upstream Three.js internal build artifacts.
 * Library-internal WebGL implementation calls do not count as application-level escapes (Plan §3.3).
 *
 * Uses exact canonical identity under the admitted pinned upstream package root.
 * Application files (e.g. /app/build/three.custom.js or root/src/../../app.js) are never trusted.
 *
 * @param {string} moduleId - Module identifier or file URL
 * @param {string} [packageRootUrl] - Explicit package root URL/path for callers or test fixtures
 * @returns {boolean}
 */
export function isInternalLibraryModule(moduleId, packageRootUrl = null) {
  if (!moduleId || typeof moduleId !== "string") return false;

  const root = packageRootUrl ? canonicalizeUrl(packageRootUrl, true) : DEFAULT_PINNED_ROOT;
  const mod = canonicalizeUrl(moduleId, false);
  if (!root || !mod || !mod.startsWith(root)) {
    return false;
  }

  const rel = mod.slice(root.length);
  return ADMITTED_BUILD_FILES.has(rel);
}

/**
 * Extract aggregated application-wide routing facts from an ingested module graph bundle.
 *
 * @param {Object} bundle - Module graph bundle from buildModuleGraph
 * @param {Object} [options]
 * @param {boolean} [options.includeLibraryInternalEscapes=false] - Whether to include escapes inside Three.js build files
 * @param {string} [options.packageRootUrl] - Explicit package root URL or path
 * @returns {{
 *   hasOpaqueGLEscapes: boolean,
 *   hasNativeContextAccess: boolean,
 *   escapes: Array<Object>,
 *   constructionSites: Array<{
 *     moduleId: string,
 *     constructorName: string,
 *     options: { forceWebGL: boolean, canvas: string | null },
 *     analysis: { hasOpaqueGLEscapes: boolean, hasNativeContextAccess: boolean },
 *     sourceSpan: string
 *   }>
 * }}
 */
export function extractGraphRoutingFacts(bundle, options = {}) {
  if (!bundle || typeof bundle !== "object") {
    throw new TypeError("extractGraphRoutingFacts requires a valid module graph bundle object");
  }

  const includeInternal = options.includeLibraryInternalEscapes ?? false;
  // Construction also runs directly in browsers. Only the build host can
  // resolve a relative filesystem override against its working directory.
  const root = options.packageRootUrl || options.package_root_url ||
    bundle.package_root_url || bundle.packageRootUrl || null;
  const fileUrl = root && globalThis.process?.getBuiltinModule?.("node:url");
  const packageRootUrl = fileUrl && (!URL.canParse(root) || /^[A-Za-z]:[\\/]/.test(root))
    ? fileUrl.pathToFileURL(root).href : root;
  let hasOpaqueGLEscapes = false;
  let hasNativeContextAccess = false;
  let hasUnresolvedContextAccess = false;
  const modules = Object.values(bundle.modules || {});
  // Older fact-only callers supply library paths without content hashes.
  // Ingested graphs always carry source hashes and resolved import edges.
  const pinned = modules.some(mod => mod.content_hash) ? pinnedRendererBuilds(modules) : null;
  const hasUnanalyzedModules =
    (Array.isArray(bundle.external_modules) && bundle.external_modules.length > 0) ||
    modules.some(mod => mod.analysis_complete === false || mod.dynamic_imports?.some(request => request.module_type === "unknown"));
  const escapes = [];
  const constructionSites = [];

  // Pass 1: Aggregate application-wide escapes across reachable modules
  for (const mod of modules) {
    // An installed copy needs no path hint, but verified bytes outside an
    // explicitly selected root do not belong to that package instance.
    const internal = pinned
      ? pinned.has(mod.id) && (!packageRootUrl || isInternalLibraryModule(mod.id, packageRootUrl))
      : isInternalLibraryModule(mod.id, packageRootUrl);
    if (!includeInternal && internal) {
      continue;
    }

    const facts = mod.routing_facts || mod.routingFacts || {};
    if (facts.has_opaque_gl_escapes || facts.hasOpaqueGLEscapes) {
      hasOpaqueGLEscapes = true;
    }
    if (facts.has_native_context_access || facts.hasNativeContextAccess) {
      hasNativeContextAccess = true;
    }
    if (facts.has_unresolved_context_access || facts.hasUnresolvedContextAccess) {
      hasUnresolvedContextAccess = true;
      hasNativeContextAccess = true;
    }
    if (Array.isArray(facts.escapes)) {
      for (const esc of facts.escapes) {
        escapes.push({
          ...esc,
          module_id: mod.id,
          moduleId: mod.id,
        });
      }
    }
  }

  // Pass 2: Extract construction sites with application-wide escape awareness
  for (const mod of modules) {
    const sites = mod.renderer_construction_sites || mod.rendererConstructionSites || [];
    for (const site of sites) {
      const constructorName = site.constructor_name || site.constructorName || "WebGLRenderer";
      const rawForceWebGL =
        site.force_webgl ?? site.forceWebGL ?? site.has_force_webgl ?? site.hasForceWebGL ?? false;
      const isForceWebGLUnresolved =
        site.force_webgl_unresolved ?? site.forceWebGLUnresolved ?? rawForceWebGL === "unresolved";
      const forceWebGL = isForceWebGLUnresolved ? "unresolved" : Boolean(rawForceWebGL);
      const canvasOption = site.canvas_option ?? site.canvasOption ?? null;
      const span = site.source_span || site.sourceSpan || `${mod.id}:0:0`;

      constructionSites.push({
        moduleId: mod.id,
        constructorName,
        constructor_name: constructorName,
        options: {
          forceWebGL,
          force_webgl: forceWebGL,
          forceWebGLUnresolved: isForceWebGLUnresolved,
          force_webgl_unresolved: isForceWebGLUnresolved,
          canvas: canvasOption,
        },
        analysis: {
          hasOpaqueGLEscapes,
          has_opaque_gl_escapes: hasOpaqueGLEscapes,
          hasNativeContextAccess,
          has_native_context_access: hasNativeContextAccess,
          hasUnresolvedContextAccess,
          has_unresolved_context_access: hasUnresolvedContextAccess,
          hasUnanalyzedModules,
        },
        sourceSpan: span,
        source_span: span,
      });
    }
  }

  return {
    hasOpaqueGLEscapes,
    has_opaque_gl_escapes: hasOpaqueGLEscapes,
    hasNativeContextAccess,
    has_native_context_access: hasNativeContextAccess,
    hasUnresolvedContextAccess,
    has_unresolved_context_access: hasUnresolvedContextAccess,
    hasUnanalyzedModules,
    escapes,
    constructionSites,
    construction_sites: constructionSites,
  };
}

/**
 * Prepare an array of RouteAnalysisInput objects for all renderer construction sites
 * in the module graph bundle, ready to be passed to decideRendererRoute.
 *
 * @param {Object} bundle - Ingested module graph bundle
 * @param {Object} [defaults] - Fallback options if no construction sites were statically found
 * @param {boolean} [defaults.requireConstructionSite] - Exclude hypothetical inputs during emission
 * @returns {Array<{
 *   constructorName: string,
 *   options: Object,
 *   analysis: Object,
 *   sourceSpan: string,
 *   moduleId?: string
 * }>}
 */
export function prepareRouteInputs(bundle, defaults = {}) {
  const extracted = extractGraphRoutingFacts(bundle, defaults);

  if (extracted.constructionSites.length === 0) {
    if (defaults.requireConstructionSite) return [];
    return [
      {
        constructorName: defaults.constructorName || "WebGLRenderer",
        options: defaults.options || {},
        analysis: {
          hasOpaqueGLEscapes: extracted.hasOpaqueGLEscapes,
          has_opaque_gl_escapes: extracted.hasOpaqueGLEscapes,
          hasNativeContextAccess: extracted.hasNativeContextAccess,
          has_native_context_access: extracted.hasNativeContextAccess,
          hasUnresolvedContextAccess: extracted.hasUnresolvedContextAccess,
          has_unresolved_context_access: extracted.hasUnresolvedContextAccess,
          hasUnanalyzedModules: extracted.hasUnanalyzedModules,
          ...defaults.analysis,
        },
        sourceSpan: defaults.sourceSpan || `${bundle.entry_path || "entry"}:0:0`,
      },
    ];
  }

  return extracted.constructionSites.map((site) => ({
    constructorName: site.constructorName,
    options: site.options,
    analysis: site.analysis,
    sourceSpan: site.sourceSpan,
    moduleId: site.moduleId,
  }));
}

/**
 * Statically evaluate route decisions for all construction sites in a module graph bundle.
 *
 * @param {Object} bundle - Ingested module graph bundle
 * @param {Function} decideFn - decideRendererRoute function from tools/compat/route_decider.mjs
 * @param {Object} [environment] - Host capabilities and specialization flags
 * @returns {Array<{
 *   moduleId: string,
 *   decision: { route: string, reasons: string[], sourceSpan: string }
 * }>}
 */
export function evaluateGraphRoutes(bundle, decideFn, environment = {}) {
  if (typeof decideFn !== "function") {
    throw new TypeError("evaluateGraphRoutes requires a decideRendererRoute function");
  }

  const inputs = prepareRouteInputs(bundle, environment);
  return inputs.map((input) => {
    const decision = decideFn({
      ...input,
      hostCapabilities: environment.hostCapabilities,
      specializationAvailable: environment.specializationAvailable,
      generalWebGPUAvailable: environment.generalWebGPUAvailable,
      generalWebGLAvailable: environment.generalWebGLAvailable,
    });
    return {
      moduleId: input.moduleId || bundle.entry_path || "entry",
      constructorName: input.constructorName,
      decision,
    };
  });
}

export const evaluateModuleGraphRoutes = evaluateGraphRoutes;
