/**
 * Finite document-relative resource discovery for source-identified Three loaders.
 * This pass copies bytes at their authored URLs; it does not rewrite loading calls,
 * intercept requests, evaluate application code, or change LoadingManager behavior.
 */
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as walk from "acorn-walk";
import { classifyImportType, createDynamicImportClassifier } from "./ast_analyzer.mjs";
import { isInternalLibraryModule } from "./route_bridge.mjs";
import { isInspectorExtensionHost } from "./inspector_extension_imports.mjs";
import { gltfAssetUris } from "./pack_gltf.mjs";
import { fbxLoaderAssets } from "./pack_fbx.mjs";
import { colladaAssetUris } from "./pack_collada.mjs";
import { tdsAssetUris } from "./pack_tds.mjs";
import { vrmlAssetUris } from "./pack_vrml.mjs";
import { materialxAssetUris } from "./pack_materialx.mjs";
import { collectLDrawPartAssets } from "./pack_ldraw.mjs";
import { isRootRelativeDocumentUrl, normalizeDocumentRoot, resolveDocumentUrl } from "./document_urls.mjs";

const PINNED_ROOT = new URL("../../upstream/three.js/", import.meta.url).href;
const NODE_LOADERS = new Set(["NodeLoader", "NodeMaterialLoader", "NodeObjectLoader"]);
const CORE_LOADERS = new Set([
  "TextureLoader", "CubeTextureLoader", "ImageLoader", "ImageBitmapLoader",
  "FileLoader", "AudioLoader", "BufferGeometryLoader", "ObjectLoader",
  "AnimationLoader", "MaterialLoader", ...NODE_LOADERS,
]);
const OBJECT_LOADERS = new Set(["ObjectLoader", "NodeObjectLoader"]);
// Collada's result exposes no manager. KMZ uses the supplied manager only
// for the archive request and creates its own manager for the Collada scene.
// Single-file asset loaders below return textures/geometries/fonts with no manager handle.
const PRIVATE_MANAGER_LOADERS = new Set([
  ...CORE_LOADERS, "ColladaLoader", "KMZLoader", "ThreeMFLoader", "FBXLoader",
  "EXRLoader", "HDRLoader", "RGBELoader", "OBJLoader", "STLLoader", "PLYLoader",
  "FontLoader", "SVGLoader", "TGALoader", "DDSLoader", "KTXLoader",
]);
const MANAGER_CALLBACKS = new Set(["onStart", "onLoad", "onProgress", "onError"]);
const SETTINGS = new Set(["setPath", "setResourcePath", "setCrossOrigin", "setWithCredentials", "setRequestHeader"]);
// These dictionaries configure the retained parser, not the request URL. Keep
// their objects, registered constructors and UUID lookups in the application.
const CORE_SETTINGS = new Map([
  ["FileLoader", new Set(["setResponseType", "setMimeType"])],
  ["ImageBitmapLoader", new Set(["setOptions"])],
  ["MaterialLoader", new Set(["setTextures"])],
  ["NodeLoader", new Set(["setTextures", "setNodes"])],
  ["NodeMaterialLoader", new Set(["setTextures", "setNodes", "setNodeMaterials"])],
  ["NodeObjectLoader", new Set(["setNodes", "setNodeMaterials"])],
]);
const CORE_USES = new Map([
  ["AnimationLoader", new Set(["parse"])],
  ["MaterialLoader", new Set(["parse"])],
  ["NodeLoader", new Set(["parse", "parseNodes"])],
  ["NodeMaterialLoader", new Set(["parse"])],
  ["NodeObjectLoader", new Set(["parse", "parseAsync"])],
]);
// These pinned loaders fetch one source file; their parsers do not fetch model
// sidecars. OBJ's material creator executes upstream and has its own MTL closure.
// The setters below change decoding, not the URL, and still execute upstream.
const SINGLE_FILE_ADDONS = new Map([
  ["HDRLoader", new Set(["setDataType"])],
  ["RGBELoader", new Set(["setDataType"])],
  ["EXRLoader", new Set(["setDataType", "setOutputFormat", "setPart"])],
  ["UltraHDRLoader", new Set(["setDataType"])],
  ["IESLoader", new Set()],
  ["FontLoader", new Set()],
  ["TTFLoader", new Set()],
  ["SVGLoader", new Set()],
  ["AMFLoader", new Set()],
  ["MD2Loader", new Set()],
  ["MDDLoader", new Set()],
  ["PVRLoader", new Set()],
  ["TIFFLoader", new Set()],
  ["LUTImageLoader", new Set()],
  ["STLLoader", new Set()],
  ["PLYLoader", new Set(["setPropertyNameMapping", "setCustomPropertyNameMapping"])],
  ["GaussianSplatPLYLoader", new Set()],
  ["SPLATLoader", new Set()],
  ["SPZLoader", new Set()],
  ["KSPLATLoader", new Set()],
  ["OBJLoader", new Set(["setMaterials"])],
  ["PCDLoader", new Set()],
  ["VTKLoader", new Set()],
  ["XYZLoader", new Set()],
  ["BVHLoader", new Set()],
  ["GCodeLoader", new Set()],
  ["PDBLoader", new Set()],
  ["DDSLoader", new Set()],
  ["KTXLoader", new Set()],
  ["TGALoader", new Set()],
  ["NRRDLoader", new Set(["setSegmentation"])],
  ["VOXLoader", new Set()],
  ["LUTCubeLoader", new Set(["setType"])],
  ["LUT3dlLoader", new Set(["setType"])],
  // The archive owns its model parts and images. The retained parser creates
  // their Blob URLs; no ZIP contents are extracted or rewritten by packaging.
  ["ThreeMFLoader", new Set()],
]);
// These source-defined switches affect decoding only, including changes made
// while a load is pending. Their original reads and writes stay in the source.
const BOOLEAN_OPTIONS = new Map([
  ["TTFLoader", new Set(["reversed"])],
  ["LUTImageLoader", new Set(["flip"])],
  ["FBXLoader", new Set(["trimAnimationClips"])],
  ["TDSLoader", new Set(["debug"])],
  ["PCDLoader", new Set(["littleEndian"])],
  ["BVHLoader", new Set(["animateBonePositions", "animateBoneRotations"])],
  ["GCodeLoader", new Set(["splitLayer"])],
  ["LDrawLoader", new Set(["smoothNormals"])],
  ["NRRDLoader", new Set(["segmentation"])],
]);
const CUBE_URL_LOADERS = new Set(["CubeTextureLoader", "HDRCubeTextureLoader", "DDSLoader", "KTXLoader", "PVRLoader"]);
const MD2_CHARACTER_HELPERS = new Set(["MD2Character", "MD2CharacterComplex"]);
const TEXTURE_DATA_TYPES = new Set(["FloatType", "HalfFloatType", "UnsignedByteType"]);
const DATA_TYPE_LOADERS = new Set(["IESLoader", "LUTCubeLoader", "LUT3dlLoader"]);
const ADDON_FILES = new Map([["ThreeMFLoader", "3MFLoader.js"], ["Rhino3dmLoader", "3DMLoader.js"]]);
const RHINO_LIBRARIES = ["rhino3dm.js", "rhino3dm.wasm"];
const ADDON_SETTINGS = new Map([
  ...SINGLE_FILE_ADDONS,
  ["HDRCubeTextureLoader", new Set(["setDataType"])],
  ["MTLLoader", new Set(["setMaterialOptions"])],
  ["FBXLoader", new Set()],
  ["ColladaLoader", new Set()],
  // Copy the archive intact. The retained parser selects the KML model and
  // resolves embedded images through its own URL modifier.
  ["KMZLoader", new Set()],
  ["TDSLoader", new Set()],
  ["VRMLLoader", new Set()],
  ["MaterialXLoader", new Set()],
  // Self-contained USDZ archives keep their layers and images inside the ZIP.
  // Loose USD layers may still need runtime resources, so these are not in the
  // single-file family above. Their retained parsers also accept runtime bytes.
  ["USDLoader", new Set()],
  ["USDZLoader", new Set()],
  // Packed MPD sections and finite local part libraries retain the source
  // loader's parser, cache and trial-and-error path search.
  ["LDrawLoader", new Set(["setConditionalLineMaterial", "setPartsLibraryPath", "setFileMap",
    "setMaterials", "addMaterials", "clearMaterials", "addDefaultMaterials", "addMaterial"])],
  ["GLTFLoader", new Set(["setDRACOLoader", "setKTX2Loader", "setMeshoptDecoder"])],
  ["DRACOLoader", new Set(["setDecoderPath", "setDecoderConfig", "setWorkerLimit", "preload"])],
  ["KTX2Loader", new Set(["setTranscoderPath", "setWorkerLimit", "detectSupport"])],
  ["Rhino3dmLoader", new Set(["setLibraryPath", "setWorkerLimit", "setSubdivisionLevel"])],
]);
const ADDON_USES = new Map([
  ["GLTFLoader", new Set(["parse", "parseAsync"])],
  ["DRACOLoader", new Set(["parse", "decodeDracoFile", "decodeGeometry"])],
  ["KTX2Loader", new Set(["parse", "init", "detectSupportAsync"])],
  ["MTLLoader", new Set(["parse"])],
  ["FBXLoader", new Set(["parse"])],
  ["ColladaLoader", new Set(["parse"])],
  ["KMZLoader", new Set(["parse"])],
  ["TDSLoader", new Set(["parse"])],
  ["VRMLLoader", new Set(["parse"])],
  ["MaterialXLoader", new Set(["parse", "parseBuffer"])],
  ["USDLoader", new Set(["parse"])],
  ["USDZLoader", new Set(["parse"])],
  ["LDrawLoader", new Set(["parse", "preloadMaterials"])],
  ["Rhino3dmLoader", new Set(["parse", "parseAsync", "decodeObjects"])],
]);
const ALL_SETTINGS = new Set([...SETTINGS, ...[...CORE_SETTINGS.values(), ...ADDON_SETTINGS.values()].flatMap(value => [...value])]);
const isSetting = (loader, method) => SETTINGS.has(method) || CORE_SETTINGS.get(loader)?.has(method) || ADDON_SETTINGS.get(loader)?.has(method);
const isUse = (loader, method) => ["load", "loadAsync", "dispose"].includes(method) ||
  CORE_USES.get(loader)?.has(method) || (SINGLE_FILE_ADDONS.has(loader) && method === "parse") || ADDON_USES.get(loader)?.has(method);
const FUNCTION_TYPES = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
const SCOPE_TYPES = new Set([
  "Program", "BlockStatement", "StaticBlock", "SwitchStatement", "CatchClause",
  "ForStatement", "ForInStatement", "ForOfStatement", "ClassDeclaration", "ClassExpression",
  ...FUNCTION_TYPES,
]);
const LIMIT = 128;

function names(pattern, result = []) {
  if (!pattern) return result;
  if (pattern.type === "Identifier") result.push(pattern.name);
  else if (pattern.type === "RestElement") names(pattern.argument, result);
  else if (pattern.type === "AssignmentPattern") names(pattern.left, result);
  else if (pattern.type === "ArrayPattern") for (const element of pattern.elements) names(element, result);
  else if (pattern.type === "ObjectPattern") for (const property of pattern.properties) names(property.value ?? property.argument, result);
  return result;
}

function memberName(node) {
  if (node?.type !== "MemberExpression" || node.optional) return null;
  if (!node.computed && node.property.type === "Identifier") return node.property.name;
  return node.computed && node.property.type === "Literal" && typeof node.property.value === "string"
    ? node.property.value : null;
}

function canonicalUrl(value) {
  const url = value.startsWith("file:") ? new URL(value) : pathToFileURL(path.resolve(value));
  url.search = "";
  url.hash = "";
  return url.href;
}

function relativeUrl(value) {
  const text = value.trim();
  return text !== "" && !/^(?:[/#]|[a-z][a-z0-9+.-]*:)/i.test(text);
}

/** Shared admission for retained and bundled scripts in one document. */
export function createThreeLoaderDiscovery() {
  const sources = new Map(), requests = new Map(), emitted = new Set();
  let defaultManagerExposed = false, managerConstructorExposed = false;
  return {
    add(ast, options) {
      const id = options.moduleUrl, key = `${options.sourceType ?? "module"}:${id}`;
      if (typeof options.source === "string" && sources.get(key) === options.source) return;
      sources.set(key, options.source);
      emitted.delete(key);
      const found = findThreeLoaderRequests(ast, {...options,
        onDefaultManagerExposure: () => {
          // In networked HTML the Inspector can still load user extensions.
          // Keep the application's authored files available as hints. The
          // native manager resolves first and unmapped URLs still use HTTP.
          if (!options.networkedHtml || !isInspectorExtensionHost(options.source)) defaultManagerExposed = true;
          options.onDefaultManagerExposure?.();
        },
        onManagerConstructorExposure: () => { managerConstructorExposed = true; options.onManagerConstructorExposure?.(); },
      });
      if (found.length) requests.set(key, {id, requests: found});
      else requests.delete(key);
    },
    exposeManagers() { defaultManagerExposed = true; managerConstructorExposed = true; },
    markEmitted() { for (const key of requests.keys()) emitted.add(key); },
    entries({unemitted = false} = {}) {
      return defaultManagerExposed ? [] : [...requests].filter(([key]) => !unemitted || !emitted.has(key)).map(([, {id, requests}]) => ({id,
        requests: managerConstructorExposed ? requests.filter(request => !request.localManager) : requests}));
    },
  };
}

/** Returns finite load requests, following lexical bindings without guessing names. */
export function findThreeLoaderRequests(ast, { resolveModule, packageRootUrl, ownsInstalledLoaders, onDefaultManagerExposure, onManagerConstructorExposure, moduleUrl, source, sourceType = "module", resolveImportedString = null, workerLoaders = null, onUnresolvedWorkerLoader = null, unconsumedEntry = false, networkedHtml = false } = {}) {
  const root = packageRootUrl ? canonicalUrl(packageRootUrl).replace(/\/?$/, "/") : PINNED_ROOT;
  const currentModule = moduleUrl ? canonicalUrl(moduleUrl) : null;
  const coreBuild = id => isInternalLibraryModule(id, root) || ownsInstalledLoaders?.(id);
  // These exact retained modules forward the singleton as a source-owned
  // fallback. Loader's internal assignment is not an application escape;
  // application reads of a loader's manager still use the checks below.
  // A modified module or an identically named file keeps the escape rule.
  const pinnedMtl = currentModule === root + "examples/jsm/loaders/MTLLoader.js" ||
    (currentModule?.endsWith("/examples/jsm/loaders/MTLLoader.js") && ownsInstalledLoaders?.addon?.(moduleUrl) === "MTLLoader");
  const managerFallbackHash = currentModule === root + "src/loaders/Loader.js"
    ? "951f06ea3126819c2ccceea3db3fbeaaaf8159fde3edfd4a6119a4d59e5b7abc"
    : pinnedMtl
      ? "f1f8f0c6fcfa09671cb609954ea436521d835606853c110c5aff2dc8188f5e61" : null;
  if (managerFallbackHash && typeof source === "string" &&
      createHash("sha256").update(source).digest("hex") === managerFallbackHash) return [];
  // Static imports, awaited namespaces and import().then callbacks share one
  // source-identity proof. Names and user-created objects never establish it.
  const loaderValues = new Map([...CORE_LOADERS, ...ADDON_SETTINGS.keys(), "LoadingManager"].map(loader => [loader, {loader}]));
  const md2CharacterValues = new Map([...MD2_CHARACTER_HELPERS].map(name => [name, {md2Character: name}]));
  if (workerLoaders) loaderValues.set("Loader", {loader: "Loader"});
  const managerValue = {manager: true}, dataTypeValue = {textureDataType: true}, guiValue = {}, inspectorValue = {};
  const namespaces = new Map();
  let externalModule = false;
  const namespaceFor = specifier => {
    let id, resolved;
    try { id = resolveModule(specifier); resolved = canonicalUrl(id); }
    catch (error) { if (error.code === "F3D_SOURCE_TRANSFORM") throw error; return null; }
    if (/^[a-z][a-z0-9+.-]*:/i.test(id) && !id.startsWith("file:")) externalModule = true;
    if (namespaces.has(resolved)) return namespaces.get(resolved);
    const members = new Map();
    if (networkedHtml && resolved === root + "examples/jsm/inspector/Inspector.js") members.set("Inspector", inspectorValue);
    if (resolved === root + "examples/jsm/libs/lil-gui.module.min.js" || ownsInstalledLoaders?.gui?.(id)) {
      members.set("GUI", guiValue);
      members.set("default", guiValue);
    }
    const core = coreBuild(id) && !resolved.endsWith("/build/three.tsl.js");
    if (core) for (const loader of CORE_LOADERS) members.set(loader, loaderValues.get(loader));
    if (workerLoaders && (core || resolved === root + "src/loaders/Loader.js")) members.set("Loader", loaderValues.get("Loader"));
    if (core || resolved === root + "src/loaders/LoadingManager.js") {
      members.set("LoadingManager", loaderValues.get("LoadingManager"));
      members.set("DefaultLoadingManager", managerValue);
    }
    if (core || resolved === root + "src/constants.js")
      for (const name of TEXTURE_DATA_TYPES) members.set(name, dataTypeValue);
    for (const loader of CORE_LOADERS) {
      const nodeLoader = NODE_LOADERS.has(loader);
      if (resolved === root + `src/loaders/${nodeLoader ? "nodes/" : ""}${loader}.js`)
        members.set(nodeLoader ? "default" : loader, loaderValues.get(loader));
    }
    const installedAddon = resolved.startsWith(root) ? null : ownsInstalledLoaders?.addon?.(id);
    for (const loader of ADDON_SETTINGS.keys())
      if (loader === installedAddon || resolved === root + "examples/jsm/Addons.js" ||
          resolved === root + `examples/jsm/loaders/${ADDON_FILES.get(loader) ?? loader + ".js"}`)
        members.set(loader, loaderValues.get(loader));
    for (const name of MD2_CHARACTER_HELPERS)
      if (resolved === root + "examples/jsm/Addons.js" || resolved === root + `examples/jsm/misc/${name}.js`)
        members.set(name, md2CharacterValues.get(name));
    const value = members.size ? {members, managerNamespace: members.has("LoadingManager"),
      defaultNamespace: members.has("DefaultLoadingManager")} : null;
    namespaces.set(resolved, value);
    return value;
  };
  let managerReexported = false, defaultManagerReexported = false;
  // Pinned entry points forward their own exports as library structure.
  const libraryModule = currentModule && (coreBuild(moduleUrl) || currentModule.startsWith(root + "src/"));
  const importedBindings = new Map();
  for (const node of ast.body) {
    if (node.type === "ImportDeclaration") {
      const namespace = classifyImportType(node) === "javascript" ? namespaceFor(node.source.value) : null;
      for (const specifier of node.specifiers) importedBindings.set(specifier.local.name, {kind: "import",
        value: specifier.type === "ImportNamespaceSpecifier" ? namespace :
          namespace?.members.get(specifier.type === "ImportDefaultSpecifier" ? "default" : specifier.imported.name ?? specifier.imported.value)});
    }
    if ((!libraryModule || workerLoaders) && ["ExportNamedDeclaration", "ExportAllDeclaration"].includes(node.type) && node.source) {
      const namespace = namespaceFor(node.source.value);
      if (node.type === "ExportAllDeclaration") {
        if (workerLoaders && [...namespace?.members.values() ?? []].some(value => value.loader && value.loader !== "LoadingManager"))
          onUnresolvedWorkerLoader?.("Worker loader constructors are re-exported");
        managerReexported ||= namespace?.managerNamespace === true;
        defaultManagerReexported ||= namespace?.defaultNamespace === true;
      } else for (const specifier of node.specifiers) {
        const value = namespace?.members.get(specifier.local.name ?? specifier.local.value);
        if (workerLoaders && value?.loader && value.loader !== "LoadingManager")
          onUnresolvedWorkerLoader?.(`${value.loader} is re-exported from a worker module`);
        managerReexported ||= value?.loader === "LoadingManager";
        defaultManagerReexported ||= value?.manager === true;
      }
    }
  }
  if (![...importedBindings.values()].some(binding => binding.value)) {
    let dynamic = false, dynamicScope = false;
    walk.simple(ast, {
      ImportExpression() { dynamic = true; },
      WithStatement() { dynamicScope = true; },
    });
    if (!dynamic && !dynamicScope) {
      if (defaultManagerReexported || externalModule) onDefaultManagerExposure?.();
      if (managerReexported || externalModule) onManagerConstructorExposure?.();
      return [];
    }
  }
  const ancestorsByNode = new WeakMap(), scopes = new Map(), calls = [], declarationIdentifiers = new WeakSet();
  const put = (scope, name, binding) => {
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    scopes.get(scope).set(name, binding);
  };
  const containing = (ancestors, predicate) => [...ancestors].reverse().find(predicate);
  const bindPattern = (scope, pattern, binding, projection = []) => {
    if (!pattern) return;
    if (pattern.type === "Identifier") {
      declarationIdentifiers.add(pattern);
      const redeclared = binding.kind === "parameter" && scopes.get(scope)?.has(pattern.name);
      put(scope, pattern.name, {...binding, redeclared, valueInit: binding.init,
        init: projection?.length === 0 ? binding.init : null, projection});
    } else if (pattern.type === "ObjectPattern") {
      for (const property of pattern.properties) {
        const key = property.type === "Property" && !property.computed ? property.key.name ?? property.key.value :
          property.type === "Property" && property.key.type === "Literal" ? property.key.value : null;
        bindPattern(scope, property.value ?? property.argument, binding,
          projection && typeof key === "string" ? [...projection, key] : null);
      }
    } else if (pattern.type === "ArrayPattern") {
      for (const element of pattern.elements) bindPattern(scope, element, binding, null);
    } else if (pattern.type === "AssignmentPattern") bindPattern(scope, pattern.left, binding, null);
    else if (pattern.type === "RestElement") bindPattern(scope, pattern.argument, binding, null);
  };
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    ancestorsByNode.set(node, ancestors.slice());
    const parents = ancestors.slice(0, -1);
    if (node.type === "ImportDeclaration") {
      for (const specifier of node.specifiers)
        put(ast, specifier.local.name, importedBindings.get(specifier.local.name) ?? {kind: "import"});
    } else if (node.type === "VariableDeclaration") {
      const parent = parents.at(-1);
      const forOf = parent?.type === "ForOfStatement" && parent.left === node ? parent : null;
      const forIn = parent?.type === "ForInStatement" && parent.left === node ? parent : null;
      const forLoop = parent?.type === "ForStatement" && parent.init === node ? parent : null;
      for (const declaration of node.declarations) {
        const scope = containing(parents, parent => node.kind === "var"
          ? FUNCTION_TYPES.has(parent.type) || parent.type === "Program" : SCOPE_TYPES.has(parent.type));
        bindPattern(scope, declaration.id, {kind: node.kind, init: declaration.init, declaration, forOf, forIn, forLoop});
      }
    } else if (FUNCTION_TYPES.has(node.type)) {
      for (let index = 0; index < node.params.length; index++)
        bindPattern(node, node.params[index], {kind: "parameter", function: node, parameterIndex: index});
      if (node.id) {
        // Include references inside a declaration (recursion or escape) when
        // checking whether every caller supplies a known loader URL.
        const binding = {kind: "function", function: node};
        declarationIdentifiers.add(node.id);
        put(node, node.id.name, binding);
        if (node.type === "FunctionDeclaration") put(containing(parents, parent => SCOPE_TYPES.has(parent.type)), node.id.name, binding);
      }
    } else if (node.type === "CatchClause") {
      for (const name of names(node.param)) put(node, name, {kind: "catch"});
    } else if (node.type === "ClassDeclaration" || node.type === "ClassExpression") {
      if (node.id) {
        put(node, node.id.name, {kind: "class"});
        if (node.type === "ClassDeclaration") put(containing(parents, parent => SCOPE_TYPES.has(parent.type)), node.id.name, {kind: "class"});
      }
    }
    if (node.type === "CallExpression") calls.push(node);
  });
  const lookup = (name, node) => {
    for (const parent of [...(ancestorsByNode.get(node) ?? [])].reverse()) {
      const binding = scopes.get(parent)?.get(name);
      if (binding) return binding;
    }
    return null;
  };
  const refs = new Map();
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    if (node.type !== "Identifier") return;
    const binding = lookup(node.name, node);
    if (!binding) return;
    const parent = ancestors.at(-2);
    if (declarationIdentifiers.has(node) || parent?.type === "VariableDeclarator" && parent.id === node) return;
    if (parent?.type === "MemberExpression" && parent.property === node && !parent.computed) return;
    if (!refs.has(binding)) refs.set(binding, []);
    refs.get(binding).push({node, parent, ancestors: ancestors.slice()});
  });
  const exported = new Set();
  for (const node of ast.body) {
    if (node.type !== "ExportNamedDeclaration" || node.source) continue;
    const locals = node.specifiers.map(specifier => specifier.local.name);
    if (node.declaration?.type === "VariableDeclaration")
      for (const declaration of node.declaration.declarations) names(declaration.id, locals);
    for (const name of locals) exported.add(lookup(name, ast));
  }
  // Use the same finite-string classifier as the module/resource closure.
  const classifyString = createDynamicImportClassifier(ast, resolveImportedString);
  const finite = node => {
    const value = classifyString(node);
    return value.classification === "literal" ? [value.specifier] :
      value.classification === "finite_set" ? value.candidates : null;
  };
  const namespaceMemberName = node => {
    if (node?.type !== "MemberExpression") return null;
    if (!node.computed && node.property.type === "Identifier") return node.property.name;
    const candidates = finite(node.property);
    return candidates?.length === 1 ? candidates[0] : null;
  };
  const sameValue = (left, right) => left === right || Boolean(left?.members && right?.members &&
    left.members.size === right.members.size && [...left.members].every(([name, value]) => right.members.get(name) === value));
  const importNamespace = (node, active = new Set()) => {
    if (active.size >= 64) return null;
    if (node?.type === "ImportExpression" && classifyImportType(node) === "javascript") {
      const candidates = finite(node.source);
      if (!candidates?.length) return null;
      const values = candidates.map(namespaceFor);
      return values[0] && values.every(value => sameValue(value, values[0])) ? values[0] : null;
    }
    if (node?.type === "Identifier") {
      const binding = lookup(node.name, node);
      if (binding?.kind === "const" && binding.projection?.length === 0 && !active.has(binding))
        return importNamespace(binding.init, new Set(active).add(binding));
    }
    if (node?.type === "SequenceExpression") return importNamespace(node.expressions.at(-1), active);
    return null;
  };
  const namespacePattern = pattern => !pattern || pattern.type === "Identifier" ||
    pattern.type === "ObjectPattern" && pattern.properties.every(property => property.type === "Property" &&
      (!property.computed || property.key.type === "Literal" && typeof property.key.value === "string") && property.value.type === "Identifier");
  const callbackNamespace = fn => {
    const call = ancestorsByNode.get(fn)?.at(-2);
    return call?.type === "CallExpression" && !call.optional && call.arguments[0] === fn &&
      memberName(call.callee) === "then" ? importNamespace(call.callee.object) : null;
  };
  const parameterChanged = binding => binding.redeclared || (refs.get(binding) ?? []).some(({node, parent, ancestors}) =>
    parent?.type === "AssignmentExpression" && parent.left === node || parent?.type === "UpdateExpression" ||
    ancestors.some(ancestor => ["AssignmentPattern", "ObjectPattern", "ArrayPattern", "ForOfStatement", "ForInStatement"].includes(ancestor.type)));
  const bindingValue = (binding, active = new Set()) => {
    if (!binding || active.has(binding) || active.size >= 64) return null;
    if (binding.value) return binding.value;
    const next = new Set(active).add(binding);
    let value;
    if (binding.kind === "const") value = valueOf(binding.valueInit, next);
    else if (binding.kind === "parameter" && binding.parameterIndex === 0) {
      // Callback parameters are mutable bindings. Reassignment prevents using
      // the fulfilled namespace as the identity of later constructor reads.
      if (parameterChanged(binding)) return null;
      value = callbackNamespace(binding.function);
    }
    for (const member of binding.projection ?? [null]) value = value?.members?.get(member);
    return value ?? null;
  };
  const valueOf = (node, active = new Set()) => {
    if (node?.type === "Literal" && typeof node.value === "number" && Number.isFinite(node.value)) return dataTypeValue;
    if (node?.type === "Identifier") return bindingValue(lookup(node.name, node), active);
    if (node?.type === "AwaitExpression") return importNamespace(node.argument, active);
    if (node?.type === "MemberExpression") return valueOf(node.object, active)?.members?.get(namespaceMemberName(node)) ?? null;
    if (node?.type === "SequenceExpression") return valueOf(node.expressions.at(-1), active);
    if (node?.type === "ConditionalExpression") {
      const consequent = valueOf(node.consequent, active), alternate = valueOf(node.alternate, active);
      return consequent && sameValue(consequent, alternate) ? consequent : null;
    }
    return null;
  };
  const defaultLoader = (node, active = new Set()) => {
    if (active.size >= 64) return null;
    if (node?.type === "NewExpression") {
      const loader = valueOf(node.callee)?.loader;
      const argument = node.arguments[0];
      const omitted = node.arguments.length === 0 || node.arguments.length === 1 &&
        (argument.type === "Identifier" && argument.name === "undefined" && !lookup(argument.name, argument) ||
         argument.type === "UnaryExpression" && argument.operator === "void");
      return omitted && loader && loader !== "LoadingManager" ? loader : null;
    }
    if (node?.type === "Identifier") {
      const binding = lookup(node.name, node);
      if (binding?.kind === "const" && !active.has(binding))
        return defaultLoader(binding.init, new Set(active).add(binding));
    }
    if (node?.type === "CallExpression") {
      const loader = defaultLoader(node.callee?.object, active);
      if (loader && isSetting(loader, memberName(node.callee))) return loader;
    }
    return null;
  };
  const identityObservation = parent => parent?.type === "BinaryExpression" && ["===", "!=="].includes(parent.operator);
  const constPattern = node => {
    if (node?.type === "Identifier") return lookup(node.name, node)?.kind === "const";
    return node?.type === "ObjectPattern" && node.properties.every(property => property.type === "Property" &&
      (!property.computed || property.key.type === "Literal" && typeof property.key.value === "string") && property.value.type === "Identifier" && constPattern(property.value));
  };
  let managerExposed = defaultManagerReexported || externalModule, namespaceConstructorExposed = externalModule;
  const exposeNamespace = value => {
    if (workerLoaders && [...value?.members?.values() ?? []].some(member => member.loader && member.loader !== "LoadingManager"))
      onUnresolvedWorkerLoader?.("A worker loader namespace escapes its proven uses");
    managerExposed ||= value?.defaultNamespace === true;
    namespaceConstructorExposed ||= value?.managerNamespace === true;
  };
  for (const binding of exported) {
    const value = bindingValue(binding);
    // A directly forwarded static namespace has no reader in a private
    // document root. Manager reads and other escapes are checked below.
    if (unconsumedEntry && binding?.kind === "import" && value?.members) continue;
    managerExposed ||= value?.manager === true;
    exposeNamespace(value ?? importNamespace(binding?.init));
  }
  for (const bindings of scopes.values()) for (const binding of bindings.values()) {
    if (binding.kind === "parameter" && binding.parameterIndex === 0 && (binding.projection === null || parameterChanged(binding)))
      exposeNamespace(callbackNamespace(binding.function));
  }
  // Ordinary fulfillment callbacks also receive the namespace via arguments,
  // including when their named parameter is destructured or never read.
  walk.fullAncestor(ast, node => {
    if (node.type !== "FunctionExpression") return;
    const namespace = callbackNamespace(node);
    if (!namespace) return;
    let argumentsUsed = false;
    walk.full(node.body, child => {
      if (child.type === "Identifier" && (child.name === "arguments" || child.name === node.id?.name)) argumentsUsed = true;
    });
    if (argumentsUsed) exposeNamespace(namespace);
  });
  // Classic top-level bindings are visible to other document scripts. A local
  // callback or IIFE still has ordinary lexical confinement.
  if (sourceType === "script") for (const binding of scopes.get(ast)?.values() ?? [])
    exposeNamespace(bindingValue(binding) ?? importNamespace(binding.init));
  const hasDirectEval = calls.some(call => call.callee.type === "Identifier" && call.callee.name === "eval");
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    if (declarationIdentifiers.has(node)) return;
    const parent = ancestors.at(-2), value = valueOf(node);
    // A source-owned default loader also exposes the document's singleton.
    // Check the owner independently of instance confinement: accessing manager
    // intentionally makes that receiver ineligible for ordinary load discovery.
    if (node.type === "MemberExpression" && defaultLoader(node.object) && namespaceMemberName(node) === "manager" ||
        node.type === "VariableDeclarator" && node.id.type === "ObjectPattern" && defaultLoader(node.init) &&
          node.id.properties.some(property => property.type === "Property" &&
            (!property.computed && (property.key.name ?? property.key.value) === "manager" ||
             property.computed && property.key.type === "Literal" && property.key.value === "manager")))
      managerExposed = true;
    if (sourceType === "script" && node.type === "WithStatement") managerExposed = namespaceConstructorExposed = true;
    if (node.type === "ImportExpression") {
      const candidates = finite(node.source), type = classifyImportType(node);
      if (!libraryModule && (!candidates || type === "unknown")) {
        // An opaque import can evaluate code outside the inspected graph.
        managerExposed = namespaceConstructorExposed = true;
      } else if (type === "javascript" && !importNamespace(node)) {
        // Constructor identity requires agreement across every branch. An
        // escape needs only one branch to reach a real shared manager.
        for (const specifier of candidates ?? []) exposeNamespace(namespaceFor(specifier));
      }
    }
    if (value?.manager) {
      // Pure observer hooks (`THREE.DefaultLoadingManager.onLoad = () => ...`)
      // cannot rewrite URLs or install custom handlers when the callback has no
      // access to `this`/`super`/`arguments` and the manager does not escape.
      const assign = ancestors.at(-3), stmt = ancestors.at(-4);
      let safeLifecycleHook = false;
      if (sourceType === "module" && !hasDirectEval &&
          parent?.type === "MemberExpression" && !parent.optional && parent.object === node &&
          ["onStart", "onLoad", "onProgress", "onError"].includes(memberName(parent)) &&
          assign?.type === "AssignmentExpression" && assign.operator === "=" && assign.left === parent &&
          stmt?.type === "ExpressionStatement" && stmt.expression === assign &&
          FUNCTION_TYPES.has(assign.right?.type)) {
        safeLifecycleHook = true;
        walk.full(assign.right, inner => {
          if (inner.type === "ThisExpression" || inner.type === "Super" ||
              inner.type === "WithStatement" ||
              inner.type === "Identifier" && (inner.name === "arguments" || inner.name === "eval"))
            safeLifecycleHook = false;
        });
      }
      if (!safeLifecycleHook) managerExposed = true;
    }
    if (value?.members) {
      if (parent?.type === "MemberExpression" && parent.object === node && namespaceMemberName(parent) !== null ||
          parent?.type === "VariableDeclarator" && parent.init === node && constPattern(parent.id) || identityObservation(parent) ||
          parent?.type === "SequenceExpression" && parent.expressions.at(-1) === node) return;
      exposeNamespace(value);
    }
    const namespace = importNamespace(node);
    if (!namespace) return;
    if (parent?.type === "AwaitExpression" || parent?.type === "ExpressionStatement" ||
        parent?.type === "VariableDeclarator" && parent.init === node && parent.id.type === "Identifier" && constPattern(parent.id) ||
        parent?.type === "SequenceExpression" && parent.expressions.at(-1) === node) return;
    const call = ancestors.at(-3);
    if (parent?.type === "MemberExpression" && parent.object === node && memberName(parent) === "then" &&
        call?.type === "CallExpression" && !call.optional && call.callee === parent &&
        FUNCTION_TYPES.has(call.arguments[0]?.type) && call.arguments[0].params.length <= 1 &&
        namespacePattern(call.arguments[0].params[0])) return;
    exposeNamespace(namespace);
  });
  if (hasDirectEval) {
    for (const value of namespaces.values()) exposeNamespace(value);
  }
  if (externalModule) managerExposed = namespaceConstructorExposed = true;
  if (managerExposed) onDefaultManagerExposure?.();
  // Options remain source objects. Inspect only fresh data dictionaries; a
  // mutable alias, accessor or spread can change the path during an async load.
  const materialxOptions = (call, method) => {
    const absent = node => !node || node.type === "Identifier" && node.name === "undefined" && !lookup(node.name, node);
    let options = call.arguments[method === "load" ? 4 : 2];
    if (method === "loadAsync") {
      const progress = call.arguments[1];
      if (progress?.type === "ObjectExpression") options = progress;
      else if (!(absent(progress) || progress.type === "Literal" && progress.value === null ||
          FUNCTION_TYPES.has(progress.type))) return null;
    }
    if (absent(options)) return [""];
    if (options?.type !== "ObjectExpression") return null;
    let paths = [""];
    for (const property of options.properties) {
      if (property.type !== "Property" || property.kind !== "init" || property.method || property.computed) return null;
      const key = property.key.name ?? property.key.value;
      if (!["path", "materialName", "uvSpace", "throwOnErrors"].includes(key)) return null;
      if (key === "path") {
        paths = absent(property.value) || property.value.type === "Literal" && property.value.value === null
          ? [""] : finite(property.value);
        if (!paths) return null;
      }
    }
    return paths;
  };
  const constructor = node => valueOf(node)?.loader ?? null;
  // IES and LUT loaders expose their parse-time texture type as a data field.
  const textureDataType = node => node?.type === "Literal" && typeof node.value === "number" && Number.isFinite(node.value) ||
    valueOf(node)?.textureDataType === true || node?.type === "ConditionalExpression" &&
      textureDataType(node.consequent) && textureDataType(node.alternate);
  const statementList = (node) => containing(ancestorsByNode.get(node) ?? [], (parent) => parent.type === "BlockStatement" || parent.type === "Program");
  const receiverSetter = (use, call) => {
    let receiver = use.callee.object;
    while (receiver?.type === "CallExpression" && ALL_SETTINGS.has(memberName(receiver.callee))) {
      if (receiver === call) return true;
      receiver = receiver.callee.object;
    }
    return false;
  };
  // Only inline data dictionaries are inspected. A const object can still be
  // mutated or aliased; its runtime URL configuration remains source-owned.
  const decoderDictionary = (node) => {
    if (node?.type !== "ObjectExpression" || node.properties.length !== 2) return null;
    const values = new Map();
    for (const property of node.properties) {
      if (property.type !== "Property" || property.kind !== "init" || property.method || property.computed) return null;
      const key = property.key.name ?? property.key.value;
      if (!["js", "wasm"].includes(key) || values.has(key)) return null;
      const candidates = finite(property.value);
      if (!candidates) return null;
      values.set(key, candidates);
    }
    return [...values.values()].flat();
  };
  const stringRecord = node => {
    if (node?.type !== "ObjectExpression" || node.properties.length > LIMIT) return null;
    const entries = new Map();
    for (const property of node.properties) {
      if (property.type !== "Property" || property.kind !== "init" || property.method || property.computed) return null;
      const key = property.key.name ?? property.key.value;
      const values = finite(property.value);
      if (typeof key !== "string" || key === "__proto__" || !values) return null;
      entries.set(key, values);
    }
    return Object.fromEntries(entries);
  };
  const setting = (value, method, call) => {
    if (!isSetting(value.loader, method)) return null;
    if (method === "setPath" || method === "setResourcePath") {
      const candidates = finite(call.arguments[0]);
      if (!candidates) return null;
      value[method === "setPath" ? "paths" : "resourcePaths"] = candidates;
    } else if (method === "setPartsLibraryPath") {
      // Unknown part configuration does not invalidate the primary model URL.
      // Its external parts keep the loader's ordinary host route.
      value.partPaths = finite(call.arguments[0]);
    } else if (method === "setFileMap") {
      // Only a newly created inline dictionary has a confined owner. Const
      // aliases can still mutate while a model or any nested part is pending.
      value.partFileMap = stringRecord(call.arguments[0]);
    } else if (method === "setDRACOLoader" || method === "setKTX2Loader") {
      value.codecs.set(method, call.arguments[0]);
    } else if (method === "setDecoderPath") {
      const prefixes = finite(call.arguments[0]);
      // The pinned string setter uses LoaderUtils.resolveURL: prefix + name.
      // Preserve both source JS/Wasm branches; do not bake a host capability or
      // decoderConfig.type into the artifact. The dictionary has no JS fallback.
      value.codecUrls = prefixes
        ? prefixes.flatMap(prefix => ["draco_wasm_wrapper.js", "draco_decoder.wasm", "draco_decoder.js"].map(name => prefix + name))
        : decoderDictionary(call.arguments[0]);
      if (!value.codecUrls || value.codecUrls.length > LIMIT) return null;
    } else if (method === "setTranscoderPath") {
      const prefixes = finite(call.arguments[0]);
      if (!prefixes) return null;
      // Empty selects the module-relative defaults, already emitted by the
      // ordinary new URL(..., import.meta.url) asset path.
      value.codecUrls = prefixes.filter(Boolean).flatMap(prefix => ["basis_transcoder.js", "basis_transcoder.wasm"].map(name => prefix + name));
      if (value.codecUrls.length > LIMIT) return null;
    } else if (method === "setLibraryPath") {
      const prefixes = finite(call.arguments[0]);
      if (!prefixes) return null;
      // Rhino's FileLoaders concatenate this prefix; an empty path requests
      // both libraries from the document, rather than module-relative defaults.
      value.codecUrls = prefixes.flatMap(prefix => RHINO_LIBRARIES.map(name => prefix + name));
      if (value.codecUrls.length > LIMIT) return null;
    }
    return value;
  };
  const directEval = calls.some(call => call.callee.type === "Identifier" && call.callee.name === "eval");
  const privateReceiverCallback = (node, active = new Set()) => {
    if (node?.type === "Identifier") {
      const binding = lookup(node.name, node);
      if (node.name === "undefined" && !binding) return true;
      if (active.has(binding)) return false;
      if (sourceType === "module" && binding?.kind === "function" && !parameterChanged(binding))
        return privateReceiverCallback(binding.function, new Set(active).add(binding));
      if (binding?.kind !== "const") return false;
      return privateReceiverCallback(binding.init, new Set(active).add(binding));
    }
    if (node?.type === "Literal" && node.value === null ||
        node?.type === "UnaryExpression" && node.operator === "void" && node.argument.type === "Literal") return true;
    if (!FUNCTION_TYPES.has(node?.type)) return false;
    let safe = true;
    // Both managers and GUI controllers invoke callbacks with a private
    // receiver. Arrows keep their lexical receiver.
    if (node.type !== "ArrowFunctionExpression") walk.fullAncestor(node, (value, _state, ancestors) => {
      if (value.type === "ThisExpression" && !identityObservation(ancestors.at(-2))) safe = false;
    });
    return safe;
  };
  let managerConstructorExposed = managerReexported || namespaceConstructorExposed;
  for (const binding of exported) {
    if (bindingValue(binding)?.managerNamespace || bindingValue(binding)?.loader === "LoadingManager") managerConstructorExposed = true;
  }
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    if (constructor(node) !== "LoadingManager") return;
    const parent = ancestors.at(-2);
    if (declarationIdentifiers.has(node) || parent?.type === "NewExpression" && parent.callee === node || identityObservation(parent)) return;
    if (parent?.type === "VariableDeclarator" && (parent.id === node || parent.init === node &&
        parent.id.type === "Identifier" && lookup(parent.id.name, parent.id)?.kind === "const")) return;
    managerConstructorExposed = true;
  });
  // A prototype setter can change URL routing while a new manager is being
  // constructed. Only the new local-manager requests depend on this proof;
  // existing default-manager discovery retains its separate exposure rule.
  if (managerConstructorExposed) onManagerConstructorExposure?.();
  if (managerExposed) return [];
  const checkingManagers = new Set();
  const localManager = node => {
    let binding, creation = node;
    if (node?.type === "Identifier") {
      binding = lookup(node.name, node);
      if (binding?.kind !== "const" || exported.has(binding)) return false;
      creation = binding.init;
    }
    if (directEval || managerConstructorExposed || creation?.type !== "NewExpression" || constructor(creation.callee) !== "LoadingManager" ||
        creation.arguments.length > 3 || !creation.arguments.every(argument => privateReceiverCallback(argument))) return false;
    // Consumer checks reuse instance() below; a shared manager can appear in
    // several such checks. Every outer check still visits all of its references.
    if (checkingManagers.has(creation)) return true;
    checkingManagers.add(creation);
    try {
      if (!binding) {
        const parent = ancestorsByNode.get(creation)?.at(-2);
        return parent?.type === "NewExpression" && parent.arguments[0] === creation && confinedManagerLoader(parent);
      }
      for (const ref of refs.get(binding) ?? []) {
        const member = ref.parent, operation = ref.ancestors.at(-3);
        if (identityObservation(member)) continue;
        if (member?.type === "NewExpression" && member.arguments.length === 1 && member.arguments[0] === ref.node &&
            confinedManagerLoader(member)) continue;
        if (member?.type !== "MemberExpression" || member.object !== ref.node) return false;
        if (MANAGER_CALLBACKS.has(memberName(member)) && operation?.type === "AssignmentExpression" &&
            operation.operator === "=" && operation.left === member && privateReceiverCallback(operation.right)) continue;
        // abort() returns the manager; only a discarded call keeps it private.
        if (memberName(member) === "abort" && operation?.type === "CallExpression" && operation.callee === member &&
            operation.arguments.length === 0 && ref.ancestors.at(-4)?.type === "ExpressionStatement") continue;
        return false;
      }
      return true;
    } finally { checkingManagers.delete(creation); }
  };
  const usesArguments = fn => {
    if (fn.type === "ArrowFunctionExpression") return false;
    let found = false;
    walk.full(fn.body, child => {
      if (child.type === "Identifier" && child.name === "arguments") found = true;
    });
    return found;
  };
  const SAFE_GLTF_FIELDS = new Set(["scene", "scenes", "animations", "cameras", "asset", "userData"]);
  const confinedGltfOnLoad = fn => {
    if (!fn || fn.type === "Literal" && fn.value === null ||
        fn.type === "Identifier" && fn.name === "undefined" && !lookup(fn.name, fn)) return true;
    if (!FUNCTION_TYPES.has(fn.type) || fn.params.length > 1 || !privateReceiverCallback(fn) || usesArguments(fn)) return false;
    if (fn.params.length === 0) return true;
    if (fn.params[0].type !== "Identifier") return false;
    const param = scopes.get(fn)?.get(fn.params[0].name);
    if (!param || parameterChanged(param)) return false;
    return (refs.get(param) ?? []).every(ref => {
      if (ref.parent?.type !== "MemberExpression" || ref.parent.object !== ref.node || ref.parent.optional) return false;
      const field = memberName(ref.parent);
      if (!SAFE_GLTF_FIELDS.has(field)) return false;
      const gp = ref.ancestors.at(-3);
      return !(gp?.type === "CallExpression" && gp.callee === ref.parent ||
        gp?.type === "TaggedTemplateExpression" && gp.tag === ref.parent);
    });
  };
  // GLTFLoader exposes its LoadingManager through `gltf.parser.options.manager`.
  // Admit a private-manager GLTFLoader only for a direct fluent `.load(...)`
  // whose onLoad callback never reads `parser` or lets the `gltf` record escape.
  const confinedGltfLoad = node => {
    if (workerLoaders || sourceType !== "module" || directEval || constructor(node.callee) !== "GLTFLoader" || node.arguments.length !== 1) return false;
    const ancestors = ancestorsByNode.get(node);
    let value = node, index = ancestors.length - 1;
    while (index > 0) {
      const parent = ancestors[index - 1], next = ancestors[index - 2];
      if (parent.type === "MemberExpression" && parent.object === value &&
          next?.type === "CallExpression" && next.callee === parent && !next.optional &&
          !next.arguments.some(arg => arg.type === "SpreadElement")) {
        const method = memberName(parent);
        if (isSetting("GLTFLoader", method)) { value = next; index -= 2; continue; }
        if (method === "load" && next.arguments.length >= 1 && next.arguments.length <= 4 &&
            confinedGltfOnLoad(next.arguments[1]) &&
            ancestors[index - 3]?.type === "ExpressionStatement" && ancestors[index - 3].expression === next) {
          return true;
        }
        return false;
      }
      return false;
    }
    return false;
  };
  const confinedManagerLoader = node => {
    const loader = constructor(node.callee);
    if (node.arguments.length !== 1) return false;
    if (PRIVATE_MANAGER_LOADERS.has(loader)) return confinedLoader(node);
    if (loader === "GLTFLoader") return confinedGltfLoad(node);
    return false;
  };
  const confinedLoader = node => {
    const loader = constructor(node.callee);
    const ancestors = ancestorsByNode.get(node);
    let value = node, index = ancestors.length - 1;
    while (index > 0) {
      const parent = ancestors[index - 1], next = ancestors[index - 2];
      if (parent.type === "MemberExpression" && parent.object === value &&
          next?.type === "CallExpression" && next.callee === parent) {
        const method = memberName(parent);
        if (isSetting(loader, method)) { value = next; index -= 2; continue; }
        if (workerLoaders && returnsWorkerLoader(loader, method) && !discardedCall(next)) return false;
        return isUse(loader, method) && instance(value, next) !== null;
      }
      if (parent.type === "VariableDeclarator" && parent.init === value && parent.id.type === "Identifier") {
        const binding = lookup(parent.id.name, parent.id);
        return binding?.kind === "const" && !exported.has(binding) && instance(parent.id, node) !== null;
      }
      if (parent.type === "AssignmentExpression" && parent.right === value && parent.left.type === "Identifier")
        return assignedLoader(parent.left)?.init === node && instance(parent.left, node) !== null;
      return parent.type === "ExpressionStatement" && parent.expression === value;
    }
    return false;
  };
  const returnsWorkerLoader = (loader, method) => loader === "DRACOLoader" && method === "dispose" ||
    loader === "KTX2Loader" && method === "detectSupportAsync";
  const discardedCall = call => {
    const parents = ancestorsByNode.get(call), parent = parents?.at(-2);
    return parent?.type === "ExpressionStatement" || parent?.type === "AwaitExpression" && parents?.at(-3)?.type === "ExpressionStatement";
  };
  const instance = (node, use, active = new Set()) => {
    if (node?.type === "NewExpression") {
      const loader = constructor(node.callee);
      // An application-supplied manager can map a logical URL to an unrelated
      // runtime resource. Only confined, source-owned observation managers add
      // discovery; constructors and callbacks still execute without rewriting.
      return loader && loader !== "LoadingManager" && (node.arguments.length === 0 ||
        (PRIVATE_MANAGER_LOADERS.has(loader) || loader === "GLTFLoader" && confinedGltfLoad(node)) &&
          node.arguments.length === 1 && localManager(node.arguments[0]))
        ? { loader, origin: node, localManager: node.arguments.length === 1, paths: [""], resourcePaths: [""],
          partPaths: [""], partFileMap: {}, codecs: new Map(),
          codecUrls: loader === "Rhino3dmLoader" ? [...RHINO_LIBRARIES] : [] } : null;
    }
    if (node?.type === "CallExpression" && ALL_SETTINGS.has(memberName(node.callee))) {
      const value = instance(node.callee.object, use, active);
      if (!value) return null;
      return setting(value, memberName(node.callee), node);
    }
    if (node?.type !== "Identifier") return null;
    const binding = lookup(node.name, node);
    if (!binding || active.has(binding)) return null;
    const assigned = binding.kind === "const" ? null : assignedLoader(node);
    if (binding.kind !== "const" && !assigned) return null;
    const value = instance(assigned?.init ?? binding.init, use, new Set(active).add(binding));
    if (!value) return null;
    const mutations = [];
    for (const ref of assigned?.uses ?? refs.get(binding) ?? []) {
      // Passing a codec to the pinned GLTFLoader is an understood consumer,
      // not an arbitrary escape. Its setters retain the same codec object and
      // do not change its path. Resolve only the receiving loader here, so
      // inspecting a GLTF/codec relationship cannot recursively inspect itself.
      const attached = ref.parent;
      const attachment = memberName(attached?.callee);
      if (attached?.type === "CallExpression" && attached.arguments[0] === ref.node &&
          (value.loader === "DRACOLoader" && attachment === "setDRACOLoader" ||
            value.loader === "KTX2Loader" && attachment === "setKTX2Loader") &&
          instance(attached.callee.object, attached, new Set(active).add(binding))?.loader === "GLTFLoader") continue;
      const member = ref.parent, call = ref.ancestors.at(-3), method = memberName(member);
      if (workerLoaders && returnsWorkerLoader(value.loader, method) && !discardedCall(call)) return null;
      // Only source-owned data configuration and simple value reads are admitted. An app
      // may replace the field with a method whose `this` can mutate loader paths.
      const textureType = DATA_TYPE_LOADERS.has(value.loader) && method === "type";
      const scalarType = value.loader === "SVGLoader" && method === "defaultDPI" ? "number" :
        value.loader === "SVGLoader" && method === "defaultUnit" ? "string" :
        BOOLEAN_OPTIONS.get(value.loader)?.has(method) ? "boolean" : null;
      if (member?.object === ref.node && (textureType || scalarType)) {
        const dataAssignment = call?.type === "AssignmentExpression" && call.left === member && call.operator === "=" &&
          (textureType ? textureDataType(call.right) :
            call.right.type === "Literal" && typeof call.right.value === scalarType ||
            scalarType === "boolean" && call.right.type === "BinaryExpression" && ["===", "!=="].includes(call.right.operator));
        const read = call?.type === "VariableDeclarator" && call.init === member ||
          ["IfStatement", "ConditionalExpression"].includes(call?.type) && call.test === member ||
          call?.type === "UnaryExpression" && call.operator === "!" && call.argument === member ||
          call?.type === "ReturnStatement" && call.argument === member;
        if (dataAssignment || read) continue;
        return null;
      }
      if (member?.object !== ref.node || call?.type !== "CallExpression" || call.callee !== member ||
          !(isUse(value.loader, method) || isSetting(value.loader, method))) return null;
      if (isSetting(value.loader, method)) {
        if (assigned) return null;
        // Standalone straight-line setters dominate subsequent loads in the
        // same statement list. Conditional or escaping mutations stay dynamic.
        if (receiverSetter(use, call)) continue; // Arguments are not part of the receiver chain.
        let index = ref.ancestors.indexOf(call), outer = call;
        const settings = [{ call, method }];
        while (index >= 2) {
          const member = ref.ancestors[index - 1], next = ref.ancestors[index - 2];
          if (member?.type !== "MemberExpression" || member.object !== outer || next?.type !== "CallExpression" || next.callee !== member) break;
          const name = memberName(member);
          if (!isSetting(value.loader, name) && !isUse(value.loader, name)) return null;
          if (isSetting(value.loader, name)) settings.push({ call: next, method: name });
          outer = next; index -= 2;
          if (!isSetting(value.loader, name)) break; // load() does not return the loader.
        }
        const statement = ref.ancestors[index - 1], list = ref.ancestors[index - 2];
        if (statement?.type !== "ExpressionStatement" || statement.expression !== outer ||
            list !== statementList(call) || list !== statementList(use) || list !== statementList(binding.declaration)) return null;
        if (call.start < use.start) mutations.push(...settings);
      }
    }
    mutations.sort((a, b) => a.call.start - b.call.start || a.call.end - b.call.end);
    for (const { call, method } of mutations) {
      if (!setting(value, method, call)) return null;
    }
    return value;
  };
  // The r186 GUI writes an option value to the bound property and passes the
  // same value to onChange. Keep the initial value too: applications often
  // load it before constructing the menu. Never run the GUI at build time.
  const privateLocal = node => {
    const binding = node?.type === "Identifier" && lookup(node.name, node);
    if (!binding || exported.has(binding) || !["const", "let"].includes(binding.kind) ||
        binding.declaration.id.type !== "Identifier") return null;
    let init = binding.init;
    const uses = [];
    for (const ref of refs.get(binding) ?? []) {
      const {parent, node, ancestors} = ref;
      if (parent.type === "AssignmentExpression" && parent.left === node) {
        if (init || parent.operator !== "=" || ancestors.at(-3)?.type !== "ExpressionStatement") return null;
        init = parent.right;
      } else uses.push(ref);
    }
    return init && {init, uses};
  };
  // Some applications construct a module-private loader inside init(). Keep
  // all its actual uses subject to the same confinement checks as a const.
  const assignedLoader = node => {
    const binding = lookup(node.name, node);
    if (sourceType !== "module" || workerLoaders || directEval || binding?.kind !== "let" || binding.init) return null;
    const local = privateLocal(node);
    return local?.init.type === "NewExpression" ? local : null;
  };
  const privateGui = node => {
    const gui = privateLocal(node);
    if (gui?.init.type !== "NewExpression" || gui.init.callee.type !== "Identifier") return false;
    const ctor = lookup(gui.init.callee.name, gui.init.callee);
    if (ctor?.value !== guiValue || exported.has(ctor) || (refs.get(ctor) ?? []).some(({parent,node}) =>
        parent.type !== "NewExpression" || parent.callee !== node)) return false;
    return privatePanel(gui, 0);
  };
  const privatePanel = (gui, depth) => {
    if (depth >= 16) return false;
    return gui.uses.every(({node,parent,ancestors}) => {
      if (parent.type === "IfStatement" && parent.test === node) return true;
      const call = ancestors.at(-3), method = memberName(parent);
      // A folder can reach its parent. Allow clearing its controllers only
      // when no child, collection or callback receiver escapes.
      if (parent.object === node && method === "children" && memberName(call) === "forEach") {
        const each = ancestors.at(-4), fn = each?.arguments?.[0];
        return call.object === parent && each?.type === "CallExpression" && each.callee === call &&
          !each.optional && each.arguments.length === 1 && fn?.type === "ArrowFunctionExpression" &&
          fn.params.length === 1 && fn.params[0].type === "Identifier" && fn.body.type === "CallExpression" &&
          memberName(fn.body.callee) === "destroy" && fn.body.callee.object.type === "Identifier" &&
          fn.body.callee.object.name === fn.params[0].name && !fn.body.arguments.length;
      }
      if (parent.object !== node || !["add","addColor","addFolder","show","hide","open","close","destroy"].includes(method) ||
          call?.type !== "CallExpression" || call.callee !== parent || call.optional) return false;
      // A returned controller exposes its target and can set arbitrary values.
      // Follow only the discarded configuration chains used by private menus.
      let index = -4;
      if (method === "addFolder") {
        const hide = ancestors.at(index), hidden = ancestors.at(index - 1);
        if (memberName(hide) === "hide" && hide.object === call && hidden?.type === "CallExpression" &&
            hidden.callee === hide && !hidden.optional && !hidden.arguments.length) index -= 2;
        const owner = ancestors.at(index);
        const local = privateLocal(owner?.type === "VariableDeclarator" ? owner.id :
          owner?.type === "AssignmentExpression" ? owner.left : null);
        return local?.init === ancestors.at(index + 1) && privatePanel(local, depth + 1);
      }
      // Both name(...).onChange(...) and onChange(...).name(...) return
      // the same controller. Still require the final result to be discarded.
      const chain = memberName(ancestors.at(index)) === "onChange" ? ["onChange", "name"] : ["name", "onChange"];
      if (method === "add" || method === "addColor") for (const name of chain) {
        const member = ancestors.at(index), next = ancestors.at(index - 1);
        if (member?.type !== "MemberExpression" || memberName(member) !== name) continue;
        if (member.object !== ancestors.at(index + 1) || next?.type !== "CallExpression" ||
            next.callee !== member || next.optional || next.arguments.length !== 1) return false;
        if (name === "onChange") {
          const fn = next.arguments[0], binding = fn.type === "Identifier" && lookup(fn.name, fn);
          if (binding?.kind === "function" ? parameterChanged(binding) || !privateReceiverCallback(binding.function)
            : !privateReceiverCallback(fn)) return false;
        }
        index -= 2;
      }
      return ancestors.at(index)?.type === "ExpressionStatement";
    });
  };
  const menuValues = (target, key, controller = null) => {
    const state = privateLocal(target);
    if (!key || state?.init.type !== "ObjectExpression" || state.init.properties.length > LIMIT) return null;
    let initial, options;
    for (const prop of state.init.properties) {
      if (prop.type !== "Property" || prop.computed || prop.kind !== "init" || prop.method) return null;
      if ((prop.key.name ?? prop.key.value) === key) initial = finite(prop.value);
    }
    if (!initial) return null;
    for (const {node, parent, ancestors} of state.uses) {
      const consumer = ancestors.at(-3);
      if (parent.type === "MemberExpression" && parent.object === node && memberName(parent)) {
        if (consumer?.left === parent || consumer?.type === "UpdateExpression" ||
            consumer?.operator === "delete" || consumer?.callee === parent ||
            ancestors.some(a => a.type === "ArrayPattern" || a.type === "ObjectPattern")) return null;
        continue;
      }
      if (parent.type !== "CallExpression" || parent.arguments[0] !== node || memberName(parent.callee) !== "add") return null;
      if (!privateGui(parent.callee.object) || typeof parent.arguments[1]?.value !== "string") return null;
      if (parent.arguments[1].value !== key) continue;
      if (options || controller && controller !== parent || parent.arguments.length !== 3) return null;
      let source = parent.arguments[2];
      if (source.type === "Identifier") {
        const table = privateLocal(source);
        if (!table || !table.uses.every(ref => {
          if (ref.node === source) return true;
          // The GCode viewer uses the same list to index its camera offsets.
          const call = ref.ancestors.at(-3);
          return table.init.type === "ArrayExpression" && ref.parent.object === ref.node &&
            memberName(ref.parent) === "indexOf" && call?.type === "CallExpression" && call.callee === ref.parent;
        })) return null;
        source = table.init;
      }
      if (source.type === "ArrayExpression") {
        if (source.elements.length > LIMIT) return null;
        options = [];
        for (const item of source.elements) {
          const values = item && finite(item);
          if (!values || values.length + options.length > LIMIT) return null;
          options.push(...values);
        }
      } else {
        const choices = stringRecord(source);
        if (!choices) return null;
        options = Object.values(choices).flat();
      }
    }
    if (!options?.length || options.length > LIMIT) return null;
    const urls = new Set([...initial, ...options]);
    return urls.size <= LIMIT ? [...urls] : null;
  };
  // Networked Inspector menus can supply resource hints. Keep the manager
  // and its live extension imports in control of any other runtime URLs.
  const privateInspectorPanel = node => {
    const gui = privateLocal(node), init = gui?.init;
    if (init?.type !== "CallExpression" || memberName(init.callee) !== "createParameters" ||
        memberName(init.callee.object) !== "inspector" || !privatePanel(gui, 0)) return false;
    const renderer = privateLocal(init.callee.object.object);
    if (renderer?.init.type !== "NewExpression") return false;
    const uses = renderer.uses.filter(({parent}) => memberName(parent) === "inspector");
    if (uses.length !== 2 || uses[1].parent !== init.callee.object) return false;
    const assignment = uses[0].ancestors.at(-3), ctor = assignment?.right?.callee;
    return assignment?.type === "AssignmentExpression" && assignment.left === uses[0].parent && assignment.operator === "=" &&
      assignment.right.type === "NewExpression" && ctor.type === "Identifier" && lookup(ctor.name, ctor)?.value === inspectorValue;
  };
  const changeValues = (call, callback, table) => {
    if (call?.type !== "CallExpression" || call.optional || call.arguments[0] !== callback ||
        memberName(call.callee) !== "onChange") return null;
    let add = call.callee.object;
    if (add.type === "CallExpression" && memberName(add.callee) === "name") add = add.callee.object;
    if (add.type !== "CallExpression" || memberName(add.callee) !== "add") return null;
    const menu = menuValues(add.arguments[0], add.arguments[1]?.value, add);
    if (menu) return menu;
    const options = add.arguments[2], target = options?.arguments?.[0];
    if (table && add.arguments.length === 3 && target?.type === "Identifier" &&
        objectEnumeration(options, target, "keys") && lookup(target.name, target) === table.binding &&
        (privateGui(add.callee.object) || networkedHtml && privateInspectorPanel(add.callee.object)))
      return Object.keys(table.records);
    // A private discarded lil-gui option dropdown `gui.add(obj, 'prop', ['a', 'b']).onChange(cb)`
    // only ever invokes `cb` with values from its finite options array.
    if (sourceType === "module" && !directEval && !call.callee.optional && !add.optional && !add.callee.optional &&
        privateGui(add.callee.object) && add.arguments.length === 3 &&
        add.arguments[1]?.type === "Literal" && typeof add.arguments[1].value === "string" &&
        add.arguments[2]?.type === "ArrayExpression" &&
        add.arguments[2].elements.length > 0 && add.arguments[2].elements.length <= LIMIT) {
      const options = [];
      for (const item of add.arguments[2].elements) {
        const values = item && finite(item);
        if (!values || values.length + options.length > LIMIT) return null;
        options.push(...values);
      }
      return options.length ? [...new Set(options)] : null;
    }
    return null;
  };
  // Confined read-only static data tables (e.g. `const sections = [{ textures: [{ path: '...' }] }]`
  // iterated with `for (const ... of ...)`) and bounded integer `for` loops.
  // Any mutation, dynamic indexing, or escape of a non-primitive container fails closed.
  const isProtoKey = key => key === "__proto__" || Object.hasOwn(Object.prototype, key);
  const plainArrayExpr = node => node?.type === "ArrayExpression" && node.elements.length <= LIMIT &&
    node.elements.every(element => element && element.type !== "SpreadElement");
  const plainObjectExpr = node => node?.type === "ObjectExpression" && node.properties.length <= LIMIT &&
    node.properties.every(property => property.type === "Property" && property.kind === "init" &&
      !property.computed && !property.method && !isProtoKey(property.key.name ?? property.key.value));
  const getStaticObjectProp = (object, key) => {
    let value;
    for (const property of object.properties) {
      if ((property.key.name ?? property.key.value) === key) value = property.value;
    }
    return value;
  };
  const isPrimitiveNode = node => node === undefined ||
    node?.type === "Literal" && !node.regex && (node.value === null || ["string", "number", "boolean"].includes(typeof node.value)) ||
    node?.type === "Identifier" && node.name === "undefined" && !lookup(node.name, node) ||
    Boolean(finite(node));
  const isConfinedForOfPattern = (left, elements, checked) => {
    if (left?.type !== "VariableDeclaration" || left.kind !== "const" || left.declarations.length !== 1) return false;
    const id = left.declarations[0].id;
    if (id.type === "Identifier") {
      return isConfinedReadOnlyBinding(lookup(id.name, id), elements, checked);
    }
    if (id.type === "ObjectPattern") {
      if (!elements.every(plainObjectExpr)) return false;
      for (const property of id.properties) {
        if (property.type !== "Property" || property.computed || property.value.type !== "Identifier") return false;
        const key = property.key.name ?? property.key.value;
        if (typeof key !== "string" || isProtoKey(key)) return false;
        const propValues = elements.map(object => getStaticObjectProp(object, key));
        if (!isConfinedReadOnlyBinding(lookup(property.value.name, property.value), propValues, checked)) return false;
      }
      return true;
    }
    return false;
  };
  const isConfinedReadOnlyUse = (exprNode, ancestors, valueNodes, checked) => {
    const parent = ancestors.at(-2);
    if (!parent) return false;
    if (identityObservation(parent)) return true;
    if (parent.type === "ForOfStatement" && parent.right === exprNode && !parent.await) {
      if (!valueNodes.every(plainArrayExpr)) return false;
      const elements = valueNodes.flatMap(array => array.elements);
      if (elements.length > LIMIT) return false;
      return isConfinedForOfPattern(parent.left, elements, checked);
    }
    if (parent.type === "MemberExpression" && parent.object === exprNode && !parent.optional) {
      const key = memberName(parent);
      if (!key || isProtoKey(key)) return false;
      const grandparent = ancestors.at(-3);
      const patternTarget = ["ArrayPattern", "RestElement"].includes(grandparent?.type) ||
        grandparent?.type === "AssignmentPattern" && grandparent.left === parent ||
        grandparent?.type === "Property" && grandparent.value === parent && ancestors.at(-4)?.type === "ObjectPattern";
      if (patternTarget ||
          grandparent?.type === "AssignmentExpression" && grandparent.left === parent ||
          grandparent?.type === "UpdateExpression" && grandparent.argument === parent ||
          grandparent?.type === "UnaryExpression" && grandparent.operator === "delete" && grandparent.argument === parent ||
          grandparent?.type === "CallExpression" && grandparent.callee === parent ||
          grandparent?.type === "NewExpression" && grandparent.callee === parent ||
          grandparent?.type === "ForInStatement" && grandparent.left === parent ||
          grandparent?.type === "ForOfStatement" && grandparent.left === parent) return false;
      if (key === "length" && valueNodes.every(plainArrayExpr)) return true;
      if (!valueNodes.every(plainObjectExpr)) return false;
      const propValues = valueNodes.map(object => getStaticObjectProp(object, key));
      if (propValues.every(isPrimitiveNode)) return true;
      return isConfinedReadOnlyUse(parent, ancestors.slice(0, -1), propValues, checked);
    }
    return false;
  };
  const isConfinedReadOnlyBinding = (binding, valueNodes, checked) => {
    if (!binding || exported.has(binding) || binding.kind !== "const") return false;
    if (checked.has(binding)) return true;
    if (valueNodes.every(isPrimitiveNode)) return true;
    checked.add(binding);
    return (refs.get(binding) ?? []).every(ref => isConfinedReadOnlyUse(ref.node, ref.ancestors, valueNodes, checked));
  };
  const staticTableNodes = (node, active = new Set(), checked = new Set(), state = { usedForOf: false }) => {
    if (!node || active.size >= 64) return null;
    if (plainArrayExpr(node) || plainObjectExpr(node)) return [node];
    if (node.type === "MemberExpression" && !node.optional) {
      const key = memberName(node);
      if (!key || isProtoKey(key)) return null;
      const owners = staticTableNodes(node.object, active, checked, state);
      if (!owners || !owners.every(plainObjectExpr)) return null;
      return owners.map(object => getStaticObjectProp(object, key));
    }
    if (node.type !== "Identifier") return null;
    const binding = lookup(node.name, node);
    if (!binding || exported.has(binding) || binding.kind !== "const" || active.has(binding)) return null;
    const next = new Set(active).add(binding);
    let values;
    if (binding.forOf) {
      if (binding.forOf.await) return null;
      state.usedForOf = true;
      const containers = staticTableNodes(binding.forOf.right, next, checked, state);
      if (!containers || !containers.every(plainArrayExpr)) return null;
      const elements = containers.flatMap(array => array.elements);
      if (!elements.length || elements.length > LIMIT) return null;
      if (binding.forOf.right.type === "ArrayExpression" &&
          !isConfinedForOfPattern(binding.forOf.left, elements, checked)) return null;
      values = elements;
    } else if (binding.valueInit) {
      values = staticTableNodes(binding.valueInit, next, checked, state);
      if (!values) return null;
    } else return null;
    if (!binding.projection) return null;
    for (const key of binding.projection) {
      if (isProtoKey(key) || !values.every(plainObjectExpr)) return null;
      values = values.map(object => getStaticObjectProp(object, key));
    }
    if (!binding.forOf && !isConfinedReadOnlyBinding(binding, values, checked)) return null;
    return values;
  };
  const forOfTableNodes = node => {
    const state = { usedForOf: false };
    const values = staticTableNodes(node, new Set(), new Set(), state);
    return state.usedForOf ? values : null;
  };
  const staticInt = (node, active = new Set()) => {
    if (!node || active.size >= 64) return null;
    if (node.type === "Literal" && typeof node.value === "number" && Number.isSafeInteger(node.value)) return node.value;
    if (node.type === "UnaryExpression" && (node.operator === "+" || node.operator === "-")) {
      const value = staticInt(node.argument, active);
      return value === null ? null : node.operator === "-" ? -value : value;
    }
    if (node.type === "Identifier") {
      const binding = lookup(node.name, node);
      if (binding?.kind === "const" && !exported.has(binding) && binding.projection?.length === 0 && !active.has(binding))
        return staticInt(binding.init, new Set(active).add(binding));
    }
    return null;
  };
  const boundedLoopIntStrings = node => {
    if (sourceType !== "module" || directEval || node?.type !== "Identifier") return null;
    const binding = lookup(node.name, node);
    const loop = binding?.forLoop;
    if (!loop || binding.kind !== "let" || binding.declaration?.id?.type !== "Identifier") return null;
    const start = staticInt(binding.init);
    if (start === null) return null;
    const test = loop.test, update = loop.update;
    if (test?.type !== "BinaryExpression" || !["<", "<="].includes(test.operator) ||
        test.left?.type !== "Identifier" || lookup(test.left.name, test.left) !== binding) return null;
    const end = staticInt(test.right);
    if (end === null) return null;
    let step = null;
    if (update?.type === "UpdateExpression" && update.operator === "++" &&
        update.argument?.type === "Identifier" && lookup(update.argument.name, update.argument) === binding) {
      step = 1;
    } else if (update?.type === "AssignmentExpression" && update.operator === "+=" &&
        update.left?.type === "Identifier" && lookup(update.left.name, update.left) === binding) {
      const delta = staticInt(update.right);
      if (delta !== null && delta > 0) step = delta;
    }
    if (!step) return null;
    for (const ref of refs.get(binding) ?? []) {
      if (ref.parent === update && (ref.parent.argument === ref.node || ref.parent.left === ref.node)) continue;
      if (ref.parent?.type === "AssignmentExpression" && ref.parent.left === ref.node ||
          ref.parent?.type === "UpdateExpression" && ref.parent.argument === ref.node ||
          ref.ancestors.some(a => ["AssignmentPattern", "ObjectPattern", "ArrayPattern", "RestElement"].includes(a.type)) ||
          ref.parent?.type === "ForInStatement" && ref.parent.left === ref.node ||
          ref.parent?.type === "ForOfStatement" && ref.parent.left === ref.node) return null;
    }
    const values = [];
    for (let current = start; test.operator === "<" ? current < end : current <= end; current += step) {
      values.push(String(current));
      if (values.length > LIMIT) return null;
    }
    return values.length ? values : null;
  };
  const objectEnumeration = (call, argNode, method) => call?.type === "CallExpression" && !call.optional &&
    call.arguments.length === 1 && call.arguments[0] === argNode &&
    call.callee.type === "MemberExpression" && !call.callee.optional && memberName(call.callee) === method &&
    call.callee.object.type === "Identifier" && call.callee.object.name === "Object" && !lookup("Object", call.callee.object);
  const forInTable = binding => {
    const target = binding?.forIn?.right;
    return target?.type === "Identifier" && binding.kind === "const" && binding.declaration.id.type === "Identifier"
      ? lookup(target.name, target) : null;
  };
  const forEachObjectKeysValues = (call, fn, paramBinding, idNode) => {
    if (call?.type !== "CallExpression" || call.optional || call.arguments.length !== 1 || call.arguments[0] !== fn ||
        call.callee.type !== "MemberExpression" || call.callee.optional || memberName(call.callee) !== "forEach") return null;
    const keysCall = call.callee.object;
    const target = keysCall?.type === "CallExpression" ? keysCall.arguments[0] : null;
    if (target?.type !== "Identifier" || !objectEnumeration(keysCall, target, "keys")) return null;
    return tableKeyValues(lookup(target.name, target), fn, paramBinding, idNode);
  };
  const tableKeyValues = (targetBinding, iteration, keyBinding, idNode) => {
    if (!targetBinding || exported.has(targetBinding) || targetBinding.kind !== "const" ||
        targetBinding.projection?.length !== 0 || !plainObjectExpr(targetBinding.init)) return null;
    const keys = [...new Set(targetBinding.init.properties.map(p => String(p.key.name ?? p.key.value)))];
    if (!keys.length || keys.length > LIMIT) return null;
    const keySet = new Set(keys);
    for (const ref of refs.get(targetBinding) ?? []) {
      const p = ref.parent, gp = ref.ancestors.at(-3);
      if (identityObservation(p) || objectEnumeration(p, ref.node, "keys")) continue;
      if (keyBinding.forIn && (p?.type === "ForInStatement" && p.right === ref.node ||
          objectEnumeration(p, ref.node, "values"))) continue;
      if (p?.type === "MemberExpression" && p.object === ref.node && !p.optional) {
        const staticName = memberName(p);
        if (staticName !== null && isProtoKey(staticName)) return null;
        const patternTarget = ["ArrayPattern", "ObjectPattern", "RestElement"].includes(gp?.type) ||
          gp?.type === "AssignmentPattern" && gp.left === p ||
          gp?.type === "Property" && gp.value === p && ref.ancestors.at(-4)?.type === "ObjectPattern";
        if (patternTarget || gp?.type === "UpdateExpression" && gp.argument === p ||
            gp?.type === "UnaryExpression" && gp.operator === "delete" && gp.argument === p ||
            gp?.type === "CallExpression" && gp.callee === p ||
            gp?.type === "NewExpression" && gp.callee === p ||
            gp?.type === "ForInStatement" && gp.left === p ||
            gp?.type === "ForOfStatement" && gp.left === p) return null;
        if (gp?.type === "AssignmentExpression" && gp.left === p) {
          if (gp.operator !== "=") return null;
          // A second loop can replace promises with resolved values. Only a
          // const key from the very same table preserves its set of names.
          const key = p.computed && p.property.type === "Identifier" && lookup(p.property.name, p.property);
          if (!keySet.has(staticName) && key !== keyBinding &&
              !(keyBinding.forIn && forInTable(key) === targetBinding)) return null;
        }
        continue;
      }
      return null;
    }
    let filtered = keys;
    const anc = ancestorsByNode.get(idNode) ?? [];
    const start = anc.indexOf(iteration);
    if (start >= 0) {
      for (let i = start + 1; i < anc.length - 1; i++) {
        const st = anc[i], child = anc[i + 1];
        if (st.type !== "IfStatement") continue;
        const t = st.test;
        if (t?.type === "CallExpression" && !t.optional && t.arguments.length === 1 &&
            t.arguments[0].type === "Identifier" && lookup(t.arguments[0].name, t.arguments[0]) === keyBinding &&
            t.callee.type === "MemberExpression" && !t.callee.optional && memberName(t.callee) === "test" &&
            t.callee.object.type === "Literal" && t.callee.object.regex && !/[gy]/.test(t.callee.object.regex.flags)) {
          let re;
          try { re = new RegExp(t.callee.object.regex.pattern, t.callee.object.regex.flags); } catch { return null; }
          if (child === st.consequent) filtered = filtered.filter(k => re.test(k));
          else if (child === st.alternate) filtered = filtered.filter(k => !re.test(k));
        }
      }
    }
    return filtered.length ? filtered : null;
  };
  const isConfinedReadOnlyForInObject = binding => {
    if (!binding || exported.has(binding) || binding.kind !== "const" || binding.projection?.length !== 0 ||
        !plainObjectExpr(binding.init)) return false;
    for (const ref of refs.get(binding) ?? []) {
      const p = ref.parent, gp = ref.ancestors.at(-3);
      if (identityObservation(p) || p?.type === "ForInStatement" && p.right === ref.node) continue;
      if (p?.type === "MemberExpression" && p.object === ref.node && !p.optional) {
        const staticName = memberName(p);
        if (staticName !== null && isProtoKey(staticName)) return false;
        const patternTarget = ["ArrayPattern", "ObjectPattern", "RestElement"].includes(gp?.type) ||
          gp?.type === "AssignmentPattern" && gp.left === p ||
          gp?.type === "Property" && gp.value === p && ref.ancestors.at(-4)?.type === "ObjectPattern";
        if (patternTarget ||
            gp?.type === "AssignmentExpression" && gp.left === p ||
            gp?.type === "UpdateExpression" && gp.argument === p ||
            gp?.type === "UnaryExpression" && gp.operator === "delete" && gp.argument === p ||
            gp?.type === "CallExpression" && gp.callee === p ||
            gp?.type === "NewExpression" && gp.callee === p ||
            gp?.type === "ForInStatement" && gp.left === p ||
            gp?.type === "ForOfStatement" && gp.left === p) return false;
        continue;
      }
      return false;
    }
    return true;
  };
  const forInKeyArrayValues = memberNode => {
    if (sourceType !== "module" || directEval || memberNode?.type !== "MemberExpression" ||
        memberNode.optional || !memberNode.computed || memberNode.object?.type !== "Identifier") return null;
    const arrBinding = lookup(memberNode.object.name, memberNode.object);
    if (!arrBinding || exported.has(arrBinding) || arrBinding.kind !== "const" || arrBinding.projection?.length !== 0 ||
        arrBinding.init?.type !== "ArrayExpression" || arrBinding.init.elements.length !== 0) return null;
    const keys = new Set();
    let sawForInWrite = false;
    for (const ref of refs.get(arrBinding) ?? []) {
      const p = ref.parent, gp = ref.ancestors.at(-3);
      if (identityObservation(p)) continue;
      if (p?.type !== "MemberExpression" || p.object !== ref.node || p.optional) return null;
      const patternTarget = ["ArrayPattern", "RestElement"].includes(gp?.type) ||
        gp?.type === "AssignmentPattern" && gp.left === p ||
        gp?.type === "Property" && gp.value === p && ref.ancestors.at(-4)?.type === "ObjectPattern";
      if (patternTarget ||
          gp?.type === "UpdateExpression" && gp.argument === p ||
          gp?.type === "UnaryExpression" && gp.operator === "delete" && gp.argument === p ||
          gp?.type === "CallExpression" && gp.callee === p ||
          gp?.type === "NewExpression" && gp.callee === p ||
          gp?.type === "ForInStatement" && gp.left === p ||
          gp?.type === "ForOfStatement" && gp.left === p) return null;
      if (!p.computed) {
        if (memberName(p) !== "length" || gp?.type === "AssignmentExpression" && gp.left === p) return null;
        continue;
      }
      if (gp?.type === "AssignmentExpression" && gp.left === p) {
        if (gp.operator !== "=" || gp.right?.type !== "Identifier") return null;
        const keyBinding = lookup(gp.right.name, gp.right);
        const loop = keyBinding?.forIn;
        const keyMutated = keyBinding && keyBinding.kind !== "const" && (refs.get(keyBinding) ?? []).some(kRef => {
          const kp = kRef.parent;
          if (kp === loop) return false;
          const kPattern = ["ArrayPattern", "ObjectPattern", "RestElement"].includes(kp?.type) ||
            kp?.type === "AssignmentPattern" && kp.left === kRef.node ||
            kp?.type === "Property" && kp.value === kRef.node && kRef.ancestors.at(-3)?.type === "ObjectPattern";
          return kPattern ||
            kp?.type === "AssignmentExpression" && kp.left === kRef.node ||
            kp?.type === "UpdateExpression" && kp.argument === kRef.node ||
            kp?.type === "ForInStatement" && kp.left === kRef.node ||
            kp?.type === "ForOfStatement" && kp.left === kRef.node;
        });
        if (!loop || !ref.ancestors.includes(loop) || keyMutated ||
            loop.right?.type !== "Identifier") return null;
        const objBinding = lookup(loop.right.name, loop.right);
        if (!isConfinedReadOnlyForInObject(objBinding)) return null;
        for (const prop of objBinding.init.properties) {
          keys.add(String(prop.key.name ?? prop.key.value));
          if (keys.size > LIMIT) return null;
        }
        sawForInWrite = true;
        continue;
      }
    }
    return sawForInWrite && keys.size > 0 ? [...keys] : null;
  };
  const finiteMutableStringBinding = (binding, resolve, next) => {
    if (!binding || exported.has(binding) || !["let", "var"].includes(binding.kind) ||
        binding.projection?.length !== 0 || binding.forIn || binding.forOf || binding.forLoop ||
        !binding.init) return null;
    const initVals = resolve(binding.init, next);
    if (!initVals) return null;
    const values = new Set(initVals);
    if (values.size > LIMIT) return null;
    for (const ref of refs.get(binding) ?? []) {
      const p = ref.parent;
      const patternTarget = ["ArrayPattern", "ObjectPattern", "RestElement"].includes(p?.type) ||
        p?.type === "AssignmentPattern" && p.left === ref.node ||
        p?.type === "Property" && p.value === ref.node && ref.ancestors.at(-3)?.type === "ObjectPattern";
      if (patternTarget ||
          p?.type === "UpdateExpression" && p.argument === ref.node ||
          p?.type === "ForInStatement" && p.left === ref.node ||
          p?.type === "ForOfStatement" && p.left === ref.node) return null;
      if (p?.type === "AssignmentExpression" && p.left === ref.node) {
        if (p.operator !== "=") return null;
        const rhsVals = resolve(p.right, next);
        if (!rhsVals) return null;
        for (const val of rhsVals) {
          values.add(val);
          if (values.size > LIMIT) return null;
        }
      }
    }
    return values.size ? [...values] : null;
  };
  const privateHelperBinding = fn => {
    const parent = ancestorsByNode.get(fn)?.at(-2);
    let helper = null;
    if (fn.type === "FunctionDeclaration" && ["Program", "BlockStatement"].includes(parent?.type)) {
      helper = lookup(fn.id.name, fn);
      if (helper !== lookup(fn.id.name, parent)) return null;
    } else if (!fn.id && parent?.type === "VariableDeclarator" && parent.id.type === "Identifier") {
      helper = lookup(parent.id.name, parent);
      if (helper?.kind !== "const" || helper.init !== fn) return null;
    }
    return helper && !exported.has(helper) && !(helper.kind === "function" && parameterChanged(helper)) ? helper : null;
  };
  // Follow a URL through private module helpers without calling them or
  // rewriting their arguments. One unknown invocation invalidates the set.
  const loadUrls = (argument) => {
    let budget = LIMIT + 1; // The loader argument plus at most LIMIT lookups.
    const resolve = (node, active, table = null) => {
      if (!node || --budget < 0) return null;
      const known = finite(node);
      if (known || sourceType !== "module" || directEval) return known;
      if (node.type === "ConditionalExpression") {
        const consequent = resolve(node.consequent, active), alternate = resolve(node.alternate, active);
        if (!consequent || !alternate) return null;
        const unique = [...new Set([...consequent, ...alternate])];
        return unique.length <= LIMIT ? unique : null;
      }
      if (node.type === "TemplateLiteral") {
        let acc = [node.quasis[0].value.cooked ?? node.quasis[0].value.raw];
        for (let i = 0; i < node.expressions.length; i++) {
          const part = resolve(node.expressions[i], active) ?? boundedLoopIntStrings(node.expressions[i]);
          const tail = node.quasis[i + 1].value.cooked ?? node.quasis[i + 1].value.raw;
          if (!part || acc.length * part.length > LIMIT) return null;
          const nextAcc = new Set();
          for (const prefix of acc) for (const val of part) {
            if (prefix.length + val.length + tail.length > 65536) return null;
            nextAcc.add(prefix + val + tail);
            if (nextAcc.size > LIMIT) return null;
          }
          acc = [...nextAcc];
        }
        return acc;
      }
      if (node.type === "BinaryExpression" && node.operator === "+") {
        const leftStr = resolve(node.left, active);
        const rightStr = resolve(node.right, active);
        // Match ECMAScript `+`: require at least one proven string side so
        // `int + int` is never misread as string concatenation.
        const left = leftStr ?? (rightStr ? boundedLoopIntStrings(node.left) : null);
        const right = rightStr ?? (leftStr ? boundedLoopIntStrings(node.right) : null);
        if (!left || !right || left.length * right.length > LIMIT) return null;
        const unique = new Set();
        for (const a of left) for (const b of right) {
          if (a.length + b.length > 65536) return null;
          unique.add(a + b);
          if (unique.size > LIMIT) return null;
        }
        return [...unique];
      }
      if (node.type === "MemberExpression") {
        const menu = menuValues(node.object, memberName(node));
        if (menu) return menu;
        // A helper may be invoked both by the initial literal selection and
        // by a dropdown populated from this very table. Require every call
        // to select an own key and every other table use to be enumeration.
        if (node.computed && node.object.type === "Identifier" && node.property.type === "Identifier") {
          const binding = lookup(node.object.name, node.object);
          if (binding?.kind === "const" && !exported.has(binding) && !binding.projection?.length &&
              plainObjectExpr(binding.init) && refs.get(binding)?.every(ref =>
                ref.node === node.object || objectEnumeration(ref.parent, ref.node, "keys"))) {
            const records = stringRecord(binding.init);
            const keys = records && resolve(node.property, active, {binding, records});
            if (keys?.length && keys.every(key => Object.hasOwn(records, key))) {
              const values = new Set();
              for (const key of keys) for (const url of records[key]) {
                values.add(url);
                if (values.size > LIMIT) return null;
              }
              return [...values];
            }
          }
        }
        const forInKeys = forInKeyArrayValues(node);
        if (forInKeys) return forInKeys;
        const nodes = forOfTableNodes(node);
        if (!nodes?.length) return null;
        const urls = new Set();
        for (const item of nodes) {
          const values = item !== undefined ? resolve(item, active) : null;
          if (!values) return null;
          for (const url of values) urls.add(url);
          if (urls.size > LIMIT) return null;
        }
        return urls.size ? [...urls] : null;
      }
      if (node.type !== "Identifier") return null;
      const binding = lookup(node.name, node);
      if (!binding || active.has(binding)) return null;
      const next = new Set(active).add(binding);
      if (binding.kind === "const") {
        if (binding.init) return resolve(binding.init, next);
        if (binding.forIn) return tableKeyValues(forInTable(binding), binding.forIn, binding, node);
        if (binding.forOf) {
          const nodes = forOfTableNodes(node);
          if (!nodes?.length) return null;
          const urls = new Set();
          for (const item of nodes) {
            const values = item !== undefined ? resolve(item, next) : null;
            if (!values) return null;
            for (const url of values) urls.add(url);
            if (urls.size > LIMIT) return null;
          }
          return urls.size ? [...urls] : null;
        }
        return null;
      }
      if (binding.kind === "let" || binding.kind === "var") {
        return finiteMutableStringBinding(binding, resolve, next);
      }
      if (binding.kind !== "parameter" || parameterChanged(binding)) return null;
      const {function: fn, parameterIndex: index} = binding;
      if (fn.params[index]?.type !== "Identifier") return null;
      const parent = ancestorsByNode.get(fn)?.at(-2);
      const helper = privateHelperBinding(fn);
      if (!helper) return !fn.id && index === 0 ? (changeValues(parent, fn) ?? forEachObjectKeysValues(parent, fn, binding, node)) : null;
      const urls = new Set();
      for (const {node: ref, parent: call} of refs.get(helper) ?? []) {
        if (call.type !== "CallExpression" || call.optional) return null;
        let values;
        if (call.callee === ref && !call.arguments.slice(0, index + 1).some(arg => arg.type === "SpreadElement")) {
          values = resolve(call.arguments[index], next);
        } else if (index === 0) values = changeValues(call, ref, table);
        if (!values) return null;
        for (const url of values) urls.add(url);
        if (urls.size > LIMIT) return null;
      }
      return urls.size ? [...urls] : null;
    };
    return resolve(argument, new Set());
  };
  const isDirectCubeLoadRef = ref => ref.parent?.type === "CallExpression" && ref.parent.arguments[0] === ref.node &&
    ["load", "loadAsync"].includes(memberName(ref.parent.callee)) &&
    CUBE_URL_LOADERS.has(instance(ref.parent.callee.object, ref.parent)?.loader);
  const isConfinedCubeHelperArgRef = (ref, activeHelpers) => {
    const call = ref.parent;
    if (call?.type !== "CallExpression" || call.optional || call.callee?.type !== "Identifier") return false;
    const argIndex = call.arguments.indexOf(ref.node);
    if (argIndex < 0 || call.arguments.slice(0, argIndex + 1).some(arg => arg.type === "SpreadElement")) return false;
    const helper = lookup(call.callee.name, call.callee);
    if (!helper || exported.has(helper)) return false;
    const fn = helper.kind === "function" && !parameterChanged(helper) ? helper.function :
      helper.kind === "const" && FUNCTION_TYPES.has(helper.init?.type) ? helper.init : null;
    if (!fn || fn.params[argIndex]?.type !== "Identifier" || usesArguments(fn)) return false;
    const paramBinding = scopes.get(fn)?.get(fn.params[argIndex].name);
    if (!paramBinding || parameterChanged(paramBinding) || activeHelpers.has(paramBinding)) return false;
    const nextHelpers = new Set(activeHelpers).add(paramBinding);
    return (refs.get(paramBinding) ?? []).every(paramRef =>
      isDirectCubeLoadRef(paramRef) || isConfinedCubeHelperArgRef(paramRef, nextHelpers));
  };
  const cubeUrls = (node, active = new Set()) => {
    if (node?.type === "Identifier") {
      const binding = lookup(node.name, node);
      if (!binding || active.has(binding)) return null;
      const next = new Set(active).add(binding);
      if (binding.kind === "parameter" && sourceType === "module" && !directEval && !parameterChanged(binding)) {
        const {function: fn, parameterIndex: index} = binding;
        if (fn.params[index]?.type !== "Identifier" || usesArguments(fn)) return null;
        const helper = privateHelperBinding(fn);
        if (!helper) return null;
        if (!(refs.get(binding) ?? []).every(ref =>
            isDirectCubeLoadRef(ref) || isConfinedCubeHelperArgRef(ref, new Set([binding])))) return null;
        const urls = new Set();
        for (const {node: ref, parent: call} of refs.get(helper) ?? []) {
          if (call?.type !== "CallExpression" || call.optional || call.callee !== ref ||
              call.arguments.slice(0, index + 1).some(arg => arg.type === "SpreadElement")) return null;
          const values = cubeUrls(call.arguments[index], next);
          if (!values) return null;
          for (const url of values) urls.add(url);
          if (urls.size > LIMIT) return null;
        }
        return urls.size ? [...urls] : null;
      }
      if (binding.kind !== "const" || exported.has(binding)) return null;
      // Const arrays remain mutable. Only admit arrays whose references are
      // direct load/loadAsync arguments, confined helper arguments, or
      // statement-level .push(url) builders; other mutations and escapes stay unresolved.
      const pushedUrls = new Set();
      let hasPush = false;
      for (const ref of refs.get(binding) ?? []) {
        if (isDirectCubeLoadRef(ref)) continue;
        if (sourceType === "module" && !directEval && isConfinedCubeHelperArgRef(ref, new Set())) continue;
        if (sourceType === "module" && !directEval &&
            ref.parent?.type === "MemberExpression" && ref.parent.object === ref.node &&
            memberName(ref.parent) === "push") {
          const call = ref.ancestors.at(-3);
          const stmt = ref.ancestors.at(-4);
          if (call?.type === "CallExpression" && call.callee === ref.parent && !call.optional &&
              call.arguments.length >= 1 && call.arguments.every(arg => arg.type !== "SpreadElement") &&
              stmt?.type === "ExpressionStatement" && stmt.expression === call) {
            hasPush = true;
            for (const arg of call.arguments) {
              const values = loadUrls(arg);
              if (!values) return null;
              for (const url of values) pushedUrls.add(url);
              if (pushedUrls.size > LIMIT) return null;
            }
            continue;
          }
        }
        return null;
      }
      if (hasPush) {
        if (binding.init?.type !== "ArrayExpression" || binding.init.elements.some(el => !el || el.type === "SpreadElement")) return null;
        for (const el of binding.init.elements) {
          const values = loadUrls(el);
          if (!values) return null;
          for (const url of values) pushedUrls.add(url);
          if (pushedUrls.size > LIMIT) return null;
        }
        return pushedUrls.size ? [...pushedUrls] : null;
      }
      return cubeUrls(binding.init, next);
    }
    if (node?.type === "CallExpression" && !node.optional && node.callee.type === "Identifier" &&
        !node.arguments.some(a => a.type === "SpreadElement") && sourceType === "module" && !directEval) {
      const helper = lookup(node.callee.name, node.callee);
      const fn = helper && !exported.has(helper) && !active.has(helper)
        ? (helper.kind === "function" && !parameterChanged(helper) ? helper.function :
            helper.kind === "const" && FUNCTION_TYPES.has(helper.init?.type) ? helper.init : null)
        : null;
      if (fn && !fn.async && !fn.generator && !usesArguments(fn) &&
          fn.params.length === node.arguments.length && fn.params.every(p => p.type === "Identifier")) {
        const retArr = fn.body.type === "ArrayExpression" ? fn.body :
          fn.body.type === "BlockStatement" && fn.body.body.length === 1 &&
          fn.body.body[0].type === "ReturnStatement" && fn.body.body[0].argument?.type === "ArrayExpression"
            ? fn.body.body[0].argument : null;
        if (retArr && retArr.elements.length === 6 && retArr.elements.every(el => el && el.type !== "SpreadElement")) {
          const env = new Map(), fnScope = scopes.get(fn);
          let ok = true;
          for (let i = 0; i < fn.params.length; i++) {
            const pBind = fnScope?.get(fn.params[i].name);
            const vals = pBind && !parameterChanged(pBind) ? loadUrls(node.arguments[i]) : null;
            if (!vals) { ok = false; break; }
            env.set(pBind, vals);
          }
          if (ok) {
            const evalPure = (expr, depth = 0) => {
              if (!expr || depth > 32) return null;
              if (expr.type === "Literal" && typeof expr.value === "string") return [expr.value];
              if (expr.type === "Identifier") {
                const b = lookup(expr.name, expr);
                if (b && env.has(b)) return env.get(b);
                return finite(expr);
              }
              if (expr.type === "BinaryExpression" && expr.operator === "+") {
                const l = evalPure(expr.left, depth + 1), r = evalPure(expr.right, depth + 1);
                if (!l || !r || l.length * r.length > LIMIT) return null;
                const out = new Set();
                for (const a of l) for (const b of r) {
                  if (a.length + b.length > 65536) return null;
                  out.add(a + b);
                  if (out.size > LIMIT) return null;
                }
                return [...out];
              }
              if (expr.type === "TemplateLiteral") {
                let acc = [expr.quasis[0].value.cooked ?? expr.quasis[0].value.raw];
                for (let i = 0; i < expr.expressions.length; i++) {
                  const part = evalPure(expr.expressions[i], depth + 1);
                  const tail = expr.quasis[i + 1].value.cooked ?? expr.quasis[i + 1].value.raw;
                  if (!part || acc.length * part.length > LIMIT) return null;
                  const nextAcc = new Set();
                  for (const pre of acc) for (const val of part) {
                    if (pre.length + val.length + tail.length > 65536) return null;
                    nextAcc.add(pre + val + tail);
                    if (nextAcc.size > LIMIT) return null;
                  }
                  acc = [...nextAcc];
                }
                return acc;
              }
              return null;
            };
            const elems = retArr.elements.map(el => evalPure(el));
            if (elems.every(Boolean)) {
              const flat = [...new Set(elems.flat())];
              if (flat.length > 0 && flat.length <= LIMIT) return flat;
            }
          }
        }
      }
    }
    if (node?.type !== "ArrayExpression" || node.elements.length !== 6) return null;
    const elements = node.elements.map((element) => finite(element));
    return elements.every(Boolean) && elements.flat().length <= LIMIT ? [...new Set(elements.flat())] : null;
  };
  // Identity alone is enough to invalidate an already admitted ObjectLoader
  // image closure after an unknown setting; this never admits a new request.
  const instanceOrigin = (node, active = new Set()) => {
    if (node?.type === "NewExpression") return node;
    if (node?.type === "CallExpression" && ALL_SETTINGS.has(memberName(node.callee)))
      return instanceOrigin(node.callee.object, active);
    if (node?.type !== "Identifier") return null;
    const binding = lookup(node.name, node);
    return binding?.kind === "const" && !active.has(binding)
      ? instanceOrigin(binding.init, new Set(active).add(binding)) : assignedLoader(node)?.init ?? null;
  };
  const requests = [], objectLoads = new Map(), materialLoads = new Map(), materialxLoads = new Map(), rhinoLoads = new Map(), ldrawLoads = new Map(), unresolvedLoads = new Set();
  if (workerLoaders) {
    // Workers move to a different native URL. Unlike document discovery, a
    // partial list cannot establish that their relative loader requests close.
    // Every constructor and instance must remain confined to understood uses.
    const unresolved = loader => onUnresolvedWorkerLoader?.(`${loader} needs its original worker resource base`);
    for (const binding of exported) {
      const value = bindingValue(binding);
      if (value?.loader && value.loader !== "LoadingManager") unresolved(value.loader);
    }
    walk.fullAncestor(ast, (node, _state, ancestors) => {
      const loader = constructor(node);
      if (!loader || loader === "LoadingManager" || declarationIdentifiers.has(node)) return;
      const parent = ancestors.at(-2);
      if (!workerLoaders.has(loader)) { unresolved(loader); return; }
      if (parent?.type === "NewExpression" && parent.callee === node) {
        if (!confinedLoader(parent)) unresolved(loader);
        return;
      }
      if (parent?.type === "VariableDeclarator" && parent.init === node && parent.id.type === "Identifier" &&
          lookup(parent.id.name, parent.id)?.kind === "const") return;
      unresolved(loader);
    });
  }
  const md2CharacterInstance = (node, active = new Set()) => {
    if (!node || active.size >= 32) return null;
    if (node.type === "NewExpression" && !node.arguments.length) return valueOf(node.callee)?.md2Character ?? null;
    if (node.type !== "Identifier") return null;
    const binding = lookup(node.name, node);
    if (!binding || exported.has(binding) || active.has(binding) || binding.projection?.length !== 0) return null;
    const next = new Set(active).add(binding);
    const mutatesLoadParts = (refs.get(binding) ?? []).some(ref => {
      if (ref.parent?.type !== "MemberExpression" || ref.parent.object !== ref.node) return false;
      const prop = memberName(ref.parent);
      if (prop !== null && prop !== "loadParts") return false;
      const gp = ref.ancestors.at(-3);
      return gp?.type === "AssignmentExpression" && gp.left === ref.parent ||
        gp?.type === "UnaryExpression" && gp.operator === "delete" && gp.argument === ref.parent;
    });
    if (mutatesLoadParts) return null;
    if (binding.kind === "const") return md2CharacterInstance(binding.init, next);
    if (!["let", "var"].includes(binding.kind)) return null;
    let found = null;
    const checkInit = expr => {
      if (!expr || expr.type === "Literal" && expr.value === null ||
          expr.type === "Identifier" && expr.name === "undefined" && !lookup(expr.name, expr)) return true;
      const kind = md2CharacterInstance(expr, next);
      if (!kind) return false;
      found = kind;
      return true;
    };
    if (!checkInit(binding.init)) return null;
    for (const ref of refs.get(binding) ?? []) {
      const p = ref.parent;
      if (p?.type === "UpdateExpression" && p.argument === ref.node ||
          p?.type === "ForInStatement" && p.left === ref.node ||
          p?.type === "ForOfStatement" && p.left === ref.node ||
          ["ArrayPattern", "ObjectPattern", "RestElement"].includes(p?.type) ||
          p?.type === "AssignmentPattern" && p.left === ref.node ||
          p?.type === "Property" && p.value === ref.node && ref.ancestors.at(-3)?.type === "ObjectPattern") return null;
      if (p?.type === "AssignmentExpression" && p.left === ref.node) {
        if (p.operator !== "=" || !checkInit(p.right)) return null;
      }
    }
    return found;
  };
  const md2ConfigObject = argNode => {
    if (plainObjectExpr(argNode)) return argNode;
    if (argNode?.type !== "Identifier") return null;
    const binding = lookup(argNode.name, argNode);
    if (!binding || exported.has(binding) || binding.kind !== "const" ||
        binding.projection?.length !== 0 || !plainObjectExpr(binding.init)) return null;
    const checked = new Set([binding]);
    for (const ref of refs.get(binding) ?? []) {
      if (ref.parent?.type === "CallExpression" && !ref.parent.optional &&
          ref.parent.arguments.length === 1 && ref.parent.arguments[0] === ref.node &&
          memberName(ref.parent.callee) === "loadParts" && md2CharacterInstance(ref.parent.callee.object)) continue;
      if (!isConfinedReadOnlyUse(ref.node, ref.ancestors, [binding.init], checked)) return null;
    }
    return binding.init;
  };
  for (const call of calls) {
    const method = memberName(call.callee);
    if (!workerLoaders && sourceType === "module" && !directEval && method === "loadParts" &&
        !call.optional && call.arguments.length === 1 && call.arguments[0]?.type !== "SpreadElement" &&
        md2CharacterInstance(call.callee.object)) {
      const cfg = md2ConfigObject(call.arguments[0]);
      if (cfg) {
        const baseUrls = finite(getStaticObjectProp(cfg, "baseUrl"));
        const bodies = finite(getStaticObjectProp(cfg, "body"));
        const skinsNode = getStaticObjectProp(cfg, "skins");
        const weaponsNode = getStaticObjectProp(cfg, "weapons");
        const skins = plainArrayExpr(skinsNode) ? skinsNode.elements.map(el => finite(el)) : null;
        const weapons = weaponsNode === undefined ? [] :
          plainArrayExpr(weaponsNode) && weaponsNode.elements.every(w => plainArrayExpr(w) && w.elements.length >= 2)
            ? weaponsNode.elements.map(w => [finite(w.elements[0]), finite(w.elements[1])]) : null;
        if (baseUrls?.length && bodies?.length && skins?.every(Boolean) && weapons?.every(pair => pair[0] && pair[1])) {
          const seen = new Set();
          const pending = [];
          const push = (loader, url) => {
            const key = `${loader}\0${url}`;
            if (seen.has(key)) return true;
            seen.add(key);
            if (pending.length >= LIMIT) return false;
            pending.push({ loader, url, resourcePath: "", path: "", originalUrl: url });
            return true;
          };
          let ok = true;
          for (const base of baseUrls) {
            for (const body of bodies) ok &&= push("MD2Loader", base + body);
            for (const skinList of skins) for (const skin of skinList) ok &&= push("TextureLoader", base + "skins/" + skin);
            for (const [models, weaponSkins] of weapons) {
              for (const model of models) ok &&= push("MD2Loader", base + model);
              for (const skin of weaponSkins) ok &&= push("TextureLoader", base + "skins/" + skin);
            }
          }
          if (ok) requests.push(...pending);
        }
      }
      continue;
    }
    if (!["load", "loadAsync", "parse", "parseAsync", "preload", "preloadMaterials", "init", "decodeGeometry", "decodeDracoFile", "decodeObjects"].includes(method)) continue;
    const value = instance(call.callee.object, call);
    if (!value) {
      if (["load", "loadAsync"].includes(method)) unresolvedLoads.add(instanceOrigin(call.callee.object));
      continue;
    }
    // LDraw's material preload uses the same captured FileLoader path as load;
    // its original asynchronous parsing and material identity stay untouched.
    if (["load", "loadAsync"].includes(method) || value.loader === "LDrawLoader" && method === "preloadMaterials") {
      const argument = call.arguments[0];
      const urls = ["CubeTextureLoader", "HDRCubeTextureLoader"].includes(value.loader) ? cubeUrls(argument) :
        loadUrls(argument) ?? (CUBE_URL_LOADERS.has(value.loader) ? cubeUrls(argument) : null);
      if (workerLoaders && (!urls || urls.length * value.paths.length * value.resourcePaths.length > LIMIT))
        onUnresolvedWorkerLoader?.(`${value.loader} has an unbounded worker URL`);
      let objectGroup;
      if (OBJECT_LOADERS.has(value.loader)) {
        // ObjectLoader keeps its first default base, but reads resourcePath
        // again when asynchronous JSON loading finishes. Preserve all finite
        // first-load bases and explicit resets, including for pending requests.
        if (!objectLoads.has(value.origin)) objectLoads.set(value.origin, { paths: new Set(), requests: [], unknown: false });
        objectGroup = objectLoads.get(value.origin);
        for (const prefix of value.resourcePaths) {
          if (prefix) objectGroup.paths.add(prefix);
          else for (const loaderPath of value.paths) {
            if (loaderPath) objectGroup.paths.add(loaderPath);
            else if (urls) for (const url of urls) objectGroup.paths.add(extractUrlBase(url));
            else objectGroup.unknown = true;
          }
        }
      }
      let materialGroup;
      if (["MTLLoader", "FBXLoader", "ColladaLoader", "TDSLoader", "VRMLLoader"].includes(value.loader)) {
        // These loaders capture their default path when load() starts, but resourcePath is
        // read later by parse(). Each pending request keeps its own fallback.
        if (!materialLoads.has(value.origin)) materialLoads.set(value.origin, { paths: new Set(), requests: [], unknown: false });
        materialGroup = materialLoads.get(value.origin);
        for (const prefix of value.resourcePaths) materialGroup.paths.add(prefix);
      }
      let materialxGroup;
      const materialxPaths = value.loader === "MaterialXLoader" ? materialxOptions(call, method) : null;
      if (value.loader === "MaterialXLoader") {
        // parseBuffer reads this.path after the document response arrives.
        // Unlike Collada/FBX, setResourcePath does not participate here.
        if (!materialxLoads.has(value.origin)) materialxLoads.set(value.origin, {paths: new Set(), requests: [], unknown: false});
        materialxGroup = materialxLoads.get(value.origin);
        for (const prefix of value.paths) materialxGroup.paths.add(prefix);
      }
      let partGroup;
      if (value.loader === "LDrawLoader" && method !== "preloadMaterials") {
        if (!ldrawLoads.has(value.origin)) ldrawLoads.set(value.origin, { paths: new Set(), maps: [], requests: [], unknown: false });
        partGroup = ldrawLoads.get(value.origin);
        if (!value.partPaths || !value.partFileMap) partGroup.unknown = true;
        else {
          for (const prefix of value.partPaths) partGroup.paths.add(prefix);
          partGroup.maps.push(value.partFileMap);
        }
      }
      if (urls && urls.length * value.paths.length * value.resourcePaths.length <= LIMIT) {
        for (const url of urls) for (const prefix of value.paths) for (const resourcePath of value.resourcePaths) {
          const request = { loader: value.loader, url: prefix + url, resourcePath, path: prefix, originalUrl: url };
          if (value.localManager) request.localManager = true;
          requests.push(request);
          objectGroup?.requests.push(request);
          materialGroup?.requests.push(request);
          materialxGroup?.requests.push({request, paths: materialxPaths});
          partGroup?.requests.push(request);
        }
      }
    } else if (value.loader === "GLTFLoader" && ["parse", "parseAsync"].includes(method)) {
      // Raw text has no primary file URL, but its buffers/images still use the
      // parser's captured path. Preserve the original immutable text and call;
      // do not evaluate JSON.stringify, mutable objects or runtime file input.
      const texts = finite(call.arguments[0]), argument = call.arguments[1];
      const absent = !argument || argument.type === "Literal" && argument.value === null ||
        argument.type === "Identifier" && argument.name === "undefined" && !lookup(argument.name, argument);
      const explicitPaths = absent ? [""] : finite(argument);
      const paths = explicitPaths && [...new Set(explicitPaths.flatMap(prefix => prefix ? [prefix] : value.resourcePaths))];
      if (texts && paths && texts.length * paths.length <= LIMIT) {
        for (const parseText of texts) for (const parsePath of paths) {
          const request = {loader: value.loader, parseText, parsePath};
          if (value.localManager) request.localManager = true;
          requests.push(request);
        }
      }
    } else if (!isUse(value.loader, method) && !(value.loader === "DRACOLoader" && method === "preload")) continue;
    const codecs = value.loader === "GLTFLoader"
      ? [...value.codecs.values()].map(node => instance(node, call)).filter(Boolean) : [value];
    if (value.loader === "Rhino3dmLoader") {
      // Initialization starts after the model response arrives and remains
      // cached across loads. Include every finite library selection below,
      // including a setter that runs while an earlier model is still pending.
      if (!rhinoLoads.has(value.origin)) rhinoLoads.set(value.origin, { urls: new Set(), unknown: false });
      for (const url of value.codecUrls) rhinoLoads.get(value.origin).urls.add(url);
      continue;
    }
    for (const codec of codecs) for (const url of codec.codecUrls) {
      requests.push({ loader: codec.loader, url, resourcePath: "", path: "", originalUrl: url });
    }
  }
  for (const call of calls) {
    if (workerLoaders && ["setDecoderPath", "setTranscoderPath"].includes(memberName(call.callee))) {
      // Codec initialization can happen after an outstanding model response.
      // Close every finite path reset that its retained loader may then read.
      if (!instanceOrigin(call.callee.object)) continue;
      const value = instance(call.callee.object, call);
      const configured = value && setting(value, memberName(call.callee), call);
      if (!configured) onUnresolvedWorkerLoader?.("A pending worker codec path is unresolved");
      else for (const url of configured.codecUrls)
        requests.push({loader: configured.loader, url, resourcePath: "", path: "", originalUrl: url});
    }
    if (["load", "dispose"].includes(memberName(call.callee))) {
      const group = materialxLoads.get(instanceOrigin(call.callee.object));
      // MaterialX returns this from load/dispose. A consumed return value may
      // alias the loader and change its path or parser while a load is pending.
      // Until those aliases are proven confined, leave sidecars host-owned.
      if (group && ancestorsByNode.get(call)?.at(-2)?.type !== "ExpressionStatement") group.unknown = true;
    }
    if (memberName(call.callee) === "setPath") {
      const group = materialxLoads.get(instanceOrigin(call.callee.object));
      if (group) {
        const paths = finite(call.arguments[0]);
        if (!paths) group.unknown = true;
        else for (const prefix of paths) group.paths.add(prefix);
      }
    }
    if (["setPartsLibraryPath", "setFileMap"].includes(memberName(call.callee))) {
      const group = ldrawLoads.get(instanceOrigin(call.callee.object));
      if (group) {
        // Every part fetch reads live configuration. Include finite changes
        // made after load(), not just the configuration of the first request.
        if (memberName(call.callee) === "setPartsLibraryPath") {
          const paths = finite(call.arguments[0]);
          if (!paths) group.unknown = true;
          else for (const prefix of paths) group.paths.add(prefix);
        } else {
          const map = stringRecord(call.arguments[0]);
          if (!map) group.unknown = true;
          else group.maps.push(map);
        }
      }
    }
    if (memberName(call.callee) === "setLibraryPath") {
      const group = rhinoLoads.get(instanceOrigin(call.callee.object));
      if (group) {
        const paths = finite(call.arguments[0]);
        if (!paths) group.unknown = true;
        else for (const prefix of paths) for (const name of RHINO_LIBRARIES) group.urls.add(prefix + name);
      }
    }
    if (memberName(call.callee) !== "setResourcePath") continue;
    const origin = instanceOrigin(call.callee.object);
    const paths = finite(call.arguments[0]);
    for (const group of [objectLoads.get(origin), materialLoads.get(origin)]) {
      if (!group) continue;
      if (!paths) group.unknown = true;
      else for (const prefix of paths) group.paths.add(prefix);
    }
  }
  for (const [origin, group] of objectLoads) {
    for (const request of group.requests) request.imagePaths = group.unknown || unresolvedLoads.has(origin) || group.paths.size > LIMIT
      ? null : [...group.paths];
  }
  for (const group of materialLoads.values()) {
    for (const request of group.requests) request.texturePaths = group.unknown || group.paths.size > LIMIT
      ? null : [...new Set([...group.paths].map(prefix => prefix || request.path || extractUrlBase(request.originalUrl)))];
  }
  for (const group of materialxLoads.values()) {
    for (const {request, paths} of group.requests) request.texturePaths = !paths || group.unknown || paths.length * group.paths.size > LIMIT
      ? null : [...new Set(paths.flatMap(prefix => prefix ? [prefix]
        : [...group.paths].map(loaderPath => loaderPath || (request.originalUrl.includes("/") ? extractUrlBase(request.originalUrl) : ""))))];
  }
  for (const group of rhinoLoads.values()) {
    if (group.unknown || group.urls.size > LIMIT) continue;
    for (const url of group.urls) requests.push({ loader: "Rhino3dmLoader", url, resourcePath: "", path: "", originalUrl: url });
  }
  for (const group of ldrawLoads.values()) {
    const maps = [...new Map(group.maps.map(map => [JSON.stringify(map), map])).values()];
    for (const request of group.requests) {
      request.partPaths = group.unknown || group.paths.size * maps.length > LIMIT ? null : [...group.paths];
      request.partFileMaps = request.partPaths ? maps : null;
    }
  }
  return requests;
}

// Discover references, not materials: the original bytes and parser remain in
// the artifact. Match r186 MTLLoader's duplicate keys/materials, first bump map,
// literal-space keyword separator and getTextureParams option-removal order.
function mtlTextureUris(text) {
  const maps = new Map([
    ["map_kd", "map"], ["map_ks", "specularMap"], ["map_ke", "emissiveMap"],
    ["norm", "normalMap"], ["map_bump", "bumpMap"], ["bump", "bumpMap"],
    ["disp", "displacementMap"], ["map_d", "alphaMap"],
  ]);
  const materials = new Map();
  let material;
  for (let line of text.split("\n")) {
    line = line.trim();
    if (!line || line.startsWith("#")) continue;
    const space = line.indexOf(" ");
    const key = (space < 0 ? line : line.slice(0, space)).toLowerCase();
    const value = space < 0 ? "" : line.slice(space + 1).trim();
    if (key === "newmtl") { material = new Map(); materials.set(value, material); }
    else if (material && maps.has(key)) material.set(key, value);
  }
  const uris = new Set();
  for (const properties of materials.values()) {
    const usedMaps = new Set();
    for (const [key, value] of properties) {
      const type = maps.get(key);
      if (!value || usedMaps.has(type)) continue;
      usedMaps.add(type);
      const items = value.split(/\s+/);
      for (const [option, count] of [["-bm", 2], ["-mm", 3], ["-s", 4], ["-o", 4]]) {
        const index = items.indexOf(option);
        if (index >= 0) items.splice(index, count);
      }
      const uri = items.join(" ").trim();
      if (uri) uris.add(uri);
    }
  }
  return uris;
}

/** Copies the finite local closure without changing the loader's original URL strings. */
export function collectThreeLoaderAssets(requests, { documentUrl, documentBaseUrl = documentUrl, documentRoot, fail, onResource, onUnresolvedResource, readResource = filename => fs.readFileSync(filename), usdAssetUris = null }) {
  documentRoot = normalizeDocumentRoot(documentRoot);
  const result = new Map(), entryDir = documentRoot ?? path.dirname(fileURLToPath(documentUrl));
  const add = (uri) => {
    const unresolved = () => { onUnresolvedResource?.(uri); return null; };
    if (!relativeUrl(uri) && !(documentRoot && isRootRelativeDocumentUrl(uri))) {
      if (!/^[a-z][a-z0-9+.-]*:/i.test(uri)) return unresolved();
      return null;
    }
    const resolved = documentRoot ? resolveDocumentUrl(uri, documentBaseUrl, documentRoot) : uri;
    let filename, url;
    try { url = new URL(resolved, documentBaseUrl); filename = fileURLToPath(url); }
    catch { return unresolved(); }
    const relative = path.relative(entryDir, filename);
    // External resources keep their original host route. An out-of-root
    // authored route cannot be reproduced inside this application's directory.
    if (relative === ".." || relative.startsWith(".." + path.sep) || path.isAbsolute(relative)) return unresolved();
    // Loader URLs can also name responses provided by the host at runtime.
    // Unlike an explicit module file asset, absence on disk does not prove a
    // missing resource. Retain that request and its source success/error path.
    if (!fs.existsSync(filename) || !fs.statSync(filename).isFile()) return unresolved();
    if (documentRoot) {
      const real = path.relative(fs.realpathSync(entryDir), fs.realpathSync(filename));
      if (real === ".." || real.startsWith(".." + path.sep) || path.isAbsolute(real)) return unresolved();
    }
    const fileName = relative.split(path.sep).join("/");
    onResource?.(fileName, url.href);
    if (!result.has(fileName)) result.set(fileName, { source: readResource(filename, url.href), originalFileName: filename });
    return result.get(fileName);
  };
  for (const request of requests) {
    const inline = request.loader === "GLTFLoader" && typeof request.parseText === "string";
    const asset = inline ? {source: request.parseText} : add(request.url);
    if (!asset) continue;
    if (request.loader === "LDrawLoader") {
      if (request.partPaths) collectLDrawPartAssets(asset, request, add, fail);
      continue;
    }
    if ((request.loader === "USDLoader" || request.loader === "USDZLoader") && usdAssetUris) {
      // USDLoader captures this base when load starts; resourcePath and later
      // setPath calls do not alter it. USDComposer adds a trailing separator.
      let base = request.path || extractUrlBase(request.originalUrl);
      if (base && !base.endsWith("/")) base += "/";
      for (const uri of usdAssetUris(asset.source)) {
        // LoaderUtils.resolveURL bypasses the prefix for these host URLs, but
        // concatenates a single leading '/' when the base is document-relative.
        if (/^(https?:)?\/\//i.test(uri) || /^data:.*,.*$/i.test(uri) || /^blob:.*$/i.test(uri)) continue;
        add(base + uri);
      }
      continue;
    }
    if (request.loader === "ColladaLoader") {
      if (!request.texturePaths) continue;
      let uris;
      try { uris = colladaAssetUris(asset.source); }
      catch (error) {
        // The original XML and native parser retain malformed-input behavior.
        if (error.code === "COLLADA_XML") continue;
        if (error.code === "COLLADA_BUDGET") fail?.(error.code, error.message);
        throw error;
      }
      // Both the retained TextureLoader and TGALoader use literal setPath()
      // concatenation; an image's URL is not resolved against the model URL.
      for (const uri of uris) for (const base of request.texturePaths) add(base + uri);
      continue;
    }
    if (request.loader === "FBXLoader") {
      if (!request.texturePaths) continue;
      const {uris} = fbxLoaderAssets(asset.source, fail);
      for (const uri of uris) {
        // FBX uses TextureLoader.setPath(), which prefixes even HTTP URLs.
        for (const base of request.texturePaths) add(base + uri);
      }
      continue;
    }
    if (request.loader === "MTLLoader") {
      if (!request.texturePaths) continue;
      for (const uri of mtlTextureUris(asset.source.toString("utf8"))) {
        // Pinned MaterialCreator only bypasses its prefix for HTTP(S) URLs.
        for (const base of request.texturePaths) add(/^https?:\/\//i.test(uri) ? uri : base + uri);
      }
      continue;
    }
    if (request.loader === "TDSLoader") {
      if (!request.texturePaths) continue;
      // readMap creates a TextureLoader using the live resourcePath, falling
      // back to the base captured by load(). It prefixes even absolute URLs.
      for (const uri of tdsAssetUris(asset.source, fail)) {
        for (const base of request.texturePaths) add(base + uri);
      }
      continue;
    }
    if (request.loader === "VRMLLoader") {
      if (!request.texturePaths) continue;
      let uris;
      try { uris = vrmlAssetUris(asset.source); }
      catch (error) {
        if (error.code === "VRML_PARSE") continue; // Keep malformed bytes and the native parse error.
        if (error.code === "VRML_BUDGET") fail?.(error.code, error.message);
        throw error;
      }
      for (const uri of uris) for (const base of request.texturePaths) add(base + uri);
      continue;
    }
    if (request.loader === "MaterialXLoader") {
      if (!request.texturePaths) continue;
      let uris;
      try { uris = materialxAssetUris(asset.source); }
      catch (error) {
        if (error.code === "MATERIALX_XML") continue; // The retained DOM parser keeps malformed-input behavior.
        if (error.code === "MATERIALX_BUDGET") fail?.(error.code, error.message);
        throw error;
      }
      for (const uri of uris) for (const base of request.texturePaths) add(base + uri);
      continue;
    }
    if (OBJECT_LOADERS.has(request.loader)) {
      if (!request.imagePaths) continue; // An unknown earlier load can own the sticky base.
      let json;
      try { json = JSON.parse(asset.source.toString("utf8")); } catch { continue; }
      // Keep the JSON bytes and source parse errors intact. DataTexture image
      // objects are already embedded; string URLs include ordinary/cube images.
      for (const image of Array.isArray(json?.images) ? json.images : []) {
        for (const uri of Array.isArray(image?.url) ? image.url : [image?.url]) {
          if (typeof uri !== "string") continue;
          for (const base of request.imagePaths) {
            // Match the pinned deserializeImage rule, including a single '/'
            // being concatenated with resourcePath rather than replacing it.
            add(/^(\/\/)|([a-z]+:(\/\/)?)/i.test(uri) ? uri : base + uri);
          }
        }
      }
      continue;
    }
    if (request.loader !== "GLTFLoader") continue;
    const binary = !inline && asset.source.length >= 4 && asset.source.readUInt32LE(0) === 0x46546c67;
    const base = inline ? request.parsePath : request.resourcePath || (request.path
      ? request.path + extractUrlBase(request.originalUrl)
      : extractUrlBase(request.originalUrl));
    let uris;
    try {
      uris = gltfAssetUris(asset.source, binary, inline ? (code, message) => {
        const error = new Error(message); error.code = code; throw error;
      } : fail);
    } catch (error) {
      // Inline malformed input must still reach the retained parser at runtime,
      // with its original synchronous throw or asynchronous rejection.
      if (inline && ["GLTF_JSON", "GLTF_VERSION", "GLTF_RESOURCE"].includes(error.code)) continue;
      throw error;
    }
    for (const uri of uris) {
      // LoaderUtils bypasses these host URLs, but otherwise concatenates
      // literally, including a leading '/' and a base without a final '/'.
      if (/^(https?:)?\/\//i.test(uri) || /^data:.*,.*$/i.test(uri) || /^blob:.*$/i.test(uri)) continue;
      add(base + uri);
    }
  }
  return result;
}

function extractUrlBase(url) {
  const index = url.lastIndexOf("/");
  return index === -1 ? "./" : url.slice(0, index + 1);
}
