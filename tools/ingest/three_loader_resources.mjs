/** A finite embedded resource route for the pinned Three.js loader host calls.
 * Logical URLs stay in the upstream loader: its manager, caches, deduplication,
 * glTF resource bases and callbacks are unchanged. The final Request, image.src
 * or bitmap fetch receives an embedded response URL; exact source codec-worker
 * sites forward to the native constructor. No global host function or
 * LoadingManager is replaced. Unknown URLs retain their host route.
 */
import { createHash } from "node:crypto";
import path from "node:path";
import { pathToFileURL } from "node:url";
import * as walk from "acorn-walk";

export const LOADER_RESOURCES_IMPORT = "f3d:standalone-loader-resources";
export const LOADER_RESOURCES_FILE = "f3d-loader-resources.mjs";
const RESOLVE = "__f3dResolveLoaderResource";
const SET_IMAGE = "__f3dSetLoaderImage";
const CREATE_WORKER = "__f3dCreateLoaderWorker";
const FETCH = "__f3dFetchLoaderResource";
const REQUEST = "__f3dCreateLoaderRequest";
const ROOT = new URL("../../upstream/three.js/", import.meta.url).href;
// Exact modules from r186 source commit 148ef33ecb6d2502ff796d4554abd1549c95d519.
// The surrounding lexical scope is part of the fingerprint: a custom Request,
// fetch or Worker binding must not receive a host hook just because a loader
// class body happens to be unchanged.
const MODULES = new Map([
  ["build/three.core.js", "9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6"],
  ["build/three.module.js", "9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea"],
  ["src/loaders/Loader.js", "951f06ea3126819c2ccceea3db3fbeaaaf8159fde3edfd4a6119a4d59e5b7abc"],
  ["src/loaders/Cache.js", "e07792536bda2efe6ba985ff8b0fd4c33635bfebc283fece85125218d66fa653"],
  ["src/loaders/FileLoader.js", "e3f730f2fdefdd4e9285883fb2eb7ca40e13d58ea96e969a669d3eaacd7d0c03"],
  ["src/loaders/ImageLoader.js", "0507db81b6214afd32f4c781e08acd88005ab4988f93de583f34ded571f1fbcc"],
  ["src/loaders/ImageBitmapLoader.js", "466fc2172c6d1c8d4ee40dc041785a783e09bbef79c3017a945024b8d2166c30"],
  ["examples/jsm/loaders/usd/USDComposer.js", "ab69972fe70cdb53a6ffa935ba4dbe541cbac4dc6c1b28faa3a3ad389e15cefb"],
  ["examples/jsm/loaders/DRACOLoader.js", "fdafdf4aa11bbc65d89adb338efd844bedf94073702f9049240ff1f1ea48ad5f"],
  ["examples/jsm/loaders/KTX2Loader.js", "3a3233ce3409443076d3414b78832e1405fcfac5ecb34d367365fd0781127d6c"],
  ["examples/jsm/loaders/3DMLoader.js", "18d44a9b6e28c52f3d2fe8d9706eaffe0342961fde88f73cd497fa673dd8c40a"],
  ["examples/jsm/libs/meshopt_decoder.module.js", "d428e73a000057c6c94bfcedc3412d0c2dc14ca8800e88553aab05113ad2bf19"],
]);
const METHODS = new Map([
  ["FileLoader", "load"], ["ImageLoader", "load"], ["ImageBitmapLoader", "load"],
  ["USDComposer", "_createTextureFromData"],
]);
const WORKER_ARGUMENTS = new Map([
  ["examples/jsm/loaders/DRACOLoader.js", "this.workerSourceURL"],
  ["examples/jsm/loaders/KTX2Loader.js", "this.workerSourceURL"],
  ["examples/jsm/loaders/3DMLoader.js", "this.workerSourceURL"],
  ["examples/jsm/libs/meshopt_decoder.module.js", "url"],
]);
const hash = value => createHash("sha256").update(value).digest("hex");

// Discovery and the host edits must use the same pin in every installation.
export function loaderModuleHash(name) {
  return MODULES.get(`examples/jsm/loaders/${name}.js`);
}
const INSTALLED_HOOKS = ["build/three.core.js", "examples/jsm/loaders/usd/USDComposer.js", ...WORKER_ARGUMENTS.keys()];

/** Return focused AST edits; modified or foreign implementations are untouched. */
export function isThreeLoaderWorkerSource(source, id, packageRootUrl) {
  return pinnedLoaderModule(source, id, packageRootUrl) !== null;
}

function pinnedLoaderModule(source, id, packageRootUrl) {
  const canonical = value => {
    const url = value.startsWith("file:") ? new URL(value) : pathToFileURL(path.resolve(value));
    url.search = ""; url.hash = ""; return url.href;
  };
  const root = packageRootUrl ? canonical(packageRootUrl).replace(/\/?$/, "/") : ROOT;
  const module = canonical(id);
  // Keep source-local host calls in an installed core, USD image composer
  // or codec loader tied to both the module suffix and its complete bytes.
  const relative = module.startsWith(root) ? module.slice(root.length) :
    INSTALLED_HOOKS.find(file => module.endsWith("/" + file));
  return MODULES.has(relative) && hash(source) === MODULES.get(relative) ? relative : null;
}

// The r186 Basis wrapper builds its Embind argument adapter with Function().
// Use its already captured converters and destructors directly in the worker.
// Keep the native argument check, receiver, wire conversion and cleanup order.
const BASIS_HASH = "8478b5b6d6b74e7d3082b89f6417321d8d1dc0307f2b30d4484bb11b441696a1";
const BASIS_FACTORY = "var invokerFn=newFunc(Function,args)(...closureArgs);";
const BASIS_INVOKER = `var invokerFn = function(...values) {
  if (values.length !== argCount - 2)
    throwBindingError('function ' + humanName + ' called with ' + values.length + ' arguments, expected ' + (argCount - 2));
  var destructors = needsDestructorStack ? [] : null;
  var wired = [];
  if (isClassMethodFunc) wired.push(argTypes[1].toWireType(destructors, this));
  for (var i = 0; i < values.length; ++i)
    wired.push(argTypes[i + 2].toWireType(destructors, values[i]));
  var result = cppInvokerFunc(cppTargetFunc, ...wired);
  if (destructors) runDestructors(destructors);
  else {
    var first = isClassMethodFunc ? 1 : 2, next = 7 + values.length;
    for (var i = first; i < argCount; ++i) {
      if (argTypes[i].destructorFunction === null) continue;
      var destroy = closureArgs[next++];
      destroy(wired[i - first]);
    }
  }
  if (returns) return argTypes[0].fromWireType(result);
};
Object.defineProperty(invokerFn, 'length', {value: argCount - 2});`;
const BASIS_METHOD_FACTORY = "var invokerFunction=newFunc(Function,params)(...args);";
const BASIS_METHOD = `var invokerFunction = function(obj, func, destructorsRef, pointer) {
  var values = kind === 0 ? [obj] : [];
  for (var type of types) {
    values.push(type.readValueFromPointer(pointer));
    pointer += type.argPackAdvance;
  }
  var result = kind === 1 ? new func(...values) : func.call(...values);
  if (!retType.isVoid) return emval_returnValue(retType, destructorsRef, result);
};`;

export function threeLoaderResourceEdits(source, ast, id, packageRootUrl, {worker = false, readAsset} = {}) {
  const relative = pinnedLoaderModule(source, id, packageRootUrl);
  if (relative === null) return [];
  const edits = [], imports = new Set();
  const workerArgument = WORKER_ARGUMENTS.get(relative);
  if (workerArgument) {
    const sites = [];
    walk.simple(ast, {
      NewExpression(value) {
        if (value.callee.type === "Identifier" && value.callee.name === "Worker" &&
            value.arguments.length === 1 &&
            source.slice(value.arguments[0].start, value.arguments[0].end) === workerArgument) sites.push(value);
      },
    });
    if (sites.length !== 1) throw new Error(`Pinned ${relative} has an unexpected worker constructor shape`);
    // Keep source-created Blobs, self-contained decoder payloads, transferred
    // buffers, pools and disposal. Only native construction crosses this exact
    // source boundary, before bundling erases module identity.
    edits.push({ type: "replace", pos: sites[0].start, end: sites[0].end, codecWorker: true,
      text: `${CREATE_WORKER}(Worker, ${workerArgument})`, priority: 2 });
    imports.add(`createThreeLoaderWorker as ${CREATE_WORKER}`);
    if (readAsset && relative === "examples/jsm/loaders/KTX2Loader.js") {
      // A URL modifier or setTranscoderPath can supply different code. Match
      // the actual response too, only where the worker body is assembled.
      let wrapper;
      try {
        wrapper = readAsset(new URL("../libs/basis/basis_transcoder.js", id), "utf8");
      } catch (error) {
        // A custom transcoder path need not ship the default decoder.
        if (error.code !== "ENOENT") throw error;
      }
      if (wrapper && hash(wrapper) === BASIS_HASH) walk.simple(ast, {
        ArrayExpression(node) {
          // The earlier Promise.all array contains the pending request.
          const part = node.elements.find((item, i) => item?.type === "Identifier" &&
            item.name === "jsContent" && node.elements[i - 1]?.value === "/* basis_transcoder.js */");
          if (part) edits.push({type: "replace", pos: part.start, end: part.end, priority: 2,
            text: `jsContent === ${JSON.stringify(wrapper)} ? jsContent` +
              `.replace(${JSON.stringify(BASIS_FACTORY)}, ${JSON.stringify(BASIS_INVOKER)})` +
              `.replace(${JSON.stringify(BASIS_METHOD_FACTORY)}, ${JSON.stringify(BASIS_METHOD)}) : jsContent`});
        },
      });
    }
  }
  for (const node of ast.body) {
    if (node.type !== "ClassDeclaration") continue;
    if (!METHODS.has(node.id?.name)) continue;
    const load = node.body.body.find(method => method.key?.name === METHODS.get(node.id.name));
    const sites = [];
    const url = value => value?.type === "Identifier" && value.name === "url";
    walk.simple(load.value.body, {
      NewExpression(value) {
        if (node.id.name === "FileLoader" && value.callee.type === "Identifier" &&
            value.callee.name === "Request" && url(value.arguments[0])) sites.push(value.arguments[0]);
      },
      AssignmentExpression(value) {
        if (["ImageLoader", "USDComposer"].includes(node.id.name) && value.left.type === "MemberExpression" &&
            !value.left.computed && value.left.object.name === "image" &&
            value.left.property.name === "src" && url(value.right))
          sites.push(node.id.name === "USDComposer" && !worker ? value : value.right);
      },
      CallExpression(value) {
        if (node.id.name === "ImageBitmapLoader" && value.callee.type === "Identifier" &&
            value.callee.name === "fetch" && url(value.arguments[0])) sites.push(value.arguments[0]);
      },
    });
    if (sites.length !== 1) throw new Error(`Pinned ${node.id.name} has an unexpected resource request shape`);
    if (node.id.name === "USDComposer" && !worker) {
      // The composer exposes its Image to callbacks before the setter runs.
      // Keep the setter with its URL resolver across the bundling boundary.
      edits.push({type: "replace", pos: sites[0].start, end: sites[0].end,
        text: `${SET_IMAGE}(image, url)`, priority: 2, usdImage: true});
      imports.add(`setThreeLoaderImage as ${SET_IMAGE}`);
      continue;
    }
    edits.push({ type: "replace", pos: sites[0].start, end: sites[0].end,
      text: `${RESOLVE}(url)`, priority: 2 });
    imports.add(`resolveThreeLoaderResource as ${RESOLVE}`);
    if (worker && ["FileLoader", "ImageBitmapLoader"].includes(node.id.name)) {
      // The complete source fingerprint owns these host sites. Wrappers keep
      // their native objects/options and expose no arbitrary application fetch.
      walk.simple(load.value.body, {
        NewExpression(value) {
          if (node.id.name !== "FileLoader" || value.callee.type !== "Identifier" || value.callee.name !== "Request") return;
          edits.push({type: "replace", pos: value.start, end: value.arguments[0].start,
            text: `${REQUEST}(Request, `, priority: 2});
          imports.add(`createThreeLoaderRequest as ${REQUEST}`);
        },
        CallExpression(value) {
          if (value.callee.type !== "Identifier" || value.callee.name !== "fetch") return;
          edits.push({type: "replace", pos: value.callee.start, end: value.arguments[0].start,
            text: `${FETCH}(fetch, `, priority: 2});
          imports.add(`fetchThreeLoaderResource as ${FETCH}`);
        },
      });
    }
  }
  if (edits.length) edits.push({ type: "insert", pos: 0, priority: 0,
    text: `import { ${[...imports].join(", ")} } from ${JSON.stringify(LOADER_RESOURCES_IMPORT)};\n` });
  return edits;
}

/** Worker lookup uses the original entry's explicit virtual URL. Physical
 * resources remain native URL assets: ordinary builds fetch copied files and
 * the existing packer embeds them. Neither document nor worker globals change.
 */
export function createThreeWorkerLoaderResourceModule(entries, virtualBase) {
  return `const resources = new Map([${entries.map(([logical, physical]) =>
    `[${JSON.stringify(logical)}, new URL(${JSON.stringify(physical)}, import.meta.url).href]`).join(",")}]);
const virtualBase = ${JSON.stringify(virtualBase)};
export function resolveThreeLoaderResource(url) {
  if (typeof url !== 'string' || /^[a-z][a-z0-9+.-]*:/i.test(url)) return url;
  try { return resources.get(new URL(url, virtualBase).href) ?? url; }
  catch { return url; }
}

export function createThreeLoaderRequest(NativeRequest, ...args) { return new NativeRequest(...args); }
export function fetchThreeLoaderResource(nativeFetch, ...args) { return nativeFetch(...args); }
export function createThreeLoaderWorker(NativeWorker, ...args) { return new NativeWorker(...args); }
`;
}

export function isThreeWorkerLoaderResourceModule(source, ast) {
  const values = ast.body[0]?.declarations?.[0]?.init?.arguments?.[0];
  const base = ast.body[1]?.declarations?.[0]?.init;
  if (values?.type !== 'ArrayExpression' || base?.type !== 'Literal' || typeof base.value !== 'string') return false;
  try {
    const entries = values.elements.map(entry => {
      const [logical, physical] = entry.elements;
      const value = physical.object.arguments[0];
      if (logical.type !== 'Literal' || typeof logical.value !== 'string' || value.type !== 'Literal' || typeof value.value !== 'string')
        throw new Error('Nonliteral worker loader resource');
      return [logical.value, value.value];
    });
    return source === createThreeWorkerLoaderResourceModule(entries, base.value);
  } catch { return false; }
}

const MIME = {
  ".json": "application/json", ".gltf": "model/gltf+json", ".glb": "model/gltf-binary",
  ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
  ".webp": "image/webp", ".avif": "image/avif", ".svg": "image/svg+xml",
  ".txt": "text/plain", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".wav": "audio/wav",
  ".mp4": "video/mp4", ".webm": "video/webm", ".ktx2": "image/ktx2",
  ".wasm": "application/wasm", ".js": "text/javascript", ".mjs": "text/javascript",
};

function dataPrefix(mime, url) {
  const identity = mime === "application/wasm" ? "" : `;f3d-id=${hash(url)}`;
  return `data:${mime}${identity};base64,`;
}

const SHARED_LOOKUP = `
  if (Array.isArray(embedded)) {
    const original = resources.get(embedded[0]);
    return embedded[1] + original.slice(original.indexOf(',') + 1) + requested.hash;
  }`;

/** Embed original bytes, including glTF JSON. Its sidecars resolve from the
 * original logical URL inside GLTFLoader, never from a data URL's fake base.
 * The bound includes encoded table bytes, also charged by packHtml as source.
 */
export function createThreeLoaderResourceModule(assets, { logicalURLs = null, documentPath = null, maxBytes = 64 * 1024 * 1024, usdImages = false, codecWorkers = true } = {}) {
  const entries = [], ownersByMime = new Map();
  let bytes = 0, savings = 0;
  for (const [filename, asset] of [...assets].sort(([a], [b]) => a.localeCompare(b))) {
    const mime = MIME[path.extname(filename).toLowerCase()] ?? "application/octet-stream";
    const encoded = Buffer.from(asset.source).toString("base64");
    // Share only the body. The retained loader still sees every logical URL,
    // and each host request keeps its original MIME, identity and fragment.
    if (!ownersByMime.has(mime)) ownersByMime.set(mime, new Map());
    const owners = ownersByMime.get(mime);
    let owner = owners.get(encoded);
    const urls = logicalURLs?.get(filename) ?? [filename.split("/").map(encodeURIComponent).join("/")];
    for (const url of [...urls].sort()) {
      const prefix = dataPrefix(mime, url);
      const literalBytes = prefix.length + encoded.length;
      const reference = [owner, prefix];
      // Exclude the two outer quotes already omitted for literal data URLs.
      const referenceBytes = owner === undefined ? Infinity : Buffer.byteLength(JSON.stringify(reference)) - 2;
      bytes += Buffer.byteLength(url) + Math.min(literalBytes, referenceBytes);
      if (bytes > maxBytes) throw new Error("F3D_LOADER_RESOURCE_LIMIT: Embedded loader assets exceed the byte limit");
      if (referenceBytes < literalBytes) {
        savings += literalBytes - referenceBytes;
        entries.push([url, reference]);
      } else entries.push([url, prefix + encoded]);
      if (owner === undefined) {
        owner = url;
        owners.set(encoded, owner);
      }
    }
  }
  // A few tiny repeats can cost more in lookup code than they save in data.
  if (savings && savings <= SHARED_LOOKUP.length && bytes + savings <= maxBytes) {
    const originals = new Map(entries);
    for (const entry of entries) if (Array.isArray(entry[1])) {
      const [owner, prefix] = entry[1], original = originals.get(owner);
      entry[1] = prefix + original.slice(original.indexOf(",") + 1);
    }
  }
  return resourceModule(entries, documentPath === null ? null : documentPath.split("/").map(encodeURIComponent).join("/")) +
    (codecWorkers ? CODEC_WORKER_HOST : "") +
    (usdImages ? USD_IMAGE_HOST : "");
}

const USD_IMAGE_HOST = `export function setThreeLoaderImage(image, url) {
  image.src = resolveThreeLoaderResource(url);
}
`;

function resourceModule(entries, documentPath = null) {
  // Root-mounted builds keep the source page's logical path when a standalone
  // HTML file moves. A changed document base continues to use the host's URL.
  // Preserve the original default helper verbatim so older builds still pack.
  const rootDeclaration = documentPath === null
    ? "const resourceRoot = typeof document === 'undefined' ? null : new URL('./', document.URL).href;"
    : `const sourceDocumentPath = ${JSON.stringify(documentPath)};
const resourceRoot = typeof document === 'undefined' ? null : new URL('/', document.URL).href;
const initialDocumentURL = typeof document === 'undefined' ? null : document.URL;
const sourceDocumentURL = resourceRoot === null ? null : new URL(sourceDocumentPath, resourceRoot).href;`;
  const base = documentPath === null ? "document.baseURI"
    : "document.baseURI === initialDocumentURL ? sourceDocumentURL : document.baseURI";
  const shared = entries.some(([, value]) => Array.isArray(value)) ? SHARED_LOOKUP : "";
  return `// Finite source-identified loader assets; unknown URLs retain their network route.
const resources = new Map(${JSON.stringify(entries)});
${rootDeclaration}
export function resolveThreeLoaderResource(url) {
  if (typeof url !== 'string' || resourceRoot === null) return url;
  let requested, key;
  try {
    requested = new URL(url, ${base});
    if (!requested.href.startsWith(resourceRoot)) return url;
    key = requested.href.slice(resourceRoot.length);
  } catch { return url; }
  const embedded = resources.get(key);${shared}
  return embedded === undefined ? url : embedded + requested.hash;
}
`;
}

const CODEC_WORKER_HOST = `// Host boundary emitted for exact pinned codec-loader constructor edits. Source
// owns its Blob worker body, messages, transfer lists, pools and URL lifetime.
// Passing the constructor first preserves its lookup before URL/options effects.
export function createThreeLoaderWorker(Worker, ...args) {
  return new Worker(...args);
}
`;

/** The packer may retain the native Blob-worker host call only in this exact
 * emitted runtime. A matching filename, export name or comment is insufficient;
 * extra statements, shadowed hosts and changed function bodies are refused.
 */
export function readThreeLoaderResourceModule(source, ast) {
  const declaration = ast.body[0]?.declarations?.[0];
  const entriesNode = declaration?.init?.arguments?.[0];
  if (declaration?.id?.name !== "resources" || entriesNode?.type !== "ArrayExpression") return null;
  try {
    const entries = JSON.parse(source.slice(entriesNode.start, entriesNode.end));
    if (!Array.isArray(entries)) return null;
    const payloads = new Map(), seen = new Set();
    for (const entry of entries) {
      if (!Array.isArray(entry) || entry.length !== 2 || typeof entry[0] !== "string" || seen.has(entry[0])) return null;
      const [url, value] = entry;
      seen.add(url);
      if (typeof value === "string" && value.startsWith("data:")) {
        payloads.set(url, {data: value, uses: 1});
      } else {
        // References must point straight to an earlier literal. Never expand
        // the same model repeatedly just to discover its CSP requirements.
        if (!Array.isArray(value) || value.length !== 2) return null;
        const owner = payloads.get(value[0]);
        const mime = owner && /^data:([^;,]+);/.exec(owner.data)?.[1];
        if (!mime || value[1] !== dataPrefix(mime, url)) return null;
        owner.uses++;
      }
    }
    const usdImages = source.endsWith(USD_IMAGE_HOST);
    const runtime = usdImages ? source.slice(0, -USD_IMAGE_HOST.length) : source;
    const base = runtime.endsWith(CODEC_WORKER_HOST) ? runtime.slice(0, -CODEC_WORKER_HOST.length) : runtime;
    if (base === resourceModule(entries)) return {entries, usdImages, payloads};
    const pathDeclaration = ast.body[1]?.declarations?.[0];
    return pathDeclaration?.id?.name === "sourceDocumentPath" &&
      pathDeclaration.init?.type === "Literal" && typeof pathDeclaration.init.value === "string" &&
      base === resourceModule(entries, pathDeclaration.init.value) ? {entries, usdImages, payloads} : null;
  } catch { return null; }
}

export function isThreeLoaderResourceModule(source, ast) {
  return readThreeLoaderResourceModule(source, ast) !== null;
}
