import { createHash } from 'node:crypto';
import { codecLoaderHash } from './three_loader_resources.mjs';

// Immutable r186 build bytes, also recorded in evidence/01.1/build_sha256.txt.
// A path or a matching export name cannot establish a library boundary.
const BUILDS = new Map([
  ['three.core.js', '9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6'],
  ['three.module.js', '9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea'],
  ['three.webgpu.js', 'a78400fa1d359e81fcc12b84ed0a89a7fbecb4b8373e28ae8f9d2b11f6ea13bc'],
  ['three.tsl.js', '6e6b92d8ce467818944f73815a96abadc6392fb34de577d479a23810b6aeeed0'],
  ['three.webgpu.nodes.js', 'a6a3a3b59fff0496783cd77162f1733141af31d4b596a5a77004b4f1790d53f6'],
]);

function buildName(id) {
  return id?.startsWith('file:') ? /\/build\/([^/]+)$/.exec(new URL(id).pathname)?.[1] : undefined;
}

// Check the actual transform input. An earlier plugin can change the bytes
// after graph admission, even when the resolved URL is still the pinned one.
export function isPinnedRendererSource(id, code) {
  const expected = BUILDS.get(buildName(id));
  return expected !== undefined && createHash('sha256').update(code).digest('hex') === expected;
}

// Loader discovery also runs during a plain bundle without a prebuilt graph.
// The verified r186 renderer modules import and re-export one relative core.
// Check its actual resolution in this importer before using loader semantics.
export function createCoreLoaderBuildCheck(readHash, resolveImport) {
  const cache = new Map();
  function ownsLoaders(id) {
    if (cache.has(id)) return cache.get(id);
    const name = buildName(id);
    if (!BUILDS.has(name) || name === 'three.tsl.js') return false;
    let verified = readHash(id) === 'sha256:' + BUILDS.get(name);
    if (verified && name !== 'three.core.js') {
      const sibling = new URL('./three.core.js', id).href;
      verified = resolveImport(id, './three.core.js') === sibling && ownsLoaders(sibling);
    }
    cache.set(id, verified);
    return verified;
  }
  // A project-local addon must use the same pinned FileLoader as the host
  // hooks. Check each import in its own scope, including import-map redirects.
  const addons = new Map();
  ownsLoaders.addon = id => {
    if (!id?.startsWith('file:')) return null;
    if (addons.has(id)) return addons.get(id);
    const name = /\/examples\/jsm\/loaders\/(\w+)\.js$/.exec(new URL(id).pathname)?.[1];
    if (!LOADER_HASHES.has(name)) return null;
    const result = verifyAddon(id, name) ? (name === '3DMLoader' ? 'Rhino3dmLoader' : name) : null;
    addons.set(id, result);
    return result;
  };
  function verifyAddon(id, name) {
    if (readHash(id) !== 'sha256:' + LOADER_HASHES.get(name)) return false;
    const three = resolveImport(id, 'three');
    if (!three?.startsWith(new URL('../../../build/', id).href) || !ownsLoaders(three)) return false;
    return verifyImports(id, name, three);
  }
  function verifyImports(id, name, three) {
    for (const specifier of HELPER_IMPORTS.get(name) ?? []) {
      const url = resolveImport(id, specifier);
      if (specifier === 'three') {
        if (url !== three) return false;
        continue;
      }
      if (url !== new URL(specifier, id).href || readHash(url) !== 'sha256:' + HELPER_HASHES.get(specifier)) return false;
      if (!verifyImports(url, specifier, three)) return false;
    }
    return true;
  }
  return ownsLoaders;
}

// Exact r186 source modules in examples/jsm. The bundled libraries below
// have no imports. Check transitive imports in their own resolver scopes.
const LOADER_HASHES = new Map([
  ['GLTFLoader', '131c0f78c01d19368ae495caa65b3adaa10487810a36a05bb5901b769a35ac16'],
  ['FontLoader', 'a8d78ab85e596ef6c274023ee165520000f010011553dbfafe5c966387aca3d8'],
  ['UltraHDRLoader', 'fd67cf0e861d9f4eeb02e3b5acc62896658edafb6410eb4fc4c178352c0a6971'],
  ['DRACOLoader', codecLoaderHash('DRACOLoader')],
  ['KTX2Loader', codecLoaderHash('KTX2Loader')],
  ['3DMLoader', codecLoaderHash('3DMLoader')],
]);
const HELPER_IMPORTS = new Map([
  ['GLTFLoader', ['../utils/BufferGeometryUtils.js', '../utils/SkeletonUtils.js']],
  ['KTX2Loader', ['../utils/WorkerPool.js', '../libs/ktx-parse.module.js', '../libs/zstddec.module.js', '../math/ColorSpaces.js']],
  ['3DMLoader', ['../loaders/EXRLoader.js']],
  ['../utils/BufferGeometryUtils.js', ['three']],
  ['../utils/SkeletonUtils.js', ['three']],
  ['../math/ColorSpaces.js', ['three']],
  ['../loaders/EXRLoader.js', ['three', '../libs/fflate.module.js']],
]);
const HELPER_HASHES = new Map([
  ['../utils/BufferGeometryUtils.js', '9fb63427ce6641fa14fd0baff9cc4d1b5f9c3d85fd084bf2e90e803c44ec1797'],
  ['../utils/SkeletonUtils.js', 'b1632a703206c3d830de9fcbe515696770d04b71a15ee6b50afa6d2c3298c86f'],
  ['../utils/WorkerPool.js', '5ac7095fd566bc9ae48376055fd66edf27cb9ebbf9e1269dc206bfd4933ae9eb'],
  ['../libs/ktx-parse.module.js', 'f40c491f6c44dde511268121f778a0050e73b1a15fd844c1ae2c78c73213eafc'],
  ['../libs/zstddec.module.js', '5cbf818e842628a4464e748594a6deae18ceddda3c2f541e7b3a0ff5fc7611e2'],
  ['../math/ColorSpaces.js', 'cc35c01c793cd17ccded7bc8142abffd3ce0d60dd6de8d5d216983bd05aee262'],
  ['../loaders/EXRLoader.js', '1355b32a2ee1226bffd0f96558f3d21e300832813ab70d51ec971025ebc34d5d'],
  ['../libs/fflate.module.js', '209a4412eb48ce609edb4391992a792ffcc3983d30ee7e2b0b89a8c470f3cd8a'],
]);

/** A renderer build owns its internal native calls only when its resolved
 * dependencies are the pinned modules from the same distribution. Keep full
 * module URLs as identities, including when two installations have equal bytes.
 */
export function pinnedRendererBuilds(modules) {
  const candidates = new Map();
  for (const mod of modules) {
    if (!mod.id?.startsWith('file:') || mod.analysis_complete === false ||
        mod.dynamic_imports?.length || !Array.isArray(mod.static_imports)) continue;
    const expected = BUILDS.get(buildName(mod.id));
    if (expected && mod.content_hash === 'sha256:' + expected) candidates.set(mod.id, mod);
  }

  const verified = new Set();
  // The pinned modules have three dependency levels: core, renderers, then TSL.
  function verify(id) {
    if (verified.has(id)) return true;
    const mod = candidates.get(id);
    if (!mod) return false;
    const name = new URL(id).pathname.split('/').at(-1);
    const dependency = name === 'three.core.js' ? null :
      name === 'three.tsl.js' ? './three.webgpu.js' : './three.core.js';
    if (dependency === null) {
      if (mod.static_imports.length) return false;
    } else {
      const sibling = new URL(dependency, id).href;
      const specifier = name === 'three.tsl.js' ? 'three/webgpu' : dependency;
      if (!mod.static_imports.length || !mod.static_imports.every(request =>
          request.specifier === specifier && request.resolved_id === sibling) || !verify(sibling)) return false;
    }
    verified.add(id);
    return true;
  }
  for (const id of candidates.keys()) verify(id);
  return verified;
}
