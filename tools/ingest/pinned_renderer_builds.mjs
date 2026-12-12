import { createHash } from 'node:crypto';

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
export function createCoreLoaderBuildCheck(readHash, resolveCore) {
  const cache = new Map();
  function ownsLoaders(id) {
    if (cache.has(id)) return cache.get(id);
    const name = buildName(id);
    if (!BUILDS.has(name) || name === 'three.tsl.js') return false;
    let verified = readHash(id) === 'sha256:' + BUILDS.get(name);
    if (verified && name !== 'three.core.js') {
      const sibling = new URL('./three.core.js', id).href;
      verified = resolveCore(id) === sibling && ownsLoaders(sibling);
    }
    cache.set(id, verified);
    return verified;
  }
  return ownsLoaders;
}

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
