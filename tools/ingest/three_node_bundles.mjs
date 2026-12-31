/** Source BundleGroup records and their accepted resource lifetimes.
 * Native GPU command caching remains in animation_render_bundles.mjs. This
 * owner retains source selection; static changes refresh policy, not selection.
 */
import {createThreeNodeBundleGeometry} from './three_node_bundle_geometry.mjs';

export function createThreeNodeBundles(three, {maxEntries = 16384, maxBytes = 64 * 1024 * 1024, onGeometry,
  fail = (code, message) => { throw new Error(`${code}: ${message}`); }} = {}) {
  let groups = new WeakMap(), disposed = false;
  const entries = new Set(), wrappers = new WeakMap();
  const geometry = createThreeNodeBundleGeometry(three, {maxBytes, fail, onGeometry});
  const contextKey = (target, mrt, depth) => `${target === null ? 'default' :
    [target.textures.length, target.texture.format, target.texture.type, target.samples,
      target.depthBuffer, target.stencilBuffer].join(':')}-${mrt?.id ?? 'default'}-${depth}`;
  // A frame and its persistent bundle can hold the same upload generation.
  // Releasing a frame must not recapture current source resource values.
  function resources(owner) {
    if (!owner) return owner;
    let wrapper = wrappers.get(owner);
    if (wrapper) return wrapper;
    const refs = new Map(), methods = new Map();
    const retain = token => { refs.set(token, (refs.get(token) ?? 0) + 1); return token; };
    const release = token => {
      const count = refs.get(token);
      if (count > 1) { refs.set(token, count - 1); return; }
      refs.delete(token); owner.release(token);
    };
    wrapper = new Proxy({}, {get(_target, key) {
      if (key === 'retain') return retain;
      if (key === 'release') return release;
      const value = owner[key];
      if (typeof value !== 'function') return value;
      if (!methods.has(key)) methods.set(key, key === 'captureBinding' || key === 'capture' || key === 'captureShared' ||
          key === 'refreshIndirect' || key === 'refreshStorage' || key === 'captureIndirectAlias'
        ? (...args) => { const token = value.apply(owner, args); return token === null ? null : retain(token); } : value.bind(owner));
      return methods.get(key);
    }});
    wrappers.set(owner, wrapper); return wrapper;
  }
  // The source cache is weak in both group and camera. Keep only the leases
  // needed for disposal in the enumerable registry. Holding an entire draw
  // here would root its object, group, camera and all recorded uniforms.
  function releaseLeases(leases) {
    for (let i = leases.length - 2; i >= 0; i -= 2) {
      const owner = leases[i], lease = leases[i + 1];
      if (owner === null) lease.release();
      else owner.release(lease);
    }
    leases.length = 0;
  }
  function retire(record) {
    if (!entries.delete(record)) return;
    finalizer.unregister(record);
    releaseLeases(record.leases);
  }
  const finalizer = new FinalizationRegistry(retire);
  function reserve(entry) {
    if (entries.size >= maxEntries) {
      // Collection and finalization need not happen in the same turn. Reap
      // collected entries synchronously before reporting a real capacity hit.
      for (const record of entries) if (!record.ref.deref()) retire(record);
      if (entries.size >= maxEntries) fail('LIMIT', 'Source bundle records exceed their capacity');
    }
    const record = {ref: new WeakRef(entry), leases: []};
    entries.add(record);
    finalizer.register(entry, record, record);
    return record;
  }
  return Object.freeze({resources,
    select(group, camera, target, mrt, depth = 0, record = true) {
      if (disposed) fail('DISPOSED', 'Source bundle owner is disposed');
      let cameras = groups.get(group), contexts = cameras?.get(camera);
      const key = contextKey(target, mrt, depth);
      let entry = contexts?.get(key);
      if (!entry) {
        entry = {group, camera, key, version: null, draws: null, tokens: new WeakMap()};
        // compileAsync projects the group but never records bundle commands.
        if (record) {
          entry.record = reserve(entry);
          if (!cameras) { cameras = new WeakMap(); groups.set(group, cameras); }
          if (!contexts) { contexts = new Map(); cameras.set(camera, contexts); }
          contexts.set(key, entry);
        }
      }
      return {entry, group, warm: entry.draws !== null && entry.version === group.version,
        opaque: [], transparent: []};
    },
    token(entry, object, material, passId) {
      let materials = entry.tokens.get(object);
      if (!materials) { materials = new WeakMap(); entry.tokens.set(object, materials); }
      let passes = materials.get(material);
      if (!passes) { passes = new Map(); materials.set(material, passes); }
      if (!passes.has(passId)) passes.set(passId, {dimensions: null});
      return passes.get(passId);
    },
    hasGeometryHistory: owner => geometry.hasHistory(owner),
    hasConstantNormals: geometry.hasConstantNormals,
    captureGeometry(view, attributes, renderId, inputs = null, captureIndexAttribute = null, held = null, owner = null, ambientNormal = false,
        recorded = null, packetRange = false, fillIndex) {
      // Generated streams install into private views only. Freeze all streams
      // at the same upload boundary, before ordinary NodeFrame updates.
      attributes?.install();
      const names = recorded ? null : inputs?.map(input => input.name) ?? null;
      return geometry.capture(view, renderId, names, captureIndexAttribute, held, owner,
        ambientNormal, recorded, packetRange, fillIndex);
    },
    commit(selection, draws, version = selection.group.version) {
      if (disposed) fail('DISPOSED', 'Source bundle owner is disposed');
      // Warm draws keep the recorded ranges and winding. Uniforms belong to
      // the program observer and each accepted frame, not this lease owner.
      // Keep the original holds when even the immutable geometry views match.
      const previous = selection.entry.draws;
      if (selection.warm && selection.entry.version === version && previous?.length === draws.length &&
          draws.every((draw, i) => {
            const old = previous[i];
            return draw.bundleWarm && draw.binding === old.binding &&
              draw.bundleGeometry?.geometry === old.bundleGeometry?.geometry &&
              draw.nodeTextures === old.nodeTextures && draw.nodeStorage === old.nodeStorage &&
              draw.nodeVertexStorage === old.nodeVertexStorage && draw.nodeIndirect === old.nodeIndirect &&
              draw.bundleTextureOwner === old.bundleTextureOwner && draw.bundleStorageOwner === old.bundleStorageOwner &&
              draw.nodeViews === null && draw.bundleRanges === null;
          })) return;
      const retained = [], leases = [], geometryLeases = new Map();
      const retain = (owner, lease) => {
        owner.retain(lease);
        leases.push(owner, lease);
      };
      try {
        for (const draw of draws) {
          // Several draws may share a frame lease. Each recorded group needs
          // its own reference until replacement or retirement.
          let lease = geometryLeases.get(draw.bundleGeometry) ?? null;
          if (!lease && draw.bundleGeometry) {
            lease = draw.bundleGeometry.retain();
            leases.push(null, lease);
            geometryLeases.set(draw.bundleGeometry, lease);
          }
          for (const binding of draw.nodeTextures) retain(draw.bundleTextureOwner, binding.lease);
          for (const binding of draw.nodeStorage) retain(draw.bundleStorageOwner, binding.lease);
          for (const vertexLease of draw.nodeVertexStorage ?? []) retain(draw.bundleStorageOwner, vertexLease);
          if (draw.nodeIndirect) retain(draw.bundleStorageOwner, draw.nodeIndirect.lease);
          // Do not pin the projection lists or the first frame's uniform pages.
          retained.push(Object.freeze({...draw, bundleSelection: null, nodeUniforms: null, bundleGeometry: lease}));
        }
      } catch (error) {
        releaseLeases(leases);
        throw error;
      }
      releaseLeases(selection.entry.record.leases);
      selection.entry.record.leases = leases;
      selection.entry.draws = Object.freeze(retained);
      selection.entry.version = version;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const record of entries) retire(record);
      groups = new WeakMap(); geometry.dispose();
    },
  });
}
