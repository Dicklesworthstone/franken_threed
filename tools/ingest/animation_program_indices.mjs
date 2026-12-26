/** GL's last-provoking-vertex convention on first-provoking-vertex WebGPU.
 * Build immutable index buffers from synchronous resident-history readers.
 * Smooth list programs also use this path when fixed restart markers occur;
 * preserve their vertex order and cache a no-allocation result otherwise,
 * except for independent corners needed by derivative-sensitive shading.
 * Line strips become ordered line-list pairs. Lists restart their grouping at
 * each fixed-index marker and at the selected draw's first index. Vertex IDs,
 * triangle winding, primitive order and per-instance streams stay unchanged.
 */
export function createProgramIndexLowering(device, {label, fail, maxBytes = 64 * 1024 * 1024, maxEntries = 1024}) {
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 4 || !Number.isSafeInteger(maxEntries) || maxEntries < 1)
    fail('ANIMATION_RENDER_LIMIT', 'Invalid program index cache capacity');
  const maximum = Math.min(maxBytes, device.limits.maxBufferSize ?? maxBytes);
  const entries = new Set(), resources = new Set(), retired = new Set();
  let allocatedBytes = 0, frame = 0, disposed = false;
  function destroy(entry) {
    if (!resources.delete(entry)) return;
    allocatedBytes -= entry.size;
    entry.buffer?.destroy();
    for (const buffer of entry.owned ?? []) buffer.destroy();
  }
  function drain() {
    // Only older-frame entries may be fenced: the caller submits all prior
    // frames before begin(). Never destroy a buffer already staged this frame.
    const ready = [...retired].filter(e => e.frame < frame);
    if (!ready.length) return;
    for (const e of ready) retired.delete(e);
    const release = () => { for (const e of ready) destroy(e); };
    try { Promise.resolve(device.queue.onSubmittedWorkDone()).then(release, release).catch(() => {}); }
    catch { release(); }
  }
  function evict(entry) {
    entries.delete(entry);
    if (entry.expanded) retired.add(entry.expanded);
    if (entry.size) retired.add(entry);
  }
  function hasRestart(geometry, first, end) {
    if (!geometry.indexBuffer) return false;
    if (typeof geometry.readIndex !== 'function') fail('ANIMATION_RENDER_GEOMETRY', 'Topology lowering needs resident index history');
    const restart = geometry.indexFormat === 'uint16' ? 65535 : 4294967295;
    for (let i = first; i < end; i++) if (geometry.readIndex(i) === restart) return true;
    return false;
  }
  function visit(geometry, topology, first, end, emit, flat) {
    const read = geometry.indexBuffer ? geometry.readIndex : i => i;
    if (typeof read !== 'function') fail('ANIMATION_RENDER_GEOMETRY', 'Topology lowering needs resident index history');
    const restart = geometry.indexBuffer ? geometry.indexFormat === 'uint16' ? 65535 : 4294967295 : null;
    let n = 0, a = 0, b = 0, count = 0;
    const put = value => { if (emit) emit(count, value); count++; };
    for (let i = first; i < end; i++) {
      const v = read(i);
      if (v === restart) { n = 0; continue; }
      if (topology === 'points') { put(v); }
      else if (topology === 'line-strip') {
        if (n) { put(flat ? v : a); put(flat ? a : v); }
        a = v; n = 1;
      } else if (n === 0) { a = v; n = 1; }
      else if (topology === 'lines') { put(flat ? v : a); put(flat ? a : v); n = 0; }
      else if (n === 1) { b = v; n = 2; }
      else { put(flat ? v : a); put(flat ? a : b); put(flat ? b : v); n = 0; }
      if (count * 4 > maximum) fail('ANIMATION_RENDER_LIMIT', 'Lowered indices exceed the index buffer budget');
    }
    return count;
  }
  function expandedDraw(entry, geometry, sourceIds, order) {
    const expanded = entry.expanded;
    expanded.frame = frame;
    if (!sourceIds) return expanded.result;
    if (expanded.withIds) return expanded.withIds;
    // A deindexed draw's builtin vertex_index counts corners. Morph textures
    // and other gl_VertexID users still address the original resident vertex.
    const size = expanded.result.count * 4;
    if (size > maxBytes - allocatedBytes) return entry.result;
    const ids = device.createBuffer({label: `${label}/corner-ids`, size, usage: 32, mappedAtCreation: true});
    try {
      const words = new Uint32Array(ids.getMappedRange());
      if (order) words.set(order);
      else visit(geometry, entry.topology, entry.first, entry.end, (i, v) => { words[i] = v; }, false);
      ids.unmap();
    } catch (error) { ids.destroy(); throw error; }
    expanded.owned.push(ids);
    expanded.size += size; allocatedBytes += size;
    expanded.withIds = Object.freeze({...expanded.result, sourceIds: ids});
    return expanded.withIds;
  }
  function selectDraw(entry, geometry, corners, sourceIds) {
    // Restart indices depend only on topology. Keep them available while
    // superseded vertex streams are still charged to earlier draws.
    if (!corners) return entry.result;
    if (entry.expanded) return expandedDraw(entry, geometry, sourceIds);
    const {first, end, topology, flat} = entry;
    const vertices = entry.result ? entry.result.count : end - first - (end - first) % 3;
    const size = vertices * geometry.layouts.reduce((n, layout) =>
      layout.stepMode === 'instance' ? n : n + layout.arrayStride, 0);
    if (!size || size > maximum || size + (sourceIds ? vertices * 4 : 0) > maxBytes - allocatedBytes) return entry.result;
    // Restart markers reset triangle grouping. Reuse the resident-index
    // walker so incomplete runs cannot contribute vertices across a break.
    const order = entry.result ? new Uint32Array(vertices) : null;
    if (order) visit(geometry, topology, first, end, (i, value) => { order[i] = value; }, flat);
    for (let i = 0; i < vertices; i++) {
      if ((order ? order[i] : geometry.readIndex(first + i)) >= geometry.vertexCount) return entry.result;
    }
    // Instance slots still advance per instance, including repeated divisors.
    // Their buffers belong to the geometry and outlive this expansion.
    const vertexBuffers = [...geometry.vertexBuffers], owned = [];
    try {
      for (const [stream, layout] of geometry.layouts.entries()) {
        if (layout.stepMode === 'instance') continue;
        const buffer = device.createBuffer({label: `${label}/cube-corners`, size: vertices * layout.arrayStride,
          usage: 32, mappedAtCreation: true});
        owned.push(buffer);
        vertexBuffers[stream] = buffer;
        corners.copy(stream, first, vertices, new Uint32Array(buffer.getMappedRange()), order);
        buffer.unmap();
      }
    } catch (error) { for (const buffer of owned) buffer.destroy(); throw error; }
    const result = Object.freeze({buffer: null, count: vertices, vertexBuffers: Object.freeze(vertexBuffers)});
    entry.expanded = {size, result, corners, frame, owned};
    resources.add(entry.expanded); allocatedBytes += size;
    return expandedDraw(entry, geometry, sourceIds, order);
  }
  return Object.freeze({
    begin() { frame++; drain(); },
    prepare(gpu, geometry, topology, first, end, flat = true, independentCorners = false, sourceIds = false) {
      if (disposed) fail('ANIMATION_RENDER_DISPOSED', 'Program index cache is disposed');
      const extent = geometry.indexBuffer ? geometry.indexCount : geometry.vertexCount;
      if (!['triangles', 'lines', 'line-strip', 'points'].includes(topology) || typeof flat !== 'boolean' ||
          !Number.isSafeInteger(first) || !Number.isSafeInteger(end) || first < 0 || end < first || end > extent)
        fail('ANIMATION_RENDER_GEOMETRY', 'Invalid lowered draw topology or range');
      const revision = geometry.indexRevision ?? 0;
      const corners = independentCorners && topology === 'triangles' && !flat ? geometry.corners ?? null : null;
      let hit = null, stale = false;
      for (const e of entries) {
        if (e.gpu !== gpu) continue;
        if (e.indexBuffer !== geometry.indexBuffer || e.revision !== revision || e.generation !== geometry.generation) {
          evict(e); stale = true; continue;
        }
        // Pose changes also invalidate expansions for ranges no longer drawn.
        if (e.expanded && e.expanded.corners !== geometry.corners) {
          retired.add(e.expanded); e.expanded = null; stale = true;
        }
        if (e.topology === topology && e.flat === flat && e.first === first && e.end === end) hit = e;
      }
      if (hit) {
        if (stale) drain();
        hit.frame = frame; entries.delete(hit); entries.add(hit);
        return selectDraw(hit, geometry, corners, sourceIds);
      }
      // Unchanged smooth lists keep the original native index buffer. Cache the
      // negative scan by uploaded revision, so a stable frame never rescans it.
      const passthrough = !flat && !hasRestart(geometry, first, end);
      // For implicit sequential vertices the exact size is known without a scan.
      if (!passthrough && !geometry.indexBuffer) {
        const n = end - first, count = topology === 'line-strip' ? Math.max(0, n - 1) * 2 : Math.floor(n / (topology === 'points' ? 1 : topology === 'lines' ? 2 : 3)) * (topology === 'points' ? 1 : topology === 'lines' ? 2 : 3);
        if (count * 4 > maximum) fail('ANIMATION_RENDER_LIMIT', 'Lowered indices exceed the index buffer budget');
      }
      const count = passthrough ? 0 : visit(geometry, topology, first, end, null, flat);
      if (count === 0 && !passthrough) return {buffer: null, count: 0};
      // Superseded generations and LRU entries are evicted without touching
      // buffers used by other draws in this frame. Retired bytes remain charged.
      while (entries.size >= maxEntries) {
        const candidate = [...entries].find(e => e.frame < frame);
        if (!candidate) fail('ANIMATION_RENDER_LIMIT', 'Program index cache entry budget exhausted for this frame');
        evict(candidate);
      }
      drain();
      const entry = {gpu, topology, flat, first, end, indexBuffer: geometry.indexBuffer,
        revision, generation: geometry.generation, frame, result: null, expanded: null};
      if (passthrough) {
        entries.add(entry);
        return selectDraw(entry, geometry, corners, sourceIds);
      }
      const size = count * 4;
      if (allocatedBytes + size > maxBytes) fail('ANIMATION_RENDER_LIMIT', 'Program index budget includes unfinished retired buffers');
      const buffer = device.createBuffer({label: `${label}/lowered-indices`, size, usage: 16, mappedAtCreation: true});
      try {
        const out = new Uint32Array(buffer.getMappedRange());
        visit(geometry, topology, first, end, (i, value) => { out[i] = value; }, flat);
        buffer.unmap();
      } catch (error) { buffer.destroy(); throw error; }
      const result = Object.freeze({buffer, count});
      Object.assign(entry, {size, buffer, result});
      entries.add(entry); resources.add(entry); allocatedBytes += size;
      return selectDraw(entry, geometry, corners, sourceIds);
    },
    dispose() {
      disposed = true; entries.clear(); retired.clear();
      for (const e of resources) destroy(e);
    },
    get allocatedBytes() { return allocatedBytes; },
  });
}
