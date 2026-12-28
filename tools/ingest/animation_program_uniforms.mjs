/** Device-aligned, paged uniforms for compiled program draws.
 * Preparation reserves slots from reflected block sizes and draw demand, capped
 * by maxBytes (GPU storage and a separate equally bounded CPU shadow). It never
 * replaces published pages or bind groups. Growth cannot invalidate earlier
 * commands, including commands staged before an asynchronous registration.
 *
 * All native allocation/validation happens in preparation, not stage()/write().
 * Submit the preceding frame before begin(); queue writes then precede this
 * frame's submission. Stable page/group/offset choices remain bundle-cacheable.
 * A tight byte budget may admit fewer than maxDraws; stage fails, never truncates.
 */
import {subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

// The renderer publishes a readable packet and retains the accepted bytes
// under its existing copy-on-write contract. ArrayCamera's patched copies
// and ordinary caller-owned arrays never carry that proof.
const sharedSnapshots = new WeakMap();
export function snapshotSharedUniform(history) {
  const snapshot = history.bytes.slice();
  history.published = true;
  sharedSnapshots.set(snapshot, history.bytes);
  return snapshot;
}

// Compare representations, including NaN payloads and signed zero. A caller
// may reuse and mutate the same Uint8Array between two logical draws.
function samePacket(page, offset, bytes, shared, retained) {
  if (bytes.byteOffset % 4 === 0 && bytes.length >= 32) {
    // Animated transforms can follow a stable material prefix. Probe the
    // previous differing word first. Only a full comparison proves equality.
    const at = page.probe < bytes.length ? page.probe : 0;
    if (page.staged[offset + at] !== bytes[at]) return false;
    // Keep a camera view until begin(). Static bundles also retain individual
    // object packets across frames. Remember the view, never the comparison.
    const buffer = bytes.buffer, whole = bytes.byteLength === buffer.byteLength;
    const cached = whole && (shared?.words?.buffer === buffer ? shared.words : retained?.get(buffer));
    const words = cached || new Uint32Array(buffer, bytes.byteOffset, bytes.length / 4);
    if (shared && whole && !cached) shared.words = words;
    const start = offset / 4;
    for (let i = 0; i < words.length; i++) if (page.words[start + i] !== words[i]) {
      page.probe = i * 4;
      return false;
    }
    // A moving object often has a fresh packet every frame. Only keep views
    // that already matched a previous use. Subranges never enter this cache.
    if (retained && whole && !cached) retained.set(buffer, words);
    return true;
  }
  for (let i = 0; i < bytes.length; i++) if (page.staged[offset + i] !== bytes[i]) return false;
  return true;
}

export function createProgramUniformArena(device, {maxDraws, initialDraws = maxDraws, label, fail, scoped, lost = device.lost, maxBytes = 64 * 1024 * 1024,
  createUniformPageAllocator = null}) {
  const limit = message => fail('ANIMATION_RENDER_LIMIT', message);
  const alignment = device.limits.minUniformBufferOffsetAlignment ?? 256;
  const maximum = Math.floor(Math.min(device.limits.maxBufferSize ?? 268435456, maxBytes, 0xffffffff) / 4) * 4;
  const bindingLimit = Math.min(device.limits.maxUniformBufferBindingSize ?? 65536, maximum);
  if (!Number.isSafeInteger(maxDraws) || maxDraws < 1 || maxDraws > 65536 ||
      !Number.isSafeInteger(initialDraws) || initialDraws < 1 || initialDraws > maxDraws ||
      !Number.isSafeInteger(maxBytes) || maxBytes < 4 ||
      !Number.isSafeInteger(alignment) || alignment < 4 || !Number.isInteger(Math.log2(alignment)) ||
      alignment > 0x100000000 || !Number.isSafeInteger(maximum) || maximum < 4 ||
      !Number.isSafeInteger(bindingLimit) || bindingLimit < 4)
    limit('Invalid program uniform arena capacity or alignment');
  if (createUniformPageAllocator !== null && typeof createUniformPageAllocator !== 'function')
    fail('ANIMATION_RENDER_OPTIONS', 'Uniform page allocator must be a factory');
  const pages = [], resources = new Set(), bindings = new Map(), slices = [];
  const retainedWords = new WeakMap();
  const preparedLayouts = new Map();
  let reserved = initialDraws, largestPacket = 0, drawCapacity = 0;
  let lastShared = null, allocator = null, runPage = 0, runEnd = 0, runCapacity = 0;
  let allocatedBytes = 0, draws = 0, stoppedError = null, serial = Promise.resolve(), rejectStopped;
  let registering = 0, validation = Promise.resolve(), releaseDeviceLoss = null;
  const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
  function error(code, message) { try { fail(code, message); } catch (e) { return e; } }
  function live() { if (stoppedError) throw stoppedError; }
  function destroy(page) {
    if (!resources.delete(page)) return;
    allocatedBytes -= page.size;
    page.buffer.destroy();
  }
  function stop(reason) {
    if (stoppedError) return;
    stoppedError = reason;
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    rejectStopped(reason);
    pages.length = slices.length = 0; bindings.clear(); preparedLayouts.clear(); lastShared = null;
    for (const page of resources) destroy(page);
    const previousAllocator = allocator; allocator = null;
    previousAllocator?.dispose();
  }
  releaseDeviceLoss = subscribeGpuDeviceLoss(lost,
    info => stop(error('ANIMATION_RENDER_LOST', info?.message || 'WebGPU device lost')), stop);
  function checkPacketSize(size) {
    live();
    if (!Number.isSafeInteger(size) || size < 4 || size % 4 || size > maximum)
      limit('Program uniform packet exceeds the buffer or byte limit');
    return size;
  }
  function checkSize(size) {
    checkPacketSize(size);
    if (size > bindingLimit) limit('Program uniform block exceeds the binding or byte limit');
    return size;
  }
  const keyOf = (size, packet) => packet ? `packet:${size}` : size;
  const strideOf = size => Math.ceil(size / alignment) * alignment;
  function reservePrefix(index, stride, count) {
    const run = allocator.allocateRun(stride, count);
    if (run === null) return 0;
    if (!run || run.pageIndex !== index || run.offset !== 0 || run.stride !== stride || run.count !== count ||
        count * stride > pages[index].size)
      fail('ANIMATION_RENDER_VALUE', 'Uniform allocator returned an invalid page run');
    pages[index].runStride = stride;
    return count * stride;
  }
  function allocateSlice(size, shared) {
    // Only a completely consumed prefix proves first-fit must start the next
    // page at zero. Once a scalar request or a partial page breaks that proof,
    // leave all remaining choices (including backfills) to the allocator.
    const index = runPage, page = index >= 0 && pages[index];
    if (page && !runEnd && !shared && allocator.programRuns === true) {
      const stride = strideOf(size), runLimit = page.runLimit ?? Infinity;
      const count = Math.min(Math.max(reserved, runCapacity) - draws, Math.floor(page.size / stride));
      // A previously accepted mixed prefix can end inside a wide slot.
      // Replay that byte boundary in units of the device alignment.
      if (count * stride > runLimit) {
        if (runLimit > alignment && size <= runLimit) runEnd = reservePrefix(index, alignment, runLimit / alignment);
      } else if (count > 1) runEnd = reservePrefix(index, stride, count);
    }
    if (runEnd) {
      const offset = strideOf(page.used);
      if (offset + size <= runEnd) {
        if (strideOf(offset + size) === runEnd) {
          runPage = runEnd === page.size ? index + 1 : -1;
          runEnd = 0;
        }
        return {pageIndex: index, offset};
      }
      // Replay complete reservations and just the used part of this page.
      // No previously accepted draw, callback or uniform is read again.
      allocator.begin();
      for (let i = 0; i <= index; i++) {
        const bytes = i === index ? offset : pages[i].size;
        const stride = i === index ? alignment : pages[i].runStride;
        if (reservePrefix(i, stride, bytes / stride) !== bytes)
          fail('ANIMATION_RENDER_VALUE', 'Uniform allocator could not restore the accepted page prefix');
      }
      // Ask for this shorter run next frame. A stable mixed-size sequence
      // then hits the Rust owner's cached plan instead of rebuilding it twice.
      page.runLimit = offset;
      runEnd = 0;
    }
    runPage = -1;
    return allocator.allocate(size);
  }
  const slots = (bytes, size) => bytes < size ? 0 : 1 + Math.floor((bytes - size) / strideOf(size));
  function layoutFor(size) {
    return bindings.get(size)?.layout ?? preparedLayouts.get(size) ??
      device.createBindGroupLayout({label: `${label}/program-uniforms`, entries: [{binding: 0, visibility: 3,
        buffer: {type: 'uniform', hasDynamicOffset: true, minBindingSize: size}}]});
  }
  // A pipeline can be prepared without reserving a single draw or byte.
  // A concurrent real registration wins over a speculative layout.
  async function prepareLayout(size) {
    checkSize(size);
    if (bindings.has(size) || preparedLayouts.has(size)) return layoutFor(size);
    const issued = scoped(device, () => layoutFor(size));
    await waitForGpuWork(issued.errors, stopped);
    live();
    if (!bindings.has(size) && !preparedLayouts.has(size)) preparedLayouts.set(size, issued.value);
    return layoutFor(size);
  }
  function allocate(size, packet, capacity = reserved) {
    live();
    const key = keyOf(size, packet);
    // Serialize registrations, not draws. Failed growth is private and cannot
    // publish invalid groups or strand memory needed by a later registration.
    let missing = capacity - pages.reduce((n, page) => n + slots(page.size, size), 0);
    let remaining = maxBytes - allocatedBytes;
    const planned = [];
    while (missing > 0 && remaining >= size) {
      // Leave complete slots on growing pages. Trimming the last slot of
      // each page can strand bytes when a wider block uses the same stride.
      const stride = strideOf(size);
      const required = (missing - 1) * stride + (initialDraws < maxDraws ? stride : size);
      const bytes = Math.floor(Math.min(maximum, remaining, Math.max(65536, required)) / 4) * 4;
      planned.push(bytes); remaining -= bytes; missing -= slots(bytes, size);
    }
    if (!pages.some(page => page.size >= size) && !planned.length)
      limit('Program uniform budget cannot fit this block alongside existing pages');
    const added = [], groups = [], activeBindings = [...bindings.values()];
    let issued;
    try {
      issued = scoped(device, () => {
        // A source group can pack several individually bounded UBOs into one
        // reservation. Its caller owns those binding ranges and their layout;
        // never manufacture an oversized standalone binding for the packet.
        const layout = packet ? null : layoutFor(size);
        const existing = bindings.get(key);
        const binding = existing ?? Object.freeze({layout, size, packet, groups: new WeakMap()});
        for (const bytes of planned) {
          const staged = new Uint8Array(bytes);
          const buffer = device.createBuffer({label: `${label}/program-uniforms`, size: bytes, usage: 64 | 8});
          const page = {buffer, size: bytes, staged, words: new Uint32Array(staged.buffer), used: 0, probe: 0,
            uploadedEnd: 0, dirtyStart: bytes, dirtyEnd: 0, gapStart: 0, gapEnd: 0};
          added.push(page); resources.add(page); allocatedBytes += bytes;
        }
        if (!existing) activeBindings.push(binding);
        for (const b of activeBindings) for (const page of !existing && b === binding ? [...pages, ...added] : added) {
          if (b.packet || page.size < b.size) continue;
          const group = device.createBindGroup({label: `${label}/program-uniforms`, layout: b.layout,
            entries: [{binding: 0, resource: {buffer: page.buffer, size: b.size}}]});
          groups.push({binding: b, page, group});
        }
        return binding;
      });
      if (issued.error) throw issued.error;
      return {issued, added, groups, key};
    } catch (e) {
      issued?.errors.catch(() => {});
      for (const page of added) destroy(page);
      throw e;
    }
  }
  function publish({issued, added, groups, key}) {
    live();
    if (createUniformPageAllocator && added.length) {
      // Publish only validated pages. Rust retains the existing cursors during
      // growth; failed GPU preparation never changes its page index space.
      let candidate = allocator;
      try {
        candidate ??= createUniformPageAllocator({alignment, maxBytes});
        if (!candidate || ['addPages', 'allocate', 'begin', 'dispose'].some(name => typeof candidate[name] !== 'function'))
          fail('ANIMATION_RENDER_OPTIONS', 'Uniform page allocator has an invalid interface');
        candidate.addPages(Uint32Array.from(added, page => page.size));
      } catch (error) {
        if (candidate && candidate !== allocator) candidate.dispose?.();
        throw error;
      }
      allocator = candidate;
    }
    for (const {binding, page, group} of groups) binding.groups.set(page, group);
    pages.push(...added); bindings.set(key, issued.value);
    // A byte cap can admit fewer slices than reserved. Count only slots
    // guaranteed to fit any registered packet, including alignment gaps.
    largestPacket = Math.max(largestPacket, issued.value.size);
    drawCapacity = Math.min(maxDraws, pages.reduce((n, page) => n + slots(page.size, largestPacket), 0));
    return issued.value;
  }
  async function prepare(size, packet, capacity = reserved) {
    live();
    const key = keyOf(size, packet);
    if (bindings.has(key) && capacity <= reserved) return bindings.get(key);
    const allocation = allocate(size, packet, capacity);
    try { await waitForGpuWork(allocation.issued.errors, stopped); return publish(allocation); }
    catch (error) { for (const page of allocation.added) destroy(page); throw error; }
  }
  function registerImmediate(size, capacity = reserved) {
    checkSize(size);
    if (bindings.has(size) && capacity <= reserved) return bindings.get(size);
    if (registering) fail('ANIMATION_RENDER_REENTRANT', 'Immediate program registration cannot overlap asynchronous preparation');
    const allocation = allocate(size, false, capacity);
    let binding;
    try { binding = publish(allocation); }
    catch (error) {
      allocation.issued.errors.catch(() => {});
      for (const page of allocation.added) destroy(page);
      throw error;
    }
    // A source draw is synchronous. WebGPU scopes still close before returning
    // to callbacks, and delayed failures terminalize this arena and its owner.
    validation = Promise.all([validation, allocation.issued.errors]).then(() => live());
    validation.catch(stop);
    return binding;
  }
  function enqueue(operation) {
    registering++;
    const ready = serial.then(operation).finally(() => { registering--; });
    serial = ready.catch(() => {});
    return ready;
  }
  function register(size, packet) {
    if (packet) checkPacketSize(size); else checkSize(size);
    return enqueue(() => prepare(size, packet));
  }
  // Translated draws can reserve a whole pass or one newly selected caster
  // through the same scoped publication as synchronous mesh registration.
  // Appending pages preserves every previously staged binding and cursor.
  function reserveImmediate(count) {
    if (!largestPacket || count <= reserved) return;
    if (!Number.isSafeInteger(count) || count > maxDraws) limit('Invalid uniform draw reservation');
    if (count > drawCapacity) registerImmediate(largestPacket, count);
    reserved = count;
  }
  return Object.freeze({
    checkSize, checkPacketSize, prepareLayout, live, stopped,
    get drawCapacity() { return drawCapacity; },
    reserveAdditional(count) {
      live();
      if (draws + count > drawCapacity)
        reserveImmediate(Math.min(maxDraws, Math.max(draws + count, drawCapacity * 2)));
      // Casters arrive incrementally. Plan the slots already backed by pages
      // without raising the allocation target for a later, wider binding.
      runCapacity = drawCapacity;
    },
    reserveDraws(count) {
      if (!Number.isSafeInteger(count) || count < 1 || count > maxDraws) limit('Invalid uniform draw reservation');
      return enqueue(async () => {
        live();
        if (count <= reserved) return;
        // Every smaller packet fits in the same aligned slots. Only append
        // pages, so earlier commands keep their original buffers and groups.
        let largest;
        for (const b of bindings.values()) if (!largest || b.size > largest.size) largest = b;
        if (largest) await prepare(largest.size, largest.packet, count);
        reserved = count;
      });
    },
    registerImmediate,
    register(size) { return register(size, false); },
    registerPacket(size) { return register(size, true); },
    stage(binding, packet, shared = false) {
      live();
      if (!binding || bindings.get(keyOf(binding.size, binding.packet)) !== binding)
        fail('ANIMATION_RENDER_VALUE', 'Program uniform binding is not registered in this arena');
      const bytes = shared ? sharedSnapshots.get(packet) ?? packet : packet;
      if (!(bytes instanceof Uint8Array) || bytes.byteLength !== binding.size ||
          !(bytes.buffer instanceof ArrayBuffer) || bytes.buffer.resizable)
        fail('ANIMATION_RENDER_VALUE', 'Program uniforms need exact, fixed unshared byte storage');
      if (draws >= maxDraws) limit('Program uniform draw capacity exhausted for this frame');
      // Slices are append-only until begin(). Reuse an identical shared
      // camera/render packet, even if it was captured independently per draw.
      // A callback changing its bytes selects a fresh offset immediately.
      const snapshot = bytes === packet ? null : packet;
      if (shared && lastShared?.binding === binding && ((snapshot && lastShared.snapshot === snapshot) ||
          samePacket(lastShared.page, lastShared.offset, bytes, lastShared))) {
        lastShared.snapshot = snapshot;
        draws++;
        return lastShared.slice;
      }
      let page = null, offset;
      if (allocator) {
        const slice = allocateSlice(binding.size, shared);
        if (slice !== null) {
          page = pages[slice.pageIndex]; offset = slice.offset;
          if (!Number.isSafeInteger(slice.pageIndex) || !page || !Number.isSafeInteger(offset) ||
              offset < page.used || offset % alignment || offset + binding.size > page.size ||
              !binding.packet && !binding.groups.has(page))
            fail('ANIMATION_RENDER_VALUE', 'Uniform allocator returned an invalid page slice');
        }
      } else {
        for (const candidate of pages) {
          offset = Math.ceil(candidate.used / alignment) * alignment;
          if ((!binding.packet && !binding.groups.has(candidate)) || offset + binding.size > candidate.size) continue;
          page = candidate; break;
        }
      }
      if (!page) limit('Program uniform byte budget exhausted for this frame');
      const end = offset + binding.size;
      if (end > page.uploadedEnd || !samePacket(page, offset, bytes, null, shared ? null : retainedWords)) {
        page.staged.set(bytes, offset);
        // Extending the known prefix includes alignment padding. It can
        // become shader-visible if a later draw uses a different block size.
        const start = Math.min(offset, page.uploadedEnd);
        // Staging is append-only per page. Remember just the largest clean
        // interval in the uploaded prefix, spending at most one extra write.
        const gap = start - page.dirtyEnd;
        if (page.dirtyEnd && gap >= 65536 && gap > page.gapEnd - page.gapStart) {
          page.gapStart = page.dirtyEnd;
          page.gapEnd = start;
        }
        page.dirtyStart = Math.min(page.dirtyStart, start);
        page.dirtyEnd = end;
      }
      // Reuse only the address description, after staging the actual bytes.
      // One slot per draw bounds retention even when the layout changes.
      // Standalone blocks always have one dynamic offset. Packed groups own
      // their member offsets in the caller.
      const group = binding.packet ? null : binding.groups.get(page);
      let slice = slices[draws];
      if (!slice || slice.offset !== offset || slice.resource.buffer !== page.buffer ||
          slice.resource.size !== binding.size || slice.group !== group) {
        const resource = Object.freeze({buffer: page.buffer, size: binding.size});
        slice = slices[draws] = Object.freeze(binding.packet ? {group, offset, resource} :
          {group, offset, resource, offsets: Object.freeze([offset])});
      }
      if (shared) lastShared = {binding, page, offset, slice, snapshot};
      page.used = end; draws++;
      return slice;
    },
    begin(programDraws = 0) {
      live();
      reserveImmediate(programDraws);
      allocator?.begin(); draws = 0; lastShared = null; runPage = runEnd = runCapacity = 0;
      for (const page of pages) {
        // Validation/encoding can abandon a frame after stage but before
        // write. Its staged suffix is no longer proof of queued GPU contents.
        page.uploadedEnd = Math.min(page.uploadedEnd, page.dirtyStart);
        page.used = 0; page.dirtyStart = page.size; page.dirtyEnd = 0;
        page.gapStart = page.gapEnd = 0;
      }
    },
    write() {
      live();
      for (const page of pages) {
        const end = page.dirtyEnd;
        if (end <= page.dirtyStart) continue;
        if (page.gapEnd) {
          const first = page.dirtyStart;
          device.queue.writeBuffer(page.buffer, first, page.staged, first, page.gapStart - first);
          // The first queue effect survives a rejected second write.
          page.dirtyStart = page.gapEnd;
          page.gapStart = page.gapEnd = 0;
        }
        const start = page.dirtyStart;
        device.queue.writeBuffer(page.buffer, start, page.staged, start, end - start);
        page.uploadedEnd = Math.max(page.uploadedEnd, end);
        page.dirtyStart = page.size; page.dirtyEnd = 0;
      }
    },
    dispose() { stop(error('ANIMATION_RENDER_DISPOSED', 'Program uniform arena is disposed')); },
    async whenIdle() { await waitForGpuWork(validation, stopped); live(); },
    get diagnostics() { return Object.freeze({allocatedBytes, shadowBytes: allocatedBytes, pages: pages.length,
      bindings: bindings.size, draws, maxDraws, maxBytes, alignment}); },
  });
}
