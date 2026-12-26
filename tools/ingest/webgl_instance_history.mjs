import {firstChangedWord} from './gpu_buffer_geometry.mjs';

// Tiny 4x-unrolled Wasm simd128 zero-byte verifier over a reusable 256 KiB
// L2-resident scratch window. Lazily compiled with safe fallback to JS int32
// when WebAssembly SIMD is unavailable or disallowed.
let simdZeroVerifier;
function getSimdZeroVerifier() {
  if (simdZeroVerifier !== undefined) return simdZeroVerifier;
  simdZeroVerifier = null;
  try {
    const body = [
      0x01, 0x01, 0x7b,
      0x03, 0x40,
      0x20, 0x00, 0x20, 0x01, 0x49,
      0x04, 0x40,
      0x20, 0x02,
      0x20, 0x00, 0xfd, 0x00, 0x02, 0x00,
      0x20, 0x00, 0xfd, 0x00, 0x02, 0x10,
      0xfd, 0x50,
      0x20, 0x00, 0xfd, 0x00, 0x02, 0x20,
      0x20, 0x00, 0xfd, 0x00, 0x02, 0x30,
      0xfd, 0x50, 0xfd, 0x50, 0xfd, 0x50,
      0x21, 0x02,
      0x20, 0x00, 0x41, 0xc0, 0x00, 0x6a, 0x21, 0x00,
      0x0c, 0x01,
      0x0b, 0x0b,
      0x20, 0x02, 0xfd, 0x53,
      0x0b,
    ];
    const codeSec = [0x01, body.length, ...body];
    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
      0x02, 0x08, 0x01, 0x01, 0x65, 0x01, 0x6d, 0x02, 0x00, 0x04,
      0x03, 0x02, 0x01, 0x00,
      0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00,
      0x0a, codeSec.length, ...codeSec,
    ]);
    const memory = new WebAssembly.Memory({initial: 4});
    const anyNonZero = new WebAssembly.Instance(new WebAssembly.Module(bytes), {e: {m: memory}}).exports.f;
    const scratch = new Uint8Array(memory.buffer);
    const chunkWords = scratch.byteLength / 4;
    // Only the old image is known to be zero from first onwards. Work
    // backwards so growth at first cannot discard a proven zero suffix.
    simdZeroVerifier = (buffer, byteOffset, first, end) => {
      while (end - first >= 16) {
        const count = Math.min(chunkWords, end - first) & ~15;
        const start = end - count;
        scratch.set(new Uint8Array(buffer, byteOffset + start * 4, count * 4));
        if (anyNonZero(0, count * 4)) {
          // Locate the last nonzero 64-byte block in this copy. Leave
          // that block and any unaligned prefix to the raw comparison.
          let lo = 0, hi = count;
          while (hi - lo > 16) {
            const mid = ((lo + hi) >>> 1) & ~15;
            if (anyNonZero(mid * 4, hi * 4)) lo = mid;
            else hi = mid;
          }
          return start + hi;
        }
        end = start;
      }
      return end;
    };
  } catch { simdZeroVerifier = null; }
  return simdZeroVerifier;
}

/** One WebGL upload history per public renderer, shared by its scene
 * bridges and queued pass captures. A new destination must not turn an
 * unversioned CPU edit into an upload. Private pass streams never rejoin this
 * history: they carry the bytes accepted by one render call. */
export function createWebGLInstanceHistory({maxBytes = 128 * 1024 * 1024, maxAttributes = 512, geometry = false} = {}) {
  let histories = new WeakMap();
  const privateAttributes = new WeakMap(), privateGeometries = new WeakMap(), untrackedAttributes = new WeakSet(), privateRetirements = new WeakMap();
  let bytes = 0, revision = 0, submissions = 0, deferredReleases = [];
  // Like WebGLAttributes, keep the last accepted image as long as its source
  // can return. The byte ledger must not keep discarded source arrays alive.
  const charges = new Set(), byOwner = new WeakMap();
  function retire(charge) {
    if (!charges.delete(charge)) return;
    bytes -= charge.bytes;
    finalizer.unregister(charge);
  }
  const finalizer = new FinalizationRegistry(retire);
  function fits(size, count) {
    if (bytes + size <= maxBytes && charges.size + count <= maxAttributes) return true;
    // Collection can precede finalization. Recheck before refusing admission.
    for (const charge of charges) if (!charge.ref.deref()) retire(charge);
    return bytes + size <= maxBytes && charges.size + count <= maxAttributes;
  }
  const fail = message => { throw Object.assign(new Error(`GEOMETRY_GPU_HISTORY: ${message}`), {code: 'GEOMETRY_GPU_HISTORY'}); };
  const types = new Set([Float32Array, Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array, Uint32Array,
    ...(typeof Float16Array === 'function' ? [Float16Array] : [])]);
  const eligible = entry => !entry.borrowed && !privateAttributes.has(entry.owner) && !untrackedAttributes.has(entry.owner) &&
    (geometry ? types.has(entry.source?.elementType) : entry.owner?.isInstancedBufferAttribute === true &&
      [3, 16].includes(entry.owner.itemSize) && entry.source?.elementType === Float32Array &&
      !entry.conversion && (entry.divisor ?? 1) === 1);
  const copy = (source, fullRequest = false) => {
    const array = new source.constructor(source.length);
    let bytes = source.byteLength;
    if (fullRequest && geometry && source instanceof Float32Array && bytes >= 64 * 1024) {
      // A fresh typed array already has a positive-zero tail. Inspect all
      // source words, including any surviving vertices beyond drawRange.
      const end = computeZeroTailFrom(new Int32Array(source.buffer, source.byteOffset, source.length));
      zeroTailFrom.set(array, end);
      bytes = end * 4;
    }
    if (bytes) new Uint8Array(array.buffer).set(new Uint8Array(source.buffer, source.byteOffset, bytes));
    return array;
  };
  function validateOne(attribute) {
    if (untrackedAttributes.has(attribute)) fail('This instance stream retains an independent live upload history');
    const array = attribute.array, previous = histories.get(attribute);
    if (array == null && previous && Number.isSafeInteger(attribute.version) && attribute.version >= 0 && previous.version >= attribute.version) return;
    if (!(geometry ? types.has(array?.constructor) : array instanceof Float32Array) || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
        !Number.isSafeInteger(attribute.version) || attribute.version < 0) fail('Expected fixed attribute storage and an upload version');
    if (array.buffer.detached === true) fail('Detached instance storage');
    else if (array.buffer.detached === undefined) {
      try { new Uint8Array(array.buffer, 0, 0); } catch { fail('Detached instance storage'); }
    }
    if (previous && (previous.array.constructor !== array.constructor || previous.array.length !== array.length))
      fail('Replace an attribute when resizing or changing its storage type');
    if (!previous) {
      if (!fits(array.byteLength, 1)) fail('Shared instance upload history capacity exceeded');
    } else if (attribute.version > previous.version) {
      if (!Array.isArray(attribute.updateRanges) || typeof attribute.clearUpdateRanges !== 'function') fail('Expected ordinary instance update ranges');
      const ranges = attribute.updateRanges;
      for (let i = 0; i < ranges.length; i++) {
        const range = ranges[i];
        if (!Number.isSafeInteger(range.start) || !Number.isSafeInteger(range.count) ||
            range.start < 0 || range.count < 0 || range.start + range.count > array.length) fail('Invalid instance update range');
      }
    }
  }
  function validate(attributes) {
    let additions = 0, count = 0;
    for (const attribute of new Set(attributes)) {
      if (untrackedAttributes.has(attribute)) fail('This instance stream retains an independent live upload history');
      const array = attribute.array, previous = histories.get(attribute);
      if (array == null && previous && Number.isSafeInteger(attribute.version) && attribute.version >= 0 && previous.version >= attribute.version) continue;
      if (!(geometry ? types.has(array?.constructor) : array instanceof Float32Array) || !(array.buffer instanceof ArrayBuffer) || array.buffer.resizable ||
          !Number.isSafeInteger(attribute.version) || attribute.version < 0) fail('Expected fixed attribute storage and an upload version');
      if (array.buffer.detached === true) fail('Detached instance storage');
      else if (array.buffer.detached === undefined) {
        try { new Uint8Array(array.buffer, 0, 0); } catch { fail('Detached instance storage'); }
      }
      if (previous && (previous.array.constructor !== array.constructor || previous.array.length !== array.length))
        fail('Replace an attribute when resizing or changing its storage type');
      if (!previous) { additions += array.byteLength; count++; }
      if (previous && attribute.version > previous.version) {
        if (!Array.isArray(attribute.updateRanges) || typeof attribute.clearUpdateRanges !== 'function') fail('Expected ordinary instance update ranges');
        for (const range of attribute.updateRanges) if (!Number.isSafeInteger(range.start) || !Number.isSafeInteger(range.count) ||
            range.start < 0 || range.count < 0 || range.start + range.count > array.length) fail('Invalid instance update range');
      }
    }
    if (!fits(additions, count)) fail('Shared instance upload history capacity exceeded');
  }
  // Only a scene-owned, raw Float32 destination supplies writeSpan. Its sinks
  // consume synchronously and its caller receives revision metadata. Once a
  // public upload or queued capture sees an image, keep that image immutable.
  const retained = new WeakSet(), writing = new WeakSet(), zeroTailFrom = new WeakMap();
  const MAX_SCRATCH_WORDS = 4 * 1024 * 1024;
  let scratchWords = null, scratchBusy = false;
  function acquireScratchWords(len) {
    if (scratchBusy || len > MAX_SCRATCH_WORDS) return null;
    if (!scratchWords || scratchWords.length < len) {
      let cap = scratchWords ? scratchWords.length : 16384;
      while (cap < len) cap *= 2;
      if (cap > MAX_SCRATCH_WORDS) cap = len;
      scratchWords = new Uint32Array(cap);
    }
    return scratchWords;
  }
  function computeZeroTailFrom(words, limit = words.length) {
    let e = limit;
    while (e >= 8 && (words[e - 1] | words[e - 2] | words[e - 3] | words[e - 4] |
      words[e - 5] | words[e - 6] | words[e - 7] | words[e - 8]) === 0) e -= 8;
    while (e > 0 && words[e - 1] === 0) e--;
    return e;
  }
  function result(state, writeSpan) {
    if (writeSpan) return {version: state.version, revision: state.revision};
    retained.add(state.array);
    return state;
  }
  function updateFloat32(source, image, writeSpan) {
    const next = new Int32Array(source.buffer, source.byteOffset, source.length);
    const prior = new Int32Array(image.buffer, image.byteOffset, image.length);
    let priorZero = zeroTailFrom.get(image);
    if (priorZero === undefined) {
      priorZero = computeZeroTailFrom(prior);
      zeroTailFrom.set(image, priorZero);
    }
    let start = 0, end = next.length;
    if (priorZero + 1024 <= end) {
      const verifyZero = getSimdZeroVerifier();
      if (verifyZero) end = verifyZero(source.buffer, source.byteOffset, priorZero, end);
    }
    while (end >= start + 8 && ((next[end - 1] ^ prior[end - 1]) | (next[end - 2] ^ prior[end - 2]) |
      (next[end - 3] ^ prior[end - 3]) | (next[end - 4] ^ prior[end - 4]) |
      (next[end - 5] ^ prior[end - 5]) | (next[end - 6] ^ prior[end - 6]) |
      (next[end - 7] ^ prior[end - 7]) | (next[end - 8] ^ prior[end - 8])) === 0) end -= 8;
    while (end > start && next[end - 1] === prior[end - 1]) end--;
    start = firstChangedWord(prior, next, start, end);
    if (start === end) return image;
    // Two distant edits can bracket an entire unchanged mesh. Probe only
    // the middle gap and require at least 64 KiB of identical raw words
    // before spending a second write. Dense edits keep the single span.
    const minGap = 16 * 1024;
    if (end - start >= minGap + 2) {
      const mid = start + ((end - start) >>> 1);
      if (next[mid] === prior[mid]) {
        let left = mid, right = mid + 1;
        while (left > start && next[left - 1] === prior[left - 1]) left--;
        while (right < end && next[right] === prior[right]) right++;
        if (right - left >= minGap) {
          const accepted = updateRangesFloat32(source, image, [
            {start, count: left - start}, {start: right, count: end - right},
          ], writeSpan);
          if (accepted) return accepted;
        }
      }
    }
    if (end - start > next.length / 2) {
      const full = copy(source);
      writeSpan(start, new Uint32Array(full.buffer, start * 4, end - start));
      return full;
    }
    // Snapshot before a device call can reenter or edit the source. Keep the
    // preceding accepted image intact until the destination accepts the write.
    // Reuse a bounded private scratch buffer when not reentering so hot dynamic
    // geometries (e.g. MarchingCubes) avoid allocating ~230 KiB/frame of garbage.
    const spanLen = end - start;
    const srcSpan = new Uint32Array(source.buffer, source.byteOffset + start * 4, spanLen);
    const scratch = acquireScratchWords(spanLen);
    let changed;
    if (scratch) {
      scratch.set(srcSpan, 0);
      changed = scratch.subarray(0, spanLen);
      scratchBusy = true;
    } else {
      changed = srcSpan.slice();
    }
    writing.add(image);
    let accepted;
    try {
      writeSpan(start, changed);
      accepted = retained.has(image) ? copy(image) : image;
      new Uint32Array(accepted.buffer, accepted.byteOffset, accepted.length).set(changed, start);
    } finally {
      writing.delete(image);
      if (scratch) scratchBusy = false;
    }
    const acceptedWords = new Int32Array(accepted.buffer, accepted.byteOffset, accepted.length);
    zeroTailFrom.set(accepted, computeZeroTailFrom(acceptedWords, end > priorZero ? end : priorZero));
    return accepted;
  }
  function updateRangesFloat32(source, image, ranges, writeSpan) {
    // Keep offsets and bytes independent of edits made during a queue call.
    // A zero count can overlap later ranges. Bound even that repeated work.
    const spans = [];
    let total = 0;
    for (let i = 0; i < ranges.length; i++) {
      const {start, count} = ranges[i];
      const length = count === 0 ? source.length - start : count;
      total += length;
      if (total > source.length / 2 || total > MAX_SCRATCH_WORDS) return null;
      if (length) spans.push({start, length});
    }
    const scratch = acquireScratchWords(total);
    if (!scratch) return null;
    scratchBusy = true;
    writing.add(image);
    try {
      let offset = 0;
      for (const span of spans) {
        span.words = scratch.subarray(offset, offset + span.length);
        span.words.set(new Uint32Array(source.buffer, source.byteOffset + span.start * 4, span.length));
        offset += span.length;
      }
      for (const span of spans) writeSpan(span.start, span.words);
      // Commit only after every write succeeds. A reentrant capture can
      // retain the old image while the device consumes our private spans.
      const accepted = retained.has(image) ? copy(image) : image;
      const words = new Uint32Array(accepted.buffer, accepted.byteOffset, accepted.length);
      for (const span of spans) words.set(span.words, span.start);
      zeroTailFrom.delete(accepted);
      return accepted;
    } finally {
      writing.delete(image);
      scratchBusy = false;
    }
  }
  function upload(attribute, sink, callback, residentRevision = -1, writeSpan) {
    validateOne(attribute);
    const previous = histories.get(attribute);
    if (previous && previous.version >= attribute.version) {
      const accepted = result(previous, writeSpan);
      if (residentRevision !== previous.revision) sink(previous.array);
      return accepted;
    }
    const source = attribute.array, ranges = attribute.updateRanges;
    const partial = previous && previous.version !== -1 && ranges.length !== 0;
    const largeFloat32 = geometry && previous?.version >= 0 && source instanceof Float32Array &&
      source.byteLength >= 64 * 1024 && !writing.has(previous.array);
    const residentFloat32 = largeFloat32 && writeSpan && previous.revision === residentRevision && !retained.has(previous.array);
    let array;
    if (partial) {
      // r186 merges with +1, including the otherwise untouched element between
      // adjacent ranges. count=0 is WebGL2's upload-through-the-end operation.
      // Keep source range-object aliases: WebGLAttributes mutates the admitted
      // objects while merging, then clears the list before the upload callback.
      const merged = ranges.sort((a, b) => a.start - b.start);
      let last = 0;
      for (let i = 1; i < merged.length; i++) {
        const a = merged[last], b = merged[i];
        if (b.start <= a.start + a.count + 1) a.count = Math.max(a.count, b.start + b.count - a.start);
        else merged[++last] = b;
      }
      merged.length = last + 1;
      if (residentFloat32) array = updateRangesFloat32(source, previous.array, merged, writeSpan);
    } else if (residentFloat32) {
      array = updateFloat32(source, previous.array, writeSpan);
    } else if (largeFloat32) {
      // A queued draw can freeze an unchanged surface. Reuse the complete
      // byte image, including the tail beyond drawRange. A different
      // destination still needs that image, and onUpload still runs below.
      const prior = new Int32Array(previous.array.buffer, previous.array.byteOffset, source.length);
      const next = new Int32Array(source.buffer, source.byteOffset, source.length);
      if (firstChangedWord(prior, next, 0, next.length) === next.length) {
        array = previous.array;
        // A lagging destination can reenter the live owner from its sink.
        retained.add(array);
        if (!writeSpan || previous.revision !== residentRevision) sink(array, null);
      }
    }
    if (!array) {
      array = partial ? copy(previous.array) : copy(source, true);
      if (partial) {
        const width = source.BYTES_PER_ELEMENT;
        for (let i = 0; i < ranges.length; i++) {
          const range = ranges[i], end = range.count === 0 ? source.length : range.start + range.count;
          new Uint8Array(array.buffer, range.start * width, (end - range.start) * width)
            .set(new Uint8Array(source.buffer, source.byteOffset + range.start * width, (end - range.start) * width));
        }
      }
      // New and lagging destinations need every previously accepted byte,
      // including edits consumed by another draw.
      if (!writeSpan) retained.add(array);
      sink(array, partial && residentRevision === previous.revision ? ranges : null);
    }
    let charge = byOwner.get(attribute);
    if (!previous && !charges.has(charge)) {
      charge = {ref: new WeakRef(attribute), bytes: array.byteLength};
      charges.add(charge); byOwner.set(attribute, charge); bytes += charge.bytes;
      finalizer.register(attribute, charge, charge);
    }
    const current = {array, version: previous?.version ?? -1, revision: ++revision};
    const creating = current.version === -1;
    histories.set(attribute, current);
    if (partial) attribute.clearUpdateRanges();
    // r186 publishes a new buffer only after onUpload returns, whereas an
    // update writes to the existing buffer before invoking the callback.
    try {
      callback?.();
      current.version = attribute.version;
    } catch (error) {
      if (creating && histories.get(attribute) === current) {
        if (previous) histories.set(attribute, previous);
        else { histories.delete(attribute); byOwner.delete(attribute); retire(charge); }
      }
      throw error;
    }
    const nested = histories.get(attribute);
    if (nested && nested !== current && byOwner.get(attribute) === charge) {
      if (creating) histories.set(attribute, current);
      else {
        // A nested update changed the same source buffer. Bring this
        // destination up to date without sampling unrequested CPU edits.
        const accepted = {...nested, version: current.version};
        histories.set(attribute, accepted);
        const receipt = result(accepted, writeSpan);
        sink(accepted.array);
        return receipt;
      }
    }
    return result(current, writeSpan);
  }
  return {
    eligible, validate, upload,
    hasImage: attribute => histories.has(attribute),
    isCurrent: attribute => histories.get(attribute)?.version >= attribute.version,
    isUntracked: attribute => untrackedAttributes.has(attribute),
    prepareRaw(entries) {
      // Optional capture cannot impose a new aggregate limit on ordinary live
      // scenes. Streams beyond this owner stay on their existing GPU path;
      // later required captures refuse their unavailable history explicitly.
      let additions = 0, count = 0;
      const selected = [];
      for (const entry of entries) if (eligible(entry)) {
        const attribute = entry.owner;
        if (!histories.has(attribute)) {
          if (!fits(additions + entry.source.byteLength, count + 1)) { untrackedAttributes.add(attribute); continue; }
          additions += entry.source.byteLength; count++;
        }
        selected.push(attribute);
      }
      validate(selected);
    },
    capture(attribute) { return upload(attribute, () => {}, () => attribute.onUploadCallback()).array; },
    markPrivate(attribute, source) { privateAttributes.set(attribute, source); },
    hasSelectedView(source, owners) {
      for (const owner of owners.keys()) if (privateAttributes.get(owner) === source) return true;
      return false;
    },
    markPrivateGeometry(geometry, releasedOwners) { privateGeometries.set(geometry, releasedOwners); },
    releasedView(geometry, owner) { return privateGeometries.get(geometry)?.get(owner); },
    // A captured array is retained, so later requests create a new image.
    // Public version alone cannot distinguish an older queued packet.
    imageRevision(owner, image) {
      const state = histories.get(owner);
      return state && state.array === image ? state.revision : undefined;
    },
    // A queued preparation may take the live slot between submissions. A
    // nested render must leave already encoded live draws untouched.
    idleSource(geometry, view, fixedInstances = false) {
      // The scene updates a fixed instance residency once, before any of
      // its draws. Other geometry can already have an encoded reader.
      if (submissions > (fixedInstances ? 1 : 0) || !privateGeometries.has(geometry)) return;
      const source = privateAttributes.get(view);
      // Older packets still need their own copy of the earlier image.
      if (source && histories.get(source)?.array === view.array) return source;
    },
    isPrivateGeometry(geometry) { return privateGeometries.has(geometry); },
    onPrivateRetire(attribute, callback) {
      if (!privateAttributes.has(attribute)) return null;
      let callbacks = privateRetirements.get(attribute);
      if (!callbacks) privateRetirements.set(attribute, callbacks = new Set());
      callbacks.add(callback);
      return () => { callbacks.delete(callback); if (!callbacks.size && privateRetirements.get(attribute) === callbacks) privateRetirements.delete(attribute); };
    },
    retirePrivate(attribute) {
      const callbacks = privateRetirements.get(attribute);
      if (!callbacks) return;
      privateRetirements.delete(attribute);
      for (const callback of [...callbacks]) callback();
    },
    deferPrivateRelease(callback) { if (submissions) deferredReleases.push(callback); else callback(); },
    beginPrivateSubmission() {
      submissions++; let finished = false;
      return () => {
        if (finished) return; finished = true;
        if (--submissions === 0) {
          const callbacks = deferredReleases; deferredReleases = [];
          for (const callback of callbacks) callback();
        }
      };
    },
    forget(attribute) {
      untrackedAttributes.delete(attribute);
      if (histories.delete(attribute)) { retire(byOwner.get(attribute)); byOwner.delete(attribute); }
    },
    dispose() { for (const charge of charges) retire(charge); histories = new WeakMap(); scratchWords = null; },
    get bytes() { return bytes; },
  };
}
