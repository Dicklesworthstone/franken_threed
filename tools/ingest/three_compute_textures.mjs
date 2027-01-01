/** Read-only data, decoded images and canvas textures at the TSL compute boundary.
 *
 * The existing source texture pool performs format admission and native uploads.
 * Private descriptors (not Three constructors/clones) hold call-time pixel and
 * sampler versions while a renderer FIFO is blocked. No source IDs are allocated,
 * no source arrays are replaced, and no retained renderer submits GPU work.
 * Partial rows/layers compose a complete immutable image from the preceding
 * captured source version (or zero-initialized storage), not unmarked CPU edits.
 * Deferred ImageData/ImageBitmap reads use synchronous structured-clone snapshots.
 * Mutable images/canvases start immutable ImageBitmap capture synchronously
 * unless initTexture or a scene upload hook requires a direct copy before return.
 * Only private images are retired; application images are never transferred.
 * StorageTexture bindings continue to use the renderer's shared storage owner.
 */
import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';
import {isThreeTextureSource as instance} from './three_textures.mjs';

// r186 WGSLNodeBuilder declares a plain 2D depth read as texture_2d<f32>
// (or its multisampled form) in compatibility mode. Match WebGPUBindingUtils
// at the shader boundary without changing the depth view or its ownership.
export function nativeShaderTextureLayout(renderer, texture, layout) {
  if (layout?.sampleType === 'depth' && layout.viewDimension === '2d' &&
      renderer.backend?.compatibilityMode && texture.compareFunction === null)
    return {...layout, sampleType: 'unfilterable-float'};
  return layout;
}

export class ThreeComputeTextureError extends Error {
  constructor(code, message) {
    super(`THREE_COMPUTE_TEXTURE_${code}: ${message}`);
    this.name = 'ThreeComputeTextureError'; this.code = `THREE_COMPUTE_TEXTURE_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeComputeTextureError(code, message); };
const positive = n => Number.isSafeInteger(n) && n > 0;
const componentKind = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype), Symbol.toStringTag).get;
const componentTypes = [Uint8Array, Int8Array, Uint16Array, Int16Array, Uint32Array, Int32Array, Float32Array];
const decodedImage = image => instance(image, 'ImageData') || instance(image, 'ImageBitmap');
const mutableImage = image => instance(image, 'HTMLImageElement') || instance(image, 'HTMLCanvasElement') || instance(image, 'OffscreenCanvas');
export const isThreeSampledImage = image => decodedImage(image) || mutableImage(image);

/** poolFactory returns the existing createGpuThreeTextures owner, lazily, after
 * renderer initialization. Its inspect/prepare/binding/retain contract is shared
 * with scene textures; this adapter does not implement another texture uploader.
 * The storage owner is borrowed and is not disposed by this adapter.
 */
export function createThreeComputeTextures({storage, poolFactory, targetFactory = null, framebufferFactory = null, depthFactory = null, htmlCanvas = null,
  info = null, lost = null, waitForImage = null, maxTextures = 256, maxSnapshotBytes = 128 * 1024 * 1024} = {}) {
  if (!storage || typeof poolFactory !== 'function' || !positive(maxTextures) || !positive(maxSnapshotBytes))
    fail('OPTIONS', 'Expected storage, source texture pool and positive texture budgets');
  const current = new Map(), records = new Set(), watches = new Map(), sources = new Map(), histories = new Map();
  // GPU writes belong to a Texture, even when another Texture shares its CPU
  // Source. Immutable read-only payloads can still share their existing owner.
  const copyDestinations = new WeakSet();
  const samplerHistories = new WeakMap();
  const leases = new WeakSet(), imageSnapshots = new WeakMap(), mediaSnapshots = new WeakMap();
  const nativeTargetDescriptors = new WeakSet();
  const nativeRetirements = new Set();
  // A synchronous render can already have accepted its sampled bytes while
  // pipeline preparation is still pending. Only inspect the queued lists on
  // disposal. Cached observer/bundle references alone never pin a residency.
  const pendingScenes = new Set(), retiringReads = new Map();
  const htmlTextures = new Set();
  function attachElement(texture) {
    const canvas = htmlCanvas(), image = texture.image;
    if (image && 'requestPaint' in canvas) {
      if (!canvas.hasAttribute('layoutsubtree')) canvas.setAttribute('layoutsubtree', 'true');
      if (image.parentNode !== canvas) canvas.appendChild(image);
      if (!htmlTextures.size) canvas.onpaint = event => {
        const changed = event?.changedElements;
        for (const entry of htmlTextures) if (!changed || changed.includes(entry.image)) entry.needsUpdate = true;
      };
      htmlTextures.add(texture);
    }
    return {canvas, image};
  }
  let captureState = null;
  // Most draws only lease already resident textures. Until the first change
  // the live records are the rollback set, including for releaseLease().
  function preserveCapture() {
    const before = captureState;
    if (!before || before.current) return;
    before.current = new Map(current);
    before.records = new Set(records);
    before.uploaded = new Set();
    before.copyDestinations = new Set();
    before.histories = new Map();
    // A history-only payload must remain charged through rollback even if
    // an uploading alias disposes the previous residency during a callback.
    for (const [source, group] of histories) {
      before.histories.set(source, new Map(group));
      for (const pixels of group.values()) retainPixels(source, pixels);
    }
  }
  function addRecord(record) {
    preserveCapture();
    records.add(record);
  }
  let targetInputs = null;
  let framebufferInputs = null;
  let depthInputs = null;
  const depths = () => {
    if (typeof depthFactory !== 'function') fail('SOURCE', 'Detached depth inputs require the renderer depth owner');
    return depthInputs ??= depthFactory();
  };
  const isDetachedDepth = binding => binding?.texture?.isDepthTexture === true && binding.texture.renderTarget == null &&
    binding.texture.isExternalTexture !== true;
  const framebuffers = () => {
    if (typeof framebufferFactory !== 'function') fail('SOURCE', 'Framebuffer inputs require the renderer framebuffer owner');
    return framebufferInputs ??= framebufferFactory();
  };
  const isFramebuffer = binding => binding?.texture?.isFramebufferTexture === true;
  const targets = () => {
    if (typeof targetFactory !== 'function') fail('SOURCE', 'Native render-target inputs require the renderer target owner');
    return targetInputs ??= targetFactory();
  };
  const isDetachedColor = texture => texture?.isRenderTargetTexture === true &&
    (nativeTargetDescriptors.has(texture) || targets().isDetachedColorTexture?.(texture) === true);
  const isTarget = binding => binding?.texture?.isRenderTargetTexture === true && !isDetachedColor(binding.texture) ||
    binding?.texture?.isDepthTexture === true && binding.texture.renderTarget != null;
  let pool = null, disposed = false, snapshotBytes = 0, resolving = false, poolDirty = false;
  let initializingTexture = null;
  // Texture -> descriptions by option set, only while withInspection() runs.
  let inspection = null;
  const live = () => { if (disposed) fail('DISPOSED', 'Compute texture inputs are disposed'); };
  const sourcePool = () => { live(); return pool ??= poolFactory({imageSnapshots, mediaSnapshots, nativeTargetDescriptors}); };
  const isStorage = binding => binding?.texture?.isStorageTexture === true;
  function allocationImage({width, height, layers, cube, layered}) {
    const image = {width, height, data: null, ...(layered ? {depth: layers} : {})};
    return cube ? Array.from({length: 6}, () => ({...image})) : image;
  }
  function describe(binding, {initialize = false, copyDestination = false} = {}) {
    live();
    const t = binding?.texture;
    if (!t || !(t.isTexture || t.isDataTexture || t.isDataArrayTexture || t.isData3DTexture || t.isCompressedTexture || t.isCubeTexture) ||
        t.isRenderTargetTexture && !isDetachedColor(t))
      fail('SOURCE', 'Compute sampled inputs require ready source data, decoded images or canvases');
    if (binding.store) fail('ACCESS', 'Source textures are read-only compute inputs; use StorageTexture for writes');
    if (!binding.isSampler && !binding.isSampledTexture) fail('BINDING', 'Expected a source texture or sampler binding');
    // Inside withInspection() nothing can change the texture or this owner, so
    // one description per texture and option set answers every repeat.
    const slot = (initialize ? 1 : 0) + (copyDestination ? 2 : 0);
    let described = inspection?.get(t);
    if (described?.[slot] !== undefined) return described[slot];
    const shape = describeSource(t, initialize, copyDestination);
    if (inspection) {
      if (!described) inspection.set(t, described = []);
      described[slot] = shape;
    }
    return shape;
  }
  function describeSource(t, initialize, copyDestination) {
    const destination = (copyDestination || copyDestinations.has(t)) && current.get(t);
    if (destination?.alive && destination.version === t.version) {
      // Native Textures.updateTexture returns early for an unchanged Texture
      // version. In particular a sampler edit cannot restore the CPU image
      // over patches that were copied into its existing GPU storage.
      return sourcePool().inspect(destination.texture, {initialize});
    }
    let input = t;
    if (isDetachedColor(t)) {
      input = privateDescriptor(t); input.source = t.source; input.mipmaps = t.mipmaps;
      // Textures.getSize uses one texel when the private PMREM input has
      // no image. Keep the original Texture and its empty Source untouched.
      if (nativeTargetDescriptors.has(t) && t.image === null)
        input.source = {...t.source, data: {width: 1, height: 1}};
    }
    const accepted = current.get(t);
    if (t.isExternalTexture && t.isDepthTexture !== true && accepted?.alive && accepted.version !== t.version)
      fail('INITIALIZED', 'ExternalTexture must be disposed before requesting reinitialization');
    // Textures.updateTexture checks Texture.version before reading the image.
    // A sampler edit alone must never expose newer CPU pixels or recopy a
    // pending video frame.
    if (accepted?.alive && accepted.version === t.version && (accepted.nativeAllocation || accepted.nativeUpload))
      return sourcePool().inspect(accepted.texture, {initialize: true});
    if (accepted?.alive && !isDetachedColor(t) && accepted.nativeAllocation !== 'default' &&
        (t.source?.dataReady === false || t.isHTMLTexture === true) && t.version > 0 && !t.isVideoTexture &&
        !(t.isCompressedTexture && accepted.cube)) {
      // No-data updates and new element paints keep the allocated extent.
      // The DOM can reflow independently of the texture descriptor.
      input = privateDescriptor(t);
      input.source = Object.assign(Object.create(Object.getPrototypeOf(t.source)), t.source,
        {data: allocationImage(accepted)});
      input.mipmaps = accepted.texture.mipmaps;
    }
    const previous = t.isVideoTexture === true ? current.get(t) : null;
    if (previous?.alive && previous.source === t.source && mediaSnapshots.get(previous.pixels.source.data)?.image && (
        instance(t.image, 'VideoFrame') && !(t.image.displayWidth > 0 && t.image.displayHeight > 0) ||
        instance(t.image, 'HTMLVideoElement') && t.image.readyState < 2)) {
      // Even on a requested upload, a closed or starved frame cannot erase
      // the previous image. Reuse the owned frame when available. A GPU-only
      // video instead follows the existing unready texture copy path.
      input = privateDescriptor(t); input.source = {...t.source, data: previous.pixels.source.data};
      input.mipmaps = t.mipmaps;
    }
    const mediaExtent = previous?.alive && previous.nativeAllocation !== 'default' ? previous : undefined;
    const shape = sourcePool().inspect(input, {initialize, mediaExtent,
      residentColorSpace: accepted?.alive ? accepted.allocationColorSpace : undefined});
    if (t.isVideoTexture === true && shape.nativeMedia !== true) fail('SOURCE', 'Queued media requires the native WebGPU upload profile');
    if (!shape.data && !shape.nativeMedia && !shape.nativeAllocation && (!Array.isArray(shape.images) || !shape.images.length || !shape.images.every(isThreeSampledImage)))
      fail('SOURCE', 'Compute image inputs require ImageData, ImageBitmap, HTML images or canvases');
    updatePlan(t, shape);
    return shape;
  }
  // Mirror the source pool's admitted physical upload spans. The pool still
  // validates formats, row extents and device limits and uploads the completed
  // private image. Keeping the deltas on the CPU is necessary for queued older
  // versions; applying them to one mutable native texture would lose FIFO state.
  function updatePlan(texture, shape, seeded = false) {
    // Native array uploads may select layers, even when the texture also
    // carries pending pixel ranges for a WebGL renderer.
    if (shape.nativeAllocation || shape.nativeUpload && !shape.array) return null;
    const ranges = shape.nativeUpload ? [] : (texture.updateRanges ?? []).map(range => ({...range}));
    const layers = [...texture.layerUpdates ?? []];
    if (!ranges.length && !layers.length) return null;
    if (shape.blockUploads) {
      if (ranges.length || !shape.array || !positive(shape.layers) || !positive(shape.levels) ||
          !Array.isArray(shape.uploads) || shape.uploads.length !== shape.levels)
        fail('RANGES', 'Compressed partial updates require an admitted array mip chain');
      for (const layer of layers) if (!Number.isSafeInteger(layer) || layer < 0 || layer >= shape.layers)
        fail('RANGES', 'Updated compressed layer must belong to the source array');
      const plans = new Map();
      for (const [level, upload] of shape.uploads.entries()) {
        const image = texture.mipmaps[level], data = image?.data;
        if (upload.image !== image || upload.level !== level || upload.layer !== 0 || upload.depth !== shape.layers ||
            !positive(upload.sliceBytes) || !ArrayBuffer.isView(data) ||
            upload.sliceBytes * (shape.layers - 1) >= data.byteLength)
          fail('RANGES', 'Compressed mip metadata does not describe every source layer');
        // sliceBytes comes from the native inspector's block geometry, not
        // texel dimensions or UNPACK_ALIGNMENT. RGBA fallback mips may omit
        // unused trailing padding on the last layer's last row.
        plans.set(image, {level, spans: layers.map(layer => {
          const offset = layer * upload.sliceBytes;
          return [offset, Math.min(upload.sliceBytes, data.byteLength - offset)];
        })});
      }
      return plans;
    }
    const {width, height, channels, bpc, alignment} = shape;
    if (![width, height, channels, bpc, alignment].every(positive) ||
        shape.cube || shape.volume || shape.manual || shape.blockUploads ||
        !ArrayBuffer.isView(texture.image?.data) || texture.image.data instanceof DataView)
      fail('RANGES', 'Partial snapshots require admitted base-level row or array-layer data');
    const rowBytes = width * channels * bpc, pitch = Math.ceil(rowBytes / alignment) * alignment;
    const spans = [];
    if (ranges.length) {
      if (layers.length || shape.layered || channels !== 4)
        fail('RANGES', 'Partial rows require RGBA base pixels');
      for (const {start, count} of ranges) {
        if (!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(count) || count < 0 ||
            start + count > width * height * 4 || Math.floor(start / 4) % width + Math.ceil(count / 4) > width)
          fail('RANGES', 'Partial updates must fit one source pixel row');
      }
      ranges.sort((a, b) => a.start - b.start);
      const row = i => Math.floor(Math.floor(i / 4) / width), merged = [];
      for (const next of ranges) {
        const last = merged.at(-1);
        // Preserve r186's one-component adjacency and pixel rounding. In
        // particular, start/count need not be multiples of four components.
        if (last && next.start <= last.start + last.count + 1 && row(next.start) === row(last.start) &&
            row(next.start + next.count - 1) === row(next.start))
          last.count = Math.max(last.count, next.start + next.count - last.start);
        else merged.push({...next});
      }
      for (const {start, count} of merged) {
        // Source ranges count RGBA components, while UNPACK_ROW_LENGTH and
        // UNPACK_SKIP_PIXELS address whole pixels for every admitted scalar
        // type. Convert to byte spans only after source rounding/coalescing.
        const pixel = Math.floor(start / 4), y = Math.floor(pixel / width), xBytes = pixel % width * 4 * bpc;
        // r186 flips the upload rectangle, not the destination. A one-row
        // patch is unchanged. Only a later full-image upload will flip again.
        const targetY = shape.flipY && !seeded ? height - 1 - y : y;
        if (count) spans.push([y * pitch + xBytes, Math.ceil(count / 4) * 4 * bpc, targetY * pitch + xBytes]);
      }
    } else {
      if (!shape.array || !positive(shape.layers) || pitch !== rowBytes)
        fail('RANGES', 'Partial array layers require tightly packed source rows');
      const slice = pitch * height;
      for (const layer of layers) {
        if (!Number.isSafeInteger(layer) || layer < 0 || layer >= shape.layers)
          fail('RANGES', 'Updated layer must belong to the source array');
        spans.push([layer * slice, slice]);
      }
    }
    if (spans.some(([offset, size, target = offset]) => {
      const end = Math.max(offset, target) + size;
      return !Number.isSafeInteger(end) || end > texture.image.data.byteLength;
    }))
      fail('RANGES', 'Partial upload span exceeds the source data');
    return new Map([[texture.image, {level: null, spans}]]);
  }
  function inputLayout(binding, shape) {
    // SampledTexture also has isSampler=true in r186.
    if (binding.isSampler && !binding.isSampledTexture) {
      if (shape.sampleType === 'depth' && binding.comparison === true) {
        if (!shape.comparisonSampler) fail('SAMPLER', 'External depth comparison requires a source compare function');
        return {sampler: {type: 'comparison'}};
      }
      // Sampler-free native loads may retain linear controls.
      // If a graph actually requests that sampler, it must still match its
      // non-filtering layout; never bind the unused linear sampler by accident.
      if ((shape.integral || shape.sampleType === 'unfilterable-float') &&
          ['magFilter', 'minFilter', 'mipmapFilter'].some(key => shape.sampler[key] === 'linear')) {
        if (shape.integral) fail('SAMPLER', 'Integer textures require sampler-free source loads or a nearest sampler');
        fail('SAMPLER', 'Unfilterable float textures require sampler-free source loads or a nearest sampler');
      }
      return {sampler: {type: shape.sampleType === 'float' ? 'filtering' : 'non-filtering'}};
    }
    return {texture: {sampleType: shape.sampleType, viewDimension: shape.viewDimension, multisampled: false}};
  }
  function layoutOf(binding) {
    if (isStorage(binding)) return storage.layoutOf?.(binding) ?? storage.layout(storage.captureBinding(binding));
    if (isTarget(binding)) return targets().layoutOf(binding);
    if (isFramebuffer(binding)) return framebuffers().layoutOf(binding);
    if (isDetachedDepth(binding)) return depths().layoutOf(binding);
    // Shader preparation needs storage metadata before the source requests its
    // first upload (BatchedMesh prepares its indirect IDs at onBeforeRender).
    // Capture still validates readiness and owns only the requested versions.
    return inputLayout(binding, describe(binding, {initialize: true}));
  }
  function syncPool() {
    if (resolving) { poolDirty = true; return; }
    poolDirty = false;
    if (pool) {
      if (disposed) pool.dispose();
      else pool.retain([...records].flatMap(record => record.pixels.detachedTexture
        ? [record.texture, record.pixels.detachedTexture] : [record.texture]));
    }
  }
  function retainPixels(source, pixels) {
    if (pixels.refs++ !== 0) return;
    let variants = sources.get(source);
    if (!variants) sources.set(source, variants = new Map());
    variants.set(pixels.key, pixels); snapshotBytes += pixels.bytes;
  }
  function releasePixels(source, pixels) {
    if (--pixels.refs !== 0) return;
    pixels.disposeImages?.();
    snapshotBytes -= pixels.bytes;
    const variants = sources.get(source);
    // A detached read can outlive disposal and a fresh upload at the same
    // public version. Releasing that older payload must not erase the new one.
    if (variants?.get(pixels.key) === pixels) {
      variants.delete(pixels.key);
      if (!variants.size) sources.delete(source);
    }
  }
  const sharesHistory = record => !record.nativeAllocation && !record.nativeUpload && !record.privateDestination;
  function setHistory(source, key, pixels) {
    let group = histories.get(source);
    if (!group) histories.set(source, group = new Map());
    const previous = group.get(key);
    if (previous === pixels) return;
    retainPixels(source, pixels); group.set(key, pixels);
    if (previous) releasePixels(source, previous);
  }
  function pruneHistories() {
    for (const [source, group] of histories) {
      for (const [key, pixels] of group) if (![...records].some(record => !record.detached && !record.privateDestination && record.source === source && record.key === key)) {
        group.delete(key); releasePixels(source, pixels);
      }
      if (!group.size) histories.delete(source);
    }
  }
  function releaseCopyBase(record) {
    const base = record.copyBase; record.copyBase = null;
    if (base && --base.refs === 0 && current.get(base.original) !== base && !captureState?.records.has(base)) {
      retire(base); syncPool();
    }
  }
  function retire(record) {
    if (!record.alive) return;
    preserveCapture();
    // A later capture can outlive a rejected transaction or overlap a queued
    // read. Transfer only at retirement, after the final lease and rollback
    // hold have gone, and only for complete, independently owned data images.
    const next = current.get(record.original);
    if (!disposed && !captureState && !resolving && !record.refs && record.binding && !record.detached &&
        next?.alive && next.version > record.version && !next.binding && !next.uploaded &&
        next.source === record.source && next.key === record.key && next.levels === 1 &&
        record.nativeUpload && next.nativeUpload && !record.privateDestination && !next.privateDestination &&
        !record.nativeAllocation && !next.nativeAllocation && !next.copyBase &&
        record.pixels.refs === 1 && next.pixels.refs === 1 &&
        !record.pixels.detachedTexture && !next.pixels.detachedTexture)
      pool?.reuseDataTexture?.(record.texture, next.texture);
    retiringReads.delete(record);
    record.alive = false; records.delete(record);
    releasePixels(record.source, record.pixels);
    pruneHistories();
    // A stale queued lease may survive until a blocked FIFO drains. It must
    // not keep retired CPU copies alive outside the snapshot byte budget.
    record.texture = null; record.binding = null; record.pixels = null;
    if (current.get(record.original) === record) current.delete(record.original);
    if (![...records].some(other => other.original === record.original)) {
      const listener = watches.get(record.original);
      if (listener) {
        info?._releaseTexture(record.original, listener);
        record.original.removeEventListener('dispose', listener);
      }
      watches.delete(record.original);
    }
    releaseCopyBase(record);
  }
  function watch(original) {
    if (watches.has(original)) return;
    const listener = () => {
      // r186 installs this listener after the first successful onUpdate.
      if (initializingTexture === original) return;
      preserveCapture();
      info?._releaseTexture(original, listener);
      htmlTextures.delete(original);
      if (listener.samplerLifetime) listener.samplerLifetime.disposed = true;
      if (nativeRetirements.has(original)) {
        // Source effect restarts replace private history images synchronously,
        // after older frames have already accepted them. Detach only future
        // captures; the existing leases retire their GPU residency on release.
        current.delete(original); copyDestinations.delete(original);
        for (const record of records) if (record.original === original && record.refs === 0 &&
            !captureState?.records.has(record)) retire(record);
        syncPool(); return;
      }
      // Detach only already accepted CPU-backed scene samples. Copies,
      // compute reads and imported GPU objects retain their cancellation rules,
      // even if a different lease refers to exactly the same upload.
      for (const uses of pendingScenes) for (const lease of uses) {
        if (!leases.has(lease)) continue;
        const record = lease.record;
        if (record.original !== original || record.detached || !record.alive || !record.nativeUpload ||
            record.nativeAllocation === 'external' || record.privateDestination || record.copyBase) continue;
        let reads = retiringReads.get(record);
        if (!reads) retiringReads.set(record, reads = new Map());
        reads.set(lease, (reads.get(lease) ?? 0) + 1);
      }
      current.delete(original);
      for (const record of records) if (record.original === original) {
        if (retiringReads.has(record)) record.detached = true;
        else retire(record);
      }
      copyDestinations.delete(original);
      original.removeEventListener('dispose', listener); watches.delete(original);
      syncPool();
    };
    original.addEventListener('dispose', listener); watches.set(original, listener);
  }
  function privateDescriptor(original, allocationColorSpace) {
    // No Texture.clone()/Source constructors: those advance public UUID/ID
    // state. Private listener and upload state never aliases the application.
    const descriptors = Object.getOwnPropertyDescriptors(original);
    if (allocationColorSpace !== undefined)
      descriptors.colorSpace = {value: allocationColorSpace, writable: true, enumerable: true, configurable: true};
    for (const key of ['source', 'image', 'mipmaps', 'updateRanges', 'layerUpdates', '_listeners', 'onUpdate']) delete descriptors[key];
    const texture = Object.create(Object.getPrototypeOf(original), descriptors);
    if (nativeTargetDescriptors.has(original) || isDetachedColor(original)) nativeTargetDescriptors.add(texture);
    texture.updateRanges = []; texture.onUpdate = null;
    if (original.layerUpdates instanceof Set) texture.layerUpdates = new Set();
    return texture;
  }
  // A clone can request its first upload after CPU edits that did not change
  // Source.version. Only compare on a new capture with a matching payload,
  // never on a warm binding. Browser images need their own call-time capture.
  function matchingUpload(shape, sibling) {
    if (!shape.nativeUpload) return true;
    if (!shape.data || shape.nativeAllocation) return false;
    const previous = sourcePool().inspect(sibling.texture, {initialize: true}).uploads;
    return previous.length === shape.uploads.length && shape.uploads.every(({image, level, layer}, i) => {
      const old = previous[i], a = old.image.data, b = image.data;
      if (old.level !== level || old.layer !== layer || a.byteLength !== b.byteLength) return false;
      const saved = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      const incoming = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
      for (let j = 0; j < saved.length; j++) if (saved[j] !== incoming[j]) return false;
      return true;
    });
  }
  function snapshot(original, shape, existingPixels, {privateDestination, seeded, arrayBase, sceneRead, preload}) {
    // A queued scene upload belongs to the selected texture lifetime. Reuse
    // can install a different callback before the original pipeline is ready.
    const captureHook = sceneRead || preload;
    const callback = captureHook ? original.onUpdate : null;
    let borrowedImages;
    // Queued scene draws can resolve after the application replaces the image.
    const infoSize = captureHook && info?.memoryMap && !info.memoryMap.has(original)
      ? info._getTextureMemorySize(original) : undefined;
    const texture = privateDescriptor(original, shape.allocationColorSpace);
    const updates = updatePlan(original, shape, seeded), imageAtCapture = original.image;
    const rangesAtCapture = shape.nativeUpload ? null : original.updateRanges;
    const rangeValues = (rangesAtCapture ?? []).map(r => ({ref: r, start: r.start, count: r.count}));
    const layersAtCapture = original.layerUpdates, layerValues = [...layersAtCapture ?? []];
    const dataAtCapture = imageAtCapture?.data, mipsAtCapture = original.mipmaps;
    // CompressedCubeTexture stores authored chains on its six faces and leaves
    // the top-level mipmaps undefined. Face data is copied by copyImage below.
    const mipValues = shape.blockUploads && !shape.cube && !shape.nativeAllocation
      ? mipsAtCapture.map(image => ({image, data: image.data})) : null;
    const source = original.source, version = original.version, sourceVersion = existingPixels?.source.version ?? source.version;
    // Modern Textures.updateTexture caches media by Texture/version, even when
    // Texture.copy shares Source. An alias must own its frame and onUpdate.
    // A copied texture owns its uploads independently of Source aliases. After
    // disposal, the same public version must capture current CPU pixels instead
    // of reviving an alias's older payload. Warm captures reuse their record.
    // Array aliases may select different layers of the same Source version.
    // Only a full upload can share its immutable payload with another array.
    const nativeArray = shape.nativeUpload && shape.array;
    const key = privateDestination || nativeArray && updates ? {} : JSON.stringify(shape.nativeMedia || shape.nativeAllocation
      ? [sourceVersion, shape.key, original.id, version] : [sourceVersion, shape.key]);
    const shared = sources.get(source)?.get(key);
    // Private submitted reads retain their pixels, not a future source upload
    // lifetime. Once all ordinary owners have been disposed, recapture current
    // source bytes even when a prior bake still holds that public version.
    const sibling = !existingPixels && shared && [...records].find(record =>
      !record.detached && record.source === source && record.pixels === shared);
    let pixels = existingPixels ?? (sibling && matchingUpload(shape, sibling) ? shared : null);
    if (!pixels) {
      // Native array updates patch the accepted image even when its sampler
      // changes. The WebGL path uses its own per-descriptor Source history.
      const previousPixels = !updates ? null : shape.nativeUpload ? arrayBase : histories.get(source)?.get(shape.key);
      if (updates && shape.blockUploads && !shape.nativeUpload && !previousPixels)
        fail('RANGES', 'Upload a complete compressed mip chain before partial layer updates');
      // Copy only image/mip records. Never traverse arbitrary application
      // objects attached to textures.
      const copies = new Map(), images = new Map(), bitmaps = new Set(), pendingImages = [];
      let bytes = 0, retired = false;
      const disposeImages = () => {
        retired = true;
        for (const bitmap of bitmaps) bitmap.close(); bitmaps.clear();
      };
      function copyMedia() {
        const image = {}, captured = {image: null, width: shape.width, height: shape.height, decoded: shape.decoded,
          ready: shape.videoReady && !shape.nativeAllocation};
        mediaSnapshots.set(image, captured);
        if (!captured.ready) return image;
        const input = shape.images[0];
        if (typeof globalThis.VideoFrame !== 'function') {
          // ImageBitmap can convert video colors differently from the pinned
          // direct WebGPU copy. Borrow the video only until prepare below.
          captured.image = input;
          return image;
        }
        // A cropped upload still owns a complete decoded frame until use.
        const decoded = shape.decoded, size = decoded.width * decoded.height * 4;
        if (!positive(size) || size > maxSnapshotBytes - snapshotBytes - bytes)
          fail('BUDGET', 'Captured media pixels exceed maxSnapshotBytes');
        const value = instance(input, 'VideoFrame') ? globalThis.VideoFrame.prototype.clone.call(input)
          : new globalThis.VideoFrame(input);
        if (!instance(value, 'VideoFrame')) fail('SOURCE', 'The host did not capture an immutable media frame');
        if (value.displayWidth !== decoded.width || value.displayHeight !== decoded.height) {
          value.close();
          // WebCodecs can expose a narrower coded image than the video's
          // presentation size. Use the element for the same copy as r186.
          if (instance(input, 'HTMLVideoElement')) {
            captured.image = input;
            return image;
          }
          fail('SOURCE', 'Captured media dimensions differ from the source frame');
        }
        bytes += size;
        bitmaps.add(value); captured.image = value;
        return image;
      }
      const copyData = (data, image) => {
        if (data == null) return data;
        if (!ArrayBuffer.isView(data) || !shape.blockUploads && data instanceof DataView)
          fail('SOURCE', 'Expected typed texture data');
        const partial = updates?.get(image), copyKey = partial ?? data;
        if (copies.has(copyKey)) return copies.get(copyKey);
        if (data.byteLength > maxSnapshotBytes - snapshotBytes - bytes)
          fail('BUDGET', 'Captured compute texture pixels exceed maxSnapshotBytes');
        // Never invoke an application-provided constructor during capture.
        // A clamped view and a plain byte view can alternate on one Source.
        const kind = componentKind.call(data);
        const Kind = shape.blockUploads || kind === 'Uint8ClampedArray' ? Uint8Array
          : componentTypes.find(type => type.name === kind);
        if (!Kind) fail('SOURCE', 'Unsupported texture component type');
        const copy = new Kind(data.byteLength / Kind.BYTES_PER_ELEMENT);
        const destination = new Uint8Array(copy.buffer);
        const incoming = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        if (partial) {
          const previous = partial.level === null ? previousPixels?.source.data?.data : previousPixels?.mipmaps[partial.level]?.data;
          if (previous) {
            if (!(previous instanceof Kind)) fail('RANGES', 'Partial snapshot component type changed');
            destination.set(new Uint8Array(previous.buffer, previous.byteOffset, Math.min(previous.byteLength, copy.byteLength)));
          }
          for (const [offset, size, target = offset] of partial.spans) destination.set(incoming.subarray(offset, offset + size), target);
        } else {
          // Preserve typed bit patterns, including NaN payloads and HDR blocks.
          destination.set(incoming);
        }
        copies.set(copyKey, copy); bytes += copy.byteLength;
        return copy;
      };
      function copyImage(image) {
        if (!image) return image;
        if (images.has(image)) return images.get(image);
        const directImage = captureHook && shape.nativeUpload && shape.native2D && !shape.manual &&
          (instance(image, 'HTMLImageElement') || instance(image, 'ImageBitmap'));
        if (directImage || mutableImage(image)) {
          const width = image.naturalWidth ?? image.width, height = image.naturalHeight ?? image.height;
          if (directImage || shape.nativeUpload && (preload || callback)) {
            // Copy the original image before initTexture or render returns. Only its
            // frozen extent and GPU residency survive a subsequent bitmap.close().
            // Keep authored chains together when staging them asynchronously.
            const captured = {width, height};
            imageSnapshots.set(captured, image); images.set(image, captured);
            (borrowedImages ??= []).push(captured);
            return captured;
          }
          const size = width * height * 4;
          if (!positive(width) || !positive(height) || !positive(size) || size > maxSnapshotBytes - snapshotBytes - bytes)
            fail('BUDGET', 'Captured compute image pixels exceed maxSnapshotBytes');
          if (typeof globalThis.createImageBitmap !== 'function')
            fail('SOURCE', 'Mutable compute images require createImageBitmap capture');
          // The HTML algorithm copies pixels at invocation, then queues only
          // promise resolution. Decoded images need unpremultiplied capture to
          // preserve low/zero-alpha RGB. Canvases retain their native premultiplied
          // representation and color metadata: forcing an unpremultiplied bitmap
          // or rasterizing into a different gamut adds an observable conversion.
          const captured = {width, height};
          // The private self-map admits immutable dimensions during metadata
          // capture. The pool refuses allocation until the bitmap replaces it.
          imageSnapshots.set(captured, captured);
          const htmlImage = instance(image, 'HTMLImageElement');
          const pending = Promise.resolve(globalThis.createImageBitmap(image,
            {premultiplyAlpha: htmlImage ? 'none' : 'default', colorSpaceConversion: 'default'})).then(bitmap => {
            if (!instance(bitmap, 'ImageBitmap') || bitmap.width !== width || bitmap.height !== height) {
              if (instance(bitmap, 'ImageBitmap')) bitmap.close();
              fail('SOURCE', 'The host did not capture the intrinsic image pixels');
            }
            if (retired) { bitmap.close(); return; }
            bitmaps.add(bitmap); imageSnapshots.set(captured, bitmap);
          });
          // No caller context is queried and no source canvas is resized or
          // transferred. Browser origin checks apply to capture and upload.
          // Disposal or rejected FIFO admission can precede bitmap delivery.
          pending.catch(() => {}); pendingImages.push(pending);
          images.set(image, captured); bytes += size;
          return captured;
        }
        if (decodedImage(image)) {
          // ImageBitmap and ImageData have platform internal slots; spreading
          // them produces an invalid external-copy source. Structured cloning
          // copies the pixels synchronously, without transfer, canvas rasterizing,
          // a decoder task, source constructors or image ownership changes.
          // Opaque bitmaps are charged their logical RGBA8 pixel footprint, as
          // in the source texture pool, not an estimate of browser process RAM.
          const size = instance(image, 'ImageData') ? image.data.byteLength : image.width * image.height * 4;
          if (!positive(size) || size > maxSnapshotBytes - snapshotBytes - bytes)
            fail('BUDGET', 'Captured compute image pixels exceed maxSnapshotBytes');
          if (typeof globalThis.structuredClone !== 'function')
            fail('SOURCE', 'Decoded compute inputs require synchronous structuredClone support');
          const copy = globalThis.structuredClone(image);
          if (copy !== image && instance(copy, 'ImageBitmap')) bitmaps.add(copy);
          if (copy === image || !decodedImage(copy) || copy.width !== image.width || copy.height !== image.height)
            fail('SOURCE', 'The host did not produce an independent decoded image snapshot');
          images.set(image, copy); bytes += size;
          return copy;
        }
        if (Array.isArray(image)) {
          const result = []; images.set(image, result);
          for (const face of image) result.push(copyImage(face));
          return result;
        }
        // Uncompressed CubeTexture faces are DataTextures; authored cube mips
        // can themselves be CubeTextures. Compressed faces may be plain mip
        // records or CompressedTextures. Preserve prototypes without public IDs.
        if (image.isTexture || image.isDataTexture || image.isCompressedTexture || image.isCubeTexture) {
          const texture = privateDescriptor(image); images.set(image, texture);
          texture.source = Object.assign(Object.create(Object.getPrototypeOf(image.source)), image.source, {data: copyImage(image.image)});
          texture.mipmaps = image.mipmaps.map(copyImage);
          return texture;
        }
        const result = {...image}; images.set(image, result);
        if ('data' in image) result.data = copyData(image.data, image);
        if ('image' in image) result.image = copyImage(image.image);
        if (Array.isArray(image.mipmaps)) result.mipmaps = image.mipmaps.map(copyImage);
        return result;
      }
      try {
        const image = shape.nativeMedia ? copyMedia()
          : shape.nativeAllocation ? allocationImage(shape) : copyImage(original.image);
        const mipmaps = shape.reservedMips ? new Array(shape.reservedMips)
          : shape.nativeAllocation ? shape.manual ? Array.from({length: shape.levels - Number(shape.cube)}, (_, index) => {
          const level = index + Number(shape.cube);
          return {width: Math.max(1, shape.width >> level), height: Math.max(1, shape.height >> level), data: null};
        }) : []
          : Array.isArray(original.mipmaps) ? original.mipmaps.map(copyImage) : original.mipmaps;
        const captured = pendingImages.length ? Promise.all(pendingImages).then(() => {}) : null;
        const ready = captured && waitForImage ? waitForImage(captured) : captured;
        ready?.catch(() => {});
        pixels = {key, descriptorKey: shape.key, source: Object.assign(Object.create(Object.getPrototypeOf(source)), source, {data: image}), mipmaps, bytes, refs: 0,
          disposeImages, ready, readyState: ready ? 'pending' : 'ready', readyError: null};
        if (ready) ready.then(() => { pixels.readyState = 'ready'; }, error => {
          pixels.readyState = 'failed'; pixels.readyError = error;
        });
      } catch (error) { disposeImages(); throw error; }
    }
    let record;
    texture.source = pixels.source; texture.mipmaps = pixels.mipmaps;
    // The private descriptor has no onUpdate yet. Snapshot into its final
    // residency synchronously, then acknowledge this version once in resolve.
    const media = shape.nativeMedia && mediaSnapshots.get(pixels.source.data);
    if (media?.image && instance(media.image, 'HTMLVideoElement')) {
      try {
        sourcePool().prepare([texture]);
        pixels.uploaded = true;
        // A detached read can outlive this descriptor before it first
        // resolves. Its only immutable copy is already in the pool.
        pixels.detachedTexture = texture;
      } catch (error) { syncPool(); throw error; }
      finally { media.image = null; }
    }
    const acknowledge = callback => {
      // A source history can outlive the alias that first uploaded it. Recreate
      // native residency as needed without replaying that version's callback.
      if (record.privateDestination || record.nativeUpload ? record.uploaded : pixels.uploaded) return;
      record.uploaded = true;
      pixels.uploaded = true;
      if (borrowedImages) {
        for (const image of borrowedImages) imageSnapshots.set(image, null);
        borrowedImages = null;
        pixels.detachedTexture = texture;
      }
      preserveCapture();
      captureState?.uploaded.add(record);
      // Acknowledging an older queued upload must not erase a newer request,
      // including a request mutated without a version bump inside user code.
      if (original.source === source && original.version === version && source.version === sourceVersion &&
          original.image === imageAtCapture && original.image?.data === dataAtCapture &&
          (!mipValues || original.mipmaps === mipsAtCapture && original.mipmaps.length === mipValues.length &&
            mipValues.every((value, i) => original.mipmaps[i] === value.image && value.image.data === value.data))) {
        if (shape.manual && !shape.cube && !shape.native2D) original.generateMipmaps = false;
        if (updates && rangesAtCapture && original.updateRanges === rangesAtCapture && rangesAtCapture.length === rangeValues.length &&
            rangeValues.every((r, i) => rangesAtCapture[i] === r.ref && r.ref.start === r.start && r.ref.count === r.count))
          original.clearUpdateRanges?.();
        if (updates && original.layerUpdates === layersAtCapture && layersAtCapture?.size === layerValues.length &&
            layerValues.every(layer => layersAtCapture.has(layer))) original.clearLayerUpdates?.();
      }
      if (record.inlineHook && record.nativeUpload && original.version === version) {
        // Textures.updateTexture accepts Texture.version *after* onUpdate.
        // Its GPU write survives a throw, but the next draw must retry the
        // request. A successful hook can advance the version without issuing
        // a second upload or changing the bytes captured for this draw.
        record.version = undefined;
        if (infoSize !== undefined) initializingTexture = original;
        try { callback.call(original, original); }
        finally { initializingTexture = null; }
        record.version = original.version;
      } else callback?.call(original, original);
    };
    texture.onUpdate = () => acknowledge(captureHook ? callback : original.onUpdate);
    return record = {original, texture, key: shape.key, source, version, sourceVersion, nativeArray, nativeMedia: shape.nativeMedia === true,
      nativeAllocation: shape.nativeAllocation, nativeUpload: shape.nativeUpload === true, width: shape.width, height: shape.height,
      layers: shape.layers, levels: shape.levels, viewDimension: shape.viewDimension, format: shape.format,
      allocationColorSpace: shape.allocationColorSpace,
      cube: shape.cube, layered: shape.layered,
      partialRanges: updates && rangeValues.length ? rangeValues.map(({start, count}) => ({start, count})) : null,
      partialLayers: updates && layerValues.length ? layerValues : null,
      pixels, acknowledge, inlineImage: !!borrowedImages, inlineHook: callback != null && pixels.readyState === 'ready',
      infoSize, refs: 0, alive: true, binding: null};
  }
  // A rejected dispatch must not make the next use of a sampler look warm.
  const samplerHistory = identity => captureState?.samplers?.has(identity)
    ? captureState.samplers.get(identity) : samplerHistories.get(identity);
  function publishSampler(identity, history) {
    const target = captureState ? (captureState.samplers ??= new Map()) : samplerHistories;
    target.set(identity, history);
  }
  function rememberSampler(binding, record, controls, previous, history) {
    if (binding.samplerGroup && record.nativeUpload && !record.nativeAllocation && !record.privateDestination && !record.nativeMedia) {
      // NodeSampler resets its version on exchange or disposal, so it checks
      // the live controls again on the following draw. A changed sampler key
      // requests a group, but r186 can return the old group for this version.
      history.recheck = !!previous && previous.lifetime !== history.lifetime;
      history.key = [controls.minFilter, controls.magFilter, controls.wrapS, controls.wrapT,
        controls.wrapR || 0, controls.anisotropy].join('-');
      history.member = history.lifetime.samplerLifetime ??= {disposed: false};
    }
    publishSampler(binding.samplerIdentity, history);
  }
  // Bindings._update requests one new group when a texture generation or
  // sampler key changes. A pixel upload alone need not replace that group.
  function captureSamplerGroups(bindings, captured) {
    for (let i = 0; i < bindings.length; i++) {
      const slots = bindings[i].samplerGroup;
      if (slots?.[0] !== i) continue;
      let group = samplerHistory(slots), changed = !group, cacheable = true;
      for (let j = 0; j < slots.length; j++) {
        const binding = bindings[slots[j]], selected = samplerHistory(binding.samplerIdentity);
        if (!selected?.member || selected.texture !== binding.texture || captured[slots[j]].lease.record?.privateDestination) {
          cacheable = false;
          break;
        }
        const prior = group?.inputs[j];
        if (prior?.member !== selected.member || prior.key !== selected.key) changed = true;
      }
      if (!cacheable) {
        if (group) publishSampler(slots, null);
        continue;
      }
      if (changed) {
        const inputs = slots.map(index => samplerHistory(bindings[index].samplerIdentity));
        // r186 WebGPUBindingUtils caches by the ordered texture identities
        // and summed versions. A hit restores all installed samplers, even
        // when one of their newly selected descriptors differs.
        const key = inputs.map(input => input.texture.id).join(',');
        const version = inputs.reduce((sum, input) => sum + input.version, 0);
        const members = new Set(group?.members);
        let variants = group?.variants;
        for (const member of members) if (member.disposed) {
          members.delete(member);
          variants = undefined;
        }
        for (const input of inputs) members.add(input.member);
        let installed = variants?.get(key);
        if (installed?.version !== version) {
          installed = {version, descriptors: inputs.map(input => input.descriptor)};
          // Copy on write. Rejected capture must leave all prior variants intact.
          variants = new Map(variants);
          variants.set(key, installed);
        }
        group = {inputs, members, variants, installed};
        publishSampler(slots, group);
      }
      for (let j = 0; j < slots.length; j++)
        captured[slots[j]].lease.samplerDescriptor = group.installed.descriptors[j];
    }
  }
  function captureBinding(binding, {copyDestination = false, sceneRead = false, preload = false, onUploadError} = {}) {
    live();
    if (isStorage(binding)) return storage.captureBinding(binding);
    if (resolving) fail('REENTRY', 'Cannot capture compute texture inputs from an upload callback');
    if (isTarget(binding)) return targets().captureBinding(binding, {sharedBinding: true});
    if (isFramebuffer(binding)) return framebuffers().captureBinding(binding);
    if (isDetachedDepth(binding)) return depths().captureBinding(binding);
    if (binding.isSampler && !binding.isSampledTexture && (copyDestinations.has(binding.texture) ||
        binding.texture?.isExternalTexture || current.get(binding.texture)?.nativeUpload)) {
      const lease = captureBinding({texture: binding.texture, isSampledTexture: true}, {sceneRead, preload, onUploadError});
      try {
        const texture = binding.texture, identity = binding.samplerIdentity, lifetime = watches.get(texture);
        let history = identity && samplerHistory(identity);
        if (!history || history.recheck || history.texture !== texture || history.version !== texture.version || history.lifetime !== lifetime) {
          // Native sampler bindings select the live parameters when created or
          // when their texture version changes. They do not own pixel storage.
          const descriptor = privateDescriptor(lease.record.texture);
          descriptor.source = lease.record.texture.source; descriptor.mipmaps = lease.record.texture.mipmaps;
          for (const key of ['wrapS', 'wrapT', 'wrapR', 'minFilter', 'magFilter', 'anisotropy', 'compareFunction'])
            descriptor[key] = texture[key];
          const shape = sourcePool().inspect(descriptor, {initialize: true});
          const sampler = shape.sampleType === 'depth' && binding.comparison === true ? shape.comparisonSampler : shape.sampler;
          const selected = {texture, version: texture.version, lifetime,
            descriptor: Object.freeze({...sampler}), layout: inputLayout(binding, shape)};
          if (identity) rememberSampler(binding, lease.record, descriptor, history, selected);
          history = selected;
        }
        lease.sampler = true; lease.samplerDescriptor = history.descriptor; lease.layout = history.layout;
        return lease;
      } catch (error) { releaseLease(lease); throw error; }
    }
    const original = binding.texture;
    let record = current.get(original);
    // Source Textures registers the element before measuring its first layout.
    // Shader-only layout queries never attach, paint or copy an element.
    const element = htmlCanvas && original?.isHTMLTexture === true && record?.version !== original.version
      ? attachElement(original) : null;
    const shape = describe(binding, {copyDestination}), layout = inputLayout(binding, shape);
    const privateDestination = copyDestination || copyDestinations.has(original) || shape.nativeAllocation === 'target';
    const unchanged = record && record.key === shape.key && (privateDestination || record.source === original.source ||
      record.nativeAllocation || record.nativeUpload) &&
      record.version === original.version;
    // An unused alias can increment Source.version without requesting an upload
    // through this texture. Only an already captured alias payload changes the
    // shared residency; a later uncaptured version must not hide that payload.
    const sharedPixels = unchanged && !privateDestination && sharesHistory(record) ? histories.get(record.source)?.get(shape.key) : null;
    if (!unchanged || sharedPixels && sharedPixels !== record.pixels) {
      if (records.size >= maxTextures) fail('BUDGET', 'Captured compute texture versions exceed maxTextures');
      const sameStorage = record && (shape.array || shape.reservedMips > 1) &&
        ['width', 'height', 'layers', 'levels', 'viewDimension', 'format'].every(key => shape[key] === record[key]);
      const arrayBase = shape.nativeUpload && shape.array && sameStorage && !record.nativeAllocation && !record.gpuLayers &&
        record.source === original.source && (shape.blockUploads || record.texture.flipY === shape.flipY) ? record.pixels : null;
      const seeded = privateDestination && record?.privateDestination && record.key === shape.key && record.source === original.source;
      const replacement = snapshot(original, shape, sharedPixels, {privateDestination, seeded, arrayBase, sceneRead, preload});
      // A smaller element can leave the rest of the old allocation intact.
      const partialPaint = element && shape.nativeAllocation === 'html' && record?.element?.requested &&
        (element.image.offsetWidth < shape.width || element.image.offsetHeight < shape.height);
      // dataReady gates an upload, not the lifetime of a paint callback.
      if (element) replacement.element = {...element, requested: record?.element?.requested};
      const pixels = replacement.pixels;
      try {
        if (shape.nativeAllocation === 'default') sourcePool().bindDefault(replacement.texture, shape, privateDestination);
        watch(original);
      }
      catch (error) {
        if (pixels.refs === 0) pixels.disposeImages?.();
        if (pixels.detachedTexture) syncPool();
        throw error;
      }
      retainPixels(replacement.source, pixels);
      if (privateDestination) {
        replacement.privateDestination = true;
        replacement.texture.source = {...replacement.texture.source};
      }
      // After a no-data version or GPU copy the CPU shadow cannot supply the
      // other layers. Seed each partial update from the last accepted GPU image
      // until a full upload makes the CPU shadow complete again.
      const preserveImage = (shape.nativeAllocation === 'unready' || shape.smallerFrame) &&
        record?.alive && record.nativeAllocation !== 'default';
      const gpuLayers = replacement.nativeArray && replacement.partialLayers && sameStorage &&
        record.nativeAllocation !== 'default' && (!arrayBase || record.privateDestination);
      // A full layered upload only writes level zero. Keep GPU-authored mips.
      const preserveMips = shape.nativeAllocation !== 'target' && shape.reservedMips > 1 && sameStorage;
      const partial = seeded && (replacement.partialRanges || replacement.partialLayers);
      if (partialPaint || preserveImage || gpuLayers || privateDestination && record?.privateDestination && (partial || preserveMips)) {
        replacement.copyBase = record; record.refs++;
        if (gpuLayers) replacement.gpuLayers = true;
        if (replacement.partialRanges) replacement.texture.updateRanges = replacement.partialRanges.map(range => ({...range}));
        if (replacement.partialLayers) replacement.texture.layerUpdates = new Set(replacement.partialLayers);
      }
      addRecord(replacement);
      if (sharesHistory(replacement)) setHistory(replacement.source, replacement.key, pixels);
      current.set(original, replacement);
      if (record && record.refs === 0 && !captureState?.records.has(record)) { retire(record); syncPool(); }
      record = replacement;
    }
    record.refs++;
    const lease = {record, layout, sampler: binding.isSampler && !binding.isSampledTexture, released: false};
    if (lease.sampler && binding.samplerIdentity) {
      // A sampler can predate the first write into this texture. Remember its
      // accepted identity now so that detaching GPU storage cannot retune an
      // existing binding from unrequested live sampler edits.
      const identity = binding.samplerIdentity, lifetime = watches.get(original), history = samplerHistory(identity);
      if (!history || history.texture !== original || history.version !== original.version || history.lifetime !== lifetime)
        rememberSampler(binding, record, record.texture, history, {texture: original, version: original.version, lifetime,
          descriptor: Object.freeze({...shape.sampler}), layout: lease.layout});
    }
    leases.add(lease);
    // Source Bindings updates ready textures before onAfterRender, even on
    // the first draw while the pipeline is still compiling. Resolve the real
    // upload before its hook can close the frame or change a later draw.
    // A paint record likewise belongs to this call, before the DOM can change.
    if (!record.binding && (record.element || sceneRead || preload && record.nativeArray && record.partialLayers)) {
      // A partial upload consumes the public layer set. A later callback
      // can request those very same layers again before the FIFO drains.
      const layers = record.nativeArray && record.partialLayers;
      try {
        if (layers && record.privateDestination && !record.copyOnly &&
            (record.copyBase?.pendingCopies || record.copyBase?.writtenLayers)) {
          // Upload the selected layers now, before the public callback. The
          // preceding copy may still be queued. Inherit its other layers
          // only when this version reaches the front of the queue.
          if (!record.writtenLayers) {
            record.writtenLayers = new Set(layers);
            resolving = true;
            try { sourcePool().prepare([record.texture]); validate(lease); }
            finally { resolving = false; if (poolDirty) syncPool(); }
          }
          if (preload) lease.preloadedLayers = true;
        } else if (record.element || record.inlineImage || record.inlineHook || layers) api.resolve(lease);
        // Info counts the selected source lifetime, even when its captured
        // pixels still await a pipeline. Physical versions stay independent.
        if (!record.binding && record.infoSize !== undefined && record.nativeUpload)
          info._trackTexture(original, watches.get(original), record.infoSize);
      } catch (error) { releaseLease(lease); onUploadError?.(); throw error; }
    }
    return lease;
  }
  function captureCopyDestination(texture, level = 0) {
    const shape = describe({texture, isSampledTexture: true}, {copyDestination: true});
    if (shape.sampleType === 'depth') fail('COPY', 'External depth imports support sampling, not color-copy destinations');
    if (shape.externalTexture && (shape.externalTexture.usage & 2) === 0)
      fail('COPY', 'External texture destinations require native COPY_DST usage');
    if (!Number.isSafeInteger(level) || level < 0 || level >= shape.levels ||
        !['2d', '2d-array', '3d', 'cube'].includes(shape.viewDimension) || shape.cube && shape.blockUploads || shape.nativeMedia)
      fail('COPY', 'Ordinary sampled copy destinations require an existing 2D, array, volume or uncompressed cube mip level');
    // Cube sampling uses a cube view of six ordinary native array layers.
    // copyShape exposes those layers to the shared subresource planner; the
    // existing GPU seed preserves all faces/mips when a Source alias detaches.
    // The pinned native mip generator builds 2D layer views; it has no 3D
    // shader entry. Explicit writes at higher levels never request generation.
    if (shape.volume && (level === 0 && texture.generateMipmaps === true ||
        shape.levels > 1 && !shape.reservedMips && shape.nativeAllocation !== 'target'))
      fail('COPY', 'Volume copy destinations require a non-generated mip selection');
    // This policy belongs to the copy call, not the residency descriptor:
    // r186 reads generateMipmaps even when updateTexture kept an older upload.
    const generateMipmaps = level === 0 && texture.generateMipmaps === true;
    if (generateMipmaps && shape.levels > 1 && (shape.integral || shape.sampleType === 'unfilterable-float' || shape.renderable === false))
      fail('COPY', 'Generated sampled mips require filterable floating-point samples');
    const lease = captureBinding({texture, isSampledTexture: true}, {copyDestination: !shape.externalTexture}), previous = lease.record;
    lease.generateMipmaps = generateMipmaps;
    if (shape.externalTexture) {
      // An imported image is already the source's authoritative GPU storage.
      // Its aliases must observe writes to that very image: private detachment
      // would turn an interoperable native handle into an unrelated replica.
      lease.externalDestination = true;
      return lease;
    }
    const markDestination = () => {
      // A queued copy holds this write lease until submission or rejection.
      // Sampling leases alone never delay initialization of another version.
      lease.copyWriter = true;
      lease.record.pendingCopies = (lease.record.pendingCopies ?? 0) + 1;
      if (!copyDestinations.has(texture)) {
        preserveCapture();
        copyDestinations.add(texture); captureState?.copyDestinations.add(texture);
      }
    };
    if (previous.privateDestination) { markDestination(); return lease; }
    try {
      if (records.size >= maxTextures) fail('BUDGET', 'Captured compute texture versions exceed maxTextures');
      const descriptor = privateDescriptor(previous.texture);
      descriptor.source = {...previous.texture.source}; descriptor.mipmaps = previous.texture.mipmaps;
      descriptor.onUpdate = previous.texture.onUpdate;
      const record = {...previous, texture: descriptor, refs: 1, binding: null,
        privateDestination: true, copyBase: previous, copyOnly: true};
      // Transfer this lease's reference into the GPU seed dependency; no CPU
      // pixel copy and no extra source callback accompany the private detach.
      retainPixels(record.source, record.pixels); addRecord(record);
      current.set(texture, record); lease.record = record;
      markDestination();
      return lease;
    } catch (error) { releaseLease(lease); throw error; }
  }
  function releaseLease(snapshot) {
    if (snapshot.released) return;
    snapshot.released = true;
    const record = snapshot.record;
    if (snapshot.copyWriter) record.pendingCopies--;
    if (--record.refs === 0 && current.get(record.original) !== record && !captureState?.records.has(record)) { retire(record); syncPool(); }
  }
  function validate(snapshot) {
    const reads = snapshot.record.detached && retiringReads.get(snapshot.record);
    if (snapshot.released || !snapshot.record.alive || reads && !reads.has(snapshot))
      fail('STALE', 'Sampled texture was disposed or its captured use was released');
  }
  function captureWebGL(texture) {
    const binding = {texture, isSampledTexture: true}, previous = current.get(texture);
    let captured;
    // r186 checks Texture.version before consulting changed image/sampler
    // fields. A sibling's already accepted upload can still refresh its shared
    // Source; an unobserved sibling version must not trigger a CPU reread.
    if (previous?.alive && previous.version === texture.version) {
      const layout = inputLayout(binding, sourcePool().inspect(previous.texture, {initialize: true}));
      previous.refs++;
      captured = {record: previous, layout, sampler: false, released: false}; leases.add(captured);
    } else captured = captureBinding(binding);
    try {
      const shared = captureShared(captured);
      if (shared) { releaseLease(captured); captured = shared; }
      return captured;
    } catch (error) { releaseLease(captured); throw error; }
  }
  function captureShared(snapshot, {copiesOnly = false} = {}) {
    live();
    // A source SHARED refresh keeps its existing sampler/view binding. Another
    // FULL draw can nevertheless upload new pixels into that same residency
    // before the render submits. Select only that already accepted history;
    // unobserved CPU edits and replacement TextureNodes must remain inert.
    if (!leases.has(snapshot) || snapshot.sampler) return null;
    validate(snapshot);
    if (copiesOnly && !copyDestinations.has(snapshot.record.original)) return null;
    const previous = snapshot.record, accepted = previous.nativeMedia ? current.get(previous.original) : null;
    if (previous.nativeAllocation && !(previous.nativeMedia && previous.nativeAllocation === 'unready')) return null;
    if (previous.nativeUpload && !previous.nativeMedia || copyDestinations.has(previous.original)) {
      const resident = current.get(previous.original);
      if (!resident || resident === previous) return null;
      // Source updates write into this Texture's existing GPU image even when
      // its CPU Source, sampler or upload orientation changes. A static bundle
      // retains its sampler, while its compatible texture view sees those
      // accepted pixels. Keep extent, format and view-layout changes separate.
      const before = sourcePool().inspect(previous.texture), after = sourcePool().inspect(resident.texture);
      if (['width', 'height', 'layers', 'levels', 'format', 'viewFormat', 'viewDimension', 'sampleType']
        .some(key => before[key] !== after[key])) return null;
      resident.refs++;
      const lease = {record: resident, layout: snapshot.layout, sampler: false, released: false};
      leases.add(lease); return lease;
    }
    // Native media can refresh only from this texture's accepted upload. A
    // cloned alias shares Source but not modern WebGPU texture residency.
    const pixels = previous.nativeMedia
      ? accepted?.source === previous.source && accepted.key === previous.key ? accepted.pixels : null
      : histories.get(previous.source)?.get(previous.key);
    if (!pixels || pixels === previous.pixels) return null;
    let record = [...records].find(value => value.original === previous.original &&
      value.source === previous.source && value.key === previous.key && value.pixels === pixels);
    if (!record) {
      if (records.size >= maxTextures) fail('BUDGET', 'Captured compute texture versions exceed maxTextures');
      const resident = [...records].find(value => value.source === previous.source && value.key === previous.key && value.pixels === pixels);
      if (!resident) fail('STALE', 'Shared sampled history has no accepted texture residency');
      // Borrow the accepted immutable descriptor while retaining the frozen
      // binding's original disposal identity. No pixel copy or upload callback
      // is made here, and a later queued capture cannot replace this selection.
      record = {...previous, texture: resident.texture, pixels, sourceVersion: resident.sourceVersion, acknowledge: resident.acknowledge,
        refs: 0, alive: true, binding: resident.binding};
      retainPixels(record.source, pixels); addRecord(record);
    }
    record.refs++;
    const lease = {record, layout: snapshot.layout, sampler: false, released: false};
    leases.add(lease); return lease;
  }
  const api = {
    layoutOf, captureBinding, captureSamplerGroups, captureShared, captureCopyDestination,
    registerEnvironmentLoadingTexture(texture) {
      live();
      // PMREM uses a detached 2D target. CubeMapNode uses the ordinary
      // six-face loading allocation. Both need the same queued retirement.
      if (texture.isRenderTargetTexture) nativeTargetDescriptors.add(texture);
      return () => {
        // Earlier draws may still hold this private image until submission.
        const record = current.get(texture);
        if (!record) return;
        preserveCapture();
        current.delete(texture);
        if (!record.refs && !captureState?.records.has(record)) { retire(record); syncPool(); }
      };
    },
    /** Run read-only layout and sample queries that share texture descriptions.
     * The caller guarantees run() mutates no texture, image or capture state. */
    withInspection(run) {
      if (inspection) return run();
      inspection = new Map();
      try { return run(); } finally { inspection = null; }
    },
    captureDepthCopy(texture, {destination = false} = {}) {
      live();
      if (texture?.isDepthTexture !== true) fail('COPY', 'Depth copies require two source depth textures');
      if (isTarget({texture})) return targets().captureCopy(texture);
      if (isDetachedDepth({texture})) return depths().captureCopy(texture);
      if (texture.isExternalTexture !== true) fail('COPY', 'Expected external, detached or target-owned depth');
      const snapshot = captureBinding({texture, isSampledTexture: true});
      try {
        this.depthCopyShape(snapshot, {destination});
        if (destination) { snapshot.externalDestination = true; snapshot.generateMipmaps = false; }
        return snapshot;
      } catch (error) { releaseLease(snapshot); throw error; }
    },
    depthCopyShape(snapshot, {destination = false} = {}) {
      live();
      if (targetInputs?.owns(snapshot)) return targetInputs.copyShape(snapshot);
      if (depthInputs?.owns(snapshot)) return depthInputs.copyShape(snapshot);
      if (!leases.has(snapshot) || snapshot.sampler) fail('BINDING', 'Expected a captured external depth image');
      validate(snapshot);
      const shape = sourcePool().inspect(snapshot.record.texture);
      if (!shape.externalTexture || shape.sampleType !== 'depth') fail('COPY', 'Expected borrowed native depth storage');
      if ((shape.externalTexture.usage & (destination ? 2 : 1)) === 0)
        fail('COPY', `External depth ${destination ? 'destinations' : 'sources'} require native ${destination ? 'COPY_DST' : 'COPY_SRC'} usage`);
      return Object.freeze({width: shape.width, height: shape.height, depth: 1, mipLevelCount: 1,
        format: shape.format, sampleCount: 1, viewDimension: '2d'});
    },
    depthCopySignal(snapshot) { return targetInputs?.owns(snapshot) ? targetInputs.copySignal(snapshot) : null; },
    copyDepthTextures(source, destination, run) {
      live();
      if (typeof run !== 'function') fail('COPY', 'Expected a synchronous native depth copy');
      const snapshots = [source, destination]; this.validateDispatch(snapshots);
      // Import external views before entering any owned attachment borrow.
      // All three families keep their existing allocation and error owners.
      for (const snapshot of snapshots) if (leases.has(snapshot)) this.resolve(snapshot);
      const nativeTexture = snapshot => targetInputs?.owns(snapshot) ? targetInputs.nativeTexture(snapshot)
        : depthInputs?.owns(snapshot) ? depthInputs.nativeTexture(snapshot) : sourcePool().nativeTexture(snapshot.record.texture);
      return this.withDispatch(snapshots, () => {
        const copy = nativeDestination => {
          const result = run(nativeTexture(source), nativeDestination);
          this.validateDispatch(snapshots); return result;
        };
        if (leases.has(destination)) return this.writeCopyDestination(destination, copy);
        if (depthInputs?.owns(destination)) return depthInputs.writeTexture(destination, copy);
        // Target dispatches already capture native validation and completion.
        return copy(nativeTexture(destination));
      });
    },
    withNativeEffectTextures(textures, run) {
      live();
      if (!Array.isArray(textures) || textures.length > 64 || typeof run !== 'function' ||
          textures.some(texture => !isDetachedColor(texture) || nativeRetirements.has(texture)))
        fail('SOURCE', 'Expected detached source effect textures and a synchronous update');
      for (const texture of textures) nativeRetirements.add(texture);
      try {
        const result = run();
        if (result?.then) fail('ASYNC_USE', 'Native effect texture scopes cannot cross an await');
        return result;
      } finally { for (const texture of textures) nativeRetirements.delete(texture); }
    },
    // Only GPU-authored storage can share compute-before-parent residency.
    // CPU uploads, render targets and framebuffer histories keep their existing
    // ordering boundaries; an ordinary sampled lease never acquires this proof.
    storageIdentityOf(texture) { live(); return texture?.isStorageTexture === true ? storage.identityOf(texture) : null; },
    capturedStorageIdentity(snapshot) { live(); return storage.capturedIdentity(snapshot); },
    /** Retained synchronous GPU bakers own an accepted input independently of
     * later source disposal. Ordinary leases keep their existing invalidation
     * rules; this read shares the same captured payload and native residency. */
    captureDetachedBinding(texture, {webglVersioning = false} = {}) {
      live();
      const binding = {texture, isSampledTexture: true};
      if (isStorage(binding) || isTarget(binding) || isFramebuffer(binding) || isDetachedDepth(binding))
        fail('SOURCE', 'Detached reads require ordinary sampled textures');
      const captured = webglVersioning ? captureWebGL(texture) : captureBinding(binding);
      try {
        if (records.size >= maxTextures) fail('BUDGET', 'Detached texture reads exceed maxTextures');
        const accepted = captured.record;
        if (accepted.privateDestination) fail('SOURCE', 'Detached baking of copied sampled storage requires a GPU input target');
        const privateTexture = privateDescriptor(accepted.texture), callback = texture.onUpdate;
        // A shared Source refresh can borrow another alias's descriptor while
        // retaining this Texture's version gate. Detached bindings must carry
        // that accepted gate too, not the uploading sibling's version number.
        privateTexture.version = accepted.version;
        privateTexture.source = accepted.texture.source; privateTexture.mipmaps = accepted.texture.mipmaps;
        // Freeze this accepted upload's callback without changing the ordinary
        // descriptor used by later versions. Both descriptors share one pool.
        privateTexture.onUpdate = () => accepted.acknowledge(callback);
        const record = {...accepted, texture: privateTexture, original: Object.freeze({}), detached: true, refs: 1, binding: null};
        retainPixels(record.source, record.pixels); addRecord(record);
        const lease = {record, layout: captured.layout, sampler: false, released: false};
        leases.add(lease); return lease;
      } finally { releaseLease(captured); }
    },
    capturedTexture(snapshot) {
      live();
      if (!leases.has(snapshot) || !snapshot.record.detached) fail('SOURCE', 'Expected a detached sampled read');
      validate(snapshot); return snapshot.record.texture;
    },
    capturedBinding(snapshot) {
      live();
      if (!leases.has(snapshot) || !snapshot.record.detached) fail('SOURCE', 'Expected a detached sampled read');
      this.resolve(snapshot); return snapshot.record.binding;
    },
    /** Ordinary WebGL consumers of a previously baked input keep its current
     * shared upload history. Pending decoded-image copies are preparation
     * tokens only; the scene's existing asynchronous boundary waits for them. */
    webglBinding(texture) {
      live();
      const captured = captureWebGL(texture), record = captured.record;
      let pending = null;
      try {
        pending = this.preparation([captured]);
        if (pending) {
          const shape = sourcePool().inspect(record.texture, {initialize: true});
          pending.then(() => releaseLease(captured), () => releaseLease(captured));
          return {view: record.texture, sampler: record.texture, samplerDescriptor: shape.sampler,
            sampleType: shape.sampleType, viewDimension: shape.viewDimension,
            version: record.version, sourceVersion: record.sourceVersion, webglVersioned: true, ready: pending};
        }
        this.resolve(captured);
        return {...record.binding, version: record.version, webglVersioned: true};
      } finally { if (!pending) releaseLease(captured); }
    },
    isCopyDestination: texture => copyDestinations.has(texture),
    sameTexture(first, second) {
      validate(first); validate(second);
      if (first.record.nativeAllocation === 'external' || second.record.nativeAllocation === 'external')
        return first.record.nativeAllocation === 'external' && second.record.nativeAllocation === 'external' &&
          first.record.texture.sourceTexture === second.record.texture.sourceTexture;
      return first.record.texture.source === second.record.texture.source && first.record.key === second.record.key;
    },
    validateCopyAllocations(snapshots) {
      live();
      const textures = new Set();
      for (const snapshot of snapshots) {
        validate(snapshot);
        for (let record = snapshot.record; record; record = record.copyBase) {
          if (!record.alive) fail('STALE', 'Sampled copy seed was disposed');
          textures.add(record.texture);
        }
      }
      sourcePool().validatePreparation([...textures]);
    },
    copyTextures(source, destination, run) {
      live(); validate(source); validate(destination);
      if (!(destination.record.privateDestination || destination.externalDestination) || typeof run !== 'function')
        fail('COPY', 'Expected an owned ordinary sampled destination');
      // Resolve both uploads before borrowing: onUpdate callbacks must not run
      // inside the GPU write's validation scopes or another texture borrow.
      this.resolve(source);
      return this.writeCopyDestination(destination, nativeDestination => {
        validate(source);
        const result = run(sourcePool().nativeTexture(source.record.texture), nativeDestination);
        validate(source); return result;
      });
    },
    /** A raw producer can write the SAME residency used by material, compute
     * and bundle reads. Its owner keeps the native source and validation; this
     * pool owns destination initialization, detachment and all later pixels. */
    writeCopyDestination(destination, run, {validation: sourceValidation} = {}) {
      live(); validate(destination);
      if (!(destination.record.privateDestination || destination.externalDestination) || typeof run !== 'function')
        fail('COPY', 'Expected an owned ordinary sampled destination');
      if (resolving) fail('REENTRY', 'Cannot write during another native texture operation');
      this.resolve(destination);
      // Snapshot issued upload validation before entering the write scope. No
      // per-copy completion fence, and no dependency on this write's own scope.
      const validation = sourceValidation ? Promise.all([sourcePool().validation, sourceValidation]) : sourcePool().validation;
      validation.catch(() => {});
      resolving = true;
      try {
        return sourcePool().writeTexture(destination.record.texture, nativeDestination => {
          validate(destination);
          const result = run(nativeDestination);
          live(); validate(destination); return result;
        }, {validation, generateMipmaps: destination.generateMipmaps});
      } finally { resolving = false; if (poolDirty) syncPool(); }
    },
    // A read does not call updateTexture. Lease the last accepted version even
    // when the caller has since replaced its image or requested a new upload.
    captureReadback(texture) {
      live();
      if (texture?.isStorageTexture) return storage.captureReadback(texture);
      if (texture?.isFramebufferTexture && framebufferInputs)
        return framebufferInputs.captureReadback(texture);
      const record = current.get(texture);
      if (!record?.alive) fail('STALE', 'Texture has no accepted GPU version');
      const snapshot = {record, sampler: false, released: false};
      record.refs++; leases.add(snapshot);
      try {
        return {shape: api.copyShape(snapshot), release: () => releaseLease(snapshot),
          validation: () => sourcePool().validation,
          withTexture(run) {
            if (!record.binding) fail('STALE', 'Texture has no submitted allocation');
            return api.withTexture(snapshot, run);
          }};
      } catch (error) { releaseLease(snapshot); throw error; }
    },
    /** Metadata and a synchronous native borrow for source-shaped copies.
     * These use the SAME immutable upload history as material/compute reads.
     * Never expose the caller's mutable CPU image as the queued copy source. */
    copyShape(snapshot, {destination = false} = {}) {
      live();
      if (!leases.has(snapshot) || snapshot.sampler)
        fail('BINDING', 'Texture copies require an owned sampled-texture lease');
      validate(snapshot);
      const shape = sourcePool().inspect(snapshot.record.texture);
      if (shape.sampleType === 'depth') fail('COPY', 'External depth imports do not use color-copy subresource rules');
      if (shape.externalTexture && (shape.externalTexture.usage & (destination ? 2 : 1)) === 0)
        fail('COPY', `External texture ${destination ? 'destinations' : 'sources'} require native ${destination ? 'COPY_DST' : 'COPY_SRC'} usage`);
      return Object.freeze({width: shape.width, height: shape.height, depth: shape.layers,
        mipLevelCount: shape.levels, format: shape.format,
        ...(shape.compressed ? {blockWidth: shape.blockWidth, blockHeight: shape.blockHeight} : {}),
        viewDimension: shape.cube ? '2d-array' : shape.viewDimension});
    },
    withTexture(snapshot, run) {
      live();
      if (!leases.has(snapshot) || snapshot.sampler || typeof run !== 'function')
        fail('BINDING', 'Expected an owned sampled-texture lease and synchronous copy callback');
      if (resolving) fail('REENTRY', 'Cannot borrow a texture during another native texture operation');
      this.resolve(snapshot);
      resolving = true;
      try {
        const result = run(sourcePool().nativeTexture(snapshot.record.texture));
        if (result?.then) {
          Promise.resolve(result).catch(() => {});
          fail('ASYNC_USE', 'Native texture borrows cannot cross an await');
        }
        live(); validate(snapshot);
        return result;
      } finally { resolving = false; if (poolDirty) syncPool(); }
    },
    prepareFramebuffer(texture, type, options) {
      live();
      if (!isDetachedDepth({texture})) return framebuffers().prepareFramebuffer(texture, type, options);
    },
    framebufferBinding(texture, options) { live(); return framebuffers().binding(texture, options); },
    captureFramebufferTransfer(texture, type, generateMipmaps) {
      live(); return framebuffers().captureTransfer(texture, type, generateMipmaps);
    },
    captureFramebufferBindings() { live(); return framebufferInputs?.captureProgramBindings() ?? null; },
    captureFramebuffer(texture, options) {
      live(); return (isDetachedDepth({texture}) ? depths() : framebuffers()).captureFramebuffer(texture, options);
    },
    encodeFramebufferCopy(snapshot, encoder, source, depthSource = null, layer = 0) {
      live();
      return depthInputs?.owns(snapshot) ? depthInputs.encodeFramebufferCopy(snapshot, encoder,
        typeof depthSource === 'function' ? depthSource() : depthSource)
        : framebuffers().encodeFramebufferCopy(snapshot, encoder, source, layer);
    },
    retainSceneReads(snapshots) { pendingScenes.add(snapshots); },
    releaseSceneReads(snapshots) {
      if (!pendingScenes.delete(snapshots) || !retiringReads.size) return;
      let changed = false;
      for (const lease of snapshots) {
        if (!leases.has(lease)) continue;
        const reads = retiringReads.get(lease.record), count = reads?.get(lease);
        if (!count) continue;
        if (count > 1) reads.set(lease, count - 1);
        else reads.delete(lease);
        if (!reads.size) { retire(lease.record); changed = true; }
      }
      if (changed) syncPool();
    },
    preparation(snapshots, allowTargetWait = false) {
      const pending = new Set();
      for (const snapshot of snapshots) if (leases.has(snapshot)) {
        validate(snapshot);
        const pixels = snapshot.record.pixels;
        if (pixels.readyState === 'failed') throw pixels.readyError;
        if (pixels.readyState === 'pending') pending.add(pixels.ready);
      }
      if (allowTargetWait) {
        const capacity = targetInputs?.preparation(snapshots);
        if (capacity) pending.add(capacity);
      }
      if (!pending.size) return null;
      const ready = Promise.all(pending).then(() => {});
      // FIFO admission can fail, or an earlier operation can keep this request
      // waiting after a bitmap rejects. Observe it now without swallowing the
      // failure returned to the eventual submission.
      ready.catch(() => {});
      return ready;
    },
    // Public compute validates the whole request and reserves its FIFO slot
    // inside this synchronous transaction. Rejected requests must not become
    // the baseline for a later partial upload. Existing versions remain charged
    // until commit/rollback; no temporary copy is exempt from the byte budget.
    captureDispatch(run) {
      live();
      if (captureState || resolving) fail('REENTRY', 'Cannot nest a compute texture capture transaction');
      if (typeof run !== 'function') fail('OPTIONS', 'Expected a synchronous capture callback');
      const before = {records};
      captureState = before;
      try {
        const result = run();
        if (result?.then) {
          Promise.resolve(result).catch(() => {});
          fail('ASYNC_USE', 'Compute texture capture cannot cross an await');
        }
        if (before.samplers) for (const [identity, history] of before.samplers) samplerHistories.set(identity, history);
        return result;
      } catch (error) {
        if (!before.current) throw error;
        // Admission is reversible; a completed native upload is not. In
        // particular onUpdate may throw AFTER the pool acknowledges its source.
        // Preserve those versions without replaying callbacks on a later retry.
        const uploaded = [...before.uploaded].filter(record => record.alive && !record.detached);
        current.clear();
        for (const [original, record] of before.current) if (record.alive && !record.detached) current.set(original, record);
        for (const record of uploaded) current.set(record.original, record);
        for (const record of records) if (!before.records.has(record) && !before.uploaded.has(record)) retire(record);
        for (const texture of before.copyDestinations)
          if (current.get(texture)?.privateDestination !== true) copyDestinations.delete(texture);
        for (const [source, group] of histories) for (const pixels of group.values()) releasePixels(source, pixels);
        histories.clear();
        for (const [source, group] of before.histories) for (const [key, pixels] of group)
          if ([...records].some(record => !record.privateDestination && record.source === source && record.key === key)) setHistory(source, key, pixels);
        for (const record of uploaded) if (sharesHistory(record)) setHistory(record.source, record.key, record.pixels);
        throw error;
      } finally {
        captureState = null;
        // A draw can also release the final lease of a superseded version.
        let changed = !!before.current;
        for (const record of records) if (record.refs === 0 && current.get(record.original) !== record) {
          retire(record); changed = true;
        }
        if (before.histories) for (const [source, group] of before.histories)
          for (const pixels of group.values()) releasePixels(source, pixels);
        if (changed) { pruneHistories(); syncPool(); }
      }
    },
    sampleData(texture) {
      if (isTarget({texture})) return targets().sampleData(texture);
      if (isFramebuffer({texture})) return framebuffers().sampleData(texture);
      if (isDetachedDepth({texture})) return depths().sampleData(texture);
      layoutOf({texture, isSampledTexture: true});
      return {samples: 1, primarySamples: 1, isMSAA: false};
    },
    withDispatch(snapshots, run, targetRead) {
      live();
      const useDepth = () => depthInputs ? depthInputs.withDispatch(snapshots.filter(s => depthInputs.owns(s)), run) : run();
      const submit = () => framebufferInputs ? framebufferInputs.withDispatch(snapshots.filter(s => framebufferInputs.owns(s)), useDepth) : useDepth();
      return targetInputs ? targetInputs.withDispatch(snapshots.filter(s => targetInputs.owns(s)), submit, targetRead) : submit();
    },
    layout(snapshot) { live(); if (targetInputs?.owns(snapshot)) return targetInputs.layout(snapshot);
      if (framebufferInputs?.owns(snapshot)) return framebufferInputs.layout(snapshot);
      if (depthInputs?.owns(snapshot)) return depthInputs.layout(snapshot);
      return leases.has(snapshot) ? snapshot.layout : storage.layout(snapshot); },
    validateDispatch(snapshots) {
      live();
      const owned = [];
      let targets;
      for (const snapshot of snapshots) {
        if (targetInputs?.owns(snapshot)) {
          (targets ??= []).push(snapshot);
          continue;
        }
        if (targets?.length) { targetInputs.validateDispatch(targets); targets.length = 0; }
        if (leases.has(snapshot)) validate(snapshot);
        else if (framebufferInputs?.owns(snapshot)) framebufferInputs.validateDispatch([snapshot]);
        else if (depthInputs?.owns(snapshot)) depthInputs.validateDispatch([snapshot]);
        else owned.push(snapshot);
      }
      if (targets?.length) targetInputs.validateDispatch(targets);
      storage.validateDispatch(owned);
    },
    resolve(snapshot) {
      live();
      if (targetInputs?.owns(snapshot)) return targetInputs.resolve(snapshot);
      if (framebufferInputs?.owns(snapshot)) return framebufferInputs.resolve(snapshot);
      if (depthInputs?.owns(snapshot)) return depthInputs.resolve(snapshot);
      if (!leases.has(snapshot)) return storage.resolve(snapshot);
      validate(snapshot);
      if (snapshot.record.pixels.readyState === 'failed') throw snapshot.record.pixels.readyError;
      if (snapshot.record.pixels.readyState === 'pending') fail('NOT_READY', 'Captured image is still preparing');
      if (resolving) fail('REENTRY', 'Cannot resolve compute textures from an upload callback');
      const record = snapshot.record;
      if (!record.binding) {
        if (record.copyBase) {
          const base = record.copyBase;
          // The seed is an accepted earlier version, not another observation
          // of the mutable source image. Resolve recursively in FIFO order.
          if (!base.alive) fail('STALE', 'Sampled copy seed was disposed');
          const seed = {record: base, layout: snapshot.layout, sampler: false, released: false};
          leases.add(seed);
          try { this.resolve(seed); } finally { leases.delete(seed); }
        }
        resolving = true;
        try {
          sourcePool().prepare([record.texture], record.copyBase
            ? {copyFrom: record.copyBase.texture, copyOnly: record.copyOnly === true || !!record.writtenLayers,
              writtenLayers: record.writtenLayers, element: record.element}
            : record.element ? {element: record.element} : undefined);
          // The pool skips a redundant write for identical immutable bytes.
          // r186 still acknowledges each Texture's own upload request once.
          if (record.nativeUpload && !record.uploaded && record.pixels.uploaded && !record.copyOnly)
            record.texture.onUpdate();
          validate(snapshot);
          // The upload callback precedes the first source Info entry. Old
          // scene leases may still resolve after dispose, outside that lifetime.
          if (info && !record.detached && current.has(record.original))
            info._trackTexture(record.original, watches.get(record.original), record.infoSize);
          record.binding = sourcePool().binding(record.texture);
          // A later detached descriptor can retain this accepted image before
          // it has native residency of its own. Keep one prepared descriptor
          // with the shared pixels so retiring the first use cannot destroy
          // and re-upload an image still owned by another queued/read-only use.
          if (record.detached) record.pixels.detachedTexture ??= record.texture;
          if (record.writtenLayers) record.writtenLayers = null;
          releaseCopyBase(record);
        } finally { resolving = false; if (poolDirty) syncPool(); }
      }
      return snapshot.sampler ? snapshot.samplerDescriptor ? sourcePool().sampler(snapshot.samplerDescriptor)
        : record.binding.sampler : record.binding.view;
    },
    resolveForCompute(snapshot) {
      live();
      if (leases.has(snapshot) || targetInputs?.owns(snapshot) || framebufferInputs?.owns(snapshot) || depthInputs?.owns(snapshot))
        return this.resolve(snapshot);
      return storage.resolveForCompute(snapshot);
    },
    written(snapshots) { live(); storage.written(snapshots.filter(snapshot => !leases.has(snapshot) && !targetInputs?.owns(snapshot) && !framebufferInputs?.owns(snapshot) && !depthInputs?.owns(snapshot))); },
    release(snapshot) {
      if (targetInputs?.owns(snapshot)) { targetInputs.release(snapshot); return; }
      if (framebufferInputs?.owns(snapshot)) { framebufferInputs.release(snapshot); return; }
      if (depthInputs?.owns(snapshot)) { depthInputs.release(snapshot); return; }
      if (!leases.has(snapshot) || snapshot.released) return;
      releaseLease(snapshot);
    },
    async validationSnapshot(snapshots) {
      live();
      const targets = [], framebuffers = [];
      for (const snapshot of snapshots) {
        if (targetInputs?.owns(snapshot)) targets.push(snapshot);
        else if (framebufferInputs?.owns(snapshot)) framebuffers.push(snapshot);
      }
      // Capture only validation already issued. Retirement and submitted-work
      // fences belong to whenIdle(), not asynchronous shader compilation.
      await Promise.all([storage.validation, pool?.validation,
        targets.length ? targetInputs.validationSnapshot(targets) : null,
        framebuffers.length ? framebufferInputs.validationSnapshot(framebuffers) : null,
        depthInputs?.validationSnapshot()]);
      live();
    },
    async whenIdle(fence) {
      live();
      await Promise.all([storage.whenIdle(fence), pool?.whenIdle(fence), targetInputs?.whenIdle(),
        framebufferInputs?.whenIdle(fence), depthInputs?.whenIdle()]);
      live();
    },
    get diagnostics() { return {textures: current.size, versions: records.size, snapshotBytes,
      ...(framebufferInputs ? {framebuffers: framebufferInputs.diagnostics} : {}),
      ...(depthInputs ? {depth: depthInputs.diagnostics} : {})}; },
    dispose() {
      if (disposed) return;
      disposed = true;
      releaseLoss?.();
      pendingScenes.clear();
      htmlTextures.clear();
      for (const [original, listener] of watches) {
        info?._releaseTexture(original, listener);
        original.removeEventListener('dispose', listener);
      }
      watches.clear();
      for (const record of records) retire(record);
      current.clear(); syncPool(); targetInputs?.dispose(); framebufferInputs?.dispose(); depthInputs?.dispose();
    },
  };
  // The upload pool cannot retire CPU images still waiting for their first
  // upload. They also belong to this device, even after the last draw lets go.
  const releaseLoss = lost?.then ? subscribeGpuDeviceLoss(lost, api.dispose, api.dispose) : null;
  return api;
}
