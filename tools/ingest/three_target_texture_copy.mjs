/** Connect source RenderTarget color and GPU-authored storage without a CPU
 * image, UV replica, sampler, conversion shader or additional texture owner.
 * The renderer facade schedules the captured request in its ordinary FIFO.
 */
import {ThreeStorageCopyError, inspectStorageTextureCopy} from './three_texture_copy_plan.mjs';
import {inspectGpuTargetCopy} from './gpu_target_transfer.mjs';
import {captureTextureCopy} from './three_texture_copy_lifetime.mjs';
const fail = (code, message) => { throw new ThreeStorageCopyError(code, message); };

// r186 regenerates only after level-zero copies. A target that filters
// implicitly on sampling would overwrite an explicit higher-level write.
export function checkTargetCopyLevel(level, mipLevelCount, generateMipmaps, explicitMipmaps) {
  if (!Number.isSafeInteger(level) || level < 0 || level >= mipLevelCount)
    fail('LEVEL', 'Copy mip level is not allocated');
  if (level !== 0 && generateMipmaps !== false && !(explicitMipmaps && generateMipmaps === true))
    fail('LEVEL', 'A higher mip requires a known, explicit generation policy');
}

export function captureTargetColor(renderer, texture, retain) {
  const targets = renderer._targets, device = renderer._device;
  const target = targets.getTextureTarget(texture);
  if (!texture?.isRenderTargetTexture || texture.isDepthTexture || !target)
    fail('SOURCE', 'Expected target-owned color');
  let entry = targets.capture(target), colorIndex = entry.shape.textures.indexOf(texture);
  if (colorIndex < 0 && entry.historyGroup)
    ({entry, colorIndex} = targets.captureNativeTexture(texture, {sampled: false}));
  if (colorIndex < 0) fail('STALE', 'Color texture no longer belongs to its render target');
  retain(entry);
  // Both renderer routes capture MRT copy generation independently of the
  // initialized allocation; WebGL may grow this color after the base write.
  const explicitMipmaps = entry.shape.textures.length > 1 || !renderer._shaderEncodedOutput &&
    (entry.shape.cube || entry.historyGroup || !entry.shape.array && !entry.shape.volume);
  // A raw copy addresses cube faces as native array layers. Never introduce
  // a cube sampler, source-face permutation, CPU upload or UV-flipped replica.
  const shape = {...entry.shape.colors[colorIndex], depth: entry.shape.layers ?? 1,
    viewDimension: entry.shape.cube ? '2d-array' : entry.shape.viewDimension,
    // CubeCamera, MRT and native 2D colors can change this flag while retaining
    // their allocation. Capture this call's policy independently of its mips.
    ...(entry.shape.cube || explicitMipmaps
      ? {generateMipmaps: texture.generateMipmaps} : {})};
  const source = Object.freeze({entry, texture, device, depth: false, colorIndex});
  return {entry, shape, source, explicitMipmaps,
    check() {
      targets.assertCurrent(entry);
      if (entry.shape.textures[colorIndex] !== texture) fail('STALE', 'Captured color texture was replaced');
    },
    preflight() {
      targets.validateNativeTextures([source]);
      const volume = shape.viewDimension === '3d';
      const limit = device.limits?.[volume ? 'maxTextureDimension3D' : 'maxTextureDimension2D'];
      if (!Number.isSafeInteger(limit) || shape.width > limit || shape.height > limit || volume && shape.depth > limit)
        fail('LIMIT', 'Target exceeds the device texture dimension limit');
      // Check the whole allocation, not only the selected mip's copied region.
      // A volume's color is 3D, but its independently owned depth is 2D/array.
      const hasDepth = entry.shape.depthFormat != null;
      if (volume && hasDepth) {
        const depthLimit = device.limits?.maxTextureDimension2D;
        if (!Number.isSafeInteger(depthLimit) || shape.width > depthLimit || shape.height > depthLimit)
          fail('LIMIT', 'Target depth exceeds the device 2D texture dimension limit');
      }
      const array = shape.viewDimension === '2d-array';
      if (array || hasDepth && entry.shape.depthArray) {
        const layerLimit = device.limits?.maxTextureArrayLayers;
        const layers = Math.max(array ? shape.depth : 1, hasDepth ? entry.shape.depthLayers ?? 1 : 1);
        if (!Number.isSafeInteger(layerLimit) || layers > layerLimit)
          fail('LIMIT', 'Target exceeds the device texture array layer limit');
      }
    }};
}
function checkRenderer(renderer, device) {
  if (renderer._disposed) fail('DISPOSED', 'Renderer is disposed');
  if (renderer._device !== device) fail('DEVICE', 'Texture copies cannot migrate between devices');
}

export function captureTargetToStorageCopy(renderer, texture, destinationTexture,
  region = null, position = null, sourceLevel = 0, destinationLevel = 0) {
  const targets = renderer._targets, storage = renderer._storageTextures, device = renderer._device;
  if (!targets || !storage || !device) fail('DEVICE', 'Initialize the renderer and its texture owners before copying');
  return captureTextureCopy(renderer, retain => {
    if (!destinationTexture?.isStorageTexture) fail('SOURCE', 'Expected a storage texture destination');
    const source = captureTargetColor(renderer, texture, retain), destination = storage.capture(destinationTexture);
    const plan = inspectStorageTextureCopy(source.shape, destination.shape, region, position, sourceLevel, destinationLevel);
    const write = plan.empty ? null : storage.captureBinding({texture: destinationTexture,
      isSampledTexture: true, store: true, access: 'writeOnly', mipLevel: destinationLevel});
    return {empty: plan.empty, issue() {
      checkRenderer(renderer, device); source.check(); storage.assertCurrent(destination);
      if (plan.empty) return false;
      // Check both budgets and device extents before allocating either side.
      source.preflight(); storage.validateAllocations([destination]);
      targets.withNativeTexture(source.source, nativeSource => storage.withTexture(destination, nativeDestination => {
        const encoder = device.createCommandEncoder({label: 'f3d-target-to-storage-copy'});
        encoder.copyTextureToTexture({texture: nativeSource, mipLevel: plan.sourceLevel, origin: plan.sourceOrigin},
          {texture: nativeDestination, mipLevel: plan.destinationLevel, origin: plan.destinationOrigin}, plan.size);
        const commands = encoder.finish();
        source.check(); storage.assertCurrent(destination); checkRenderer(renderer, device);
        device.queue.submit([commands]);
      }, write, {validation: Promise.all([source.entry.validation, source.entry.storage.validation])}));
      return true;
    }};
  });
}

/** Copy storage mips, array layers or volume slices into an allocated target mip.
 * The selected color must be single-sample; its native allocation stays shared.
 * Keep GPU contents at the submission point, while the source-shaped box,
 * destination position, formats and attachment identities are captured now.
 */
export function captureStorageToTargetCopy(renderer, texture, destinationTexture,
  region = null, position = null, sourceLevel = 0, destinationLevel = 0) {
  const targets = renderer._targets, storage = renderer._storageTextures, device = renderer._device;
  if (!targets || !storage || !device) fail('DEVICE', 'Initialize the renderer and its texture owners before copying');
  return captureTextureCopy(renderer, retain => {
    if (!texture?.isStorageTexture) fail('SOURCE', 'Expected a storage texture source');
    const destination = captureTargetColor(renderer, destinationTexture, retain);
    if (destination.entry.shape.sampleCount !== 1) fail('SAMPLES', 'Storage copies require a single-sample target destination');
    checkTargetCopyLevel(destinationLevel, destination.shape.mipLevelCount, destination.shape.generateMipmaps, destination.explicitMipmaps);
    const source = storage.capture(texture);
    const plan = inspectStorageTextureCopy(source.shape, destination.shape, region, position, sourceLevel, destinationLevel);
    return {empty: plan.empty, issue() {
      checkRenderer(renderer, device); destination.check(); storage.assertCurrent(source);
      if (plan.empty) return false;
      destination.preflight(); storage.validateAllocations([source]);
      // Snapshot source validation after its borrow closes, before a later
      // reverse copy can make the producer depend on this destination again.
      let resolve, reject;
      const validation = new Promise((yes, no) => { resolve = yes; reject = no; });
      validation.catch(() => {});
      try {
        storage.withTexture(source, nativeSource => targets.withNativeColorDestination(destination.source, nativeDestination => {
          const encoder = device.createCommandEncoder({label: 'f3d-storage-to-target-copy'});
          encoder.copyTextureToTexture({texture: nativeSource, mipLevel: plan.sourceLevel, origin: plan.sourceOrigin},
            {texture: nativeDestination, mipLevel: plan.destinationLevel, origin: plan.destinationOrigin}, plan.size);
          const commands = encoder.finish();
          destination.check(); storage.assertCurrent(source); checkRenderer(renderer, device);
          device.queue.submit([commands]);
        }, {validation, generateMipmaps: destination.explicitMipmaps &&
          destinationLevel === 0 && destination.shape.generateMipmaps === true}));
        resolve(storage.validation);
        return true;
      } catch (error) { reject(error); throw error; }
    }};
  });
}

/** Source-shaped cube/array/volume color copies through existing target owners.
 * Shared owners, non-cube destinations and authored cube mips copy one native
 * range. Distinct cube level-zero writes retain the face-aware path. Every
 * range has one FIFO slot; self-copies require disjoint mip/layer subresources.
 */
export function captureTargetColorCopy(renderer, texture, destinationTexture,
  region = null, position = null, sourceLevel = 0, destinationLevel = 0) {
  const targets = renderer._targets, device = renderer._device;
  if (!targets || !device) fail('DEVICE', 'Initialize the renderer and its target owner before copying');
  return captureTextureCopy(renderer, retain => {
    const source = captureTargetColor(renderer, texture, retain), destination = captureTargetColor(renderer, destinationTexture, retain);
    const sameOwner = source.entry === destination.entry ||
      !!source.entry.historyGroup && source.entry.historyGroup === destination.entry.historyGroup;
    checkTargetCopyLevel(destinationLevel, destination.shape.mipLevelCount, destination.shape.generateMipmaps, destination.explicitMipmaps);
    if (destination.entry.shape.sampleCount !== 1) fail('SAMPLES', 'Target color copies require a single-sample destination');
    // Native copies preserve bits across sRGB view-compatible formats. The
    // target transfer planner below still validates the original formats.
    const compatible = shape => ({...shape, format: shape.format.replace(/-srgb$/, '')});
    const plan = inspectStorageTextureCopy(compatible(source.shape), compatible(destination.shape),
      region, position, sourceLevel, destinationLevel, sameOwner && texture === destinationTexture);
    const [sourceX, sourceY, sourceFace] = plan.sourceOrigin, [x, y, face] = plan.destinationOrigin;
    const [width, height, count] = plan.size;
    const base = Object.freeze({sourceX, sourceY, x, y, width, height, sourceMipLevel: sourceLevel,
      sourceColorIndex: source.source.colorIndex, colorIndex: destination.source.colorIndex, flipY: false});
    const step = index => ({...base, sourceFace: sourceFace + index, face: face + index});
    // Check the complete contiguous range without building a per-layer request
    // list. Reuse the raw transfer format/byte-budget checks in destination-mip
    // coordinates, without changing the actual allocation or owner metadata.
    const divisor = 2 ** destinationLevel, destinationShape = destination.entry.shape;
    const mipShape = destinationLevel === 0 ? destinationShape : {...destinationShape,
      width: Math.max(1, Math.floor(destinationShape.width / divisor)),
      height: Math.max(1, Math.floor(destinationShape.height / divisor)),
      layers: destinationShape.volume ? Math.max(1, Math.floor(destinationShape.layers / divisor)) : destinationShape.layers};
    if (!plan.empty) {
      inspectGpuTargetCopy(source.entry.shape, mipShape, {...step(0), depthOrArrayLayers: count});
    }
    return {empty: plan.empty, issue() {
      checkRenderer(renderer, device); source.check(); destination.check();
      if (plan.empty) return false;
      source.preflight(); destination.preflight();
      // Admit the combined allocation, not two individually affordable owners.
      // No layer may be written before all destination extents/budgets pass.
      targets.validateNativeTextures([source.source, destination.source]);
      if (sameOwner) {
        // A single owner submits both selected images under one native lock.
        // Joining a deferred destination dependency back to this same source
        // would create a validation cycle; copyColor already owns both checks.
        return targets.copyColor(source.entry, destination.entry, {...step(0), depthOrArrayLayers: count,
          destinationMipLevel: destinationLevel},
          {generateMipmaps: destinationLevel === 0 && destination.shape.generateMipmaps === true});
      }
      if (!destination.entry.shape.cube || destinationLevel !== 0) {
        // One native copy covers every contiguous layer/slice. The destination
        // borrow marks the same level-zero mip chain and sampling replica dirty
        // as copyColor, without one submission/source borrow per array layer.
        // A write above level zero leaves the other allocated levels intact.
        let resolve, reject;
        const validation = new Promise((yes, no) => { resolve = yes; reject = no; });
        validation.catch(() => {});
        try {
          targets.withNativeTexture(source.source, nativeSource =>
            targets.withNativeColorDestination(destination.source, nativeDestination => {
              const encoder = device.createCommandEncoder({label: 'f3d-target-color-range-copy'});
              encoder.copyTextureToTexture({texture: nativeSource, mipLevel: plan.sourceLevel, origin: plan.sourceOrigin},
                {texture: nativeDestination, mipLevel: plan.destinationLevel, origin: plan.destinationOrigin}, plan.size);
              const commands = encoder.finish();
              checkRenderer(renderer, device); source.check(); destination.check();
              device.queue.submit([commands]);
            }, {validation, generateMipmaps: destination.explicitMipmaps &&
              destinationLevel === 0 && destination.shape.generateMipmaps === true}));
          // Snapshot after the source borrow (including generated source mips),
          // before a subsequent reverse copy can depend on this destination.
          resolve(Promise.all([source.entry.validation, source.entry.storage.validation]));
          return true;
        } catch (error) { reject(error); throw error; }
      }
      for (let index = 0; index < count; index++) {
        checkRenderer(renderer, device); source.check(); destination.check();
        // One public base write refreshes the whole cube once, after the last face.
        targets.copyColor(source.entry, destination.entry, step(index),
          {generateMipmaps: index + 1 === count && destination.explicitMipmaps && destination.shape.generateMipmaps === true});
      }
      return true;
    }};
  });
}
