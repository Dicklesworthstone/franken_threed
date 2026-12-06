/** Raw native depth copies across the existing external, detached and target
 * owners. No shader conversion, temporary image, CPU pixels or separate queue. */
import {ThreeStorageCopyError, inspectStorageTextureCopy} from './three_texture_copy_plan.mjs';

const fail = (code, message) => { throw new ThreeStorageCopyError(code, message); };

export function captureDepthTextureCopy(renderer, source, destination, region = null, position = null,
  sourceLevel = 0, destinationLevel = 0) {
  const device = renderer._device, inputs = renderer._getSampledTextureInputs();
  if (!device || source?.isDepthTexture !== true || destination?.isDepthTexture !== true)
    fail('SOURCE', 'Native depth copies require two depth textures and the initialized renderer device');
  if (sourceLevel !== 0 || destinationLevel !== 0)
    fail('LEVEL', 'Native depth copies require mip level zero');
  if (destination.generateMipmaps !== false)
    fail('MIP', 'Native depth copy destinations cannot generate color mipmaps');
  const snapshots = [], textures = [...new Set([source, destination])], controller = new AbortController();
  let released = false;
  const disposed = () => controller.abort(new ThreeStorageCopyError('STALE', 'A captured depth copy endpoint was disposed'));
  const release = () => {
    if (released) return;
    released = true;
    for (const texture of textures) texture.removeEventListener('dispose', disposed);
    let failure;
    for (const snapshot of snapshots.splice(0)) {
      try { inputs.release(snapshot); } catch (error) { failure ??= error; }
    }
    if (failure) throw failure;
  };
  const check = () => {
    if (released || renderer._disposed || controller.signal.aborted) fail('STALE', 'Depth copy was released before submission');
    if (renderer._device !== device) fail('DEVICE', 'Native depth copies cannot migrate between devices');
    inputs.validateDispatch(snapshots);
  };
  try {
    return inputs.captureDispatch(() => {
      const read = inputs.captureDepthCopy(source); snapshots.push(read);
      const write = inputs.captureDepthCopy(destination, {destination: true}); snapshots.push(write);
      const from = inputs.depthCopyShape(read), to = inputs.depthCopyShape(write, {destination: true});
      for (const shape of [from, to]) if (shape.viewDimension !== '2d' || shape.depth !== 1 || shape.sampleCount !== 1)
        fail('SHAPE', 'Native depth copies currently require single-sample, single-layer 2D images');
      // Pinned WebGPUBackend reads public image dimensions even with a box.
      // Capture after target preparation has established its depth dimensions.
      const width = source.image.width, height = source.image.height;
      const sourceRegion = region ?? {isBox2: true, min: {x: 0, y: 0}, max: {x: width, y: height}};
      const plan = inspectStorageTextureCopy(from, to, sourceRegion, position, 0, 0, source === destination);
      // WebGPU requires depth/stencil copies to cover both whole subresources
      // and include all native aspects. A shader rectangle copy is a different
      // explicit API; it must not silently replace this bit-preserving command.
      if (plan.sourceOrigin.some(value => value !== 0) || plan.destinationOrigin.some(value => value !== 0) ||
          plan.size[0] !== from.width || plan.size[0] !== to.width ||
          plan.size[1] !== from.height || plan.size[1] !== to.height || plan.size[2] !== 1)
        fail('REGION', 'Native depth copies must cover the complete source and destination subresources');
      for (const texture of textures) texture.addEventListener('dispose', disposed);
      const signals = [controller.signal, ...snapshots.map(snapshot => inputs.depthCopySignal(snapshot)).filter(Boolean)];
      return Object.freeze({release, signals: Object.freeze(signals), issue() {
        check();
        return inputs.copyDepthTextures(read, write, (nativeSource, nativeDestination) => {
          check();
          if (nativeSource === nativeDestination)
            fail('FEEDBACK', 'A depth copy cannot read and write the same native subresource through aliases');
          if ((nativeSource.usage & 1) === 0 || (nativeDestination.usage & 2) === 0)
            fail('USAGE', 'Native depth copies require COPY_SRC and COPY_DST on their actual GPU images');
          const encoder = device.createCommandEncoder({label: 'f3d-native-depth-copy'});
          encoder.copyTextureToTexture({texture: nativeSource, mipLevel: 0, origin: plan.sourceOrigin, aspect: 'all'},
            {texture: nativeDestination, mipLevel: 0, origin: plan.destinationOrigin, aspect: 'all'}, plan.size);
          const commands = encoder.finish(); check(); device.queue.submit([commands]);
        });
      }});
    });
  } catch (error) { release(); throw error; }
}
