/** Source-shaped, queue-ordered GPU texture copies. */
import {createStorageTextureTransfers} from './three_storage_texture_transfer.mjs';
import {ThreeStorageCopyError} from './three_texture_copy_plan.mjs';
import {captureTargetToStorageCopy, captureStorageToTargetCopy, captureTargetColorCopy} from './three_target_texture_copy.mjs';
import {submitTextureCopy} from './three_texture_copy_lifetime.mjs';
import {copySampledTexture} from './three_sampled_texture_copy.mjs';
import {captureDepthTextureCopy} from './three_depth_texture_copy.mjs';
import {assertThreeNativeTextureWrite} from './three_node_shadows.mjs';
export {ThreeStorageCopyError, inspectStorageTextureCopy} from './three_texture_copy_plan.mjs';
const fail = (code, message) => { throw new ThreeStorageCopyError(code, message); };
const ordinaryTargetTexture = texture => texture?.renderTarget != null && texture.isStorageTexture !== true &&
  (texture.isRenderTargetTexture === true || texture.isDepthTexture === true);
const targetColor = texture => texture?.isRenderTargetTexture === true &&
  texture.isStorageTexture !== true && texture.isDepthTexture !== true;

/** Install below withThreeCompute's facade. Its waitForGPU already waits on the
 * shared storage owner; this layer additionally reports rejected FIFO entries.
 * An initialized source call stays void, including when preparation defers it.
 */
export function withStorageTextureCopies(Base) {
  const failures = new WeakMap(), transfers = new WeakMap();
  const pixels = renderer => {
    let owner = transfers.get(renderer);
    if (!owner) { owner = createStorageTextureTransfers(renderer); transfers.set(renderer, owner); }
    return owner;
  };
  return class StorageCopyRenderer extends Base {
    copyTextureToTexture(source, destination, region = null, position = null, sourceLevel = 0, destinationLevel = 0) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
      assertThreeNativeTextureWrite(this, destination);
      const rejected = error => {
        if (!failures.has(this)) failures.set(this, error);
        this._deferredError ??= error;
      };
      // The target transfer facade installs source methods per instance. This
      // inherited method suppresses that installation, so super cannot reach it.
      // Keep WebGL and pre-initialization behavior on that original path.
      // Native depth uses raw, full-subresource GPU copies; color additionally
      // addresses the existing faces, layers and explicit mip chains.
      const native = this.isWebGPURenderer && this._initialized;
      if (native && (source?.isDepthTexture === true || destination?.isDepthTexture === true)) {
        const request = captureDepthTextureCopy(this, source, destination, region, position, sourceLevel, destinationLevel);
        submitTextureCopy(this, request, rejected);
        this.inspector?.copyTextureToTexture?.(source, destination);
        return;
      }
      const detachedSource = native && this._targets?.isDetachedColorTexture?.(source) === true;
      const detachedDestination = native && this._targets?.isDetachedColorTexture?.(destination) === true;
      const sourceTarget = targetColor(source) && !detachedSource, destinationTarget = targetColor(destination) && !detachedDestination;
      const nativeTargets = native && sourceTarget && destinationTarget;
      if (!nativeTargets && !detachedSource && !detachedDestination && ordinaryTargetTexture(source) && ordinaryTargetTexture(destination) &&
          typeof this._transfers?.copyTexture === 'function') {
        this._transfers.copyTexture(source, destination, region, position, sourceLevel, destinationLevel)
          .catch(error => { this._deferredError ??= error; });
        return;
      }
      if (!this.isWebGPURenderer) fail('ROUTE', 'Storage texture copies require the WebGPU renderer surface');
      if (!this._initialized) fail('INITIALIZATION', 'Initialize the renderer before copying textures');
      // r186's public copy defaults to the BASE image width/height and one
      // slice, even for an array, volume or nonzero source mip. The internal
      // range planner can copy a whole mip; that default is not the source API.
      // Resolve only on an admitted native route so inherited operations keep
      // their own argument/error behavior, and capture the scalar extent now.
      const sourceRegion = () => {
        if (source?.isExternalTexture === true) {
          // WebGPUBackend reads public image metadata even with an explicit
          // box. ExternalTexture starts with image=null: importing its native
          // handle alone must not manufacture a valid public copy source.
          const width = source.image.width, height = source.image.height;
          return region === null ? {isBox2: true, min: {x: 0, y: 0}, max: {x: width, y: height}} : region;
        }
        return region === null ? {isBox2: true,
          min: {x: 0, y: 0}, max: {x: source.image.width, y: source.image.height}} : region;
      };
      let request;
      if (nativeTargets) {
        request = captureTargetColorCopy(this, source, destination, sourceRegion(), position, sourceLevel, destinationLevel);
      } else if (sourceTarget && destination?.isStorageTexture) {
        request = captureTargetToStorageCopy(this, source, destination, sourceRegion(), position, sourceLevel, destinationLevel);
      } else if (source?.isStorageTexture && destinationTarget) {
        request = captureStorageToTargetCopy(this, source, destination, sourceRegion(), position, sourceLevel, destinationLevel);
      } else if (source?.isStorageTexture && destination?.isStorageTexture) {
        const owner = this._storageTextures;
        const copy = owner.captureCopy(source, destination, sourceRegion(), position, sourceLevel, destinationLevel);
        request = {issue: () => { owner.copy(copy); }};
      } else if ((source?.isStorageTexture || sourceTarget) && destination?.isTexture &&
          !destination.isStorageTexture && (!destination.isRenderTargetTexture || detachedDestination) && !destination.isDepthTexture) {
        copySampledTexture(this, source, destination, sourceRegion(), position, sourceLevel, destinationLevel, rejected);
        this.inspector?.copyTextureToTexture?.(source, destination);
        return;
      } else if (source?.isTexture && !source.isStorageTexture && (!source.isRenderTargetTexture || detachedSource) &&
          (destination?.isStorageTexture || destination?.isRenderTargetTexture || destination?.isTexture)) {
        copySampledTexture(this, source, destination, sourceRegion(), position, sourceLevel, destinationLevel, rejected);
        this.inspector?.copyTextureToTexture?.(source, destination);
        return;
      } else {
        if (typeof super.copyTextureToTexture === 'function')
          return super.copyTextureToTexture(source, destination, region, position, sourceLevel, destinationLevel);
        fail('SOURCE', 'Expected storage textures or copies between storage and target-owned color');
      }
      submitTextureCopy(this, request, rejected);
      this.inspector?.copyTextureToTexture?.(source, destination);
    }
    /** F3D extension: upload exact raw pixel bytes without a seeding kernel.
     * Captures bytes/options now; completion includes queued GPU validation.
     * Byte offsets are relative to the supplied view, not its backing buffer. */
    writeStorageTexturePixelsAsync(texture, data, options = {}) {
      try {
        assertThreeNativeTextureWrite(this, texture);
        return pixels(this).write(texture, data, options);
      } catch (error) { return Promise.reject(error); }
    }
    /** F3D extension: snapshot a GPU texture region into tightly packed bytes.
     * Captures the FIFO copy point, not a later texture state at map completion. */
    readStorageTexturePixelsAsync(texture, options = {}) {
      return pixels(this).read(texture, options);
    }
    _disposeResources(dispose) {
      dispose(() => transfers.get(this)?.dispose());
      super._disposeResources?.(dispose);
    }
    dispose() {
      if (typeof super._disposeWithResources === 'function') return super.dispose();
      transfers.get(this)?.dispose();
      return super.dispose();
    }
    _gpuWaitOwners() {
      const list = super._gpuWaitOwners();
      list.push(transfers.get(this));
      return list;
    }
    async waitForGPU() {
      await super.waitForGPU();
      if (failures.has(this)) throw failures.get(this);
      // Standalone mixin bases only drain their own FIFO. The integrated
      // renderer already captured this list at its original queue position.
      if (!super._gpuWaitOwners) await transfers.get(this)?.whenIdle();
    }
  };
}
