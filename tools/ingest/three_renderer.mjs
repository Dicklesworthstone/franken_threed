/** Drop-in Three.js r186 `WebGPURenderer` surface over the new WebGPU scene path.
 *
 * `createWebGPURendererClass(THREE)` returns a class with the public renderer
 * contract ordinary applications use -- `new WebGPURenderer(parameters)`,
 * `await init()`, `setAnimationLoop()`, `setSize()`/`setPixelRatio()`,
 * clear-color state, `render(scene, camera)`, `compileAsync()`, `info` and
 * `dispose()` -- and executes every admitted frame through the explicit source
 * scene bridge (`three_scene.mjs`) on an owned canvas session. It constructs no
 * upstream renderer and has no hidden retained-renderer submission fallback.
 *
 * Route/ownership: GENERAL new WebGPU execution in retained JavaScript command
 * preparation. Not a Rust/Wasm specialization claim and not an acceleration claim.
 *
 * Contract differences from the source renderer, all explicit:
 * - Structural scene edits (a new mesh/material binding, a material structure
 *   change, a new scene, enabling fog/environment/background/shadows) need the
 *   bridge's asynchronous preparation boundary. `render()` then returns without
 *   presenting; the canvas keeps its previously presented image (attachments are
 *   acquired lazily) and the pending render requests are submitted, in order,
 *   as soon as preparation completes. Application callbacks are never skipped
 *   or replayed. `info.f3d.deferredRenders` counts such requests. Await
 *   `compileAsync(scene, camera)` to prepare ahead of the first frame.
 *   Animation callbacks on both renderer surfaces wait for deferred submission before
 *   starting another frame; this bounds cold-start work without waiting for
 *   GPU completion or discarding accepted render/compute requests.
 * - Admission failures discovered during deferred preparation are thrown from
 *   the next `render()`/`compileAsync()` call instead of the original call.
 * - Unsupported source state, including XR presentation and unregistered output
 *   operators or color spaces, throws `F3DRendererError` rather than silently
 *   rendering something else.
 */
import {createGpuCanvasRenderer} from './gpu_canvas_renderer.mjs';
import {GpuCanvasError, GpuCanvasFrame} from './gpu_canvas.mjs';
import {subscribeGpuDeviceLoss} from './gpu_device_loss.mjs';
import {createThreeRendererCanvases} from './three_renderer_canvas.mjs';
import {createGpuHdrCanvasRenderer} from './gpu_hdr_canvas.mjs';
import {createGpuThreeScene, createThreeProgramBackgroundBox, intersectsDaylightMesh} from './three_scene.mjs';
import {createSurfaceLight, captureRoomLayout, captureRoomMasks, captureRoomSky, independentRoomSky, createFixtureCapture, createStudioFootprint, selectFixtures, isRoomPanel, isRoomProp, rememberPanelEmission, roomCandidate} from './gpu_surface_light.mjs';
import {createThreeRenderTargets, inspectThreeRenderTargetMip, webGPUSampleCount} from './three_render_targets.mjs';
import {createThreeRendererTransfers} from './three_renderer_transfers.mjs';
import {createThreeTimestampQueries, createVisualPassTimings, nominalTimestampGridUs} from './three_timestamp_queries.mjs';
import {createThreeBackendOperations} from './three_backend_operations.mjs';
import {createThreePassSnapshots, captureThreeArrayCamera, captureThreeCamera, captureThreeBackground, threeClearScene, threePassPerspective, updateThreeCameraProjection} from './three_pass_snapshot.mjs';
import {captureThreeMaterialState, captureThreeLodSource, captureThreeDataMaps} from './three_material_snapshot.mjs';
import {captureThreePassLight, createThreePassInstances, updateWebGLInfo} from './three_pass_instances.mjs';
import {createThreePassShadows} from './three_pass_shadows.mjs';
import {threeWebGPUStencilValue} from './three_program_stencil.mjs';
import {registerThreePassState, getThreePassState, captureThreePassState, finishThreePassState, requiresThreePassCamera, getThreePassExcludedObjects, renderThreePassScene, withThreeComposerResize} from './three_pass_state.mjs';
import {createThreeWebGLOutput} from './three_webgl_output.mjs';
import {registerThreeGpuComputation} from './three_gpu_computation.mjs';
import {createThreeProgramSupport, threeProgramDFGLUT} from './three_program.mjs';
import {createThreeProgramUniformSnapshots} from './three_program_uniform_snapshots.mjs';
import {gpuProgramModule} from './gpu_program_modules.mjs';
import {createThreeProgramPMREM, pmremSourceComplete, pmremSourceKind} from './three_program_pmrem.mjs';
import {hasThreeWebGLTextureResidency, webglTextureCacheKey} from './three_textures.mjs';
import {createThreeProgramShadows, createThreeProgramShadowState} from './three_program_shadows.mjs';
import {createThreeProgramTransmission, selectTransmissionTarget} from './three_program_transmission.mjs';
import {withThreeCompute, yieldThreeCompilation} from './three_compute.mjs';
import {createThreeNodePrograms, closeThreeNodeFreeSnapshot} from './three_node_program.mjs';
import {inspectThreeMRT} from './three_node_passes.mjs';
import {captureThreeNodeScene} from './three_node_scene_capture.mjs';
import {createThreeNodeBundles} from './three_node_bundles.mjs';
import {retainGeometryUploads} from './gpu_buffer_geometry.mjs';
import {createThreeOcclusionQueries} from './three_occlusion_queries.mjs';
import {assertThreeNativeTargetWrite, captureThreeShadowMaterialState} from './three_node_shadows.mjs';
import {createThreeNodeBackgrounds} from './three_node_background.mjs';
import {createThreeSceneRaster} from './three_scene_raster.mjs';
import {resolveVisualPreset, resolveVisualStaging, resolveAgxLook, resolveVisualDofOption, resolveRenderScale, resolveVisualIdleRefine, visualPresetProvenance} from './visual_preset.mjs';
import {evaluateStudioGroundStaging} from './studio_cyclorama.mjs';
import {createIdleRefinementTracker} from './idle_refinement.mjs';
import {createAdaptiveQualityGovernor} from './gpu_vq_f16_governor.mjs';
import {createRustUniformPageOwner} from './rust_uniform_pages.mjs';
import {snapshotSharedUniform} from './animation_program_uniforms.mjs';
import {createGpuVisualQualityPipeline} from './gpu_visual_pipeline.mjs';
import {createGpuTextureVisualPipeline} from './gpu_texture_visual_pipeline.mjs';
import {formatF3dDiagnosticHud} from './gpu_geometry_opt.mjs';
// r186 src/renderers/webgpu/utils/WebGPUConstants.js GPUFeatureName values.
const R186_GPU_FEATURES = ['core-features-and-limits', 'depth-clip-control', 'depth32float-stencil8', 'texture-compression-bc',
  'texture-compression-bc-sliced-3d', 'texture-compression-etc2', 'texture-compression-astc', 'texture-compression-astc-sliced-3d',
  'timestamp-query', 'indirect-first-instance', 'shader-f16', 'rg11b10ufloat-renderable', 'bgra8unorm-storage', 'float32-filterable',
  'float32-blendable', 'clip-distances', 'dual-source-blending', 'subgroups', 'texture-formats-tier1', 'texture-formats-tier2'];
// r186 src/renderers/webgpu/utils/WebGPUConstants.js GPUFeatureMap aliases.
const R186_GPU_FEATURE_MAP = Object.freeze({
  'texture-compression-s3tc': 'texture-compression-bc',
  'texture-compression-etc1': 'texture-compression-etc2',
});

export class F3DRendererError extends Error {
  constructor(code, message) {
    super(`F3D_RENDERER_${code}: ${message}`);
    this.name = 'F3DRendererError';
    this.code = `F3D_RENDERER_${code}`;
  }
}
const fail = (code, message) => { throw new F3DRendererError(code, message); };
const NOT_INITIALIZED = 'THREE.Renderer: .render() called before the backend is initialized. Use "await renderer.init();" before rendering.';
// r186 tone-mapping constants -> explicit output-pass names. CustomToneMapping (5)
// runs only in a source shader/TSL output graph, never in a fixed output pass.
const TONE_MAPPINGS = new Map([[0, 'none'], [1, 'linear'], [2, 'reinhard'], [3, 'cineon'], [4, 'aces-filmic'], [6, 'agx'], [7, 'neutral']]);
const PARAMETERS = new Set(['outputType', 'canvas', 'antialias', 'alpha', 'depth', 'stencil', 'samples', 'forceWebGL',
  'logarithmicDepthBuffer', 'reversedDepthBuffer', 'powerPreference', 'requiredLimits', 'requiredFeatures',
  'device', 'outputBufferType', 'multiview', 'trackTimestamp', 'colorBufferType', 'getFallback', 'context']);
// Source GPU bakers issue whole batches synchronously before preparation can
// yield: even LightProbeGrid's default 2x2x2 bake submits 84 render operations.
// Keep a bounded FIFO; captured uniform/material bytes have separate limits.
const MAX_PENDING = 1024;
const discardsColor = frame => frame?.storeOp === 'discard' && frame.loadOp === 'clear';
const NODE_PROGRAM_LIMITS = Object.freeze(['maxPrograms', 'maxNodes', 'maxShaderBytes', 'maxUniformBytes', 'maxAttributeBytes',
  'maxBindGroups']);
// Only the retained PMREM helper's own conversion/filter meshes use the
// larger immutable pass profile. Ordinary application meshes keep their route.
const PMREM_CAPTURES = new WeakMap();
const PMREM_INPUTS = new WeakMap();
const PMREM_SOURCES = new WeakMap();
const PMREM_EXECUTIONS = new WeakMap();
const MAX_NODE_CAPTURE_BYTES = 64 * 1024 * 1024;
const MAX_MATERIAL_CAPTURE_VALUES = 1024 * 1024;
const SOURCE_RENDERER_CONSTRUCTORS = new WeakMap();
const ordinaryHasInstance = Function.prototype[Symbol.hasInstance];
// Renderer._renderScene supplies a shared Scene to callbacks for roots such
// as QuadMesh, while projecting the actual root and its camera.
const dispatchScenes = new WeakMap();
export function registerThreeDispatchScene(Renderer, scene) { dispatchScenes.set(Renderer, scene); }
function dispatchScene(three) {
  let scene = dispatchScenes.get(three.Renderer);
  // Standalone facade users do not have the pinned module transform.
  if (!scene) registerThreeDispatchScene(three.Renderer, scene = new three.Scene());
  return scene;
}

// r186 reads the depth range from the selected viewport. Vector4.clone()
// copies only xyzw, so snapshot these extra fields before scene callbacks.
function targetViewportDepth({minDepth = 0, maxDepth = 1}) {
  return [minDepth, maxDepth];
}

// Make this choice at construction, before inspecting source options or owning
// a canvas. The retained constructor keeps its own device/fallback semantics.
// Adapter or device-request failures after native construction do not authorize
// replacing an already exposed renderer with another owner.
const hasWebGPUHost = gpu => typeof (gpu ?? globalThis.navigator?.gpu)?.requestAdapter === 'function';

// Called only from the generated single-entry browser dependency. Resolve
// adapter refusal before publishing a constructor. No canvas is touched.
export async function probeWebGLHost() {
  if (globalThis.window !== globalThis) return undefined;
  const gpu = globalThis.navigator?.gpu;
  if (!hasWebGPUHost(gpu)) return undefined;
  try {
    const adapter = await gpu.requestAdapter({});
    return adapter ? {gpu, adapter} : null;
  } catch { return null; }
}

// The compiler keeps opaque option receivers on the source-constructor path.
// This descriptor check covers ordinary option objects; it is not a purity
// test for Proxies. A selector accessor or inherited/custom container goes
// to the source before reading options, rather than reading and replaying it.
function requiresSourceParameters(parameters, selectors) {
  if (!parameters || typeof parameters !== 'object') return true;
  const prototype = Object.getPrototypeOf(parameters);
  if (prototype !== null && prototype !== Object.prototype) return true;
  for (const name of selectors) {
    const descriptor = Object.getOwnPropertyDescriptor(parameters, name) ??
      (prototype && Object.getOwnPropertyDescriptor(prototype, name));
    if (descriptor && (!Object.hasOwn(descriptor, 'value') || descriptor.value)) return true;
  }
  return false;
}

// A custom onDeviceLost handler and an explicit device.destroy() both bypass
// the source's _isDeviceLost flag. Neither disposes the public textures.
const lostTextureInfo = new WeakSet();

/** One native device observer per renderer, independent of canvas sessions.
 * Keep the source's event-handler slot and payloads. A disposed owner must not
 * remain reachable from the device's non-removable lost Promise continuation. */
function observeRendererDevice(renderer, device) {
  let owner = renderer;
  // Register before the resource owners, including on shared devices. Record
  // live GPU-only state before cleanup or a reentrant application handler.
  const release = device.lost?.then && subscribeGpuDeviceLoss(device.lost, info => {
    const current = owner;
    if (!current) return;
    lostTextureInfo.add(current.info);
    current.info.f3d.computeLoss = current._computeLoss();
    if (info.reason === 'destroyed') return;
    current.onDeviceLost({api: 'WebGPU', message: info.message || 'Unknown reason',
      reason: info.reason || null, originalEvent: info});
  });
  const onError = event => {
    const current = owner;
    if (!current) return;
    const gpuError = event.error;
    current.onError({api: 'WebGPU', type: gpuError && gpuError.constructor ? gpuError.constructor.name : 'GPUError',
      message: (gpuError && gpuError.message) || 'Unknown uncaptured GPU error', originalEvent: event});
  };
  device.onuncapturederror = onError;
  return () => {
    release?.();
    owner = null;
    if (device.onuncapturederror === onError) device.onuncapturederror = null;
  };
}

/** Compiler-private dispatch for statically source-selected construction sites.
 * No option is read or copied, and unknown constructors keep their own behavior. */
export function sourceThreeRendererConstructor(Constructor) {
  return SOURCE_RENDERER_CONSTRUCTORS.get(Constructor) ?? Constructor;
}

/** True when the error is a recoverable "call prepare()" boundary from the bridge. */
const isPrepareBoundary = error => error?.code === 'THREE_SCENE_PREPARE' || error?.code === 'F3D_RENDERER_PREPARE';

function inspectorStub() {
  return {isRunning: false, setRenderer() { return this; }, begin() { this.isRunning = true; }, finish() { this.isRunning = false; },
    beginRender() {}, finishRender() {}, beginCompute() {}, finishCompute() {}, dispose() {}};
}

// Texture.dispose() ends a residency without incrementing Texture.version.
// A queued draw can predate both disposal and its first GPU allocation.
// Forget its pixels immediately for new requests, but keep the accepted
// upload alive until the last draw of that lifetime has been submitted.
function releaseTextureUse(lifetime) {
  if (lifetime && --lifetime.pending === 0 && lifetime.retired)
    for (const release of lifetime.releases) release();
}

function rendererTextureHistory(webglInfo) {
  const watches = new WeakMap(), refs = new Set(), pending = new WeakMap();
  // WebGLTextures counts shared images at bind time. A disposed public
  // texture releases its share even while queued draws still need its bytes.
  const images = webglInfo && new WeakMap();
  function releaseImage(lifetime) {
    const image = lifetime.image;
    if (!image) return;
    lifetime.image = null;
    image.users.delete(lifetime);
    if (!image.users.size) {
      image.keys.delete(image.key);
      if (image.memoryMap === webglInfo.memoryMap) webglInfo.memory.textures--;
    }
  }
  function projectImage(source, key, version, sourceVersion, input) {
    if (this.retired || !version || this.imageVersion === version) return false;
    this.imageVersion = version;
    return bindImage(this, source, key, sourceVersion, input);
  }
  function bindImage(lifetime, source, key, sourceVersion, input) {
    let keys = images.get(source);
    if (!keys) images.set(source, keys = new Map());
    let image = keys.get(key);
    // A newly created image forces an upload. Existing sampler variants
    // compete for one Source.version even though they store distinct texels.
    const upload = !image || keys.sourceVersion !== sourceVersion;
    keys.sourceVersion = sourceVersion;
    if (image && lifetime.image === image) return upload;
    releaseImage(lifetime);
    if (!image) {
      image = {keys, key, users: new Set(), memoryMap: webglInfo.memoryMap};
      keys.set(key, image);
      webglInfo.memory.textures++;
    } else if (!upload && input) {
      // A clone binds an existing Source without uploading pixels. Hold
      // one live owner until the queued bind takes its own GPU reference,
      // even if other aliases are disposed before either draw submits.
      input.previousOwner = image.users.values().next().value;
      input.previousOwner.pending++;
    }
    image.users.add(lifetime);
    lifetime.image = image;
    return upload;
  }
  const collected = new FinalizationRegistry(lifetime => {
    refs.delete(lifetime.ref);
    releaseImage(lifetime);
    lifetime.retired = true;
    if (!lifetime.pending) for (const release of lifetime.releases) release();
  });
  function retire() {
    const lifetime = watches.get(this);
    if (!lifetime) return;
    watches.delete(this); refs.delete(lifetime.ref); collected.unregister(lifetime.ref);
    this.removeEventListener('dispose', retire);
    maps.delete(this); skies.delete(this);
    // Keep pending row identities until their upload acknowledges them.
    // A retired entry may supply that history, never its pixels.
    lifetime.retired = true;
    releaseImage(lifetime);
    if (lifetime.depth) this.depthTexture?.dispose();
    if (!lifetime.pending) for (const release of lifetime.releases) release();
  }
  function watch(texture) {
    let lifetime = watches.get(texture);
    if (!lifetime) {
      const ref = new WeakRef(texture);
      lifetime = {ref, pending: 0, retired: false, releases: new Set()};
      if (webglInfo) lifetime.projectImage = projectImage;
      texture.addEventListener('dispose', retire);
      watches.set(texture, lifetime); refs.add(ref); collected.register(texture, lifetime, ref);
    }
    return lifetime;
  }
  class LightingHistory extends WeakMap {
    set(texture, record) { watch(texture); return super.set(texture, record); }
  }
  class PanelHistory extends WeakMap {
    // WebGL clones have individual Texture.version gates but compatible
    // Source storage. Replace the record, leaving queued draws untouched.
    sources = new WeakMap();
    version(texture) { return watches.get(texture)?.mapVersion; }
    shared(storage, publish) {
      const [source, key] = storage;
      const peers = this.sources.get(source);
      if (!peers) return;
      for (const ref of peers) {
        const texture = ref.deref(), record = this.get(texture);
        if (!record || watches.get(texture)?.ref !== ref || record.storage?.[0] !== source) {
          peers.delete(ref);
        } else if (record.storage[1] === key) {
          if (!publish) return record;
          super.set(texture, publish);
        }
      }
    }
    set(texture, record) {
      const lifetime = watch(texture);
      if (record.storage) {
        if (lifetime.mapVersion === texture.version || texture.source.dataReady === false) return this;
        lifetime.mapVersion = texture.version;
        const [source] = record.storage;
        let peers = this.sources.get(source);
        if (!peers) this.sources.set(source, peers = new Set());
        this.shared(record.storage, record);
        peers.add(lifetime.ref);
      }
      return super.set(texture, record);
    }
  }
  const maps = new PanelHistory(), skies = new LightingHistory(), shapes = new WeakMap();
  const textures = {watchMap: watch, bindings: new Map()};
  return {maps, skies, shapes, pending, watch, textures,
    projectTexture(texture, frame) {
      const lifetime = watch(texture);
      const version = texture.version;
      if (lifetime.imageVersion !== version)
        lifetime.projectImage(texture.source, webglTextureCacheKey(texture), version, texture.source.version);
      // A queued bind belongs to this disposal epoch, even when the same
      // Texture has been disposed and reused before the first submission.
      if (frame && !frame.textureLifetimes?.has(texture)) {
        (frame.textureLifetimes ??= new Map()).set(texture, lifetime);
        lifetime.pending++;
      }
    },
    // r186 counts the color attachment even when WebGPU only writes depth.
    // setupDepthTexture uses setTexture2D for a planar map, but allocates
    // cube depth directly, outside WebGLTextures' public image counter.
    projectTarget(target) {
      const lifetime = watch(target);
      bindImage(lifetime, target, 0);
      if (target.depthTexture) {
        lifetime.depth = true;
        if (!target.isWebGLCubeRenderTarget) bindImage(watch(target.depthTexture), target.depthTexture, 0);
      }
    },
    releaseTarget(target) { retire.call(target); },
    dispose() {
      textures.owner?.dispose();
      textures.bindings.clear();
      for (const ref of refs) {
        const texture = ref.deref();
        if (texture) {
          releaseImage(watches.get(texture));
          texture.removeEventListener('dispose', retire);
        }
        collected.unregister(ref);
      }
      refs.clear();
    }};
}

// Different renderer facades can import the same wasm-bindgen module. Serialize
// initialization by module identity before it publishes its first instance.
let visualRuntimes;
async function initializeVisualRuntime(load) {
  const runtime = await load();
  visualRuntimes ??= new WeakMap();
  let ready = visualRuntimes.get(runtime);
  if (!ready) {
    ready = runtime.default().catch(error => { visualRuntimes.delete(runtime); throw error; });
    visualRuntimes.set(runtime, ready);
  }
  await ready;
  return runtime;
}

function observeRenderer(renderer) {
  if (typeof __THREE_DEVTOOLS__ !== 'undefined')
    __THREE_DEVTOOLS__.dispatchEvent(new CustomEvent('observe', {detail: renderer}));
}

// Ordinary WebGPU callbacks receive the animation owner as their receiver.
// Keep its context, live callback and queued host request on that same owner.
class Animation {
  #tick = null;
  constructor(renderer) {
    this.renderer = renderer;
    this.nodes = renderer._nodes;
    this.info = renderer.info;
    this._context = globalThis.self ?? renderer.domElement.ownerDocument?.defaultView ?? globalThis;
    this._animationLoop = null;
    this._requestId = null;
  }
  getAnimationLoop() { return this._animationLoop; }
  setAnimationLoop(callback) { this._animationLoop = callback; }
  getContext() { return this._context; }
  setContext(context) { this._context = context; }
  start() {
    const renderer = this.renderer;
    if (this.#tick || renderer._disposed) return;
    let initial = true;
    const schedule = () => {
      if (this.#tick === tick && !renderer._disposed)
        this._requestId = this._context.requestAnimationFrame?.(tick) ?? null;
    };
    const tick = (time, xrFrame) => {
      if (this.#tick !== tick || renderer._disposed) return;
      this._requestId = null;
      // Wait for accepted draws and image kernels to submit before admitting
      // another user update. Offscreen lighting bakes triggered between
      // frames remain ahead of the next draw in the submission FIFO.
      if (!initial && this._animationLoop !== null && renderer._drain && renderer._pending.some(request =>
        request.animationBarrier === true || !request.transfer && !request.readback && !request.lightingBake)) {
        renderer._drain.then(schedule, schedule);
        return;
      }
      initial = false;
      schedule();
      renderer._advanceAnimationFrame(this.nodes, this.info);
      if (this._animationLoop !== null) {
        const previous = renderer._canvasOutputs;
        renderer._canvasOutputs = null;
        try { this._animationLoop(time, xrFrame); }
        finally { renderer._canvasOutputs = previous; }
      }
    };
    this.#tick = tick;
    tick();
  }
  stop() {
    this.#tick = null;
    const inspector = this.renderer._inspector;
    try { if (inspector.isRunning) inspector.finish(); }
    finally {
      this._context?.cancelAnimationFrame?.(this._requestId);
      this._requestId = null;
    }
  }
  dispose() { this.stop(); }
}

// Cold pipeline preparation can cross a presentation boundary between the
// main view and an inset. The FIFO awaits init before submitting, so queued
// outputs can still share one image. A ready prefix is already on the canvas
// and must be copied before leaving this synchronous animation callback.
function trackCanvasOutput(renderer, request, deferred) {
  if (renderer._canvasOutputs === undefined || request.destination !== renderer) return;
  const {canvas, canvasSize, outputProfile} = request;
  if (!request.sourceCanvasOutput) {
    renderer._canvasOutputs?.delete(canvas);
    return;
  }
  const outputs = renderer._canvasOutputs ??= new Map(), previous = outputs.get(canvas);
  if (!deferred) request.issuedSession = renderer._session;
  else if (previous && previous.outputProfile.key === outputProfile.key &&
      previous.canvasSize[0] === canvasSize[0] && previous.canvasSize[1] === canvasSize[1]) {
    if (previous.issuedSession) {
      if (request.frame.scissor || request.frame.viewport)
        request.canvasFrameToken = GpuCanvasFrame.capture(previous.issuedSession);
    } else {
      if (!previous.canvasFrameToken) {
        previous.canvasFrameToken = new GpuCanvasFrame();
        previous.canvasFrameToken.pending = 1;
      }
      request.canvasFrameToken = previous.canvasFrameToken;
    }
  }
  outputs.set(canvas, request);
}

// A public async draw may submit several passes, throw after acceptance or
// submit nothing at all. Later transfers may depend on this call completing.
function submitDraw(renderer, invoke) {
  const first = renderer._pending?.length ?? 0;
  let failure;
  try { invoke(); }
  catch (error) { failure = {error}; }
  for (let i = (renderer._pending?.length ?? 0) - 1; i >= first; i--) {
    const request = renderer._pending[i];
    if (!request.scene || !request.destination) continue;
    // An override can call another async clear on the same stack.
    const completion = request.drawCompletion ??= new Promise((resolve, reject) => {
      request.resolve = resolve;
      request.reject = reject;
    });
    if (!failure) return completion;
    // Preserve an after-hook's exception even if preparation also fails.
    const rethrow = () => { throw failure.error; };
    return completion.then(rethrow, rethrow);
  }
  if (failure) throw failure.error;
}

export function createWebGPURendererClass(THREE, classOptions = {}) {
  return createRendererClass(THREE, classOptions);
}

function createRendererClass(THREE, classOptions, {webgl = false} = {}) {
  if (THREE?.REVISION !== '186' || typeof THREE.Scene !== 'function' || typeof THREE.Color !== 'function' ||
      typeof THREE.Vector2 !== 'function') fail('SOURCE', 'Supply the pinned r186 three module namespace');
  if (!classOptions || typeof classOptions !== 'object' || Array.isArray(classOptions)) fail('OPTIONS', 'Expected class options');
  let firstAdapter = classOptions.firstAdapter, NodePMREMGenerator;
  const {gpu: defaultGpu, maxDraws = 16384, maxBindings = 16384, scene: sceneLimits = {}, exactBackend = null,
    maxTransferBytes = 128 * 1024 * 1024, maxTransfers = 64, maxPendingRenders = MAX_PENDING, targetTextureFlipY = false,
    nodePrograms = {}, visualPreset = 'parity', skyBackdrop = false, autoIbl, foldFlatAmbient, visualStaging, agxLook, dof = null, renderScale, idleRefine, idleMaxSamples = 64, shaderF16 = 'auto', adaptiveGovernor = false, motionBlur = false, hizCulling, wasm: suppliedWasm = null,
    loadRustCore = null, rustDevice = false, loadVisualWasm = null, requireRustWasm = false, webglFramebufferCopy = false} = classOptions;
  // Configuring an iframe canvas with its parent's device can restart Safari's page.
  // The animation clock still belongs to the realm creating the renderer.
  const canvasGpu = canvas => defaultGpu ?? (canvas.ownerDocument?.defaultView?.navigator ?? globalThis.navigator)?.gpu;
  if (typeof skyBackdrop !== 'boolean') fail('OPTIONS', 'Expected boolean skyBackdrop');
  if (autoIbl !== undefined && !['auto', 'none', 'studio-softbox', 'sky-dome', 'twilight', 'nocturnal'].includes(autoIbl))
    fail('OPTIONS', `Unsupported autoIbl override: ${autoIbl}`);
  if (foldFlatAmbient !== undefined && typeof foldFlatAmbient !== 'boolean') fail('OPTIONS', 'Expected boolean foldFlatAmbient');
  const resolvedVisualPreset = resolveVisualPreset(visualPreset);
  const forwardStudio = classOptions.forwardStudio === true && resolvedVisualPreset.name === 'studio';
  const sharedWebGLMaps = webgl && resolvedVisualPreset.isParity;
  // Ordinary builds skip light that scatters inside skin, wax and leaves. A portrait asks for it, or
  // only for the light that comes 'through' from behind if it spreads the light in front by itself.
  const scatterThrough = classOptions.skinScattering === 'through';
  const skinScattering = scatterThrough || classOptions.skinScattering === true;
  const surface = classOptions.surfaceLighting === true && resolvedVisualPreset.isParity ? {
    lensLighting: true,
    specularAA: 'kaplanyan-hill', specularAAVariance: 0.08, specularAAThreshold: 0.0081,
    multiScattering: 'multiple', diffuseModel: 'eon', horizonSpecularOcclusion: true, mipLodBias: false,
  } : null;
  const resolvedAutoIbl = resolvedVisualPreset.isParity || forwardStudio ? 'none' : (autoIbl ?? resolvedVisualPreset.environment.autoIbl);
  const resolvedFoldFlatAmbient = !resolvedVisualPreset.isParity && !forwardStudio && (foldFlatAmbient !== undefined ? foldFlatAmbient : resolvedVisualPreset.environment.foldFlatAmbient);
  const resolvedVisualStaging = resolveVisualStaging(visualStaging, resolvedVisualPreset);
  const resolvedAgxLook = forwardStudio ? 'none' : resolveAgxLook(agxLook, resolvedVisualPreset);
  const resolvedDof = resolveVisualDofOption(dof, resolvedVisualPreset);
  const resolvedRenderScale = resolveRenderScale(renderScale, resolvedVisualPreset);
  const resolvedIdleRefine = !forwardStudio && resolveVisualIdleRefine(idleRefine, resolvedVisualPreset);
  const baseVisualPresetInfo = visualPresetProvenance(resolvedVisualPreset, forwardStudio);
  const visualPresetInfo = resolvedVisualPreset.isParity
    ? baseVisualPresetInfo
    : Object.freeze({
        ...baseVisualPresetInfo,
        agxLook: resolvedAgxLook,
        renderScale: resolvedRenderScale,
        idleRefine: resolvedIdleRefine,
        skinScattering: scatterThrough ? 'through' : !forwardStudio || skinScattering,
        ...(resolvedDof ? {dof: resolvedDof} : {}),
      });
  // Budgets of the native node program owner (see createThreeNodePrograms).
  // Its program count follows maxBindings unless named here; an unnamed
  // budget keeps that owner's default. Unknown names are refused, not ignored.
  if (!nodePrograms || typeof nodePrograms !== 'object' || Array.isArray(nodePrograms) ||
      Object.entries(nodePrograms).some(([name, value]) => !NODE_PROGRAM_LIMITS.includes(name) ||
        !Number.isSafeInteger(value) || value < 1))
    fail('OPTIONS', `Expected positive node program limits among ${NODE_PROGRAM_LIMITS.join(', ')}`);
  if (![maxTransferBytes, maxTransfers].every(n => Number.isSafeInteger(n) && n > 0))
    fail('OPTIONS', 'Expected positive renderer transfer byte and request limits');
  if (!Number.isSafeInteger(maxPendingRenders) || maxPendingRenders < 1)
    fail('OPTIONS', 'Expected a positive pending renderer request limit');
  // A captured upload is charged to both its geometry history and the
  // unfinished frame. Honor a larger explicit scene budget in both places.
  // Small geometry limits must still leave room for uniforms and textures.
  const maxNodeCaptureBytes = Number.isSafeInteger(sceneLimits.maxGeometryBytes)
    ? Math.max(MAX_NODE_CAPTURE_BYTES, sceneLimits.maxGeometryBytes) : MAX_NODE_CAPTURE_BYTES;
  if (exactBackend !== null && typeof exactBackend !== 'function') fail('OPTIONS', 'exactBackend must be a renderer constructor');
  if (loadRustCore !== null && typeof loadRustCore !== 'function') fail('OPTIONS', 'loadRustCore must initialize the shared Rust runtime');
  if (typeof targetTextureFlipY !== 'boolean') fail('OPTIONS', 'Expected a target sampling orientation');
  // FilmPass uses the interpolated UV as a noise seed. Reversing rows after
  // rasterization cannot recover the source interpolation at each sample.
  const glTargetRows = webgl && classOptions.webglComposer === true;
  if (!Number.isSafeInteger(maxDraws) || maxDraws < 1 || !Number.isSafeInteger(maxBindings) || maxBindings < 1)
    fail('OPTIONS', 'Expected positive draw and binding capacities');
  const {NoToneMapping, SRGBColorSpace} = THREE;
  // The facade is installed before application code. Eager LOD selection must
  // retain this source method, not adopt a later global prototype callback.
  const sourceLod = captureThreeLodSource(THREE);
  const sourceError = THREE.error ?? (message => console.error('THREE.' + message));
  const normalizeNativeShadowMap = renderer => {
    if (!renderer._shaderEncodedOutput && THREE.PCFSoftShadowMap !== undefined &&
        renderer.shadowMap.type === THREE.PCFSoftShadowMap) {
      // The retained renderer normalizes at compile/render entry, before scene
      // callbacks. Warn first: a custom source console callback may throw.
      (THREE.warn ?? (message => console.warn('THREE.' + message)))(
        'WebGPURenderer: PCFSoftShadowMap has been removed. Using PCFShadowMap instead.');
      renderer.shadowMap.type = THREE.PCFShadowMap;
    }
  };
  // A retained addon may replace the exported renderer prototype's init before
  // construction (r186 Inspector Settings does this to select WebGL). Preserve
  // that method on a genuine source renderer, before allocating any native
  // state or acquiring a canvas context. Only instances constructed here may
  // dispatch the captured native init back into the retained implementation.
  const retainedInitReceivers = new WeakSet();
  const exactInit = exactBackend?.prototype?.init;
  // r186's async init adopts the shared promise afresh on every call. Its
  // reaction order determines which application edits a ready render sees.
  const initResult = webgl ? pending => pending : async pending => pending;
  function warnAsync(method) {
    if (!webgl) THREE.warnOnce?.(`Renderer: "${method}Async()" has been deprecated. Use "${method}()" and "await renderer.init();" when creating the renderer.`);
  }
  function submitClear(renderer, color, depth, stencil) {
    if (!webgl) return submitDraw(renderer, () => renderer.clear(color, depth, stencil));
    renderer.clear(color, depth, stencil);
    return drainWebGL(renderer);
  }
  async function drainWebGL(renderer) {
    while (renderer._drain) await renderer._drain;
  }
  // Route selection must not run a getter before the source method read.
  const usesMethod = (receiver, name, method) => {
    for (let current = receiver; current !== null; current = Object.getPrototypeOf(current)) {
      const descriptor = Object.getOwnPropertyDescriptor(current, name);
      if (descriptor) return descriptor.value === method;
    }
    return false;
  };
  const overriddenInitPrototype = receiver => {
    const prototype = Object.getPrototypeOf(receiver);
    return usesMethod(prototype, 'init', nativeInit) ? null : prototype;
  };

  function walkVisibleObjects(root, visit) {
    if (!root || typeof root !== 'object') return;
    const stack = [root], seen = new Set();
    while (stack.length) {
      const object = stack.pop();
      if (!object || typeof object !== 'object' || object.visible === false || seen.has(object)) continue;
      seen.add(object);
      visit(object);
      if (Array.isArray(object.children)) {
        for (let i = object.children.length - 1; i >= 0; i--) stack.push(object.children[i]);
      }
    }
  }

  function usesCsm3Shadow(scene, shadowEnabled, backgroundState) {
    if (forwardStudio || resolvedVisualPreset.isParity || resolvedVisualPreset.shadows.cascades !== 3) return false;
    if (backgroundState?.nativeSceneProfile) return false;
    if (!scene || typeof scene !== 'object') return false;
    let casting = null, count = 0, hasDirectional = false, hasSpot = false;
    walkVisibleObjects(scene, object => {
      if (object.isLight) {
        if (backgroundState?.spotMask !== undefined && !(object.layers.mask & backgroundState.spotMask)) return;
        if (object.castShadow) {
          casting = object;
          count++;
        }
        const intensity = Number.isFinite(object.intensity) ? Math.max(0, object.intensity) : 0;
        if (intensity > 1e-4 && object.shadow?.biasNode == null) {
          if (object.isDirectionalLight && !object.isSunLight) hasDirectional = true;
          else if (object.isSpotLight) hasSpot = true;
        }
      }
    });
    if (shadowEnabled && count === 1) {
      return casting?.isDirectionalLight === true && casting?.isSunLight !== true && casting?.shadow?.biasNode == null;
    }
    if (resolvedVisualStaging !== 'none') {
      // Key CSM3 steadily when auto-staging is active (even with 0 lights!) so
      // dynamically adding a DirectionalLight never tears down the scene bridge;
      // SpotLight-only scenes select their own perspective shadow profile.
      return hasDirectional || !hasSpot;
    }
    return false;
  }

  // A larger allocation can still service a smaller room. Water, the
  // background route and filter bindings must match the active pipeline.
  function fitsRoom(current, room) {
    if (!room) return !current;
    return !!current && (!room.glossy || current.glossy) && room.water === current.water &&
      room.singlePlane === current.singlePlane && room.volume === current.volume &&
      room.filteredContacts === current.filteredContacts && room.filteredProbes === current.filteredProbes &&
      (!room.mixedDaylight || current.mixedDaylight) && (!room.large || current.large) &&
      (!room.panorama || current.panorama) && (room.mapCount ?? 4) <= (current.mapCount ?? 4) &&
      !!room.detailedSky === !!current.detailedSky && (!room.glazing || current.glazing) &&
      (!room.layered || current.layered) && (!room.propShadows || current.propShadows);
  }

  // Only ordinary enhanced canvas lighting opts into the wider packet. Keep
  // native light extensions, projected shadows and larger lists on their
  // complete source-program routes, including when layers change mid-scene.
  function lightProfile(renderer, scene, camera, destination, mrt, background) {
    if (resolvedVisualPreset.isParity || destination !== renderer || !scene.isScene ||
        !camera || camera.isArrayCamera || mrt || renderer._outputRenderTarget ||
        (renderer._shaderEncodedOutput ? renderer._webglVisualReason(renderer._toneMapping()) : renderer._toneMapping() === 'source') ||
        renderer._device?.limits?.maxStorageBuffersPerShaderStage < 3 ||
        renderer.lighting?.enabled === false) return background;
    let count = 0, bounded = false, supported = true, spots = 0, masked = false, directional = false;
    function visit(object) {
      if (!object.isLight) return;
      if (!(object.layers.mask & camera.layers.mask)) {
        if (object.isSpotLight || object.isDirectionalLight) masked = true;
        return;
      }
      if (object.isDirectionalLight) directional = true;
      count++;
      if (object.castShadow || object.colorNode || object.map ||
          !(object.isAmbientLight || object.isHemisphereLight || object.isDirectionalLight ||
            object.isPointLight || object.isSpotLight)) supported = false;
      if ((object.isPointLight || object.isSpotLight) && object.distance > 0) bounded = true;
      if (object.isSpotLight && object.intensity > 1e-4 && !object.shadow?.biasNode) spots++;
    }
    // A culled panel can replace a placeholder or gain a map without a
    // camera binding change. Select the room during the same light walk
    // and keep its layout with the accepted request, including removals.
    const cold = renderer._shaderEncodedOutput && !renderer._device;
    if (forwardStudio && (cold || typeof renderer._device?.createComputePipeline === 'function')) {
      const layout = captureRoomLayout(scene, background?.background,
        {visit, shapes: renderer._roomShapes, skies: renderer._roomSkies});
      const roomProfile = layout(renderer._device?.limits);
      background = Object.freeze({...(background ?? captureThreeBackground(THREE, scene)), roomProfile,
        ...(cold ? {pendingRoom: layout} : {})});
    } else walkVisibleObjects(scene, visit);
    const clustered = bounded && count > 8;
    // A masked sun or spot must not win preparation and then be rejected
    // by the camera on every attempt to draw the same frame.
    const staging = resolvedVisualStaging !== 'none';
    const stagedSpots = staging && !directional && spots > 0 && (count <= 8 || clustered);
    const captureMask = stagedSpots || (staging && masked);
    if (!supported || count > 64 || !(clustered || captureMask)) return background;
    return Object.freeze({...(background ?? captureThreeBackground(THREE, scene)), clustered,
      ...(captureMask ? {spotMask: camera.layers.mask, spotLayers: stagedSpots && spots > 1} : {})});
  }
  // Native preparation may start after the application has replaced the
  // environment. An accepted null is a selection too, never a live fallback.
  function captureEnvironment(renderer, scene, backgroundState) {
    if (scene.isScene !== true) return backgroundState;
    return Object.freeze({...backgroundState, environment: renderer.lighting.enabled === false ? null : scene.environment});
  }
  const sceneLighting = 1, skyLighting = 2;
  function environmentProfile(scene, backgroundState) {
    const environment = backgroundState && Object.hasOwn(backgroundState, 'environment')
      ? backgroundState.environment : (backgroundState?.webglScene ?? scene).environment;
    if (environment || resolvedAutoIbl !== 'none') return sceneLighting;
    // Only the display bridge can borrow the backdrop. Keep this key distinct
    // so a target prepared without lighting can later acquire an explicit map.
    if (!forwardStudio || autoIbl === 'none' || scene.environmentNode || (backgroundState ?? scene).backgroundNode ||
        backgroundState && Object.hasOwn(backgroundState, 'environment')) return 0;
    const sky = backgroundState ? backgroundState.background : scene.background;
    return sky?.isTexture && !sky.isRenderTargetTexture && !sky.isVideoTexture &&
      (sky.mapping === THREE.EquirectangularReflectionMapping ||
       sky.isCubeTexture && sky.mapping === THREE.CubeReflectionMapping) ? skyLighting : 0;
  }
  /** Cheap, per-frame profile of scene-level features that select bridge options. */
  function sceneKey(renderer, scene, backgroundState, shadowOverride) {
    const isScene = scene.isScene === true;
    if (backgroundState?.nativeSceneProfile) return backgroundState.nativeSceneProfile.key;
    const selected = backgroundState ? backgroundState.background : scene.background;
    const background = isScene && selected !== null && selected !== undefined && !selected.isColor;
    const env = isScene ? environmentProfile(scene, backgroundState) : 0;
    const explicitShadowOn = shadowOverride ?? Boolean(backgroundState?.shadowMapEnabled ?? renderer.shadowMap.enabled);
    const stagingShadowOn = !resolvedVisualPreset.isParity && resolvedVisualStaging !== 'none' && isScene;
    const shadowOn = explicitShadowOn || stagingShadowOn;
    const csm3Tag = usesCsm3Shadow(scene, explicitShadowOn, backgroundState) ? ':csm3' : '';
    const revZTag = renderer._internalReversedZ && !backgroundState?.nativeSceneProfile ? ':revz' : '';
    return `${isScene && scene.fog ? 1 : 0}${env}${background ? 1 : 0}${shadowOn ? 1 : 0}${renderer._needsGlobalClipping?.(backgroundState) ? 1 : 0}${csm3Tag}${revZTag}${backgroundState?.clustered ? ':clusters' : ''}${backgroundState?.spotLayers ? ':spots' : ''}`;
  }
  /** Collect subtrees hidden (visible === false) at render-call time for offscreen
   * WebGL target passes (e.g. Reflector/Refractor/CubeCamera) so hidden self-sampling
   * objects are excluded during deferred or immediate preparation and projection. */
  function collectHiddenObjects(root, request, maxNodes = 16384) {
    let hidden = null;
    // Uploads can change a later subtree, or hide an already selected one.
    // The accepted preorder owns both public groups and private mesh views.
    const projected = request.materialFrame?.instanceFrame;
    if (projected?.projectedMaterials) {
      for (const [object, visible] of projected.visibility)
        if (!visible) (hidden ??= new Set()).add(object);
      return hidden;
    }
    const stack = [[root, false]], seen = new Set();
    while (stack.length) {
      const [object, parentHidden] = stack.pop();
      if (!object || typeof object !== 'object' || seen.has(object)) continue;
      seen.add(object);
      if (seen.size > maxNodes) break;
      const isHidden = parentHidden || object.visible === false;
      if (isHidden) (hidden ??= new Set()).add(object);
      else if (object.isLight) (request.visibleLights ??= []).push(object);
      const children = object.children;
      if (Array.isArray(children)) {
        for (let i = children.length - 1; i >= 0; i--) stack.push([children[i], isHidden]);
      }
    }
    return hidden;
  }
  /** Preparation-time traversal for options that depend on materials. */
  function needsClipping(scene, overrideMaterial = scene.isScene === true ? scene.overrideMaterial : null, nodeFrame = null, materialFrame = null, excludedObjects = null) {
    if (nodeFrame?.sceneHierarchy) return false;
    const state = material => materialFrame?.materials.get(material) ?? material;
    let clipping = false;
    const inspect = object => {
      // A queued native render owns its visibility selection. Hidden source
      // objects must not force material admission during later preparation.
      if (nodeFrame?.excludedObjects?.has(object) || materialFrame?.excludedObjects?.has(object) || excludedObjects?.has(object)) return;
      for (let ancestor = object; ancestor; ancestor = ancestor.parent)
        if (nodeFrame?.bundleObjects?.has(ancestor)) return;
      const material = materialFrame?.objects.has(object) ? materialFrame.objects.get(object)
        : nodeFrame?.materialArrays?.get(object) ?? object.material;
      if (Array.isArray(material)) {
        for (let i = 0; i < material.length; i++) if (state(material[i])?.clippingPlanes?.length) {
          clipping = true; break;
        }
      } else if (state(material)?.clippingPlanes?.length) clipping = true;
    };
    if (nodeFrame?.capturedHierarchy?.has(scene)) {
      const stack = [scene];
      while (stack.length && !clipping) {
        const object = stack.pop();
        inspect(object);
        const children = nodeFrame.capturedHierarchy.get(object);
        if (children) for (let i = children.length - 1; i >= 0; i--) stack.push(children[i]);
      }
    } else scene.traverse(inspect);
    if (state(overrideMaterial)?.clippingPlanes?.length) clipping = true;
    return clipping;
  }
  // r186 WebGPURenderer applies material clipping planes without a renderer-level
  // opt-in; there are no renderer-global clipping planes on this path.
  const clippingControls = Object.freeze({planes: Object.freeze([]), localClippingEnabled: true});

  // compileAsync has no draw packets yet. A selected native background
  // still fixes the depth convention of the pass shared with the room.
  function useReversedZ(owner, destination, nodes) {
    return owner._internalReversedZ === true && destination === owner &&
      !nodes?.sceneHierarchy && !nodes?.background && !(nodes?.draws?.length > 0);
  }

  /** Multi-scene renderer handed to the owned canvas session. */
  function createDispatcher(owner, destination = owner) {
    return (device, attachments, {signal}) => {
      const entries = new Map();
      let depthClears;
      // The optional fixed draw table is visible to both shader stages.
      // Compatibility devices can expose storage to compute alone. Keep
      // source InstancedMesh draws independent of automatic draw grouping.
      const {maxStorageBuffersPerShaderStage: storage, maxStorageBuffersInVertexStage: vertex,
        maxStorageBuffersInFragmentStage: fragment, maxInterStageShaderVariables: varyings} = device.limits;
      const storageDraws = storage >= 1 && (vertex ?? storage) >= 1 && (fragment ?? storage) >= 1 && varyings >= 11;
      const warmRows = destination === owner && classOptions.pretranslatedShaders?.length ? new Map() : null;
      let disposed = false;
      const dispatcher = {
        forwardMrt: Boolean(attachments.mrtGbuffer),
        forwardStudio: forwardStudio && destination === owner,
        get disposed() { return disposed; },
        get failed() { for (const e of entries.values()) if (e.bridge.failed) return true; return false; },
        get diagnostics() {
          return Object.freeze({scenes: entries.size,
            bridges: [...entries.values()].map(e => e.bridge.diagnostics)});
        },
        entry(scene) { return entries.get(scene) ?? null; },
        retire(scene) { const entry = entries.get(scene); if (entry) { entries.delete(scene); entry.bridge.dispose(); } },
        render({scene, camera, overrideMaterial, matricesUpdated, nodeFrame, backgroundState, materialFrame, excludedObjects, sortState, onDrawCallbacks, clearOnly, frameReversedZ}, frame, framebuffer, depthbuffer, taaJitter = null, phase = 'all', temporalShadow = null) {
          const entry = entries.get(scene);
          if (!entry) fail('PREPARE', 'Scene has not been prepared');
          entry.surfaceLight?.setFramePressure(temporalShadow?.roomPressure === true);
          if (entry.glRows && (frame.viewport || frame.scissor)) {
            // The captured rectangles are top-down and already clipped. Reflect
            // them at submission so retries and source-visible values stay intact.
            const reflect = ([x, y, w, h, ...depth]) => [x, frame.targetSize[1] - y - h, w, h, ...depth];
            frame = Object.create(null, Object.getOwnPropertyDescriptors(frame));
            if (frame.viewport) frame.viewport = reflect(frame.viewport);
            if (frame.scissor) frame.scissor = reflect(frame.scissor);
          }
          // Studio can reverse depth for a fixed pass but a native node
          // shader still uses source depth. An explicit clear was already
          // submitted. If its first consumer changes convention, express
          // the same accepted value at pass start, before viewport/scissor.
          const trackDepth = destination === owner && owner._internalReversedZ && depthbuffer && phase !== 'transparent';
          const clear = trackDepth && !clearOnly && depthClears?.get(depthbuffer);
          if (clear && clear.reversed !== frameReversedZ && frame.depthLoadOp === 'load')
            frame = {...frame, depthLoadOp: 'clear', clearDepth: clear.value};
          entry.bridge.render(camera, frame, {overrideMaterial, matricesUpdated, nodeFrame, backgroundState, materialFrame, excludedObjects, sortState, framebuffer, depthbuffer, onDrawCallbacks,
            rendererShadowMapEnabled: Boolean(backgroundState?.shadowMapEnabled ?? owner.shadowMap.enabled),
            ...(taaJitter ? {taaJitter} : {}), ...(phase && phase !== 'all' ? {phase} : {}),
            ...(temporalShadow ? {
              temporalFrameIndex: temporalShadow.temporalFrameIndex,
              taaEnabled: temporalShadow.taaEnabled,
              ...(temporalShadow.hillaireSkyView ? {hillaireSkyView: temporalShadow.hillaireSkyView} : {}),
              ...(temporalShadow.mipLodBias ? {mipLodBias: temporalShadow.mipLodBias} : {}),
              ...(temporalShadow.hizCuller ? {
                hizCuller: temporalShadow.hizCuller,
                hizCullLogDepth: temporalShadow.hizCullLogDepth === true,
                hizCullLogDepthMode: temporalShadow.hizCullLogDepthMode ?? 'webgpu',
              } : {}),
              isCompositedAlpha: temporalShadow.isCompositedAlpha === true,
            } : {})}, temporalShadow?.continueScene, temporalShadow);
          if (trackDepth) {
            if (!clearOnly) depthClears?.delete(depthbuffer);
            else if (frame.depthLoadOp === 'clear')
              (depthClears ??= new WeakMap()).set(depthbuffer, {reversed: frameReversedZ, value: frame.clearDepth});
          }
          entry.lastDiagnostics = entry.bridge.diagnostics;
          // Split HDR phases share one private frame. The source submitted
          // both sets of primitives in the same render call.
          const counts = entry.lastDiagnostics.sourcePrimitives;
          if (counts && phase === 'opaque' && temporalShadow) temporalShadow.opaquePrimitives = counts;
          if (counts && phase === 'transparent' && temporalShadow?.opaquePrimitives) {
            const opaque = temporalShadow.opaquePrimitives;
            entry.lastDiagnostics = {...entry.lastDiagnostics, sourcePrimitives: {
              calls: opaque.calls + counts.calls, triangles: opaque.triangles + counts.triangles,
              lines: opaque.lines + counts.lines, points: opaque.points + counts.points,
            }};
          }
          return entry;
        },
        async prepare() {
          // Only the current request is installed while preparation can await.
          // Other queued fullscreen roots may still hold an earlier pass state.
          const root = destination._preparationRoot;
          const wanted = root ? [[root, destination._wanted.get(root)]] : destination._wanted;
          for (const [scene, key] of wanted) {
            const passOptions = root === scene ? destination._preparationOptions : undefined;
            const overrideMaterial = passOptions ? passOptions.overrideMaterial : scene.isScene === true ? scene.overrideMaterial : null;
            const clipping = needsClipping(scene, overrideMaterial, passOptions?.nodeFrame, passOptions?.materialFrame, passOptions?.excludedObjects) || owner._needsGlobalClipping?.(passOptions?.backgroundState) === true;
            const previous = entries.get(scene);
            const glRows = destination === owner ? owner._glHistoryRows(owner._hdr, passOptions?.canvasFrameToken ?? null) : glTargetRows;
            // Only warm the active canvas layout. Real draws look up exact
            // WGSL in the same device cache and still await validation.
            if (warmRows && owner._hdrVisualPreset === !resolvedVisualPreset.isParity && !warmRows.has(glRows)) {
              const programs = [];
              warmRows.set(glRows, programs);
              const rows = glRows ? 'gl' : 'webgpu';
              for (const {name, variants, materialSites} of classOptions.pretranslatedShaders) {
                const variant = variants.find(v => v.forwardMrt === dispatcher.forwardMrt && v.program.reflection.rows === rows);
                if (!variant) continue;
                // Transient pre-load sources have no independent material site.
                if (materialSites !== 0) programs.push(variant.program);
                for (const stage of ['vertex', 'fragment']) {
                  try { gpuProgramModule(device, {code: variant.program[stage], label: `${name}/warmup/${stage}`}); }
                  catch { /* Failed modules are evicted. Retry only if a draw requests this source. */ }
                }
              }
            }
            const sourceScene = scene.isScene === true;
            const enhance = !resolvedVisualPreset.isParity && (!forwardStudio || destination === owner &&
              (owner._shaderEncodedOutput ? owner._hdrVisualPreset : owner._usesVisualPipelineCanvas()));
            // A cold or explicit compilation may precede the light walk.
            const selectedBackground = passOptions?.backgroundState ? passOptions.backgroundState.background : scene.background;
            const acceptedSky = passOptions?.materialFrame?.roomSky;
            const internalReversedZ = useReversedZ(owner, destination, passOptions?.nodeFrame);
            const state = passOptions?.backgroundState;
            const profile = state?.pendingRoom ? state.pendingRoom(device.limits, acceptedSky) : state?.roomProfile;
            const room = enhance && forwardStudio && sourceScene && typeof device.createComputePipeline === 'function' &&
              device.limits?.maxStorageBuffersPerShaderStage >= 2 && (profile === undefined
                ? roomCandidate(scene, selectedBackground, device.limits, acceptedSky, {shapes: owner._roomShapes}) : profile);
            // r186 stops updating a disabled map but keeps the last texture
            // for materials whose compiled program still samples it.
            const shadowToggle = previous && previous.key !== key && !enhance && owner._shaderEncodedOutput &&
              previous.key === sceneKey(owner, scene, state, !(state?.shadowMapEnabled ?? owner.shadowMap.enabled)) &&
              previous.bridge.hasShadowMap;
            if (previous && (previous.key === key || shadowToggle) && previous.internalReversedZ === internalReversedZ &&
                previous.glRows === glRows && (previous.clipping || !clipping) &&
                fitsRoom(previous.room, room) && !previous.bridge.failed) {
              const {privateSnapshot, canvasFrameToken, ...bridgeOptions} = passOptions ?? {};
              await previous.bridge.prepare(passOptions ? bridgeOptions : undefined);
              if (shadowToggle) previous.key = key;
              continue;
            }
            // A changed feature profile selects different bridge pipelines.
            // Retire the old owner only after the replacement is published.
            const background = sourceScene && selectedBackground && !selectedBackground.isColor;
            // The captured background and live structural options must select
            // the same profile during preparation and submission.
            const liveKey = sceneKey(owner, scene, passOptions?.backgroundState);
            const env = sourceScene ? environmentProfile(scene, passOptions?.backgroundState) : 0;
            const backgroundLighting = env === skyLighting && enhance && (!room || room.singlePlane);
            const surfaceLight = room ? createSurfaceLight(device,room,owner._roomMaps,owner._roomSkies,owner._roomShapes) : null;
            // A second scene can use the same Texture without asking Three
            // to publish new pixels. Only the renderer owns that history.
            const textureState = sourceScene && (sharedWebGLMaps || enhance && forwardStudio)
              ? owner._textureHistory.textures : undefined;
            if (textureState && forwardStudio) textureState.rememberEmitter ??=
              rememberPanelEmission.bind(null, owner._roomMaps, owner._roomShapes, owner._shaderEncodedOutput);
            let bridge;
            try { bridge = await createGpuThreeScene(device, scene, {
              // Geometry/mesh-count caps follow the binding capacity; the byte budgets
              // (deformation/instance) stay the scene owner's defaults and bound memory.
              maxGeometries: maxBindings, maxDeformedMeshes: Math.min(maxBindings, 4096), maxInstanceMeshes: Math.min(maxBindings, 4096),
              ...sceneLimits,
              autoHiZ: hizCulling === undefined,
              // Source renderers have no texture budget: bound residency by a
              // device-scale default (1 GiB) rather than the bridge's 128 MiB.
              textureState, texture: {maxTextureBytes: 1024 * 1024 * 1024,
                ...(sharedWebGLMaps && textureState ? {maxTextures: Math.min(65536, Math.max(256, maxBindings))} : {}),
                ...(!enhance ? {} : {
                  minAnisotropy: resolvedVisualPreset.textures.minAnisotropy,
                  visualConditioning: true,
                }),
                ...sceneLimits.texture},
              three: THREE, signal, maxBindings, overrideMaterial, nodeFrame: passOptions?.nodeFrame ?? null,
              backgroundState: passOptions?.backgroundState, materialFrame: passOptions?.materialFrame, excludedObjects: passOptions?.excludedObjects ?? null,
              sourceAttributeCallbacks: owner._shaderEncodedOutput === true,
              fullscreenPass: !!passOptions?.privateSnapshot && scene.isMesh === true &&
                scene.geometry.attributes.position.count <= 6,
              instanceHistory: owner._shaderEncodedOutput && !passOptions?.privateSnapshot ? owner._passInstances.history : null,
              textures: owner._targets.bindingsFor(destination === owner ? null : destination.target,
                owner._shaderEncodedOutput ? owner._framebufferBindings(sceneLimits.textures) : sceneLimits.textures,
                owner._shaderEncodedOutput ? texture => owner._programFrame?.passTextureEntries?.get(texture) : null),
              renderer: {...attachments, instancing: storageDraws, renderBundles: true, maxDraws, glRows,
                createUniformPageAllocator: owner._rustUniformOwner?.createUniformPageAllocator,
                fixedMaterials: destination === owner ? classOptions.fixedMaterials : undefined,
                preparedPrograms: warmRows?.get(glRows),
                deferDrawArena: resolvedVisualPreset.isParity || forwardStudio,
                ...(surface ? {visualQuality:surface} : !enhance ? {} : {visualQuality: {
                  ...resolvedVisualPreset.material,
                  presetName: resolvedVisualPreset.name,
                  forwardStudio,
                  ...(forwardStudio ? {fixtures: {capture:createFixtureCapture(),select:selectFixtures}} : {}),
                  // WebGL allocates an alpha-capable context even for opaque
                  // displays. Respect the app's alpha request and the live clear.
                  ...(forwardStudio && resolvedVisualStaging === 'full' && !owner.alpha
                    ? {daylightSky: !room?.water, ...(!room ? {studioFootprint:createStudioFootprint()} : {})} : {}),
                  ...(surfaceLight ? {surfaceLight} : {}),
                  pennerSss: !forwardStudio || skinScattering, scatterThrough,
                  internalReversedZ,
                  bulbHighlights: true,
                  spotLayers: passOptions?.backgroundState?.spotLayers === true,
                  ...(passOptions?.backgroundState?.clustered ? {clusters: await import('./gpu_clustered_lighting.mjs')} : {}),
                  taaEnabled: !forwardStudio && resolvedVisualPreset.taa.enabled,
                  aerialPerspective: Boolean(resolvedVisualPreset.atmosphere?.enabled),
                }}),
                ...(destination !== owner || owner._hdr || !owner._shaderEncodedOutput ? {} : {outputTransfer: 'srgb'})},
              textureTransforms: true, alphaMaps: true,
              // ShaderMaterial programs (WebGLRenderer semantics) on the WebGL surface.
              program: owner._shaderEncodedOutput && (destination !== owner || !owner._hdr || owner._hdrVisualPreset) ? destination._programSupport ??= createThreeProgramSupport({three: THREE,
                pmrem: ({three, device, bindingOf}) => (owner._webglPMREM ??= createThreeProgramPMREM({three, device,
                  recorded: (texture, generate, cube) => owner._programFrame?.[cube ? 'cubeMaps' : 'pmrem']?.get(texture) ??
                    (generate && owner._recordWebGLEnvironment(null, texture, cube))})).forScene(bindingOf),
                shadows: createThreeProgramShadows, transmission: createThreeProgramTransmission,
                prepared: classOptions.pretranslatedShaders,
                shadowState: owner._programShadowState ??= createThreeProgramShadowState({three: THREE}),
                instanceMorphTexture: texture => owner._registerInstanceMorphTexture(texture),
                state: () => ({toneMapping: owner.toneMapping, toneMappingExposure: owner.toneMappingExposure, outputColorSpace: owner.outputColorSpace,
                  canvasOutput: destination === owner && !owner._hdrVisualPreset,
                  forwardStudio: forwardStudio && destination === owner && owner._hdrVisualPreset,
                  surfaceLighting: !!surface,
                  studioReflections: destination === owner && owner._hdrVisualPreset,
                  forwardMrt: destination === owner && owner._hdrVisualPreset && destination._dispatcher?.forwardMrt,
                  pixelRatio: owner._pixelRatio, height: owner._height, shadowMap: owner.shadowMap, shadowMapType: owner.shadowMap.type, renderer: owner,
                  logarithmicDepthBuffer: owner.logarithmicDepthBuffer === true,
                  reversedDepthBuffer: owner.reversedDepthBuffer === true,
                  floatLinear: device.features?.has?.('float32-filterable') === true, ...owner._programFrame,
                  // Offscreen color transfer is independent of the raster row
                  // order. Only shadow/PMREM maps use renderTarget:true.
                  // Native sRGB attachments perform their own transfer function.
                  // Keep source point-material size/scale uniforms tied to the
                  // renderer's pixel ratio and logical height, even offscreen.
                  ...(destination === owner && !owner._hdrVisualPreset ? {} : {toneMapping: NoToneMapping, outputColorSpace: THREE.LinearSRGBColorSpace})})}) : null,
              fog: passOptions?.backgroundState?.nativeSceneProfile ? null : sourceScene && scene.fog ? {} : null,
              environment: passOptions?.backgroundState?.nativeSceneProfile
                ? null
                : env === sceneLighting || backgroundLighting
                  ? (!enhance
                    ? {}
                    : {
                        autoIbl: resolvedAutoIbl,
                        backgroundLighting,
                        autoIblIntensity: resolvedVisualPreset.environment.autoIblIntensity,
                        scattering: resolvedVisualPreset.environment.scattering,
                        foldFlatAmbient: resolvedFoldFlatAmbient,
                        indirectAlbedoCap: resolvedVisualPreset.environment.indirectAlbedoCap,
                        presetName: resolvedVisualPreset.name,
                        skyBackdrop: skyBackdrop === true,
                        isCompositedAlpha: owner._compositedAlpha() === true,
                      })
                  : null,
              background: background ? {} : null,
              shadow: ((passOptions?.backgroundState?.nativeSceneProfile?.shadows ?? passOptions?.backgroundState?.shadowMapEnabled ?? owner.shadowMap.enabled) || (enhance && resolvedVisualStaging !== 'none' && sourceScene && !passOptions?.backgroundState?.nativeSceneProfile))
                ? (!enhance ? {} : {
                    filter: resolvedVisualPreset.shadows.filter,
                    texelSnap: resolvedVisualPreset.shadows.texelSnapCascades,
                    staticCache: resolvedVisualPreset.shadows.staticCache,
                    stagingMode: resolvedVisualStaging,
                    rendererShadowMapEnabled: Boolean(passOptions?.backgroundState?.shadowMapEnabled ?? owner.shadowMap.enabled),
                    ...(usesCsm3Shadow(scene, Boolean(passOptions?.backgroundState?.shadowMapEnabled ?? owner.shadowMap.enabled), passOptions?.backgroundState) ? {
                      csm3: true,
                      csm3Lambda: resolvedVisualPreset.shadows.cascadeLambda,
                      csm3LightSize: resolvedVisualPreset.shadows.lightSize,
                      csm3Temporal: resolvedVisualPreset.shadows.temporalPcss,
                    } : {}),
                  })
                : {rendererShadowMapEnabled: false},
              clipping: clipping || previous?.clipping ? owner._clippingControls ?? clippingControls : null,
            }); } catch (error) {
              // The scene gained/lost fog, environment or background while the
              // bridge was being created: the next preparation round rebuilds it.
              if (error?.code === 'THREE_SCENE_SCENE' && sceneKey(owner, scene, passOptions?.backgroundState) !== liveKey) continue;
              throw error;
            }
            if (disposed) { bridge.dispose(); return; }
            entries.set(scene, {bridge, key: liveKey, room, surfaceLight, textureState, internalReversedZ, glRows, clipping: clipping || !!previous?.clipping, lastDiagnostics: null});
            previous?.bridge.dispose();
          }
        },
        async whenIdle(fence) { await Promise.all([...entries.values()].map(e => e.bridge.whenIdle(fence))); },
        dispose() {
          if (disposed) return;
          disposed = true;
          for (const e of entries.values()) e.bridge.dispose();
          entries.clear();
        },
      };
      destination._dispatcher = dispatcher;
      return dispatcher;
    };
  }

  class WebGPURenderer {
    constructor(parameters = {}) {
      const sourcePrototype = exactBackend && overriddenInitPrototype(this);
      if (sourcePrototype) {
        if (typeof exactInit !== 'function') fail('ROUTE', 'An overridden init requires an exact backend with its source init method');
        const retained = new exactBackend(...arguments);
        retainedInitReceivers.add(retained);
        // Keep prototype changes live: Settings can restore the captured init
        // after constructing this instance. An application assignment still
        // creates its ordinary own method, just as inherited writable init did.
        if (!Object.hasOwn(retained, 'init')) {
          const bridge = Object.create(Object.getPrototypeOf(retained), {
            init: {
              configurable: true,
              get() { return Reflect.get(sourcePrototype, 'init', this); },
              set(value) { Object.defineProperty(this, 'init', {value, configurable: true, writable: true, enumerable: true}); },
            },
          });
          Object.setPrototypeOf(retained, bridge);
        }
        return retained;
      }
      if (exactBackend && !hasWebGPUHost(defaultGpu)) return new exactBackend(...arguments);
      if (exactBackend && requiresSourceParameters(parameters, ['forceWebGL', 'context']))
        return new exactBackend(...arguments);
      if (!parameters || typeof parameters !== 'object') fail('OPTIONS', 'Expected renderer parameters');
      // Choose the owner before other option getters can mutate the selectors.
      // Source-selected constructors receive the untouched original arguments.
      if (!exactBackend && (parameters.forceWebGL || parameters.context))
        fail('ROUTE', 'forceWebGL or a supplied context selects the exact backend route, not this renderer');
      for (const key of Object.keys(parameters)) if (!(this._parameterNames?.() ?? PARAMETERS).has(key)) fail('OPTIONS', `Unknown renderer parameter: ${key}`);
      const {
        canvas = null, antialias = false, alpha = true, depth = true, stencil = false, samples = 0,
        logarithmicDepthBuffer = false, reversedDepthBuffer = false,
      } = parameters;
      this.isRenderer = true;
      this.isWebGPURenderer = true;
      this.isF3DRenderer = true;
      this._canvases = createThreeRendererCanvases(THREE, this, canvas ?? THREE.createCanvasElement(), fail, webgl);
      this.autoClear = true;
      this.autoClearColor = true;
      this.autoClearDepth = true;
      this.autoClearStencil = true;
      this.alpha = alpha;
      this.depth = depth;
      this.stencil = stencil;
      this.antialias = antialias;
      this._samples = samples || (antialias === true ? 4 : 0);
      this.logarithmicDepthBuffer = logarithmicDepthBuffer;
      this.reversedDepthBuffer = reversedDepthBuffer;
      this.outputColorSpace = SRGBColorSpace;
      this.toneMapping = NoToneMapping;
      this.toneMappingExposure = 1;
      this.sortObjects = true;
      this._opaqueSort = null;
      this._transparentSort = null;
      this.opaque = true;
      this.transparent = true;
      this.shadowMap = {enabled: false, transmitted: false, type: THREE.PCFShadowMap};
      this.lighting = THREE.Lighting ? new THREE.Lighting() : {enabled: true};
      // The source node library instance (registrations such as addLight are
      // recorded on the real object). The F3D bridge evaluates admitted light
      // and material classes itself; unadmitted classes still fail explicitly.
      if (typeof THREE.StandardNodeLibrary === 'function') this.library = new THREE.StandardNodeLibrary();
      if (webgl) this._programShadowState = createThreeProgramShadowState({three: THREE});
      this.xr = {enabled: false, isPresenting: false, cameraAutoUpdate: true, getEnvironmentBlendMode: () => undefined};
      // r186 constructs both eye cameras and the public ArrayCamera even
      // outside XR. Their UUIDs and object IDs precede application allocations.
      if (typeof THREE.ArrayCamera === 'function' && typeof THREE.PerspectiveCamera === 'function') {
        const eye = () => {
          const camera = new THREE.PerspectiveCamera();
          camera.viewport = new THREE.Vector4();
          camera.matrixWorldAutoUpdate = false;
          return camera;
        };
        const _cameraL = eye(), _cameraR = eye(), _cameraXR = new THREE.ArrayCamera();
        Object.assign(this.xr, {_cameraL, _cameraR, _cameras: [_cameraL, _cameraR], _cameraXR,
          getCamera() { return this._cameraXR; }});
      }
      const nativeGeometries = new Map(), trackedTextures = new Set();
      // Keep the source disposal order when a lost device retires the upload,
      // storage, depth and framebuffer owners before Texture.dispose().
      const releaseLostImage = ({target}) => {
        if (lostTextureInfo.has(this.info) && trackedTextures.has(target)) this.info.destroyTexture(target);
      };
      let disposedGeometries = new WeakSet(), wireframeIndices = new WeakMap();
      const releaseGeometry = ({target}) => {
        const record = nativeGeometries.get(target);
        if (!nativeGeometries.delete(target)) return;
        disposedGeometries.add(target);
        target.removeEventListener('dispose', releaseGeometry);
        this.info.memory.geometries--;
        if (target.index) this.info.destroyAttribute(target.index);
        const edges = wireframeIndices.get(target);
        if (edges) {
          this.info.destroyAttribute(edges);
          wireframeIndices.delete(target);
        }
        for (const attribute of Object.values(target.attributes)) this.info.destroyAttribute(attribute);
        if (record.initial?.retired)
          for (const [, attribute] of record.initial.named) this.info.destroyAttribute(attribute);
        if (record.extra) for (const attribute of record.extra) this.info.destroyAttribute(attribute);
      };
      this._trackNativeGeometry = (geometry, selected, privateInputs, initial) => {
        // Geometries.initGeometry installs the listener only once. Reusing
        // a disposed geometry recreates attributes without recounting it.
        const first = !nativeGeometries.has(geometry) && !disposedGeometries.has(geometry);
        let record;
        if (first) {
          geometry.addEventListener('dispose', releaseGeometry);
          nativeGeometries.set(geometry, record = {initial});
          this.info.memory.geometries++;
        }
        if (!selected) return;
        for (const {name, attribute, owner, gpu, wireframe} of selected) {
          if (gpu || privateInputs?.has(owner)) continue;
          if (wireframe) {
            // Geometries.getIndex replaces the generated edges independently
            // of the mesh's fill index. Queued draws keep their old snapshots.
            const previous = wireframeIndices.get(geometry);
            if (previous !== attribute) {
              if (previous) this.info.destroyAttribute(previous);
              wireframeIndices.set(geometry, attribute);
            }
          } else if (first && name !== null && !Object.hasOwn(geometry.attributes, name)) {
            (record.extra ??= []).push(attribute);
          }
          if (this.info.memoryMap.has(attribute)) continue;
          if (name === null) this.info.createIndexAttribute(attribute);
          else this.info.createAttribute(attribute);
        }
      };
      this.info = {
        autoReset: true, calls: 0, frame: 0,
        render: {calls: 0, frameCalls: 0, drawCalls: 0, triangles: 0, points: 0, lines: 0, timestamp: 0},
        compute: {calls: 0, frameCalls: 0, timestamp: 0},
        // Public WebGPU Info follows source allocations. Renderer-private
        // capacities remain available through f3d.sessionDiagnostics.
        memory: Object.fromEntries(['attributes', 'attributesSize', 'geometries', 'indexAttributes', 'indexAttributesSize',
          'indirectStorageAttributes', 'indirectStorageAttributesSize', 'programs', 'programsSize', 'readbackBuffers',
          'readbackBuffersSize', 'renderTargets', 'storageAttributes', 'storageAttributesSize', 'textures', 'texturesSize',
          'uniformBuffers', 'uniformBuffersSize', 'total'].map(key => [key, 0])),
        // F3D's own namespace: native submissions are not source draw counts.
        f3d: {
          route: 'general-webgpu',
          computeLoss: null,
          deferredRenders: 0,
          presentedRenders: 0,
          offscreenRenders: 0,
          nativeDrawCalls: 0,
          preparations: 0,
          visualPreset: surface ? {name:'surface-lighting', pipeline:'surface-lighting',
            isParity:false, allowParityBenchmarkClaim:false, output:'source', fixedMaterials:surface} :
            resolvedVisualPreset.isParity ? visualPresetInfo : { ...visualPresetInfo, staging: null },
          visualPipeline: null,
          autoIbl: null,
          idle: null,
          hud: () => formatF3dDiagnosticHud(this.info),
        },
        memoryMap: new WeakMap(),
        // r186 Info estimates the public image, even for a one-pixel default
        // or a shared Source. Native allocation limits use the upload pool.
        _getTextureMemorySize(texture) {
          if (texture.isCompressedTexture) return 1;
          const {type, format, mipmaps} = texture;
          const component = [THREE.ShortType, THREE.UnsignedShortType, THREE.HalfFloatType].includes(type) ? 2
            : [THREE.IntType, THREE.UnsignedIntType, THREE.FloatType].includes(type) ? 4 : 1;
          const channels = [THREE.AlphaFormat, THREE.RedFormat, THREE.RedIntegerFormat, THREE.DepthFormat, THREE.DepthStencilFormat].includes(format) ? 1
            : [THREE.RGFormat, THREE.RGIntegerFormat].includes(format) ? 2
            : [THREE.RGBFormat, THREE.RGBIntegerFormat].includes(format) ? 3 : 4;
          const stride = [THREE.UnsignedShort4444Type, THREE.UnsignedShort5551Type].includes(type) ? 2
            : [THREE.UnsignedInt248Type, THREE.UnsignedInt5999Type, THREE.UnsignedInt101111Type].includes(type) ? 4
            : channels * component;
          const width = texture.width || 1, height = texture.height || 1;
          const depth = texture.isCubeTexture ? 6 : texture.depth || 1;
          let size = width * height * depth * stride;
          if (mipmaps?.length) {
            for (let i = 0; i < mipmaps.length; i++) {
              const mip = mipmaps[i];
              size += mip.data ? mip.data.byteLength : (mip.width || Math.max(1, width >> i)) *
                (mip.height || Math.max(1, height >> i)) * depth * stride;
            }
          } else if (texture.generateMipmaps) size *= 1.333;
          return Math.round(size);
        },
        createTexture(texture, size = this._getTextureMemorySize(texture)) {
          this.memoryMap.set(texture, size);
          this.memory.textures++;
          this.memory.texturesSize += size;
          this.memory.total += size;
        },
        destroyTexture(texture) {
          const size = this.memoryMap.get(texture);
          if (!this.memoryMap.delete(texture)) return;
          if (trackedTextures.delete(texture)) texture.removeEventListener('dispose', releaseLostImage);
          this.memory.textures--;
          this.memory.texturesSize -= size;
          this.memory.total -= size;
        },
        // A source lifetime can span several physical versions. Its owner
        // releases only the Info entry it published, including across reset.
        _trackTexture(texture, owner, size) {
          if (this.memoryMap.has(texture)) return;
          this.createTexture(texture, size);
          trackedTextures.add(texture);
          texture.addEventListener('dispose', releaseLostImage);
          owner.memoryMap = this.memoryMap;
        },
        _releaseTexture(texture, owner) {
          if (owner.memoryMap === this.memoryMap && !lostTextureInfo.has(this)) this.destroyTexture(texture);
          owner.memoryMap = null;
        },
        _createBuffer(buffer, type, size) {
          this.memoryMap.set(buffer, {size, type});
          this.memory[type]++;
          this.memory[type + 'Size'] += size;
          this.memory.total += size;
        },
        _createAttribute(attribute, type) {
          const data = attribute.isInterleavedBufferAttribute ? attribute.data : attribute;
          this._createBuffer(attribute, type, data.array?.byteLength ?? data.count * data.itemSize * 4);
        },
        createAttribute(attribute) { this._createAttribute(attribute, 'attributes'); },
        createIndexAttribute(attribute) { this._createAttribute(attribute, 'indexAttributes'); },
        createStorageAttribute(attribute) { this._createAttribute(attribute, 'storageAttributes'); },
        createIndirectStorageAttribute(attribute) { this._createAttribute(attribute, 'indirectStorageAttributes'); },
        createUniformBuffer(buffer) { this._createBuffer(buffer, 'uniformBuffers', buffer.byteLength); },
        createReadbackBuffer(buffer) { this._createBuffer(buffer, 'readbackBuffers', buffer.maxByteLength); },
        destroyReadbackBuffer(buffer) { this._destroyBuffer(buffer); },
        destroyUniformBuffer(buffer) { this._destroyBuffer(buffer); },
        destroyAttribute(attribute) { this._destroyBuffer(attribute); },
        _destroyBuffer(buffer) {
          const entry = this.memoryMap.get(buffer);
          if (!entry) return;
          this.memoryMap.delete(buffer);
          this.memory[entry.type]--;
          this.memory[entry.type + 'Size'] -= entry.size;
          this.memory.total -= entry.size;
        },
        createProgram(program) {
          // r186 estimates program memory by source length, independently
          // of compiled module storage or F3D's private shader cache budget.
          const size = program.code.length;
          this.memoryMap.set(program, size);
          this.memory.programs++;
          this.memory.programsSize += size;
          this.memory.total += size;
        },
        destroyProgram(program) {
          const size = this.memoryMap.get(program) ?? 0;
          this.memoryMap.delete(program);
          this.memory.programs--;
          this.memory.programsSize -= size;
          this.memory.total -= size;
        },
        update(object, count, instanceCount) {
          this.render.drawCalls++;
          if (object.isMesh || object.isSprite) this.render.triangles += instanceCount * (count / 3);
          else if (object.isPoints) this.render.points += instanceCount * count;
          else if (object.isLineSegments) this.render.lines += instanceCount * (count / 2);
          else if (object.isLine) this.render.lines += instanceCount * (count - 1);
          else sourceError('WebGPUInfo: Unknown object type.');
        },
        reset() {
          if (webgl) this.render.calls = 0;
          this.render.drawCalls = this.render.frameCalls = this.compute.frameCalls = 0;
          this.render.triangles = this.render.points = this.render.lines = 0;
        },
        dispose() {
          this.reset();
          for (const geometry of nativeGeometries.keys()) geometry.removeEventListener('dispose', releaseGeometry);
          nativeGeometries.clear();
          for (const texture of trackedTextures) texture.removeEventListener('dispose', releaseLostImage);
          trackedTextures.clear();
          disposedGeometries = new WeakSet();
          wireframeIndices = new WeakMap();
          this.calls = this.render.calls = this.compute.calls = 0;
          this.render.timestamp = this.compute.timestamp = 0;
          for (const key in this.memory) this.memory[key] = 0;
          this.memoryMap = new WeakMap();
        },
      };
      this._parameters = {...parameters};
      if (webgl) Object.freeze(this._parameters);
      else {
        this._parameters.alpha = alpha;
        if (this._parameters.requiredLimits === undefined) this._parameters.requiredLimits = {};
      }
      this._clearColor = new THREE.Color(0, 0, 0);
      this._clearAlpha = alpha === true ? 0 : 1;
      this._clearDepth = 1;
      this._clearStencil = 0;
      this._pixelRatio = 1;
      this._idleTracker = !resolvedVisualPreset.isParity && resolvedIdleRefine
        ? createIdleRefinementTracker({enabled: true, maxSamples: idleMaxSamples})
        : null;
      this._lastIdleSnapshot = null;
      const govOpts = adaptiveGovernor && typeof adaptiveGovernor === 'object' ? adaptiveGovernor : {};
      this._governor = createAdaptiveQualityGovernor({
        ...govOpts,
        visualPreset: resolvedVisualPreset.name,
        enabled: !resolvedVisualPreset.isParity && Boolean(adaptiveGovernor) && govOpts.enabled !== false,
        initialRenderScale: resolvedRenderScale,
      });
      this._governorFrame = this._governorEpoch = 0;
      this._width = this.domElement.width;
      this._height = this.domElement.height;
      // Source CanvasTarget viewport/scissor: logical units, top-left origin on
      // WebGPU, scaled by the pixel ratio at render time.
      this._viewport = new THREE.Vector4(0, 0, this._width, this._height);
      this._viewportDepth = [0, 1];
      this._scissor = new THREE.Vector4(0, 0, this._width, this._height);
      this._scissorTest = false;
      this._clearScene = null;
      this._renderTarget = null;
      this._outputRenderTarget = null;
      this._outputQuads = new Map();
      this._outputQuadLeases = new WeakMap();
      this._targetDepthInitialized = new WeakSet();
      this._outputBufferType = parameters.outputBufferType ?? parameters.colorBufferType ?? THREE.HalfFloatType;
      this._activeCubeFace = 0;
      this._activeMipmapLevel = 0;
      this._targetLifetime = new AbortController();
      this._targets = createThreeRenderTargets(THREE, {getDevice: () => this._device, flipY: targetTextureFlipY, glRows: glTargetRows, info: this.info});
      this._passSnapshots = createThreePassSnapshots(THREE, {targets: this._targets});
      this._passInstances = createThreePassInstances(THREE, {maxBytes: sceneLimits.maxInstanceBytes ?? 128 * 1024 * 1024,
        maxMeshes: sceneLimits.maxInstanceMeshes ?? Math.min(maxBindings, 4096)});
      this._passShadows = createThreePassShadows(THREE);
      this._programUniformSnapshots = createThreeProgramUniformSnapshots(THREE, {maxMaterials: maxBindings});
      this._nodeProgramSupport = null;
      this._nodeBackgrounds = null;
      this._nodeBundles = null;
      this._nodeCaptureDepth = 0;
      this._nativeRenderDepth = 0;
      this._fullscreenPass = false;
      this._fullscreenCanvases = new WeakMap();
      this._nativeClearColors = new Map();
      this._occlusionContext = null;
      this._occlusionContexts = new WeakMap();
      this._occlusionObjects = new WeakSet();
      this._nodeCaptureBytes = 0;
      this._materialCaptureValues = 0;
      if (forwardStudio || sharedWebGLMaps) {
        const history = this._textureHistory = rendererTextureHistory(webgl && this.info);
        if (sharedWebGLMaps) {
          history.textures.webglInfo = this.info;
          this._passInstances.history.watchTexture = history.watch;
          history.textures.watchMap = t => this._programFrame?.textureLifetimes?.get(t) ?? history.watch(t);
        }
        if (forwardStudio) {
          this._roomShapes = history.shapes;
          this._roomMaps = history.maps;
          this._roomSkies = history.skies;
        }
        this._pendingDataMaps = history.pending;
        this._dataMapBytes = 0;
      }
      this._nodeRaster = new Map();
      this._renderObjectFunction = null;
      this._currentRenderObjectFunction = null;
      this._handleObjectFunction = null;
      this._cacheShadowNodes = new WeakMap();
      this._currentSourceMaterial = null;
      this._mrt = null;
      this._isDeviceLost = false;
      this.onDeviceLost = this._onDeviceLost;
      this.onError = this._onError;
      this._initialized = false;
      this._isPreCompiling = false;
      this._initPromise = null;
      this._session = null;
      this._dispatcher = null;
      this._device = null;
      this._ownsDevice = false;
      this._releaseDeviceEvents = null;
      this._rebuild = false;
      this._preparing = null;
      this._hdr = false;
      this._sourceCanvasOutput = false;
      this._srgbView = true;
      this._outputProfileKey = null;
      this._canvasColorSpace = 'srgb';
      this._wanted = new Map();
      this._shaderCompilations = new WeakMap();
      this._pending = [];
      this._drain = null;
      this._deferredError = null;
      if (webgl) {
        this._animationCallback = null;
        this._animationHandle = null;
        this._animationTick = null;
        this._animationHost = globalThis.self;
      } else this._animation = null;
      this._disposed = false;
      this._disposePromise = null;
      this._transfers = createThreeRendererTransfers(this, F3DRendererError, {maxBytes: maxTransferBytes, maxRequests: maxTransfers, glTargetRows});
      Object.defineProperties(this.info.f3d, {
        pendingTransfers: {enumerable: true, get: () => this._transfers.pendingRequests},
        pendingTransferBytes: {enumerable: true, get: () => this._transfers.allocatedBytes},
        sessionDiagnostics: {enumerable: true, get: () => this._session?.diagnostics ?? null},
        pretranslatedShaders: {enumerable: true, get: () => this._programSupport?.pretranslatedShaders ?? []},
        ...(loadRustCore ? {rustCore: {enumerable: true, get: () => this._rustUniformOwner?.getTelemetry() ??
          Object.freeze({enabled: true, initialized: false, component: 'program-uniform-allocation'})}} : {}),
      });
      // Read each included adapter's counters on demand. The renderer retains
      // no scene here, and a Rust allocation never counts as a loop update.
      for (const key of ['transformBatchDiagnostics', 'eulerUpdateDiagnostics', 'instancedMatrixUpdateDiagnostics',
        'geometryBoundsDiagnostics', 'skeletonUpdateDiagnostics', 'animationActionDiagnostics', 'marchingCubesDiagnostics']) {
        const read = Object.getOwnPropertyDescriptor(classOptions, key)?.value;
        if (typeof read === 'function') Object.defineProperty(this.info.f3d, key, {value: read});
      }
      this._renderUid = 0;
      const timestamps = this._timestamps = createThreeTimestampQueries({getDevice: () => this._device, autoResolve: true,
        enabled: () => this._backend?.trackTimestamp === true, signal: this._targetLifetime.signal, warn: THREE.warnOnce});
      this._backend = Object.defineProperties(createThreeBackendOperations(this), Object.getOwnPropertyDescriptors({isWebGPUBackend: true, isF3DBackend: true, device: null, trackTimestamp: parameters.trackTimestamp === true,
        renderer: null, parameters: this._parameters, domElement: this._canvasTarget.domElement,
        getDomElement() { return this.domElement; },
        get context() { return this.renderer._nativeCanvasContext(); },
        getContext() { return this.context; },
        async getArrayBufferAsync(attribute, target = null, offset = 0, count = -1) {
          return await this.attributeUtils.getArrayBufferAsync(attribute, target, offset, count);
        },
        attributeUtils: {
          getArrayBufferAsync(attribute, target = null, offset = 0, count = -1) {
            return this.backend._renderer._readStorageBuffer(attribute, target, offset, count);
          },
        },
        async copyTextureToBuffer(texture, x, y, width, height, faceIndex) {
          return this.textureUtils.copyTextureToBuffer(texture, x, y, width, height, faceIndex);
        },
        textureUtils: {
          async copyTextureToBuffer(texture, x, y, width, height, faceIndex) {
            const renderer = this.backend._renderer;
            const selected = renderer._readingTarget;
            const face = faceIndex === undefined ? 0 : faceIndex;
            if (selected && selected.texture === texture)
              return renderer._readTargetPixels(selected.target, {x, y, width, height, colorIndex: selected.index, face});
            const target = renderer._targets.getTextureTarget(texture);
            if (!target) return renderer._transfers.readTexture(texture, {x, y, width, height, face});
            return renderer._readTargetPixels(target, {x, y, width, height, colorIndex: target.textures.indexOf(texture), face});
          },
        },
        get coordinateSystem() { return THREE.WebGPUCoordinateSystem; },
        // WebGPU applies the scissor when encoding each pass. The public
        // CanvasTarget holds the value even before a pass exists.
        setScissorTest() {},
        isOccluded(context, object) { return context.occluded?.has(object); },
        hasFeature(name) {
          const mapped = Object.hasOwn(R186_GPU_FEATURE_MAP, name) ? R186_GPU_FEATURE_MAP[name] : name;
          return this.device.features?.has(mapped) ?? false;
        },
        compatibilityMode: null, utils: {getSampleCount: webGPUSampleCount,
          getPreferredCanvasFormat: () => this._preferredFormat ?? (this._parameters.outputType === THREE.HalfFloatType ?
            'rgba16float' : this._parameters.outputType === THREE.UnsignedByteType ? 'bgra8unorm' :
            canvasGpu(this.domElement)?.getPreferredCanvasFormat?.() ?? 'bgra8unorm')},
        // WebGPUBackend exposes the API independently of query enablement.
        get hasTimestamp() { return true; },
        capabilities: {getMaxAnisotropy() { return 16; },
          getUniformBufferLimit() { return this.backend.device.limits.maxUniformBufferBindingSize; }},
        hasTimestampQuery: timestamps.hasTimestampQuery, getTimestampUID: timestamps.getTimestampUID,
        getTimestamp: timestamps.getTimestamp,
        getTimestampFrames: type => type === 'render' || type === 'compute' ? timestamps.getTimestampFrames(type) : [],
        async resolveTimestampsAsync(type = 'render') {
          if (!this.trackTimestamp) {
            THREE.warnOnce?.('WebGPURenderer: Timestamp tracking is disabled.');
            return;
          }
          if (type === 'render' || type === 'compute') return this.renderer?._resolveTimestamps(type);
        },
        delete: target => this._canvases.forget(target),
        updateSize: () => this._canvases.noteResize(),
        // Like the pinned WebGPU backend, there is no shared GL state cache to
        // reset. Accepted render/compute requests and their resources stay live.
        resetState() {}}));
      this._backend.capabilities.backend = this._backend;
      this._backend.attributeUtils.backend = this._backend;
      this._backend.textureUtils.backend = this._backend;
      // The source frame clock (Animation advances it once per loop tick).
      this._nodes = {nodeFrame: typeof THREE.NodeFrame === 'function' ? new THREE.NodeFrame() : {frameId: 0, time: 0, deltaTime: 0, update() { this.frameId++; }}};
      this._inspector = typeof THREE.InspectorBase === 'function' ? new THREE.InspectorBase() : inspectorStub();
      this._inspector.setRenderer(this);
      this.debug = {
        checkShaderErrors: true, diagnostics: {keywords: false},
        onNodeBuilderCreated: null, onShaderError: null,
        getShaderAsync: async (scene, camera, object) => {
          // Keep the public compile call, its scene lifecycle and rejection
          // behavior. Inspection reads the prepared owner and submits no draw.
          await this.compileAsync(object, camera, scene);
          const bridge = this._shaderCompilations.get(object);
          const material = scene.overrideMaterial || object.material;
          const shader = bridge?.getShader(object, material);
          if (shader) return shader;
          // The pinned debug API also asks its node manager for shader state
          // when public compilation projected no draw (visibility, layers or
          // frustum culling). Construct that state without changing the object,
          // running draw updates or submitting a preview render.
          const lights = [], collect = value => {
            if (value.isLight && value.layers.test(camera.layers)) lights.push(value);
          };
          walkVisibleObjects(object, collect);
          if (scene !== object) walkVisibleObjects(scene, collect);
          const target = this._renderTarget || this._outputRenderTarget;
          const programs = this._nodeProgramSupport ??= createThreeNodePrograms({maxPrograms: maxBindings, ...nodePrograms,
            three: THREE, renderer: this, snapshotSharedUniform, shareInstanceAttributes: true});
          const program = programs.compile(material, object, {scene, camera, lights,
            colorAttachmentCount: target?.textures.length ?? 1, lightingEnabled: this.lighting?.enabled !== false,
            // As in compileAsync, build the default transparent pass with the
            // original DoubleSide still restored. This state is not submitted.
            compilation: true, sidePass: material.transparent && material.side === THREE.DoubleSide && !material.forceSinglePass});
          return {fragmentShader: program.fragment, vertexShader: program.vertex};
        },
      };
    }
    set inspector(value) {
      this._inspector?.setRenderer(null);
      this._inspector = value;
      this._inspector.setRenderer(this);
    }
    get inspector() { return this._inspector; }
    _onDeviceLost(info) {
      let message = `THREE.WebGPURenderer: ${info.api} Device Lost:\n\nMessage: ${info.message}`;
      if (info.reason) message += `\nReason: ${info.reason}`;
      sourceError(message);
      this._isDeviceLost = true;
    }
    _onError(info) {
      let message = `WebGPURenderer: Uncaptured ${info.api} ${info.type}`;
      if (info.message) message += `: ${info.message}`;
      sourceError(message);
    }
    hasFeature(name) {
      if (this.isWebGPURenderer && !this._initialized)
        throw new Error('THREE.Renderer: .hasFeature() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      if (webgl && !this._device) return false;
      return this.backend.hasFeature(name);
    }
    async hasFeatureAsync(name) {
      THREE.warnOnce?.('Renderer: "hasFeatureAsync()" has been deprecated. Use "hasFeature()" and "await renderer.init();" when creating the renderer.');
      await this.init();
      return this.hasFeature(name);
    }
    async resolveTimestampsAsync(type = 'render') {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (!this._initialized) await this.init();
      return this.backend.resolveTimestampsAsync(type);
    }
    async _resolveTimestamps(type) {
      // Resolve at this FIFO position, after already accepted native passes.
      // Mapping the result never holds later render/compute submissions up.
      const issue = () => this._timestamps.resolveForInspector(type, sourceError);
      const duration = await (this._drain || this._preparing || this._timestampScope
        ? new Promise((resolve, reject) => this._enqueue({readback: true, issue, resolve, reject}))
        : issue());
      if (duration !== undefined) this.info[type].timestamp = duration;
      return duration;
    }

    get domElement() { return this._canvasTarget.domElement; }
    get initialized() { return this._initialized; }
    hasInitialized() { return this._initialized; }
    get coordinateSystem() { return this.backend.coordinateSystem; }
    get isOutputTarget() { return this._renderTarget === null || this._renderTarget === this._outputRenderTarget; }
    get currentToneMapping() { return this.isOutputTarget ? this.toneMapping : NoToneMapping; }
    _workingColorSpace() { return this._shaderEncodedOutput ? THREE.LinearSRGBColorSpace :
      THREE.ColorManagement?.workingColorSpace ?? THREE.LinearSRGBColorSpace; }
    get currentColorSpace() { return this.isOutputTarget ? this.outputColorSpace : this._workingColorSpace(); }
    get needsFrameBufferTarget() { return this.currentToneMapping !== NoToneMapping || this.currentColorSpace !== this._workingColorSpace(); }
    get samples() { return this._samples; }
    get currentSamples() {
      if (this._renderTarget) return this._renderTarget.samples;
      return this.needsFrameBufferTarget || this._fullscreenPass ? 0 : this.samples;
    }
    get backend() { return this._backend; }

    init() {
      if (retainedInitReceivers.has(this)) return exactInit.call(this);
      if (this._initPromise) return initResult(this._initPromise);
      // Publish the pending initialization before any host hook can reenter.
      let resolve, reject;
      const pending = this._initPromise = new Promise((yes, no) => { resolve = yes; reject = no; });
      try { resolve(this._init()); }
      catch (error) {
        // A foreign receiver or synchronous override can throw before a
        // promise is returned. Preserve the throw and settle any nested caller.
        this._initPromise = null;
        pending.catch(() => {});
        reject(error);
        throw error;
      }
      return initResult(pending);
    }
    async _init() {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this.stencil && !this.depth) fail('UNSUPPORTED', 'Stencil framebuffers currently require a depth attachment');
      this._backend.renderer = this;
      // r186 WebGPUBackend awaits super.init(renderer) before reading the
      // device options. The renderer is visible immediately, the device isn't.
      if (!webgl) await undefined;
      const p = this._backend.parameters;
      if (p.outputType !== undefined && ![THREE.UnsignedByteType, THREE.HalfFloatType].includes(p.outputType))
        fail('UNSUPPORTED', 'Native canvas output requires unsigned-byte or half-float storage');
      if (this.isWebGPURenderer && ![THREE.UnsignedByteType, THREE.HalfFloatType, THREE.FloatType].includes(this._outputBufferType))
        fail('UNSUPPORTED', 'Output buffers require unsigned-byte, half-float or float texture storage');
      const signal = this._targetLifetime.signal;
      let rejectStopped, releaseInitLoss, initLoss, sharedWasm, pendingDevice;
      const stopped = new Promise((_, reject) => { rejectStopped = reject; });
      stopped.catch(() => {});
      const live = () => {
        if (signal.aborted) throw signal.reason;
        if (initLoss) throw initLoss;
      };
      const abort = () => rejectStopped(signal.reason);
      const wait = promise => Promise.race([promise, stopped]);
      // Watch the device as soon as it arrives, including the interval while
      // a Rust preparation region drains before ownership can be published.
      const watchDevice = device => {
        // r186 delivers the application callback even if loss is already
        // settled when requestDevice returns. Subscribe before the init guard.
        if (this.isWebGPURenderer) this._releaseDeviceEvents = observeRendererDevice(this, device);
        const lost = device.lost;
        if (!lost?.then) return;
        const stop = error => { initLoss = error; rejectStopped(error); };
        releaseInitLoss = subscribeGpuDeviceLoss(lost,
          info => stop(new GpuCanvasError('DEVICE_LOST', info?.message ?? 'Device lost')), stop);
      };
      signal.addEventListener('abort', abort, {once: true});
      try {
      live();
      // The renderer owns one device for its lifetime so the output path can be
      // rebuilt (tone mapping on/off) without losing it. A supplied device is borrowed.
      if (p.device) {
        this._device = p.device;
        watchDevice(this._device);
      } else {
        const gpu = canvasGpu(this.domElement);
        if (!gpu || typeof gpu.requestAdapter !== 'function') fail('UNAVAILABLE', 'WebGPU is unavailable in this host');
        // Consume the startup adapter at most once, before any concurrent
        // init can request a second device from the same adapter.
        const powerPreference = p.powerPreference;
        const ready = firstAdapter?.gpu === gpu && !powerPreference ? firstAdapter.adapter : null;
        if (ready) firstAdapter = undefined;
        const adapter = ready ?? await wait(gpu.requestAdapter(this.isWebGPURenderer
          ? {powerPreference, featureLevel: 'compatibility', xrCompatible: this.xr.enabled}
          : powerPreference ? {powerPreference} : {}));
        live();
        if (!adapter) fail('UNAVAILABLE', 'No WebGPU adapter is available');
        // As r186 WebGPUBackend: request every GPUFeatureName the adapter supports.
        const requiredFeatures = [...new Set([...R186_GPU_FEATURES.filter(f => adapter.features?.has?.(f)), ...(p.requiredFeatures ?? [])])];
        // WebGL RGB DXT1 needs opaque alpha even on BC1's transparent codeword.
        if (this.isWebGLRenderer && requiredFeatures.includes('texture-compression-bc') &&
            adapter.features?.has?.('texture-component-swizzle') && !requiredFeatures.includes('texture-component-swizzle'))
          requiredFeatures.push('texture-component-swizzle');
        // Under opt-in visual presets, request up to 64 B/sample color-attachment budget when supported
        // so 6-attachment extended Thin-MRT v1.5 (rg11b10ufloat emissive) activates on Chrome & Safari.
        const requiredLimits = {...(p.requiredLimits ?? {})};
        if (!resolvedVisualPreset.isParity &&
            requiredLimits.maxColorAttachmentBytesPerSample === undefined &&
            Number.isSafeInteger(adapter.limits?.maxColorAttachmentBytesPerSample) &&
            adapter.limits.maxColorAttachmentBytesPerSample >= 40) {
          requiredLimits.maxColorAttachmentBytesPerSample = Math.min(adapter.limits.maxColorAttachmentBytesPerSample, 64);
        }
        const issue = () => {
          live();
          return Promise.resolve(adapter.requestDevice({requiredFeatures, requiredLimits})).then(device => {
            if (signal.aborted) { device.destroy(); throw signal.reason; }
            pendingDevice = device;
            watchDevice(device);
          });
        };
        if (rustDevice) {
          sharedWasm = await wait(loadRustCore());
          live();
          if (typeof sharedWasm?.f3d_request_device !== 'function')
            fail('RUST_CORE_WASM_ABI', 'Missing device preparation binding');
          // The region observes abort itself. Racing it here could let
          // dispose() complete before its last child has stopped.
          await sharedWasm.f3d_request_device(requiredFeatures.filter(name => typeof name === 'string'),
            Array.from(adapter.features), requiredLimits, adapter.limits, signal, issue);
        } else await wait(issue());
        live();
        if (!pendingDevice) fail('UNAVAILABLE', 'Device preparation returned without a GPUDevice');
        if (rustDevice) this.info.f3d.devicePreparation = 'rust-wasm-asupersync';
        this._device = pendingDevice; this._ownsDevice = true;
        pendingDevice = null;
      }
      this._backend.device = this._device;
      if (this.isWebGPURenderer) {
        // Like WebGPUBackend.init, consult the enabled device, including a
        // borrowed one. Explicit RenderTargets retain their own sample count.
        this._backend.compatibilityMode = this._device.features?.has('core-features-and-limits') === false;
        if (this._backend.compatibilityMode) this._samples = 0;
        this._backend.trackTimestamp &&= this._backend.hasFeature('timestamp-query');
      }
      if (loadRustCore) {
        sharedWasm ??= await wait(loadRustCore());
        live();
        this._rustUniformOwner = createRustUniformPageOwner(sharedWasm);
      }
      // Synchronous WebGL PMREM captures can precede device acquisition. Bind
      // their accepted geometry histories before any renderer bridge uploads.
      this._passSnapshots.bindDevice(this._device);
      if (webgl) this._passInstances.history.device = this._device;
      if (this._governor.enabled && !forwardStudio) {
        if (this._timestamps.supported) {
          this._governorQueries = createThreeTimestampQueries({getDevice: () => this._device,
            enabled: () => true, signal: this._targetLifetime.signal, maxQueries: 2, maxFrames: 1});
        } else this.observeVisualGovernorSample({unavailable: 'FeatureNotEnabled'});
      }
      const autoExtendedHdr = !resolvedVisualPreset.isParity &&
        resolvedVisualPreset.output.preferExtendedHdr === true &&
        p.outputType === undefined &&
        typeof globalThis.matchMedia === 'function' &&
        globalThis.matchMedia('(dynamic-range: high)').matches === true;
      this._preferredFormat = autoExtendedHdr ? 'rgba16float' : this._backend.utils.getPreferredCanvasFormat();
      const outputProfile = this._captureOutputProfile(this.outputColorSpace,
        !this._shaderEncodedOutput && !this._usesVisualPipelineCanvas() && this.needsFrameBufferTarget);
      const hdr = !outputProfile.sourceCanvasOutput && this._wantsHdr(this._toneMapping());
      if (!forwardStudio && !resolvedVisualPreset.isParity && typeof this._device?.createComputePipelineAsync === 'function' &&
          (!this._shaderEncodedOutput || !this._webglVisualReason('none'))) {
        let wasm = sharedWasm ?? suppliedWasm;
        if (!wasm && loadVisualWasm) {
          try { wasm = await wait(initializeVisualRuntime(loadVisualWasm)); }
          catch (error) {
            live();
            if (requireRustWasm) throw error;
            this.info.f3d.visualWasmError = error.message;
          }
          live();
        }
        // F3D-VQ2.10: retired legacy skyBackdrop storage-buffer detour!
        // Texture-native Hillaire multi-scatter sky + 32^3 aerial perspective run
        // directly in createGpuTextureVisualPipeline with zero storage ingress.
        const vpPromise = createGpuTextureVisualPipeline(this._device, {
          signal,
          visualPreset: resolvedVisualPreset.name,
          agxLook: resolvedAgxLook,
          sampleCount: resolvedVisualPreset.taa?.enabled && (this._shaderEncodedOutput || this._usesVisualPipelineCanvas()) ? 1 : null,
          wasm,
          outputFormat: 'rgba16float',
          enableAutoExposure: false,
          enableAtmosphere: Boolean(resolvedVisualPreset.atmosphere?.enabled || skyBackdrop || resolvedAutoIbl === 'sky-dome' || resolvedAutoIbl === 'twilight'),
          shaderF16: resolvedVisualPreset.isParity ? false : shaderF16,
        }).then(
          vp => {
            if (signal.aborted || this._disposed || initLoss) {
              vp.dispose();
              return null;
            }
            return vp;
          },
          err => {
            if (signal.aborted || this._disposed) return null;
            throw err;
          },
        );
        this._visualPipeline = await wait(vpPromise);
        this.info.f3d.visualPipeline = this._visualPipeline;
        if (this._visualPipeline?.zeroStorageIngress && wasm?.WasmVisualTelemetry)
          this.info.f3d.visualTimings = createVisualPassTimings(this._device, wasm);
      }
      live();
      await wait(this._createSession(hdr, this._canvasSrgbView(this.outputColorSpace, hdr, outputProfile),
        this.getCanvasTarget(), this._bufferSize(), this.domElement, outputProfile));
      live();
      // r186 starts the passive clock before publishing initialization.
      if (!webgl) {
        this._animation = new Animation(this);
        this._animation.start();
        live();
      }
      this._initialized = true;
      return this;
      } catch (error) {
        // A failing Inspector hook may already have scheduled the next tick.
        if (this._animation) {
          try { this._animation.stop(); } catch { /* preserve initialization failure */ }
          this._animation = null;
        }
        // A failed session never transfers device ownership to a usable
        // renderer. Canvas children borrow that device and cannot retire it.
        this._visualPipeline?.dispose?.(); this._visualPipeline = null;
        this.info.f3d.visualPipeline = null;
        this.info.f3d.visualTimings?.dispose();
        this._releaseDeviceEvents?.(); this._releaseDeviceEvents = null;
        try { this._canvases.dispose(); }
        finally {
          pendingDevice?.destroy();
          this._rustUniformOwner?.dispose(); this._rustUniformOwner = null;
          if (this._ownsDevice) { this._ownsDevice = false; this._device.destroy(); }
        }
        throw signal.aborted ? signal.reason : error;
      } finally {
        releaseInitLoss?.();
        signal.removeEventListener('abort', abort);
      }
    }
    /** Canvas sessions present native source output quads or direct linear
     * draws. Native working color/depth history belongs to the source target
     * owner; WebGL's explicit HDR fallback retains its existing composition. */
    async _createSession(hdr, srgbView = this._canvasSrgbView(this.outputColorSpace, hdr),
      canvasTarget = this.getCanvasTarget(), canvasSize = this._bufferSize(), canvas = canvasTarget.domElement,
      outputProfile = this._captureOutputProfile()) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      const release = this._canvases.retain(canvasTarget, canvas);
      this._canvases.activate(canvasTarget, canvas);
      try {
      const sourceCanvasOutput = outputProfile?.sourceCanvasOutput === true;
      const webglPreset = this._shaderEncodedOutput && !resolvedVisualPreset.isParity;
      const visualReason = webglPreset ? this._webglVisualReason(this._toneMapping(this._programFrame?.toneMapping ?? this.toneMapping)) : null;
      this._hdrVisualPreset = Boolean(webglPreset && hdr && !visualReason);
      const taaVisualCanvas = !forwardStudio && !resolvedVisualPreset.isParity && resolvedVisualPreset.taa?.enabled === true &&
        (this._hdrVisualPreset || this._usesVisualPipelineCanvas());
      const sampleCount = sourceCanvasOutput || taaVisualCanvas ? 1 : webGPUSampleCount(this.samples);
      const useFloat32Depth = !resolvedVisualPreset.isParity && hdr && !this._shaderEncodedOutput && !this.logarithmicDepthBuffer && this.depth;
      const depthFormat = !this.depth
        ? null
        : useFloat32Depth
          ? (this.stencil ? (this._device?.features?.has?.('depth32float-stencil8') ? 'depth32float-stencil8' : 'depth24plus-stencil8') : 'depth32float')
          : (this.stencil ? 'depth24plus-stencil8' : 'depth24plus');
      this._hdrDepthFormat = depthFormat;
      this._internalReversedZ = Boolean(
        useFloat32Depth &&
        !this.reversedDepthBuffer &&
        (depthFormat === 'depth32float' || depthFormat === 'depth32float-stencil8'),
      );
      const [width, height] = canvasSize;
      const common = {device: this._device, signal: this._targetLifetime.signal};
      const format = this._preferredFormat ? {format: this._preferredFormat} : {};
      const extended = this._preferredFormat === 'rgba16float';
      // Half-float presentation has no sRGB attachment view. Its output pass
      // performs the selected transfer while keeping the source HDR range.
      const presentation = {...format, contextOwner: this._canvases.contextOwner, srgbView: srgbView && !extended,
        colorSpace: outputProfile?.canvasColorSpace ?? 'srgb',
        toneMappingMode: extended ? 'extended' : 'standard'};
      this._hdr = hdr;
      this._sourceCanvasOutput = sourceCanvasOutput;
      this._srgbView = srgbView;
      this._outputProfileKey = outputProfile?.key ?? null;
      this._canvasOutputKey = outputProfile?.canvasKey ?? null;
      this._canvasColorSpace = outputProfile?.canvasColorSpace ?? 'srgb';
      this._dispatcher = null;
      const factory = createDispatcher(this);
      const session = hdr
        ? await createGpuHdrCanvasRenderer(canvas, factory, {...common,
          target: {width, height, ...presentation, alphaMode: this._compositedAlpha() ? 'premultiplied' : 'opaque'},
          renderTarget: {depthFormat, sampleCount, format: this._outputBufferFormat()},
          outputColorSpace: outputProfile?.transfer ?? (srgbView ? 'srgb' : 'linear'),
          ...(outputProfile?.matrix ? {outputColorMatrix: outputProfile.matrix} : {}),
          ...(forwardStudio ? {dither: resolvedVisualPreset.output.dither,
            reversedDepthBuffer: this.reversedDepthBuffer === true || this._internalReversedZ === true,
            logarithmicDepthBuffer: this.logarithmicDepthBuffer === true,
            forwardExposure: this._hdrVisualPreset || this._usesVisualPipelineCanvas()} :
            resolvedVisualPreset.isParity || webglPreset && !this._hdrVisualPreset ? {} : {
            visualPreset: resolvedVisualPreset.name,
            visualTimings: this.info.f3d.visualTimings,
            ...(this._visualPipeline && !this._visualPipeline.disposed ? {visualPipeline: this._visualPipeline} : {}),
            reversedDepthBuffer: this.reversedDepthBuffer === true || this._internalReversedZ === true,
            logarithmicDepthBuffer: this.logarithmicDepthBuffer === true,
            logarithmicDepthMode: this._shaderEncodedOutput ? 'webgl' : 'webgpu',
            skyBackdrop: skyBackdrop === true,
            dither: resolvedVisualPreset.output.dither,
            agxLook: resolvedAgxLook,
            renderScale: this._renderScale ?? resolvedRenderScale,
            shaderF16: resolvedVisualPreset.isParity ? false : shaderF16,
            motionBlur: resolvedVisualPreset.isParity ? false : motionBlur,
            hizCulling: resolvedVisualPreset.isParity ? false : hizCulling !== false,
            ...(resolvedDof ? {dof: resolvedDof} : {}),
            ...(resolvedVisualStaging === 'ground' ? {studioGround: true} : {}),
          }),
          sourceOutput: extended || outputProfile?.sourceTransform === true,
          output: {toneMapping: this._toneMapping(this._programFrame?.toneMapping ?? this.toneMapping),
            exposure: this._programFrame?.toneMappingExposure ?? this.toneMappingExposure}})
        : await createGpuCanvasRenderer(canvas, !webgl && resolvedVisualPreset.isParity
          ? this._canvases.nativeFactory(canvas, factory) : factory, {...common, lazyAttachments: true,
          target: {width, height, depthFormat, sampleCount, ...presentation, displaySized: true,
            preserveDrawingBuffer: this._shaderEncodedOutput && this.preserveDrawingBuffer === true,
            frameHistory: this._shaderEncodedOutput === true,
            glHistoryRows: this._shaderEncodedOutput === true,
            premultiplyPresentation: this._straightAlphaCanvas === true,
            alphaMode: this._compositedAlpha() ? 'premultiplied' : 'opaque'}});
      if (this._disposed) { session.dispose(); fail('DISPOSED', 'Renderer was disposed during initialization'); }
      this._session = session;
      if (webglPreset) {
        const mode = session.diagnostics?.renderer?.mrtMode;
        this.info.f3d.visualPreset = {...visualPresetInfo, staging: null, webglVqAdmitted: this._hdrVisualPreset,
          ...(forwardStudio ? {autoExposure: session.diagnostics?.renderer?.autoExposureEnabled === true} : {}),
          ...(this._hdrVisualPreset
            ? {webglVqRoute: mode?.startsWith('mrt-v15-') ? 'core-mrt' : 'linear-hdr'}
            : {webglVqReason: visualReason ?? 'source-output'})};
      }
      this._canvases.save();
      } finally { release(); }
    }
    _release(dispose) {
      for (const cache of this._outputQuads.values()) dispose(() => cache.dispose());
      // The retained framebuffer-target listener releases its private target.
      // Source Renderer.dispose() also disposes custom output targets used as
      // framebuffer-cache keys; an unused output selector owns no such target.
      for (const target of this._frameBufferTargets?.keys() ?? [])
        if (target !== this._canvasTarget) dispose(() => target.dispose());
      dispose(() => this._targets.dispose());
      dispose(() => this._canvases.dispose());
      dispose(() => this._rustUniformOwner?.dispose());
      this._wanted.clear();
      dispose(() => this._textureHistory?.dispose());
      this._textureHistory = null;
      this._roomShapes = null;
      this._roomMaps = null;
      this._roomSkies = null;
      dispose(() => this._passSnapshots.dispose());
      dispose(() => this._passInstances.dispose());
      dispose(() => this._passShadows.dispose());
      dispose(() => this._programUniformSnapshots.dispose());
      dispose(() => this._nodeBackgrounds?.dispose()); this._nodeBackgrounds = null;
      this._nativeClearColors.clear();
      dispose(() => this._nodeProgramSupport?.dispose());
      this._nodeProgramSupport = null;
      dispose(() => this._programSupport?.dispose()); this._programSupport = null;
      dispose(() => this._programShadowState?.dispose()); this._programShadowState = null;
      dispose(() => this._nodeBundles?.dispose()); this._nodeBundles = null;
      dispose(() => this._occlusionQueries?.dispose());
      dispose(() => this._canvasTarget?.dispose());
      if (this._ownsDevice) { this._ownsDevice = false; dispose(() => this._device?.destroy()); }
    }

    /** WebGL has its own admission rules. Its enhanced linear output must
     * keep the program compiler available, unlike the sticky HDR fallback. */
    _usesVisualPipelineCanvas() {
      // A custom dispatcher may suppress or replace the source output quad.
      // Keep its real second pass in that case.
      return !resolvedVisualPreset.isParity && !this._shaderEncodedOutput &&
        !this._renderObjectFunction && usesMethod(this, 'renderObject', nativeRenderObject) &&
        !this._outputRenderTarget && this._renderTarget === null &&
        this._toneMapping() !== 'source';
    }
    _webglVisualReason(tone) {
      if (resolvedVisualPreset.isParity) return 'parity';
      if (tone === 'custom') return 'custom-tone-mapping';
      if (this._hdrFallback) return 'sticky-hdr-fallback';
      if (webglFramebufferCopy) return 'encoded-framebuffer-copy';
      if (this._webglOutput) return 'source-output-buffer';
      if (this.preserveDrawingBuffer || this._straightAlphaCanvas) return 'encoded-drawing-buffer';
      if (!forwardStudio && this._device && typeof this._device.createComputePipelineAsync !== 'function') return 'compute-unavailable';
      return null;
    }
    _wantsHdr(tone, space = this.outputColorSpace, workingColorSpace = this._workingColorSpace()) { return this._shaderEncodedOutput && !this._webglVisualReason(tone) ||
      !this._shaderEncodedOutput && tone !== 'source' &&
      (!resolvedVisualPreset.isParity || tone !== 'none' || space !== workingColorSpace) ||
      tone !== 'none' && tone !== 'custom' && this._hdrFallback === true; }
    _outputBufferFormat() {
      if (this._hdrVisualPreset) return 'rgba16float';
      return this._outputBufferType === THREE.UnsignedByteType ? 'rgba8unorm' :
        this._outputBufferType === THREE.FloatType ? 'rgba32float' : 'rgba16float';
    }
    setRenderScale(scale) {
      if (resolvedVisualPreset.isParity) return 1.0;
      const next = resolveRenderScale(scale, resolvedVisualPreset);
      if (next !== this.getRenderScale()) {
        this._governorEpoch++;
        this._governor.setRenderScale(next);
      }
      this._renderScale = next;
      this._idleTracker?.reset('render-scale');
      if (typeof this._session?.setRenderScale === 'function') {
        this._session.setRenderScale(next);
      }
      if (this.info.f3d.visualPreset) {
        this.info.f3d.visualPreset.renderScale = next;
      }
      return next;
    }
    getRenderScale() {
      return resolvedVisualPreset.isParity ? 1.0 : (this._renderScale ?? resolvedRenderScale);
    }
    _beginGovernorSample() {
      // One outstanding map per renderer. The public frame counter can be
      // reset or reused across several submissions, so use a private serial.
      const frame = ++this._governorFrame;
      if (this._governorPending) return null;
      const uid = 'governor:f' + frame;
      const queries = this._governorQueries;
      const sample = {frame, uid, session: this._session, device: this._device, epoch: this._governorEpoch};
      // The first writes() may allocate a query set inside the scene pass.
      // Optional instrumentation must never turn an allocation failure into
      // a failed draw. Leave the Inspector's own error handling untouched.
      let query;
      sample.timestamp = {
        get written() { return !!query && !sample.failed; },
        writes() {
          if (sample.failed) return;
          try {
            query ??= queries.begin('render', uid);
            return query.writes();
          } catch { sample.failed = true; }
        },
        validate: result => query?.validate(result),
        cancel: () => query?.cancel(),
      };
      this._governorPending = true;
      return sample;
    }
    async _finishGovernorSample(sample) {
      const queries = this._governorQueries;
      try {
        if (sample.failed) {
          queries.dispose();
          this._governorQueries = null;
          this.observeVisualGovernorSample({unavailable: 'TimestampAllocationFailed'});
          return;
        }
        if (!sample.raster) { sample.timestamp.cancel(); return; }
        await queries.resolve('render');
        if (this._disposed || sample.device !== this._device) return;
        const {session, raster, frame, uid} = sample;
        if (session !== this._session || session.failed || session.disposed ||
            sample.epoch !== this._governorEpoch || sample.version !== session.diagnostics.canvas?.version ||
            raster.width !== this.domElement.width || raster.height !== this.domElement.height ||
            !queries.hasTimestampQuery(uid)) {
          this.observeVisualGovernorSample({frame, unavailable: 'StaleFrame'});
          return;
        }
        const gpuMs = queries.getTimestamp(uid), nominalQuantizationUs = nominalTimestampGridUs();
        this.observeVisualGovernorSample({frame, gpuMs, raster, nominalQuantizationUs,
          probeRelighting: sample.probeRelighting,
          matchesNominalGrid: nominalQuantizationUs !== null && Math.round(gpuMs * 1e6) % (1000 * nominalQuantizationUs) === 0});
      } catch {
        // A failed readback must never fail or replay a submitted frame.
        queries.dispose();
        this._governorQueries = null;
        if (!this._disposed) this.observeVisualGovernorSample({unavailable: 'TimestampReadFailed'});
      } finally { this._governorPending = false; }
    }
    observeVisualGovernorSample(sample) {
      if (resolvedVisualPreset.isParity || !this._governor?.enabled) {
        return {changed: false, knobs: this._governor?.knobs ?? null, provenance: this._governor?.provenance ?? null};
      }
      const res = this._governor.observe(sample);
      if (res.changed && Number.isFinite(res.knobs?.renderScale)) {
        this.setRenderScale(res.knobs.renderScale);
      }
      if (this.info.f3d.visualPreset) {
        this.info.f3d.visualPreset.governor = res.provenance;
      }
      return res;
    }
    _captureOutputProfile(space = this.outputColorSpace, sourceCanvasOutput = false) {
      if (this._shaderEncodedOutput && (resolvedVisualPreset.isParity || this._webglVisualReason(this._toneMapping()))) {
        if (this._hdrFallback === true && space !== SRGBColorSpace)
          fail('UNSUPPORTED', 'Non-sRGB WebGL output requires the source material programs');
        const canvasColorSpace = this._drawingBufferColorSpace ?? 'srgb';
        const canvasKey = JSON.stringify([canvasColorSpace, this._drawingBufferVersion ?? 0]);
        return Object.freeze({space, canvasColorSpace, canvasKey,
          transfer: space === THREE.LinearSRGBColorSpace ? 'linear' : 'srgb', matrix: null, sourceOutput: false, sourceTransform: false,
          key: JSON.stringify([space, canvasKey])});
      }
      const management = THREE.ColorManagement, workingColorSpace = this._workingColorSpace();
      // With matching sRGB spaces r186 writes already encoded values directly
      // to an unorm view. Neither a transfer shader nor an sRGB view is needed.
      const encodedSRGB = workingColorSpace === SRGBColorSpace && space === SRGBColorSpace;
      if (management) {
        if (typeof workingColorSpace !== 'string' || !management.spaces[workingColorSpace])
          fail('UNSUPPORTED', `Native working color space is not registered: ${workingColorSpace}`);
        if (!encodedSRGB && management.getTransfer(workingColorSpace) !== THREE.LinearTransfer)
          fail('UNSUPPORTED', 'Native rendering requires a linear working color space');
      }
      let transfer = space === SRGBColorSpace ? 'srgb' : 'linear', matrix = null;
      const standard = space === SRGBColorSpace || space === THREE.LinearSRGBColorSpace;
      // RenderOutputNode delegates to ColorSpaceNode, which skips both the
      // primary conversion and transfer when color management is disabled.
      const enabled = management?.enabled !== false;
      if (!enabled || space === THREE.NoColorSpace) transfer = 'linear';
      else if (management) {
        if (typeof space !== 'string' || !management.spaces[space])
          fail('UNSUPPORTED', `Native output color space is not registered: ${space}`);
        const sourceTransfer = management.getTransfer(space);
        if (sourceTransfer !== THREE.LinearTransfer && sourceTransfer !== THREE.SRGBTransfer)
          fail('UNSUPPORTED', 'Native output color spaces require the source linear or sRGB transfer');
        transfer = !encodedSRGB && sourceTransfer === THREE.SRGBTransfer ? 'srgb' : 'linear';
        if (management.getPrimaries(workingColorSpace) !== management.getPrimaries(space)) {
          // Preserve the pinned node's matrix construction and column ordering,
          // rather than substituting a separately derived color-science matrix.
          const elements = management._getMatrix(new THREE.Matrix3(), workingColorSpace, space).elements;
          if (elements.length !== 9 || elements.some(value => typeof value !== 'number' || !Number.isFinite(Math.fround(value))))
            fail('UNSUPPORTED', 'Native output conversion requires a finite 3x3 color matrix');
          matrix = Object.freeze(Array.from(elements));
        }
      } else if (!standard) fail('UNSUPPORTED', `Native output color space is not registered: ${space}`);
      // An explicitly selected source transform owns the entire output curve.
      // Automatic P3 presentation only changes the final primaries. It needs
      // the same plain canvas view, while studio keeps its exposure and tone map.
      const sourceTransform = encodedSRGB || !standard || !enabled || matrix !== null;
      const autoDisplayP3 = !resolvedVisualPreset.isParity &&
        resolvedVisualPreset.output.preferDisplayP3 === true &&
        Boolean(resolvedVisualPreset.output.outputColorMatrix) &&
        enabled && !encodedSRGB &&
        space === SRGBColorSpace &&
        matrix === null &&
        typeof globalThis.matchMedia === 'function' &&
        globalThis.matchMedia('(color-gamut: p3)').matches === true;
      const canvasColorSpace = autoDisplayP3 ? 'display-p3' : this._shaderEncodedOutput ? this._drawingBufferColorSpace ?? 'srgb' : 'srgb';
      if (autoDisplayP3) {
        matrix = resolvedVisualPreset.output.outputColorMatrix;
      }
      const sourceOutput = sourceTransform || autoDisplayP3;
      return Object.freeze({space, workingColorSpace, canvasColorSpace, transfer, matrix, sourceOutput, sourceTransform, sourceCanvasOutput,
        ...(this._shaderEncodedOutput ? {canvasKey: JSON.stringify([canvasColorSpace, this._drawingBufferVersion ?? 0])} : {}),
        key: JSON.stringify([space, workingColorSpace, canvasColorSpace, transfer, matrix, sourceOutput, sourceCanvasOutput])});
    }
    // Source RenderPipeline writes its output transform in the graph and sets
    // working-linear output to suppress a second transfer. Each queued frame
    // captures the attachment view separately from the live renderer property.
    _canvasSrgbView(space = this.outputColorSpace, hdr = this._wantsHdr(this._toneMapping()),
      outputProfile = this._captureOutputProfile(space)) {
      // Registered source output writes its encoded values to the plain canvas
      // view. r186 leaves GPUCanvasContext's display color space at default sRGB;
      // selecting another shader output space does not reconfigure its gamut.
      return this._shaderEncodedOutput ? hdr : !outputProfile.sourceCanvasOutput &&
        space === SRGBColorSpace && !outputProfile.sourceOutput;
    }
    /** Whether the canvas composites with the page by alpha. WebGLRenderer (r186)
     * always creates an alpha:true context; its `alpha` option only sets the
     * default clear alpha, so shader-written alpha and setClearAlpha show. */
    _compositedAlpha() { return this.alpha === true || this._contextAlpha === true; }
    _toneMapping(toneMapping = this.toneMapping) {
      if (this._shaderEncodedOutput && toneMapping === THREE.CustomToneMapping) {
        // A linear fallback framebuffer cannot become shader-encoded history
        // without losing or reinterpreting its retained color/depth contents.
        if (this._hdrFallback === true) fail('UNSUPPORTED', 'Custom tone mapping cannot replace whole-image HDR fallback');
        return 'custom';
      }
      const name = TONE_MAPPINGS.get(toneMapping);
      if (!this._shaderEncodedOutput && name !== 'none') {
        // ToneMappingNode performs the live lookup when it builds the graph.
        // Do not run application getters during init or route selection.
        if (name === undefined && Number.isFinite(toneMapping)) return 'source';
        const library = Object.getOwnPropertyDescriptor(this, 'library')?.value;
        const mappings = library && Object.getOwnPropertyDescriptor(library, 'toneMappingNodes')?.value;
        const standard = mappings instanceof Map && usesMethod(mappings, 'get', Map.prototype.get) &&
          usesMethod(library, 'getToneMappingFunction', THREE.StandardNodeLibrary.prototype.getToneMappingFunction);
        const fn = standard && Map.prototype.get.call(mappings, toneMapping);
        if (name === undefined) {
          if (typeof fn === 'function') return 'source';
        } else {
          const builtin = name === 'aces-filmic' ? 'acesFilmic' : name;
          if (!standard || fn !== THREE.TSL?.[builtin + 'ToneMapping']) return 'source';
        }
      }
      if (name !== undefined) {
        if (!resolvedVisualPreset.isParity && name === 'none' && resolvedVisualPreset.output.toneMappingOverride) {
          return resolvedVisualPreset.output.toneMappingOverride;
        }
        return name;
      }
      // WebGLProgram selects LinearToneMapping for unknown numbers. Let
      // actual shader creation emit the warning (targets may bypass it).
      if (this._shaderEncodedOutput && Number.isFinite(toneMapping)) return 'linear';
      fail('UNSUPPORTED', `Tone mapping ${toneMapping} has no admitted output pass`);
    }
    _bufferSize() {
      return [Math.floor(this._width * this._pixelRatio), Math.floor(this._height * this._pixelRatio)];
    }
    _resize() {
      const [w, h] = this._bufferSize();
      this._canvases.resize(this.getCanvasTarget(), w, h);
    }

    // ---- size and clear state (source-equivalent semantics) ----
    getPixelRatio() { return webgl ? this._pixelRatio : this._canvasTarget.getPixelRatio(); }
    setPixelRatio(value = 1) {
      if (!webgl) { this._canvasTarget.setPixelRatio(value); return; }
      if (this._pixelRatio === value) return;
      this._pixelRatio = value;
      this.setSize(this._width, this._height, false);
    }
    getSize(target) { return webgl ? target.set(this._width, this._height) : this._canvasTarget.getSize(target); }
    getDrawingBufferSize(target) { return webgl ? target.set(...this._bufferSize()) : this._canvasTarget.getDrawingBufferSize(target); }
    setSize(width, height, updateStyle = true) {
      if (!this.xr?.isPresenting) this._canvasTarget.setSize(width, height, updateStyle);
    }
    setDrawingBufferSize(width, height, pixelRatio) {
      if (!webgl) {
        if (!this.xr?.isPresenting) this._canvasTarget.setDrawingBufferSize(width, height, pixelRatio);
        return;
      }
      this._width = width;
      this._height = height;
      this._pixelRatio = pixelRatio;
      this._resize();
      this.setViewport(0, 0, width, height);
    }
    getViewport(target) { return webgl ? target.copy(this._viewport) : this._canvasTarget.getViewport(target); }
    setViewport(x, y, width, height, minDepth = 0, maxDepth = 1) {
      if (!webgl) {
        this._canvasTarget.setViewport(x, y, width, height, minDepth, maxDepth);
        return;
      }
      if (x.isVector4) this._viewport.copy(x); else this._viewport.set(x, y, width, height);
      if (this._shaderEncodedOutput) this._viewportRound = Math.round;
      this._viewportDepth = [minDepth, maxDepth];
    }
    getScissor(target) { return webgl ? target.copy(this._scissor) : this._canvasTarget.getScissor(target); }
    setScissor(x, y, width, height) {
      if (!webgl) { this._canvasTarget.setScissor(x, y, width, height); return; }
      if (x.isVector4) this._scissor.copy(x); else this._scissor.set(x, y, width, height);
      if (this._shaderEncodedOutput) this._scissorRound = Math.round;
    }
    getScissorTest() { return webgl ? this._scissorTest : this._canvasTarget.getScissorTest(); }
    setScissorTest(value) {
      if (webgl) this._scissorTest = value;
      else {
        this._canvasTarget.setScissorTest(value);
        this.backend.setScissorTest(value);
      }
    }
    getMaxAnisotropy() { return this.backend.capabilities.getMaxAnisotropy(); }
    getActiveCubeFace() { return this._activeCubeFace; }
    getActiveMipmapLevel() { return this._activeMipmapLevel; }
    /** WebGPU clears whole attachments. WebGL clears honor the active scissor. */
    clear(color = true, depth = true, stencil = true) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
      if (this._initialized === false && !this._deferUntilInitialized)
        throw new Error('THREE.Renderer: .clear() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      const targetShape = this._renderTarget ? this._targets.capture(this._renderTarget).shape : null;
      const hasDepth = targetShape ? targetShape.depthAttachment && targetShape.depthFormat !== null : this.depth;
      const hasStencil = targetShape ? targetShape.depthAttachment && targetShape.depthFormat?.endsWith('-stencil8') : this.stencil;
      // Native MSAA clear still begins/ends a pass with no effective clears:
      // it resolves the stored samples and establishes the descriptor policy.
      if (!color && !(depth && hasDepth) && !(stencil && hasStencil) &&
          (this._shaderEncodedOutput || !(targetShape?.sampleCount > 1))) return;
      // A backend clear has no public Object3D allocations or Scene events.
      this._clearScene ??= threeClearScene(THREE);
      if (this._programDrawContext?.matches?.(this._renderTarget, this._activeCubeFace, this._activeMipmapLevel)) {
        this._programDrawContext.clear(this._frame(this._clearScene, {color, depth, stencil}));
        return;
      }
      this._clearCamera ??= threePassPerspective(THREE);
      this._renderFrame(this._clearScene, this._clearCamera, {color, depth, stencil});
    }
    clearColor() { this.clear(true, false, false); }
    clearDepth() { this.clear(false, true, false); }
    clearStencil() { this.clear(false, false, true); }
    async clearAsync(color = true, depth = true, stencil = true) {
      warnAsync('clear');
      await this.init();
      const pending = submitClear(this, color, depth, stencil);
      if (pending) await pending;
    }
    async clearColorAsync() {
      warnAsync('clearColor');
      const pending = submitClear(this, true, false, false);
      if (pending) await pending;
    }
    async clearDepthAsync() {
      warnAsync('clearDepth');
      const pending = submitClear(this, false, true, false);
      if (pending) await pending;
    }
    async clearStencilAsync() {
      warnAsync('clearStencil');
      const pending = submitClear(this, false, false, true);
      if (pending) await pending;
    }
    getClearColor(target) { target.copy(this._clearColor); if ('a' in target) target.a = this._clearAlpha; return target; }
    setClearColor(color, alpha = 1) { this._clearColor.set(color); this._clearAlpha = alpha; }
    getClearAlpha() { return this._clearAlpha; }
    setClearAlpha(alpha) { this._clearAlpha = alpha; }
    getClearDepth() { return this.reversedDepthBuffer === true ? 1 - this._clearDepth : this._clearDepth; }
    setClearDepth(depth) { this._clearDepth = depth; }
    getClearStencil() { return this._clearStencil; }
    setClearStencil(stencil) { this._clearStencil = stencil; }
    getRenderTarget() { return this._renderTarget; }
    getCanvasTarget() { return this._canvasTarget; }
    setCanvasTarget(target) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      this._canvases.select(target);
    }
    _registerInstanceMorphTexture(texture) {
      // Private accepted views already have a detached lease. Live instance
      // weights use this same owner from their first ordinary draw so a later
      // queued pass observes the source's existing upload history.
      if (PMREM_INPUTS.get(this)?.has(texture)) return texture;
      // Existing live inputs keep their ordinary owner and admission boundary.
      // Required snapshots separately refuse those histories.
      if (Object.getOwnPropertyDescriptor(texture, 'onUpdate')?.value !== null ||
          hasThreeWebGLTextureResidency(this._device, texture)) return texture;
      // r186 InstancedMesh.setMorphAt creates a version-0 DataTexture without setting
      // needsUpdate; WebGLTextures.setTexture2D leaves it unbound (zeros) until version > 0.
      if (!PMREM_SOURCES.get(this)?.has(texture.source) && texture.isDataTexture === true && texture.version === 0) return texture;
      let sources = PMREM_SOURCES.get(this);
      if (!sources) PMREM_SOURCES.set(this, sources = new WeakSet());
      sources.add(texture.source);
      return texture;
    }
    _capturePMREMTexture(texture, pendingSources = null, purpose = 'PMREM') {
      if (texture?.onUpdate !== null) fail('UNSUPPORTED', `${purpose} input upload callbacks require their explicit source texture owner`);
      if (hasThreeWebGLTextureResidency(this._device, texture))
        fail('UNSUPPORTED', `${purpose} input is already resident in a separate scene texture owner`);
      const owner = this._getSampledTextureInputs();
      const lease = owner.captureDetachedBinding(texture, {webglVersioning: true});
      if (pendingSources) pendingSources.add(texture.source);
      else {
        let sources = PMREM_SOURCES.get(this);
        if (!sources) PMREM_SOURCES.set(this, sources = new WeakSet());
        sources.add(texture.source);
      }
      texture = owner.capturedTexture(lease);
      let bindings = PMREM_INPUTS.get(this);
      if (!bindings) PMREM_INPUTS.set(this, bindings = new Map());
      let binding = bindings.get(texture);
      if (!binding) bindings.set(texture, binding = {owner, leases: new Set()});
      binding.leases.add(lease);
      return {texture, owner, lease, release() {
        binding.leases.delete(lease); if (!binding.leases.size) bindings.delete(texture);
        owner.release(lease);
      }};
    }
    // Match the owned buffers in gpu_canvas. Direct WebGL MSAA also needs
    // GL rows during rasterization to keep the source sample locations.
    _glHistoryRows(hdr, token) {
      return this._shaderEncodedOutput === true && !hdr &&
        (token !== null || this.preserveDrawingBuffer === true || this._straightAlphaCanvas === true ||
          this.antialias || this.samples > 0);
    }
    _framebufferBindings(retained = new Map()) {
      if (!(retained instanceof Map)) fail('OPTIONS', 'Expected a Map of borrowed texture bindings');
      const renderer = this;
      return new class extends Map {
        has(texture) { return texture?.isFramebufferTexture === true || PMREM_INPUTS.get(renderer)?.has(texture) ||
          PMREM_SOURCES.get(renderer)?.has(texture?.source) || retained.has(texture); }
        get(texture) {
          if (retained.has(texture)) return retained.get(texture);
          const input = PMREM_INPUTS.get(renderer)?.get(texture);
          if (input) return input.owner.capturedBinding(input.leases.values().next().value);
          if (PMREM_SOURCES.get(renderer)?.has(texture?.source)) {
            if (texture.onUpdate !== null) fail('UNSUPPORTED', 'Scene upload callbacks require their explicit source texture owner');
            return renderer._getSampledTextureInputs().webglBinding(texture);
          }
          return texture?.isFramebufferTexture === true
            ? renderer._getSampledTextureInputs().framebufferBinding(texture, {initialize: renderer._webglSubmissionDepth > 0,
              snapshot: renderer._programFramebufferFrame?.bindings.get(texture) ?? null})
            : retained.get(texture);
        }
      }();
    }
    _captureFramebufferBindings() {
      if (!this._shaderEncodedOutput) return null;
      const owner = this._sampledTextureInputs, bindings = owner?.captureFramebufferBindings();
      // Snapshot only the private generations already admitted by this owner.
      // Ordinary materials/custom properties must not be traversed or observed.
      return bindings?.size ? {owner, bindings} : null;
    }
    copyFramebufferToTexture(texture, rectangle = null, level = 0) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
      const webgl = this._shaderEncodedOutput === true;
      if (!this._initialized && !webgl) fail('SOURCE', 'Initialize the renderer before copying its framebuffer');
      const drawContext = webgl && this._webglSubmissionDepth > 0 ? this._programDrawContext : null;
      if (webgl && this._webglSubmissionDepth > 0 && !drawContext)
        fail('UNSUPPORTED', 'WebGL framebuffer copies inside rendering callbacks require draw-boundary interleaving');
      const depth = texture instanceof THREE.DepthTexture && texture.isDepthTexture === true;
      if (!(texture instanceof THREE.FramebufferTexture) && !depth)
        fail('SOURCE', 'Expected a source FramebufferTexture or detached DepthTexture');
      if (webgl && depth) fail('UNSUPPORTED', 'WebGL framebuffer snapshots currently require a color FramebufferTexture');
      if (depth) {
        const shape = this._renderTarget ? this._targets.capture(this._renderTarget).shape : null;
        if (shape && (shape.cube || shape.array || shape.volume))
          fail('COPY', 'Depth framebuffer snapshots require ordinary 2D attachments');
        if (this._activeMipmapLevel !== 0) {
          if (!shape) fail('COPY', 'Canvas depth snapshots require mip zero');
          const mip = inspectThreeRenderTargetMip(shape, this._activeMipmapLevel, 0,
            {generateMipmaps: this._renderTarget.texture.generateMipmaps});
          // ViewportDepthTextureNode sizes from the whole public target. A
          // caller copying a private mip depth image must supply its actual
          // extent; copying the larger base image is invalid in the source.
          if (texture.image.width !== mip.width || texture.image.height !== mip.height)
            fail('COPY', 'Depth framebuffer snapshots must match the selected mip extent');
        }
      }
      let region;
      if (webgl) {
        if (!Number.isSafeInteger(level) || level < 0 || level > 31) fail('COPY', 'Expected a non-negative destination mip level');
        region = [rectangle === null ? 0 : Math.trunc(rectangle.x), rectangle === null ? 0 : Math.trunc(rectangle.y),
          Math.floor(texture.image.width / 2 ** level), Math.floor(texture.image.height / 2 ** level)];
        if (!region.every(Number.isSafeInteger) || region[0] < 0 || region[1] < 0 || region[2] < 1 || region[3] < 1)
          fail('COPY', 'Framebuffer copy coordinates and mip extent must fit the source');
      }
      else if (rectangle === null) region = [0, 0, texture.image.width, texture.image.height];
      else if (rectangle.isVector2) region = [rectangle.x, rectangle.y, texture.image.width, texture.image.height].map(Math.floor);
      else if (rectangle.isVector4) region = [rectangle.x, rectangle.y, rectangle.z, rectangle.w].map(Math.floor);
      else { (THREE.error ?? console.error)('Renderer.copyFramebufferToTexture: Invalid rectangle.'); return; }
      // Source draws preceding this call have already issued their GPU effects.
      // Flush before initialization: onUpdate can throw or recursively copy.
      drawContext?.flush();
      if (!this._initialized) {
        if (texture.onUpdate !== null)
          fail('SOURCE', 'Initialize the renderer before copying a framebuffer texture with onUpdate');
        const sourceTarget = this._renderTarget ?? null;
        const hdr = !sourceTarget && this._wantsHdr(this._toneMapping());
        if (hdr)
          fail('UNSUPPORTED', 'WebGL framebuffer copies require encoded canvas color, unavailable in the HDR fallback');
        const source = sourceTarget ? this._targets.capture(sourceTarget) : null;
        const destinationType = this._renderTarget?.texture.type ?? THREE.UnsignedByteType;
        const sourceLevel = this._activeMipmapLevel, sourceFace = this._activeCubeFace;
        const [width, height] = source ? [Math.max(1, source.shape.width >> sourceLevel), Math.max(1, source.shape.height >> sourceLevel)] : this._bufferSize();
        const canvasTarget = this.getCanvasTarget(), canvas = canvasTarget.domElement;
        const canvasFrameToken = this._webglFrameToken ?? null;
        if (region[0] + region[2] > width || region[1] + region[3] > height)
          fail('COPY', 'Framebuffer copy rectangle exceeds the selected source');
        const capturedWidth = texture.image?.width, capturedHeight = texture.image?.height;
        const capturedImageDepth = texture.image?.depth ?? 1, capturedImageData = texture.image?.data ?? null;
        const capturedFormat = texture.format, capturedType = texture.type;
        const capturedColorSpace = texture.colorSpace, capturedInternalFormat = texture.internalFormat;
        const capturedGenerateMipmaps = texture.generateMipmaps, capturedMipmapsLength = texture.mipmaps?.length ?? 0;
        const capturedMipFilter = texture.minFilter !== THREE.NearestFilter && texture.minFilter !== THREE.LinearFilter;
        const outputProfile = source ? null : this._captureOutputProfile();
        const srgbView = source ? false : this._canvasSrgbView(this.outputColorSpace, hdr, outputProfile);
        const glRows = source ? glTargetRows : this._glHistoryRows(hdr, canvasFrameToken);
        let releaseSource = null, releaseCanvas = null, released = false, textureDisposed = false;
        const onDispose = () => { textureDisposed = true; };
        texture.addEventListener('dispose', onDispose);
        const release = () => {
          if (released) return; released = true;
          texture.removeEventListener('dispose', onDispose);
          releaseSource?.(); releaseCanvas?.();
        };
        try {
          releaseSource = source ? this._targets.retainGeneration(source) : null;
          releaseCanvas = source ? null : this._canvases.retain(canvasTarget, canvas);
          this._enqueue({framebufferCopy: true, releaseFramebuffer: release, issue: () => {
            if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
            if (textureDisposed) fail('COPY', 'Framebuffer texture was disposed before queued copy');
            if (texture.onUpdate !== null) fail('UNSUPPORTED', 'Framebuffer texture gained onUpdate before queued copy');
            if (texture.image?.width !== capturedWidth || texture.image?.height !== capturedHeight ||
                (texture.image?.depth ?? 1) !== capturedImageDepth || (texture.image?.data ?? null) !== capturedImageData ||
                texture.format !== capturedFormat || texture.type !== capturedType ||
                texture.colorSpace !== capturedColorSpace || texture.internalFormat !== capturedInternalFormat ||
                texture.generateMipmaps !== capturedGenerateMipmaps || (texture.mipmaps?.length ?? 0) !== capturedMipmapsLength ||
                (texture.minFilter !== THREE.NearestFilter && texture.minFilter !== THREE.LinearFilter) !== capturedMipFilter)
              fail('COPY', 'Framebuffer texture descriptor changed before queued copy');
            const textures = this._getSampledTextureInputs();
            this._inlineFramebufferInit = true;
            try { textures.prepareFramebuffer(texture, destinationType); }
            finally { this._inlineFramebufferInit = false; }
            const format = source ? source.shape.format : (hdr ? this._outputBufferFormat() : this._preferredFormat ?? 'bgra8unorm');
            const lease = textures.captureFramebuffer(texture, {format,
              rectangle: {x: region[0], y: region[1], z: region[2], w: region[3]},
              level, sourceLevel, sourceFace, glRows});
            let leaseReleased = false;
            const releaseLease = () => { if (!leaseReleased) { leaseReleased = true; textures.release(lease); } };
            try {
              textures.validateDispatch([lease]);
              const copy = () => {
                if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
                textures.validateDispatch([lease]);
                const encode = native => {
                  textures.validateDispatch([lease]);
                  textures.withDispatch([lease], () => {
                    const encoder = this._device.createCommandEncoder({label: 'f3d-public-framebuffer-copy'});
                    const copied = textures.encodeFramebufferCopy(lease, encoder, native, null);
                    if (copied !== false) this._device.queue.submit([encoder.finish()]);
                  });
                };
                if (source) this._targets.withFramebufferTexture(source, encode, {depth: false, mipLevel: 0});
                else this._session.withFramebufferTexture(encode, {width, height, depth: false, frameToken: canvasFrameToken});
              };
              if (!source) {
                this._canvases.activate(canvasTarget, canvas);
                if (!this._session || hdr !== this._hdr || !hdr && srgbView !== this._srgbView ||
                    (outputProfile?.sourceCanvasOutput === true) !== (this._sourceCanvasOutput === true) ||
                    this._shaderEncodedOutput && outputProfile?.canvasKey !== this._canvasOutputKey) {
                  this._session?.dispose();
                  return this._createSession(hdr, srgbView, canvasTarget, [width, height], canvas, outputProfile)
                    .then(() => { try { copy(); } finally { releaseLease(); } }, error => { releaseLease(); throw error; });
                }
                this._session.resize(width, height);
              }
              try { copy(); } finally { releaseLease(); }
            } catch (error) { releaseLease(); throw error; }
          }});
        } catch (error) { release(); throw error; }
        this._inspector.copyFramebufferToTexture?.(texture);
        return;
      }
      const textures = this._getSampledTextureInputs();
      const allocatedFormat = textures.prepareFramebuffer(texture, this._renderTarget?.texture.type ?? THREE.UnsignedByteType);
      drawContext?.check();
      // WebGL initializes the destination before choosing its read framebuffer:
      // onUpdate can throw or change the current target. Keep the earlier extent.
      if (webgl && !this._renderTarget && this._wantsHdr(this._toneMapping()))
        fail('UNSUPPORTED', 'WebGL framebuffer copies require encoded canvas color, unavailable in the HDR fallback');
      const sourceTarget = !this._nodeFramebufferCopyRecorder
        ? this._renderTarget || (!webgl && !this._usesVisualPipelineCanvas() ? this._getNativeFrameBufferTarget() : null) : null;
      const source = sourceTarget ? this._targets.capture(sourceTarget) : null;
      // Direct output can have an active attachment even when the public
      // selector is null. In-scene copies use the captured render context.
      const format = depth ? undefined : source?.shape.format ?? this._nodeFramebufferCopyRecorder?.format ??
        (this._wantsHdr(this._toneMapping()) ? this._outputBufferFormat() : this._preferredFormat ?? 'bgra8unorm');
      if (allocatedFormat && allocatedFormat !== format) {
        // WebGPUBackend refuses this copy before ending the active pass.
        // Keep the original binding (and any previously written pixels).
        (THREE.error ?? console.error)('WebGPUBackend: copyFramebufferToTexture: Source and destination formats do not match.',
          format, allocatedFormat);
        this._inspector.copyFramebufferToTexture?.(texture);
        return;
      }
      const sourceLevel = webgl || depth ? this._activeMipmapLevel : 0, sourceFace = webgl ? this._activeCubeFace : 0;
      const [width, height] = source ? [Math.max(1, source.shape.width >> sourceLevel), Math.max(1, source.shape.height >> sourceLevel)] : this._bufferSize();
      const canvasTarget = this.getCanvasTarget(), canvas = canvasTarget.domElement;
      const canvasFrameToken = webgl ? this._webglFrameToken ?? null : null;
      if (!this._nodeFramebufferCopyRecorder &&
          (region[0] + region[2] > width || region[1] + region[3] > height))
        fail('COPY', 'Framebuffer copy rectangle exceeds the selected source');
      let lease;
      const previousSamples = this._framebufferCopySamples;
      try {
        // A converted canvas presents with one sample, while its retained
        // scene depth may have four. Capture the actual source sample count
        // without changing the public target or later texture observations.
        if (depth && source) this._framebufferCopySamples = source.shape.sampleCount;
        lease = textures.captureFramebuffer(texture, {format,
          rectangle: {x: region[0], y: region[1], z: region[2], w: region[3]},
          ...(webgl ? {level, sourceLevel, sourceFace,
            glRows: source ? glTargetRows : this._glHistoryRows(this._wantsHdr(this._toneMapping()), canvasFrameToken)} : {})});
      } finally { this._framebufferCopySamples = previousSamples; }
      if (drawContext) {
        try { drawContext.copy(textures, lease); }
        finally { textures.release(lease); }
      } else if (this._nodeFramebufferCopyRecorder) {
        try { this._nodeFramebufferCopyRecorder.record(Object.freeze({lease})); }
        catch (error) { textures.release(lease); throw error; }
      } else {
        let releaseSource = null, releaseCanvas = null, released = false;
        const release = () => {
          if (released) return; released = true;
          textures.release(lease); releaseSource?.(); releaseCanvas?.();
        };
        try {
          releaseSource = source ? this._targets.retainGeneration(source) : null;
          releaseCanvas = source ? null : this._canvases.retain(canvasTarget, canvas);
          const hdr = !source && this._wantsHdr(this._toneMapping());
          const outputProfile = source ? null : this._captureOutputProfile();
          const srgbView = source ? false : this._canvasSrgbView(this.outputColorSpace, hdr, outputProfile);
          const copy = () => {
            if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
            textures.validateDispatch([lease]);
            const encode = native => {
              textures.validateDispatch([lease]);
              textures.withDispatch([lease], () => {
                const encoder = this._device.createCommandEncoder({label: 'f3d-public-framebuffer-copy'});
                const copied = textures.encodeFramebufferCopy(lease, encoder, depth ? null : native, depth ? native : null);
                if (copied !== false) this._device.queue.submit([encoder.finish()]);
              });
            };
            if (source) this._targets.withFramebufferTexture(source, encode, {depth, mipLevel: depth ? sourceLevel : 0});
            else this._session.withFramebufferTexture(encode, {width, height, depth, frameToken: canvasFrameToken});
          };
          const request = {framebufferCopy: true, releaseFramebuffer: release, issue: () => {
            // Invalid destinations must not acquire or replace presentation.
            textures.validateDispatch([lease]);
            if (!source) {
              this._canvases.activate(canvasTarget, canvas);
              // HDR snapshots read the persistent working-linear target. A
              // changed presentation transform must not discard its history.
              if (!this._session || hdr !== this._hdr || !hdr && srgbView !== this._srgbView ||
                  (outputProfile?.sourceCanvasOutput === true) !== (this._sourceCanvasOutput === true) ||
                  this._shaderEncodedOutput && outputProfile?.canvasKey !== this._canvasOutputKey) {
                this._session?.dispose();
                return this._createSession(hdr, srgbView, canvasTarget, [width, height], canvas, outputProfile).then(copy);
              }
              this._session.resize(width, height);
            }
            return copy();
          }};
          // Public void calls share the render FIFO. An already prepared copy
          // submits now; pending renders keep their original producer boundary.
          if (!this._drain && !this._preparing && !this._pending.length &&
              (source || this._canvases.matches(canvasTarget, width, height, canvas, true) && hdr === this._hdr &&
                (hdr || srgbView === this._srgbView && (outputProfile?.key ?? null) === this._outputProfileKey))) {
            try { request.issue(); } finally { this._releaseRequest(request); }
          } else this._enqueue(request);
        } catch (error) { release(); throw error; }
      }
      this._inspector.copyFramebufferToTexture?.(texture);
    }
    getOutputRenderTarget() { return this._outputRenderTarget; }
    setOutputRenderTarget(target) {
      if (target !== null) {
        if (this._shaderEncodedOutput) fail('UNSUPPORTED', 'Custom output targets require the native WebGPU route');
        // The target owner validates dimensions, formats and attachment count.
        // Conversion is a render-time choice; working-linear MRT output uses
        // the original fragment outputs directly, with no private framebuffer.
        this._targets.capture(target);
      }
      this._outputRenderTarget = target;
    }
    getOutputBufferType() { return this._outputBufferType; }
    getColorBufferType() {
      THREE.warnOnce('Renderer: ".getColorBufferType()" has been renamed to ".getOutputBufferType()".');
      return this.getOutputBufferType();
    }
    getMRT() { return this._mrt; }
    setMRT(value) { this._mrt = value; return this; }
    initRenderTarget(target) {
      if (!webgl && this._initialized === false)
        throw new Error('THREE.Renderer: .initRenderTarget() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      const entry = this._targets.capture(target, {initialize: true});
      // WebGL construction starts negotiation but exposes a synchronous
      // renderer. A copy accepted next must see this generation in the FIFO.
      if (webgl && !this._initialized) this._transfers.preloadTarget(entry);
      this._targets.updateSourceTextures(entry);
      if (this._initialized) this._targets.ensure(entry);
    }
    setRenderTarget(renderTarget, activeCubeFace = 0, activeMipmapLevel = 0) {
      if (renderTarget !== null) {
        const entry = this._targets.capture(renderTarget);
        inspectThreeRenderTargetMip(entry.shape, activeMipmapLevel, activeCubeFace,
          {webgl: this._shaderEncodedOutput, generateMipmaps: renderTarget.texture.generateMipmaps,
            // Converted outputs also bind the private framebuffer. Keep their
            // depth-layout check at selection, before staging any output work.
            selectionOnly: !this._shaderEncodedOutput && renderTarget !== this._outputRenderTarget});
        if (webgl) this._targets.updateSourceTextures(entry);
      } else if (activeMipmapLevel !== 0 || activeCubeFace !== 0) fail('UNSUPPORTED', 'The canvas has only mip level and face zero');
      this._renderTarget = renderTarget;
      this._activeCubeFace = activeCubeFace;
      this._activeMipmapLevel = activeMipmapLevel;
      // r186 restores logical rectangles with floor on a canvas bind, even
      // when rebinding null. Each later explicit setter rounds its own box.
      if (this._shaderEncodedOutput && renderTarget === null) this._viewportRound = this._scissorRound = Math.floor;
      // Explicit selections remain effects even when they select the same view.
      this._renderTargetSelectionVersion = (this._renderTargetSelectionVersion ?? 0) + 1;
    }
    /** F3D extensions: call-time upload snapshots and ordered GPU-only copies.
     * Regions use this surface's origin (WebGPU top-left, WebGL bottom-left),
     * overridable with options.flipY. Promises include validation/completion. */
    writeRenderTargetPixelsAsync(target, data, options = {}) {
      return this._transfers.writePixels(target, data, options);
    }
    copyRenderTargetPixelsAsync(source, destination, options = {}) {
      return this._transfers.copyColor(source, destination, options);
    }
    async readRenderTargetPixelsAsync(renderTarget, x, y, width, height, textureIndex = 0, faceIndex = 0) {
      // Some r186 cube textures have no renderTarget back-pointer. Retain the
      // source owner through synchronous delegation only. The transfer takes
      // its own generation lease before returning the mapping promise.
      const previous = this._readingTarget, texture = renderTarget.textures[textureIndex];
      this._readingTarget = {target: renderTarget, index: textureIndex, texture};
      try { return this.backend.copyTextureToBuffer(texture, x, y, width, height, faceIndex); }
      finally { this._readingTarget = previous; }
    }
    _readTargetPixels(target, options) {
      // Source-shaped reads share target generation/cancellation, request
      // budgets and queue ordering with explicit mip/depth reads and transfers.
      // Mapping never holds the FIFO up after its texture copy was submitted.
      return this._transfers.readPixels(target, options);
    }
    getContext() { return this.backend.getContext(); }
    _nativeCanvasContext() {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      return this._canvases.context(this.getCanvasTarget(), () => {
        const format = this.backend.utils.getPreferredCanvasFormat(), extended = format === 'rgba16float';
        const profile = this._captureOutputProfile(this.outputColorSpace,
          !this._usesVisualPipelineCanvas() && this.needsFrameBufferTarget);
        const srgb = !extended && this._canvasSrgbView(this.outputColorSpace, undefined, profile);
        return {device: this.backend.device, format, usage: 16 | 1, colorSpace: profile.canvasColorSpace ?? 'srgb',
          alphaMode: this._compositedAlpha() ? 'premultiplied' : 'opaque', viewFormats: srgb ? [`${format}-srgb`] : [],
          toneMapping: {mode: extended ? 'extended' : 'standard'}};
      });
    }
    resetState() {
      if (this._initialized === false)
        throw new Error('THREE.Renderer: .resetState() called before the backend is initialized. Use "await renderer.init();" before using this method.');
      this.backend.resetState();
    }

    // ---- frames ----
    _captureNativeDepthInitialization(target, mipLevel, face, clearOnly) {
      if (!target || target.depthBuffer !== true) return;
      const entry = this._targets.capture(target), first = this._targets.markDepthInitialized(entry);
      if (first && !clearOnly && (this.autoClear === false || this.autoClear === true && this.autoClearDepth === false)) {
        // Source's first implicit clearDepth precedes scene hooks. Its empty
        // pass already selects a resolve descriptor, even while GPU work queues.
        this._targets.captureResolvePolicy(entry, {mipLevel, face});
      }
    }
    _captureNativeClearColor(key, scene) {
      let color = this._nativeClearColors.get(key);
      if (!color) {
        if (this._nativeClearColors.size >= maxBindings)
          fail('LIMIT', 'Native clear-context capacity exceeded');
        color = [0, 0, 0, 1];
        this._nativeClearColors.set(key, color);
      }
      const background = scene.isScene === true && !scene.backgroundNode?.isNode &&
        scene.background?.isColor ? scene.background : null;
      // Source Background retains its render context's previous color when
      // autoClear is off. A discard still clears to that retained value.
      if (this.autoClear === true || background) {
        const rgb = (background ?? this._clearColor).getRGB({});
        const alpha = background ? 1 : this._clearAlpha, scale = this.alpha === true ? alpha : 1;
        color = [rgb.r * scale, rgb.g * scale, rgb.b * scale, alpha];
        this._nativeClearColors.set(key, color);
      }
      return color;
    }
    _frame(scene, clearOnly = null, target = this._renderTarget, mipLevel = this._activeMipmapLevel,
      outputProfile = target ? null : this._captureOutputProfile(), rasterState = null) {
      const targetShape = target ? this._targets.capture(target).shape : null;
      const mipShape = targetShape ? inspectThreeRenderTargetMip(targetShape, mipLevel, 0,
        {webgl: this._shaderEncodedOutput, generateMipmaps: target.texture.generateMipmaps}) : null;
      if (this.xr.enabled && this.xr.isPresenting) fail('UNSUPPORTED', 'XR presentation is not admitted');
      const tone = this._toneMapping();
      if (!target && tone === 'source' && !outputProfile?.sourceCanvasOutput)
        fail('UNSUPPORTED', 'Registered native tone mapping requires an output render target or a RenderPipeline output graph');
      // Switching between direct and tone-mapped output rebuilds the canvas
      // session (same device) at the next preparation boundary.
      const outputSpace = outputProfile?.space ?? this.outputColorSpace;
      const wantsHdr = this._wantsHdr(tone, outputSpace, outputProfile?.workingColorSpace);
      if (!target) this._rebuild = wantsHdr !== this._hdr ||
        !this._hdr && this._canvasSrgbView(outputSpace, wantsHdr, outputProfile) !== this._srgbView ||
        (outputProfile?.key ?? null) !== this._outputProfileKey;
      const hdr = !target && !outputProfile?.sourceCanvasOutput && wantsHdr;
      const clear = this.autoClear === true;
      const color = this._clearColor, a = this._clearAlpha;
      // Source Background semantics: the renderer clear color is premultiplied
      // for alpha canvases; an opaque canvas ignores alpha.
      const canvasAlpha = this._compositedAlpha();
      const premultiply = canvasAlpha && (!target || !this._bottomLeftOrigin) && !this._straightAlphaCanvas;
      const frame = {
        loadOp: (clearOnly ? clearOnly.color : clear && this.autoClearColor) ? 'clear' : 'load',
        depthLoadOp: (clearOnly ? clearOnly.depth : clear && this.autoClearDepth) ? 'clear' : 'load',
        clearColor: premultiply ? [color.r * a, color.g * a, color.b * a, a] : [color.r, color.g, color.b, target || canvasAlpha ? a : 1],
      };
      // Source WebGLBackground uses Color.getRGB in the selected output space
      // before premultiplication. GL clamps its normalized drawing-buffer clear.
      if (!target && this._shaderEncodedOutput && !hdr) {
        const converted = color.getRGB({}, outputProfile?.space ?? this.outputColorSpace);
        const encoded = [converted.r, converted.g, converted.b];
        frame.clearColor = (premultiply ? [...encoded.map(c => c * a), a] : [...encoded, canvasAlpha ? a : 1])
          .map(c => Math.max(0, Math.min(1, c)));
      }
      Object.assign(frame, {
        clearDepth: this.getClearDepth(),
      });
      // Use the actual depth attachment: a target-owned depth-only texture can
      // override stencilBuffer:true. A stencil clear never clears color/depth.
      const stencilAttachment = target ? targetShape.depthAttachment && targetShape.depthFormat?.endsWith('-stencil8') : this.stencil;
      if (stencilAttachment) {
        const clearStencil = clearOnly ? clearOnly.stencil : clear && this.autoClearStencil;
        frame.stencilLoadOp = clearStencil ? 'clear' : 'load';
        // Both native attachment formats have eight stencil bits. GL converts
        // a signed long and masks it; WebGPU first enforces an unsigned long.
        frame.clearStencil = clearStencil ? (this._bottomLeftOrigin ? this._clearStencil | 0
          : threeWebGPUStencilValue(this._clearStencil, fail)) & 0xff : 0;
      }
      const pr = rasterState?.pixelRatio ?? (target ? 1 : this._pixelRatio);
      const [bufferWidth, bufferHeight] = rasterState?.bufferSize ?? (target ? [mipShape.width, mipShape.height] : this._bufferSize());
      // r186 compares target rectangles to the canvas drawing buffer when
      // deciding whether to issue viewport/scissor commands. The GPU defaults
      // cover the full attachment, even if it is larger than that canvas.
      const screen = target && !this._shaderEncodedOutput ? rasterState?.screen ?? this._bufferSize() : null;
      const v = rasterState?.viewport ?? (target ? target.viewport : this._viewport);
      // Target rectangles keep their authored values until GL converts them
      // to integer arguments. Canvas rectangles follow the last state setter.
      const px = target && this._shaderEncodedOutput ? Math.trunc : (this._viewportRound ?? Math.floor);
      // r186 WebGPU scales width/height at a selected mip. WebGL keeps the
      // authored viewport/scissor in physical pixels, including their extents.
      // Neither route mutates the source Vector4s while capturing a request.
      const divisor = target && !this._shaderEncodedOutput ? 2 ** mipLevel : 1;
      let vx = px(v.x * pr), vw = Math.floor(px(v.z * pr) / divisor), vh = Math.floor(px(v.w * pr) / divisor);
      // WebGL viewports/scissors use a bottom-left origin; WebGPU's is top-left.
      let vy = this._bottomLeftOrigin ? bufferHeight - px(v.y * pr) - vh : px(v.y * pr);
      if (this._shaderEncodedOutput && !target && px === Math.round &&
          (vx < 0 || vy < 0 || vx + vw > bufferWidth || vy + vh > bufferHeight)) {
        const fx = Math.floor(v.x * pr), fw = Math.floor(Math.floor(v.z * pr) / divisor), fh = Math.floor(Math.floor(v.w * pr) / divisor);
        const fy = this._bottomLeftOrigin ? bufferHeight - Math.floor(v.y * pr) - fh : Math.floor(v.y * pr);
        if (fx >= 0 && fy >= 0 && fw >= 0 && fh >= 0 && fx + fw <= bufferWidth && fy + fh <= bufferHeight) {
          const cx = Math.max(0, vx), cy = Math.max(0, vy);
          const cw = Math.max(0, Math.min(vx + vw, bufferWidth) - cx);
          const ch = Math.max(0, Math.min(vy + vh, bufferHeight) - cy);
          vx = cx; vy = cy; vw = cw; vh = ch;
        }
      }
      // Program gl_FragCoord (framebuffer) and point-sprite sizes (viewport).
      if (this._shaderEncodedOutput && !hdr) frame.targetSize = [bufferWidth, bufferHeight, vw, vh];
      // r186 _currentViewport size: the transmission target follows it.
      if (this._shaderEncodedOutput) frame.viewportSize = [vw, vh];
      const webglMip = target && this._shaderEncodedOutput && mipLevel > 0;
      if (webglMip && (![vx, vy, vw, vh].every(Number.isFinite) || vx < 0 || vy < 0 || vw < 0 || vh < 0 ||
          vx + vw > bufferWidth || vy + vh > bufferHeight))
        fail('UNSUPPORTED', 'WebGL mip rendering requires a viewport inside the selected mip extent');
      const [minDepth, maxDepth] = rasterState?.depth ?? (!target ? this._viewportDepth :
        this._shaderEncodedOutput ? [0, 1] : targetViewportDepth(v));
      if (!(screen && vx === 0 && vy === 0 && vw === screen[0] && vh === screen[1]) &&
          (vx !== 0 || vy !== 0 || vw !== bufferWidth || vh !== bufferHeight || minDepth !== 0 || maxDepth !== 1))
        frame.viewport = [vx, vy, vw, vh, minDepth, maxDepth];
      // WebGPU takes the switch from CanvasTarget and the rectangle from
      // the selected target. WebGL binds both from the selected target.
      const scissorTest = this._shaderEncodedOutput ? (target ? target.scissorTest : this._scissorTest)
        : !clearOnly && (rasterState?.scissorTest ?? this._scissorTest);
      if (scissorTest) {
        // Source clamping: non-negative and inside the drawing buffer.
        const px = target && this._shaderEncodedOutput ? Math.trunc : (this._scissorRound ?? Math.floor);
        const sc = rasterState?.scissor ?? (target ? target.scissor : this._scissor), rawH = Math.floor(px(sc.w * pr) / divisor);
        const rawY = this._bottomLeftOrigin ? bufferHeight - px(sc.y * pr) - rawH : px(sc.y * pr);
        const sx = Math.max(0, px(sc.x * pr)), sy = Math.max(0, rawY);
        // WebGPU source: clamp each component to >= 0, then fit inside the buffer.
        // WebGL: the GL scissor box is intersected with the buffer, so a negative
        // origin also shortens the box.
        const clip = this._bottomLeftOrigin;
        const sw = Math.max(0, Math.min(Math.floor(px(sc.z * pr) / divisor) + (clip ? Math.min(0, px(sc.x * pr)) : 0), bufferWidth - sx)),
          sh = Math.max(0, Math.min(rawH + (clip ? Math.min(0, rawY) : 0), bufferHeight - sy));
        // The source tests scissor equality before scaling its mip extent.
        if (!(screen && px(sc.x) === 0 && px(sc.y) === 0 && px(sc.z) === screen[0] && px(sc.w) === screen[1]) &&
            (sx !== 0 || sy !== 0 || sw !== bufferWidth || sh !== bufferHeight))
          frame.scissor = [webglMip ? Math.min(sx, bufferWidth) : sx, webglMip ? Math.min(sy, bufferHeight) : sy, sw, sh];
      }
      if (hdr) {
        if (!this._compositedAlpha()) frame.clearColor[3] = 1;
        frame.output = {toneMapping: tone, exposure: this.toneMappingExposure};
      }
      // Source output loads the canvas and draws the conversion quad. Its
      // unused clear must not reject signed HDR values that were valid in the
      // private floating-point framebuffer immediately preceding this pass.
      if (outputProfile?.sourceCanvasOutput && frame.loadOp === 'load') frame.clearColor = [0, 0, 0, 0];
      // WebGPU clears at pass start, before the scissor applies to draws.
      if (!this._shaderEncodedOutput && !clearOnly && (target || frame.scissor))
        frame.clearAttachmentsBeforeScissor = true;
      if (target && !this._shaderEncodedOutput) {
        const context = inspectThreeMRT(THREE, this);
        // The source background overrides the ordinary primary clear before
        // MRT defaults are selected. Capture it now, before queued preparation
        // or node updates can change the scene; authored MRT clears still win.
        const background = !clearOnly && scene.isScene === true && !scene.backgroundNode?.isNode &&
          scene.background?.isColor ? scene.background : null;
        if (context) frame.clearColors = target.textures.map((texture, index) => {
          const color = context.mrt?.getClearColor(texture.name);
          return color ? [color.r, color.g, color.b, color.a]
            : index === 0 ? background ? [background.r, background.g, background.b, 1] : frame.clearColor.slice() : [0, 0, 0, 1];
        });
      }
      return frame;
    }
    render(scene, camera) {
      if (this._initialized === false && !this._deferUntilInitialized) throw new Error(NOT_INITIALIZED);
      return this._renderCall(scene, camera);
    }
    _beforeRender() {}
    setOpaqueSort(method) { this._opaqueSort = method; }
    setTransparentSort(method) { this._transparentSort = method; }
    isOccluded(object) { return this._occlusionContext && this.backend.isOccluded(this._occlusionContext, object); }
    getRenderObjectFunction() { return this._renderObjectFunction; }
    setRenderObjectFunction(value) { this._renderObjectFunction = value; }
    _getShadowNodes(material) { return THREE.Renderer.prototype._getShadowNodes.call(this, material); }
    renderObject(object, scene, camera, geometry, source, group, lightsNode, clippingContext = null, passId = null) {
      if (typeof this._handleObjectFunction !== 'function')
        fail('SOURCE', 'Native renderObject requires an active source draw capture');
      const material = scene.overrideMaterial;
      const state = material ? captureThreeShadowMaterialState(material) : null;
      const sourceMaterial = this._currentSourceMaterial;
      try { return THREE.Renderer.prototype.renderObject.call(this, object, scene, camera, geometry, source, group,
        lightsNode, clippingContext, passId); }
      catch (error) {
        // The retained lifecycle restores its overrides on normal completion.
        // A native admission failure must not leak the last caster into later
        // application draws when the source callback stack unwinds early.
        if (state) Object.assign(material, state);
        this._currentSourceMaterial = sourceMaterial; throw error;
      }
    }
    _renderCall(scene, camera) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._isDeviceLost === true && this._initialized) return;
      if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
      if (!(scene instanceof THREE.Object3D) || !(camera instanceof THREE.Camera)) fail('SOURCE', 'Expected a source scene and camera');
      if (this._initialized) normalizeNativeShadowMap(this);
      this._beforeRender();
      this.info.calls++;
      // WebGPU counts render calls here. WebGL counts the source draws
      // that survive group, geometry and instance range selection.
      if (!this._shaderEncodedOutput) this.info.render.calls++;
      this.info.render.frameCalls++;
      // The Inspector, source hooks and queued work must all observe the
      // same attachment, including the private linear input to _renderOutput.
      const frameBuffer = !this._shaderEncodedOutput && this.needsFrameBufferTarget
        ? this._getNativeFrameBufferTarget() : null;
      return this._inspectRender(scene, camera, frameBuffer ?? this._renderTarget ?? this._outputRenderTarget,
        () => this._renderFrame(scene, camera, null, frameBuffer), frameBuffer !== null);
    }
    _inspectRender(scene, camera, renderTarget, run, selectInput = false) {
      // Source timestamp UID shape `<call id>:f<frame>` (Inspector groups by call id).
      const uid = `render:${++this._renderUid}:f${this.info.frame}`, previousTimestamp = this._timestampScope,
        previousOperations = this._operationScope;
      const context = {camera, renderTarget};
      const timestamp = this._timestamps.begin('render', uid, context);
      if (selectInput) {
        // r186 selects the linear input before calling the Inspector. Capture
        // still needs the original output selector to plan all output layers.
        const target = this._renderTarget, face = this._activeCubeFace, mip = this._activeMipmapLevel;
        this._renderTarget = renderTarget; this._activeCubeFace = this._activeMipmapLevel = 0;
        try { this._inspector.beginRender(uid, scene, camera, renderTarget); }
        finally { this._renderTarget = target; this._activeCubeFace = face; this._activeMipmapLevel = mip; }
      } else this._inspector.beginRender(uid, scene, camera, renderTarget);
      try {
        this._timestampScope = timestamp;
        this._operationScope = this._backend._capture(context);
        return run();
      } finally {
        this._timestampScope = previousTimestamp; this._operationScope = previousOperations;
        this._inspector.finishRender(uid);
      }
    }
    // A warm draw can still queue on a new binding. Its lighting must
    // retain the same off-camera inputs as a cold capture.
    _captureLightingOptions(scene, destination, overrideMaterial, passCameraRequired, profile) {
      if (destination !== this || overrideMaterial || passCameraRequired || !scene.isScene) return {};
      if (profile === undefined) profile = destination._dispatcher?.entry(scene)?.room ?? undefined;
      let propCount = 0, propVertices = 0;
      return {
        stageCasters: resolvedVisualStaging !== 'none',
        // A queued frame can precede device acquisition. Use the requested
        // canvas profile here, before _hdrVisualPreset has been initialized.
        intersectsCamera: forwardStudio && resolvedVisualStaging === 'full' && !this.alpha &&
          !profile?.water && (this._shaderEncodedOutput
            ? !this._webglVisualReason(this._toneMapping(this._programFrame?.toneMapping ?? this.toneMapping))
            : this._usesVisualPipelineCanvas()) ? intersectsDaylightMesh : null,
        selectRoomProp: forwardStudio ? object => {
          if (profile !== null && isRoomPanel(object, this._roomShapes)) {
            if (profile === undefined) profile = roomCandidate(scene);
            return Boolean(profile);
          }
          if (propCount >= 32 || !isRoomProp(object)) return false;
          const g = object.geometry, size = g.index?.count ?? g.attributes.position?.count;
          if (g.type === 'PlaneGeometry' || !(size > 36 && size + propVertices <= 240000)) return false;
          if (profile === undefined) profile = roomCandidate(scene);
          if (!profile?.glossy && !profile?.volume && !profile?.propShadows) return false;
          propCount++; propVertices += size;
          return true;
        } : null,
      };
    }
    _makeRequest(scene, camera, clearOnly = null, captureCameras = true, sourceTarget = this._renderTarget,
      sceneLifecycle = null, sourceCanvasOutput = false, target = this._renderTarget) {
      const mipLevel = this._activeMipmapLevel, face = this._activeCubeFace, mrt = this._mrt;
      const renderId = this.info.calls;
      const previousNativeRenderDepth = this._nativeRenderDepth;
      const nativeRender = !this._shaderEncodedOutput && !clearOnly && captureCameras;
      const nativeRenderDepth = previousNativeRenderDepth + Number(nativeRender);
      const nativeClearContextKey = nativeRender && target
        ? `${target.textures.length}:${target.texture.format}:${target.texture.type}:${target.samples}:${target.depthBuffer}:${target.stencilBuffer}-${mrt?.id ?? 'default'}-${nativeRenderDepth}` : null;
      const depthClearValue = this.getClearDepth(), stencilClearValue = this._clearStencil;
      this._nativeRenderDepth = nativeRenderDepth;
      try {
      if (!this._shaderEncodedOutput && captureCameras && this._initialized)
        this._captureNativeDepthInitialization(target, mipLevel, face, clearOnly);
      if (sceneLifecycle && this._initialized) this._beginSceneLifecycle(sceneLifecycle, {target, sourceTarget, renderId, sourceFace: face, sourceMip: mipLevel});
      const sceneReference = sceneLifecycle?.scene ?? scene;
      const overrideMaterial = sceneReference.isScene === true ? sceneReference.overrideMaterial : null;
      const passCameraRequired = this._shaderEncodedOutput && !clearOnly && captureCameras && requiresThreePassCamera(this);
      // Source-verified passes retain temporary jitter and AO exclusions after
      // public state is restored. Check before capturing a destination or retaining GPU
      // generations. Hook-bearing scenes keep their existing public identities;
      // they need a broader synchronous command capture before admission here.
      let requiredMaterialFrame = null, requiredShadows = null;
      const shadowOnly = this._webglOutputCapture === 'shadows';
      if (passCameraRequired) {
        if (this.sortObjects && (this._opaqueSort || this._transparentSort))
          fail('UNSUPPORTED', 'Pinned pass capture requires a callback-free scene without custom sorting');
        requiredMaterialFrame = captureThreeMaterialState(THREE, scene, {camera, overrideMaterial, selectionOnly: true, allowInstances: true, allowDeformations: true, allowLod: true, lodSource: sourceLod,
          allowEmpty: !!this._webglOutputCapture,
          exclusions: getThreePassExcludedObjects(this),
          maxNodes: sceneLimits.maxNodes ?? 16384, maxMaterials: maxBindings,
          maxValues: MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues});
        if (!requiredMaterialFrame?.cameraSafe())
          fail('UNSUPPORTED', 'Pinned pass capture requires ordinary callback-free scene and camera state');
        requiredMaterialFrame.shadowOnly = shadowOnly;
        requiredShadows = this._passShadows.inspect(scene, requiredMaterialFrame, this.shadowMap, {
          camera, pixelRatio: this._pixelRatio,
          maxValues: MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues - requiredMaterialFrame.values,
          maxTextureSize: this._device?.limits.maxTextureDimension2D ?? 8192,
          reversedDepth: this.reversedDepthBuffer === true,
          clipping: this.clippingPlanes.length > 0 || this.localClippingEnabled});
      }
      // Each accepted call keeps its source sort selection while pipelines are
      // prepared. Changing a sorter for the next call cannot reorder this one.
      const sortState = Object.freeze({sortObjects: this.sortObjects === true,
        opaqueSort: this._opaqueSort, transparentSort: this._transparentSort});
      const canvasTarget = this.getCanvasTarget(), canvas = canvasTarget.domElement, canvasSize = this._bufferSize();
      if (!this._shaderEncodedOutput) assertThreeNativeTargetWrite(this, target);
      const destination = target ? this._targets.capture(target, {initialize: !this._shaderEncodedOutput}) : this;
      let backgroundState = !this._shaderEncodedOutput || passCameraRequired ? captureThreeBackground(THREE, sceneLifecycle?.backgroundScene ?? scene) : undefined;
      if (passCameraRequired) backgroundState = Object.freeze({background: null, ...backgroundState, shadowMapEnabled: this.shadowMap.enabled});
      if (!clearOnly && !passCameraRequired) backgroundState = lightProfile(this, scene, camera, destination, mrt, backgroundState);
      const capture = PMREM_CAPTURES.get(this);
      const pmremScope = this._shaderEncodedOutput && capture, pmrem = pmremScope?.generator;
      const pmremDraw = pmrem && pmrem._lodMeshes.includes(scene) &&
        [pmrem._cubemapMaterial, pmrem._equirectMaterial, pmrem._ggxMaterial, pmrem._blurMaterial].includes(scene.material);
      const pmremScene = pmremScope?.scene && (scene === pmremScope.scene || scene === pmrem._backgroundBox);
      if (pmremDraw || pmremScene) {
        backgroundState = Object.freeze({background: null, ...(backgroundState ?? captureThreeBackground(THREE, sceneLifecycle?.backgroundScene ?? scene)), shadowMapEnabled: false});
      }
      const outputProfile = target ? null : this._captureOutputProfile(this.outputColorSpace, sourceCanvasOutput);
      const frame = this._frame(scene, clearOnly, target, mipLevel, outputProfile, sceneLifecycle?.rasterState);
      if (!this._shaderEncodedOutput) backgroundState = captureEnvironment(this, scene, backgroundState);
      const key = sceneKey(this, scene, backgroundState);
      if (!clearOnly && this._timestampScope) frame.timestamp = this._timestampScope;
      if (!clearOnly && this._operationScope) frame.operations = this._operationScope;
      // RenderPass/normal/depth passes restore this property immediately after
      // render(). Capture its selector now; source objects stay application-owned.
      const c = this._clearColor, a = this._clearAlpha;
      // Small callback-free shader passes (FullScreenQuad) are private data views;
      // general scenes and hooked roots retain their established source path.
      const snapshot = this._shaderEncodedOutput && !shadowOnly ? pmremDraw ? this._passSnapshots.capturePMREM(scene, camera)
        : pmremScene ? scene === pmremScope.scene ? pmremScope.snapshot.retain(camera)
          : this._passSnapshots.capturePMREMScene(scene, camera, this._device)
        : this._passSnapshots.capture(scene, camera) : null;
      if (pmremDraw && !snapshot) fail('UNSUPPORTED', 'PMREM filtering requires its ordinary source plane and shader values');
      let cameraSource = snapshot ? camera : null;
      if (this._shaderEncodedOutput && destination.shape?.webglCube && !snapshot && captureCameras) {
        // CubeCamera submits six public renders before preparation can finish.
        // Keep those source face poses even if the next capture moves it while
        // the first cube is queued. Scene/material ownership is unchanged.
        if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
        cameraSource = camera;
        camera = captureThreeCamera(THREE, camera);
      }
      let matricesUpdated = sceneLifecycle?.begun === true;
      if (camera?.isArrayCamera === true && captureCameras) {
        if (!Array.isArray(camera.cameras) || camera.cameras.length > 256 || camera.isMultiViewCamera)
          fail('UNSUPPORTED', 'Expected an ordinary ArrayCamera with at most 256 views');
        // WebGL child viewports already use physical bottom-left pixels. Native
        // WebGPU canvas views (and internal post-processing frameBufferTargets,
        // matching WebGPUBackend.js:2261) use logical units scaled by pixelRatio.
        frame.arrayCamera = {pixelRatio: this._shaderEncodedOutput || (target && target.isPostProcessingRenderTarget !== true) ? 1 : this._pixelRatio,
          clipSpace: this._shaderEncodedOutput ? 'webgl' : 'webgpu',
          targetSize: target ? [Math.max(1, Math.floor(target.width / 2 ** mipLevel)), Math.max(1, Math.floor(target.height / 2 ** mipLevel))] : this._bufferSize()};
      }
      const native = !this._shaderEncodedOutput && !clearOnly;
      // Before initialization, the source renderer prepares at its asynchronous
      // boundary. Texture feature/layout admission needs the actual device.
      const nodeCaptureDeferred = native && !this._initialized;
      const request = {frame, nativeRenderDepth, depthClearValue, stencilClearValue,
        resolveColor: !(this._shaderEncodedOutput && clearOnly && destination.shape?.sampleCount > 1)};
      // A returned PMREM target is also a legal application draw destination.
      // Classify only the helper's own operations while it holds the target.
      if (!this._shaderEncodedOutput && capture && target &&
          (target === capture.target || target === capture.generator._pingPongRenderTarget)) {
        request.lightingBake = capture.scene
          ? !!clearOnly || scene === capture.scene || scene === capture.generator._backgroundBox
          : capture.generator._lodMeshes.includes(scene);
      }
      // Queued poses and pass snapshots can be fresh objects even when
      // the source scene and camera still share the same visual history.
      if (destination === this && !resolvedVisualPreset.isParity) {
        request.visualCamera = camera;
        if (snapshot) request.visualScene = scene;
      }
      if (target && !this._shaderEncodedOutput && captureCameras) {
        // Freeze the source descriptor at beginRender, not during compilation
        // or after queued object/node updates. A clear establishes the same
        // per-view policy without executing the scene lifecycle.
        request.onBeginRender = () => {
          request.resolveColor = this._targets.captureResolvePolicy(destination, {mipLevel, face});
          if (clearOnly || destination.shape.sourceSamples === 1) return;
          // Unlike the cached resolve descriptor, source store flags are live
          // on every beginRender. Freeze them before object/node callbacks and
          // deferred preparation; each discarded aspect starts with a clear.
          const frame = request.frame;
          const clearColor = this._captureNativeClearColor(nativeClearContextKey, sceneLifecycle?.backgroundScene ?? scene);
          const discardColor = target.storeMultisampledColorBuffer === false;
          frame.storeOp = discardColor ? 'discard' : 'store';
          if (discardColor) {
            frame.loadOp = 'clear';
            frame.clearColor = clearColor.slice();
            if (frame.clearColors) frame.clearColors = target.textures.map((texture, index) => {
              const authored = mrt?.getClearColor(texture.name);
              return authored ? [authored.r, authored.g, authored.b, authored.a]
                : index === 0 ? clearColor.slice() : [0, 0, 0, 1];
            });
          }
          if (destination.shape.depthAttachment && destination.shape.depthFormat !== null) {
            const discardDepth = target.storeMultisampledDepthBuffer === false;
            frame.depthStoreOp = discardDepth ? 'discard' : 'store';
            if (discardDepth) {
              frame.depthLoadOp = 'clear';
              frame.clearDepth = request.depthClearValue;
            }
          }
          if (frame.stencilLoadOp !== undefined) {
            const discardStencil = target.storeMultisampledStencilBuffer === false;
            frame.stencilStoreOp = discardStencil ? 'discard' : 'store';
            if (discardStencil) {
              frame.stencilLoadOp = 'clear';
              frame.clearStencil = threeWebGPUStencilValue(request.stencilClearValue, fail) & 0xff;
            }
          }
        };
        if (clearOnly) request.onBeginRender();
      }
      const nodeFrame = native && !nodeCaptureDeferred
        ? this._captureNodeFrame({scene, camera, destination, backgroundState, overrideMaterial, captureCameras, mrt, renderId, sourceTarget, mipLevel, face, sortState, sceneLifecycle, canvasTarget, sourceCanvasOutput, onBeginRender: request.onBeginRender}) : null;
      if (nodeFrame) matricesUpdated = true;
      if (nodeFrame?.sceneHierarchy) backgroundState = Object.freeze({background: null, ...backgroundState,
        nativeSceneProfile: Object.freeze({key, shadows: this.shadowMap.enabled})});
      // Native callbacks retain the original camera in _captureNodeFrame.
      // Fixed draws can wait on pipeline/texture preparation; capture their
      // camera only after the source matrix and node updates finish. Array
      // callbacks and camera-array nodes must receive the original parent.
      if (native && !nodeCaptureDeferred && captureCameras) {
        if (!matricesUpdated) this._updateNativeMatrices(scene, camera);
        camera = camera.isArrayCamera ? captureThreeArrayCamera(THREE, camera) : captureThreeCamera(THREE, camera);
        matricesUpdated = true;
      }
      const toneMappingMode = this._toneMapping();
      const wantsHdrOutput = !sourceCanvasOutput && this._wantsHdr(toneMappingMode);
      const requestHdr = !target && wantsHdrOutput;
      const requestSrgbView = target ? false : this._canvasSrgbView(outputProfile?.space ?? this.outputColorSpace,
        wantsHdrOutput, outputProfile);
      let deferWebglCapture = false;
      if (this._shaderEncodedOutput && !clearOnly && !snapshot && !pmremDraw && !pmremScene &&
          !requiredMaterialFrame && !requiredShadows && !passCameraRequired && captureCameras &&
          !this._drain && !this._preparing && !this._pending.length && !destination.shape?.webglCube &&
          !(this.toneMapping === THREE.CustomToneMapping && !target) &&
          !(this.sortObjects && (this._opaqueSort || this._transparentSort))) {
        if (destination !== this || (
            this._canvases.matches(canvasTarget, ...canvasSize, canvas) &&
            requestHdr === this._hdr && (requestHdr || requestSrgbView === this._srgbView) &&
            sourceCanvasOutput === this._sourceCanvasOutput &&
            (outputProfile?.key ?? null) === this._outputProfileKey)) {
          const readyImmediateEntry = destination._dispatcher?.entry(scene);
          deferWebglCapture = Boolean(readyImmediateEntry && readyImmediateEntry.key === key &&
            readyImmediateEntry.glRows === (target ? glTargetRows : this._glHistoryRows(requestHdr, this._webglFrameToken ?? null)) &&
            (readyImmediateEntry.clipping || !overrideMaterial?.clippingPlanes?.length));
        }
      }
      let materialFrame = null;
      if (native && !nodeCaptureDeferred) {
        try { materialFrame = this._captureMaterialFrame({scene, nodeFrame, overrideMaterial}); }
        catch (error) { this._releaseRequest({nodeFrame}); throw error; }
      } else if (this._shaderEncodedOutput && !clearOnly && !snapshot && !deferWebglCapture && (!this.shadowMap.enabled || requiredMaterialFrame)) {
        // Keep accepted selectors before asynchronous preparation. Ordinary
        // shader data is captured separately below, preserving source program
        // identities and hooked projection/shadow work's observation boundaries.
        materialFrame = requiredMaterialFrame ?? this._captureMaterialFrame({scene, camera, overrideMaterial, selectionOnly: true, copyMaterialValues: true});
        if (requiredMaterialFrame) this._materialCaptureValues += materialFrame.values;
      }
      // Captures already own source resource leases. Publish each additional
      // lease immediately so a later acquisition failure can release all of it.
      Object.assign(request, {snapshot, nodeFrame, materialFrame, pmremInput: pmremDraw ? pmremScope.input : null});
      try {
        // PMREM faces set their source uniforms before fromScene returns.
        // A preflight capture alone must not allocate the lookup texture.
        if (pmremScene) snapshot.prepareUniforms();
        if (passCameraRequired && !shadowOnly && overrideMaterial?.isShaderMaterial) {
          request.overrideSnapshot = this._passSnapshots.captureMaterial(overrideMaterial);
          if (!request.overrideSnapshot) fail('UNSUPPORTED', 'Pinned pass shader overrides require ordinary callback-free material values');
        }
        let webglSourceCamera = null;
        if (deferWebglCapture) {
          // Steady-state synchronous WebGL renders consume source matrices,
          // cameras and upload histories immediately inside _submit() before
          // render() returns. Defer deep object/geometry snapshotting unless
          // this request actually has to queue behind async preparation.
          const liveCamera = camera;
          const liveSortObjects = this.sortObjects;
          const liveShadowEnabled = this.shadowMap.enabled;
          request._captureWebglForDefer = () => {
            if (!liveShadowEnabled) {
              request.materialFrame = this._captureMaterialFrame({scene, camera: liveCamera, overrideMaterial, selectionOnly: true, copyMaterialValues: true});
            }
            const mf = request.materialFrame;
            if (mf?.cameraSafe?.()) {
              if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
              if (liveCamera.parent === null && liveCamera.matrixWorldAutoUpdate === true) liveCamera.updateMatrixWorld();
              request.webglSourceCamera = liveCamera;
              const camSnap = captureThreeCamera(THREE, liveCamera);
              request.camera = camSnap;
              request.programFrame.cameraSource ??= liveCamera;
              request.programFrame.cameraSnapshot = camSnap;
              mf.instanceFrame = this._passInstances.capture(scene, camSnap, mf, {
                ...this._captureLightingOptions(scene, destination, overrideMaterial, passCameraRequired, backgroundState?.roomProfile),
                maxValues: Math.max(0, MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues), sortObjects: liveSortObjects, required: false,
                captureTexture: texture => this._capturePMREMTexture(texture, null, 'Instance morph')});
              if (mf.instanceFrame) {
                mf.values += mf.instanceFrame.values;
                this._materialCaptureValues += mf.instanceFrame.values;
                if (mf.instanceFrame.projectedMaterials) {
                  request.overrideMaterial = mf.overrideMaterial;
                  if (target) request.hiddenObjects = collectHiddenObjects(scene, request);
                }
              }
              if (!shadowOnly) {
                request.uniformSnapshots = this._programUniformSnapshots.capture(mf.materials.keys(),
                  material => destination._programSupport?.uniformsSourceFor(material));
                request.programFrame.uniformSnapshots = request.uniformSnapshots;
              }
            }
          };
        } else if (this._shaderEncodedOutput && captureCameras && !snapshot && materialFrame?.cameraSafe?.() &&
            !(this.sortObjects && (this._opaqueSort || this._transparentSort))) {
          // Keep one camera value per accepted draw, including SSAA's distinct
          // projections. Callback-free rigid draws also retain their accepted
          // geometry selector and world matrix in private views below. Required
          // passes also capture admitted deformation at this source boundary.
          if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
          if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
          webglSourceCamera = camera;
          cameraSource ??= camera;
          camera = captureThreeCamera(THREE, camera);
          materialFrame.instanceFrame = this._passInstances.capture(scene, camera, materialFrame, {
            ...this._captureLightingOptions(scene, destination, overrideMaterial, passCameraRequired, backgroundState?.roomProfile),
            maxValues: MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues - (requiredShadows?.values ?? 0), sortObjects: this.sortObjects, required: passCameraRequired,
            shadowCasters: requiredShadows?.casters,
            selectShadowCasters: requiredShadows?.selectCasters,
            captureTexture: texture => this._capturePMREMTexture(texture, null, 'Instance morph')});
          if (materialFrame.instanceFrame) {
            materialFrame.values += materialFrame.instanceFrame.values;
            this._materialCaptureValues += materialFrame.instanceFrame.values;
            // Animated and LOD packets already performed source projection
            // work at acceptance. Rewalking the live hierarchy while queued
            // would overwrite later public bone/bind-matrix or topology edits.
            if (passCameraRequired && (materialFrame.instanceFrame.deformations?.size || materialFrame.instanceFrame.lods?.size)) matricesUpdated = true;
          }
          if (requiredShadows) {
            materialFrame.shadowFrame = requiredShadows.capture(materialFrame.instanceFrame, camera, {
              captureTexture: texture => this._capturePMREMTexture(texture, null, 'Pass shadow')});
            materialFrame.values += requiredShadows.values; this._materialCaptureValues += requiredShadows.values;
            matricesUpdated = true;
          }
        }
        if (!deferWebglCapture && !shadowOnly && webglSourceCamera && materialFrame?.cameraSafe()) {
          request.uniformSnapshots = this._programUniformSnapshots.capture(materialFrame.materials.keys(),
            material => destination._programSupport?.uniformsSourceFor(material));
        }
        const hiddenObjects = this._shaderEncodedOutput && target && !clearOnly && !snapshot
          ? collectHiddenObjects(scene, request, sceneLimits.maxNodes ?? 16384) : null;
        Object.assign(request, {scene: snapshot?.root ?? scene, camera: snapshot?.camera ?? camera, matricesUpdated, clearOnly, destination, mipLevel, face, frame, hiddenObjects,
          overrideMaterial: snapshot?.overrideMaterial !== undefined ? snapshot.overrideMaterial :
            materialFrame?.instanceFrame?.projectedMaterials ? materialFrame.overrideMaterial : request.overrideSnapshot?.material ?? overrideMaterial, mrt,
          webglSourceCamera, passCameraRequired,
          nodeCaptureDeferred, captureCameras, backgroundState, renderId, sourceTarget, canvasTarget, canvas, canvasSize, sortState, sceneLifecycle, sourceCanvasOutput,
          canvasFrameToken: this._shaderEncodedOutput ? this._webglFrameToken ?? null : null,
          generateCubeMipmaps: !clearOnly && (this._shaderEncodedOutput
            ? target?.isWebGLCubeRenderTarget === true && mipLevel === 0
            : target?.isCubeRenderTarget === true) && target.texture.generateMipmaps,
          generateColorMipmaps: !clearOnly && target && (target.textures.length > 1 ||
            this._shaderEncodedOutput && target.isWebGL3DRenderTarget === true || !this._shaderEncodedOutput &&
            (destination.historyGroup || !destination.shape.cube && !destination.shape.array && !destination.shape.volume))
            ? target.textures.flatMap((texture, index) => texture.generateMipmaps ? [index] : []) : null,
          linearClearColor: this.alpha ? [c.r * a, c.g * a, c.b * a, a] : [c.r, c.g, c.b, 1],
          hdr: requestHdr,
          srgbView: requestSrgbView, outputProfile, key,
          programFrame: {toneMapping: this.toneMapping, toneMappingExposure: this.toneMappingExposure,
            uniformSnapshots: request.uniformSnapshots,
            passTextureEntries: snapshot?.targetEntries ?? request.overrideSnapshot?.targetEntries,
            outputColorSpace: this.outputColorSpace, pixelRatio: this._pixelRatio, height: this._height,
            logarithmicDepthBuffer: this.logarithmicDepthBuffer === true,
            reversedDepthBuffer: this.reversedDepthBuffer === true,
            ...(materialFrame?.shadowFrame ? {shadowMap: materialFrame.shadowFrame.settings, shadowMapType: materialFrame.shadowFrame.settings.type} : {}),
            ...(cameraSource ? {cameraSource, cameraSnapshot: snapshot?.camera ?? camera} : {}),
            ...(this._shaderEncodedOutput ? {
              passAutoClear: this.autoClear,
              transmissionClearColor: [c.r, c.g, c.b, a],
              passClear: clearOnly ? {...clearOnly} : {color: this.autoClear && this.autoClearColor,
                depth: this.autoClear && this.autoClearDepth, stencil: this.autoClear && this.autoClearStencil},
              passBackgroundClear: clearOnly ? null : {color: this.autoClearColor, depth: this.autoClearDepth, stencil: this.autoClearStencil},
            } : {})}});
        if (pmremDraw || pmremScene) {
          let roots = PMREM_EXECUTIONS.get(pmrem);
          if (!roots) PMREM_EXECUTIONS.set(pmrem, roots = new Map());
          let destinations = roots.get(scene);
          if (!destinations) roots.set(scene, destinations = new Map());
          destinations.set(destination, request.scene);
        }
        request.programTextures = this._captureFramebufferBindings();
        request.releaseDestination = destination === this ? null : this._targets.retainGeneration(destination);
        if (nodeFrame && destination !== this && !destination._dispatcher && this._targets.replacesPreservedTarget(destination))
          request.releaseGeometryUploads = retainGeometryUploads(this._device, nodeFrame.bundleGeometries);
        request.releaseCanvas = this._canvases.retain(canvasTarget, canvas);
        // Compilation does not execute GL state. Publish a render's token only
        // after all captures succeed, preserving explicit pass calls around
        // deferred draws without imposing state work on ordinary renderers.
        request.programFrame.passState = this._shaderEncodedOutput && captureCameras ? captureThreePassState(this) : null;
        if (this._shaderEncodedOutput && !target && !clearOnly && this.toneMapping === THREE.CustomToneMapping &&
            (snapshot || materialFrame?.cameraSafe()) && (!sortState.sortObjects || !sortState.opaqueSort && !sortState.transparentSort)) {
          // Keep an ordinary custom curve with its accepted deferred draw.
          // Existing callback-free capture profiles avoid freezing a hook's
          // reads/writes of global shader state. Inspect descriptors so an
          // accessor-backed chunk keeps its original live evaluation boundary.
          const chunk = Object.getOwnPropertyDescriptor(THREE.ShaderChunk, 'tonemapping_pars_fragment');
          if (typeof chunk?.value === 'string') request.programFrame.toneMappingChunk = chunk.value;
        }
        return request;
      } catch (error) { this._releaseRequest(request); throw error; }
      } finally {
        this._restoreSceneLifecycle(sceneLifecycle);
        this._nativeRenderDepth = previousNativeRenderDepth;
      }
    }
    _updateNativeMatrices(scene, camera) {
      if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
      updateThreeCameraProjection(THREE, this, camera);
      if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
    }
    _sceneLifecycle(root, camera, compilation = false, targetScene = null) {
      if (this._shaderEncodedOutput || !(camera instanceof THREE.Camera)) return null;
      const scene = root.isScene === true ? root : targetScene?.isScene === true ? targetScene : dispatchScene(THREE);
      return {root, scene, camera, compilation, targetScene, backgroundScene: targetScene ?? scene, begun: false, finished: false,
        entrySelection: {target: this._renderTarget, face: this._activeCubeFace, mip: this._activeMipmapLevel}};
    }
    _beginSceneLifecycle(lifecycle, {target, sourceTarget, renderId, sourceFace = this._activeCubeFace, sourceMip = this._activeMipmapLevel}) {
      if (lifecycle.begun || lifecycle.outputQuad && lifecycle.compilation) return;
      const {scene, camera, compilation} = lifecycle;
      const frame = this._nodes.nodeFrame;
      lifecycle.previousRenderId = frame.renderId;
      lifecycle.previousDispatcher = this._currentRenderObjectFunction;
      lifecycle.previousFullscreen = this._fullscreenPass;
      // Select once, before the scene hook. Compilation ignores the explicit
      // dispatcher but still uses a subclass or instance renderObject override.
      lifecycle.renderObjectFunction = (!compilation && this._renderObjectFunction) || this.renderObject;
      this._currentRenderObjectFunction = lifecycle.renderObjectFunction;
      lifecycle.restoreRenderId = true;
      lifecycle.begun = true;
      const selection = compilation ? lifecycle.entrySelection : {target: sourceTarget, face: sourceFace, mip: sourceMip};
      this._renderTarget = selection.target; this._activeCubeFace = selection.face; this._activeMipmapLevel = selection.mip;
      // Native render() selects its private working target before scene hooks.
      // Compilation passes that same target as an argument, without changing
      // the public selector. The owned canvas still submits through its session.
      let callbackTarget = target;
      if (!lifecycle.outputQuad && target === null && this.needsFrameBufferTarget && typeof THREE.Renderer?.prototype?._getFrameBufferTarget === 'function') {
        callbackTarget = lifecycle.visualTarget ?? this._getNativeFrameBufferTarget();
        lifecycle.visualTarget = callbackTarget;
        if (!compilation) {
          lifecycle.outputSelection = {target: sourceTarget, face: this._activeCubeFace, mip: this._activeMipmapLevel};
          this._renderTarget = callbackTarget; this._activeCubeFace = 0; this._activeMipmapLevel = 0;
        }
      }
      lifecycle.target = callbackTarget;
      // The source selects the RenderContext before Scene-before but replaces
      // its fullscreenPass flag only after projection. Canvas contexts are
      // distinct by MRT and nesting depth, even on a shared canvas.
      this._fullscreenPass = !compilation && !callbackTarget &&
        this._fullscreenCanvases.get(this._mrt ?? this)?.has(this._nativeRenderDepth) === true;
      frame.renderId = compilation ? frame.renderId + 1 : renderId;
      try {
        // r186 compileAsync projects the clipping view before updating
        // the camera. Rendering selects the newly updated view instead.
        if (compilation) lifecycle.clippingView = camera.matrixWorldInverse.clone();
        this._updateNativeMatrices(lifecycle.root, camera);
        // Source viewport/scissor and the global clipping view precede the
        // scene callback. Its material, background and list edits come later.
        const viewport = callbackTarget?.viewport ?? this._viewport;
        lifecycle.rasterState = {
          viewport: viewport.clone(),
          scissor: (callbackTarget?.scissor ?? this._scissor).clone(),
          scissorTest: this._scissorTest,
          screen: callbackTarget ? this._bufferSize() : null,
          pixelRatio: callbackTarget ? 1 : this._pixelRatio,
          depth: callbackTarget ? targetViewportDepth(viewport) : this._viewportDepth.slice(),
          // Default render-context extents precede the callback, but target
          // textures are updated afterward and may have been resized by it.
          bufferSize: callbackTarget ? null : this._bufferSize(),
        };
        if (!compilation) lifecycle.clippingView = camera.matrixWorldInverse.clone();
        lifecycle.hooked = lifecycle.targetScene !== null || scene.onBeforeRender !== THREE.Object3D.prototype.onBeforeRender ||
          scene.onAfterRender !== THREE.Object3D.prototype.onAfterRender;
        scene.onBeforeRender(this, lifecycle.root, camera, callbackTarget);
        lifecycle.hooked ||= scene.onAfterRender !== THREE.Object3D.prototype.onAfterRender;
        lifecycle.extraLights = [];
        if (lifecycle.targetScene && lifecycle.targetScene !== lifecycle.root)
          walkVisibleObjects(lifecycle.targetScene, object => {
            if (object.isLight && object.layers.test(camera.layers)) lifecycle.extraLights.push(object);
          });
        lifecycle.publicTarget = this._renderTarget;
        lifecycle.publicFace = this._activeCubeFace; lifecycle.publicMip = this._activeMipmapLevel;
      } catch (error) { this._restoreSceneLifecycle(lifecycle, false); throw error; }
    }
    _restoreSceneLifecycle(lifecycle, restoreOutput = true) {
      if (!lifecycle?.restoreRenderId) return;
      lifecycle.restoreRenderId = false;
      this._nodes.nodeFrame.renderId = lifecycle.previousRenderId;
      this._currentRenderObjectFunction = lifecycle.previousDispatcher;
      this._fullscreenPass = lifecycle.previousFullscreen;
      if (restoreOutput && lifecycle.outputSelection && !lifecycle.uploadFailed) {
        const {target, face, mip} = lifecycle.outputSelection;
        this._renderTarget = target; this._activeCubeFace = face; this._activeMipmapLevel = mip;
      }
    }
    _finishSceneLifecycle(lifecycle) {
      if (!lifecycle?.begun || lifecycle.finished || lifecycle.compilation) return;
      lifecycle.finished = true;
      if (lifecycle.visualTarget) this._finishVisualOutput(lifecycle.visualTarget);
      // Read the hook at this boundary: before/object hooks may replace it.
      // Accepted parent requests already precede any nested after-hook work.
      lifecycle.scene.onAfterRender(this, lifecycle.root, lifecycle.camera, lifecycle.target);
    }
    _getNodeBundles() {
      return this._nodeBundles ??= createThreeNodeBundles(THREE, {maxEntries: maxDraws,
        maxBytes: sceneLimits.maxGeometryBytes, onGeometry: this._trackNativeGeometry, fail});
    }
    _finishVisualOutput(target) {
      // Studio's presentation pass owns the conversion. Keep r186's
      // observable quad identity and logical statistics separate from the
      // actual native draw count. Source onAfterRender observes both calls.
      const quad = this._outputQuad(target);
      this.info.calls++; this.info.render.calls++; this.info.render.frameCalls++;
      this._inspectRender(quad, quad.camera, null, () => {
        // QuadMesh shares its geometry with application-created quads. Only
        // position has a source upload here. No GPU draw holds this view.
        this._getNodeBundles().captureGeometry(quad.geometry, null, this.info.calls, [{name: 'position'}]).release();
        this.info.update(quad, quad.geometry.attributes.position.count, 1);
      });
    }
    _renderFrame(scene, camera, clearOnly = null, frameBuffer = null) {
      const capture = () => {
        const lifecycle = clearOnly ? null : this._sceneLifecycle(scene, camera);
        const requests = this._makeOutputRequests(scene, camera, clearOnly, true, lifecycle, frameBuffer);
        if (lifecycle) lifecycle.lastRequest = requests.at(-1);
        for (let i = 0; i < requests.length; i++) {
          try { this._dispatchRequest(requests[i]); }
          catch (error) {
            for (const pending of requests.slice(i + 1)) this._releaseRequest(pending);
            throw error;
          }
        }
        this._finishSceneLifecycle(lifecycle);
      };
      // A rejected required pass must not seed a new influence upload version.
      // Include FIFO admission, not just snapshot construction, in the same
      // transaction already used by detached PMREM and sampled compute inputs.
      return this._shaderEncodedOutput && requiresThreePassCamera(this) && this._device
        ? this._getSampledTextureInputs().captureDispatch(capture) : capture();
    }
    _outputQuad(target, layer = 0) {
      let cache = this._outputQuads.get(target);
      if (!cache) {
        const source = new THREE.QuadMesh(new THREE.NodeMaterial());
        source.name = 'Output Color Transform'; source.material.name = 'outputColorTransform';
        cache = {source, quads: new Map(), records: new Set(), epoch: 0, transform: null, dispose: () => {
          if (cache.resizing) return;
          target.removeEventListener('dispose', cache.dispose);
          for (const record of cache.records) { record.retired = true; record.release(); }
          source.material.dispose();
          this._outputQuads.delete(target);
        }};
        target.addEventListener('dispose', cache.dispose);
        this._outputQuads.set(target, cache);
      }
      const transform = `${this.toneMapping},${this.currentColorSpace},${this.xr.isPresenting}`;
      const changed = cache.transform !== null && cache.transform !== transform;
      if (changed) {
        // NodeManager's output key selects one current graph. Switching away
        // and back reconstructs registered functions and working-to-output
        // color conversions. An unchanged key keeps its first construction,
        // even if the global working space changes. Older graphs keep leases.
        cache.epoch++;
        for (const record of cache.records) { record.retired = true; record.release(); }
      }
      cache.transform = transform;
      const key = `${transform},${layer},${cache.epoch}`;
      let quad = cache.quads.get(key);
      if (!quad) {
        // Retain the pinned NodeManager.getOutputNode construction, including
        // alpha un/premultiplication, exposure and the source tone operators.
        let output = THREE.TSL.texture(target.texture, THREE.TSL.screenUV);
        if (target.texture.isArrayTexture === true && target.texture.image.depth > 1)
          output = output.depth(THREE.TSL.int(layer));
        // r186 updates a single public material. A queued pass still needs
        // its own graph and dispatcher key until its last reader retires.
        // Private views must not allocate public object IDs or UUIDs.
        const material = cache.source.material;
        material.fragmentNode = output.renderOutput(this.toneMapping, this.currentColorSpace);
        if (changed) material.needsUpdate = true;
        quad = Object.create(cache.source);
        quad.material = Object.assign(Object.create(material), {fragmentNode: material.fragmentNode,
          version: material.version, _listeners: undefined});
        cache.quads.set(key, quad);
        const record = {quad, references: 0, retired: false, destinations: new Set(), release: () => {
          if (!record.retired || record.references !== 0 || !cache.records.delete(record)) return;
          cache.quads.delete(key); this._outputQuadLeases.delete(quad);
          for (const destination of record.destinations) {
            if (destination === this) this._canvases.retireScene(quad);
            else destination._dispatcher?.retire(quad);
            destination._wanted.delete(quad);
          }
          record.destinations.clear();
        }};
        cache.records.add(record); this._outputQuadLeases.set(quad, record);
      } else if (cache.current !== quad) {
        cache.source.material.fragmentNode = quad.material.fragmentNode;
      }
      cache.current = quad;
      return cache.source;
    }
    _retainOutputQuad(quad) {
      const record = this._outputQuadLeases.get(quad);
      record.references++;
      let held = true;
      return () => { if (held) { held = false; record.references--; record.release(); } };
    }
    _getNativeFrameBufferTarget() {
      this._frameBufferTargets ??= new Map();
      const output = this._outputRenderTarget, key = output ?? this.getCanvasTarget();
      const previous = this._frameBufferTargets.get(key), cache = this._outputQuads.get(previous);
      const [width, height] = output ? [output.width, output.height] : this._bufferSize();
      try {
        if (cache) cache.resizing = true;
        const construct = () => THREE.Renderer.prototype._getFrameBufferTarget.call(this);
        // Automatic source resizing retires storage only after accepted readers
        // finish. A public target disposal still invalidates the entire pair.
        if (previous) return this._targets.withNativePassResize(previous, width, height, construct);
        const target = construct();
        if (!output && target) this._targets.registerCanvasTarget(target);
        return target;
      } finally { if (cache) cache.resizing = false; }
    }
    _dispatchOutputRequests(requests) {
      // A callback on the conversion quad can render again or throw. The
      // source has already accepted the preceding layers at this boundary.
      while (requests.length) {
        const request = requests.shift();
        request.outputPass = true;
        this._dispatchRequest(request);
      }
    }
    _makeOutputRequests(scene, camera, clearOnly = null, captureCameras = true, sceneLifecycle = null, frameBuffer = null) {
      if (this._shaderEncodedOutput || !this._outputRenderTarget && !this.needsFrameBufferTarget) {
        // Like r186's output transform, a direct fullscreen quad writes to
        // the single-sample canvas. PassNode targets keep their own samples.
        const fullscreen = !this._shaderEncodedOutput && !this._renderTarget && !clearOnly && scene.isQuadMesh === true;
        return [this._makeRequest(scene, camera, clearOnly, captureCameras, this._renderTarget, sceneLifecycle, fullscreen)];
      }
      if (this._usesVisualPipelineCanvas()) {
        // Direct meshes and clear() have no scene hooks to publish these
        // objects. A compile registers its images but never draws the quad.
        if (sceneLifecycle) sceneLifecycle.visualTarget = frameBuffer;
        const target = !sceneLifecycle && (frameBuffer ?? this._getNativeFrameBufferTarget());
        if (target) this._targets.updateSourceTextures(this._targets.capture(target));
        const request = this._makeRequest(scene, camera, clearOnly, captureCameras, null, sceneLifecycle);
        if (target && captureCameras) this._finishVisualOutput(target);
        return [request];
      }
      const previousTarget = this._renderTarget, previousFace = this._activeCubeFace,
        previousMip = this._activeMipmapLevel;
      const outputTarget = previousTarget || this._outputRenderTarget;
      // clear() selects an explicit target first and only otherwise the private
      // framebuffer. With no conversion, a null selection still clears canvas.
      const convert = this.needsFrameBufferTarget && (!clearOnly || previousTarget === null);
      if (convert && outputTarget && this._targets.capture(outputTarget).shape.textures.length !== 1)
        fail('UNSUPPORTED', 'Multiple-color output targets require working-linear output without tone mapping');
      if (convert && outputTarget && captureCameras && (previousFace !== 0 || previousMip !== 0)) {
        const shape = this._targets.capture(outputTarget).shape;
        // The pinned private image has one mip and, for a cube output, one
        // layer. Reject selections that its source render context cannot use.
        if (((shape.cube || shape.array || shape.volume) && previousMip !== 0) ||
            (shape.cube && previousFace !== 0))
          fail('UNSUPPORTED', 'Layered output conversion requires the base mip; cube conversion requires face zero');
      }
      if (!convert && (previousTarget !== null || clearOnly)) {
        const request = this._makeRequest(scene, camera, clearOnly, captureCameras, this._renderTarget, sceneLifecycle);
        request.outputPass = previousTarget === this._outputRenderTarget;
        return [request];
      }
      const requests = [];
      let completed = false, outputState = null;
      try {
        if (!convert) {
          const initializeDepth = captureCameras && outputTarget.depthBuffer === true && this.depth &&
            (this.autoClear === false || this.autoClear === true && this.autoClearDepth === false);
          if (initializeDepth) {
            // Source clearDepth() still selects canvas when direct default
            // output leaves the public selector null. Preserve that side effect
            // and its call-time clear value ahead of the output draw in the FIFO.
            this._clearScene ??= new THREE.Scene(); this._clearCamera ??= new THREE.PerspectiveCamera();
            const depth = this._makeRequest(this._clearScene, this._clearCamera, {color: false, depth: true, stencil: false});
            depth.initializeOutputDepth = this._targets.capture(outputTarget);
            requests.push(depth);
          }
          this._renderTarget = outputTarget;
          requests.push(this._makeRequest(scene, camera, clearOnly, captureCameras, previousTarget, sceneLifecycle));
        } else {
          const internal = frameBuffer ?? this._getNativeFrameBufferTarget();
          this._renderTarget = internal; this._activeCubeFace = 0; this._activeMipmapLevel = 0;
          if (sceneLifecycle && captureCameras && !clearOnly) sceneLifecycle.outputSelection = {
            target: outputTarget, face: previousFace, mip: previousMip,
          };
          const input = this._makeRequest(scene, camera, clearOnly, captureCameras, this._renderTarget, sceneLifecycle);
          // Source resets its public selector before callbacks, but its saved
          // render context still writes the selected private array layer.
          input.face = previousFace; input.sourceFace = 0; requests.push(input);
          // r186 compileAsync visits the scene list only. We can prepare a
          // built-in conversion early, but running an application tone graph
          // here would expose its lookup, effects or exceptions before use.
          if (!captureCameras && this._toneMapping() === 'source') {
            input.outputPass = true;
            completed = true;
            return requests;
          }
          // clear() keeps the public selector null even when the backend
          // writes to a custom default output.
          this._renderTarget = clearOnly ? previousTarget : outputTarget;
          this._activeCubeFace = previousFace; this._activeMipmapLevel = previousMip;
          outputState = {autoClear: this.autoClear, xrEnabled: this.xr.enabled};
          this.autoClear = false; this.xr.enabled = false;
          // Source _renderOutputLayers converts every private array layer,
          // including preserved/empty layers, into the matching output slice.
          const layers = internal.texture.isArrayTexture === true && internal.texture.image.depth > 1
            ? internal.texture.image.depth : 1;
          for (let layer = 0; layer < layers; layer++) {
            this._activeCubeFace = layers > 1 ? layer : previousFace;
            const quad = this._outputQuad(internal, layer);
            const cache = this._outputQuads.get(internal);
            if (captureCameras) {
              if (this._initialized) normalizeNativeShadowMap(this);
              this.info.calls++; this.info.render.calls++; this.info.render.frameCalls++;
            }
            const captureOutput = () => {
              // The output pass keeps the same Scene for prewarming and
              // drawing. Only _renderScene(quad, camera, false) runs hooks.
              const lifecycle = dispatchScenes.has(THREE.Renderer)
                ? this._sceneLifecycle(quad, quad.camera, !captureCameras) : null;
              if (lifecycle) lifecycle.outputQuad = true;
              if (captureCameras && this._initialized && lifecycle && Object.hasOwn(lifecycle.scene, 'onBeforeRender'))
                this._dispatchOutputRequests(requests);
              // Inspector.beginRender can render recursively and change the
              // public quad's material before this call begins dispatch.
              const graph = cache.current;
              const releaseOutputQuad = this._retainOutputQuad(graph);
              let output;
              try { output = this._makeRequest(quad, quad.camera, null, captureCameras,
                this._renderTarget, lifecycle, outputTarget === null, outputTarget); }
              catch (error) { releaseOutputQuad(); throw error; }
              // Inspector and synchronous object dispatch observe the original
              // quad. Deferred preparation uses the captured graph generation.
              output.scene = graph;
              output.releaseOutputQuad = releaseOutputQuad;
              requests.push(output);
              this._outputQuadLeases.get(graph).destinations.add(output.destination);
              output.outputTransform = {toneMapping: this.toneMapping, toneMappingExposure: this.toneMappingExposure,
                outputColorSpace: this.outputColorSpace};
              if (lifecycle?.begun && (lifecycle.hooked || Object.hasOwn(lifecycle.scene, 'onAfterRender')))
                this._dispatchOutputRequests(requests);
              this._finishSceneLifecycle(lifecycle);
            };
            if (captureCameras) this._inspectRender(quad, quad.camera, outputTarget, captureOutput);
            else captureOutput();
          }
        }
        for (const request of requests) request.outputPass = true;
        completed = true;
        return requests;
      } catch (error) {
        for (const request of requests) this._releaseRequest(request);
        throw error;
      } finally {
        // Source render() leaves the effective output selected after its
        // conversion pass. clear() and compileAsync() preserve the selector.
        // A direct-output hook may select the next target. Only our temporary
        // selection is restored; the source conversion path selects its output.
        if (sceneLifecycle?.begun && (sceneLifecycle.compilation || sceneLifecycle.uploadFailed)) {
          this._renderTarget = sceneLifecycle.publicTarget;
          this._activeCubeFace = sceneLifecycle.publicFace; this._activeMipmapLevel = sceneLifecycle.publicMip;
        } else if (convert || this._renderTarget === outputTarget && this._activeCubeFace === previousFace && this._activeMipmapLevel === previousMip) {
          this._renderTarget = completed && convert && !clearOnly && captureCameras ? outputTarget : previousTarget;
          this._activeCubeFace = previousFace; this._activeMipmapLevel = previousMip;
        }
        if (outputState) { this.autoClear = outputState.autoClear; this.xr.enabled = outputState.xrEnabled; }
      }
    }
    _captureNodeFrame({scene, camera, destination, overrideMaterial, captureCameras, mrt = this._mrt, outputTransform = null, renderId, sortState = null, sceneLifecycle = null,
      backgroundState, canvasTarget = this.getCanvasTarget(), sourceTarget = destination === this ? null : destination.target,
      mipLevel = 0, face = 0, sourceFace = face, sourceCanvasOutput = false, onBeginRender = null}) {
      const target = destination === this ? null : destination.target;
      // compileAsync updates attachment identities without beginning a pass.
      if (target && !captureCameras) this._targets.updateSourceTextures(destination);
      if (sceneLifecycle?.visualTarget) {
        // The canvas owns GPU storage, but the source target still publishes
        // a depth texture, color version and Info entries at the same point.
        const update = () => this._targets.updateSourceTextures(this._targets.capture(sceneLifecycle.visualTarget));
        if (captureCameras) onBeginRender = update;
        else update();
      }
      const stencilAttachment = target ? destination.shape.depthAttachment && destination.shape.depthFormat?.endsWith('-stencil8') === true : this.stencil;
      let sourceRaster = this._nodeRaster.get(stencilAttachment);
      if (!sourceRaster) { sourceRaster = createThreeSceneRaster(THREE, {stencilAttachment, fail}).program; this._nodeRaster.set(stencilAttachment, sourceRaster); }
      const reversedDepthBuffer = this.reversedDepthBuffer === true;
      const compatibilityMode = this._backend.compatibilityMode === true;
      const raster = (material, options) => sourceRaster(material, {...options, reversedDepthBuffer, compatibilityMode});
      const backgroundMesh = (this._nodeBackgrounds ??= createThreeNodeBackgrounds(THREE, this)).get(sceneLifecycle?.backgroundScene ?? scene);
      // Pre-init requests can be captured after a PassNode restored the public
      // renderer state. Build and update against that request's source context.
      const previousTarget = this._renderTarget, previousMRT = this._mrt, previousCanvas = this.getCanvasTarget();
      const previousMip = this._activeMipmapLevel, previousFace = this._activeCubeFace;
      const restoreCanvas = canvasTarget !== previousCanvas;
      const previousOutput = outputTransform ? {toneMapping: this.toneMapping, toneMappingExposure: this.toneMappingExposure,
        outputColorSpace: this.outputColorSpace} : null;
      let captured;
      const previousOcclusion = this._occlusionContext;
      const previousDispatcher = this._currentRenderObjectFunction;
      const previousFullscreen = this._fullscreenPass;
      const bundleDepth = captureCameras ? this._nodeCaptureDepth++ : 0;
      let releaseDepth = captureCameras;
      try {
        // Direct default output and clear() output quads leave the source's
        // public selector null, although their GPU destination is a target.
        // ScreenNode therefore observes the canvas size on those source paths.
        this._fullscreenPass = sourceCanvasOutput;
        if (captureCameras && destination === this) {
          const key = mrt ?? this;
          let depths = this._fullscreenCanvases.get(key);
          if (sourceCanvasOutput) {
            if (!depths) this._fullscreenCanvases.set(key, depths = new Set());
            depths.add(this._nativeRenderDepth);
          } else depths?.delete(this._nativeRenderDepth);
        }
        this._renderTarget = sceneLifecycle?.begun ? sceneLifecycle.publicTarget : sourceTarget; this._mrt = mrt;
        this._activeMipmapLevel = sceneLifecycle?.begun ? sceneLifecycle.publicMip : mipLevel;
        this._activeCubeFace = sceneLifecycle?.begun ? sceneLifecycle.publicFace : sourceFace;
        if (restoreCanvas) this._canvases.select(canvasTarget);
        if (outputTransform) Object.assign(this, outputTransform);
        if (destination === this && !sourceCanvasOutput && !sceneLifecycle?.begun && this.needsFrameBufferTarget &&
            typeof THREE.Renderer?.prototype?._getFrameBufferTarget === 'function') {
          // Retain source target construction/identity for node observations;
          // actual color storage and submission stay in the owned canvas path.
          this._renderTarget = this._getNativeFrameBufferTarget();
        }
        const queries = this._occlusionQueries ??= createThreeOcclusionQueries({getDevice: () => this._device,
          maxQueries: maxDraws, maxContexts: maxBindings, fail});
        this._occlusionContext = queries.context(destination === this ? this._renderTarget : target, mrt,
          captureCameras ? bundleDepth : 0);
        const dispatcher = sceneLifecycle?.begun ? sceneLifecycle.renderObjectFunction :
          (captureCameras && this._renderObjectFunction) || this.renderObject;
        this._currentRenderObjectFunction = dispatcher;
        const renderObjectFunction = dispatcher === nativeRenderObject ? null : dispatcher;
        let sceneRef = sceneLifecycle?.scene ?? scene;
        if (renderObjectFunction && !sceneRef.isScene) sceneRef = dispatchScene(THREE);
        let roomProfile = backgroundState?.roomProfile;
        if (roomProfile === undefined) roomProfile = destination._dispatcher?.entry(scene)?.room;
        const studioRoom = forwardStudio && destination === this && !overrideMaterial && scene.isScene && !mrt;
        const room = () => {
          if (roomProfile === undefined) roomProfile = roomCandidate(scene, backgroundState?.background, this._device?.limits);
          return roomProfile;
        };
        captured = captureThreeNodeScene(THREE, sceneRef, camera, {renderer: this, overrideMaterial, raster, backgroundMesh, renderLists: this, renderId, sortState,
          pmremBackground: PMREM_CAPTURES.get(this)?.generator._backgroundBox === scene,
          webgpuMaps: studioRoom,
          selectRoomPanel: studioRoom ? object => roomProfile !== null && isRoomPanel(object, this._roomShapes) && Boolean(room()) : null,
          selectRoomSky: studioRoom && backgroundMesh ? sky => {
            if (!independentRoomSky(sky)) return false;
            const profile = room();
            return Boolean(profile && !profile.singlePlane);
          } : null,
          environmentState: sceneRef === scene ? backgroundState : undefined,
          fixedLightCapacity: backgroundState?.clustered ? 64 : 8,
          preferFixedVisualPipeline: !resolvedVisualPreset.isParity && destination === this && !this._shaderEncodedOutput && !this._outputRenderTarget && this._toneMapping() !== 'source' && !mrt,
          foldFlatAmbient: resolvedFoldFlatAmbient && resolvedAutoIbl !== 'none',
          matricesUpdated: sceneLifecycle?.begun === true, sceneHooks: sceneLifecycle?.hooked === true,
          clippingView: sceneLifecycle?.clippingView, renderRoot: scene, extraLights: sceneLifecycle?.extraLights,
          renderObjectFunction,
          bundles: this._getNodeBundles(), shareUniformSnapshots: true,
          bundleDepth, onBeginRender, implicitBundles: classOptions.renderBundles === true,
          // r186 selects the output only after the scene draw completes. A
          // synchronous upload failure leaves its working target selected.
          onUploadError: sceneLifecycle?.outputSelection && captureCameras
            ? () => { sceneLifecycle.uploadFailed = true; } : null,
          info: this.info,
          getPrograms: () => this._nodeProgramSupport ??= createThreeNodePrograms({maxPrograms: maxBindings, ...nodePrograms,
            three: THREE, renderer: this, snapshotSharedUniform, shareInstanceAttributes: true}),
          getTextures: () => this._getSampledTextureInputs(), getStorage: () => this._getStorageInputs(), destination: target,
          withFramebufferCopies: (record, run) => {
            const previous = this._nodeFramebufferCopyRecorder;
            this._nodeFramebufferCopyRecorder = {record, format: target ? destination.shape.format : null};
            try { return run(); } finally { this._nodeFramebufferCopyRecorder = previous; }
          },
          maxNodes: sceneLimits.maxNodes ?? 16384, maxDraws, uniforms: captureCameras,
          compileInOrder: !captureCameras && !this._shaderEncodedOutput,
          maxUniformBytes: (() => {
            // Nested captures (a shadow map inside a camera's render) admit
            // against what earlier unfinished captures left; say so plainly.
            const remaining = maxNodeCaptureBytes - this._nodeCaptureBytes;
            if (remaining < 0) fail('LIMIT', 'Unfinished native captures already hold more than the capture byte budget');
            return remaining;
          })()});
        if (captured) this._occlusionContexts.set(captured, this._occlusionContext);
      } catch (error) {
        // r186 decrements _callDepth only after rendering. A source TypeError
        // (e.g. a missing map's UV matrix) leaves the next draw in a new
        // RenderContext, including its peers. Admission errors still unwind.
        if (!this._shaderEncodedOutput && error instanceof TypeError) releaseDepth = false;
        throw error;
      } finally {
        if (releaseDepth) this._nodeCaptureDepth--;
        this._fullscreenPass = previousFullscreen;
        this._currentRenderObjectFunction = previousDispatcher;
        this._occlusionContext = previousOcclusion;
        if (sceneLifecycle?.begun) {
          sceneLifecycle.publicTarget = this._renderTarget;
          sceneLifecycle.publicMip = this._activeMipmapLevel; sceneLifecycle.publicFace = this._activeCubeFace;
        } else {
          this._renderTarget = previousTarget;
          this._activeMipmapLevel = previousMip; this._activeCubeFace = previousFace;
        }
        this._mrt = previousMRT;
        if (restoreCanvas) this._canvases.select(previousCanvas);
        if (previousOutput) Object.assign(this, previousOutput);
      }
      if (captured) {
        if (captured.textureUses.length) captured.textureOwner.retainSceneReads(captured.textureUses);
        this._nodeCaptureBytes += captured.bytes;
      }
      return captured;
    }
    _captureMaterialFrame({scene, camera, nodeFrame, overrideMaterial, selectionOnly = false, copyMaterialValues = false}) {
      const captured = captureThreeMaterialState(THREE, scene, {nodeFrame, overrideMaterial, camera, selectionOnly, copyMaterialValues, allowInstances: selectionOnly,
        closeNodeFree: closeThreeNodeFreeSnapshot,
        allowEmpty: selectionOnly, allowDeformations: selectionOnly, maxNodes: sceneLimits.maxNodes ?? 16384, maxMaterials: maxBindings,
        maxValues: MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues});
      if (captured) this._materialCaptureValues += captured.values;
      return captured;
    }
    _releaseRequest(request) {
      request._captureWebglForDefer = null;
      const textures = request.programFrame?.textureLifetimes;
      if (textures) {
        for (const lifetime of textures.values()) releaseTextureUse(lifetime);
        textures.clear();
      }
      if (request.lightValues) { this._materialCaptureValues -= request.lightValues; request.lightValues = 0; }
      finishThreePassState(request.programFrame?.passState, {render: false});
      request.releaseFramebuffer?.(); request.releaseFramebuffer = null;
      if (request.programTextures) {
        for (const lease of request.programTextures.bindings.values()) request.programTextures.owner.release(lease);
        request.programTextures = null;
      }
      request.snapshot?.release();
      request.overrideSnapshot?.release();
      request.uniformSnapshots?.release(); request.uniformSnapshots = null;
      if (request.programFrame) delete request.programFrame.uniformSnapshots;
      if (request.materialFrame) {
        this._releaseDataMaps(request.materialFrame, request.programFrame);
        const sky = request.materialFrame.roomSky;
        if (sky && --sky.pending === 0) this._nodeCaptureBytes -= sky.pixels.byteLength;
        const masks = request.materialFrame.roomMasks;
        if (masks) for (const {record} of masks.values()) {
          if (record?.pixels && --record.pending === 0) this._nodeCaptureBytes -= record.pixels.byteLength;
        }
        request.materialFrame.instanceFrame?.release();
        request.materialFrame.shadowFrame?.release();
        this._materialCaptureValues -= request.materialFrame.values; request.materialFrame = null;
      }
      if (request.nodeFrame) {
        const captured = request.nodeFrame;
        if (captured.textureUses.length) captured.textureOwner.releaseSceneReads(captured.textureUses);
        for (const lease of captured.textureUses) captured.textureOwner.release(lease);
        for (const lease of captured.storageUses) captured.storageOwner.release(lease);
        for (const lease of captured.bundleGeometries ?? []) lease.release();
        this._nodeCaptureBytes -= captured.bytes; request.nodeFrame = null;
      }
      request.releaseGeometryUploads?.(); request.releaseGeometryUploads = null;
      request.releaseDestination?.(); request.releaseDestination = null;
      request.releaseCanvas?.(); request.releaseCanvas = null;
      request.releaseOutputQuad?.(); request.releaseOutputQuad = null;
    }
    _releaseDataMaps(materialFrame, programFrame) {
      const inputs = materialFrame.dataMaps;
      if (!inputs) return;
      for (const [texture, {publication, previousOwner}] of inputs) {
        const lifetime = publication.lifetime;
        releaseTextureUse(previousOwner);
        releaseTextureUse(lifetime);
        if (--publication.pending === 0) {
          if (publication.retryUpload && !lifetime.retired && this._pendingDataMaps.get(texture) === publication) {
            // Source pixels precede onUpdate. Keep the charged bytes until a
            // retry takes them, the application replaces them, or disposal.
            publication.unclaim = () => {
              lifetime.releases.delete(publication.unclaim);
              const original = lifetime.ref.deref();
              if (this._pendingDataMaps.get(original) === publication) this._pendingDataMaps.delete(original);
              this._dataMapBytes -= publication.bytes;
              publication.unclaim = null;
            };
            lifetime.releases.add(publication.unclaim);
            continue;
          }
          if (this._pendingDataMaps.get(texture) === publication) this._pendingDataMaps.delete(texture);
          this._dataMapBytes -= publication.bytes;
          publication.bitmap?.close();
        }
      }
      delete materialFrame.dataMaps;
      if (programFrame) delete programFrame.dataMaps;
    }
    _dropInstanceFrame(materialFrame, programFrame) {
      const frame = materialFrame?.instanceFrame;
      if (!frame) return;
      this._releaseDataMaps(materialFrame, programFrame);
      frame.release(); materialFrame.instanceFrame = null;
      materialFrame.values -= frame.values; this._materialCaptureValues -= frame.values;
    }
    _dispatchRequest(request) {
      const {scene, destination, snapshot} = request;
      destination._wanted.set(scene, request.key);
      // A native copy issued by the application immediately after render()
      // must see this draw even when returning to a different prepared canvas.
      if (destination === this && !this._drain && !this._preparing && !this._programDrawContext && !this._pending.length)
        this._canvases.resume(request.canvasTarget, request.canvas);
      const entry = destination._dispatcher?.entry(scene);
      if (this._drain || this._preparing || (destination === this &&
          (!this._canvases.matches(request.canvasTarget, ...request.canvasSize, request.canvas, true) ||
            request.hdr !== this._hdr || !request.hdr && request.srgbView !== this._srgbView ||
            request.sourceCanvasOutput !== this._sourceCanvasOutput ||
            (request.outputProfile?.key ?? null) !== this._outputProfileKey)) || !entry || entry.key !== request.key ||
          (request.backgroundState?.roomProfile !== undefined && !fitsRoom(entry.room, request.backgroundState.roomProfile)) ||
          entry.internalReversedZ !== useReversedZ(this, destination, request.nodeFrame) ||
          entry.glRows !== (destination === this ? this._glHistoryRows(request.hdr, request.canvasFrameToken) : glTargetRows) ||
          (!entry.clipping && request.overrideMaterial?.clippingPlanes?.length))
        return this._defer(request);
      try {
        const captured = request.nodeFrame;
        if (!webgl && destination === this &&
            (this._session.width !== request.canvasSize[0] || this._session.height !== request.canvasSize[1]))
          this._session.resize(...request.canvasSize);
        // A panorama resize can keep the same public texture, scene key
        // and camera program, but the room shader uses a fixed row stride.
        if (entry.surfaceLight && !entry.surfaceLight.fitsSky(request.backgroundState ? request.backgroundState.background : scene.background))
          return this._defer(request);
        if (request.pmremInput?.owner.preparation([request.pmremInput.lease])) return this._defer(request);
        if (request.snapshot?.preparation?.()) return this._defer(request);
        if (request.materialFrame?.shadowFrame?.preparation()) return this._defer(request);
        if (captured?.textureOwner?.preparation(captured.textureUses, true)) return this._defer(request);
        this._submit(request);
        request.snapshot?.projectMesh?.(this._passInstances.history);
        request.materialFrame?.instanceFrame?.publishMatrices();
        trackCanvasOutput(this, request, false);
        request.materialFrame?.instanceFrame?.publishLod(); request.materialFrame?.shadowFrame?.publish(); this._releaseRequest(request);
      }
      catch (error) {
        if (isPrepareBoundary(error) || (error?.code === 'THREE_SCENE_MATERIAL' && !entry.clipping && needsClipping(scene, request.overrideMaterial, request.nodeFrame, request.materialFrame, request.hiddenObjects)))
          return this._defer(request);
        this._releaseRequest(request);
        throw error;
      }
    }
    _submit(request) {
      return request.frame.operations ? request.frame.operations.run(() => this._submitFrame(request)) : this._submitFrame(request);
    }
    _submitFrame({scene, camera, frame, destination, mipLevel = 0, face = 0, generateCubeMipmaps = false, generateColorMipmaps = null, programFrame, programTextures, snapshot, overrideSnapshot, overrideMaterial, matricesUpdated, nodeFrame, backgroundState, materialFrame, hiddenObjects = null, sortState, clearOnly, outputPass = false, initializeOutputDepth = null, canvasFrameToken = null,
      webglSourceCamera = null, passCameraRequired = false, resolveColor = true, visualCamera, visualScene,
      sourceTarget = destination === this ? null : destination.target, deferred = false, _captureWebglForDefer}) {
      // An earlier queued color draw can finish after shadow admission.
      materialFrame?.shadowFrame?.checkPointHistory?.();
      const cameraSafe = webglSourceCamera || programFrame?.toneMappingChunk !== undefined || programFrame?.uniformSnapshots
        ? materialFrame?.cameraSafe?.() : true;
      if (materialFrame && !cameraSafe && programFrame?.toneMappingChunk !== undefined) delete programFrame.toneMappingChunk;
      if (!cameraSafe && programFrame?.uniformSnapshots) {
        programFrame.uniformSnapshots.release(); delete programFrame.uniformSnapshots;
      }
      if (webglSourceCamera && !cameraSafe) {
        if (passCameraRequired) fail('UNSUPPORTED', 'Pinned pass scene or camera gained callbacks before its captured draw submitted');
        // An application may install hooks while preparation is pending. Keep
        // those callbacks on their original camera and live mutation path.
        camera = webglSourceCamera;
        this._dropInstanceFrame(materialFrame, programFrame);
      }
      // An empty or animated captured pass already updated its matrices at
      // acceptance. A second walk would overwrite later bind matrices and
      // update children added while the pass was queued.
      if (materialFrame?.instanceFrame && (!materialFrame.objects.size ||
          materialFrame.instanceFrame.deformations?.size)) matricesUpdated = true;
      if (initializeOutputDepth) {
        this._targets.assertCurrent(initializeOutputDepth);
        if (this._targetDepthInitialized.has(initializeOutputDepth)) return;
      }
      snapshot?.install();
      overrideSnapshot?.install();
      materialFrame?.instanceFrame?.install();
      materialFrame?.shadowFrame?.install();
      nodeFrame?.installAttributes?.();
      if (nodeFrame) {
        const entry = destination._dispatcher?.entry(scene);
        if (!entry) fail('PREPARE', 'Scene has not been prepared');
        entry.bridge.assertNativePrepared(nodeFrame);
      }
      const previous = this._programFrame;
      const previousFramebufferFrame = this._programFramebufferFrame;
      this._programFramebufferFrame = programTextures;
      const previousTarget = this._shaderEncodedOutput && deferred
        ? {target: this._renderTarget, face: this._activeCubeFace, mip: this._activeMipmapLevel} : null;
      if (previousTarget) {
        this._renderTarget = sourceTarget; this._activeCubeFace = face; this._activeMipmapLevel = mipLevel;
      }
      const previousSubmissionDepth = this._webglSubmissionDepth ?? 0;
      const previousFrameToken = this._webglFrameToken;
      if (this._shaderEncodedOutput) this._webglSubmissionDepth = previousSubmissionDepth + 1;
      if (this._shaderEncodedOutput) this._webglFrameToken = canvasFrameToken;
      const occlusion = nodeFrame && !clearOnly ? this._occlusionQueries?.begin(this._occlusionContexts.get(nodeFrame),
        {requested: nodeFrame.occlusionRequested, arrayCamera: camera.isArrayCamera === true && camera.cameras.length > 0}) : null;
      if (occlusion) frame = {...frame, occlusion};
      let governorSample;
      // Immediate source callbacks must still be able to change live program
      // state. Only deferred calls need the queued renderer-state snapshot.
      this._programFrame = deferred ? programFrame : this._shaderEncodedOutput ? {
        infoFrame: clearOnly || materialFrame?.shadowOnly ? null : programFrame,
        canCaptureUploads: !!_captureWebglForDefer && !this.shadowMap.enabled,
        passState: programFrame.passState, passClear: programFrame.passClear, passBackgroundClear: programFrame.passBackgroundClear,
        passTextureEntries: programFrame.passTextureEntries,
        uniformSnapshots: programFrame.uniformSnapshots,
        cameraSource: programFrame.cameraSource, cameraSnapshot: programFrame.cameraSnapshot,
        ...(materialFrame?.shadowFrame ? {shadowMap: materialFrame.shadowFrame.settings, shadowMapType: materialFrame.shadowFrame.settings.type} : {}),
      } : undefined;
      try {
        const issue = () => {
          // WebGLOutput skips the entire outer color pass for a leading
          // RenderPass. Its shadow commands use only the light's own targets.
          if (materialFrame?.shadowOnly) destination._dispatcher.render({scene, camera, overrideMaterial,
            matricesUpdated, backgroundState, materialFrame, sortState}, frame);
          else if (destination === this) {
            let studioGroundPayload = null;
            let studioGroundTelemetry = null;
            if (!resolvedVisualPreset.isParity && resolvedVisualStaging === 'ground' && scene?.isScene && camera && !camera.isArrayCamera) {
              const meshBounds = [];
              let lightDir = [0.45, 0.85, 0.35], lightIntensity = 1.25;
              let bestLightEnergy = -1;
              walkVisibleObjects(scene, obj => {
                if (obj.isLight && (obj.isDirectionalLight || obj.isSpotLight || obj.isPointLight)) {
                  const e = Number.isFinite(obj.intensity) ? obj.intensity : 0;
                  if (e > bestLightEnergy) {
                    bestLightEnergy = e;
                    const wm = obj.matrixWorld?.elements;
                    if (wm && wm.length === 16) {
                      const len = Math.hypot(wm[12], wm[13], wm[14]);
                      if (len > 1e-4) {
                        lightDir = [wm[12] / len, Math.max(0.15, wm[13] / len), wm[14] / len];
                        const l2 = Math.hypot(lightDir[0], lightDir[1], lightDir[2]);
                        lightDir = [lightDir[0] / l2, lightDir[1] / l2, lightDir[2] / l2];
                      }
                    }
                    lightIntensity = Math.min(3.0, Math.max(0.4, e));
                  }
                }
                if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
                const wm = obj.matrixWorld?.elements;
                if (!wm || wm.length !== 16) return;
                let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity, lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity;
                const bb = obj.geometry.boundingBox;
                if (bb && Number.isFinite(bb.min?.x) && Number.isFinite(bb.max?.x)) {
                  lx0 = bb.min.x; ly0 = bb.min.y; lz0 = bb.min.z;
                  lx1 = bb.max.x; ly1 = bb.max.y; lz1 = bb.max.z;
                } else {
                  const pos = obj.geometry.attributes.position;
                  const arr = pos.array;
                  const cnt = pos.count ?? 0;
                  const step = Math.max(1, Math.floor(cnt / 512));
                  for (let vi = 0; vi < cnt; vi += step) {
                    const x = pos.getX ? pos.getX(vi) : arr[vi * 3];
                    const y = pos.getY ? pos.getY(vi) : arr[vi * 3 + 1];
                    const z = pos.getZ ? pos.getZ(vi) : arr[vi * 3 + 2];
                    if (x < lx0) lx0 = x; if (y < ly0) ly0 = y; if (z < lz0) lz0 = z;
                    if (x > lx1) lx1 = x; if (y > ly1) ly1 = y; if (z > lz1) lz1 = z;
                  }
                }
                if (!Number.isFinite(lx0) || !Number.isFinite(lx1)) return;
                let wx0 = Infinity, wy0 = Infinity, wz0 = Infinity, wx1 = -Infinity, wy1 = -Infinity, wz1 = -Infinity;
                for (let cx = 0; cx < 2; cx++) for (let cy = 0; cy < 2; cy++) for (let cz = 0; cz < 2; cz++) {
                  const x = cx ? lx1 : lx0, y = cy ? ly1 : ly0, z = cz ? lz1 : lz0;
                  const wx = wm[0] * x + wm[4] * y + wm[8] * z + wm[12];
                  const wy = wm[1] * x + wm[5] * y + wm[9] * z + wm[13];
                  const wz = wm[2] * x + wm[6] * y + wm[10] * z + wm[14];
                  if (wx < wx0) wx0 = wx; if (wy < wy0) wy0 = wy; if (wz < wz0) wz0 = wz;
                  if (wx > wx1) wx1 = wx; if (wy > wy1) wy1 = wy; if (wz > wz1) wz1 = wz;
                }
                meshBounds.push({min: [wx0, wy0, wz0], max: [wx1, wy1, wz1]});
              });
              const groundDecision = evaluateStudioGroundStaging({
                visualPreset: resolvedVisualPreset.name,
                stagingGround: true,
                meshBounds,
              });
              studioGroundTelemetry = groundDecision.telemetry;
              if (groundDecision.active && groundDecision.plane) {
                const proj = new Float32Array(camera.projectionMatrix.elements);
                // Convert WebGL [-1, 1] NDC Z to WebGPU [0, 1] NDC Z if camera wasn't already WebGPU-projected.
                if (camera.coordinateSystem !== THREE.WebGPUCoordinateSystem) {
                  proj[2] = 0.5 * (proj[2] + proj[3]);
                  proj[6] = 0.5 * (proj[6] + proj[7]);
                  proj[10] = 0.5 * (proj[10] + proj[11]);
                  proj[14] = 0.5 * (proj[14] + proj[15]);
                }
                if (this.reversedDepthBuffer === true || useReversedZ(this, destination, nodeFrame)) {
                  proj[2] = proj[3] - proj[2];
                  proj[6] = proj[7] - proj[6];
                  proj[10] = proj[11] - proj[10];
                  proj[14] = proj[15] - proj[14];
                }
                const view = camera.matrixWorldInverse.elements;
                const vp = new Float32Array(16);
                for (let col = 0; col < 4; col++) {
                  const v0 = view[col * 4], v1 = view[col * 4 + 1], v2 = view[col * 4 + 2], v3 = view[col * 4 + 3];
                  for (let row = 0; row < 4; row++) {
                    vp[col * 4 + row] = proj[row] * v0 + proj[4 + row] * v1 + proj[8 + row] * v2 + proj[12 + row] * v3;
                  }
                }
                const cm = camera.matrixWorld.elements;
                let sMinX = Infinity, sMaxX = -Infinity, sMinZ = Infinity, sMaxZ = -Infinity;
                for (const b of meshBounds) {
                  if (b.min[0] < sMinX) sMinX = b.min[0]; if (b.max[0] > sMaxX) sMaxX = b.max[0];
                  if (b.min[2] < sMinZ) sMinZ = b.min[2]; if (b.max[2] > sMaxZ) sMaxZ = b.max[2];
                }
                const heroRadiusXZ = [
                  Math.max(0.25, 0.5 * (sMaxX - sMinX)),
                  Math.max(0.25, 0.5 * (sMaxZ - sMinZ)),
                ];
                studioGroundPayload = {
                  plane: groundDecision.plane,
                  viewProjMatrix: vp,
                  cameraPos: [cm[12], cm[13], cm[14]],
                  lightDir,
                  lightIntensity,
                  heroRadiusXZ,
                };
              }
              this._lastStudioGroundTelemetry = studioGroundTelemetry;
            } else {
              this._lastStudioGroundTelemetry = null;
            }
            const frameReversedZ = this.reversedDepthBuffer === true ||
              (useReversedZ(this, destination, nodeFrame) && !camera?.isArrayCamera);
            let idleState = null;
            this._lastIdleSnapshot = null;
            if (this._idleTracker && this._hdr && !this._shaderEncodedOutput && !clearOnly && !materialFrame?.shadowOnly && nodeFrame?.phases?.output !== false) {
              const sessDiagPrev = this._session?.diagnostics?.renderer ?? null;
              const idleSnap = this._idleTracker.evaluateScene(scene, camera, {
                three: THREE,
                overrideMaterial,
                nodeFrame,
                width: this._width,
                height: this._height,
                pixelRatio: this._pixelRatio,
                renderScale: this._renderScale ?? resolvedRenderScale,
                toneMapping: this.toneMapping,
                toneMappingExposure: this.toneMappingExposure,
                outputColorSpace: this.outputColorSpace,
                clearColor: this._clearColor,
                clearAlpha: this._clearAlpha,
                viewport: this._viewport,
                scissor: this._scissor,
                scissorTest: this._scissorTest,
                shadowMapEnabled: this.shadowMap?.enabled === true,
                agxLook: resolvedAgxLook,
                dof: resolvedDof,
                studioGround: resolvedVisualStaging === 'ground',
                probeGiUpdating: this._visualPipeline?.probeGiUpdating,
                exposureDelta: sessDiagPrev?.autoExposureEvDelta ?? 0,
                exposureConverged: sessDiagPrev?.autoExposureConverged ?? true,
              });
              this._lastIdleSnapshot = idleSnap;
              idleState = {
                progressiveN: idleSnap.progressiveN,
                convergedReuse: idleSnap.reason === 'converged-reuse',
                captureConverged: idleSnap.reason === 'converging-final-sample',
              };
            } else if (this._idleTracker) {
              this._idleTracker.reset('non-canvas-pass');
            }
            if (this._governorQueries && this._hdr && !frame.timestamp && !clearOnly && !materialFrame?.shadowOnly)
              governorSample = this._beginGovernorSample();
            this._session.render({scene, camera, overrideMaterial, matricesUpdated, nodeFrame, backgroundState, materialFrame, sortState,
              frameReversedZ, clearOnly,
              ...(forwardStudio ? {automaticTone: programFrame?.toneMapping === THREE.NoToneMapping} : {}),
              renderScale: this._renderScale ?? resolvedRenderScale,
              ...(this._governor?.enabled ? {governorKnobs: this._governor.knobs} : {}),
              ...(governorSample ? {governorSample} : {}),
              ...(idleState ? {idleState} : {}),
              ...(visualCamera ? {visualCamera} : {}),
              ...(visualScene ? {visualScene} : {}),
              ...(studioGroundPayload ? {studioGround: studioGroundPayload} : {})},
              this._hdr ? {...frame, outputEnabled: nodeFrame?.phases?.output !== false} : frame, {frameToken: canvasFrameToken});
          }
          else {
            // Source Renderer initializes depth once per destination target,
            // even when that image is borrowed from an already rendered target.
            // Its first borrower render therefore clears the shared depth too.
            const sourceDepth = destination.target.depthBuffer === true && destination.shape.depthFormat;
            const copiedDepth = mipLevel === 0 && destination.storage?.diagnostics.depthCopies > 0;
            const firstDepth = sourceDepth && !this._targetDepthInitialized.has(destination) &&
              (!this._shaderEncodedOutput && destination.shape.sharedDepth ||
                outputPass && sourceTarget !== null && !copiedDepth);
            const targetFrame = firstDepth && !clearOnly ? {...frame, depthLoadOp: 'clear'} : frame;
            // Callback-free queued draws keep the accepted generation flags.
            // WebGL hooks retain live source state and can change those flags
            // before source mip generation; refresh only this execution's copy.
            const colorMipmaps = this._shaderEncodedOutput && generateColorMipmaps !== null ? generateColorMipmaps.slice() : generateColorMipmaps;
            const onDrawCallbacks = this._shaderEncodedOutput && colorMipmaps !== null ? () => {
              const selected = [];
              for (const [index, color] of destination.shape.colors.entries()) if (color.texture.generateMipmaps) {
                selected.push(index);
              }
              colorMipmaps.splice(0, colorMipmaps.length, ...selected);
            } : undefined;
            this._targets.render(destination, (attachments, framebuffer, depthbuffer, layerFrame) => {
              const output = {...targetFrame, ...attachments};
              if (layerFrame && output.arrayCamera && !this._shaderEncodedOutput && !clearOnly)
                output.arrayCamera = {...output.arrayCamera, layerFrame};
              return destination._dispatcher.render({scene, camera, overrideMaterial, matricesUpdated, nodeFrame, backgroundState,
                materialFrame, excludedObjects: hiddenObjects, sortState, onDrawCallbacks}, output, framebuffer, depthbuffer);
            },
              {mipLevel, face, generateMipmaps: generateCubeMipmaps, generateColorMipmaps: colorMipmaps,
                resolveColor, discardColor: discardsColor(targetFrame)});
            // Pinned Renderer tracks this per target, including color-only
            // manual clears; selecting another mip does not reset the flag.
            if (!this._shaderEncodedOutput && sourceDepth && (!destination.shape.sharedDepth || !clearOnly))
              this._targetDepthInitialized.add(destination);
          }
        };
        const textures = nodeFrame?.textureOwner, storage = nodeFrame?.storageOwner;
        const resources = () => {
          // A uniform-only draw has no leases to resolve. Keep the immutable
          // capture even when other draws in the frame do need resources.
          if (nodeFrame) nodeFrame = {...nodeFrame, draws: nodeFrame.draws.map(draw =>
            !draw.nodeIndirect && !draw.nodeTextures.length && !draw.nodeStorage.length ? draw : {...draw,
            nodeIndirect: draw.nodeIndirect ? {...storage.resolve(draw.nodeIndirect.lease),
              offsets: draw.nodeIndirect.offsets, skip: draw.nodeIndirect.skip} : null,
            nodeResources: [
              ...draw.nodeTextures.map(({group, binding, lease}) => ({group, binding, resource: textures.resolve(lease)})),
              ...draw.nodeStorage.map(({group, binding, lease}) => ({group, binding, resource: storage.resolve(lease)})),
            ]})};
          issue();
        };
        const readStorage = () => storage && nodeFrame.storageUses.length
          ? storage.withReads(nodeFrame.storageUses, resources) : resources();
        if (textures && nodeFrame.textureUses.length) {
          textures.validateDispatch(nodeFrame.textureUses);
          // A fresh record per attempt prevents deferred retries, nested
          // renders and multi-pass source calls from inheriting a fence.
          const targetRead = frame.operations?.canCombinePasses?.() ? {} : null;
          if (targetRead) frame = {...frame, operations: {...frame.operations, targetRead}};
          textures.withDispatch(nodeFrame.textureUses, readStorage, targetRead);
        } else readStorage();
        occlusion?.commit();
        finishThreePassState(programFrame.passState, {render: !clearOnly && !materialFrame?.shadowOnly});
        if (governorSample) this._finishGovernorSample(governorSample);
      } catch (error) {
        if (governorSample) {
          governorSample.timestamp.cancel();
          this._governorPending = false;
        }
        this._idleTracker?.reset('render-error'); occlusion?.cancel();
        if (!isPrepareBoundary(error)) frame.timestamp?.cancel();
        throw error;
      }
      finally {
        this._programFrame = previous; this._programFramebufferFrame = previousFramebufferFrame; this._webglSubmissionDepth = previousSubmissionDepth;
        this._webglFrameToken = previousFrameToken;
        if (previousTarget) {
          this._renderTarget = previousTarget.target; this._activeCubeFace = previousTarget.face; this._activeMipmapLevel = previousTarget.mip;
        }
      }
      if (materialFrame?.shadowOnly) return;
      if (initializeOutputDepth) this._targetDepthInitialized.add(initializeOutputDepth);
      const d = destination._dispatcher.entry(scene)?.lastDiagnostics;
      const displayStats = destination === this ? this._session?.diagnostics?.renderer : null;
      const idleReused = Boolean(displayStats?.idleReused);
      if (idleReused && !this._disposed) {
        // F3D-VQ2.14: Honest actual GPU draw reporting — 0 draws on reused converged frames!
        this.info.f3d.nativeDrawCalls = 0;
        if (this._lastIdleSnapshot) this.info.f3d.idle = this._lastIdleSnapshot;
      } else if (d && !this._disposed) {
        // Fully captured fixed passes already counted their source group and
        // side draws. Submission may batch them or complete after info.reset().
        if (!nodeFrame?.fixedDrawsCounted)
          this.info.render.drawCalls += d.sourceDraws - (nodeFrame?.countedNativeDraws ?? 0);
        if (this._shaderEncodedOutput && !clearOnly) {
          this._countWebGLRender(programFrame, d.sourcePrimitives ?? {calls: d.sourceDraws});
          if (d.sourcePrimitives?.points && !materialFrame?.shadowFrame?.unitPoints)
            this._passShadows.noteUnverifiedPoints();
        }
        this.info.f3d.nativeDrawCalls = d.drawCalls;
        this.info.f3d.autoIbl = resolvedVisualPreset.isParity ? null : (d.autoIbl ?? null);
        if (!resolvedVisualPreset.isParity) {
          this.info.f3d.idle = this._lastIdleSnapshot ?? (resolvedIdleRefine ? null : Object.freeze({
            enabled: false, active: false, converged: false, progressiveN: 0, samples: 0, maxSamples: idleMaxSamples, reusedFrames: 0, reason: 'disabled',
          }));
        }
        if (forwardStudio) {
          const canvas = destination === this;
          const attachment = canvas ? 'canvas' : 'render-target';
          const reason = !canvas ? 'offscreen' : this._shaderEncodedOutput && !this._hdrVisualPreset
            ? this.info.f3d.visualPreset?.webglVqReason ?? 'source-output'
            : !this._hdr || nodeFrame?.phases?.output === false ? 'source-output' : 'display';
          const last = this.info.f3d.visualTarget;
          if (last?.attachment !== attachment || last.reason !== reason) {
            this.info.f3d.visualTarget = {
              renderer: this._shaderEncodedOutput ? 'WebGLRenderer' : 'WebGPURenderer',
              attachment, reason, route: reason === 'display' ? 'forward-studio' : 'source-output',
            };
          }
        }
        // A data pass has its own diagnostics. Keep the last displayed lighting
        // and exposure together instead of mixing two different submissions.
        if (!resolvedVisualPreset.isParity && (!forwardStudio || destination === this) && this.info.f3d.visualPreset) {
          this.info.f3d.visualPreset.surfaceLight = d.surfaceLight ?? null;
          this.info.f3d.visualPreset.staging = this._lastStudioGroundTelemetry
            ? {...(d.staging ?? {}), ground: this._lastStudioGroundTelemetry}
            : (d.staging ?? null);
          const sessDiag = destination === this ? displayStats : this._session?.diagnostics?.renderer;
          if (resolvedDof) {
            this.info.f3d.visualPreset.dof = {
              ...resolvedDof,
              active: Boolean(sessDiag?.dofActive),
            };
          }
          if (sessDiag) {
            if (forwardStudio) {
              this.info.f3d.visualPreset.aoMode = sessDiag.contactActive ? 'surface-contact' : 'none';
              this.info.f3d.visualPreset.sensorGlare = sessDiag.sensorGlare === true;
              this.info.f3d.visualPreset.forwardBudget = sessDiag.forwardBudget;
              this.info.f3d.visualPreset.budgetSamples = sessDiag.budgetSamples;
              this.info.f3d.visualPreset.exposureLocked = sessDiag.exposureLocked === true;
              this.info.f3d.visualPreset.studioSweep = sessDiag.studioSweep === true;
              this.info.f3d.visualPreset.daylightSky = sessDiag.daylightSky === true;
              this.info.f3d.visualPreset.autoExposure = sessDiag.autoExposureEnabled === true;
            }
            this.info.f3d.visualPreset.renderScale = sessDiag.renderScale ?? (this._renderScale ?? resolvedRenderScale);
            this.info.f3d.visualPreset.scaleHistogram = sessDiag.scaleHistogram ?? null;
            this.info.f3d.visualPreset.depthFormat = this._hdrDepthFormat ?? null;
            this.info.f3d.visualPreset.internalReversedZ = Boolean(this._internalReversedZ);
            this.info.f3d.visualPreset.shaderF16 = Boolean(sessDiag.shaderF16);
            this.info.f3d.visualPreset.nativeBloomFiltering = sessDiag.nativeBloomFiltering === true;
            if (sessDiag.reflectionProbes) this.info.f3d.visualPreset.reflectionProbes = sessDiag.reflectionProbes;
            if (sessDiag.hizCulling) this.info.f3d.visualPreset.hizCulling = sessDiag.hizCulling;
            if (this._governor) this.info.f3d.visualPreset.governor = this._governor.provenance;
          }
          if (d.hashedAlpha) {
            this.info.f3d.visualPreset.hashedAlphaMaskDraws = d.hashedAlpha.hashedAlphaMaskDraws;
            this.info.f3d.visualPreset.hashedAlphaBimodalDraws = d.hashedAlpha.hashedAlphaBimodalDraws;
          }
          const atmoDiag = this._visualPipeline?.atmosphereDiagnostics ?? null;
          if (atmoDiag) this.info.f3d.visualPreset.atmosphere = atmoDiag;
          const giProv = this._visualPipeline?.probeGiProvenance ?? null;
          if (giProv) this.info.f3d.visualPreset.gi = giProv;
          if (d.continuousLaw) this.info.f3d.visualPreset.continuousLaw = d.continuousLaw;
        }
        const memory = this.info.memory;
        memory.renderTargets = this._shaderEncodedOutput ? this._targets.size : this._targets.initializedCount;
        if (this._shaderEncodedOutput) {
          memory.attributesSize = d.geometryBytes + d.instanceBytes + d.deformationBytes;
          memory.uniformBuffersSize = d.rendererBytes;
          memory.total = memory.attributesSize + memory.uniformBuffersSize + this._targets.allocatedBytes + memory.readbackBuffersSize +
            memory.indexAttributesSize + memory.storageAttributesSize + memory.indirectStorageAttributesSize;
        }
      }
      if (destination === this) this.info.f3d.presentedRenders++;
      else this.info.f3d.offscreenRenders++;
    }
    // Stop the wait, not the browser capture. The owner closes any private
    // bitmap delivered after retirement. Multiple draws, copies and compute
    // calls can share the same pending image and its interruption.
    async _waitForImage(ready) {
      const signal = this._targetLifetime.signal, lost = this._device?.lost;
      let abort, release;
      const stopped = new Promise((_, reject) => {
        abort = () => reject(signal.reason);
        if (signal.aborted) return abort();
        signal.addEventListener('abort', abort, {once: true});
        if (lost?.then) release = subscribeGpuDeviceLoss(lost,
          info => reject(new GpuCanvasError('DEVICE_LOST', info?.message ?? 'Device lost')), reject);
      });
      try { await Promise.race([stopped, ready]); }
      finally { release?.(); signal.removeEventListener('abort', abort); }
    }
    _captureTextureInputs(request) {
      const frame = request.materialFrame;
      if (!this._textureHistory || !frame || request.overrideMaterial && !(this._shaderEncodedOutput && frame.instanceFrame && !request.passCameraRequired) ||
          !request.scene.isScene || !frame.instanceFrame && !request.nodeFrame) return;
      if (forwardStudio && (request.destination !== this || (this._shaderEncodedOutput
        ? this._webglVisualReason(this._toneMapping(request.programFrame?.toneMapping ?? this.toneMapping))
        : !this._usesVisualPipelineCanvas()))) return;
      // r186 filters ordinary images once until disposal. Only the first
      // bake reads the source, even if needsUpdate is set on a warm draw.
      let environments;
      if (sharedWebGLMaps && request.programFrame && !request.clearOnly && !frame.shadowOnly &&
          (request.destination !== this || !request.hdr || this._hdrVisualPreset)) {
        const sky = request.backgroundState, source = frame.instanceFrame?.firstEnvironment;
        if (sky?.background?.isTexture) {
          const cache = sky.backgroundBlurriness > 0 ? this._webglEnvironments : this._webglCubes;
          if (!cache.has(sky.background)) (environments ??= new Set()).add(sky.background);
        }
        if (source && !(frame.instanceFrame.convertPanorama ? this._webglCubes : this._webglEnvironments).has(source))
          (environments ??= new Set()).add(source);
      }
      const inputs = captureThreeDataMaps(THREE, frame, request.nodeFrame, this._pendingDataMaps,
        (sceneLimits.texture?.maxTextureBytes ?? 1024 * 1024 * 1024) - this._dataMapBytes, this._shaderEncodedOutput,
        this._textureHistory.textures.owner?.publishedMapSource, environments);
      if (sharedWebGLMaps) {
        if (frame.shadowFrame?.cutoutMaps) {
          frame.shadowFrame.publish(this._textureHistory.projectTarget);
          // Projection removes every sampled image from this set. Never
          // publish, decode or upload the remaining culled versions.
          for (const texture of frame.shadowFrame.cutoutMaps) inputs?.delete(texture);
        }
        return this._retainDataMaps(request, inputs);
      }
      const background = request.backgroundState, sky = background?.background;
      let profile = background?.roomProfile;
      if (profile === undefined) profile = this._dispatcher?.entry(request.scene)?.room ?? undefined;
      const room = () => {
        if (profile === undefined) profile = roomCandidate(request.scene, sky, this._device?.limits);
        return profile;
      };
      const remaining = maxNodeCaptureBytes - this._nodeCaptureBytes;
      const captured = captureRoomMasks(frame, request.nodeFrame, this._roomMaps, this._shaderEncodedOutput,
        room, remaining, inputs, this._roomShapes);
      if (captured === false) fail('LIMIT', 'Pending room maps exceed the capture byte budget');
      if (sky?.mapping === THREE.EquirectangularReflectionMapping && !background.backgroundNode &&
          (!request.nodeFrame || request.nodeFrame.fixedGeometries?.size)) {
        const selected = room();
        const environment = Object.hasOwn(background, 'environment') ? background.environment : (background.webglScene ?? request.scene).environment;
        if (selected && !selected.singlePlane && (selected.water || !environment || environment === sky)) {
          // Repeated cameras on one published version share its reservation.
          const record = captureRoomSky(this._roomSkies, sky, undefined, captured?.remaining ?? remaining, this._shaderEncodedOutput === true);
          if (record === false) fail('LIMIT', 'Pending room panoramas exceed the capture byte budget');
          frame.roomSky = record?.pixels ? record : null;
          if (frame.roomSky && record.pending++ === 0) this._nodeCaptureBytes += record.pixels.byteLength;
        }
      }
      if (frame.mapLifetimes) {
        for (const material of frame.mapLifetimes.keys())
          frame.mapLifetimes.set(material, this._textureHistory.watch(material));
      }
      this._retainDataMaps(request, inputs);
      if (captured) {
        for (const [texture, {record}] of captured.masks)
          if (record) this._roomMaps.set(texture, record);
        frame.roomMasks = captured.masks;
        for (const [texture, binding] of captured.masks) {
          if (binding.record?.storage) binding.record = this._roomMaps.get(texture);
          if (binding.record?.pixels) {
            if (binding.record.pending++ === 0) this._nodeCaptureBytes += binding.record.pixels.byteLength;
          } else binding.record = null;
        }
      }
    }
    _retainDataMaps(request, inputs) {
      if (inputs) {
        for (const [texture, {publication}] of inputs)
          publication.lifetime ??= this._textureHistory.watch(texture);
        request.materialFrame.dataMaps = inputs;
        if (request.programFrame) request.programFrame.dataMaps = inputs;
        for (const [texture, {publication}] of inputs) {
          this._pendingDataMaps.get(texture)?.unclaim?.();
          publication.lifetime.pending++;
          if (publication.pending++ === 0) this._dataMapBytes += publication.bytes;
          this._pendingDataMaps.set(texture, publication);
        }
        // Publish the ordinary source transform at admission. Later draws
        // update their private matrices without rewinding this public value.
        for (const [texture, {publication, environment}] of inputs) {
          if (!environment && !texture.isCubeTexture && texture.matrixAutoUpdate === true) texture.updateMatrix();
          if (!publication.external || publication.pending !== 1) continue;
          const {width, height, kind} = publication.external;
          // Keep the decoded bitmap upload convention when the public input
          // was itself a bitmap. Never transfer or close application pixels.
          if (kind === 'pixels' || kind === 'bitmap') {
            const copy = globalThis.structuredClone(publication.input.data);
            if (copy === publication.input.data) fail('SOURCE', 'Expected an independent image snapshot');
            publication.input.data = copy;
            if (kind === 'bitmap') publication.bitmap = copy;
            continue;
          }
          // The browser takes the snapshot at invocation. Preserve the
          // canvas's premultiplication and gamut. Capture an HTML image with
          // straight alpha so low-alpha RGB survives the upload.
          publication.ready = globalThis.createImageBitmap(publication.input.data,
            {premultiplyAlpha: kind === 'image' ? 'none' : 'default', colorSpaceConversion: 'default'}).then(bitmap => {
            if (!publication.pending) { bitmap.close(); return; }
            if (bitmap.width !== width || bitmap.height !== height) {
              bitmap.close(); fail('SOURCE', 'Unexpected image snapshot dimensions');
            }
            publication.input.data = publication.bitmap = bitmap;
          });
          publication.ready.catch(() => {}); // The renderer can retire before delivery.
        }
      }
    }
    _defer(request) {
      request.deferred = true; this.info.f3d.deferredRenders++;
      try {
        // A later render can toggle shadows before this one gets a bridge.
        // Keep the accepted selector for both sceneKey and shadow preparation.
        if (this._shaderEncodedOutput && !request.clearOnly && request.backgroundState?.shadowMapEnabled === undefined) {
          request.backgroundState = Object.freeze({background: null,
            ...(request.backgroundState ?? captureThreeBackground(THREE, request.scene)),
            shadowMapEnabled: this.shadowMap.enabled});
        }
        if (request._captureWebglForDefer) {
          const capture = request._captureWebglForDefer;
          request._captureWebglForDefer = null;
          capture();
        }
        if (this._shaderEncodedOutput && this.shadowMap.enabled && !request.clearOnly &&
            !request.snapshot && !request.materialFrame && request.captureCameras)
          this._captureShadowFrame(request, sharedWebGLMaps);
        // A loader can publish or remove a panorama before setup resumes.
        // The same selection must drive the bridge key, IBL and shader paths.
        // Keep WebGL's optional sky borrowing distinct from a native null.
        if (this._shaderEncodedOutput && request.materialFrame?.instanceFrame && request.scene.isScene === true) {
          const {scene, backgroundState, overrideMaterial} = request;
          const {environment, environmentIntensity, environmentRotation: r, fog} = scene;
          const webglScene = Object.freeze({...backgroundState, environment, environmentIntensity, fog, overrideMaterial,
            environmentRotation: r?.isEuler ? new THREE.Euler(r.x, r.y, r.z, r.order) : r});
          request.backgroundState = Object.freeze({...backgroundState, webglScene,
            webglClipping: request.materialFrame.shadowFrame?.webglClipping});
        }
        // Draw hooks keep their live objects. WebGL selects lights before
        // those hooks, even when a hook prevents a full instance snapshot.
        if (this._shaderEncodedOutput && !request.clearOnly && !request.snapshot &&
            !request.materialFrame?.instanceFrame && !request.materialFrame?.shadowFrame) {
          if (request.destination === this) collectHiddenObjects(request.scene, request, sceneLimits.maxNodes ?? 16384);
          const selected = request.visibleLights?.filter(l => l.layers.mask & request.camera.layers.mask) ?? [];
          const cost = selected.length * 48;
          if (cost > MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues) fail('LIMIT', 'Pending light capacity exceeded');
          if (selected.length && !request.matricesUpdated && !request.webglSourceCamera) {
            if (request.scene.matrixWorldAutoUpdate === true) request.scene.updateMatrixWorld();
            if (request.camera.parent === null && request.camera.matrixWorldAutoUpdate === true) request.camera.updateMatrixWorld();
            request.matricesUpdated = true;
          }
          const queuedLights = new Map();
          for (const source of selected) queuedLights.set(source, captureThreePassLight(THREE, source));
          request.backgroundState = Object.freeze({...request.backgroundState, queuedLights});
          this._materialCaptureValues += cost; request.lightValues = cost;
        }
        this._enqueue(request);
      } catch (error) { this._releaseRequest(request); throw error; }
    }
    _finishProbeBake(first, scene, cube, quad, batch, atlas, shadowStates) {
      const shadows = new Set(shadowStates.map(({shadow}) => shadow.map));
      for (let i = first; i < this._pending.length; i++) {
        const request = this._pending[i], target = request.sourceTarget;
        if (target === cube && request.scene === scene ||
            (target === batch || target === atlas) && request.scene === quad) {
          request.destination.probeTarget = true;
          request.lightingBake = true;
        } else if (target && shadows.has(target) && (request.clearOnly || request.scene === scene)) {
          request.lightingBake = true;
        }
      }
    }
    _enqueue(request) {
      // A later clear is NOT a license to discard an earlier target write,
      // source callback or readback. All destinations share this submission FIFO.
      if (this._pending.length >= maxPendingRenders &&
          this._pending.filter(request => !request.gpuWait).length >= maxPendingRenders)
        fail('LIMIT', 'Too many render operations are waiting for preparation');
      // A rejected frame cannot publish a new lighting texture version.
      this._captureTextureInputs(request);
      if (this._shaderEncodedOutput && request.programFrame && !request.clearOnly && !request.materialFrame?.shadowOnly) {
        const {programFrame, backgroundState, materialFrame} = request;
        if (materialFrame?.shadowFrame?.settings.projectedShadows)
          materialFrame.shadowFrame.publish(sharedWebGLMaps ? this._textureHistory.projectTarget : undefined,
            this._passInstances.history.projectGeometry);
        const programs = request.destination !== this || !request.hdr || this._hdrVisualPreset;
        // WebGLBackground resolves its cube before the scene reset. A
        // material's first conversion follows the reset, so its last face
        // or GGX draw remains visible alongside the application draws.
        const background = programs && backgroundState?.background;
        const rawCube = background?.isCubeTexture && !(backgroundState.backgroundBlurriness > 0);
        const sky = background?.isTexture && (rawCube || background.mapping === THREE.CubeUVReflectionMapping ||
          this._recordWebGLEnvironment(programFrame, background, !(backgroundState.backgroundBlurriness > 0)));
        if (sky) this._webglSkyBox();
        if (rawCube && sharedWebGLMaps) {
          if (materialFrame?.dataMaps?.get(background)?.environment)
            this._acceptDataUploads(materialFrame.dataMaps, background);
          else if (!materialFrame?.dataMaps?.has(background) && !background.isRenderTargetTexture &&
              background.version > 0 && pmremSourceComplete(THREE, background))
            this._textureHistory.projectTexture(background, programFrame);
        }
        if (request.materialFrame?.dataMaps) {
          this._countWebGLRender(request.programFrame);
          this._acceptDataUploads(request.materialFrame.dataMaps);
        }
        const instances = materialFrame?.instanceFrame;
        if (sharedWebGLMaps) instances?.projectDeformationTextures(this._textureHistory, programFrame);
        if (programs && instances?.transmission && instances.primitives)
          selectTransmissionTarget(THREE, this, request.scene, request.camera);
        const environment = instances?.firstEnvironment;
        let boxes = instances?.transmission ? 2 : 1, preceding = instances?.shadowPrimitives;
        if (programs && environment) {
          this._countWebGLRender(programFrame);
          const before = instances.beforeEnvironment;
          if (before?.dfg) threeProgramDFGLUT(THREE);
          const epoch = this._webglInfoEpoch;
          this._recordWebGLEnvironment(programFrame, environment, instances.convertPanorama);
          // The first material follows shadows and the background. A
          // nested render can reset both, including in a transmission pass.
          if (epoch !== this._webglInfoEpoch) {
            boxes--; preceding = null;
            if (before) programFrame.infoPartial = before;
          }
        }
        if (sharedWebGLMaps && programs && instances?.directCubes)
          for (const cube of instances.directCubes)
            if (!materialFrame.dataMaps?.has(cube) && cube.version > 0 && !cube.isRenderTargetTexture && pmremSourceKind(THREE, cube) === 'cube' &&
                pmremSourceComplete(THREE, cube)) this._textureHistory.projectTexture(cube, programFrame);
        // r186 setProgram lazily constructs the shared DFG texture while
        // assigning UniformsLib.envmap. Its UUID is observable at return.
        if (programs && instances?.dfgLut) {
          const dfg = threeProgramDFGLUT(THREE);
          if (sharedWebGLMaps && (instances.standardLighting || instances.transmission))
            this._textureHistory.projectTexture(dfg);
        }
        const primitives = instances?.primitives ?? request.snapshot?.projectMesh?.(this._passInstances.history);
        // A ready cube-UV background adds the r186 background box to the
        // opaque list. The later replay already includes this same draw.
        if (sky) preceding = {...preceding, calls: boxes + (preceding?.calls ?? 0),
          triangles: 12 * boxes + (preceding?.triangles ?? 0)};
        this._countWebGLRender(programFrame, primitives, false, preceding);
      }
      request.materialFrame?.instanceFrame?.publishMatrices();
      if (request.framebufferCopy) this._canvasOutputs?.clear();
      trackCanvasOutput(this, request, true);
      if (request.destination === this && request.canvasFrameToken) request.canvasFrameToken.pending++;
      this._pending.push(request);
      request.materialFrame?.instanceFrame?.publishLod();
      request.materialFrame?.shadowFrame?.publish();
      this._startDrain();
    }
    _startDrain() {
      if (!this._drain) {
        this._drain = this._drainPending().catch(error => {
          for (const pending of this._pending) {
            // The issued prefix still belongs to the source frame. A second
            // failure during presentation must not hide the original error.
            try { pending.canvasFrameToken?.flush(); } catch { /* preserve error */ }
            this._releaseRequest(pending); pending.reject?.(error);
          }
          this._pending = [];
          this._deferredError ??= error;
          throw error;
        }).finally(() => {
          this._drain = null;
          if (this._pending.length && !this._disposed) this._startDrain();
        });
        this._drain.catch(() => {});
      }
    }
    async _drainPending() {
      // Preserve the queue's first await without calling a user init
      // override again when accepting work on an initialized renderer.
      await (this._initialized ? this._initPromise : this.init());
      pending: while (this._pending.length && !this._disposed) {
        const request = this._pending[0];
        if (request.sceneHookFailure) throw request.sceneHookFailure;
        if (request.nodeCaptureFailure) throw request.nodeCaptureFailure.error;
        if (request.framebufferCopy) {
          try { const preparation = request.issue(); if (preparation?.then) await preparation; }
          finally { this._releaseRequest(request); }
          this._pending.shift(); continue;
        }
        if (request.readback || request.transfer) {
          // Image compute can await private source readiness before submitting.
          // Ordinary transfers already submit synchronously; their mapping and
          // GPU-completion fences must not stall later commands.
          try {
            const result = request.issue();
            // A synchronous dispatch has no preparation to join. Yielding
            // here would move the next ready compute past init observers.
            request.resolve(request.awaitSubmission && result !== undefined ? await result : result);
          } catch (error) { request.reject(error); }
          this._pending.shift(); continue;
        }
        const {destination, scene} = request;
        for (let attempts = 0; ; attempts++) {
          if (attempts > 8) fail('PREPARE', 'Source structure kept changing during preparation');
          if (destination !== this) this._targets.assertCurrent(destination);
          const wantedKey = sceneKey(this, scene, request.backgroundState);
          destination._wanted.set(scene, wantedKey);
          const readyOffscreen = attempts === 0 && destination !== this && this._shaderEncodedOutput &&
            !request.nodeFrame && !request.nodeCaptureDeferred &&
            !request.pmremInput?.owner.preparation([request.pmremInput.lease]) &&
            !request.snapshot?.preparation?.() && !request.materialFrame?.shadowFrame?.preparation() &&
            destination._dispatcher?.entry(scene);
          if (readyOffscreen && readyOffscreen.key === wantedKey && !readyOffscreen.bridge.failed &&
              (readyOffscreen.clipping || !request.overrideMaterial?.clippingPlanes?.length)) {
            try { this._submit(request); break; }
            catch (error) {
              if (!isPrepareBoundary(error) && !(error?.code === 'THREE_SCENE_MATERIAL' && !readyOffscreen.clipping &&
                  needsClipping(scene, request.overrideMaterial, request.nodeFrame, request.materialFrame, request.hiddenObjects)))
                throw error;
            }
          }
          try {
            await this._prepare(destination, request);
          } catch (error) {
            if (isPrepareBoundary(error) || error?.code === 'THREE_SCENE_CHANGED') continue;
            throw error;
          }
          if (this._disposed) return;
          // First-use node capture can accept shadow passes while this parent
          // is already in the FIFO. They must submit before its depth reads.
          // Preparation and callback capture remain valid while those children
          // drain; never shift or release the displaced parent here.
          if (this._pending[0] !== request) continue pending;
          if (request.nodeCaptureFailure) throw request.nodeCaptureFailure.error;
          try {
            const entry = destination._dispatcher?.entry(scene);
            if (!entry || entry.key !== sceneKey(this, scene, request.backgroundState)) fail('PREPARE', 'Scene profile changed during preparation');
            // A source resize can land while the pipeline compiles, after
            // session preparation. Reconcile the actual canvas immediately
            // before acquiring the texture for this accepted frame.
            if (destination === this && !this._canvases.matches(request.canvasTarget, ...request.canvasSize, request.canvas))
              this._session.resize(...request.canvasSize);
            this._submit(request); break;
          } catch (error) {
            if (!isPrepareBoundary(error)) throw error;
          }
        }
        if (destination === this && request.canvasFrameToken && --request.canvasFrameToken.pending === 0)
          request.canvasFrameToken.flush();
        this._releaseRequest(request);
        this._pending.shift();
        // When this ends the queue, finish canvas and drain cleanup before
        // a subsequent synchronous framebuffer copy observes the renderer.
        request.resolve?.(this._pending.length ? undefined : this._drain);
      }
      if (!this._disposed) this._canvases.finishResizes();
    }
    async renderAsync(scene, camera) {
      if (webgl) {
        // The WebGL adapter reserves a queue slot even before initialization.
        this._renderCall(scene, camera);
        while (this._drain) await this._drain;
        return;
      }
      warnAsync('render');
      // r186 selects the public method and reads the scene and target only
      // after init, including on a ready renderer.
      await this.init();
      const pending = submitDraw(this, () => this.render(scene, camera));
      if (pending) await pending;
    }
    get compile() { return this.compileAsync; }
    async compileAsync(scene, camera, targetScene = null, onProgress = null) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._isDeviceLost === true) return;
      if (camera !== undefined && !(camera instanceof THREE.Camera)) fail('SOURCE', 'Expected a source camera');
      const compiled = this._shaderEncodedOutput ? targetScene ?? scene : scene;
      if (!(compiled instanceof THREE.Object3D)) fail('SOURCE', 'Expected a source Object3D root');
      if (targetScene !== null && !(targetScene instanceof THREE.Object3D)) fail('SOURCE', 'Expected a source target scene');
      // Source compilation initializes before its synchronous scene lifecycle.
      // Once admitted, retries consume its capture without replaying hooks.
      if (!this._shaderEncodedOutput && !this._initialized) await this.init();
      normalizeNativeShadowMap(this);
      // Capture before another compile can yield. The WebGL adapter reserves
      // its scene even before initialization.
      if (!this._shaderEncodedOutput) this._nodes.nodeFrame.update();
      const lifecycle = this._sceneLifecycle(compiled, camera, true, targetScene);
      const requests = this._makeOutputRequests(compiled, camera, null, false, lifecycle), compilation = {frameAdvanced: !this._shaderEncodedOutput};
      for (const request of requests) {
        request.compilation = compilation;
        // The internal canvas conversion has no item in the source render list.
        if (!this._shaderEncodedOutput && request.scene === compiled && onProgress !== null)
          request.compileProgress = (loaded, total) => onProgress(typeof ProgressEvent === 'function'
            ? new ProgressEvent('progress', {lengthComputable: true, loaded, total})
            : {type: 'progress', lengthComputable: true, loaded, total});
      }
      try {
        if (this._shaderEncodedOutput) await this.init();
        if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
        while (this._drain) await this._drain;
        for (const request of requests) {
          request.destination._wanted.set(request.scene, request.key);
          await this._prepare(request.destination, request);
          if (request.scene === compiled) {
            const entry = request.destination._dispatcher?.entry(request.scene);
            if (entry) this._shaderCompilations.set(compiled, entry.bridge);
          }
        }
      } finally {
        // Geometry-node compilation can enqueue initialization/update kernels.
        // Drain only after _prepare has released its own queue barrier, even
        // when a later node callback rejected the parent compilation.
        try { while (this._drain) await this._drain; }
        finally { for (const request of requests) this._releaseRequest(request); }
      }
    }
    /** All scene preparations share one queue; targets never rebuild the canvas. */
    _prepare(destination = this, request = null) {
      const run = (this._preparing ?? Promise.resolve()).catch(() => {}).then(async () => {
        if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
        if (request?.pmremInput) await request.pmremInput.owner.preparation([request.pmremInput.lease]);
        const snapshotPreparation = request?.snapshot?.preparation?.();
        if (snapshotPreparation) await snapshotPreparation;
        const shadowPreparation = request?.materialFrame?.shadowFrame?.preparation();
        if (shadowPreparation) await shadowPreparation;
        if (request?.nodeCaptureDeferred) {
          // The source's async-before-init path observes scene inputs at this
          // boundary. Refresh the selector before callbacks so fixed background
          // ownership and native sky packets describe that same accepted frame.
          const pendingBefore = this._pending.length;
          let pendingAfterCapture = null;
          const previousNativeRenderDepth = this._nativeRenderDepth;
          const previousSelection = {target: this._renderTarget, face: this._activeCubeFace,
            mip: this._activeMipmapLevel, version: this._renderTargetSelectionVersion};
          this._nativeRenderDepth = request.nativeRenderDepth;
          request.depthClearValue = this.getClearDepth(); request.stencilClearValue = this._clearStencil;
          try {
            normalizeNativeShadowMap(this);
            if (request.captureCameras)
              this._captureNativeDepthInitialization(destination === this ? null : destination.target, request.mipLevel, request.face, request.clearOnly);
            if (request.sceneLifecycle) this._beginSceneLifecycle(request.sceneLifecycle, {
              target: destination === this ? null : destination.target,
              sourceTarget: request.sourceTarget, renderId: request.renderId,
              sourceFace: request.sourceFace ?? request.face, sourceMip: request.mipLevel,
            });
            if (request.sceneLifecycle?.begun) {
              // The backend selects the current canvas after Scene-before;
              // retain that surface while its raster context stays pre-hook.
              const canvasTarget = this.getCanvasTarget(), canvas = canvasTarget.domElement;
              const releaseCanvas = this._canvases.retain(canvasTarget, canvas);
              request.releaseCanvas?.();
              Object.assign(request, {canvasTarget, canvas, canvasSize: this._bufferSize(), releaseCanvas});
            }
            request.backgroundState = captureThreeBackground(THREE, request.sceneLifecycle?.backgroundScene ?? request.scene);
            request.backgroundState = lightProfile(this, request.scene, request.camera, destination, request.mrt, request.backgroundState);
            const sceneReference = request.sceneLifecycle?.scene ?? request.scene;
            request.overrideMaterial = sceneReference.isScene === true ? sceneReference.overrideMaterial : null;
            request.sortState = Object.freeze({sortObjects: this.sortObjects === true,
              opaqueSort: this._opaqueSort, transparentSort: this._transparentSort});
            if (request.sceneLifecycle?.hooked) {
              const frame = this._frame(request.scene, request.clearOnly, destination === this ? null : destination.target,
                request.mipLevel, request.outputProfile, request.sceneLifecycle.rasterState);
              request.frame = {...frame, timestamp: request.frame.timestamp, operations: request.frame.operations,
                ...(request.frame.arrayCamera ? {arrayCamera: request.frame.arrayCamera} : {})};
              Object.assign(request.programFrame, {toneMapping: this.toneMapping, toneMappingExposure: this.toneMappingExposure,
                outputColorSpace: this.outputColorSpace});
            }
            request.backgroundState = captureEnvironment(this, request.scene, request.backgroundState);
            request.key = sceneKey(this, request.scene, request.backgroundState);
            destination._wanted.set(request.scene, request.key);
            request.nodeFrame = this._captureNodeFrame(request);
            if (request.nodeFrame?.sceneHierarchy) request.backgroundState = Object.freeze({background: null, ...request.backgroundState,
              nativeSceneProfile: Object.freeze({key: request.key, shadows: this.shadowMap.enabled})});
            request.matricesUpdated ||= !!request.nodeFrame || request.sceneLifecycle?.begun === true;
            if (request.captureCameras) {
              if (!request.matricesUpdated) this._updateNativeMatrices(request.scene, request.camera);
              request.camera = request.camera.isArrayCamera ? captureThreeArrayCamera(THREE, request.camera) :
                captureThreeCamera(THREE, request.camera);
              request.matricesUpdated = true;
            }
            request.materialFrame = this._captureMaterialFrame(request);
            this._captureTextureInputs(request);
            this._restoreSceneLifecycle(request.sceneLifecycle);
            this._nativeRenderDepth = previousNativeRenderDepth;
            pendingAfterCapture = this._pending.length;
            try { this._finishSceneLifecycle(request.sceneLifecycle); }
            catch (error) { this._pending.push({sceneHookFailure: error}); }
          } catch (error) {
            request.nodeCaptureFailure = {error};
          } finally {
            this._restoreSceneLifecycle(request.sceneLifecycle);
            this._nativeRenderDepth = previousNativeRenderDepth;
            // Accepted capture borrows its original view through both scene
            // hooks. Restore later application state only when no callback
            // made an explicit selection, including a same-view selection.
            if (this._renderTargetSelectionVersion === previousSelection.version) {
              this._renderTarget = previousSelection.target;
              this._activeCubeFace = previousSelection.face;
              this._activeMipmapLevel = previousSelection.mip;
            }
            request.nodeCaptureDeferred = false;
            const parent = this._pending.indexOf(request);
            if (parent !== -1 && this._pending.length > pendingBefore) {
              // Capture is synchronous: this suffix contains precisely the
              // recursive calls accepted by its source lifecycle. Preserve
              // their order before this parent and leave preexisting later
              // requests behind it, including on a late capture failure.
              const children = this._pending.splice(pendingBefore);
              const boundary = pendingAfterCapture === null ? children.length : pendingAfterCapture - pendingBefore;
              const prerequisites = children.slice(0, boundary), following = children.slice(boundary);
              this._pending.splice(parent, 0, ...prerequisites);
              const last = this._pending.indexOf(request.sceneLifecycle?.lastRequest ?? request);
              this._pending.splice((last === -1 ? this._pending.indexOf(request) : last) + 1, 0, ...following);
            }
          }
          if (request.nodeCaptureFailure) {
            // Accepted children survive a failed parent capture just as they
            // do on the initialized synchronous path. Its error reaches the
            // caller after those writes; the parent is never submitted.
            if (this._pending.includes(request)) return;
            throw request.nodeCaptureFailure.error;
          }
        }
        const captured = request?.nodeFrame;
        // Deferred pre-init captures discover geometry kernels only here. The
        // source advances one frame for the entire public compilation, keeping
        // its previous renderId across all output requests.
        if (captured?.compileAttributes && request.compilation && !request.compilation.frameAdvanced) {
          this._nodes.nodeFrame.update(); request.compilation.frameAdvanced = true;
        }
        const textureReady = captured?.textureOwner?.preparation(captured.textureUses, true);
        if (textureReady) await textureReady;
        const inputs = request?.materialFrame?.dataMaps;
        if (inputs) for (const {publication} of inputs.values()) {
          if (publication.ready && !publication.bitmap) await this._waitForImage(publication.ready);
        }
        if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
        // Selection captures keep live source material objects. Hooks installed
        // after acceptance must retain their global shader reads and writes.
        if (request?.programFrame?.toneMappingChunk !== undefined && request.materialFrame && !request.materialFrame.cameraSafe())
          delete request.programFrame.toneMappingChunk;
        if (request?.programFrame?.uniformSnapshots && !request.materialFrame?.cameraSafe?.()) {
          request.uniformSnapshots.release(); request.uniformSnapshots = null;
          delete request.programFrame.uniformSnapshots;
        }
        if (request?.materialFrame?.instanceFrame && !request.materialFrame.cameraSafe()) {
          if (request.passCameraRequired) fail('UNSUPPORTED', 'Pinned pass scene or camera gained callbacks before preparation');
          this._dropInstanceFrame(request.materialFrame, request.programFrame);
        }
        const previous = this._programFrame, previousRoot = destination._preparationRoot;
        const previousFramebufferFrame = this._programFramebufferFrame;
        this._programFramebufferFrame = request?.programTextures;
        const previousOptions = destination._preparationOptions;
        this._programFrame = request?.programFrame;
        destination._preparationRoot = request?.scene ?? null;
        destination._preparationOptions = request ? {overrideMaterial: request.overrideMaterial, nodeFrame: request.nodeFrame,
          backgroundState: request.backgroundState, materialFrame: request.materialFrame, excludedObjects: request.hiddenObjects ?? null, privateSnapshot: !!request.snapshot,
          canvasFrameToken: request.canvasFrameToken} : undefined;
        try {
          request?.snapshot?.install();
          request?.overrideSnapshot?.install();
          request?.materialFrame?.instanceFrame?.install();
          request?.materialFrame?.shadowFrame?.install();
          const prepare = async () => {
          captured?.installAttributes?.();
          if (destination !== this) {
            this._targets.ensure(destination, discardsColor(request?.frame));
            if (!destination._dispatcher) createDispatcher(this, destination)(this._device,
              {...destination.storage.rendererOptions, depthFormat: destination.shape.depthAttachment ? destination.shape.depthFormat : null},
              {signal: (destination.dispatchLifetime ??= new AbortController()).signal});
            await destination._dispatcher.prepare();
            this._targets.assertCurrent(destination);
          } else {
            const canvasTarget = request?.canvasTarget ?? this.getCanvasTarget(), canvasSize = request?.canvasSize ?? this._bufferSize();
            const canvas = request?.canvas ?? canvasTarget.domElement;
            this._canvases.activate(canvasTarget, canvas);
            // An accepted source output graph already owns its operator and
            // uniforms. A later library edit must not re-admit that graph or
            // select the fixed HDR shader for its encoded output.
            const sourceCanvasOutput = request?.sourceCanvasOutput === true;
            const tone = sourceCanvasOutput ? 'none' : this._toneMapping(request?.programFrame.toneMapping ?? this.toneMapping);
            const selectOutput = () => {
              // A later global working-space edit cannot reinterpret an
              // accepted direct output as a new whole-image conversion pass.
              const hdr = !sourceCanvasOutput && this._wantsHdr(tone,
                request?.programFrame.outputColorSpace ?? this.outputColorSpace, request?.outputProfile?.workingColorSpace);
              if (request) {
                request.hdr = hdr;
                // A preceding queued request may have activated sticky HDR
                // fallback. Keep this request's clear/exposure, not live state.
                if (hdr) {
                  request.frame.output = {toneMapping: tone, exposure: request.programFrame.toneMappingExposure};
                  request.frame.clearColor = request.linearClearColor.slice();
                  delete request.frame.targetSize;
                }
              }
              return hdr;
            };
            const outputProfile = request ? request.outputProfile : this._captureOutputProfile();
            const hdr = selectOutput(), srgbView = this._shaderEncodedOutput ? hdr : request?.srgbView ?? this._canvasSrgbView();
            if (request) request.srgbView = srgbView;
            if (!this._session || hdr !== this._hdr || !hdr && srgbView !== this._srgbView ||
                sourceCanvasOutput !== this._sourceCanvasOutput ||
                (outputProfile?.canvasColorSpace ?? 'srgb') !== this._canvasColorSpace ||
                this._shaderEncodedOutput && outputProfile?.canvasKey !== this._canvasOutputKey) {
              this._session?.dispose(); await this._createSession(hdr, srgbView, canvasTarget, canvasSize, canvas, outputProfile);
            } else this._session.resize(...canvasSize);
            this._rebuild = false;
            try {
              // The source's working-linear color/depth/stencil target survives
              // output-space changes. Only its final conversion program changes.
              // Keep the actual canvas view selection separate from that program.
              const changeOutput = hdr && (outputProfile?.key ?? null) !== this._outputProfileKey;
              await this._session.prepare(changeOutput ? {
                outputColorSpace: outputProfile.transfer,
                outputColorMatrix: outputProfile.matrix ?? undefined,
                sourceOutput: this._preferredFormat === 'rgba16float' || outputProfile.sourceTransform,
              } : undefined);
              this._outputProfileKey = outputProfile?.key ?? null;
              this._canvases.save();
            }
            catch (error) {
              // Encoded history cannot move into a linear whole-image output
              // target: it would be lost or tone-mapped again on later frames.
              // Even auto-clears can be scissored or retain other attachments.
              // Logarithmic fragment depth also requires the source programs.
              // An application-defined tone operator has no fixed-pass substitute.
              if (error?.code !== 'THREE_SCENE_TONE_MAPPING' || tone === 'custom' || this._hdrVisualPreset || this._hdrFallback === true || globalThis.F3D_NO_FALLBACK === true ||
                  this._shaderEncodedOutput && outputProfile?.space !== SRGBColorSpace ||
                  this._shaderEncodedOutput && (this.preserveDrawingBuffer === true || this._straightAlphaCanvas || this.logarithmicDepthBuffer === true || this.reversedDepthBuffer === true)) throw error;
              this._hdrFallback = true;
              this._session.dispose();
              const fallbackHdr = selectOutput();
              if (request && this._shaderEncodedOutput) request.srgbView = fallbackHdr;
              await this._createSession(fallbackHdr, this._shaderEncodedOutput ? fallbackHdr : srgbView, canvasTarget, canvasSize, canvas, outputProfile);
              this._rebuild = false;
              await this._session.prepare();
            }
          }
          this.info.f3d.preparations++;
          };
          const progress = request?.compileProgress;
          const pause = request?.compilation && !request.outputTransform && !this._shaderEncodedOutput ? yieldThreeCompilation : null;
          if (captured?.compileAttributes && !request.outputTransform) await captured.compileAttributes(prepare, progress, pause);
          else {
            captured?.prepareAttributes?.(!!request?.outputTransform); await prepare();
            if (pause) for (let i = 1; i <= captured?.compilationCount; i++) {
              progress?.(i, captured.compilationCount);
              const turn = pause();
              if (turn) await turn;
            }
          }
        } finally { this._programFrame = previous; this._programFramebufferFrame = previousFramebufferFrame; destination._preparationRoot = previousRoot; destination._preparationOptions = previousOptions; }
      });
      this._preparing = run;
      run.finally(() => { if (this._preparing === run) this._preparing = null; }).catch(() => {});
      return run;
    }
    // PMREMNode normally constructs the upstream helper privately. Give it
    // the same deferred filter disposal as explicit PMREMGenerator calls.
    _createNodePMREMGenerator() {
      NodePMREMGenerator ??= createPMREMGeneratorClass(THREE);
      return new NodePMREMGenerator(this);
    }
    _gpuWaitOwners() {
      return [this._canvases, this._transfers, this._targets, this._occlusionQueries];
    }
    async waitForGPU() {
      if (this._deferredError) throw this._deferredError;
      const queued = this._drain && this._pending.length > 0;
      const previous = queued && this._pending.at(-1).gpuWait;
      if (previous) {
        await previous;
        if (this._deferredError) throw this._deferredError;
        return;
      }
      this._gpuWaiters = (this._gpuWaiters ?? 0) + 1;
      let ownersStarted = false;
      const release = () => {
        // Public failure is not completion of every independent owner. Keep
        // private PMREM/ping-pong images until all active drains relinquish
        // their submitted work, even after one wait has already rejected.
        if (--this._gpuWaiters === 0) {
          const releases = this._pmremIdleReleases ?? []; this._pmremIdleReleases = null;
          for (const release of releases) try { release(); } catch (error) { this._deferredError ??= error; }
        }
      };
      const capture = async () => {
        // A failed submission can finish and retire its destination before a
        // caller starts waiting. The absent drain/owner is not proof of success.
        // Preserve the error for the existing source render/compile boundary.
        if (this._deferredError) throw this._deferredError;
        // The queue high-water marks and validation/mapping results belong to
        // independent owners. Capture each owner's current high-water mark
        // synchronously at call time so pipelined frames (maxInFlight >= 2)
        // never leak later submissions into an earlier waitForGPU() credit,
        // while still turning synchronous owner throws into observed rejections.
        // Share one lazy queue fence across independent owners on the same device
        // so draining multiple canvases/geometries/textures/targets issues at most
        // one onSubmittedWorkDone() IPC per waitForGPU() call.
        const waitDevice = this._device;
        let sharedDone;
        const waitFence = typeof waitDevice?.queue?.onSubmittedWorkDone === 'function'
          ? {device: waitDevice, get done() {
            if (!sharedDone) {
              try { sharedDone = Promise.resolve(waitDevice.queue.onSubmittedWorkDone()); }
              catch (error) { sharedDone = Promise.reject(error); }
            }
            return sharedDone;
          }} : null;
        const waits = this._gpuWaitOwners().map(owner => {
          try { return Promise.resolve(owner?.whenIdle(waitFence)); }
          catch (error) { return Promise.reject(error); }
        });
        ownersStarted = true;
        const retired = Promise.allSettled(waits).then(release);
        await Promise.all(waits);
        await retired;
      };
      try {
        if (queued) {
          // The readback slot captures the fence after the accepted commands.
          // The FIFO never awaits the fence and can submit the next frame.
          // Adjacent callers share a slot without consuming render capacity.
          const request = {readback: true, issue: capture};
          request.gpuWait = new Promise((resolve, reject) => { request.resolve = resolve; request.reject = reject; });
          this._pending.push(request);
          await request.gpuWait;
        } else {
          if (this._drain) await this._drain;
          if (this._preparing) await this._preparing;
          await capture();
        }
      } finally {
        if (!ownersStarted) release();
      }
      // Fire-and-forget transfers and retired-resource cleanup can fail while
      // the awaited owners settle, after removing their own pending records.
      if (this._deferredError) throw this._deferredError;
    }

    // ---- animation loop (source Animation semantics: callback(time, xrFrame)) ----
    async setAnimationLoop(callback) {
      if (this._initialized === false) await this.init();
      this._animation.setAnimationLoop(callback);
    }
    _setWebGLLoop(callback) {
      // WebGLAnimation.start() leaves a live request in its original position
      // in the host's RAF list. A replacement can still run in this frame.
      if (callback !== null && this._animationHandle !== null && !this._disposed) {
        this._animationCallback = callback;
        return;
      }
      // r186 uses the creating realm even for a canvas from another window.
      // A host without self can supply a frame clock up to the first start.
      const host = this._animationHost ??= this.domElement.ownerDocument?.defaultView ?? globalThis;
      // A suspended resume or cancelled request belongs to this tick, even
      // when a later start installs the same user function again.
      this._animationTick = null;
      if (this._animationHandle !== null) { host.cancelAnimationFrame?.(this._animationHandle); this._animationHandle = null; }
      if (this._inspector.isRunning) this._inspector.finish();
      this._animationCallback = callback;
      if (callback === null || this._disposed) return;
      const schedule = () => {
        if (this._animationTick === tick && !this._disposed)
          this._animationHandle = host.requestAnimationFrame(tick);
      };
      const tick = time => {
        if (this._animationTick !== tick || this._disposed) return;
        this._animationHandle = null;
        if (this._drain && this._pending.some(request =>
          request.animationBarrier === true || !request.transfer && !request.readback)) {
          // Source WebGL render/compile work finishes synchronously before the
          // next RAF can update procedural geometry. Preserve that boundary
          // while our device and pipelines prepare asynchronously; accepted
          // draws stay queued, without advancing another simulation frame.
          this._drain.then(schedule, schedule);
          return;
        }
        schedule();
        // Source WebGL submits this whole callback before the browser presents.
        // Deferred preparation may span host turns: accepted draws/copies keep
        // one private image, while a later callback starts a fresh buffer.
        const previous = this._webglFrameToken;
        this._webglFrameToken = new GpuCanvasFrame();
        try {
          this._advanceAnimationFrame();
          const current = this._animationCallback;
          if (this._animationTick === tick && current) current(time);
        }
        finally { this._webglFrameToken = previous; }
      };
      this._animationTick = tick;
      schedule();
    }
    _advanceAnimationFrame(nodes = this._nodes, info = this.info) {
      // Source Animation order: finish the previous inspected frame, then begin.
      if (this._inspector.isRunning) this._inspector.finish();
      if (!this._shaderEncodedOutput && info.autoReset === true) info.reset();
      nodes.nodeFrame.update();
      this._renderUid = 0;
      info.frame = nodes.nodeFrame.frameId;
      this._inspector.begin();
    }
    getAnimationLoop() {
      if (webgl) return this._animationCallback;
      if (this._disposed && !this._animation) return null;
      return this._animation.getAnimationLoop();
    }

    dispose() { return this._disposeWithResources(); }
    _disposeWithResources() {
      const asynchronous = this.isWebGPURenderer === true;
      if (this._disposePromise) return asynchronous ? this._disposePromise : undefined;
      let resolve, reject, failure, failed = false;
      const completion = this._disposePromise = new Promise((yes, no) => { resolve = yes; reject = no; });
      // Source callers may ignore dispose(). Keep that use safe while returning
      // the original rejecting promise to callers that await native cleanup.
      completion.catch(() => {});
      const cleanup = [], record = error => { if (!failed) { failed = true; failure = error; } };
      const dispose = operation => {
        try {
          const result = operation();
          if (result?.then) {
            const pending = Promise.resolve(result); pending.catch(() => {}); cleanup.push(pending);
          }
        } catch (error) { record(error); }
      };
      const running = [!this._initialized && this._initPromise, this._preparing, this._drain].filter(Boolean);
      const requests = this._pending; this._pending = [];
      // Disposal must stop the current loop without starting initialization or
      // adding an asynchronous setter behind an already pending start.
      this._disposed = true;
      if (webgl) {
        this._animationCallback = null;
        dispose(() => this._setWebGLLoop(null));
      }
      dispose(() => this._releaseDeviceEvents?.()); this._releaseDeviceEvents = null;
      // The pinned native renderer clears public Info before Inspector sees
      // disposal. Neither component is disposed before initialization there.
      dispose(() => {
        if (asynchronous && this._initialized) this.info.dispose();
        if (!asynchronous || this._initialized) this._inspector.dispose?.();
      });
      if (this._animation) dispose(() => this._animation.dispose());
      const stopped = new F3DRendererError('DISPOSED', 'Renderer is disposed');
      // Owners keep their established operation-specific cancellation errors.
      // Admission has already stopped; abort the shared lifetime only after
      // independently owned transfers, compute work and timing reads stop.
      dispose(() => this._disposeResources?.(dispose));
      dispose(() => {
        this._visualPipeline?.dispose?.();
        this._visualPipeline = null;
        this.info.f3d.visualPipeline = null;
      });
      dispose(() => this._occlusionQueries?.dispose());
      dispose(() => this._timestamps.dispose());
      dispose(() => this._governorQueries?.dispose());
      dispose(() => this.info.f3d.visualTimings?.dispose());
      dispose(() => this._targetLifetime.abort(stopped));
      dispose(() => this._targets.dispose());
      for (const request of requests) {
        dispose(() => this._releaseRequest(request));
        // Preserve the in-flight scene or canvas owner's cancellation error.
        if (request.drawCompletion && requests[0].scene && this._preparing)
          request.resolve(this._drain.then(() => { throw stopped; }));
        else dispose(() => request.reject?.(stopped));
      }
      const finish = async () => {
        // Cancellation settles these renderer-owned tasks without waiting for
        // uncancellable host acquisition or for completion of submitted GPU work.
        // Their operation errors remain on the original render/init promises.
        if (running.length) await Promise.allSettled(running);
        dispose(() => this._release(dispose));
        for (const result of await Promise.allSettled(cleanup))
          if (result.status === 'rejected') record(result.reason);
        if (!failed && asynchronous) dispose(() => {
          this.setRenderTarget(null);
          // A device-only subclass can finish initialization without ever
          // installing an animation owner. Only clear the loop we stopped.
          if (this._animation) this.setAnimationLoop(null);
        });
        if (failed) reject(failure); else resolve();
      };
      finish().catch(reject);
      if (asynchronous) return completion;
      if (failed) throw failure; // WebGLRenderer keeps its synchronous surface.
    }
  }
  const nativeInit = WebGPURenderer.prototype.init;
  const nativeRenderObject = WebGPURenderer.prototype.renderObject;
  const Routed = withThreeCompute(WebGPURenderer, THREE, sceneLimits.texture, webgl ? undefined : observeRenderer);
  if (exactBackend) {
    SOURCE_RENDERER_CONSTRUCTORS.set(Routed, exactBackend);
    Object.defineProperty(Routed, Symbol.hasInstance, {value(value) {
      return ordinaryHasInstance.call(this, value) ||
        this === Routed && ordinaryHasInstance.call(exactBackend, value);
    }});
  }
  return Routed;
}

const WEBGL_PARAMETERS = new Set(['canvas', 'context', 'depth', 'stencil', 'alpha', 'antialias', 'premultipliedAlpha',
  'preserveDrawingBuffer', 'powerPreference', 'failIfMajorPerformanceCaveat', 'reversedDepthBuffer', 'outputBufferType',
  'precision', 'logarithmicDepthBuffer', 'device', 'requiredLimits', 'requiredFeatures']);

/** Drop-in r186 `WebGLRenderer` surface over the same new-WebGPU scene path.
 *
 * Route/ownership: general new WebGPU, retained-JS command preparation. The build
 * substitutes it only when the whole application has no GL escape (no context
 * access, extension/parameter queries or capability reads). It is not a GL
 * context and does not pretend to be one: getContext(), capabilities,
 * extensions, properties and state throw F3DRendererError.
 *
 * Contract differences from the source WebGL renderer, all explicit:
 * - Construction is synchronous, as in the source; device negotiation starts
 *   immediately. Frames requested before it completes (and structural edits)
 *   are deferred to the preparation boundary and submitted in order; the
 *   canvas keeps its previous image meanwhile. Callbacks are never skipped.
 * - Blending happens in linear space on a WebGPU sRGB view, whereas WebGL blends
 *   sRGB-encoded shader outputs: translucent pixels differ (opaque ones do not).
 * - Tone mapping is a whole-image output pass, not per-material in the shader;
 *   toneMapped:false materials and translucent pixels under tone mapping differ.
 * - preserveDrawingBuffer retains owned color/depth/MSAA storage across frames.
 */
export function createWebGLRendererClass(THREE, classOptions = {}) {
  const {exactBackend = null, ...options} = classOptions;
  if (exactBackend !== null && typeof exactBackend !== 'function') fail('OPTIONS', 'exactBackend must be a renderer constructor');
  // Native WGSL leaves render-target UVs unchanged; WebGL programs retain their
  // bottom-left sampling convention. Keep this owner policy fixed per facade.
  // A WebGL facade becomes observable only after its own constructor finishes.
  const Base = createRendererClass(THREE, {...options, targetTextureFlipY: true}, {webgl: true});
  function retainWebGL(args, reason) {
    const renderer = new exactBackend(...args);
    if (options.visualPreset && options.visualPreset !== 'parity') {
      // Do not invoke application accessors or replace an existing namespace.
      const info = Object.getOwnPropertyDescriptor(renderer, 'info')?.value;
      if (info && Object.isExtensible(info) && !('f3d' in info)) {
        const visualPreset = Object.freeze({...visualPresetProvenance(options.visualPreset),
          webglVqAdmitted: false, webglVqReason: reason});
        Object.defineProperty(info, 'f3d', {value: {visualPreset}, configurable: true});
      }
    }
    return renderer;
  }
  const outputLodSource = captureThreeLodSource(THREE);
  const glOnly = name => ({get() { fail('UNSUPPORTED', `WebGLRenderer.${name} describes a GL context; this route has none`); }, configurable: true});
  class WebGLRenderer extends Base {
    // CubeCamera selects its face directions/up vectors from this public
    // source fact. The program compiler converts GL clip depth separately.
    get coordinateSystem() { return THREE.WebGLCoordinateSystem; }
    get outputColorSpace() { return this._outputColorSpace; }
    set outputColorSpace(space) {
      if ((this._webglSubmissionDepth > 0 || this._programCompileCallbackDepth > 0) && space !== this._outputColorSpace)
        fail('UNSUPPORTED', 'Changing WebGL output color space inside rendering callbacks requires exact renderer execution');
      // Source publishes the selector before asking ColorManagement for the
      // drawing-buffer gamut; malformed definitions retain their source error.
      this._outputColorSpace = space;
      const gamut = THREE.ColorManagement._getDrawingBufferColorSpace(space);
      if (!['srgb', 'display-p3'].includes(gamut)) fail('UNSUPPORTED', 'WebGL output requires an sRGB or Display-P3 canvas gamut');
      if (gamut === this._drawingBufferColorSpace) return;
      this._drawingBufferColorSpace = gamut;
      this._drawingBufferVersion = (this._drawingBufferVersion ?? 0) + 1;
      if (!this._shaderEncodedOutput || this._disposed) return;
      // WebGL reallocates its drawing buffer when the display gamut changes,
      // even with preserveDrawingBuffer. Retain this ordered invalidation when
      // A -> B -> A happens without a render in B; shader transfer changes in
      // the same gamut do not invalidate color/depth/stencil history.
      const canvasTarget = this.getCanvasTarget(), canvas = canvasTarget.domElement;
      const profile = this._captureOutputProfile(), request = {framebufferCopy: true,
        releaseCanvas: this._canvases.retain(canvasTarget, canvas), issue: () => {
          this._canvases.activate(canvasTarget, canvas);
          if (this._canvasOutputKey !== profile.canvasKey) {
            this._session?.dispose(); this._session = null; this._dispatcher = null;
            this._outputProfileKey = null; this._canvasOutputKey = profile.canvasKey;
            this._canvases.save();
          }
        }};
      try {
        if (this._initialized && !this._drain && !this._preparing && !this._programDrawContext && !this._pending.length) {
          try { request.issue(); } finally { this._releaseRequest(request); }
        } else this._enqueue(request);
      } catch (error) { this._releaseRequest(request); throw error; }
    }
    constructor(parameters = {}) {
      if (exactBackend && !hasWebGPUHost(options.gpu)) return retainWebGL(arguments, 'exact-backend-no-webgpu');
      if (exactBackend && requiresSourceParameters(parameters, ['context']))
        return retainWebGL(arguments, 'exact-backend-source-parameters');
      if (!parameters || typeof parameters !== 'object') fail('OPTIONS', 'Expected renderer parameters');
      // A supplied GL context is the exact backend by definition.
      if (!exactBackend && parameters.context)
        fail('ROUTE', 'A supplied rendering context selects the exact WebGL backend');
      for (const key of Object.keys(parameters)) if (!WEBGL_PARAMETERS.has(key)) fail('OPTIONS', `Unknown renderer parameter: ${key}`);
      const {premultipliedAlpha = true, preserveDrawingBuffer = false, powerPreference = 'default',
        failIfMajorPerformanceCaveat, precision, outputBufferType, context, ...rest} = parameters;
      super({...rest, alpha: parameters.alpha ?? false,
        ...(powerPreference === 'default' ? {} : {powerPreference})});
      this.isWebGPURenderer = false;
      this.isWebGLRenderer = true;
      this.info.render.frame = 0;
      this._webglInfoEpoch = 0;
      this._webglEnvironments = new Map();
      this._webglCubes = new Map();
      this._releaseEnvironment = ({target}) => {
        for (const cache of [this._webglEnvironments, this._webglCubes]) {
          const packet = cache.get(target);
          if (packet) this._textureHistory?.releaseTarget(packet.target);
          cache.delete(target);
        }
        target.removeEventListener('dispose', this._releaseEnvironment);
      };
      const {info} = this, reset = info.reset;
      const activeFrame = () => this._programFrame?.infoFrame ?? this._programFrame;
      info.reset = () => {
        const frame = activeFrame();
        if (frame?.infoEpoch === this._webglInfoEpoch) frame.infoEpoch++;
        this._webglInfoEpoch++;
        reset.call(info);
      };
      info.update = (count, mode, instances) => updateWebGLInfo(THREE, info.render, count, mode, instances);
      this._passInstances.history.pendingEnvironment = (source, cube) =>
        !(this.sortObjects && this._opaqueSort) && !source.isRenderTargetTexture &&
        !(cube ? this._webglCubes : this._webglEnvironments).has(source) &&
        (cube ? pmremSourceKind(THREE, source) === 'equirect' : pmremSourceKind(THREE, source) !== 'direct');
      this._passInstances.history.canCaptureUploads = () => this._programFrame?.canCaptureUploads === true;
      this._passInstances.history.observeRender = (primitives, opaque) => {
        const frame = activeFrame();
        if (this._programFrame?.infoFrame || frame?.infoEpoch !== undefined)
          this._countWebGLRender(frame, primitives, true, opaque);
      };
      // WebGLGeometries counts projected public sources once per renderer,
      // independently of scene caches, program variants and queued views.
      const geometries = new WeakSet(), memory = this.info.memory;
      const releaseGeometry = ({target}) => {
        if (!geometries.delete(target)) return;
        target.removeEventListener('dispose', releaseGeometry);
        memory.geometries--;
      };
      this._passInstances.history.projectGeometry = geometry => {
        if (geometries.has(geometry)) return;
        geometries.add(geometry);
        geometry.addEventListener('dispose', releaseGeometry);
        memory.geometries++;
      };
      Object.defineProperty(this, '_webglConstructorStencil', {value: !!this.stencil});
      delete this.library; // WebGLRenderer has no node library.
      this.premultipliedAlpha = premultipliedAlpha;
      // Context creation attributes do not change after construction. Public
      // property edits must not reinterpret an existing drawing buffer.
      this._straightAlphaCanvas = premultipliedAlpha === false;
      this.preserveDrawingBuffer = preserveDrawingBuffer;
      this._outputBufferType = outputBufferType ?? THREE.UnsignedByteType;
      this.clippingPlanes = [];
      this.localClippingEnabled = false;
      this.shadowMap = {enabled: false, autoUpdate: true, needsUpdate: false, type: THREE.PCFShadowMap};
      this.transmissionResolutionScale = 1;
      this.debug = {checkShaderErrors: true, onShaderError: null};
      // Live per-frame controls read by the bridge as ordinary data properties.
      this._clippingControls = {planes: [], localClippingEnabled: false};
      this._deferUntilInitialized = true;
      this._bottomLeftOrigin = true;
      // WebGL writes sRGB-encoded fragments into an 8-bit framebuffer and blends
      // those encoded values; reproduce that with shader-side encoding.
      this._shaderEncodedOutput = true;
      this._contextAlpha = true;
      this._viewportRound = this._scissorRound = Math.round;
      registerThreePassState(this, THREE);
      // A MaskPass would otherwise switch from core shading to ShaderLib
      // partway through the first frame and leave later frames on ShaderLib.
      if (options.webglComposer === true) getThreePassState(this);
      registerThreeGpuComputation(this);
      this._webglOutput = this._outputBufferType === THREE.UnsignedByteType ? null : createThreeWebGLOutput(THREE, {
        type: this._outputBufferType, width: this.domElement.width, height: this.domElement.height,
        antialias: this.antialias, depth: this.depth, stencil: this.stencil,
        resize: (target, width, height) => this._targets.withNativePassResize(target, width, height, () => target.setSize(width, height)),
        resizeEffects: (passes, run) => withThreeComposerResize({renderer: this, passes}, run),
      });
      // Source construction is synchronous: start device negotiation now.
      this.init().catch(error => { this._deferredError ??= error; });
      observeRenderer(this);
    }
    _parameterNames() { return WEBGL_PARAMETERS; }
    async _init() {
      if (![THREE.UnsignedByteType, THREE.HalfFloatType, THREE.FloatType].includes(this._outputBufferType))
        fail('UNSUPPORTED', 'Output buffers require unsigned-byte, half-float or float texture storage');
      return super._init();
    }
    setSize(width, height, updateStyle = true) {
      this._width = width; this._height = height;
      this._resize();
      if (updateStyle === true && this.domElement.style) {
        this.domElement.style.width = width + 'px'; this.domElement.style.height = height + 'px';
      }
      this._webglOutput?.setSize(this.domElement.width, this.domElement.height);
      this.setViewport(0, 0, width, height);
    }
    setEffects(effects) {
      if (this._outputBufferType === THREE.UnsignedByteType) {
        (THREE.error ?? console.error)('WebGLRenderer: setEffects() requires outputBufferType set to HalfFloatType or FloatType.');
        return;
      }
      if (effects) for (let i = 0; i < effects.length; i++) if (effects[i].isOutputPass === true) {
        (THREE.warn ?? console.warn)('WebGLRenderer: OutputPass is not needed in setEffects(). Tone mapping and color space conversion are applied automatically.');
        break;
      }
      this._webglOutput.setEffects(effects || []);
    }
    _captureWebGLOutputScene(scene, camera) {
      // Composition executes each effect synchronously, before this call returns.
      // Its draws therefore require the existing accepted pass snapshots: user
      // render/compile/upload hooks cannot be moved past later effect callbacks.
      if (this.sortObjects && (this._opaqueSort || this._transparentSort))
        fail('UNSUPPORTED', 'HDR output requires callback-free scenes without custom sorting');
      const selection = captureThreeMaterialState(THREE, scene, {camera,
        overrideMaterial: scene.isScene === true ? scene.overrideMaterial : null,
        selectionOnly: true, allowInstances: true, allowDeformations: true, allowLod: true, allowEmpty: true,
        lodSource: outputLodSource, maxNodes: options.scene?.maxNodes ?? 16384, maxMaterials: options.maxBindings ?? 16384});
      if (!selection?.cameraSafe()) fail('UNSUPPORTED', 'HDR output requires ordinary callback-free scene and camera state');
    }
    _renderCall(scene, camera) {
      const output = this._webglOutput;
      if (!output || this._webglOutputCapture || !output.isCompositing() &&
          (this.getRenderTarget() !== null || !output.enabled(this))) return super._renderCall(scene, camera);
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (this._deferredError) { const error = this._deferredError; this._deferredError = null; throw error; }
      if (!(scene instanceof THREE.Object3D) || !(camera instanceof THREE.Camera)) fail('SOURCE', 'Expected a source scene and camera');
      this._captureWebGLOutputScene(scene, camera);
      const capture = (shadowOnly = false) => {
        const previous = this._webglOutputCapture;
        this._webglOutputCapture = shadowOnly ? 'shadows' : true;
        try { return renderThreePassScene(this, scene, camera); }
        finally { this._webglOutputCapture = previous; }
      };
      if (output.isCompositing()) return capture();
      const target = this.getRenderTarget(), toneMapping = this.toneMapping;
      output.begin(this, target);
      try {
        if (!output.hasRenderPass()) capture();
        else if (this.shadowMap.enabled) capture(true);
        else {
          // The first effect renders its own scene. The outer call still
          // updates public matrices and counts the logical API call.
          this._updateNativeMatrices(scene, camera); this._beforeRender();
          this.info.calls++; this.info.render.frameCalls++;
        }
      } catch (error) {
        // A rejected source capture never reaches output.end().
        this.toneMapping = toneMapping;
        if (this.getRenderTarget() !== target) this.setRenderTarget(target);
        throw error;
      }
      output.end(this);
    }
    _release(dispose) {
      dispose(() => this._webglOutput?.dispose());
      for (const cache of [this._webglEnvironments, this._webglCubes]) {
        for (const source of cache.keys()) source.removeEventListener('dispose', this._releaseEnvironment);
        cache.clear();
      }
      this._backgroundBox = null;
      dispose(() => this._webglPMREM?.dispose());
      this._webglPMREM = null;
      dispose(() => this._pmremRecorder?.dispose());
      this._pmremRecorder = null;
      super._release(dispose);
    }
    _acceptDataUploads(inputs, environment = null) {
      // The queued owner has independent bytes and ranges. WebGL callbacks
      // may immediately release them or start writing the next version.
      for (const [texture, input] of inputs) {
        if (environment ? texture !== environment : input.environment) continue;
        const {view, publication, onUpdate} = input;
        const lifetime = publication.lifetime;
        if (publication.retryUpload) { publication.retryUpload = false; continue; }
        if (publication.pending !== 1 || publication.resident || !view.version || lifetime.imageVersion === view.version) continue;
        const upload = lifetime.projectImage(publication.source, webglTextureCacheKey(view), view.version, view.source.version, input);
        if (!upload || !onUpdate) continue;
        if (publication.writes.length) {
          texture.clearUpdateRanges();
          publication.rangesCleared = true;
        }
        try { onUpdate.call(texture, texture); }
        catch (error) {
          // Each preceding upload already took effect in WebGL. A hook can
          // have released any of those arrays before a later map throws.
          for (const accepted of inputs.values()) {
            const {publication: earlier, view} = accepted;
            if (earlier.pending === 1 && earlier.lifetime.imageVersion === view.version &&
                (view.isDataTexture || view.isCubeTexture) && view.version && !earlier.resident)
              earlier.retryUpload = true;
          }
          throw error;
        }
        // r186 acknowledges Source.version before the callback, Texture.version after.
        lifetime.imageVersion = publication.version = view.version = texture.version;
      }
    }
    _webglSkyBox() {
      const box = this._backgroundBox ??= createThreeProgramBackgroundBox(THREE);
      this._passInstances.history.projectGeometry(box.geometry);
      return box;
    }
    _captureShadowFrame(request, sharedWebGLMaps) {
      const {scene, camera, programFrame, sortState} = request;
      if (!scene.isScene || camera.isArrayCamera || request.overrideMaterial ||
          sortState?.opaqueSort || sortState?.transparentSort) return;
      const budget = MAX_MATERIAL_CAPTURE_VALUES - this._materialCaptureValues;
      const frame = captureThreeMaterialState(THREE, scene, {camera, selectionOnly: true,
        copyMaterialValues: true, allowInstances: true, allowDeformations: true, allowEmpty: true,
        maxNodes: classOptions.scene?.maxNodes ?? 16384, maxMaterials: classOptions.maxBindings ?? 16384, maxValues: budget});
      if (!frame?.cameraSafe()) return;
      let shadows;
      try {
        shadows = this._passShadows.inspect(scene, frame, this.shadowMap, {projection: this._programShadowState, sharedWebGLMaps, programFrame,
          camera, pixelRatio: this._pixelRatio,
          maxValues: budget - frame.values, maxTextureSize: this._device?.limits.maxTextureDimension2D ?? 8192,
          reversedDepth: this.reversedDepthBuffer === true, clipping: this._clippingControls});
      } catch (error) {
        if (error.code === 'F3D_RENDERER_UNSUPPORTED') return;
        throw error;
      }
      if (!shadows) return;
      if (scene.matrixWorldAutoUpdate) scene.updateMatrixWorld();
      if (camera.parent === null && camera.matrixWorldAutoUpdate) camera.updateMatrixWorld();
      const view = captureThreeCamera(THREE, camera);
      const instances = this._passInstances.capture(scene, view, frame, {
        maxValues: budget - frame.values - shadows.values, sortObjects: sortState?.sortObjects, required: false,
        selectShadowCasters: shadows.selectCasters, reserveShadowTargets: shadows.reserveTargets});
      if (!instances) return;
      request.materialFrame = frame;
      frame.instanceFrame = instances;
      frame.values += shadows.values + instances.values;
      this._materialCaptureValues += frame.values;
      frame.shadowFrame = shadows.capture(instances, view);
      request.matricesUpdated = true;
      request.webglSourceCamera = camera;
      request.camera = view;
      Object.assign(programFrame, {cameraSource: camera, cameraSnapshot: view,
        shadowMap: frame.shadowFrame.settings, shadowMapType: frame.shadowFrame.settings.type});
    }
    _recordWebGLEnvironment(frame, source, cube = false) {
      if (!source?.isTexture || source.isRenderTargetTexture) return;
      const kind = pmremSourceKind(THREE, source);
      if (cube ? kind !== 'equirect' : kind === 'direct') return;
      const environments = cube ? this._webglCubes : this._webglEnvironments;
      let packet = environments.get(source);
      if (!packet) {
        if (!pmremSourceComplete(THREE, source)) return;
        const recorder = this._pmremRecorder ??= createThreeProgramPMREM({three: THREE});
        const input = frame?.dataMaps?.get(source);
        // The first face uploads with WebGLCubeRenderTarget's temporary
        // minFilter. Restoring the public property does not change the
        // uploaded sampler until the source requests another version.
        if (cube) {
          packet = recorder.recordCube(source, input?.environment ? () => {
            input.view.minFilter = source.minFilter;
            this._acceptDataUploads(frame.dataMaps, source);
          } : undefined);
        } else {
          packet = recorder.recordTexture(source);
          if (input?.environment) this._acceptDataUploads(frame.dataMaps, source);
        }
        environments.set(source, packet);
        source.addEventListener('dispose', this._releaseEnvironment);
        const history = this._textureHistory?.textures.webglInfo && this._textureHistory;
        if (!input) history?.projectTexture(source, frame);
        for (const draw of packet.draws) {
          // Managed sources use the actual versioned binding, including
          // when the sky and lighting sample the same image.
          if (input) {
            const slot = draw.textures.indexOf(source);
            if (slot !== -1) draw.samplers[slot] = null;
          }
          // fromEquirectangularTexture disposes its temporary box.
          if (!cube) this._passInstances.history.projectGeometry(draw.geometry);
          history?.projectTarget(draw.target);
        }
        packet.lifetime = history?.watch(packet.target);
        // A mixed list or compile() can first resolve the environment in
        // preparation. Share its recording without replaying source counts.
        if (!frame) return packet;
        // These are the retained generator's actual nested render calls.
        // GPU submission and completion never publish them a second time.
        for (const draw of packet.draws)
          this._countWebGLRender({}, {calls: 1, triangles: (draw.geometry.index?.count ?? draw.geometry.attributes.position.count) / 3});
        if (frame.infoEpoch !== undefined) frame.infoEpoch = this._webglInfoEpoch;
      }
      const field = cube ? 'cubeMaps' : 'pmrem';
      if (frame && !frame[field]?.has(source)) {
        (frame[field] ??= new Map()).set(source, packet);
        // Source disposal releases its public target immediately. A warm
        // draw already queued with that target must never rebake it.
        if (packet.lifetime) {
          (frame.textureLifetimes ??= new Map()).set(packet.target, packet.lifetime);
          packet.lifetime.pending++;
        }
      }
      return packet;
    }
    _countWebGLRender(frame, primitives, partial = false, opaque = null) {
      // Reset once per source projection, including empty scenes. A renderer
      // reset while a pipeline is pending invalidates its unpublished counts.
      const {info} = this, {render} = info;
      if (frame.infoEpoch === undefined) {
        render.frame++;
        if (info.autoReset === true) info.reset();
        frame.infoEpoch = this._webglInfoEpoch;
      }
      if (!primitives || frame.infoCounted || frame.infoEpoch !== this._webglInfoEpoch) return;
      // Hooks can read or reset the counters between draws. Remember how
      // much was already visible, including the opaque half of a split pass.
      const seen = frame.infoPartial;
      const calls = primitives.calls + (opaque?.calls ?? 0);
      const triangles = (primitives.triangles ?? 0) + (opaque?.triangles ?? 0);
      const lines = (primitives.lines ?? 0) + (opaque?.lines ?? 0);
      const points = (primitives.points ?? 0) + (opaque?.points ?? 0);
      render.calls += calls - (seen?.calls ?? 0);
      render.triangles += triangles - (seen?.triangles ?? 0);
      render.lines += lines - (seen?.lines ?? 0);
      render.points += points - (seen?.points ?? 0);
      if (partial) frame.infoPartial = {calls, triangles, lines, points};
      else frame.infoCounted = true;
    }
    _needsGlobalClipping(state) { return (state?.webglClipping?.planes ?? this.clippingPlanes).length > 0; }
    _beforeRender() {
      this._clippingControls.planes = this.clippingPlanes;
      this._clippingControls.localClippingEnabled = this.localClippingEnabled;
    }
    init() { return super.init(); }
    setAnimationLoop(callback) { this._setWebGLLoop(callback); }
    getContext() { fail('UNSUPPORTED', 'This WebGLRenderer route has no GL context'); }
    resetState() { fail('UNSUPPORTED', 'This WebGLRenderer route has no GL state cache'); }
    setClearStencil(value) {
      super.setClearStencil(value);
      registerThreePassState(this, THREE).buffers.stencil.setClear(value);
    }
    getContextAttributes() { fail('UNSUPPORTED', 'This WebGLRenderer route has no GL context'); }
    forceContextLoss() { fail('UNSUPPORTED', 'This WebGLRenderer route has no GL context'); }
    forceContextRestore() { fail('UNSUPPORTED', 'This WebGLRenderer route has no GL context'); }
    renderBufferDirect(camera, scene, geometry, material, object, group) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (!this._programDrawContext)
        fail('UNSUPPORTED', 'Direct program draws require an active ordinary-camera rendering callback');
      return this._programDrawContext.draw(camera, scene, geometry, material, object, group);
    }
    readRenderTargetPixelsAsync(target, x, y, width, height, buffer, activeCubeFace, textureIndex = 0) {
      if (!ArrayBuffer.isView(buffer))
        return Promise.reject(new F3DRendererError('UNSUPPORTED', 'Supply an output array for the selected color attachment'));
      return this._readTargetPixels(target, {x, y, width, height, output: buffer, flipY: true,
        face: activeCubeFace, colorIndex: textureIndex});
    }
    readRenderTargetPixels() { fail('ROUTE', 'Synchronous pixel readback requires the exact native backend'); }
    /** r186 compile(): returns the Set of the scene's materials synchronously, as
     * r186 does. Its GL programs are this route's asynchronously built
     * pipelines: preparation starts now (compileAsync) and a failure surfaces at
     * the next render()/compileAsync() call. Not a claim that pipelines exist on return. */
    compile(scene, camera, targetScene = null) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      if (!(scene instanceof THREE.Object3D)) fail('SOURCE', 'Expected a source Object3D root');
      const materials = new Set();
      scene.traverse(object => {
        if (!(object.isMesh || object.isPoints || object.isLine || object.isSprite)) return;
        const material = object.material;
        if (material) { if (Array.isArray(material)) for (const m of material) materials.add(m); else materials.add(material); }
      });
      this.compileAsync(scene, camera, targetScene).catch(error => { this._deferredError ??= error; });
      return materials;
    }
    /** PMREM's retained helper compiles an empty geometry before its texture
     * exists. Capture its actual shader now, without admitting a draw/upload;
     * the same device modules are reused when its conversion planes render. */
    _compilePMREM(object) {
      if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
      const profile = {toneMapping: THREE.NoToneMapping, outputColorSpace: THREE.LinearSRGBColorSpace,
        logarithmicDepthBuffer: this.logarithmicDepthBuffer === true,
        reversedDepthBuffer: this.reversedDepthBuffer === true, renderer: this};
      const support = createThreeProgramSupport({three: THREE, state: () => profile, maxPrograms: 1});
      let program;
      try { program = support.compile(object.material, object).program; }
      finally { support.dispose(); }
      const signal = this._targetLifetime.signal;
      let rejectStopped;
      const stopped = new Promise((_, reject) => { rejectStopped = reject; });
      const abort = () => rejectStopped(signal.reason);
      signal.addEventListener('abort', abort, {once: true});
      const work = (this._preparing ?? Promise.resolve()).catch(() => {}).then(async () => {
        await this.init();
        if (this._disposed) fail('DISPOSED', 'Renderer is disposed');
        const vertex = gpuProgramModule(this._device, {code: program.vertex, label: 'PMREM/warmup/vertex'});
        const fragment = gpuProgramModule(this._device, {code: program.fragment, label: 'PMREM/warmup/fragment'});
        await Promise.all([vertex.ready, fragment.ready]);
      });
      const run = this._preparing = Promise.race([work, stopped]);
      run.catch(error => { this._deferredError ??= error; });
      run.finally(() => {
        signal.removeEventListener('abort', abort);
        if (this._preparing === run) this._preparing = null;
      }).catch(() => {});
    }
    getCurrentViewport(target) {
      if (this._renderTarget) return target.copy(this._renderTarget.viewport);
      target.copy(this._viewport).multiplyScalar(this._pixelRatio);
      return this._viewportRound === Math.floor ? target.floor() : target.round();
    }
  }
  for (const name of ['extensions', 'properties', 'renderLists'])
    Object.defineProperty(WebGLRenderer.prototype, name, glOnly(name));
  // WebGLState: only facts true of THIS renderer are served. Reversed depth
  // reports the active owned depth mode. setMask(true) is what
  // CubeCamera/Reflector/Water call before clearing depth. Preserve that request
  // in the private state too, where a retained MaskPass may hold its lock. Any
  // other GL state access (masks off, stencil, raw viewport) throws explicitly.
  const glState = (path, known) => new Proxy(known, {get(target, key) {
    if (typeof key === 'symbol' || Object.hasOwn(target, key)) return target[key];
    fail('UNSUPPORTED', `WebGLRenderer.state.${path}${String(key)} describes a GL context; this route has none`);
  }});
  const webglStates = new WeakMap();
  Object.defineProperty(WebGLRenderer.prototype, 'state', {configurable: true, get() {
    if (!webglStates.has(this)) {
      const depthState = glState('buffers.depth.', {
        getReversed: () => this.reversedDepthBuffer === true,
        setMask: mask => {
          if (mask !== true) fail('UNSUPPORTED', 'WebGLRenderer.state.buffers.depth.setMask(false) needs GL depth-mask state; this route has none');
          registerThreePassState(this, THREE).buffers.depth.setMask(true);
        },
      });
      webglStates.set(this, glState('', {buffers: glState('buffers.', {depth: depthState})}));
    }
    return webglStates.get(this);
  }});
  // Only capabilities that describe THIS renderer's behavior are served: the
  // sampler anisotropy ceiling it applies (WebGPU clamps maxAnisotropy to 16, as
  // r186's WebGPU backend reports) and the depth/precision modes it admits.
  // GL-context limits (texture units, uniform vectors, ...) throw explicitly.
  Object.defineProperty(WebGLRenderer.prototype, 'capabilities', {configurable: true, get() {
    const known = {getMaxAnisotropy: () => 16, logarithmicDepthBuffer: this.logarithmicDepthBuffer === true, reversedDepthBuffer: this.reversedDepthBuffer === true, precision: 'highp',
      getMaxPrecision: () => 'highp', isWebGL2: true};
    return new Proxy(known, {get(target, key) {
      if (typeof key === 'symbol' || Object.hasOwn(target, key)) return target[key];
      fail('UNSUPPORTED', `WebGLRenderer.capabilities.${String(key)} describes a GL context; this route has none`);
    }});
  }});
  if (exactBackend) {
    SOURCE_RENDERER_CONSTRUCTORS.set(WebGLRenderer, exactBackend);
    Object.defineProperty(WebGLRenderer, Symbol.hasInstance, {value(value) {
      return ordinaryHasInstance.call(this, value) ||
        this === WebGLRenderer && ordinaryHasInstance.call(exactBackend, value);
    }});
  }
  return WebGLRenderer;
}

/** The native WebGPU route retains the pinned PMREM construction/filtering
 * helper and supplies this renderer for every generated draw. The helper does
 * not construct a source renderer or backend. Its real CubeUV targets can be
 * sampled by native node materials and backgrounds through the target owner.
 *
 * Once the WebGL-authored renderer is initialized, texture-input calls run the
 * retained source conversion and GGX helper against its existing target owner.
 * They return real CubeUV targets, including an explicitly reused destination;
 * source draws and ordinary input bytes are captured before this call returns.
 * Private reads survive later input disposal and share acknowledged upload
 * history with subsequent ordinary maps and panorama/cube backgrounds.
 *
 * Texture-input calls before initialization retain their earlier descriptors.
 * fromScene captures rigid scenes (including CPU instances and source shader
 * uniforms), runs all six source views and sigma pre-blur, and returns a real
 * target. Untextured scenes can be accepted before device initialization;
 * ordinary material maps use the initialized shared texture owner. Captured
 * geometry keeps WebGL upload
 * history; transferring it to/from an ordinary scene owner requires disposal.
 * Shader warmup retains source material construction and validates WGSL modules
 * shared with later conversion draws; it needs neither geometry nor an input
 * texture and does not submit a render. The legacy delayed bake paths do not
 * claim source PMREM pixel equivalence. Other renderers get the upstream class.
 */
export function createPMREMGeneratorClass(THREE, {exactBackend = null} = {}) {
  const nativeGenerator = renderer => {
    const generator = new THREE.PMREMGenerator(renderer), source = THREE.PMREMGenerator.prototype;
    const capture = (method, args, target, scene) => {
      const previous = PMREM_CAPTURES.get(renderer);
      PMREM_CAPTURES.set(renderer, {generator, target, scene});
      try { return source[method].apply(generator, args); }
      finally {
        if (previous) PMREM_CAPTURES.set(renderer, previous); else PMREM_CAPTURES.delete(renderer);
      }
    };
    const releaseWhenReady = release => {
      const retire = () => {
        if (renderer._gpuWaiters > 0) (renderer._pmremIdleReleases ??= []).push(release);
        else release();
      };
      if (!renderer._drain && !renderer._preparing) { retire(); return; }
      renderer.waitForGPU().then(retire, retire).catch(error => { renderer._deferredError ??= error; });
    };
    const retireRoot = root => {
      if (!renderer._shaderEncodedOutput) return;
      const executions = PMREM_EXECUTIONS.get(generator);
      for (const [destination, execution] of executions?.get(root) ?? []) {
        destination._dispatcher?.retire(execution); destination._wanted.delete(execution);
      }
      executions?.delete(root); renderer._passSnapshots.retire(root);
    };
    const retire = (method, all) => {
      // r186 replaces these fields on a size change. Capture their resource
      // identities now: cleanup of the live generator after the queue drains
      // would otherwise dispose the next generation's targets and materials.
      const roots = all ? new Set([...generator._lodMeshes, ...(PMREM_EXECUTIONS.get(generator)?.keys() ?? [])])
        : generator._lodMeshes.slice();
      const retired = Object.assign(Object.create(source), {
        _blurMaterial: generator._blurMaterial, _ggxMaterial: generator._ggxMaterial,
        _pingPongRenderTarget: generator._pingPongRenderTarget,
        _lodMeshes: generator._lodMeshes.map(mesh => ({geometry: mesh.geometry})),
      });
      if (all) Object.assign(retired, {
        _cubemapMaterial: generator._cubemapMaterial, _equirectMaterial: generator._equirectMaterial,
        _backgroundBox: generator._backgroundBox && {
          geometry: generator._backgroundBox.geometry, material: generator._backgroundBox.material,
        },
      });
      const release = () => {
        for (const root of roots) retireRoot(root);
        source[method].call(retired);
      };
      // Submitted GPU work already owns its resources. Deferred preparation and
      // submission still need the source objects to remain valid. Both rejected
      // drains and successful drains must release the retired private resources;
      // the returned public output target is deliberately absent from this view.
      releaseWhenReady(release);
    };
    Object.defineProperties(generator, {
      _dispose: {configurable: true, writable: true, value() { retire('_dispose', false); }},
      dispose: {configurable: true, writable: true, value() { retire('dispose', true); }},
      _sceneToCubeUV: {configurable: true, writable: true, value(...args) {
        // Only outstanding native node draws can still read the live color.
        // Reuse r186's box once submitted, including its object and UUID history.
        if (!renderer._shaderEncodedOutput && generator._backgroundBox &&
            renderer._pending.some(request => request.scene === generator._backgroundBox)) {
          const previous = generator._backgroundBox; generator._backgroundBox = null;
          releaseWhenReady(() => { retireRoot(previous); previous.geometry.dispose(); previous.material.dispose(); });
        }
        if (renderer._shaderEncodedOutput && !renderer.reversedDepthBuffer) {
          // This output is newly allocated. WebGL initializes its normal depth
          // storage to one; WebGPU initializes to zero. The source helper loads
          // depth with autoClear=false (and explicitly clears reversed depth).
          const target = renderer.getRenderTarget(), face = renderer.getActiveCubeFace(), mip = renderer.getActiveMipmapLevel(),
            depth = renderer.getClearDepth();
          try { renderer.setClearDepth(1); renderer.setRenderTarget(args[3]); renderer.clearDepth(); }
          finally { renderer.setClearDepth(depth); renderer.setRenderTarget(target, face, mip); }
        }
        if (renderer._shaderEncodedOutput) return source._sceneToCubeUV.apply(generator, args);
        return capture('_sceneToCubeUV', args, args[3], args[0]);
      }},
    });
    if (renderer._shaderEncodedOutput) {
      // Keep r186's material/empty-mesh construction. Only the GPU compilation
      // boundary changes; no source renderer, draw or texture owner is created.
      generator._compileMaterial = material => source._compileMaterial.call({
        _renderer: {compile: object => renderer._compilePMREM(object)},
      }, material);
    } else {
      for (const method of ['_textureToCubeUV', '_blur', '_applyPMREM']) {
        Object.defineProperty(generator, method, {configurable: true, writable: true, value(...args) {
          return capture(method, args, method === '_textureToCubeUV' ? args[1] : args[0]);
        }});
      }
    }
    return generator;
  };
  class PMREMGenerator {
    constructor(renderer) {
      if (!renderer?.isF3DRenderer) {
        if (exactBackend) return new exactBackend(renderer);
        fail('ROUTE', 'This PMREMGenerator serves the new-backend renderer route');
      }
      if (renderer.isWebGPURenderer === true && renderer._shaderEncodedOutput !== true &&
          typeof THREE.WGSLNodeBuilder === 'function' && typeof THREE.PMREMGenerator === 'function')
        return nativeGenerator(renderer);
      this._renderer = renderer;
      this._generator = nativeGenerator(renderer);
    }
    fromScene(scene, sigma = 0, near = 0.1, far = 100, options = {}) {
      if (!(scene instanceof THREE.Object3D)) fail('SOURCE', 'Expected a source Object3D (r186 renders any root)');
      const renderer = this._renderer;
      {
        if (renderer.sortObjects && (renderer._opaqueSort || renderer._transparentSort))
          fail('UNSUPPORTED', 'PMREM scene capture requires no custom sorting');
        // One immutable scene generation serves the six source camera views.
        // Capture before the helper changes background/render state or queues a
        // draw, so unsupported mutable inputs fail at the public call boundary.
        const pendingSources = new Set();
        const capture = () => renderer._passSnapshots.capturePMREMScene(scene, threePassPerspective(THREE, 90, near, far), renderer._device ?? renderer._parameters.device,
          {cube: true, position: options.position === undefined ? new THREE.Vector3() : options.position, sortObjects: renderer.sortObjects,
            captureTexture: texture => renderer._capturePMREMTexture(texture, pendingSources)});
        // Rejecting a later map must not establish an earlier map's upload
        // history or redirect its future ordinary consumers to this owner.
        // Only synchronous capture is transactional; source filtering queues
        // its draws after acceptance, outside the resource transaction.
        const snapshot = renderer._device ? renderer._getSampledTextureInputs().captureDispatch(capture) : capture();
        if (pendingSources.size) {
          let sources = PMREM_SOURCES.get(renderer);
          if (!sources) PMREM_SOURCES.set(renderer, sources = new WeakSet());
          for (const source of pendingSources) sources.add(source);
        }
        const previous = PMREM_CAPTURES.get(renderer);
        PMREM_CAPTURES.set(renderer, {generator: this._generator, input: null, scene, snapshot});
        try { return this._generator.fromScene(scene, sigma, near, far, options); }
        finally {
          if (previous) PMREM_CAPTURES.set(renderer, previous); else PMREM_CAPTURES.delete(renderer);
          snapshot.release();
        }
      }
    }
    async fromSceneAsync(...args) { return this.fromScene(...args); }
    fromEquirectangular(equirectangular, renderTarget = null) {
      // Preserve the existing pre-initialization admission. A generator made
      // before init can use real targets on every later initialized call.
      if (!this._renderer._initialized) {
        if (renderTarget !== null) fail('UNSUPPORTED', 'Explicit PMREM targets require an initialized renderer');
        const texture = equirectangular.clone();
        texture.mapping = THREE.EquirectangularReflectionMapping; texture.needsUpdate = true;
        return {isRenderTarget: true, texture, dispose() { texture.dispose(); }};
      }
      return this._fromTexture('fromEquirectangular', equirectangular, renderTarget);
    }
    async fromEquirectangularAsync(...args) { return this.fromEquirectangular(...args); }
    /** Initialized calls capture the retained source conversion/filter passes.
     * Earlier calls preserve the delayed scene-environment descriptor. */
    fromCubemap(cubemap, renderTarget = null) {
      if (!this._renderer._initialized) {
        if (renderTarget !== null) fail('UNSUPPORTED', 'Explicit PMREM targets require an initialized renderer');
        if (!cubemap?.isCubeTexture) fail('SOURCE', 'Expected a source CubeTexture');
        const texture = new THREE.Texture();
        texture.name = 'PMREM.cubeUv'; texture.mapping = THREE.CubeUVReflectionMapping;
        texture.colorSpace = THREE.LinearSRGBColorSpace;
        texture.isF3DPMREMSource = true; texture.f3dPMREMSource = cubemap;
        return {isRenderTarget: true, texture, dispose() { texture.dispose(); }};
      }
      return this._fromTexture('fromCubemap', cubemap, renderTarget);
    }
    async fromCubemapAsync(...args) { return this.fromCubemap(...args); }
    compileCubemapShader() { return this._generator.compileCubemapShader(); }
    compileEquirectangularShader() { return this._generator.compileEquirectangularShader(); }
    _fromTexture(method, texture, target) {
      const renderer = this._renderer, previous = PMREM_CAPTURES.get(renderer);
      let input = null;
      if (!texture?.isRenderTargetTexture) {
        input = renderer._capturePMREMTexture(texture); texture = input.texture;
      }
      PMREM_CAPTURES.set(renderer, {generator: this._generator, input});
      try { return this._generator[method](texture, target); }
      finally {
        if (previous) PMREM_CAPTURES.set(renderer, previous); else PMREM_CAPTURES.delete(renderer);
        if (input) renderer.waitForGPU().then(input.release, input.release).catch(error => { renderer._deferredError ??= error; });
      }
    }
    dispose() { this._generator.dispose(); }
  }
  return PMREMGenerator;
}
