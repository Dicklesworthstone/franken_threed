/** Owned WebGPU canvas attachments for the explicit rendering paths.
 * No frame loop, camera mutation, device ownership, or retained renderer.
 * withFrame() lends views, its second-argument presentation texture and third-
 * argument depth texture only for synchronous, immediately submitted work.
 * Lazy texture arguments are accessors revoked when the callback exits;
 * borrowing depth does not present color.
 * Canvas textures are reacquired on every use, never retained across host turns.
 * Optional frameHistory retains owned attachments for one non-null frameToken;
 * a new token starts a fresh buffer. Direct conversions use the lifetime of
 * the current canvas texture instead.
 * Straight-alpha presentation keeps encoded drawing-buffer texels separate
 * from the premultiplied page image, including framebuffer-copy sources.
 */
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

export const DISPLAY_CANVAS_PIXELS = 6144 * 3456;

export class GpuCanvasError extends Error {
  constructor(code, message) {
    super(`GPU_CANVAS_${code}: ${message}`);
    this.name = 'GpuCanvasError';
    this.code = `GPU_CANVAS_${code}`;
  }
}
const fail = (code, message) => { throw new GpuCanvasError(code, message); };
// Deferred draws in one animation callback can span browser turns.
// Only the owned drawing buffer survives a turn. The last display request
// acquires and presents a fresh canvas texture for the completed image.
export class GpuCanvasFrame {
  pending = 0;
  present = null;
  static capture(session) {
    const frameToken = new GpuCanvasFrame();
    // The borrow itself imports the current color into the session's owned
    // image. Neither the token nor the callback keeps a swapchain texture.
    frameToken.importCanvas = true;
    try { session.withFramebufferTexture(() => {}, {frameToken}); }
    finally { frameToken.importCanvas = false; }
    return frameToken;
  }
  flush() {
    const present = this.present;
    this.present = null;
    present?.();
  }
}
const owners = new WeakMap();
// Only an uninterrupted scene draw may defer a fresh WebGL buffer's clear.
// The lazy texture accessor identifies this borrow, the owned view identifies
// its first submitted pass. Neither table contains a swapchain image.
const firstDraws = new WeakSet(), pendingClears = new WeakMap();
export function deferCanvasClear(texture) {
  if (typeof texture === 'function') firstDraws.add(texture);
}
export function submitCanvasDraw(queue, command, descriptor) {
  const color = descriptor.colorAttachments[0];
  const commit = pendingClears.get(color?.view)?.(color, descriptor.depthStencilAttachment);
  queue.submit([command]);
  commit?.();
}
const RENDER_ATTACHMENT = 16;
const COPY_SRC = 1;
const COPY_DST = 2;
const TEXTURE_BINDING = 4;

function canvasContext(canvas, owner) {
  const context = canvas.getContext('webgpu');
  if (!context || typeof context.configure !== 'function' || typeof context.unconfigure !== 'function' ||
      typeof context.getCurrentTexture !== 'function') fail('CONTEXT', 'The canvas cannot provide a WebGPU context');
  owner?.mark?.(canvas);
  return context;
}

// A public context can be requested before the first render to a new canvas.
// Reserve the same exclusive owner as a full target, without acquiring a
// presentation texture. Only that renderer can subsequently adopt the lease.
export function getGpuCanvasContext(canvas, owner, configuration) {
  const existing = owners.get(canvas);
  if (!owner || existing && existing.owner !== owner)
    fail('OWNERSHIP', 'The canvas already belongs to a different renderer');
  if (existing) {
    if (!existing.context) fail('REENTRANT', 'Canvas context acquisition is already in progress');
    return existing.context;
  }
  const token = {owner, pending: true};
  owners.set(canvas, token);
  try {
    const context = canvasContext(canvas, owner);
    const options = configuration();
    if (token.retired) fail('DISPOSED', 'Canvas retired during context acquisition');
    context.configure(options);
    if (token.retired) {
      context.unconfigure();
      fail('DISPOSED', 'Canvas retired during configuration');
    }
    token.context = context;
    token.configuration = options;
    return context;
  } catch (error) {
    if (owners.get(canvas) === token) owners.delete(canvas);
    throw error;
  }
}

export function releaseGpuCanvasContext(canvas, owner) {
  const token = owners.get(canvas);
  if (token?.pending && token.owner === owner) {
    // A user-supplied canvas may retire itself during getContext/configure.
    // Keep its reservation until that call returns, preventing a second owner.
    if (!token.context) { token.retired = true; return; }
    token.pending = false;
    token.configuration = null;
    const context = token.context;
    token.context = null;
    try { context.unconfigure(); }
    finally { owners.delete(canvas); }
  }
}

// Owned GL drawing buffers can keep row zero at the bottom through rasterization.
// Convert to the page's top-down order only at the existing presentation boundary.
const presentationShader = (glRows, premultiply) => `
@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let positions = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(positions[index], 0, 1);
}
@fragment fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let color = textureLoad(source, ${glRows ? 'vec2i(i32(position.x), i32(textureDimensions(source).y) - 1 - i32(position.y))' : 'vec2i(position.xy)'}, 0);
  return ${premultiply ? 'vec4f(color.rgb * color.a, color.a)' : 'color'};
}`;

export function createGpuCanvasTarget(device, canvas, options = {}) {
  if (!options || typeof options !== 'object' || Array.isArray(options))
    fail('OPTIONS', 'Expected canvas options');
  for (const key of Object.keys(options))
    if (!['format', 'depthFormat', 'sampleCount', 'alphaMode', 'maxBytes', 'displaySized', 'width', 'height', 'srgbView', 'toneMappingMode', 'colorSpace', 'preserveDrawingBuffer', 'frameHistory', 'premultiplyPresentation', 'glHistoryRows', 'contextOwner'].includes(key))
      fail('OPTIONS', `Unknown canvas option: ${key}`);
  const {
    format: canvasFormat = 'bgra8unorm', depthFormat = 'depth24plus', sampleCount = 1,
    alphaMode = 'opaque', maxBytes: requestedBytes, displaySized = false,
    width: initialWidth = canvas?.width, height: initialHeight = canvas?.height,
    srgbView = canvasFormat !== 'rgba16float', toneMappingMode = 'standard', preserveDrawingBuffer = false, frameHistory = false,
    premultiplyPresentation = false, glHistoryRows = false, colorSpace = 'srgb', contextOwner,
  } = options;
  if (typeof srgbView !== 'boolean') fail('OPTIONS', 'srgbView must be boolean');
  if (typeof preserveDrawingBuffer !== 'boolean') fail('OPTIONS', 'preserveDrawingBuffer must be boolean');
  if (typeof frameHistory !== 'boolean') fail('OPTIONS', 'frameHistory must be boolean');
  if (typeof glHistoryRows !== 'boolean' || glHistoryRows && (srgbView || !frameHistory))
    fail('OPTIONS', 'GL row order requires plain drawing-buffer history');
  if (typeof premultiplyPresentation !== 'boolean') fail('OPTIONS', 'premultiplyPresentation must be boolean');
  if (!['rgba8unorm', 'bgra8unorm', 'rgba16float'].includes(canvasFormat) || canvasFormat === 'rgba16float' && srgbView)
    fail('FORMAT', 'Canvas format must be rgba8unorm, bgra8unorm or rgba16float without an sRGB view');
  if (!['standard', 'extended'].includes(toneMappingMode))
    fail('FORMAT', 'Canvas tone mapping must be standard or extended');
  if (!['srgb', 'display-p3'].includes(colorSpace))
    fail('FORMAT', 'Canvas display color space must be srgb or display-p3');
  if (![null, 'depth24plus', 'depth32float', 'depth24plus-stencil8'].includes(depthFormat) || ![1, 4].includes(sampleCount))
    fail('FORMAT', 'Expected optional depth24plus/depth32float/depth24plus-stencil8 and one or four samples');
  // 'premultiplied' composites the canvas over the page. The explicit renderer
  // blends color with (src-alpha, one-minus-src-alpha) and alpha with (one,
  // one-minus-src-alpha), so content over a zero-alpha clear is premultiplied in
  // linear space before the sRGB view encodes it -- the same order as the source
  // WebGPU output pass. Callers must clear with premultiplied colors.
  if (!['opaque', 'premultiplied'].includes(alphaMode)) fail('ALPHA', 'Canvas alpha mode must be opaque or premultiplied');
  if (premultiplyPresentation && (srgbView || canvasFormat === 'rgba16float' || alphaMode !== 'premultiplied'))
    fail('ALPHA', 'Straight-alpha presentation requires a plain 8-bit view and premultiplied canvas');
  if (typeof displaySized !== 'boolean') fail('OPTIONS', 'displaySized must be boolean');
  const maxBytes = requestedBytes === undefined ? 128 * 1024 * 1024 : requestedBytes;
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 0) fail('BUDGET', 'Invalid attachment budget');
  const reserved = owners.get(canvas);
  if (!canvas || typeof canvas.getContext !== 'function' ||
      reserved && (!reserved.configuration || reserved.owner !== contextOwner || reserved.configuration.device !== device))
    fail('OWNERSHIP', 'Supply an exclusively owned canvas without another live canvas target');
  if (!device || typeof device.createTexture !== 'function' ||
      typeof device.pushErrorScope !== 'function' || typeof device.popErrorScope !== 'function' ||
      typeof device.queue?.onSubmittedWorkDone !== 'function') fail('DEVICE', 'Expected a WebGPU device');
  if ((preserveDrawingBuffer || frameHistory || premultiplyPresentation) && (typeof device.createCommandEncoder !== 'function' || typeof device.queue.submit !== 'function'))
    fail('DEVICE', 'Drawing-buffer history requires native encoded copies');
  if ((premultiplyPresentation || glHistoryRows) && ['createShaderModule', 'createRenderPipeline', 'createBindGroup'].some(name => typeof device[name] !== 'function'))
    fail('DEVICE', 'Drawing-buffer conversion requires native render pipelines');
  const limit = device.limits?.maxTextureDimension2D;
  if (!Number.isSafeInteger(limit) || limit < 1) fail('DEVICE', 'Missing device texture-dimension limit');
  const dimension = value => {
    if (!Number.isSafeInteger(value) || value < 0 || value > limit)
      fail('SIZE', 'Drawing-buffer dimensions must be nonnegative integers within device limits');
    return value;
  };
  dimension(initialWidth); dimension(initialHeight);
  // srgbView:false lends the plain 8-bit view; the renderer must then encode
  // sRGB itself (shader-side transfer, WebGL-style encoded blending).
  const format = srgbView ? `${canvasFormat}-srgb` : canvasFormat;
  const colorBytes = canvasFormat === 'rgba16float' ? 8 : 4;
  const rendererOptions = Object.freeze({format, depthFormat, sampleCount});
  let context, configuration, configured = false, current = null, width = 0, height = 0;
  let disposed = false, terminal = null, busy = false, version = 0, frames = 0;
  let validation = Promise.resolve(), rejectStopped, releaseDeviceLoss = null;
  let presentationPipeline;
  // Reflecting vertices before MSAA mirrors the subpixel sample pattern.
  // Rasterize encoded WebGL draws bottom-up and reflect the resolved image,
  // including outside setAnimationLoop. Single-sample draws can use the canvas.
  const directConversion = premultiplyPresentation || glHistoryRows && sampleCount > 1;
  // The Three.js canvas can fill a high-DPI display. Like forward HDR, allow
  // one replacement while the previous image retires. Keep explicit budgets
  // strict and count lazy history only once it is actually allocated.
  // Count combined depth/stencil at eight bytes, as the offscreen owner
  // does. Swapchain and driver allocations fall outside this budget.
  const display = displaySized && requestedBytes === undefined;
  const depthBytes = depthFormat === 'depth24plus-stencil8' ? 8 : depthFormat ? 4 : 0;
  const sampleBytes = sampleCount * (depthBytes + (sampleCount > 1 ? colorBytes : 0));
  const outputHistory = !!contextOwner && !frameHistory && sampleCount === 1;
  const fullBytes = sampleBytes + (preserveDrawingBuffer || frameHistory || directConversion || outputHistory ? colorBytes : 0);
  const peakBytes = display ? 2 * Math.max(maxBytes, DISPLAY_CANVAS_PIXELS * fullBytes) : maxBytes;
  const fitsSurface = (pixels, cost) => cost <= maxBytes || display && pixels <= DISPLAY_CANVAS_PIXELS;
  // getCurrentTexture returns the same object until browser presentation or
  // replacement. Weak keys identify direct drawing-buffer lifetimes without
  // retaining a swapchain texture or view across host turns.
  const presentationTokens = new WeakMap();
  const retired = new Set(), token = {owner: contextOwner};
  const stopped = new Promise((_, reject) => { rejectStopped = reject; });
  stopped.catch(() => {});
  const bytes = () => (current?.bytes ?? 0) + [...retired].reduce((n, t) => n + t.bytes, 0);
  const destroy = t => { t?.color?.destroy(); t?.depth?.destroy(); t?.preserved?.destroy(); };
  function release() {
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    destroy(current); current = null;
    for (const t of retired) destroy(t);
    retired.clear();
    // A late loss/validation completion must not unconfigure a replacement owner.
    if (owners.get(canvas) === token) {
      // A renderer may change its attachment sample count without changing
      // the canvas configuration. Return only the context lease, never the
      // presentation texture or a view. Its owner releases it on teardown.
      if (disposed && !terminal && configured && contextOwner?.keepConfiguration) {
        token.pending = true;
        token.configuration = configuration;
        return;
      }
      if (configured) context.unconfigure();
      configured = false;
      owners.delete(canvas);
    }
  }
  function stop(error) {
    if (disposed || terminal) return;
    // Application setters may throw any JS value, including null.
    terminal = {error};
    release();
    rejectStopped(error);
  }
  function live() {
    if (disposed) fail('DISPOSED', 'Canvas target is disposed');
    if (terminal) throw terminal.error;
  }
  function exclusive(operation) {
    live();
    if (busy) fail('REENTRANT', 'Canvas ownership cannot change during a frame or resize');
    busy = true;
    try { return operation(); } finally { busy = false; }
  }
  function checked(operation) {
    try {
      const {value, checks} = scopedGpuOperation(device, operation,
        error => fail('GPU', error.message ?? 'Native canvas validation failed'), {throwOnPop: true});
      validation = Promise.all([validation, ...checks]).then(() => {});
      validation.catch(stop);
      return value;
    } catch (error) { stop(error); throw error; }
  }
  function allocatePreserved(allocation, w, h) {
    allocation.preserved = device.createTexture({size: [w, h], sampleCount: 1,
      format: canvasFormat, viewFormats: srgbView ? [format] : [],
      usage: RENDER_ATTACHMENT | COPY_SRC | TEXTURE_BINDING | (outputHistory ? COPY_DST : 0),
      label: 'f3d-canvas-preserved'});
    allocation.preservedView = allocation.preserved.createView({format});
  }
  function resize(w, h) {
    dimension(w); dimension(h);
    if (version && width === w && height === h && canvas.width === w && canvas.height === h) return target;
    const cost = w * h * (sampleBytes + (preserveDrawingBuffer ? colorBytes : 0));
    if (!Number.isSafeInteger(cost) || !fitsSurface(w * h, cost) || cost > peakBytes - bytes())
      fail('BUDGET', 'Resize exceeds the attachment budget including in-flight old targets');
    const next = {color: null, depth: null, depthView: null, colorView: null,
      preserved: null, preservedView: null, initialized: false, frameToken: null, bytes: cost, used: false};
    try {
      checked(() => {
        const descriptor = {size: [w, h], sampleCount, usage: RENDER_ATTACHMENT};
        if (w && h) {
          if (sampleCount > 1) {
            next.color = device.createTexture({...descriptor, format, label: 'f3d-canvas-msaa'});
            next.colorView = next.color.createView();
          }
          if (depthFormat) {
            next.depth = device.createTexture({...descriptor, usage: RENDER_ATTACHMENT | COPY_SRC,
              format: depthFormat, label: 'f3d-canvas-depth'});
            next.depthView = next.depth.createView();
          }
          if (preserveDrawingBuffer) allocatePreserved(next, w, h);
        }
      });
      // A supplied canvas can run application code from either setter.
      // Pop the device scopes before those writes, but keep resize exclusive.
      // A native CanvasTarget already wrote both dimensions and dispatched
      // resize. Repeating even an identical DOM write resets the canvas.
      if (!contextOwner && (version || !reserved) || canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h;
      }
    } catch (error) { destroy(next); stop(error); throw error; }
    const previous = current;
    current = next; width = w; height = h; version++;
    if (previous?.used) {
      retired.add(previous);
      // Fence only on structural resize, not in the ordinary frame hot path.
      let fence;
      try { fence = device.queue.onSubmittedWorkDone(); } catch (error) { stop(error); throw error; }
      previous.done = Promise.resolve(fence).then(() => {
        if (retired.delete(previous)) destroy(previous);
      });
      previous.done.catch(stop);
    } else destroy(previous);
    return target;
  }
  function withFrame(draw, {lazy = false, frameToken = null} = {}) {
    if (typeof draw !== 'function') fail('FRAME', 'Expected a synchronous draw function');
    if (typeof lazy !== 'boolean') fail('FRAME', 'Expected a boolean lazy acquisition flag');
    if (canvas.width !== width || canvas.height !== height)
      fail('SIZE_CHANGED', 'Canvas dimensions changed outside the target; call resize() first');
    if (!width || !height) return false;
    const nativeOutput = outputHistory && frameToken instanceof GpuCanvasFrame;
    const history = nativeOutput || preserveDrawingBuffer || frameHistory && frameToken !== null || directConversion;
    let presentation, canvasTexture, views = null, historyToken = frameToken, borrowing = true;
    const checkBorrow = () => {
      if (!borrowing) fail('FRAME_EXPIRED', 'Canvas frame accessors are valid only inside their synchronous draw callback');
      live();
    };
    const allocationBytes = () => {
      const extra = current.preserved ? 0 : width * height * colorBytes;
      if (!Number.isSafeInteger(extra) || !fitsSurface(width * height, current.bytes + extra) || extra > peakBytes - bytes())
        fail('BUDGET', 'Frame history exceeds the attachment budget including in-flight old targets');
      return extra;
    };
    let pendingView;
    const initialized = () => {
      if (pendingView) pendingClears.delete(pendingView);
      pendingView = undefined;
      current.initialized = true; current.frameToken = historyToken;
    };
    const initialize = (defer = false) => {
      if (!history) {
        // Direct uses may modify shared depth/MSAA attachments. A later history
        // borrow must not combine that state with an older owned color image.
        current.initialized = false; current.frameToken = null;
        return;
      }
      if (current.initialized && (preserveDrawingBuffer || current.frameToken === historyToken)) return;
      const extra = allocationBytes();
      // A fresh WebGL drawing buffer begins with transparent black, depth one
      // and stencil zero, independently of clear masks. A depth-only borrower
      // also needs these initialized contents, without acquiring presentation.
      // A callback token can span several browser presentation turns; only the
      // first actual borrow for its token starts a new drawing buffer.
      checked(() => {
        if (!current.preserved) { allocatePreserved(current, width, height); current.bytes += extra; }
        if (defer) {
          pendingView = current.colorView ?? current.preservedView;
          pendingClears.set(pendingView, (color, depth) => {
            // Inspect actual load ops after scissor and masked stencil clears
            // have been lowered. A load needs fresh defaults before submit.
            if (color.loadOp === 'clear' && color.storeOp === 'store' &&
                (!current.colorView || color.resolveTarget === current.preservedView) &&
                (!current.depthView || depth?.view === current.depthView &&
                  depth.depthLoadOp === 'clear' && depth.depthStoreOp === 'store' &&
                  (depthFormat !== 'depth24plus-stencil8' ||
                    depth.stencilLoadOp === 'clear' && depth.stencilStoreOp === 'store'))) return initialized;
            initialize();
          });
          return;
        }
        const encoder = device.createCommandEncoder({label: 'f3d-canvas-initialize'});
        if (nativeOutput && frameToken.importCanvas) {
          encoder.copyTextureToTexture({texture: context.getCurrentTexture()}, {texture: current.preserved}, [width, height, 1]);
          device.queue.submit([encoder.finish()]);
          initialized();
          return;
        }
        // Native output quads retain their own depth/stencil history.
        const depth = !nativeOutput && current.depthView ? {view: current.depthView, depthLoadOp: 'clear',
          depthStoreOp: 'store', depthClearValue: 1,
          ...(depthFormat === 'depth24plus-stencil8'
            ? {stencilLoadOp: 'clear', stencilStoreOp: 'store', stencilClearValue: 0} : {})} : undefined;
        const pass = encoder.beginRenderPass({colorAttachments: [{view: current.colorView ?? current.preservedView,
          ...(current.colorView ? {resolveTarget: current.preservedView} : {}),
          clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store'}],
          ...(depth ? {depthStencilAttachment: depth} : {})});
        pass.end(); device.queue.submit([encoder.finish()]); initialized();
      });
    };
    const acquire = (needView = true) => {
      checkBorrow();
      if (!needView && presentation) {
        if (pendingView) initialize();
        return;
      }
      if (directConversion && !preserveDrawingBuffer && frameToken === null && !views) {
        allocationBytes(); // A refused allocation must not acquire a page image.
        canvasTexture = checked(() => context.getCurrentTexture());
        historyToken = presentationTokens.get(canvasTexture) ?? {};
      }
      if (!views) initialize(needView && glHistoryRows && !preserveDrawingBuffer &&
        frameToken !== null && firstDraws.has(texture));
      views ??= checked(() => {
        if (history) {
          presentation = current.preserved;
          return {colorView: current.colorView ?? current.preservedView, depthView: current.depthView,
            resolveTarget: current.colorView ? current.preservedView : undefined};
        }
        // A texture-only borrower (HDR output) creates its own view in the
        // selected transfer format. Share the acquisition within this borrow.
        presentation ??= context.getCurrentTexture();
        if (!needView) return null;
        const view = presentation.createView({format});
        return {colorView: current.colorView ?? view, depthView: current.depthView, resolveTarget: current.colorView ? view : undefined};
      });
      // A caller can submit before throwing: never retire this target as unused.
      current.used = true;
      return views;
    };
    const texture = () => { acquire(false); return presentation; };
    // Lazy attachments acquire the presentation texture only when a renderer
    // first reads a view. A draw that throws before that point (for example an
    // explicit preparation boundary) presents nothing, so the canvas keeps its
    // last presented image instead of compositing an empty swapchain texture.
    let attachments;
    if (lazy) {
      attachments = {get colorView() { return acquire().colorView; }};
      if (current.depthView) Object.defineProperty(attachments, 'depthView', {enumerable: true, get: () => acquire().depthView});
      if (current.colorView) Object.defineProperty(attachments, 'resolveTarget', {enumerable: true, get: () => acquire().resolveTarget});
      Object.freeze(attachments);
    } else {
      const v = acquire();
      attachments = Object.freeze({colorView: v.colorView,
        ...(v.depthView ? {depthView: v.depthView} : {}),
        ...(v.resolveTarget ? {resolveTarget: v.resolveTarget} : {})});
    }
    const depth = () => {
      checkBorrow();
      // A direct depth-only borrow has no presentation lifetime to observe.
      // As on the direct canvas path, it never acquires a color image. Public
      // framebuffer copies use a full borrow and therefore resolve its epoch.
      if (!directConversion || preserveDrawingBuffer || frameToken !== null) initialize();
      current.used = true; return current.depth;
    };
    try {
      let result;
      try {
        result = draw(attachments, lazy ? texture : presentation, lazy ? depth : current.depth);
      } finally {
        // A later frame also holds the owner's busy flag. Revoke this call's
        // accessors before inspecting a caller-owned thenable or presenting.
        borrowing = false;
      }
      if (result && typeof result.then === 'function') {
        Promise.resolve(result).catch(() => {});
        fail('ASYNC_FRAME', 'Frame views must be consumed and submitted synchronously; returned work is not cancelled');
      }
    } finally {
      // A refused draw or a throwing submit never supplied the promised clear.
      if (pendingView) {
        pendingClears.delete(pendingView);
        if (!terminal) initialize();
      }
      // Keep color/depth/MSAA storage owned across presentation boundaries.
      // The swapchain remains a same-turn borrow. Straight-alpha output applies
      // only the compositor conversion here, after source blending/quantization;
      // its owned drawing buffer and framebuffer copies remain unmodified.
      // Issued partial draws remain visible if a later source callback throws.
      if (views && history && current?.preserved && !terminal && !(nativeOutput && frameToken.importCanvas)) {
        if (frameToken instanceof GpuCanvasFrame && frameToken.pending > 0) {
          const image = current;
          frameToken.present = () => {
            if (current === image) exclusive(() => present(null, frameToken));
          };
        } else present(canvasTexture, historyToken);
      }
    }
    if (!presentation) return false;
    frames++;
    return true;
  }
  function present(canvasTexture, historyToken) {
    checked(() => {
      const target = canvasTexture ?? context.getCurrentTexture(), encoder = device.createCommandEncoder({label: 'f3d-canvas-present'});
      // The native canvas exposes RENDER_ATTACHMENT | COPY_SRC. Use a
      // same-format load and store of the already encoded color, keeping
      // that observable configuration and avoiding a second sRGB transfer.
      if (premultiplyPresentation || glHistoryRows || !(configuration.usage & COPY_DST)) {
        const label = premultiplyPresentation ? 'f3d-canvas-premultiply' :
          glHistoryRows ? 'f3d-canvas-gl-rows' : 'f3d-canvas-output';
        if (!presentationPipeline) {
          const module = device.createShaderModule({code: presentationShader(glHistoryRows, premultiplyPresentation), label});
          presentationPipeline = device.createRenderPipeline({label, layout: 'auto',
            vertex: {module, entryPoint: 'vertex'}, fragment: {module, entryPoint: 'fragment', targets: [{format: canvasFormat}]},
            primitive: {topology: 'triangle-list'}});
        }
        current.presentationGroup ??= device.createBindGroup({layout: presentationPipeline.getBindGroupLayout(0),
          entries: [{binding: 0, resource: srgbView ? current.preserved.createView({format: canvasFormat}) : current.preservedView}]});
        const pass = encoder.beginRenderPass({label, colorAttachments: [{
          view: target.createView({format: canvasFormat}), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0]}]});
        pass.setPipeline(presentationPipeline); pass.setBindGroup(0, current.presentationGroup); pass.draw(3); pass.end();
        if (directConversion) presentationTokens.set(target, historyToken);
      } else encoder.copyTextureToTexture({texture: current.preserved}, {texture: target}, [width, height, 1]);
      device.queue.submit([encoder.finish()]);
    });
  }
  const target = Object.freeze({
    device, canvas, rendererOptions, format, canvasFormat, depthFormat, sampleCount,
    resize(w, h) { return exclusive(() => resize(w, h)); },
    withFrame(draw, options) { return exclusive(() => withFrame(draw, options)); },
    get alphaMode() { return alphaMode; },
    get width() { return width; }, get height() { return height; },
    get suspended() { return !width || !height; },
    get disposed() { return disposed; }, get failed() { return terminal !== null; },
    get diagnostics() { return Object.freeze({version, frames, attachmentBytes: bytes(), retiredTargets: retired.size}); },
    async whenIdle(fence) {
      live();
      if (busy) fail('REENTRANT', 'Cannot wait during a frame or resize');
      try {
        const done = current?.used
          ? (fence?.device === device ? fence.done : device.queue.onSubmittedWorkDone())
          : undefined;
        await waitForGpuWork(Promise.all([validation, ...[...retired].map(t => t.done), done]), stopped);
        live(); return target;
      } catch (error) { stop(error); throw error; }
    },
    dispose() {
      if (busy) fail('REENTRANT', 'Cannot dispose during a frame or resize');
      if (disposed) return;
      disposed = true;
      release();
      rejectStopped(new GpuCanvasError('DISPOSED', 'Canvas target is disposed'));
    },
  });
  owners.set(canvas, token);
  try {
    context = reserved?.context ?? canvasContext(canvas, contextOwner);
    const prior = reserved?.configuration;
    const usage = RENDER_ATTACHMENT | COPY_SRC | (contextOwner ? 0 : TEXTURE_BINDING) |
      (preserveDrawingBuffer || frameHistory ? COPY_DST : 0);
    // Guard native operations just like subsequent resizes and submissions.
    exclusive(() => {
      configured = true;
      configuration = {device, format: canvasFormat, usage,
        alphaMode, colorSpace, viewFormats: srgbView ? [format] : [], toneMapping: {mode: toneMappingMode}};
      if (!prior || prior.format !== canvasFormat || prior.alphaMode !== alphaMode || prior.usage !== usage ||
          prior.colorSpace !== colorSpace || prior.toneMapping.mode !== toneMappingMode || prior.viewFormats[0] !== (srgbView ? format : undefined))
        checked(() => context.configure(configuration));
      token.context = context;
      resize(initialWidth, initialHeight);
    });
    if (device.lost && typeof device.lost.then === 'function')
      releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
        info => stop(new GpuCanvasError('DEVICE_LOST', info?.message ?? 'Device lost')), stop);
    return target;
  } catch (error) { release(); throw error; }
}
