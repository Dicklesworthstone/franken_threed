/** Opaque whole-image HDR canvas composition, not per-material tone mapping.
 * The factory supplies a synchronous linear-sRGB renderer; this owner renders
 * into the selected linear texture format (optionally MSAA), then runs the existing output pass onto
 * the same-turn canvas texture. No readback, texture copy or frame loop.
 */
import {waitForGpuWork} from './gpu_device_loss.mjs';
import {DISPLAY_CANVAS_PIXELS} from './gpu_canvas.mjs';
import {createGpuCanvasRenderer} from './gpu_canvas_renderer.mjs';
import {createGpuRenderTarget, GpuRenderTargetError} from './gpu_render_target.mjs';
import {BLOOM_RECOMBINE_WGSL, createGpuAnimationBloom} from './animation_bloom.mjs';
import {ANIMATION_DITHER_MODES, animationOutputSettings, animationOutputColorMatrix, createGpuAnimationOutput} from './animation_output.mjs';
import {captureVisualCameraHistory, captureVisualView, createGpuVisualQualityPipeline, extractVisualCameraAndLightParams, resolveVisualView} from './gpu_visual_pipeline.mjs';
import {createGpuTextureVisualPipeline} from './gpu_texture_visual_pipeline.mjs';
import {selectThinMrtAttachmentPlan, GBUFFER_MOTION_SENTINEL, MRT_FLAG_FORWARD_INDIRECT} from './gpu_gbuffer.mjs';
import {createGpuAutoExposure} from './gpu_auto_exposure.mjs';
import {createGpuBokehDof, evaluateBokehDofActivation} from './gpu_bokeh_dof.mjs';
import {createGpuStudioCyclorama} from './studio_cyclorama.mjs';
import {resolveVisualPreset, resolveAgxLook, resolveVisualDofOption, resolveRenderScale, computeSubNativeMipLodBias} from './visual_preset.mjs';

export class GpuHdrCanvasError extends Error {
  constructor(code, message) {
    super(`GPU_HDR_${code}: ${message}`);
    this.name = 'GpuHdrCanvasError'; this.code = `GPU_HDR_${code}`;
  }
}
const fail = (code, message) => { throw new GpuHdrCanvasError(code, message); };
const capture = (value, allowed, label) => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('OPTIONS', `Expected ${label}`);
  const copy = {...value};
  for (const key of Object.keys(copy)) if (!allowed.includes(key)) fail('OPTIONS', `Unknown ${label} option: ${key}`);
  return copy;
};
const OUTPUT_KEYS = ['toneMapping', 'exposure'];
const DEFAULTS = Object.freeze({toneMapping: 'aces-filmic', exposure: 1, inputAlpha: 'straight', outputAlpha: 'opaque'});

export async function createGpuHdrCanvasRenderer(canvas, createRenderer, options = {}) {
  const all = capture(options, ['device', 'gpu', 'powerPreference', 'requiredFeatures', 'requiredLimits',
    'target', 'signal', 'renderTarget', 'output', 'outputColorSpace', 'outputColorMatrix', 'sourceOutput',
    'dither', 'agxLook', 'dof', 'studioGround', 'renderScale', 'shaderF16', 'motionBlur', 'hizCulling', 'visualPreset', 'visualPipeline', 'reversedDepthBuffer', 'logarithmicDepthBuffer',
    'logarithmicDepthMode', 'skyBackdrop', 'visualTimings', 'forwardExposure'], 'HDR canvas');
  if (typeof createRenderer !== 'function') fail('FACTORY', 'Expected a linear-scene renderer factory');
  const {renderTarget = {}, output = {}, outputColorSpace, outputColorMatrix: selectedMatrix,
    sourceOutput = false, agxLook, dof = null, studioGround = false, renderScale, shaderF16 = 'auto', motionBlur = false, hizCulling = true, visualPreset, visualPipeline: borrowedVisualPipeline = null,
    reversedDepthBuffer = false, logarithmicDepthBuffer = false, logarithmicDepthMode = 'webgpu',
    skyBackdrop = false, visualTimings = null, forwardExposure = false, ...rest} = all;
  if (typeof studioGround !== 'boolean')
    fail('OPTIONS', 'Expected boolean studioGround');
  if (typeof reversedDepthBuffer !== 'boolean')
    fail('OPTIONS', 'Expected boolean reversedDepthBuffer');
  if (typeof logarithmicDepthBuffer !== 'boolean')
    fail('OPTIONS', 'Expected boolean logarithmicDepthBuffer');
  if (logarithmicDepthMode !== 'webgpu' && logarithmicDepthMode !== 'webgl')
    fail('OPTIONS', 'Expected logarithmicDepthMode to be "webgpu" or "webgl"');
  if (typeof skyBackdrop !== 'boolean')
    fail('OPTIONS', 'Expected boolean skyBackdrop');
  const resolvedPreset = visualPreset !== undefined
    ? resolveVisualPreset(visualPreset)
    : borrowedVisualPipeline && !borrowedVisualPipeline.isParity
      ? resolveVisualPreset(borrowedVisualPipeline.preset)
      : null;
  const activePreset = resolvedPreset && !resolvedPreset.isParity ? resolvedPreset : null;
  const effectiveAgxLook = activePreset ? resolveAgxLook(agxLook, activePreset) : 'none';
  const effectiveDof = activePreset ? resolveVisualDofOption(dof, activePreset) : null;
  const effectiveDofActivation = effectiveDof
    ? evaluateBokehDofActivation({visualPreset: activePreset.name, ...effectiveDof})
    : null;
  const effectiveStudioGround = Boolean(activePreset && studioGround === true);
  let activeRenderScale = activePreset ? resolveRenderScale(renderScale, activePreset) : 1.0;
  const scaleHistogram = Object.create(null);
  const {dither = activePreset ? activePreset.output.dither : 'none', ...session} = rest;
  const outputColorMatrix = animationOutputColorMatrix(selectedMatrix);
  const requested = capture(renderTarget, ['format', 'depthFormat', 'sampleCount', 'maxBytes', 'label'], 'HDR target');
  const hdr = {format: 'rgba16float', depthFormat: 'depth24plus', sampleCount: 1, maxBytes: 256 * 1024 * 1024, ...requested};
  if (!['rgba8unorm', 'rgba16float', 'rgba32float'].includes(hdr.format))
    fail('OPTIONS', 'Expected a linear RGBA output buffer format');
  if (![null, 'depth24plus', 'depth32float', 'depth24plus-stencil8', 'depth32float-stencil8'].includes(hdr.depthFormat) || ![1, 4].includes(hdr.sampleCount))
    fail('OPTIONS', 'Expected optional depth24plus/depth32float/depth24plus-stencil8/depth32float-stencil8 and one or four scene samples');
  if (!Number.isSafeInteger(hdr.maxBytes) || hdr.maxBytes < 1 || (hdr.label !== undefined && typeof hdr.label !== 'string'))
    fail('OPTIONS', 'Invalid HDR target budget or label');
  // Four HDR color samples, a resolve and four depth samples already
  // exceed 256 MiB at 4K. Even 1x needs room for the old image while
  // resizing. Preserve any larger surface the default already admitted.
  // Explicit budgets remain strict peak limits.
  let maxPixels = Infinity;
  if (forwardExposure === true && !activePreset && requested.maxBytes === undefined && hdr.format === 'rgba16float') {
    const depthBytes = hdr.depthFormat === null ? 0 : hdr.depthFormat.endsWith('stencil8') ? 8 : 4;
    const bytesPerPixel = (hdr.sampleCount === 4 ? 5 : 1) * 8 + hdr.sampleCount * depthBytes;
    maxPixels = Math.max(DISPLAY_CANVAS_PIXELS, Math.floor(hdr.maxBytes / bytesPerPixel));
    hdr.maxBytes = 2 * maxPixels * bytesPerPixel;
  }
  function checkSurface(width, height) {
    if (maxPixels !== Infinity && width * height > maxPixels)
      throw new GpuRenderTargetError('BUDGET', 'Forward HDR canvas exceeds the single-surface pixel budget');
  }
  const target = capture(session.target ?? {}, ['format', 'depthFormat', 'sampleCount', 'alphaMode', 'srgbView',
    'maxBytes', 'width', 'height', 'toneMappingMode', 'colorSpace', 'contextOwner'], 'presentation target');
  if (outputColorSpace !== undefined && !['linear', 'srgb'].includes(outputColorSpace) || typeof sourceOutput !== 'boolean')
    fail('OPTIONS', 'Expected a linear/sRGB output transfer and boolean source-output selection');
  if (!ANIMATION_DITHER_MODES.includes(dither))
    fail('OPTIONS', `Unknown dither mode: ${dither}`);
  // A premultiplied canvas composites over the page. The linear scene target is
  // cleared/blended into premultiplied values (straight-alpha blending over a
  // premultiplied clear), so the output pass reads premultiplied input and
  // stores premultiplied output after the transfer function.
  const transparent = target.alphaMode === 'premultiplied';
  const contactSamples = forwardExposure === true && !activePreset && hdr.depthFormat && !logarithmicDepthBuffer ? hdr.sampleCount : 0;
  let contactActive = false, sensorGlare = false, studioSweep = false, daylightSky = false;
  if (target.alphaMode !== undefined && !['opaque', 'premultiplied'].includes(target.alphaMode))
    fail('OPTIONS', 'HDR canvas alpha mode must be opaque or premultiplied');
  const capturedOutput = capture(output, OUTPUT_KEYS, 'output');
  const effectiveOutput = activePreset && capturedOutput.toneMapping === undefined && activePreset.output.toneMappingOverride
    ? {toneMapping: activePreset.output.toneMappingOverride, ...capturedOutput}
    : capturedOutput;
  const initialDefaults = Object.freeze(animationOutputSettings(effectiveOutput, DEFAULTS));
  const defaultsFor = source => Object.freeze(transparent || source
    ? {...initialDefaults, inputAlpha: 'premultiplied', outputAlpha: 'premultiplied'} : initialDefaults);
  if ((target.depthFormat !== undefined && target.depthFormat !== null) ||
      (target.sampleCount !== undefined && target.sampleCount !== 1))
    fail('OPTIONS', 'Use renderTarget for scene depth/MSAA; the output pass is single-sample and depthless');
  session.target = {...target, depthFormat: null, sampleCount: 1};
  session.lazyAttachments = true;
  return createGpuCanvasRenderer(canvas, async (device, presentation, {signal, canvasVersion}) => {
    let offscreen = null, finalOutput = null, renderer = null;
    let activeVisualPipeline = null, ownsVisualPipeline = false, visualBloom = null, autoExposure = null;
    let bokehDof = null, bokehDofDepthKind = null, studioCyclorama = null, studioCycloramaKey = null;
    let hizCuller = null;
    const bloomWgsl = activePreset?.bloom.strength > 0 ? BLOOM_RECOMBINE_WGSL : null;
    let visualOut = null, visualView = null, dofOut = null, dofOutView = null;
    let visualFrameIndex = 0, lastVisualResult = null, mrtPlan = null, lastTransparentPostPass = false;
    let haloPasses = 0;
    let lastDofDispatched = false, lastStudioGroundDispatched = false;
    let convergedCache = null, lastIdleReused = false;
    let visualCameraState = {initialized: false};
    const rasterMatrices = activePreset?.taa?.enabled ? {
      projection: new Float64Array(16), world: new Float64Array(16), inverse: new Float64Array(16),
    } : null;
    let previousMeter = null, pendingMeter = null, exposureLocked = false;
    if (forwardExposure && !activePreset) {
      previousMeter = {initialized: false};
      pendingMeter = {initialized: false};
    }
    const retiredVisualTextures = new Set();
    let outputProfile = {outputColorSpace: outputColorSpace ?? (target.srgbView === false ? 'linear' : 'srgb'),
      outputColorMatrix, sourceOutput, dither};
    let defaults = defaultsFor(sourceOutput);
    let disposed = false, terminal = null, busy = false, preparing = false;
    let rejectStopped;
    const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
    const closed = () => disposed || terminal !== null;
    // Sample end-to-queue-completion latency, including encoding and backlog.
    // Reuse the scene fence when possible. Never wait for it in render().
    const fallbackAdapter = forwardExposure && device.adapterInfo?.isFallbackAdapter === true;
    let framesUntilProbe = 24, probePending = false, pressure = false, streak = 0;
    // After a recovery, watch three slow-streak windows. Repeatedly
    // losing the restored optics spaces out retries without requiring an
    // increasingly long *unbroken* run of fast frames.
    let probation = 0, cooldown = 0, retryDelay = 0;
    let forwardBudget = 'standard', budgetSamples = 0, effectLevel = 1;
    let streakVersion;
    function sampleCompletion(start, fence, width, height) {
      if (start === undefined || probePending) return;
      framesUntilProbe = 24;
      const version = canvasVersion();
      if (version !== streakVersion) {
        streakVersion = version;
        streak = probation = cooldown = retryDelay = 0;
      }
      let completion;
      try { completion = fence ?? device.queue.onSubmittedWorkDone(); }
      catch { streak = 0; return; } // A diagnostic failure cannot replay a submitted draw.
      probePending = true;
      Promise.resolve(completion).then(() => {
        probePending = false;
        if (closed()) return;
        const elapsed = performance.now() - start;
        // A failed or stale probe cannot connect two runs of slow or fast frames.
        if (!(elapsed > 0 && elapsed < 250) || version !== canvasVersion() ||
            width !== canvas.width || height !== canvas.height) {
          streak = 0;
          return;
        }
        budgetSamples++;
        // Sustained misses of a 60 Hz target reduce optional optics. Require
        // more headroom and a longer dwell before bringing them back.
        if (cooldown > 0) { cooldown--; return; }
        streak = (pressure ? elapsed < 12 : elapsed > 20) ? streak + 1 : 0;
        if (pressure && streak >= 6) {
          pressure = false;
          probation = 9;
          streak = 0;
        } else if (!pressure && streak >= 3) {
          pressure = true;
          if (probation > 0) retryDelay = Math.min(18, 6 + 2 * retryDelay);
          cooldown = retryDelay;
          probation = streak = 0;
        } else if (probation > 0 && --probation === 0) {
          retryDelay = 0;
        }
      }, () => { probePending = false; streak = 0; });
    }
    const wait = promise => waitForGpuWork(promise, stopped);
    function makeEncoder(label, encoder = device.createCommandEncoder({label})) {
      return visualTimings ? visualTimings.wrap(encoder) : encoder;
    }
    const aborted = () => stop(signal.reason ?? new GpuHdrCanvasError('ABORTED', 'HDR owner stopped'));
    function destroyVisualTargetsNow() {
      convergedCache = null;
      visualOut?.destroy?.();
      visualOut = visualView = null;
      dofOut?.destroy?.();
      dofOut = dofOutView = null;
      for (const tex of retiredVisualTextures) {
        retiredVisualTextures.delete(tex);
        try { tex.destroy?.(); } catch {}
      }
    }
    function ensureDofTarget(width, height) {
      if (dofOut?.width === width && dofOut.height === height && dofOutView) return;
      const old = dofOut;
      const next = device.createTexture({
        label: 'F3D HDR bokeh DoF output',
        size: {width, height},
        format: 'rgba16float',
        usage: 4 | 8 | 16,
      });
      try {
        dofOutView = next.createView();
      } catch (err) {
        next.destroy?.();
        throw err;
      }
      dofOut = next;
      if (old) {
        retiredVisualTextures.add(old);
        device.queue.onSubmittedWorkDone?.().finally(() => {
          if (retiredVisualTextures.delete(old)) old.destroy?.();
        }).catch(() => {});
      }
    }
    function ensureVisualTargets(width, height) {
      if (!activeVisualPipeline || activeVisualPipeline.canReuseHdrComposite ||
          (visualOut?.width === width && visualOut.height === height)) return;
      const old = visualOut;
      const next = device.createTexture({
        label: 'F3D HDR visual quality output',
        size: {width, height},
        format: 'rgba16float',
        usage: 4 | 16,
      });
      try {
        visualView = activeVisualPipeline.zeroStorageIngress ? next.createView() : null;
      } catch (err) {
        next.destroy?.();
        throw err;
      }
      visualOut = next;
      if (old) {
        retiredVisualTextures.add(old);
        device.queue.onSubmittedWorkDone?.().finally(() => {
          if (retiredVisualTextures.delete(old)) old.destroy?.();
        }).catch(() => {});
      }
    }
    function release() {
      previousMeter = pendingMeter = null;
      signal.removeEventListener('abort', aborted);
      const a = renderer, b = finalOutput, c = offscreen, d = visualBloom, e = autoExposure;
      const f = bokehDof, g = studioCyclorama, h = hizCuller;
      const vp = ownsVisualPipeline ? activeVisualPipeline : null;
      renderer = finalOutput = offscreen = visualBloom = autoExposure = activeVisualPipeline = bokehDof = studioCyclorama = hizCuller = null;
      bokehDofDepthKind = null;
      studioCycloramaKey = null;
      convergedCache = null;
      lastIdleReused = false;
      ownsVisualPipeline = false;
      destroyVisualTargetsNow();
      try { a?.dispose?.(); } finally {
        try { h?.dispose?.(); } finally {
          try { f?.dispose?.(); } finally {
            try { g?.dispose?.(); } finally {
              try { e?.dispose?.(); } finally {
                try { d?.dispose?.(); } finally {
                  try { vp?.dispose?.(); } finally {
                    try { b?.dispose(); } finally { c?.dispose(); }
                  }
                }
              }
            }
          }
        }
      }
    }
    function stop(error) {
      if (closed()) return;
      terminal = error; rejectStopped(error);
      if (!busy) release();
    }
    function live() {
      if (disposed) fail('DISPOSED', 'HDR composition is disposed');
      if (terminal !== null) throw terminal;
      if ([renderer, finalOutput, offscreen, visualBloom].some(value => value?.failed || value?.disposed)) {
        stop(new GpuHdrCanvasError('GPU', 'An owned HDR stage failed'));
        throw terminal;
      }
    }
    function childFailure(error) {
      if (renderer?.failed || finalOutput?.failed || offscreen?.failed || visualBloom?.failed) stop(error);
      throw error;
    }
    function createOutput(profile) {
      // A native output graph writes encoded values into the base canvas view.
      // Keep the existing presentation configuration and linear history when
      // its transform changes; creating a plain view needs no new viewFormat.
      const format = profile.sourceOutput || profile.outputColorSpace === 'linear'
        ? presentation.format.replace(/-srgb$/, '') : presentation.format;
      const useAutoExp = Boolean(autoExposure && !autoExposure.disposed);
      const useLocalExp = Boolean(useAutoExp && autoExposure.localExposureEnabled);
      return createGpuAnimationOutput(device, {
        ...defaultsFor(profile.sourceOutput),
        format,
        ...profile,
        extendedHdr: forwardExposure === true && format === 'rgba16float' && target.toneMappingMode === 'extended',
        ...(effectiveAgxLook !== 'none' ? {agxLook: effectiveAgxLook} : {}),
        ...(useAutoExp ? {autoExposure: true} : {}),
        contactSamples,
        ...(autoExposure?.glareAtlas ? {glareAtlas:autoExposure.glareAtlas} : {}),
        ...(useLocalExp ? {localExposure: true, localExposureStrength: autoExposure.localExposureStrength} : {}),
        signal,
      }, bloomWgsl).then(value => {
        if (closed()) { value.dispose(); throw terminal; }
        return value;
      });
    }
    const api = Object.freeze({
      get disposed() { return disposed; },
      get failed() { return terminal !== null || !!renderer?.failed || !!finalOutput?.failed || !!offscreen?.failed || !!visualBloom?.failed; },
      get diagnostics() { return Object.freeze({scene: renderer?.diagnostics ?? null,
        hdr: offscreen?.diagnostics ?? null, outputSubmissions: finalOutput?.version ?? 0,
        outputBytes: finalOutput?.allocatedBytes ?? 0,
        ...(forwardExposure ? {contactActive, sensorGlare, studioSweep, daylightSky, forwardBudget, budgetSamples, exposureLocked,
          autoExposureEnabled: Boolean(autoExposure && !autoExposure.disposed)} : {}),
        ...(activePreset ? {
          visualPreset: activePreset.name,
          visualPipelineKind: activeVisualPipeline?.zeroStorageIngress ? 'texture-native' : 'buffer-legacy',
          visualPasses: (lastVisualResult?.passesDispatched ?? 0) + haloPasses,
          visualBloomMode: visualBloom?.mode ?? (haloPasses ? activePreset.bloom.canvasMode : null),
          autoExposureEnabled: Boolean(autoExposure && !autoExposure.disposed),
          mrtMode: mrtPlan?.mode ?? null,
          mrtAttachmentCount: mrtPlan?.colorFormats?.length ?? 1,
          mrtRenderBytesPerSample: mrtPlan?.renderBytesPerSample ?? null,
          mrtStorageBytesPerSample: mrtPlan?.storageBytesPerSample ?? null,
          mrtFallbackReason: mrtPlan?.fallbackReason ?? null,
          deferredIndirectActive: Boolean(lastVisualResult?.deferredIndirectActive),
          depthNormalsSkipped: Boolean(lastVisualResult?.depthNormalsSkipped),
          bentNormalActive: Boolean(lastVisualResult?.hasBentNormal),
          sharedSsgiReflection: Boolean(lastVisualResult?.sharedSsgiReflection),
          sharedReflectionBlur: Boolean(lastVisualResult?.sharedReflectionBlur),
          inlineDepth: Boolean(lastVisualResult?.inlineDepth),
          transparentPostPassDispatched: lastTransparentPostPass,
          dofActive: lastDofDispatched,
          studioGroundActive: lastStudioGroundDispatched,
          idleReused: lastIdleReused,
          autoExposureEvDelta: autoExposure && !autoExposure.disposed ? autoExposure.lastEvDelta : 0,
          autoExposureConverged: autoExposure && !autoExposure.disposed ? autoExposure.exposureConverged : true,
          renderScale: activeRenderScale,
          scaleHistogram: Object.freeze({...scaleHistogram}),
          visualAllocationCount: lastVisualResult?.allocationCount ?? 0,
          shaderF16: Boolean(activeVisualPipeline?.usingShaderF16 || visualBloom?.usingShaderF16),
          nativeBloomFiltering: visualBloom?.nativeFiltering === true,
          reflectionProbes: activeVisualPipeline?.reflectionProbesProvenance ?? null,
          hizCulling: hizCuller && !hizCuller.disposed ? hizCuller.diagnostics : null,
        } : {}),
        defaults}); },
      get renderScale() { return activeRenderScale; },
      setRenderScale(scale) {
        if (!activePreset) return 1.0;
        const next = resolveRenderScale(scale, activePreset);
        if (next !== activeRenderScale) convergedCache = null;
        activeRenderScale = next;
        return activeRenderScale;
      },
      render(input, frame, texture) {
        live(); if (busy || preparing) fail('REENTRANT', 'HDR rendering cannot overlap another operation');
        busy = true;
        let joined = null;
        function sceneSubmitted() {
          if (!joined) return;
          const fence = device.queue.onSubmittedWorkDone();
          joined.resolve(fence);
          joined = null;
          return fence;
        }
        try {
          const {output: selectedOutput = {}, outputEnabled = true} = frame;
          if (typeof outputEnabled !== 'boolean') fail('FRAME', 'Expected a boolean output selection');
          // The borrowed canvas views are lazy. Keep their getters untouched
          // until the inner scene has encoded successfully; a preparation
          // boundary must leave the previous presentation intact.
          const sceneFrame = Object.fromEntries(Object.keys(frame)
            .filter(key => !['output', 'outputEnabled', 'colorView', 'depthView', 'resolveTarget'].includes(key))
            .map(key => [key, frame[key]]));
          const selected = animationOutputSettings(capture(selectedOutput, OUTPUT_KEYS, 'frame output'), defaults);
          if (frame.depthView || frame.resolveTarget) fail('ATTACHMENT', 'Final HDR presentation must be depthless and single-sample');
          // The linear target persists between calls, so source color/depth/
          // stencil loads retain its prior contents before the final output pass.
          for (const op of [sceneFrame.loadOp, sceneFrame.depthLoadOp, sceneFrame.stencilLoadOp]) {
            if (op !== undefined && op !== 'clear' && op !== 'load') fail('FRAME', 'Expected clear or load');
          }
          const clear = sceneFrame.clearColor ?? [0, 0, 0, 1];
          if ((!Array.isArray(clear) && !ArrayBuffer.isView(clear)) || clear.length !== 4)
            fail('FRAME', 'Expected an opaque RGBA clear color');
          sceneFrame.clearColor = Array.from(clear);
          if (sceneFrame.clearColor.some((v, i) => typeof v !== 'number' || !Number.isFinite(Math.fround(v)) ||
              v < 0 && (!outputProfile.sourceOutput || i === 3)) || sceneFrame.clearColor[3] > 1 ||
              (!transparent && sceneFrame.clearColor[3] !== 1)) fail('FRAME', 'Opaque HDR canvas clear alpha must be one');
          live();
          const {width, height} = canvas;
          checkSurface(width, height);
          offscreen.resize(width, height);
          offscreen.withFrame((attachments, source, handles) => {
            lastIdleReused = false;
            if (activePreset && input?.renderScale !== undefined) {
              const nextScale = resolveRenderScale(input.renderScale, activePreset);
              if (nextScale !== activeRenderScale) convergedCache = null;
              activeRenderScale = nextScale;
            }
            const idleState = input?.idleState ?? null;
            if (
              activePreset &&
              outputEnabled &&
              idleState?.convergedReuse === true &&
              convergedCache &&
              convergedCache.width === source.width &&
              convergedCache.height === source.height &&
              convergedCache.renderScale === activeRenderScale &&
              convergedCache.visualFrames === (activeVisualPipeline?.getStats?.().framesExecuted ?? 0) &&
              convergedCache.hdrTex
            ) {
              // F3D-VQ2.14 Converged-Frame Reuse: 0 scene draws & 0 compute passes!
              // Always acquire fresh swapchain texture and re-present (safe on Safari WebKit!).
              const target = typeof texture === 'function' ? texture() : texture;
              finalOutput.render({
                source: convergedCache.hdrTex,
                target,
                ...selected,
                ...(autoExposure && !autoExposure.disposed ? {autoExposureBuffer: autoExposure.stateBuffer} : {}),
                ...(autoExposure && !autoExposure.disposed && autoExposure.localExposureEnabled && autoExposure.localExposureView
                  ? {localExposureView: autoExposure.localExposureView, localExposureSampler: autoExposure.localExposureSampler}
                  : {}),
                timestamp: frame.timestamp,
              }, undefined, convergedCache.bloom);
              lastIdleReused = true;
              return;
            }
            // Only apply projection jitter + TSR unjitter when the scene's draws consume
            // three_scene's jittered clip matrix. Pre-captured TSL nodeFrame draws pack
            // their own unjittered camera projection, so unjittering them would inject
            // ±0.5 px Halton wobble on static geometry.
            const previousOutput = visualOut ?? lastVisualResult?.outputTexture;
            if (activeVisualPipeline && (previousOutput?.width !== source.width || previousOutput.height !== source.height)) {
              visualFrameIndex = 0;
              convergedCache = null;
              hizCuller?.resetHistory?.();
            }
            const canJitterProjection = !(input?.nodeFrame?.draws?.length > 0);
            const canScale = Boolean(
              activeVisualPipeline?.zeroStorageIngress &&
              canJitterProjection &&
              !input?.camera?.isArrayCamera &&
              !sceneFrame.viewport &&
              !sceneFrame.scissor,
            );
            const useSubNative = canScale && activeRenderScale < 0.999;
            // A single pair spans the scene and all work through the output
            // quad. Inspector and explicitly requested per-pass timings win.
            const sample = canScale && outputEnabled && !frame.timestamp && !visualTimings?.requested
              ? input?.governorSample : null;
            if (sample) sceneFrame.timestamp = sample.timestamp;
            const activeW = useSubNative ? Math.max(1, Math.floor(source.width * activeRenderScale)) : source.width;
            const activeH = useSubNative ? Math.max(1, Math.floor(source.height * activeRenderScale)) : source.height;
            const effectiveMipLodBias = useSubNative ? computeSubNativeMipLodBias(activeW, source.width) : 0.0;
            if (activePreset) {
              const bucket = activeRenderScale.toFixed(2);
              scaleHistogram[bucket] = (scaleHistogram[bucket] ?? 0) + 1;
            }
            const frameReversedZ = input?.frameReversedZ !== undefined ? Boolean(input.frameReversedZ) : reversedDepthBuffer;
            const scaledSceneFrame = useSubNative
              ? {...sceneFrame, viewport: [0, 0, activeW, activeH, 0, 1], scissor: [0, 0, activeW, activeH]}
              : sceneFrame;
            // WebGL programs need the active raster height for gl_FragCoord
            // and the viewport extent for point sprites. Both scene phases
            // see the same dimensions, even when HDR renders below canvas size.
            if (sceneFrame.viewportSize) {
              scaledSceneFrame.targetSize = useSubNative
                ? [activeW, activeH, activeW, activeH]
                : [activeW, activeH, ...sceneFrame.viewportSize];
            }
            let taaJitter = null;
            if (activeVisualPipeline && canJitterProjection) {
              const [jx, jy] = activeVisualPipeline.jitterForFrame(visualFrameIndex);
              if (jx !== 0 || jy !== 0) {
                const vp = scaledSceneFrame.viewport;
                const hasVp = (Array.isArray(vp) || ArrayBuffer.isView(vp)) && vp.length >= 4 && vp[2] > 0 && vp[3] > 0;
                const jW = hasVp ? vp[2] : activeW;
                const jH = hasVp ? vp[3] : activeH;
                taaJitter = [jx, jy, jW, jH];
              }
            }
            const taaActiveForShadow = Boolean(activeVisualPipeline && canJitterProjection && activePreset?.taa?.enabled);
            const firstVisualFrame = visualFrameIndex === 0;
            let view;
            const currentView = () => view ??= captureVisualView(input, firstVisualFrame ? {} : visualCameraState,
              taaActiveForShadow ? rasterMatrices : null);
            const joinForward = renderer.forwardStudio && outputEnabled && !activePreset;
            const temporalShadow = activePreset || joinForward
              ? {
                  temporalFrameIndex: taaActiveForShadow ? (visualFrameIndex % 64) : 0,
                  taaEnabled: taaActiveForShadow,
                  // The bridge may update the camera itself. Read only when
                  // its matrices are current and share both scene phases.
                  get taaResetFrame() {
                    return taaActiveForShadow && outputEnabled ? currentView().resetHistory : firstVisualFrame;
                  },
                  roomPressure: joinForward && (pressure || fallbackAdapter),
                  hillaireSkyView: activeVisualPipeline?.hillaireSkyView ?? null,
                  isCompositedAlpha: transparent === true,
                  mipLodBias: effectiveMipLodBias,
                  ...(hizCuller && !hizCuller.disposed && hdr.sampleCount === 1 ? {
                    hizCuller,
                    hizCullLogDepth: logarithmicDepthBuffer,
                    hizCullLogDepthMode: logarithmicDepthMode,
                  } : {}),
                }
              : null;
            const mrtActive = Boolean(mrtPlan && mrtPlan.mode !== 'single-attachment-fallback' && activeVisualPipeline?.zeroStorageIngress);
            const mrtClearColors = mrtActive ? [
              sceneFrame.clearColor,
              [0, 0, 0, 0],
              [0, 0, 0, 1],
              [GBUFFER_MOTION_SENTINEL, GBUFFER_MOTION_SENTINEL, 0, 0],
              [0, MRT_FLAG_FORWARD_INDIRECT / 255, 0, 0],
              ...(mrtPlan.hasSeparateEmissive ? [[0, 0, 0, 0]] : []),
            ] : null;
            // Physical's captured viewport copy belongs immediately before
            // the glass draw. Let the existing copy/mipmap owner read the
            // completed HDR composite. Keep unrelated framebuffer operations,
            // bundles, multiview and occlusion queries in their original span.
            const packets = input?.nodeFrame?.draws;
            const splitGlass = mrtActive && !input?.nodeFrame?.occlusionRequested && packets?.some(draw =>
              draw.listMaterial?.transmission > 0 && draw.nodeFramebufferCopies?.length) &&
              packets.every(draw => !draw.nodeBundle && !draw.nodeViews && !draw.occlusionTest &&
                !draw.nodeFramebufferAfterCopies?.length &&
                (!draw.nodeFramebufferCopies?.length ||
                  (draw.listMaterial?.transparent && draw.listMaterial.transmission > 0)));
            const canSplitPhases = Boolean(
              mrtActive &&
              outputEnabled &&
              !input?.camera?.isArrayCamera &&
              // Rebuilding the two lists must not run user sorters twice.
              (!input?.sortState?.sortObjects || input?.nodeFrame?.sortCaptured ||
                (!input.sortState.opaqueSort && !input.sortState.transparentSort)) &&
              (!packets?.length || splitGlass) &&
              typeof activeVisualPipeline?.executePreTransparentComposite === 'function',
            );
            // Each uninterrupted scene phase can lend its encoder to the
            // following visual passes. Its fence belongs to that submission.
            if ((canSplitPhases && renderer.forwardMrt || joinForward) && temporalShadow) temporalShadow.continueScene = encoder => {
              if (joined) fail('REENTRANT', 'A scene encoder is still awaiting submission');
              const done = new Promise((resolve, reject) => { joined = {encoder, resolve, reject}; });
              done.catch(() => {});
              return done;
            };
            const opaqueFrame = mrtClearColors
              ? {...scaledSceneFrame, ...attachments, clearColors: mrtClearColors}
              : {...scaledSceneFrame, ...attachments};
            const probeStart = joinForward && forwardExposure && !fallbackAdapter && !probePending &&
              --framesUntilProbe <= 0 ? performance.now() : undefined;
            const result = canSplitPhases
              ? renderer.render(input, opaqueFrame, source, handles.depth, taaJitter, 'opaque', temporalShadow)
              : temporalShadow
                ? renderer.render(input, opaqueFrame, source, handles.depth, taaJitter, 'all', temporalShadow)
                : taaJitter
                  ? renderer.render(input, opaqueFrame, source, handles.depth, taaJitter)
                  : renderer.render(input, opaqueFrame, source, handles.depth);
            if (result && typeof result.then === 'function') {
              Promise.resolve(result).catch(() => {});
              fail('ASYNC_RENDER', 'Scene rendering must submit synchronously');
            }
            const renderMeta = result?.bridge?.lastRenderMetadata ?? null;
            live();
            // Even a filtered source output pass acquires its canvas target.
            // Only its quad draw is suppressed; successful empty passes retain
            // the same presentation lifecycle as the pinned renderer.
            const target = typeof texture === 'function' ? texture() : texture;
            if (outputEnabled) {
              let presentSource = source;
              const studioGroundSpec = effectiveStudioGround ? (input?.studioGround ?? null) : null;
              let post = joined || activeVisualPipeline || visualBloom || autoExposure || effectiveDofActivation?.active || studioGroundSpec
                ? makeEncoder('F3D HDR post-processing', joined?.encoder)
                : undefined;
              lastStudioGroundDispatched = false;
              const runStudioGround = (colorView, resolveTarget, depthView, viewport = null, scissor = null) => {
                if (!studioGroundSpec || !post || typeof device.createRenderPipeline !== 'function') return;
                const cycDepthFmt = depthView ? hdr.depthFormat : null;
                const cycKey = `${cycDepthFmt ?? 'none'}:${frameReversedZ}`;
                if (!studioCyclorama || studioCycloramaKey !== cycKey) {
                  const prevCyc = studioCyclorama;
                  studioCyclorama = createGpuStudioCyclorama(device, {
                    colorFormat: hdr.format,
                    depthFormat: cycDepthFmt,
                    sampleCount: hdr.sampleCount,
                    reversedDepthBuffer: frameReversedZ,
                  });
                  studioCycloramaKey = cycKey;
                  if (prevCyc) {
                    device.queue.onSubmittedWorkDone?.().finally(() => {
                      try { prevCyc.dispose?.(); } catch {}
                    }).catch(() => {});
                  }
                }
                studioCyclorama.encode(post, {
                  colorView,
                  resolveTarget,
                  depthView,
                  viewport,
                  scissor,
                  ...studioGroundSpec,
                });
                lastStudioGroundDispatched = true;
              };
              if (studioGroundSpec && hdr.sampleCount > 1) {
                runStudioGround(
                  attachments.colorView,
                  attachments.resolveTarget ?? null,
                  attachments.depthView ?? null,
                  useSubNative ? [0, 0, activeW, activeH, 0, 1] : null,
                  useSubNative ? [0, 0, activeW, activeH] : null,
                );
              }
              let dofCamLight = null;
              // Reflection and GI record reads in the same encoder. A later
              // frame may rewrite their private buffers only after submit.
              const probeSubmission = activeVisualPipeline ? {submitted: false} : null;
              if (activeVisualPipeline || visualBloom) {
                ensureVisualTargets(source.width, source.height);
                if (activeVisualPipeline) {
                  const depthTex =
                    handles.depth &&
                    (handles.depth.sampleCount === 1 || handles.depth.sampleCount === 4) &&
                    Number.isInteger(handles.depth.usage) &&
                    (handles.depth.usage & 4) === 4
                      ? handles.depth
                      : null;
                  const camLight = resolveVisualView(currentView());
                  dofCamLight = camLight;
                  const useV15Inputs = Boolean(
                    mrtActive &&
                    handles.colors?.length >= 5 &&
                    (!renderMeta || renderMeta.hasFixedMrtDraws || !renderMeta.hasNonGbufferDraws),
                  );
                  const visualInputs = {
                    ...camLight,
                    probeSubmission,
                    reversedZ: frameReversedZ,
                    logarithmicDepthBuffer,
                    logarithmicDepthMode,
                    taaJitterApplied: canJitterProjection,
                    activeWidth: activeW,
                    activeHeight: activeH,
                    progressiveN: idleState?.progressiveN ?? input?.progressiveN ?? 0,
                    ...(input?.governorKnobs ? {governorKnobs: input.governorKnobs} : {}),
                    enableMotionBlur: Boolean(activePreset && (motionBlur === true || (typeof motionBlur === 'number' && motionBlur > 0) || input?.enableMotionBlur === true)),
                    ...(typeof motionBlur === 'number' && motionBlur > 0 ? {motionBlurShutter: motionBlur} : {}),
                    enableSkyBackdrop: skyBackdrop,
                    isCompositedAlpha: transparent === true,
                    hasUserBackground: Boolean(input?.scene?.background),
                    // Forward-only draws can also have authored fog or a background node.
                    hasUserFog: Boolean(renderMeta?.fogFrame),
                    continuousLaw: renderMeta?.continuousLaw,
                    ...(activeVisualPipeline.zeroStorageIngress ? {hdrPassThrough: true, compositeOnly: true} : {}),
                    colorTexture: presentSource,
                    depthTexture: depthTex,
                    ...(useV15Inputs ? {
                      gbufNormalMaterialTexture: handles.colors[1],
                      gbufAlbedoFlagsTexture: handles.colors[2],
                      objectMotionTexture: renderMeta?.hasMotionDraws ? handles.colors[3] : null,
                      gbufReactiveFlagsTexture: handles.colors[4],
                      gbufEmissiveTexture: mrtPlan.hasSeparateEmissive && handles.colors.length >= 6 ? handles.colors[5] : null,
                      octahedralNormals: true,
                      hasNonGbufferDraws: Boolean(renderMeta?.hasNonGbufferDraws),
                      deferredIndirect: renderMeta,
                    } : {}),
                    targetTexture: visualOut,
                    targetView: visualView,
                    frameIndex: visualFrameIndex,
                  };
                  const doTransparentPost = Boolean(canSplitPhases && renderMeta?.hasTransparentDraws && !renderMeta?.hasArrayViews);
                  lastTransparentPostPass = doTransparentPost;
                  if (doTransparentPost) {
                    const pre = activeVisualPipeline.executePreTransparentComposite(post, visualInputs);
                    // The transparent phase may rewrite the scene's uniform
                    // buffers. Submit their opaque uses before those writes.
                    device.queue.submit([post.finish()]);
                    probeSubmission.submitted = true;
                    sceneSubmitted();
                    const compView = pre.compositedHdrView ?? pre.compositedHdrTexture.createView();
                    const transAttachments = {
                      ...attachments,
                      colorView: compView,
                      colorViews: [compView, ...attachments.colorViews.slice(1)],
                      loadOp: 'load',
                      depthLoadOp: 'load',
                      ...(pre.aerialPerspective ? {aerialPerspective: pre.aerialPerspective} : {}),
                      ...(sceneFrame.stencilLoadOp !== undefined || hdr.depthFormat === 'depth24plus-stencil8'
                        ? {stencilLoadOp: 'load'}
                        : {}),
                    };
                    const transRes = renderer.render(
                      input,
                      {...scaledSceneFrame, ...transAttachments},
                      pre.compositedHdrTexture,
                      handles.depth,
                      taaJitter,
                      'transparent',
                      temporalShadow,
                    );
                    if (transRes && typeof transRes.then === 'function') {
                      Promise.resolve(transRes).catch(() => {});
                      fail('ASYNC_RENDER', 'Scene rendering must submit synchronously');
                    }
                    live();
                    post = makeEncoder('F3D HDR post-processing', joined?.encoder);
                    lastVisualResult = activeVisualPipeline.executePostTransparentFinish(post, pre);
                  } else {
                    lastVisualResult = activeVisualPipeline.executeTextureFrame(post, visualInputs);
                  }
                  // Only the pipeline owns and retires a reused composite.
                  presentSource = visualOut ?? lastVisualResult.outputTexture;
                }
              }
              if (studioGroundSpec && hdr.sampleCount === 1) {
                const cycColorView = presentSource === visualOut && visualView
                  ? visualView
                  : presentSource === source
                    ? attachments.colorView
                    : presentSource.createView();
                runStudioGround(cycColorView, null, useSubNative ? null : (attachments.depthView ?? null));
              }
              lastDofDispatched = false;
              if (effectiveDofActivation?.active && post && typeof device.createComputePipeline === 'function') {
                const depthTexForDof =
                  handles.depth &&
                  handles.depth.sampleCount === 1 &&
                  Number.isInteger(handles.depth.usage) &&
                  (handles.depth.usage & 4) === 4
                    ? handles.depth
                    : null;
                const useLinearView = Boolean(lastVisualResult?.depthIsLinear && lastVisualResult?.depthView);
                const dofDepthView = useLinearView
                  ? lastVisualResult.depthView
                  : lastVisualResult?.depthView
                    ? lastVisualResult.depthView
                    : depthTexForDof
                      ? depthTexForDof.createView({aspect: 'depth-only'})
                      : null;
                if (dofDepthView) {
                  const desiredKind = useLinearView ? 'unfilterable-float' : 'depth';
                  if (!bokehDof || bokehDofDepthKind !== desiredKind) {
                    const prevBokeh = bokehDof;
                    bokehDof = createGpuBokehDof(device, {depthSampleType: desiredKind});
                    bokehDofDepthKind = desiredKind;
                    if (prevBokeh) {
                      device.queue.onSubmittedWorkDone?.().finally(() => {
                        try { prevBokeh.dispose?.(); } catch {}
                      }).catch(() => {});
                    }
                  }
                  ensureDofTarget(presentSource.width, presentSource.height);
                  const camForDof = dofCamLight ?? extractVisualCameraAndLightParams(input, visualCameraState);
                  const isOrtho = Boolean(camForDof?.orthographic || input?.camera?.isOrthographicCamera);
                  const depthMode = useLinearView
                    ? 'linear'
                    : isOrtho
                      ? (frameReversedZ ? 'ortho-reversed-z' : 'ortho-ndc')
                      : (frameReversedZ ? 'perspective-reversed-z' : 'perspective-ndc');
                  bokehDof.encode(post, {
                    width: presentSource.width,
                    height: presentSource.height,
                    depthWidth: activeW,
                    depthHeight: activeH,
                    hdrView: presentSource.createView(),
                    linearDepthView: dofDepthView,
                    outView: dofOutView,
                    params: effectiveDofActivation.params,
                    depthMode,
                    near: camForDof?.near ?? input?.camera?.near ?? 0.1,
                    far: camForDof?.far ?? input?.camera?.far ?? 1000,
                  });
                  presentSource = dofOut;
                  lastDofDispatched = true;
                }
              }
              const bloom = visualBloom ? visualBloom.encode(post, presentSource)
                : activeVisualPipeline?.encodeCurrentBloom?.(post, presentSource);
              haloPasses = visualBloom ? 0 : (bloom?.passes ?? 0);
              const cam = contactSamples || pendingMeter || autoExposure?.glareAtlas ? input?.camera ?? null : null;
              const lens = cam?.projectionMatrix?.elements;
              const yScale = Math.abs(lens?.[5]);
              // Optical effects use color and projection alone. Only contact
              // lighting needs readable depth with a known inverse projection.
              const singleLens = Boolean(cam?.isPerspectiveCamera && !cam.isArrayCamera && !renderMeta?.hasArrayViews &&
                cam.near > 0 && cam.far > cam.near && yScale > 0 && Number.isFinite(yScale) &&
                !sceneFrame.scissor && !sceneFrame.viewport);
              // Keep authored shadows, staging, samples and resolution. Only
              // the extra display-space gather and lens are discretionary.
              const overPixelLimit = source.width * source.height > 2560 * 1440;
              forwardBudget = fallbackAdapter ? 'fallback-adapter' : pressure ? 'frame-pressure' :
                overPixelLimit ? 'pixel-limit' : 'standard';
              const sun = renderMeta?.contactSun;
              const ground = renderMeta?.contactGround;
              const authoredExposure = forwardExposure && !activePreset && selected.exposure !== 1;
              const staged = renderMeta?.contactWater || ground || renderMeta?.contactSky || sun ||
                renderMeta?.contactCatcher || (authoredExposure && renderMeta?.contactLamp);
              // Share the pressure ramp, including on views with no glare.
              // Stage lighting stays at full strength. The ordinary
              // contact mixed back in at sunset follows the same ramp.
              const nextLevel = pressure ? Math.max(0, effectLevel - 1/8) : Math.min(1, effectLevel + 1/8);
              contactActive = singleLens && Boolean(contactSamples) &&
                (Boolean(staged) || (!fallbackAdapter && nextLevel > 0));
              const plainStage = contactActive && !renderMeta?.contactWater &&
                lens[0]>0 && sceneFrame.loadOp!=='load' && sceneFrame.depthLoadOp!=='load';
              studioSweep = plainStage && Boolean(ground);
              daylightSky = plainStage && !studioSweep && Boolean(renderMeta?.contactSky);
              // Fade only on pressure transitions. Keep sampling the current
              // frame's atlas until the last step, never a stale bright image.
              const allowLens = singleLens && Boolean(autoExposure?.glareAtlas) && !authoredExposure &&
                !fallbackAdapter && !overPixelLimit;
              sensorGlare = allowLens && nextLevel > 0;
              const automaticTone = forwardExposure && input?.automaticTone === true &&
                selected.toneMapping === 'agx' && !renderMeta?.panelLighting;
              const freezeAutoExposure = Boolean(activePreset && (idleState?.progressiveN ?? 0) > 0 && autoExposure?.frameCount > 0);
              let meteredView = false;
              // One ordered submission establishes unit gain. The meter owns
              // its state buffer, so subsequent manual frames can reuse it
              // even as the app edits exposure. Remeter on the return to auto.
              const reuseGain = authoredExposure && exposureLocked;
              if (autoExposure && !autoExposure.disposed && !freezeAutoExposure && !reuseGain) {
                let reset = lastVisualResult?.effectiveReset;
                if (pendingMeter) {
                  reset = captureVisualCameraHistory(cam, input?.visualCamera ?? cam, lens,
                    cam?.matrixWorld?.elements, previousMeter, pendingMeter, true) ||
                    previousMeter.width !== source.width || previousMeter.height !== source.height ||
                    authoredExposure || exposureLocked;
                  pendingMeter.width = source.width;
                  pendingMeter.height = source.height;
                  meteredView = true;
                }
                autoExposure.dispatchTexture(post, presentSource, {
                  timestamp: frame.timestamp,
                  glareEnabled: sensorGlare,
                  bloom,
                  ...(reset ? {reset: true} : {}),
                  ...(renderMeta?.continuousLaw?.maxExposure !== undefined ? {maxExposure: renderMeta.continuousLaw.maxExposure} : {}),
                  // The meter multiplies the app's own exposure. Never fight
                  // an exposure control. Give HDR interiors their full travel
                  // and protect the white point of an authored tone curve.
                  ...(forwardExposure && !activePreset && (authoredExposure ? {minExposure:1, maxExposure:1} :
                    renderMeta?.panelLighting ? {minExposure:0.08} :
                    !automaticTone ? {minExposure:0.96, maxExposure:Math.min(1.12, renderMeta?.continuousLaw?.maxExposure ?? 1.12)} : {})),
                });
                if (activePreset) autoExposure.encodeConvergenceProbe(post);
              }
              renderMeta?.encodeMotion?.(post);
              if ((idleState?.captureConverged === true || idleState?.convergedReuse === true) && presentSource) {
                convergedCache = {
                  hdrTex: presentSource,
                  bloom: bloom ?? null,
                  width: source.width,
                  height: source.height,
                  renderScale: activeRenderScale,
                  visualFrames: activeVisualPipeline?.getStats?.().framesExecuted ?? 0,
                };
              } else if (!idleState?.progressiveN) {
                convergedCache = null;
              }
              // An output-only pass cannot measure a scene. Capture the
              // actual dimensions at submission, before a resize or scale edit.
              if (sample?.timestamp.written) {
                sample.raster = {width, height, requestedScale: activeRenderScale, activeWidth: activeW, activeHeight: activeH};
                sample.probeRelighting = lastVisualResult?.relitProbes > 0;
                sample.version = canvasVersion();
              }
              finalOutput.render({
                source: presentSource,
                ...(forwardExposure ? {automaticTone, sensorGlare: sensorGlare && nextLevel * nextLevel} : {}),
                ...(contactSamples ? {contactDepth: handles.depth, contactWater:renderMeta?.contactWater} : {}),
                ...(studioSweep ? {contactGround: renderMeta.contactGround, studioShadow: renderMeta.studioShadow} : {}),
                ...(daylightSky ? {contactSky: renderMeta.contactSky} : {}),
                ...(plainStage && (daylightSky || sun) ? {cloudShade:renderMeta.cloudShade} : {}),
                ...(plainStage && !daylightSky && sun ? {contactSun: sun} : {}),
                ...(plainStage && authoredExposure && renderMeta?.contactLamp ? {contactLamp: renderMeta.contactLamp} : {}),
                ...(plainStage && renderMeta?.contactCatcher ? {contactCatcher: renderMeta.contactCatcher} : {}),
                ...(contactActive && (!staged || (plainStage && sun && sun[9]<.03)) && (fallbackAdapter || nextLevel<1)
                  ? {contactFade: fallbackAdapter ? 1 : 1-nextLevel} : {}),
                ...(contactActive || sensorGlare ? {contactProjection:
                  // A zero depth scale disables contact_light. In that case
                  // the lens alone uses the spare depth offset for its focal length.
                  [contactActive ? yScale * ((input.frameReversedZ ?? reversedDepthBuffer) ? -0.5 : 0.5) : 0,
                    contactActive ? cam.near / (cam.far - cam.near) : 0.5*yScale,
                    0.5*Math.abs(lens[0] ?? 0), -0.5*(lens[8] ?? 0), 0.5*(lens[9] ?? 0)]} : {}),
                target,
                ...selected,
                ...(autoExposure && !autoExposure.disposed ? {autoExposureBuffer: autoExposure.stateBuffer} : {}),
                ...(autoExposure && !autoExposure.disposed && autoExposure.localExposureEnabled && autoExposure.localExposureView
                  ? {localExposureView: autoExposure.localExposureView, localExposureSampler: autoExposure.localExposureSampler}
                  : {}),
                timestamp: sample?.raster ? sample.timestamp : frame.timestamp,
              }, post, bloom);
              if (probeSubmission) probeSubmission.submitted = true;
              effectLevel = nextLevel;
              if (activeVisualPipeline) {
                visualCameraState = view.pose;
                visualFrameIndex++;
              }
              // A skipped or failed presentation must not consume the next cut.
              if (meteredView) {
                exposureLocked = authoredExposure;
                const old = previousMeter;
                previousMeter = pendingMeter;
                pendingMeter = old;
                pendingMeter.camera = null;
              }
              sampleCompletion(probeStart, sceneSubmitted(), width, height);
              renderMeta?.commitMotion?.();
              activeVisualPipeline?.pollInteriorOcclusionProbe?.();
              hizCuller?.pollStats?.();
              if (autoExposure && !autoExposure.disposed) autoExposure.pollConvergenceProbe();
            }
          });
          live(); return api;
        } catch (error) {
          if (joined) {
            joined.reject(error);
            stop(error);
          }
          return childFailure(error);
        }
        finally { busy = false; if (closed()) release(); }
      },
      withFramebufferTexture(callback, {width, height, depth = false}) {
        live(); if (busy || preparing) fail('REENTRANT', 'HDR framebuffer copies cannot overlap another operation');
        busy = true;
        try {
          checkSurface(width, height);
          offscreen.resize(width, height);
          return depth ? offscreen.withFramebufferDepthTexture(callback) : offscreen.withTexture(callback);
        }
        catch (error) { return childFailure(error); }
        finally { busy = false; if (closed()) release(); }
      },
      async prepare(options) {
        live(); if (busy || preparing) fail('REENTRANT', 'HDR preparation cannot overlap another operation');
        // Capture before pipeline construction yields. One replacement output
        // pass is enough; source color/depth/stencil and renderer residency must
        // survive changing only the output primaries or transfer.
        const selected = options === undefined ? null
          : capture(options, ['outputColorSpace', 'outputColorMatrix', 'sourceOutput'], 'prepared output');
        const next = selected ? {
          outputColorSpace: selected.outputColorSpace ?? outputProfile.outputColorSpace,
          outputColorMatrix: animationOutputColorMatrix(selected.outputColorMatrix),
          sourceOutput: selected.sourceOutput ?? outputProfile.sourceOutput,
          dither: outputProfile.dither,
        } : outputProfile;
        if (!['linear', 'srgb'].includes(next.outputColorSpace) || typeof next.sourceOutput !== 'boolean')
          fail('OPTIONS', 'Expected a linear/sRGB output transfer and boolean source-output selection');
        preparing = true;
        let replacement = null, accepting = true;
        try {
          if (JSON.stringify(next) !== JSON.stringify(outputProfile)) {
            // Compile while the previous draws validate. Either failure can
            // end preparation; a late candidate never replaces a failed owner.
            const build = createOutput(next).then(value => {
              if (accepting) replacement = value;
              else value.dispose();
            });
            await wait(Promise.all([build, finalOutput.whenValidated()])); live();
            const previous = finalOutput;
            finalOutput = replacement; replacement = null;
            outputProfile = next; defaults = defaultsFor(next.sourceOutput);
            previous.dispose();
          }
          await wait(renderer.prepare?.()); live(); return api;
        }
        catch (error) { return childFailure(error); }
        finally { accepting = false; replacement?.dispose(); preparing = false; }
      },
      async whenReady() {
        live();
        // Output construction already awaited its checked pipeline creation.
        // No frame has been submitted here; unrelated GPU work must not delay
        // renderer initialization or admission of its first animation frame.
        const sceneReady = typeof renderer.whenReady === 'function' ? renderer.whenReady() : renderer.whenIdle();
        await wait(Promise.all([sceneReady, offscreen.validation]));
        live(); return api;
      },
      async whenIdle(fence) {
        live(); if (busy || preparing) fail('REENTRANT', 'Cannot await HDR idle during another operation');
        try {
          await wait(Promise.all([
            renderer.whenIdle(fence),
            finalOutput.whenIdle(fence),
            offscreen.whenIdle(fence),
            ...(visualBloom ? [visualBloom.whenIdle(fence)] : []),
          ]));
          live(); return api;
        }
        catch (error) { stop(error); throw error; }
      },
      dispose() {
        if (busy) fail('REENTRANT', 'Cannot dispose inside HDR submission');
        if (disposed) return;
        disposed = true; rejectStopped(new GpuHdrCanvasError('DISPOSED', 'HDR owner disposed')); release();
      },
    });
    signal.addEventListener('abort', aborted, {once: true});
    try {
      if (signal.aborted) aborted(); live();
      const wantSampleDepth = Boolean(activePreset) && (hdr.sampleCount === 1 || hdr.sampleCount === 4) && hdr.depthFormat !== null;
      const wantThinMrt = Boolean(
        activePreset &&
        hdr.sampleCount === 1 &&
        hdr.depthFormat !== null &&
        typeof device.createComputePipelineAsync === 'function' &&
        (!borrowedVisualPipeline || borrowedVisualPipeline.zeroStorageIngress),
      );
      let mrtBudget = requested.maxBytes !== undefined ? hdr.maxBytes : Math.max(hdr.maxBytes, 512 * 1024 * 1024);
      if (wantThinMrt) {
        // Keep a previously admissible canvas within its allocation limit.
        // Depth/stencil has the same conservative charge as gpu_render_target.
        const depthBytes = hdr.depthFormat.endsWith('stencil8') ? 8 : 4;
        mrtPlan = selectThinMrtAttachmentPlan(device, {
          primaryFormat: hdr.format,
          sampleCount: hdr.sampleCount,
          preferExtended: true,
          contactPairs: activePreset.shadows.contactShadows,
          // This layout is fixed for the renderer lifetime. With an explicit
          // cap, even a small initial canvas may need every byte on resize.
          objectDepth: activePreset.taa.enabled && requested.maxBytes === undefined,
          maxColorStorageBytesPerSample: Math.floor(mrtBudget / (canvas.width * canvas.height)) - depthBytes,
        });
        if (mrtPlan.colorFormats[3] === 'rgba16float') {
          // Preserve the previous default peak pixel count across live
          // and retiring targets, charging the extra half-float pair.
          const priorBytes = depthBytes + mrtPlan.storageBytesPerSample - 4;
          mrtBudget += 4 * Math.floor(mrtBudget / priorBytes);
        }
      }
      const useThinMrtTarget = Boolean(mrtPlan && mrtPlan.mode !== 'single-attachment-fallback');
      checkSurface(canvas.width, canvas.height);
      offscreen = createGpuRenderTarget(device, {
        ...hdr,
        ...(useThinMrtTarget ? {
          colorFormats: mrtPlan.colorFormats,
          maxBytes: mrtBudget,
        } : {}),
        ...(wantSampleDepth || contactSamples ? {sampleDepth: true} : {}),
        width: canvas.width,
        height: canvas.height,
      });
      const meter = activePreset?.exposure ?? (forwardExposure === true ? {
        ...resolveVisualPreset('studio').exposure, lowPercent: 0.16, minExposure: 0.6,
        localExposure: false, compactMeter: true, premultiplied: transparent,
        sensorGlare: !activePreset && hdr.format==='rgba16float',
      } : null);
      if (meter?.auto && typeof device.createComputePipelineAsync === 'function') {
        const expReady = createGpuAutoExposure(device, {...meter, checkLive: live}, bloomWgsl).then(
          ae => {
            if (closed()) { ae.dispose(); throw terminal; }
            autoExposure = ae;
            return ae;
          },
          err => { if (closed()) throw terminal; throw err; },
        );
        await wait(expReady);
        live();
      }
      const outputReady = createOutput(outputProfile).then(value => {
        finalOutput = value; return value;
      });
      await wait(outputReady);
      live();
      if (activePreset) {
        if (borrowedVisualPipeline && !borrowedVisualPipeline.isParity) {
          activeVisualPipeline = borrowedVisualPipeline;
          ownsVisualPipeline = false;
        } else if (typeof device.createComputePipelineAsync === 'function') {
          // F3D-VQ2.10: retired legacy skyBackdrop storage-buffer detour!
          // Hillaire multi-scatter sky + 32^3 aerial perspective now run natively
          // on the zero-storage-ingress texture-native visual pipeline.
          const vpReady = createGpuTextureVisualPipeline(device, {
            signal,
            visualPreset: activePreset.name,
            temporalAge: requested.maxBytes === undefined,
            sampleCount: hdr.sampleCount,
            outputFormat: 'rgba16float',
            enableAutoExposure: false,
            enableAtmosphere: Boolean(activePreset.atmosphere?.enabled || skyBackdrop),
            shaderF16,
          }).then(
            vp => {
              if (closed()) { vp.dispose(); throw terminal; }
              activeVisualPipeline = vp;
              ownsVisualPipeline = true;
              return vp;
            },
            err => { if (closed()) throw terminal; throw err; },
          );
          await wait(vpReady);
          live();
        }
        if (activePreset.bloom.strength > 0 && !(activePreset.bloom.canvasMode && activeVisualPipeline?.encodeCurrentBloom)) {
          const bloomReady = createGpuAnimationBloom(device, {
            mode: activePreset.bloom.mode,
            threshold: activePreset.bloom.threshold,
            softKnee: activePreset.bloom.softKnee,
            strength: activePreset.bloom.strength,
            shaderF16,
            nativeFiltering: activeVisualPipeline?.nonnegativeHdrOutput === true,
            maxBytes: hdr.maxBytes,
            signal,
          }).then(
            b => {
              if (closed()) { b.dispose(); throw terminal; }
              visualBloom = b;
              return b;
            },
            err => { if (closed()) throw terminal; throw err; },
          );
          await wait(bloomReady);
          live();
        }
        if (hizCulling !== false && hdr.sampleCount === 1 && hdr.depthFormat !== null && typeof device.createComputePipelineAsync === 'function') {
          const cullReady = import('./gpu_hiz_cull.mjs').then(({createGpuHiZOcclusionCuller}) =>
            createGpuHiZOcclusionCuller(device, {label: 'f3d-hdr-hiz-cull'}),
          ).then(
            c => {
              if (closed()) { c.dispose(); throw terminal; }
              hizCuller = c;
              return c;
            },
            err => { if (closed()) throw terminal; throw err; },
          );
          await wait(cullReady);
          live();
        }
      }
      const sceneRendererOptions = useThinMrtTarget
        ? Object.freeze({
            ...offscreen.rendererOptions,
            mrtGbuffer: Object.freeze({
              mode: mrtPlan.hasSeparateEmissive ? 'extended' : 'core',
              deferredIndirect: true,
            }),
          })
        : offscreen.rendererOptions;
      const acquisition = Promise.resolve(createRenderer(device, sceneRendererOptions, {signal})).then(value => {
        if (closed()) { value?.dispose?.(); throw terminal; }
        renderer = value;
        if (!value || ['render', 'dispose', 'whenIdle'].some(key => typeof value[key] !== 'function'))
          fail('FACTORY', 'Scene factory must return render, dispose and whenIdle');
        return value;
      });
      await wait(acquisition); live();
      return api;
    } catch (error) { stop(error); throw error; }
  }, session);
}
