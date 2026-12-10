/** Opaque whole-image HDR canvas composition, not per-material tone mapping.
 * The factory supplies a synchronous linear-sRGB renderer; this owner renders
 * into the selected linear texture format (optionally MSAA), then runs the existing output pass onto
 * the same-turn canvas texture. No readback, texture copy or frame loop.
 */
import {waitForGpuWork} from './gpu_device_loss.mjs';
import {createGpuCanvasRenderer} from './gpu_canvas_renderer.mjs';
import {createGpuRenderTarget} from './gpu_render_target.mjs';
import {createGpuAnimationBloom} from './animation_bloom.mjs';
import {ANIMATION_DITHER_MODES, animationOutputSettings, animationOutputColorMatrix, createGpuAnimationOutput} from './animation_output.mjs';
import {createGpuVisualQualityPipeline, extractVisualCameraAndLightParams} from './gpu_visual_pipeline.mjs';
import {createGpuTextureVisualPipeline} from './gpu_texture_visual_pipeline.mjs';
import {createGpuAutoExposure} from './gpu_auto_exposure.mjs';
import {resolveVisualPreset} from './visual_preset.mjs';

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
    'dither', 'visualPreset', 'visualPipeline', 'reversedDepthBuffer', 'skyBackdrop'], 'HDR canvas');
  if (typeof createRenderer !== 'function') fail('FACTORY', 'Expected a linear-scene renderer factory');
  const {renderTarget = {}, output = {}, outputColorSpace, outputColorMatrix: selectedMatrix,
    sourceOutput = false, visualPreset, visualPipeline: borrowedVisualPipeline = null,
    reversedDepthBuffer = false, skyBackdrop = false, ...rest} = all;
  if (typeof reversedDepthBuffer !== 'boolean')
    fail('OPTIONS', 'Expected boolean reversedDepthBuffer');
  if (typeof skyBackdrop !== 'boolean')
    fail('OPTIONS', 'Expected boolean skyBackdrop');
  const resolvedPreset = visualPreset !== undefined
    ? resolveVisualPreset(visualPreset)
    : borrowedVisualPipeline && !borrowedVisualPipeline.isParity
      ? resolveVisualPreset(borrowedVisualPipeline.preset)
      : null;
  const activePreset = resolvedPreset && !resolvedPreset.isParity ? resolvedPreset : null;
  const {dither = activePreset ? activePreset.output.dither : 'none', ...session} = rest;
  const outputColorMatrix = animationOutputColorMatrix(selectedMatrix);
  const hdr = {format: 'rgba16float', depthFormat: 'depth24plus', sampleCount: 1, maxBytes: 256 * 1024 * 1024,
    ...capture(renderTarget, ['format', 'depthFormat', 'sampleCount', 'maxBytes', 'label'], 'HDR target')};
  if (!['rgba8unorm', 'rgba16float', 'rgba32float'].includes(hdr.format))
    fail('OPTIONS', 'Expected a linear RGBA output buffer format');
  if (![null, 'depth24plus', 'depth32float', 'depth24plus-stencil8'].includes(hdr.depthFormat) || ![1, 4].includes(hdr.sampleCount))
    fail('OPTIONS', 'Expected optional depth24plus/depth32float/depth24plus-stencil8 and one or four scene samples');
  if (!Number.isSafeInteger(hdr.maxBytes) || hdr.maxBytes < 1 || (hdr.label !== undefined && typeof hdr.label !== 'string'))
    fail('OPTIONS', 'Invalid HDR target budget or label');
  const target = capture(session.target ?? {}, ['format', 'depthFormat', 'sampleCount', 'alphaMode', 'srgbView',
    'maxBytes', 'width', 'height', 'toneMappingMode', 'colorSpace'], 'presentation target');
  if (outputColorSpace !== undefined && !['linear', 'srgb'].includes(outputColorSpace) || typeof sourceOutput !== 'boolean')
    fail('OPTIONS', 'Expected a linear/sRGB output transfer and boolean source-output selection');
  if (!ANIMATION_DITHER_MODES.includes(dither))
    fail('OPTIONS', `Unknown dither mode: ${dither}`);
  // A premultiplied canvas composites over the page. The linear scene target is
  // cleared/blended into premultiplied values (straight-alpha blending over a
  // premultiplied clear), so the output pass reads premultiplied input and
  // stores premultiplied output after the transfer function.
  const transparent = target.alphaMode === 'premultiplied';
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
  return createGpuCanvasRenderer(canvas, async (device, presentation, {signal}) => {
    let offscreen = null, finalOutput = null, renderer = null;
    let activeVisualPipeline = null, ownsVisualPipeline = false, visualBloom = null, autoExposure = null;
    let visualOut = null, bloomOut = null, visualTargetW = 0, visualTargetH = 0;
    let visualFrameIndex = 0, lastVisualResult = null;
    const visualCameraState = {initialized: false};
    const retiredVisualTextures = new Set();
    let outputProfile = {outputColorSpace: outputColorSpace ?? (target.srgbView === false ? 'linear' : 'srgb'),
      outputColorMatrix, sourceOutput, dither};
    let defaults = defaultsFor(sourceOutput);
    let disposed = false, terminal = null, busy = false, preparing = false;
    let rejectStopped;
    const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
    const closed = () => disposed || terminal !== null;
    const wait = promise => waitForGpuWork(promise, stopped);
    const aborted = () => stop(signal.reason ?? new GpuHdrCanvasError('ABORTED', 'HDR owner stopped'));
    function destroyVisualTargetsNow() {
      const a = visualOut, b = bloomOut;
      visualOut = bloomOut = null; visualTargetW = visualTargetH = 0;
      try { a?.destroy?.(); } finally { b?.destroy?.(); }
      for (const tex of retiredVisualTextures) {
        retiredVisualTextures.delete(tex);
        try { tex.destroy?.(); } catch {}
      }
    }
    function ensureVisualTargets(width, height) {
      if (visualTargetW === width && visualTargetH === height &&
          (!activeVisualPipeline || visualOut) && (!visualBloom || bloomOut)) return;
      const oldA = visualOut, oldB = bloomOut;
      let nextA = null, nextB = null;
      try {
        if (activeVisualPipeline) {
          nextA = device.createTexture({
            label: 'F3D HDR visual quality output',
            size: {width, height},
            format: 'rgba16float',
            usage: 4 | 16,
          });
        }
        if (visualBloom) {
          nextB = device.createTexture({
            label: 'F3D HDR visual bloom output',
            size: {width, height},
            format: 'rgba16float',
            usage: 4 | 16,
          });
        }
      } catch (err) {
        nextA?.destroy?.();
        nextB?.destroy?.();
        throw err;
      }
      visualOut = nextA;
      bloomOut = nextB;
      visualTargetW = width;
      visualTargetH = height;
      const retire = [oldA, oldB].filter(Boolean);
      if (retire.length) {
        for (const t of retire) retiredVisualTextures.add(t);
        device.queue.onSubmittedWorkDone?.().finally(() => {
          for (const t of retire) {
            if (retiredVisualTextures.delete(t)) {
              try { t.destroy?.(); } catch {}
            }
          }
        }).catch(() => {});
      }
    }
    function release() {
      signal.removeEventListener('abort', aborted);
      const a = renderer, b = finalOutput, c = offscreen, d = visualBloom, e = autoExposure;
      const vp = ownsVisualPipeline ? activeVisualPipeline : null;
      renderer = finalOutput = offscreen = visualBloom = autoExposure = activeVisualPipeline = null;
      ownsVisualPipeline = false;
      destroyVisualTargetsNow();
      try { a?.dispose?.(); } finally {
        try { e?.dispose?.(); } finally {
          try { d?.dispose?.(); } finally {
            try { vp?.dispose?.(); } finally {
              try { b?.dispose(); } finally { c?.dispose(); }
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
      return createGpuAnimationOutput(device, {...defaultsFor(profile.sourceOutput), format, ...profile, ...(useAutoExp ? {autoExposure: true} : {}), signal}).then(value => {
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
        ...(activePreset ? {
          visualPreset: activePreset.name,
          visualPipelineKind: activeVisualPipeline?.zeroStorageIngress ? 'texture-native' : 'buffer-legacy',
          visualPasses: lastVisualResult?.passesDispatched ?? 0,
          visualBloomMode: visualBloom?.mode ?? null,
          autoExposureEnabled: Boolean(autoExposure && !autoExposure.disposed),
        } : {}),
        defaults}); },
      render(input, frame, texture) {
        live(); if (busy || preparing) fail('REENTRANT', 'HDR rendering cannot overlap another operation');
        busy = true;
        try {
          const {output: selectedOutput = {}, outputEnabled = true} = frame;
          if (typeof outputEnabled !== 'boolean') fail('FRAME', 'Expected a boolean output selection');
          // The borrowed canvas views are lazy. Keep their getters untouched
          // until the inner scene has submitted successfully; a preparation
          // boundary must leave the previous presentation intact.
          const sceneFrame = Object.fromEntries(Object.keys(frame)
            .filter(key => !['output', 'outputEnabled', 'colorView', 'depthView', 'resolveTarget'].includes(key))
            .map(key => [key, frame[key]]));
          const selected = animationOutputSettings(capture(selectedOutput, OUTPUT_KEYS, 'frame output'), defaults);
          if (frame.depthView || frame.resolveTarget) fail('ATTACHMENT', 'Final HDR presentation must be depthless and single-sample');
          // The linear target persists between calls, so source color/depth/
          // stencil loads retain its prior contents before the final output pass.
          const clear = sceneFrame.clearColor ?? [0, 0, 0, 1];
          if ((!Array.isArray(clear) && !ArrayBuffer.isView(clear)) || clear.length !== 4)
            fail('FRAME', 'Expected an opaque RGBA clear color');
          sceneFrame.clearColor = Array.from(clear);
          if (sceneFrame.clearColor.some((v, i) => typeof v !== 'number' || !Number.isFinite(Math.fround(v)) ||
              v < 0 && (!outputProfile.sourceOutput || i === 3)) || sceneFrame.clearColor[3] > 1 ||
              (!transparent && sceneFrame.clearColor[3] !== 1)) fail('FRAME', 'Opaque HDR canvas clear alpha must be one');
          live();
          offscreen.resize(canvas.width, canvas.height);
          offscreen.withFrame((attachments, source, handles) => {
            let taaJitter = null;
            if (activeVisualPipeline) {
              const [jx, jy] = activeVisualPipeline.jitterForFrame(visualFrameIndex);
              if (jx !== 0 || jy !== 0) {
                const vp = sceneFrame.viewport;
                const hasVp = (Array.isArray(vp) || ArrayBuffer.isView(vp)) && vp.length >= 4 && vp[2] > 0 && vp[3] > 0;
                const jW = hasVp ? vp[2] : source.width;
                const jH = hasVp ? vp[3] : source.height;
                taaJitter = [jx, jy, jW, jH];
              }
            }
            const result = taaJitter
              ? renderer.render(input, {...sceneFrame, ...attachments}, source, handles.depth, taaJitter)
              : renderer.render(input, {...sceneFrame, ...attachments}, source, handles.depth);
            if (result && typeof result.then === 'function') {
              Promise.resolve(result).catch(() => {});
              fail('ASYNC_RENDER', 'Scene rendering must submit synchronously');
            }
            live();
            // Even a filtered source output pass acquires its canvas target.
            // Only its quad draw is suppressed; successful empty passes retain
            // the same presentation lifecycle as the pinned renderer.
            const target = typeof texture === 'function' ? texture() : texture;
            if (outputEnabled) {
              let presentSource = source;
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
                  const enc = device.createCommandEncoder({label: 'F3D HDR visual quality'});
                  const camLight = extractVisualCameraAndLightParams(input, visualCameraState);
                  lastVisualResult = activeVisualPipeline.executeTextureFrame(enc, {
                    ...camLight,
                    reversedZ: reversedDepthBuffer,
                    enableSkyBackdrop: skyBackdrop,
                    ...(activeVisualPipeline.zeroStorageIngress ? {hdrPassThrough: true} : {}),
                    colorTexture: presentSource,
                    depthTexture: depthTex,
                    targetTexture: visualOut,
                    frameIndex: visualFrameIndex++,
                  });
                  device.queue.submit([enc.finish()]);
                  presentSource = visualOut;
                }
                if (visualBloom) {
                  visualBloom.render({source: presentSource, target: bloomOut});
                  presentSource = bloomOut;
                }
              }
              if (autoExposure && !autoExposure.disposed) {
                const expEnc = device.createCommandEncoder({label: 'F3D HDR auto-exposure'});
                autoExposure.dispatchTexture(expEnc, presentSource, {timestamp: frame.timestamp});
                device.queue.submit([expEnc.finish()]);
              }
              finalOutput.render({
                source: presentSource,
                target,
                ...selected,
                ...(autoExposure && !autoExposure.disposed ? {autoExposureBuffer: autoExposure.stateBuffer} : {}),
                timestamp: frame.timestamp,
              });
            }
          });
          live(); return api;
        } catch (error) { return childFailure(error); }
        finally { busy = false; if (closed()) release(); }
      },
      withFramebufferTexture(callback, {width, height, depth = false}) {
        live(); if (busy || preparing) fail('REENTRANT', 'HDR framebuffer copies cannot overlap another operation');
        busy = true;
        try {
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
      offscreen = createGpuRenderTarget(device, {
        ...hdr,
        ...(wantSampleDepth ? {sampleDepth: true} : {}),
        width: canvas.width,
        height: canvas.height,
      });
      if (activePreset && activePreset.exposure?.auto && typeof device.createComputePipelineAsync === 'function') {
        const expReady = createGpuAutoExposure(device, activePreset.exposure).then(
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
          const vpReady = (skyBackdrop
            ? createGpuVisualQualityPipeline(device, {
                visualPreset: activePreset.name,
                outputFormat: 'rgba16float',
              })
            : createGpuTextureVisualPipeline(device, {
                visualPreset: activePreset.name,
                outputFormat: 'rgba16float',
                enableAutoExposure: false,
              })
          ).then(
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
        if (activePreset.bloom.strength > 0) {
          const bloomReady = createGpuAnimationBloom(device, {
            mode: activePreset.bloom.mode,
            threshold: activePreset.bloom.threshold,
            softKnee: activePreset.bloom.softKnee,
            strength: activePreset.bloom.strength,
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
      }
      const acquisition = Promise.resolve(createRenderer(device, offscreen.rendererOptions, {signal})).then(value => {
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
