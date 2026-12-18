/**
 * OPT-IN (`--visual-preset studio|cinematic`, `isParity: false`) Fail-Safe Idle
 * Progressive Refinement & Converged-Frame Reuse ("Cycles Viewport" Settling) (`F3D-VQ2.14`).
 *
 * When a scene, camera, probe lighting, materials, viewport, renderScale, and auto-exposure
 * are completely stationary:
 *   1. Frames `1 .. maxSamples - 1` (default `maxSamples = 64`) advance stochastic jitter
 *      (`frameIndex`) while switching TSR resolve to an exact unbiased `1 / (progressiveN + 1)`
 *      running mean without variance clipping — converging to a crisp 64-spp supersampled still.
 *   2. Once `samples >= maxSamples` (`converged === true`), scene rasterization and all VQ
 *      compute passes are skipped (`0` scene draws!) and the retained converged HDR texture is
 *      re-presented onto the freshly acquired canvas swapchain texture (safe on Safari WebKit).
 *
 * Strict Fail-Safe & Honesty Contract:
 *   - Strictly disabled under `--visual-preset parity` and `--visual-idle-refine off`.
 *   - Any active `VideoTexture`, `CanvasTexture`, `ShaderMaterial`, custom `onBeforeRender` /
 *     `onBeforeCompile` hook, `NodeFrame`, `ArrayCamera`, `overrideMaterial`, or untracked
 *     external mutation immediately disqualifies idle (`progressiveN = 0`, `converged = false`).
 *   - Any camera, object, bone, morph, geometry, material, texture, light, environment, fog,
 *     renderScale, toneMapping, or canvas resize mutation breaks idle on frame 0 with zero lag.
 *   - `renderer.info.render.drawCalls` reports actual GPU draws (`0` on reused frozen frames)
 *     and `renderer.info.f3d.idle` transparently reports state. Excluded from throughput claims.
 */

export const IDLE_REFINEMENT_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  excludedFromThroughputBenchmarks: true,
  defaultMaxSamples: 64,
  defaultExposureEpsilon: 1e-3,
  presets: Object.freeze(['studio', 'cinematic']),
});

// Fast 2-lane 32-bit FNV-1a mixer (zero allocations per frame, collision-safe for quiescence hashing)
class Hasher {
  constructor() {
    this.h1 = 0x811c9dc5;
    this.h2 = 0x9e3779b9;
    this._f32 = new Float32Array(1);
    this._u32 = new Uint32Array(this._f32.buffer);
  }
  reset() {
    this.h1 = 0x811c9dc5;
    this.h2 = 0x9e3779b9;
  }
  u32(v) {
    const x = v >>> 0;
    this.h1 = Math.imul(this.h1 ^ x, 0x01000193) >>> 0;
    this.h2 = Math.imul(this.h2 ^ ((x >>> 16) | ((x & 0xffff) << 16)), 0x85ebca6b) >>> 0;
  }
  f32(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) {
      this.u32(0x7fc00000);
      return;
    }
    this._f32[0] = n === 0 ? 0 : n; // canonicalize -0 -> +0
    this.u32(this._u32[0]);
  }
  str(s) {
    if (!s) {
      this.u32(0);
      return;
    }
    const str = String(s);
    this.u32(str.length);
    for (let i = 0; i < str.length; i++) {
      this.u32(str.charCodeAt(i));
    }
  }
  arrayF32(arr, limit = arr?.length ?? 0) {
    if (!arr) {
      this.u32(0);
      return;
    }
    const len = Math.min(arr.length, limit);
    this.u32(len);
    for (let i = 0; i < len; i++) this.f32(arr[i]);
  }
  digest() {
    return `${this.h1.toString(16).padStart(8, '0')}:${this.h2.toString(16).padStart(8, '0')}`;
  }
}

const TEXTURE_KEYS = Object.freeze([
  'map', 'alphaMap', 'aoMap', 'bumpMap', 'displacementMap', 'emissiveMap',
  'envMap', 'lightMap', 'metalnessMap', 'normalMap', 'roughnessMap',
  'specularMap', 'specularColorMap', 'specularIntensityMap',
  'clearcoatMap', 'clearcoatNormalMap', 'clearcoatRoughnessMap',
  'sheenColorMap', 'sheenRoughnessMap', 'transmissionMap', 'thicknessMap',
  'iridescenceMap', 'iridescenceThicknessMap', 'anisotropyMap', 'matcap',
  'gradientMap',
]);

function checkTextureFailSafe(tex) {
  if (!tex || typeof tex !== 'object') return null;
  if (tex.isVideoTexture === true) return 'video-texture';
  if (tex.isCanvasTexture === true) return 'canvas-texture';
  if (tex.isDataTexture !== true && tex.source?.data && typeof HTMLVideoElement !== 'undefined' && tex.source.data instanceof HTMLVideoElement) {
    return 'video-texture';
  }
  return null;
}

function hashTexture(h, tex) {
  if (!tex || typeof tex !== 'object') {
    h.u32(0);
    return null;
  }
  const fail = checkTextureFailSafe(tex);
  if (fail) return fail;
  h.u32(tex.id ?? 1);
  h.u32(tex.version ?? 0);
  h.u32(tex.source?.version ?? 0);
  h.u32(tex.mapping ?? 0);
  h.f32(tex.rotation ?? 0);
  if (tex.offset) { h.f32(tex.offset.x); h.f32(tex.offset.y); }
  if (tex.repeat) { h.f32(tex.repeat.x); h.f32(tex.repeat.y); }
  if (tex.center) { h.f32(tex.center.x); h.f32(tex.center.y); }
  return null;
}

function hashColor(h, c) {
  if (!c || typeof c !== 'object') {
    h.u32(0);
    return;
  }
  h.f32(c.r ?? 0);
  h.f32(c.g ?? 0);
  h.f32(c.b ?? 0);
}

/**
 * Inspects a Three.js scene/camera/render configuration (strictly read-only, zero mutation)
 * to determine whether the frame is eligible for idle progressive refinement and produce
 * a deterministic quiescence signature.
 */
export function inspectSceneQuiescence(scene, camera, {
  three = null,
  enabled = true,
  overrideMaterial = null,
  nodeFrame = null,
  width = 0,
  height = 0,
  pixelRatio = 1,
  renderScale = 1.0,
  toneMapping = 0,
  toneMappingExposure = 1.0,
  outputColorSpace = 'srgb',
  clearColor = null,
  clearAlpha = 1.0,
  viewport = null,
  scissor = null,
  scissorTest = false,
  shadowMapEnabled = false,
  agxLook = 'none',
  dof = null,
  studioGround = false,
  externalDirty = false,
  hasher = new Hasher(),
} = {}) {
  if (!enabled) return { eligible: false, reason: 'disabled', signature: null };
  if (externalDirty) return { eligible: false, reason: 'external-input', signature: null };
  if (!scene || !camera) return { eligible: false, reason: 'missing-scene-or-camera', signature: null };
  if (camera.isArrayCamera) return { eligible: false, reason: 'array-camera', signature: null };
  if (overrideMaterial != null) return { eligible: false, reason: 'override-material', signature: null };
  if (nodeFrame?.draws?.length > 0) return { eligible: false, reason: 'node-frame', signature: null };
  if (nodeFrame?.visualSelection === null) return { eligible: false, reason: 'unknown-visibility', signature: null };

  const objProtoBefore = three?.Object3D?.prototype?.onBeforeRender;
  const objProtoAfter = three?.Object3D?.prototype?.onAfterRender;
  const matProtoBefore = three?.Material?.prototype?.onBeforeRender;
  const matProtoCompile = three?.Material?.prototype?.onBeforeCompile;

  hasher.reset();
  // A queued render can observe a different selection from the live objects
  // by the time the renderer checks for reuse.
  const selection = nodeFrame?.visualSelection;
  if (selection) {
    hasher.u32(selection.length);
    for (let i = 0; i < selection.length; i++) hasher.u32(selection[i]);
  }
  // Frame & presentation state
  hasher.u32(width);
  hasher.u32(height);
  hasher.f32(pixelRatio);
  hasher.f32(renderScale);
  hasher.u32(typeof toneMapping === 'number' ? toneMapping : 0);
  hasher.f32(toneMappingExposure);
  hasher.str(outputColorSpace);
  hasher.str(agxLook);
  hasher.u32(shadowMapEnabled ? 1 : 0);
  hasher.u32(studioGround ? 1 : 0);
  if (dof && dof.enabled !== false) {
    hasher.u32(1);
    hasher.f32(dof.focusDistance ?? 0);
    hasher.f32(dof.fStop ?? 0);
    hasher.f32(dof.focalLengthMm ?? 50);
  } else {
    hasher.u32(0);
  }
  hashColor(hasher, clearColor);
  hasher.f32(clearAlpha);
  if (viewport) {
    hasher.f32(viewport.x ?? viewport[0] ?? 0);
    hasher.f32(viewport.y ?? viewport[1] ?? 0);
    hasher.f32(viewport.z ?? viewport[2] ?? 0);
    hasher.f32(viewport.w ?? viewport[3] ?? 0);
  }
  hasher.u32(scissorTest ? 1 : 0);
  if (scissorTest && scissor) {
    hasher.f32(scissor.x ?? scissor[0] ?? 0);
    hasher.f32(scissor.y ?? scissor[1] ?? 0);
    hasher.f32(scissor.z ?? scissor[2] ?? 0);
    hasher.f32(scissor.w ?? scissor[3] ?? 0);
  }

  // Camera state (hash BOTH local TRS and world/projection matrices so moves before updateMatrixWorld break idle on frame 0!)
  hasher.u32(camera.id ?? 0);
  hasher.u32(camera.layers?.mask ?? 1);
  if (camera.position) { hasher.f32(camera.position.x); hasher.f32(camera.position.y); hasher.f32(camera.position.z); }
  if (camera.quaternion) { hasher.f32(camera.quaternion.x); hasher.f32(camera.quaternion.y); hasher.f32(camera.quaternion.z); hasher.f32(camera.quaternion.w); }
  if (camera.scale) { hasher.f32(camera.scale.x); hasher.f32(camera.scale.y); hasher.f32(camera.scale.z); }
  hasher.arrayF32(camera.matrixWorld?.elements, 16);
  hasher.arrayF32(camera.projectionMatrix?.elements, 16);
  hasher.f32(camera.near ?? 0);
  hasher.f32(camera.far ?? 0);
  hasher.f32(camera.zoom ?? 1);
  hasher.f32(camera.fov ?? 0);
  hasher.f32(camera.aspect ?? 0);
  hasher.f32(camera.left ?? 0);
  hasher.f32(camera.right ?? 0);
  hasher.f32(camera.top ?? 0);
  hasher.f32(camera.bottom ?? 0);

  // Scene background, environment, fog
  if (scene.background?.isColor) {
    hasher.u32(1);
    hashColor(hasher, scene.background);
  } else if (scene.background?.isTexture) {
    hasher.u32(2);
    const bgFail = hashTexture(hasher, scene.background);
    if (bgFail) return { eligible: false, reason: `background-${bgFail}`, signature: null };
  } else {
    hasher.u32(0);
  }
  hasher.f32(scene.backgroundIntensity ?? 1);
  hasher.f32(scene.backgroundBlurriness ?? 0);
  if (scene.backgroundRotation) {
    hasher.f32(scene.backgroundRotation.x);
    hasher.f32(scene.backgroundRotation.y);
    hasher.f32(scene.backgroundRotation.z);
  }

  if (scene.environment?.isTexture) {
    const envFail = hashTexture(hasher, scene.environment);
    if (envFail) return { eligible: false, reason: `environment-${envFail}`, signature: null };
  } else {
    hasher.u32(0);
  }
  hasher.f32(scene.environmentIntensity ?? 1);
  if (scene.environmentRotation) {
    hasher.f32(scene.environmentRotation.x);
    hasher.f32(scene.environmentRotation.y);
    hasher.f32(scene.environmentRotation.z);
  }

  if (scene.fog) {
    hasher.u32(scene.fog.isFogExp2 ? 2 : 1);
    hashColor(hasher, scene.fog.color);
    hasher.f32(scene.fog.near ?? 0);
    hasher.f32(scene.fog.far ?? 0);
    hasher.f32(scene.fog.density ?? 0);
  } else {
    hasher.u32(0);
  }

  // Iterative DFS over visible scene graph (zero recursion overhead)
  const stack = [scene];
  while (stack.length > 0) {
    const obj = stack.pop();
    if (!obj || obj.visible === false) continue;

    // Check custom object render hooks
    if (objProtoBefore && obj.onBeforeRender && obj.onBeforeRender !== objProtoBefore) {
      return { eligible: false, reason: 'object-callback', signature: null };
    }
    if (objProtoAfter && obj.onAfterRender && obj.onAfterRender !== objProtoAfter) {
      return { eligible: false, reason: 'object-callback', signature: null };
    }
    // Even without `three` reference, detect own-property custom hooks
    if (!objProtoBefore && (Object.hasOwn(obj, 'onBeforeRender') || Object.hasOwn(obj, 'onAfterRender'))) {
      return { eligible: false, reason: 'object-callback', signature: null };
    }

    hasher.u32(obj.id ?? 0);
    hasher.u32(obj.layers?.mask ?? 1);
    hasher.u32(obj.renderOrder ?? 0);
    hasher.u32(obj.castShadow ? 1 : 0);
    hasher.u32(obj.receiveShadow ? 1 : 0);
    if (obj.position) { hasher.f32(obj.position.x); hasher.f32(obj.position.y); hasher.f32(obj.position.z); }
    if (obj.quaternion) { hasher.f32(obj.quaternion.x); hasher.f32(obj.quaternion.y); hasher.f32(obj.quaternion.z); hasher.f32(obj.quaternion.w); }
    if (obj.scale) { hasher.f32(obj.scale.x); hasher.f32(obj.scale.y); hasher.f32(obj.scale.z); }
    if (obj.matrixAutoUpdate === false && obj.matrix?.elements) hasher.arrayF32(obj.matrix.elements, 16);
    hasher.arrayF32(obj.matrixWorld?.elements, 16);

    if (obj.morphTargetInfluences?.length) {
      hasher.arrayF32(obj.morphTargetInfluences);
    }
    if (obj.isInstancedMesh) {
      hasher.u32(obj.count ?? 0);
      hasher.u32(obj.instanceMatrix?.version ?? 0);
      hasher.u32(obj.instanceColor?.version ?? 0);
    }
    if (obj.isSkinnedMesh && obj.skeleton) {
      hasher.u32(obj.skeleton.bones?.length ?? 0);
      if (obj.skeleton.boneMatrices) {
        hasher.arrayF32(obj.skeleton.boneMatrices);
      }
    }

    if (obj.isLight) {
      hasher.u32(0x4c494748);
      hasher.f32(obj.intensity ?? 0);
      hashColor(hasher, obj.color);
      if (obj.groundColor) hashColor(hasher, obj.groundColor);
      hasher.f32(obj.distance ?? 0);
      hasher.f32(obj.decay ?? 0);
      hasher.f32(obj.angle ?? 0);
      hasher.f32(obj.penumbra ?? 0);
      if (obj.target?.matrixWorld?.elements) {
        hasher.arrayF32(obj.target.matrixWorld.elements, 16);
      }
      if (obj.shadow) {
        hasher.f32(obj.shadow.bias ?? 0);
        hasher.f32(obj.shadow.normalBias ?? 0);
        hasher.f32(obj.shadow.radius ?? 0);
      }
    }

    const geom = obj.geometry;
    if (geom) {
      hasher.u32(geom.id ?? 0);
      hasher.u32(geom.drawRange?.start ?? 0);
      hasher.u32(geom.drawRange?.count ?? 0);
      if (geom.index) hasher.u32(geom.index.version ?? 0);
      if (geom.attributes) {
        for (const key in geom.attributes) {
          const attr = geom.attributes[key];
          if (attr) hasher.u32(attr.version ?? 0);
        }
      }
    }

    const mats = Array.isArray(obj.material) ? obj.material : (obj.material ? [obj.material] : null);
    if (mats) {
      for (let i = 0; i < mats.length; i++) {
        const m = mats[i];
        if (!m) continue;
        if (m.isShaderMaterial || m.isRawShaderMaterial) {
          return { eligible: false, reason: 'shader-material', signature: null };
        }
        if (matProtoBefore && m.onBeforeRender && m.onBeforeRender !== matProtoBefore) {
          return { eligible: false, reason: 'material-callback', signature: null };
        }
        if (matProtoCompile && m.onBeforeCompile && m.onBeforeCompile !== matProtoCompile) {
          return { eligible: false, reason: 'material-callback', signature: null };
        }
        if (!matProtoBefore && (Object.hasOwn(m, 'onBeforeRender') || Object.hasOwn(m, 'onBeforeCompile'))) {
          return { eligible: false, reason: 'material-callback', signature: null };
        }

        hasher.u32(m.id ?? 0);
        hasher.u32(m.version ?? 0);
        hasher.u32(m.visible === false ? 0 : 1);
        hasher.u32(m.transparent ? 1 : 0);
        hasher.f32(m.opacity ?? 1);
        hasher.f32(m.alphaTest ?? 0);
        hasher.f32(m.roughness ?? 0);
        hasher.f32(m.metalness ?? 0);
        hasher.f32(m.emissiveIntensity ?? 1);
        hasher.f32(m.envMapIntensity ?? 1);
        hasher.f32(m.clearcoat ?? 0);
        hasher.f32(m.clearcoatRoughness ?? 0);
        hasher.f32(m.transmission ?? 0);
        hasher.f32(m.thickness ?? 0);
        hasher.f32(m.attenuationDistance ?? 0);
        hasher.f32(m.ior ?? 1.5);
        hashColor(hasher, m.color);
        hashColor(hasher, m.emissive);
        if (m.attenuationColor) hashColor(hasher, m.attenuationColor);

        for (let t = 0; t < TEXTURE_KEYS.length; t++) {
          const tex = m[TEXTURE_KEYS[t]];
          if (tex) {
            const fail = hashTexture(hasher, tex);
            if (fail) return { eligible: false, reason: fail, signature: null };
          }
        }
      }
    }

    const children = obj.children;
    if (children && children.length > 0) {
      for (let c = children.length - 1; c >= 0; c--) {
        stack.push(children[c]);
      }
    }
  }

  return { eligible: true, reason: 'ok', signature: hasher.digest() };
}

/**
 * Stateful fail-safe idle progressive refinement tracker (`F3D-VQ2.14`).
 * Tracks quiescence across frames, enforces auto-exposure convergence before locking,
 * ramps `progressiveN` from `0 .. maxSamples - 1`, and signals `converged = true` at `maxSamples`.
 */
export function createIdleRefinementTracker({
  enabled = true,
  maxSamples = IDLE_REFINEMENT_POLICY.defaultMaxSamples,
  exposureEpsilon = IDLE_REFINEMENT_POLICY.defaultExposureEpsilon,
} = {}) {
  const effEnabled = Boolean(enabled);
  const effMaxSamples = Math.max(2, Math.min(256, Math.floor(Number(maxSamples) || 64)));
  const effEps = Math.max(1e-6, Number(exposureEpsilon) || 1e-3);
  const hasher = new Hasher();

  let lastSignature = null;
  let samples = 0;
  let converged = false;
  let lastReason = effEnabled ? 'init' : 'disabled';
  let reusedFrames = 0;

  function reset(reason = 'reset') {
    lastSignature = null;
    samples = 0;
    converged = false;
    lastReason = reason;
  }

  function snapshot(active, progressiveN, reason) {
    return Object.freeze({
      enabled: effEnabled,
      active,
      converged,
      progressiveN,
      samples,
      maxSamples: effMaxSamples,
      reusedFrames,
      reason,
      isParity: false,
      allowParityBenchmarkClaim: false,
      excludedFromThroughputBenchmarks: true,
    });
  }

  return {
    get enabled() { return effEnabled; },
    get maxSamples() { return effMaxSamples; },
    get converged() { return converged; },
    get samples() { return samples; },
    get reusedFrames() { return reusedFrames; },
    reset,
    /**
     * Evaluates a pre-computed inspection result (useful in unit tests and low-level harnesses).
     */
    advance({
      eligible = false,
      reason = 'ineligible',
      signature = null,
      probeGiUpdating = false,
      exposureDelta = null,
      exposureConverged = true,
    } = {}) {
      if (!effEnabled) {
        reset('disabled');
        return snapshot(false, 0, 'disabled');
      }
      if (!eligible || !signature) {
        reset(reason || 'ineligible');
        return snapshot(false, 0, lastReason);
      }
      if (signature !== lastSignature) {
        lastSignature = signature;
        samples = 0;
        converged = false;
        lastReason = 'scene-changed';
        return snapshot(false, 0, lastReason);
      }

      // Static source inputs do not imply a finished frame. Reusing the
      // output here would also stop the remaining probe captures and bounces.
      const expSettled = exposureConverged !== false &&
        (exposureDelta === null || exposureDelta === undefined || Math.abs(exposureDelta) < effEps);
      if (probeGiUpdating || !expSettled) {
        samples = 0;
        converged = false;
        lastReason = probeGiUpdating ? 'probe-gi-updating' : 'auto-exposure-adapting';
        return snapshot(false, 0, lastReason);
      }

      if (samples >= effMaxSamples) {
        converged = true;
        reusedFrames += 1;
        lastReason = 'converged-reuse';
        return snapshot(true, effMaxSamples, lastReason);
      }

      samples += 1;
      if (samples >= effMaxSamples) {
        converged = true;
        lastReason = 'converging-final-sample';
        return snapshot(true, effMaxSamples - 1, lastReason);
      }
      converged = false;
      lastReason = 'accumulating';
      return snapshot(true, samples, lastReason);
    },
    /**
     * Convenience entry point for `WebGPURenderer`: inspects `scene` & `camera` read-only
     * and advances the idle refinement state machine in one call.
     */
    evaluateScene(scene, camera, opts = {}) {
      if (!effEnabled) {
        reset('disabled');
        return snapshot(false, 0, 'disabled');
      }
      const insp = inspectSceneQuiescence(scene, camera, { ...opts, enabled: true, hasher });
      return this.advance({
        eligible: insp.eligible,
        reason: insp.reason,
        signature: insp.signature,
        probeGiUpdating: opts.probeGiUpdating,
        exposureDelta: opts.exposureDelta ?? null,
        exposureConverged: opts.exposureConverged ?? true,
      });
    },
  };
}
