/** Explicit r186 projected shadows over the existing depth/color renderers.
 * Owns a private native map, never light.shadow.map or the borrowed geometry.
 * Source camera controls are retained; filtering is the core fixed 3x3 PCF
 * profile, not a claim of WebGLRenderer shadow-map/filter equivalence.
 */
import {createGpuAnimationShadowMap} from './animation_shadow.mjs';
import {waitForGpuWork} from './gpu_device_loss.mjs';

// Snap orthographic directional/cascade light clip matrix origin to integer shadow-map texels
// (kept dependency-free so three_shadows.mjs retains its minimal package closure).
function snapOrthoShadowClip(elements, width, height) {
  const out = Float64Array.from(elements);
  const w = Math.abs(out[15]) > 1e-12 ? out[15] : 1.0;
  const halfW = width * 0.5;
  const halfH = height * 0.5;
  const tx = (out[12] / w) * halfW;
  const ty = (out[13] / w) * halfH;
  out[12] += ((Math.round(tx) - tx) / halfW) * w;
  out[13] += ((Math.round(ty) - ty) / halfH) * w;
  return out;
}

function readWorldPoint(object, fallback) {
  const mw = object?.matrixWorld?.elements;
  const pos = object?.position;
  if (mw && mw.length >= 16) {
    const mwHasTranslation = mw[12] !== 0 || mw[13] !== 0 || mw[14] !== 0;
    const posIsZero = !pos || (pos.x === 0 && pos.y === 0 && pos.z === 0);
    if (object.parent != null || mwHasTranslation || posIsZero) {
      return [mw[12], mw[13], mw[14]];
    }
  }
  if (pos) return [pos.x, pos.y, pos.z];
  return fallback;
}

function unitVec3(x, y, z, fallback) {
  const len = Math.hypot(x, y, z);
  if (len > 1e-12) return [x / len, y / len, z / len];
  return fallback;
}

function projectBoundsAlongDir(bounds, origin, dir) {
  if (!bounds) return null;
  if (bounds.min && bounds.max) {
    let minD = Infinity;
    let maxD = -Infinity;
    const xs = [bounds.min[0], bounds.max[0]];
    const ys = [bounds.min[1], bounds.max[1]];
    const zs = [bounds.min[2], bounds.max[2]];
    for (const x of xs) {
      for (const y of ys) {
        for (const z of zs) {
          const d = (x - origin[0]) * dir[0] + (y - origin[1]) * dir[1] + (z - origin[2]) * dir[2];
          if (d < minD) minD = d;
          if (d > maxD) maxD = d;
        }
      }
    }
    return { minD, maxD };
  }
  if (bounds.center && Number.isFinite(bounds.radius)) {
    const c = bounds.center;
    const d = (c[0] - origin[0]) * dir[0] + (c[1] - origin[1]) * dir[1] + (c[2] - origin[2]) * dir[2];
    return { minD: d - bounds.radius, maxD: d + bounds.radius };
  }
  return null;
}

/**
 * Practical Split Scheme (PSSM, Zhang et al. 2006) 3-Cascade Auto-Fitter for
 * 3-layer `texture_depth_2d_array` (`1024x1024x3` desktop default).
 *
 * Fixes all 4 verified F3D-VQ v1 CSM3 defects:
 * 1. World-space light & target positions read from `matrixWorld.elements[12..14]`.
 * 2. Honors `viewCamera.getEffectiveFOV()` (zoom) and supports `OrthographicCamera`.
 * 3. Extends each fitted slice by +10% overlap (`zFarEff = zFar + 0.1 * (zFar - zNear)`)
 *    so cascade transitions blend seamlessly between two valid cascades with zero white seams.
 * 4. Emits orthographic world-space metadata `(zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)`
 *    and clamps `zPullback` against optional scene caster world bounds along `-lightDir`.
 */
export function computeAutoCsmCascades(light, viewCamera, {
  cascades = 3,
  lambda = 0.72,
  layerWidth,
  layerHeight,
  mapWidth,
  mapHeight,
  minDistance = 0,
  maxDistance,
  receiverFar = 0,
  texelSnap = true,
  overlapRatio = 0.10,
  baseNormalBias = 0,
  casterBounds = null,
  focusCasters = false,
  guardBandStates = null,
  guardBandFactors = [1.12, 1.25, 1.25],
  three,
} = {}) {
  if (!Number.isSafeInteger(cascades) || cascades < 1 || cascades > 3) {
    fail('OPTIONS', 'Auto-CSM supports 1 to 3 cascades');
  }
  const tileW = Math.max(1, layerWidth ?? mapWidth ?? 1024);
  const tileH = Math.max(1, layerHeight ?? mapHeight ?? tileW);
  const near = Math.max(viewCamera?.near ?? 0.1, 1e-3, Math.min(minDistance, viewCamera?.far ?? 100));
  const far = Math.min(Math.max(viewCamera?.far ?? 100, near + 0.1), Math.max(maxDistance ?? 120, near + 1.0));
  const lam = Math.max(0.0, Math.min(1.0, lambda));
  const ovRatio = Math.max(0.0, Math.min(0.4, overlapRatio));

  // 1. PSSM split distances in positive view-space depth [near .. far]
  const splits = [near];
  for (let i = 1; i <= cascades; i++) {
    const p = i / cascades;
    const logSplit = near * Math.pow(far / near, p);
    const uniSplit = near + (far - near) * p;
    splits.push(lam * logSplit + (1.0 - lam) * uniSplit);
  }

  // Only the outer slice needs to reach distant synthesized receivers. Keep
  // the near splits stable and put the final fade beyond the last receiver.
  const lastNear = splits[cascades - 1];
  if (maxDistance == null && receiverFar > lastNear && Number.isFinite(receiverFar)) {
    const reach = lastNear + (receiverFar - lastNear) / (1 - ovRatio);
    splits[cascades] = Math.max(far, Math.min(viewCamera?.far ?? far, reach));
  }

  // 2. Build orthonormal light basis from world-space light -> target
  const lp = readWorldPoint(light, [10, 20, 10]);
  const lt = readWorldPoint(light?.target, [0, 0, 0]);
  const fwd = unitVec3(lt[0] - lp[0], lt[1] - lp[1], lt[2] - lp[2], [0, -1, 0]);
  const upRef = Math.abs(fwd[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0];
  const right = unitVec3(
    fwd[1] * upRef[2] - fwd[2] * upRef[1],
    fwd[2] * upRef[0] - fwd[0] * upRef[2],
    fwd[0] * upRef[1] - fwd[1] * upRef[0],
    [1, 0, 0],
  );
  const [rx, ry, rz] = right;
  const ux = ry * fwd[2] - rz * fwd[1];
  const uy = rz * fwd[0] - rx * fwd[2];
  const uz = rx * fwd[1] - ry * fwd[0];

  // 3. Camera world basis & frustum extents (Perspective with zoom OR Orthographic)
  const cw = viewCamera?.matrixWorld?.elements ?? [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const camPos = [cw[12], cw[13], cw[14]];
  const camRight = unitVec3(cw[0], cw[1], cw[2], [1, 0, 0]);
  const camUp = unitVec3(cw[4], cw[5], cw[6], [0, 1, 0]);
  const camFwd = unitVec3(-cw[8], -cw[9], -cw[10], [0, 0, -1]);

  const isOrtho = viewCamera?.isOrthographicCamera === true;
  const camZoom = Math.max(viewCamera?.zoom ?? 1.0, 1e-4);
  let tanX = 0, tanY = 0;
  let orthoLeft = -1, orthoRight = 1, orthoBottom = -1, orthoTop = 1;
  if (isOrtho) {
    // OrthographicCamera zooms about its frustum midpoint, even off axis.
    const left = viewCamera.left ?? -1, right = viewCamera.right ?? 1;
    const bottom = viewCamera.bottom ?? -1, top = viewCamera.top ?? 1;
    const cx = (left + right) / 2, cy = (bottom + top) / 2;
    const dx = (right - left) / (2 * camZoom), dy = (top - bottom) / (2 * camZoom);
    orthoLeft = cx - dx;
    orthoRight = cx + dx;
    orthoBottom = cy - dy;
    orthoTop = cy + dy;
  } else {
    const effFovDeg = typeof viewCamera?.getEffectiveFOV === 'function'
      ? viewCamera.getEffectiveFOV()
      : (2 * Math.atan(Math.tan(((viewCamera?.fov ?? 60) * Math.PI) / 360) / camZoom) * 180) / Math.PI;
    const aspect = Math.max(viewCamera?.aspect ?? 1.0, 1e-4);
    tanY = Math.tan((effFovDeg * Math.PI) / 360);
    tanX = tanY * aspect;
  }

  const out = [];
  for (let c = 0; c < cascades; c++) {
    const zNear = splits[c];
    const nominalFar = splits[c + 1];
    let overlap = c < cascades - 1 ? ovRatio * (nominalFar - zNear) : 0;
    if (c + 2 < splits.length) {
      overlap = Math.min(overlap, 0.45 * (splits[c + 2] - nominalFar));
    }
    const zFarEff = c < cascades - 1 ? Math.max(nominalFar + overlap, nominalFar + 1e-4) : nominalFar;
    const fadeStart = c < cascades - 1
      ? nominalFar
      : Math.min(nominalFar - ovRatio * (nominalFar - zNear), nominalFar - 1e-4);

    const corners = [];
    for (const z of [zNear, zFarEff]) {
      const xs = isOrtho ? [orthoLeft, orthoRight] : [-z * tanX, z * tanX];
      const ys = isOrtho ? [orthoBottom, orthoTop] : [-z * tanY, z * tanY];
      for (const x of xs) {
        for (const y of ys) {
          corners.push([
            camPos[0] + camFwd[0] * z + camRight[0] * x + camUp[0] * y,
            camPos[1] + camFwd[1] * z + camRight[1] * x + camUp[1] * y,
            camPos[2] + camFwd[2] * z + camRight[2] * x + camUp[2] * y,
          ]);
        }
      }
    }

    // Slice centroid + rotation-invariant bounding sphere radius (+ 2-texel normal-bias margin)
    let cx = 0, cy = 0, cz = 0;
    for (const p of corners) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= 8; cy /= 8; cz /= 8;
    let tightRadius = 0.01;
    for (const p of corners) {
      tightRadius = Math.max(tightRadius, Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz));
    }
    // Orthographic shadows stay within their casters' light-space XY
    // footprint. Project the box onto the two map axes, reserving the
    // outer third for filtering. Fit depth independently so a small high
    // caster can still cast onto the entire visible floor.
    let focused = false, receiverDepth = -Infinity;
    if (focusCasters && cascades === 1 && casterBounds?.min && casterBounds.max) {
      const {min, max} = casterBounds;
      const dx = max[0] - min[0], dy = max[1] - min[1], dz = max[2] - min[2];
      const radius = 0.75 * Math.max(
        Math.abs(rx) * dx + Math.abs(ry) * dy + Math.abs(rz) * dz,
        Math.abs(ux) * dx + Math.abs(uy) * dy + Math.abs(uz) * dz);
      if (radius > 0 && radius < tightRadius) {
        focused = true;
        cx = (min[0] + max[0]) * 0.5;
        cy = (min[1] + max[1]) * 0.5;
        cz = (min[2] + max[2]) * 0.5;
        tightRadius = radius;
        for (const p of corners) receiverDepth = Math.max(receiverDepth,
          (p[0] - cx) * fwd[0] + (p[1] - cy) * fwd[1] + (p[2] - cz) * fwd[2]);
      }
    }
    tightRadius = Math.ceil(tightRadius * (1 + 2 / tileW) * 16) / 16;

    // Optional guard-band hysteresis: reuse cached static cascade while frustum stays inside sphere
    const prev = Array.isArray(guardBandStates) ? guardBandStates[c] : null;
    const projBounds = projectBoundsAlongDir(casterBounds, [cx, cy, cz], fwd);
    const depthLimit = focused ? Infinity : 500;
    const reqPullback = projBounds
      ? Math.max(tightRadius * 2.5, 25.0, Math.min(Math.max(0, -projBounds.minD) + 2.0, depthLimit))
      : Math.max(tightRadius * 3.0, 40.0);
    const reqForward = projBounds
      ? Math.max(tightRadius * 2.0, Math.min(Math.max(0, receiverDepth, projBounds.maxD) + 2.0, depthLimit))
      : tightRadius * 2.0;

    const gbFactor = Array.isArray(guardBandStates) ? (guardBandFactors[c] ?? 1.25) : 1.0;
    const radius = Math.ceil(tightRadius * gbFactor * 16) / 16;
    // A distant receiver can leave a large map covering a much smaller view.
    // Allow guard-band hysteresis in both directions, then recover texel density.
    if (prev && prev.radius <= radius * gbFactor) {
      const dirDot = prev.fwd[0] * fwd[0] + prev.fwd[1] * fwd[1] + prev.fwd[2] * fwd[2];
      const centerDist = Math.hypot(cx - prev.center[0], cy - prev.center[1], cz - prev.center[2]);
      const boundsCovered = !projBounds || (
        (prev.zPullback >= Math.min(Math.max(0, -(projBounds.minD - centerDist)) + 1.0, depthLimit)) &&
        (prev.zForward >= Math.min(Math.max(0, projBounds.maxD + centerDist, receiverDepth + centerDist) + 1.0, depthLimit))
      );
      // A long thin caster can leave a tight footprint even on a small sun turn.
      const sameDirection = focused ? fwd.every((v, i) => v === prev.fwd[i]) : dirDot > 0.999999;
      if (sameDirection && centerDist + tightRadius <= prev.radius && boundsCovered) {
        const normalBiasWorld = baseNormalBias + prev.texelWorldSize * 1.25;
        const meta = Object.freeze([prev.zDepth, prev.texelWorldSize, normalBiasWorld, prev.depthBiasExtra]);
        out.push(Object.freeze({
          index: c,
          layer: c,
          viewProjection: prev.viewProjection,
          viewport: Object.freeze([0, 0, tileW, tileH]),
          meta,
          cascade: Object.freeze([zNear, zFarEff, fadeStart, prev.radius]),
          cacheRebuilt: false,
          nextGuardBandState: prev,
          texelWorldSize: prev.texelWorldSize,
          zDepth: prev.zDepth,
        }));
        continue;
      }
    }

    const zPullback = Math.max(reqPullback, radius * 2.5);
    const zForward = Math.max(reqForward, radius * 2.0);
    const zDepth = zPullback + zForward;

    const ex = cx - fwd[0] * zPullback;
    const ey = cy - fwd[1] * zPullback;
    const ez = cz - fwd[2] * zPullback;

    // Column-major WebGPU [0, 1] orthographic viewProjection = Ortho(-R, R, -R, R, 0, zDepth) * LookAt
    const invR = 1.0 / radius;
    const invZ = 1.0 / zDepth;
    const tx = -(rx * ex + ry * ey + rz * ez);
    const ty = -(ux * ex + uy * ey + uz * ez);
    const tz = -(fwd[0] * ex + fwd[1] * ey + fwd[2] * ez);
    const rawVp = [
      rx * invR, ux * invR, fwd[0] * invZ, 0,
      ry * invR, uy * invR, fwd[1] * invZ, 0,
      rz * invR, uz * invR, fwd[2] * invZ, 0,
      tx * invR, ty * invR, tz * invZ, 1,
    ];
    const snapped = texelSnap ? snapOrthoShadowClip(rawVp, tileW, tileH) : rawVp;
    const frozenVp = Object.freeze(Array.from(snapped));
    const texelWorldSize = (2.0 * radius) / tileW;
    const normalBiasWorld = baseNormalBias + texelWorldSize * 1.25;
    const depthBiasExtra = Math.min(0.002, (texelWorldSize * 0.5) / Math.max(zDepth, 1e-3));
    const meta = Object.freeze([zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra]);

    const nextGuardBandState = Array.isArray(guardBandStates) ? Object.freeze({
      center: Object.freeze([cx, cy, cz]),
      radius,
      fwd: Object.freeze([...fwd]),
      zPullback,
      zForward,
      zDepth,
      texelWorldSize,
      depthBiasExtra,
      viewProjection: frozenVp,
    }) : null;

    out.push(Object.freeze({
      index: c,
      layer: c,
      viewProjection: frozenVp,
      viewport: Object.freeze([0, 0, tileW, tileH]),
      meta,
      cascade: Object.freeze([zNear, zFarEff, fadeStart, radius]),
      cacheRebuilt: true,
      nextGuardBandState,
      texelWorldSize,
      zDepth,
    }));
  }
  return Object.freeze(out);
}

export class ThreeShadowError extends Error {
  constructor(code, message) {
    super(`THREE_SHADOW_${code}: ${message}`);
    this.name = 'ThreeShadowError'; this.code = `THREE_SHADOW_${code}`;
  }
}
const fail = (code, message) => { throw new ThreeShadowError(code, message); };
const finite = (v, label) => {
  if (typeof v !== 'number' || !Number.isFinite(Math.fround(v))) fail('VALUE', `${label} must fit finite f32`);
  return v;
};
const positive = (v, label) => {
  if (!Number.isSafeInteger(v) || v < 1) fail('LIMIT', `Invalid ${label}`);
  return v;
};
function same(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
// The public r186 build exports lights, but not their shadow constructors.
// Derive the native class from a fresh public light, never from the inspected
// shadow (which could carry custom hooks). Cache per source light constructor
// so ordinary frame inspection creates no temporary source objects.
const nativeShadowClasses = new WeakMap();
export function nativeShadowClass(C, exported) {
  if (exported !== undefined) return exported;
  if (!nativeShadowClasses.has(C)) {
    const prototype = Object.getPrototypeOf(new C().shadow);
    nativeShadowClasses.set(C, prototype.constructor);
  }
  return nativeShadowClasses.get(C);
}

/** Metadata admission before any native allocation. Only one projected light
 * is selected by the scene bridge; cubemaps, cascades and node hooks refuse.
 */
export function inspectThreeShadow(light, three) {
  if (three?.REVISION !== '186') fail('SOURCE', 'Supply the pinned r186 module');
  if (light?.isSunLight === true) return inspectSunShadow(light, three);
  const C = light?.isDirectionalLight ? three.DirectionalLight : light?.isSpotLight ? three.SpotLight : null;
  if (typeof C !== 'function' || !(light instanceof C))
    fail('LIGHT', 'Source shadows require a native directional or spot light');
  const S = nativeShadowClass(C, light.isDirectionalLight ? three.DirectionalLightShadow : three.SpotLightShadow);
  if (typeof S !== 'function' || !(light.shadow instanceof S))
    fail('LIGHT', 'Source shadows require a native directional or spot light');
  const shadow = light.shadow, camera = shadow.camera;
  if (!(camera instanceof three.Camera) || camera.isArrayCamera || camera.reversedDepth ||
      (light.isDirectionalLight ? !camera.isOrthographicCamera : !camera.isPerspectiveCamera) ||
      ![three.WebGLCoordinateSystem, three.WebGPUCoordinateSystem].includes(camera.coordinateSystem))
    fail('CAMERA', 'Expected one non-reversed source light camera');
  for (const key of ['updateMatrices', 'getFrustum', 'getViewportCount'])
    if (typeof shadow[key] !== 'function' || shadow[key] !== S.prototype[key]) fail('HOOK', `Custom shadow ${key} is not admitted`);
  if (shadow.getViewportCount() !== 1 || shadow.biasNode != null)
    fail('PROFILE', 'Cascades and shadow shader nodes require a different profile');
  finite(shadow.radius, 'shadow radius');
  if (shadow.radius < 0) fail('VALUE', 'Invalid source shadow radius');
  for (const key of ['autoUpdate', 'needsUpdate']) if (typeof shadow[key] !== 'boolean') fail('VALUE', `Expected boolean shadow.${key}`);
  if (Math.abs(finite(shadow.bias, 'shadow bias')) > 1 || finite(shadow.normalBias, 'normal bias') < 0 ||
      finite(shadow.intensity, 'shadow intensity') < 0 || shadow.intensity > 1) fail('VALUE', 'Invalid source shadow factors');
  if (light.isSpotLight && (finite(shadow.focus, 'spot focus') <= 0 || shadow.focus > 1 || finite(shadow.aspect, 'spot aspect') <= 0))
    fail('CAMERA', 'Invalid spot shadow focus/aspect');
  const width = positive(shadow.mapSize?.x, 'map width'), height = positive(shadow.mapSize?.y, 'map height');
  if (!Number.isSafeInteger(width * height * 4)) fail('LIMIT', 'Shadow extent overflows its byte budget');
  return Object.freeze({light, shadow, camera, width, height,
    signature: Object.freeze([light, shadow, camera, width, height])});
}

/** r186 SunLight (examples/jsm/lights): two orthographic cascades in a 2x1
 * atlas, updated from the viewing camera every frame (SunLightShadow). */
function inspectSunShadow(light, three) {
  const shadow = light.shadow;
  if (!(light instanceof three.Light) || shadow?.isSunLightShadow !== true || !(shadow instanceof three.LightShadow) ||
      typeof shadow.getCamera !== 'function' || typeof shadow.getMatrix !== 'function' || !Array.isArray(shadow._cascadeData))
    fail('LIGHT', 'Expected an r186 SunLight with its SunLightShadow');
  if (shadow.getViewportCount() !== 2 || shadow._cascadeData.length !== 2 || shadow.biasNode != null)
    fail('PROFILE', 'Expected the two-cascade r186 sun shadow');
  for (const key of ['autoUpdate', 'needsUpdate']) if (typeof shadow[key] !== 'boolean') fail('VALUE', `Expected boolean shadow.${key}`);
  if (Math.abs(finite(shadow.bias, 'shadow bias')) > 1 || finite(shadow.normalBias, 'normal bias') < 0 ||
      finite(shadow.intensity, 'shadow intensity') < 0 || shadow.intensity > 1 || finite(shadow.radius, 'shadow radius') < 0)
    fail('VALUE', 'Invalid source shadow factors');
  const extents = shadow.getFrameExtents();
  const tileWidth = positive(shadow.mapSize?.x, 'map width'), tileHeight = positive(shadow.mapSize?.y, 'map height');
  const width = positive(tileWidth * extents.x, 'atlas width'), height = positive(tileHeight * extents.y, 'atlas height');
  if (!Number.isSafeInteger(width * height * 4)) fail('LIMIT', 'Shadow extent overflows its byte budget');
  return Object.freeze({light, shadow, camera: shadow.camera, width, height, sun: {tileWidth, tileHeight},
    signature: Object.freeze([light, shadow, width, height])});
}

export function buildStaticShadowSignature(frame, draws, resolveMeta = null, previous = null) {
  // Compare while reading the live inputs. On a miss, copy once at the
  // prior capacity. Never modify the signature of the submitted depth map,
  // even if a later read or the replacement render throws.
  let parts = previous ?? [], index = 0;
  function append(value) {
    if (parts === previous) {
      if (index < parts.length && parts[index] === value) { index++; return; }
      parts = previous.slice();
    }
    parts[index++] = value;
  }
  // The depth renderer multiplies light and world matrices in JS before
  // packing the result. Rounding the operands here loses relative motion
  // when their large translations cancel. Keep the same rule for mobility.
  function transform(matrix) {
    for (let i = 0; i < 16; i++) append(matrix[i]);
  }
  if (frame.cascades) {
    for (const c of frame.cascades) {
      transform(c.viewProjection);
      if (c.viewport) {
        if (Array.isArray(c.viewport) || ArrayBuffer.isView(c.viewport)) {
          for (let i = 0; i < Math.min(c.viewport.length, 4); i++) append(Math.fround(c.viewport[i]));
        } else {
          append(Math.fround(c.viewport.x ?? 0));
          append(Math.fround(c.viewport.y ?? 0));
          append(Math.fround(c.viewport.z ?? c.viewport.width ?? 0));
          append(Math.fround(c.viewport.w ?? c.viewport.height ?? 0));
        }
      }
    }
  } else if (frame.viewProjection) {
    transform(frame.viewProjection);
  }
  append(draws.length);
  let previousGpu, previousDiagnostics;
  for (let i = 0; i < draws.length; i++) {
    const d = draws[i];
    const mesh = d.mesh ?? d;
    const resolved = typeof resolveMeta === 'function' ? resolveMeta(mesh) : (d.gpu ?? null);
    const gpu = resolved && typeof resolved === 'object' && 'gpu' in resolved ? resolved.gpu : resolved;
    const instances = resolved && typeof resolved === 'object' && 'instances' in resolved ? resolved.instances : null;
    const baseTex = resolved && typeof resolved === 'object' && 'baseColorTexture' in resolved ? resolved.baseColorTexture : null;
    const alphaTex = resolved && typeof resolved === 'object' && 'alphaTexture' in resolved ? resolved.alphaTexture : null;
    // Consecutive rigid draws often reference the very same residency.
    // No queue effects intervene during this private signature scan.
    const gpuDiag = gpu && previousGpu === gpu ? previousDiagnostics : gpu?.diagnostics;
    previousGpu = gpu;
    previousDiagnostics = gpuDiag;
    // A scene-owned deformer may acknowledge a capture without writing any
    // vertices. The exact per-use world matrix remains part of the key below.
    const vertices = resolved?.sceneDeformer ? gpu.vertexVersion : undefined;
    const gpuContentVer = gpuDiag ? (gpuDiag.sharedAttributes > 0 ? gpu.version : gpuDiag.uploads) : (vertices ?? gpu?.version ?? -1);
    const gpuPoseVer = gpuDiag ? gpuDiag.generation : vertices === undefined ? (gpu?.poseVersion ?? -1) : 'deformed';
    const instDiag = instances?.diagnostics;
    const instContentVer = instDiag ? (instDiag.sharedAttributes > 0 ? instances.version : instDiag.uploads) : (instances?.version ?? -1);
    const solid = resolved?.solidDepth && !d.clippingPlanes?.length && !d.hashedAlpha && !d.mapTransforms && !d.uvTransform;
    // Only an owned native matrix stream and a solid depth shader can
    // ignore RGB uploads. Distinguish the two revision domains explicitly.
    const matrixUpload = solid && instDiag?.sharedAttributes === 0 ? instDiag.matrixUpload : undefined;
    append(mesh);
    append(gpuContentVer);
    append(gpuPoseVer);
    append(matrixUpload ?? instContentVer);
    append(instances?.activeCount ?? instances?.instanceCount ?? -1);
    append(baseTex?.version ?? -1);
    append(alphaTex?.version ?? -1);
    append(d.first ?? -1);
    append(d.count ?? -1);
    append(d.instanceCount ?? 1);
    append(d.flipShadowSide === true ? 1 : 0);
    append(d.hashedAlpha === true ? 1 : 0);
    append(d.alphaCutoff ?? -1);
    append(d.clipIntersection === true ? 1 : 0);
    const m = d.worldMatrix ?? d.modelMatrix ?? d.matrix ?? gpu?.worldMatrix;
    if (m && m.length >= 16) {
      transform(m);
    } else {
      append(null);
    }
    if (solid) {
      // The registered opaque depth shader has no color/UV coverage test.
      // Its transform, geometry, side and effective draw range still matter.
      append(matrixUpload === undefined ? 'solid' : 'solid-matrix');
      continue;
    }
    if (d.baseColor && d.baseColor.length >= 4) {
      for (let k = 0; k < 4; k++) append(Math.fround(d.baseColor[k]));
    } else {
      append(null);
    }
    if (d.uvTransform && d.uvTransform.length >= 9) {
      for (let k = 0; k < 9; k++) append(Math.fround(d.uvTransform[k]));
    } else {
      append(null);
    }
    if (d.mapTransforms && typeof d.mapTransforms === 'object') {
      const keys = Object.keys(d.mapTransforms).sort();
      append(keys.length);
      for (const key of keys) {
        append(key);
        const mt = d.mapTransforms[key];
        if (mt && (Array.isArray(mt) || ArrayBuffer.isView(mt))) {
          append(mt.length);
          for (let k = 0; k < mt.length; k++) append(Math.fround(mt[k]));
        } else {
          append(mt ?? null);
        }
      }
    } else {
      append(0);
    }
    if (Array.isArray(d.clippingPlanes)) {
      append(d.clippingPlanes.length);
      for (const plane of d.clippingPlanes) {
        if (plane && plane.length >= 4) {
          for (let k = 0; k < 4; k++) append(Math.fround(plane[k]));
        } else {
          append(null);
        }
      }
    } else {
      append(0);
    }
  }
  if (index < parts.length) {
    if (parts === previous) return previous.slice(0, index);
    parts.length = index;
  }
  return parts;
}

const CSM3_PROMOTION_BACKOFF = [16, 64, 256];

function sphereOverlapsOrthoCascade(sphere, vp, cascadeRadius, zDepth = 0) {
  if (!sphere || sphere.length < 4) return true;
  const [sx, sy, sz, sr] = sphere;
  if (!Number.isFinite(sr) || sr < 0) return true;
  const cx = vp[0] * sx + vp[4] * sy + vp[8] * sz + vp[12];
  const cy = vp[1] * sx + vp[5] * sy + vp[9] * sz + vp[13];
  const margin = sr / Math.max(cascadeRadius, 1e-4);
  if (Math.abs(cx) > 1.0 + margin || Math.abs(cy) > 1.0 + margin) return false;
  if (zDepth > 1e-4) {
    const cz = vp[2] * sx + vp[6] * sy + vp[10] * sz + vp[14];
    const marginZ = sr / zDepth;
    if (cz > 1.0 + marginZ) return false;
  }
  return true;
}

/**
 * Read-only heuristic inspection of whether a Three.js r186 shadow light retains
 * untouched default values (`512x512`, `+-5 / 0.5..500`, `bias === 0`).
 * Never mutates any property on `light` or `light.shadow`.
 * Honestly reports `detectionMode: 'heuristic-default-equality'` (never claiming
 * compile-time mutator proof from runtime value equality).
 */
export function detectUntouchedShadowDefaults(light) {
  const shadow = light?.shadow;
  const cam = shadow?.camera;
  const mapSizeUntouched = shadow?.mapSize?.x === 512 && shadow?.mapSize?.y === 512;
  const biasUntouched = (shadow?.bias ?? 0) === 0;
  const normalBiasUntouched = (shadow?.normalBias ?? 0) === 0;
  let cameraUntouched = false;
  if (light?.isDirectionalLight && cam?.isOrthographicCamera) {
    cameraUntouched =
      cam.left === -5 && cam.right === 5 && cam.top === 5 && cam.bottom === -5 &&
      cam.near === 0.5 && cam.far === 500;
  } else if (light?.isSpotLight && cam?.isPerspectiveCamera) {
    cameraUntouched = cam.near === 0.5 && cam.far === 500 && cam.fov === 50;
  }
  return Object.freeze({
    mapSizeUntouched,
    biasUntouched,
    normalBiasUntouched,
    cameraUntouched,
    anyUntouched: mapSizeUntouched || biasUntouched || cameraUntouched,
    detectionMode: 'heuristic-default-equality',
  });
}

function isHelperObject(obj) {
  if (!obj) return false;
  if (
    obj.isAxesHelper || obj.isGridHelper || obj.isBoxHelper || obj.isBox3Helper ||
    obj.isCameraHelper || obj.isDirectionalLightHelper || obj.isSpotLightHelper ||
    obj.isPointLightHelper || obj.isHemisphereLightHelper || obj.isSkeletonHelper ||
    obj.isPlaneHelper || obj.isPolarGridHelper || obj.isArrowHelper
  ) {
    return true;
  }
  const t = typeof obj.type === 'string' ? obj.type : '';
  return t.endsWith('Helper');
}

function isUnlitMaterial(m) {
  if (!m) return true;
  return Boolean(
    m.isMeshBasicMaterial || m.isMeshBasicNodeMaterial ||
    m.isMeshNormalMaterial || m.isMeshNormalNodeMaterial ||
    m.isMeshMatcapMaterial || m.isMeshMatcapNodeMaterial ||
    m.isLineBasicMaterial || m.isPointsMaterial || m.isSpriteMaterial,
  );
}

function isTransparentMaterial(m) {
  if (!m) return false;
  if (m.transparent === true) return true;
  if (typeof m.transmission === 'number' && m.transmission > 0) return true;
  if (typeof m.opacity === 'number' && m.opacity < 1.0 && !(typeof m.alphaTest === 'number' && m.alphaTest > 0)) return true;
  return false;
}

const bimodalAlphaCache = new WeakMap();

/**
 * Classifies a Three.js texture's alpha channel via a bimodal histogram test
 * (F3D-VQ2.8): admits cutout foliage/hair/lace/fence cards when `>= 70%` of
 * sampled texels are `< 0.1` or `> 0.9` AND both low (`>= 2%`) and high
 * (`>= 2%`) populations exist (rejecting uniformly opaque/semi-transparent
 * frosted glass, smoke puffs, and smooth gradients).
 * Cached once per `(texture, texture.version, channel)` — zero per-frame cost
 * and never mutates the texture.
 */
export function classifyBimodalAlphaTexture(
  texture,
  { channel = 'a', bimodalThreshold = 0.70, lowEdge = 0.10, highEdge = 0.90 } = {},
) {
  if (!texture || typeof texture !== 'object') {
    return Object.freeze({ admitted: false, bimodalRatio: 0, lowFraction: 0, highFraction: 0, midFraction: 0, sampleCount: 0, reason: 'no-texture' });
  }
  const version = texture.version ?? 0;
  const cacheKey = `${version}:${channel}:${bimodalThreshold}:${lowEdge}:${highEdge}`;
  const cached = bimodalAlphaCache.get(texture);
  if (cached && cached.key === cacheKey) return cached.result;

  let pixels = null;
  let stride = 4;
  let maxVal = 255;
  const img = texture.image;
  if (img && ArrayBuffer.isView(img.data) && img.data.length > 0) {
    pixels = img.data;
    const width = img.width ?? 0;
    const height = img.height ?? 0;
    const totalTexels = width > 0 && height > 0 ? width * height : 0;
    if (totalTexels > 0 && pixels.length === totalTexels) stride = 1;
    else if (totalTexels > 0 && pixels.length === totalTexels * 2) stride = 2;
    else if (totalTexels > 0 && pixels.length === totalTexels * 3) stride = 3;
    else stride = 4;
    if (pixels instanceof Float32Array || pixels instanceof Float64Array) maxVal = 1;
    else if (pixels instanceof Uint16Array) maxVal = 65535;
    else maxVal = 255;
  } else if (
    img &&
    typeof globalThis.document !== 'undefined' &&
    typeof globalThis.document.createElement === 'function' &&
    (
      (typeof globalThis.HTMLCanvasElement === 'function' && img instanceof globalThis.HTMLCanvasElement) ||
      (typeof globalThis.OffscreenCanvas === 'function' && img instanceof globalThis.OffscreenCanvas) ||
      (typeof globalThis.HTMLImageElement === 'function' && img instanceof globalThis.HTMLImageElement && img.complete && img.naturalWidth > 0) ||
      (typeof globalThis.ImageBitmap === 'function' && img instanceof globalThis.ImageBitmap && img.width > 0)
    )
  ) {
    try {
      const srcW = img.naturalWidth || img.width || 0;
      const srcH = img.naturalHeight || img.height || 0;
      if (srcW > 0 && srcH > 0) {
        const dstW = Math.min(64, srcW);
        const dstH = Math.min(64, srcH);
        const canvas = globalThis.document.createElement('canvas');
        canvas.width = dstW;
        canvas.height = dstH;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (ctx) {
          ctx.clearRect(0, 0, dstW, dstH);
          ctx.drawImage(img, 0, 0, dstW, dstH);
          pixels = ctx.getImageData(0, 0, dstW, dstH).data;
          stride = 4;
          maxVal = 255;
        }
      }
    } catch {
      pixels = null;
    }
  }

  let result;
  if (!pixels || pixels.length < stride) {
    result = Object.freeze({ admitted: false, bimodalRatio: 0, lowFraction: 0, highFraction: 0, midFraction: 0, sampleCount: 0, reason: 'unreadable-image' });
  } else if (channel === 'a' && stride < 4) {
    result = Object.freeze({ admitted: false, bimodalRatio: 0, lowFraction: 0, highFraction: 1, midFraction: 0, sampleCount: 0, reason: 'no-alpha-channel' });
  } else {
    const compOffset = stride === 1 ? 0 : channel === 'r' ? 0 : channel === 'g' ? 1 : channel === 'b' ? 2 : 3;
    const texelCount = Math.floor(pixels.length / stride);
    const step = Math.max(1, Math.floor(texelCount / 4096));
    let low = 0, high = 0, mid = 0, samples = 0;
    for (let t = 0; t < texelCount; t += step) {
      const raw = pixels[t * stride + compOffset];
      const v = maxVal === 1 ? raw : raw / maxVal;
      if (!Number.isFinite(v)) continue;
      if (v < lowEdge) low++;
      else if (v > highEdge) high++;
      else mid++;
      samples++;
    }
    if (samples === 0) {
      result = Object.freeze({ admitted: false, bimodalRatio: 0, lowFraction: 0, highFraction: 0, midFraction: 0, sampleCount: 0, reason: 'empty-samples' });
    } else {
      const lowFraction = low / samples;
      const highFraction = high / samples;
      const midFraction = mid / samples;
      const bimodalRatio = lowFraction + highFraction;
      const hasCutoutContrast = lowFraction >= 0.02 && highFraction >= 0.02;
      const admitted = bimodalRatio >= bimodalThreshold && hasCutoutContrast;
      const reason = admitted
        ? 'bimodal-cutout'
        : !hasCutoutContrast
          ? (highFraction > 0.98 ? 'uniformly-opaque' : lowFraction > 0.98 ? 'uniformly-empty' : 'insufficient-contrast')
          : 'smooth-translucent';
      result = Object.freeze({ admitted, bimodalRatio, lowFraction, highFraction, midFraction, sampleCount: samples, reason });
    }
  }
  if (result.sampleCount > 0) bimodalAlphaCache.set(texture, { key: cacheKey, result });
  return result;
}

/**
 * Conservative automatic admission for Temporal 3D Hashed Alpha (`BLEND_HASHED`):
 * - Never mutates `material.transparent`, `material.alphaTest`, or `material.depthWrite`.
 * - Admits `MASK` (`alphaTest > 0`, `transparent: false`) materials with textures/vertexColors/optIn.
 * - Admits double-sided textured non-refractive `BLEND` cards ONLY on explicit opt-in
 *   (`material.userData?.f3dHashedAlpha === true`) OR strict bimodal-alpha histogram (`>= 70%`).
 * - Always rejects glass, smoke, smooth gradients, additive/subtractive blends, and UI overlays.
 */
export function classifyHashedAlphaMaterial(
  m,
  three = null,
  { enabled = false, taaActive = false, alphaTextureComponent = 'g' } = {},
) {
  if (!enabled || !m || typeof m !== 'object') {
    return Object.freeze({ mode: 'none', reason: 'disabled', bimodalRatio: 0 });
  }
  if (m.userData?.f3dHashedAlpha === false) {
    return Object.freeze({ mode: 'none', reason: 'user-opt-out', bimodalRatio: 0 });
  }
  const normalBlending = three ? m.blending === three.NormalBlending : (m.blending === undefined || m.blending === 1);
  const doubleSide = three ? m.side === three.DoubleSide : m.side === 2;
  const hasAlphaSource = Boolean(m.alphaMap || m.map);
  const explicitOptIn = m.userData?.f3dHashedAlpha === true;

  // 1) MASK (`alphaTest > 0`, non-transparent, NormalBlending)
  if (!m.transparent && normalBlending && typeof m.alphaTest === 'number' && m.alphaTest > 0) {
    if (hasAlphaSource || m.vertexColors === true || explicitOptIn) {
      return Object.freeze({ mode: 'mask', reason: 'mask-alpha-test', bimodalRatio: 1 });
    }
    return Object.freeze({ mode: 'none', reason: 'constant-mask', bimodalRatio: 0 });
  }

  // 2) Double-sided textured non-refractive BLEND cards (only when TAA is active!)
  if (
    taaActive &&
    m.transparent === true &&
    normalBlending &&
    (m.transmission ?? 0) === 0 &&
    !m.transmissionNode &&
    !m.backdropNode &&
    doubleSide &&
    m.depthTest !== false &&
    (typeof m.opacity !== 'number' || m.opacity >= 0.99) &&
    hasAlphaSource
  ) {
    if (explicitOptIn) {
      return Object.freeze({ mode: 'bimodal-blend', reason: 'explicit-opt-in', bimodalRatio: 1 });
    }
    const alphaTex = m.alphaMap ?? m.map;
    const channel = m.alphaMap ? alphaTextureComponent : 'a';
    const hist = classifyBimodalAlphaTexture(alphaTex, { channel });
    if (hist.admitted) {
      return Object.freeze({ mode: 'bimodal-blend', reason: 'bimodal-histogram', bimodalRatio: hist.bimodalRatio });
    }
    return Object.freeze({ mode: 'none', reason: hist.reason, bimodalRatio: hist.bimodalRatio });
  }

  return Object.freeze({ mode: 'none', reason: 'ineligible', bimodalRatio: 0 });
}

/**
 * Resolves the hashed-alpha frame selector for CSM3 shadow cascades:
 * - Cascade 0 (near, uncached when temporal): returns `frameIndex % 64` (temporal IGN).
 * - Cascades 1 & 2 (or TAA/temporal off): returns `-1` (deterministic static 3D hash,
 *   preserving static shadow cascade caching with 0 frame-to-frame rebuilds).
 */
export function resolveShadowCascadeHashedAlphaFrame(
  cascadeIndex,
  { hashedAlpha = false, csm3Temporal = true, taaEnabled = true, taaResetFrame = false, frameIndex = 0 } = {},
) {
  if (!hashedAlpha) return null;
  if (cascadeIndex === 0 && csm3Temporal && taaEnabled && !taaResetFrame) {
    return Math.max(0, Math.trunc(frameIndex)) % 64;
  }
  return -1;
}

// Pick the extremal corner independently for each affine row. Keep the
// corner dot product's operation order, including for shear and reflection.
function boxEndpoint(m, row, lo, hi, upper) {
  const a = m[row], b = m[row + 4], c = m[row + 8];
  return a * ((a >= 0) === upper ? hi.x : lo.x) +
    b * ((b >= 0) === upper ? hi.y : lo.y) +
    c * ((c >= 0) === upper ? hi.z : lo.z) + m[row + 12];
}

function readMeshWorldBounds(mesh) {
  const g = mesh?.geometry;
  if (!g) return null;
  if (g.boundingSphere === null && typeof g.computeBoundingSphere === 'function') g.computeBoundingSphere();
  if (g.boundingBox === null && typeof g.computeBoundingBox === 'function') g.computeBoundingBox();
  const bs = g.boundingSphere;
  const bb = g.boundingBox;
  if (!bs || !Number.isFinite(bs.radius)) return null;
  const mw = mesh.matrixWorld?.elements;
  const useMw = mw && mw.length >= 16 && (
    mw[0] !== 1 || mw[1] !== 0 || mw[2] !== 0 || mw[4] !== 0 || mw[5] !== 1 || mw[6] !== 0 ||
    mw[8] !== 0 || mw[9] !== 0 || mw[10] !== 1 || mw[12] !== 0 || mw[13] !== 0 || mw[14] !== 0
  );
  let cx, cy, cz, r, minX, minY, minZ, maxX, maxY, maxZ;
  if (useMw) {
    const sx = Math.hypot(mw[0], mw[1], mw[2]);
    const sy = Math.hypot(mw[4], mw[5], mw[6]);
    const sz = Math.hypot(mw[8], mw[9], mw[10]);
    const maxS = Math.max(sx, sy, sz, 1e-6);
    cx = mw[0] * bs.center.x + mw[4] * bs.center.y + mw[8] * bs.center.z + mw[12];
    cy = mw[1] * bs.center.x + mw[5] * bs.center.y + mw[9] * bs.center.z + mw[13];
    cz = mw[2] * bs.center.x + mw[6] * bs.center.y + mw[10] * bs.center.z + mw[14];
    r = bs.radius * maxS;
    if (bb) {
      minX = boxEndpoint(mw, 0, bb.min, bb.max, false);
      minY = boxEndpoint(mw, 1, bb.min, bb.max, false);
      minZ = boxEndpoint(mw, 2, bb.min, bb.max, false);
      maxX = boxEndpoint(mw, 0, bb.min, bb.max, true);
      maxY = boxEndpoint(mw, 1, bb.min, bb.max, true);
      maxZ = boxEndpoint(mw, 2, bb.min, bb.max, true);
    } else {
      minX = cx - r; maxX = cx + r; minY = cy - r; maxY = cy + r; minZ = cz - r; maxZ = cz + r;
    }
  } else {
    const px = mesh.position?.x ?? 0, py = mesh.position?.y ?? 0, pz = mesh.position?.z ?? 0;
    const sx = Math.abs(mesh.scale?.x ?? 1), sy = Math.abs(mesh.scale?.y ?? 1), sz = Math.abs(mesh.scale?.z ?? 1);
    const maxS = Math.max(sx, sy, sz, 1e-6);
    cx = bs.center.x * sx + px; cy = bs.center.y * sy + py; cz = bs.center.z * sz + pz;
    r = bs.radius * maxS;
    if (bb) {
      minX = bb.min.x * sx + px; maxX = bb.max.x * sx + px;
      minY = bb.min.y * sy + py; maxY = bb.max.y * sy + py;
      minZ = bb.min.z * sz + pz; maxZ = bb.max.z * sz + pz;
    } else {
      minX = cx - r; maxX = cx + r; minY = cy - r; maxY = cy + r; minZ = cz - r; maxZ = cz + r;
    }
  }
  return { cx, cy, cz, r, minX, minY, minZ, maxX, maxY, maxZ };
}

// Rank shadow residency only. Every lamp stays in the forward light packet.
// Bound the per-light work on large scenes by enclosing the receiver tail
// in one box. Only reliable bounds contribute to the estimate. With no
// visible samples all the lights retain their original brightness ranking.
function rankSpotCoverage(spots, receivers, camera, frustum) {
  const [cx, cy, cz] = readWorldPoint(camera, [0, 0, 0]);
  const samples = [];
  let tail;
  for (const {mesh, bounds: b} of receivers) {
    if (!b || mesh.isInstancedMesh || mesh.isBatchedMesh || mesh.isSkinnedMesh || mesh.morphTargetInfluences?.length) continue;
    // Cull before merging, or off-screen meshes can make the tail appear
    // to cover the viewport and displace its only visible receiver.
    if (frustum?.planes.some(({normal: n, constant}) =>
      n.x * (n.x < 0 ? b.minX : b.maxX) + n.y * (n.y < 0 ? b.minY : b.maxY) +
      n.z * (n.z < 0 ? b.minZ : b.maxZ) + constant < 0)) continue;
    if (samples.length < 63) samples.push(b);
    else if (!tail) { tail = {...b}; samples.push(tail); }
    else {
      tail.minX = Math.min(tail.minX, b.minX); tail.maxX = Math.max(tail.maxX, b.maxX);
      tail.minY = Math.min(tail.minY, b.minY); tail.maxY = Math.max(tail.maxY, b.maxY);
      tail.minZ = Math.min(tail.minZ, b.minZ); tail.maxZ = Math.max(tail.maxZ, b.maxZ);
    }
  }
  let count = 0;
  for (const b of samples) {
    // The world AABB encloses sheared geometry too.
    const x = (b.minX + b.maxX) * .5, y = (b.minY + b.maxY) * .5, z = (b.minZ + b.maxZ) * .5;
    const r = Math.hypot(b.maxX - x, b.maxY - y, b.maxZ - z);
    if (!Number.isFinite(r)) continue;
    samples[count++] = {x, y, z, r, weight: camera.isOrthographicCamera ? r*r :
      Math.min(1, r*r / Math.max(1e-8, (x-cx)**2 + (y-cy)**2 + (z-cz)**2))};
  }
  if (!count) return;
  samples.length = count;
  for (const spot of spots) {
    const l = spot.light;
    const [lx, ly, lz] = readWorldPoint(l, [0, 0, 0]);
    const [tx, ty, tz] = readWorldPoint(l.target, [0, 0, 0]);
    const axis = unitVec3(tx-lx, ty-ly, tz-lz, null);
    const sin = Math.sin(l.angle), cos = Math.cos(l.angle);
    let coverage = 0;
    for (const s of samples) {
      const x = s.x-lx, y = s.y-ly, z = s.z-lz;
      const d2 = x*x + y*y + z*z;
      if (l.distance > 0 && d2 > (l.distance + s.r)**2) continue;
      if (axis) {
        const along = x*axis[0] + y*axis[1] + z*axis[2];
        const radial = Math.sqrt(Math.max(0, d2 - along*along));
        if (along < -s.r || radial*cos - along*sin > s.r) continue;
      }
      coverage += s.weight;
    }
    spot.priority = spot.score * coverage;
  }
  spots.sort((a, b) => b.priority - a.priority || b.score - a.score);
}

/**
 * Pure non-mutating Shadows-by-Default Auto-Stager policy engine (`F3D-VQ2.7`).
 *
 * Evaluates the scene graph read-only (NEVER mutating `renderer.shadowMap.enabled`,
 * `light.castShadow`, `mesh.castShadow`, `mesh.receiveShadow`, `shadow.mapSize`,
 * `shadow.camera`, or `shadow.bias`) and outputs a private renderer-internal
 * `StagingPlan` + structured provenance.
 */
export function planAutoShadowStaging(nodes, {
  stagingMode = 'none',
  captured = null,
  spotLayers = false,
  previousSpotOwner = null,
  receiverFrustum = null,
  rendererShadowMapEnabled = false,
  maxDraws = 1024,
  camera = null,
  interiorGuardActive = false,
  allowCsm3 = true,
  csm3Size = 1024,
  excludedNodeObject = null,
  layerFilter = null,
  hashedAlpha = false,
  taaActive = false,
  alphaTextureComponent = 'g',
  three = null,
} = {}) {
  const emptyProvenance = Object.freeze({
    shadows: Object.freeze({
      light: null,
      synthesized: false,
      cascades: 0,
      mapSize: 0,
      detectionMode: 'none',
      suppressed: null,
    }),
    excluded: Object.freeze({ byReason: Object.freeze({}) }),
  });
  if (stagingMode === 'none' || !Array.isArray(nodes)) {
    return Object.freeze({
      active: false,
      light: null,
      synthesized: false,
      preserveExplicitCasters: false,
      useCsm3: false,
      mapSize: 0,
      overrideMapSize: null,
      overrideBias: null,
      casters: new Set(),
      receivers: new Set(),
      cameraInsideCasterBounds: false,
      suppressed: null,
      provenance: emptyProvenance,
    });
  }

  const excludedByReason = Object.create(null);
  const bumpExcluded = (reason) => { excludedByReason[reason] = (excludedByReason[reason] ?? 0) + 1; };

  const isVisibleChain = (obj) => {
    // Projection already folded ancestor visibility, exclusions and LOD
    // into the accepted view. Its public parents may since have changed.
    if (captured?.visibility.has(obj)) return captured.visibility.get(obj) && !excludedNodeObject?.(obj);
    for (let cur = obj; cur; cur = cur.parent) {
      if (cur.visible === false) return false;
      if (excludedNodeObject?.(cur)) return false;
    }
    return true;
  };

  const explicitCastingLights = [];
  const directionalLights = [];
  const spotLights = [];
  const candidateMeshes = [];
  let needsMedian = false;
  let explicitCasterMeshCount = 0;
  let litMeshCount = 0;
  const blended = m => isTransparentMaterial(m) &&
    !(hashedAlpha && classifyHashedAlphaMaterial(m, three, { enabled: true, taaActive, alphaTextureComponent }).mode === 'bimodal-blend');
  const backSide = m => m && (m.side === 1 || (three && m.side === three.BackSide));

  for (const obj of nodes) {
    if (!obj) continue;
    if (!isVisibleChain(obj)) {
      if (obj.isMesh) bumpExcluded('hidden');
      continue;
    }
    if (captured?.layers.has(obj) && !(captured.layers.get(obj) & captured.mask)) continue;
    if (layerFilter && !layerFilter(obj)) continue;

    if (obj.isLight) {
      if (obj.castShadow) explicitCastingLights.push(obj);
      const intensity = Number.isFinite(obj.intensity) ? Math.max(0, obj.intensity) : 0;
      const c = obj.color;
      const luma = 0.2126 * Math.max(0, c?.r ?? 1) + 0.7152 * Math.max(0, c?.g ?? 1) + 0.0722 * Math.max(0, c?.b ?? 1);
      const score = intensity * luma;
      if (score > 1e-4 && obj.shadow?.biasNode == null) {
        if (obj.isDirectionalLight && !obj.isSunLight) directionalLights.push({ light: obj, score });
        else if (obj.isSpotLight) spotLights.push({ light: obj, score });
      }
      continue;
    }

    if (isHelperObject(obj)) { bumpExcluded('helper'); continue; }
    if (obj.isSprite || obj.isPoints || obj.isLine || obj.isLineSegments || obj.isLineLoop) {
      bumpExcluded('non-mesh');
      continue;
    }
    if (!obj.isMesh) continue;

    if (obj.castShadow) explicitCasterMeshCount++;
    const material = captured?.materials.has(obj) ? captured.materials.get(obj) : obj.material;
    const multi = Array.isArray(material);
    if (!material || (multi && !material.length)) { bumpExcluded('no-material'); continue; }
    const allUnlit = multi ? material.every(isUnlitMaterial) : isUnlitMaterial(material);
    if (allUnlit) { bumpExcluded('unlit'); continue; }
    litMeshCount++;
    const allTransparent = multi ? material.every(blended) : blended(material);
    if (allTransparent) { bumpExcluded('transparent'); continue; }

    const bounds = readMeshWorldBounds(obj);
    const hasBackSide = multi ? material.some(backSide) : Boolean(backSide(material));
    if (bounds && (hasBackSide || bounds.maxY - bounds.minY < bounds.r * 1e-4)) needsMedian = true;
    candidateMeshes.push({ mesh: obj, bounds, hasBackSide, material });
  }

  // Policy: unlit-only scene or no eligible directional/spot lights -> do nothing
  if (litMeshCount === 0) {
    return Object.freeze({
      active: false,
      light: null,
      synthesized: false,
      preserveExplicitCasters: false,
      useCsm3: false,
      mapSize: 0,
      overrideMapSize: null,
      overrideBias: null,
      casters: new Set(),
      receivers: new Set(),
      cameraInsideCasterBounds: false,
      suppressed: null,
      provenance: Object.freeze({
        shadows: emptyProvenance.shadows,
        excluded: Object.freeze({ byReason: Object.freeze({ ...excludedByReason }) }),
      }),
    });
  }

  // Case A: App explicitly enabled renderer.shadowMap.enabled AND configured a shadow light + casters
  if (rendererShadowMapEnabled && explicitCastingLights.length === 1 && explicitCasterMeshCount > 0) {
    const expLight = explicitCastingLights[0];
    const defaults = detectUntouchedShadowDefaults(expLight);
    const isCsm3Dir = allowCsm3 && expLight.isDirectionalLight === true && !expLight.isSunLight && expLight.shadow?.biasNode == null;
    const upgradeMap = isCsm3Dir
      ? (defaults.mapSizeUntouched ? csm3Size : (expLight.shadow?.mapSize?.x ?? csm3Size))
      : (defaults.mapSizeUntouched ? 1024 : (expLight.shadow?.mapSize?.x ?? 512));
    return Object.freeze({
      active: true,
      light: expLight,
      synthesized: false,
      preserveExplicitCasters: true,
      useCsm3: isCsm3Dir,
      mapSize: upgradeMap,
      overrideMapSize: !isCsm3Dir && defaults.mapSizeUntouched ? 1024 : null,
      overrideBias: defaults.biasUntouched ? -0.0004 : null,
      casters: new Set(),
      receivers: new Set(),
      cameraInsideCasterBounds: false,
      suppressed: null,
      provenance: Object.freeze({
        shadows: Object.freeze({
          light: expLight.name || expLight.type || 'Light',
          synthesized: false,
          cascades: isCsm3Dir ? 3 : (expLight.isSunLight ? 2 : 1),
          mapSize: upgradeMap,
          detectionMode: defaults.detectionMode,
          suppressed: null,
        }),
        excluded: Object.freeze({ byReason: Object.freeze({ ...excludedByReason }) }),
      }),
    });
  }

  // Keep the array allocation independent of the runtime priority order.
  const spotOwner = spotLayers && spotLights.some(s => s.light === previousSpotOwner)
    ? previousSpotOwner : spotLights[0]?.light;
  directionalLights.sort((a, b) => b.score - a.score);
  spotLights.sort((a, b) => b.score - a.score);
  const chosen = directionalLights[0]?.light ?? spotLights[0]?.light ?? null;
  if (!chosen) {
    return Object.freeze({
      active: false,
      light: null,
      synthesized: false,
      preserveExplicitCasters: false,
      useCsm3: false,
      mapSize: 0,
      overrideMapSize: null,
      overrideBias: null,
      casters: new Set(),
      receivers: new Set(),
      cameraInsideCasterBounds: false,
      suppressed: null,
      provenance: Object.freeze({
        shadows: emptyProvenance.shadows,
        excluded: Object.freeze({ byReason: Object.freeze({ ...excludedByReason }) }),
      }),
    });
  }

  const useCsm3 = allowCsm3 && chosen.isDirectionalLight === true && !chosen.isSunLight;
  const camPos = camera ? readWorldPoint(camera, [0, 0, 0]) : null;

  // Only a thin floor or a back-facing shell can be excluded by size.
  // When present they still use the median of the entire candidate set.
  const radii = needsMedian ? candidateMeshes.map(c => c.bounds?.r ?? 0).filter(r => r > 1e-4).sort((a, b) => a - b) : [];
  // Choose the lower middle value so one subject and one enormous plane
  // cannot make the plane itself the baseline for the exclusion test.
  const medianR = radii.length ? radii[Math.floor((radii.length - 1) / 2)] : 0;

  const groundReceivers = [];
  const eligible = [];
  for (const item of candidateMeshes) {
    const b = item.bounds;
    if (b && medianR > 1e-4) {
      const oversized = b.r > medianR * 50;
      // A large floor should catch the subject's shadow without expanding
      // the light frustum to the scale of the entire ground plane.
      if (oversized && !item.hasBackSide && b.maxY - b.minY < b.r * 1e-4) {
        groundReceivers.push(item.mesh);
        continue;
      }
      // Scale alone cannot distinguish a sky dome from a building. Preserve
      // front-facing geometry in both the caster and receiver depth fits.
      if (item.hasBackSide && (oversized || (camPos && b.r > Math.max(medianR * 25, 40) &&
          Math.hypot(b.cx - camPos[0], b.cy - camPos[1], b.cz - camPos[2]) < b.r * 0.98))) {
        bumpExcluded('sky-shell');
        continue;
      }
    }
    eligible.push(item);
  }

  // Compute aggregate world AABB of synthesized casters to test if camera sits inside interior bounds
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const item of eligible) {
    const b = item.bounds;
    if (!b) continue;
    if (b.minX < minX) minX = b.minX; if (b.maxX > maxX) maxX = b.maxX;
    if (b.minY < minY) minY = b.minY; if (b.maxY > maxY) maxY = b.maxY;
    if (b.minZ < minZ) minZ = b.minZ; if (b.maxZ > maxZ) maxZ = b.maxZ;
  }
  const cameraInsideCasterBounds = Boolean(
    camPos && minX <= maxX &&
    camPos[0] >= minX - 0.05 && camPos[0] <= maxX + 0.05 &&
    camPos[1] >= minY - 0.05 && camPos[1] <= maxY + 0.05 &&
    camPos[2] >= minZ - 0.05 && camPos[2] <= maxZ + 0.05,
  );

  // If async interior-occlusion guard fired while camera is inside bounds, suppress
  // overhead ceiling casters above the camera (or monolithic enclosing shell if no separate ceiling slab)
  let suppressedTag = null;
  let casterPool = eligible;
  if (interiorGuardActive && cameraInsideCasterBounds && camPos) {
    const overheadSlabs = eligible.filter(item => item.bounds && item.bounds.minY >= camPos[1] - 0.1);
    if (overheadSlabs.length > 0) {
      const overheadSet = new Set(overheadSlabs);
      casterPool = eligible.filter(item => {
        if (overheadSet.has(item)) { bumpExcluded('interior-occlusion-guard'); return false; }
        return true;
      });
      suppressedTag = 'interior-occlusion-guard';
    } else {
      // Monolithic enclosing room box: suppress casters whose AABB strictly encloses camera
      casterPool = eligible.filter(item => {
        const b = item.bounds;
        const encloses = b &&
          camPos[0] > b.minX && camPos[0] < b.maxX &&
          camPos[1] > b.minY && camPos[1] < b.maxY &&
          camPos[2] > b.minZ && camPos[2] < b.maxZ;
        if (encloses) { bumpExcluded('interior-occlusion-guard'); return false; }
        return true;
      });
      suppressedTag = 'interior-occlusion-guard';
    }
  }

  // Sort casters by projected screen-space solid angle (r^2 / dist^2) and cap total
  // emitted draw weight (accounting for multi-material groups) strictly to maxDraws!
  const cap = Math.max(1, maxDraws);
  const drawWeightOf = ({mesh, material: mat}) => {
    if (Array.isArray(mat)) {
      const groups = mesh?.geometry?.groups;
      return Math.max(1, Array.isArray(groups) && groups.length ? groups.length : mat.length);
    }
    return 1;
  };
  let totalWeight = 0;
  for (const item of casterPool) totalWeight += drawWeightOf(item);
  let selectedCasters = casterPool;
  if (totalWeight > cap) {
    const scored = casterPool.map(item => {
      const b = item.bounds;
      const w = drawWeightOf(item);
      if (!b || !camPos) return { item, weight: w, solidAngle: b?.r ?? 1 };
      const d2 = Math.max((b.cx - camPos[0]) ** 2 + (b.cy - camPos[1]) ** 2 + (b.cz - camPos[2]) ** 2, 1e-4);
      return { item, weight: w, solidAngle: (b.r * b.r) / d2 };
    });
    scored.sort((a, b) => b.solidAngle - a.solidAngle);
    selectedCasters = [];
    let used = 0;
    for (const s of scored) {
      if (used + s.weight <= cap) {
        selectedCasters.push(s.item);
        used += s.weight;
      } else {
        bumpExcluded('max-draws-cap');
      }
    }
  }

  const casters = new Set(selectedCasters.map(c => c.mesh));
  const receivers = new Set(eligible.map(c => c.mesh));
  for (const floor of groundReceivers) receivers.add(floor);
  if (chosen.isSpotLight && spotLayers && camera && spotLights.length > 3)
    rankSpotCoverage(spotLights, eligible, camera, receiverFrustum);
  const primary = chosen.isSpotLight ? spotLights[0].light : chosen;
  const mapSize = useCsm3 ? csm3Size : 1024;
  return Object.freeze({
    active: true,
    light: primary,
    ...(primary.isSpotLight && spotLayers ? {spotOwner} : {}),
    ...(chosen.isSpotLight ? {spots: Object.freeze(spotLights.slice(0, 3).map(s => s.light))} : {}),
    synthesized: true,
    preserveExplicitCasters: false,
    useCsm3,
    mapSize,
    overrideMapSize: useCsm3 ? null : 1024,
    overrideBias: -0.0004,
    casters,
    receivers,
    cameraInsideCasterBounds,
    suppressed: suppressedTag,
    provenance: Object.freeze({
      shadows: Object.freeze({
        light: primary.name || primary.type || 'Light',
        synthesized: true,
        cascades: useCsm3 ? 3 : 1,
        mapSize,
        detectionMode: 'heuristic-default-equality',
        suppressed: suppressedTag,
      }),
      excluded: Object.freeze({ byReason: Object.freeze({ ...excludedByReason }) }),
    }),
  });
}

// In an orthographic sun map every point along a light ray shares XY.
// Project the eight camera corners onto the map. Support planes around
// their projection bound the entire extrusion, including unseen casters.
export function shadowReceiverPlanes(three, cameraClip, sunClip, size, radius) {
  if(!cameraClip || sunClip[3] || sunClip[7] || sunClip[11] || sunClip[15]!==1)return null;
  const inverse=new three.Matrix4().fromArray(cameraClip).invert();
  const map=new three.Matrix4().fromArray(sunClip).multiply(inverse);
  const corners=[];
  for(const z of [0,1])for(const y of [-1,1])for(const x of [-1,1]){
    const v=new three.Vector4(x,y,z,1).applyMatrix4(map);
    if(!(v.w>1e-7 && Number.isFinite(v.w)))return null;
    v.divideScalar(v.w);
    if(!(Math.max(Math.abs(v.x),Math.abs(v.y))<1e5))return null;
    corners.push(v);
  }
  // PCSS reaches six radii plus bilinear neighbours. Pad both axes
  // and include raster/rounding slack before testing diagonal planes.
  const pad=2*Math.SQRT2*(6*radius+3)/size;
  const planes=[];
  for(let i=0;i<16;i++){
    const x=Math.cos(i*Math.PI/8),y=Math.sin(i*Math.PI/8);
    let limit=-Infinity;
    for(const v of corners)limit=Math.max(limit,v.x*x+v.y*y);
    planes.push(x,y,limit+pad);
  }
  return planes;
}

// A private camera keeps synthesized coverage independent of the source
// shadow camera, its coordinate system and its update hooks.
function stagedSpotProjection(three, light) {
  const {shadow} = light;
  const fov = Math.min(170, Math.max(5, (light.angle ?? Math.PI / 3) * 2 * (180 / Math.PI) * (shadow.focus ?? 1)));
  const far = light.distance > 0 ? light.distance : 100;
  const camera = new three.PerspectiveCamera(fov, shadow.aspect ?? 1, 0.5, Math.max(2, far));
  camera.position.set(...readWorldPoint(light, [0, 5, 0]));
  camera.lookAt(...readWorldPoint(light.target, [0, 0, 0]));
  camera.updateMatrixWorld(true);
  const clip = new three.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const frustum = new three.Frustum().setFromProjectionMatrix(clip);
  for (let c = 0; c < 4; c++) clip.elements[c * 4 + 2] = 0.5 * (clip.elements[c * 4 + 2] + clip.elements[c * 4 + 3]);
  return {viewProjection: Object.freeze(Array.from(clip.elements, v => finite(v, 'light clip matrix'))), frustum};
}

/** Borrow source camera/state; own only depth resources and caster bindings.
 * Static map/camera identity changes require a replacement through prepare().
 * autoUpdate:false deliberately retains the last published map until needsUpdate.
 */
export async function createGpuThreeShadow(device, light, {three, maxBytes = 64 * 1024 * 1024,
  casterLayouts,
  spotLayers = false,
  maxDraws = 1024, maxMeshes = 1024, label = 'f3d-three-shadow', signal, clipping = false, maxClippingPlanes = 8, textureTransforms = false, alphaMaps = false, alphaTextureComponent = 'g', filter = 'vogel5', texelSnap = false, staticCache = false, csm3 = false, csm3Size = 1024, csm3Lambda = 0.72, csm3LightSize = 2.0, csm3Temporal = true, csm3MaxDistance, synthesized = false, overrideMapSize = null, overrideBias = null, hashedAlpha = false} = {}) {
  if(typeof clipping!=='boolean'||!Number.isSafeInteger(maxClippingPlanes)||maxClippingPlanes<1||maxClippingPlanes>64)
    fail('OPTIONS','Invalid clipping profile');
  if(typeof textureTransforms!=='boolean') fail('OPTIONS','textureTransforms must be boolean');
  if(typeof alphaMaps!=='boolean') fail('OPTIONS','alphaMaps must be boolean');
  if(!['pcf3x3','vogel5','pcss'].includes(filter)) fail('OPTIONS',`Unsupported shadow filter: ${filter}`);
  if(typeof texelSnap!=='boolean') fail('OPTIONS','texelSnap must be boolean');
  if(typeof staticCache!=='boolean') fail('OPTIONS','staticCache must be boolean');
  if(typeof spotLayers!=='boolean') fail('OPTIONS','spotLayers must be boolean');
  if(typeof csm3!=='boolean') fail('OPTIONS','csm3 must be boolean');
  if(!Number.isSafeInteger(csm3Size)||csm3Size<64||csm3Size>4096) fail('OPTIONS','Invalid csm3Size');
  if(typeof csm3Lambda!=='number'||!Number.isFinite(csm3Lambda)||csm3Lambda<0||csm3Lambda>1) fail('OPTIONS','Invalid csm3Lambda');
  if(typeof csm3LightSize!=='number'||!Number.isFinite(csm3LightSize)||csm3LightSize<=0) fail('OPTIONS','Invalid csm3LightSize');
  if(typeof csm3Temporal!=='boolean') fail('OPTIONS','csm3Temporal must be boolean');
  const shape = inspectThreeShadow(light, three);
  if (spotLayers && (!synthesized || !light.isSpotLight || csm3))
    fail('OPTIONS', 'Spotlight layers require automatically staged spots');
  const useCsm3 = csm3 && light.isDirectionalLight === true && !shape.sun;
  positive(maxBytes, 'shadow budget'); positive(maxDraws, 'caster draw capacity'); positive(maxMeshes, 'caster binding capacity');
  if (typeof label !== 'string') fail('OPTIONS', 'Expected a shadow label');
  if (signal !== undefined && (!signal || typeof signal.aborted !== 'boolean' ||
      typeof signal.addEventListener !== 'function' || typeof signal.removeEventListener !== 'function')) fail('OPTIONS', 'Expected AbortSignal');
  if (signal?.aborted) fail('ABORTED', 'Source shadow construction was aborted');
  let map = null, disposed = false, terminal = null, busy = false, snapshot = null, renderedFrame = null, rendered = 0, cachedHits = 0, lastStaticSig = null, rejectStopped;
  let staticCascadeRebuilds = 0, staticCascadeHits = 0, lastDynamicCount = 0, lastStaticCount = 0;
  const staticCascadeRebuildsByLayer = [0, 0, 0];
  const staticCascadeHitsByLayer = [0, 0, 0];
  const guardBandStates = [null, null, null];
  const hasBuiltStatic = [false, false, false];
  const staticLayerDirty = [true, true, true];
  const casterMobility = new WeakMap();
  let cachedReceivers=null;
  // Retain the actual footprint written into the static atlas. A demoted
  // or removed caster no longer has a current draw to tell us what to erase.
  let lastStaticMeshes = new Map();
  const casterMetaByMesh = new WeakMap();
  const resolveCasterMeta = mesh => (mesh && typeof mesh === 'object' ? casterMetaByMesh.get(mesh) ?? null : null);
  const stopped = new Promise((_, reject) => { rejectStopped = reject; }); stopped.catch(() => {});
  const clip = new three.Matrix4(), frames = new WeakSet();
  function release() { signal?.removeEventListener('abort', onAbort); map?.dispose(); map = null; snapshot = null; }
  function stop(error) { if (!terminal && !disposed) { terminal = error; rejectStopped(error); if (!busy) release(); } }
  function onAbort() { stop(new ThreeShadowError('ABORTED', 'Source shadows were aborted')); }
  function live() {
    if (disposed) fail('DISPOSED', 'Source shadows are disposed');
    if (terminal) throw terminal;
    if (map?.failed || map?.disposed) { stop(new ThreeShadowError('DEVICE', 'Projected shadow resources failed')); throw terminal; }
  }
  function check() {
    live();
    if (!same(shape.signature, inspectThreeShadow(light, three).signature)) fail('PREPARE', 'Light camera/map extent changed; call prepare()');
  }
  const effWidth = useCsm3 ? csm3Size : (overrideMapSize ?? shape.width);
  const effHeight = useCsm3 ? csm3Size : (overrideMapSize ?? shape.height);
  function shadowBiasIsZero(l) { return (l?.shadow?.bias ?? 0) === 0; }
  signal?.addEventListener('abort', onAbort, {once: true});
  try {
    if (signal?.aborted) onAbort(); live();
    const constructing = createGpuAnimationShadowMap(device, {
      width: effWidth,
      height: effHeight,
      ...(useCsm3 || spotLayers ? {arrayLayers: 3} : {}),
      ...(hashedAlpha ? {hashedAlpha: true} : {}),
      ...(casterLayouts ? {casterLayouts} : {}),
      maxBytes, maxDraws, maxMeshes, label, filter: 'linear', alphaTextureComponent, ...(alphaMaps?{alphaMaps}:{}), ...(textureTransforms?{textureTransforms}:{}), ...(clipping?{clipping,maxClippingPlanes}:{}),
    }).then(value => {
      if (disposed || terminal) { value.dispose(); throw terminal ?? new ThreeShadowError('DISPOSED', 'Source shadows are disposed'); }
      map = value; return value;
    });
    await waitForGpuWork(constructing, stopped); check();
  } catch (error) { stop(error); throw error; }
  const owner = Object.freeze({source: light, signature: shape.signature, csm3Active: useCsm3, spotLayers,
    get allocatedBytes() { return map?.allocatedBytes ?? 0; },
    get disposed() { return disposed; }, get failed() { return terminal !== null || !!map?.failed; },
    get version() { return snapshot?.version ?? 0; }, get renderCount() { return rendered; }, get cachedHitCount() { return cachedHits; },
    get csm3Diagnostics() {
      return useCsm3 ? Object.freeze({
        csm3Active: true,
        layerSize: csm3Size,
        layerCount: 3,
        staticCascadeRebuilds,
        staticCascadeHits,
        staticCascadeRebuildsByLayer: Object.freeze([...staticCascadeRebuildsByLayer]),
        staticCascadeHitsByLayer: Object.freeze([...staticCascadeHitsByLayer]),
        dynamicCasterCount: lastDynamicCount,
        staticCasterCount: lastStaticCount,
        workingAtlasAllocated: map?.workingAtlasAllocated ?? false,
        totalShadowRenders: rendered,
      }) : null;
    },
    matches() { live(); return same(shape.signature, inspectThreeShadow(light, three).signature); }, check,
    async addMesh(gpu, material, sceneDeformer = false) {
      check();
      const constructing = map.addMesh(gpu, material).then(mesh => {
        if (disposed || terminal) { mesh.dispose(); throw terminal ?? new ThreeShadowError('DISPOSED', 'Source shadows are disposed'); }
        if (mesh && typeof mesh === 'object') {
          casterMetaByMesh.set(mesh, {
            gpu, sceneDeformer,
            solidDepth: material?.alphaMode === 'OPAQUE' && !material.alphaTest &&
              !material.baseColorTexture && !material.alphaTexture,
            deformed: Boolean(gpu?.deformer || gpu?.skeleton || gpu?.morphTargetInfluences),
            instances: material?.instances ?? null,
            baseColorTexture: material?.baseColorTexture ?? null,
            alphaTexture: material?.alphaTexture ?? null,
          });
        }
        return mesh;
      });
      const mesh = await waitForGpuWork(constructing, stopped);
      try { check(); return mesh; } catch (error) { mesh.dispose(); throw error; }
    },
    capture(viewCamera, captureOptions = {}) {
      check(); if (busy) fail('REENTRANT', 'Cannot capture during shadow submission');
      if (spotLayers) {
        const selected = captureOptions.spots;
        if (!Array.isArray(selected) || !selected.length || selected.length > 3 ||
            selected.some((s, i) => !s?.source?.isSpotLight || selected.findIndex(a => a.source === s.source) !== i))
          fail('LIGHT', 'Capture one to three distinct spotlights');
        // Preserve occupied layers across priority changes. Fill gaps with
        // incoming lamps, keeping the descriptor's active prefix contiguous.
        const slots = new Array(selected.length), pending = [];
        for (const item of selected) {
          const index = renderedFrame?.spots?.findIndex(s => s.source === item.source) ?? -1;
          if (index >= 0 && index < slots.length) slots[index] = item;
          else pending.push(item);
        }
        for (let i = 0; i < slots.length; i++) slots[i] ??= pending.shift();
        const spots = slots.map(({source, lightIndex}) => {
          const {shadow} = inspectThreeShadow(source, three);
          return Object.freeze({...stagedSpotProjection(three, source), source, lightIndex,
            needsUpdate: shadow.needsUpdate,
            bias: overrideBias !== null && shadowBiasIsZero(source) ? -overrideBias : -shadow.bias,
            normalBias: shadow.normalBias, strength: shadow.intensity, radius: shadow.radius});
        });
        // The camera-visible list does not bound casters for a different
        // spotlight. Cull against each private projection during submission.
        const frame = Object.freeze({update: true, frustum: null, spots: Object.freeze(spots),
          primaryLightIndex: selected[0].lightIndex});
        frames.add(frame);
        return frame;
      }
      const {shadow, camera} = shape, needsUpdate = shadow.needsUpdate;
      const {sourceMap} = captureOptions;
      const update = (sourceMap?.autoUpdate !== false || sourceMap.needsUpdate) && (shadow.autoUpdate || needsUpdate);
      // WebGLShadowMap skips a frozen light even before it has a map. Direct
      // shadow owner callers still require an explicit first publication.
      if (sourceMap && !update && !snapshot) return null;
      if (!update && !snapshot) fail('UNRENDERED', 'A manual shadow needs needsUpdate=true before its first frame');
      let viewProjection = null, frustum = null, cascades;
      if (useCsm3) {
        if (!(viewCamera instanceof three.Camera)) fail('CAMERA', 'Auto-CSM3 shadows follow the viewing camera');
        const taaOn = captureOptions?.taaEnabled !== false;
        const taaReset = captureOptions?.taaResetFrame === true;
        const frameIdx = csm3Temporal && taaOn
          ? Math.max(0, Math.trunc(captureOptions?.frameIndex ?? 0)) % 64
          : 0;
        if (update) {
          cascades = computeAutoCsmCascades(light, viewCamera, {
            cascades: 3,
            lambda: csm3Lambda,
            layerWidth: csm3Size,
            layerHeight: csm3Size,
            maxDistance: csm3MaxDistance,
            receiverFar: captureOptions?.receiverFar,
            texelSnap: texelSnap !== false,
            baseNormalBias: shadow.normalBias,
            casterBounds: captureOptions?.casterBounds ?? null,
            guardBandStates: staticCache ? guardBandStates : null,
            three,
          });
          viewProjection = cascades[0].viewProjection;
        } else if (renderedFrame?.cascades) {
          cascades = renderedFrame.cascades;
          viewProjection = cascades[0].viewProjection;
        }
        const frame = Object.freeze({
          csm3: true,
          update,
          needsUpdate: shadow.needsUpdate,
          viewProjection,
          frustum: null,
          cascades,
          bias: -shadow.bias,
          normalBias: shadow.normalBias,
          strength: shadow.intensity,
          lightSize: csm3LightSize,
          frameIndex: frameIdx,
          temporalHashedShadow: Boolean(hashedAlpha && csm3Temporal && taaOn && !taaReset),
        });
        frames.add(frame); return frame;
      }
      if (shape.sun) {
        if (!(viewCamera instanceof three.Camera)) fail('CAMERA', 'Sun shadows follow the viewing camera');
        if (sourceMap && !update) {
          const frame = Object.freeze({...renderedFrame, update: false, bias: -shadow.bias,
            normalBias: shadow.normalBias, strength: shadow.intensity, radius: shadow.radius});
          frames.add(frame); return frame;
        }
        // Cascades depend on the viewing camera: refit every frame, as upstream.
        shadow.updateMatrices(light, viewCamera); check();
        const {tileWidth, tileHeight} = shape.sun;
        cascades = Object.freeze([0, 1].map(i => {
          const c = shadow.getCamera(i), v = shadow.getViewport(i);
          clip.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
          if (c.coordinateSystem === three.WebGLCoordinateSystem)
            for (let k = 0; k < 4; k++) clip.elements[k * 4 + 2] = 0.5 * (clip.elements[k * 4 + 2] + clip.elements[k * 4 + 3]);
          const cascadeElems = texelSnap && c.isOrthographicCamera
            ? snapOrthoShadowClip(clip.elements, tileWidth, tileHeight)
            : clip.elements;
          // Top-left pixel rect of the tile, exactly as SunShadowNode.renderShadow.
          const rect = [tileWidth * v.x, shape.height - tileHeight * (v.y + v.w), tileWidth * v.z, tileHeight * v.w];
          const d = shadow._cascadeData[i];
          return Object.freeze({viewProjection: Object.freeze(Array.from(cascadeElems, x => finite(x, 'cascade clip matrix'))),
            viewport: Object.freeze(rect),
            tile: Object.freeze([rect[0] / shape.width, rect[1] / shape.height, rect[2] / shape.width, rect[3] / shape.height]),
            cascade: Object.freeze([d.x, d.y, d.z, d.w])});
        }));
        viewProjection = cascades[0].viewProjection;
        const frame = Object.freeze({update: true, needsUpdate, viewProjection, frustum: null, cascades, bias: -shadow.bias,
          normalBias: shadow.normalBias, strength: shadow.intensity, radius: shadow.radius});
        frames.add(frame); return frame;
      }
      // Toggling castShadow can change staging without replacing the light
      // or allocating a different map. Use the same plan as caster selection.
      const staged = captureOptions.stagingPlan?.synthesized ?? synthesized;
      const stagedBias = captureOptions.stagingPlan ? captureOptions.stagingPlan.overrideBias : overrideBias;
      const autoSun = staged && light.isDirectionalLight && filter === 'pcss';
      let fitted = !update && renderedFrame?.fitted === true;
      let fitState = null;
      if (update) {
        if (staged && light.isSpotLight) {
          ({viewProjection, frustum} = stagedSpotProjection(three, light));
        } else if (captureOptions.fitSunDistance > 0 && autoSun &&
                   (viewCamera?.isPerspectiveCamera || viewCamera?.isOrthographicCamera) && !viewCamera.view?.enabled && !viewCamera.filmOffset &&
                   detectUntouchedShadowDefaults(light).cameraUntouched && camera.zoom === 1 && !camera.view?.enabled &&
                   camera.projectionMatrix.equals(clip.makeOrthographic(-5, 5, 5, -5, .5, 500, camera.coordinateSystem))) {
          // Fit the existing single map. Keep small camera moves within
          // its texel-snapped guard band, without moving the public light.
          const [fit] = computeAutoCsmCascades(light, viewCamera, {
            cascades: 1, layerWidth: effWidth, layerHeight: effHeight, texelSnap,
            minDistance: captureOptions.fitSunNear, maxDistance: captureOptions.fitSunDistance,
            casterBounds: captureOptions.casterBounds, focusCasters: true,
            guardBandStates: staticCache ? guardBandStates : null,
          });
          fitted = true;
          fitState = fit.nextGuardBandState;
          viewProjection = fit.viewProjection;
          frustum = new three.Frustum().setFromProjectionMatrix(clip.fromArray(viewProjection), three.WebGPUCoordinateSystem);
        } else {
          shadow.updateMatrices(light); check();
          clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
          if (camera.coordinateSystem === three.WebGLCoordinateSystem)
            for (let c = 0; c < 4; c++) clip.elements[c * 4 + 2] = 0.5 * (clip.elements[c * 4 + 2] + clip.elements[c * 4 + 3]);
          const shadowElems = texelSnap && camera.isOrthographicCamera
            ? snapOrthoShadowClip(clip.elements, effWidth, effHeight)
            : clip.elements;
          viewProjection = Object.freeze(Array.from(shadowElems, v => finite(v, 'light clip matrix')));
          frustum = shadow.getFrustum();
          if (!(frustum instanceof three.Frustum)) fail('CAMERA', 'Expected the native light frustum');
        }
      }
      // r186 adds source bias to normalized depth; the core subtracts its bias.
      // A fixed fraction of the default 499.5-unit depth range can detach
      // small casters by 20 cm. Only synthesized directional PCSS can infer
      // a receiver footprint. Capture edits to authored bias on every frame.
      const defaults = shadowBiasIsZero(light) && stagedBias !== null;
      const receiverPlane = defaults && autoSun && shadow.normalBias === 0;
      const receivers=fitted && update && receiverPlane && shadow.autoUpdate && captureOptions.receiverClip
        ? shadowReceiverPlanes(three,captureOptions.receiverClip,viewProjection,Math.min(effWidth,effHeight),Math.max(3,shadow.radius)) : null;
      const frame = Object.freeze({update, needsUpdate, viewProjection, frustum,
        ...(receivers ? {receivers:Object.freeze(receivers)} : {}),
        ...(fitted ? {fitted, fitState} : {}),
        bias: defaults ? (autoSun ? 0 : -stagedBias) : -shadow.bias,
        ...(receiverPlane ? {receiverPlane:true} : {}),
        normalBias: shadow.normalBias, strength: shadow.intensity,
        radius: autoSun ? Math.max(3, shadow.radius) : shadow.radius});
      frames.add(frame); return frame;
    },
    render(frame, draws) {
      check(); if (busy) fail('REENTRANT', 'Source shadow submission cannot be reentered');
      if (!frames.has(frame)) fail('FRAME', 'Capture the source light before submitting its shadow frame');
      if (!Array.isArray(draws) || draws.length > maxDraws) fail('LIMIT', 'Shadow caster draw list exceeds capacity');
      busy = true;
      try {
        if (frame.csm3 || frame.spots) {
          if (frame.update) {
            const staticDraws = [];
            const dynamicDraws = [];
            const currentStaticMeshes = new Map();
            const edits = [];

            for (let i = 0; i < draws.length; i++) {
              const rawDraw = draws[i];
              const {worldSphere: bounds, neverPromote: drawNeverPromote, casterKey, casterSubKey = '', hashedAlpha: drawHashedAlpha = false, ...cleanDraw} = rawDraw && typeof rawDraw === 'object' ? rawDraw : {mesh: rawDraw};
              const mobilityOwner = casterKey ?? cleanDraw.mesh;
              const meta = resolveCasterMeta(cleanDraw.mesh);
              const neverPromote = Boolean(
                drawNeverPromote ||
                meta?.deformed ||
                meta?.instances,
              );
              // Bind-pose and instance bounds can be stale on either shadow
              // route. Read all four coordinates, including holes in arrays.
              const worldSphere = neverPromote || !bounds || !Number.isFinite(bounds[0]) ||
                !Number.isFinite(bounds[1]) || !Number.isFinite(bounds[2]) ||
                !Number.isFinite(bounds[3]) || bounds[3] < 0 ? null : bounds;
              if (!staticCache) {
                staticDraws.push({cleanDraw, worldSphere, hashedAlpha: Boolean(hashedAlpha && drawHashedAlpha)});
                continue;
              }
              // Match the single-map cache, including geometry replacement
              // and alpha texture transforms. Projection changes are per layer.
              const fp = buildStaticShadowSignature({}, [cleanDraw], resolveCasterMeta);
              fp.push(Boolean(hashedAlpha && drawHashedAlpha));
              let subMap = casterMobility.get(mobilityOwner);
              if (!subMap) {
                subMap = new Map();
                casterMobility.set(mobilityOwner, subMap);
              }
              let state = subMap.get(casterSubKey);
              if (!state) {
                state = {
                  cls: neverPromote ? 'pinned-dynamic' : 'static',
                  stillFrames: 0,
                  demotionCount: 0,
                  cooldown: CSM3_PROMOTION_BACKOFF[0],
                  lastFp: fp,
                };
                subMap.set(casterSubKey, state);
              } else {
                const moved = !same(state.lastFp, fp);
                state.lastFp = fp;
                if (neverPromote) {
                  state.cls = 'pinned-dynamic';
                  state.stillFrames = 0;
                } else if (state.cls === 'static') {
                  if (moved) {
                    const idx = state.demotionCount;
                    state.demotionCount++;
                    state.stillFrames = 0;
                    if (idx >= CSM3_PROMOTION_BACKOFF.length) {
                      state.cls = 'pinned-dynamic';
                    } else {
                      state.cls = 'dynamic';
                      state.cooldown = CSM3_PROMOTION_BACKOFF[idx];
                    }
                  }
                } else if (state.cls === 'dynamic') {
                  if (moved) {
                    state.stillFrames = 0;
                  } else {
                    state.stillFrames++;
                    if (state.stillFrames >= state.cooldown) {
                      state.cls = 'static';
                      state.stillFrames = 0;
                    }
                  }
                }
              }
              if (state.cls === 'static') {
                staticDraws.push({cleanDraw, worldSphere, hashedAlpha: Boolean(hashedAlpha && drawHashedAlpha)});
                const old = lastStaticMeshes.get(state);
                // Ambiguous duplicate keys cannot identify a unique old footprint.
                if (currentStaticMeshes.has(state)) {
                  currentStaticMeshes.set(state, null);
                  edits.push(null);
                } else if (old !== undefined && (old === worldSphere || old && worldSphere && same(old, worldSphere))) {
                  currentStaticMeshes.set(state, old);
                } else {
                  if (old !== undefined) edits.push(old);
                  edits.push(worldSphere);
                  currentStaticMeshes.set(state, worldSphere && Array.from(worldSphere));
                }
              } else {
                dynamicDraws.push({cleanDraw, worldSphere, hashedAlpha: Boolean(hashedAlpha && drawHashedAlpha)});
              }
            }

            if (staticCache) {
              for (const [state, sphere] of lastStaticMeshes) {
                if (!currentStaticMeshes.has(state)) edits.push(sphere);
              }
            }

            let anyWork = false;
            const layers = Array.from({length: 3}, (_, idx) => {
              const c = (frame.spots ?? frame.cascades)[idx];
              const previous = renderedFrame?.spots?.[idx];
              if (!c) {
                // Retire dependencies when the last occupant leaves a layer.
                if (previous) anyWork = true;
                return {viewProjection: frame.spots[0].viewProjection, rebuildStatic: !!previous, staticDraws: [], dynamicDraws: []};
              }
              // Another queued frame may have replaced a projection that
              // was reusable at capture. Check the last submitted layer.
              const changed = frame.spots
                ? previous?.source !== c.source || !same(previous.viewProjection, c.viewProjection) || c.needsUpdate
                : c.cacheRebuilt || c.nextGuardBandState !== guardBandStates[idx] || frame.needsUpdate;
              const overlaps = sphere => frame.spots
                ? !sphere || c.frustum.planes.every(p => p.normal.x * sphere[0] + p.normal.y * sphere[1] +
                    p.normal.z * sphere[2] + p.constant >= -sphere[3])
                : sphereOverlapsOrthoCascade(sphere, c.viewProjection, c.cascade[3], c.zDepth);
              const rebuildStatic = !hasBuiltStatic[idx] || changed || staticLayerDirty[idx] || !staticCache || edits.some(overlaps);
              if (rebuildStatic) {
                staticCascadeRebuilds++;
                staticCascadeRebuildsByLayer[idx]++;
                hasBuiltStatic[idx] = true;
                staticLayerDirty[idx] = false;
                anyWork = true;
              } else {
                staticCascadeHits++;
                staticCascadeHitsByLayer[idx]++;
                cachedHits++;
              }
              // F3D-VQ2.8 Cache-Preservation Rule:
              // - Cascade 0 (near): when hashedAlpha + csm3Temporal is active, keep
              //   hashed-alpha foliage out of staticTexture layer 0 so solid static
              //   geometry stays cached and layer-0 foliage renders cleanly in the
              //   dynamic overlay (temporal IGN on steady frames, static -1 on reset
              //   frames — zero double-stamping across reset -> steady transitions!).
              // - Cascades 1 & 2 (cached static): deterministic static 3D hash (-1,
              //   no frameIndex) so static trees incur 0 rebuilds on cascades 1 & 2!
              const splitLayer0Hashed = frame.csm3 && idx === 0 && hashedAlpha && csm3Temporal;
              const layerStatic = rebuildStatic
                ? staticDraws
                    .filter(d => !(splitLayer0Hashed && d.hashedAlpha) && overlaps(d.worldSphere))
                    .map(d => (d.hashedAlpha ? {...d.cleanDraw, hashedAlphaFrame: -1} : d.cleanDraw))
                : [];
              const layerDynamic = [];
              if (splitLayer0Hashed) {
                const l0Frame = frame.temporalHashedShadow === true ? frame.frameIndex : -1;
                for (const d of staticDraws) {
                  if (d.hashedAlpha && overlaps(d.worldSphere)) {
                    layerDynamic.push({...d.cleanDraw, hashedAlphaFrame: l0Frame});
                  }
                }
              }
              for (const d of dynamicDraws) {
                if (overlaps(d.worldSphere)) {
                  const hf = d.hashedAlpha
                    ? resolveShadowCascadeHashedAlphaFrame(idx, {
                        hashedAlpha: true,
                        csm3Temporal: !!frame.csm3 && csm3Temporal,
                        taaEnabled: frame.temporalHashedShadow,
                        frameIndex: frame.frameIndex,
                      })
                    : null;
                  layerDynamic.push(hf !== null ? {...d.cleanDraw, hashedAlphaFrame: hf} : d.cleanDraw);
                }
              }
              if (layerDynamic.length > 0) anyWork = true;
              return {
                viewProjection: c.viewProjection,
                rebuildStatic,
                staticDraws: layerStatic,
                dynamicDraws: layerDynamic,
              };
            });

            lastStaticCount = staticDraws.length;
            lastDynamicCount = dynamicDraws.length;
            let next;
            try {
              map.renderLayers({layers});
              next = map.sample(device); live();
            } catch (error) {
              // An earlier layer may already have reached the queue.
              staticLayerDirty.fill(true);
              throw error;
            }
            if (staticCache) lastStaticMeshes = currentStaticMeshes;
            if (staticCache && frame.csm3) {
              for (let idx = 0; idx < frame.cascades.length; idx++) {
                if (frame.cascades[idx].nextGuardBandState) {
                  guardBandStates[idx] = frame.cascades[idx].nextGuardBandState;
                }
              }
            }
            snapshot = next;
            if (anyWork) rendered++;
            if (frame.csm3 && frame.needsUpdate) shape.shadow.needsUpdate = false;
          } else if (draws.length) {
            fail('FRAME', 'A frozen shadow frame does not accept new caster draws');
          }
          frames.delete(frame); renderedFrame = frame; live(); return owner;
        }
        if (frame.update) {
          const canReuseStatic = staticCache && snapshot !== null && !frame.needsUpdate;
          const sig = staticCache ? buildStaticShadowSignature(frame, draws, resolveCasterMeta, canReuseStatic ? lastStaticSig : null) : null;
          const unchanged=canReuseStatic && lastStaticSig && lastStaticSig === sig;
          const covered=!cachedReceivers || (frame.receivers &&
            frame.receivers.every((v,i)=>i%3!==2 || v<=cachedReceivers[i]));
          if (unchanged && covered) {
            cachedHits++;
          } else {
            const cleanNonCsmDraws = draws.map(raw => {
              if (!raw || typeof raw !== 'object' || !Object.hasOwn(raw, 'hashedAlpha')) return raw;
              const {hashedAlpha: drawHashedAlpha, ...rest} = raw;
              return hashedAlpha && drawHashedAlpha ? {...rest, hashedAlphaFrame: -1} : rest;
            });
            // Allow small camera moves. On leaving this region with the
            // same map and casters, restore full coverage once for reuse.
            const planes=!unchanged && frame.receivers && draws.some(d=>{
              if(!d?.trimInstances)return false;
              const n=resolveCasterMeta(d.mesh)?.instances?.activeCount;
              return n>512 && n*d.count>=32768;
            })
              ? frame.receivers.map((v,i)=>i%3===2?v+0.04:v) : null;
            // A later tile or sample can fail after writing the shared map.
            // Only a fully published replacement may authorize another hit.
            lastStaticSig = null;
            if (frame.cascades) map.render({cascades: frame.cascades.map(c => ({viewProjection: c.viewProjection, viewport: c.viewport})), draws: cleanNonCsmDraws});
            else map.render({viewProjection: frame.viewProjection, draws: cleanNonCsmDraws,receiverPlanes:planes});
            const next = map.sample(device); live();
            snapshot = next; rendered++;
            lastStaticSig = sig;
            cachedReceivers=planes;
            guardBandStates[0] = frame.fitState ?? null;
            if (frame.needsUpdate) shape.shadow.needsUpdate = false;
          }
        } else if (draws.length) fail('FRAME', 'A frozen shadow frame does not accept new caster draws');
        frames.delete(frame); renderedFrame = frame; live(); return owner;
      } finally { busy = false; if (terminal || disposed) release(); }
    },
    // Frozen maps intentionally do not recapture core pose dependencies: source
    // autoUpdate:false asks to keep OLD depths even after geometry/poses change.
    // This facade only returns a snapshot previously issued by the actual map.
    sample(borrowedDevice) {
      live(); if (borrowedDevice !== device) fail('DEVICE', 'Shadow and receiver must share one device');
      if (!snapshot) fail('UNRENDERED', 'Render the source shadow before receiving it');
      return snapshot;
    },
    descriptor(frame, lightIndex, lightCount = 8) {
      live();
      if (frame !== renderedFrame || !snapshot) fail('FRAME', 'Submit this captured frame before receiving its map');
      if (!Number.isInteger(lightCount) || lightCount > 64 || !Number.isInteger(lightIndex) ||
          lightIndex < 0 || lightIndex >= lightCount) fail('LIGHT', 'Invalid shadow light index');
      if (frame.spots) {
        if (frame.primaryLightIndex !== lightIndex) fail('LIGHT', 'The spotlight packet changed');
        return {map: owner, spots: frame.spots.map(({viewProjection, lightIndex, bias, normalBias, strength, radius}) =>
          ({viewProjection, lightIndex, bias, normalBias, strength, radius, filter}))};
      }
      if (frame.csm3) {
        return {
          map: owner,
          csm3: true,
          lightIndex,
          bias: frame.bias,
          normalBias: frame.normalBias,
          strength: frame.strength,
          lightSize: frame.lightSize,
          frameIndex: frame.frameIndex,
          cascades: frame.cascades.map(c => ({viewProjection: c.viewProjection, meta: c.meta, cascade: c.cascade})),
        };
      }
      return {map: owner, lightIndex, bias: frame.bias, normalBias: frame.normalBias, strength: frame.strength,
        filter, radius: frame.radius,
        ...(frame.fitted ? {fitted:true} : {}),
        ...(frame.receiverPlane ? {receiverPlane:true} : {}),
        ...(frame.cascades ? {cascades: frame.cascades.map(c => ({viewProjection: c.viewProjection, tile: c.tile, cascade: c.cascade}))} : {})};
    },
    async whenIdle() {
      live();
      try { await waitForGpuWork(map.whenIdle(), stopped); live(); return owner; }
      catch (error) { if (map?.failed) stop(error); throw error; }
    },
    dispose() {
      if (busy) fail('REENTRANT', 'Cannot dispose during source shadow submission');
      if (!disposed) { disposed = true; rejectStopped(new ThreeShadowError('DISPOSED', 'Source shadows are disposed')); release(); }
    },
  });
  return owner;
}

/** Selective receivers over already-prepared optional-shadow core pipelines.
 * Adjacent equal-receiver draws stay together; global source order is never
 * changed. Additional spans load prior color/depth, including MSAA storage.
 * This explicit composition trades extra passes for reusing the core pipeline;
 * it is not a single-pass or measured acceleration claim.
 */
export function withThreeShadowReceivers(renderer, maxDraws = 1024) {
  positive(maxDraws, 'color draw capacity');
  let busy = false, terminal = null, drawCount = 0, drawCallCount = 0, colorPassCount = 0;
  function live() { if (terminal) throw terminal; if (renderer.disposed) fail('DISPOSED', 'Source color renderer is disposed'); }
  const wrapped = Object.freeze({
    addMesh(gpu, options) { live(); return renderer.addMesh(gpu, options); },
    addProgramMeshImmediate(gpu, options) { live(); return renderer.addProgramMeshImmediate(gpu, options); },
    get failed() { return terminal !== null || renderer.failed; }, get disposed() { return renderer.disposed; },
    get allocatedBytes() { return renderer.allocatedBytes; }, get bundleDiagnostics() { return renderer.bundleDiagnostics; },
    get drawCount() { return drawCount; }, get drawCallCount() { return drawCallCount; }, get colorPassCount() { return colorPassCount; },
    render(frame, continueScene = undefined) {
      live(); if (busy) fail('REENTRANT', 'Source color submission cannot be reentered');
      if (!frame || !Array.isArray(frame.draws) || frame.draws.length > maxDraws) fail('LIMIT', 'Source color draw list exceeds capacity');
      const spans = [];
      for (const input of frame.draws) {
        if (!input || typeof input !== 'object' || typeof input.receiveShadow !== 'boolean') fail('FRAME', 'Expected an explicit receiver flag');
        const {receiveShadow, ...draw} = input;
        const shadowed = receiveShadow && frame.shadow != null;
        if (!spans.length || spans.at(-1).shadowed !== shadowed) spans.push({shadowed, draws: []});
        spans.at(-1).draws.push(draw);
      }
      if (!spans.length) spans.push({shadowed: false, draws: []});
      busy = true; let submitted = 0, calls = 0;
      try {
        for (const span of spans) {
          renderer.render({...frame, draws: span.draws, shadow: span.shadowed ? frame.shadow : null,
            ...(submitted ? {loadOp: 'load', loadOps: undefined, depthLoadOp: 'load',
              ...(frame.stencilLoadOp !== undefined ? {stencilLoadOp: 'load'} : {})} : {})},
            spans.length === 1 ? continueScene : undefined);
          submitted++; calls += renderer.drawCallCount;
        }
        drawCount = frame.draws.length; drawCallCount = calls; colorPassCount = submitted;
        return wrapped;
      } catch (error) {
        // A failure after a preceding span is not a rollbackable frame. Do not
        // keep a partially submitted color owner available for accidental retry.
        if (submitted || renderer.failed) { terminal = error; renderer.dispose(); }
        throw error;
      } finally { busy = false; }
    },
    async whenIdle() { live(); await renderer.whenIdle(); live(); return wrapped; },
    dispose() { if (busy) fail('REENTRANT', 'Cannot dispose during source color submission'); renderer.dispose(); },
  });
  return wrapped;
}
