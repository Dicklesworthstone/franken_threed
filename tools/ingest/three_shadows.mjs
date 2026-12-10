/** Explicit r186 projected shadows over the existing depth/color renderers.
 * Owns a private native map, never light.shadow.map or the borrowed geometry.
 * Source camera controls are retained; filtering is the core fixed 3x3 PCF
 * profile, not a claim of WebGLRenderer shadow-map/filter equivalence.
 */
import {createGpuAnimationShadowMap} from './animation_shadow.mjs';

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

/**
 * Practical Split Scheme (PSSM, Zhang et al. 2006) 3-Cascade Auto-Fitter.
 * Fits N (1..3) texel-snapped orthographic shadow cascades tightly around the
 * viewing camera's frustum slices using rotation-invariant bounding spheres so
 * panning or rotating the camera produces ZERO shadow swimming/shimmer.
 * Packs cascades into a 2x2 shadow atlas (`[0,0]`, `[0.5,0]`, `[0,0.5]`).
 */
export function computeAutoCsmCascades(light, viewCamera, {
  cascades = 3,
  lambda = 0.72,
  mapWidth = 2048,
  mapHeight = 2048,
  maxDistance = 120,
  texelSnap = true,
  three,
} = {}) {
  if (!Number.isSafeInteger(cascades) || cascades < 1 || cascades > 3) {
    fail('OPTIONS', 'Auto-CSM supports 1 to 3 cascades');
  }
  const near = Math.max(viewCamera?.near ?? 0.1, 1e-3);
  const far = Math.min(Math.max(viewCamera?.far ?? 100, near + 0.1), Math.max(maxDistance, near + 1.0));
  const lam = Math.max(0.0, Math.min(1.0, lambda));

  // 1. PSSM split distances in positive view-space depth [near .. far]
  const splits = [near];
  for (let i = 1; i <= cascades; i++) {
    const p = i / cascades;
    const logSplit = near * Math.pow(far / near, p);
    const uniSplit = near + (far - near) * p;
    splits.push(lam * logSplit + (1.0 - lam) * uniSplit);
  }

  // 2. Build orthonormal light basis from light position -> target
  const lp = light?.position ?? {x: 10, y: 20, z: 10};
  const lt = light?.target?.position ?? {x: 0, y: 0, z: 0};
  const dx = lt.x - lp.x, dy = lt.y - lp.y, dz = lt.z - lp.z;
  const dLen = Math.hypot(dx, dy, dz) || 1;
  const fwd = [dx / dLen, dy / dLen, dz / dLen]; // light ray direction
  const upRef = Math.abs(fwd[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0];
  // right = normalize(cross(fwd, upRef))
  let rx = fwd[1] * upRef[2] - fwd[2] * upRef[1];
  let ry = fwd[2] * upRef[0] - fwd[0] * upRef[2];
  let rz = fwd[0] * upRef[1] - fwd[1] * upRef[0];
  const rLen = Math.hypot(rx, ry, rz) || 1;
  rx /= rLen; ry /= rLen; rz /= rLen;
  // up = cross(right, fwd)
  const ux = ry * fwd[2] - rz * fwd[1];
  const uy = rz * fwd[0] - rx * fwd[2];
  const uz = rx * fwd[1] - ry * fwd[0];

  // Camera world basis & frustum tangents
  const cw = viewCamera?.matrixWorld?.elements ?? [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const camPos = [cw[12], cw[13], cw[14]];
  const camRight = [cw[0], cw[1], cw[2]];
  const camUp = [cw[4], cw[5], cw[6]];
  const camFwd = [-cw[8], -cw[9], -cw[10]];
  const fovRad = ((viewCamera?.fov ?? 60) * Math.PI) / 180;
  const aspect = viewCamera?.aspect ?? 1.0;
  const tanY = Math.tan(fovRad * 0.5);
  const tanX = tanY * aspect;

  const tileW = cascades > 1 ? Math.max(1, mapWidth >> 1) : mapWidth;
  const tileH = cascades > 1 ? Math.max(1, mapHeight >> 1) : mapHeight;
  const atlasCoords = [[0, 0], [1, 0], [0, 1]];

  const out = [];
  for (let c = 0; c < cascades; c++) {
    const zNear = splits[c];
    const zFar = splits[c + 1];
    const corners = [];
    for (const z of [zNear, zFar]) {
      const hx = z * tanX;
      const hy = z * tanY;
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          corners.push([
            camPos[0] + camFwd[0] * z + camRight[0] * (sx * hx) + camUp[0] * (sy * hy),
            camPos[1] + camFwd[1] * z + camRight[1] * (sx * hx) + camUp[1] * (sy * hy),
            camPos[2] + camFwd[2] * z + camRight[2] * (sx * hx) + camUp[2] * (sy * hy),
          ]);
        }
      }
    }
    // Slice centroid + rotation-invariant bounding sphere radius (prevents texel scaling jitter!)
    let cx = 0, cy = 0, cz = 0;
    for (const p of corners) { cx += p[0]; cy += p[1]; cz += p[2]; }
    cx /= 8; cy /= 8; cz /= 8;
    let radius = 0.01;
    for (const p of corners) {
      radius = Math.max(radius, Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz));
    }
    // Quantize radius to 1/16 unit to avoid sub-pixel breathing
    radius = Math.ceil(radius * 16) / 16;

    // Light view position backed off along -fwd so tall casters behind the slice still cast shadows
    const zPullback = Math.max(radius * 3.0, 40.0);
    const ex = cx - fwd[0] * zPullback;
    const ey = cy - fwd[1] * zPullback;
    const ez = cz - fwd[2] * zPullback;
    const zDepth = zPullback + radius * 2.0;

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
    const [ax, ay] = atlasCoords[c];
    const vpRect = [ax * tileW, ay * tileH, tileW, tileH];
    const tileUv = [vpRect[0] / mapWidth, vpRect[1] / mapHeight, tileW / mapWidth, tileH / mapHeight];
    const fadeStart = zFar - 0.1 * (zFar - zNear);
    out.push(Object.freeze({
      index: c,
      viewProjection: Object.freeze(Array.from(snapped)),
      viewport: Object.freeze(vpRect),
      tile: Object.freeze(tileUv),
      cascade: Object.freeze([zNear, zFar, fadeStart, radius]),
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
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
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

/** Borrow source camera/state; own only depth resources and caster bindings.
 * Static map/camera identity changes require a replacement through prepare().
 * autoUpdate:false deliberately retains the last published map until needsUpdate.
 */
export async function createGpuThreeShadow(device, light, {three, maxBytes = 64 * 1024 * 1024,
  maxDraws = 1024, maxMeshes = 1024, label = 'f3d-three-shadow', signal, clipping = false, maxClippingPlanes = 8, textureTransforms = false, alphaMaps = false, alphaTextureComponent = 'g', filter = 'vogel5', texelSnap = false, staticCache = false} = {}) {
  if(typeof clipping!=='boolean'||!Number.isSafeInteger(maxClippingPlanes)||maxClippingPlanes<1||maxClippingPlanes>64)
    fail('OPTIONS','Invalid clipping profile');
  if(typeof textureTransforms!=='boolean') fail('OPTIONS','textureTransforms must be boolean');
  if(typeof alphaMaps!=='boolean') fail('OPTIONS','alphaMaps must be boolean');
  if(!['pcf3x3','vogel5','pcss'].includes(filter)) fail('OPTIONS',`Unsupported shadow filter: ${filter}`);
  if(typeof texelSnap!=='boolean') fail('OPTIONS','texelSnap must be boolean');
  if(typeof staticCache!=='boolean') fail('OPTIONS','staticCache must be boolean');
  const shape = inspectThreeShadow(light, three);
  positive(maxBytes, 'shadow budget'); positive(maxDraws, 'caster draw capacity'); positive(maxMeshes, 'caster binding capacity');
  if (typeof label !== 'string') fail('OPTIONS', 'Expected a shadow label');
  if (signal !== undefined && (!signal || typeof signal.aborted !== 'boolean' ||
      typeof signal.addEventListener !== 'function' || typeof signal.removeEventListener !== 'function')) fail('OPTIONS', 'Expected AbortSignal');
  if (signal?.aborted) fail('ABORTED', 'Source shadow construction was aborted');
  let map = null, disposed = false, terminal = null, busy = false, snapshot = null, renderedFrame = null, rendered = 0, cachedHits = 0, lastStaticSig = null, rejectStopped;
  function buildStaticShadowSignature(frame, draws) {
    const parts = [];
    if (frame.cascades) {
      for (const c of frame.cascades) {
        for (let i = 0; i < 16; i++) parts.push(Math.fround(c.viewProjection[i]));
      }
    } else if (frame.viewProjection) {
      for (let i = 0; i < 16; i++) parts.push(Math.fround(frame.viewProjection[i]));
    }
    parts.push(draws.length);
    for (let i = 0; i < draws.length; i++) {
      const d = draws[i];
      parts.push(d.mesh);
      const m = d.worldMatrix ?? d.modelMatrix ?? d.matrix;
      if (m && m.length >= 16) {
        for (let k = 0; k < 16; k++) parts.push(Math.fround(m[k]));
      }
      parts.push(d.instanceCount ?? 1, d.alphaCutoff ?? -1);
    }
    return parts;
  }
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
  signal?.addEventListener('abort', onAbort, {once: true});
  try {
    if (signal?.aborted) onAbort(); live();
    const constructing = createGpuAnimationShadowMap(device, {
      width: shape.width, height: shape.height, maxBytes, maxDraws, maxMeshes, label, filter: 'linear', alphaTextureComponent, ...(alphaMaps?{alphaMaps}:{}), ...(textureTransforms?{textureTransforms}:{}), ...(clipping?{clipping,maxClippingPlanes}:{}),
    }).then(value => {
      if (disposed || terminal) { value.dispose(); throw terminal ?? new ThreeShadowError('DISPOSED', 'Source shadows are disposed'); }
      map = value; return value;
    });
    await Promise.race([constructing, stopped]); check();
  } catch (error) { stop(error); throw error; }
  const owner = Object.freeze({source: light, signature: shape.signature,
    get allocatedBytes() { return map?.allocatedBytes ?? 0; },
    get disposed() { return disposed; }, get failed() { return terminal !== null || !!map?.failed; },
    get version() { return snapshot?.version ?? 0; }, get renderCount() { return rendered; }, get cachedHitCount() { return cachedHits; },
    matches() { live(); return same(shape.signature, inspectThreeShadow(light, three).signature); }, check,
    async addMesh(gpu, material) {
      check();
      const constructing = map.addMesh(gpu, material).then(mesh => {
        if (disposed || terminal) { mesh.dispose(); throw terminal ?? new ThreeShadowError('DISPOSED', 'Source shadows are disposed'); }
        return mesh;
      });
      const mesh = await Promise.race([constructing, stopped]);
      try { check(); return mesh; } catch (error) { mesh.dispose(); throw error; }
    },
    capture(viewCamera) {
      check(); if (busy) fail('REENTRANT', 'Cannot capture during shadow submission');
      const {shadow, camera} = shape, update = shadow.autoUpdate || shadow.needsUpdate;
      if (!update && !snapshot) fail('UNRENDERED', 'A manual shadow needs needsUpdate=true before its first frame');
      let viewProjection = null, frustum = null, cascades;
      if (shape.sun) {
        if (!(viewCamera instanceof three.Camera)) fail('CAMERA', 'Sun shadows follow the viewing camera');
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
        const frame = Object.freeze({update: true, viewProjection, frustum: null, cascades, bias: -shadow.bias,
          normalBias: shadow.normalBias, strength: shadow.intensity, radius: shadow.radius});
        frames.add(frame); return frame;
      }
      if (update) {
        shadow.updateMatrices(light); check();
        clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        if (camera.coordinateSystem === three.WebGLCoordinateSystem)
          for (let c = 0; c < 4; c++) clip.elements[c * 4 + 2] = 0.5 * (clip.elements[c * 4 + 2] + clip.elements[c * 4 + 3]);
        const shadowElems = texelSnap && camera.isOrthographicCamera
          ? snapOrthoShadowClip(clip.elements, shape.width, shape.height)
          : clip.elements;
        viewProjection = Object.freeze(Array.from(shadowElems, v => finite(v, 'light clip matrix')));
        frustum = shadow.getFrustum();
        if (!(frustum instanceof three.Frustum)) fail('CAMERA', 'Expected the native light frustum');
      }
      // r186 adds source bias to normalized depth; the core subtracts its bias.
      const frame = Object.freeze({update, viewProjection, frustum, bias: -shadow.bias,
        normalBias: shadow.normalBias, strength: shadow.intensity, radius: shadow.radius});
      frames.add(frame); return frame;
    },
    render(frame, draws) {
      check(); if (busy) fail('REENTRANT', 'Source shadow submission cannot be reentered');
      if (!frames.has(frame)) fail('FRAME', 'Capture the source light before submitting its shadow frame');
      if (!Array.isArray(draws) || draws.length > maxDraws) fail('LIMIT', 'Shadow caster draw list exceeds capacity');
      busy = true;
      try {
        if (frame.update) {
          const canReuseStatic = staticCache && snapshot !== null && !shape.shadow.needsUpdate;
          const sig = staticCache ? buildStaticShadowSignature(frame, draws) : null;
          if (canReuseStatic && lastStaticSig && same(lastStaticSig, sig)) {
            cachedHits++;
          } else {
            if (frame.cascades) map.render({cascades: frame.cascades.map(c => ({viewProjection: c.viewProjection, viewport: c.viewport})), draws});
            else map.render({viewProjection: frame.viewProjection, draws});
            const next = map.sample(device); live();
            snapshot = next; rendered++;
            lastStaticSig = sig;
            shape.shadow.needsUpdate = false;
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
    descriptor(frame, lightIndex) {
      live();
      if (frame !== renderedFrame || !snapshot) fail('FRAME', 'Submit this captured frame before receiving its map');
      if (!Number.isInteger(lightIndex) || lightIndex < 0 || lightIndex > 7) fail('LIGHT', 'Invalid shadow light index');
      return {map: owner, lightIndex, bias: frame.bias, normalBias: frame.normalBias, strength: frame.strength,
        filter, radius: frame.radius,
        ...(frame.cascades ? {cascades: frame.cascades.map(c => ({viewProjection: c.viewProjection, tile: c.tile, cascade: c.cascade}))} : {})};
    },
    async whenIdle() {
      live();
      try { await Promise.race([map.whenIdle(), stopped]); live(); return owner; }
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
    render(frame) {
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
            ...(submitted ? {loadOp: 'load', depthLoadOp: 'load',
              ...(frame.stencilLoadOp !== undefined ? {stencilLoadOp: 'load'} : {})} : {})});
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
