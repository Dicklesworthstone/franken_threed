/**
 * Studio and cinematic build-time
 * Asset-Local Channel A Baking & Checked `F3GI` v1 Codec (`F3D-VQ2.18`).
 *
 * Mirrors `crates/f3d-scene/src/asset_ao_bake.rs` and `crates/f3d-assets/src/gi_pack.rs`
 * byte-for-byte for live browser/bundler E2E verification and runtime composition:
 * - Light-independent asset-local transfer per packed mesh:
 *   - `multi_bounce_ao` (`unorm8`, Jimenez 2016 albedo-boosted multi-bounce AO)
 *   - `sky_exposure` (`unorm8`, upper-hemisphere unobstructed sky visibility)
 *   - `bent_normal` (object-space Cigolle octahedral `unorm8×2` -> 4 B/sample `rgba8unorm`)
 * - Checked `F3GI` v1 40-byte header + `element_count * 4` byte payload with FNV-1a checksum.
 * - Composes baked AO with screen-space SSGI via `min(baked_ao, ssgi_ao)` (never double-darkens!),
 *   slerps bent normals by confidence, and scales sky IBL by `sky_exposure`.
 *
 * Honesty & Parity Contract:
 * The automatic forward Studio route uses only local occlusion on static
 * decoded meshes. Parity does not bake, attach or bind this stream.
 */

export const F3GI_MAGIC = new Uint8Array([0x46, 0x33, 0x47, 0x49]); // "F3GI"
export const F3GI_SCHEMA_VERSION = 1;
export const F3GI_HEADER_BYTES = 40;
export const F3GI_STORAGE_VERTEX_STREAM = 0;
export const F3GI_STORAGE_ATLAS_UV1 = 1;
export const F3GI_FLAG_MULTI_BOUNCE_AO = 1;
export const F3GI_FLAG_SKY_EXPOSURE = 2;
export const F3GI_FLAG_BENT_NORMALS = 4;
export const F3GI_ALL_KNOWN_FLAGS = 7;

export const ASSET_GI_BAKE_POLICY = Object.freeze({
  optInOnly: false,
  automatic: 'forward-studio-static-draco-occlusion',
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
  samplesByPreset: Object.freeze({ parity: 0, studio: 64, cinematic: 128 }),
});

function fnv1a32Update(hash, bytes, start = 0, end = bytes.length) {
  let h = hash >>> 0;
  for (let i = start; i < end; i++) {
    h ^= bytes[i] & 0xff;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function roundU8(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, v)) * 255)));
}

export function encodeOctNormalU8(nx, ny, nz) {
  const len = Math.hypot(nx, ny, nz);
  const x = len > 1e-6 ? nx / len : 0;
  const y = len > 1e-6 ? ny / len : 0;
  const z = len > 1e-6 ? nz / len : 1;
  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
  let ox = x / Math.max(l1, 1e-6);
  let oy = y / Math.max(l1, 1e-6);
  if (z < 0) {
    const sx = ox >= 0 ? 1 : -1;
    const sy = oy >= 0 ? 1 : -1;
    const tx = (1 - Math.abs(oy)) * sx;
    const ty = (1 - Math.abs(ox)) * sy;
    ox = tx;
    oy = ty;
  }
  return [roundU8(ox * 0.5 + 0.5), roundU8(oy * 0.5 + 0.5)];
}

export function decodeOctNormalU8(ux, uy) {
  let ox = (ux / 255) * 2 - 1;
  let oy = (uy / 255) * 2 - 1;
  const oz = 1 - Math.abs(ox) - Math.abs(oy);
  if (oz < 0) {
    const sx = ox >= 0 ? 1 : -1;
    const sy = oy >= 0 ? 1 : -1;
    const tx = (1 - Math.abs(oy)) * sx;
    const ty = (1 - Math.abs(ox)) * sy;
    ox = tx;
    oy = ty;
  }
  const len = Math.hypot(ox, oy, oz);
  return len > 1e-6 ? [ox / len, oy / len, oz / len] : [0, 0, 1];
}

/**
 * Jimenez et al. (2016) multi-bounce AO boost scalar (exact match to Rust baker & GPU composite).
 */
export function jimenezMultiBounceAoScalar(ao1, albedoLuma = 0.5) {
  const x = Math.max(0, Math.min(1, ao1));
  const rho = Math.max(0, Math.min(1, albedoLuma));
  const a = 2.0404 * rho - 0.3324;
  const b = -4.7951 * rho + 0.6417;
  const c = 2.7552 * rho + 0.6903;
  return Math.max(0, Math.min(1, x * (a * x * x + b * x + c)));
}

/**
 * Encodes a checked `F3GI` v1 container (returns `null` when `preset === 'parity'`).
 */
export function encodeF3giV1({
  preset = 'studio',
  storageMode = F3GI_STORAGE_VERTEX_STREAM,
  flags = F3GI_ALL_KNOWN_FLAGS,
  sampleCountPerPoint = 64,
  atlasWidth = 0,
  atlasHeight = 0,
  elementCount = 0,
  geometryHashLo = 0n,
  geometryHashHi = 0n,
  rgba8Payload,
}) {
  if (String(preset).toLowerCase() === 'parity') return null;
  if (!(rgba8Payload instanceof Uint8Array)) {
    throw new Error('F3GI encode requires Uint8Array rgba8Payload');
  }
  if ((flags & ~F3GI_ALL_KNOWN_FLAGS) !== 0) {
    throw new Error(`F3GI reserved flags set: 0x${flags.toString(16)}`);
  }
  const count = storageMode === F3GI_STORAGE_ATLAS_UV1
    ? atlasWidth * atlasHeight
    : elementCount;
  if (count <= 0 || rgba8Payload.byteLength !== count * 4) {
    throw new Error(`F3GI payload size mismatch: got ${rgba8Payload.byteLength}, expected ${count * 4}`);
  }
  const buf = new Uint8Array(F3GI_HEADER_BYTES + rgba8Payload.byteLength);
  const dv = new DataView(buf.buffer);
  buf.set(F3GI_MAGIC, 0);
  dv.setUint16(4, F3GI_SCHEMA_VERSION, true);
  buf[6] = storageMode & 0xff;
  buf[7] = flags & 0xff;
  dv.setUint16(8, sampleCountPerPoint & 0xffff, true);
  dv.setUint16(10, atlasWidth & 0xffff, true);
  dv.setUint16(12, atlasHeight & 0xffff, true);
  dv.setUint16(14, 0, true);
  dv.setUint32(16, count >>> 0, true);
  dv.setBigUint64(20, BigInt.asUintN(64, geometryHashLo), true);
  dv.setBigUint64(28, BigInt.asUintN(64, geometryHashHi), true);
  buf.set(rgba8Payload, F3GI_HEADER_BYTES);
  let csum = fnv1a32Update(0x811c9dc5, buf, 0, 36);
  csum = fnv1a32Update(csum, buf, F3GI_HEADER_BYTES, buf.byteLength);
  dv.setUint32(36, csum, true);
  return buf;
}

/**
 * Bounds-checked `F3GI` v1 decoder rejecting corrupt magic, version, reserved fields, truncation, or checksum mismatch.
 */
export function decodeF3giV1(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < F3GI_HEADER_BYTES) {
    throw new Error('F3GI_TRUNCATED_HEADER');
  }
  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== F3GI_MAGIC[i]) throw new Error('F3GI_BAD_MAGIC');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const schemaVersion = dv.getUint16(4, true);
  if (schemaVersion !== F3GI_SCHEMA_VERSION) throw new Error(`F3GI_UNSUPPORTED_VERSION:${schemaVersion}`);
  const storageMode = bytes[6];
  if (storageMode !== F3GI_STORAGE_VERTEX_STREAM && storageMode !== F3GI_STORAGE_ATLAS_UV1) {
    throw new Error(`F3GI_INVALID_STORAGE_MODE:${storageMode}`);
  }
  const flags = bytes[7];
  if ((flags & ~F3GI_ALL_KNOWN_FLAGS) !== 0) throw new Error('F3GI_RESERVED_FLAGS');
  const sampleCountPerPoint = dv.getUint16(8, true);
  if (sampleCountPerPoint === 0) throw new Error('F3GI_ZERO_SAMPLES');
  const atlasWidth = dv.getUint16(10, true);
  const atlasHeight = dv.getUint16(12, true);
  const reserved = dv.getUint16(14, true);
  if (reserved !== 0) throw new Error('F3GI_RESERVED_NONZERO');
  const elementCount = dv.getUint32(16, true);
  if (elementCount === 0 || elementCount > 16_777_216) throw new Error(`F3GI_INVALID_ELEMENT_COUNT:${elementCount}`);
  if (storageMode === F3GI_STORAGE_ATLAS_UV1) {
    if (atlasWidth === 0 || atlasHeight === 0 || elementCount !== atlasWidth * atlasHeight) {
      throw new Error('F3GI_ATLAS_DIMENSION_MISMATCH');
    }
  } else if (atlasWidth !== 0 || atlasHeight !== 0) {
    throw new Error('F3GI_VERTEX_STREAM_HAS_ATLAS_DIMS');
  }
  const expectedLen = F3GI_HEADER_BYTES + elementCount * 4;
  if (bytes.byteLength !== expectedLen) {
    throw new Error(`F3GI_LENGTH_MISMATCH:${bytes.byteLength}!=${expectedLen}`);
  }
  const storedCsum = dv.getUint32(36, true);
  let calc = fnv1a32Update(0x811c9dc5, bytes, 0, 36);
  calc = fnv1a32Update(calc, bytes, F3GI_HEADER_BYTES, bytes.byteLength);
  if (calc !== storedCsum) throw new Error('F3GI_CHECKSUM_MISMATCH');
  return {
    schemaVersion,
    storageMode,
    flags,
    sampleCountPerPoint,
    atlasWidth,
    atlasHeight,
    elementCount,
    geometryHashLo: dv.getBigUint64(20, true),
    geometryHashHi: dv.getBigUint64(28, true),
    rgba8Payload: bytes.subarray(F3GI_HEADER_BYTES),
  };
}

/**
 * Composes baked Channel A AO with screen-space SSGI AO via `min(bakedAo, ssgiAo)`
 * (never double-darkens!), slerps bent normals by confidence, and computes sky IBL scale.
 */
export function composeBakedAndScreenSpaceGi({
  bakedAo = 1.0,
  ssgiAo = 1.0,
  bakedSkyExposure = 1.0,
  bakedBentNormal = [0, 1, 0],
  ssgiBentNormal = [0, 1, 0],
  ssgiConfidence = 0.5,
}) {
  const effectiveAo = Math.min(Math.max(0, Math.min(1, bakedAo)), Math.max(0, Math.min(1, ssgiAo)));
  const skyScale = Math.max(0, Math.min(1, bakedSkyExposure));
  const t = Math.max(0, Math.min(1, ssgiConfidence));
  const dot =
    bakedBentNormal[0] * ssgiBentNormal[0] +
    bakedBentNormal[1] * ssgiBentNormal[1] +
    bakedBentNormal[2] * ssgiBentNormal[2];
  let bx, by, bz;
  if (dot <= 0) {
    [bx, by, bz] = bakedBentNormal;
  } else {
    bx = bakedBentNormal[0] * (1 - t) + ssgiBentNormal[0] * t;
    by = bakedBentNormal[1] * (1 - t) + ssgiBentNormal[1] * t;
    bz = bakedBentNormal[2] * (1 - t) + ssgiBentNormal[2] * t;
  }
  const len = Math.hypot(bx, by, bz);
  const bentNormal = len > 1e-6 ? [bx / len, by / len, bz / len] : [0, 1, 0];
  return { effectiveAo, skyScale, bentNormal };
}

/**
 * Fast JS reference Channel A baker for indexed/non-indexed triangle meshes (for live browser E2E
 * and bundler fallback when native Rust `f3d-scene::asset_ao_bake` binary isn't pre-baked).
 * Leaves caller's `positions`, `normals`, and `indices` completely untouched!
 */
export function bakeMeshChannelAVertices(options) {
  const {preset='studio', sampleCount} = options;
  const payload = vertexTransfer(options, false);
  if (!payload) return null;
  return encodeF3giV1({
    preset,
    storageMode: F3GI_STORAGE_VERTEX_STREAM,
    flags: F3GI_ALL_KNOWN_FLAGS,
    sampleCountPerPoint: sampleCount ?? (String(preset).toLowerCase() === 'cinematic' ? 128 : 64),
    elementCount: payload.length / 4,
    rgba8Payload: payload,
  });
}

function vertexTransfer({
  positions,
  normals,
  indices = null,
  preset = 'studio',
  sampleCount = null,
  maxDistance = 0,
  albedoLuma = 0.5,
  skyUp = [0, 1, 0],
}, aoOnly) {
  const lower = String(preset).toLowerCase();
  if (lower === 'parity') return null;
  const spp = sampleCount ?? (lower === 'cinematic' ? 128 : 64);
  const vertCount = Math.floor(positions.length / 3);
  const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(vertCount / 3);
  if (vertCount === 0 || triCount === 0) return null;

  // Build flat triangle list + AABBs for fast ray-occlusion queries.
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  const tris = new Float32Array(triCount * 9);
  // Triangle bounds first, followed by at most n-1 internal boxes. A missed
  // box skips its entire subtree. Leaves keep the original f32 slab test.
  const triBmin = new Float32Array((2 * triCount - 1) * 3);
  const triBmax = new Float32Array(triBmin.length);
  for (let t = 0; t < triCount; t++) {
    const i0 = indices ? indices[t * 3] : t * 3;
    const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;
    const ax = positions[i0 * 3], ay = positions[i0 * 3 + 1], az = positions[i0 * 3 + 2];
    const bx = positions[i1 * 3], by = positions[i1 * 3 + 1], bz = positions[i1 * 3 + 2];
    const cx = positions[i2 * 3], cy = positions[i2 * 3 + 1], cz = positions[i2 * 3 + 2];
    const o = t * 9;
    tris[o] = ax; tris[o + 1] = ay; tris[o + 2] = az;
    tris[o + 3] = bx - ax; tris[o + 4] = by - ay; tris[o + 5] = bz - az;
    tris[o + 6] = cx - ax; tris[o + 7] = cy - ay; tris[o + 8] = cz - az;
    const b0 = t * 3;
    triBmin[b0] = Math.min(ax, bx, cx); triBmin[b0 + 1] = Math.min(ay, by, cy); triBmin[b0 + 2] = Math.min(az, bz, cz);
    triBmax[b0] = Math.max(ax, bx, cx); triBmax[b0 + 1] = Math.max(ay, by, cy); triBmax[b0 + 2] = Math.max(az, bz, cz);
    if (triBmin[b0] < minX) minX = triBmin[b0];
    if (triBmin[b0 + 1] < minY) minY = triBmin[b0 + 1];
    if (triBmin[b0 + 2] < minZ) minZ = triBmin[b0 + 2];
    if (triBmax[b0] > maxX) maxX = triBmax[b0];
    if (triBmax[b0 + 1] > maxY) maxY = triBmax[b0 + 1];
    if (triBmax[b0 + 2] > maxZ) maxZ = triBmax[b0 + 2];
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  const aoDist = maxDistance > 0 ? maxDistance : Math.max(0.1, diag * 0.5);
  const epsOffset = Math.max(1e-4, diag * 5e-4);

  const order = Uint32Array.from({length: triCount}, (_, i) => i);
  const nodes = new Uint32Array(2 * triCount - 1);
  const skip = new Uint32Array(nodes.length);
  let used = 0, box = triCount;
  function split(begin, end) {
    const node = used++;
    if (end - begin === 1) {
      nodes[node] = order[begin];
    } else {
      const b = box++;
      nodes[node] = b;
      let axis = 0, extent = -1;
      for (let k = 0; k < 3; k++) {
        let low = Infinity, high = -Infinity;
        for (let i = begin; i < end; i++) {
          const a = 3 * order[i] + k;
          low = Math.min(low, triBmin[a]);
          high = Math.max(high, triBmax[a]);
        }
        triBmin[3 * b + k] = low;
        triBmax[3 * b + k] = high;
        if (high - low > extent) { extent = high - low; axis = k; }
      }
      const center = i => triBmin[3 * i + axis] + triBmax[3 * i + axis];
      order.subarray(begin, end).sort((i, j) => center(i) - center(j));
      const mid = Math.floor((begin + end) / 2);
      split(begin, mid);
      split(mid, end);
    }
    skip[node] = used;
  }
  split(0, triCount);
  const anyHit = (ox, oy, oz, dx, dy, dz, tMax) => {
    const invX = dx !== 0 ? 1 / dx : 0;
    const invY = dy !== 0 ? 1 / dy : 0;
    const invZ = dz !== 0 ? 1 / dz : 0;
    for (let node = 0; node < used;) {
      const t = nodes[node], child = node + 1;
      node = skip[node];
      const b0 = t * 3;
      // Exact zero-NaN slab AABB reject
      let tmin = 1e-6, tmax = tMax;
      if (dx === 0) { if (ox < triBmin[b0] || ox > triBmax[b0]) continue; }
      else {
        const t0 = (triBmin[b0] - ox) * invX, t1 = (triBmax[b0] - ox) * invX;
        tmin = Math.max(tmin, Math.min(t0, t1)); tmax = Math.min(tmax, Math.max(t0, t1));
        if (tmin > tmax) continue;
      }
      if (dy === 0) { if (oy < triBmin[b0 + 1] || oy > triBmax[b0 + 1]) continue; }
      else {
        const t0 = (triBmin[b0 + 1] - oy) * invY, t1 = (triBmax[b0 + 1] - oy) * invY;
        tmin = Math.max(tmin, Math.min(t0, t1)); tmax = Math.min(tmax, Math.max(t0, t1));
        if (tmin > tmax) continue;
      }
      if (dz === 0) { if (oz < triBmin[b0 + 2] || oz > triBmax[b0 + 2]) continue; }
      else {
        const t0 = (triBmin[b0 + 2] - oz) * invZ, t1 = (triBmax[b0 + 2] - oz) * invZ;
        tmin = Math.max(tmin, Math.min(t0, t1)); tmax = Math.min(tmax, Math.max(t0, t1));
        if (tmin > tmax) continue;
      }

      if (t >= triCount) { node = child; continue; }
      const o = t * 9;
      const e1x = tris[o + 3], e1y = tris[o + 4], e1z = tris[o + 5];
      const e2x = tris[o + 6], e2y = tris[o + 7], e2z = tris[o + 8];
      const px = dy * e2z - dz * e2y;
      const py = dz * e2x - dx * e2z;
      const pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (Math.abs(det) < 1e-10) continue;
      const invDet = 1 / det;
      const tx = ox - tris[o], ty = oy - tris[o + 1], tz = oz - tris[o + 2];
      const u = (tx * px + ty * py + tz * pz) * invDet;
      if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y;
      const qy = tz * e1x - tx * e1z;
      const qz = tx * e1y - ty * e1x;
      const v = (dx * qx + dy * qy + dz * qz) * invDet;
      if (v < 0 || u + v > 1) continue;
      const hitT = (e2x * qx + e2y * qy + e2z * qz) * invDet;
      if (hitT > 1e-5 && hitT <= tMax) return true;
    }
    return false;
  };

  // Roberts R2 quasirandom sequence constants
  const A1 = 0.7548776662466927;
  const A2 = 0.5698402909980532;
  const rgba8 = new Uint8Array(vertCount * (aoOnly ? 1 : 4));
  const skyLen = Math.hypot(skyUp[0], skyUp[1], skyUp[2]) || 1;
  const sux = skyUp[0] / skyLen, suy = skyUp[1] / skyLen, suz = skyUp[2] / skyLen;

  for (let vi = 0; vi < vertCount; vi++) {
    const px = positions[vi * 3], py = positions[vi * 3 + 1], pz = positions[vi * 3 + 2];
    let nx = normals[vi * 3], ny = normals[vi * 3 + 1], nz = normals[vi * 3 + 2];
    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-6) { nx /= nLen; ny /= nLen; nz /= nLen; } else { nx = 0; ny = 1; nz = 0; }

    // Orthonormal tangent frame (Duff et al. 2017)
    const sign = nz >= 0 ? 1 : -1;
    const a = -1 / (sign + nz);
    const b = nx * ny * a;
    const tx = 1 + sign * nx * nx * a, ty = sign * b, tz = -sign * nx;
    const bx = b, by = sign + ny * ny * a, bz = -ny;

    const ox = px + nx * epsOffset;
    const oy = py + ny * epsOffset;
    const oz = pz + nz * epsOffset;

    // Deterministic Cranley-Patterson shift from vertex index
    const h1 = ((Math.imul(vi + 1, 0x9e3779b1) >>> 0) / 4294967296);
    const h2 = ((Math.imul(vi + 1, 0x85ebca77) >>> 0) / 4294967296);

    let unoccAo = 0;
    let skyWeightTotal = 0;
    let skyWeightEscaped = 0;
    let bnx = 0, bny = 0, bnz = 0;

    for (let s = 0; s < spp; s++) {
      const u1 = (h1 + (s + 0.5) * A1) % 1;
      const u2 = (h2 + (s + 0.5) * A2) % 1;
      const r = Math.sqrt(u1);
      const phi = 2 * Math.PI * u2;
      const lx = r * Math.cos(phi);
      const ly = r * Math.sin(phi);
      const lz = Math.sqrt(Math.max(0, 1 - u1));
      const dx = tx * lx + bx * ly + nx * lz;
      const dy = ty * lx + by * ly + ny * lz;
      const dz = tz * lx + bz * ly + nz * lz;

      const hitLocal = anyHit(ox, oy, oz, dx, dy, dz, aoDist);
      if (aoOnly) {
        if (!hitLocal) unoccAo++;
        continue;
      }
      if (!hitLocal) {
        unoccAo += 1;
        bnx += dx; bny += dy; bnz += dz;
      }
      const skyDot = dx * sux + dy * suy + dz * suz;
      if (skyDot > 0) {
        skyWeightTotal += 1;
        if (!hitLocal && !anyHit(ox, oy, oz, dx, dy, dz, 1e9)) {
          skyWeightEscaped += 1;
        }
      }
    }

    const ao1 = unoccAo / spp;
    const aoMb = jimenezMultiBounceAoScalar(ao1, albedoLuma);
    if (aoOnly) {
      rgba8[vi] = roundU8(aoMb);
      continue;
    }
    const skyExp = skyWeightTotal > 0 ? skyWeightEscaped / skyWeightTotal : 0;
    const bnLen = Math.hypot(bnx, bny, bnz);
    const [octX, octY] = bnLen > 1e-5
      ? encodeOctNormalU8(bnx / bnLen, bny / bnLen, bnz / bnLen)
      : encodeOctNormalU8(nx, ny, nz);

    const o = vi * 4;
    rgba8[o] = roundU8(aoMb);
    rgba8[o + 1] = roundU8(skyExp);
    rgba8[o + 2] = octX;
    rgba8[o + 3] = octY;
  }

  return rgba8;
}

export function bakeDracoOcclusion(positions, normals, indices) {
  return vertexTransfer({positions, normals, indices}, true);
}

// Check actual decoder output, including vertex order. Different decode
// results, a replaced model at the same URL or an unavailable digest are
// ordinary unenhanced geometry. No ray tracing runs on the loading device.
export async function attachDracoOcclusion(geometry, table) {
  const {position, normal, uv} = geometry.attributes;
  const index = geometry.index;
  const entries = table?.[position?.count + '/' + index?.count];
  if (!entries || !globalThis.crypto?.subtle || !(index.array instanceof Uint32Array) ||
      ![position, normal, uv].every(a => a?.array instanceof Float32Array && !a.isInterleavedBufferAttribute) ||
      position.itemSize !== 3 || normal.itemSize !== 3 || uv.itemSize !== 2 ||
      normal.count !== position.count || uv.count !== position.count) return geometry;
  const arrays = [index.array, position.array, normal.array, uv.array];
  const bytes = new Uint8Array(arrays.reduce((n,a) => n+a.byteLength,0));
  let offset = 0;
  for (const array of arrays) {
    bytes.set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength), offset);
    offset += array.byteLength;
  }
  const hash = await crypto.subtle.digest('SHA-256', bytes).catch(() => null);
  if (!hash) return geometry;
  const data = entries[btoa(String.fromCharCode(...new Uint8Array(hash)))];
  if (data) retainDracoOcclusion(geometry, Float32Array.from(atob(data), c => 1 - c.charCodeAt(0) / 255), bytes);
  return geometry;
}

const occlusionByGeometry = new WeakMap();
// Only the renderer's own queued views may share a bake with their source.
export function linkDracoOcclusion(view, source) {
  const bake = occlusionByGeometry.get(source);
  if (bake) occlusionByGeometry.set(view, bake);
}
function retainDracoOcclusion(geometry, data, bytes) {
  if (!(data instanceof Float32Array) || data.length !== geometry.attributes.position?.count) return;
  const {position, normal, uv} = geometry.attributes;
  const streams = [geometry.index, position, normal, uv];
  if (streams.some(a => !a?.array)) return;
  const arrays = streams.map(a => a.array);
  // Reuse the exact input to the digest, including the bytes from before
  // its promise resolved. Do not take a second copy of the mesh.
  const original = new Uint32Array(bytes.buffer);
  const discard = () => {
    geometry.removeEventListener('dispose', discard);
    occlusionByGeometry.delete(geometry);
  };
  const valid = () => {
    const attrs = geometry.attributes;
    if (geometry.index !== streams[0] || attrs.position !== position || attrs.normal !== normal || attrs.uv !== uv ||
        attrs.color || attrs.skinIndex || attrs.skinWeight || attrs.f3dAssetAo || Object.keys(geometry.morphAttributes).length ||
        geometry.groups.length || geometry.drawRange.start !== 0 || geometry.drawRange.count < streams[0].count)
      return false;
    for (let i = 0; i < streams.length; i++) {
      const a = streams[i], width = i === 0 ? 1 : i === 3 ? 2 : 3;
      if (a.usage !== 35044 || a.version !== 0 || a.normalized || a.itemSize !== width ||
          a.array !== arrays[i] || a.count * width !== arrays[i].length || a.updateRanges.length) return false;
    }
    return true;
  };
  if (!valid()) return;
  const bake = {
    data,
    valid: () => occlusionByGeometry.get(geometry) === bake && valid(),
    // Verify raw pre-upload edits on each new residency, including edits made
    // without needsUpdate. An existing GPU residency follows upload versions.
    matches(view) {
      if (occlusionByGeometry.get(geometry) !== bake || !valid()) return false;
      const attrs = view.attributes;
      const uploaded = [view.index, attrs.position, attrs.normal, attrs.uv];
      let offset = 0;
      for (let i = 0; i < streams.length; i++) {
        const a = uploaded[i]?.array;
        if (!a || a.constructor !== arrays[i].constructor || a.length !== arrays[i].length) return false;
        const words = new Uint32Array(a.buffer, a.byteOffset, a.length);
        for (let j = 0; j < words.length; j++) if (words[j] !== original[offset++]) return false;
      }
      return true;
    },
    active(object, world) {
      if (!object || object.isSkinnedMesh || object.isInstancedMesh || object.isBatchedMesh ||
          occlusionByGeometry.get(object.geometry) !== bake ||
          occlusionByGeometry.get(geometry) !== bake || !valid()) return false;
      // Visibility is invariant under rigid motion and uniform scale. Stretch
      // or shear changes the angles subtended by the occluding surfaces.
      const dot = (i, j) => world[i]*world[j]+world[i+1]*world[j+1]+world[i+2]*world[j+2];
      const s = dot(0, 0), tol = s * 1e-5;
      return s > 0 && Math.abs(dot(4, 4)-s) <= tol && Math.abs(dot(8, 8)-s) <= tol &&
        Math.abs(dot(0, 4)) <= tol && Math.abs(dot(0, 8)) <= tol && Math.abs(dot(4, 8)) <= tol;
    },
  };
  geometry.addEventListener('dispose', discard);
  occlusionByGeometry.set(geometry, bake);
}

export function dracoOcclusion(geometry) {
  const bake = occlusionByGeometry.get(geometry);
  return bake?.matches(geometry) ? bake : null;
}

// Structural selection must not rescan vertex arrays on every draw. Check
// their contents once, when allocating the corresponding private stream.
export function hasDracoOcclusion(geometry) {
  return occlusionByGeometry.get(geometry)?.valid() === true;
}

export function useDracoOcclusion(geometry, object) {
  return occlusionByGeometry.get(geometry)?.active(object, object.matrixWorld.elements) === true;
}
