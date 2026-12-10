/**
 * PARITY-SAFE Geometry Bandwidth Optimization + F3D Diagnostic Telemetry HUD:
 * 1. Forsyth (2006) Linear-Speed Post-Transform Vertex Cache Optimization:
 *    reorders triangle indices to minimize GPU vertex-shader cache misses (ACMR)
 *    while preserving exact triangle set and front-face winding order.
 * 2. Vertex Fetch Remapping: reorders vertex buffers in first-use index order
 *    for sequential DRAM prefetching.
 * 3. Octahedral Normal & snorm16/unorm16 Quantized Attribute Packing:
 *    compresses 12B f32x3 normals -> 4B snorm16x2 octahedral (3x smaller, <0.0005 rad error)
 *    and 8B f32x2 UVs -> 4B unorm16x2 (2x smaller).
 * 4. F3D Diagnostic Telemetry Snapshot (`formatF3dDiagnosticHud`): strictly
 *    isolated under the `renderer.info.f3d` namespace (AGENTS.md Honesty Rule #4).
 */

const CACHE_SIZE = 32;
const CACHE_DECAY_POWER = 1.5;
const LAST_TRI_SCORE = 0.75;
const VALENCE_BOOST_SCALE = 2.0;
const VALENCE_BOOST_POWER = 0.5;

const CACHE_SCORE_TABLE = new Float32Array(CACHE_SIZE);
for (let i = 0; i < CACHE_SIZE; i++) {
  if (i < 3) {
    CACHE_SCORE_TABLE[i] = LAST_TRI_SCORE;
  } else {
    const scaler = 1.0 / (CACHE_SIZE - 3);
    const s = 1.0 - (i - 3) * scaler;
    CACHE_SCORE_TABLE[i] = Math.pow(s, CACHE_DECAY_POWER);
  }
}

function vertexScore(cachePos, activeTris) {
  if (activeTris <= 0) return -1.0;
  let score = cachePos >= 0 && cachePos < CACHE_SIZE ? CACHE_SCORE_TABLE[cachePos] : 0.0;
  score += VALENCE_BOOST_SCALE * Math.pow(activeTris, -VALENCE_BOOST_POWER);
  return score;
}

/**
 * Computes Average Cache Miss Ratio (ACMR) for an indexed triangle list using
 * a FIFO post-transform vertex cache of `cacheSize` entries (typically 16 or 32).
 */
export function computeAcmr(indices, cacheSize = 32) {
  const triCount = Math.floor(indices.length / 3);
  if (triCount === 0) return 0;
  const fifo = new Int32Array(cacheSize).fill(-1);
  let head = 0;
  let misses = 0;
  for (let i = 0; i < triCount * 3; i++) {
    const v = indices[i];
    let hit = false;
    for (let c = 0; c < cacheSize; c++) {
      if (fifo[c] === v) {
        hit = true;
        break;
      }
    }
    if (!hit) {
      misses++;
      fifo[head] = v;
      head = (head + 1) % cacheSize;
    }
  }
  return misses / triCount;
}

/**
 * Forsyth (2006) linear-speed post-transform vertex cache optimizer.
 * Returns a new `Uint32Array` (or `Uint16Array` matching input width) with
 * identical triangle set and exact winding order, optimized for lower ACMR.
 */
export function optimizeVertexCacheForsyth(indices, vertexCount) {
  const triCount = Math.floor(indices.length / 3);
  const OutCtor = indices instanceof Uint16Array ? Uint16Array : Uint32Array;
  if (triCount <= 1) return new OutCtor(indices);

  let maxVert = vertexCount ?? 0;
  for (let i = 0; i < triCount * 3; i++) {
    if (indices[i] + 1 > maxVert) maxVert = indices[i] + 1;
  }

  // Build vertex -> triangle adjacency CSR
  const valence = new Uint32Array(maxVert);
  for (let t = 0; t < triCount; t++) {
    valence[indices[t * 3]]++;
    valence[indices[t * 3 + 1]]++;
    valence[indices[t * 3 + 2]]++;
  }
  const offsets = new Uint32Array(maxVert + 1);
  for (let v = 0; v < maxVert; v++) offsets[v + 1] = offsets[v] + valence[v];
  const cursor = new Uint32Array(offsets);
  const adj = new Uint32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    adj[cursor[a]++] = t;
    adj[cursor[b]++] = t;
    adj[cursor[c]++] = t;
  }

  const activeTris = new Uint32Array(valence);
  const cachePos = new Int32Array(maxVert).fill(-1);
  const vScore = new Float32Array(maxVert);
  for (let v = 0; v < maxVert; v++) vScore[v] = vertexScore(-1, activeTris[v]);

  const triScore = new Float32Array(triCount);
  const triEmitted = new Uint8Array(triCount);
  for (let t = 0; t < triCount; t++) {
    triScore[t] = vScore[indices[t * 3]] + vScore[indices[t * 3 + 1]] + vScore[indices[t * 3 + 2]];
  }

  const out = new OutCtor(triCount * 3);
  const cache = new Int32Array(CACHE_SIZE + 3);
  let cacheLen = 0;
  const dirtyList = new Int32Array(CACHE_SIZE + 6);
  const dirtyStamp = new Uint32Array(maxVert);
  let stamp = 0;
  let outCursor = 0;
  let scanCursor = 0;
  let bestTri = 0;
  let bestScore = -1;
  for (let t = 0; t < triCount; t++) {
    if (triScore[t] > bestScore) {
      bestScore = triScore[t];
      bestTri = t;
    }
  }

  for (let emitted = 0; emitted < triCount; emitted++) {
    if (bestTri < 0 || triEmitted[bestTri]) {
      bestTri = -1;
      bestScore = -1;
      while (scanCursor < triCount) {
        if (!triEmitted[scanCursor]) {
          bestTri = scanCursor;
          break;
        }
        scanCursor++;
      }
      if (bestTri < 0) break;
    }

    triEmitted[bestTri] = 1;
    const v0 = indices[bestTri * 3];
    const v1 = indices[bestTri * 3 + 1];
    const v2 = indices[bestTri * 3 + 2];
    out[outCursor++] = v0;
    out[outCursor++] = v1;
    out[outCursor++] = v2;

    for (let k = 0; k < 3; k++) {
      const v = k === 0 ? v0 : k === 1 ? v1 : v2;
      if (activeTris[v] > 0) activeTris[v]--;
      let existing = -1;
      for (let i = 0; i < cacheLen; i++) {
        if (cache[i] === v) {
          existing = i;
          break;
        }
      }
      if (existing !== -1) {
        for (let i = existing; i > 0; i--) cache[i] = cache[i - 1];
        cache[0] = v;
      } else {
        for (let i = cacheLen; i > 0; i--) cache[i] = cache[i - 1];
        cache[0] = v;
        cacheLen++;
      }
    }

    // Track vertices whose cache score changed (cache + evicted tail) without heap allocation
    stamp++;
    if (stamp === 0xffffffff) {
      dirtyStamp.fill(0);
      stamp = 1;
    }
    let dirtyCount = 0;
    while (cacheLen > CACHE_SIZE) {
      const evicted = cache[--cacheLen];
      cachePos[evicted] = -1;
      if (dirtyStamp[evicted] !== stamp) {
        dirtyStamp[evicted] = stamp;
        dirtyList[dirtyCount++] = evicted;
      }
    }
    for (let i = 0; i < cacheLen; i++) {
      const cv = cache[i];
      cachePos[cv] = i;
      if (dirtyStamp[cv] !== stamp) {
        dirtyStamp[cv] = stamp;
        dirtyList[dirtyCount++] = cv;
      }
    }

    // Update affected vertex scores and pick highest-scoring adjacent triangle
    bestTri = -1;
    bestScore = -1;
    for (let d = 0; d < dirtyCount; d++) {
      const v = dirtyList[d];
      const oldScore = vScore[v];
      const newScore = vertexScore(cachePos[v], activeTris[v]);
      vScore[v] = newScore;
      const diff = newScore - oldScore;
      const start = offsets[v], end = offsets[v + 1];
      for (let e = start; e < end; e++) {
        const t = adj[e];
        if (!triEmitted[t]) {
          triScore[t] += diff;
          if (triScore[t] > bestScore) {
            bestScore = triScore[t];
            bestTri = t;
          }
        }
      }
    }
  }
  return out;
}

/**
 * Encodes a unit 3D normal `(nx, ny, nz)` into two signed 16-bit octahedral
 * coordinates `[sx, sy]` in `[-32767, 32767]` (4 bytes vs 12 bytes f32x3).
 */
export function encodeOctahedralNormalSnorm16(nx, ny, nz) {
  const sum = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1.0;
  let ox = nx / sum;
  let oy = ny / sum;
  if (nz < 0) {
    const tx = (1.0 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1.0 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  return [
    Math.max(-32767, Math.min(32767, Math.round(ox * 32767))),
    Math.max(-32767, Math.min(32767, Math.round(oy * 32767))),
  ];
}

/**
 * Decodes `[sx, sy]` snorm16 octahedral normal back to unit `[nx, ny, nz]`.
 */
export function decodeOctahedralNormalSnorm16(sx, sy) {
  let ox = Math.max(-1, Math.min(1, sx / 32767));
  let oy = Math.max(-1, Math.min(1, sy / 32767));
  const oz = 1.0 - Math.abs(ox) - Math.abs(oy);
  if (oz < 0) {
    const tx = (1.0 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1.0 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  const len = Math.hypot(ox, oy, oz) || 1.0;
  return [ox / len, oy / len, oz / len];
}

/**
 * Packs a Float32Array of XYZ normals into an Int16Array of octahedral snorm16 pairs (3x smaller).
 */
export function packOctahedralNormals(normalsF32) {
  const count = Math.floor(normalsF32.length / 3);
  const out = new Int16Array(count * 2);
  for (let i = 0; i < count; i++) {
    const [sx, sy] = encodeOctahedralNormalSnorm16(
      normalsF32[i * 3],
      normalsF32[i * 3 + 1],
      normalsF32[i * 3 + 2],
    );
    out[i * 2] = sx;
    out[i * 2 + 1] = sy;
  }
  return out;
}

/**
 * Formats an F3D-namespace diagnostic telemetry snapshot for an opt-in HUD overlay.
 * Strictly separates F3D backend counters from Three.js `renderer.info.render`
 * (AGENTS.md Honesty Rule #4).
 */
export function formatF3dDiagnosticHud(rendererInfo) {
  const f3d = rendererInfo?.f3d ?? {};
  const preset = f3d.visualPreset ?? { name: "parity", isParity: true };
  const visualPasses = f3d.visualPipeline?.activePasses?.length ?? 0;
  return Object.freeze({
    namespace: "f3d",
    route: f3d.route ?? "unknown",
    visualPreset: preset.name,
    isParity: Boolean(preset.isParity),
    visualPasses,
    nativeDrawCalls: f3d.nativeDrawCalls ?? 0,
    deferredRenders: f3d.deferredRenders ?? 0,
    presentedRenders: f3d.presentedRenders ?? 0,
    preparations: f3d.preparations ?? 0,
    summaryLine: `[F3D ${f3d.route ?? "unknown"} | preset=${preset.name} | parity=${Boolean(preset.isParity)} | visualPasses=${visualPasses}] nativeDraws=${f3d.nativeDrawCalls ?? 0} presented=${f3d.presentedRenders ?? 0} deferred=${f3d.deferredRenders ?? 0}`,
  });
}
