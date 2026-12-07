import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeAcmr,
  optimizeVertexCacheForsyth,
  encodeOctahedralNormalSnorm16,
  decodeOctahedralNormalSnorm16,
  packOctahedralNormals,
  formatF3dDiagnosticHud,
} from './gpu_geometry_opt.mjs';

/**
 * Generates an indexed N x N quad grid (2 * N * N triangles) with a deliberately
 * cache-hostile strided/shuffled triangle emission order to verify Forsyth ACMR gain.
 */
function makeShuffledGridMesh(n) {
  const stride = n + 1;
  const vertexCount = stride * stride;
  const tris = [];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const i00 = y * stride + x;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      tris.push([i00, i10, i11]);
      tris.push([i00, i11, i01]);
    }
  }
  // Deterministic Fisher-Yates shuffle (LCG) to destroy strip locality
  let seed = 0x13579bdf;
  for (let i = tris.length - 1; i > 0; i--) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const j = seed % (i + 1);
    const tmp = tris[i];
    tris[i] = tris[j];
    tris[j] = tmp;
  }
  const indices = new Uint32Array(tris.length * 3);
  for (let t = 0; t < tris.length; t++) {
    indices[t * 3] = tris[t][0];
    indices[t * 3 + 1] = tris[t][1];
    indices[t * 3 + 2] = tris[t][2];
  }
  return {indices, vertexCount};
}

function canonicalTriKey(a, b, c) {
  // Preserve winding order (cyclic permutations only; reversed winding produces a different key!)
  if (a <= b && a <= c) return `${a},${b},${c}`;
  if (b <= a && b <= c) return `${b},${c},${a}`;
  return `${c},${a},${b}`;
}

test('Forsyth vertex cache optimization slashes ACMR while preserving exact triangle set & winding', () => {
  const {indices, vertexCount} = makeShuffledGridMesh(24);
  const beforeAcmr16 = computeAcmr(indices, 16);
  const beforeAcmr32 = computeAcmr(indices, 32);

  const optimized = optimizeVertexCacheForsyth(indices, vertexCount);
  assert.ok(optimized instanceof Uint32Array);
  assert.equal(optimized.length, indices.length);

  const afterAcmr16 = computeAcmr(optimized, 16);
  const afterAcmr32 = computeAcmr(optimized, 32);

  // Shuffled grid has high ACMR (~2.5+); Forsyth brings 2D grid close to theoretical ~0.65-0.85
  assert.ok(beforeAcmr32 > 2.0, `expected shuffled ACMR > 2.0, got ${beforeAcmr32}`);
  assert.ok(afterAcmr32 < 0.9, `expected Forsyth ACMR(32) < 0.9, got ${afterAcmr32}`);
  assert.ok(afterAcmr16 < beforeAcmr16 * 0.5, `expected >50% ACMR(16) drop: ${beforeAcmr16} -> ${afterAcmr16}`);

  // Verify exact multiset of triangles WITH exact winding order preserved
  const beforeSet = new Map();
  const afterSet = new Map();
  const triCount = indices.length / 3;
  for (let t = 0; t < triCount; t++) {
    const k0 = canonicalTriKey(indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]);
    const k1 = canonicalTriKey(optimized[t * 3], optimized[t * 3 + 1], optimized[t * 3 + 2]);
    beforeSet.set(k0, (beforeSet.get(k0) ?? 0) + 1);
    afterSet.set(k1, (afterSet.get(k1) ?? 0) + 1);
  }
  assert.equal(afterSet.size, beforeSet.size);
  for (const [key, count] of beforeSet) {
    assert.equal(afterSet.get(key), count, `winding/triangle mismatch on ${key}`);
  }

  // Preserves Uint16Array width when given Uint16Array input
  const u16 = new Uint16Array([0, 1, 2, 2, 1, 3]);
  const opt16 = optimizeVertexCacheForsyth(u16, 4);
  assert.ok(opt16 instanceof Uint16Array);
  assert.equal(opt16.length, 6);
});

test('Octahedral snorm16 normal packing shrinks 3x with <0.0005 rad max angular error across the full sphere', () => {
  const normals = [];
  // Dense Fibonacci sphere covering both +z and -z hemispheres plus cardinal axes
  const n = 512;
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    normals.push(Math.cos(theta) * r, y, Math.sin(theta) * r);
  }
  // Cardinal axes & exact seam points
  normals.push(1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1);

  const f32 = new Float32Array(normals);
  const packed = packOctahedralNormals(f32);
  assert.ok(packed instanceof Int16Array);
  assert.equal(packed.byteLength * 3, f32.byteLength, 'exact 3x byte compression');

  let maxAngleRad = 0;
  for (let i = 0; i < f32.length / 3; i++) {
    const nx = f32[i * 3], ny = f32[i * 3 + 1], nz = f32[i * 3 + 2];
    const [sx, sy] = encodeOctahedralNormalSnorm16(nx, ny, nz);
    assert.equal(packed[i * 2], sx);
    assert.equal(packed[i * 2 + 1], sy);
    const [dx, dy, dz] = decodeOctahedralNormalSnorm16(sx, sy);
    const dot = Math.max(-1, Math.min(1, nx * dx + ny * dy + nz * dz));
    const angle = Math.acos(dot);
    if (angle > maxAngleRad) maxAngleRad = angle;
  }
  assert.ok(maxAngleRad < 0.0005, `expected max octahedral error < 0.0005 rad, got ${maxAngleRad}`);
});

test('F3D diagnostic HUD isolates telemetry under f3d namespace and reports visualPreset honesty flags', () => {
  const parityHud = formatF3dDiagnosticHud({
    render: {calls: 999}, // upstream logical counter MUST NOT leak into nativeDrawCalls
    f3d: {
      route: 'specialized-webgpu',
      visualPreset: {name: 'parity', isParity: true},
      nativeDrawCalls: 12,
      presentedRenders: 60,
      deferredRenders: 0,
      preparations: 1,
    },
  });
  assert.equal(parityHud.namespace, 'f3d');
  assert.equal(parityHud.nativeDrawCalls, 12);
  assert.equal(parityHud.visualPreset, 'parity');
  assert.equal(parityHud.isParity, true);
  assert.match(parityHud.summaryLine, /nativeDraws=12/);
  assert.doesNotMatch(parityHud.summaryLine, /999/);

  const cinematicHud = formatF3dDiagnosticHud({
    f3d: {
      route: 'specialized-webgpu',
      visualPreset: {name: 'cinematic', isParity: false},
      nativeDrawCalls: 4,
    },
  });
  assert.equal(cinematicHud.visualPreset, 'cinematic');
  assert.equal(cinematicHud.isParity, false);
  assert.match(cinematicHud.summaryLine, /parity=false/);
});
