import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  REFLECTION_PROBES_POLICY,
  REFLECTION_PROBE_CAPTURE_WGSL,
  REFLECTION_PROBE_FIS_WGSL,
  REFLECTION_PROBE_MIP_WGSL,
  REFLECTION_PROBE_RESOLVE_UNIFORM_BYTES,
  REFLECTION_PROBE_RESOLVE_WGSL,
  buildCubeFaceViewProj,
  computeAutoReflectionProbes,
  computeProbeBoxWeight,
  mergeSsrAndLocalProbe,
  packReflectionProbeResolveUniforms,
  parallaxCorrectReflectionRay,
  selectReflectionProbeBudget,
  shouldExcludeEnclosingHeroMesh,
} from './gpu_reflection_probes.mjs';
import {
  HIZ_CULL_POLICY,
  HIZ_TEX_CULL_UNIFORMS_BYTES,
  SPD_HIZ_MAX_DEPTH_TEX_WGSL,
  GPU_HIZ_TEX_CULL_WGSL,
  evaluateConservativeHiZOcclusion,
  extractViewLinearDepthRow,
  packHiZTexCullUniforms,
  selectConservativeHiZMip,
} from './gpu_hiz_cull.mjs';

function makeWebGpuPerspective(near = 0.5, far = 100.0) {
  const f = 1.0; // 90 deg FOV, aspect 1
  const nf = far / (near - far);
  return new Float32Array([
    f, 0, 0, 0,
    0, f, 0, 0,
    0, 0, nf, -1,
    0, 0, near * nf, 0,
  ]);
}

function mulMat4Vec4(m, v) {
  return [
    m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
    m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
    m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
    m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
  ];
}

// Reference WebGPU cubemap face direction matching `cube_direction` in WGSL
function refCubeDirection(face, u, v) {
  const px = u * 2 - 1;
  const py = v * 2 - 1;
  let d;
  switch (face) {
    case 0: d = [1, -py, -px]; break;
    case 1: d = [-1, -py, px]; break;
    case 2: d = [px, 1, py]; break;
    case 3: d = [px, -1, -py]; break;
    case 4: d = [px, -py, 1]; break;
    default: d = [-px, -py, -1]; break;
  }
  const len = Math.hypot(d[0], d[1], d[2]);
  return [d[0] / len, d[1] / len, d[2] / len];
}

test('F3D-VQ2.28: Lagarde 2012 box-projected parallax ray-AABB intersection math', () => {
  const boxMin = [-4, 0, -4];
  const boxMax = [4, 4, 4];
  const probePos = [0, 2, 0];

  // 1. At probe center, parallax-corrected ray equals original reflection direction
  const d0 = parallaxCorrectReflectionRay(probePos, [0.3, 0.2, 0.9], probePos, boxMin, boxMax);
  const len0 = Math.hypot(0.3, 0.2, 0.9);
  assert.ok(Math.abs(d0[0] - 0.3 / len0) < 1e-5);
  assert.ok(Math.abs(d0[1] - 0.2 / len0) < 1e-5);
  assert.ok(Math.abs(d0[2] - 0.9 / len0) < 1e-5);

  // 2. Off-center surface at (3, 2, 0) reflecting straight along +Z hits wall at (3, 2, 4).
  //    Direction from probe (0, 2, 0) to hit (3, 2, 4) MUST be exactly (0.6, 0.0, 0.8)!
  const d1 = parallaxCorrectReflectionRay([3, 2, 0], [0, 0, 1], probePos, boxMin, boxMax);
  assert.ok(Math.abs(d1[0] - 0.6) < 1e-5, `expected x=0.6, got ${d1[0]}`);
  assert.ok(Math.abs(d1[1] - 0.0) < 1e-5, `expected y=0.0, got ${d1[1]}`);
  assert.ok(Math.abs(d1[2] - 0.8) < 1e-5, `expected z=0.8, got ${d1[2]}`);

  // 3. Off-center surface at (-2, 1, 2) reflecting straight down -Y hits floor at (-2, 0, 2).
  //    From probe (0, 2, 0) -> (-2, -2, 2) normalized = (-1, -1, 1) / sqrt(3)
  const d2 = parallaxCorrectReflectionRay([-2, 1, 2], [0, -1, 0], probePos, boxMin, boxMax);
  const invSqrt3 = 1 / Math.sqrt(3);
  assert.ok(Math.abs(d2[0] + invSqrt3) < 1e-5);
  assert.ok(Math.abs(d2[1] + invSqrt3) < 1e-5);
  assert.ok(Math.abs(d2[2] - invSqrt3) < 1e-5);

  // 4. Degenerate zero ray stays finite and unit-length
  const d3 = parallaxCorrectReflectionRay([1, 1, 1], [0, 0, 0], probePos, boxMin, boxMax);
  assert.ok(Math.abs(Math.hypot(d3[0], d3[1], d3[2]) - 1.0) < 1e-5);

  // 5. Smooth AABB containment weight
  assert.equal(computeProbeBoxWeight([0, 2, 0], boxMin, boxMax, 0.4), 1.0);
  const edgeW = computeProbeBoxWeight([4, 2, 0], boxMin, boxMax, 0.4);
  assert.ok(edgeW > 0.1 && edgeW < 0.9, `expected smooth wall boundary weight, got ${edgeW}`);
  assert.equal(computeProbeBoxWeight([10, 2, 0], boxMin, boxMax, 0.4), 0.0);
});

test('F3D-VQ2.28: WebGPU cubemap face projections match cube_direction exactly on all 6 faces', () => {
  const eye = [1.5, 2.0, -0.5];
  for (let face = 0; face < 6; face++) {
    const vp = buildCubeFaceViewProj(eye, face, 0.05, 50.0);
    for (const [u, v] of [[0.5, 0.5], [0.25, 0.3], [0.8, 0.75], [0.15, 0.85]]) {
      const dir = refCubeDirection(face, u, v);
      const worldPt = [eye[0] + dir[0] * 4.0, eye[1] + dir[1] * 4.0, eye[2] + dir[2] * 4.0, 1.0];
      const clip = mulMat4Vec4(vp, worldPt);
      assert.ok(clip[3] > 0, `face ${face} clip.w must be positive`);
      const ndcX = clip[0] / clip[3];
      const ndcY = clip[1] / clip[3];
      const projU = ndcX * 0.5 + 0.5;
      const projV = 0.5 - ndcY * 0.5;
      assert.ok(Math.abs(projU - u) < 1e-5, `face ${face} u mismatch: ${projU} vs ${u}`);
      assert.ok(Math.abs(projV - v) < 1e-5, `face ${face} v mismatch: ${projV} vs ${v}`);
    }
  }
});

test('F3D-VQ2.28: exact algebraic SSR + local probe merge & auto-placement policies', () => {
  // Verify exact energy identity: (1-wTot)*S_global + wTot*merged == (1-cs)*((1-wp)*S_global + bw*probePremul) + cs*S_ssr
  const sGlobal = [0.2, 0.5, 1.0];
  const sLocal = [1.8, 0.1, 0.05];
  const sSsr = [0.1, 1.4, 0.2];
  for (const [ssrAlpha, ssrStrength, probeAlpha, boxWeight] of [
    [0.0, 0.6, 1.0, 1.0], // Enclosed room, SSR miss -> 100% local probe, ZERO sky leak!
    [1.0, 0.6, 1.0, 1.0], // Enclosed room, SSR hit -> 60% SSR + 40% local probe, ZERO sky leak!
    [0.0, 0.6, 0.5, 1.0], // Open window 50% hit -> 50% local probe + 50% sky, zero dark halo!
    [0.0, 0.6, 0.0, 1.0], // Open outdoor sky -> 100% global sky!
    [0.8, 0.75, 0.7, 0.6], // General partial blend
  ]) {
    const premul = sLocal.map((c) => c * probeAlpha);
    const merged = mergeSsrAndLocalProbe({
      ssrRgb: sSsr,
      ssrAlpha,
      ssrStrength,
      probeRgbPremul: premul,
      probeAlpha,
      boxWeight,
    });
    const cs = ssrAlpha * ssrStrength;
    const wp = boxWeight * probeAlpha;
    for (let ch = 0; ch < 3; ch++) {
      const lhs = (1 - merged.weight) * sGlobal[ch] + merged.weight * merged.rgb[ch];
      const rhs = (1 - cs) * ((1 - wp) * sGlobal[ch] + boxWeight * premul[ch]) + cs * sSsr[ch];
      assert.ok(Math.abs(lhs - rhs) < 1e-5, `ch ${ch} identity drift: ${lhs} vs ${rhs}`);
    }
  }

  // Mobile VRAM budget cap vs desktop
  assert.equal(selectReflectionProbeBudget({ isMobileViewport: true }), 2);
  assert.equal(selectReflectionProbeBudget({ maxBufferSize: 128 * 1024 * 1024 }), 2);
  assert.equal(selectReflectionProbeBudget({ maxBufferSize: 512 * 1024 * 1024 }), 4);

  // Auto-placement across room geometries
  const singleRoom = computeAutoReflectionProbes({
    sceneBounds: { min: [-4, 0, -4], max: [4, 4, 4] },
    maxProbes: 4,
    meshCount: 7,
  });
  assert.equal(singleRoom.length, 1);

  const corridor = computeAutoReflectionProbes({
    sceneBounds: { min: [-12, 0, -3], max: [12, 4, 3] },
    maxProbes: 4,
    meshCount: 10,
  });
  assert.equal(corridor.length, 2);

  const largeFloorplan = computeAutoReflectionProbes({
    sceneBounds: { min: [-10, 0, -10], max: [10, 4, 10] },
    maxProbes: 4,
    meshCount: 12,
  });
  assert.equal(largeFloorplan.length, 4);

  // Mobile cap enforces <= 2 even on large floorplans
  const mobileLarge = computeAutoReflectionProbes({
    sceneBounds: { min: [-10, 0, -10], max: [10, 4, 10] },
    maxProbes: 2,
    meshCount: 12,
  });
  assert.equal(mobileLarge.length, 2);

  // Single-mesh turntable returns 0 probes
  assert.equal(computeAutoReflectionProbes({
    sceneBounds: { min: [-1, -1, -1], max: [1, 1, 1] },
    meshCount: 1,
  }).length, 0);

  // Central chrome hero sphere excluded from probe capture; enclosing room shell NEVER excluded
  assert.equal(
    shouldExcludeEnclosingHeroMesh({ center: [0, 1.9, 0], radius: 0.75 }, [0, 1.9, 0], [-4, 0, -4], [4, 4, 4]),
    true,
  );
  assert.equal(
    shouldExcludeEnclosingHeroMesh({ center: [0, 2, 0], radius: 6.0 }, [0, 1.9, 0], [-4, 0, -4], [4, 4, 4]),
    false,
  );

  // Uniform packer size and shader contracts
  const uBuf = packReflectionProbeResolveUniforms({ width: 320, height: 180, probes: largeFloorplan });
  assert.equal(uBuf.byteLength, REFLECTION_PROBE_RESOLVE_UNIFORM_BYTES);
  assert.equal(REFLECTION_PROBES_POLICY.isParity, false);
  assert.equal(REFLECTION_PROBES_POLICY.allowParityBenchmarkClaim, false);
  assert.ok(REFLECTION_PROBE_CAPTURE_WGSL.includes('fn fs_main'));
  assert.ok(REFLECTION_PROBE_MIP_WGSL.includes('fn main'));
  assert.ok(REFLECTION_PROBE_FIS_WGSL.includes('importance_sample_ggx'));
  assert.ok(REFLECTION_PROBE_RESOLVE_WGSL.includes('texture_cube_array<f32>'));
});

test('F3D-VQ2.28: conservative Hi-Z mip selection, near-plane/edge safety, and occlusion culling reference', () => {
  // 1. Mip selection scales monotonically with projected UV footprint and caps huge footprints
  const tiny = selectConservativeHiZMip({ minUv: [0.48, 0.48], maxUv: [0.50, 0.50], hizWidth: 64, hizHeight: 64 });
  assert.equal(tiny.mipIndex, 0);
  assert.equal(tiny.tooLarge, false);

  const med = selectConservativeHiZMip({ minUv: [0.40, 0.40], maxUv: [0.55, 0.55], hizWidth: 64, hizHeight: 64 });
  assert.ok(med.mipIndex >= 1 && med.mipIndex <= 3);
  assert.equal(med.tooLarge, false);

  const huge = selectConservativeHiZMip({ minUv: [0.0, 0.0], maxUv: [0.95, 0.95], hizWidth: 128, hizHeight: 128 });
  assert.equal(huge.tooLarge, true, 'screen-filling footprint must stay conservatively visible');

  // 2. Build 4 conservative MAX linear-depth mips (16x16 -> 8x8 -> 4x4 -> 2x2)
  // Wall covers center [4..11, 4..11] at z=3.0m; outside is open sky at z=100.0m
  const m1 = new Float32Array(16 * 16).fill(100.0);
  for (let y = 4; y < 12; y++) for (let x = 4; x < 12; x++) m1[y * 16 + x] = 3.0;
  const reduceMax = (src, sw, sh) => {
    const dw = Math.max(1, sw >> 1), dh = Math.max(1, sh >> 1);
    const dst = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        dst[y * dw + x] = Math.max(
          src[(y * 2) * sw + (x * 2)],
          src[(y * 2) * sw + (x * 2 + 1)],
          src[(y * 2 + 1) * sw + (x * 2)],
          src[(y * 2 + 1) * sw + (x * 2 + 1)],
        );
      }
    }
    return dst;
  };
  const m2 = reduceMax(m1, 16, 16);
  const m3 = reduceMax(m2, 8, 8);
  const m4 = reduceMax(m3, 4, 4);
  const hizMips = [m1, m2, m3, m4];

  const vp = makeWebGpuPerspective(0.5, 100.0);
  const idView = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const zRow = extractViewLinearDepthRow(idView);
  assert.deepEqual(zRow, [-0, -0, -1, -0]);

  // (a) Box strictly behind center wall (z = -12, nearestZ = 11.5 > maxOccZ = 3.0) -> CULLED!
  const hidden = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, -12, Math.hypot(0.5, 0.5, 0.5)],
    aabbHalfExtents: [0.5, 0.5, 0.5],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips,
    hizWidth: 16,
    hizHeight: 16,
  });
  assert.equal(hidden.visible, false);
  assert.equal(hidden.reason, 'hiz-occluded');

  // (b) Box in front of wall (z = -2, nearestZ = 1.7 < maxOccZ = 3.0) -> VISIBLE!
  const inFront = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, -2, Math.hypot(0.3, 0.3, 0.3)],
    aabbHalfExtents: [0.3, 0.3, 0.3],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips,
    hizWidth: 16,
    hizHeight: 16,
  });
  assert.equal(inFront.visible, true);

  // (c) Box straddling near plane (z = -0.3, halfExtent = 0.5) -> near-plane safety -> VISIBLE!
  const nearBox = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, -0.3, Math.hypot(0.5, 0.5, 0.5)],
    aabbHalfExtents: [0.5, 0.5, 0.5],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips,
    hizWidth: 16,
    hizHeight: 16,
    nearMargin: 0.25,
  });
  assert.equal(nearBox.visible, true);
  assert.equal(nearBox.reason, 'near-plane-safety');

  // (d) Box partially extending off left viewport edge -> viewport-edge safety -> VISIBLE!
  const edgeBox = evaluateConservativeHiZOcclusion({
    boundSphere: [-9.8, 0, -10, Math.hypot(0.6, 0.6, 0.6)],
    aabbHalfExtents: [0.6, 0.6, 0.6],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips,
    hizWidth: 16,
    hizHeight: 16,
  });
  assert.equal(edgeBox.visible, true);
  assert.equal(edgeBox.reason, 'viewport-edge-safety');

  // (e) Single open sky hole (z=100) inside covered footprint immediately makes box VISIBLE!
  const m1Hole = new Float32Array(m1);
  m1Hole[8 * 16 + 8] = 100.0;
  const holeMips = [m1Hole, reduceMax(m1Hole, 16, 16), reduceMax(reduceMax(m1Hole, 16, 16), 8, 8), reduceMax(reduceMax(reduceMax(m1Hole, 16, 16), 8, 8), 4, 4)];
  const peeking = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, -12, Math.hypot(0.5, 0.5, 0.5)],
    aabbHalfExtents: [0.5, 0.5, 0.5],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips: holeMips,
    hizWidth: 16,
    hizHeight: 16,
  });
  assert.equal(peeking.visible, true);

  // (f) Behind camera -> frustum-culled
  const behind = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, 5, 0.5],
    aabbHalfExtents: [0.5, 0.5, 0.5],
    curViewProj: vp,
    occViewZRow: zRow,
    hizMips,
    hizWidth: 16,
    hizHeight: 16,
  });
  assert.equal(behind.visible, false);
  assert.equal(behind.reason, 'frustum-culled');

  // (g) Orthographic camera with large positive near=20 (clip.w == 1.0 < nearMargin!) still culls occluded box
  const makeOrtho = (half = 10, near = 20, far = 200) => new Float32Array([
    1 / half, 0, 0, 0,
    0, 1 / half, 0, 0,
    0, 0, -1 / (far - near), 0,
    0, 0, -near / (far - near), 1,
  ]);
  const orthoVp = makeOrtho(10, 20, 200);
  const orthoM1 = new Float32Array(16 * 16).fill(200.0);
  for (let y = 4; y < 12; y++) for (let x = 4; x < 12; x++) orthoM1[y * 16 + x] = 30.0;
  const orthoMips = [orthoM1, reduceMax(orthoM1, 16, 16), reduceMax(reduceMax(orthoM1, 16, 16), 8, 8), reduceMax(reduceMax(reduceMax(orthoM1, 16, 16), 8, 8), 4, 4)];
  const orthoHidden = evaluateConservativeHiZOcclusion({
    boundSphere: [0, 0, -60, Math.hypot(1, 1, 1)],
    aabbHalfExtents: [1, 1, 1],
    curViewProj: orthoVp,
    occViewZRow: zRow,
    hizMips: orthoMips,
    hizWidth: 16,
    hizHeight: 16,
    nearMargin: 20.01,
  });
  assert.equal(orthoHidden.visible, false);
  assert.equal(orthoHidden.reason, 'hiz-occluded');

  // Uniform packer size and shader sanity
  const uCull = packHiZTexCullUniforms({ curViewProj: vp, objectCount: 12 });
  assert.equal(uCull.byteLength, HIZ_TEX_CULL_UNIFORMS_BYTES);
  assert.equal(HIZ_CULL_POLICY.twoPhaseDisocclusionRecovery, true);
  assert.ok(SPD_HIZ_MAX_DEPTH_TEX_WGSL.includes('texture_depth_2d'));
  assert.ok(GPU_HIZ_TEX_CULL_WGSL.includes('disoccluded_recovered'));
});
