import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  MOTION_BLUR_TILE_GATHER_WGSL,
  MOTION_NEIGHBOR_MAX_WGSL,
  MOTION_TILE_MAX_WGSL,
  SVGF_ATROUS_WAVELET_WGSL,
  SVGF_MOTION_BLUR_POLICY,
  SVGF_TEMPORAL_MOMENTS_WGSL,
  classifyMotionTileEarlyOut,
  computeAtrousEdgeWeight,
  computeShadowMicroGrainWeight,
} from './gpu_svgf_motion_blur.mjs';

test('F3D-VQ2.22: SVGF-lite À-Trous edge-stopping weights stop cleanly across depth, normal, roughness & luma edges', () => {
  const smooth = computeAtrousEdgeWeight({
    zCenter: 5.0, zSample: 5.02,
    nCenter: [0, 1, 0], nSample: [0, 1, 0],
    rCenter: 0.4, rSample: 0.4,
    lumaCenter: 0.5, lumaSample: 0.52,
    varianceCenter: 0.04,
  });
  assert.ok(smooth > 0.85, `Coplanar similar neighbor should retain high weight (${smooth})`);

  // Depth silhouette jump (5m foreground vs 15m background) -> weight collapses to ~0
  const depthEdge = computeAtrousEdgeWeight({
    zCenter: 5.0, zSample: 15.0,
    nCenter: [0, 1, 0], nSample: [0, 1, 0],
    rCenter: 0.4, rSample: 0.4,
    lumaCenter: 0.5, lumaSample: 0.5,
    varianceCenter: 0.04,
  });
  assert.ok(depthEdge < 1e-6, `Depth discontinuity must collapse weight near 0 (${depthEdge})`);

  // 90-degree normal corner -> weight strictly 0
  const normalCorner = computeAtrousEdgeWeight({
    zCenter: 5.0, zSample: 5.0,
    nCenter: [0, 1, 0], nSample: [1, 0, 0],
    rCenter: 0.4, rSample: 0.4,
    lumaCenter: 0.5, lumaSample: 0.5,
    varianceCenter: 0.04,
  });
  assert.equal(normalCorner, 0.0, '90-degree normal discontinuity must have 0 edge weight');

  // Roughness material boundary (mirror 0.05 vs matte 0.90) -> strongly attenuated
  const roughEdge = computeAtrousEdgeWeight({
    zCenter: 5.0, zSample: 5.0,
    nCenter: [0, 1, 0], nSample: [0, 1, 0],
    rCenter: 0.05, rSample: 0.90,
    lumaCenter: 0.5, lumaSample: 0.5,
    varianceCenter: 0.04,
  });
  assert.ok(roughEdge < 0.001, `Roughness material discontinuity must attenuate strongly (${roughEdge})`);
});

test('F3D-VQ2.22: TileMax/NeighborMax static early-out threshold and shadow micro-grain luminance gating', () => {
  // 100% static tile -> earlyOut = true
  const staticTile = classifyMotionTileEarlyOut([[0, 0], [0.2, -0.3], [-0.4, 0.5], [0.8, 0.2]]);
  assert.equal(staticTile.earlyOut, true);
  assert.ok(staticTile.maxSpeedPx < SVGF_MOTION_BLUR_POLICY.motionEarlyOutThresholdPx);

  // Moving foreground object tile -> earlyOut = false, selects dominant vector
  const movingTile = classifyMotionTileEarlyOut([[0, 0], [1.0, 0], [8.5, -2.0], [3.0, 1.0]]);
  assert.equal(movingTile.earlyOut, false);
  assert.deepEqual(movingTile.dominantVelocityPx, [8.5, -2.0]);
  assert.ok(movingTile.maxSpeedPx > 8.5);

  // Deep-shadow micro-grain strictly weighted into deep shadows, 0 in midtones/highlights
  assert.ok(computeShadowMicroGrainWeight(0.005) > 0.99);
  assert.ok(computeShadowMicroGrainWeight(0.06) > 0.4 && computeShadowMicroGrainWeight(0.06) < 0.9);
  assert.equal(computeShadowMicroGrainWeight(0.14), 0.0);
  assert.equal(computeShadowMicroGrainWeight(0.50), 0.0);
  assert.equal(computeShadowMicroGrainWeight(5.0), 0.0);

  // Sanity-check WGSL exports
  for (const wgsl of [
    SVGF_TEMPORAL_MOMENTS_WGSL,
    SVGF_ATROUS_WAVELET_WGSL,
    MOTION_TILE_MAX_WGSL,
    MOTION_NEIGHBOR_MAX_WGSL,
    MOTION_BLUR_TILE_GATHER_WGSL,
  ]) {
    assert.ok(wgsl.includes('@compute'));
  }
  assert.equal(SVGF_MOTION_BLUR_POLICY.isParity, false);
  assert.equal(SVGF_MOTION_BLUR_POLICY.allowParityBenchmarkClaim, false);
});
