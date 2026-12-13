import test from 'node:test';
import assert from 'node:assert/strict';
import {
  evaluateStudioGroundStaging,
  buildCycloramaQuadVertices,
} from './studio_cyclorama.mjs';
import {
  evaluateBokehDofActivation,
  computeThinLensCocPx,
  classifyDofTile,
  BOKEH_DOF_POLICY,
} from './gpu_bokeh_dof.mjs';
import {
  resolveVisualStaging,
  resolveAgxLook,
  resolveVisualDofOption,
} from './visual_preset.mjs';

test('Studio cyclorama stays off by default and under parity; activates for floating hero without mutating scene.children', () => {
  const hero = [{ min: [-0.8, 0.2, -0.6], max: [0.8, 1.9, 0.6] }];
  // Dormant by default even under studio
  const def = evaluateStudioGroundStaging({ visualPreset: 'studio', stagingGround: false, meshBounds: hero });
  assert.equal(def.active, false);
  assert.equal(def.mutatesSceneChildren, false);

  // Strictly off under parity even if stagingGround=true
  const par = evaluateStudioGroundStaging({ visualPreset: 'parity', stagingGround: true, meshBounds: hero });
  assert.equal(par.active, false);
  assert.equal(par.isParity, true);
  assert.equal(par.allowParityBenchmarkClaim, true);

  // Activates cleanly for floating hero when --visual-staging ground is enabled
  const on = evaluateStudioGroundStaging({ visualPreset: 'studio', stagingGround: true, meshBounds: hero });
  assert.equal(on.active, true);
  assert.equal(on.isParity, false);
  assert.equal(on.allowParityBenchmarkClaim, false);
  assert.equal(on.mutatesSceneChildren, false);
  assert.equal(on.existingFloorDetected, false);
  assert.ok(on.plane.center[1] < 0.2 && on.plane.center[1] > 0.19);
  assert.equal(buildCycloramaQuadVertices(on.plane).length, 18);

  // Skips when an authored floor already exists below the hero
  const withFloor = [
    { min: [-0.8, 0.2, -0.6], max: [0.8, 1.9, 0.6] },
    { min: [-12, 0.0, -12], max: [12, 0.1, 12] },
  ];
  const skipped = evaluateStudioGroundStaging({ visualPreset: 'studio', stagingGround: true, meshBounds: withFloor });
  assert.equal(skipped.active, false);
  assert.equal(skipped.existingFloorDetected, true);
});

test('Bokeh DoF stays dormant by default / under parity, computes exact thin-lens CoC, and classifies sharp fast-skip tiles', () => {
  assert.equal(BOKEH_DOF_POLICY.heuristicAutoFocusAllowed, false);
  assert.equal(evaluateBokehDofActivation({ visualPreset: 'studio' }).active, false);
  assert.equal(evaluateBokehDofActivation({ visualPreset: 'parity', enabled: true, focusDistance: 3, fStop: 1.4 }).active, false);

  const on = evaluateBokehDofActivation({ visualPreset: 'studio', enabled: true, focusDistance: 3.0, fStop: 1.4 });
  assert.equal(on.active, true);
  assert.equal(on.isParity, false);
  assert.equal(on.allowParityBenchmarkClaim, false);

  // Thin-lens CoC is 0 at exact focal plane, negative near, positive far, and larger at wider aperture
  const cocAtFocus = computeThinLensCocPx({ linearDepth: 3.0, focusDistance: 3.0, fStop: 1.4 });
  const cocNear = computeThinLensCocPx({ linearDepth: 1.2, focusDistance: 3.0, fStop: 1.4 });
  const cocFarWide = computeThinLensCocPx({ linearDepth: 12.0, focusDistance: 3.0, fStop: 1.4 });
  const cocFarNarrow = computeThinLensCocPx({ linearDepth: 12.0, focusDistance: 3.0, fStop: 8.0 });
  assert.ok(Math.abs(cocAtFocus) < 1e-6);
  assert.ok(cocNear < -2.0);
  assert.ok(cocFarWide > cocFarNarrow * 2.5);

  // Tile classification: sharp focal plane takes fast-skip passthrough; defocused tile gathers
  const sharpTile = classifyDofTile(new Float32Array(256).fill(0.05));
  const bokehTile = classifyDofTile(new Float32Array(256).fill(6.5));
  assert.equal(sharpTile.fastSkipPassthrough, true);
  assert.equal(bokehTile.fastSkipPassthrough, false);
});

test('visual_preset resolvers accept ground staging, AgX looks, and explicit DoF only on non-parity presets', () => {
  assert.equal(resolveVisualStaging('ground', 'parity'), 'none');
  assert.equal(resolveVisualStaging('ground', 'studio'), 'ground');
  assert.equal(resolveVisualStaging('ground', 'cinematic'), 'ground');
  assert.throws(() => resolveVisualStaging('invalid-stage', 'studio'), RangeError);

  assert.equal(resolveAgxLook('punchy', 'parity'), 'none');
  assert.equal(resolveAgxLook('punchy', 'studio'), 'punchy');
  assert.equal(resolveAgxLook('medium-high', 'cinematic'), 'medium-high');

  assert.equal(resolveVisualDofOption(null, 'studio'), null);
  assert.equal(resolveVisualDofOption({ enabled: true, focusDistance: 3.0, fStop: 1.4 }, 'parity'), null);
  const dof = resolveVisualDofOption({ enabled: true, focusDistance: 3.0, fStop: 1.4 }, 'studio');
  assert.equal(dof.enabled, true);
  assert.equal(dof.focusDistance, 3.0);
  assert.equal(dof.fStop, 1.4);
  assert.throws(() => resolveVisualDofOption({ enabled: true, focusDistance: -1 }, 'studio'), RangeError);
  assert.throws(() => resolveVisualDofOption({ enabled: true, focusDistance: 3, fStop: 0.2 }, 'studio'), RangeError);
});
