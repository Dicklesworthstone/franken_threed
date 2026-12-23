import test from 'node:test';
import assert from 'node:assert/strict';
import { measureCompletedFrames } from '../../tests/e2e/webgpu_renderer/completion_lane.mjs';
import { captureH2Geometry } from '../../tests/e2e/webgpu_renderer/h2_reference_probe.mjs';
import {
  ALLOWED_R1_TRANSFORMS,
  calibrateReference,
  runCalibration,
  selectReferenceConfiguration,
  validateManifestObject,
  validateReferenceManifests,
  verifyBrowserProduct,
} from './reference_calibration.mjs';

test('reference identity allows absent Chrome hints only with a matching launch and rejects contradictions', () => {
  const chrome = 'Chrome/159.0.8154.113';
  assert.equal(verifyBrowserProduct(chrome, null, chrome), chrome);
  assert.equal(verifyBrowserProduct('Safari/27.0', 'Safari/27.0'), 'Safari/27.0');
  assert.throws(() => verifyBrowserProduct(chrome, null), /unidentified/);
  assert.throws(() => verifyBrowserProduct(chrome, chrome, 'Chrome/158'), /ran in Chrome\/158/);
  assert.throws(() => verifyBrowserProduct(chrome, 'Chrome/158', chrome), /reported Chrome\/158/);
});

test('desktop reference calibration rejects browser substitutions before taking a reservation', async () => {
  await assert.rejects(runCalibration({browser: 'webkit'}), /chrome or safari/);
  await assert.rejects(runCalibration({browser: 'safari', stratum: 'm5-macbook-chrome'}), /does not match/);
  await assert.rejects(runCalibration({browser: 'chrome', stratum: 'm5-macbook-safari'}), /does not match/);
  await assert.rejects(runCalibration({browser: 'safari', stratum: 'iphone-17-pro-max-safari'}), /physical iPhone/);
});

test('all H1/H2/H7/H8 reference manifests satisfy the bounded R1 recipe allowlist and match pinned R0 SHA1s', () => {
  const res = validateReferenceManifests();
  assert.equal(res.valid, true, `manifest errors: ${res.errors.join('; ')}`);
  assert.equal(res.cases.length, 4);
  assert.equal(res.complete, false);
  assert.deepEqual(res.missing, ['H3', 'H4', 'H5', 'H6']);
  assert.equal(validateReferenceManifests({caseIds: ['H1', 'H2']}).complete, true);
  for (const caseIds of [[], ['H1', 'H1'], ['H9']]) assert.throws(() => validateReferenceManifests({caseIds}));
  const byId = Object.fromEntries(res.cases.map(c => [c.case_id, c]));
  assert.equal(byId.H1.manifest.r1_status, 'authored');
  assert.equal(byId.H1.manifest.r2_status, 'same-as-r0-already-webgpu');
  assert.equal(byId.H2.manifest.r1_status, 'authored');
  assert.equal(byId.H2.manifest.r2_status, 'missing-reference');
  assert.match(validateManifestObject({...byId.H2.manifest, r2_status: 'authored'}).join(), /matched driver/);
  assert.equal(byId.H7.manifest.r1_status, 'authored');
  assert.equal(byId.H8.manifest.r1_status, 'identical-to-r0-already-optimized');
  assert.match(validateManifestObject({...byId.H1.manifest, r1_status: byId.H8.manifest.r1_status})
    .join(), /cannot discard/);
  for (const c of res.cases) {
    assert.ok(c.r0_sha1 && c.r0_sha1.length === 40, `expected 40-char git blob SHA1 on ${c.case_id}`);
    for (const t of c.manifest.applied_transforms) {
      assert.ok(ALLOWED_R1_TRANSFORMS.includes(t.id));
    }
  }
});

test('recipe validator rejects disallowed transforms and double-applied H1 BundleGroup', () => {
  const badTransform = validateManifestObject({
    case_id: 'H2',
    r0_entry: 'upstream/three.js/examples/webgl_marchingcubes.html',
    r1_status: 'identical-to-r0-already-optimized',
    r2_status: 'missing-reference',
    r2_reason: 'legacy glsl shaders',
    applied_transforms: [{ id: 'drop-gui-controls', rationale: 'cheating' }],
    observation_contract_checklist: { preserves_pixels: true },
  });
  assert.ok(badTransform.some(e => e.includes('disallowed R1 transform')));

  const badH1Bundle = validateManifestObject({
    case_id: 'H1',
    r0_entry: 'upstream/three.js/examples/webgpu_performance_renderbundle.html',
    r1_status: 'identical-to-r0-already-optimized',
    r2_status: 'same-as-r0-already-webgpu',
    r2_reason: 'already webgpu',
    applied_transforms: [{ id: 'bundle-group', rationale: 'double-applied' }],
    observation_contract_checklist: { preserves_pixels: true },
  });
  assert.ok(badH1Bundle.some(e => e.includes('double-apply bundle-group')));
});

test('selectReferenceConfiguration picks non-overlapping higher median and tie-breaks overlapping CIs to simpler tier', () => {
  const win = selectReferenceConfiguration([
    { tier: 'R0', eligible: true, median_fps: 45, ci_low: 42, ci_high: 48 },
    { tier: 'R1', eligible: true, median_fps: 62, ci_low: 58, ci_high: 66 },
  ]);
  assert.equal(win.selected, 'R1');

  const tie = selectReferenceConfiguration([
    { tier: 'R0', eligible: true, median_fps: 55, ci_low: 50, ci_high: 60 },
    { tier: 'R1', eligible: true, median_fps: 57, ci_low: 52, ci_high: 62 },
  ]);
  assert.equal(tie.selected, 'R0');

  const ineligibleIgnored = selectReferenceConfiguration([
    { tier: 'R0', eligible: true, median_fps: 50, ci_low: 48, ci_high: 52 },
    { tier: 'R1', eligible: false, median_fps: 200, ci_low: 190, ci_high: 210 },
  ]);
  assert.equal(ineligibleIgnored.selected, 'R0');
  assert.equal(selectReferenceConfiguration([{tier: 'R1', eligible: true, median_fps: 8, ci_low: 9, ci_high: 10}]).selected, null);
});

const h1 = validateReferenceManifests({caseIds: ['H1']}).cases[0];

// Deterministic CPU fixture for the pair driver. Only the live browser may publish a selection.
async function half(tier, check) {
  const common = {controls: ['dynamic', 'render bundle', 'webgpu'], dynamic: true, width: 8, height: 1, adapter: ['fixture']};
  if (check) {
    const pixels = Buffer.from(Array.from({length: 32}, (_, i) => i)).toString('base64');
    const checkpoints = [1, 2, 4].map(frame => ({frame, pixels, state: {frame}}));
    return {...common, checkpoints, staticGL: {...common, dynamic: false, checkpoints: structuredClone(checkpoints)}};
  }
  let clock = 0, frames = 0;
  const lane = {api: 'webgpu', now: () => clock, update() { frames++; clock += tier === 'R0' ? 2 : 1; }, complete() {}};
  const warmup = await measureCompletedFrames({...lane, frames: 16, checkOnly: true});
  const measured = await measureCompletedFrames({...lane, frames: 60, trace: true});
  return {...common, frames, warmup, measured};
}

test('a changed control, static workload, readback, state or GL reload blocks selection before timing', async () => {
  for (const mutate of [h => h.controls.pop(), h => h.dynamic = false, h => h.checkpoints[0].pixels = '',
    h => h.checkpoints[1].state.frame++, h => h.staticGL.checkpoints.pop(), h => h.adapter = ['fallback']]) {
    const result = await calibrateReference(h1, async (tier, check) => {
      const data = await half(tier, check);
      if (tier === 'R1') mutate(data);
      return data;
    });
    assert.match(result.error, /equivalence|dynamic/);
    assert.equal(result.pairs.length, 0);
    assert.equal(result.selected_reference, null);
  }
});

test('the H2 snapshot reads all attributes and both matrices before yielding', async () => {
  const {BoxGeometry, Mesh, PerspectiveCamera} = await import('../../upstream/three.js/build/three.module.js');
  const camera = new PerspectiveCamera(), effect = new Mesh(new BoxGeometry().toNonIndexed());
  const geometry = effect.geometry;
  geometry.setAttribute('color', geometry.attributes.position.clone());
  effect.count = 6;
  geometry.setDrawRange(0, effect.count);
  const before = await captureH2Geometry({effect, camera});
  const pending = captureH2Geometry({effect, camera});
  for (const attribute of Object.values(geometry.attributes)) {
    attribute.setX(0, 42);
    attribute.needsUpdate = true;
  }
  camera.matrixWorld.makeTranslation(1, 2, 3);
  effect.matrixWorld.makeTranslation(-1, 0, 0);
  assert.deepEqual(await pending, before);
  const after = await captureH2Geometry({effect, camera});
  for (const name of ['position', 'normal', 'uv', 'color'])
    assert.notDeepEqual(after.attributes[name].slice(2), before.attributes[name].slice(2));
  assert.notDeepEqual(after.camera, before.camera);
  assert.notDeepEqual(after.transform, before.transform);
});

test('H2 requires two current OBJ and glTF exports before timing and retains mismatches', async () => {
  const h2 = validateReferenceManifests({caseIds: ['H2']}).cases[0];
  const snapshots = [12, 13].map(frame => ({frame, obj: 'obj-' + frame, gltf: 'gltf-' + frame}));
  for (const mutate of [null, exports => exports.pop(), exports => exports[1].obj = exports[0].obj,
    exports => exports[1].gltf = 'altered', exports => exports[1].frame++]) {
    const result = await calibrateReference(h2, async (tier, check) => {
      assert.ok(check, 'no timing during equivalence checks');
      const data = await half(tier, true);
      data.interactions = Array.from({length: 20}, (_, i) => [String(i)]);
      data.exports = structuredClone(snapshots);
      if (tier === 'R1') mutate?.(data.exports);
      return data;
    }, 'test-fixture', 'diagnostic-chrome', true);
    const [r0, r1] = result.published_configurations;
    assert.deepEqual(r0.exports, snapshots);
    assert.equal(r1.equivalence_vs_r0.exports, !mutate);
    if (mutate) {
      assert.match(result.error, /equivalence/);
      assert.notDeepEqual(r1.exports, r0.exports);
    } else assert.equal(result.error, undefined);
    assert.equal(result.pairs.length, 0);
    assert.equal(result.selected_reference, null);
  }
});

test('incomplete fences or a display-only trace retain the failed half without a selection', async () => {
  for (const mutate of [h => h.measured.events.pop(), h => h.measured.api = 'raf',
    h => h.warmup.completedFrames--, h => h.measured.events[1].ack_ts = 60, h => h.dynamic = false]) {
    const result = await calibrateReference(h1, async (tier, check) => {
      const data = await half(tier, check);
      if (tier === 'R1' && !check) mutate(data);
      return data;
    });
    assert.match(result.error, /incomplete/);
    assert.equal(result.pairs[0].halves.length, 2);
    assert.equal(result.selected_reference, null);
  }
});

test('five alternating reference pairs reach f3d bench and remain provisional without a reservation',
  {skip: !process.env.F3D_BIN && 'requires F3D_BIN'}, async () => {
    const result = await calibrateReference(h1, half, 'test-fixture', 'diagnostic-chrome');
    assert.equal(result.error, undefined);
    assert.deepEqual(result.pairs.map(p => p.halves.map(h => h.tier).join()), ['R0,R1','R1,R0','R0,R1','R1,R0','R0,R1']);
    assert.equal(result.paired.median_ci_low, 2);
    assert.equal(result.paired.resamples, 4000);
    assert.equal(result.provisional_reference, 'R1');
    assert.equal(result.selected_reference, null);
    assert.ok(result.published_configurations.every(c => !c.eligible && c.block_fps.length === 5));
  });

test('an unchanged R0/R0 pilot keeps both halves and one throughput sample per pair',
  {skip: !process.env.F3D_BIN && 'requires F3D_BIN'}, async () => {
    const h8 = validateReferenceManifests({caseIds: ['H8']}).cases[0];
    let i = 0;
    const result = await calibrateReference(h8, async (tier, check) => {
      assert.equal(tier, 'R0');
      return half(check || i++ % 2 ? 'R0' : 'R1', check);
    }, 'test-fixture', 'diagnostic-chrome');
    assert.equal(result.error, undefined);
    assert.equal(result.published_configurations.length, 1);
    assert.equal(i, 10);
    assert.deepEqual(result.published_configurations[0].block_fps, Array(5).fill(120000 / 180));
    assert.equal(result.provisional_reference, 'R0');
    assert.equal(result.selected_reference, null);
  });
