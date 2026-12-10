import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ALLOWED_R1_TRANSFORMS,
  selectReferenceConfiguration,
  validateManifestObject,
  validateReferenceManifests,
} from './reference_calibration.mjs';

test('all H1/H2/H7/H8 reference manifests satisfy the bounded R1 recipe allowlist and match pinned R0 SHA1s', () => {
  const res = validateReferenceManifests();
  assert.equal(res.valid, true, `manifest errors: ${res.errors.join('; ')}`);
  assert.equal(res.cases.length, 4);
  const byId = Object.fromEntries(res.cases.map(c => [c.case_id, c]));
  assert.equal(byId.H1.manifest.r1_status, 'authored');
  assert.equal(byId.H1.manifest.r2_status, 'same-as-r0-already-webgpu');
  assert.equal(byId.H2.manifest.r1_status, 'authored');
  assert.equal(byId.H2.manifest.r2_status, 'missing-reference');
  assert.equal(byId.H7.manifest.r1_status, 'authored');
  assert.equal(byId.H8.manifest.r1_status, 'identical-to-r0-already-optimized');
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
});
