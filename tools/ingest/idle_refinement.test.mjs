import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from '../../upstream/three.js/build/three.module.js';
import {
  IDLE_REFINEMENT_POLICY,
  createIdleRefinementTracker,
  inspectSceneQuiescence,
} from './idle_refinement.mjs';
import { resolveVisualIdleRefine } from './visual_preset.mjs';

function makeStaticScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101822);
  const cam = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 100);
  cam.position.set(0, 2, 5);
  cam.lookAt(0, 0.5, 0);
  cam.updateMatrixWorld();
  cam.updateProjectionMatrix();

  const light = new THREE.DirectionalLight(0xffffff, 2.0);
  light.position.set(3, 5, 4);
  scene.add(light);

  const mat = new THREE.MeshStandardMaterial({ color: 0xcc6644, roughness: 0.4, metalness: 0.1 });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat);
  scene.add(mesh);
  scene.updateMatrixWorld(true);
  return { scene, cam, light, mesh, mat };
}

test('camera, object, and queued layer selections wake a settled view', () => {
  const { scene, cam, mesh } = makeStaticScene();
  const tracker = createIdleRefinementTracker({ maxSamples: 2 });
  const opts = { three: THREE };
  const draw = () => tracker.evaluateScene(scene, cam, opts).reason;
  assert.equal(draw(), 'scene-changed');
  for (const change of [
    () => cam.layers.set(31), () => mesh.layers.set(31),
    () => { opts.nodeFrame = {visualSelection: [mesh.id]}; },
    () => { opts.nodeFrame = {visualSelection: []}; },
  ]) {
    draw(); draw();
    assert.equal(draw(), 'converged-reuse');
    change();
    assert.equal(draw(), 'scene-changed');
  }
  opts.nodeFrame.visualSelection = null;
  assert.equal(draw(), 'unknown-visibility');
});

test('idle reuse waits for settled probe lighting and restarts the full sample budget after a light edit', () => {
  const { scene, cam, light } = makeStaticScene();
  const tracker = createIdleRefinementTracker({ maxSamples: 4 });
  const frame = probeGiUpdating => tracker.evaluateScene(scene, cam, { three: THREE, probeGiUpdating });
  for (let cycle = 0; cycle < 2; cycle++) {
    light.color.g += .1;
    assert.equal(frame(false).reason, 'scene-changed');
    for (let i = 0; i < 8; i++) {
      const pending = frame(true);
      assert.equal(pending.reason, 'probe-gi-updating');
      assert.equal(pending.samples, 0);
      assert.equal(pending.progressiveN, 0);
      assert.equal(pending.converged, false);
    }
    for (let i = 1; i <= 4; i++) {
      const sample = frame(false);
      assert.equal(sample.samples, i);
      assert.equal(sample.converged, i === 4);
    }
    assert.equal(frame(false).reason, 'converged-reuse');
  }
});

test('F3D-VQ2.14: quiescent ramp 0..64 -> converged-reuse, camera/light/material moves reset on frame 0', () => {
  const { scene, cam, light, mesh, mat } = makeStaticScene();
  const tracker = createIdleRefinementTracker({ enabled: true, maxSamples: 64 });
  const baseOpts = { three: THREE, width: 320, height: 180, renderScale: 1.0 };

  // Frame 0 establishes baseline signature (progressiveN = 0)
  const s0 = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(s0.active, false);
  assert.equal(s0.converged, false);
  assert.equal(s0.progressiveN, 0);
  assert.equal(s0.reason, 'scene-changed');

  // Frames 1..63 accumulate exact 1/(N+1) running mean
  for (let i = 1; i <= 63; i++) {
    const si = tracker.evaluateScene(scene, cam, baseOpts);
    assert.equal(si.active, true);
    assert.equal(si.converged, false);
    assert.equal(si.progressiveN, i);
    assert.equal(si.samples, i);
    assert.equal(si.reason, 'accumulating');
  }

  // Frame 64 completes the final 64th sample (marks converged = true, captures cache)
  const s64 = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(s64.active, true);
  assert.equal(s64.converged, true);
  assert.equal(s64.samples, 64);
  assert.equal(s64.progressiveN, 63);
  assert.equal(s64.reason, 'converging-final-sample');

  // Frames 65..67 enter zero-draw converged-reuse!
  for (let k = 1; k <= 3; k++) {
    const sr = tracker.evaluateScene(scene, cam, baseOpts);
    assert.equal(sr.active, true);
    assert.equal(sr.converged, true);
    assert.equal(sr.reason, 'converged-reuse');
    assert.equal(sr.reusedFrames, k);
    assert.equal(sr.excludedFromThroughputBenchmarks, true);
  }

  // Moving the camera IMMEDIATELY breaks idle on frame 0 (even before updateMatrixWorld!)
  cam.position.x += 0.05;
  const afterCam = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(afterCam.active, false);
  assert.equal(afterCam.converged, false);
  assert.equal(afterCam.progressiveN, 0);
  assert.equal(afterCam.samples, 0);
  assert.equal(afterCam.reason, 'scene-changed');

  // Ramp a few samples, then verify light intensity change breaks idle immediately
  assert.equal(tracker.evaluateScene(scene, cam, baseOpts).progressiveN, 1);
  assert.equal(tracker.evaluateScene(scene, cam, baseOpts).progressiveN, 2);
  light.intensity = 2.5;
  const afterLight = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(afterLight.progressiveN, 0);
  assert.equal(afterLight.reason, 'scene-changed');

  // Verify material color/roughness mutation breaks idle immediately
  assert.equal(tracker.evaluateScene(scene, cam, baseOpts).progressiveN, 1);
  mat.roughness = 0.25;
  const afterMat = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(afterMat.progressiveN, 0);
  assert.equal(afterMat.reason, 'scene-changed');

  // Verify mesh rotation mutation breaks idle immediately
  assert.equal(tracker.evaluateScene(scene, cam, baseOpts).progressiveN, 1);
  mesh.rotation.y += 0.2;
  const afterMesh = tracker.evaluateScene(scene, cam, baseOpts);
  assert.equal(afterMesh.progressiveN, 0);
  assert.equal(afterMesh.reason, 'scene-changed');
});

test('F3D-VQ2.14: strict fail-safes disqualify VideoTexture, CanvasTexture, ShaderMaterial, custom hooks, and auto-exposure adaptation', () => {
  const { scene, cam, mesh, mat } = makeStaticScene();
  const baseOpts = { three: THREE, width: 320, height: 180 };

  // 1. VideoTexture always-dirty fail-safe
  const videoTex = new THREE.Texture();
  videoTex.isVideoTexture = true;
  mat.map = videoTex;
  const vidInsp = inspectSceneQuiescence(scene, cam, baseOpts);
  assert.equal(vidInsp.eligible, false);
  assert.equal(vidInsp.reason, 'video-texture');

  // 2. CanvasTexture always-dirty fail-safe
  const canvasTex = new THREE.Texture();
  canvasTex.isCanvasTexture = true;
  mat.map = canvasTex;
  const canInsp = inspectSceneQuiescence(scene, cam, baseOpts);
  assert.equal(canInsp.eligible, false);
  assert.equal(canInsp.reason, 'canvas-texture');
  mat.map = null;

  // 3. ShaderMaterial always-dirty fail-safe
  const origMat = mesh.material;
  mesh.material = new THREE.ShaderMaterial({ vertexShader: '', fragmentShader: '' });
  const shInsp = inspectSceneQuiescence(scene, cam, baseOpts);
  assert.equal(shInsp.eligible, false);
  assert.equal(shInsp.reason, 'shader-material');
  mesh.material = origMat;

  // 4. Custom onBeforeRender hook fail-safe
  mesh.onBeforeRender = () => {};
  const cbInsp = inspectSceneQuiescence(scene, cam, baseOpts);
  assert.equal(cbInsp.eligible, false);
  assert.equal(cbInsp.reason, 'object-callback');
  mesh.onBeforeRender = THREE.Object3D.prototype.onBeforeRender;

  // 5. Auto-exposure convergence hold: while |deltaEv| >= 1e-3, hold progressiveN at 0!
  const tracker = createIdleRefinementTracker({ enabled: true, maxSamples: 8, exposureEpsilon: 1e-3 });
  tracker.evaluateScene(scene, cam, { ...baseOpts, exposureDelta: 0.05, exposureConverged: false });
  const held = tracker.evaluateScene(scene, cam, { ...baseOpts, exposureDelta: 0.02, exposureConverged: false });
  assert.equal(held.active, false);
  assert.equal(held.converged, false);
  assert.equal(held.progressiveN, 0);
  assert.equal(held.reason, 'auto-exposure-adapting');

  // Once auto-exposure settles (< 1e-3 EV), progressive accumulation immediately starts!
  const settled = tracker.evaluateScene(scene, cam, { ...baseOpts, exposureDelta: 0.0002, exposureConverged: true });
  assert.equal(settled.active, true);
  assert.equal(settled.progressiveN, 1);
  assert.equal(settled.reason, 'accumulating');

  // 6. --visual-idle-refine off bypass & parity strict disable
  assert.equal(resolveVisualIdleRefine(undefined, 'parity'), false);
  assert.equal(resolveVisualIdleRefine('auto', 'parity'), false);
  assert.equal(resolveVisualIdleRefine(undefined, 'studio'), true);
  assert.equal(resolveVisualIdleRefine('off', 'studio'), false);
  assert.equal(resolveVisualIdleRefine('off', 'cinematic'), false);
  assert.throws(() => resolveVisualIdleRefine('invalid', 'studio'), RangeError);

  const disabledTracker = createIdleRefinementTracker({ enabled: false, maxSamples: 4 });
  for (let i = 0; i < 6; i++) {
    const st = disabledTracker.evaluateScene(scene, cam, baseOpts);
    assert.equal(st.enabled, false);
    assert.equal(st.active, false);
    assert.equal(st.converged, false);
    assert.equal(st.progressiveN, 0);
    assert.equal(st.reason, 'disabled');
  }
  assert.equal(IDLE_REFINEMENT_POLICY.isParity, false);
  assert.equal(IDLE_REFINEMENT_POLICY.allowParityBenchmarkClaim, false);
});
