import assert from 'node:assert/strict';
import test from 'node:test';
import { runSelfTest } from './chrome_gpu_verify.mjs';

test('chrome CDP real-hardware WebGPU verifier executes compute, render, and negative WGSL checks', async () => {
  const summary = await runSelfTest();
  assert.equal(summary.adapterInfo.isFallbackAdapter, false, 'Expected non-fallback hardware GPU adapter');
  assert.match(summary.computeSelfTest, /^PASS/);
  assert.match(summary.renderSelfTest, /^PASS/);
  assert.match(summary.negativeValidationTest, /^PASS/);
  assert.ok(summary.featureCount > 0, 'Expected WebGPU adapter features');
});
