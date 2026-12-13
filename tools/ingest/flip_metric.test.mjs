import assert from 'node:assert/strict';
import {test} from 'node:test';
import {
  computePerceptualFlipMetrics,
  downsample2xLinearRgba,
  assertVisualQualityEvidenceProvenance,
} from './flip_metric.mjs';

test('FLIP perceptual metric returns exact 0 on identical images and grows monotonically with color and edge shifts', () => {
  const W = 16, H = 16;
  const imgA = new Uint8ClampedArray(W * H * 4);
  const imgSmallShift = new Uint8ClampedArray(W * H * 4);
  const imgBigShift = new Uint8ClampedArray(W * H * 4);
  const imgInverted = new Uint8ClampedArray(W * H * 4);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 4;
      const v = x < 8 ? 40 : 210;
      imgA[o] = v; imgA[o + 1] = v; imgA[o + 2] = v; imgA[o + 3] = 255;

      const vSmall = x < 8 ? 50 : 200;
      imgSmallShift[o] = vSmall; imgSmallShift[o + 1] = vSmall; imgSmallShift[o + 2] = vSmall; imgSmallShift[o + 3] = 255;

      const vBig = x < 10 ? 40 : 210;
      imgBigShift[o] = vBig; imgBigShift[o + 1] = vBig; imgBigShift[o + 2] = vBig; imgBigShift[o + 3] = 255;

      const vInv = 255 - v;
      imgInverted[o] = vInv; imgInverted[o + 1] = vInv; imgInverted[o + 2] = vInv; imgInverted[o + 3] = 255;
    }
  }

  const same = computePerceptualFlipMetrics(imgA, imgA, W, H);
  assert.equal(same.meanFlip, 0);
  assert.equal(same.maxFlip, 0);
  assert.equal(same.maxPixelDiff, 0);
  assert.equal(same.rmseRgb, 0);

  const small = computePerceptualFlipMetrics(imgA, imgSmallShift, W, H);
  const big = computePerceptualFlipMetrics(imgA, imgBigShift, W, H);
  const inv = computePerceptualFlipMetrics(imgA, imgInverted, W, H);

  assert.ok(small.meanFlip > 0 && small.meanFlip < big.meanFlip, `Expected 0 < small(${small.meanFlip}) < big(${big.meanFlip})`);
  assert.ok(big.meanFlip < inv.meanFlip && inv.meanFlip <= 1.0, `Expected big(${big.meanFlip}) < inv(${inv.meanFlip}) <= 1`);
  assert.equal(small.maxPixelDiff, 10);
  assert.equal(big.maxPixelDiff, 170);
});

test('downsample2xLinearRgba performs physically linear 2x2 box averaging for supersampled references', () => {
  // 2x2 block of two black (0) and two white (255) pixels => linear average 0.5 => sRGB ~188 (not naive 128!)
  const src = new Uint8ClampedArray([
    0, 0, 0, 255,       255, 255, 255, 255,
    255, 255, 255, 255, 0, 0, 0, 255,
  ]);
  const dst = downsample2xLinearRgba(src, 1, 1);
  assert.ok(dst[0] >= 186 && dst[0] <= 190, `Linear 0.5 should encode to sRGB ~188, got ${dst[0]}`);
  assert.equal(dst[3], 255);
  assert.throws(() => downsample2xLinearRgba(src, 2, 2), /Expected 2x RGBA8 source length/);
  // NaN pixels are counted cleanly without poisoning meanFlip/p95Flip into NaN
  const nanCand = new Float32Array([0, 0, 0, 255, Number.NaN, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
  const nanMetrics = computePerceptualFlipMetrics(new Float32Array(16).fill(255), nanCand, 2, 2);
  assert.equal(nanMetrics.nonFiniteCount, 1);
  assert.equal(Number.isFinite(nanMetrics.meanFlip), true);
  assert.equal(Number.isFinite(nanMetrics.p95Flip), true);
});

test('assertVisualQualityEvidenceProvenance enforces AGENTS.md non-parity honesty and parity maxPixelDiff == 0', () => {
  const valid = {
    browser: 'chrome',
    honesty: {isParity: false, allowParityBenchmarkClaim: false},
    parityNonInterference: {maxPixelDiff: 0},
  };
  assert.equal(assertVisualQualityEvidenceProvenance(valid), true);

  assert.throws(() => assertVisualQualityEvidenceProvenance({
    ...valid,
    honesty: {isParity: true, allowParityBenchmarkClaim: true},
  }), /VQ_EVIDENCE_HONESTY_VIOLATION/);

  assert.throws(() => assertVisualQualityEvidenceProvenance({
    ...valid,
    honesty: {isParity: false, allowParityBenchmarkClaim: true},
  }), /VQ_EVIDENCE_HONESTY_VIOLATION/);

  assert.throws(() => assertVisualQualityEvidenceProvenance({
    ...valid,
    parityNonInterference: {maxPixelDiff: 2},
  }), /VQ_EVIDENCE_PARITY_DRIFT/);
});
