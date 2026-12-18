import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  ANIMATION_BLOOM_DUAL_KAWASE_F16_WGSL,
  BILATERAL_HALF_TO_FULL_UPSAMPLE_F16_WGSL,
  SSGI_TEMPORAL_ACCUM_F16_WGSL,
  TEX_TSR_TAA_RESOLVE_F16_WGSL,
  VQ_F16_GOVERNOR_POLICY,
  createAdaptiveQualityGovernor,
  resolveShaderF16Enabled,
} from './gpu_vq_f16_governor.mjs';

test('F3D-VQ2.15: shader-f16 feature-gate fallback and strict parity disable', () => {
  const devWithF16 = { features: new Set(['shader-f16', 'timestamp-query']) };
  const devNoF16 = { features: new Set(['timestamp-query']) };

  assert.equal(resolveShaderF16Enabled(devWithF16, 'auto'), true);
  assert.equal(resolveShaderF16Enabled(devWithF16, false), false);
  assert.equal(resolveShaderF16Enabled(devWithF16, 'off'), false);
  assert.equal(resolveShaderF16Enabled(devWithF16, 'auto', { isParity: true }), false);
  assert.equal(resolveShaderF16Enabled(devNoF16, 'auto'), false);
  assert.equal(resolveShaderF16Enabled(null, 'auto'), false);

  for (const wgsl of [
    ANIMATION_BLOOM_DUAL_KAWASE_F16_WGSL,
    TEX_TSR_TAA_RESOLVE_F16_WGSL,
    SSGI_TEMPORAL_ACCUM_F16_WGSL,
    BILATERAL_HALF_TO_FULL_UPSAMPLE_F16_WGSL,
  ]) {
    assert.ok(wgsl.includes('enable f16;'), 'f16 shader must declare enable f16;');
    assert.ok(wgsl.includes('f16'), 'f16 shader must perform f16 arithmetic');
  }
  assert.equal(VQ_F16_GOVERNOR_POLICY.usesAdapterDeviceLookupTable, false);
});

test('a cold first presentation cannot cut quality after recovery, and resize warms up again', () => {
  const gov = createAdaptiveQualityGovernor({visualPreset: 'studio', warmupFrames: 6, targetFrameMs: 4});
  for (const [frame, gpuMs] of [16.9, 2.8, 2.5, 2.3, 2.4, 2.2].entries()) {
    assert.equal(gov.observe({frame, gpuMs, raster: {width: 1440, height: 960}}).changed, false);
  }
  assert.ok(gov.provenance.ewmaMs > 4);
  const resized = gov.observe({frame: 6, gpuMs: 9, raster: {width: 240, height: 160}});
  assert.equal(resized.changed, false);
  assert.equal(resized.provenance.ewmaMs, 9);
  assert.equal(resized.provenance.state, 'warmup');
  assert.equal(resized.provenance.samplesObserved, 7);
});

test('overload preserves an explicit half-scale raster through the lower effects tiers', () => {
  const gov = createAdaptiveQualityGovernor({visualPreset: 'studio', warmupFrames: 2, initialRenderScale: .5});
  for (let frame = 0; frame < 32; frame++) gov.observe({frame, gpuMs: 40});
  assert.equal(gov.tier, 12);
  assert.equal(gov.renderScale, .5);
  assert.deepEqual(gov.provenance.scaleHistogram, {'0.50': 32});
});

test('the last pressure tier needs active relighting and preserves shadow resolution', () => {
  const gov = createAdaptiveQualityGovernor({ visualPreset: 'studio', warmupFrames: 2, initialRenderScale: .55 });
  for (let frame = 0; frame < 48; frame++) gov.observe({ frame, gpuMs: 40, probeRelighting: false });
  assert.equal(gov.tier, 11);
  assert.equal(gov.knobs.probeBudgetScale, 1);
  gov.observe({ frame: 48, gpuMs: 40, probeRelighting: true });
  assert.equal(gov.tier, 12);
  assert.equal(gov.knobs.probeBudgetScale, .5);
  assert.equal(gov.provenance.probeBudgetScale, .5);
  assert.equal(gov.provenance.tierChanges.at(-1).probeBudgetScale, .5);
  assert.equal(gov.knobs.csmScale, 1);
});

test('only complete, ordered GPU measurements contribute to governor warmup and dwell', () => {
  const gov = createAdaptiveQualityGovernor({visualPreset: 'studio', warmupFrames: 2});
  assert.equal(gov.observe({frame: 7, gpuMs: 25}).changed, false);
  for (const sample of [
    {frame: 7, gpuMs: 25}, {frame: 5, gpuMs: 25}, {frame: 8, gpuMs: 25, skippedPasses: 1},
    {frame: 9, gpuMs: 0}, {frame: 10, totalNs: -1}, {frame: 11, gpuMs: NaN}, {gpuMs: 25},
  ]) assert.equal(gov.observe(sample).changed, false);
  assert.equal(gov.provenance.samplesObserved, 1);
  assert.equal(gov.provenance.droppedSamples, 7);
  assert.deepEqual(gov.provenance.scaleHistogram, {'1.00': 1});
  assert.equal(gov.observe({frame: 12, totalNs: 25e6}).changed, true);
  assert.equal(gov.provenance.lastFrame, 12);
});

test('F3D-VQ2.15: adaptive governor hard-disables under parity and never reads GPU device strings', () => {
  const gov = createAdaptiveQualityGovernor({ visualPreset: 'parity', enabled: true, targetFrameMs: 16.67 });
  assert.equal(gov.enabled, false);
  assert.equal(gov.renderScale, 1.0);
  for (let f = 0; f < 40; f++) {
    const res = gov.observe({ frame: f, gpuMs: 35.0 });
    assert.equal(res.changed, false);
    assert.equal(res.knobs.renderScale, 1.0);
  }
  assert.equal(gov.provenance.state, 'parity-disabled');
  assert.equal(gov.provenance.tierChanges.length, 0);
  assert.equal(gov.provenance.usesAdapterDeviceLookupTable, false);
});

test('F3D-VQ2.15: adaptive governor enforces >=15-frame dwell, avoids oscillation on noisy/quantized traces, and steps cleanly on real load shifts', () => {
  // 1. Noisy 100us-quantized trace sitting inside deadband (13.5..15.5 ms on 16.67ms budget) -> ZERO oscillations!
  const govStable = createAdaptiveQualityGovernor({
    visualPreset: 'studio',
    enabled: true,
    targetFrameMs: 16.67,
    minDwellFrames: 15,
    warmupFrames: 8,
  });
  for (let f = 0; f < 80; f++) {
    const noisyMs = 14.5 + ((f % 3) - 1) * 0.4; // oscillates 14.1 .. 14.9 ms inside [12.67, 16.0]
    const res = govStable.observe({
      frame: f,
      totalNs: Math.round(noisyMs * 10) * 100_000, // 100us quantized
      nominalQuantizationUs: 100,
      matchesNominalGrid: true,
    });
    assert.equal(res.changed, false, `Must not oscillate inside deadband at frame ${f}`);
  }
  assert.equal(govStable.tier, 0);
  assert.equal(govStable.provenance.tierChanges.length, 0);

  // 2. Sustained GPU overload (22 ms on 16.67 ms budget) -> steps down in strict perceptual order
  //    respecting >= 15-frame minimum dwell between consecutive tier steps, then recovers cleanly when load drops to 9 ms!
  const govLoad = createAdaptiveQualityGovernor({
    visualPreset: 'cinematic',
    enabled: true,
    targetFrameMs: 16.67,
    minDwellFrames: 15,
    warmupFrames: 6,
  });
  const stepFrames = [];
  for (let f = 0; f < 90; f++) {
    const gpuMs = f < 55 ? 21.5 : 8.5;
    const res = govLoad.observe({ frame: f, gpuMs, nominalQuantizationUs: 100 });
    if (res.changed) stepFrames.push({ frame: f, tier: res.knobs.tier, scale: res.knobs.renderScale });
  }
  assert.ok(stepFrames.length >= 2, `Expected multiple controlled tier adjustments (${JSON.stringify(stepFrames)})`);
  for (let i = 1; i < stepFrames.length; i++) {
    assert.ok(
      stepFrames[i].frame - stepFrames[i - 1].frame >= 15,
      `Dwell violation between tier changes: ${JSON.stringify(stepFrames)}`,
    );
  }
  // Must step scale down during overload, then step back up during light load
  const peakTier = Math.max(...stepFrames.map((s) => s.tier));
  assert.ok(peakTier >= 2, `Expected governor to reduce scale under sustained 21.5ms overload (peakTier=${peakTier})`);
  assert.ok(govLoad.tier < peakTier, `Expected governor to recover tier when load drops to 8.5ms (peak=${peakTier}, final=${govLoad.tier})`);
  assert.ok(Object.keys(govLoad.provenance.scaleHistogram).length >= 2, 'Governor must record full renderScale histogram');

  // 3. Unavailable timestamps or overly coarse quantization grid -> safely gates off reactive stepping
  const govNoTs = createAdaptiveQualityGovernor({ visualPreset: 'studio', enabled: true, targetFrameMs: 16.67 });
  const rNoTs = govNoTs.observe({ frame: 0, unavailable: 'FeatureNotEnabled', totalNs: null });
  assert.equal(rNoTs.changed, false);
  assert.equal(rNoTs.provenance.state, 'gated-no-timestamps');

  const govCoarse = createAdaptiveQualityGovernor({ visualPreset: 'studio', enabled: true, targetFrameMs: 5.0 });
  const rCoarse = govCoarse.observe({ frame: 0, gpuMs: 7.0, nominalQuantizationUs: 1000 }); // 1ms grid * 3 >= 1ms deadband
  assert.equal(rCoarse.changed, false);
  assert.equal(rCoarse.provenance.state, 'gated-quantized');
});
