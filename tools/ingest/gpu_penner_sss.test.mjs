import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PENNER_LUT_DIM,
  PENNER_LUT_BYTES,
  generatePennerSssLut64x64,
  samplePennerSssLutCpu,
  evaluateSssActivation,
  beerLambertBacklitTranslucency,
  emitPennerSssWgsl,
} from './gpu_penner_sss.mjs';
import { projectedCsm3PcssWgsl } from './animation_shadow_receiver.mjs';

test('Penner 64x64 LUT is exact 16 KB, energy-conserving, monotonic, and warm across terminator', () => {
  const lut = generatePennerSssLut64x64();
  assert.equal(lut.byteLength, 16_384);
  assert.equal(PENNER_LUT_BYTES, 16_384);

  const flatLit = samplePennerSssLutCpu(lut, 1.0, 0.0);
  const flatDark = samplePennerSssLutCpu(lut, -1.0, 0.0);
  const flatMid = samplePennerSssLutCpu(lut, 0.5, 0.0);
  for (let c = 0; c < 3; c++) {
    assert.ok(Math.abs(flatLit[c] - 1.0) < 0.01);
    assert.ok(flatDark[c] < 0.01);
    assert.ok(Math.abs(flatMid[c] - 0.5) < 0.02);
  }

  for (let row = 0; row < PENNER_LUT_DIM; row++) {
    let prevR = 0;
    for (let col = 0; col < PENNER_LUT_DIM; col++) {
      const o = (row * PENNER_LUT_DIM + col) * 4;
      assert.equal(lut[o + 3], 255);
      assert.ok(lut[o] >= prevR - 1, `non-monotonic at row ${row}, col ${col}`);
      prevR = lut[o];
    }
  }

  const term = samplePennerSssLutCpu(lut, 0.0, 0.6);
  assert.ok(term[0] > term[1] && term[1] > term[2] && term[0] > 0.08, `expected warm R>G>B, got ${term}`);
});

test('Author-hint SSS filter blocks steel, stone, and parity; activates on thickness/sheen/foliage', () => {
  const steel = { metalness: 0.95, roughness: 0.25, thickness: 0, attenuationDistance: Infinity, sheen: 0 };
  const stone = { metalness: 0.0, roughness: 0.85, thickness: 0, attenuationDistance: Infinity, sheen: 0 };
  const marble = { metalness: 0.0, thickness: 0.4, attenuationDistance: 0.35, attenuationColor: { r: 1, g: 0.45, b: 0.22 } };
  const velvet = { metalness: 0.0, sheen: 0.8 };
  const foliage = { metalness: 0.0, side: 2, alphaTest: 0.5, color: { r: 0.3, g: 0.7, b: 0.2 } };

  assert.equal(evaluateSssActivation(steel, 'studio').active, false);
  assert.equal(evaluateSssActivation(stone, 'studio').active, false);
  assert.equal(evaluateSssActivation(stone, 'cinematic').active, false);

  const pMarble = evaluateSssActivation(marble, 'parity');
  assert.equal(pMarble.active, false);
  assert.equal(pMarble.isParity, true);
  assert.equal(pMarble.allowParityBenchmarkClaim, true);

  const sMarble = evaluateSssActivation(marble, 'studio');
  assert.equal(sMarble.active, true);
  assert.equal(sMarble.isParity, false);
  assert.equal(sMarble.allowParityBenchmarkClaim, false);
  assert.ok(sMarble.wrappedSssStrength > 0.5 && sMarble.backlitStrength > 0.5);

  // Skin in a scene measured in metres keeps its own short distance.
  const skin = evaluateSssActivation({ metalness: 0, thickness: 0.1, attenuationDistance: 0.0018 }, 'studio');
  assert.equal(skin.attenuationDistance, 0.0018);
  assert.equal(skin.unmeasuredThickness, 0.1);
  assert.equal(evaluateSssActivation({ metalness: 0, attenuationDistance: 0.0018 }, 'studio').unmeasuredThickness, 0.0009);

  const sVelvet = evaluateSssActivation(velvet, 'studio');
  assert.equal(sVelvet.active, true);

  const sFoliage = evaluateSssActivation(foliage, 'studio');
  assert.equal(sFoliage.active, true);
  assert.equal(sFoliage.isFoliageThinSheet, true);
});

test('Beer-Lambert shadow-thickness translucency decays monotonically and CSM3 WGSL exposes f3d_last_shadow_thickness', () => {
  const thin = beerLambertBacklitTranslucency({ thickness: 0.06, attenuationDistance: 0.32 });
  const mid = beerLambertBacklitTranslucency({ thickness: 0.35, attenuationDistance: 0.32 });
  const thick = beerLambertBacklitTranslucency({ thickness: 1.15, attenuationDistance: 0.32 });
  assert.ok(thin[0] > mid[0] * 2.0 && mid[0] > thick[0] * 8.0);
  assert.ok(thin[0] > thin[1] && thin[1] > thin[2]);

  const csmWgsl = projectedCsm3PcssWgsl(1, true);
  assert.ok(csmWgsl.includes('var<private> f3d_last_shadow_thickness: f32 = 0.0;'));
  assert.ok(csmWgsl.includes('f3d_last_shadow_thickness = res.y;'));
  const sssWgsl = emitPennerSssWgsl(2, 0, 1);
  assert.ok(sssWgsl.includes('fn f3d_penner_wrapped_diffuse'));
  assert.ok(sssWgsl.includes('fn f3d_backlit_translucency'));
});
