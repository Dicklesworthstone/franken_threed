import assert from "node:assert/strict";
import { test } from "node:test";
import {
  F3DVisualPresetError,
  LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
  VISUAL_PRESET_NAMES,
  assertParityHonestyGuard,
  resolveVisualPreset,
  snapDirectionalShadowViewProjection,
  visualPresetProvenance,
} from "./visual_preset.mjs";
import {
  ANIMATION_DITHER_MODES,
  ANIMATION_OUTPUT_WGSL,
  buildAnimationOutputWgsl,
} from "./animation_output.mjs";
import {
  ANIMATION_BLOOM_DUAL_KAWASE_WGSL,
  ANIMATION_BLOOM_MODES,
} from "./animation_bloom.mjs";
import { projectedShadowWgsl } from "./animation_shadow_receiver.mjs";
import {
  KAPLANYAN_HILL_SPECULAR_AA_WGSL,
  MULTI_SCATTERING_GGX_WGSL,
} from "./animation_render.mjs";

test("visual preset resolution defaults strictly to parity and enforces honesty guard", () => {
  assert.deepEqual(VISUAL_PRESET_NAMES, ["parity", "studio", "cinematic"]);

  const def = resolveVisualPreset();
  assert.equal(def.name, "parity");
  assert.equal(def.isParity, true);
  assert.equal(def.allowParityBenchmarkClaim, true);
  assert.equal(def.output.dither, "none");
  assert.equal(def.bloom.mode, "separable-box");
  assert.equal(def.shadows.filter, "pcf3x3");
  assert.equal(def.material.specularAA, "source");
  assert.equal(def.ao.mode, "none");
  assert.equal(assertParityHonestyGuard("parity"), true);

  for (const optIn of ["studio", "cinematic"]) {
    const preset = resolveVisualPreset(optIn);
    assert.equal(preset.isParity, false);
    assert.equal(preset.allowParityBenchmarkClaim, false);
    assert.equal(preset.output.toneMappingOverride, "agx");
    assert.equal(preset.output.dither, "blue-noise-triangular");
    assert.equal(preset.bloom.mode, "dual-kawase-karis");
    assert.equal(preset.shadows.filter, "pcss");
    assert.equal(preset.material.specularAA, "kaplanyan-hill");
    assert.equal(preset.material.multiScattering, "multiple");
    assert.equal(preset.ao.mode, "xegtao");
    assert.throws(
      () => assertParityHonestyGuard(preset, "parity-benchmark"),
      (err) => err instanceof F3DVisualPresetError && err.code === "F3D_VISUAL_PRESET_HONESTY_GUARD",
    );
    const prov = visualPresetProvenance(preset);
    assert.equal(Object.isFrozen(prov), true);
    assert.equal(prov.isParity, false);
    assert.equal(prov.allowParityBenchmarkClaim, false);
  }

  assert.throws(
    () => resolveVisualPreset("ultra-magic"),
    (err) => err instanceof F3DVisualPresetError && err.code === "F3D_VISUAL_PRESET_INVALID",
  );
});

test("blue-noise triangular dithering is zero-impact on parity and skipped on float targets", () => {
  assert.deepEqual(ANIMATION_DITHER_MODES, ["none", "blue-noise-triangular"]);

  const parityWgsl = buildAnimationOutputWgsl({
    format: "bgra8unorm",
    outputColorSpace: "srgb",
    dither: "none",
  });
  assert.equal(parityWgsl.includes("f3d_blue_noise_triangular_dither"), false);
  assert.ok(parityWgsl.includes("linear_to_srgb"));

  const studioWgsl = buildAnimationOutputWgsl({
    format: "bgra8unorm",
    outputColorSpace: "srgb",
    outputColorMatrix: LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
    dither: "blue-noise-triangular",
  });
  assert.ok(studioWgsl.includes("f3d_blue_noise_triangular_dither"));
  assert.ok(studioWgsl.includes("info.output_matrix*color"));

  const hdrFloatWgsl = buildAnimationOutputWgsl({
    format: "rgba16float",
    outputColorSpace: "linear",
    dither: "blue-noise-triangular",
  });
  assert.equal(
    hdrFloatWgsl.includes("f3d_blue_noise_triangular_dither"),
    false,
    "Float16 HDR render targets must not apply 8-bit quantization dithering",
  );
  assert.ok(ANIMATION_OUTPUT_WGSL.includes("tone_map"));
});

test("dual-kawase Karis bloom and PCSS shadow shaders contain expected entry points and filters", () => {
  assert.deepEqual(ANIMATION_BLOOM_MODES, ["separable-box", "dual-kawase-karis"]);
  assert.ok(ANIMATION_BLOOM_DUAL_KAWASE_WGSL.includes("fn karis_extract_main"));
  assert.ok(ANIMATION_BLOOM_DUAL_KAWASE_WGSL.includes("fn kawase_downsample_main"));
  assert.ok(ANIMATION_BLOOM_DUAL_KAWASE_WGSL.includes("fn kawase_upsample_tent_main"));
  assert.ok(ANIMATION_BLOOM_DUAL_KAWASE_WGSL.includes("karis_weight"));

  const shadowWgsl = projectedShadowWgsl(2, false);
  assert.ok(shadowWgsl.includes("shadow_info.texel.w == 3.0"));
  assert.ok(shadowWgsl.includes("textureLoad(shadow_depth"));
  assert.ok(shadowWgsl.includes("penumbra_texels"));

  assert.ok(KAPLANYAN_HILL_SPECULAR_AA_WGSL.includes("fn f3d_kaplanyan_hill_roughness"));
  assert.ok(MULTI_SCATTERING_GGX_WGSL.includes("fn f3d_multiscatter_ggx_comp"));
});

test("snapDirectionalShadowViewProjection snaps sub-texel translation to exact shadow texel grid", () => {
  const shadowSize = 1024;
  const mat = new Float64Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0.123456, -0.654321, 0.25, 1,
  ]);
  const snapped = snapDirectionalShadowViewProjection(mat, shadowSize, shadowSize);
  const texelX = snapped[12] * (shadowSize * 0.5);
  const texelY = snapped[13] * (shadowSize * 0.5);
  assert.ok(Math.abs(texelX - Math.round(texelX)) < 1e-9, `Expected integer texel X, got ${texelX}`);
  assert.ok(Math.abs(texelY - Math.round(texelY)) < 1e-9, `Expected integer texel Y, got ${texelY}`);
  assert.equal(snapped[14], mat[14], "Z depth translation must remain untouched");
});
