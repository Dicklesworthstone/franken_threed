import assert from "node:assert/strict";
import crypto from "node:crypto";
import { test } from "node:test";
import * as THREE from "../../upstream/three.js/build/three.module.js";
import { createWebGPURendererClass } from "./three_renderer.mjs";
import {
  F3DVisualPresetError,
  LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
  VISUAL_PRESET_NAMES,
  assertParityHonestyGuard,
  computeClampedActiveRect,
  computeSubNativeMipLodBias,
  createSurfaceBackdrop,
  projectReversedZDepth,
  resolveRenderScale,
  resolveVisualPreset,
  snapDirectionalShadowViewProjection,
  unprojectReversedZDepth,
  visualPresetProvenance,
} from "./visual_preset.mjs";

test('Studio fits the visible grid in world space and never moves the source background', () => {
  const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera();
  const grid=new THREE.GridHelper(), model=new THREE.Mesh(new THREE.BoxGeometry(),new THREE.MeshStandardMaterial());
  const bg=scene.background=new THREE.Color(0x444444);
  scene.environment=new THREE.Texture();
  model.geometry.computeBoundingBox();
  grid.material.transparent=true;
  grid.material.depthWrite=false;
  model.position.set(1,0.5,2);
  camera.position.set(0,2,5);
  scene.add(grid,model,camera);
  const stage=createSurfaceBackdrop(THREE);
  const draw=object=>({object,material:object.material});
  const frame=()=>{
    scene.updateMatrixWorld();
    return stage.update(scene,camera,[draw(model)],[draw(grid)],[]);
  };
  assert.equal(frame(),stage.mesh);
  const plane=stage.mesh.material.uniforms.stagePlane.value;
  assert.deepEqual(plane.toArray(),[1,0,2,.5]);
  model.position.x=-1;
  assert.equal(frame(),stage.mesh);
  assert.equal(plane.x,-1);
  grid.rotation.x=.01;
  assert.equal(frame(),null);
  grid.rotation.x=0;
  model.position.y=2;
  assert.equal(frame(),null);
  model.position.y=.5;
  camera.position.y=-2;
  assert.equal(frame(),null);
  camera.position.y=2;
  scene.environmentIntensity=0;
  assert.equal(frame(),null);
  assert.equal(scene.background,bg);
  assert.equal(bg.getHex(),0x444444);
  assert.equal(stage.mesh.parent,null);
  assert.equal(stage.mesh.material.depthWrite,false);
  assert.equal(stage.mesh.material.depthTest,false);
});

test('Open sky requires matching linear fog, an upward floor and a live shadow light', () => {
  const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera();
  const light=new THREE.DirectionalLight(), stage=createSurfaceBackdrop(THREE);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(),new THREE.MeshPhongMaterial());
  scene.add(floor,camera,light);
  scene.background=new THREE.Color(0x778899);
  scene.fog=new THREE.Fog(scene.background,4,35);
  light.castShadow=floor.receiveShadow=true;
  camera.position.y=1;
  const frame=()=>{
    scene.updateMatrixWorld();
    return stage.update(scene,camera,[{object:floor,material:floor.material}],[],[light]);
  };
  assert.equal(frame(),null);
  floor.rotation.x=-Math.PI/2;
  assert.equal(frame(),stage.mesh);
  light.intensity=0;
  assert.equal(frame(),null);
  light.intensity=1;
  scene.fog.color.set(0);
  assert.equal(frame(),null);
  scene.fog=new THREE.FogExp2(scene.background,.02);
  assert.equal(frame(),null);
});
import {
  ANIMATION_DITHER_MODES,
  ANIMATION_OUTPUT_WGSL,
  buildAnimationOutputWgsl,
} from "./animation_output.mjs";
import {
  ANIMATION_BLOOM_DUAL_KAWASE_WGSL,
  ANIMATION_BLOOM_MODES,
  animationBloomPlan,
} from "./animation_bloom.mjs";
import { createGpuAnimationPostprocessor } from "./animation_postprocess.mjs";
import { createGpuAnimationRenderer } from "./animation_render.mjs";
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
    assert.equal(resolveVisualPreset(preset), preset, "resolveVisualPreset must be idempotent on resolved preset objects");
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

test("Dual-Kawase bloom uses 50% VRAM and visualPreset wires cleanly into postprocessor and renderer", async () => {
  const sepPlan = animationBloomPlan(256, 256, { levels: 4, mode: "separable-box" });
  const dkPlan = animationBloomPlan(256, 256, { levels: 4, mode: "dual-kawase-karis" });
  assert.equal(dkPlan.textureBytes * 2, sepPlan.textureBytes, "Dual-Kawase needs 1 texture/level vs 2");

  const cinematic = resolveVisualPreset("cinematic");
  assert.equal(cinematic.taa.enabled, true);
  assert.equal(cinematic.ssr.enabled, true);
  assert.equal(cinematic.atmosphere.enabled, true);
  assert.equal(cinematic.atmosphere.froxelFog, true);

  const parity = resolveVisualPreset("parity");
  assert.equal(parity.taa.enabled, false);
  assert.equal(parity.ssr.enabled, false);
  assert.equal(parity.atmosphere.enabled, false);

  // Verify createGpuAnimationPostprocessor wires visualPreset='studio' -> dual-kawase-karis + blue-noise dither + agx
  const shaderModules = [];
  const mockDevice = {
    limits: {
      maxTextureDimension2D: 8192,
      maxSampledTexturesPerShaderStage: 16,
      minUniformBufferOffsetAlignment: 256,
      maxBufferSize: 268435456,
      maxUniformBufferBindingSize: 65536,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxUniformBuffersPerShaderStage: 12,
      maxStorageBuffersPerShaderStage: 8,
      maxVertexBufferArrayStride: 2048,
      maxSamplersPerShaderStage: 16,
      maxBindGroups: 4,
      maxColorAttachments: 4,
      maxInterStageShaderVariables: 16,
    },
    lost: new Promise(() => {}),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: async () => {} },
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer: (d) => ({ ...d, destroy() {} }),
    createTexture: (d) => ({ ...d, createView: () => ({}), destroy() {} }),
    createShaderModule: (d) => { shaderModules.push(d); return d; },
    createBindGroupLayout: (d) => d,
    createPipelineLayout: (d) => d,
    createBindGroup: (d) => d,
    createRenderPipelineAsync: async (d) => d,
    createCommandEncoder: () => ({ beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }), finish: () => ({}) }),
  };

  const post = await createGpuAnimationPostprocessor(mockDevice, { visualPreset: "studio" });
  assert.ok(shaderModules.some((m) => m.code.includes("karis_extract_main")), "studio preset must compile Dual-Kawase Karis bloom");
  assert.ok(shaderModules.some((m) => m.code.includes("f3d_blue_noise_triangular_dither")), "studio preset must compile blue-noise dithering");
  post.dispose();

  // Verify createGpuAnimationRenderer accepts visualQuality cleanly without rejecting options
  const renderer = await createGpuAnimationRenderer(mockDevice, {
    format: "rgba8unorm",
    depthFormat: "depth32float",
    visualQuality: cinematic.material,
  });
  renderer.dispose();
});

test("F3D-VQ2.1: probed Display-P3 pairs canvas colorSpace and outputColorMatrix in lockstep while parity stays sRGB-untouched", () => {
  const prevMatchMedia = globalThis.matchMedia;
  const makeStubCanvas = () => ({
    width: 64,
    height: 64,
    style: {},
    getContext: () => ({}),
    addEventListener() {},
    removeEventListener() {},
  });
  try {
    // 1. P3-capable display + studio preset => BOTH display-p3 canvasColorSpace AND P3 matrix
    globalThis.matchMedia = (q) => ({ matches: q === "(color-gamut: p3)" });
    const StudioRenderer = createWebGPURendererClass(THREE, { visualPreset: "studio" });
    const sr = new StudioRenderer({ canvas: makeStubCanvas() });
    const p3Prof = sr._captureOutputProfile(THREE.SRGBColorSpace, false);
    assert.equal(p3Prof.canvasColorSpace, "display-p3");
    assert.deepEqual(p3Prof.matrix, LINEAR_SRGB_TO_DISPLAY_P3_MATRIX);
    assert.equal(p3Prof.sourceOutput, true);
    assert.equal(p3Prof.sourceTransform, false, "the preset owns the P3 conversion and retains its daylight curve");
    const output = buildAnimationOutputWgsl({format: "bgra8unorm", outputColorSpace: p3Prof.transfer,
      outputColorMatrix: p3Prof.matrix, autoExposure: true, sourceOutput: p3Prof.sourceTransform});
    assert.match(output, /auto_exposure\.x <= 0\.75/);
    assert.match(output, /info\.output_matrix\*color/);
    const unmanaged = sr._captureOutputProfile(THREE.NoColorSpace);
    assert.equal(unmanaged.sourceTransform, true);
    assert.equal(unmanaged.canvasColorSpace, "srgb");
    assert.equal(unmanaged.matrix, null);

    // 1b. LinearSRGBColorSpace on a P3 monitor stays srgb + null matrix (lockstep when switching outputColorSpace!)
    const linProf = sr._captureOutputProfile(THREE.LinearSRGBColorSpace, false);
    assert.equal(linProf.canvasColorSpace, "srgb");
    assert.equal(linProf.matrix, null);
    assert.equal(sr._usesVisualPipelineCanvas(), true);

    // 2. Non-P3 display + studio preset => BOTH srgb canvasColorSpace AND null matrix (never P3 onto sRGB!)
    globalThis.matchMedia = () => ({ matches: false });
    const srgbProf = sr._captureOutputProfile(THREE.SRGBColorSpace, false);
    assert.equal(srgbProf.canvasColorSpace, "srgb");
    assert.equal(srgbProf.matrix, null);
    assert.equal(srgbProf.sourceTransform, p3Prof.sourceTransform);

    // 3. P3-capable display + parity preset => ALWAYS srgb + null matrix
    globalThis.matchMedia = (q) => ({ matches: q === "(color-gamut: p3)" });
    const ParityRenderer = createWebGPURendererClass(THREE, { visualPreset: "parity" });
    const pr = new ParityRenderer({ canvas: makeStubCanvas() });
    const parityProf = pr._captureOutputProfile(THREE.SRGBColorSpace, false);
    assert.equal(parityProf.canvasColorSpace, "srgb");
    assert.equal(parityProf.matrix, null);
    assert.equal(parityProf.sourceOutput, false);

    // 4. Parity WGSL non-interference SHA-256 stability check
    const parityOutA = buildAnimationOutputWgsl({ format: "bgra8unorm", outputColorSpace: "srgb", dither: "none" });
    const parityOutB = buildAnimationOutputWgsl({ format: "bgra8unorm", outputColorSpace: "srgb", dither: "none" });
    const shaA = crypto.createHash("sha256").update(parityOutA).digest("hex");
    const shaB = crypto.createHash("sha256").update(parityOutB).digest("hex");
    assert.equal(shaA, shaB);
    assert.equal(parityOutA.includes("f3d_blue_noise_triangular_dither"), false);
    assert.equal(parityOutA.includes("info.output_matrix*color"), false);
  } finally {
    globalThis.matchMedia = prevMatchMedia;
  }
});

test("F3D-VQ2.13: clamped active-rect UV bounds, negative mip-LOD bias, renderScale, and reversed-Z round-trip precision", () => {
  // 1. Clamped active-rect UV math on odd dimensions (zero out-of-bounds bilinear bleed)
  const rectOdd = computeClampedActiveRect(127, 71, 191, 107);
  assert.equal(rectOdd.activeW, 127);
  assert.equal(rectOdd.activeH, 71);
  assert.equal(rectOdd.uMin, 0.5 / 191);
  assert.equal(rectOdd.uMax, (127 - 0.5) / 191);
  assert.equal(rectOdd.vMin, 0.5 / 107);
  assert.equal(rectOdd.vMax, (71 - 0.5) / 107);
  // Any bilinear tap clamped to [uMin, uMax] has texel centers in [0.5, activeW - 0.5],
  // guaranteeing hardware bilinear weights never touch padding texel `activeW`!
  assert.ok(rectOdd.uMax * 191 <= 126.5 + 1e-9);
  assert.ok(rectOdd.vMax * 107 <= 70.5 + 1e-9);
  assert.ok(rectOdd.uMin * 191 >= 0.5 - 1e-9);
  const rectEdge = computeClampedActiveRect(1, 1, 5, 5);
  assert.equal(rectEdge.uMin, rectEdge.uMax);
  assert.equal(rectEdge.vMin, rectEdge.vMax);

  // 2. Automatic negative texture mip-LOD bias = log2(inW / outW), clamped cleanly
  assert.equal(computeSubNativeMipLodBias(1920, 1920), 0);
  assert.equal(computeSubNativeMipLodBias(2048, 1024), 0); // never positive bias when supersampled
  const bias75 = computeSubNativeMipLodBias(750, 1000);
  assert.ok(Math.abs(bias75 - Math.log2(0.75)) < 1e-6);
  const bias67 = computeSubNativeMipLodBias(670, 1000);
  assert.ok(Math.abs(bias67 - Math.log2(0.67)) < 1e-6 && bias67 < -0.57 && bias67 > -0.59);
  const biasFloor = computeSubNativeMipLodBias(10, 1000);
  assert.equal(biasFloor, -2.0, "mipLodBias must clamp cleanly to [-2.0, 0.0]");

  // 3. resolveRenderScale forces 1.0 under parity and validates [0.5, 1.0]
  assert.equal(resolveRenderScale(undefined, "parity"), 1.0);
  assert.equal(resolveRenderScale(1.0, "parity"), 1.0);
  assert.equal(resolveRenderScale(0.75, "parity"), 1.0, "parity always locks renderScale to 1.0");
  assert.equal(resolveRenderScale(0.67, "studio"), 0.67);
  assert.equal(resolveRenderScale(0.75, "cinematic"), 0.75);
  assert.throws(() => resolveRenderScale(0.4, "studio"), RangeError);
  assert.throws(() => resolveRenderScale(1.2, "cinematic"), RangeError);

  // 4. Reversed-Z perspective & orthographic round-trip precision (near = 0.01, far = 1000, error < 1e-4 m)
  const near = 0.01, far = 1000.0;
  for (const z of [0.01, 0.1, 0.5, 5.0, 50.0, 250.0, 500.0, 999.5, 1000.0]) {
    const dPersp = Math.fround(projectReversedZDepth(z, near, far, false));
    const zPersp = unprojectReversedZDepth(dPersp, near, far, false);
    assert.ok(dPersp >= 0 && dPersp <= 1, `reversed-Z persp NDC out of [0,1] at z=${z}: ${dPersp}`);
    assert.ok(Math.abs(zPersp - z) < 1e-4 || Math.abs(zPersp - z) / z < 1e-5,
      `reversed-Z persp round-trip drift at z=${z}: got ${zPersp} (err=${Math.abs(zPersp - z)})`);

    const dOrtho = Math.fround(projectReversedZDepth(z, near, far, true));
    const zOrtho = unprojectReversedZDepth(dOrtho, near, far, true);
    assert.ok(dOrtho >= 0 && dOrtho <= 1);
    assert.ok(Math.abs(zOrtho - z) < 1e-4, `reversed-Z ortho round-trip drift at z=${z}: got ${zOrtho}`);
  }
  // Prove coplanar decals at 500 m (separated by 1 mm!) stay cleanly distinct in float32 Reversed-Z,
  // whereas 24-bit forward-Z collapses them to the exact same integer depth bucket!
  const dRev500 = Math.fround(projectReversedZDepth(500.0, near, far, false));
  const dRev500_001 = Math.fround(projectReversedZDepth(500.001, near, far, false));
  assert.ok(dRev500 > dRev500_001, `500.000m (${dRev500}) must be strictly greater than 500.001m (${dRev500_001}) in float32 reversed-Z`);
  const fwdZ = (z) => (far / (far - near)) * (1 - near / z);
  assert.equal(
    Math.round(fwdZ(500.0) * 16777215),
    Math.round(fwdZ(500.001) * 16777215),
    "24-bit forward-Z collapses 500.000m and 500.001m into the same bucket",
  );
});
