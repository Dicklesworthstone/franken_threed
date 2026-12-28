import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {threeProgramSources, createThreeProgramSupport} from './three_program.mjs';

const n = (k, v) => Array.from({length: k}, () => v);
const lights = ({dir = 0, point = 0, spot = 0, hemi = 0} = {}) => ({ambient: [0, 0, 0], probe: [], sun: [], sunShadow: [], sunShadowMap: [],
  directional: n(dir, {}), directionalShadow: n(Math.min(dir, 1), {}), directionalShadowMap: n(Math.min(dir, 1), null),
  point: n(point, {}), pointShadow: [], pointShadowMap: [], spot: n(spot, {}), spotShadow: [], spotShadowMap: [], spotLightMap: [],
  rectArea: [], hemi: n(hemi, {}), numSpotLightShadowsWithMaps: 0, numLightProbes: 0});
const object = new T.Mesh(new T.BoxGeometry(), new T.MeshBasicMaterial());
const sources = (material, setup, clipping = {numPlanes: 0, numIntersection: 0}) => {
  const {vertex, fragment} = threeProgramSources(T, material, object, {lights: lights(setup), clipping, shadowMapEnabled: true,
    toneMapping: T.ACESFilmicToneMapping, outputColorSpace: T.SRGBColorSpace});
  return vertex + '\u0000' + fragment;
};

test('repeated program sources are identical, and each light or clipping count still reaches its own source', () => {
  const first = sources(new T.MeshStandardMaterial(), {dir: 1});
  assert.equal(sources(new T.MeshStandardMaterial(), {dir: 1}), first, 'a repeated derivation is the same text');
  const two = sources(new T.MeshStandardMaterial(), {dir: 2});
  assert.notEqual(two, first);
  assert.match(two, /DirectionalLight directionalLights\[ 2 \]/);
  assert.equal(sources(new T.MeshStandardMaterial(), {dir: 1}), first, 'returning to an earlier count returns its source');
  const clipped = sources(new T.MeshStandardMaterial(), {dir: 1}, {numPlanes: 3, numIntersection: 1});
  assert.match(clipped, /clippingPlanes\[ 3 \]/);
  assert.notEqual(clipped, first);
});

test('a live ShaderChunk edit reaches an already derived source', t => {
  const material = () => new T.MeshLambertMaterial(), before = sources(material(), {point: 1});
  const original = T.ShaderChunk.common;
  t.after(() => { T.ShaderChunk.common = original; });
  T.ShaderChunk.common = original + '\n// live chunk edit\n';
  const edited = sources(material(), {point: 1});
  assert.notEqual(edited, before); assert.match(edited, /live chunk edit/);
  T.ShaderChunk.common = original;
  assert.equal(sources(material(), {point: 1}), before);
});

test('derivations past the retained bound stay correct', () => {
  const reference = sources(new T.MeshPhongMaterial(), {dir: 1, point: 1});
  for (let dir = 0; dir < 3; dir++) for (let point = 0; point < 12; point++) for (const spot of [0, 1]) for (const hemi of [0, 1])
    for (const make of [() => new T.MeshPhongMaterial(), () => new T.MeshStandardMaterial(), () => new T.MeshToonMaterial()])
      sources(make(), {dir, point, spot, hemi});
  assert.equal(sources(new T.MeshPhongMaterial(), {dir: 1, point: 1}), reference);
});

test('resolveIncludes cache skips getter-backed ShaderChunk entries and separates null-byte keys', t => {
  const mat = new T.ShaderMaterial({
    vertexShader: 'void main() { gl_Position = vec4(0.0); }',
    fragmentShader: '#include <f3d_dyn_getter_test>\nvoid main() { gl_FragColor = vec4(1.0); }',
  });
  let reads = 0;
  Object.defineProperty(T.ShaderChunk, 'f3d_dyn_getter_test', {
    configurable: true,
    enumerable: true,
    get() { return `// read_${++reads}`; },
  });
  t.after(() => { delete T.ShaderChunk.f3d_dyn_getter_test; });
  const a = sources(mat, {});
  const b = sources(mat, {});
  assert.match(a, /\/\/ read_1/);
  assert.match(b, /\/\/ read_2/);
  assert.equal(reads, 2);

  // Replacing a cached own string with a getter must not invoke the getter twice on invalidation.
  Object.defineProperty(T.ShaderChunk, 'f3d_dyn_getter_test', {
    configurable: true, enumerable: true, writable: true, value: '// static_v1',
  });
  assert.match(sources(mat, {}), /\/\/ static_v1/);
  let readsAfterSwap = 0;
  Object.defineProperty(T.ShaderChunk, 'f3d_dyn_getter_test', {
    configurable: true, enumerable: true,
    get() { return `// swapped_${++readsAfterSwap}`; },
  });
  assert.match(sources(mat, {}), /\/\/ swapped_1/);
  assert.equal(readsAfterSwap, 1);
});

test('webglProgramSources parameter cache invalidates on prefix ShaderChunk and ColorManagement edits', t => {
  const mat = new T.MeshPhongMaterial();
  const ctx = {lights: lights({dir: 1}), clipping: {numPlanes: 0, numIntersection: 0}, shadowMapEnabled: false,
    toneMapping: T.ACESFilmicToneMapping, outputColorSpace: T.SRGBColorSpace};
  const first = threeProgramSources(T, mat, object, ctx);
  const second = threeProgramSources(T, mat, object, ctx);
  assert.equal(second.key, first.key);
  assert.equal(second.vertex, first.vertex);
  assert.equal(second.fragment, first.fragment);

  const origTone = T.ShaderChunk.tonemapping_pars_fragment;
  const origCs = T.ShaderChunk.colorspace_pars_fragment;
  const origSpaces = T.ColorManagement.spaces;
  const origWs = T.ColorManagement.workingColorSpace;
  t.after(() => {
    T.ShaderChunk.tonemapping_pars_fragment = origTone;
    T.ShaderChunk.colorspace_pars_fragment = origCs;
    T.ColorManagement.workingColorSpace = origWs;
    delete origSpaces['f3d-test-wide'];
  });

  T.ShaderChunk.tonemapping_pars_fragment = origTone + '\n// custom_tone_marker\n';
  const afterTone = threeProgramSources(T, mat, object, ctx);
  assert.notEqual(afterTone.fragment, first.fragment);
  assert.match(afterTone.fragment, /custom_tone_marker/);
  T.ShaderChunk.tonemapping_pars_fragment = origTone;

  T.ShaderChunk.colorspace_pars_fragment = origCs + '\n// custom_cs_marker\n';
  const afterCs = threeProgramSources(T, mat, object, ctx);
  assert.notEqual(afterCs.fragment, first.fragment);
  assert.match(afterCs.fragment, /custom_cs_marker/);
  T.ShaderChunk.colorspace_pars_fragment = origCs;

  const origOut = ctx.outputColorSpace;
  const afterCsOut = threeProgramSources(T, mat, object, {...ctx, outputColorSpace: T.LinearSRGBColorSpace});
  assert.notEqual(afterCsOut.fragment, first.fragment);
  assert.match(afterCsOut.fragment, /LinearTransferOETF/);
  assert.equal(threeProgramSources(T, mat, object, {...ctx, outputColorSpace: origOut}).key, first.key);

  T.ColorManagement.define({
    'f3d-test-wide': {
      primaries: [0.68, 0.32, 0.265, 0.69, 0.15, 0.06],
      whitePoint: [0.3127, 0.329],
      transfer: T.LinearTransfer,
      toXYZ: new T.Matrix3().set(0.4865709, 0.2656677, 0.1982173, 0.2289746, 0.6917385, 0.0792869, 0.0, 0.0451134, 1.0439444),
      fromXYZ: new T.Matrix3().set(2.4934969, -0.9313836, -0.4027108, -0.829489, 1.7626641, 0.0236247, 0.0358458, -0.0761724, 0.9568845),
      luminanceCoefficients: [0.229, 0.6917, 0.0793],
    },
  });
  T.ColorManagement.workingColorSpace = 'f3d-test-wide';
  const afterWs = threeProgramSources(T, mat, object, ctx);
  assert.notEqual(afterWs.fragment, first.fragment);
  assert.match(afterWs.fragment, /0\.2290, 0\.6917, 0\.0793/);
  T.ColorManagement.workingColorSpace = origWs;
  assert.equal(threeProgramSources(T, mat, object, ctx).key, first.key);
});

test('program refresh forwards scene.environmentIntensity and uses the r186 cube flag for reflection orientation', () => {
  const support = createThreeProgramSupport({three: T, state: () => ({toneMapping: T.NoToneMapping, outputColorSpace: T.SRGBColorSpace, pixelRatio: 1, height: 1})});
  const std = new T.MeshStandardMaterial({envMapIntensity: 0.25});
  const lambert = new T.MeshLambertMaterial({envMapIntensity: 0.4});
  const phong = new T.MeshPhongMaterial({envMapIntensity: 0.6});

  // When material.envMap is null, scene.environmentIntensity drives envMapIntensity.
  assert.equal(support.refresh(std, {environmentIntensity: 1.5}).envMapIntensity.value, 1.5);
  assert.equal(support.refresh(lambert, {environmentIntensity: 0.75}).envMapIntensity.value, 0.75);
  assert.equal(support.refresh(phong, {environmentIntensity: 2.25}).envMapIntensity.value, 2.25);

  // DDSLoader puts six faces on a CompressedTexture without setting isCubeTexture.
  // WebGLMaterials.refreshUniformsCommon still uses the material's intensity.
  const cubeCompressed = new T.CompressedTexture([], 4, 4, T.RGBA_S3TC_DXT5_Format);
  cubeCompressed.image = Array.from({length: 6}, () => ({width: 4, height: 4, mipmaps: []}));
  cubeCompressed.mapping = T.CubeReflectionMapping;
  std.envMap = cubeCompressed;
  const refreshed = support.refresh(std, {envMap: cubeCompressed, environmentIntensity: 1.5});
  assert.equal(refreshed.envMapIntensity.value, 0.25);
  assert.equal(refreshed.envMapRotation.value.elements[0], 1, 'a DDS face array keeps the source orientation');
  const cube = new T.CompressedCubeTexture(cubeCompressed.image, cubeCompressed.format);
  const basic = new T.MeshBasicMaterial({envMap: cube});
  assert.equal(support.refresh(basic, {envMap: cube}).envMapRotation.value.elements[0], -1, 'CompressedCubeTexture flips X');
  cube.isRenderTargetTexture = true;
  assert.equal(support.refresh(basic, {envMap: cube}).envMapRotation.value.elements[0], 1, 'render target keeps its orientation');

  // Custom ShaderMaterial envMapIntensity uniforms must never be clobbered by scene.environmentIntensity.
  const customShader = new T.ShaderMaterial({uniforms: {envMapIntensity: {value: 0.77}}});
  assert.equal(support.refresh(customShader, {environmentIntensity: 3.5}).envMapIntensity.value, 0.77);
});

test('PCFSoftShadowMap normalizes to SHADOWMAP_TYPE_PCF instead of falling through to BASIC', () => {
  const mat = new T.MeshStandardMaterial();
  const baseCtx = {
    lights: lights({dir: 1}),
    clipping: {numPlanes: 0, numIntersection: 0},
    shadowMapEnabled: true,
    toneMapping: T.ACESFilmicToneMapping,
    outputColorSpace: T.SRGBColorSpace,
  };
  const pcf = threeProgramSources(T, mat, object, {...baseCtx, shadowMapType: T.PCFShadowMap});
  const pcfSoft = threeProgramSources(T, mat, object, {...baseCtx, shadowMapType: T.PCFSoftShadowMap});
  const basic = threeProgramSources(T, mat, object, {...baseCtx, shadowMapType: T.BasicShadowMap});

  assert.match(pcf.fragment, /#define SHADOWMAP_TYPE_PCF\b/);
  assert.match(pcfSoft.fragment, /#define SHADOWMAP_TYPE_PCF\b/);
  assert.doesNotMatch(pcfSoft.fragment, /#define SHADOWMAP_TYPE_BASIC\b/);
  assert.equal(pcfSoft.key, pcf.key, 'PCFSoftShadowMap shares the compiled PCF program key');
  assert.match(basic.fragment, /#define SHADOWMAP_TYPE_BASIC\b/);
});
