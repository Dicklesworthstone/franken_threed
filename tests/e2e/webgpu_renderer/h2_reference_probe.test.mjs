import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {instrumentH2, validateH2State, compareH2Pixels} from './h2_reference_probe.mjs';

test('original H2 schedule drives the pinned Timer, source render and stats exactly once per step', async () => {
  const upstream = process.env.F3D_THREE_ROOT ?? fileURLToPath(new URL('../../../upstream/three.js/', import.meta.url));
  const html = await readFile(path.join(upstream, 'examples/webgl_marchingcubes.html'), 'utf8');
  const {Timer} = await import(pathToFileURL(path.join(upstream, 'src/core/Timer.js')));
  const source = instrumentH2(html).match(/<script type="module">([\s\S]*?)<\/script>/)[1]
    .replace(/^\s*import .+;\s*$/gm, '');
  const calls = [], manager = {};
  const document = {hidden: false, addEventListener() {}, getElementById: () => ({appendChild() {}})};
  const window = {innerWidth: 192, innerHeight: 144, devicePixelRatio: 1, addEventListener() {}};
  // Only the external host/Three objects are doubles. Run the example's setup,
  // control defaults, ball-loop, render and animate bodies unmodified.
  class ObjectDouble {
    constructor(options) {
      this.uniforms = options?.uniforms;
      this.position = this.scale = {set() {}};
      this.geometry = {drawRange: {count: 0}};
      this.manager = manager;
      this.domElement = {width: 192, height: 144};
      this.outputColorSpace = 'srgb';
    }
    setPixelRatio() {} setSize() {} add() {} addBall() {} reset() {} addPlaneY() {}
    setAnimationLoop() { throw Error('Source scheduled an extra animation loop'); }
    render() { calls.push('render'); }
    update() { this.count = this.geometry.drawRange.count = 6; }
    setRenderTarget(target) { this.target = target; }
    load() { return {}; }
  }
  class GUI { addFolder() { return this; } add() { return this; } name() {} }
  class Stats { update() { calls.push('stats'); } }
  class WebGLRenderTarget { constructor(width, height, options) { Object.assign(this, {width, height, ...options}); } }
  const THREE = {Timer, WebGLRenderTarget, UniformsUtils: {clone: () => ({uDirLightPos: {}, uDirLightColor: {}, uAmbientLightColor: {}})}};
  for (const name of ['PerspectiveCamera', 'Scene', 'Color', 'DirectionalLight', 'PointLight', 'AmbientLight',
    'CubeTextureLoader', 'TextureLoader', 'MeshStandardMaterial', 'MeshLambertMaterial', 'MeshPhongMaterial',
    'ShaderMaterial', 'WebGLRenderer']) THREE[name] = ObjectDouble;
  const globals = {THREE, Stats, GUI, OrbitControls: ObjectDouble, MarchingCubes: ObjectDouble, ToonShader1: {},
    ToonShader2: {}, ToonShaderHatching: {}, ToonShaderDotted: {}, document, window, globalThis: {}};
  Function(...Object.keys(globals), source)(...Object.values(globals));
  const probe = globals.globalThis.h2Reference;
  manager.onLoad(); await probe.assets;
  assert.deepEqual(calls, []);
  for (let frame = 1; frame <= 4; frame++) { probe.step(); validateH2State(probe.state(), frame); }
  assert.deepEqual(calls, ['render', 'stats', 'render', 'stats', 'render', 'stats', 'render', 'stats']);
  document.hidden = true;
  assert.throws(() => probe.step(), /Hidden/);
  validateH2State(probe.state(), 4);
  const target = probe.offscreen();
  assert.equal(probe.renderer.target, target);
  assert.deepEqual({...target}, {width: 192, height: 144, colorSpace: 'srgb', samples: 0, depthBuffer: true, stencilBuffer: false});
});

test('rejects missing probe sites, frozen or unpublished simulation, blank, incomplete and inverted pixels', () => {
  assert.throws(() => instrumentH2(''), /probe site/);
  assert.throws(() => validateH2State([1, 0, 'shiny', 12, 12], 1), /state/);
  assert.throws(() => validateH2State([1, 1/120, 'shiny', 12, 0], 1), /state/);
  const rgba = Uint8Array.of(255,0,0,255, 0,255,0,255, 0,0,255,255, 0,0,0,255);
  assert.deepEqual(compareH2Pixels(rgba, rgba, 2, 2), {fractionAbove12: 0, meanMaxError: 0});
  assert.throws(() => compareH2Pixels(rgba, rgba.subarray(4), 2, 2), /Incomplete/);
  assert.throws(() => compareH2Pixels(new Uint8Array(16), new Uint8Array(16), 2, 2), /mismatch/);
  const inverted = Uint8Array.from([...rgba.subarray(8), ...rgba.subarray(0,8)]);
  assert.throws(() => compareH2Pixels(rgba, inverted, 2, 2), /mismatch/);
});
