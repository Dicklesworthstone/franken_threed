import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyRecord, FAMILIES } from './family_matrix.mjs';

test('classifies GLBufferAttribute as geometry-attributes with intrinsic native-GL contract', () => {
  const c = classifyRecord({ source_path: 'src/core/GLBufferAttribute.js', symbol: 'GLBufferAttribute' });
  assert.equal(c.family, 'geometry-attributes');
  assert.equal(c.intrinsic_native_backend, true);
  assert.ok(c.host_prerequisites.includes('webgl2'));
});

test('classifies WebXR, Inspector, Audio, and ColorManagement accurately', () => {
  assert.equal(classifyRecord({ source_path: 'src/renderers/webxr/WebXRManager.js', symbol: 'WebXRManager' }).family, 'webxr-ar-vr');
  const insp = classifyRecord({ source_path: 'examples/jsm/inspector/Inspector.js', symbol: 'Inspector' });
  assert.equal(insp.family, 'inspector-tooling-editor');
  assert.equal(insp.intrinsic_native_backend, false);
  assert.deepEqual(insp.host_prerequisites, ['dom-ui']);
  const audio = classifyRecord({ source_path: 'src/audio/Audio.js', symbol: 'Audio' });
  assert.equal(audio.family, 'audio-live-media');
  assert.ok(audio.host_prerequisites.includes('webaudio-activation'));
  assert.equal(classifyRecord({ source_path: 'src/math/ColorManagement.js', symbol: 'ColorManagement' }).family, 'physical-shading-color');
});

test('portable draws and native handle observations are independent obligations', () => {
  const gl = classifyRecord({source_path: 'src/renderers/WebGLRenderer.js', symbol: 'WebGLRenderer'});
  assert.ok(gl.portable_rendering && gl.intrinsic_native_backend);
  assert.deepEqual(gl.host_prerequisites, ['webgl2']);
  const target = classifyRecord({source_path: 'src/renderers/WebGLRenderTarget.js', symbol: 'WebGLRenderTarget'});
  assert.ok(target.portable_rendering && !target.intrinsic_native_backend);
  const attr = classifyRecord({source_path: 'src/core/GLBufferAttribute.js', symbol: 'GLBufferAttribute'});
  assert.equal(attr.portable_rendering, false);
  for (const [source_path, symbol] of [
    ['src/core/BufferGeometry.js', 'BufferGeometry'],
    ['examples/jsm/inspector/extensions/color-grading/LUTMath.js', 'evaluateSpline'],
    ['src/math/Color.js', 'Color'],
  ]) {
    const record = classifyRecord({source_path, symbol});
    assert.deepEqual(record.host_prerequisites, []);
    assert.equal(record.intrinsic_native_backend, false);
  }
});

test('unrecognized paths remain explicitly unmapped (blocking)', () => {
  assert.equal(classifyRecord({ source_path: 'unknown/weird/Foo.js', symbol: 'Foo' }).family, 'unmapped');
  assert.equal(FAMILIES.length, 27);
});
