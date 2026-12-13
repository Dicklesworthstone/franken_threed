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
  assert.equal(insp.intrinsic_native_backend, true);
  const audio = classifyRecord({ source_path: 'src/audio/Audio.js', symbol: 'Audio' });
  assert.equal(audio.family, 'audio-live-media');
  assert.ok(audio.host_prerequisites.includes('webaudio-activation'));
  assert.equal(classifyRecord({ source_path: 'src/math/ColorManagement.js', symbol: 'ColorManagement' }).family, 'physical-shading-color');
});

test('unrecognized paths remain explicitly unmapped (blocking)', () => {
  assert.equal(classifyRecord({ source_path: 'unknown/weird/Foo.js', symbol: 'Foo' }).family, 'unmapped');
  assert.equal(FAMILIES.length, 27);
});
