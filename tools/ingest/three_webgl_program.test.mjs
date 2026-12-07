import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {threeProgramSources} from './three_program.mjs';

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
