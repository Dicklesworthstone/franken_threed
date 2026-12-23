import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { diffCensusIds, generateSymbolCensus, parseModuleSurface } from './symbol_census.mjs';

function makeSyntheticPackage() {
  const dir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d-census-'));
  fs.mkdirSync(path.join(dir, 'src/core'), { recursive: true });
  fs.mkdirSync(path.join(dir, 'examples/jsm/loaders'), { recursive: true });
  fs.mkdirSync(path.join(dir, 'build'), { recursive: true });
  fs.writeFileSync(
    path.join(dir, 'package.json'),
    JSON.stringify({
      name: 'three',
      version: '0.186.0',
      type: 'module',
      files: ['build', 'src', 'examples/jsm'],
      exports: {
        '.': { import: './build/three.module.js', require: './build/three.cjs' },
        './addons/*': './examples/jsm/*',
        './examples/jsm/*': './examples/jsm/*',
        './src/*': './src/*',
      },
    }),
  );
  fs.writeFileSync(
    path.join(dir, 'src/core/Thing.js'),
    `export const VERSION = 1;
export class Thing {
  static create() { return new Thing(); }
  static get kind() { return 'thing'; }
  constructor(a, b) { this.a = a; this.b = b; }
  get value() { return this.a; }
  set value(v) { this.a = v; }
  clone() { return new Thing(this.a, this.b); }
  toJSON() { return { a: this.a }; }
  dispose() {}
}
export async function loadThing(url) { return url; }
`,
  );
  fs.writeFileSync(
    path.join(dir, 'examples/jsm/loaders/DemoLoader.js'),
    `export default class DemoLoader {
  register(cb) { return cb; }
}
const loader = new DemoLoader();
loader.register('EXT_demo');
addMethodChaining('demoNode', () => {});
`,
  );
  fs.writeFileSync(
    path.join(dir, 'build/three.module.js'),
    `export { Thing, VERSION, loadThing } from '../src/core/Thing.js';\n`,
  );
  fs.writeFileSync(
    path.join(dir, 'build/three.cjs'),
    `exports.Thing = function Thing() {};\nObject.defineProperty(exports, 'VERSION', { value: 1 });\n`,
  );
  return dir;
}

test('parseModuleSurface captures classes, getters/setters, statics, async functions, re-exports, and registrations', () => {
  const src = `
    export class Alpha extends Base {
      static helper() {}
      static get tag() { return 'a'; }
      static count = 1;
      constructor(x) { super(x); }
      get label() { return 'x'; }
      set label(v) {}
      toJSON() {}
      dispose() {}
    }
    export async function fetchAlpha() {}
    export { Foo as Bar } from './foo.js';
    export * from './all.js';
    loader.register('KHR_materials_demo');
  `;
  const surf = parseModuleSurface(src, 'src/Alpha.js');
  const alpha = surf.exports.find((e) => e.name === 'Alpha');
  assert.equal(alpha.kind, 'class');
  assert.equal(alpha.class_surface.super_class, 'Base');
  assert.deepEqual(alpha.class_surface.static_methods, ['helper']);
  assert.deepEqual(alpha.class_surface.static_getters, ['tag']);
  assert.deepEqual(alpha.class_surface.static_fields, ['count']);
  assert.deepEqual(alpha.class_surface.getters, ['label']);
  assert.deepEqual(alpha.class_surface.setters, ['label']);
  assert.equal(alpha.class_surface.has_to_json, true);
  assert.equal(alpha.class_surface.has_dispose, true);
  assert.equal(surf.exports.find((e) => e.name === 'fetchAlpha').return_contract, 'async-promise');
  assert.deepEqual(surf.reexports, [{ export_name: 'Bar', imported_name: 'Foo', from: './foo.js' }]);
  assert.deepEqual(surf.star_reexports, [{ from: './all.js', exported_as: null }]);
  assert.equal(surf.registrations.length, 1);
  assert.equal(surf.registrations[0].arg0, 'KHR_materials_demo');
});

test('generateSymbolCensus is deterministic byte-for-byte, tracks aliases & CJS, and detects drift', async () => {
  const dir = makeSyntheticPackage();
  const a = await generateSymbolCensus({ packageDir: dir, pinPath: null });
  const b = await generateSymbolCensus({ packageDir: dir, pinPath: null });
  assert.equal(JSON.stringify(a), JSON.stringify(b));

  assert.equal(a.counts.symbol_records_total, 4);
  assert.equal(a.counts.status_breakdown.unclassified, 4);
  assert.equal(a.counts.owner_route_breakdown.unresolved, 4);
  assert.deepEqual(a.root_bundles['build/three.cjs'].exports, ['Thing', 'VERSION']);

  const demo = a.records.find((r) => r.id === 'examples/jsm/loaders/DemoLoader.js#default');
  assert.ok(demo);
  assert.equal(demo.family_hint, 'model-geometry-loaders');
  assert.deepEqual(demo.host_prerequisites, ['network-or-file-input']);
  assert.equal(demo.portable_rendering, false);
  assert.deepEqual(demo.export_aliases, [
    'three/addons/loaders/DemoLoader.js',
    'three/examples/jsm/loaders/DemoLoader.js',
  ]);
  assert.equal(a.counts.registrations_detected, 2);

  // Inject a new export -> drift detector catches it.
  fs.appendFileSync(path.join(dir, 'src/core/Thing.js'), '\nexport const EXTRA = 42;\n');
  const c = await generateSymbolCensus({ packageDir: dir, pinPath: null });
  const diff = diffCensusIds(a, c);
  assert.deepEqual(diff.added, ['src/core/Thing.js#EXTRA']);
  assert.ok(diff.changed.includes('src/core/Thing.js#Thing'));
  assert.deepEqual(diff.removed, []);
});

test('generateSymbolCensus fails closed on syntax parse errors in core/addon modules', async () => {
  const dir = makeSyntheticPackage();
  fs.writeFileSync(path.join(dir, 'src/core/Broken.js'), 'export const = ;\n');
  await assert.rejects(
    () => generateSymbolCensus({ packageDir: dir, pinPath: null }),
    /CENSUS_PARSE_ERROR/,
  );
});
