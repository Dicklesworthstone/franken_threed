import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { buildUpstreamTestInventory } from './test_inventory.mjs';

test('inventory fixture classifies lanes, todo/skip, assertions, and src-level imports', () => {
  const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_test_inv_'));
  fs.mkdirSync(path.join(root, 'src/math'), { recursive: true });
  fs.mkdirSync(path.join(root, 'src/renderers/webgl'), { recursive: true });
  fs.mkdirSync(path.join(root, 'test/unit/src/math'), { recursive: true });
  fs.mkdirSync(path.join(root, 'test/unit/addons/utils'), { recursive: true });
  fs.mkdirSync(path.join(root, 'test/e2e'), { recursive: true });
  fs.mkdirSync(path.join(root, 'test/treeshake'), { recursive: true });
  fs.mkdirSync(path.join(root, 'examples/screenshots'), { recursive: true });

  fs.writeFileSync(path.join(root, 'src/math/Vec.js'), 'export class Vec {}\n');
  fs.writeFileSync(path.join(root, 'src/renderers/webgl/WebGLRenderLists.js'), 'export class WebGLRenderLists {}\n');
  fs.writeFileSync(path.join(root, 'package.json'), JSON.stringify({ scripts: { 'test-unit': 'node test/unit/puppeteer.unit.js' } }));
  fs.writeFileSync(path.join(root, 'test/unit/three.source.unit.js'), "import './src/math/Vec.tests.js';\n");
  fs.writeFileSync(path.join(root, 'test/unit/three.addons.unit.js'), '');
  fs.writeFileSync(path.join(root, 'test/unit/src/math/Vec.tests.js'), `
    import { Vec } from '../../../../src/math/Vec.js';
    import { WebGLRenderLists } from '../../../../src/renderers/webgl/WebGLRenderLists.js';
    QUnit.module('Maths', () => {
      QUnit.test('adds', (assert) => { assert.ok(Vec); assert.strictEqual(1, 1); });
      QUnit.test('lists', (assert) => { assert.ok(WebGLRenderLists); });
      QUnit.todo('pending', (assert) => { assert.ok(false); });
      QUnit.skip('skipped', (assert) => { assert.ok(true); });
    });
  `);
  fs.writeFileSync(path.join(root, 'test/unit/addons/utils/Orphan.tests.js'), 'QUnit.test("orphan", (a) => {});\n');
  fs.writeFileSync(path.join(root, 'test/rollup.treeshake.config.js'), "export default [{ input: 'test/treeshake/index.js' }];\n");
  fs.writeFileSync(path.join(root, 'test/treeshake/index.js'), 'export {};\n');
  fs.writeFileSync(path.join(root, 'examples/webgl_a.html'), '<html></html>');
  fs.writeFileSync(path.join(root, 'examples/webgpu_b.html'), '<html></html>');
  fs.writeFileSync(path.join(root, 'examples/screenshots/webgl_a.jpg'), 'x');
  fs.writeFileSync(path.join(root, 'test/e2e/puppeteer.js'), `
    const exceptionList = [
      // Webcam
      'webgpu_b', // needs camera
    ];
    const pixelThreshold = 0.1;
    const maxDifferentPixels = 0.1;
    const width = 400;
    const height = 250;
    const viewScale = 2;
    const flags = ['--enable-unsafe-webgpu'];
    const env = { VK_DRIVER_FILES: '/usr/share/vulkan/icd.d/lvp_icd.x86_64.json' };
  `);

  const manifest = {
    upstream: { package_version: '0.186.0', source_commit: 'test' },
    modules: [
      { source_path: 'src/math/Vec.js' },
      { source_path: 'src/renderers/webgl/WebGLRenderLists.js' },
      { source_path: 'src/math/Untested.js' },
    ],
    records: [
      { id: 'src/math/Vec.js#Vec', symbol: 'Vec', kind: 'class', source_path: 'src/math/Vec.js', family_hint: 'math' },
      { id: 'src/renderers/webgl/WebGLRenderLists.js#WebGLRenderLists', symbol: 'WebGLRenderLists', kind: 'class', source_path: 'src/renderers/webgl/WebGLRenderLists.js', family_hint: 'webgl' },
      { id: 'src/math/Untested.js#Untested', symbol: 'Untested', kind: 'class', source_path: 'src/math/Untested.js', family_hint: 'math' },
    ],
  };

  const { inventory, untestedSymbols } = buildUpstreamTestInventory({ upstreamDir: root, manifest });
  assert.equal(inventory.counts.unit_core.modules, 1);
  assert.equal(inventory.counts.unit_core.active_tests, 2);
  assert.equal(inventory.counts.unit_core.todo_tests, 1);
  assert.equal(inventory.counts.unit_core.skip_tests, 1);
  assert.equal(inventory.counts.unit_core.est_assertions, 5);
  assert.deepEqual(inventory.why_package_redirection_is_insufficient.all_src_level_imports, [
    'src/math/Vec.js',
    'src/renderers/webgl/WebGLRenderLists.js',
  ]);
  assert.deepEqual(inventory.unused_files, ['test/unit/addons/utils/Orphan.tests.js']);
  assert.equal(inventory.counts.unresolved_imports_count, 0);
  assert.equal(inventory.counts.manifest_symbols_with_upstream_unit_test_ref, 2);
  assert.deepEqual(untestedSymbols.map(s => s.symbol), ['Untested']);
  assert.equal(inventory.e2e.counts.e2e_included_count, 1);
  assert.equal(inventory.e2e.counts.e2e_excluded_present_count, 1);
  assert.equal(inventory.e2e.exceptions[0].section_reason, 'Webcam');
  assert.equal(inventory.e2e.exceptions[0].inline_note, 'needs camera');
  assert.equal(inventory.e2e.thresholds.max_different_pixels_percent, 0.1);
});

test('unresolved src-level import is reported cleanly', () => {
  const root = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_test_inv_miss_'));
  fs.mkdirSync(path.join(root, 'test/unit/src'), { recursive: true });
  fs.writeFileSync(path.join(root, 'test/unit/three.source.unit.js'), "import './src/Bad.tests.js';\n");
  fs.writeFileSync(path.join(root, 'test/unit/three.addons.unit.js'), '');
  fs.writeFileSync(path.join(root, 'test/unit/src/Bad.tests.js'), "import { X } from '../../../src/DoesNotExist.js';\n");
  const { inventory } = buildUpstreamTestInventory({ upstreamDir: root, manifest: { modules: [], records: [] } });
  assert.equal(inventory.unresolved_imports.length, 1);
  assert.equal(inventory.unresolved_imports[0].reason, 'missing-on-disk');
});
