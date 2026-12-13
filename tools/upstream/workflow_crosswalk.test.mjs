import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parseExampleHtml, extractEditorCommands } from './workflow_crosswalk.mjs';

test('parseExampleHtml extracts imported modules, named imports, and THREE classes', () => {
  const html = `<!doctype html><script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { MarchingCubes as MC } from 'three/addons/objects/MarchingCubes.js';
    const r = new THREE.WebGLRenderer();
    const c = new OrbitControls(null, r.domElement);
  </script>`;
  const p = parseExampleHtml(html, 'webgl_demo.html');
  assert.equal(p.example, 'webgl_demo');
  assert.deepEqual(p.modules, ['three', 'three/addons/controls/OrbitControls.js', 'three/addons/objects/MarchingCubes.js']);
  assert.ok(p.classes.includes('OrbitControls'));
  assert.ok(p.classes.includes('MarchingCubes'));
  assert.ok(p.classes.includes('WebGLRenderer'));
});

test('extractEditorCommands extracts synthetic Command subclasses', () => {
  const dir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_ed_cmd_'));
  fs.writeFileSync(path.join(dir, 'AddObjectCommand.js'), 'class AddObjectCommand extends Command {}\nexport { AddObjectCommand };\n');
  fs.writeFileSync(path.join(dir, 'SetColorCommand.js'), 'class SetColorCommand extends Command {}\nexport { SetColorCommand };\n');
  fs.writeFileSync(path.join(dir, 'Commands.js'), 'export {};\n');
  const cmds = extractEditorCommands(dir);
  assert.deepEqual(cmds.map(c => c.name), ['AddObjectCommand', 'SetColorCommand']);
});
