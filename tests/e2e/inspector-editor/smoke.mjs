#!/usr/bin/env node
/**
 * Real-browser E2E smoke test for Three.js r186 Inspector, __THREE_DEVTOOLS__
 * hook preservation, and upstream Editor workflow (load/add -> edit material ->
 * undo -> redo -> JSON export) through the FrankenThreeD compatibility facade
 * (Plan §5.7, §5.14; Bead F3D-21a.3 / ff1.3).
 *
 * Ownership note: Inspector and Editor execute through retained JS / facade
 * compatibility routes — never claimed as Rust rewrites or acceleration.
 *
 * Usage: node tests/e2e/inspector-editor/smoke.mjs [chrome|safari]
 */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  generateRoutedThreeRootSource,
  generateRoutedTslSource,
  generateRoutedWebGPUSource,
} from '../../../tools/compat-facade/dev_server.mjs';
import {findChromeBinary} from '../webgpu_renderer/chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function makeEditorInspectorHtml(mode) {
  const isFacade = mode === 'facade';
  const imap = isFacade
    ? {
        imports: {
          'three': '/__facade__/three.js',
          'three/webgpu': '/__facade__/webgpu.js',
          'three/tsl': '/__facade__/tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      }
    : {
        imports: {
          'three': '/upstream/three.js/build/three.module.js',
          'three/webgpu': '/upstream/three.js/build/three.webgpu.js',
          'three/tsl': '/upstream/three.js/build/three.tsl.js',
          'three/addons/': '/upstream/three.js/examples/jsm/',
        },
      };
  return `<!doctype html><html><body style="margin:0">
<script>
const post = payload => fetch('/result?tag=' + ${JSON.stringify(mode)}, {method: 'POST', body: JSON.stringify(payload)}).catch(() => {});
window.addEventListener('error', e => post({ok: false, error: 'window.error: ' + (e.message || e.error)}));
window.addEventListener('unhandledrejection', e => post({ok: false, error: 'unhandledrejection: ' + String(e.reason?.stack ?? e.reason)}));
// Real __THREE_DEVTOOLS__ EventTarget hook contract preserved across routed build.
const dtEvents = [];
const dtTarget = new EventTarget();
dtTarget.addEventListener('register', e => dtEvents.push({type: 'register', revision: e.detail?.revision ?? null}));
dtTarget.addEventListener('observe', e => dtEvents.push({type: 'observe', kind: e.detail?.type ?? e.detail?.constructor?.name ?? 'object'}));
window.__THREE_DEVTOOLS__ = dtTarget;
window.__f3dDtEvents = dtEvents;
</script>
<script src="/upstream/three.js/editor/js/libs/signals.min.js"></script>
<script type="importmap">${JSON.stringify(imap)}</script>
<script type="module">
try {
  const THREE = await import('three');
  const THREE_GPU = await import('three/webgpu');
  const { Inspector } = await import('three/addons/inspector/Inspector.js');
  const { Editor } = await import('/upstream/three.js/editor/js/Editor.js');
  const { AddObjectCommand } = await import('/upstream/three.js/editor/js/commands/AddObjectCommand.js');
  const { SetMaterialColorCommand } = await import('/upstream/three.js/editor/js/commands/SetMaterialColorCommand.js');
  const { SetValueCommand } = await import('/upstream/three.js/editor/js/commands/SetValueCommand.js');

  const steps = [];

  // 1. Devtools hook check
  window.__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent('register', {detail: {revision: THREE.REVISION}}));
  steps.push({step: 'devtools-register', revision: THREE.REVISION});

  // 2. Upstream Editor workflow: init -> load project JSON -> add mesh -> edit material color -> rename -> undo -> redo -> export JSON
  const editor = new Editor();
  const baseProject = {
    metadata: {},
    project: {shadows: true, shadowType: 1, toneMapping: 0, toneMappingExposure: 1},
    camera: new THREE.PerspectiveCamera(50, 1, 0.1, 100).toJSON(),
    scene: new THREE.Scene().toJSON(),
    scripts: {},
    history: {undos: [], redos: []},
    environment: null,
  };
  await editor.fromJSON(baseProject);
  steps.push({step: 'editor-load-project', children: editor.scene.children.length});

  const geo = new THREE.BoxGeometry(1, 1, 1);
  const mat = new THREE.MeshStandardMaterial({color: 0x336699, roughness: 0.4});
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = 'HeroBox';
  mesh.uuid = '11111111-1111-4111-8111-111111111111';
  geo.uuid = '22222222-2222-4222-8222-222222222222';
  mat.uuid = '33333333-3333-4333-8333-333333333333';
  editor.scene.uuid = '44444444-4444-4444-8444-444444444444';
  editor.camera.uuid = '55555555-5555-4555-8555-555555555555';

  editor.execute(new AddObjectCommand(editor, mesh));
  window.__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent('observe', {detail: editor.scene}));
  const colorInitial = mesh.material.color.getHex();
  steps.push({step: 'editor-add-mesh', count: editor.scene.children.length, color: colorInitial});

  editor.execute(new SetMaterialColorCommand(editor, mesh, 'color', 0xff4422, -1));
  const colorEdited = mesh.material.color.getHex();
  editor.execute(new SetValueCommand(editor, mesh, 'name', 'EditedBox'));
  const nameEdited = mesh.name;
  steps.push({step: 'editor-edit-material-and-name', color: colorEdited, name: nameEdited});

  editor.undo(); // undo rename
  editor.undo(); // undo color
  const afterUndo = {name: mesh.name, color: mesh.material.color.getHex()};
  steps.push({step: 'editor-undo-twice', ...afterUndo});

  editor.redo(); // redo color
  const afterRedo = {name: mesh.name, color: mesh.material.color.getHex()};
  steps.push({step: 'editor-redo-color', ...afterRedo});

  const exported = editor.scene.toJSON();
  const exportedMatColor = exported.materials?.[0]?.color ?? null;
  const exportedObjName = exported.object?.children?.[0]?.name ?? null;
  steps.push({step: 'editor-export', exportedMatColor, exportedObjName, geometryCount: exported.geometries?.length ?? 0});

  // 3. H1-style WebGPURenderer + pinned Inspector attachment & panel population
  const hasGpu = Boolean(navigator.gpu && await navigator.gpu.requestAdapter());
  const renderer = new THREE_GPU.WebGPURenderer({antialias: false, forceWebGL: !hasGpu});
  renderer.setSize(160, 120);
  const inspector = new Inspector();
  renderer.inspector = inspector;
  document.body.appendChild(renderer.domElement);
  await renderer.init();
  const api = {webgpu: hasGpu, renderBundle: true, count: 64, dynamic: false};
  const gui = inspector.createParameters('Settings');
  gui.add(api, 'webgpu');
  gui.add(api, 'renderBundle');
  gui.add(api, 'count', 16, 256, 16);
  gui.add(api, 'dynamic');

  const h1Scene = new THREE_GPU.Scene();
  h1Scene.background = new THREE_GPU.Color(0xc1c1c1);
  h1Scene.add(new THREE_GPU.Mesh(new THREE_GPU.BoxGeometry(1, 1, 1), new THREE_GPU.MeshBasicMaterial({color: 0x2288ff})));
  const h1Cam = new THREE_GPU.PerspectiveCamera(45, 160 / 120, 0.1, 50);
  h1Cam.position.z = 4;
  renderer.render(h1Scene, h1Cam);
  renderer.render(h1Scene, h1Cam);

  const infoCalls = renderer.info?.render?.calls ?? 0;
  const infoTriangles = renderer.info?.render?.triangles ?? 0;
  const publicF3dKeys = [
    ...Object.keys(renderer).filter(k => k.startsWith('__f3d')),
    ...Object.keys(renderer.info || {}).filter(k => k.startsWith('__f3d')),
    ...Object.keys(editor).filter(k => k.startsWith('__f3d')),
  ];
  const inspectorDomMounted = Boolean(inspector.domElement && document.body.contains(inspector.domElement));
  const routerDecisions = window.__f3d_router__ ? window.__f3d_router__.getDecisions().map(d => ({route: d.route, span: d.sourceSpan, group: d.groupId})) : [];
  steps.push({step: 'h1-inspector-attach', hasGpu, inspectorDomMounted, infoCalls, infoTriangles, publicF3dKeys: publicF3dKeys.length});

  renderer.dispose();

  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({
      ok: true,
      mode: ${JSON.stringify(mode)},
      userAgent: navigator.userAgent,
      revision: THREE.REVISION,
      sharedCore: THREE.Vector3 === THREE_GPU.Vector3 && THREE.Object3D === THREE_GPU.Object3D,
      devtoolsEvents: window.__f3dDtEvents,
      editorState: {colorInitial, colorEdited, nameEdited, afterUndo, afterRedo, exportedMatColor, exportedObjName, exportedJson: JSON.stringify(exported)},
      inspectorState: {hasGpu, inspectorDomMounted, infoCalls, infoTriangles, publicF3dKeys, routerDecisions},
      steps,
    }),
  });
} catch (err) {
  await fetch('/result?tag=' + ${JSON.stringify(mode)}, {
    method: 'POST',
    body: JSON.stringify({ok: false, mode: ${JSON.stringify(mode)}, error: String(err?.stack ?? err)}),
  });
}
</script></body></html>`;
}

async function runBrowser(browser, url, waitResult) {
  let proc = null;
  if (browser === 'chrome') {
    const prof = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'f3d_ed_chrome_'));
    proc = spawn(findChromeBinary(), [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      '--enable-unsafe-webgpu', `--user-data-dir=${prof}`, url,
    ], {stdio: 'ignore'});
  } else {
    proc = spawn('open', ['-a', 'Safari', url], {stdio: 'ignore'});
  }
  try {
    return await Promise.race([
      waitResult,
      new Promise((_, rej) => { const t = setTimeout(() => rej(new Error(`Timeout waiting for ${browser}`)), 45000); t.unref(); }),
    ]);
  } finally {
    if (browser === 'chrome' && proc && proc.exitCode === null) {
      proc.kill('SIGTERM');
      const t = setTimeout(() => { if (proc.exitCode === null) proc.kill('SIGKILL'); }, 1000);
      t.unref();
    }
    proc?.unref?.();
  }
}

export async function runInspectorEditorSmoke(browser = 'chrome') {
  assert.ok(['chrome', 'safari'].includes(browser));
  const waiters = new Map();
  const threeRootSrc = generateRoutedThreeRootSource();
  const webgpuSrc = generateRoutedWebGPUSource();
  const tslSrc = generateRoutedTslSource();
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const p = decodeURIComponent(u.pathname);
    if (req.method === 'POST' && p === '/result') {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        try {
          const parsed = JSON.parse(body);
          res.writeHead(200); res.end('ok');
          waiters.get(u.searchParams.get('tag'))?.(parsed);
        } catch {
          res.writeHead(400); res.end('bad json');
        }
      });
      return;
    }
    if (p === '/upstream') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeEditorInspectorHtml('upstream')); return; }
    if (p === '/facade') { res.writeHead(200, {'content-type': MIME['.html']}); res.end(makeEditorInspectorHtml('facade')); return; }
    if (p === '/__facade__/three.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(threeRootSrc); return; }
    if (p === '/__facade__/webgpu.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(webgpuSrc); return; }
    if (p === '/__facade__/tsl.js') { res.writeHead(200, {'content-type': MIME['.js']}); res.end(tslSrc); return; }
    const abs = path.resolve(REPO_ROOT, p.replace(/^\/+/, ''));
    if (!abs.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(abs) || !fs.statSync(abs).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, {'content-type': MIME[path.extname(abs)] ?? 'application/octet-stream'});
    fs.createReadStream(abs).pipe(res);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const awaitTag = t => new Promise(r => waiters.set(t, r));
  try {
    const up = await runBrowser(browser, `${base}/upstream`, awaitTag('upstream'));
    assert.equal(up.ok, true, `upstream failed: ${up.error}`);
    const fac = await runBrowser(browser, `${base}/facade`, awaitTag('facade'));
    assert.equal(fac.ok, true, `facade failed: ${fac.error}`);

    assert.equal(fac.revision, '186');
    assert.equal(fac.sharedCore, true);
    assert.deepEqual(fac.devtoolsEvents, up.devtoolsEvents);
    assert.ok(fac.devtoolsEvents.length >= 2, `Expected >=2 devtools events, got ${fac.devtoolsEvents.length}`);
    assert.equal(fac.editorState.colorInitial, 0x336699);
    assert.equal(fac.editorState.colorEdited, 0xff4422);
    assert.equal(fac.editorState.nameEdited, 'EditedBox');
    assert.deepEqual(fac.editorState.afterUndo, {name: 'HeroBox', color: 0x336699});
    assert.deepEqual(fac.editorState.afterRedo, {name: 'HeroBox', color: 0xff4422});
    assert.equal(fac.editorState.exportedJson, up.editorState.exportedJson, 'Exported editor scene JSON must match upstream byte-for-byte');
    assert.equal(fac.inspectorState.inspectorDomMounted, true);
    assert.equal(fac.inspectorState.infoCalls, up.inspectorState.infoCalls);
    assert.equal(fac.inspectorState.infoTriangles, up.inspectorState.infoTriangles);
    assert.ok(fac.inspectorState.infoTriangles > 0, `Expected non-zero triangles: ${JSON.stringify(fac.inspectorState)}`);
    assert.deepEqual(fac.inspectorState.publicF3dKeys, [], 'F3D telemetry must never leak onto public renderer/editor keys');
    assert.equal(fac.inspectorState.routerDecisions.length, 1);

    const summary = {
      schema_version: '1.0.0',
      recorded_at: new Date().toISOString(),
      bead: 'f3d-21a-early-host-tool-integrations-ff1.3',
      browser,
      user_agent: fac.userAgent,
      owner: 'retained-js-facade',
      attestation: 'Inspector, devtools hook, and Editor run through retained JS compatibility facade (never claimed as Rust rewrite or acceleration).',
      revision: fac.revision,
      shared_core: fac.sharedCore,
      devtools_events: fac.devtoolsEvents,
      editor_export_byte_identical: true,
      editor_workflow: {
        colorInitial: fac.editorState.colorInitial,
        colorEdited: fac.editorState.colorEdited,
        nameEdited: fac.editorState.nameEdited,
        afterUndo: fac.editorState.afterUndo,
        afterRedo: fac.editorState.afterRedo,
        exportedMatColor: fac.editorState.exportedMatColor,
        exportedObjName: fac.editorState.exportedObjName,
      },
      inspector: fac.inspectorState,
      steps: fac.steps,
      passed: true,
    };
    const outDir = path.join(REPO_ROOT, 'evidence/21a.3');
    fs.mkdirSync(outDir, {recursive: true});
    fs.writeFileSync(path.join(outDir, `inspector_editor_${browser}.json`), JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify({
      browser,
      passed: true,
      editor_export_byte_identical: true,
      inspectorDomMounted: fac.inspectorState.inspectorDomMounted,
      infoCalls: fac.inspectorState.infoCalls,
      infoTriangles: fac.inspectorState.infoTriangles,
      routerRoute: fac.inspectorState.routerDecisions[0].route,
      publicF3dKeys: fac.inspectorState.publicF3dKeys.length,
    }, null, 2));
    return summary;
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const browser = process.argv[2] ?? 'chrome';
  await runInspectorEditorSmoke(browser);
}
