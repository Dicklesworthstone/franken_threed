#!/usr/bin/env node
/**
 * Examples, editor, Inspector, devtools & TSL-tool workflow inventory and
 * feature-family crosswalk for Three.js r186 (Bead F3D-01.7).
 *
 * Strictly inventory/crosswalk — NOT a compatibility pass claim.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { classifyRecord, FAMILIES } from './family_matrix.mjs';

export function parseExampleHtml(html, fileName) {
  const modules = new Set();
  const classes = new Set();

  for (const m of html.matchAll(/<script\b[^>]*type\s*=\s*['"]module['"][^>]*>([\s\S]*?)<\/script>/gi)) {
    const code = m[1];
    for (const im of code.matchAll(/(?:import|export)\s+([\s\S]*?)\s+from\s+['"]([^'"]+)['"]/g)) {
      const clause = im[1];
      const spec = im[2];
      modules.add(spec);
      const brace = clause.match(/\{([\s\S]*?)\}/);
      if (brace) {
        for (const item of brace[1].split(',')) {
          const clean = item.trim().split(/\s+as\s+/)[0]?.trim();
          if (clean && /^[A-Z_$][\w$]*$/.test(clean)) classes.add(clean);
        }
      }
      const def = clause.replace(/\{[\s\S]*?\}/g, '').replace(/\*\s+as\s+[\w$]+/g, '').replace(/,/g, '').trim();
      if (def && /^[A-Z_$][\w$]*$/.test(def)) classes.add(def);
    }
    for (const dim of code.matchAll(/import\s*\(\s*['"]([^'"]+)['"]\s*\)/g)) {
      modules.add(dim[1]);
    }
    for (const tm of code.matchAll(/\bTHREE\.([A-Z][\w]*)\b/g)) {
      classes.add(tm[1]);
    }
    for (const nm of code.matchAll(/\bnew\s+([A-Z][\w]*)\s*\(/g)) {
      if (!['Promise', 'Map', 'Set', 'WeakMap', 'WeakSet', 'URL', 'URLSearchParams', 'Array', 'Uint8Array', 'Uint16Array', 'Uint32Array', 'Int32Array', 'Float32Array', 'Float64Array', 'Error', 'Date', 'Image', 'Audio', 'Worker', 'Blob', 'FileReader', 'XMLHttpRequest', 'FormData', 'ResizeObserver', 'IntersectionObserver', 'CustomEvent', 'Event', 'TextEncoder', 'TextDecoder', 'DataView', 'ArrayBuffer', 'RegExp', 'Function', 'Object'].includes(nm[1])) {
        classes.add(nm[1]);
      }
    }
  }
  return {
    example: fileName.replace(/\.html$/, ''),
    modules: [...modules].sort(),
    classes: [...classes].sort(),
  };
}

export function extractEditorCommands(commandsDir) {
  if (!fs.existsSync(commandsDir)) return [];
  const out = [];
  for (const file of fs.readdirSync(commandsDir).filter(f => f.endsWith('.js')).sort()) {
    const code = fs.readFileSync(path.join(commandsDir, file), 'utf8');
    const cls = code.match(/class\s+(\w+Command)\s+extends\s+(\w+)/);
    if (cls) {
      out.push({ name: cls[1], super_class: cls[2], file: `editor/js/commands/${file}` });
    }
  }
  return out;
}

function listJsFiles(dir, rootDir, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === '.DS_Store') continue;
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) listJsFiles(full, rootDir, out);
    else if (ent.isFile() && /\.(?:m?js|html)$/.test(ent.name)) {
      out.push(path.relative(rootDir, full).split(path.sep).join('/'));
    }
  }
  return out.sort();
}

export function buildWorkflowCrosswalk({ upstreamDir, familyMatrix }) {
  const symbolToFamilies = new Map();
  const pathToFamily = new Map();
  for (const a of familyMatrix.record_assignments) {
    pathToFamily.set(a.source_path, a.family);
    let set = symbolToFamilies.get(a.symbol);
    if (!set) symbolToFamilies.set(a.symbol, set = new Set());
    set.add(a.family);
  }

  // 1. Examples index (examples/files.json)
  const filesJsonPath = path.join(upstreamDir, 'examples/files.json');
  const filesIndex = JSON.parse(fs.readFileSync(filesJsonPath, 'utf8'));
  const indexedEntries = [];
  const indexedSet = new Set();
  for (const [category, list] of Object.entries(filesIndex)) {
    for (const id of list) {
      indexedEntries.push({ id, category });
      indexedSet.add(id);
    }
  }

  const examplesDir = path.join(upstreamDir, 'examples');
  const diskHtmlIds = fs.readdirSync(examplesDir)
    .filter(f => f.endsWith('.html') && f !== 'index.html')
    .map(f => f.slice(0, -5))
    .sort();
  const diskSet = new Set(diskHtmlIds);
  const missingFromDisk = [...indexedSet].filter(id => !diskSet.has(id)).sort();
  const unindexedOnDisk = diskHtmlIds.filter(id => !indexedSet.has(id)).sort();

  const familyExamples = new Map(FAMILIES.map(f => [f.id, new Set()]));
  const examples = [];
  const parseFailures = [];

  for (const id of [...new Set([...indexedSet, ...diskHtmlIds])].sort()) {
    const htmlPath = path.join(examplesDir, `${id}.html`);
    if (!fs.existsSync(htmlPath)) continue;
    try {
      const html = fs.readFileSync(htmlPath, 'utf8');
      const parsed = parseExampleHtml(html, `${id}.html`);
      const fams = new Set();
      for (const mod of parsed.modules) {
        let rel = null;
        if (mod.startsWith('three/addons/')) rel = 'examples/jsm/' + mod.slice('three/addons/'.length);
        else if (mod.startsWith('three/examples/jsm/')) rel = 'examples/jsm/' + mod.slice('three/examples/jsm/'.length);
        else if (mod === 'three/webgpu') fams.add('modern-renderer-backends');
        else if (mod === 'three/tsl') fams.add('tsl-nodes-compute');
        else if (mod === 'three') fams.add('package-module-apis');
        if (rel) {
          const hit = pathToFamily.get(rel) ?? classifyRecord({ source_path: rel, symbol: '' }).family;
          if (hit && hit !== 'unmapped') fams.add(hit);
        }
      }
      for (const cls of parsed.classes) {
        const set = symbolToFamilies.get(cls);
        if (set) for (const f of set) fams.add(f);
      }
      const famList = [...fams].sort();
      for (const f of famList) familyExamples.get(f)?.add(id);
      examples.push({
        example: id,
        in_files_json: indexedSet.has(id),
        categories: indexedEntries.filter(e => e.id === id).map(e => e.category),
        module_count: parsed.modules.length,
        class_count: parsed.classes.length,
        modules: parsed.modules,
        classes: parsed.classes,
        families: famList,
      });
    } catch (err) {
      parseFailures.push({ example: id, error: String(err?.message ?? err) });
    }
  }

  // 2. Editor workflows (Plan §5.14: import/edit/undo-redo/serialize/script/player/export/publish/XR/renderer)
  const editorCommands = extractEditorCommands(path.join(upstreamDir, 'editor/js/commands'));
  const editorFiles = listJsFiles(path.join(upstreamDir, 'editor/js'), upstreamDir);
  const editorWorkflows = [
    { tool: 'editor', workflow: 'core-state-and-signals', code_paths: ['editor/js/Editor.js', 'editor/js/Selector.js', 'editor/js/Config.js'], notes: 'Central scene/camera/selection/signal state.' },
    { tool: 'editor', workflow: 'import-and-loading', code_paths: ['editor/js/Loader.js', 'editor/js/LoaderUtils.js', 'editor/js/GLTFImportDialog.js', 'editor/js/Menubar.File.js'], notes: 'Drag/drop and File->Import across model/texture loaders.' },
    { tool: 'editor', workflow: 'edit-and-inspector-sidebars', code_paths: ['editor/js/Menubar.Add.js', 'editor/js/Menubar.Edit.js', 'editor/js/Viewport.js', 'editor/js/Viewport.Controls.js', 'editor/js/Toolbar.js', 'editor/js/Sidebar.js'], notes: 'TransformControls/EditorControls gizmos and property sidebars.' },
    { tool: 'editor', workflow: 'undo-redo-history', code_paths: ['editor/js/Command.js', 'editor/js/History.js', 'editor/js/Sidebar.Settings.History.js'], command_count: editorCommands.length, notes: `${editorCommands.length} Command subclasses under editor/js/commands/.` },
    { tool: 'editor', workflow: 'serialize-and-persistence', code_paths: ['editor/js/Storage.js', 'editor/js/Editor.js'], notes: 'IndexedDB persistence + toJSON/fromJSON scene state.' },
    { tool: 'editor', workflow: 'authored-script-execution', code_paths: ['editor/js/Script.js', 'editor/js/Sidebar.Script.js', 'editor/js/Player.js'], notes: 'Source application dynamic script execution (Function/eval host contract retained per Plan §5.14; not sanitized away).' },
    { tool: 'editor', workflow: 'animation-playback', code_paths: ['editor/js/Animation.js', 'editor/js/AnimationResizer.js'], notes: 'Timeline & AnimationMixer editing.' },
    { tool: 'editor', workflow: 'player-preview', code_paths: ['editor/js/Player.js', 'editor/js/Sidebar.Project.App.js'], notes: 'Embedded live app preview runtime.' },
    { tool: 'editor', workflow: 'export-and-publish', code_paths: ['editor/js/Menubar.File.js', 'editor/js/Sidebar.Project.App.js', 'editor/js/Menubar.Render.js'], notes: 'GLTF/GLB/USDZ/OBJ/STL/PLY/DRC export and zipped standalone app publish.' },
    { tool: 'editor', workflow: 'xr-session-entry', code_paths: ['editor/js/Viewport.XR.js'], host_prerequisites: ['secure-context', 'webxr-device'], notes: 'WebXR viewport entry.' },
    { tool: 'editor', workflow: 'renderer-selection-and-pathtracer', code_paths: ['editor/js/Sidebar.Project.Renderer.js', 'editor/js/Viewport.Pathtracer.js', 'editor/js/Viewport.Info.js'], notes: 'Live renderer/toneMapping/shadow reconfiguration and pathtracer preview.' },
  ].map(w => ({ ...w, verified_present: w.code_paths.every(p => fs.existsSync(path.join(upstreamDir, p))) }));

  // 3. Inspector / devtools / TSL tooling / manual examples
  const inspectorFiles = listJsFiles(path.join(upstreamDir, 'examples/jsm/inspector'), upstreamDir);
  const transpilerFiles = listJsFiles(path.join(upstreamDir, 'examples/jsm/transpiler'), upstreamDir);
  const tslToolFiles = listJsFiles(path.join(upstreamDir, 'tsl'), upstreamDir);
  const manualExamplesDir = path.join(upstreamDir, 'manual/examples');
  const manualExamples = fs.existsSync(manualExamplesDir)
    ? fs.readdirSync(manualExamplesDir).filter(f => f.endsWith('.html')).sort()
    : [];

  // 4. Crosswalk by family
  const familyCrosswalk = FAMILIES.map(f => {
    const exList = [...(familyExamples.get(f.id) ?? [])].sort();
    const row = familyMatrix.families.find(r => r.id === f.id);
    return {
      family: f.id,
      symbol_count: row?.symbol_record_count ?? 0,
      upstream_unit_tested_records: row?.upstream_unit_tested_records ?? 0,
      example_count: exList.length,
      sample_examples: exList.slice(0, 10),
      covered_by_examples: exList.length > 0,
    };
  });
  const uncoveredFamilies = familyCrosswalk.filter(f => !f.covered_by_examples).map(f => f.family);

  return {
    schema_version: '1.0.0',
    notice: 'Inventory and crosswalk of pinned Three.js r186 examples, editor workflows, Inspector, transpiler, TSL tools, and manual examples (Bead F3D-01.7). Inventory count only — NOT a compatibility claim.',
    upstream: familyMatrix.upstream,
    counts: {
      examples_files_json_entries: indexedEntries.length,
      examples_files_json_unique: indexedSet.size,
      examples_html_on_disk: diskHtmlIds.length,
      examples_missing_from_disk: missingFromDisk.length,
      examples_unindexed_on_disk: unindexedOnDisk.length,
      examples_parsed: examples.length,
      parse_failures: parseFailures.length,
      editor_files_count: editorFiles.length,
      editor_commands_count: editorCommands.length,
      editor_workflows_count: editorWorkflows.length,
      editor_workflows_missing_files: editorWorkflows.filter(w => !w.verified_present).length,
      inspector_files_count: inspectorFiles.length,
      transpiler_files_count: transpilerFiles.length,
      tsl_tool_files_count: tslToolFiles.length,
      manual_examples_html_count: manualExamples.length,
      families_total: FAMILIES.length,
      families_with_examples: familyCrosswalk.filter(f => f.covered_by_examples).length,
      families_without_examples: uncoveredFamilies.length,
    },
    missing_from_disk: missingFromDisk,
    unindexed_on_disk: unindexedOnDisk,
    uncovered_families: uncoveredFamilies,
    parse_failures: parseFailures,
    family_crosswalk: familyCrosswalk,
    editor: {
      workflows: editorWorkflows,
      commands: editorCommands,
    },
    tooling: {
      inspector_files: inspectorFiles,
      transpiler_files: transpilerFiles,
      tsl_tool_files: tslToolFiles,
      manual_examples_count: manualExamples.length,
    },
    examples,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const upstreamDir = path.join(repoRoot, 'upstream/three.js');
  const familyMatrix = JSON.parse(fs.readFileSync(path.join(repoRoot, 'compatibility/family-matrix-r186.json'), 'utf8'));
  const outPath = path.join(repoRoot, 'compatibility/workflow-crosswalk-r186.json');
  const summaryPath = path.join(repoRoot, 'evidence/01.7/crosswalk-summary.json');
  const checkDrift = process.argv.includes('--check-drift');

  const crosswalk = buildWorkflowCrosswalk({ upstreamDir, familyMatrix });
  const text = JSON.stringify(crosswalk, null, 2) + '\n';
  if (crosswalk.parse_failures.length > 0 || crosswalk.counts.editor_workflows_missing_files > 0) {
    console.error('Errors:', { parse_failures: crosswalk.parse_failures, missing_editor: crosswalk.editor.workflows.filter(w => !w.verified_present) });
    process.exit(2);
  }
  if (checkDrift) {
    const prev = fs.existsSync(outPath) ? fs.readFileSync(outPath, 'utf8') : '';
    if (prev !== text) { console.error('Drift in compatibility/workflow-crosswalk-r186.json'); process.exit(1); }
    console.log('OK: compatibility/workflow-crosswalk-r186.json matches pinned r186.');
    process.exit(0);
  }
  fs.mkdirSync(path.dirname(summaryPath), { recursive: true });
  fs.writeFileSync(outPath, text);
  fs.writeFileSync(summaryPath, JSON.stringify({
    schema_version: crosswalk.schema_version,
    upstream: crosswalk.upstream,
    counts: crosswalk.counts,
    uncovered_families: crosswalk.uncovered_families,
    unindexed_on_disk: crosswalk.unindexed_on_disk,
    family_crosswalk: crosswalk.family_crosswalk,
    editor_workflows: crosswalk.editor.workflows,
  }, null, 2) + '\n');
  console.log(JSON.stringify(crosswalk.counts, null, 2));
}
