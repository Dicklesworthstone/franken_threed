#!/usr/bin/env node
/**
 * Generates and validates frozen Benchmark Corpus Manifest v1:
 *   - `benchmarks/headline.toml` (H1–H8, Plan §15.2)
 *   - `benchmarks/fidelity.toml` (fidelity & control cases, Plan §15.4)
 *
 * Extracts static closure metadata directly from the pinned Three.js r186
 * HTML sources using Acorn (imports, asset path literals, GUI controls,
 * URL query parameter branches, reload calls, git blob SHA1).
 */
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');

const HEADLINE_CASES = [
  {
    id: 'H1',
    name: 'webgpu_performance_renderbundle',
    entry: 'upstream/three.js/examples/webgpu_performance_renderbundle.html',
    default_backend: 'webgpu',
    backend_modes: ['webgpu', 'webgl-fallback-via-url-param'],
    scored_mode: 'webgpu-dynamic',
    hypothesized_bottleneck: 'CPU per-object updates/traversal vs BundleGroup static/dynamic submission',
    default_params: 'count=4000, static=true (upstream default)',
    stress_params: 'count=4000, dynamic=true; count=8000, dynamic=true',
    observation_contract: 'pixels + object transforms + OrbitControls camera + backend reload state + GUI controls',
  },
  {
    id: 'H2',
    name: 'webgl_marchingcubes',
    entry: 'upstream/three.js/examples/webgl_marchingcubes.html',
    default_backend: 'webgl',
    backend_modes: ['webgl'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'CPU procedural marching-cubes field/polygonization + dynamic attribute upload + 4 legacy ShaderMaterial variants',
    default_params: 'resolution=28, numBlobs=10, material=shiny',
    stress_params: 'resolution=40, numBlobs=16; all material/control branches swept in equivalence lane',
    observation_contract: 'pixels + vertex/normal/color/uv attributes + post-update read/export + OrbitControls + all material variants',
  },
  {
    id: 'H3',
    name: 'webgl_animation_multiple',
    entry: 'upstream/three.js/examples/webgl_animation_multiple.html',
    default_backend: 'webgl',
    backend_modes: ['webgl'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Multiple AnimationMixer evaluations, skeleton hierarchies, shadow + skinned draws',
    default_params: 'upstream default cloned Soldier models',
    stress_params: 'shared harness instance multiplier applied identically to reference & candidate',
    observation_contract: 'pixels + AnimationMixer time/weights + bone world matrices',
  },
  {
    id: 'H4',
    name: 'webgl_shadowmap_performance',
    entry: 'upstream/three.js/examples/webgl_shadowmap_performance.html',
    default_backend: 'webgl',
    backend_modes: ['webgl'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Repeated scene + directional shadow-map pass traversal and draw submission across many objects',
    default_params: 'upstream default shadow map & morphing objects',
    stress_params: 'upstream default + deterministic scripted FirstPersonControls flythrough',
    observation_contract: 'pixels + shadow map depth parity + morph state + camera',
  },
  {
    id: 'H5',
    name: 'webgl_instancing_dynamic',
    entry: 'upstream/three.js/examples/webgl_instancing_dynamic.html',
    default_backend: 'webgl',
    backend_modes: ['webgl'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Dynamic per-frame CPU matrix compose for instanced mesh + instanceMatrix upload',
    default_params: 'amount=10 (1,000 instances)',
    stress_params: 'amount=20 (8,000 instances), amount=30 (27,000 instances)',
    observation_contract: 'pixels + instanceMatrix float values + count GUI control',
  },
  {
    id: 'H6',
    name: 'webgl_postprocessing_advanced',
    entry: 'upstream/three.js/examples/webgl_postprocessing_advanced.html',
    default_backend: 'webgl',
    backend_modes: ['webgl'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Multi-pass EffectComposer render targets, pass ordering, quantization boundaries',
    default_params: 'upstream default composer passes & masks',
    stress_params: 'upstream default at fixed viewport 1280x720 (desktop) / pinned device scale (mobile)',
    observation_contract: 'pixels + intermediate quantization boundaries + camera animation state',
  },
  {
    id: 'H7',
    name: 'webgpu_skinning_instancing_individual',
    entry: 'upstream/three.js/examples/webgpu_skinning_instancing_individual.html',
    default_backend: 'webgpu',
    backend_modes: ['webgpu'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Modern baseline: already uses WebGPU compute skinning & per-instance animation buffers (hard target)',
    default_params: 'upstream default instanced skinned crowd',
    stress_params: 'upstream default + deterministic camera path',
    observation_contract: 'pixels + per-instance animation time/bone buffers + GPU validation clean',
  },
  {
    id: 'H8',
    name: 'webgpu_compute_particles_fluid',
    entry: 'upstream/three.js/examples/webgpu_compute_particles_fluid.html',
    default_backend: 'webgpu',
    backend_modes: ['webgpu'],
    scored_mode: 'new-webgpu-parity',
    hypothesized_bottleneck: 'Modern baseline: MLS-MPM multi-kernel GPU compute with atomics & indirect dispatch (hardest GPU-bound target)',
    default_params: 'upstream default particle count & solver settings',
    stress_params: 'documented particle-count GUI control applied identically to reference & candidate',
    observation_contract: 'pixels + particle count/GUI controls + conservation & NaN-free invariants',
  },
];

const FIDELITY_CASES = [
  { id: 'F1', category: 'fidelity', name: 'webgpu_vxgi_sponza', entry: 'upstream/three.js/examples/webgpu_vxgi_sponza.html', external_assets: true },
  { id: 'F2', category: 'fidelity', name: 'webgpu_postprocessing_ssgi', entry: 'upstream/three.js/examples/webgpu_postprocessing_ssgi.html', external_assets: false },
  { id: 'F3', category: 'fidelity', name: 'webgpu_postprocessing_traa', entry: 'upstream/three.js/examples/webgpu_postprocessing_traa.html', external_assets: false },
  { id: 'F4', category: 'fidelity', name: 'webgpu_loader_gltf_transmission', entry: 'upstream/three.js/examples/webgpu_loader_gltf_transmission.html', external_assets: false },
  { id: 'F5', category: 'fidelity', name: 'webgpu_loader_gltf_dispersion', entry: 'upstream/three.js/examples/webgpu_loader_gltf_dispersion.html', external_assets: false },
  { id: 'F6', category: 'fidelity', name: 'webgpu_clipping_stencil', entry: 'upstream/three.js/examples/webgpu_clipping_stencil.html', external_assets: false },
  { id: 'F7', category: 'fidelity', name: 'webgpu_compute_cloth', entry: 'upstream/three.js/examples/webgpu_compute_cloth.html', external_assets: false },
  { id: 'F8', category: 'fidelity', name: 'webgl_materials_video', entry: 'upstream/three.js/examples/webgl_materials_video.html', external_assets: false },
  { id: 'F9', category: 'fidelity', name: 'webgpu_materials_video', entry: 'upstream/three.js/examples/webgpu_materials_video.html', external_assets: false },
  { id: 'C1', category: 'control-negative', name: 'control_negative_gpu_bound', entry: 'benchmarks/controls/negative_fullscreen_shader.html', external_assets: false },
  { id: 'C2', category: 'control-startup', name: 'control_startup_small_scene', entry: 'benchmarks/controls/startup_small_scene.html', external_assets: false },
];

function gitBlobSha1(buf) {
  return createHash('sha1').update(`blob ${buf.length}\0`).update(buf).digest('hex');
}

const ASSET_EXT_RE = /\.(glb|gltf|hdr|exr|ktx2|png|jpe?g|webp|mp4|webm|ogv|mp3|ogg|wav|bin|wasm|fbx|obj|mtl|json|cube|dds|tga|ttf|woff2?)$/i;

export function inspectExampleHtml(absPath) {
  const buf = fs.readFileSync(absPath);
  const html = buf.toString('utf8');
  const scriptRe = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
  const imports = new Set();
  const assetLiterals = new Set();
  const queryParams = new Set();
  const guiControls = new Set();
  let usesLocationReload = false;
  let usesImportMetaUrl = false;
  let hasImportMap = false;

  let m;
  while ((m = scriptRe.exec(html)) !== null) {
    const attrs = m[1] || '';
    const body = m[2] || '';
    if (/type\s*=\s*['"]importmap['"]/i.test(attrs)) {
      hasImportMap = true;
      continue;
    }
    if (!/type\s*=\s*['"]module['"]/i.test(attrs)) continue;
    const ast = acorn.parse(body, { ecmaVersion: 'latest', sourceType: 'module' });
    walk.simple(ast, {
      ImportDeclaration(node) {
        if (typeof node.source?.value === 'string') imports.add(node.source.value);
      },
      ImportExpression(node) {
        if (node.source?.type === 'Literal' && typeof node.source.value === 'string') {
          imports.add(node.source.value);
        }
      },
      MetaProperty(node) {
        if (node.meta?.name === 'import' && node.property?.name === 'meta') usesImportMetaUrl = true;
      },
      Literal(node) {
        if (typeof node.value !== 'string') return;
        const v = node.value.trim();
        if (v.length > 2 && v.length < 240 && !v.includes('\n')) {
          if (ASSET_EXT_RE.test(v) || /^(textures|models|sounds|fonts)\//.test(v) || /^https?:\/\//.test(v)) {
            assetLiterals.add(v);
          }
        }
      },
      AssignmentExpression(node) {
        const l = node.left;
        if (l.type === 'Identifier' && l.name === 'location') usesLocationReload = true;
        if (l.type === 'MemberExpression' && !l.computed && l.property.type === 'Identifier') {
          const obj = l.object;
          const isLoc =
            (obj.type === 'Identifier' && obj.name === 'location') ||
            (obj.type === 'MemberExpression' && obj.property?.name === 'location');
          if (isLoc && (l.property.name === 'href' || l.property.name === 'search' || l.property.name === 'pathname')) {
            usesLocationReload = true;
          }
        }
      },
      CallExpression(node) {
        if (node.callee.type === 'MemberExpression' && !node.callee.computed && node.callee.property.type === 'Identifier') {
          const prop = node.callee.property.name;
          const obj = node.callee.object;
          const isLoc =
            (obj.type === 'Identifier' && obj.name === 'location') ||
            (obj.type === 'MemberExpression' && obj.property?.name === 'location');
          if (isLoc && (prop === 'reload' || prop === 'assign' || prop === 'replace')) usesLocationReload = true;
          if ((prop === 'get' || prop === 'has') && node.arguments[0]?.type === 'Literal' && typeof node.arguments[0].value === 'string') {
            if (obj.type === 'Identifier' && /param|search|query/i.test(obj.name)) {
              queryParams.add(node.arguments[0].value);
            }
          }
          if ((prop === 'add' || prop === 'addColor') && node.arguments.length >= 2 && node.arguments[1]?.type === 'Literal' && typeof node.arguments[1].value === 'string') {
            guiControls.add(node.arguments[1].value);
          }
        }
      },
    });
  }

  return {
    bytes: buf.length,
    blob_sha1: gitBlobSha1(buf),
    has_import_map: hasImportMap,
    uses_location_reload: usesLocationReload,
    uses_import_meta_url: usesImportMetaUrl,
    imports: [...imports].sort(),
    asset_literals: [...assetLiterals].sort(),
    query_params: [...queryParams].sort(),
    gui_controls: [...guiControls].sort(),
  };
}

function tomlStr(v) {
  return JSON.stringify(String(v));
}
function tomlArr(arr) {
  if (!arr.length) return '[]';
  return `[${arr.map(tomlStr).join(', ')}]`;
}

export function buildHeadlineToml(repoRoot = REPO_ROOT) {
  const weight = 1 / HEADLINE_CASES.length;
  const lines = [
    '# FrankenThreeD Frozen Headline Benchmark Corpus Manifest v1',
    '# Authority: Plan §15.1–§15.6, §16.6; Bead f3d-01-upstream-pin-and-census-gl8.6',
    '# IMMUTABILITY RULE: Any corpus revision MUST increment `version` and retain all prior results.',
    '# Preregistered BEFORE any candidate full-app performance is measured. No cherry-picking.',
    '',
    'version = 1',
    'schema = "f3d-benchmark-corpus-v1"',
    'protocol = "benchmarks/protocol-v1.json"',
    'upstream_release = "r186"',
    'upstream_source_commit = "148ef33ecb6d2502ff796d4554abd1549c95d519"',
    'upstream_tag_object_hash = "819fadd6b663b74d828c6af72a543024f74d3877"',
    'required_visual_preset = "parity"',
    'aggregation = "equal-weight-log-space-geomean"',
    'cell_floor_multiplier = 2.0',
    'stratum_geomean_target = 3.0',
    'confidence_level = 0.95',
    'failed_cell_policy = "keep-in-denominator-and-fail-gate"',
    'primary_strata = ["iphone-17-pro-max-safari", "m5-macbook-safari", "m5-macbook-chrome", "windows-nvidia-chrome", "windows-amd-chrome"]',
    '',
  ];

  for (const c of HEADLINE_CASES) {
    const abs = path.join(repoRoot, c.entry);
    if (!fs.existsSync(abs)) throw new Error(`CORPUS_MISSING: ${c.id} entry missing at ${c.entry}`);
    const info = inspectExampleHtml(abs);
    lines.push('[[cases]]');
    lines.push(`id = ${tomlStr(c.id)}`);
    lines.push(`name = ${tomlStr(c.name)}`);
    lines.push(`entry = ${tomlStr(c.entry)}`);
    lines.push(`blob_sha1 = ${tomlStr(info.blob_sha1)}`);
    lines.push(`bytes = ${info.bytes}`);
    lines.push(`weight = ${weight}`);
    lines.push(`required = true`);
    lines.push(`default_backend = ${tomlStr(c.default_backend)}`);
    lines.push(`backend_modes = ${tomlArr(c.backend_modes)}`);
    lines.push(`scored_mode = ${tomlStr(c.scored_mode)}`);
    lines.push(`default_params = ${tomlStr(c.default_params)}`);
    lines.push(`stress_params = ${tomlStr(c.stress_params)}`);
    lines.push(`observation_contract = ${tomlStr(c.observation_contract)}`);
    lines.push(`hypothesized_bottleneck = ${tomlStr(c.hypothesized_bottleneck)}`);
    lines.push(`has_import_map = ${info.has_import_map}`);
    lines.push(`uses_location_reload = ${info.uses_location_reload}`);
    lines.push(`uses_import_meta_url = ${info.uses_import_meta_url}`);
    lines.push(`imports = ${tomlArr(info.imports)}`);
    lines.push(`asset_literals = ${tomlArr(info.asset_literals)}`);
    lines.push(`query_params = ${tomlArr(info.query_params)}`);
    lines.push(`gui_controls = ${tomlArr(info.gui_controls)}`);
    lines.push('');
  }
  return lines.join('\n');
}

export function buildFidelityToml(repoRoot = REPO_ROOT) {
  const lines = [
    '# FrankenThreeD Frozen Fidelity & Control Corpus Manifest v1',
    '# Authority: Plan §15.4, §16.6; Bead f3d-01-upstream-pin-and-census-gl8.6',
    '# Published separately from headline geomean; valid control cases must have <=5% sustained regression.',
    '',
    'version = 1',
    'schema = "f3d-fidelity-control-corpus-v1"',
    'upstream_release = "r186"',
    'upstream_source_commit = "148ef33ecb6d2502ff796d4554abd1549c95d519"',
    'max_control_regression_fraction = 0.05',
    '',
  ];

  for (const c of FIDELITY_CASES) {
    const abs = path.join(repoRoot, c.entry);
    if (!fs.existsSync(abs)) throw new Error(`CORPUS_MISSING: ${c.id} entry missing at ${c.entry}`);
    const info = inspectExampleHtml(abs);
    lines.push('[[cases]]');
    lines.push(`id = ${tomlStr(c.id)}`);
    lines.push(`category = ${tomlStr(c.category)}`);
    lines.push(`name = ${tomlStr(c.name)}`);
    lines.push(`entry = ${tomlStr(c.entry)}`);
    lines.push(`blob_sha1 = ${tomlStr(info.blob_sha1)}`);
    lines.push(`bytes = ${info.bytes}`);
    lines.push(`external_assets = ${c.external_assets}`);
    lines.push(`has_import_map = ${info.has_import_map}`);
    lines.push(`uses_location_reload = ${info.uses_location_reload}`);
    lines.push(`imports = ${tomlArr(info.imports)}`);
    lines.push(`asset_literals = ${tomlArr(info.asset_literals)}`);
    lines.push(`query_params = ${tomlArr(info.query_params)}`);
    lines.push(`gui_controls = ${tomlArr(info.gui_controls)}`);
    lines.push('');
  }
  return lines.join('\n');
}

function main() {
  const headline = buildHeadlineToml(REPO_ROOT);
  const fidelity = buildFidelityToml(REPO_ROOT);
  const outDir = path.join(REPO_ROOT, 'benchmarks');
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'headline.toml'), headline, 'utf8');
  fs.writeFileSync(path.join(outDir, 'fidelity.toml'), fidelity, 'utf8');
  console.log(`Wrote benchmarks/headline.toml (${headline.length} bytes, ${HEADLINE_CASES.length} cases)`);
  console.log(`Wrote benchmarks/fidelity.toml (${fidelity.length} bytes, ${FIDELITY_CASES.length} cases)`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main();
}
