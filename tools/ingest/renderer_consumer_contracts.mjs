/**
 * Source-verified ownership summaries for retained camera controls, inspectors,
 * render pipelines and postprocessing passes (r186, 148ef33ecb6d2502ff796d4554abd1549c95d519).
 * These objects retain their canvas or renderer. Callers must track the
 * returned instances, inherited methods and callbacks; this is not a generic
 * exemption for imported calls.
 *
 * Resolve the actual base implementation too. Identical addon bytes can import
 * a different Controls implementation through an import map. Paths and export
 * names alone never establish this contract. Build hashes are also recorded in
 * evidence/01.1/build_sha256.txt; the addon hash is from the pinned source tree.
 */
import {verifiedPostProcessingSources} from './postprocessing_contracts.mjs';
import {verifiedGpuComputationSources} from './gpu_computation_contracts.mjs';

const ORBIT = 'sha256:3d79d07ecb686b4e5d93232eedab255331c1beef711e13164eaa1f68655a5f2b';
const FIRST_PERSON = 'sha256:4f6c4bf60c8956a1201c966de1592f4f035be47b4f6fe97879a782898945992c';
const MAP = 'sha256:5a686152c498914389d1503b60121f484d06f15cb4f7405c15fb6b8ddcc1bdb6';
const CONTROL_SOURCES = new Map([
  [ORBIT, {name: 'OrbitControls', role: 'orbit'}],
  [FIRST_PERSON, {name: 'FirstPersonControls', role: 'first-person'}],
  ['sha256:aa0af1effa5c4e628c461bbb3f51a535ee99289c7350e0fab6fc6812b7fb6d8f', {name: 'DragControls', role: 'drag'}],
  ['sha256:cce95baddf589c16fea901b70f2038eca4557357937e1b03f8c76fe7ffe7457f', {name: 'TrackballControls', role: 'trackball'}],
  ['sha256:8063858389f2ccd5cd6f0968562752dbab4b21a03c7a6e1dcbb5cc746fc06373', {name: 'FlyControls', role: 'fly'}],
  ['sha256:40d58db8018b85038939d4d8bff7112d4b8a0ad0367b37ae6f969eeee4310c25', {name: 'PointerLockControls', role: 'pointer-lock'}],
]);
const CORE = 'sha256:9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
const WEBGPU = 'sha256:a78400fa1d359e81fcc12b84ed0a89a7fbecb4b8373e28ae8f9d2b11f6ea13bc';
const BUILDS = new Set([
  'sha256:9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea',
  WEBGPU,
]);
const BASE_EXPORTS = new Set(['Controls', 'EventDispatcher', 'Renderer', 'CanvasTarget', 'InspectorBase']);
const RENDERER_INSPECTOR = 'sha256:4252223601805bb32df911328e1626c3161284b5211d95ad399865d880dbeeae';
const TSL = 'sha256:6e6b92d8ce467818944f73815a96abadc6392fb34de577d479a23810b6aeeed0';
export const RENDER_PIPELINE_EXPORTS = new Set(['RenderPipeline', 'DirectRenderPipeline', 'PostProcessing']);
export const PMREM_EXPORTS = new Set(['PMREMGenerator']);
export const CUBE_CAMERA_EXPORTS = new Set(['CubeCamera']);
export const QUAD_MESH_EXPORTS = new Set(['QuadMesh']);
// Pinned pure r186 addon modules audited to contain no prototype/global/DOM
// mutations and no renderer/canvas/controls access; their reflection reads
// (SortUtils: `new arr.constructor(len)`, OBJLoader: `Material.prototype.copy.call`)
// cannot violate retained consumer contracts when hash and imports are verified.
const PURE_ADDON_SOURCES = new Map([
  ['sha256:a69012ad02b7dbdfca8d5384453a3a17c4c8e7c3fbedfa3b1f948c1ef121bf99', {name: 'SortUtils', maxImports: 0}],
  ['sha256:86c8384e269b75a21d502d438e3f0dc2e09dc61b6e6da6b81947f5b119112bf8', {name: 'OBJLoader', maxImports: 1}],
]);

/** Return contracts only for a completely analyzed graph and verified imports.
 * The analyzer's default remains conservative when this proof is unavailable.
 * A contract includes all application modules so another module cannot expose
 * or replace the protected superclass while the constructing module looks safe.
 */
export function verifiedRendererConsumerContracts(modules, {externalModules = []} = {}) {
  const contracts = new Map();
  if (externalModules.size || externalModules.length || [...modules.values()].some(mod =>
    mod.dynamic_imports?.some(request => request.unresolved || request.claims_closure !== true))) return contracts;

  const cores = new Set([...modules].filter(([, mod]) => mod.content_hash === CORE).map(([id]) => id));
  const bases = new Set(cores);
  for (const [id, mod] of modules) {
    if (BUILDS.has(mod.content_hash) && mod.static_imports.length > 0 &&
        mod.static_imports.every(request => cores.has(request.resolved_id))) bases.add(id);
  }
  const pipelineBuilds = new Set([...bases].filter(id => modules.get(id).content_hash === WEBGPU));
  // Only an existing application ownership boundary needs this additional
  // contract. Ordinary renderer apps must not acquire unrelated consumer
  // restrictions simply because their build also exports pipeline classes.
  const pipelineBoundary = [...modules].some(([id, mod]) => !bases.has(id) && mod.routing_facts?.has_opaque_gl_escapes) &&
    [...modules].some(([id, mod]) => !bases.has(id) && mod.static_imports.some(request =>
      pipelineBuilds.has(request.resolved_id) && request.imported_bindings?.some(binding =>
        binding.type === 'namespace' || RENDER_PIPELINE_EXPORTS.has(binding.imported))));
  const pipelines = pipelineBoundary ? pipelineBuilds : new Set();
  contracts.pipelineSources = pipelineBuilds;
  const pmremBuilds = new Set([...bases].filter(id => BUILDS.has(modules.get(id).content_hash)));
  // Activate the PMREMGenerator consumer contract only when an application
  // actually hits an opaque-call-argument boundary while importing a verified
  // build (which bundler.mjs pairs with createPMREMGeneratorClass).
  const pmremBoundary = [...modules].some(([id, mod]) => !bases.has(id) &&
      mod.routing_facts?.escapes?.some(escape => escape.reason === 'opaque-call-argument')) &&
    [...modules].some(([id, mod]) => !bases.has(id) && mod.static_imports.some(request =>
      pmremBuilds.has(request.resolved_id) && request.imported_bindings?.some(binding =>
        binding.type === 'namespace' || PMREM_EXPORTS.has(binding.imported))));
  const pmrems = pmremBoundary ? pmremBuilds : new Set();
  contracts.pmremSources = pmremBuilds;
  const cubeCameraBoundary = [...modules].some(([id, mod]) => !bases.has(id) &&
      mod.routing_facts?.escapes?.some(escape => escape.reason === 'opaque-call-argument')) &&
    [...modules].some(([id, mod]) => !bases.has(id) && mod.static_imports.some(request =>
      bases.has(request.resolved_id) && request.imported_bindings?.some(binding =>
        binding.type === 'namespace' || CUBE_CAMERA_EXPORTS.has(binding.imported))));
  const cubeCameras = cubeCameraBoundary ? bases : new Set();
  contracts.cubeCameraSources = bases;
  const quadMeshBoundary = [...modules].some(([id, mod]) => !bases.has(id) &&
      mod.routing_facts?.escapes?.some(escape => escape.reason === 'opaque-call-argument')) &&
    [...modules].some(([id, mod]) => !bases.has(id) && mod.static_imports.some(request =>
      pipelineBuilds.has(request.resolved_id) && request.imported_bindings?.some(binding =>
        binding.type === 'namespace' || QUAD_MESH_EXPORTS.has(binding.imported))));
  const quadMeshes = quadMeshBoundary ? pipelineBuilds : new Set();
  contracts.quadMeshSources = pipelineBuilds;
  const controls = new Map();
  for (const [id, mod] of modules) {
    const source = CONTROL_SOURCES.get(mod.content_hash);
    if (source && mod.static_imports.length === 1 && bases.has(mod.static_imports[0].resolved_id))
      controls.set(id, source);
  }
  // MapControls inherits the whole Orbit implementation. Its own fingerprint
  // cannot establish a contract when either resolved dependency was replaced.
  for (const [id, mod] of modules) {
    if (mod.content_hash === MAP && mod.static_imports.length === 2 &&
        mod.static_imports.every(request => request.specifier === 'three' ? bases.has(request.resolved_id) :
          request.specifier === './OrbitControls.js' && controls.get(request.resolved_id)?.role === 'orbit'))
      controls.set(id, {name: 'MapControls', role: 'map'});
  }
  const passes = verifiedPostProcessingSources(modules, bases);
  contracts.postprocessingSources = passes;
  const computations = verifiedGpuComputationSources(modules, bases, passes);
  contracts.gpuComputationSources = computations;
  const inspectors = new Set();
  for (const [id, mod] of modules) {
    if (mod.content_hash !== RENDERER_INSPECTOR || mod.static_imports.length !== 2) continue;
    const renderer = mod.static_imports.find(request => request.specifier === 'three/webgpu')?.resolved_id;
    const tsl = modules.get(mod.static_imports.find(request => request.specifier === 'three/tsl')?.resolved_id);
    // The inspector and its TSL helpers must share the same pinned renderer
    // instance and core. A renamed addon is fine; redirected dependencies are not.
    if (bases.has(renderer) && modules.get(renderer)?.content_hash === WEBGPU && tsl?.content_hash === TSL && tsl.static_imports.length === 1 &&
        tsl.static_imports[0].resolved_id === renderer) inspectors.add(id);
  }
  // These unchanged modules can also be external boundaries in a linked
  // application ownership proof. Transformed passes/computations keep their
  // separate source-analysis requirements and are deliberately not included.
  contracts.retainedSources = new Map([...controls].map(([id, source]) => [id, {...source}]));
  for (const id of inspectors)
    contracts.retainedSources.set(id, {name: 'RendererInspector', role: 'renderer-inspector'});
  if (!controls.size && !passes.size && !computations.size && !inspectors.size && !pipelines.size && !pmrems.size && !cubeCameras.size && !quadMeshes.size) return contracts;

  const role = (id, name) => inspectors.has(id) && name === 'RendererInspector' ? 'renderer-inspector' :
    computations.has(id) && name === 'GPUComputationRenderer' ? 'gpu-computation' :
    pipelines.has(id) && RENDER_PIPELINE_EXPORTS.has(name) ? 'render-pipeline' :
    pmrems.has(id) && PMREM_EXPORTS.has(name) ? 'pmrem-generator' :
    cubeCameras.has(id) && CUBE_CAMERA_EXPORTS.has(name) ? 'cube-camera' :
    quadMeshes.has(id) && QUAD_MESH_EXPORTS.has(name) ? 'quad-mesh' :
    passes.get(id)?.exports[name] ?? (controls.get(id)?.name === name ? controls.get(id).role :
    bases.has(id) && BASE_EXPORTS.has(name) ? 'base' :
    bases.has(id) && name === 'WebGPURenderer' ? 'webgpu' :
    bases.has(id) && name === 'WebGLRenderer' ? 'webgl' : null);
  const baseNamespaceRole = id => [
    ...(pipelines.has(id) ? ['pipeline'] : []),
    ...(pmrems.has(id) ? ['pmrem'] : []),
    ...(quadMeshes.has(id) ? ['quad'] : []),
    'base',
  ].join('-');
  const pureAddons = new Set();
  for (const [id, mod] of modules) {
    const spec = PURE_ADDON_SOURCES.get(mod.content_hash);
    if (!spec || mod.static_imports.length !== spec.maxImports) continue;
    if (mod.static_imports.every(request => bases.has(request.resolved_id))) pureAddons.add(id);
  }
  contracts.pureAddonSources = pureAddons;
  for (const [id, mod] of modules) {
    // These exact implementations are the audited contract, not its callers.
    if (bases.has(id) || controls.has(id) || passes.has(id) || computations.has(id) || inspectors.has(id) || pureAddons.has(id)) continue;
    const bindings = new Map(), namespaces = new Map(), reexports = new Set();
    for (const request of mod.static_imports) {
      for (const binding of request.imported_bindings ?? []) {
        if (binding.type === 'namespace') {
          if (controls.has(request.resolved_id)) namespaces.set(binding.local, controls.get(request.resolved_id).role);
          else if (computations.has(request.resolved_id)) namespaces.set(binding.local, 'gpu-computation');
          else if (inspectors.has(request.resolved_id)) namespaces.set(binding.local, 'renderer-inspector');
          else if (bases.has(request.resolved_id)) namespaces.set(binding.local, baseNamespaceRole(request.resolved_id));
        } else {
          const kind = role(request.resolved_id, binding.imported);
          if (kind) bindings.set(binding.local, kind);
        }
      }
    }
    for (const exp of mod.static_exports) {
      if (!exp.specifier) continue;
      for (const binding of exp.specifiers ?? []) {
        if (role(exp.resolved_id, binding.local)) reexports.add(`${exp.specifier}\0${binding.local}`);
      }
    }
    contracts.set(id, {bindings, namespaces, reexports, inspectors: inspectors.size > 0, cubeCameras: cubeCameras.size > 0,
      firstPerson: [...controls.values()].some(source => source.role === 'first-person')});
  }
  return contracts;
}
