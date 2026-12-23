#!/usr/bin/env node
/**
 * Feature-family reconciliation and host/dependency matrix for Three.js r186 (Bead F3D-01.5).
 *
 * Maps every record in compatibility/three-r186.json to one of the 27 canonical
 * Plan §5.12 feature families, records symbol-level intrinsic native-backend
 * contracts (e.g., GLBufferAttribute, WebGLRenderer, WebGLBackend), enumerates
 * real vendored libraries under examples/jsm/libs/ and external packages imported
 * by pinned examples, and flags any unmapped record as blocking.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const FAMILIES = [
  { id: 'package-module-apis', title: 'Package & module entry APIs', default_owner_route: 'retained-js-facade', host_prerequisites: [], intrinsic_native_backend_contracts: ['Preserve exact ESM/CJS export graph, deprecated CJS warning, and class identities'], proof_obligations: ['Reconciliation against package.json exports', 'Identity & instanceof checks across routes'] },
  { id: 'math-numeric', title: 'Math & numeric helpers', default_owner_route: 'specialized-webgpu-or-wasm', host_prerequisites: [], intrinsic_native_backend_contracts: [], proof_obligations: ['Upstream math unit tests', 'Special-value parity (-0.0, NaN, infinities, epsilon tolerances)'] },
  { id: 'scene-graph-core', title: 'Scene graph & core data', default_owner_route: 'general-webgpu-with-wasm', host_prerequisites: [], intrinsic_native_backend_contracts: ['EventDispatcher, Layers, Object3D callback ordering'], proof_obligations: ['Dirty propagation & hierarchy matrix tests', 'Callback/reentrancy tests'] },
  { id: 'geometry-attributes', title: 'Geometry & attributes', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: ['GLBufferAttribute exposes native WebGLBuffer handle (requires exact-backend)'], proof_obligations: ['Separate CPU vs upload-request vs GPU-visible history tests', 'Partial updateRanges & interleaved alignment'] },
  { id: 'curves-shapes-modifiers', title: 'Curves, shapes & modifiers', default_owner_route: 'retained-js-or-wasm', host_prerequisites: [], intrinsic_native_backend_contracts: [], proof_obligations: ['Upstream curve/shape/modifier tests', 'Extrude/triangulation geometry equivalence'] },
  { id: 'cameras-views-output', title: 'Cameras, views & output', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: ['Sync canvas/target readback semantics on WebGLRenderer'], proof_obligations: ['Perspective/Ortho/Cube/Array/Stereo projection & viewport parity'] },
  { id: 'animation-deformation', title: 'Animation & deformation', default_owner_route: 'general-webgpu-with-compute', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: [], proof_obligations: ['Skinning/morph/mixer blending & event ordering tests', 'H7 compute skinning parity'] },
  { id: 'materials-render-state', title: 'Materials & render state', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: ['Depth/stencil/blend/polygonOffset/clipping state'], proof_obligations: ['Differential pixel parity across all blend/stencil/cull/clip states'] },
  { id: 'physical-shading-color', title: 'Physical shading & color management', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: [], proof_obligations: ['Clearcoat/sheen/transmission/ior/iridescence/anisotropy/dispersion/tone-mapping parity'] },
  { id: 'lights-environments-shadows', title: 'Lights, environments & shadows', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: [], proof_obligations: ['PMREM, CSM, PCF/VSM/Basic shadows, RectArea/Spot/Sun/LightProbe parity'] },
  { id: 'textures-media', title: 'Textures & media sources', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu-or-webgl2', 'image-or-video-decode'], intrinsic_native_backend_contracts: ['External/Video/Canvas/HTML-in-Canvas upload timing'], proof_obligations: ['2D/Cube/3D/Array/Compressed/Depth/Data/Video/Canvas mipmap & format parity'] },
  { id: 'webgl-renderer-contract', title: 'WebGL renderer & exact-GL contract', default_owner_route: 'exact-backend-when-native-observed', host_prerequisites: ['webgl2'], intrinsic_native_backend_contracts: ['Real WebGL2RenderingContext, native GL extensions/programs/buffers/textures, synchronous getContext() & readPixels'], proof_obligations: ['Real native GL object checks on exact-backend', 'Routed WebGLRenderer differential parity on closed apps'] },
  { id: 'modern-renderer-backends', title: 'Modern WebGPU renderer & backend APIs', default_owner_route: 'general-or-specialized-webgpu', host_prerequisites: ['webgpu'], intrinsic_native_backend_contracts: ['forceWebGL construction fallback to WebGLBackend', 'BundleGroup / RenderObject / backend lifecycle'], proof_obligations: ['Async init/compileAsync/renderAsync/waitForGPU parity', 'Device-loss & recovery tests'] },
  { id: 'tsl-nodes-compute', title: 'TSL, node graph & GPU compute', default_owner_route: 'general-webgpu', host_prerequisites: ['webgpu'], intrinsic_native_backend_contracts: ['Storage buffers, atomics, subgroups, barriers, indirect draws'], proof_obligations: ['TSL addon unit suite', 'Compute-to-render hazard & ordering tests'] },
  { id: 'legacy-dynamic-shaders', title: 'Legacy, ShaderLib & dynamic GLSL shaders', default_owner_route: 'general-webgpu-program-or-exact-backend', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: ['Live ShaderChunk mutations, onBeforeCompile, RawShaderMaterial, GLSL1/3'], proof_obligations: ['ShaderChunk live override tests', 'Dynamic GLSL-to-WGSL lowering or exact-backend fallback'] },
  { id: 'postprocessing-effects', title: 'Postprocessing & optical effects', default_owner_route: 'general-webgpu-or-retained-js', host_prerequisites: ['webgpu-or-webgl2'], intrinsic_native_backend_contracts: ['EffectComposer ping-pong MRT/depth targets'], proof_obligations: ['Pass ordering, ping-pong hazard, HDR/bloom/AO/SSR/outline/AA parity'] },
  { id: 'model-geometry-loaders', title: 'Model, geometry & scientific loaders', default_owner_route: 'retained-js-with-codecs', host_prerequisites: ['network-or-file-input'], intrinsic_native_backend_contracts: ['Worker/Wasm decoder sub-assets (Draco, meshopt, fflate, zstd)'], proof_obligations: ['Asset decode round-trip tests', 'Bundled closure of relative codec files'] },
  { id: 'texture-image-loaders', title: 'Texture, image & compression loaders', default_owner_route: 'retained-js-with-codecs', host_prerequisites: ['network-or-file-input', 'image-or-video-decode'], intrinsic_native_backend_contracts: ['Basis/KTX2 transcoder Wasm/worker selection matched to real GPU compressed formats'], proof_obligations: ['HDR/EXR/KTX2/DDS/PVR/TGA/Lottie/UltraHDR decode & format tests'] },
  { id: 'gltf-material-extensions', title: 'glTF & material extensions', default_owner_route: 'retained-js-loader-new-webgpu-render', host_prerequisites: ['network-or-file-input'], intrinsic_native_backend_contracts: ['KHR_* / EXT_* plugin registry compatibility'], proof_obligations: ['GLTFLoader/GLTFExporter tests & extension rendering parity'] },
  { id: 'exporters-serialization', title: 'Exporters & serialization', default_owner_route: 'retained-js', host_prerequisites: ['blob-or-file-api'], intrinsic_native_backend_contracts: ['toJSON / ObjectLoader / GLTF/USDZ/OBJ/STL/PLY/EXR/KTX2 binary output'], proof_obligations: ['Round-trip export/import verification'] },
  { id: 'controls-interaction', title: 'Controls, gizmos & interaction', default_owner_route: 'retained-js', host_prerequisites: ['dom-pointer-keyboard-events'], intrinsic_native_backend_contracts: ['Real DOM event listeners on renderer.domElement'], proof_obligations: ['Orbit/Fly/Trackball/Transform/Drag/XR interactive tests & control state equivalence'] },
  { id: 'alternate-renderers', title: 'Alternate renderers (CSS2D/CSS3D/SVG/Projector)', default_owner_route: 'retained-js', host_prerequisites: ['dom-css-or-svg'], intrinsic_native_backend_contracts: ['Live DOM/CSS3D/SVG node projection synchronized with camera'], proof_obligations: ['DOM overlay transform synchronization tests'] },
  { id: 'audio-live-media', title: 'Audio & live media (WebAudio / webcam)', default_owner_route: 'retained-js', host_prerequisites: ['webaudio-activation', 'optional-media-devices'], intrinsic_native_backend_contracts: ['Browser AudioContext / MediaStream graph'], proof_obligations: ['Upstream audio unit tests & spatial listener checks'] },
  { id: 'webxr-ar-vr', title: 'WebXR, AR & VR', default_owner_route: 'retained-js-and-exact-backend-fallback', host_prerequisites: ['secure-context', 'webxr-device'], intrinsic_native_backend_contracts: ['Construction-time XR backend fallback, XRWebGLLayer/XRProjectionLayer'], proof_obligations: ['XR session setup & capability-gated host tests'] },
  { id: 'misc-addons-physics', title: 'Miscellaneous addons, helpers & physics integrations', default_owner_route: 'retained-js-or-specialized-wasm', host_prerequisites: [], intrinsic_native_backend_contracts: ['MarchingCubes, GPGPU, physics wrappers (Rapier/Jolt/Ammo/Oimo)'], proof_obligations: ['H2 MarchingCubes & physics example equivalence'] },
  { id: 'inspector-tooling-editor', title: 'Inspector, devtools, transpiler & editor workflows', default_owner_route: 'retained-js-with-observer-hooks', host_prerequisites: ['dom-ui'], intrinsic_native_backend_contracts: ['Native Inspector prototype/timestamp hooks kept distinct from F3D telemetry'], proof_obligations: ['Inspector panel/timestamp tests & editor workflow integration'] },
  { id: 'deployment-workers-env', title: 'Deployment, workers, capabilities & environment utilities', default_owner_route: 'retained-js-or-browser-adapter', host_prerequisites: ['optional-worker-offscreen-canvas', 'optional-shared-array-buffer'], intrinsic_native_backend_contracts: ['WebGL/WebGPU capability detection reflects actual host'], proof_obligations: ['Offline/self-contained & networked/worker bundle checks'] },
];

// An export can have both obligations. For instance, ordinary rendering with
// WebGLRenderer is portable, but getContext() exposes the original GL context.
const RENDER_FAMILIES = new Set([
  'geometry-attributes', 'cameras-views-output', 'animation-deformation', 'materials-render-state',
  'physical-shading-color', 'lights-environments-shadows', 'textures-media', 'modern-renderer-backends',
  'tsl-nodes-compute', 'legacy-dynamic-shaders', 'postprocessing-effects',
]);

const TEXTURE_LOADERS = new Set([
  'DDSLoader.js', 'EXRLoader.js', 'HDRCubeTextureLoader.js', 'HDRLoader.js', 'IESLoader.js',
  'KTX2Loader.js', 'KTXLoader.js', 'LottieLoader.js', 'LUT3dlLoader.js', 'LUTCubeLoader.js',
  'LUTImageLoader.js', 'PVRLoader.js', 'RGBELoader.js', 'RGBMLoader.js', 'TGALoader.js',
  'TIFFLoader.js', 'UltraHDRLoader.js',
  'ImageBitmapLoader.js', 'ImageLoader.js', 'TextureLoader.js', 'CubeTextureLoader.js',
  'CompressedTextureLoader.js', 'DataTextureLoader.js',
]);

export function classifyRecord(record) {
  const p = record.source_path;
  const sym = record.symbol;
  const base = path.posix.basename(p);
  const prereqs = new Set();
  let intrinsicNative = false;
  let nativeReason = null;
  let family = 'unmapped';

  // Root entry & legacy alias bundles
  if (/^src\/Three(?:\.[A-Za-z.]+)?\.js$/.test(p) || p === 'examples/jsm/Addons.js' || p === 'src/constants.js' || p === 'src/utils.js') {
    family = 'package-module-apis';
  } else if (p.startsWith('src/math/') || p.startsWith('examples/jsm/math/')) {
    family = 'math-numeric';
    if (base.includes('Color')) family = 'physical-shading-color';
  } else if (p.startsWith('src/core/')) {
    if (base === 'GLBufferAttribute.js') {
      family = 'geometry-attributes';
      intrinsicNative = true;
      nativeReason = 'Exposes native WebGLBuffer handle directly';
      prereqs.add('webgl2');
    } else if (/Buffer|Geometry/.test(base)) {
      family = 'geometry-attributes';
    } else {
      family = 'scene-graph-core';
    }
  } else if (p.startsWith('src/scenes/')) {
    family = 'scene-graph-core';
  } else if (p.startsWith('src/objects/')) {
    if (base === 'Bone.js' || base === 'Skeleton.js' || base === 'SkinnedMesh.js') family = 'animation-deformation';
    else family = 'scene-graph-core';
  } else if (p.startsWith('src/geometries/') || p.startsWith('examples/jsm/geometries/') || p.startsWith('examples/jsm/lines/')) {
    family = 'geometry-attributes';
  } else if (p.startsWith('src/extras/curves/') || p.startsWith('src/extras/core/') || p.startsWith('examples/jsm/curves/') || p.startsWith('examples/jsm/modifiers/')) {
    family = 'curves-shapes-modifiers';
  } else if (p.startsWith('src/extras/')) {
    if (base === 'PMREMGenerator.js') family = 'lights-environments-shadows';
    else if (base === 'TextureUtils.js' || base === 'ImageUtils.js' || base === 'DataUtils.js') family = 'textures-media';
    else if (base === 'Controls.js') family = 'controls-interaction';
    else family = 'curves-shapes-modifiers';
  } else if (p.startsWith('src/cameras/')) {
    family = 'cameras-views-output';
  } else if (p.startsWith('src/animation/') || p.startsWith('examples/jsm/animation/')) {
    family = 'animation-deformation';
  } else if (p.startsWith('src/materials/') || p.startsWith('examples/jsm/materials/')) {
    if (base === 'ShaderMaterial.js' || base === 'RawShaderMaterial.js') family = 'legacy-dynamic-shaders';
    else if (/NodeMaterial/.test(base)) family = 'tsl-nodes-compute';
    else if (/Physical|Standard/.test(base)) family = 'physical-shading-color';
    else family = 'materials-render-state';
  } else if (p.startsWith('src/lights/') || p.startsWith('examples/jsm/lights/') || p.startsWith('examples/jsm/lighting/') || p.startsWith('examples/jsm/environments/') || p.startsWith('examples/jsm/csm/')) {
    family = 'lights-environments-shadows';
  } else if (p.startsWith('src/textures/') || p.startsWith('examples/jsm/textures/')) {
    family = 'textures-media';
    if (base === 'ExternalTexture.js') {
      intrinsicNative = true;
      nativeReason = 'An externally supplied WebGLTexture is bound to its original context';
      prereqs.add('webgl2');
    }
    if (base.includes('Video')) prereqs.add('html-media-decode');
    if (base.includes('Canvas') || base.includes('HTML')) prereqs.add('dom-canvas');
    if (base.includes('Compressed')) prereqs.add('gpu-compressed-texture-format');
  } else if (p.startsWith('src/audio/')) {
    family = 'audio-live-media';
    prereqs.add('webaudio-activation');
  } else if (p.startsWith('src/helpers/') || p.startsWith('examples/jsm/helpers/')) {
    family = 'misc-addons-physics';
  } else if (p.startsWith('src/loaders/nodes/')) {
    family = 'tsl-nodes-compute';
  } else if (p.startsWith('src/loaders/') || p.startsWith('examples/jsm/loaders/')) {
    if (base === 'GLTFLoader.js') family = 'gltf-material-extensions';
    else if (TEXTURE_LOADERS.has(base)) family = 'texture-image-loaders';
    else if (base === 'ObjectLoader.js' || base === 'MaterialLoader.js' || base === 'BufferGeometryLoader.js' || base === 'AnimationLoader.js') family = 'exporters-serialization';
    else if (base === 'AudioLoader.js') { family = 'audio-live-media'; prereqs.add('webaudio-activation'); }
    else family = 'model-geometry-loaders';
    if (base !== 'LoadingManager.js' && base !== 'Cache.js') prereqs.add('network-or-file-input');
    if (/^(ImageBitmap|Image|Texture|CubeTexture)Loader\.js$/.test(base)) prereqs.add('image-or-video-decode');
  } else if (p.startsWith('src/nodes/') || p.startsWith('examples/jsm/tsl/')) {
    family = 'tsl-nodes-compute';
  } else if (p.startsWith('src/renderers/shaders/') || p.startsWith('examples/jsm/shaders/')) {
    family = 'legacy-dynamic-shaders';
  } else if (p.startsWith('src/renderers/webxr/') || p.startsWith('examples/jsm/webxr/')) {
    family = 'webxr-ar-vr';
    prereqs.add('secure-context');
    prereqs.add('webxr-device');
    if (['WebXRManager', 'WebXRDepthSensing', 'XREstimatedLight', 'setupWebGLXRFallback'].includes(sym)) {
      intrinsicNative = true;
      nativeReason = 'WebGL XR layer, depth texture, reflection binding or explicit GL fallback';
      prereqs.add('webgl2');
    }
  } else if (p.startsWith('src/renderers/webgl/') || p.startsWith('src/renderers/webgl-fallback/') || /^src\/renderers\/WebGL/.test(p)) {
    family = 'webgl-renderer-contract';
    // Render target descriptors, list sorting, properties, caches and GLSL
    // construction can be observed without acquiring a native context.
    if (/^WebGL(?:Renderer|Backend|Attributes?|AttributeUtils|BindingStates|BufferRenderer|Capabilities|Extensions|Geometries|IndexedBufferRenderer|Objects|Programs?|Shader|State|Textures|TextureUtils|TimestampQueryPool|Uniforms|UniformsGroups|Utils)\.js$/.test(base)) {
      prereqs.add('webgl2');
      intrinsicNative = true;
      nativeReason = 'GL context, bindings, native resources or extension calls';
    }
  } else if (p.startsWith('src/renderers/webgpu/') || p.startsWith('src/renderers/common/') || /^src\/renderers\/WebGPU/.test(p)) {
    family = 'modern-renderer-backends';
    if (p.startsWith('src/renderers/webgpu/') && !p.includes('/descriptors/') && base !== 'WebGPUConstants.js')
      prereqs.add('webgpu');
  } else if (p.startsWith('src/renderers/')) {
    family = 'modern-renderer-backends';
  } else if (p.startsWith('examples/jsm/postprocessing/') || p.startsWith('examples/jsm/effects/')) {
    family = 'postprocessing-effects';
  } else if (p.startsWith('examples/jsm/exporters/')) {
    if (base === 'GLTFExporter.js') family = 'gltf-material-extensions';
    else family = 'exporters-serialization';
  } else if (p.startsWith('examples/jsm/controls/') || p.startsWith('examples/jsm/interaction/') || p.startsWith('examples/jsm/interactive/')) {
    family = 'controls-interaction';
    prereqs.add('dom-pointer-keyboard-events');
  } else if (p.startsWith('examples/jsm/renderers/')) {
    family = 'alternate-renderers';
    if (base !== 'Projector.js') prereqs.add('dom-css-or-svg');
  } else if (p.startsWith('examples/jsm/inspector/') || p.startsWith('examples/jsm/transpiler/')) {
    family = 'inspector-tooling-editor';
    if (p.startsWith('examples/jsm/inspector/') && !['LUTMath.js', 'utils.js'].includes(base)) prereqs.add('dom-ui');
    if (sym === 'exportLUTCanvas') prereqs.add('dom-canvas');
  } else if (p.startsWith('examples/jsm/capabilities/') || p.startsWith('examples/jsm/offscreen/')) {
    family = 'deployment-workers-env';
    if (p.startsWith('examples/jsm/offscreen/')) prereqs.add('worker-or-offscreen-canvas');
  } else if (p.startsWith('examples/jsm/gpgpu/')) {
    family = 'tsl-nodes-compute';
  } else if (p.startsWith('examples/jsm/generators/')) {
    family = 'geometry-attributes';
  } else if (p.startsWith('examples/jsm/libs/')) {
    if (/^(draco|meshopt|fflate|zstddec|mikktspace|potpack|surfaceNet)/.test(base) || p.includes('/draco/')) family = 'model-geometry-loaders';
    else if (/^(basis|ktx-parse|utif|demuxer_mp4)/.test(base) || p.includes('/basis/')) family = 'texture-image-loaders';
    else if (/^(lil-gui|stats)/.test(base)) family = 'inspector-tooling-editor';
    else if (base.includes('motion-controllers')) { family = 'webxr-ar-vr'; prereqs.add('webxr-device'); }
    else if (base.includes('chevrotain')) family = 'inspector-tooling-editor';
    else family = 'misc-addons-physics';
  } else if (p.startsWith('examples/jsm/objects/') || p.startsWith('examples/jsm/physics/') || p.startsWith('examples/jsm/misc/') || p.startsWith('examples/jsm/utils/')) {
    if (base.includes('Color')) family = 'physical-shading-color';
    else if (base.includes('Geometry') || base.includes('ShadowMesh')) family = 'geometry-attributes';
    else if (base.includes('Skeleton') || base.includes('GPUComputation')) family = base.includes('Skeleton') ? 'animation-deformation' : 'tsl-nodes-compute';
    else if (base === 'WorkerPool.js') { family = 'deployment-workers-env'; prereqs.add('worker-or-offscreen-canvas'); }
    else if (base === 'WebGL.js' || base === 'WebGPU.js') family = 'deployment-workers-env';
    else if (base.includes('Light') || base.includes('Lensflare') || base.includes('Sky') || base.includes('Reflector') || base.includes('Refractor') || base.includes('Water')) family = 'lights-environments-shadows';
    else family = 'misc-addons-physics';
  }

  // Symbol-level overrides
  if (sym === 'ColorManagement' || sym === 'Color' || sym === 'SRGBColorSpace' || sym === 'LinearSRGBColorSpace') {
    family = 'physical-shading-color';
  }

  // Family-wide prerequisites are the union for planning a suite. They do
  // not make e.g. CPU geometry construction conditional on a GPU.
  const portable = (RENDER_FAMILIES.has(family) && sym !== 'GLBufferAttribute') ||
    p.startsWith('src/objects/') || p.startsWith('src/scenes/') || p.startsWith('examples/jsm/objects/') ||
    p.startsWith('examples/jsm/helpers/') || p.startsWith('src/helpers/') ||
    /^src\/renderers\/WebGL.*\.js$/.test(p) || base === 'WebGLBackend.js' ||
    (family === 'webxr-ar-vr' && !intrinsicNative);

  return {
    family,
    portable_rendering: portable,
    intrinsic_native_backend: intrinsicNative,
    native_contract_reason: nativeReason,
    host_prerequisites: [...prereqs].sort(),
  };
}

export function scanInheritedDependencies(upstreamDir) {
  const libsDir = path.join(upstreamDir, 'examples/jsm/libs');
  const vendoredLibs = [];
  if (fs.existsSync(libsDir)) {
    for (const ent of fs.readdirSync(libsDir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
      if (ent.name === '.DS_Store') continue;
      const rel = `examples/jsm/libs/${ent.name}`;
      let license = 'see-upstream-header';
      let version = 'pinned-in-r186';
      const target = path.join(libsDir, ent.name);
      if (ent.isFile() && /\.js$/.test(ent.name)) {
        const head = fs.readFileSync(target, 'utf8').slice(0, 1200);
        const vm = head.match(/(?:version|@version|v)\s*[:=]?\s*([0-9]+\.[0-9]+(?:\.[0-9]+)?)/i);
        if (vm) version = vm[1];
        const lm = head.match(/(MIT|Apache-2\.0|Apache License|BSD|ISC|Zlib|MPL-2\.0)/i);
        if (lm) license = lm[1];
      } else if (ent.isDirectory()) {
        const files = fs.readdirSync(target).sort();
        const licFile = files.find(f => /license|readme/i.test(f));
        if (licFile) {
          const head = fs.readFileSync(path.join(target, licFile), 'utf8').slice(0, 1200);
          const lm = head.match(/(Apache License|MIT|BSD|Zlib)/i);
          if (lm) license = lm[1];
        }
      }
      vendoredLibs.push({ name: ent.name, path: rel, kind: ent.isDirectory() ? 'directory' : 'module', version, license });
    }
  }

  // Extract external URLs from examples/*.html import maps
  const examplesDir = path.join(upstreamDir, 'examples');
  const externalMap = new Map();
  if (fs.existsSync(examplesDir)) {
    for (const file of fs.readdirSync(examplesDir).filter(f => f.endsWith('.html')).sort()) {
      const html = fs.readFileSync(path.join(examplesDir, file), 'utf8');
      for (const m of html.matchAll(/<script\s+type\s*=\s*['"]importmap['"][^>]*>([\s\S]*?)<\/script>/gi)) {
        try {
          const parsed = JSON.parse(m[1]);
          for (const [spec, url] of Object.entries(parsed.imports ?? {})) {
            if (typeof url === 'string' && /^https?:\/\//.test(url)) {
              const key = `${spec} => ${url}`;
              let arr = externalMap.get(key);
              if (!arr) externalMap.set(key, arr = []);
              arr.push(file);
            }
          }
        } catch {
          // Ignore malformed importmap snippet if any
        }
      }
    }
  }
  const externalImportMapPackages = [...externalMap.entries()]
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .map(([key, examples]) => {
      const [specifier, url] = key.split(' => ');
      const verMatch = url.match(/@([0-9]+\.[0-9]+\.[0-9]+(?:-[a-z0-9.]+)?)/i);
      return {
        specifier,
        url,
        version: verMatch ? verMatch[1] : 'unversioned-url',
        example_count: examples.length,
        examples,
      };
    });

  return { vendored_libs: vendoredLibs, external_importmap_packages: externalImportMapPackages };
}

export function buildFamilyMatrix({ upstreamDir, manifest, testInventory = null }) {
  const assignments = [];
  const familyCounts = new Map(FAMILIES.map(f => [f.id, {
    record_count: 0,
    module_set: new Set(),
    intrinsic_native_records: 0,
    tested_records: 0,
    untested_records: 0,
    host_prerequisites: new Set(f.host_prerequisites),
  }]));
  const unmappedRecords = [];
  const intrinsicNativeSymbols = [];

  const testedSet = new Set();
  if (testInventory) {
    for (const mod of testInventory.unit_modules ?? []) {
      if (mod.lane === 'unit-core' || mod.lane === 'unit-addons') {
        for (const id of mod.mapped_manifest_records ?? []) testedSet.add(id);
      }
    }
  }

  for (const rec of manifest.records) {
    const c = classifyRecord(rec);
    assignments.push({
      id: rec.id,
      source_path: rec.source_path,
      symbol: rec.symbol,
      family: c.family,
      portable_rendering: c.portable_rendering,
      intrinsic_native_backend: c.intrinsic_native_backend,
      ...(c.native_contract_reason ? { native_contract_reason: c.native_contract_reason } : {}),
      host_prerequisites: c.host_prerequisites,
    });
    if (c.family === 'unmapped') {
      unmappedRecords.push({ id: rec.id, source_path: rec.source_path, symbol: rec.symbol });
      continue;
    }
    const bucket = familyCounts.get(c.family);
    bucket.record_count++;
    bucket.module_set.add(rec.source_path);
    if (c.intrinsic_native_backend) {
      bucket.intrinsic_native_records++;
      intrinsicNativeSymbols.push({ id: rec.id, family: c.family, reason: c.native_contract_reason });
    }
    if (testedSet.has(rec.id)) bucket.tested_records++;
    else bucket.untested_records++;
    for (const h of c.host_prerequisites) bucket.host_prerequisites.add(h);
  }

  const dependencies = scanInheritedDependencies(upstreamDir);

  const familyRows = FAMILIES.map(f => {
    const b = familyCounts.get(f.id);
    return {
      ...f,
      module_count: b.module_set.size,
      symbol_record_count: b.record_count,
      intrinsic_native_record_count: b.intrinsic_native_records,
      upstream_unit_tested_records: testInventory ? b.tested_records : null,
      upstream_unit_untested_records: testInventory ? b.untested_records : null,
      host_prerequisites: [...b.host_prerequisites].sort(),
    };
  });

  const matrix = {
    schema_version: '1.0.0',
    notice: 'Plan §5.12 feature-family reconciliation and host/dependency matrix (Bead F3D-01.5). Every record is assigned a family; any unmapped record is blocking. Assignment is NOT an implementation or pass claim.',
    upstream: manifest.upstream,
    counts: {
      families_total: FAMILIES.length,
      records_total: manifest.records.length,
      mapped_records: manifest.records.length - unmappedRecords.length,
      unmapped_records_blocking: unmappedRecords.length,
      intrinsic_native_backend_records: intrinsicNativeSymbols.length,
      vendored_libs_count: dependencies.vendored_libs.length,
      external_importmap_packages_count: dependencies.external_importmap_packages.length,
    },
    families: familyRows,
    dependencies,
    unmapped_records: unmappedRecords,
    record_assignments: assignments,
  };

  return matrix;
}

export function renderFamilyMatrixMarkdown(matrix) {
  const lines = [
    '# Three.js r186 Feature-Family & Host/Dependency Matrix (Plan §5.12)',
    '',
    `> Source commit: \`${matrix.upstream.source_commit}\` (Three.js \`${matrix.upstream.package_version}\`).`,
    '> Inventory/reconciliation only — **not** an implementation or compatibility completion claim.',
    '',
    `- **Families:** ${matrix.counts.families_total}`,
    `- **Total manifest symbol records:** ${matrix.counts.records_total}`,
    `- **Mapped records:** ${matrix.counts.mapped_records}`,
    `- **Unmapped (blocking):** ${matrix.counts.unmapped_records_blocking}`,
    `- **Intrinsic native-backend records:** ${matrix.counts.intrinsic_native_backend_records}`,
    `- **Vendored \`examples/jsm/libs/\` entries:** ${matrix.counts.vendored_libs_count}`,
    `- **External CDN import-map packages in examples:** ${matrix.counts.external_importmap_packages_count}`,
    '',
    '## 1. Feature Families',
    '',
    '| Family ID | Modules | Symbols | Native-Backend | Unit-Tested / Untested | Default Owner Route | Host Prerequisites |',
    '| --- | ---: | ---: | ---: | ---: | --- | --- |',
  ];
  for (const f of matrix.families) {
    const tu = f.upstream_unit_tested_records === null ? 'n/a' : `${f.upstream_unit_tested_records} / ${f.upstream_unit_untested_records}`;
    lines.push(`| \`${f.id}\` | ${f.module_count} | ${f.symbol_record_count} | ${f.intrinsic_native_record_count} | ${tu} | \`${f.default_owner_route}\` | ${f.host_prerequisites.join(', ') || 'none'} |`);
  }
  lines.push('', '## 2. Vendored Libraries (`examples/jsm/libs/`)', '', '| Entry | Kind | Version | License |', '| --- | --- | --- | --- |');
  for (const lib of matrix.dependencies.vendored_libs) {
    lines.push(`| \`${lib.path}\` | ${lib.kind} | ${lib.version} | ${lib.license} |`);
  }
  lines.push('', '## 3. External Import-Map Packages Referenced by Examples', '', '| Specifier | Version | Examples | URL |', '| --- | --- | ---: | --- |');
  for (const ext of matrix.dependencies.external_importmap_packages) {
    lines.push(`| \`${ext.specifier}\` | ${ext.version} | ${ext.example_count} | \`${ext.url}\` |`);
  }
  lines.push('');
  return lines.join('\n');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
  const upstreamDir = path.join(repoRoot, 'upstream/three.js');
  const manifest = JSON.parse(fs.readFileSync(path.join(repoRoot, 'compatibility/three-r186.json'), 'utf8'));
  const invPath = path.join(repoRoot, 'compatibility/upstream-tests-r186.json');
  const testInventory = fs.existsSync(invPath) ? JSON.parse(fs.readFileSync(invPath, 'utf8')) : null;
  const outJson = path.join(repoRoot, 'compatibility/family-matrix-r186.json');
  const outMd = path.join(repoRoot, 'compatibility/FAMILY_MATRIX_R186.md');
  const checkDrift = process.argv.includes('--check-drift');

  const matrix = buildFamilyMatrix({ upstreamDir, manifest, testInventory });
  const jsonText = JSON.stringify(matrix, null, 2) + '\n';
  const mdText = renderFamilyMatrixMarkdown(matrix);

  if (checkDrift) {
    const prev = fs.existsSync(outJson) ? fs.readFileSync(outJson, 'utf8') : '';
    if (prev !== jsonText) {
      console.error('Drift detected in compatibility/family-matrix-r186.json');
      process.exit(1);
    }
    console.log(`OK: ${matrix.counts.mapped_records}/${matrix.counts.records_total} mapped, ${matrix.counts.unmapped_records_blocking} unmapped.`);
    process.exit(matrix.counts.unmapped_records_blocking === 0 ? 0 : 2);
  }

  fs.writeFileSync(outJson, jsonText);
  fs.writeFileSync(outMd, mdText);
  console.log(JSON.stringify(matrix.counts, null, 2));
  if (matrix.counts.unmapped_records_blocking > 0) {
    console.error('Unmapped sample:', matrix.unmapped_records.slice(0, 15));
    process.exit(2);
  }
}
