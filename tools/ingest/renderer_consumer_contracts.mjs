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
import {createHash} from 'node:crypto';
import {pinnedLoaderContentHash, pinnedMaterialXImports} from './pinned_renderer_builds.mjs';
import {MIKKTSPACE} from './renderer_build_identity.mjs';
import {verifiedPostProcessingSources} from './postprocessing_contracts.mjs';
import {verifiedGpuComputationSources} from './gpu_computation_contracts.mjs';

const ORBIT = 'sha256:3d79d07ecb686b4e5d93232eedab255331c1beef711e13164eaa1f68655a5f2b';
const FIRST_PERSON = 'sha256:4f6c4bf60c8956a1201c966de1592f4f035be47b4f6fe97879a782898945992c';
const DRAG = 'sha256:aa0af1effa5c4e628c461bbb3f51a535ee99289c7350e0fab6fc6812b7fb6d8f';
const FLY = 'sha256:8063858389f2ccd5cd6f0968562752dbab4b21a03c7a6e1dcbb5cc746fc06373';
const TRANSFORM = 'sha256:151befe25bb0d68626f9a6b033625b7b0cf6848e39ba71623b7bed8e3df565d6';
const PROGRESSIVE = 'sha256:04b25ab9a05163e35f0a28b70641312fce3e19f7d7183c5e10b36c0d0048d5f1';
const POTPACK = 'sha256:f69a7f3173b088188a936ef203da9fc74175dee3443ca7804a060b3f19efc6c8';
const MAP = 'sha256:5a686152c498914389d1503b60121f484d06f15cb4f7405c15fb6b8ddcc1bdb6';
const CONTROL_SOURCES = new Map([
  [ORBIT, {name: 'OrbitControls', role: 'orbit'}],
  [FIRST_PERSON, {name: 'FirstPersonControls', role: 'first-person'}],
  [DRAG, {name: 'DragControls', role: 'drag'}],
  ['sha256:cce95baddf589c16fea901b70f2038eca4557357937e1b03f8c76fe7ffe7457f', {name: 'TrackballControls', role: 'trackball'}],
  [FLY, {name: 'FlyControls', role: 'fly'}],
  ['sha256:40d58db8018b85038939d4d8bff7112d4b8a0ad0367b37ae6f969eeee4310c25', {name: 'PointerLockControls', role: 'pointer-lock'}],
]);

// These r186 controls call vector or camera methods that share names with
// attribute transforms. Keep this hint independent of renderer admission.
export function hasOnlyControlVectorTransforms(contentHash) {
  const role = CONTROL_SOURCES.get(contentHash)?.role;
  return role === 'orbit' || role === 'first-person' || role === 'drag' ||
    role === 'trackball' || role === 'pointer-lock';
}

const CORE = 'sha256:9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
const WEBGPU = 'sha256:a78400fa1d359e81fcc12b84ed0a89a7fbecb4b8373e28ae8f9d2b11f6ea13bc';
const BUILDS = new Set([
  'sha256:9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea',
  WEBGPU,
]);
const BASE_EXPORTS = new Set(['Controls', 'EventDispatcher', 'Renderer', 'CanvasTarget', 'InspectorBase']);
const RENDERER_INSPECTOR = 'sha256:4252223601805bb32df911328e1626c3161284b5211d95ad399865d880dbeeae';

// r186 starts an async animation-frame callback inside a resolve-only
// promise. A timestamp map cancelled by disposal otherwise rejects the
// detached callback and leaves its Inspector waiter pending forever.
export function adaptInspectorReadback(code) {
  if (!code.includes('this._resolveTimestampPromise') ||
      'sha256:' + createHash('sha256').update(code).digest('hex') !== RENDERER_INSPECTOR) return null;
  const start = code.indexOf('await renderer.resolveTimestampsAsync');
  const end = code.indexOf('if ( renderer !== this.getRenderer() )', start);
  if (start < 0 || end < 0) throw new Error('Pinned Inspector timestamp block is missing');
  return code.slice(0, start) + `try {
    ${code.slice(start, end)}
  } catch (error) {
    if (renderer.isF3DRenderer !== true || !renderer._disposed ||
        (error?.code !== 'THREE_TIMESTAMP_DISPOSED' && error?.code !== 'F3D_RENDERER_DISPOSED')) throw error;
    resolve();
    return;
  }
  ` + code.slice(end);
}

const MESHOPT_DECODER = 'sha256:d428e73a000057c6c94bfcedc3412d0c2dc14ca8800e88553aab05113ad2bf19';
const KTX2_LOADER = 'sha256:3a3233ce3409443076d3414b78832e1405fcfac5ecb34d367365fd0781127d6c';
const WORKER_POOL = 'sha256:5ac7095fd566bc9ae48376055fd66edf27cb9ebbf9e1269dc206bfd4933ae9eb';
const KTX_PARSE = 'sha256:f40c491f6c44dde511268121f778a0050e73b1a15fd844c1ae2c78c73213eafc';
const ZSTDDEC = 'sha256:5cbf818e842628a4464e748594a6deae18ceddda3c2f541e7b3a0ff5fc7611e2';
const COLOR_SPACES = 'sha256:cc35c01c793cd17ccded7bc8142abffd3ce0d60dd6de8d5d216983bd05aee262';
const FFLATE = 'sha256:209a4412eb48ce609edb4391992a792ffcc3983d30ee7e2b0b89a8c470f3cd8a';
const DECAL_GEOMETRY = 'sha256:6b2da6ea840926dfb0278841f96067c02964c73644c7f189720e89fe9baa2b10';
const NURBS_UTILS = 'sha256:c6bd7c4137d585098923f189687898ea3e8762ea3ecbe255d749a56353894379';
const NURBS_CURVE = 'sha256:bef2607618a7778455e71a1f0bd206951c382d313e2e245808cc7d3533d60fb6';
const FBX_LOADER = 'sha256:7fb8586158a2cf98477b2ee40a82ebec10a81040c70369bb177043375c355322';
const EXR_LOADER = 'sha256:1355b32a2ee1226bffd0f96558f3d21e300832813ab70d51ec971025ebc34d5d';
const BUFFER_GEOMETRY_UTILS = 'sha256:9fb63427ce6641fa14fd0baff9cc4d1b5f9c3d85fd084bf2e90e803c44ec1797';
const GEOMETRY_UTILS = 'sha256:649f315d948f16bf32f43b86b3d96f05c9ffe36304ca6c94cf45ea35084d9864';
const SORT_UTILS = 'sha256:a69012ad02b7dbdfca8d5384453a3a17c4c8e7c3fbedfa3b1f948c1ef121bf99';
const LINE_SEGMENTS_GEOMETRY = 'sha256:471f0a954a0c9c59d3d151392f424142a9164a722802f63b371971378a84a1b1';
const LINE_GEOMETRY = 'sha256:b7ec6b0011e3b09dc72e17cfd8e8945295cb2bc8c8aa9aa19e47119680bdad7e';
const LINE_SEGMENTS2 = 'sha256:b9f84e92c97c23ebd6b9fe216b5a1946a2d4f965ef817a459afa7f38c25ca6d2';
const LINE2 = 'sha256:3169cb8dc3d5db876f59907851dfd5e50235585d7b4b8ff127823f9a54f7a56b';
const WIREFRAME_GEOMETRY = 'sha256:b540ca152b38de6197849e9cc51a669f93b3ae4822c6030c589e9914320ced50';
const WIREFRAME = 'sha256:ae2ac3aaaa7cc00e68075e21a34663cee9ea84231eec84edb2021ceb1d438061';
const EDGE_SPLIT_MODIFIER = 'sha256:d0a1fbdf5e3bb63e585d51a0867290ef4dc4a1118747b6790c5d2b16d48ff518';
const TEAPOT_GEOMETRY = 'sha256:05dfda4e24db0b48a3cc9c10b54c37ca4017921bd123175b0e57d72403227cd1';
const LOFT_GEOMETRY = 'sha256:e49b03dc9b057fe4ba1a12e3a5dabd99d28ede21ce7ea87394efedeb8b4a5e53';
const PROBE_GENERATOR = 'sha256:e609630d1f399c79dcf4a3f8063c81cb2344a0765df1ddf6335ccca3b40ffa98';
export const LIGHT_PROBE_GRID = 'sha256:527bfe01596762fab304ac11fa6b6b8fee501c448c28bdd74f001ecb903e2eac';
const GRID_HELPER = 'sha256:e4d18f57d533cc1c0ae481b07471fd95c96f676feacd98c124ed212ce909ded1';
const GRID_NODE = 'sha256:7e5cb2d05f1129232e94fd04b406af215b821a2563f1765738bc7ae680651494';
const GRID_UTILS = 'sha256:11786b3ba83b0cc2d1e3e569ff40e7ba2e6709016da195d3813411eee3f2fc1d';
const TILE_SHADOW = 'sha256:9fa8276b5715dd41810a6d1665f496d732fe31d2fd7e2bbce07696de145ae405';
const TILE_SHADOW_HELPER = 'sha256:96be24fc4a87324df79c7b55c0bc7f944468468696712381de38cd099ff82cef';
const CSM_SHADOW = 'sha256:fe57b5b938b218a04fd815ae2a7f23b9fa9b2acef232bf458b95c01e97a1d6a7';
const CSM_HELPER = 'sha256:77ddc71c67d2adc334510ad3d9af1c3dda443d4becf15ef891713abf441fdf81';
const CSM_FRUSTUM = 'sha256:3a86e523921a69159c2a5b6aa0269527d7b99875ceea9a2a6b71ac8e0fbdd408';
const STATS = 'sha256:2c71a2f70e89c69e46c2e285fb171bac3dcfd498a85400e94ad5aaf6044ffc06';
const DYNAMIC_LIGHTING = 'sha256:66d79863e48b05630c8ad5a4fd67cad76c67785dfeafcd11b7e474afa74b8871';
const DYNAMIC_LIGHTS_NODE = 'sha256:5df6e490e8d35494dc0d44f129225b4f22261a34113fd6ea5b2b06e40dd3cd00';
const CLUSTERED_LIGHTING = 'sha256:a09851a1fdccb83454b48c65784f9bfdbe79499a6803c99cc802d8cabf013ba1';
const CLUSTERED_LIGHTS_NODE = 'sha256:b1fb1034d84a3c3a6a68e416a58b3fb16817d8e9f903e67d4d1b9f72e8ae2d80';
export function pinnedClusteredLighting(modules, id, code) {
  const manager = modules?.[id];
  if (manager?.content_hash !== CLUSTERED_LIGHTING ||
      'sha256:' + createHash('sha256').update(code).digest('hex') !== CLUSTERED_LIGHTING) return false;
  const [webgpu, grid] = manager.static_imports.map(edge => modules[edge.resolved_id]);
  return webgpu?.content_hash === WEBGPU && grid?.content_hash === CLUSTERED_LIGHTS_NODE &&
    modules[grid.static_imports[0]?.resolved_id] === webgpu &&
    modules[grid.static_imports[1]?.resolved_id]?.content_hash === TSL;
}
const dynamicLightData = [
  ['./data/AmbientLightDataNode.js', 'sha256:b8b1211fc7acd716e4816f71984a1ca8c992db53c2c382a0f5c2ee237d3fc423'],
  ['./data/DirectionalLightDataNode.js', 'sha256:6e5b2f887b29d9ef2e8f26f16bf1ab4d4592c49275622496d299739fa9c4ebdf'],
  ['./data/PointLightDataNode.js', 'sha256:7ea40a6e53c33ba4aa4d98bd4f69ffbaa4b5fc37f84473f7bb7ada6114521186'],
  ['./data/SpotLightDataNode.js', 'sha256:4edd0d056be1f3edd676dd6f44579c31b5b9ee142ef40d804d150175e573cf92'],
  ['./data/HemisphereLightDataNode.js', 'sha256:e8fca3ca93ee05e5628a3107f3deedd4704658fd94696007a602821916328821'],
];

// Only the pooled targets inside the pinned synchronous bake identify which
// queued renders prepare lighting for the next animation callback.
export function adaptLightProbeGridBake(code) {
  if (!code.includes('this._repackProbes(') ||
      'sha256:' + createHash('sha256').update(code).digest('hex') !== LIGHT_PROBE_GRID) return null;
  return code.replace('const shadowStates = [];', `const shadowStates = [];
    const firstProbeDraw = renderer.isF3DRenderer === true ? renderer._pending.length : -1;`)
    .replace('} finally {', `if (firstProbeDraw >= 0) renderer._finishProbeBake(firstProbeDraw, scene,
      _cubeRenderTarget, _quad, _batchTarget, renderTarget, shadowStates);
    } finally {`);
}
const PROBE_HELPER = 'sha256:4661d08ccf0f14cf712a2792cd67840502b19a600745daa5c163fd738aa1eb1d';
const RECT_AREA_HELPER = 'sha256:72b07967bcc24220fc5d5ed018f810c4a8c64a073d97c38f2160ce5ec389c1a4';
const RECT_AREA_TEXTURES = 'sha256:6dd4043bb052594357a5eeff13dc0519f0a80b100b97ec80c12808f887897bc1';
const TEXT_GEOMETRY = 'sha256:edf69c1cd6087c84d020156d1adbb29b40b098e4cbe8da4c0c36bbadc58dceac';
const PCD_LOADER = 'sha256:776232b808ba62d660cbbd78b5661c8418d26479a1cdf58d66f465e21e594a1b';
const GCODE_LOADER = 'sha256:47ae92508ba78c4148b3a3ee9182a2f47c4ca8bf3cc622d49dd29cdfb9a579c7';
const TDS_LOADER = 'sha256:44ddcadff60e929f39bdf4aaca13b2315baea19169cfca3527507d10c77e557e';
const SVG_LOADER = 'sha256:a58536582ec55d41d9ed8bedaf0633398cf9004110cb4a9741d572bded4a3129';
const VOLUME_SLICE = 'sha256:2490d903e4c30cb84a0f7d769b6c6e4da5963bbb75495e3f41947769b65f9c30';
const VOLUME = 'sha256:6edcc5dfa6b2a377fde2345e65374ddbe92f365d91150ca27f578a0a35c217ea';
const NRRD_LOADER = 'sha256:d5d8caeba4bd6ec7a04a79da2147e649c23d26a82e9f8cc81c32b7d20a2edb74';
const OBB_MATH = 'sha256:3297db79bdf0a33525ef06fe7478fd921dcffb7699df1059e189bbdf2c0fae58';
const USDA_PARSER = 'sha256:de0fdef9cf8d392a4799b73b64adb678c1324176366635de47d1c738e315de0a';
const USDC_PARSER = 'sha256:636747f63b4e118d67f0b6336cb0986cee616e87951e368b1c14948018d5df8e';
const USD_COMPOSER = 'sha256:ab69972fe70cdb53a6ffa935ba4dbe541cbac4dc6c1b28faa3a3ad389e15cefb';
const USD_LOADER = 'sha256:2fc767b02d8f8e7c30610f4daef50a09c0616cf23d2a455473a6ef12d4477ae9';
const MESHOPT_SIMPLIFIER = 'sha256:614402ffac05c8a40711f0d9a5d9a904dadc3ee2e7ed56d4568751dbd7fc8c35';
const SIMPLIFY_MODIFIER = 'sha256:d1e1482576667e0fe7a3e69779861b69ce52ed308eae68f2cdca78a52334ce64';
const CAPSULE_MATH = 'sha256:be54c3c58483a7f6b0184dbc6ffdcea58ac13515a7d9fd19ed675b9edfc5f319';
const PLY_EXPORTER = 'sha256:fe795b326d9101d0d4bdf77c259d10e76b4f7826471cca792b58c70fcd994d40';
const STL_EXPORTER = 'sha256:6508e5f79d120c7fdb677430342179609b27f59942dd6a2e215eef3ff60a7e60';
const GLTF_EXPORTER = 'sha256:d766b04f233fa8bc72bfaebacaac5ecb832c30ca3695ce8d84bbb7dccccdc842';
const CSS2D_RENDERER = 'sha256:256abfc6ae1aa20eb83c10d7a0e26534527df65872e4d52da6354bee78288c34';
const CSS3D_RENDERER = 'sha256:cd1f6bfaff0e2efa8a95b8cca6e96b0eea957d6a6057d875de8bab720b49057b';
const LIL_GUI = 'sha256:5e31e7fc4d3a1268550b948463eabe06c7a6c03c158ccb99c78616d2c9682518';
const TSL = 'sha256:6e6b92d8ce467818944f73815a96abadc6392fb34de577d479a23810b6aeeed0';

// r186 Inspector, including both lazy tabs. Number the nodes in import order
// so a relocated tree verifies, while a redirected dependency, second copy
// of Three, changed prototype hook or replacement extension does not.
const INSPECTOR_UI = 'sha256:ad63105e97f6f3f746632588036645ea6ada233cdc2d0758ffbb015599a9d4f1';
const INSPECTOR_TREE = 'f4dbb2ca75896988c04db1076d07e685693be177ad3c43e387e5a39aea8ff502';
// The r186 capability check requests an adapter without a renderer. The
// HDR decoder uses its own 2D canvas. Neither owns the application canvas.
const WEBGPU_CAPABILITY = 'sha256:cdf50407d9fa4ce1af66fd380b030069262ee896eee64dde233bd22339556b5a';
const IMPROVED_NOISE = 'sha256:d3821241e25bf0c8bfc13cec941924573bbaaf8f599a4fa07d60664b97832b39';
const TERRAIN_GENERATOR = 'sha256:4d07eb4b8cbe5034a9b2ae9bdb7f2c4e30fec226f126f56513f15533f766079f';
const FOREST_GENERATOR = 'sha256:5c24c04b5ad2f99aec89a2ed98a200bd5662668f7d2ad7e0c7636323e3923ca4';
const TREE_GENERATOR = 'sha256:489e54ec07b870e3902c922e603e153298c85c7d178ac52bb25cc9417c5d7b52';
const SIMPLEX_NOISE = 'sha256:4b1455617135e6b477de76244de07547d95570643379b72f4758e50161b06072';
// FlakesTexture draws a normal map into its own 2D canvas.
const FLAKES_TEXTURE = 'sha256:2bb492f2239267428e872940a73b3d548540542762b7a7b423a6c9ffef5b0177';
const BLOOM_NODE = 'sha256:f28a279656a37cf44bc09e45fd2de5df93a17cffad77f6da0a5bcd979cfd6525';
const GAUSSIAN_BLUR_NODE = 'sha256:b029cad53cd2e208ffe4cee27d8f228dd6233fec5f8774654e90dc3c81496e61';
const MOTION_BLUR = 'sha256:7646495fb9e43921bf62c660d6b30f881805130b12061d42c98430d79d31ac91';
const BOX_BLUR = 'sha256:fa6f4ce3c9b1205fa3cc8a9da7783e57405402b6aa62a4bd984a8b0ac5ded115';
const TRANSITION_NODE = 'sha256:fade6148986bbd06b73c44aaa3a6f6c8ac8b06b15a14dc29b1533e14918ab327';
const TWEEN = 'sha256:b61c18c59bff9810f43d5750849fde620b225ff4e9013dc51bcece4b027d69a9';
const FXAA_NODE = 'sha256:775f4e5b3c9427739b48bea1634045c869bec6e525d572db70f99aab42d1c544';
const SMAA_NODE = 'sha256:7ad82f9b3fa21c8357cf3eb7437ecb1be624169c6e1dc80347d33191dc8bee82';
const PIXELATION_PASS_NODE = 'sha256:dc2603ac82dbbf52c0baa01d9d3b41af40c59d4869360d47220fff3253bd8716';
const SSGI_NODE = 'sha256:cb358a39e3afe68191d047376d446eb194ef7bb3e84252f0d9720e781263eae0';
const VXGI_NODE = 'sha256:cf6fd0954d540e74254a8af7b6813ae99f81675ba7312aeef480c374abfaf9cc';
const VXGI_VOLUME = 'sha256:c204c72dec0a1df28713632d3e15d1067ae37e3d9e895cde619378c27146fbb8';
const VXGI_COLLECTOR = 'sha256:f928f8aa17090170b53d5e4c5f8d5516ac93cfe658b27a9830471623ba8a27e8';
const VXGI_TRACER = 'sha256:8aecfb49afae8c2a8be2aaef390a33635799c84ce57085cabad1e04565f80e13';
const SSS_NODE = 'sha256:d489e52900571e211265e12bde7d51c5c5c289a08f5305d38d5c61d97f8e2718';
const GODRAYS_NODE = 'sha256:db8b464ad8a79b8837e9c092641b1d0cbf66e30afba3fb22fac3097208af1c2a';
const BILATERAL_BLUR_NODE = 'sha256:b571fbfe62ad7aeeda57867be5605853a173ff1f3d047c1fbd02936bc187d16a';
const DEPTH_AWARE_BLEND = 'sha256:dcd7ee0e9166c9667bf5ff1dd24a3e4c9e5eec984c913e63b05436c60263accb';
const RETRO_PASS_NODE = 'sha256:de951eddc8889ed140bba52fd0605641a5705ff23ed178dc5407285e21ccb8de';
const BAYER = 'sha256:1ceb3621b979abd8467417e4e7afc73547b40381af8d5530c572aec16295c452';
const CRT = 'sha256:14ab41f50d2db4c12af73c283940aa8633bbf5cad007037a61e569f7ff781aab';
const SHAPE = 'sha256:92080a3c8f3e348b757ab22360de84d3f83340f8688fefd559df12c9a7f81aea';
const LENSFLARE_NODE = 'sha256:5359b965f3d5e5517bc902575b0d2dbce27f3fe6b544960e6eed7fc6c0e165c1';
const LENSFLARE_MESH = 'sha256:3e5767b9a11e4ae9d4ec7d22cb9168f5abe4cb849f086bf2d833455c34620332';
const GTAO_NODE = 'sha256:0b9caf7f92cc8ad38a796b3060a9e975da43722dffb5e5dfe7709eef9104aa4b';
const OIT_PASS_NODE = 'sha256:06671bdb6572a0a900cc8f4d0809dc07f63b2ab2c9da645417aaab28fa9f0769';
const SSAO_NODE = 'sha256:50221225f9f337028e1a2b951962e44dc9a6fbf435f86fb4361d79cc0ca8717a';
const DEPTH_AWARE_BLUR = 'sha256:63adcf205b903ca202a0a2c3b0ed4d230ddac1e761b580e76e23ab3ed18cf80e';
const ROUNDED_BOX_GEOMETRY = 'sha256:c5feab96123858ed8823c889b238dc8734adab7e760e3cfd21e7f3f2f3e348e3';
const TEMPORAL_REPROJECT_NODE = 'sha256:8d286d4e97c88851049add107a3a002184e7ddbcc4490dd2b3673bed4bc72408';
const RECURRENT_DENOISE_NODE = 'sha256:267343927d5c0faa4dc7404124fff74d01f66294a19a02815a3459515e6e41ce';
const SHARPEN_NODE = 'sha256:fba22fe00702f3702169291d2722bedb02d024b1b6b1caa0705756a7a58c7684';
const SSR_NODE = 'sha256:8c326d1c7ce2526cc49e341b6abe49463524dff2c04d3be7dbdb0f8145052153';
const IMPORTANCE_SAMPLED_ENVIRONMENT = 'sha256:a938b9efb1432628871515c030a069d91694e708c1b6ad2ebaa691aecdbd16ef';
const R_NOISE = 'sha256:a235650eba39528ff10f987c497552c65a3affc4633591f34aae24b4ae98a20b';
const SPECULAR_HELPERS = 'sha256:cce8b1cffde0b7f7966a062d0d05b97318ce180f411c76fe3e25ebbef49e4220';
const LUT_3D_NODE = 'sha256:f2332c4acefd0e64ec37aa2817e6bdface092d9edb9e9afa2f85f7e74e1f21f3';
const TRAA_NODE = 'sha256:90ba46d5ad3ea4eac467d7c7c6f8b01dcf0892185cdc0324d2eea778fde648be';
const TAAU_NODE = 'sha256:74d0a9b9cad506190a5ee2d82cf757d25b32b69ba0a2057a5d604b10e21ee74a';
const FSR1_NODE = 'sha256:989f7ac507912b453bbe3a225f5c251d1eac30eec33b3bf02921ab2e6fd9f107';
const TAA_UTILS = 'sha256:eb744737027b4e1bc1ddb3168733051d93e12c7ab85c1b365e1726c345fc134d';
const CHROMATIC_ABERRATION_NODE = 'sha256:3926f0b928400eb903e2df708737716db74b4fe813d0e3b1ee2b64a767f04b5c';
const SOBEL_OPERATOR_NODE = 'sha256:3c054b18ae0ed8839776c31290220fb836fab84b1c9aa9206afc1a9f0202fa28';
const RADIAL_BLUR = 'sha256:119ca9cc1522349087fb35e44bcfbbe97fcc37cfb5d8449255d7538c2e834b6f';
const HASH_BLUR = 'sha256:864086dd94d5af61095a2d9b72ea716033b7dd247db43530bdecc548c436ff92';
const SKY_MESH = 'sha256:453215002329fa8a84920045898fcb7c274795992eb6fba43576f41cfacd8585';
const WATER_MESH = 'sha256:e2f5d0a50ac00b1c1817ea68ea43697cfb168ce30bbb9e4cc4a2b44fca23c92b';
const WATER_2_MESH = 'sha256:c42decb79f2a73d8cd4e2c629db109f9837e5ad2d28d4ef1b5afd9998ea5e849';
const VORONOI_NOISE = 'sha256:58d0caf9e6c52227e3696674879cbcb674ab9d049b93a24694c18c07708fcbac';
const CURL_NOISE = 'sha256:d09cf996ecafc662bd49994d70f4510c537dbf1e757895f47fdd4a336196cc78';
const GROUNDED_SKYBOX = 'sha256:f94d148e9514dbc9b7a748d4500b466d04fe2438c98ba00e49723f78ba5f8519';
const SOFT_PARTICLES = 'sha256:e79cc1a2ac697217c8ed9fbb4983fed012fb63848f96fb5fca0869676ee65eb3';
const RAYMARCHING = 'sha256:712adf6f0a9a51b25ed142b3ca06cc9850fa971325e0c1c3708bfb555f320755';
const OUTLINE_NODE = 'sha256:1b751d659c39f5ce4326866e92bd7cfe10de58a46aac1cd82eaa7ddc3c3676e0';
const AFTER_IMAGE_NODE = 'sha256:58b5b54997cfffb3956487258157c1d15bf678eb6c68fb6c11f7d100ef3f0fb8';
const STEREO_PASS = 'sha256:ef1f023a3d0c32dc5932a6781e34ceeba722274718bd4356ffe9e108418e7e60';
const STEREO_COMPOSITE = 'sha256:73b251c115047353f9b863a3108f75dd538331e5b37190a4fe8db95ec0eeed63';
const ANAGLYPH_PASS = 'sha256:14261befda8498cf001777f5b7bae095bccc5724f9ea2d89afce48dda19eb324';
const PARALLAX_BARRIER_PASS = 'sha256:97edb8f2e077dac196c6ae8ecde5ac8c57fca57b5475e3447b9c0e40c4367908';
const CAMERA_UTILS = 'sha256:9d3fd8e3dbc94f50a45acf41b18a8f1d14254af403e90a19573036d127567def';
const SSAA_PASS_NODE = 'sha256:af5a9246db4c2a39b87231484bb92bb20b045694239b36d0cea4aa6cddf17a07';
const DOT_SCREEN_NODE = 'sha256:8f05aa6cbf59724be69219d7ea7e5752995d31a5c41236a7f5550dbbf550096d';
const RGB_SHIFT_NODE = 'sha256:c593c1a46d1499c29049eefbf7fadfa26255abc53fad187696c5b414dd5cd68c';
const DEPTH_OF_FIELD_NODE = 'sha256:75081516df37524dc5f2c4f328c7f6b969f9e6374fec3d0d94fccde74d98be02';
const ULTRA_HDR_LOADER = pinnedLoaderContentHash('UltraHDRLoader');
const HDR_LOADER = pinnedLoaderContentHash('HDRLoader');
const FONT_LOADER = pinnedLoaderContentHash('FontLoader');
const SUN_LIGHT = 'sha256:b5ac54e816c3e8231c1b52009b950f26f03f5ed28b6119a8e7940e052f417996';
const SUN_LIGHT_NODE = 'sha256:9a065585b0891f293e8a4cd18647cbf24c098443894f92e79c5ac8eee74fdb83';
const SUN_LIGHT_SHADOW = 'sha256:fd3ecd1e7d426813607f2829a1f767c0473ddbf3b3507d1cc9cca888a6839e31';
const SUN_SHADOW_NODE = 'sha256:3e5e7f347c49f59b946b6958f2b88863fc7ee38fd6b992917f4a6c2f2190654c';
const ROOM_ENVIRONMENT = 'sha256:55f466192cc84298755a424c5e040345006b2ee1455589b3b54126c2ea4123f4';
const GLTF_LOADER = pinnedLoaderContentHash('GLTFLoader');
const GAUSSIAN_SPLAT = 'sha256:ea3f148d39413ef31781cdbb1c97a8972b2dce01ef5eebe6ef800c2b1ba7ab42';
const SPLAT_UTILS = 'sha256:4b9b010149b3e1a7673de37638365e937e005a03ba706e4cd81301b717d30f54';
const COUNTING_SORT = 'sha256:e9e90b6940a4da923534c3f249e8e7bd2c7603f8b432c54c62ecdc6db4be47e3';
const SKELETON_UTILS = 'sha256:b1632a703206c3d830de9fcbe515696770d04b71a15ee6b50afa6d2c3298c86f';
// Verify each resolved edge, including both shadow implementations and the
// loader's helper imports. The Inspector and the scene must share Three/TSL.
const threeImport = ['three', WEBGPU];
const ktx2Helpers = [
  ['../utils/WorkerPool.js', WORKER_POOL], ['../libs/ktx-parse.module.js', KTX_PARSE],
  ['../libs/zstddec.module.js', ZSTDDEC], ['../math/ColorSpaces.js', COLOR_SPACES],
];
const nodeImports = [['three/webgpu', WEBGPU], ['three/tsl', TSL]];
const tslFirstImports = [['three/tsl', TSL], ['three/webgpu', WEBGPU]];
const specularHelpers = ['../utils/SpecularHelpers.js', SPECULAR_HELPERS];
const splatUtils = ['../utils/GaussianSplatUtils.js', SPLAT_UTILS];
// CityGenerator builds retained Three objects. Its street props share the
// same instancing and layout helpers; only cars and people also import Loft.
const cityGenerator = 'sha256:39902d9efcc82b809bc2f103f7fde9fb6b55215f95647f3b6c0c8ec57617d09e';
const skyscraper = 'sha256:37cd22471af9f115cccdef4780fefffba5ed220d9ea79be7738bb6670bbefb01';
const sidewalk = 'sha256:905c659fc234cf21c463717638cce3a488222e4afabd533b02cb996cb62c74d8';
const streetProps = [
  ['Streetlight', 'sha256:89dd3276c57639cab66cc280cea91b98229149a128046422e5aac3a972b2bc01'],
  ['Trafficlight', 'sha256:c0a1c2cea09532684332f9308786129672e326da75c8e12b6a593ee8ced8e7cc'],
  ['Trashcan', 'sha256:59d44a211a3568bfc714bbb112f7954f6b564fab8c69dd29c67a07c19aa9d085'],
  ['Bench', 'sha256:1638b3bc1fe40b4b1139d8c4471b1b5ab1e82f6bd4ad8db0dd918ab7731cb416'],
  ['Hydrant', 'sha256:9ac732a6e79d18d59fd0f235fe946a96c475007619e8baea62d481cc1fd66682'],
  ['StreetTree', 'sha256:170fba55166fadcad522b751d78216cb5cb7b3a833124194aa8aae23c0a497d6'],
];
const loftProps = [
  ['Car', 'sha256:83ba6d35e55c00b7c01ba95a2ccc04b78b1f8a502cc7a9a5feb73c5262dfcbfd'],
  ['Person', 'sha256:6f443e96abcb6bd573bb0f932be481825b613027438f94b64a03033c3b96131d'],
];
const cityUtils = 'sha256:2b10f3ff516a9d2b0615852e2532becea61e66e5be6785d51baad18ed0101af5';
const cityInstances = 'sha256:a9392b89970ca10b758bfdb712d0e1878c376dddf05955166c1cb0fa622f10ed';
const cityGeometry = ['../../utils/BufferGeometryUtils.js', BUFFER_GEOMETRY_UTILS];
const cityMeshImports = [threeImport, ...nodeImports, cityGeometry];
const cityHelpers = [['./InstancedMeshGenerator.js', cityInstances], ['./CityGeneratorUtils.js', cityUtils]];
const INSPECTOR_ADDONS = new Map([
  [cityGenerator, [threeImport, ...nodeImports, ['./city/SkyscraperGenerator.js', skyscraper], ['./city/SidewalkGenerator.js', sidewalk],
    ...[...streetProps, ...loftProps].map(([name, hash]) => ['./city/' + name + 'Generator.js', hash]), ['./city/CityGeneratorUtils.js', cityUtils]]],
  [cityUtils, [threeImport, ['three/tsl', TSL], cityGeometry]], [cityInstances, [threeImport]],
  [skyscraper, [...cityMeshImports, ['./CityGeneratorUtils.js', cityUtils]]],
  [sidewalk, [...nodeImports, ...cityHelpers]],
  ...streetProps.map(([, hash]) => [hash, [...cityMeshImports, ...cityHelpers]]),
  ...loftProps.map(([, hash]) => [hash, [...cityMeshImports, ['../../geometries/LoftGeometry.js', LOFT_GEOMETRY], ...cityHelpers]]),
  ...pinnedMaterialXImports(), [MIKKTSPACE, []],
  [TRANSFORM, [threeImport]], [POTPACK, []],
  [PROGRESSIVE, [...nodeImports, ['../libs/potpack.module.js', POTPACK]]],
  [STATS, []],
  [DYNAMIC_LIGHTING, [['three/webgpu', WEBGPU], ['../tsl/lighting/DynamicLightsNode.js', DYNAMIC_LIGHTS_NODE]]],
  [CLUSTERED_LIGHTING, [['three/webgpu', WEBGPU], ['../tsl/lighting/ClusteredLightsNode.js', CLUSTERED_LIGHTS_NODE]]],
  [CLUSTERED_LIGHTS_NODE, nodeImports],
  [DYNAMIC_LIGHTS_NODE, [...nodeImports, ...dynamicLightData]],
  ...dynamicLightData.map(([, hash]) => [hash, nodeImports]),
  [WEBGPU_CAPABILITY, []],
  [SORT_UTILS, []],
  [SIMPLEX_NOISE, []],
  [FLAKES_TEXTURE, []],
  [TWEEN, []],
  // Retained effects must use the application's WebGPU and TSL instances.
  ...[BLOOM_NODE, GAUSSIAN_BLUR_NODE, FXAA_NODE, SMAA_NODE, CHROMATIC_ABERRATION_NODE, SOBEL_OPERATOR_NODE,
    SKY_MESH, WATER_MESH, WATER_2_MESH, OUTLINE_NODE, PIXELATION_PASS_NODE, AFTER_IMAGE_NODE, SSAA_PASS_NODE, DOT_SCREEN_NODE,
    RGB_SHIFT_NODE, TRANSITION_NODE, SSGI_NODE, LUT_3D_NODE, SSS_NODE, GODRAYS_NODE, BILATERAL_BLUR_NODE, RETRO_PASS_NODE,
    GTAO_NODE, OIT_PASS_NODE, LENSFLARE_NODE, LENSFLARE_MESH, PROBE_HELPER, GRID_HELPER, GRID_NODE, TILE_SHADOW, TILE_SHADOW_HELPER]
    .map(hash => [hash, nodeImports]),
  [GRID_UTILS, [threeImport]],
  [CSM_SHADOW, [['three/webgpu', WEBGPU], ['./CSMFrustum.js', CSM_FRUSTUM], ['three/tsl', TSL]]],
  [CSM_FRUSTUM, [threeImport]], [CSM_HELPER, [threeImport]],
  [LIGHT_PROBE_GRID, [...nodeImports, ['../tsl/lighting/LightProbeGridNode.js', GRID_NODE], ['./LightProbeGridUtils.js', GRID_UTILS]]],
  [BAYER, [threeImport, ['three/tsl', TSL]]],
  [CRT, [['three/tsl', TSL], ['./Shape.js', SHAPE]]],
  [SSAO_NODE, [...nodeImports, ['./depthAwareBlur.js', DEPTH_AWARE_BLUR]]],
  [IMPORTANCE_SAMPLED_ENVIRONMENT, [...tslFirstImports, specularHelpers]],
  [SSR_NODE, [...tslFirstImports, ['../utils/RNoise.js', R_NOISE], specularHelpers,
    ['./boxBlur.js', BOX_BLUR], ['./ImportanceSampledEnvironment.js', IMPORTANCE_SAMPLED_ENVIRONMENT]]],
  [TEMPORAL_REPROJECT_NODE, [...tslFirstImports, specularHelpers]],
  [RECURRENT_DENOISE_NODE, [...tslFirstImports, ['../utils/RNoise.js', R_NOISE], specularHelpers]],
  [STEREO_PASS, [['three/webgpu', WEBGPU]]],
  [STEREO_COMPOSITE, nodeImports],
  [CAMERA_UTILS, [threeImport]],
  [ANAGLYPH_PASS, [...nodeImports, ['./StereoCompositePassNode.js', STEREO_COMPOSITE], ['../../utils/CameraUtils.js', CAMERA_UTILS]]],
  [PARALLAX_BARRIER_PASS, [...nodeImports, ['./StereoCompositePassNode.js', STEREO_COMPOSITE]]],
  [SHARPEN_NODE, nodeImports],
  [DEPTH_OF_FIELD_NODE, [...nodeImports, ['./GaussianBlurNode.js', GAUSSIAN_BLUR_NODE]]],
  [FSR1_NODE, nodeImports],
  [VXGI_NODE, [...nodeImports, ['./VXGIVolume.js', VXGI_VOLUME], ['./VXGIConeTracer.js', VXGI_TRACER]]],
  [VXGI_VOLUME, [...nodeImports, ['./VXGISceneCollector.js', VXGI_COLLECTOR], ['./VXGIConeTracer.js', VXGI_TRACER]]],
  [VXGI_COLLECTOR, [['three/webgpu', WEBGPU]]],
  ...[TRAA_NODE, TAAU_NODE].map(hash => [hash, [...nodeImports, ['../utils/TAAUtils.js', TAA_UTILS]]]),
  ...[TAA_UTILS, VXGI_TRACER, BOX_BLUR, MOTION_BLUR, RADIAL_BLUR, HASH_BLUR, SOFT_PARTICLES, DEPTH_AWARE_BLEND, DEPTH_AWARE_BLUR,
    SHAPE, R_NOISE, SPECULAR_HELPERS, RAYMARCHING, GROUNDED_SKYBOX, VORONOI_NOISE, CURL_NOISE]
    .map(hash => [hash, [['three/tsl', TSL]]]),
  [FFLATE, []], [MESHOPT_DECODER, []], [WORKER_POOL, []], [KTX_PARSE, []], [ZSTDDEC, []],
  [KTX2_LOADER, [threeImport, ...ktx2Helpers]],
  // GaussianSplat.onBeforeRender dispatches the SH update and sort on the
  // scene's renderer. Its loaders and compute nodes must share that instance.
  [GAUSSIAN_SPLAT, [...nodeImports, ['../gpgpu/CountingSort.js', COUNTING_SORT], splatUtils]],
  [COUNTING_SORT, nodeImports], [SPLAT_UTILS, [threeImport]],
  [pinnedLoaderContentHash('SPLATLoader'), [threeImport, splatUtils]],
  [pinnedLoaderContentHash('SPZLoader'), [threeImport, ['../libs/fflate.module.js', FFLATE],
    ['../libs/zstddec.module.js', ZSTDDEC], splatUtils]],
  [TERRAIN_GENERATOR, [threeImport, ...nodeImports, ['../math/ImprovedNoise.js', IMPROVED_NOISE]]],
  [FOREST_GENERATOR, [threeImport, ...nodeImports, ['../math/ImprovedNoise.js', IMPROVED_NOISE],
    ['../utils/BufferGeometryUtils.js', BUFFER_GEOMETRY_UTILS]]],
  [TREE_GENERATOR, [threeImport, ...nodeImports]],
  // LineSegments2.onBeforeRender reads the renderer viewport for raycasting.
  [LINE_GEOMETRY, [['./LineSegmentsGeometry.js', LINE_SEGMENTS_GEOMETRY]]],
  [LINE_SEGMENTS2, [['three/webgpu', WEBGPU], ['../LineSegmentsGeometry.js', LINE_SEGMENTS_GEOMETRY]]],
  [LINE2, [['three/webgpu', WEBGPU], ['./LineSegments2.js', LINE_SEGMENTS2], ['../LineGeometry.js', LINE_GEOMETRY]]],
  ...[ORBIT, FIRST_PERSON, DRAG, FLY, IMPROVED_NOISE, TEAPOT_GEOMETRY, LOFT_GEOMETRY, ROUNDED_BOX_GEOMETRY, BUFFER_GEOMETRY_UTILS,
    ULTRA_HDR_LOADER, HDR_LOADER, FONT_LOADER, COLOR_SPACES, RECT_AREA_HELPER, RECT_AREA_TEXTURES, PROBE_GENERATOR,
    pinnedLoaderContentHash('PLYLoader'), pinnedLoaderContentHash('IESLoader'), pinnedLoaderContentHash('OBJLoader'),
    pinnedLoaderContentHash('LUTCubeLoader'), pinnedLoaderContentHash('LUT3dlLoader'), pinnedLoaderContentHash('LUTImageLoader'),
    pinnedLoaderContentHash('DRACOLoader'), NURBS_UTILS, ROOM_ENVIRONMENT, SKELETON_UTILS, SUN_LIGHT_SHADOW]
    .map(hash => [hash, [threeImport]]),
  [pinnedLoaderContentHash('HDRCubeTextureLoader'), [threeImport, ['../loaders/HDRLoader.js', HDR_LOADER]]],
  [TEXT_GEOMETRY, [threeImport, ['../loaders/FontLoader.js', FONT_LOADER]]],
  [GLTF_LOADER, [threeImport, ['../utils/BufferGeometryUtils.js', BUFFER_GEOMETRY_UTILS], ['../utils/SkeletonUtils.js', SKELETON_UTILS]]],
  [SUN_LIGHT, [threeImport, ['./SunLightShadow.js', SUN_LIGHT_SHADOW]]],
  [SUN_LIGHT_NODE, [...nodeImports, ['./SunShadowNode.js', SUN_SHADOW_NODE]]],
  [SUN_SHADOW_NODE, nodeImports],
]);
function inspectorTree(modules, root) {
  const ids = new Map([[root, 0]]), rows = [];
  function index(id) {
    if (!ids.has(id)) ids.set(id, ids.size);
    return ids.get(id);
  }
  for (const id of ids.keys()) {
    const mod = modules.get(id);
    if (!mod || mod.analysis_complete === false || mod.module_type !== 'javascript') return null;
    rows.push([mod.content_hash, mod.static_imports.map(edge => index(edge.resolved_id)),
      mod.dynamic_imports.map(edge => edge.resolved_ids?.map(index))]);
  }
  return {ids, digest: createHash('sha256').update(JSON.stringify(rows)).digest('hex')};
}

// Only the build which installs the init-aware constructor may use this
// boundary. Keep the original dynamic-import and prototype facts intact.
export function inspectorRendererContract(graph) {
  if (graph.root_entries.length !== 1 || graph.external_modules.length) return null;
  const entry = graph.modules[graph.root_entries[0]];
  if (entry?.renderer_construction_sites.length !== 1 || entry.analysis_complete === false ||
      entry.renderer_construction_sites[0].constructor_name !== 'WebGPURenderer' ||
      entry.dynamic_imports.length || entry.static_exports.length) return null;
  const imports = entry.static_imports;
  const ui = imports.find(edge => graph.modules[edge.resolved_id]?.content_hash === INSPECTOR_UI);
  if (!ui) return null;
  const modules = new Map(Object.entries(graph.modules));
  const tree = inspectorTree(modules, ui.resolved_id);
  if (tree?.digest !== INSPECTOR_TREE) return null;
  const shared = new Set([CORE, WEBGPU, TSL]);
  const callers = new Map([[entry.id, entry]]);
  for (const [id, mod] of modules) {
    // Inspector's ColorGrading imports Lut3DNode itself. When the application
    // shares it, check both resolved imports exactly as for standalone effects.
    const sharedLut = mod.content_hash === LUT_3D_NODE && imports.some(edge => edge.resolved_id === id);
    if (tree.ids.has(id) && !sharedLut) {
      if (shared.has(mod.content_hash)) callers.set(id, mod);
    } else if (id !== entry.id) {
      if (mod.analysis_complete === false || mod.dynamic_imports.length) return null;
      const deps = INSPECTOR_ADDONS.get(mod.content_hash);
      if (!deps || mod.static_imports.length !== deps.length || !deps.every(([name, hash], i) => {
        const edge = mod.static_imports[i];
        return edge.specifier === name && modules.get(edge.resolved_id)?.content_hash === hash &&
          (!shared.has(hash) || tree.ids.has(edge.resolved_id));
      })) return null;
      callers.set(id, mod);
    }
  }
  // No other way to reach Settings, mutate its extension records or pass
  // an arbitrary namespace into the retained graph loader.
  const names = [];
  for (const edge of imports) {
    if (edge.resolved_id === ui.resolved_id) {
      for (const binding of edge.imported_bindings) {
        if (binding.imported !== 'Inspector') return null;
        names.push(binding.local);
      }
    } else if (!callers.has(edge.resolved_id)) return null;
  }
  const contract = verifiedRendererConsumerContracts(callers).get(entry.id);
  if (!names.length || !contract) return null;
  for (const name of names) contract.bindings.set(name, 'renderer-inspector');
  // A dynamic forceWebGL choice can still select a GL backend at init.
  // Keep that path confined to the existing forward canvas contract.
  const inspectorCompute = entry.renderer_construction_sites[0].force_webgl === false;
  const webgpuNamespaces = new Set(), tslVec3 = new Set();
  const uniqueImports = new Map([[PROBE_GENERATOR, 'LightProbeGenerator'], [LIGHT_PROBE_GRID, 'LightProbeGrid'],
    [PROGRESSIVE, 'ProgressiveLightMap'], [TRANSFORM, 'TransformControls'],
    [GRID_HELPER, 'LightProbeGridHelper'], [DYNAMIC_LIGHTING, 'DynamicLighting'],
    [CLUSTERED_LIGHTING, 'ClusteredLighting'], [GAUSSIAN_SPLAT, 'GaussianSplat']]);
  const uniqueBindings = new Map();
  if (inspectorCompute) for (const edge of imports) {
    const hash = callers.get(edge.resolved_id)?.content_hash;
    for (const binding of edge.imported_bindings) {
      if (uniqueImports.has(hash)) uniqueBindings.set(hash, uniqueBindings.has(hash) ? null : binding);
      if (hash === WEBGPU && binding.type === 'namespace') webgpuNamespaces.add(binding.local);
      if (hash === MIKKTSPACE && binding.type === 'namespace') contract.namespaces.set(binding.local, 'mikktspace');
      if (hash === TSL && binding.imported === 'vec3') tslVec3.add(binding.local);
      if (hash === TSL && ['texture', 'mrt', 'output', 'normalWorld', 'pass'].includes(binding.imported))
        contract.bindings.set(binding.local, 'tsl-' + binding.imported);
    }
    const name = hash === SUN_LIGHT ? 'SunLight' : hash === SUN_LIGHT_NODE ? 'SunLightNode' : null;
    if (name) for (const binding of edge.imported_bindings)
      if (binding.imported === name) contract.bindings.set(binding.local, name);
  }
  // A second name or namespace could replace a retained method through an alias.
  for (const [hash, binding] of uniqueBindings) if (binding?.imported === uniqueImports.get(hash))
    contract.bindings.set(binding.local, binding.imported);
  return {entry, callers, contract: {...contract, inspectors: true, inspectorUI: true, inspectorCompute, webgpuNamespaces, tslVec3}};
}

export const RENDER_PIPELINE_EXPORTS = new Set(['RenderPipeline', 'DirectRenderPipeline', 'PostProcessing']);
export const PMREM_EXPORTS = new Set(['PMREMGenerator']);
export const CUBE_CAMERA_EXPORTS = new Set(['CubeCamera']);
export const QUAD_MESH_EXPORTS = new Set(['QuadMesh']);
// Pinned pure r186 addon modules audited to contain no prototype/global/DOM
// mutations and no renderer/canvas/controls access; their reflection reads
// (SortUtils: `new arr.constructor(len)`, OBJLoader: `Material.prototype.copy.call`,
// ktx-parse: Babel `_extends` `Object.assign.bind()`, fflate: internal worker stringify,
// DecalGeometry: `new this.constructor`, FBXLoader: `Object.assign(userData)`) cannot
// violate retained consumer contracts when hash and every resolved dependency are verified.
const PURE_ADDON_SOURCES = new Map([
  [SORT_UTILS, {name: 'SortUtils', maxImports: 0}],
  ['sha256:86c8384e269b75a21d502d438e3f0dc2e09dc61b6e6da6b81947f5b119112bf8', {name: 'OBJLoader', maxImports: 1}],
  [WORKER_POOL, {name: 'WorkerPool', maxImports: 0}],
  [KTX_PARSE, {name: 'ktx-parse', maxImports: 0}],
  [ZSTDDEC, {name: 'zstddec', maxImports: 0}],
  [COLOR_SPACES, {name: 'ColorSpaces', maxImports: 1}],
  [FFLATE, {name: 'fflate', maxImports: 0}],
  [DECAL_GEOMETRY, {name: 'DecalGeometry', maxImports: 1}],
  [NURBS_UTILS, {name: 'NURBSUtils', maxImports: 1}],
  [NURBS_CURVE, {name: 'NURBSCurve', deps: {three: 'base', '../curves/NURBSUtils.js': NURBS_UTILS}}],
  [EXR_LOADER, {name: 'EXRLoader', deps: {three: 'base', '../libs/fflate.module.js': FFLATE}}],
  [FBX_LOADER, {name: 'FBXLoader', deps: {three: 'base', '../libs/fflate.module.js': FFLATE, '../curves/NURBSCurve.js': NURBS_CURVE}}],
  [BUFFER_GEOMETRY_UTILS, {name: 'BufferGeometryUtils', maxImports: 1}],
  [GEOMETRY_UTILS, {name: 'GeometryUtils', deps: {three: 'base'}}],
  [LINE_SEGMENTS_GEOMETRY, {name: 'LineSegmentsGeometry', deps: {three: 'base'}}],
  [WIREFRAME_GEOMETRY, {name: 'WireframeGeometry2', deps: {three: 'base', './LineSegmentsGeometry.js': LINE_SEGMENTS_GEOMETRY}}],
  [WIREFRAME, {name: 'Wireframe', deps: {'three/webgpu': 'base', '../LineSegmentsGeometry.js': LINE_SEGMENTS_GEOMETRY}}],
  [EDGE_SPLIT_MODIFIER, {name: 'EdgeSplitModifier', deps: {three: 'base', '../utils/BufferGeometryUtils.js': BUFFER_GEOMETRY_UTILS}}],
  [TEAPOT_GEOMETRY, {name: 'TeapotGeometry', maxImports: 1}],
  [PCD_LOADER, {name: 'PCDLoader', maxImports: 1}],
  [GCODE_LOADER, {name: 'GCodeLoader', maxImports: 1}],
  [TDS_LOADER, {name: 'TDSLoader', maxImports: 1}],
  [SVG_LOADER, {name: 'SVGLoader', maxImports: 1}],
  [VOLUME_SLICE, {name: 'VolumeSlice', maxImports: 1}],
  [VOLUME, {name: 'Volume', deps: {three: 'base', '../misc/VolumeSlice.js': VOLUME_SLICE}}],
  [NRRD_LOADER, {name: 'NRRDLoader', deps: {three: 'base', '../libs/fflate.module.js': FFLATE, '../misc/Volume.js': VOLUME}}],
  [OBB_MATH, {name: 'OBB', maxImports: 1}],
  [USDA_PARSER, {name: 'USDAParser', maxImports: 0}],
  [USDC_PARSER, {name: 'USDCParser', maxImports: 0}],
  [USD_COMPOSER, {name: 'USDComposer', maxImports: 1}],
  [USD_LOADER, {name: 'USDLoader', deps: {three: 'base', '../libs/fflate.module.js': FFLATE, './usd/USDAParser.js': USDA_PARSER, './usd/USDCParser.js': USDC_PARSER, './usd/USDComposer.js': USD_COMPOSER}}],
  [MESHOPT_SIMPLIFIER, {name: 'meshopt_simplifier', maxImports: 0}],
  [SIMPLIFY_MODIFIER, {name: 'SimplifyModifier', deps: {three: 'base', '../libs/meshopt_simplifier.module.js': MESHOPT_SIMPLIFIER, '../utils/BufferGeometryUtils.js': BUFFER_GEOMETRY_UTILS}}],
  [CAPSULE_MATH, {name: 'Capsule', maxImports: 1}],
  [PLY_EXPORTER, {name: 'PLYExporter', maxImports: 1}],
  [STL_EXPORTER, {name: 'STLExporter', maxImports: 1}],
  [GLTF_EXPORTER, {name: 'GLTFExporter', maxImports: 1}],
  [CSS2D_RENDERER, {name: 'CSS2DRenderer', maxImports: 1}],
  [CSS3D_RENDERER, {name: 'CSS3DRenderer', maxImports: 1}],
]);

// Reuse the audited addon edges, requiring the Inspector's own WebGPU
// instance wherever an ordinary addon would accept any verified base.
for (const hash of [NURBS_CURVE, FBX_LOADER, EXR_LOADER, GEOMETRY_UTILS, LINE_SEGMENTS_GEOMETRY, WIREFRAME_GEOMETRY, WIREFRAME]) {
  INSPECTOR_ADDONS.set(hash, Object.entries(PURE_ADDON_SOURCES.get(hash).deps)
    .map(([name, target]) => [name, target === 'base' ? WEBGPU : target]));
}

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
  const pureAddons = new Set();
  for (let changed = true; changed; ) {
    changed = false;
    for (const [id, mod] of modules) {
      if (pureAddons.has(id)) continue;
      const spec = PURE_ADDON_SOURCES.get(mod.content_hash);
      if (!spec) continue;
      if (spec.deps) {
        const expectedKeys = Object.keys(spec.deps);
        if (mod.static_imports.length !== expectedKeys.length) continue;
        const seen = new Set();
        const ok = mod.static_imports.every(req => {
          if (!Object.hasOwn(spec.deps, req.specifier) || seen.has(req.specifier)) return false;
          seen.add(req.specifier);
          const need = spec.deps[req.specifier];
          return need === 'base'
            ? bases.has(req.resolved_id)
            : pureAddons.has(req.resolved_id) && modules.get(req.resolved_id)?.content_hash === need;
        });
        if (!ok || seen.size !== expectedKeys.length) continue;
      } else {
        if (mod.static_imports.length !== spec.maxImports) continue;
        if (!mod.static_imports.every(request => bases.has(request.resolved_id))) continue;
      }
      pureAddons.add(id);
      changed = true;
    }
  }
  const ktx2Candidates = new Set();
  for (const [id, mod] of modules) {
    if (mod.content_hash !== KTX2_LOADER || mod.static_imports.length !== 5) continue;
    const expected = new Map([
      ['three', rid => bases.has(rid)],
      ...ktx2Helpers.map(([name, hash]) => [name, rid => pureAddons.has(rid) && modules.get(rid)?.content_hash === hash]),
    ]);
    const seen = new Set();
    if (mod.static_imports.every(req => {
      const check = expected.get(req.specifier);
      if (!check || seen.has(req.specifier) || !check(req.resolved_id)) return false;
      seen.add(req.specifier); return true;
    }) && seen.size === expected.size) ktx2Candidates.add(id);
  }
  const ktx2Boundary = ktx2Candidates.size > 0 && [...modules].some(([id, mod]) =>
    !bases.has(id) && !ktx2Candidates.has(id) && !pureAddons.has(id) &&
    mod.routing_facts?.has_opaque_gl_escapes);
  const ktx2Loaders = ktx2Boundary ? ktx2Candidates : new Set();
  const guiCandidates = new Set();
  for (const [id, mod] of modules) {
    if (mod.content_hash === LIL_GUI && mod.static_imports.length === 0) guiCandidates.add(id);
  }
  // Activate lil-gui consumer contract only when an application imports the
  // pinned zero-dependency lil-gui build alongside verified passes/controls or
  // an opaque-call-argument boundary (e.g. gui.add(renderer, 'toneMappingExposure')).
  const guiBoundary = guiCandidates.size > 0 && (passes.size > 0 || controls.size > 0 || [...modules].some(([id, mod]) =>
    !bases.has(id) && !guiCandidates.has(id) && !pureAddons.has(id) &&
    mod.routing_facts?.escapes?.some(escape => escape.reason === 'opaque-call-argument')));
  const guis = guiBoundary ? guiCandidates : new Set();
  // These unchanged modules can also be external boundaries in a linked
  // application ownership proof. Transformed passes/computations keep their
  // separate source-analysis requirements and are deliberately not included.
  contracts.retainedSources = new Map([...controls].map(([id, source]) => [id, {...source}]));
  for (const id of inspectors)
    contracts.retainedSources.set(id, {name: 'RendererInspector', role: 'renderer-inspector'});
  for (const id of ktx2Loaders)
    contracts.retainedSources.set(id, {name: 'KTX2Loader', role: 'ktx2-loader'});
  for (const id of guis)
    contracts.retainedSources.set(id, {name: 'GUI', role: 'gui'});
  contracts.pureAddonSources = pureAddons;
  const cssRenderers = new Map();
  for (const id of pureAddons) {
    const hash = modules.get(id)?.content_hash;
    if (hash === CSS2D_RENDERER) cssRenderers.set(id, 'CSS2DRenderer');
    else if (hash === CSS3D_RENDERER) cssRenderers.set(id, 'CSS3DRenderer');
  }
  if (!controls.size && !passes.size && !computations.size && !inspectors.size && !pipelines.size && !pmrems.size && !cubeCameras.size && !quadMeshes.size && !ktx2Loaders.size && !guis.size) return contracts;

  const role = (id, name) => inspectors.has(id) && name === 'RendererInspector' ? 'renderer-inspector' :
    ktx2Loaders.has(id) && name === 'KTX2Loader' ? 'ktx2-loader' :
    guis.has(id) && (name === 'GUI' || name === 'default') ? 'gui' :
    cssRenderers.get(id) === name ? 'css-renderer' :
    computations.has(id) && name === 'GPUComputationRenderer' ? 'gpu-computation' :
    pipelines.has(id) && RENDER_PIPELINE_EXPORTS.has(name) ? 'render-pipeline' :
    pmrems.has(id) && PMREM_EXPORTS.has(name) ? 'pmrem-generator' :
    cubeCameras.has(id) && CUBE_CAMERA_EXPORTS.has(name) ? 'cube-camera' :
    quadMeshes.has(id) && QUAD_MESH_EXPORTS.has(name) ? 'quad-mesh' :
    passes.get(id)?.exports[name] ?? (controls.get(id)?.name === name ? controls.get(id).role :
    (pureAddons.has(id) || passes.has(id) && !Object.keys(passes.get(id).exports).length) && name.endsWith('Loader') ? 'pure-loader' :
    bases.has(id) && BASE_EXPORTS.has(name) ? 'base' :
    bases.has(id) && name === 'WebGPURenderer' ? 'webgpu' :
    bases.has(id) && name === 'WebGLRenderer' ? 'webgl' : null);
  const baseNamespaceRole = id => [
    ...(pipelines.has(id) ? ['pipeline'] : []),
    ...(pmrems.has(id) ? ['pmrem'] : []),
    ...(quadMeshes.has(id) ? ['quad'] : []),
    'base',
  ].join('-');
  for (const [id, mod] of modules) {
    // These exact implementations are the audited contract, not its callers.
    if (bases.has(id) || controls.has(id) || passes.has(id) || computations.has(id) || inspectors.has(id) || ktx2Loaders.has(id) || guis.has(id) || pureAddons.has(id)) continue;
    const bindings = new Map(), namespaces = new Map(), reexports = new Set();
    for (const request of mod.static_imports) {
      for (const binding of request.imported_bindings ?? []) {
        if (binding.type === 'namespace') {
          if (controls.has(request.resolved_id)) namespaces.set(binding.local, controls.get(request.resolved_id).role);
          else if (computations.has(request.resolved_id)) namespaces.set(binding.local, 'gpu-computation');
          else if (inspectors.has(request.resolved_id)) namespaces.set(binding.local, 'renderer-inspector');
          else if (ktx2Loaders.has(request.resolved_id)) namespaces.set(binding.local, 'ktx2-loader');
          else if (guis.has(request.resolved_id)) namespaces.set(binding.local, 'gui');
          else if (cssRenderers.has(request.resolved_id)) namespaces.set(binding.local, 'css-renderer');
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
