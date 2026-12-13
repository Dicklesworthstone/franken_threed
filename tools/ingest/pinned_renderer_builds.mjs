import { createHash } from 'node:crypto';
import { loaderModuleHash } from './three_loader_resources.mjs';

// Immutable r186 build bytes, also recorded in evidence/01.1/build_sha256.txt.
// A path or a matching export name cannot establish a library boundary.
const BUILDS = new Map([
  ['three.core.js', '9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6'],
  ['three.module.js', '9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea'],
  ['three.webgpu.js', 'a78400fa1d359e81fcc12b84ed0a89a7fbecb4b8373e28ae8f9d2b11f6ea13bc'],
  ['three.tsl.js', '6e6b92d8ce467818944f73815a96abadc6392fb34de577d479a23810b6aeeed0'],
  ['three.webgpu.nodes.js', 'a6a3a3b59fff0496783cd77162f1733141af31d4b596a5a77004b4f1790d53f6'],
]);

function buildName(id) {
  return id?.startsWith('file:') ? /\/build\/([^/]+)$/.exec(new URL(id).pathname)?.[1] : undefined;
}

// Check the actual transform input. An earlier plugin can change the bytes
// after graph admission, even when the resolved URL is still the pinned one.
export function isPinnedRendererSource(id, code) {
  const expected = BUILDS.get(buildName(id));
  return expected !== undefined && createHash('sha256').update(code).digest('hex') === expected;
}

// Loader discovery also runs during a plain bundle without a prebuilt graph.
// The verified r186 renderer modules import and re-export one relative core.
// Check its actual resolution in this importer before using loader semantics.
export function createCoreLoaderBuildCheck(readHash, resolveImport) {
  const cache = new Map();
  function ownsLoaders(id) {
    if (cache.has(id)) return cache.get(id);
    const name = buildName(id);
    if (!BUILDS.has(name) || name === 'three.tsl.js') return false;
    let verified = readHash(id) === 'sha256:' + BUILDS.get(name);
    if (verified && name !== 'three.core.js') {
      const sibling = new URL('./three.core.js', id).href;
      verified = resolveImport(id, './three.core.js') === sibling && ownsLoaders(sibling);
    }
    cache.set(id, verified);
    return verified;
  }
  // A project-local addon must use the same pinned FileLoader as the host
  // hooks. Check each import in its own scope, including import-map redirects.
  ownsLoaders.gui = id => id.startsWith('file:') && new URL(id).pathname.endsWith('/examples/jsm/libs/lil-gui.module.min.js') &&
    readHash(id) === 'sha256:5e31e7fc4d3a1268550b948463eabe06c7a6c03c158ccb99c78616d2c9682518';
  const addons = new Map();
  ownsLoaders.addon = id => {
    if (!id?.startsWith('file:')) return null;
    if (addons.has(id)) return addons.get(id);
    const name = /\/examples\/jsm\/loaders\/(\w+)\.js$/.exec(new URL(id).pathname)?.[1];
    if (!LOADER_HASHES.has(name)) return null;
    const result = verifyAddon(id, name) ? (LOADER_EXPORTS.get(name) ?? name) : null;
    addons.set(id, result);
    return result;
  };
  function verifyAddon(id, name) {
    if (readHash(id) !== 'sha256:' + LOADER_HASHES.get(name)) return false;
    // The deprecated aliases delegate to a sibling with its own import scope.
    if (name === 'RGBELoader' || name === 'USDZLoader') {
      const target = name === 'RGBELoader' ? 'HDRLoader' : 'USDLoader';
      const specifier = './' + target + '.js';
      const sibling = resolveImport(id, specifier);
      return sibling === new URL(specifier, id).href && ownsLoaders.addon(sibling) === target;
    }
    const webgpu = name === 'MaterialXLoader';
    const three = resolveImport(id, webgpu ? 'three/webgpu' : 'three');
    if (!three?.startsWith(new URL('../../../build/', id).href) || !ownsLoaders(three)) return false;
    if (webgpu && buildName(three) !== 'three.webgpu.js') return false;
    return verifyImports(id, LOADER_IMPORTS.get(name) ?? [], three, new URL('../', id).href);
  }
  function verifyImports(id, imports, three, root) {
    for (const specifier of imports) {
      const url = resolveImport(id, specifier);
      if (specifier === 'three' || specifier === 'three/webgpu') {
        if (url !== three) return false;
        continue;
      }
      if (specifier === 'three/tsl') {
        if (url !== new URL('./three.tsl.js', three).href ||
            readHash(url) !== 'sha256:' + BUILDS.get('three.tsl.js') ||
            resolveImport(url, 'three/webgpu') !== three) return false;
        continue;
      }
      // Different relative spellings can name one helper (ColladaParser,
      // MaterialXLog). Resolve each edge before looking up its canonical pin.
      if (url !== new URL(specifier, id).href || !url.startsWith(root)) return false;
      const helper = HELPERS.get(url.slice(root.length));
      if (!helper || readHash(url) !== 'sha256:' + helper[0] ||
          !verifyImports(url, helper.slice(1), three, root)) return false;
    }
    return true;
  }
  return ownsLoaders;
}

// Exact r186 source modules in examples/jsm. The loader's Three import is
// checked above. Each helper records its hash followed by all its imports.
const LOADER_EXPORTS = new Map([['3DMLoader', 'Rhino3dmLoader'], ['3MFLoader', 'ThreeMFLoader']]);
const LOADER_HASHES = new Map([
  ['FBXLoader', '7fb8586158a2cf98477b2ee40a82ebec10a81040c70369bb177043375c355322'],
  ['ColladaLoader', 'b150c67c4bf98ed1eec3cf291e1bd00fc53016488bcefadd7a24f659e86e52d9'],
  ['KMZLoader', '26d2f8e77c60312979da205030865b371e217e76ed8bdeaca79b063257c7a93e'],
  ['NRRDLoader', 'd5d8caeba4bd6ec7a04a79da2147e649c23d26a82e9f8cc81c32b7d20a2edb74'],
  ['TIFFLoader', 'c166ff39d8ff1c4bf6c38d2d355f5d5e29516cde712eebee827a0a131cee57a0'],
  ['VRMLLoader', '731e9e9e993f81d6a641862ec68d6d329be17274880544aa8da245fc6b189361'],
  ['GaussianSplatPLYLoader', '072def58e1c9d081bb5b3ce2641a652d1075f3a45d778874a38a765cfcd1dd60'],
  ['SPLATLoader', '5b0557e7604c74c61b236e452f44b43f160a201a1f6517c99cd29a59b83ac703'],
  ['SPZLoader', 'c6f0db88ffbffe2fbd682f520940f63880b7e75edf0911194b0d82ecfd7d78fe'],
  ['KSPLATLoader', '261e89bdcf46f3b3b0f418f598822b9fa1f8b9104fb27ad6ad0b29adcceed456'],
  ['USDLoader', '2fc767b02d8f8e7c30610f4daef50a09c0616cf23d2a455473a6ef12d4477ae9'],
  ['USDZLoader', '15f6a71479324d99ac12bd9951ee718178c091985559c3c0563225fd911f764b'],
  ['MaterialXLoader', '9e4b238e92b35eeb35ce049c29392a0d0316b4b5ca7481c339f97976107c22c0'],
  ['HDRCubeTextureLoader', 'd67fcb9ec88e27736b55cfd591f86ed8529e61fc5a923328ee52cb499c753407'],
  ['RGBELoader', '6c08f9c441040a61a188ad7711078da4df48f8c5ac3b3725dd6f10ac9ff81162'],
  ['HDRLoader', '0986b578f9acd14cec74e5ee85e07f45e681b40bcd229a601a0391201f9b5ff1'],
  ['IESLoader', '7eebc9cdc4020fafca85bea7d1b26877e9ccf7d3d8928f7ae4344f379d33de57'],
  ['SVGLoader', 'a58536582ec55d41d9ed8bedaf0633398cf9004110cb4a9741d572bded4a3129'],
  ['MD2Loader', '6b63e78ba7c109030bc341442a4704aaacf599e50f47524ca15eff92d94ff7a7'],
  ['MDDLoader', '6a3f8494e46d636c6a874b789d9bbc80dafd9fc1594e06abda0d1f6ffe94065e'],
  ['PVRLoader', '4e61e0da18ccd3b3aee323320c44270a0eb1b52abf68bf364dfee6ac5fe676ec'],
  ['LUTImageLoader', 'c8040476e51bf948317b8161a1c3f8e795ebcdbcdd70055c2f00619841760cf4'],
  ['STLLoader', '023ed97f848b633d8bcd53d4db3b996d29d0c644088700691297c552257d480b'],
  ['PLYLoader', '67b8c1015209b89081a92fdd69dc9df4a61284c3e9f8bb5380e441e4c64e5111'],
  ['OBJLoader', '86c8384e269b75a21d502d438e3f0dc2e09dc61b6e6da6b81947f5b119112bf8'],
  ['PCDLoader', '776232b808ba62d660cbbd78b5661c8418d26479a1cdf58d66f465e21e594a1b'],
  ['XYZLoader', 'e19780545ea436de1848dea2b6b54a226e82657c9c167ed91584e6bd6b3dcb8e'],
  ['BVHLoader', '597e148c7afb516db8522ac0d0cb05f775c13aaf665623fa25b17abbcd55e3ba'],
  ['GCodeLoader', '47ae92508ba78c4148b3a3ee9182a2f47c4ca8bf3cc622d49dd29cdfb9a579c7'],
  ['PDBLoader', 'c01fc4af47f302f8d7ff4715be43c2a0a55f7901aeaaf44ef9ad9cb55a49f894'],
  ['DDSLoader', '500c12d19c791a8e8177137e67cbfc63357de1b3e1afe87b4805c09ab6b56c6b'],
  ['KTXLoader', '078f7ef250de3dfd00c79f0a405eb5d30ed543b0943aa8da8cef76b57ab327ab'],
  ['TGALoader', 'da4cfa0c050b8076a63596f36f6e5a54a4a8271774a5301482996be030505c43'],
  ['VOXLoader', 'c632abb3f0c9e4df3c0385c9d56d5fd8926b49445eafdc5f1f63ab33dd162cf5'],
  ['LUTCubeLoader', 'a1b65ae4f6a27c636feefdf9d29acd3af0d97729c058b9bf6522e13a5836dffc'],
  ['LUT3dlLoader', '8efe28ea296f2d8b1c98a8e5fe289f0a522eb48b7d89ec47beda2b85441745a4'],
  ['TDSLoader', '44ddcadff60e929f39bdf4aaca13b2315baea19169cfca3527507d10c77e557e'],
  ['LDrawLoader', 'dbc5877629f24f8a740152cc25b4d2acb1adae698278d4b380338626186451d5'],
  ['MTLLoader', 'f1f8f0c6fcfa09671cb609954ea436521d835606853c110c5aff2dc8188f5e61'],
  ['AMFLoader', '79a321834200d8b7029bd3c6e08df8d6f86bf78150e5fd3e6b36e76d82dc4d7d'],
  ['VTKLoader', 'bc93507bd4fe08ff625115d2b685b11f518119a2f5ae24cea614eeb60fdc3555'],
  ['3MFLoader', '7282b67069807190795a3382d01a0bfddeaa6ea77867977072703aefd8b88bd6'],
  ['EXRLoader', '1355b32a2ee1226bffd0f96558f3d21e300832813ab70d51ec971025ebc34d5d'],
  ['GLTFLoader', '131c0f78c01d19368ae495caa65b3adaa10487810a36a05bb5901b769a35ac16'],
  ['FontLoader', 'a8d78ab85e596ef6c274023ee165520000f010011553dbfafe5c966387aca3d8'],
  ['UltraHDRLoader', 'fd67cf0e861d9f4eeb02e3b5acc62896658edafb6410eb4fc4c178352c0a6971'],
  ['DRACOLoader', loaderModuleHash('DRACOLoader')],
  ['KTX2Loader', loaderModuleHash('KTX2Loader')],
  ['3DMLoader', loaderModuleHash('3DMLoader')],
]);
const LOADER_IMPORTS = new Map([
  ['HDRCubeTextureLoader', ['../loaders/HDRLoader.js']],
  ['EXRLoader', ['../libs/fflate.module.js']],
  ['AMFLoader', ['../libs/fflate.module.js']],
  ['VTKLoader', ['../libs/fflate.module.js']],
  ['3MFLoader', ['../libs/fflate.module.js', '../utils/BufferGeometryUtils.js']],
  ['GLTFLoader', ['../utils/BufferGeometryUtils.js', '../utils/SkeletonUtils.js']],
  ['KTX2Loader', ['../utils/WorkerPool.js', '../libs/ktx-parse.module.js', '../libs/zstddec.module.js', '../math/ColorSpaces.js']],
  ['3DMLoader', ['../loaders/EXRLoader.js']],
  ['FBXLoader', ['../libs/fflate.module.js', '../curves/NURBSCurve.js']],
  ['ColladaLoader', ['../loaders/TGALoader.js', './collada/ColladaParser.js', './collada/ColladaComposer.js']],
  ['KMZLoader', ['../loaders/ColladaLoader.js', '../libs/fflate.module.js']],
  ['NRRDLoader', ['../libs/fflate.module.js', '../misc/Volume.js']],
  ['TIFFLoader', ['../libs/utif.module.js']],
  ['VRMLLoader', ['../libs/chevrotain.module.min.js']],
  ['GaussianSplatPLYLoader', ['./PLYLoader.js', '../utils/GaussianSplatUtils.js']],
  ['SPLATLoader', ['../utils/GaussianSplatUtils.js']],
  ['SPZLoader', ['../libs/fflate.module.js', '../libs/zstddec.module.js', '../utils/GaussianSplatUtils.js']],
  ['KSPLATLoader', ['../utils/GaussianSplatUtils.js']],
  ['USDLoader', ['../libs/fflate.module.js', './usd/USDAParser.js', './usd/USDCParser.js', './usd/USDComposer.js']],
  ['MaterialXLoader', ['./materialx/MaterialXDocument.js', './materialx/MaterialXLog.js', './materialx/MaterialXArchive.js']],
]);
export const FFLATE_SHA256 = '209a4412eb48ce609edb4391992a792ffcc3983d30ee7e2b0b89a8c470f3cd8a';
const HELPERS = new Map([
  ['curves/NURBSCurve.js', ['bef2607618a7778455e71a1f0bd206951c382d313e2e245808cc7d3533d60fb6', 'three', '../curves/NURBSUtils.js']],
  ['curves/NURBSUtils.js', ['c6bd7c4137d585098923f189687898ea3e8762ea3ecbe255d749a56353894379', 'three']],
  ['libs/chevrotain.module.min.js', ['026047366a9bdd0961eb79857fd5d84db204589942193012aabe7e3bee381045']],
  ['libs/fflate.module.js', [FFLATE_SHA256]],
  ['libs/ktx-parse.module.js', ['f40c491f6c44dde511268121f778a0050e73b1a15fd844c1ae2c78c73213eafc']],
  ['libs/utif.module.js', ['728b196cb49f7349abc4055df9ad8e1e99f93fddeb22e1fb2334436c9997adeb']],
  ['libs/zstddec.module.js', ['5cbf818e842628a4464e748594a6deae18ceddda3c2f541e7b3a0ff5fc7611e2']],
  ['loaders/EXRLoader.js', [LOADER_HASHES.get('EXRLoader'), 'three', '../libs/fflate.module.js']],
  ['loaders/HDRLoader.js', [LOADER_HASHES.get('HDRLoader'), 'three']],
  ['loaders/PLYLoader.js', [LOADER_HASHES.get('PLYLoader'), 'three']],
  ['loaders/TGALoader.js', [LOADER_HASHES.get('TGALoader'), 'three']],
  ['loaders/ColladaLoader.js', [LOADER_HASHES.get('ColladaLoader'), 'three', ...LOADER_IMPORTS.get('ColladaLoader')]],
  ['loaders/collada/ColladaComposer.js', ['d96f4dcf36bc6a30a4d385bce511ed10e27893d1824074daa97ac863df1232e8', 'three', './ColladaParser.js']],
  ['loaders/collada/ColladaParser.js', ['d9532ab17f1d9e2919deba8029d759d5dcaed2f21195ded9e29491f719b1a0c6', 'three']],
  ['loaders/materialx/MaterialXArchive.js', ['0a64017cbcd445d16e9445fcbc397d28bca6bac90d84369fdf9d535379710d23', '../../libs/fflate.module.js']],
  ['loaders/materialx/MaterialXDocument.js', ['54731ec10e10f490631e8a368fd02287c717fb1f7c72ad6c1e3c108e971e6346', 'three/webgpu', 'three/tsl', './MaterialXLog.js', './compile/MaterialXCompileRegistry.js', './parse/MaterialXParser.js', './MaterialXSurfaceMappings.js', './MaterialXNodeLibrary.js', './MaterialXHextile.js', './MaterialXUtils.js']],
  ['loaders/materialx/MaterialXHextile.js', ['c5b66db6dbef89dd938fd3c9a4d2556d1f9910ac75622e42cad6a6ed439da542', 'three/tsl']],
  ['loaders/materialx/MaterialXLog.js', ['8f4d2cef9a8990e524ff5364bdc7ea5edb59e82166215bef6c36b0a19bf003e4']],
  ['loaders/materialx/MaterialXNodeLibrary.js', ['024f1b090963e1ec3ebd1d3233b35439d8412f7a837dd652deb4240f2bc0761b', 'three/tsl', './MaterialXUtils.js']],
  ['loaders/materialx/MaterialXSurfaceMappings.js', ['3d4d1221f120adfe3a26001fce1e9a5666e14d1cad6512c16dc61d2c9120b178', 'three/webgpu', './MaterialXLog.js', 'three/tsl']],
  ['loaders/materialx/MaterialXUtils.js', ['11e66d3a2923d7f24122f66c0e88d43f6f7e23c1771ded27dcdcd89843c9a3ce', 'three/tsl']],
  ['loaders/materialx/compile/MaterialXCompileRegistry.js', ['f2ca815c556878a06a05433c01833bc13418b8154b4ddd634840935893d8a9c4', 'three/tsl', '../MaterialXUtils.js', '../MaterialXLog.js']],
  ['loaders/materialx/parse/MaterialXParser.js', ['870232db7c2264d4ff23d7c5a46486833e1f3522e873e3cf33faff478b36dab9']],
  ['loaders/usd/USDAParser.js', ['de0fdef9cf8d392a4799b73b64adb678c1324176366635de47d1c738e315de0a']],
  ['loaders/usd/USDCParser.js', ['636747f63b4e118d67f0b6336cb0986cee616e87951e368b1c14948018d5df8e']],
  ['loaders/usd/USDComposer.js', [loaderModuleHash('usd/USDComposer'), 'three']],
  ['math/ColorSpaces.js', ['cc35c01c793cd17ccded7bc8142abffd3ce0d60dd6de8d5d216983bd05aee262', 'three']],
  ['misc/Volume.js', ['6edcc5dfa6b2a377fde2345e65374ddbe92f365d91150ca27f578a0a35c217ea', 'three', '../misc/VolumeSlice.js']],
  ['misc/VolumeSlice.js', ['2490d903e4c30cb84a0f7d769b6c6e4da5963bbb75495e3f41947769b65f9c30', 'three']],
  ['utils/BufferGeometryUtils.js', ['9fb63427ce6641fa14fd0baff9cc4d1b5f9c3d85fd084bf2e90e803c44ec1797', 'three']],
  ['utils/GaussianSplatUtils.js', ['4b9b010149b3e1a7673de37638365e937e005a03ba706e4cd81301b717d30f54', 'three']],
  ['utils/SkeletonUtils.js', ['b1632a703206c3d830de9fcbe515696770d04b71a15ee6b50afa6d2c3298c86f', 'three']],
  ['utils/WorkerPool.js', ['5ac7095fd566bc9ae48376055fd66edf27cb9ebbf9e1269dc206bfd4933ae9eb']],
]);

/** A renderer build owns its internal native calls only when its resolved
 * dependencies are the pinned modules from the same distribution. Keep full
 * module URLs as identities, including when two installations have equal bytes.
 */
export function pinnedRendererBuilds(modules) {
  const candidates = new Map();
  for (const mod of modules) {
    if (!mod.id?.startsWith('file:') || mod.analysis_complete === false ||
        mod.dynamic_imports?.length || !Array.isArray(mod.static_imports)) continue;
    const expected = BUILDS.get(buildName(mod.id));
    if (expected && mod.content_hash === 'sha256:' + expected) candidates.set(mod.id, mod);
  }

  const verified = new Set();
  // The pinned modules have three dependency levels: core, renderers, then TSL.
  function verify(id) {
    if (verified.has(id)) return true;
    const mod = candidates.get(id);
    if (!mod) return false;
    const name = new URL(id).pathname.split('/').at(-1);
    const dependency = name === 'three.core.js' ? null :
      name === 'three.tsl.js' ? './three.webgpu.js' : './three.core.js';
    if (dependency === null) {
      if (mod.static_imports.length) return false;
    } else {
      const sibling = new URL(dependency, id).href;
      const specifier = name === 'three.tsl.js' ? 'three/webgpu' : dependency;
      if (!mod.static_imports.length || !mod.static_imports.every(request =>
          request.specifier === specifier && request.resolved_id === sibling) || !verify(sibling)) return false;
    }
    verified.add(id);
    return true;
  }
  for (const id of candidates.keys()) verify(id);
  return verified;
}
