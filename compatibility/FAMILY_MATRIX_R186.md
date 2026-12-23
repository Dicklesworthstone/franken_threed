# Three.js r186 Feature-Family & Host/Dependency Matrix (Plan §5.12)

> Source commit: `148ef33ecb6d2502ff796d4554abd1549c95d519` (Three.js `0.186.0`).
> Inventory/reconciliation only — **not** an implementation or compatibility completion claim.

- **Families:** 27
- **Total manifest symbol records:** 3647
- **Mapped records:** 3647
- **Unmapped (blocking):** 0
- **Intrinsic native-backend records:** 32
- **Vendored `examples/jsm/libs/` entries:** 18
- **External CDN import-map packages in examples:** 25

## 1. Feature Families

| Family ID | Modules | Symbols | Native-Backend | Unit-Tested / Untested | Default Owner Route | Host Prerequisites |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `package-module-apis` | 5 | 914 | 0 | 213 / 701 | `retained-js-facade` | none |
| `math-numeric` | 35 | 64 | 0 | 48 / 16 | `specialized-webgpu-or-wasm` | none |
| `scene-graph-core` | 24 | 24 | 0 | 21 / 3 | `general-webgpu-with-wasm` | none |
| `geometry-attributes` | 68 | 107 | 1 | 51 / 56 | `general-webgpu` | webgl2, webgpu-or-webgl2 |
| `curves-shapes-modifiers` | 29 | 56 | 0 | 16 / 40 | `retained-js-or-wasm` | none |
| `cameras-views-output` | 6 | 6 | 0 | 6 / 0 | `general-webgpu` | webgpu-or-webgl2 |
| `animation-deformation` | 20 | 31 | 0 | 15 / 16 | `general-webgpu-with-compute` | webgpu-or-webgl2 |
| `materials-render-state` | 16 | 33 | 0 | 14 / 19 | `general-webgpu` | webgpu-or-webgl2 |
| `physical-shading-color` | 8 | 18 | 0 | 15 / 3 | `general-webgpu` | webgpu-or-webgl2 |
| `lights-environments-shadows` | 53 | 63 | 0 | 12 / 51 | `general-webgpu` | webgpu-or-webgl2 |
| `textures-media` | 21 | 28 | 1 | 15 / 13 | `general-webgpu` | dom-canvas, gpu-compressed-texture-format, html-media-decode, image-or-video-decode, webgl2, webgpu-or-webgl2 |
| `webgl-renderer-contract` | 46 | 47 | 26 | 7 / 40 | `exact-backend-when-native-observed` | webgl2 |
| `modern-renderer-backends` | 108 | 166 | 0 | 0 / 166 | `general-or-specialized-webgpu` | webgpu |
| `tsl-nodes-compute` | 311 | 1094 | 0 | 3 / 1091 | `general-webgpu` | webgpu |
| `legacy-dynamic-shaders` | 187 | 224 | 0 | 6 / 218 | `general-webgpu-program-or-exact-backend` | webgpu-or-webgl2 |
| `postprocessing-effects` | 35 | 37 | 0 | 0 / 37 | `general-webgpu-or-retained-js` | webgpu-or-webgl2 |
| `model-geometry-loaders` | 68 | 154 | 0 | 19 / 135 | `retained-js-with-codecs` | network-or-file-input |
| `texture-image-loaders` | 24 | 271 | 0 | 7 / 264 | `retained-js-with-codecs` | image-or-video-decode, network-or-file-input |
| `gltf-material-extensions` | 2 | 2 | 0 | 1 / 1 | `retained-js-loader-new-webgpu-render` | network-or-file-input |
| `exporters-serialization` | 11 | 14 | 0 | 5 / 9 | `retained-js` | blob-or-file-api, network-or-file-input |
| `controls-interaction` | 15 | 17 | 0 | 0 / 17 | `retained-js` | dom-pointer-keyboard-events |
| `alternate-renderers` | 4 | 13 | 0 | 0 / 13 | `retained-js` | dom-css-or-svg |
| `audio-live-media` | 6 | 6 | 0 | 5 / 1 | `retained-js` | network-or-file-input, optional-media-devices, webaudio-activation |
| `webxr-ar-vr` | 17 | 20 | 4 | 0 / 20 | `retained-js-and-exact-backend-fallback` | secure-context, webgl2, webxr-device |
| `misc-addons-physics` | 59 | 117 | 0 | 20 / 97 | `retained-js-or-specialized-wasm` | none |
| `inspector-tooling-editor` | 51 | 116 | 0 | 0 / 116 | `retained-js-with-observer-hooks` | dom-canvas, dom-ui |
| `deployment-workers-env` | 5 | 5 | 0 | 0 / 5 | `retained-js-or-browser-adapter` | optional-shared-array-buffer, optional-worker-offscreen-canvas, worker-or-offscreen-canvas |

## 2. Vendored Libraries (`examples/jsm/libs/`)

| Entry | Kind | Version | License |
| --- | --- | --- | --- |
| `examples/jsm/libs/basis` | directory | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/chevrotain.module.min.js` | module | 9.0.1 | see-upstream-header |
| `examples/jsm/libs/demuxer_mp4.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/draco` | directory | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/fflate.module.js` | module | 0.8.2 | MIT |
| `examples/jsm/libs/ktx-parse.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/lil-gui.module.min.js` | module | 0.17.0 | MIT |
| `examples/jsm/libs/meshopt_clusterizer.module.js` | module | 22.1.0 | MIT |
| `examples/jsm/libs/meshopt_decoder.module.js` | module | 22.1.0 | MIT |
| `examples/jsm/libs/meshopt_simplifier.module.js` | module | 22.1.0 | MIT |
| `examples/jsm/libs/mikktspace.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/motion-controllers.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/potpack.module.js` | module | pinned-in-r186 | ISC |
| `examples/jsm/libs/stats.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/surfaceNet.js` | module | pinned-in-r186 | MIT |
| `examples/jsm/libs/tween.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/utif.module.js` | module | pinned-in-r186 | see-upstream-header |
| `examples/jsm/libs/zstddec.module.js` | module | pinned-in-r186 | see-upstream-header |

## 3. External Import-Map Packages Referenced by Examples

| Specifier | Version | Examples | URL |
| --- | --- | ---: | --- |
| `3d-tiles-renderer` | 0.4.27 | 1 | `https://cdn.jsdelivr.net/npm/3d-tiles-renderer@0.4.27/build/index.js` |
| `3d-tiles-renderer/core/plugins` | 0.4.27 | 1 | `https://cdn.jsdelivr.net/npm/3d-tiles-renderer@0.4.27/build/index.core-plugins.js` |
| `3d-tiles-renderer/three/plugins` | 0.4.27 | 1 | `https://cdn.jsdelivr.net/npm/3d-tiles-renderer@0.4.27/build/index.three-plugins.js` |
| `@needle-tools/gltf-progressive` | 3.2.0 | 1 | `https://cdn.jsdelivr.net/npm/@needle-tools/gltf-progressive@3.2.0/gltf-progressive.min.js` |
| `@needle-tools/three-animation-pointer` | 1.0.7 | 1 | `https://cdn.jsdelivr.net/npm/@needle-tools/three-animation-pointer@1.0.7` |
| `@perplexdotgg/bounce` | 1.8.1 | 1 | `https://cdn.jsdelivr.net/npm/@perplexdotgg/bounce@1.8.1/build/bounce.js` |
| `@takram/three-atmosphere` | 0.19.1 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-atmosphere@0.19.1/build/index.js` |
| `@takram/three-atmosphere/shaders/bruneton` | 0.19.1 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-atmosphere@0.19.1/build/shaders/bruneton.js` |
| `@takram/three-clouds` | 0.7.6 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-clouds@0.7.6/build/index.js` |
| `@takram/three-geospatial` | 0.9.1 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-geospatial@0.9.1/build/index.js` |
| `@takram/three-geospatial-effects` | 0.6.4 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-geospatial-effects@0.6.4/build/index.js` |
| `@takram/three-geospatial/shaders` | 0.9.1 | 1 | `https://cdn.jsdelivr.net/npm/@takram/three-geospatial@0.9.1/build/shaders.js` |
| `@three.ez/batched-mesh-extensions` | 0.0.11 | 1 | `https://cdn.jsdelivr.net/npm/@three.ez/batched-mesh-extensions@0.0.11/build/webgl.js` |
| `@three.ez/simplify-geometry` | 0.0.1 | 1 | `https://cdn.jsdelivr.net/npm/@three.ez/simplify-geometry@0.0.1/build/index.js` |
| `bvh.js` | 0.0.13 | 1 | `https://cdn.jsdelivr.net/npm/bvh.js@0.0.13/build/index.js` |
| `goodrays` | 0.12.0 | 1 | `https://cdn.jsdelivr.net/npm/three-good-godrays@0.12.0/build/three-good-godrays.esm.js` |
| `meshoptimizer` | 1.1.1 | 1 | `https://cdn.jsdelivr.net/npm/meshoptimizer@1.1.1/+esm` |
| `monomorph` | 2.3.1 | 1 | `https://cdn.jsdelivr.net/npm/monomorph@2.3.1/build/monomorph.js` |
| `postprocessing` | 6.39.1 | 2 | `https://cdn.jsdelivr.net/npm/postprocessing@6.39.1/build/index.js` |
| `three-bvh-csg` | 0.0.18 | 1 | `https://cdn.jsdelivr.net/npm/three-bvh-csg@0.0.18/build/index.module.js` |
| `three-gpu-pathtracer` | 0.0.24 | 1 | `https://cdn.jsdelivr.net/npm/three-gpu-pathtracer@0.0.24/build/index.module.js` |
| `three-html-render/polyfill` | unversioned-url | 2 | `https://cdn.jsdelivr.net/npm/three-html-render/dist/polyfill.mjs` |
| `three-mesh-bvh` | 0.9.10 | 4 | `https://cdn.jsdelivr.net/npm/three-mesh-bvh@0.9.10/build/index.module.js` |
| `three-subdivide` | 1.1.5 | 1 | `https://cdn.jsdelivr.net/npm/three-subdivide@1.1.5/build/index.module.js` |
| `web-ifc` | 0.0.77 | 1 | `https://cdn.jsdelivr.net/npm/web-ifc@0.0.77/web-ifc-api.js` |
