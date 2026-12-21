#!/usr/bin/env node
/**
 * Live Chrome WebGPU vs Reference (WebGL2 / WebGPURenderer) E2E Proof for 53 Diverse
 * Unmodified Three.js r186 Flagship Workloads:
 *  - transmission                  : examples/webgl_materials_physical_transmission.html (PBR glass + HDR + 0-arg OrbitControls listener)
 *  - gltf                          : examples/webgl_loader_gltf.html (GLTF + PMREM + default-arg local helper)
 *  - car                           : examples/webgl_materials_car.html (Ferrari GLTF + RoomEnvironment + PMREM + container OrbitControls)
 *  - bloom                         : examples/webgl_postprocessing_unreal_bloom.html (EffectComposer + UnrealBloomPass + OutputPass)
 *  - gpgpu                         : examples/webgl_gpgpu_birds.html (GPUComputationRenderer ping-pong float textures)
 *  - mirror                        : examples/webgl_mirror.html (Two mutually-reflecting Reflectors + oblique frustum + mid-pass flush)
 *  - sky                           : examples/webgl_shaders_sky.html (Preetham Sky + CubeCamera + PMREMGenerator + OrbitControls)
 *  - clipping_stencil              : examples/webgl_clipping_stencil.html (Local clipping planes + stencil caps + mid-pass clearStencil)
 *  - vsm                           : examples/webgl_shadowmap_vsm.html (Variance Shadow Maps + OrbitControls)
 *  - rectarealight                 : examples/webgl_lights_rectarealight.html (RectAreaLight + LTC lookup textures)
 *  - clearcoat                     : examples/webgl_materials_physical_clearcoat.html (Clearcoat + PMREM envMap + procedural canvas textures)
 *  - taa                           : examples/webgl_postprocessing_taa.html (TAARenderPass + OutputPass + async TextureLoader)
 *  - multiple_views                : examples/webgl_multiple_views.html (Multi-viewport scissor split-screen cameras)
 *  - spotlight                     : examples/webgl_lights_spotlight.html (SpotLight projection map + shadow focus + OrbitControls)
 *  - refraction                    : examples/webgl_refraction.html (Refractor offscreen refraction + custom water shader)
 *  - pointlight_shadow             : examples/webgl_shadowmap_pointlight.html (Omnidirectional PointLight cube shadow maps)
 *  - points_sprites                : examples/webgl_points_sprites.html (Points + PointsMaterial snow sprites + fog)
 *  - webgpu_occlusion              : examples/webgpu_occlusion.html (Native WebGPURenderer + GPU occlusion queries)
 *  - webgpu_skinning               : examples/webgpu_skinning.html (Native WebGPURenderer + TSL GLTF skeletal skinning)
 *  - webgpu_backdrop               : examples/webgpu_backdrop.html (Native WebGPURenderer + TSL backdrop refraction/blur)
 *  - webgpu_mrt_mask               : examples/webgpu_mrt_mask.html (Native WebGPURenderer + MRT + RenderPipeline Gaussian blur)
 *  - webgpu_depth_texture          : examples/webgpu_depth_texture.html (Native WebGPURenderer + QuadMesh + Float DepthTexture)
 *  - webgpu_compute_texture        : examples/webgpu_compute_texture.html (Native WebGPURenderer + WebGPU compute StorageTexture)
 *  - webgpu_multiple_rendertargets : examples/webgpu_multiple_rendertargets.html (Native WebGPURenderer + MRT attachments + readback shader)
 *  - webgpu_skinning_instancing    : examples/webgpu_skinning_instancing.html (Native WebGPURenderer + instanced SkinnedMesh + RenderPipeline blur)
 *  - webgpu_lines_fat              : examples/webgpu_lines_fat.html (Native WebGPURenderer + Line2/LineMaterial fat instanced lines)
 *  - webgpu_loader_gltf_dispersion : examples/webgpu_loader_gltf_dispersion.html (Native WebGPURenderer + GLTF spectral dispersion + transmission)
 *  - webgpu_loader_gltf_transmission: examples/webgpu_loader_gltf_transmission.html (Native WebGPURenderer + Draco GLTF + UltraHDR + iridescence + transmission)
 *  - webgpu_lights_custom          : examples/webgpu_lights_custom.html (Native WebGPURenderer + 500k Points + CustomLightingModel + selective lights)
 *  - webgpu_textures_2d_array      : examples/webgpu_textures_2d-array.html (Native WebGPURenderer + DataArrayTexture slices)
 *  - webgpu_camera_array           : examples/webgpu_camera_array.html (Native WebGPURenderer + 6x6 ArrayCamera multi-viewport)
 *  - webgl_camera_array            : examples/webgl_camera_array.html (WebGLRenderer + 6x6 ArrayCamera multi-viewport)
 *  - webgpu_skinning_points        : examples/webgpu_skinning_points.html (Native WebGPURenderer + skeletal-skinned Points)
 *  - webgpu_sprites                : examples/webgpu_sprites.html (Native WebGPURenderer + Sprite + SpriteNodeMaterial)
 *  - webgpu_custom_fog_background  : examples/webgpu_custom_fog_background.html (Native WebGPURenderer + DamagedHelmet GLTF + UltraHDR + RenderPipeline ViewZ fog)
 *  - webgpu_reversed_depth_buffer  : examples/webgpu_reversed_depth_buffer.html (3 simultaneous WebGPURenderers: normal, logarithmic, reversed depth + Promise.all init)
 *  - webgpu_lights_pointlights     : examples/webgpu_lights_pointlights.html (Native WebGPURenderer + OBJLoader WaltHead + TSL vertex displacement + point lights)
 *  - webgl_mesh_batch              : examples/webgl_mesh_batch.html (WebGLRenderer + BatchedMesh + radixSort routed to WebGPU)
 *  - webgpu_loader_gltf_anisotropy : examples/webgpu_loader_gltf_anisotropy.html (Native WebGPURenderer + GLTF PBR anisotropy)
 *  - webgpu_pmrem_cubemap          : examples/webgpu_pmrem_cubemap.html (Native WebGPURenderer + PMREM cubemap prefiltering)
 *  - webgpu_textures_partialupdate : examples/webgpu_textures_partialupdate.html (Native WebGPURenderer + copyTextureToTexture partial updates)
 *  - webgpu_loader_gltf_iridescence: examples/webgpu_loader_gltf_iridescence.html (Native WebGPURenderer + GLTF PBR iridescence)
 *  - webgpu_camera                 : examples/webgpu_camera.html (Native WebGPURenderer + split-screen perspective/ortho cameras + animated CameraHelper + 10k Points)
 *  - webgpu_loader_gltf_compressed : examples/webgpu_loader_gltf_compressed.html (Native WebGPURenderer + coffeemat.glb + KTX2/Basis Universal + Meshopt + OrbitControls)
 *  - webgpu_loader_texture_ktx2    : examples/webgpu_loader_texture_ktx2.html (Native WebGPURenderer + KTX2 uncompressed/BCn/ASTC/ETC2/ETC1S/UASTC multi-viewport gallery)
 *  - webgpu_textures_2d_array_compressed: examples/webgpu_textures_2d-array_compressed.html (Native WebGPURenderer + 6-layer UASTC CompressedArrayTexture + Blob Worker + TSL depth())
 *  - webgpu_compile_async          : examples/webgpu_compile_async.html (Native WebGPURenderer + 256 MaterialX procedural noise shaders + renderer.compileAsync)
 *  - webgpu_materials_cubemap_mipmaps: examples/webgpu_materials_cubemap_mipmaps.html (Native WebGPURenderer + manual cubemap mipmaps)
 *  - webgpu_pmrem_equirectangular  : examples/webgpu_pmrem_equirectangular.html (Native WebGPURenderer + PMREM equirectangular prefiltering)
 *  - webgpu_furnace_test           : examples/webgpu_furnace_test.html (Native WebGPURenderer + PBR energy-conservation furnace test)
 *  - webgl_loader_obj              : examples/webgl_loader_obj.html (WebGLRenderer + OBJLoader male02 routed to WebGPU)
 *  - webgpu_materials_texture_manualmipmap: examples/webgpu_materials_texture_manualmipmap.html (Native WebGPURenderer + manual 2D mipmaps)
 *  - webgpu_textures_anisotropy    : examples/webgpu_textures_anisotropy.html (Native WebGPURenderer + anisotropic texture filtering split-screen)
 *
 * Usage: node tests/e2e/flagships/webgl_flagships_live.mjs [tag[,tag...]|all]
 *        node tests/e2e/flagships/webgl_flagships_live.mjs --automatic [tag[,tag...]|all]
 */

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildApplication } from '../../../tools/ingest/build_application.mjs';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '../../..');
const UPSTREAM_DIR = path.join(REPO_ROOT, 'upstream/three.js');
const EVIDENCE_DIR = path.resolve(process.env.F3D_EVIDENCE_DIR || path.join(REPO_ROOT, 'evidence'), 'flagships');
fs.mkdirSync(EVIDENCE_DIR, { recursive: true });

// Keep the expected ordinary owner independent of the build's decision.
// The source-only control is intentionally outside the forced suite.
const AUTOMATIC = {
  webgl_animation_keyframes: 'forward-studio',
  webgl_instancing_dynamic: 'forward-studio',
  webgl_animation_skinning_morph: 'forward-studio',
  webgl_shadowmap_performance: 'webgpu-materials',
  webgl_instancing_performance: 'retained-materials',
};

const FLAGSHIPS = {
  transmission: {
    tag: 'transmission',
    entryRel: 'examples/webgl_materials_physical_transmission.html',
    settleMs: 1600,
    onDemand: true,
    maxMae: 4.0,
  },
  gltf: {
    tag: 'gltf',
    entryRel: 'examples/webgl_loader_gltf.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  car: {
    tag: 'car',
    entryRel: 'examples/webgl_materials_car.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  bloom: {
    tag: 'bloom',
    entryRel: 'examples/webgl_postprocessing_unreal_bloom.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 6.0,
  },
  gpgpu: {
    tag: 'gpgpu',
    entryRel: 'examples/webgl_gpgpu_birds.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  mirror: {
    tag: 'mirror',
    entryRel: 'examples/webgl_mirror.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  sky: {
    tag: 'sky',
    entryRel: 'examples/webgl_shaders_sky.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  clipping_stencil: {
    tag: 'clipping_stencil',
    entryRel: 'examples/webgl_clipping_stencil.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  vsm: {
    tag: 'vsm',
    entryRel: 'examples/webgl_shadowmap_vsm.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  rectarealight: {
    tag: 'rectarealight',
    entryRel: 'examples/webgl_lights_rectarealight.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  clearcoat: {
    tag: 'clearcoat',
    entryRel: 'examples/webgl_materials_physical_clearcoat.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  taa: {
    tag: 'taa',
    entryRel: 'examples/webgl_postprocessing_taa.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 6.0,
  },
  multiple_views: {
    tag: 'multiple_views',
    entryRel: 'examples/webgl_multiple_views.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  spotlight: {
    tag: 'spotlight',
    entryRel: 'examples/webgl_lights_spotlight.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgpu_occlusion: {
    tag: 'webgpu_occlusion',
    entryRel: 'examples/webgpu_occlusion.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_skinning: {
    tag: 'webgpu_skinning',
    entryRel: 'examples/webgpu_skinning.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_backdrop: {
    tag: 'webgpu_backdrop',
    entryRel: 'examples/webgpu_backdrop.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_mrt_mask: {
    tag: 'webgpu_mrt_mask',
    entryRel: 'examples/webgpu_mrt_mask.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_depth_texture: {
    tag: 'webgpu_depth_texture',
    entryRel: 'examples/webgpu_depth_texture.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_compute_texture: {
    tag: 'webgpu_compute_texture',
    entryRel: 'examples/webgpu_compute_texture.html',
    settleMs: 1400,
    onDemand: true,
    isWebGPU: true,
    maxMae: 4.0,
  },
  refraction: {
    tag: 'refraction',
    entryRel: 'examples/webgl_refraction.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  pointlight_shadow: {
    tag: 'pointlight_shadow',
    entryRel: 'examples/webgl_shadowmap_pointlight.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  points_sprites: {
    tag: 'points_sprites',
    entryRel: 'examples/webgl_points_sprites.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  webgpu_multiple_rendertargets: {
    tag: 'webgpu_multiple_rendertargets',
    entryRel: 'examples/webgpu_multiple_rendertargets.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_skinning_instancing: {
    tag: 'webgpu_skinning_instancing',
    entryRel: 'examples/webgpu_skinning_instancing.html',
    settleMs: 2000,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_lines_fat: {
    tag: 'webgpu_lines_fat',
    entryRel: 'examples/webgpu_lines_fat.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_loader_gltf_dispersion: {
    tag: 'webgpu_loader_gltf_dispersion',
    entryRel: 'examples/webgpu_loader_gltf_dispersion.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_loader_gltf_transmission: {
    tag: 'webgpu_loader_gltf_transmission',
    entryRel: 'examples/webgpu_loader_gltf_transmission.html',
    settleMs: 2200,
    onDemand: false,
    isWebGPU: true,
    maxMae: 12.0,
  },
  webgpu_lights_custom: {
    tag: 'webgpu_lights_custom',
    entryRel: 'examples/webgpu_lights_custom.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_textures_2d_array: {
    tag: 'webgpu_textures_2d_array',
    entryRel: 'examples/webgpu_textures_2d-array.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_camera_array: {
    tag: 'webgpu_camera_array',
    entryRel: 'examples/webgpu_camera_array.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgl_camera_array: {
    tag: 'webgl_camera_array',
    entryRel: 'examples/webgl_camera_array.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  webgpu_skinning_points: {
    tag: 'webgpu_skinning_points',
    entryRel: 'examples/webgpu_skinning_points.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_sprites: {
    tag: 'webgpu_sprites',
    entryRel: 'examples/webgpu_sprites.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    // Accumulates sprite.userData.rotation += 0.1 * (i / l) per rAF frame (independent of Date.now()).
    maxMae: 8.0,
  },
  webgpu_custom_fog_background: {
    tag: 'webgpu_custom_fog_background',
    entryRel: 'examples/webgpu_custom_fog_background.html',
    settleMs: 2200,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_reversed_depth_buffer: {
    tag: 'webgpu_reversed_depth_buffer',
    entryRel: 'examples/webgpu_reversed_depth_buffer.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_lights_pointlights: {
    tag: 'webgpu_lights_pointlights',
    entryRel: 'examples/webgpu_lights_pointlights.html',
    settleMs: 2000,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgl_mesh_batch: {
    tag: 'webgl_mesh_batch',
    entryRel: 'examples/webgl_mesh_batch.html',
    settleMs: 1800,
    onDemand: false,
    // Rotates 1,024 batched instance matrices per rAF frame (independent of virtualTimeMs).
    maxMae: 16.0,
  },
  webgpu_loader_gltf_anisotropy: {
    tag: 'webgpu_loader_gltf_anisotropy',
    entryRel: 'examples/webgpu_loader_gltf_anisotropy.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_pmrem_cubemap: {
    tag: 'webgpu_pmrem_cubemap',
    entryRel: 'examples/webgpu_pmrem_cubemap.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_textures_partialupdate: {
    tag: 'webgpu_textures_partialupdate',
    entryRel: 'examples/webgpu_textures_partialupdate.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_loader_gltf_iridescence: {
    tag: 'webgpu_loader_gltf_iridescence',
    entryRel: 'examples/webgpu_loader_gltf_iridescence.html',
    settleMs: 2000,
    onDemand: false,
    isWebGPU: true,
    // Uses OrbitControls.autoRotate per rAF frame.
    maxMae: 20.0,
  },
  webgpu_camera: {
    tag: 'webgpu_camera',
    entryRel: 'examples/webgpu_camera.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_loader_gltf_compressed: {
    tag: 'webgpu_loader_gltf_compressed',
    entryRel: 'examples/webgpu_loader_gltf_compressed.html',
    settleMs: 2200,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_loader_texture_ktx2: {
    tag: 'webgpu_loader_texture_ktx2',
    entryRel: 'examples/webgpu_loader_texture_ktx2.html',
    settleMs: 2600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_textures_2d_array_compressed: {
    tag: 'webgpu_textures_2d_array_compressed',
    entryRel: 'examples/webgpu_textures_2d-array_compressed.html',
    settleMs: 2400,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_compile_async: {
    tag: 'webgpu_compile_async',
    entryRel: 'examples/webgpu_compile_async.html',
    settleMs: 6500,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_materials_cubemap_mipmaps: {
    tag: 'webgpu_materials_cubemap_mipmaps',
    entryRel: 'examples/webgpu_materials_cubemap_mipmaps.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_pmrem_equirectangular: {
    tag: 'webgpu_pmrem_equirectangular',
    entryRel: 'examples/webgpu_pmrem_equirectangular.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_furnace_test: {
    tag: 'webgpu_furnace_test',
    entryRel: 'examples/webgpu_furnace_test.html',
    settleMs: 1600,
    onDemand: true,
    isWebGPU: true,
    // White-furnace energy conservation test: perfect PBR spheres disappear into uniform [204,204,204].
    allowUniformReference: true,
    maxMae: 4.0,
  },
  webgl_loader_obj: {
    tag: 'webgl_loader_obj',
    entryRel: 'examples/webgl_loader_obj.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgpu_materials_texture_manualmipmap: {
    tag: 'webgpu_materials_texture_manualmipmap',
    entryRel: 'examples/webgpu_materials_texture_manualmipmap.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    // Accumulates camera lerp per rAF frame.
    maxMae: 8.0,
  },
  webgpu_textures_anisotropy: {
    tag: 'webgpu_textures_anisotropy',
    entryRel: 'examples/webgpu_textures_anisotropy.html',
    settleMs: 1600,
    onDemand: false,
    isWebGPU: true,
    // Accumulates camera lerp per rAF frame.
    maxMae: 10.0,
  },
  webgpu_struct_drawindirect: {
    tag: 'webgpu_struct_drawindirect',
    entryRel: 'examples/webgpu_struct_drawindirect.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    maxMae: 4.0,
  },
  webgpu_compute_texture_pingpong: {
    tag: 'webgpu_compute_texture_pingpong',
    entryRel: 'examples/webgpu_compute_texture_pingpong.html',
    settleMs: 1800,
    onDemand: false,
    isWebGPU: true,
    // Stateful GPU ping-pong compute simulation advances per rAF frame.
    maxMae: 10.0,
  },
  webgl_decals: {
    tag: 'webgl_decals',
    entryRel: 'examples/webgl_decals.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_fbx: {
    tag: 'webgl_loader_fbx',
    entryRel: 'examples/webgl_loader_fbx.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_matcap: {
    tag: 'webgl_materials_matcap',
    entryRel: 'examples/webgl_materials_matcap.html',
    settleMs: 2000,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_shadowmap_csm: {
    tag: 'webgl_shadowmap_csm',
    entryRel: 'examples/webgl_shadowmap_csm.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_morphtargets: {
    tag: 'webgl_morphtargets',
    entryRel: 'examples/webgl_morphtargets.html',
    settleMs: 1600,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_clipping_advanced: {
    tag: 'webgl_clipping_advanced',
    entryRel: 'examples/webgl_clipping_advanced.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lights_hemisphere: {
    tag: 'webgl_lights_hemisphere',
    entryRel: 'examples/webgl_lights_hemisphere.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lights_physical: {
    tag: 'webgl_lights_physical',
    entryRel: 'examples/webgl_lights_physical.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 6.0,
  },
  webgl_animation_skinning_blending: {
    tag: 'webgl_animation_skinning_blending',
    entryRel: 'examples/webgl_animation_skinning_blending.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 6.0,
  },
  webgl_depth_texture: {
    tag: 'webgl_depth_texture',
    entryRel: 'examples/webgl_depth_texture.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_outline: {
    tag: 'webgl_postprocessing_outline',
    entryRel: 'examples/webgl_postprocessing_outline.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_dof: {
    tag: 'webgl_postprocessing_dof',
    entryRel: 'examples/webgl_postprocessing_dof.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_ssao: {
    tag: 'webgl_postprocessing_ssao',
    entryRel: 'examples/webgl_postprocessing_ssao.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_gtao: {
    tag: 'webgl_postprocessing_gtao',
    entryRel: 'examples/webgl_postprocessing_gtao.html',
    settleMs: 2600,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_normalmap: {
    tag: 'webgl_materials_normalmap',
    entryRel: 'examples/webgl_materials_normalmap.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_envmaps: {
    tag: 'webgl_materials_envmaps',
    entryRel: 'examples/webgl_materials_envmaps.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_terrain: {
    tag: 'webgl_geometry_terrain',
    entryRel: 'examples/webgl_geometry_terrain.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_instancing_raycast: {
    tag: 'webgl_instancing_raycast',
    entryRel: 'examples/webgl_instancing_raycast.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gltf_sheen: {
    tag: 'webgl_loader_gltf_sheen',
    entryRel: 'examples/webgl_loader_gltf_sheen.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_bumpmap: {
    tag: 'webgl_materials_bumpmap',
    entryRel: 'examples/webgl_materials_bumpmap.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_subsurface_scattering: {
    tag: 'webgl_materials_subsurface_scattering',
    entryRel: 'examples/webgl_materials_subsurface_scattering.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_collada: {
    tag: 'webgl_loader_collada',
    entryRel: 'examples/webgl_loader_collada.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_displacementmap: {
    tag: 'webgl_materials_displacementmap',
    entryRel: 'examples/webgl_materials_displacementmap.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_stl: {
    tag: 'webgl_loader_stl',
    entryRel: 'examples/webgl_loader_stl.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_ply: {
    tag: 'webgl_loader_ply',
    entryRel: 'examples/webgl_loader_ply.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_shadowmap_pcss: {
    tag: 'webgl_shadowmap_pcss',
    entryRel: 'examples/webgl_shadowmap_pcss.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_collada_skinning: {
    tag: 'webgl_loader_collada_skinning',
    entryRel: 'examples/webgl_loader_collada_skinning.html',
    settleMs: 2600,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_loader_3mf: {
    tag: 'webgl_loader_3mf',
    entryRel: 'examples/webgl_loader_3mf.html',
    settleMs: 2400,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_postprocessing_procedural: {
    tag: 'webgl_postprocessing_procedural',
    entryRel: 'examples/webgl_postprocessing_procedural.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_sobel: {
    tag: 'webgl_postprocessing_sobel',
    entryRel: 'examples/webgl_postprocessing_sobel.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_unreal_bloom_selective: {
    tag: 'webgl_postprocessing_unreal_bloom_selective',
    entryRel: 'examples/webgl_postprocessing_unreal_bloom_selective.html',
    settleMs: 2000,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_postprocessing_rgb_halftone: {
    tag: 'webgl_postprocessing_rgb_halftone',
    entryRel: 'examples/webgl_postprocessing_rgb_halftone.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_transition: {
    tag: 'webgl_postprocessing_transition',
    entryRel: 'examples/webgl_postprocessing_transition.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_postprocessing_dof2: {
    tag: 'webgl_postprocessing_dof2',
    entryRel: 'examples/webgl_postprocessing_dof2.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_postprocessing_advanced: {
    tag: 'webgl_postprocessing_advanced',
    entryRel: 'examples/webgl_postprocessing_advanced.html',
    settleMs: 2600,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_postprocessing_fxaa: {
    tag: 'webgl_postprocessing_fxaa',
    entryRel: 'examples/webgl_postprocessing_fxaa.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_postprocessing_ssaa: {
    tag: 'webgl_postprocessing_ssaa',
    entryRel: 'examples/webgl_postprocessing_ssaa.html',
    settleMs: 2000,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_postprocessing_afterimage: {
    tag: 'webgl_postprocessing_afterimage',
    entryRel: 'examples/webgl_postprocessing_afterimage.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_postprocessing_3dlut: {
    tag: 'webgl_postprocessing_3dlut',
    entryRel: 'examples/webgl_postprocessing_3dlut.html',
    settleMs: 3200,
    onDemand: false,
    maxMae: 5.0,
  },
  webgl_multiple_scenes_comparison: {
    tag: 'webgl_multiple_scenes_comparison',
    entryRel: 'examples/webgl_multiple_scenes_comparison.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_animation_keyframes: {
    tag: 'webgl_animation_keyframes',
    entryRel: 'examples/webgl_animation_keyframes.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_animation_multiple: {
    tag: 'webgl_animation_multiple',
    entryRel: 'examples/webgl_animation_multiple.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_animation_skinning_morph: {
    tag: 'webgl_animation_skinning_morph',
    entryRel: 'examples/webgl_animation_skinning_morph.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_instancing_dynamic: {
    tag: 'webgl_instancing_dynamic',
    entryRel: 'examples/webgl_instancing_dynamic.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_instancing_morph: {
    tag: 'webgl_instancing_morph',
    entryRel: 'examples/webgl_instancing_morph.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_instancing_scatter: {
    tag: 'webgl_instancing_scatter',
    entryRel: 'examples/webgl_instancing_scatter.html',
    settleMs: 2400,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lines_fat: {
    tag: 'webgl_lines_fat',
    entryRel: 'examples/webgl_lines_fat.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gltf_dispersion: {
    tag: 'webgl_loader_gltf_dispersion',
    entryRel: 'examples/webgl_loader_gltf_dispersion.html',
    settleMs: 2800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_gltf_anisotropy: {
    tag: 'webgl_loader_gltf_anisotropy',
    entryRel: 'examples/webgl_loader_gltf_anisotropy.html',
    settleMs: 2600,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_gltf_variants: {
    tag: 'webgl_loader_gltf_variants',
    entryRel: 'examples/webgl_loader_gltf_variants.html',
    settleMs: 2600,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_gltf_iridescence: {
    tag: 'webgl_loader_gltf_iridescence',
    entryRel: 'examples/webgl_loader_gltf_iridescence.html',
    settleMs: 2600,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_materials_physical_transmission_alpha: {
    tag: 'webgl_materials_physical_transmission_alpha',
    entryRel: 'examples/webgl_materials_physical_transmission_alpha.html',
    settleMs: 2600,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_tonemapping: {
    tag: 'webgl_tonemapping',
    entryRel: 'examples/webgl_tonemapping.html',
    settleMs: 2600,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_geometry_text_shapes: {
    tag: 'webgl_geometry_text_shapes',
    entryRel: 'examples/webgl_geometry_text_shapes.html',
    settleMs: 2000,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_geometry_extrude_shapes: {
    tag: 'webgl_geometry_extrude_shapes',
    entryRel: 'examples/webgl_geometry_extrude_shapes.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lines_dashed: {
    tag: 'webgl_lines_dashed',
    entryRel: 'examples/webgl_lines_dashed.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_morphtargets_sphere: {
    tag: 'webgl_morphtargets_sphere',
    entryRel: 'examples/webgl_morphtargets_sphere.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_morphtargets_horse: {
    tag: 'webgl_morphtargets_horse',
    entryRel: 'examples/webgl_morphtargets_horse.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_points_billboards: {
    tag: 'webgl_points_billboards',
    entryRel: 'examples/webgl_points_billboards.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_raycaster_sprite: {
    tag: 'webgl_raycaster_sprite',
    entryRel: 'examples/webgl_raycaster_sprite.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_raycaster_texture: {
    tag: 'webgl_raycaster_texture',
    entryRel: 'examples/webgl_raycaster_texture.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_effects_stereo: {
    tag: 'webgl_effects_stereo',
    entryRel: 'examples/webgl_effects_stereo.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_effects_parallaxbarrier: {
    tag: 'webgl_effects_parallaxbarrier',
    entryRel: 'examples/webgl_effects_parallaxbarrier.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_effects_anaglyph: {
    tag: 'webgl_effects_anaglyph',
    entryRel: 'examples/webgl_effects_anaglyph.html',
    settleMs: 2200,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_modifier_edgesplit: {
    tag: 'webgl_modifier_edgesplit',
    entryRel: 'examples/webgl_modifier_edgesplit.html',
    settleMs: 2400,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_shadowmap_performance: {
    tag: 'webgl_shadowmap_performance',
    entryRel: 'examples/webgl_shadowmap_performance.html',
    settleMs: 2600,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_sprites: {
    tag: 'webgl_sprites',
    entryRel: 'examples/webgl_sprites.html',
    settleMs: 2000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_points_dynamic: {
    tag: 'webgl_points_dynamic',
    entryRel: 'examples/webgl_points_dynamic.html',
    settleMs: 2800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_interactive_cubes: {
    tag: 'webgl_interactive_cubes',
    entryRel: 'examples/webgl_interactive_cubes.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_interactive_raycasting_points: {
    tag: 'webgl_interactive_raycasting_points',
    entryRel: 'examples/webgl_interactive_raycasting_points.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_points_waves: {
    tag: 'webgl_points_waves',
    entryRel: 'examples/webgl_points_waves.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_geometry_teapot: {
    tag: 'webgl_geometry_teapot',
    entryRel: 'examples/webgl_geometry_teapot.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_geometry_text_stroke: {
    tag: 'webgl_geometry_text_stroke',
    entryRel: 'examples/webgl_geometry_text_stroke.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_3ds: {
    tag: 'webgl_loader_3ds',
    entryRel: 'examples/webgl_loader_3ds.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gcode: {
    tag: 'webgl_loader_gcode',
    entryRel: 'examples/webgl_loader_gcode.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_nrrd: {
    tag: 'webgl_loader_nrrd',
    entryRel: 'examples/webgl_loader_nrrd.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_pcd: {
    tag: 'webgl_loader_pcd',
    entryRel: 'examples/webgl_loader_pcd.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_svg: {
    tag: 'webgl_loader_svg',
    entryRel: 'examples/webgl_loader_svg.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_multiple_rendertargets: {
    tag: 'webgl_multiple_rendertargets',
    entryRel: 'examples/webgl_multiple_rendertargets.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_pmrem_test: {
    tag: 'webgl_pmrem_test',
    entryRel: 'examples/webgl_pmrem_test.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_postprocessing_backgrounds: {
    tag: 'webgl_postprocessing_backgrounds',
    entryRel: 'examples/webgl_postprocessing_backgrounds.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing_sao: {
    tag: 'webgl_postprocessing_sao',
    entryRel: 'examples/webgl_postprocessing_sao.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_ubo: {
    tag: 'webgl_ubo',
    entryRel: 'examples/webgl_ubo.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_ubo_arrays: {
    tag: 'webgl_ubo_arrays',
    entryRel: 'examples/webgl_ubo_arrays.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_rendertarget_texture2darray: {
    tag: 'webgl_rendertarget_texture2darray',
    entryRel: 'examples/webgl_rendertarget_texture2darray.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_shadow_contact: {
    tag: 'webgl_shadow_contact',
    entryRel: 'examples/webgl_shadow_contact.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_shadowmesh: {
    tag: 'webgl_shadowmesh',
    entryRel: 'examples/webgl_shadowmesh.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_volume_cloud: {
    tag: 'webgl_volume_cloud',
    entryRel: 'examples/webgl_volume_cloud.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_volume_perlin: {
    tag: 'webgl_volume_perlin',
    entryRel: 'examples/webgl_volume_perlin.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_materials_alphahash: {
    tag: 'webgl_materials_alphahash',
    entryRel: 'examples/webgl_materials_alphahash.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_blending_custom: {
    tag: 'webgl_materials_blending_custom',
    entryRel: 'examples/webgl_materials_blending_custom.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_cubemap_refraction: {
    tag: 'webgl_materials_cubemap_refraction',
    entryRel: 'examples/webgl_materials_cubemap_refraction.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_envmaps_groundprojected: {
    tag: 'webgl_materials_envmaps_groundprojected',
    entryRel: 'examples/webgl_materials_envmaps_groundprojected.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_draco: {
    tag: 'webgl_loader_draco',
    entryRel: 'examples/webgl_loader_draco.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gltf_transmission: {
    tag: 'webgl_loader_gltf_transmission',
    entryRel: 'examples/webgl_loader_gltf_transmission.html',
    settleMs: 3000,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_kmz: {
    tag: 'webgl_loader_kmz',
    entryRel: 'examples/webgl_loader_kmz.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_multisampled_renderbuffers: {
    tag: 'webgl_multisampled_renderbuffers',
    entryRel: 'examples/webgl_multisampled_renderbuffers.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 10,
    presentsPerFrame: 2,
    maxMae: 4.0,
  },
  webgl_animation_skinning_additive_blending: {
    tag: 'webgl_animation_skinning_additive_blending',
    entryRel: 'examples/webgl_animation_skinning_additive_blending.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_clipping: {
    tag: 'webgl_clipping',
    entryRel: 'examples/webgl_clipping.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_clipping_intersection: {
    tag: 'webgl_clipping_intersection',
    entryRel: 'examples/webgl_clipping_intersection.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_furnace_test: {
    tag: 'webgl_furnace_test',
    entryRel: 'examples/webgl_furnace_test.html',
    settleMs: 1800,
    onDemand: true,
    allowUniformReference: true,
    maxMae: 4.0,
  },
  webgl_lightprobe: {
    tag: 'webgl_lightprobe',
    entryRel: 'examples/webgl_lightprobe.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_lights_spotlights: {
    tag: 'webgl_lights_spotlights',
    entryRel: 'examples/webgl_lights_spotlights.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lines_fat_wireframe: {
    tag: 'webgl_lines_fat_wireframe',
    entryRel: 'examples/webgl_lines_fat_wireframe.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lines_fat_raycasting: {
    tag: 'webgl_lines_fat_raycasting',
    entryRel: 'examples/webgl_lines_fat_raycasting.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_blending: {
    tag: 'webgl_materials_blending',
    entryRel: 'examples/webgl_materials_blending.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_cubemap: {
    tag: 'webgl_materials_cubemap',
    entryRel: 'examples/webgl_materials_cubemap.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_cubemap_mipmaps: {
    tag: 'webgl_materials_cubemap_mipmaps',
    entryRel: 'examples/webgl_materials_cubemap_mipmaps.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_envmaps_exr: {
    tag: 'webgl_materials_envmaps_exr',
    entryRel: 'examples/webgl_materials_envmaps_exr.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 20,
    maxMae: 4.0,
  },
  webgl_materials_normalmap_object_space: {
    tag: 'webgl_materials_normalmap_object_space',
    entryRel: 'examples/webgl_materials_normalmap_object_space.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_materials_texture_anisotropy: {
    tag: 'webgl_materials_texture_anisotropy',
    entryRel: 'examples/webgl_materials_texture_anisotropy.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_texture_canvas: {
    tag: 'webgl_materials_texture_canvas',
    entryRel: 'examples/webgl_materials_texture_canvas.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_texture_filters: {
    tag: 'webgl_materials_texture_filters',
    entryRel: 'examples/webgl_materials_texture_filters.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_texture_manualmipmap: {
    tag: 'webgl_materials_texture_manualmipmap',
    entryRel: 'examples/webgl_materials_texture_manualmipmap.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_texture_rotation: {
    tag: 'webgl_materials_texture_rotation',
    entryRel: 'examples/webgl_materials_texture_rotation.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_buffergeometry_attributes_integer: {
    tag: 'webgl_buffergeometry_attributes_integer',
    entryRel: 'examples/webgl_buffergeometry_attributes_integer.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_attributes_none: {
    tag: 'webgl_buffergeometry_attributes_none',
    entryRel: 'examples/webgl_buffergeometry_attributes_none.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_instancing_interleaved: {
    tag: 'webgl_buffergeometry_instancing_interleaved',
    entryRel: 'examples/webgl_buffergeometry_instancing_interleaved.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_instancing_billboards: {
    tag: 'webgl_buffergeometry_instancing_billboards',
    entryRel: 'examples/webgl_buffergeometry_instancing_billboards.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_rawshader: {
    tag: 'webgl_buffergeometry_rawshader',
    entryRel: 'examples/webgl_buffergeometry_rawshader.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_selective_draw: {
    tag: 'webgl_buffergeometry_selective_draw',
    entryRel: 'examples/webgl_buffergeometry_selective_draw.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_uint: {
    tag: 'webgl_buffergeometry_uint',
    entryRel: 'examples/webgl_buffergeometry_uint.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_modifier_tessellation: {
    tag: 'webgl_modifier_tessellation',
    entryRel: 'examples/webgl_modifier_tessellation.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_shader: {
    tag: 'webgl_shader',
    entryRel: 'examples/webgl_shader.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_3mf_materials: {
    tag: 'webgl_loader_3mf_materials',
    entryRel: 'examples/webgl_loader_3mf_materials.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_amf: {
    tag: 'webgl_loader_amf',
    entryRel: 'examples/webgl_loader_amf.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_bvh: {
    tag: 'webgl_loader_bvh',
    entryRel: 'examples/webgl_loader_bvh.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_collada_kinematics: {
    tag: 'webgl_loader_collada_kinematics',
    entryRel: 'examples/webgl_loader_collada_kinematics.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gltf_instancing: {
    tag: 'webgl_loader_gltf_instancing',
    entryRel: 'examples/webgl_loader_gltf_instancing.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_texture_exr: {
    tag: 'webgl_loader_texture_exr',
    entryRel: 'examples/webgl_loader_texture_exr.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_texture_hdr: {
    tag: 'webgl_loader_texture_hdr',
    entryRel: 'examples/webgl_loader_texture_hdr.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_texture_tga: {
    tag: 'webgl_loader_texture_tga',
    entryRel: 'examples/webgl_loader_texture_tga.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_vox: {
    tag: 'webgl_loader_vox',
    entryRel: 'examples/webgl_loader_vox.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_xyz: {
    tag: 'webgl_loader_xyz',
    entryRel: 'examples/webgl_loader_xyz.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_pmrem_cubemap: {
    tag: 'webgl_pmrem_cubemap',
    entryRel: 'examples/webgl_pmrem_cubemap.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_pmrem_equirectangular: {
    tag: 'webgl_pmrem_equirectangular',
    entryRel: 'examples/webgl_pmrem_equirectangular.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  // Wave-13: 50 additional live-verified r186 examples (including USDZ, SimplifyModifier, OBB, pre-init copyFramebufferToTexture, classic EffectComposer, 3D textures, AVIF glTF)
  webgl_buffergeometry: {
    tag: 'webgl_buffergeometry',
    entryRel: 'examples/webgl_buffergeometry.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_custom_attributes_particles: {
    tag: 'webgl_buffergeometry_custom_attributes_particles',
    entryRel: 'examples/webgl_buffergeometry_custom_attributes_particles.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_drawrange: {
    tag: 'webgl_buffergeometry_drawrange',
    entryRel: 'examples/webgl_buffergeometry_drawrange.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_buffergeometry_indexed: {
    tag: 'webgl_buffergeometry_indexed',
    entryRel: 'examples/webgl_buffergeometry_indexed.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_instancing: {
    tag: 'webgl_buffergeometry_instancing',
    entryRel: 'examples/webgl_buffergeometry_instancing.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_lines: {
    tag: 'webgl_buffergeometry_lines',
    entryRel: 'examples/webgl_buffergeometry_lines.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_lines_indexed: {
    tag: 'webgl_buffergeometry_lines_indexed',
    entryRel: 'examples/webgl_buffergeometry_lines_indexed.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_points: {
    tag: 'webgl_buffergeometry_points',
    entryRel: 'examples/webgl_buffergeometry_points.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_buffergeometry_points_interleaved: {
    tag: 'webgl_buffergeometry_points_interleaved',
    entryRel: 'examples/webgl_buffergeometry_points_interleaved.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_camera: {
    tag: 'webgl_camera',
    entryRel: 'examples/webgl_camera.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_custom_attributes: {
    tag: 'webgl_custom_attributes',
    entryRel: 'examples/webgl_custom_attributes.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_custom_attributes_lines: {
    tag: 'webgl_custom_attributes_lines',
    entryRel: 'examples/webgl_custom_attributes_lines.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_custom_attributes_points: {
    tag: 'webgl_custom_attributes_points',
    entryRel: 'examples/webgl_custom_attributes_points.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_custom_attributes_points2: {
    tag: 'webgl_custom_attributes_points2',
    entryRel: 'examples/webgl_custom_attributes_points2.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_custom_attributes_points3: {
    tag: 'webgl_custom_attributes_points3',
    entryRel: 'examples/webgl_custom_attributes_points3.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometries: {
    tag: 'webgl_geometries',
    entryRel: 'examples/webgl_geometries.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_colors: {
    tag: 'webgl_geometry_colors',
    entryRel: 'examples/webgl_geometry_colors.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_colors_lookuptable: {
    tag: 'webgl_geometry_colors_lookuptable',
    entryRel: 'examples/webgl_geometry_colors_lookuptable.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_geometry_convex: {
    tag: 'webgl_geometry_convex',
    entryRel: 'examples/webgl_geometry_convex.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_geometry_cube: {
    tag: 'webgl_geometry_cube',
    entryRel: 'examples/webgl_geometry_cube.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_extrude_splines: {
    tag: 'webgl_geometry_extrude_splines',
    entryRel: 'examples/webgl_geometry_extrude_splines.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_minecraft: {
    tag: 'webgl_geometry_minecraft',
    entryRel: 'examples/webgl_geometry_minecraft.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_nurbs: {
    tag: 'webgl_geometry_nurbs',
    entryRel: 'examples/webgl_geometry_nurbs.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_shapes: {
    tag: 'webgl_geometry_shapes',
    entryRel: 'examples/webgl_geometry_shapes.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_geometry_terrain_raycast: {
    tag: 'webgl_geometry_terrain_raycast',
    entryRel: 'examples/webgl_geometry_terrain_raycast.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_helpers: {
    tag: 'webgl_helpers',
    entryRel: 'examples/webgl_helpers.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_interactive_buffergeometry: {
    tag: 'webgl_interactive_buffergeometry',
    entryRel: 'examples/webgl_interactive_buffergeometry.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_interactive_cubes_ortho: {
    tag: 'webgl_interactive_cubes_ortho',
    entryRel: 'examples/webgl_interactive_cubes_ortho.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_interactive_lines: {
    tag: 'webgl_interactive_lines',
    entryRel: 'examples/webgl_interactive_lines.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_interactive_points: {
    tag: 'webgl_interactive_points',
    entryRel: 'examples/webgl_interactive_points.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_lines_colors: {
    tag: 'webgl_lines_colors',
    entryRel: 'examples/webgl_lines_colors.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_lod: {
    tag: 'webgl_lod',
    entryRel: 'examples/webgl_lod.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_usdz: {
    tag: 'webgl_loader_usdz',
    entryRel: 'examples/webgl_loader_usdz.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_modifier_simplifier: {
    tag: 'webgl_modifier_simplifier',
    entryRel: 'examples/webgl_modifier_simplifier.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_math_obb: {
    tag: 'webgl_math_obb',
    entryRel: 'examples/webgl_math_obb.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_framebuffer_texture: {
    tag: 'webgl_framebuffer_texture',
    entryRel: 'examples/webgl_framebuffer_texture.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_loader_fbx_nurbs: {
    tag: 'webgl_loader_fbx_nurbs',
    entryRel: 'examples/webgl_loader_fbx_nurbs.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_loader_gltf_avif: {
    tag: 'webgl_loader_gltf_avif',
    entryRel: 'examples/webgl_loader_gltf_avif.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_loader_mdd: {
    tag: 'webgl_loader_mdd',
    entryRel: 'examples/webgl_loader_mdd.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_channels: {
    tag: 'webgl_materials_channels',
    entryRel: 'examples/webgl_materials_channels.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_cubemap_render_to_mipmaps: {
    tag: 'webgl_materials_cubemap_render_to_mipmaps',
    entryRel: 'examples/webgl_materials_cubemap_render_to_mipmaps.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_materials_modified: {
    tag: 'webgl_materials_modified',
    entryRel: 'examples/webgl_materials_modified.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_math_orientation_transform: {
    tag: 'webgl_math_orientation_transform',
    entryRel: 'examples/webgl_math_orientation_transform.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_panorama_cube: {
    tag: 'webgl_panorama_cube',
    entryRel: 'examples/webgl_panorama_cube.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_panorama_equirectangular: {
    tag: 'webgl_panorama_equirectangular',
    entryRel: 'examples/webgl_panorama_equirectangular.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_performance: {
    tag: 'webgl_performance',
    entryRel: 'examples/webgl_performance.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_postprocessing: {
    tag: 'webgl_postprocessing',
    entryRel: 'examples/webgl_postprocessing.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_rtt: {
    tag: 'webgl_rtt',
    entryRel: 'examples/webgl_rtt.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_texture3d: {
    tag: 'webgl_texture3d',
    entryRel: 'examples/webgl_texture3d.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_watch: {
    tag: 'webgl_watch',
    entryRel: 'examples/webgl_watch.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  // Wave-14: WebGL2 immutable-storage mip completeness (TIFFLoader), rigid capture invisible-material
  // visibility gate (voxelpainter), audited pure addons (Capsule/PLYExporter/STLExporter), dual
  // WebGL+CSS2D/CSS3D renderers, misc controls/animation/exporters, GPGPU, and Ammo.js WASM physics.
  webgl_loader_texture_tiff: {
    tag: 'webgl_loader_texture_tiff',
    entryRel: 'examples/webgl_loader_texture_tiff.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_interactive_voxelpainter: {
    tag: 'webgl_interactive_voxelpainter',
    entryRel: 'examples/webgl_interactive_voxelpainter.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  games_fps: {
    tag: 'games_fps',
    entryRel: 'examples/games_fps.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_exporter_ply: {
    tag: 'misc_exporter_ply',
    entryRel: 'examples/misc_exporter_ply.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_exporter_stl: {
    tag: 'misc_exporter_stl',
    entryRel: 'examples/misc_exporter_stl.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_texture3d_partialupdate: {
    tag: 'webgl_texture3d_partialupdate',
    entryRel: 'examples/webgl_texture3d_partialupdate.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_gpgpu_protoplanet: {
    tag: 'webgl_gpgpu_protoplanet',
    entryRel: 'examples/webgl_gpgpu_protoplanet.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  webgl_reversed_depth_buffer: {
    tag: 'webgl_reversed_depth_buffer',
    entryRel: 'examples/webgl_reversed_depth_buffer.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_loader_pdb: {
    tag: 'webgl_loader_pdb',
    entryRel: 'examples/webgl_loader_pdb.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  css3d_mixed: {
    tag: 'css3d_mixed',
    entryRel: 'examples/css3d_mixed.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_animation_groups: {
    tag: 'misc_animation_groups',
    entryRel: 'examples/misc_animation_groups.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_animation_keys: {
    tag: 'misc_animation_keys',
    entryRel: 'examples/misc_animation_keys.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_controls_drag: {
    tag: 'misc_controls_drag',
    entryRel: 'examples/misc_controls_drag.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  misc_controls_map: {
    tag: 'misc_controls_map',
    entryRel: 'examples/misc_controls_map.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_controls_pointerlock: {
    tag: 'misc_controls_pointerlock',
    entryRel: 'examples/misc_controls_pointerlock.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_controls_trackball: {
    tag: 'misc_controls_trackball',
    entryRel: 'examples/misc_controls_trackball.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  misc_exporter_obj: {
    tag: 'misc_exporter_obj',
    entryRel: 'examples/misc_exporter_obj.html',
    settleMs: 1800,
    onDemand: false,
    maxMae: 4.0,
  },
  physics_ammo_instancing: {
    tag: 'physics_ammo_instancing',
    entryRel: 'examples/physics_ammo_instancing.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  physics_ammo_break: {
    tag: 'physics_ammo_break',
    entryRel: 'examples/physics_ammo_break.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  physics_ammo_cloth: {
    tag: 'physics_ammo_cloth',
    entryRel: 'examples/physics_ammo_cloth.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  physics_ammo_rope: {
    tag: 'physics_ammo_rope',
    entryRel: 'examples/physics_ammo_rope.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  physics_ammo_terrain: {
    tag: 'physics_ammo_terrain',
    entryRel: 'examples/physics_ammo_terrain.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_materials_wireframe: {
    tag: 'webgl_materials_wireframe',
    entryRel: 'examples/webgl_materials_wireframe.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  webgl_materials_envmaps_hdr: {
    tag: 'webgl_materials_envmaps_hdr',
    entryRel: 'examples/webgl_materials_envmaps_hdr.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_texture2darray: {
    tag: 'webgl_texture2darray',
    entryRel: 'examples/webgl_texture2darray.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_volume_instancing: {
    tag: 'webgl_volume_instancing',
    entryRel: 'examples/webgl_volume_instancing.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_test_memory: {
    tag: 'webgl_test_memory',
    entryRel: 'examples/webgl_test_memory.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_animation_walk: {
    tag: 'webgl_animation_walk',
    entryRel: 'examples/webgl_animation_walk.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_loader_imagebitmap: {
    tag: 'webgl_loader_imagebitmap',
    entryRel: 'examples/webgl_loader_imagebitmap.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_loader_md2: {
    tag: 'webgl_loader_md2',
    entryRel: 'examples/webgl_loader_md2.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_loader_md2_control: {
    tag: 'webgl_loader_md2_control',
    entryRel: 'examples/webgl_loader_md2_control.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  webgl_geometry_text: {
    tag: 'webgl_geometry_text',
    entryRel: 'examples/webgl_geometry_text.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    presentsPerFrame: 2,
    maxMae: 4.0,
  },
  webgl_postprocessing_pixel: {
    tag: 'webgl_postprocessing_pixel',
    entryRel: 'examples/webgl_postprocessing_pixel.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  misc_exporter_gltf_normals: {
    tag: 'misc_exporter_gltf_normals',
    entryRel: 'examples/misc_exporter_gltf_normals.html',
    settleMs: 1800,
    onDemand: true,
    maxMae: 4.0,
  },
  misc_controls_orbit: {
    tag: 'misc_controls_orbit',
    entryRel: 'examples/misc_controls_orbit.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  css2d_label: {
    tag: 'css2d_label',
    entryRel: 'examples/css2d_label.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  css3d_orthographic: {
    tag: 'css3d_orthographic',
    entryRel: 'examples/css3d_orthographic.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
  css3d_sandbox: {
    tag: 'css3d_sandbox',
    entryRel: 'examples/css3d_sandbox.html',
    settleMs: 1800,
    onDemand: false,
    captureAtFrame: 12,
    maxMae: 4.0,
  },
};

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.avif': 'image/avif',
  '.hdr': 'application/octet-stream',
  '.exr': 'application/octet-stream',
  '.ktx2': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.bin': 'application/octet-stream',
  '.drc': 'application/octet-stream',
  '.fbx': 'application/octet-stream',
  '.dae': 'application/xml; charset=utf-8',
  '.stl': 'application/octet-stream',
  '.ply': 'application/octet-stream',
  '.3mf': 'application/octet-stream',
  '.tga': 'application/octet-stream',
  '.tif': 'application/octet-stream',
  '.pdb': 'text/plain; charset=utf-8',
  '.obj': 'text/plain; charset=utf-8',
  '.mtl': 'text/plain; charset=utf-8',
  '.cube': 'text/plain; charset=utf-8',
  '.3dl': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml; charset=utf-8',
  '.pcd': 'application/octet-stream',
  '.3ds': 'application/octet-stream',
  '.gcode': 'text/plain; charset=utf-8',
  '.nrrd': 'application/octet-stream',
  '.kmz': 'application/zip',
  '.usdz': 'application/octet-stream',
  '.mdd': 'application/octet-stream',
  '.md2': 'application/octet-stream',
  '.zip': 'application/zip',
  '.amf': 'application/xml; charset=utf-8',
  '.bvh': 'text/plain; charset=utf-8',
  '.vox': 'application/octet-stream',
  '.xyz': 'text/plain; charset=utf-8',
  '.ico': 'image/x-icon',
};

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('Could not locate Chrome binary (set CHROME_BIN)');
}

function buildHarnessScript(mode, settleMs, onDemand, useWebGpu, captureAtFrame = 0, presentsPerFrame = 1) {
  return `<script>
(() => {
  const MODE = ${JSON.stringify(mode)};
  const SETTLE_MS = ${Number(settleMs)};
  const ON_DEMAND = ${Boolean(onDemand)};
  const CAPTURE_AT_FRAME = ${Number(captureAtFrame || 0)};
  const PRESENTS_PER_FRAME = ${Math.max(1, Number(presentsPerFrame || 1))};
  const USE_WEBGPU_CAPTURE = ${Boolean(useWebGpu)};
  const GRID_W = 48;
  const GRID_H = 32;

  let seed = 0x12345678;
  let uuidSeed = 0x9e3779b9;
  const nextRand = s => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return [s, ((t ^ (t >>> 14)) >>> 0) / 4294967296];
  };
  Math.random = () => {
    // Isolate Three.js internal UUID generation from application RNG so
    // differing internal renderer helper allocations never desync random scenes.
    const st = new Error().stack || '';
    if (st.includes('generateUUID')) {
      let v; [uuidSeed, v] = nextRand(uuidSeed); return v;
    }
    let v; [seed, v] = nextRand(seed); return v;
  };

  const obs = {
    mode: MODE,
    webgpuContextCalls: 0,
    webglContextCalls: 0,
    gpuSubmits: 0,
    gpuRenderPasses: 0,
    curTexCalls: 0,
    framesRendered: 0,
    gpuErrors: [],
    scopedGpuErrors: [],
    pageErrors: [],
    consoleErrors: [],
    device: null,
    gl: null,
    primaryCtx: null,
    curTex: null,
    curTexDevice: null,
    curTexCaptured: false,
    lastFormat: null,
    captureBuf: null,
    captureW: 0,
    captureH: 0,
    captureBpr: 0,
    captureMapped: false,
    wantCapture: Boolean(ON_DEMAND && USE_WEBGPU_CAPTURE),
    captureFrameNum: null,
  };
  if (MODE === 'automatic') {
    // r186 announces construction on this event target. Tie the observed
    // renderer to the canvas we actually read, even with auxiliary contexts.
    const owners = new WeakMap();
    window.__THREE_DEVTOOLS__ = new EventTarget();
    window.__THREE_DEVTOOLS__.addEventListener('observe', ({detail}) => {
      if (detail?.isWebGLRenderer || detail?.isWebGPURenderer) owners.set(detail.domElement, detail);
    });
    obs.owner = () => {
      const renderer = owners.get((USE_WEBGPU_CAPTURE ? obs.primaryCtx : obs.gl)?.canvas);
      const f = renderer?.info?.f3d;
      return { route: f?.route, presented: f?.presentedRenders, pipeline: f?.visualPreset?.pipeline,
        budget: f?.visualPreset?.forwardBudget, glare: f?.visualPreset?.sensorGlare,
        native: !f && renderer?.isWebGLRenderer && obs.gl instanceof WebGL2RenderingContext &&
          renderer.getContext() === obs.gl && !obs.gl.isContextLost() };
    };
  }

  window.addEventListener('error', (ev) => {
    obs.pageErrors.push(String(ev.error?.stack ?? ev.message ?? ev));
  });
  window.addEventListener('unhandledrejection', (ev) => {
    obs.pageErrors.push('unhandledrejection: ' + String(ev.reason?.stack ?? ev.reason));
  });
  const origConsoleErr = console.error.bind(console);
  console.error = (...args) => {
    obs.consoleErrors.push(args.map((a) => String(a)).join(' '));
    origConsoleErr(...args);
  };

  let pendingNetwork = 0;
  let totalNetworkCompleted = 0;
  const origFetch = window.fetch.bind(window);
  window.fetch = (...args) => {
    const url = typeof args[0] === 'string' ? args[0] : (args[0]?.url ?? '');
    if (url.includes('__f3d_flagship_report')) return origFetch(...args);
    pendingNetwork++;
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      pendingNetwork = Math.max(0, pendingNetwork - 1);
      totalNetworkCompleted++;
    };
    return origFetch(...args).then((resp) => {
      if (resp && resp.body) {
        try {
          resp.clone().arrayBuffer().catch(() => {}).finally(() => setTimeout(done, 0));
          return resp;
        } catch {}
      }
      setTimeout(done, 0);
      return resp;
    }, (err) => {
      done();
      throw err;
    });
  };
  const origXhrSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...args) {
    pendingNetwork++;
    this.addEventListener('loadend', () => {
      pendingNetwork = Math.max(0, pendingNetwork - 1);
      totalNetworkCompleted++;
    }, { once: true });
    return origXhrSend.apply(this, args);
  };
  const imgSrcDesc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
  if (imgSrcDesc?.set && imgSrcDesc?.get) {
    const imgPending = new WeakMap();
    Object.defineProperty(HTMLImageElement.prototype, 'src', {
      configurable: true,
      enumerable: imgSrcDesc.enumerable,
      get() { return imgSrcDesc.get.call(this); },
      set(v) {
        const prev = imgPending.get(this);
        if (prev) { prev(); imgPending.delete(this); }
        const urlStr = v == null ? '' : String(v);
        if (urlStr.length > 0) {
          let active = true;
          pendingNetwork++;
          const finish = () => {
            if (!active) return;
            active = false;
            pendingNetwork = Math.max(0, pendingNetwork - 1);
            totalNetworkCompleted++;
            this.removeEventListener('load', finish);
            this.removeEventListener('error', finish);
            if (imgPending.get(this) === finish) imgPending.delete(this);
          };
          imgPending.set(this, finish);
          this.addEventListener('load', finish, { once: true });
          this.addEventListener('error', finish, { once: true });
        }
        imgSrcDesc.set.call(this, v);
      },
    });
  }

  let virtualTimeMs = 1000;
  let rafAttempted = false;
  const origPerfNow = performance.now.bind(performance);
  performance.now = () => virtualTimeMs;
  Date.now = () => 1700000000000 + Math.floor(virtualTimeMs);
  const origRaf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (cb) => {
    rafAttempted = true;
    if (CAPTURE_AT_FRAME > 0 && obs.framesRendered >= CAPTURE_AT_FRAME) return 0;
    const run = () => {
      if (CAPTURE_AT_FRAME > 0 && obs.framesRendered >= CAPTURE_AT_FRAME) return;
      if (CAPTURE_AT_FRAME > 0 &&
          (pendingNetwork > 0 || (obs.framesRendered >= 1 && USE_WEBGPU_CAPTURE && obs.curTexCalls < obs.framesRendered * PRESENTS_PER_FRAME))) {
        setTimeout(() => origRaf(run), 20);
        return;
      }
      const prevVirtual = virtualTimeMs;
      const prevCurTex = obs.curTexCalls;
      const nextFrame = obs.framesRendered + 1;
      obs.framesRendered = nextFrame;
      if (CAPTURE_AT_FRAME > 0 && nextFrame === CAPTURE_AT_FRAME) {
        virtualTimeMs = 1500;
        if (USE_WEBGPU_CAPTURE && !obs.captureMapped) {
          obs.wantCapture = true;
          obs.captureFrameNum = nextFrame;
        }
      } else if (USE_WEBGPU_CAPTURE && obs.wantCapture && !obs.captureMapped) {
        if (obs.captureFrameNum === null || !obs.curTexCaptured) {
          obs.captureFrameNum = nextFrame;
        } else {
          obs.wantCapture = false;
          obs.captureFrameNum = null;
        }
      }
      rafAttempted = false;
      cb(virtualTimeMs);
      if (CAPTURE_AT_FRAME > 0 && USE_WEBGPU_CAPTURE && !rafAttempted && obs.curTexCalls === prevCurTex) {
        // Internal setAnimationLoop drain-barrier ticks return early without
        // invoking the app callback or presenting; undo the frame increment so
        // frame counts stay 1:1 with reference and never deadlock curTexCalls.
        obs.framesRendered = nextFrame - 1;
        if (nextFrame === CAPTURE_AT_FRAME) {
          virtualTimeMs = prevVirtual;
          obs.wantCapture = false;
          obs.captureFrameNum = null;
        }
      }
    };
    return origRaf(run);
  };

  if (navigator.gpu && GPUAdapter?.prototype?.requestDevice) {
    const origReq = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const dev = await origReq.apply(this, args);
      if (MODE === 'automatic' && this.info) {
        const {vendor, architecture, isFallbackAdapter} = this.info;
        obs.adapter = {vendor, architecture, isFallbackAdapter};
      }
      if (!obs.device) obs.device = dev;
      dev.addEventListener('uncapturederror', (e) => {
        obs.gpuErrors.push(String(e.error?.message ?? e.error));
      });
      const origPushScope = dev.pushErrorScope.bind(dev);
      const origPopScope = dev.popErrorScope.bind(dev);
      dev.popErrorScope = () => origPopScope().then((err) => {
        if (err) obs.scopedGpuErrors.push(String(err.message ?? err));
        return err;
      });
      const origCreateEnc = dev.createCommandEncoder.bind(dev);
      dev.createCommandEncoder = (...eArgs) => {
        const enc = origCreateEnc(...eArgs);
        const origBeginRp = enc.beginRenderPass.bind(enc);
        enc.beginRenderPass = (desc) => {
          obs.gpuRenderPasses += 1;
          return origBeginRp(desc);
        };
        return enc;
      };
      const origSub = dev.queue.submit.bind(dev.queue);
      dev.queue.submit = (cmds) => {
        obs.gpuSubmits += 1;
        origSub(cmds);
        const frameMatches = ON_DEMAND
          ? obs.captureFrameNum === null || obs.captureFrameNum === obs.framesRendered
          : obs.captureFrameNum === obs.framesRendered;
        if (USE_WEBGPU_CAPTURE && obs.wantCapture && frameMatches && obs.curTex && dev === obs.curTexDevice && !obs.captureMapped) {
          const w = obs.curTex.width;
          const h = obs.curTex.height;
          if (w > 0 && h > 0) {
            const bpr = Math.ceil((w * 4) / 256) * 256;
            if (!obs.captureBuf || obs.captureW !== w || obs.captureH !== h || obs.device !== dev) {
              obs.captureBuf?.destroy?.();
              obs.device = dev;
              obs.captureBuf = dev.createBuffer({
                size: bpr * h,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              obs.captureW = w;
              obs.captureH = h;
              obs.captureBpr = bpr;
            }
            origPushScope('validation');
            const enc = origCreateEnc();
            enc.copyTextureToBuffer(
              { texture: obs.curTex },
              { buffer: obs.captureBuf, bytesPerRow: bpr, rowsPerImage: h },
              [w, h, 1],
            );
            origSub([enc.finish()]);
            origPopScope().then((err) => {
              if (err) obs.gpuErrors.push('[capture] ' + String(err.message ?? err));
            });
            obs.curTexCaptured = true;
          }
        }
      };
      return dev;
    };
  }

  const origGetCtx = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
    if (type === 'webgpu') {
      obs.webgpuContextCalls += 1;
      const ctx = origGetCtx.call(this, type, ...rest);
      if (ctx && !ctx.__f3dHooked) {
        ctx.__f3dHooked = true;
        const origConfig = ctx.configure.bind(ctx);
        ctx.configure = (cfg) => {
          ctx.__f3dDevice = cfg?.device ?? null;
          if (!obs.primaryCtx && cfg?.device) obs.primaryCtx = ctx;
          return origConfig({
            ...cfg,
            usage: (cfg.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC,
          });
        };
        const origCur = ctx.getCurrentTexture.bind(ctx);
        ctx.getCurrentTexture = () => {
          obs.curTexCalls += 1;
          const tex = origCur();
          if (!obs.primaryCtx || ctx === obs.primaryCtx) {
            obs.curTex = tex;
            obs.curTexDevice = ctx.__f3dDevice ?? obs.device;
            obs.lastFormat = tex?.format ?? obs.lastFormat;
            queueMicrotask(() => { if (obs.curTex === tex) { obs.curTex = null; obs.curTexDevice = null; } });
          }
          return tex;
        };
      }
      return ctx;
    }
    if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
      obs.webglContextCalls += 1;
      if (!USE_WEBGPU_CAPTURE) {
        const opts = { ...(rest[0] && typeof rest[0] === 'object' ? rest[0] : {}), preserveDrawingBuffer: true };
        const gl = origGetCtx.call(this, type, opts);
        obs.gl = gl;
        return gl;
      }
    }
    return origGetCtx.call(this, type, ...rest);
  };

  async function waitFrames(n) {
    const start = obs.framesRendered;
    const deadline = origPerfNow() + 15000;
    while (obs.framesRendered - start < n && origPerfNow() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }
  }

  function summarizePixels(raw, w, h, bpr, isBgra, flipY) {
    let sumR = 0, sumG = 0, sumB = 0, nonZeroPixels = 0, varianceSum = 0;
    const sampleY0 = Math.min(64, Math.floor(h * 0.12));
    const sampleX0 = Math.min(96, Math.floor(w * 0.12));
    const sampleX1 = Math.max(sampleX0 + 16, w - Math.min(260, Math.floor(w * 0.30)));
    const samples = [];
    for (let y = sampleY0; y < h; y += 2) {
      const sy = flipY ? (h - 1 - y) : y;
      const row = sy * bpr;
      for (let x = sampleX0; x < sampleX1; x += 2) {
        const o = row + x * 4;
        const r = isBgra ? raw[o + 2] : raw[o + 0];
        const g = raw[o + 1];
        const b = isBgra ? raw[o + 0] : raw[o + 2];
        sumR += r; sumG += g; sumB += b;
        if (r > 2 || g > 2 || b > 2) nonZeroPixels += 1;
        samples.push((r + g + b) / 3);
      }
    }
    const n = Math.max(1, samples.length);
    const meanLuma = samples.reduce((a, b) => a + b, 0) / n;
    for (let i = 0; i < samples.length; i++) {
      const d = samples[i] - meanLuma;
      varianceSum += d * d;
    }
    const lumaStdDev = +Math.sqrt(varianceSum / n).toFixed(2);
    const grid = new Array(GRID_W * GRID_H * 3);
    const ySpan = Math.max(1, h - sampleY0);
    const xSpan = Math.max(1, sampleX1 - sampleX0);
    for (let gy = 0; gy < GRID_H; gy++) {
      const y0 = sampleY0 + Math.floor((gy * ySpan) / GRID_H);
      const y1 = sampleY0 + Math.max(y0 - sampleY0 + 1, Math.floor(((gy + 1) * ySpan) / GRID_H));
      for (let gx = 0; gx < GRID_W; gx++) {
        const x0 = sampleX0 + Math.floor((gx * xSpan) / GRID_W);
        const x1 = sampleX0 + Math.max(x0 - sampleX0 + 1, Math.floor(((gx + 1) * xSpan) / GRID_W));
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let y = y0; y < y1; y += 2) {
          const sy = flipY ? (h - 1 - y) : y;
          const row = sy * bpr;
          for (let x = x0; x < x1; x += 2) {
            const o = row + x * 4;
            sr += isBgra ? raw[o + 2] : raw[o + 0];
            sg += raw[o + 1];
            sb += isBgra ? raw[o + 0] : raw[o + 2];
            cnt++;
          }
        }
        const gi = (gy * GRID_W + gx) * 3;
        grid[gi] = Math.round(sr / Math.max(1, cnt));
        grid[gi + 1] = Math.round(sg / Math.max(1, cnt));
        grid[gi + 2] = Math.round(sb / Math.max(1, cnt));
      }
    }
    return {
      width: w,
      height: h,
      nonZeroPixels,
      lumaStdDev,
      meanRgb: [+(sumR / n).toFixed(2), +(sumG / n).toFixed(2), +(sumB / n).toFixed(2)],
      grid,
    };
  }

  async function captureFrame() {
    if (!USE_WEBGPU_CAPTURE) {
      if (CAPTURE_AT_FRAME > 0) {
        // Already frozen right after frame CAPTURE_AT_FRAME finished.
      } else if (ON_DEMAND) {
        window.dispatchEvent(new Event('resize'));
        await new Promise((r) => setTimeout(r, 200));
      } else {
        await waitFrames(2);
      }
      const gl = obs.gl;
      if (!gl || !gl.drawingBufferWidth || !gl.drawingBufferHeight) {
        return { width: 0, height: 0, nonZeroPixels: 0, lumaStdDev: 0, meanRgb: [0, 0, 0], grid: [] };
      }
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      const raw = new Uint8Array(w * h * 4);
      gl.finish();
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
      if (MODE === 'automatic') {
        obs.glError = gl.getError();
        obs.adapter = {renderer: gl.getParameter(gl.RENDERER), version: gl.getParameter(gl.VERSION)};
      }
      return summarizePixels(raw, w, h, w * 4, false, true);
    }
    if (CAPTURE_AT_FRAME === 0) {
      if (ON_DEMAND) {
        obs.wantCapture = true;
        obs.captureFrameNum = null;
        if (!obs.curTexCaptured) {
          window.dispatchEvent(new Event('resize'));
          const capDeadline = origPerfNow() + 6000;
          while (!obs.curTexCaptured && origPerfNow() < capDeadline) {
            await new Promise((r) => setTimeout(r, 40));
          }
        }
        await new Promise((r) => setTimeout(r, 150));
      } else {
        obs.curTexCaptured = false;
        obs.captureFrameNum = null;
        obs.wantCapture = true;
        const capDeadline = origPerfNow() + 15000;
        while (obs.wantCapture && origPerfNow() < capDeadline) {
          await waitFrames(1);
        }
      }
    }
    obs.wantCapture = false;
    obs.captureFrameNum = null;
    if (!obs.curTexCaptured || !obs.device || !obs.captureBuf || obs.captureW === 0 || obs.captureH === 0) {
      return { width: 0, height: 0, nonZeroPixels: 0, lumaStdDev: 0, meanRgb: [0, 0, 0], grid: [] };
    }
    await obs.device.queue.onSubmittedWorkDone();
    obs.captureMapped = true;
    await obs.captureBuf.mapAsync(GPUMapMode.READ);
    try {
      const raw = new Uint8Array(obs.captureBuf.getMappedRange());
      const isBgra = obs.lastFormat === 'bgra8unorm' || obs.lastFormat === 'bgra8unorm-srgb';
      return summarizePixels(raw, obs.captureW, obs.captureH, obs.captureBpr, isBgra, false);
    } finally {
      obs.captureBuf.unmap();
      obs.captureMapped = false;
    }
  }

  window.addEventListener('load', async () => {
    try {
      const loadStart = origPerfNow();
      const deadline = loadStart + 25000;
      if (CAPTURE_AT_FRAME > 0) {
        while ((obs.framesRendered < CAPTURE_AT_FRAME || (USE_WEBGPU_CAPTURE && (!obs.curTexCaptured || obs.curTexCalls < CAPTURE_AT_FRAME * PRESENTS_PER_FRAME))) && origPerfNow() < deadline) {
          await new Promise((r) => setTimeout(r, 30));
        }
      } else {
        const ready = () => pendingNetwork === 0 &&
          (!USE_WEBGPU_CAPTURE ? obs.webglContextCalls >= 1 : obs.curTexCalls >= 1);
        while ((!ready() || (origPerfNow() - loadStart) < SETTLE_MS) && origPerfNow() < deadline) {
          await new Promise((r) => setTimeout(r, 50));
        }
        if (!ON_DEMAND) await waitFrames(3);
        virtualTimeMs = 1500;
        if (!ON_DEMAND) await waitFrames(4);
      }
      const frame = await captureFrame();
      const captured = frame.width > 0 && frame.height > 0;

      await fetch('/__f3d_flagship_report', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ok: captured,
          ...(!captured ? {error: 'No framebuffer captured at animation frame ' + obs.framesRendered} : {}),
          mode: MODE,
          owner: obs.owner?.(),
          adapter: obs.adapter,
          glError: obs.glError,
          userAgent: navigator.userAgent,
          webgpuContextCalls: obs.webgpuContextCalls,
          webglContextCalls: obs.webglContextCalls,
          gpuSubmits: obs.gpuSubmits,
          gpuRenderPasses: obs.gpuRenderPasses,
          curTexCalls: obs.curTexCalls,
          framesRendered: obs.framesRendered,
          totalNetworkCompleted,
          gpuErrors: obs.gpuErrors,
          scopedGpuErrors: obs.scopedGpuErrors,
          pageErrors: obs.pageErrors,
          consoleErrors: obs.consoleErrors,
          frame,
        }),
      });
    } catch (err) {
      await fetch('/__f3d_flagship_report', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          ok: false,
          mode: MODE,
          error: String(err?.stack ?? err),
          gpuErrors: obs.gpuErrors,
          scopedGpuErrors: obs.scopedGpuErrors,
          pageErrors: obs.pageErrors,
        }),
      });
    }
  });
})();
</script>`;
}

function diffGrids(refFrame, candFrame) {
  if (!refFrame?.grid?.length || !candFrame?.grid?.length || refFrame.grid.length !== candFrame.grid.length) {
    return { comparable: false };
  }
  const nCells = refFrame.grid.length / 3;
  let absSum = 0, sqSum = 0, maxChannelDiff = 0;
  for (let i = 0; i < nCells; i++) {
    const o = i * 3;
    const dr = Math.abs(refFrame.grid[o] - candFrame.grid[o]);
    const dg = Math.abs(refFrame.grid[o + 1] - candFrame.grid[o + 1]);
    const db = Math.abs(refFrame.grid[o + 2] - candFrame.grid[o + 2]);
    const m = Math.max(dr, dg, db);
    if (m > maxChannelDiff) maxChannelDiff = m;
    absSum += dr + dg + db;
    sqSum += dr * dr + dg * dg + db * db;
  }
  return {
    comparable: true,
    mae: +(absSum / (nCells * 3)).toFixed(2),
    rmse: +(Math.sqrt(sqSum / (nCells * 3))).toFixed(2),
    maxChannelDiff,
    refMeanRgb: refFrame.meanRgb,
    candMeanRgb: candFrame.meanRgb,
    refLumaStdDev: refFrame.lumaStdDev,
    candLumaStdDev: candFrame.lumaStdDev,
  };
}

async function runBrowser(rootDir, htmlRel, mode, settleMs, onDemand, useWebGpu, captureAtFrame = 0, presentsPerFrame = 1) {
  let resolveReport;
  const reportPromise = new Promise((r) => { resolveReport = r; });
  const harness = buildHarnessScript(mode, settleMs, onDemand, useWebGpu, captureAtFrame, presentsPerFrame);
  const targetRel = path.posix.normalize(htmlRel);

  const server = http.createServer((req, res) => {
    let urlPath;
    try {
      urlPath = decodeURIComponent((req.url ?? '/').split('?')[0]);
    } catch {
      res.writeHead(400); res.end('Bad Request'); return;
    }
    if (req.method === 'POST' && urlPath === '/__f3d_flagship_report') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        try { resolveReport(JSON.parse(body)); } catch (e) { resolveReport({ ok: false, error: String(e) }); }
      });
      return;
    }
    const cleanRel = path.posix.normalize(urlPath === '/' ? targetRel : urlPath.replace(/^\/+/, ''));
    const full = path.resolve(rootDir, cleanRel);
    if (!(full === rootDir || full.startsWith(rootDir + path.sep)) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404); res.end(`Not found: ${cleanRel}`); return;
    }
    if (cleanRel === targetRel) {
      const html = fs.readFileSync(full, 'utf8');
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(html.replace('<head>', `<head>\n${harness}`));
      return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(full)] ?? 'application/octet-stream' });
    fs.createReadStream(full).pipe(res);
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const url = `http://127.0.0.1:${port}/${targetRel}`;
  let proc = null, userDataDir = null, timer = null;
  try {
    userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d-flagship-${mode}-`));
    proc = spawn(findChromeBinary(), [
      '--headless=new',
      '--no-sandbox',
      '--disable-gpu-sandbox',
      '--enable-unsafe-webgpu',
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-features=Vulkan,WebGPU',
      '--ignore-gpu-blocklist',
      '--window-size=800,600',
      `--user-data-dir=${userDataDir}`,
      url,
    ], { stdio: 'ignore' });
    return await Promise.race([
      reportPromise,
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error(`Flagship ${mode} timed out (90s)`)), 90000);
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
    if (proc) proc.kill('SIGKILL');
    if (userDataDir) { try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {} }
    server.closeAllConnections?.();
    server.close();
  }
}

async function runFlagship(spec, expected) {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), `f3d-flagship-${spec.tag}-out-`));
  try {
    const entry = path.join(UPSTREAM_DIR, spec.entryRel);
    const buildRes = await buildApplication(entry, outDir, {
      documentRoot: UPSTREAM_DIR,
      packageRootUrl: UPSTREAM_DIR,
      ...(!expected && {routeWebGLRenderer: true, routeWebGPURenderer: true, specializeNumeric: true}),
    });
    const buildSummary = {
      routed: Boolean(buildRes.rendererRoute?.routed),
      routeReason: buildRes.rendererRoute?.reason ?? null,
      targets: (buildRes.rendererRoute?.targets ?? []).map((t) => t.exportName),
      exactSites: buildRes.rendererRoute?.exactConstructionSites?.length ?? 0,
      sites: buildRes.rendererRoute?.decisions?.map(d => [d.constructorName, d.route]),
      pipeline: buildRes.visualPreset?.pipeline,
      surface: buildRes.rendererRoute?.surfaceEnhancement,
      fallback: buildRes.rendererRoute?.visualFallback,
      emittedCount: buildRes.emittedFiles?.length ?? 0,
    };
    if (expected) {
      assert.equal(buildSummary.pipeline ?? buildSummary.surface, expected, JSON.stringify(buildSummary));
      assert.equal(buildSummary.fallback, expected === 'retained-materials' ? 'source-renderer'
        : expected === 'webgpu-materials' ? 'manual-composition' : undefined);
      assert.deepEqual(buildSummary.sites, [['WebGLRenderer', expected === 'retained-materials' ? 'exact-backend' : 'general-webgpu']]);
    }
    assert.equal(buildSummary.routed, expected !== 'retained-materials', `${spec.tag} unexpected route (${buildSummary.routeReason})`);
    assert.equal(buildSummary.exactSites, 0, `${spec.tag} must have 0 exact-backend construction sites`);

    const cand = await runBrowser(outDir, buildRes.htmlFile, expected ? 'automatic' : 'candidate', spec.settleMs, spec.onDemand, buildSummary.routed, spec.captureAtFrame || 0, spec.presentsPerFrame || 1);
    const ref = await runBrowser(UPSTREAM_DIR, spec.entryRel, 'reference', spec.settleMs, spec.onDemand, Boolean(spec.isWebGPU), spec.captureAtFrame || 0, spec.presentsPerFrame || 1);
    const diff = diffGrids(ref.frame, cand.frame);

    const strip = (s) => ({ ...s, frame: s.frame ? (({ grid, ...r }) => r)(s.frame) : null });
    const summary = { tag: spec.tag, entry: spec.entryRel, build: buildSummary, candidate: strip(cand), reference: strip(ref), diff };
    const outPath = path.join(EVIDENCE_DIR, `${spec.tag}_${expected ? 'automatic_' : ''}live_chrome.json`);
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    console.log(`[flagship:${spec.tag}]`, JSON.stringify({
      routed: buildSummary.routed,
      candGpu: { webgpu: cand.webgpuContextCalls, webgl: cand.webglContextCalls, submits: cand.gpuSubmits, errs: [...cand.gpuErrors, ...cand.scopedGpuErrors, ...cand.pageErrors, ...cand.consoleErrors] },
      diff,
      evidence: outPath,
    }));

    assert.equal(cand.ok, true, cand.error ?? `${spec.tag} candidate failed`);
    if (expected === 'retained-materials') {
      assert.equal(cand.owner.native, true);
      assert.equal(cand.glError, 0);
      assert.ok(cand.webglContextCalls >= 1);
      assert.equal(cand.webgpuContextCalls, 0);
      assert.equal(cand.gpuSubmits, 0);
    } else {
      assert.ok(cand.webgpuContextCalls >= 1, `${spec.tag} must run through WebGPU`);
      assert.equal(cand.webglContextCalls, 0, `${spec.tag} must not fall back to WebGL`);
      assert.ok(cand.gpuSubmits >= 1, `${spec.tag} must submit GPU work`);
      if (expected) {
        assert.equal(cand.owner.route, 'general-webgpu');
        assert.equal(cand.owner.pipeline, expected === 'webgpu-materials' ? 'surface-lighting' : expected);
        assert.ok(cand.owner.presented > 0);
      }
    }
    assert.deepEqual(cand.gpuErrors, [], `${spec.tag} WebGPU uncaptured errors: ${JSON.stringify(cand.gpuErrors)}`);
    assert.deepEqual(cand.scopedGpuErrors, [], `${spec.tag} WebGPU scoped errors: ${JSON.stringify(cand.scopedGpuErrors)}`);
    assert.deepEqual(cand.pageErrors, [], `${spec.tag} page errors: ${JSON.stringify(cand.pageErrors)}`);
    assert.deepEqual(cand.consoleErrors, [], `${spec.tag} console errors: ${JSON.stringify(cand.consoleErrors)}`);
    if (spec.allowUniformReference) {
      const mean = cand.frame?.meanRgb ?? [0, 0, 0];
      assert.ok(mean[0] + mean[1] + mean[2] > 10, `${spec.tag} rendered black image`);
    } else {
      assert.ok(cand.frame?.lumaStdDev > 1.0, `${spec.tag} rendered flat/blank image`);
    }
    assert.equal(ref.ok, true, ref.error ?? `${spec.tag} reference failed`);
    if (expected) {
      assert.deepEqual(ref.pageErrors, []);
      assert.deepEqual(ref.consoleErrors, []);
      assert.ok(ref.frame.lumaStdDev > 1, `${spec.tag} blank source control`);
      assert.ok(cand.adapter, `${spec.tag} missing device information`);
    }
    if (spec.isWebGPU) {
      assert.ok(ref.webgpuContextCalls >= 1, `${spec.tag} reference must run through WebGPU`);
      assert.equal(ref.webglContextCalls, 0, `${spec.tag} reference must not fall back to WebGL`);
      assert.deepEqual(ref.gpuErrors, [], `${spec.tag} reference WebGPU errors: ${JSON.stringify(ref.gpuErrors)}`);
      assert.deepEqual(ref.scopedGpuErrors, [], `${spec.tag} reference WebGPU scoped errors: ${JSON.stringify(ref.scopedGpuErrors)}`);
    } else {
      assert.equal(ref.webgpuContextCalls, 0);
      assert.ok(ref.webglContextCalls >= 1);
    }
    assert.equal(diff.comparable, true, `${spec.tag} missing comparable grid`);
    // Only the forced parity lane compares source appearance. The automatic
    // lane records its visual delta separately from submission ownership.
    if (!expected) assert.ok(diff.mae <= spec.maxMae, `${spec.tag} MAE too high vs reference: ${diff.mae}/255 (limit ${spec.maxMae})`);
    return summary;
  } finally {
    try { fs.rmSync(outDir, { recursive: true, force: true }); } catch {}
  }
}

const automatic = process.argv[2] === '--automatic';
const arg = (process.argv[automatic ? 3 : 2] || 'all').toLowerCase();
const cases = automatic ? AUTOMATIC : FLAGSHIPS;
const selected = arg === 'all' ? Object.keys(cases) : arg.split(',').map((s) => s.trim()).filter(Boolean);
for (const key of selected) {
  if (!Object.hasOwn(cases,key)) throw new Error(`Unknown flagship "${key}" (expected ${Object.keys(cases).join(', ')}, or all)`);
  const spec = FLAGSHIPS[key] ?? {tag:key,entryRel:`examples/${key}.html`,settleMs:2400,onDemand:false};
  await runFlagship(spec, automatic ? AUTOMATIC[key] : undefined);
}
console.log(`[flagships:${selected.join(',')}] PASS`);
