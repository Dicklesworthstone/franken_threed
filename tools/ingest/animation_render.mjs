/**
 * Explicit WebGPU material/draw submission for GPU deformers and BufferGeometry residency.
 * This pass owns an aligned uniform arena and index buffers, not the supplied
 * device, borrowed geometry buffers, attachments, camera, frame loop or source scene objects.
 * It is NOT an automatic Three.js renderer replacement: no automatic shadow
 * fitting, tone mapping, implicit sorting or culling. RGB inputs are linear; an -srgb
 * attachment view supplies the display transfer function. Unsupported material
 * fields are rejected rather than silently rendered as unlit.
 *
 * await createGpuAnimationRenderer(device, {format, depthFormat, sampleCount});
 * await renderer.addMesh(deformer, {indices?, baseColor?, doubleSided?,
 *   alphaMode?: 'OPAQUE'|'MASK'|'BLEND', alphaCutoff?, texCoords?, vertexColors?,
 *   baseColorTexture?: {view, sampler}, uvTransform?});
 * UVs are packed XY; vertex colors are linear RGB or RGBA, decoded from any
 * normalized integer source. The texture is a borrowed filterable 2D float
 * view with straight alpha. Use an -srgb view for sRGB-encoded base-color data:
 * hardware sampling decodes RGB, not alpha. The caller owns texture creation,
 * mip levels and sampler settings. No flipY or color conversion is guessed.
 * UV/color arrays supplied in addMesh options are copied once for deformers.
 * createGpuBufferGeometry handles instead bind their own versioned source streams
 * directly. For that path vertexColors is a boolean (default true), index/UV
 * options must be omitted, and source drawRange intersects each draw. Updates and
 * residency replacement are explicit; layout changes require a new registration.
 * See BUFFER_GEOMETRY_GPU.md; no Three.js material conversion is implied.
 * uvTransform=[a,b,c,d,tx,ty] maps (u,v) to (a*u+c*v+tx,b*u+d*v+ty).
 * A draw may override uvTransform; baseColor * vertexColor * sampledColor is
 * evaluated BEFORE alpha masking/blending. Plain meshes need no texture.
 * renderer.render({colorView, depthView, viewProjection, draws: [mesh, ...]});
 * Frame storeOp/depthStoreOp/stencilStoreOp independently accept 'store'
 * (default) or 'discard'; multisample color resolves still run when discarded.
 * clearAttachmentsBeforeScissor:true uses full-attachment load-op clears.
 * The default uses GL-style scissored clears when a rectangle is supplied.
 * clearStencilMask preserves unselected bits of an eight-bit stencil clear;
 * partial masks use a replace draw, independently of the draw viewport.
 * With format:null the same draw/index/alpha-mask path writes only depth. A
 * depth attachment is required, color/resolve attachments are forbidden, and
 * materials must be unlit OPAQUE or MASK (no guessed BLEND shadow policy).
 *
 * A draw may instead be {mesh, worldMatrix?, baseColor?, first?, count?}.
 * viewProjection maps world space to WebGPU clip space (depth 0..1). Each draw
 * snapshots a separate matrix/color uniform range; render() submits immediately.
 * Thus render(pose A); update(pose B); render(pose B) preserves both uses. A
 * recorded-but-unsubmitted external draw must still precede the next update.
 * BLEND preserves input order and disables depth writes; callers order transparent
 * draws. OPAQUE ignores input alpha; MASK discards below its threshold and writes
 * opaque alpha. Negative-determinant world transforms reverse front-face winding.
 * side:'front'|'back'|'double' replaces the doubleSided shorthand when supplied.
 * depthTest/depthWrite/colorWrite select fixed pipeline state. Disabled depth
 * testing also disables writes. Omitting depthWrite retains the BLEND default.
 * MASK draws may override alphaCutoff in their own current 256-byte packet.
 * depthCompare selects any native comparison (default 'less-equal').
 * threeLights:true admits per-light decay (default 2) and hard spot cones and
 * uses the pinned Three punctual falloff for every material profile.
 *
 * shading is 'unlit' (default), 'lambert', 'phong', 'toon', or 'metallic-roughness'. Lit meshes
 * require the deformer's normal attribute and invertible world transforms.
 * Metallic-roughnessness uses GGX/Smith-correlated visibility and Schlick Fresnel,
 * with metallicFactor/roughnessFactor in [0,1] (both default 1) and an explicit
 * perceptual roughness floor of 0.045. Lit materials accept emissiveFactor RGB.
 * Lit materials also accept normalTexture and emissiveTexture; metallic-roughness
 * accepts metallicRoughnessTexture. The native Three profile also accepts
 * independent metallicTexture / roughnessTexture (blue / green). Each is a borrowed {view, sampler}, like
 * baseColorTexture. Maps inherit texCoords and uvTransform by default. Optional
 * mapCoordinates[field]={texCoords?,uvTransform?} selects independent static UVs
 * for an existing map. Its local transform is baked once into the surface stream;
 * the shared material/per-draw uvTransform is then applied AFTER that transform.
 * No extra uniforms, textures or vertex buffers are needed. Use
 * linear views for normals and metallic-roughness (G=roughness, B=metallic),
 * and an sRGB view for sRGB emissive data. Emission is multiplied by its factor.
 * Normal mapping uses authored deformed tangents and their w handedness when
 * present, otherwise a fragment-derivative cotangent frame from current world
 * positions and normal-map UVs. This is not MikkTSpace tangent generation.
 * normalScale (default 1, a number or [x, y] pair, also a per-draw override)
 * scales tangent X/Y before normalization. For two-channel normal maps,
 * packedNormalMap recovers positive Z before scaling either axis.
 * Tangents are transformed as directions, not normals;
 * reflected worlds and back faces preserve the mapped normal's orientation.
 * Collapsed UV derivatives retain the unperturbed normal; no tangent buffers
 * are allocated or synthesized for the derivative path.
 * Lit materials accept occlusionTexture with a linear view; only R is used.
 * occlusionStrength is in [0,1], defaults to 1 and may be overridden per draw.
 * With environment lighting it multiplies indirect diffuse/specular by
 * 1 + strength * (R - 1), never direct lights, emission or alpha. With no
 * environment or indirectLights it has no lighting effect. Independent UVs use mapCoordinates.
 * The strength occupies named normal-matrix padding: the uniform stays 256 bytes.
 * Metallic-roughness materials accept KHR_materials_clearcoat's clearcoatFactor,
 * clearcoatRoughnessFactor and optional clearcoatTexture (linear R),
 * clearcoatRoughnessTexture (linear G), clearcoatNormalTexture (linear RGB).
 * clearcoatNormalScale accepts a scalar or [x,y], independently of the base.
 * These settings use a 16-byte material uniform; the per-draw packet is unchanged.
 * mutableClearcoat:true opts into mesh.setClearcoat(partialParameters), preserving
 * omitted values without recompilation, allocation or bundle invalidation. Each
 * mutable handle owns its uniform even when instancing shares immutable streams.
 * Submit every prior use before changing it; there are no coating draw overrides.
 * Await renderer.whenIdle() for queued upload errors, including frames not drawn.
 * The coating uses Schlick Fresnel at NdotV, IOR 1.5, the existing GGX lobe/
 * roughness floor, and attenuates the entire base including emission, not alpha.
 * Its default normal is the geometry normal, NOT the base normal map.
 * threeLights:true selects the pinned native Three clearcoat lobe instead:
 * roughness uses R and view-space geometry derivatives; dielectric GGX adds
 * separately to the attenuated base lighting, with emission added afterwards.
 * Environment radiance retains the existing explicit environment profile.
 * The native Three profile also admits positive finite ior, nonnegative finite
 * specularIntensity/specularColor, and independent specularIntensityTexture
 * (alpha) / specularColorTexture (RGB with its declared transfer function).
 * The factors are registration defaults or per-draw overrides. A 32-byte tail
 * follows clipping/UV data; every logical draw owns its values, also in bundles.
 * Pinned physical dielectric Fresnel weights diffuse, metal-blended GGX uses
 * fixed F90=1, and ambient diffuse uses colored multi-scattering energy.
 * Its UV capacity is eleven maps; the generic profile retains eight/nine.
 * These material profiles do not establish complete Three.js/PBR equivalence.
 * Phong uses the pinned r186 normalized Blinn-Phong lobe and exponential Schlick
 * approximation, not the metallic-roughness BRDF. specularColor (linear RGB;
 * default sRGB 0x111111 converted to linear) and shininess (default 30) may vary
 * per draw. specularTexture uses linear R, with independent mapCoordinates.
 * Phong punctual falloff uses r186's distance floor, squared range window and
 * smooth spot penumbra. Its optional prepared environment supplies diffuse IBL,
 * not a Phong reflection/refraction map. flatShading derives current geometric
 * normals in the fragment stage before discard, including deformed geometry.
 * Flat normal mapping uses the derivative tangent frame, not authored tangents.
 * Toon uses r186's signed-angle gradient irradiance, not quantized Lambert.
 * gradientTexture is a borrowed linear 2D view/sampler whose R channel is
 * sampled at ((NdotL+1)/2,0); it needs no geometry UVs or mapCoordinates.
 * Omission selects the derivative-smoothed 0.7/1 ramp. All ramp derivatives and
 * samples run before alpha discard or per-fragment light exits. Toon shares
 * Phong's punctual falloff but has no specular lobe; prepared IBL is diffuse.
 * Matcap requires threeLights:true for camera/view coordinates, but receives
 * no scene lighting. Its optional matcapTexture RGB uses r186's generated
 * view/normal coordinates; omission selects the source gray ramp. Matcap alpha
 * is ignored. No geometry UVs are needed for that map, and texture.channel has
 * no equivalent here: mapChannels/mapCoordinates are rejected for matcapTexture.
 * Its mapTransforms matrix (or shared uvTransform) applies after generation.
 * Base color/normal/opacity maps keep their ordinary UV and alpha contracts.
 *
 * Lit frames require lighting: {cameraPosition:[x,y,z], lights:[...]}, up to
 * eight world-space lights by default or 64 with the enhanced cluster grid.
 * For orthographic views,
 * supply viewDirection (toward the camera) instead of cameraPosition. A draw
 * may override its emissiveFactor, and PBR draws metallicFactor/roughnessFactor.
 * Each light has type,
 * color RGB (default white) and intensity (default 1). Directional/spot
 * direction points FROM the light (default [0,0,-1]); point/spot position is
 * required. Point/spot range, when supplied, is positive. Spot cone angles use
 * radians: 0 <= innerConeAngle < outerConeAngle <= PI/2, defaults 0 and PI/4.
 * Radiance follows KHR_lights_punctual units/attenuation, with a 0.001 distance
 * floor at a punctual singularity. Without an environment, no lights means only emission.
 * Light inputs are snapshotted/uploaded once per submission, not per vertex.
 * No lighting GPU buffer/pipeline is created until a lit mesh is registered.
 * indirectLights:true additionally admits ambient and hemisphere frame lights
 * within the same eight-light/544-byte bound. Hemisphere direction points toward
 * the sky; groundColor supplies its lower-hemisphere linear RGB. They affect
 * diffuse indirect lighting only, including AO, never emission or direct shadows.
 *
 * shadows:true prepares optional projected-shadow variants for lit materials.
 * A frame may pass shadow:{map,lightIndex:0,bias:0.0005,normalBias:0,strength:1},
 * where map is a current createGpuAnimationShadowMap from the same device. Fixed
 * 3x3 PCF attenuates only that directional/spot light, never material emission.
 * Bias subtracts clip depth; normalBias offsets world units along the shading
 * normal. Render the map again after changing caster poses or its light camera.
 * No shadow textures/bindings are synthesized for ordinary non-shadow frames.
 * Enhanced shadowMode:"spots" uses {map,spots} with one to three projections
 * in depth-array order. Each entry carries its own viewProjection, lightIndex
 * in the original lighting packet, and comparison settings.
 *
 * environment:true prepares optional image-based lighting variants for lit
 * materials. A frame may pass environment:{map,intensity:1,rotation:[...]},
 * borrowing a completed createGpuAnimationEnvironment from the same device.
 * Rotation is a column-major world-to-environment 3x3; omit it for identity.
 * Lambert uses diffuse E/pi; metallic-roughness also samples GGX radiance mips
 * and the matching DFG LUT. Environment intensity never scales direct lights
 * or emission, and projected shadows never attenuate the environment.
 * No environment texture is owned, copied or synthesized here. The extra
 * 64-byte uniform is charged to maxBytes; maps retain their separate budget.
 * Null/omitted frame.environment selects the original direct-only pipelines.
 * See ANIMATION_ENVIRONMENT.md for the single-scattering profile and ownership.
 *
 * fog:true admits frame.fog as a linear/exp2 descriptor from animation_fog.mjs.
 * One shared 48-byte uniform fogs final shaded RGB before blending; alpha,
 * coverage, background and depth-only rendering are unchanged. depthFromClip
 * recovers positive view depth from homogeneous native clip position in the
 * vertex stage, before perspective division. Null disables the live effect.
 * No depth texture, extra draw, or larger per-draw packet is introduced.
 *
 * instancing:true replaces the per-draw uniform binding with a read-only storage
 * arena and native instance-index addressing. Consecutive compatible OPAQUE/MASK
 * draws share draw()/drawIndexed(); BLEND and incompatible inputs stay separate.
 * Identical immutable index and UV/color streams are shared after full byte
 * comparison; identical borrowed view/sampler tuples share a texture bind group.
 * Sharing retains one bounded CPU comparison copy per unique GPU stream and
 * reference-counts mesh ownership. Failed registrations cannot publish aliases.
 * No draw sorting, geometry copying, frame deferral or CPU matrix arithmetic is
 * changed. maxDraws counts logical instances, drawCount retains that meaning, and
 * drawCallCount reports native calls in the last successful submission. The
 * default false keeps the original uniform/shader path and device requirements.
 *
 * renderBundles:true caches bounded, structurally identical draw schedules.
 * Buffer contents and per-frame uniforms stay live; resources, offsets, order
 * and draw ranges must match. maxRenderBundles (default 4) caps cached schedules,
 * each bounded by maxDraws. Set frame.renderBundles:false for direct submission;
 * returning to true reuses still-valid schedules. clearRenderBundles() releases
 * cache references explicitly. Mesh retirement, renderer disposal and device
 * loss invalidate them. drawCallCount still counts actual GPU draws inside the
 * bundles; bundleDiagnostics reports host builds/reuses separately. Native
 * command memory is opaque; no exact byte-size or measured speedup is claimed.
 *
 * clipping:true enables world-space half-space clipping for color and depth.
 * frame.clippingPlanes and draw.clippingPlanes contain [nx,ny,nz,constant]
 * tuples; negative signed distances are removed. draw.clipIntersection:true
 * intersects the local removed half-spaces; global planes always union.
 * maxClippingPlanes (default 8, maximum 64) bounds their combined count per draw.
 * Every use snapshots planes into its own expanded draw packet; default-off
 * renderers retain their original 256-byte packet. Plane edits/count changes
 * need no material recompilation and remain live inside reused render bundles.
 *
 * textureTransforms:true gives each draw eight independent affine map transforms.
 * Material mapChannels selects source uv/uv1/uv2/uv3 (0..3) per texture field;
 * mapTransforms supplies registration defaults or live per-draw overrides.
 * An override replaces the shared uvTransform, after static mapCoordinates.
 * The bounded 256-byte UV tail follows clipping, with no shared mutable map
 * uniform and no vertex repacking. See ANIMATION_UV.md for the full contract.
 *
 * alphaMaps:true admits alphaTexture on every shading profile, including depth.
 * Its GREEN channel multiplies base/color-map/vertex opacity before alpha test
 * and blending, never RGB. alphaTextureComponent:'r' selects the pinned native
 * r186 node-material red component; the explicit/WebGL default remains 'g'.
 * The optional ninth map supports independent UVs and
 * live transforms; textureTransforms adds 32 packet bytes only in this profile.
 * alphaTest:true also permits tested BLEND materials; alphaCutoff stays live.
 * This does not add stochastic alpha, alpha-to-coverage or translucent shadows.
 *
 * Materials also accept explicit blend:{color,alpha} equations/factors (null
 * disables blending), premultipliedAlpha, stencil:{front,back,readMask,writeMask},
 * and depthBias/depthBiasSlopeScale/depthBiasClamp. blendConstant and
 * stencilReference are snapshotted per use, including inside cached bundles.
 * Stencil requires a combined depth-stencil format; frames control its load/clear.
 * These are native fixed-function paths, not programmable shader-hook support.
 *
 * Host validation finishes before GPU writes. Driver errors are terminal, not
 * rollbackable. version acknowledges submission, not completion: await whenIdle()
 * for cumulative draw/deformation validation, OOM and device-loss errors.
 * Disposal rejects pending registrations and host waits; it does not complete
 * already submitted GPU work or dispose borrowed geometry or the device.
 */
import { animationDfgWgsl } from "./animation_dfg.mjs";
import { DAYLIGHT_SKY_WGSL } from "./animation_output.mjs";
import {animationUvBytes, animationUvFields, snapshotAnimationMapTransforms,
  animationMapChannelKey, packAnimationMapTransforms} from "./animation_uv.mjs";
import {animationClippingBytes, animationClippingFields, animationClippingWgsl,
  snapshotAnimationClipping, packAnimationClipping} from "./animation_clipping.mjs";
import {canRecycleNodeBindings, createAnimationRenderBundleCache, encodeAnimationRenderSpans, exposeAnimationCommands} from "./animation_render_bundles.mjs";
import {createProgramMeshes} from "./animation_program_mesh.mjs";
import {createThreeNodeProgramMeshes} from "./three_node_program_gpu.mjs";
import {subscribeGpuDeviceLoss, waitForGpuWork} from "./gpu_device_loss.mjs";
import {submitCanvasDraw} from "./gpu_canvas.mjs";
import {createAnimationColorTargetProfile} from "./animation_color_target.mjs";
import {inspectGpuRenderTargetColors} from "./gpu_render_target.mjs";
import {snapshotAnimationRaster, snapshotAnimationRasterUse, hasAnimationStencil,
  ANIMATION_NORMAL_BLEND} from "./animation_raster.mjs";
import {bufferGeometrySnapshot, instanceAttributesSnapshot} from "./gpu_buffer_geometry.mjs";
import {
  CSM3_SHADOW_UNIFORM_BYTES,
  createShadowTiles,
  packCsm3Shadow,
  packProjectedShadow,
  projectedCsm3PcssWgsl,
  projectedShadowWgsl,
  shadowThicknessWgsl,
  SHADOW_UNIFORM_BYTES,
  SUN_SHADOW_EXTRA_BYTES,
  TILED_SHADOW_BYTES,
} from "./animation_shadow_receiver.mjs";
import { emitPennerSssWgsl, getOrCreatePennerSssLut } from "./gpu_penner_sss.mjs";
export class AnimationRenderError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "AnimationRenderError";
    this.code = code;
  }
}
const fail = (code, message) => {
  throw new AnimationRenderError(code, message);
};
const COPY_DST = 8,
  INDEX = 16,
  VERTEX = 32,
  UNIFORM = 64,
  STORAGE = 128,
  VERTEX_STAGE = 1,
  FRAGMENT_STAGE = 2;
const UNIFORM_BYTES = 256;
const DEPTH_COMPARE = Object.freeze(['less-equal', 'never', 'less', 'equal', 'greater', 'not-equal', 'greater-equal', 'always']);
const MAX_LIGHTS = 8,
  LIGHT_BYTES = 32 + MAX_LIGHTS * 64;
const UV_IDENTITY = Object.freeze([1, 0, 0, 1, 0, 0]);
// Stable sampler/texture pairs. Layouts contain only the maps actually used;
// absent maps neither allocate placeholders nor consume texture bindings.
const MAP_FIELDS = Object.freeze([
  "baseColorTexture",
  "metallicRoughnessTexture",
  "normalTexture",
  "emissiveTexture",
  "occlusionTexture",
  "clearcoatTexture",
  "clearcoatRoughnessTexture",
  "clearcoatNormalTexture",
  "alphaTexture",
  "specularIntensityTexture",
  "specularColorTexture",
  "metallicTexture",
  "roughnessTexture",
]);
// The exclusive Phong specular map shares slot 1 with the PBR parameter map.
// No dummy textures, additional bindings or larger per-draw arena are needed.
const PHONG_MAP_FIELDS = Object.freeze(MAP_FIELDS.map((field, slot) =>
  slot === 1 ? "specularTexture" : field));
const TOON_MAP_FIELDS = Object.freeze(MAP_FIELDS.map((field, slot) =>
  slot === 1 ? "gradientTexture" : field));
const MATCAP_MAP_FIELDS = Object.freeze(MAP_FIELDS.map((field, slot) =>
  slot === 1 ? "matcapTexture" : field));
const PHONG_SPECULAR = Object.freeze([0.005605391621829107, 0.005605391621829107, 0.005605391621829107]);
const COAT_FIELDS = Object.freeze([
  "clearcoatFactor",
  "clearcoatRoughnessFactor",
  "clearcoatNormalScale",
]);
const COAT_LAYOUT = 1 << 13,
  COAT_BYTES = 16;
const PHYSICAL_SPECULAR_MAPS = (1 << 9) | (1 << 10);
const SEPARATE_PBR_MAPS = (1 << 11) | (1 << 12);
const EXTENDED_MAPS = PHYSICAL_SPECULAR_MAPS | SEPARATE_PBR_MAPS;
const PHYSICAL_SPECULAR_BYTES = 32;
const PHYSICAL_SPECULAR_DEFAULT = Object.freeze([1, 1, 1, 0, 1.5, 1, 0, 0]);
const MAP_NAMES = Object.freeze([
  "color",
  "metallic_roughness",
  "normal_map",
  "emissive",
  "occlusion",
  "clearcoat",
  "clearcoat_roughness",
  "clearcoat_normal",
  "alpha",
  "specular_intensity",
  "specular_color",
  "metallic",
  "roughness",
]);
const MAP_SLOTS = Object.freeze(MAP_FIELDS.map((_, slot) => slot));
const mapMaskFor = (variant) =>
  variant.includes("maps-")
    ? Number(variant.split("maps-")[1])
    : variant.endsWith("texture")
      ? 1
      : 0;
const coordinateMaskFor = (variant) => Number(/uv-(\d+)-/.exec(variant)?.[1] ?? 0);
const mapSlots = (mask) => MAP_SLOTS.filter((slot) => mask & (1 << slot));
// Binding 16 belongs to the existing clearcoat uniform. The optional alpha
// sampler/view use 17/18, so coating and opacity never alias a resource slot.
const mapBinding = slot => slot * 2 + Number(slot >= 8);
const lightingVariant = (variant, shadowed, environmentLit) =>
  variant.replace(
    /^lit-/,
    `lit-${shadowed ? "shadow-" : ""}${environmentLit ? "environment-" : ""}`,
  );
export const ANIMATION_RENDER_WGSL = /* wgsl */ `
struct DrawInfo { clip_from_local: mat4x4<f32>, color: vec4<f32>, options: vec4<f32> }
@group(0) @binding(0) var<uniform> draw_info: DrawInfo;
@vertex fn vertex_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
  return draw_info.clip_from_local * vec4<f32>(position, 1.0);
}
@fragment fn fragment_main() -> @location(0) vec4<f32> {
  if (draw_info.options.x >= 0.0 && draw_info.color.a < draw_info.options.x) { discard; }
  return vec4<f32>(draw_info.color.rgb, select(1.0, draw_info.color.a, draw_info.options.y > 0.0));
}
`;
// r186 ColorSpaceFunctions sRGBTransferOETF, per component.
const SRGB_OETF_WGSL = `
fn f3d_srgb_oetf(c: vec3<f32>) -> vec3<f32> {
  let low = c * 12.92;
  let high = pow(max(c, vec3<f32>(0.0)), vec3<f32>(0.41666)) * 1.055 - vec3<f32>(0.055);
  return select(high, low, c <= vec3<f32>(0.0031308));
}`;
// Equations: glTF 2.0 Appendix B and KHR_lights_punctual (Khronos).
// https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation
// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_lights_punctual
// Clearcoat has its own tangent-space normal; it never inherits a perturbed
// base normal. Derivatives are evaluated by the caller before any alpha discard.
function clearcoatNormalCode(derivative) {
  return /* wgsl */ `
  {
    let normal = coat_normal;
    ${
      derivative
        ? `let position_scale = max(max(max(abs(coat_position_dx.x), abs(coat_position_dx.y)), abs(coat_position_dx.z)), max(max(abs(coat_position_dy.x), abs(coat_position_dy.y)), abs(coat_position_dy.z)));
    let uv_scale = max(max(abs(coat_uv_dx.x), abs(coat_uv_dx.y)), max(abs(coat_uv_dy.x), abs(coat_uv_dy.y)));
    let q0 = coat_position_dx / max(position_scale, 1e-20);
    let q1 = coat_position_dy / max(position_scale, 1e-20);
    let st0 = coat_uv_dx / max(uv_scale, 1e-20);
    let st1 = coat_uv_dy / max(uv_scale, 1e-20);
    let orientation = select(-1.0, 1.0, dot(cross(q0, q1), normal) >= 0.0);
    let raw_tangent = (cross(q1, normal) * st0.x + cross(normal, q0) * st1.x) * orientation;
    let raw_bitangent = (cross(q1, normal) * st0.y + cross(normal, q0) * st1.y) * orientation;
    let frame_length2 = max(dot(raw_tangent, raw_tangent), dot(raw_bitangent, raw_bitangent));
    var frame_scale = 0.0;
    if (frame_length2 > 0.0) { frame_scale = inverseSqrt(frame_length2); }
    let tangent = raw_tangent * frame_scale;
    let bitangent = raw_bitangent * frame_scale;`
        : `let tangent = unit_vector(input.tangent.xyz - normal * dot(normal, input.tangent.xyz));
    let bitangent = cross(normal, tangent) * select(-1.0, 1.0, input.tangent.w >= 0.0);`
    }
    var mapped = clearcoat_normal_texel.xyz * 2.0 - vec3<f32>(1.0);
    mapped = vec3<f32>(mapped.xy * clearcoat_info.zw, mapped.z);
    coat_normal = unit_vector(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z);
  }`;
}
/**
 * Kaplanyan & Hill (SIGGRAPH 2016 / Filament) screen-space geometric specular
 * anti-aliasing: estimates normal curvature variance from screen-space
 * derivatives and widens microfacet roughness2 conservatively to eliminate
 * sparkling specular aliasing on glossy micro-geometry.
 */
export const KAPLANYAN_HILL_SPECULAR_AA_WGSL = /* wgsl */ `
fn f3d_kaplanyan_hill_roughness(
  perceptual_roughness: f32,
  normal: vec3<f32>,
  variance_scale: f32,
  threshold: f32
) -> f32 {
  let dndu = dpdx(normal);
  let dndv = dpdy(normal);
  let variance = variance_scale * (dot(dndu, dndu) + dot(dndv, dndv));
  let kernel_roughness2 = min(2.0 * variance, threshold);
  let alpha = perceptual_roughness * perceptual_roughness;
  let alpha2 = alpha * alpha;
  let filtered_alpha2 = clamp(alpha2 + kernel_roughness2, 0.0, 1.0);
  return sqrt(sqrt(filtered_alpha2));
}
`;

// Karis sphere approximation in units of distance to the emitter. Move only
// the specular sample toward the reflection ray. Keep the spot cone, falloff
// and diffuse response evaluated at the actual light center.
export const BULB_SPECULAR_WGSL = /* wgsl */ `
fn f3d_bulb(center: vec3<f32>, ray: vec3<f32>, angular_radius: f32, alpha: f32) -> vec4<f32> {
  if (angular_radius <= 0.0) { return vec4<f32>(center, 1.0); }
  let radius = min(angular_radius, 0.999);
  let offset = max(dot(center, ray), 0.0) * ray - center;
  let closest = center + offset * min(1.0, radius / max(length(offset), 1e-7));
  let widened = min(1.0, alpha + 0.5 * radius);
  let scale = alpha / max(widened, 1e-7);
  return vec4<f32>(normalize(closest), scale * scale);
}
`;

// Average the GGX distribution over the sun's projected footprint. The
// half-vector stretches perpendicular to the plane of incidence by 1/V.H.
// Evaluate the distance in the tangent plane to avoid subtracting near-ones
// at the peak. Only the staged sun has a known angular radius.
export const SOLAR_DISC_WGSL = /* wgsl */ `
fn f3d_sun_ggx(n:vec3f,v:vec3f,h:vec3f,vh:f32,a2:f32,radius:f32,point:f32)->f32 {
  let minor=0.25*radius*radius*(1.0-a2);
  let axes=vec2f(minor/max(vh*vh,0.0004),minor);
  let tangent=h-n*max(dot(n,h),0.0);
  let d2=dot(tangent,tangent)*(1.0-a2);
  if(axes.x<0.0003*(a2+d2)){return point;}
  let side=cross(n,v);
  let offset=dot(tangent,side);
  let x=min(d2,(1.0-a2)*offset*offset/max(dot(side,side),1e-10));
  let pos=vec2f(x,d2-x);
  // Seed with the circular solution in the direction of the offset.
  // At the center t=1 for any footprint. Rationalize the positive root.
  let weights=pos*(a2+axes.yx);
  let r2=dot(weights,axes)/max(weights.x+weights.y,1e-24);
  let q=a2+d2-r2;
  let root=sqrt(q*q+4.0*a2*r2);
  var t=1.0;
  if(q<0.0){t=(root-q)/(2.0*r2);}
  else{t=2.0*a2/(root+q);}
  // Solve t * (1 + sum(pos / (a2 + t*axes))) = 1 on [0,1].
  // A circular footprint already has the exact solution.
  if(axes.x>minor*1.0001){
    for(var j=0;j<3;j++){
      let inv=1.0/(a2+t*axes);
      let u=pos*inv;
      t+=(1.0-t*(1.0+u.x+u.y))/(1.0+a2*dot(u,inv));
    }
  }
  let inv=1.0/(a2+t*axes);
  return t*sqrt(inv.x*inv.y)/(3.14159265359*(1.0+a2*dot(pos*inv,inv)));
}
`;

// A luminous tube has two different representative points. Diffuse follows
// the closest point on its spine, gloss follows the reflected eye ray.
function fixtureWgsl(room) {
  return /* wgsl */ `
fn ring_offset(delta:vec3f, axis:vec3f, span:f32) -> vec3f {
  let flat=delta-axis*dot(delta,axis);
  let r2=dot(flat,flat);
  if(r2>1e-16){return span*(flat*inverseSqrt(r2));}
  return span*normalize(cross(axis,select(vec3f(0,1,0),vec3f(1,0,0),abs(axis.y)>0.9)));
}
fn fixture_light(f:Light, p:vec3f, n:vec3f, reflected:vec3f, diffuse:vec3f, fresnel:vec3f, alpha:f32) -> vec3f {
  let center=f.vector.xyz-p;
  let radius=f.vector.w;
  let axis=f.direction.xyz;
  let span=f.direction.w;
  let reach=f.radiance.w;
  var nearest=center;
  var glossy=center;
  if(span>0.0){
    let along=dot(center,axis);
    nearest-=axis*clamp(along,-span,span);
    let tilt=dot(reflected,axis);
    let t=(dot(center,reflected)*tilt-along)/max(1.0-tilt*tilt,1e-5);
    glossy+=axis*clamp(t,-span,span);
  }else if(span<0.0){
    nearest-=ring_offset(center,axis,-span);
    let tilt=dot(reflected,axis);
    if(abs(tilt)>0.001){
      let t=max(0.0,dot(center,axis)/tilt);
      glossy-=ring_offset(center-reflected*t,axis,-span);
    }else{glossy=nearest;}
  }
  let d2=dot(nearest,nearest);
  if(d2>=reach*reach || d2<=radius*radius || dot(nearest,n)< -radius){return vec3f(0);}
  let d=sqrt(d2);
  let light=nearest/d;
  let width=radius/d;
  let nl=saturate(dot(n,light)+0.25*width);
  // Integrate the apparent length. At close range a long strip decays
  // linearly with distance, then follows inverse square beyond its ends.
  let extent=select(span,-3.141593*span,span<0.0);
  let projected=extent*sqrt(saturate(1.0-dot(light,axis)*dot(light,axis)));
  let lengthFactor=select(projected,extent,span<0.0);
  let solid=min(1.0,width*(width+1.27324*lengthFactor*inverseSqrt(d2+lengthFactor*lengthFactor)));
  let alongRay=max(dot(glossy,reflected),0.0);
  let miss=max(length(glossy-alongRay*reflected)-radius,0.0);
  let blur=radius+alpha*length(glossy);
  let core=radius/blur;
  let lobe=blur*blur/(blur*blur+miss*miss);
  let spec=select(core*core,core,span!=0.0)*lobe*lobe*saturate(alongRay/radius);
  let falloff=1.0-smoothstep(0.55*reach,reach,d);
  var flux=f.radiance.rgb*falloff;
  ${room ? `if(room.state.x>0.0){
    let origin=p+n*room.state.z;
    let start=origin-(room.bounds.xyz+2.0*room.bounds.w);
    let limit=d-1.5*radius;
    if(any(max(abs(start),abs(start+light*limit))>=f.cone.xyz)){
      flux*=room_visibility(origin,light,limit);
    }
  }` : ""}
  return flux*(diffuse*(nl*solid)+fresnel*spec);
}
`;
}

/**
 * Fdez-Agüera (JCGT 2019) multi-scattering GGX energy compensation factor for
 * direct microfacet specular lobes, preventing energy loss on rough conductors
 * and dielectrics (`roughness > 0.5`).
 */
export const MULTI_SCATTERING_GGX_WGSL = /* wgsl */ `
fn f3d_multiscatter_ggx_comp(f0: vec3<f32>, dfg_ess: f32) -> vec3<f32> {
  let ess = clamp(dfg_ess, 0.05, 1.0);
  return f0 * (1.0 / ess - 1.0) + vec3<f32>(1.0);
}
`;

/**
 * Portsmouth, Kutz & Hill (JCGT 2025) Energy-Preserving Oren-Nayar (EON)
 * rough diffuse BRDF (`F3D-VQ2.20`, matching Blender 4.3+ Principled BSDF v2).
 * Closed-form, strictly reciprocal (`f(L, V) == f(V, L)`), energy-conserving
 * (white-furnace directional albedo <= 1.0 for all roughness & view angles),
 * and reduces identically to Lambert (`albedo / PI`) when `roughness == 0`.
 */
export const EON_DIFFUSE_WGSL = /* wgsl */ `
fn f3d_eon_g_fit(mu: f32) -> f32 {
  let x = clamp(1.0 - mu, 0.0, 1.0);
  return x * (0.0571085289 + x * (0.491881867 + x * (-0.332181442 + x * 0.0714429953)));
}
fn f3d_eon_diffuse_brdf(albedo: vec3<f32>, roughness: f32, n: vec3<f32>, l: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
  let r = clamp(roughness, 0.0, 1.0);
  let inv_pi = 0.3183098861837907;
  let af = 1.0 / (1.0 + 0.2877934092108174 * r);
  let bf = r * af;
  let mu_i = clamp(dot(n, l), 0.0, 1.0);
  let mu_o = clamp(dot(n, v), 0.0, 1.0);
  let s = dot(l, v) - mu_i * mu_o;
  let t = select(1.0, max(max(mu_i, mu_o), 1e-5), s > 0.0);
  let f_ss = albedo * (inv_pi * max(af + bf * (s / t), 0.0));
  let e_i = clamp(af * (1.0 + r * f3d_eon_g_fit(mu_i)), 0.0, 1.0);
  let e_o = clamp(af * (1.0 + r * f3d_eon_g_fit(mu_o)), 0.0, 1.0);
  let e_avg = clamp(af * (1.0 + 0.0724969454524921 * r), 0.0, 0.9999);
  let rho = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
  let rho_ms = (rho * rho * e_avg) / max(vec3<f32>(1.0) - rho * (1.0 - e_avg), vec3<f32>(1e-4));
  let f_ms = rho_ms * (inv_pi * (1.0 - e_i) * (1.0 - e_o) / max(1.0 - e_avg, 1e-5));
  return select(albedo * inv_pi, f_ss + f_ms, r > 1e-4);
}
`;

/**
 * Analytic geometric-vs-shading normal horizon specular occlusion (`F3D-VQ2.20`).
 * Attenuates physically impossible specular highlights when a steep normal map
 * tilts the reflection or light vector below the geometric surface horizon;
 * returns exact `1.0` on unperturbed smooth geometry.
 */
export const HORIZON_SPECULAR_OCCLUSION_WGSL = /* wgsl */ `
fn f3d_horizon_specular_occlusion(geo_n: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>) -> f32 {
  let refl = reflect(-v, n);
  let h_r = clamp(1.0 + 1.3 * dot(refl, geo_n), 0.0, 1.0);
  let h_l = clamp(1.0 + 1.3 * dot(l, geo_n), 0.0, 1.0);
  return (h_r * h_r) * (h_l * h_l);
}
`;

export const INDIRECT_HORIZON_WGSL = /* wgsl */ `
// A mapped reflection can point into the surface. Broader lobes still
// see part of the sky. Preserve unperturbed and degenerate directions.
fn indirect_visibility(geo:vec3f,n:vec3f,v:vec3f,rough:f32) -> f32 {
  if (dot(n,n)==0.0 || all(n==geo)) { return 1.0; }
  let width = mix(0.14, 0.65, saturate(rough*rough));
  // At a smooth silhouette even the unperturbed reflection can be
  // below the horizon. Only attenuate the additional tilt from the map.
  let baseline = min(0.0, dot(v,geo));
  return smoothstep(-width, 0.0, dot(reflect(-v,n),geo) - baseline);
}
`;

/**
 * Pure JS reference evaluator for EON (Portsmouth et al. 2025) rough diffuse BRDF
 * (matches `EON_DIFFUSE_WGSL` bit-for-bit in f32).
 */
export function evaluateEonDiffuseBrdf(albedo, roughness, nl, nv, lDotV) {
  const r = Math.max(0, Math.min(1, roughness));
  const invPi = 1 / Math.PI;
  if (r <= 1e-4) return [albedo[0] * invPi, albedo[1] * invPi, albedo[2] * invPi];
  const c1 = 0.5 - 2 / (3 * Math.PI);
  const c2 = 2 / 3 - 28 / (15 * Math.PI);
  const af = 1 / (1 + c1 * r);
  const bf = r * af;
  const mui = Math.max(0, Math.min(1, nl));
  const muo = Math.max(0, Math.min(1, nv));
  const s = lDotV - mui * muo;
  const t = s > 0 ? Math.max(mui, muo, 1e-5) : 1.0;
  const ssScale = invPi * Math.max(af + bf * (s / t), 0);
  const gFit = (mu) => {
    const x = Math.max(0, Math.min(1, 1 - mu));
    return x * (0.0571085289 + x * (0.491881867 + x * (-0.332181442 + x * 0.0714429953)));
  };
  const ei = Math.max(0, Math.min(1, af * (1 + r * gFit(mui))));
  const eo = Math.max(0, Math.min(1, af * (1 + r * gFit(muo))));
  const eAvg = Math.max(0, Math.min(0.9999, af * (1 + c2 * r)));
  const msFactor = (invPi * (1 - ei) * (1 - eo)) / Math.max(1 - eAvg, 1e-5);
  return [0, 1, 2].map((c) => {
    const rho = Math.max(0, Math.min(1, albedo[c]));
    const rhoMs = (rho * rho * eAvg) / Math.max(1 - rho * (1 - eAvg), 1e-4);
    return albedo[c] * ssScale + rhoMs * msFactor;
  });
}

/**
 * Wyman & McGuire (I3D 2017) mip-stabilized object-space 3D hashed alpha,
 * optionally rotated by Jimenez IGN per frame when `frame_index >= 0.0`.
 * When `frame_index < 0.0`, evaluates a purely deterministic static 3D hash
 * so cached static shadow cascades (CSM3 layers 1 & 2) never bust their cache.
 */
export const HASHED_ALPHA_3D_WGSL = /* wgsl */ `
fn f3d_hash2d(p: vec2<f32>) -> f32 {
  return fract(1.0e4 * sin(17.0 * p.x + 0.1 * p.y) * (0.1 + abs(sin(13.0 * p.y + p.x))));
}
fn f3d_hash3d(p: vec3<f32>) -> f32 {
  return f3d_hash2d(vec2<f32>(f3d_hash2d(p.xy), p.z));
}
fn f3d_hashed_alpha_effective(alpha: f32, cutoff: f32) -> f32 {
  let a = clamp(alpha, 0.0, 1.0);
  if (cutoff <= 0.0001) { return a; }
  if (cutoff >= 0.9999) { return select(0.0, 1.0, a >= 1.0); }
  if (cutoff < 0.5) { return clamp(a / max(2.0 * cutoff, 1e-4), 0.0, 1.0); }
  return clamp((a - (2.0 * cutoff - 1.0)) / max(2.0 * (1.0 - cutoff), 1e-4), 0.0, 1.0);
}
fn f3d_hashed_alpha_3d(obj_pos: vec3<f32>, frag_xy: vec2<f32>, dpos_len: f32, frame_index: f32) -> f32 {
  let max_deriv = max(dpos_len, 1e-6);
  let pix_scale = 1.0 / (0.5 * max_deriv);
  let log_scale = log2(pix_scale);
  let pix_scales = vec2<f32>(exp2(floor(log_scale)), exp2(ceil(log_scale)));
  let alpha_low = f3d_hash3d(floor(pix_scales.x * obj_pos));
  let alpha_high = f3d_hash3d(floor(pix_scales.y * obj_pos));
  let lerp_factor = fract(log_scale);
  let x = (1.0 - lerp_factor) * alpha_low + lerp_factor * alpha_high;
  let a = min(lerp_factor, 1.0 - lerp_factor);
  let cases = vec3<f32>(
    x * x / max(2.0 * a * (1.0 - a), 1e-5),
    (x - 0.5 * a) / max(1.0 - a, 1e-5),
    1.0 - ((1.0 - x) * (1.0 - x) / max(2.0 * a * (1.0 - a), 1e-5)),
  );
  var h = select(select(cases.z, cases.y, x < (1.0 - a)), cases.x, x < a);
  if (frame_index >= 0.0) {
    let j = frag_xy + vec2<f32>(5.588238 * frame_index, 5.588238 * frame_index);
    let ign = fract(52.9829189 * fract(dot(j, vec2<f32>(0.06711056, 0.00583715))));
    h = fract(h + ign);
  }
  return clamp(h, 1.0 / 255.0, 254.0 / 255.0);
}
`;

/**
 * Chiang, Li & Burley (SIGGRAPH 2019) / Cycles smooth shadow-terminator offset:
 * lifts direct shadow-map sampling along the tangent-plane sagitta toward the
 * smooth vertex normal, strictly zero whenever `N_geom == N_smooth`.
 */
export const SHADOW_TERMINATOR_OFFSET_WGSL = /* wgsl */ `
fn f3d_shadow_terminator_offset(
  n_smooth: vec3<f32>,
  n_geom: vec3<f32>,
  dpos_len: f32,
  dn_len: f32,
  strength: f32
) -> vec3<f32> {
  let cos_ng = clamp(dot(n_geom, n_smooth), 0.0, 1.0);
  let sin2 = max(1.0 - cos_ng * cos_ng, 0.0);
  if (sin2 <= 1e-6 || dn_len <= 1e-6 || strength <= 0.0) {
    return vec3<f32>(0.0);
  }
  let tangent_dir = n_smooth - n_geom * cos_ng;
  let r_local = clamp(dpos_len / max(dn_len, 1e-4), 0.0, min(dpos_len * 200.0, 50.0));
  let lift = min(strength * r_local * (1.0 - cos_ng), r_local * 0.25);
  return (n_smooth + tangent_dir) * lift;
}
`;

/** Pure JS reference matching `f3d_hashed_alpha_effective` for unit verification. */
export function hashedAlphaEffectiveCoverage(alpha, cutoff = 0) {
  const a = Math.max(0, Math.min(1, alpha));
  if (cutoff <= 0.0001) return a;
  if (cutoff >= 0.9999) return a >= 1 ? 1 : 0;
  if (cutoff < 0.5) return Math.max(0, Math.min(1, a / Math.max(2 * cutoff, 1e-4)));
  return Math.max(0, Math.min(1, (a - (2 * cutoff - 1)) / Math.max(2 * (1 - cutoff), 1e-4)));
}

/** Pure JS reference matching `f3d_shadow_terminator_offset` for unit verification. */
export function computeShadowTerminatorOffset(nSmooth, nGeom, dposLen, dnLen, strength = 1.5) {
  const cosNg = Math.max(0, Math.min(1, nGeom[0] * nSmooth[0] + nGeom[1] * nSmooth[1] + nGeom[2] * nSmooth[2]));
  const sin2 = Math.max(1 - cosNg * cosNg, 0);
  if (sin2 <= 1e-6 || dnLen <= 1e-6 || strength <= 0) return [0, 0, 0];
  const tx = nSmooth[0] - nGeom[0] * cosNg;
  const ty = nSmooth[1] - nGeom[1] * cosNg;
  const tz = nSmooth[2] - nGeom[2] * cosNg;
  const rLocal = Math.max(0, Math.min(dposLen / Math.max(dnLen, 1e-4), Math.min(dposLen * 200, 50)));
  const lift = Math.min(strength * rLocal * (1 - cosNg), rLocal * 0.25);
  return [(nSmooth[0] + tx) * lift, (nSmooth[1] + ty) * lift, (nSmooth[2] + tz) * lift];
}

// Reconstruct a bounded world-space slope from the original filtered
// albedo. Differentiate before discard and before branching on draw data.
// Only a recognized tile gets bevels, a recessed joint and individual glaze.
const SURFACE_FINISH_WGSL = /* wgsl */ `
var<private> glaze_albedo: f32 = 1.0;
fn glaze_noise(p:vec2f) -> f32 {
  let i=floor(p);
  let t=fract(p);
  let f=t*t*(3.0-2.0*t);
  var a=fract((i.x+vec4f(0,1,0,1))*0.1031);
  let b=fract((i.y+vec4f(0,0,1,1))*0.0973);
  a=fract((a+b+1.0)*(a*b+0.82)*57.31);
  return mix(mix(a.x,a.y,f.x),mix(a.z,a.w,f.x),f.y);
}
fn surface_finish(n:vec3f, w:vec3f, map_uv:vec2f, paint:vec3f, rough:f32, mode:f32) -> vec4f {
  let grid=select(vec2f(1),vec2f(mode%32.0,floor(mode/32.0)),mode>=33.0);
  let uv=map_uv*grid;
  let wx=dpdx(w);
  let wy=dpdy(w);
  let ux=dpdx(uv);
  let uy=dpdy(uv);
  let luma=sqrt(max(0.0,dot(paint,vec3f(0.2126,0.7152,0.0722))));
  let grain=vec2f(dpdx(luma),dpdy(luma));
  let duv=abs(ux.x*uy.y-ux.y*uy.x);
  let det=dot(n,cross(wx,wy));
  let footprint=max(length(ux),length(uy));
  let span=sqrt(ux*ux+uy*uy);
  let extent=select(footprint,min(span.x,span.y),mode>=2.0);
  if(mode==0.0 || extent>=0.22 || duv<1e-14 || abs(det)<1e-16){return vec4f(n,rough);}
  let fade=1.0-smoothstep(0.04,0.22,extent);
  var dh=grain*0.0035;
  var r=rough+0.06*(0.5-luma);
  if(mode>=2.0){
    let tile=floor(uv);
    let local=fract(uv)-0.5;
    var h=fract(vec3f(tile.xyx)*vec3f(0.1031,0.1030,0.0973));
    h+=dot(h,h.yzx+33.33);
    let seed=fract((h.xxy+h.yzz)*h.zyx)-0.5;
    let seam=0.5-abs(local);
    let along=select(local.x,local.y,seam.x<seam.y);
    var width=0.016;
    if(footprint<0.035){
      let chip=sin(along*88.0+seed.z*23.0)*sin(along*151.0+seed.y*32.0);
      width+=0.009*max(chip,0.0)*(1.0-smoothstep(0.005,0.035,footprint));
    }
    // Integrate the two strips separately. Looking down a row can
    // minify the entire tile length while leaving its width resolved.
    let s=max(0.5*span,vec2f(0.001));
    let halfGap=0.66*width;
    let overlap=min(seam+s,vec2f(halfGap))-max(seam-s,vec2f(-halfGap));
    let cover=mix(saturate(overlap/(2.0*s)),vec2f(2.0*halfGap),smoothstep(vec2f(0.19),vec2f(0.48),s));
    let detail=1.0-smoothstep(0.04,0.22,max(span.x,span.y));
    // Rounded corners expose a little extra mortar where four tiles meet.
    let corner=max(vec2f(0.039)-seam,vec2f(0));
    let curve=all(corner>vec2f(0));
    let roundness=select(0.0,detail,curve);
    let radius=length(corner);
    let blur=max(s.x,s.y);
    let joint=mix(cover.x+cover.y-cover.x*cover.y,
      1.0-smoothstep(width*0.32-blur,width+blur,0.039-radius),roundness);
    let band=saturate((mix(seam,vec2f(0.039-radius),roundness)-0.005+s)/(width+s*2.0));
    let bevel=6.0*band*(1.0-band)*0.004/(width+2.0*s);
    let axis=mix(1.0-cover.yx,corner/max(radius,0.0001),roundness)*
      (1.0-smoothstep(vec2f(0.04),vec2f(0.22),span));
    // Each tile has its own setting angle and slight convexity. The edge
    // derivative points in the actual UV direction even on mirrored meshes.
    let slope=detail*(1.0-joint)*(seed.xy*0.045-0.048*local)-sign(local)*axis*bevel;
    dh=grain*(0.0008*detail)+vec2f(dot(ux,slope),dot(uy,slope));
    r=clamp(mix(rough,r+seed.z*0.20,detail),0.05,1.0);
    // On glossy upward-facing ceramic, a thin film fills low spots before
    // it covers a crown. Vary in continuous tile space across grout lines.
    var fill=0.0;
    if(detail>0.0 && n.y>0.9 && rough<0.32){
      let film=smoothstep(0.9,0.99,n.y)*(1.0-smoothstep(0.18,0.32,rough));
      let level=glaze_noise(uv*0.47)+0.32*glaze_noise(uv*2.3);
      fill=detail*film*smoothstep(0.61,0.84,level+0.12*joint+0.12*dot(local,local)-0.12*seed.z);
      dh*=1.0-0.86*fill;
      r=mix(min(1.0,r+detail*film*0.09),0.065,fill);
    }
    r=mix(r,0.87,joint*(1.0-0.74*fill));
    // Occluded mortar and saturated pores reduce diffuse return. Keep
    // the reflected light and the authored transparency independent.
    // Grid detection already found dark joints in the authored albedo.
    glaze_albedo=1.0-fade*(select(0.32*joint,0.0,mode>=33.0)+0.23*fill);
  }
  // Area ratio converts the height (in texture repeats) to scene units.
  let scale=sqrt(abs(det)/duv);
  let g=(cross(wy,n)*dh.x+cross(n,wx)*dh.y)*(scale/det);
  let bounded=g*inverseSqrt(1.0+6.0*dot(g,g));
  return vec4f(normalize(n-fade*bounded),mix(rough,clamp(r,0.045,1.0),fade));
}
`;

// A solid texture follows the object through rotation, instancing and
// translation. No UV seams or screen-space noise in the specular lobe.
const SOLID_FINISH_WGSL = /* wgsl */ `
var<private> finish_albedo=vec3f(1);
fn solid_corners(code:vec4u)->vec4f {
  let a=(code^(code>>vec4u(16)))*2246822519u;
  return vec4f(a>>vec4u(8))*(1.0/16777216.0);
}
// Four more corners complete the cell across this face. Its other
// four are already the low or high face of the current cell.
fn solid_adjacent_slope(code:vec4u,stride:u32,low:vec4f,high:vec4f,f:vec2f,side:bool)->f32 {
  let ext=solid_corners(code+select(0u-stride,stride+stride,side));
  let v=select(low-ext,ext-high,side);
  let row=mix(v.xz,v.yw,f.x);
  return mix(row.x,row.y,f.y);
}
// xyz is the slope in lattice units and w is the original scalar field.
fn solid_grain(p:vec3f,h:vec3f) -> vec4f {
  let i=vec3u(vec3i(floor(p)));
  let u=fract(p);
  let f=smoothstep(vec3f(0),vec3f(1),u);
  let stride=vec3u(1597334677u,3812015801u,2798796415u);
  let code=(i.x+vec4u(0,1,0,1))*stride.x+(i.y+vec4u(0,0,1,1))*stride.y+i.z*stride.z;
  let top=code+stride.z;
  let lo=solid_corners(code);
  let hi=solid_corners(top);
  let plane=mix(lo,hi,f.z);
  let row=mix(plane.xz,plane.yw,f.x);
  let z=hi-lo;
  let dz=mix(z.xz,z.yw,f.x);
  let slope=vec3f(mix(plane.y-plane.x,plane.w-plane.z,f.y),row.y-row.x,mix(dz.x,dz.y,f.y));
  let d=6.0*u*(1.0-u);
  var gradient=slope*d;
  if(any(h>vec3f(0))) {
    // The mean derivative of smoothstep over width h is d - h²/2
    // inside a cell. Replace the overhang e with the adjacent cubic.
    // h <= 1, so at most one face per axis can be crossed.
    let e=max(vec3f(0),0.5*h-min(u,1.0-u));
    let area=e*e/max(vec3f(1e-7),h);
    var other=vec3f(0);
    if(e.x>0.0){other.x=solid_adjacent_slope(vec4u(code.xz,top.xz),stride.x,vec4f(lo.xz,hi.xz),vec4f(lo.yw,hi.yw),f.yz,u.x>0.5);}
    if(e.y>0.0){other.y=solid_adjacent_slope(vec4u(code.xy,top.xy),stride.y,vec4f(lo.xy,hi.xy),vec4f(lo.zw,hi.zw),f.xz,u.y>0.5);}
    if(e.z>0.0){other.z=solid_adjacent_slope(code,stride.z,lo,hi,f.xy,u.z>0.5);}
    gradient=slope*(d-0.5*h*h+area*(3.0+2.0*e))+other*(area*(3.0-2.0*e));
  }
  return vec4f(gradient,mix(row.x,row.y,f.y)-0.5);
}
fn solid_finish(n:vec3f,p:vec3f,w:vec3f,rough:f32,metal:f32,allow:bool) -> vec4f {
  let dx=dpdx(w);
  let dy=dpdy(w);
  let px=dpdx(p);
  let py=dpdy(p);
  let span=max(length(px),length(py));
  let det=dot(n,cross(dx,dy));
  let amount=select(0.0,smoothstep(0.055,0.24,rough),allow);
  if(amount==0.0 || abs(det)<1e-16){return vec4f(n,rough);}
  // The finest slope is already filtered over the pixel footprint.
  // Ease its fade without extending the cutoff for unresolved pores.
  let fade=smoothstep(vec3f(0.24),vec3f(0.88),span*vec3f(5,46,240));
  let levels=(1.0-vec3f(fade.xy,fade.z*fade.z))*amount;
  var body=vec4f(0);
  var grain=vec4f(0);
  var pore=vec4f(0);
  if(levels.x>0.0){body=levels.x*solid_grain(p*5.0,vec3f(0));}
  if(levels.y>0.0){grain=levels.y*solid_grain(p*46.0,vec3f(0));}
  if(levels.z>0.0){
    let width=min(vec3f(1),240.0*sqrt(px*px+py*py));
    pore=levels.z*solid_grain(p*240.0,width);
  }
  let matte=smoothstep(0.55,0.96,rough)*(1.0-metal);
  // Differentiate the field at the fragment. Differencing heights
  // across a 2x2 quad would move the glints when pixel parity changes.
  let slopeP=(body.xyz*(5.0*0.00085)+grain.xyz*(46.0*0.00049)+pore.xyz*(240.0*0.00043))*(0.5+1.51*matte);
  let grad=cross(dy,n)*dot(slopeP,px)+cross(n,dx)*dot(slopeP,py);
  let slope=grad*(span/(max(length(dx),length(dy))*det));
  finish_albedo=vec3f(1.0+(body.w*0.054+grain.w*0.14+pore.w*0.42)*(0.42+matte));
  let polish=rough-(0.11*body.w+0.14*grain.w+0.09*pore.w);
  return vec4f(normalize(n-slope*inverseSqrt(1.0+9.0*dot(slope,slope))),clamp(polish,0.045,1.0));
}
`;

// A panel carries signed distances along its face and its half extents.
// Both are in scene units after instancing. A unit box can be a ten metre
// wall in one instance and a narrow frame in the next.
const BOX_PANEL = { vertices: 24, indices: 36 };
const PLANE_PANEL = { vertices: 4, indices: 6 };
const EXTERIOR_WGSL = /* wgsl */ `
var<private> pane_reflection:f32;
var<private> behind_glass:vec3f;
var<private> shade_transmission:f32=1.0;
// The eye and the sun see the same opening at different points on the
// shade. Positive distances are inside the cloth. Gather each curtain
// near its tie and let the hem fall back towards the center.
fn fabric_distance(p:vec2f,size:vec2f,style:vec3f) -> f32 {
  if(style.x>0.53){return p.y-size.y*(0.95-style.z*1.43);}
  let h=clamp(p.y/size.y,-1.0,1.0);
  let gather=exp2(-3.7*(h+0.23)*(h+0.23));
  let opening=0.23+0.42*style.z+0.23*gather+0.058*h;
  return abs(p.x-size.x*0.17*(style.y-0.5))-size.x*opening;
}
// Intersect a ray through the opening with an inset room. All distances
// below use the pane's metric basis, independent of the camera and mesh UVs.
fn window_light(panel:vec4f,width:vec2f,eye_depth:f32,slope:vec2f,sun:vec3f,seed:f32,shop:bool) -> vec3f {
  let half_size=panel.zw;
  let p=panel.xy;
  let pixel=max(0.001,max(width.x,width.y));
  let detail=1.0-smoothstep(0.016,0.095,pixel);
  let tint=draw_info.uv_y.rgb;
  let transmission=draw_info.world_from_local[3].w;
  let sunlight=daylight_key(draw_info.uv_x.w*transmission,draw_info.uv_y.w);
  let natural=tint*vec3f(0.67,0.62,0.52);
  let variation=fract(vec3f(0.21,0.64,0.31)+seed*vec3f(0.72,1.51,2.33));
  let wide=shop && half_size.x>half_size.y*0.88;
  let warm=mix(vec3f(1.0,0.39,0.115),vec3f(0.78,0.64,0.46),variation.y);
  let distant=select(natural*0.24,warm*0.064,wide);
  if(pixel>=0.18){return distant;}
  // A reveal hides part of the room in oblique views. Give its edge a
  // filtered highlight rather than letting the virtual wall leak past it.
  let frame=half_size-abs(p+slope*0.105);
  let opening=min(frame.x,frame.y);
  let lining=natural*(0.055+0.23*exp2(-abs(opening+0.013)*77.0));
  let resolve=1.0-smoothstep(0.07,0.18,pixel);
  if(opening < -pixel){return mix(distant,lining,resolve);}
  let extent=half_size+vec2f(0.67,0.48);
  let origin=p+vec2f(0.0,0.12);
  let exit=(extent-sign(slope)*origin)/max(abs(slope),vec2f(0.0001));
  let depth=1.9+1.65*variation.x;
  let z=min(depth,min(exit.x,exit.y));
  let sun_slope=sun.xy/max(sun.z,0.01);
  let reveal=smoothstep(-pixel,pixel,opening);
  // Diffuse transmission through a closed shade carries the room wash.
  // Only uncovered pixels and the filtered edge need a view of the walls.
  var shade=vec4f(0);
  if(!wide && z>0.19){
    let cloth=p+slope*0.19;
    let edge=half_size-abs(cloth);
    let mask=fabric_distance(cloth,half_size,variation);
    let covered=smoothstep(-pixel,pixel,min(mask,min(edge.x,edge.y)));
    if(covered>0.0){
      let light_edge=half_size-abs(cloth+0.19*sun_slope);
      let direct=max(0.0,sun.z)*smoothstep(-pixel-0.013,pixel+0.013,min(light_edge.x,light_edge.y));
      let ambient=natural*(0.28+0.61*smoothstep(0.0,0.29,min(edge.x,edge.y)));
      let linen=mix(vec3f(0.31,0.35,0.38),vec3f(0.78,0.56,0.36),variation.y);
      let light=ambient+sunlight*direct*0.56;
      var fabric=linen*light;
      if(variation.x>0.53){
        let resolve_slat=1.0-smoothstep(0.009,0.035,width.y);
        var cloth_light=0.56;
        if(resolve_slat>0.0){
          let slat=fract(mask*22.0);
          let rib=smoothstep(0.02,0.87,slat)*(1.0-smoothstep(0.85,1.0,slat));
          cloth_light=mix(0.56,0.16+0.81*rib,resolve_slat);
        }
        let cord=abs(abs(cloth.x)-half_size.x*0.81);
        let ladder=1.0-smoothstep(0.002,0.006+pixel,cord);
        let rail=1.0-smoothstep(0.023,0.027+pixel,mask);
        fabric*=cloth_light*(1.0-0.53*ladder*detail)*(1.0-0.74*rail);
      }else if(detail>0.0){
        let wave=59.0*(abs(cloth.x)-0.26*mask)+0.68*sin(19.0*cloth.x+variation.y*7.0)+0.73*cloth.y;
        let fold=sin(wave);
        let tilt=cos(wave)*sign(cloth.x);
        let key=max(0.0,sun.z+0.91*tilt*sun.x)*saturate(direct*draw_info.uv_x.w*transmission);
        let relief=(0.59+0.31*fold)*(0.66+0.5*key);
        let hem=1.0-0.49*exp2(-92.0*abs(mask-0.023));
        fabric*=mix(0.57,relief*hem,detail);
      }else{fabric*=0.57;}
      shade=vec4f(mix(distant,fabric,0.96),covered);
      if(covered>=1.0){return mix(distant,mix(lining,shade.rgb,reveal),resolve);}
    }
  }
  let hit=origin+z*slope;
  let side=z==exit.x;
  let overhead=z==exit.y;
  let along=select(hit.x,z-depth*0.5,side);
  let seams=extent-abs(hit);
  let corner=select(min(seams.x,seams.y),min(depth-z,select(seams.x,seams.y,side)),z<depth);
  let ao=0.33+0.67*smoothstep(0.0,0.48,corner);
  let paint=mix(vec3f(0.57,0.65,0.68),vec3f(0.94,0.72,0.49),variation.y);
  var lit=natural*paint*(0.12+0.54*exp2(-z*1.5));
  if(overhead){lit*=select(0.42,1.24,hit.y>0.0);}
  // Project the same aperture back towards the actual sun. The penumbra
  // broadens with distance from the frame.
  let from_sun=hit-vec2f(0,0.12)+z*sun_slope;
  let penumbra=pixel+0.018*z;
  let aperture=half_size-abs(from_sun);
  var sunlit=smoothstep(-penumbra,penumbra,min(aperture.x,aperture.y));
  if(!wide && z>0.19 && sun.z>0.0 && sunlit>0.0){
    let shade_hit=from_sun-0.19*sun_slope;
    let edge=half_size-abs(shade_hit);
    let mask=min(fabric_distance(shade_hit,half_size,variation),min(edge.x,edge.y));
    sunlit*=1.0-0.93*smoothstep(-penumbra,penumbra,mask);
  }
  let incidence=select(sun.z,select(-sign(hit.x)*sun.x,-sign(hit.y)*sun.y,overhead),z<depth);
  lit+=paint*sunlight*sunlit*max(0.0,incidence)*smoothstep(0.0,0.08,sun.z);
  if(wide && !overhead && (side != (variation.x<0.58))){
    // Backlit cabinets. Vary the profile and spacing of the contents on
    // each shelf and integrate them into the wash at a distance.
    let footprint=pixel*(1.0+z/eye_depth);
    let resolved=1.0-smoothstep(0.013,0.054,footprint);
    let cell=vec2f(along*0.78+0.5,(hit.y+extent.y)*(1.76+0.51*variation.y));
    let bay=fract(cell.x)-0.5;
    let shelf=fract(cell.y);
    let row=floor(cell.y)+seed;
    let u=along*(8.0+5.0*fract(0.723*row))+row;
    let k=cloud_noise(vec2f(floor(u),floor(row)));
    let dx=abs(fract(u)-0.5);
    let profile=0.41-select(0.0,0.25,variation.y<0.48)*smoothstep(0.28+0.31*k,0.34+0.31*k,shelf);
    let shape=min((profile-dx)*0.085,(0.51+0.32*k-shelf)*0.46);
    let inside=smoothstep(-footprint,footprint,shape)*smoothstep(0.11,0.24,k);
    let wash=exp2(-6.0*bay*bay-1.9*(1.0-shelf));
    let lip=min(min(shelf,1.0-shelf)*0.46,0.5-abs(bay));
    let trim=1.0-smoothstep(0.006,0.019+pixel,lip);
    let lacquer=mix(vec3f(0.03,0.09,0.075),vec3f(0.53,0.21,0.065),k*k);
    let label=1.0-smoothstep(0.062,0.077+pixel,abs(shelf-0.19));
    let goods=wash*(lacquer+warm*(label*0.38+exp2(-1250.0*(dx-0.27)*(dx-0.27))));
    let display=mix(warm*wash*0.54,mix(warm*wash,goods,inside),resolved);
    lit=0.23*lit+(0.23+0.68*variation.y)*mix(warm*0.20,display*(1.0-0.94*trim),detail);
  }else if(!overhead){
    let pool=exp2(-3.5*along*along-1.6*(hit.y-0.65)*(hit.y-0.65));
    lit+=warm*paint*pool*select(0.07,0.12+0.52*variation.z,wide);
    if(hit.y<0.12){
      let rail=exp2(-67.0*abs(hit.y-0.083));
      let board=0.5-abs(fract(along*5.6)-0.5);
      lit=lit*vec3f(0.42,0.25,0.19)*(1.0-detail*exp2(-22.0*board))+warm*0.07*rail;
    }
  }
  lit*=ao;
  if(wide && z>0.83){
    // The counter and the hanging fittings move in front of the back wall.
    let near=p+slope*0.83;
    let counter=near.y+0.39+0.31*variation.y;
    let brass=exp2(-156.0*abs(counter+0.015));
    let inset=min(0.78*(0.5-abs(fract(near.x/0.78)-0.5)),-counter)-0.056;
    let moulding=exp2(-87.0*abs(inset))-0.54*exp2(-90.0*abs(inset-0.018));
    var grain=0.5;
    if(detail>0.0){grain=cloud_noise(near*vec2f(82,4)+seed);}
    let wood=0.054*exp2(counter*1.8)*(1.0+detail*(0.72*moulding+0.45*(grain-0.5)));
    lit=mix(warm*(wood+0.37*brass),lit,smoothstep(-pixel,pixel,counter));
    if(variation.y<0.58){
      let lamp=vec2f(fract(near.x*0.84+variation.z)-0.5,near.y-0.39-0.37*variation.x);
      let globe=length(lamp);
      let cable=smoothstep(0.05,0.09,lamp.y)*(1.0-smoothstep(0.002,0.005+pixel,abs(lamp.x)));
      lit*=1.0-0.84*cable*detail;
      lit+=warm*exp2(-12.0*globe)*0.86;
      lit=mix(lit,warm*max(0.8,3.6-24.0*globe),1.0-smoothstep(0.083-pixel,0.083+pixel,globe));
    }
  }
  return mix(distant,mix(lining,mix(lit,shade.rgb,shade.a),reveal),resolve);
}
fn exterior_finish(panel:vec4f,world:vec3f,n:vec3f,variation:f32,thickness:f32) -> vec4f {
  let fallback=vec4f(0,0,0,-1);
  let ux=dpdx(panel.xy);
  let uy=dpdy(panel.xy);
  let dx=dpdx(world);
  let dy=dpdy(world);
  let width=abs(ux)+abs(uy);
  let drift=fwidth(panel.zw);
  let det=ux.x*uy.y-ux.y*uy.x;
  if(any(panel.zw<vec2f(0.14)) || abs(det)<1e-12 || any(drift>0.02*width+0.00001)){return fallback;}
  let paint=draw_info.color.rgb;
  let peak=max(paint.r,max(paint.g,paint.b));
  let neutral=min(paint.r,min(paint.g,paint.b))>=0.30*peak;
  let rough=draw_info.emission_roughness.w;
  let metal=draw_info.options.w;
  let wall=abs(n.y)<0.01;
  let paving=n.y>0.999;
  let along=(dx*uy.y-dy*ux.y)/det;
  let across=(dy*ux.x-dx*uy.x)/det;
  let st=panel.xy+panel.zw;
  let edge=max(vec2f(0),panel.zw-abs(panel.xy));
  let thin=wall && thickness>=0.0 && thickness<min(0.17,0.19*min(panel.z,panel.w)) &&
    panel.z>0.26 && panel.w>0.42 && panel.z<2.6 && panel.w<2.2;
  let window=draw_info.world_from_local[1].w;
  if(window<0.0){
    if(!thin || abs(panel.w+window)>0.015*panel.w){return fallback;}
    // Diffuse the authored emission through a pleated shade. Keep the
    // source hue, and leave differently sized lamps in this draw alone.
    var rib=0.0;
    if(width.x<0.08){
      rib=0.081*cos(54.0*st.x+variation+0.5*sin(st.y*2.3))*(1.0-smoothstep(0.02,0.08,width.x));
    }
    let spread=exp2(-5.0*dot(panel.xy,panel.xy));
    let frame=smoothstep(0.0,0.16,min(edge.x,edge.y));
    shade_transmission=frame*(0.21+0.62*spread+rib);
    finish_albedo=vec3f(0.075);
    pane_reflection=frame;
    return vec4f(n,0.19);
  }
  if(wall && neutral && rough<0.29 && (peak<0.23 || metal>0.65)){
    // Thin glass bows slightly between its supports. Reflect the actual
    // daylight field with a dielectric Fresnel response, without changing
    // transmission, alpha, or the app's material.
    let bow=panel.xy/panel.zw;
    let uv=st*2.4+variation;
    let warp=vec2f(cloud_noise(uv),cloud_noise(uv+11.0))-0.5;
    let slope=0.014*bow+0.021*warp;
    pane_reflection=0.12+0.88*smoothstep(0.0,0.028,min(edge.x,edge.y));
    let eye=lighting.camera.xyz-world;
    let facing=dot(eye,n);
    if(thin && metal<=0.08 && peak<0.12 && facing>0.001){
      let light=draw_info.uv_x.xyz;
      let sun=vec3f(dot(light,along),dot(light,across),dot(light,n));
      let ray=-vec2f(dot(eye,along),dot(eye,across))/facing;
      let shop=window==2.0 && abs(world.y-panel.y-draw_info.world_from_local[2].w)<0.05;
      let room_seed=variation+select(0.0,draw_info.world_from_local[2].w,window==1.0);
      behind_glass=window_light(panel,width,facing,ray,sun,room_seed,shop);
    }
    return vec4f(normalize(n+along*slope.x+across*slope.y),rough);
  }
  if(!neutral || metal>0.08 || rough<0.56 || (!wall && !paving) ||
     any(panel.zw<vec2f(0.55)) || max(panel.z,panel.w)<1.5){return fallback;}
  // Split pairs of courses and blocks at shared, irregular boundaries.
  // The two sides of a joint must agree even across separate triangles.
  let rise=select(0.376,0.61,paving);
  let pair=st.y/(2.0*rise);
  let cut=select(0.36+0.28*cloud_noise(vec2f(floor(pair),variation+panel.z)),0.5,paving);
  let upper=fract(pair)>=cut;
  let course=2.0*floor(pair)+select(0.0,1.0,upper);
  let seed=cloud_noise(vec2f(course,panel.w+variation));
  let run=mix(1.24,2.07,seed);
  let bay=st.x/run+seed*3.7;
  let split=0.29+0.42*cloud_noise(vec2f(floor(bay),course+7.1)+variation);
  let right=fract(bay)>=split;
  let block=vec2f(floor(bay)*2.0+select(0.0,1.0,right),course);
  let stone=cloud_noise(block+floor(panel.zw*11.0+variation));
  let pitch=vec2f(run*select(split,1.0-split,right),2.0*rise*select(cut,1.0-cut,upper));
  let inside=vec2f(run*(fract(bay)-select(0.0,split,right)),2.0*rise*(fract(pair)-select(0.0,cut,upper)));
  let local=inside-0.5*pitch;
  let span=max(width.x,width.y);
  // Keep the same filtered means when a footprint covers a band.
  // Chips drive the joints and color too, even if the bevel fades.
  let chip_keep=1.0-smoothstep(0.007,0.024,span);
  var chip=0.0;
  if(chip_keep>0.0){
    let grain=mat2x2f(43,29,-29,43)*st+variation;
    chip=(cloud_noise(grain)-0.5)*chip_keep;
    if(span<0.009){
      let fine=cloud_noise(st*173.0+stone*8.0)-0.5;
      chip=mix(0.65*chip+fine,chip,smoothstep(0.002,0.009,span));
    }
  }
  let seam=min(inside,pitch-inside);
  let radius=max(width*0.54,vec2f(0.001));
  let corner=max(vec2f(0),vec2f(0.007+0.027*stone)-seam);
  let broken=length(corner)-max(corner.x,corner.y);
  let gap=max(0.002,0.005+0.007*chip)+broken;
  let joint=saturate((min(seam+radius,vec2f(gap))-max(seam-radius,vec2f(-gap)))/(2.0*radius));
  let bevel_width=0.009+0.014*stone;
  let ramp=saturate((seam+radius-0.002-broken)/(bevel_width+2.0*radius));
  let fade=1.0-smoothstep(0.14*pitch,0.60*pitch,width);
  let bevel=sign(local)*ramp*(1.0-ramp)*fade*(0.042/(bevel_width+2.0*radius));
  let mortar=max(joint.x*fade.x,joint.y*fade.y);
  let band=vec2f(3.8,32.0);
  let strata_keep=1.0-smoothstep(0.35,1.0,dot(width,band));
  var strata=0.0;
  if(strata_keep>0.0){strata=(cloud_noise(st*band+stone*4.0)-0.5)*strata_keep;}
  // Weather spans several blocks. Rain washes exposed faces, leaving a
  // darker crust under the coping and mineral streaks down the corners.
  let exposure=cloud_noise(st*vec2f(0.69,0.47)+variation);
  let streak=vec2f(7.8,0.72);
  let streak_span=dot(width,streak);
  var runoff=0.5;
  if(streak_span<1.0){
    runoff=mix(cloud_noise(st*streak+exposure*0.55+variation),0.5,smoothstep(0.35,1.0,streak_span));
  }
  let foot=exp2(-st.y*1.95);
  let shelter=exp2(-max(0.0,panel.w-panel.y)*1.9)+0.58*exp2(-edge.x*3.9);
  let damp=select(smoothstep(0.56,0.90,runoff),saturate(foot*(0.52+runoff)+0.22*shelter),wall);
  let crust=saturate(0.12+0.5*(exposure-0.5)+0.28*(runoff-0.5)+select(0.0,shelter*(0.35+0.54*runoff),wall));
  let visible=min(fade.x,fade.y);
  let shade=(stone-0.5)*visible;
  let detail=shade*0.43+0.28*strata*visible+0.34*chip;
  let mineral=vec3f(1)+vec3f(0.10,0.01,-0.15)*(shade+runoff-0.5);
  let patina=mineral*(1.04-0.72*crust)*(vec3f(1)-vec3f(0.53,0.42,0.59)*damp);
  // Short occlusion falloff under the proud course above this block.
  let recess=exp2(-42.0*(pitch.y-inside.y))*(0.17+0.31*stone)*fade.y;
  finish_albedo=patina*(1.0+detail)*(1.0-0.64*mortar)*(1.0-recess);
  let tilt=vec2f(shade,fract(stone*9.75)-0.5)*visible*0.038;
  let slope=bevel+tilt+vec2f(chip,strata)*0.17*fade;
  return vec4f(normalize(n+along*slope.x+across*slope.y),
    clamp(rough-0.23*damp-0.17*detail+0.16*mortar,0.11,1.0));
}
`;

function surfaceShader(
  mapMask,
  lit,
  attributes,
  derivative = false,
  coordinateMask = 0,
  depthOnly = false,
  shadowed = false,
  environmentReceiver = null,
  instanceStride = 0,
  coated = false,
  geometryChannels = null,
  phong = false,
  flat = false,
  toon = false,
  indirectLights = false,
  threeLights = false,
  fogCode = "",
  clippingCapacity = 0,
  textureTransforms = false,
  channelKey = 0,
  uvSlots = 8,
  premultipliedAlpha = false,
  srgbOutput = false,
  alphaTextureComponent = "g",
  matcap = false,
  visualQuality = null,
  mrtGbuffer = null,
  shadowMode = "standard",
  motionLocations = null,
  glRows = false,
  panelSurface = false,
  shadowCatcher = false,
  packedNormalMap = false,
) {
  // Keep the original screen-space derivative basis for generated normals.
  const dy = glRows ? "-" : "";
  const csm3Shadow = shadowed && shadowMode === "csm3";
  const spotShadows = shadowed && shadowMode === "spots";
  const mrtActive = mrtGbuffer !== null && !depthOnly;
  const mrtExtended = mrtActive && mrtGbuffer.mode === "extended";
  const previousInputs = motionLocations ? motionLocations.map((location, i) =>
    `, @location(${location}) previous_${i}: vec${motionLocations.length === 4 ? 4 : 3}<f32>`).join("") : "";
  const mrtDeferredEligible = mrtActive && mrtGbuffer.deferredIndirect === true && lit && !coated && !toon && !matcap && !phong;
  const contactPairs = mrtDeferredEligible && mrtGbuffer.contactPairs;
  const useKaplanyanAA = visualQuality?.specularAA === "kaplanyan-hill" && !phong && !toon && !matcap;
  const specAAVariance = Number.isFinite(visualQuality?.specularAAVariance) ? visualQuality.specularAAVariance : 0.15;
  const specAAThreshold = Number.isFinite(visualQuality?.specularAAThreshold) ? visualQuality.specularAAThreshold : 0.18;
  const useMultiScatterDirect = visualQuality?.multiScattering === "multiple" && !phong && !toon && !matcap;
  const useEonDiffuse = visualQuality?.diffuseModel === "eon" && !phong && !toon && !matcap;
  const useHorizonSpec = visualQuality?.horizonSpecularOcclusion === true && (mapMask & 4) !== 0 && !phong && !toon && !matcap;
  const useHashedAlpha = visualQuality?.hashedAlpha === true;
  const useAerialBlend = visualQuality?.aerialPerspective === true && mrtActive;
  const useMipLodBias = visualQuality !== null && visualQuality?.mipLodBias !== false && !depthOnly;
  const pennerSssFields = visualQuality?.pennerSss === true && !depthOnly;
  const usePennerSss = pennerSssFields && lit && !phong && !toon && !matcap;
  const shadowTerminatorStrength = shadowed && lit && !flat && !matcap && !depthOnly &&
    Number.isFinite(visualQuality?.shadowTerminatorOffset) && visualQuality.shadowTerminatorOffset > 0
    ? visualQuality.shadowTerminatorOffset : 0;
  // srgbOutput: encode in the shader (r186 sRGBTransferOETF) for a non-sRGB
  // attachment, so fixed-function blending sees encoded values, as WebGL does.
  const encode = value => srgbOutput ? `f3d_srgb_oetf(${value})` : value;
  const generatedMask = toon || matcap ? 2 : 0;
  const mappedMask = coordinateMask | (textureTransforms ? mapMask & ~generatedMask : 0);
  const channel = slot => (channelKey >>> (slot * 2)) & 3;
  const sourceUv = slot => coordinateMask & (1 << slot) ? `uv_${slot}` : channel(slot) ? `uv${channel(slot)}` : "uv";
  const sourceChannels = [1, 2, 3].filter(c => geometryChannels?.['uv' + c]);
  const nativeInstances = geometryChannels?.instanced === true;
  const instanceColor = geometryChannels?.instanceColor === true;
  const localPosition = nativeInstances ? "instance_position" : "vec4<f32>(position, 1.0)";
  const localNormal = nativeInstances ? "instance_normal" : "normal";
  const localTangent = nativeInstances ? "instance_basis * tangent.xyz" : "tangent.xyz";
  const textured = mapMask !== 0 || coated,
    normalMapped = (mapMask & 4) !== 0,
    coatNormalMapped = (mapMask & 128) !== 0;
  const sourceCoat = threeLights && coated;
  const sourcePhysical = threeLights && !phong && !toon && !matcap;
  const studio = visualQuality?.forwardStudio === true && threeLights && !toon && !matcap && !depthOnly && !mrtActive;
  const shadowedKey = studio && shadowed && !spotShadows;
  const lensLighting = visualQuality?.lensLighting && threeLights && !toon && !matcap && !coated &&
    !shadowed && !environmentReceiver && !depthOnly && !mrtActive && !visualQuality.clusters;
  const solarDisc = shadowedKey && sourcePhysical && !csm3Shadow;
  const surface = lit && studio && visualQuality.surfaceLight;
  const roomLighting = surface?.singlePlane ? null : surface;
  const planeLighting = surface?.singlePlane && sourcePhysical;
  const indirectHorizon = studio && useHorizonSpec;
  const horizonArg = indirectHorizon ? ", indirect_horizon" : "";
  const horizonFactor = indirectHorizon ? " * indirect_horizon" : "";
  const environmentCode = environmentReceiver?.environmentLightingWgsl(textured ? 2 : 1, sourcePhysical, planeLighting, indirectHorizon) ?? "";
  // A shared panorama arrives through the room's windows. Sampling the
  // full sphere again here would light closed walls from the outside.
  const environmentGate = mrtDeferredEligible ? "!defer_indirect" :
    roomLighting ? "room.state.w < 1.0 || room.exterior[2].w == 0.0" + (sourceCoat ? " || specular_lobe" : "") : "";
  const deriveFinish = lit && studio && !phong && !coated && (mapMask & 1) && !(mapMask & (2 | 4 | 256 | (1 << 12)));
  const colorWidth = attributes ? (geometryChannels?.colorSize ?? 4) : 0;
  const solidFinish = lit && studio && !phong && !coated && !mapMask && !colorWidth;
  const finishPosition = solidFinish && (!useHashedAlpha || nativeInstances);
  const normalInput = lit && !(flat && geometryChannels?.normal === false);
  const exterior = panelSurface && solidFinish && normalInput && !surface && !instanceColor;
  const finishNormal = flat ? "flat_normal" : "unit_vector(input.normal)";
  // Reconstructing Z from XY discards the filtered vector length.
  const mipVariance = lit && studio && normalMapped && !packedNormalMap && useKaplanyanAA;
  const pairedVariance = lit && studio && normalMapped && useKaplanyanAA && (mapMask & (2 | (1 << 12)));
  // Independent PBR/specular maps must fit with coating/opacity maps, fog and
  // batched draw indices. Pack pairs of UVs into vec4
  // varyings in this profile, without changing the legacy shader interfaces.
  // Reserve the final two interstage slots for unjittered clip coordinates.
  const packedMapUvs = mrtActive || !!(mapMask & EXTENDED_MAPS);
  const varyingMaps = mapSlots(mappedMask);
  // Secondary UVs on immutable/deformed geometry are packed by active map,
  // so a lone high-numbered PBR slot does not require vertex location 16/17.
  const coordinateLocation = slot => 5 + (mapMask & SEPARATE_PBR_MAPS ? mapSlots(coordinateMask).indexOf(slot) : slot);
  const uvOutput = slot => packedMapUvs
    ? `map_uv_${Math.floor(varyingMaps.indexOf(slot) / 2)}.${varyingMaps.indexOf(slot) % 2 ? "zw" : "xy"}`
    : `uv_${slot}`;
  const varyingTail = 5 + Math.ceil(varyingMaps.length / 2);
  const fogLocation = packedMapUvs ? varyingTail : 14;
  const drawLocation = packedMapUvs ? varyingTail + Number(fogCode !== "") : mapMask & 256 ? 15 : coated ? 13 : 10;
  const tangentAttribute = (normalMapped || coatNormalMapped) && !derivative;
  let hashPosLocation = null;
  if (useHashedAlpha) {
    const used = new Set([0, 1]);
    if (lit || clippingCapacity) used.add(2);
    if (lit) used.add(3);
    if (tangentAttribute || finishPosition) used.add(4);
    if (exterior) used.add(5);
    if (packedMapUvs) {
      const pairCount = Math.ceil(varyingMaps.length / 2);
      for (let i = 0; i < pairCount; i++) used.add(5 + i);
    } else {
      for (const slot of varyingMaps) used.add(5 + slot);
    }
    if (fogCode) used.add(fogLocation);
    if (instanceStride) used.add(drawLocation);
    if (mrtActive) { used.add(14); used.add(15); }
    for (let loc = 0; loc < 16; loc++) {
      if (!used.has(loc)) { hashPosLocation = loc; break; }
    }
  }
  const hashPosExpr = hashPosLocation !== null
    ? "input.hash_pos"
    : (lit || clippingCapacity ? "input.world" : "vec3<f32>(input.uv, 0.0)");
  const uvAttribute = attributes && (geometryChannels?.uv ?? true);
  const vertexAo = geometryChannels?.vertexAo === true;
  const occluded = vertexAo || (mapMask & 16) !== 0,
    ambientOcclusion = occluded && (environmentCode !== "" || indirectLights);
  const names = phong || toon || matcap ? MAP_NAMES.map((name, slot) =>
    slot === 1 ? matcap ? "matcap" : toon ? "gradient" : "specular" : name) : MAP_NAMES;
  const declarations = mapSlots(mapMask)
    .map(
      (slot) =>
        `@group(1) @binding(${mapBinding(slot)}) var ${names[slot]}_sampler: sampler;\n@group(1) @binding(${mapBinding(slot) + 1}) var ${names[slot]}_texture: texture_2d<f32>;`,
    )
    .join("\n");
  const coordinates = (slot) => (mappedMask & (1 << slot) ? `input.${uvOutput(slot)}` : "input.uv");
  const samples = mapSlots(mapMask & ~generatedMask)
    .map(
      (slot) =>
        useMipLodBias
          ? `let ${names[slot]}_texel = textureSampleBias(${names[slot]}_texture, ${names[slot]}_sampler, ${coordinates(slot)}, ${lit ? "lighting.light_params.w" : "draw_info.emission_roughness.w"});`
          : `let ${names[slot]}_texel = textureSample(${names[slot]}_texture, ${names[slot]}_sampler, ${coordinates(slot)});`,
    )
    .join("\n  ");
  const normalMatrix = occluded || normalMapped || phong
    ? "mat3x3<f32>(draw_info.normal_from_local.x, draw_info.normal_from_local.y, draw_info.normal_from_local.z)"
    : "draw_info.normal_from_local";
  const transformedNormal = `${normalMatrix} * ${localNormal}`;
  // r186 normal_vertex and transformNormalToView normalize at each vertex. If
  // deferred until the fragment, a longer gradient pulls the interpolated normal
  // toward its own direction (visible on MarchingCubes and nonuniform scales).
  const varyingNormal = threeLights && !flat ? `unit_vector(${transformedNormal})` : transformedNormal;
  const matcapColor = matcap ? /* wgsl */ `// r186 MatcapUV: perspective view direction is normalized -positionView;
  // the orthographic direction is constant, independent of fragment position.
  let view_position = vec3<f32>(dot(lighting.view_x, vec4<f32>(input.world, 1.0)), dot(lighting.view_y, vec4<f32>(input.world, 1.0)), dot(lighting.view_z, vec4<f32>(input.world, 1.0)));
  var matcap_view = unit_vector(-view_position);
  if (lighting.camera.w > 0.0) { matcap_view = vec3<f32>(0.0, 0.0, 1.0); }
  let matcap_normal = unit_vector(vec3<f32>(dot(lighting.view_x.xyz, normal), dot(lighting.view_y.xyz, normal), dot(lighting.view_z.xyz, normal)));
  let matcap_x = unit_vector(vec3<f32>(matcap_view.z, 0.0, -matcap_view.x));
  let matcap_y = cross(matcap_view, matcap_x);
  let matcap_uv = vec2<f32>(dot(matcap_x, matcap_normal), dot(matcap_y, matcap_normal)) * 0.495 + vec2<f32>(0.5);
  ${mapMask & 2 ? `// TextureNode applies the texture matrix after its generated UV context.
  let matcap_coordinate = vec2<f32>(dot(${textureTransforms ? "draw_info.map_uv[2]" : "draw_info.uv_x"}.xyz, vec3<f32>(matcap_uv, 1.0)), dot(${textureTransforms ? "draw_info.map_uv[3]" : "draw_info.uv_y"}.xyz, vec3<f32>(matcap_uv, 1.0)));
  let matcap_color = textureSample(matcap_texture, matcap_sampler, matcap_coordinate).rgb;` : "let matcap_color = vec3<f32>(mix(0.2, 0.8, matcap_uv.y));"}
  let rgb = rgba.rgb * matcap_color;` : "";
  // Toon gradients need a uniform light loop for implicit derivatives.
  const clusters = threeLights && visualQuality?.clusters;
  const compact = clusters && !toon && !matcap;
  const bulbs = threeLights && visualQuality?.bulbHighlights && !phong && !toon && !matcap;
  const lighting = lit
    ? /* wgsl */ `
struct Light { vector: vec4<f32>, radiance: vec4<f32>, direction: vec4<f32>, cone: vec4<f32> }
${indirectHorizon ? INDIRECT_HORIZON_WGSL : ""}
${roomLighting || planeLighting ? surface.fragment(textured ? 2 : 1, indirectHorizon) : ""}
${studio ? fixtureWgsl(roomLighting) : ""}
${deriveFinish ? SURFACE_FINISH_WGSL : ""}
${solidFinish ? SOLID_FINISH_WGSL : ""}
${exterior ? DAYLIGHT_SKY_WGSL + EXTERIOR_WGSL : ""}
struct Lighting { camera: vec4<f32>, light_params: vec4<f32>, lights: array<Light, ${clusters?.FORWARD_LIGHTS ?? MAX_LIGHTS}>${threeLights ? ", view_x: vec4<f32>, view_y: vec4<f32>, view_z: vec4<f32>" : ""} }
@group(${textured ? 2 : 1}) @binding(0) var<uniform> lighting: Lighting;${(threeLights || useMultiScatterDirect) && !matcap ? animationDfgWgsl() : ""}${useKaplanyanAA ? "\n" + KAPLANYAN_HILL_SPECULAR_AA_WGSL : ""}${useMultiScatterDirect ? "\n" + MULTI_SCATTERING_GGX_WGSL : ""}${useEonDiffuse ? "\n" + EON_DIFFUSE_WGSL : ""}${useHorizonSpec ? "\n" + HORIZON_SPECULAR_OCCLUSION_WGSL : ""}${shadowTerminatorStrength > 0 ? "\n" + SHADOW_TERMINATOR_OFFSET_WGSL : ""}
${solarDisc ? SOLAR_DISC_WGSL : ""}
${bulbs ? BULB_SPECULAR_WGSL : ""}${compact ? clusters.forwardClusterWgsl(textured ? 2 : 1) : ""}${shadowed ? (csm3Shadow ? projectedCsm3PcssWgsl(textured ? 2 : 1, true) : projectedShadowWgsl(textured ? 2 : 1, threeLights && !spotShadows, glRows, spotShadows, visualQuality?.shadowTiles) + (usePennerSss ? shadowThicknessWgsl(spotShadows) : "")) : ""}${environmentCode ? "\n" + environmentCode : ""}
${mrtDeferredEligible ? "var<private> f3d_contact_owner: u32;\n" : ""}${contactPairs ? `var<private> f3d_contact_second: u32;
var<private> f3d_first_rgb: vec3f;
var<private> f3d_second_rgb: vec3f;
var<private> f3d_three_shares: u32;
fn f3d_contact_share(part: vec3f, total: vec3f) -> u32 {
  let fraction = part / max(total, vec3f(1e-30));
  let share = vec3u(round(15.0 * clamp(fraction, vec3f(0), vec3f(1))));
  return share.x | (share.y << 4u) | (share.z << 8u);
}
` : ""}fn unit_vector(v: vec3<f32>) -> vec3<f32> {
  let scale = max(max(abs(v.x), abs(v.y)), abs(v.z));
  if (scale == 0.0) { return vec3<f32>(0.0); }
  let scaled = v / scale;
  return scaled * inverseSqrt(dot(scaled, scaled));
}
${matcap ? "" : `fn illuminate(base: vec3<f32>, position: vec3<f32>, normal: vec3<f32>, metallic: f32, roughness: f32, emission: vec3<f32>${ambientOcclusion ? ", occlusion: f32" : ""}${phong ? ", specular_strength: f32" : ""}${sourcePhysical ? ", specular_color: vec3<f32>, specular_f90: f32" : ""}${sourceCoat ? ", specular_lobe: bool, shadow_normal: vec3<f32>" : ""}${mrtDeferredEligible ? ", defer_indirect: bool" : ""}${shadowTerminatorStrength > 0 ? ", shadow_position: vec3<f32>" : ""}${useHorizonSpec ? ", horizon_geo_n: vec3<f32>" : ""}${usePennerSss ? ", sss_curv: f32" : ""}) -> vec3<f32> {
  var view = unit_vector(lighting.camera.xyz - position);
  if (lighting.camera.w > 0.0) { view = lighting.camera.xyz; }
  let nv = max(dot(normal, view), 0.0);${threeLights || useMultiScatterDirect ? `
  let dfg = f3d_dfg(roughness, clamp(dot(normal, view), 0.0, 1.0));
  let dfg_ess = dfg.x + dfg.y;` : ""}
  ${indirectHorizon ? `var indirect_horizon = 1.0;
  if (draw_info.options.z == 2.0 && draw_info.options.y <= 0.0${sourceCoat ? " && !specular_lobe" : ""}) {
    indirect_horizon = indirect_visibility(horizon_geo_n, normal, view, roughness);
  }` : ""}
  ${planeLighting ? `var plane = vec4f(0);
  if (draw_info.world_from_local[0].w == 0.0 && draw_info.options.z == 2.0) {
    plane = plane_reflection(position, roughness);
  }` : ""}
  var result = emission${exterior ? " * shade_transmission" : ""};${environmentCode ? `
  ${environmentGate ? "if (" + environmentGate + ") { " : ""}result += environment_lighting(base, normal, view, metallic, roughness, draw_info.options.z == 2.0${sourcePhysical ? ", specular_color, specular_f90" : ""}${planeLighting ? ", plane" : ""}${horizonArg})${ambientOcclusion ? " * occlusion" : ""};${environmentGate ? " }" : ""}` : ""}
  ${shadowedKey ? "var studio_key = vec3f(1.0);" : ""}
  ${lensLighting ? `
  // One direct light, optionally accompanied by ambient illumination.
  // Both orders use the existing frame packet. An ambient-only frame has
  // no direct contribution and a zero lens weight.
  var lens_key = vec3f(1.0);
  var lens_fill = vec3f(1.0);
  if (lighting.camera.w == 0.0 && draw_info.options.y == 0.0 &&
      (lighting.light_params.x == 1.0 || (lighting.light_params.x == 2.0 &&
      (lighting.lights[0].radiance.w == 3.0 || lighting.lights[1].radiance.w == 3.0)))) {
    let head = lighting.lights[select(0u,1u,lighting.lights[0].radiance.w == 3.0 && lighting.light_params.x == 2.0)];
    let offset = head.vector.xyz - lighting.camera.xyz;
    let ray = position - lighting.camera.xyz;
    let point = head.radiance.w == 1.0;
    let beam = select(0.0, smoothstep(0.87,0.985,-dot(head.vector.xyz,lighting.view_z.xyz)),head.radiance.w == 0.0);
    let weight = select(beam,1.0-smoothstep(0.001,0.06,dot(offset,offset)/max(1e-8,dot(ray,ray))),point);
    let n = vec3f(dot(lighting.view_x.xyz,normal),dot(lighting.view_y.xyz,normal),dot(lighting.view_z.xyz,normal));
    let key = saturate(dot(n,vec3f(-0.75,0.60,0.28))+0.13);
    let edge = saturate(dot(n,vec3f(0.93,0.26,-0.26)));
    let side = vec3f(0.24,0.25,0.34)+vec3f(1.10,0.94,0.77)*key+vec3f(0.54,1.14,2.06)*edge*edge;
    let grazing = (1.0-nv)*(1.0-nv)*(vec3f(0.94,0.62,0.43)*key+vec3f(0.44,1.17,2.28)*edge);
    lens_key = mix(vec3f(1.0),side+grazing,weight);
    if (point && weight > 0.0 && lighting.light_params.x == 2.0) {
      // Ambient can be first in the packet. Match the point's attenuation
      // before applying the fill so a dark or out-of-range lamp has no effect.
      let d = length(head.vector.xyz - position);
      let peak = max(head.radiance.r,max(head.radiance.g,head.radiance.b));
      var incident = peak / max(pow(d, head.cone.z), 0.01);
      if (head.direction.w > 0.0) {
        let ratio = d / head.direction.w;
        let falloff = saturate(1.0 - ratio*ratio*ratio*ratio);
        incident *= falloff * falloff;
      }
      lens_fill = mix(vec3f(1.0),vec3f(0.40,0.50,0.71),weight * smoothstep(0.0,0.01,incident));
    }
  }` : ""}
  ${compact ? `var cell = forward_cell(position);
  while (any(cell != vec2u(0))) {
    let word = select(0u, 1u, cell.x == 0u);
    let bits = cell[word];
    let i = word * 32u + firstTrailingBit(bits);
    cell[word] = bits & (bits - 1u);` :
    "for (var i = 0u; i < u32(lighting.light_params.x); i++) {"}
    let light = lighting.lights[i];
    ${indirectLights ? `// Light kind is frame-uniform. Keep derivative/
    // implicit-sample toon work
    // inside the uniform direct-light arm, never behind a per-fragment exit.
    if (light.radiance.w >= 3.0) {${mrtDeferredEligible ? "\n      if (defer_indirect) { continue; }" : ""}
      ${sourceCoat ? "// The native clearcoat layer receives specular environment radiance, never ambient diffuse.\n      if (specular_lobe) { continue; }\n      " : ""}
      var irradiance = light.radiance.rgb;
      if (light.radiance.w == 4.0) {
        let weight = dot(normal, light.vector.xyz) * 0.5 + 0.5;
        irradiance = mix(light.direction.xyz, light.radiance.rgb, weight);
      }
      let diffuse = base * select(1.0, 1.0 - metallic, draw_info.options.z == 2.0);${threeLights ? `
      // r186 indirectDiffuse: energy reflected by the dielectric specular lobe
      // (including colored IOR/specular controls) is unavailable to diffuse.
      var indirect_energy = vec3<f32>(1.0);
      if (draw_info.options.z == 2.0) {
        let dielectric = ${sourcePhysical ? "specular_color" : "vec3<f32>(0.04)"};
        let fss_ess = dielectric * dfg.x + vec3<f32>(${sourcePhysical ? "specular_f90 * " : ""}dfg.y);
        let ems = 1.0 - dfg_ess;
        let favg = dielectric + (vec3<f32>(1.0) - dielectric) * 0.047619;
        let fms = fss_ess * favg / (vec3<f32>(1.0) - ems * favg);
        indirect_energy = vec3<f32>(1.0) - (fss_ess + fms * ems);
      }` : ""}
      result += irradiance * diffuse / 3.141592653589793${threeLights ? " * indirect_energy" : ""}${ambientOcclusion ? " * occlusion" : ""}${lensLighting ? " * lens_fill" : ""};
    } else {
    ` : ""}var incoming = -light.vector.xyz;
    var attenuation = 1.0;${bulbs ? "\n    var angular_radius = 0.0;" : ""}
    ${roomLighting?.water ? `// Match the source light before bending it. Both the diffuse cosine
    // and the specular half-vector must use the direction inside the water.
    let pool_key = light.radiance.w == 0.0 && dot(incoming,room.sun.xyz)>0.99999;
    var pool_beam:vec4f;
    if (pool_key) {
      pool_beam = pool_ray(position+normal*room.state.z);
      if (pool_beam.w>0.0) {
        incoming = pool_beam.xyz;
        attenuation = pool_irradiance(pool_beam);
      }
    }` : ""}
    if (light.radiance.w > 0.0) {
      let delta = light.vector.xyz - position;
      let distance = length(delta);
      incoming = unit_vector(delta);${bulbs ? "\n      angular_radius = light.cone.w / max(distance, 1e-7);" : ""}
      attenuation = 1.0 / max(${threeLights ? "pow(distance, light.cone.z)" : "distance * distance"}, ${phong || toon || threeLights ? "0.01" : "0.000001"});
      if (light.direction.w > 0.0) {
        let ratio = distance / light.direction.w;
        ${phong || toon || threeLights ? "let window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);\n        attenuation *= window * window;" : "attenuation *= clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);"}
      }
      if (light.radiance.w == 2.0) {
        ${threeLights && visualQuality?.bulbHighlights ? `var cosine = dot(-incoming, light.direction.xyz);
        if (light.cone.y < 0.0) {
          let chord = incoming + light.direction.xyz;
          cosine = -dot(chord, chord);
        }` : "let cosine = dot(-incoming, light.direction.xyz);"}
        var angular = select(0.0, 1.0, cosine >= light.cone.y);
        if (light.cone.x > light.cone.y) { angular = clamp((cosine - light.cone.y) / (light.cone.x - light.cone.y), 0.0, 1.0); }
        attenuation *= ${phong || toon || threeLights ? "angular * angular * (3.0 - 2.0 * angular)" : "angular * angular"};
      }
    }
    ${toon ? `// r186 gradientmap_pars_fragment: signed angle, not clamped Lambert.
    // No per-fragment continue/discard may precede this derivative or sample.
    let gradient_coordinate = vec2<f32>(dot(normal, incoming) * 0.5 + 0.5, 0.0);
    ${mapMask & 2 ? "let nl = textureSample(gradient_texture, gradient_sampler, gradient_coordinate).r;" : `let width = fwidth(gradient_coordinate.x) * 0.5;
    // A constant ramp coordinate has zero footprint. Take the limiting step
    // explicitly rather than evaluating smoothstep with equal edges.
    var nl = select(0.7, 1.0, gradient_coordinate.x >= 0.7);
    if (width > 0.0) {
      nl = mix(0.7, 1.0, smoothstep(0.7 - width, 0.7 + width, gradient_coordinate.x));
    }`}
    let brdf = base / 3.141592653589793;` : `${usePennerSss ? `let nl_signed = dot(normal, incoming);
    let nl = max(nl_signed, 0.0);
    let f3d_sss_wrap_on = ${sourceCoat ? "!specular_lobe && " : ""}draw_info.sss_params.x > 0.0;
    let f3d_sss_back_on = ${sourceCoat ? "!specular_lobe && " : ""}draw_info.sss_params.y > 0.0;
    let f3d_sss_on = f3d_sss_wrap_on || f3d_sss_back_on;
    if ((!f3d_sss_on && nl <= 0.0) || attenuation <= 0.0) { continue; }` : `let nl = max(dot(normal, incoming), 0.0);
    if (nl <= 0.0 || attenuation <= 0.0) { continue; }`}
    var brdf = base / 3.141592653589793;${usePennerSss ? "\n    var f3d_sss_wrapped = vec3<f32>(0.0);" : ""}
    ${phong ? `// r186 bsdfs.glsl.js + common.glsl.js: normalized Blinn-Phong,
    // implicit G=1/4 and the upstream exponential Schlick approximation.
    let half_vector = unit_vector(incoming + view);
    let nh = clamp(dot(normal, half_vector), 0.0, 1.0);
    let vh = clamp(dot(view, half_vector), 0.0, 1.0);
    let specular = vec3<f32>(draw_info.options.w, draw_info.normal_from_local.specular_g, draw_info.normal_from_local.specular_b);
    let edge = exp2((-5.55473 * vh - 6.98316) * vh);
    let fresnel = specular * (1.0 - edge) + vec3<f32>(edge);
    let distribution = (roughness * 0.5 + 1.0) * pow(nh, roughness) / 3.141592653589793;
    brdf += fresnel * (0.25 * distribution * specular_strength);` : threeLights ? `if (draw_info.options.z == 2.0) {
      // r186 PhysicalLightingModel.direct: dielectric Schlick weights diffuse;
      // metal-blended F0 and fixed F90=1 drive the compensated GGX lobe.
      ${bulbs ? `let bulb = f3d_bulb(incoming, reflect(-view, normal), angular_radius, roughness * roughness);
      let half_vector = unit_vector(bulb.xyz + view);` : "let half_vector = unit_vector(incoming + view);"}
      let nh = clamp(dot(normal, half_vector), 0.0, 1.0);
      let vh = clamp(dot(view, half_vector), 0.0, 1.0);
      let alpha = roughness * roughness;
      let a2 = alpha * alpha;
      let nh2 = nh * nh;
      let denominator = nh2 * (a2 - 1.0) + 1.0;
      ${solarDisc ? "var" : "let"} distribution = a2 / (3.141592653589793 * denominator * denominator)${bulbs ? " * bulb.w" : ""};${solarDisc ? `
      // Leave Lambert, Fresnel and the shadow test at the source center.
      if (roughness < 0.3 && i == u32(shadow_info.options.x) && shadow_info.texel.w >= 4.0) {
        let radius = 0.0015 * clamp(shadow_info.texel.z, 0.5, 16.0);
        let disk = f3d_sun_ggx(normal,view,half_vector,vh,a2,radius,distribution);
        distribution = mix(disk,distribution,smoothstep(0.15,0.3,roughness));
      }` : ""}
      let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv);
      let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);
      let visibility = 0.5 / max(gv + gl, 1e-6);
      let schlick = exp2((-5.55473 * vh - 6.98316) * vh);
      ${bulbs ? `let center_vh = clamp(dot(view, unit_vector(incoming + view)), 0.0, 1.0);
      let center_schlick = exp2((-5.55473 * center_vh - 6.98316) * center_vh);
      let fresnel_dielectric = specular_color * (1.0 - center_schlick) + vec3<f32>(specular_f90 * center_schlick);` :
        "let fresnel_dielectric = specular_color * (1.0 - schlick) + vec3<f32>(specular_f90 * schlick);"}
      let f0 = mix(specular_color, base, metallic);
      let fresnel = f0 * (1.0 - schlick) + vec3<f32>(schlick);
      ${sourceCoat ? `if (specular_lobe) {
        // r186 clearcoat BRDF_GGX: F0=0.04, F90=1, no base-layer diffuse
        // or multi-scattering compensation in this separate dielectric lobe.
        brdf = fresnel * distribution * visibility${useHorizonSpec ? " * f3d_horizon_specular_occlusion(horizon_geo_n, normal, view, incoming)" : ""};
      } else {` : ""}
      ${usePennerSss ? `let f3d_spec_brdf = fresnel * distribution * visibility * (f0 * (1.0 / dfg_ess - 1.0) + vec3<f32>(1.0))${useHorizonSpec ? " * f3d_horizon_specular_occlusion(horizon_geo_n, normal, view, incoming)" : ""};
      if (f3d_sss_wrap_on) {
        f3d_sss_wrapped = (vec3<f32>(1.0) - fresnel_dielectric) * f3d_penner_wrapped_diffuse(base * (1.0 - metallic), nl_signed, sss_curv, draw_info.sss_params.x);
        brdf = f3d_spec_brdf;
      } else {
        brdf = (vec3<f32>(1.0) - fresnel_dielectric) * (1.0 - metallic) * ${useEonDiffuse ? "f3d_eon_diffuse_brdf(base, (roughness * roughness) * (roughness * roughness) * 0.28, normal, incoming, view)" : "base / 3.141592653589793"} + f3d_spec_brdf;
      }` : `brdf = (vec3<f32>(1.0) - fresnel_dielectric) * (1.0 - metallic) * ${useEonDiffuse ? "f3d_eon_diffuse_brdf(base, (roughness * roughness) * (roughness * roughness) * 0.28, normal, incoming, view)" : "base / 3.141592653589793"} +
        fresnel * distribution * visibility * (f0 * (1.0 / dfg_ess - 1.0) + vec3<f32>(1.0))${useHorizonSpec ? " * f3d_horizon_specular_occlusion(horizon_geo_n, normal, view, incoming)" : ""};`}${sourceCoat ? "\n      }" : ""}
    }` : `if (draw_info.options.z == 2.0) {
      if (nv <= 0.0) { continue; }
      let half_vector = unit_vector(incoming + view);
      let nh = clamp(dot(normal, half_vector), 0.0, 1.0);
      let vh = clamp(dot(view, half_vector), 0.0, 1.0);
      let perceptual_roughness = max(roughness, 0.045);
      let alpha = perceptual_roughness * perceptual_roughness;
      let a2 = alpha * alpha;
      let nh2 = nh * nh;
      let denominator = (1.0 - nh2) + a2 * nh2;
      let distribution = a2 / (3.141592653589793 * denominator * denominator);
      let visibility = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
      let f0 = mix(vec3<f32>(0.04), base, metallic);
      let edge = 1.0 - vh;
      let fresnel = f0 + (vec3<f32>(1.0) - f0) * edge * edge * edge * edge * edge;
      ${useMultiScatterDirect ? `let ms_comp = f3d_multiscatter_ggx_comp(f0, dfg_ess);\n      brdf = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic) * ${useEonDiffuse ? "f3d_eon_diffuse_brdf(base, (perceptual_roughness * perceptual_roughness) * (perceptual_roughness * perceptual_roughness) * 0.28, normal, incoming, view)" : "base / 3.141592653589793"} + fresnel * distribution * visibility * ms_comp${useHorizonSpec ? " * f3d_horizon_specular_occlusion(horizon_geo_n, normal, view, incoming)" : ""};` : `brdf = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic) * ${useEonDiffuse ? "f3d_eon_diffuse_brdf(base, (perceptual_roughness * perceptual_roughness) * (perceptual_roughness * perceptual_roughness) * 0.28, normal, incoming, view)" : "base / 3.141592653589793"} + fresnel * distribution * visibility${useHorizonSpec ? " * f3d_horizon_specular_occlusion(horizon_geo_n, normal, view, incoming)" : ""};`}
    }`}`}
    ${
      spotShadows
        ? `var visibility = 1.0;
    if (light.vector.w > 0.0) { visibility = projected_shadow(${shadowTerminatorStrength > 0 ? "shadow_position" : "position"}, ${sourceCoat ? "shadow_normal" : "normal"}, i32(light.vector.w) - 1); }`
        : shadowed
        ? `var visibility = 1.0;
    if (i == u32(${csm3Shadow ? "csm3_info.texel.w" : "shadow_info.options.x"})) { visibility = projected_shadow(${shadowTerminatorStrength > 0 ? "shadow_position" : "position"}, ${sourceCoat ? "shadow_normal" : "normal"}); }`
        : ""
    }
    ${shadowedKey ? `// Only the directional share of the soft key follows this shadow.
    // Direct radiance below already includes its own visibility.
    if (light.radiance.w == 0.0 && visibility < 1.0) {
      studio_key -= light.direction.xyz * (saturate(nl) * (1.0 - visibility));
    }` : ""}
    ${roomLighting ? "let before_window = result;" : ""}
    ${mrtDeferredEligible ? "let before_light = result;\n    " : ""}result += light.radiance.rgb * ${usePennerSss ? "(brdf * nl + f3d_sss_wrapped) * attenuation" : "brdf * (nl * attenuation)"} ${shadowed ? "* visibility" : lensLighting ? "* lens_key" : ""};${usePennerSss ? `
    if (f3d_sss_back_on) {
      var f3d_thick = draw_info.sss_body.x;${!shadowed ? "" : csm3Shadow ? `
      if (i == u32(csm3_info.texel.w) && f3d_last_shadow_thickness > 0.0) { f3d_thick = f3d_last_shadow_thickness; }` : `
      if (draw_info.sss_body.y > 0.0 && ${spotShadows ? "light.vector.w > 0.0" : "i == u32(shadow_info.options.x)"}) {
        let through = shadow_thickness(position, light.vector.xyz${spotShadows ? ", i32(light.vector.w) - 1" : ""});
        if (through >= 0.0) { f3d_thick = through; }
      }`}
      result += light.radiance.rgb * f3d_backlit_translucency(f3d_thick, draw_info.sss_params.z, draw_info.sss_tint.rgb, view, incoming, normal, draw_info.sss_params.w, draw_info.sss_tint.w, draw_info.sss_params.y) * attenuation;
    }` : ""}${roomLighting ? `
    if (room.state.x > 0.0 && any(result != before_window) &&
        (${roomLighting.water ? "pool_key" : "(light.radiance.w == 0.0 && dot(incoming,room.sun.xyz)>0.99999)"} || light.radiance.w == 2.0)) {
      let origin = position+normal*room.state.z;
      var filter_rgb:vec3f;
      if(light.radiance.w==0.0){${roomLighting.filteredContacts ? `
        var cap=1.0;
        if(floor_receiver(i32(draw_info.world_from_local[0].w),normal)){cap=floor_sun(position);}
        filter_rgb=room_sun_visibility(origin${roomLighting.water ? ",pool_beam" : ""},cap);`
        : `filter_rgb=room_sun_filter(origin${roomLighting.water ? ",pool_beam" : ""});`}}
      else{filter_rgb=room_visibility(origin,incoming,length(light.vector.xyz-position));}
      result = before_window + (result-before_window)*filter_rgb;
    }` : ""}${mrtDeferredEligible ? `
    // Count only lights that changed the direct term, including backlighting.
    // i is the original packet index even in a compacted cluster.
    if (defer_indirect && lighting.light_params.x > 1.0 && any(result != before_light)) {
      ${contactPairs ? `let added = result - before_light;
      if (f3d_contact_owner == 0u) {
        f3d_contact_owner = i + 1u;
        f3d_first_rgb = added;
      } else if (f3d_contact_second == 0u) {
        f3d_contact_second = i + 1u;
        f3d_second_rgb = added;
      } else {
        // If the three primary slots are the only contributors, their
        // indices are implicit. Spend the saved bits on two cumulative RGB
        // shares. Rounding cumulative shares keeps all three weights >= 0.
        f3d_three_shares = 0u;
        let slots = (f3d_contact_owner - 1u) | ((f3d_contact_second - 1u) << 6u) | (i << 12u);
        if (slots == u32(lighting.light_params.y)) {
          f3d_three_shares = 0x1000000u | f3d_contact_share(f3d_first_rgb, result)
              | (f3d_contact_share(before_light, result) << 12u);
        }
        // Keep the brightest for other triples or a later fourth source.
        // A repeated slot denotes the untraced residual light.
        let luma = vec3f(0.2126, 0.7152, 0.0722);
        if (f3d_contact_second != f3d_contact_owner && dot(f3d_second_rgb, luma) > dot(f3d_first_rgb, luma)) {
          f3d_contact_owner = f3d_contact_second;
          f3d_first_rgb = f3d_second_rgb;
        }
        if (dot(added, luma) > dot(f3d_first_rgb, luma)) {
          f3d_contact_owner = i + 1u;
          f3d_first_rgb = added;
        }
        f3d_contact_second = f3d_contact_owner;
        f3d_second_rgb = result - f3d_first_rgb;
      }` : "f3d_contact_owner = select(65u, i + 1u, f3d_contact_owner == 0u);"}
    }` : ""}${indirectLights ? "\n    }" : ""}
  }
  ${studio ? `if (lighting.light_params.y>0.0) {
    let m=select(0.0,metallic,draw_info.options.z==2.0);
    let f0=mix(${phong ? "vec3f(draw_info.options.w, draw_info.normal_from_local.specular_g, draw_info.normal_from_local.specular_b)*specular_strength" : "specular_color"},base,m);
    let fresnel=mix(f0,vec3f(1),pow(saturate(1.0-nv),5.0));
    let alpha=${phong ? "sqrt(2.0/(2.0+max(roughness,0.0)))" : "select(0.8,clamp(roughness*roughness,0.002,1.0),draw_info.options.z==2.0)"};
    let diffuse=base*(1.0-m)*(1.0-f0);
    for(var j=0u;j<u32(lighting.light_params.y);j++){
      result+=fixture_light(lighting.lights[u32(lighting.light_params.x)+j],position,normal,reflect(-view,normal),diffuse,fresnel,alpha);
    }
  }` : ""}
  ${roomLighting ? `if (room.state.w > 0.0${sourceCoat ? " && !specular_lobe" : ""}) {
    let m = select(0.0, metallic, draw_info.options.z == 2.0);
    let f0 = mix(${phong ? "vec3f(draw_info.options.w, draw_info.normal_from_local.specular_g, draw_info.normal_from_local.specular_b) * specular_strength" : "specular_color"}, base, m);
    let r = ${phong ? "sqrt(2.0 / (2.0 + max(roughness, 0.0)))" : "select(0.8, roughness, draw_info.options.z == 2.0)"};
    let indirect_base = base${ambientOcclusion ? " * occlusion" : ""};
    let scatter = select(0.0,length(lighting.camera.xyz-position),lighting.camera.w <= 0.0);
    let transported = emission + surface_light(i32(draw_info.world_from_local[0].w), position, normal, view, indirect_base, m, r, f0, result - emission, scatter${horizonArg});
    if (room.state.w >= 1.0) { return transported; }
    result = mix(result, transported, room.state.w);
  }` : ""}
  ${studio ? `// Use the existing camera rows for the fill on lit scenes.
  // Without lights or an environment, keep the studio fixed in world
  // space so orbiting a model moves its highlights, not the diffuse key.
  if (lighting.light_params.z > 0.0${sourceCoat ? " && !specular_lobe" : ""}) {
    var basis = transpose(mat3x3f(lighting.view_x.xyz, lighting.view_y.xyz, lighting.view_z.xyz));
    ${environmentCode ? "" : `if (lighting.light_params.x == 0.0) {
      basis = mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
    }`}
    let n = basis * normal;
    let m = select(0.0, metallic, draw_info.options.z == 2.0);
    let key = max(dot(n, vec3f(-0.645, 0.685, 0.34)), 0.0);
    let rim = max(dot(n, vec3f(0.817, 0.39, -0.425)), 0.0);
    let sky = vec3f(0.045, 0.10, 0.23) * (0.6 + 0.4 * n.y);
    let bounce = vec3f(0.33, 0.135, 0.06) * max(-n.y, 0.0);
    let fill = ${environmentCode ? `sky + bounce + ${shadowedKey ? "studio_key * " : ""}key * vec3f(1.56, 1.13, 0.65) + rim * vec3f(0.70, 1.65, 3.45)` :
      `vec3f(0.032,0.042,0.057) + bounce * 0.46 + sky * max(0.0,n.y) * 0.55 +
      ${shadowedKey ? "studio_key * " : ""}vec3f(1.37,1.18,0.93) * (key * 0.78 + key * key * 0.22) +
      vec3f(0.53,0.72,1.05) * rim + vec3f(0.19,0.165,0.16) * max(0.0,dot(n,vec3f(0.48,0.32,0.81)))`};
    let strength = lighting.light_params.z${roomLighting ? " * (1.0 - room.state.w)" : ""};
    ${exterior ? `if(pane_reflection>0.0){
      let ray=reflect(-view,normal);
      let sun=draw_info.uv_x;
      let clear=draw_info.uv_y;
      let solar=daylight_key(sun.w,clear.w);
      let clouds=daylight_sky(ray,sun.xyz,clear.rgb,solar);
      let horizon=smoothstep(-0.17,0.28,ray.y);
      let sky_light=mix(clear.rgb*vec3f(0.14,0.13,0.12),clouds,horizon);
      let reflectance=mix(mix(vec3f(0.04),base,m),vec3f(1),pow(1.0-saturate(nv),5.0));
      let glazing=reflectance*sky_light+(1.0-reflectance)*behind_glass;
      // Reducing the studio rig in sunlight should not dim the sky
      // reflected in a pane or the lights behind it.
      let glass_light=max(strength,smoothstep(0.0,0.67,sun.w));
      return result+strength*0.28*base*fill+glass_light*pane_reflection*glazing;
    }` : ""}
    ${environmentCode ? `// A PBR environment already supplies the reflected lobe. Keep the
    // diffuse fill without superimposing camera-fixed cards on the image.
    if (draw_info.options.z == 2.0) {
      return result + strength * (base * (1.0 - m) * fill)${ambientOcclusion ? " * occlusion" : ""};
    }` : ""}
    let r = basis * reflect(-view, normal);
    let a = ${phong ? "sqrt(2.0 / (2.0 + max(roughness, 0.0)))" : "select(0.8, clamp(roughness * roughness, 0.002, 1.0), draw_info.options.z == 2.0)"};
    let wide = max(abs(vec2f(dot(r, vec3f(0.466, 0.0, 0.885)),
      dot(r, vec3f(0.606, 0.729, -0.319)))) - vec2f(0.41, 0.22), vec2f(0.0));
    let strip = max(abs(vec2f(dot(r, vec3f(0.462, 0.0, 0.887)),
      dot(r, vec3f(-0.346, 0.921, 0.18)))) - vec2f(0.065, 0.57), vec2f(0.0));
    let width = vec2f(0.045, 0.024) + a;
    let falloff = width * width / (width * width + vec2f(dot(wide,wide), dot(strip,strip)));
    let energy = falloff * falloff / (vec2f(1.0) + a * vec2f(6.0, 17.0));
    // The broad lobe is still bright at grazing incidence. Fade out its
    // projection like studioStandardFragment so a rough finish has no hard seam.
    let facing = vec2f(dot(r, vec3f(-0.645, 0.685, 0.34)), dot(r, vec3f(0.817, 0.39, -0.425)));
    let projected = energy * smoothstep(vec2f(0.0), vec2f(0.55), facing);
    let cards = vec3f(19.0, 16.8, 14.0) * projected.x + vec3f(12.0, 24.0, 39.0) * projected.y;
    let edge = 1.0 - clamp(nv, 0.0, 1.0);
    let f0 = mix(${phong ? "vec3f(draw_info.options.w, draw_info.normal_from_local.specular_g, draw_info.normal_from_local.specular_b) * specular_strength" : "specular_color"}, base, m);
    let fresnel = mix(f0, vec3f(1.0 - 0.75 * a), edge * edge * edge * edge * edge);
    ${environmentCode ? `let spec = cards + sky + vec3f(0.95, 0.76, 0.58) * (0.5 + 0.5 * r.y) * smoothstep(-0.88, 0.10, r.z) +
      edge * edge * (vec3f(0.45, 1.5, 3.1) * rim + vec3f(1.7, 1.05, 0.58) * key);` :
    `// With no image lighting, reflect a broad overhead diffuser, a warm
    // floor and the narrow openings between flags. Widen their angular
    // footprints with the specular lobe, conserving the strip's area.
    let spread = 0.012 + 0.69 * a;
    let ceiling = smoothstep(0.22 - spread, 0.72 + spread, r.y);
    let floor_light = smoothstep(0.12 - spread, 0.82 + spread, -r.y);
    let room_light = vec3f(0.016,0.019,0.028) + ceiling * vec3f(1.38,1.62,1.95)
      + floor_light * vec3f(0.35,0.27,0.19) * smoothstep(-0.54-spread,0.18+spread,r.z);
    let bands = vec2f(r.y + 0.245, dot(r,vec3f(-0.79,0.0,0.613)));
    let band_width = vec2f(0.020,0.052);
    let radius = band_width + spread;
    let profile = radius * radius / (radius * radius + bands * bands);
    let window_light = profile * profile * band_width / radius *
      vec2f(smoothstep(-0.38,0.52,-r.z),smoothstep(0.18,0.78,r.z) * (1.0-smoothstep(0.28,0.84,abs(r.y))));
    let spec = (cards + room_light) * mix(0.48,1.0,m) + vec3f(9.6,6.2,4.3)*window_light.x +
      vec3f(7.6,8.7,10.0)*window_light.y + edge*edge*(vec3f(0.28,0.54,0.82)*rim + vec3f(0.8,0.59,0.35)*key);`}
    ${environmentCode ? "" : `result = emission + (result - emission) * mix(vec3f(1.0), vec3f(0.24, 0.27, 0.36), strength);`}
    result += strength * (base * (1.0 - m) * fill + fresnel * spec${horizonFactor}${planeLighting && !environmentCode ? " * (1.0 - plane.a)" : ""})${ambientOcclusion ? " * occlusion" : ""};
  }` : ""}
  ${planeLighting && !environmentCode ? `result += plane.rgb * (mix(specular_color, base, metallic) * dfg.x + vec3f(specular_f90 * dfg.y))${horizonFactor}${ambientOcclusion ? " * occlusion" : ""};` : ""}
  ${shadowCatcher && shadowedKey && !csm3Shadow && phong && !mapMask && !colorWidth && !environmentCode ? `
  // A matte shadow catcher can have no depth in the final image. Shape
  // its light here using the directional projection, before scene fog.
  let neutral = max(base.r,max(base.g,base.b))-min(base.r,min(base.g,base.b));
  let stage = smoothstep(0.97,0.999,normal.y)*smoothstep(0.22,0.52,base.g)*(1.0-smoothstep(0.01,0.08,neutral));
  let footprint = (shadow_info.clip_from_world * vec4f(position,1)).xy;
  let pool = exp2(-5.6*dot(footprint,footprint));
  let direct = max(vec3f(0),result-emission);
  let matte = direct/(1.0+0.38*direct)*mix(vec3f(0.16,0.21,0.32),vec3f(0.92,0.89,0.84),pool);
  result = mix(result,emission+matte,stage);` : ""}
  return result;
}
`}
`
    : "";
  return /* wgsl */ `
${phong ? "// Matrix padding at words 51/55/59: AO strength, specular G, specular B.\nstruct PhongNormal { x: vec3<f32>, strength: f32, y: vec3<f32>, specular_g: f32, z: vec3<f32>, specular_b: f32 }\n" : occluded || normalMapped ? "// Same 48-byte layout as mat3x3; column paddings hold AO strength (51) and normal scale Y (55).\nstruct OcclusionNormal { x: vec3<f32>, strength: f32, y: vec3<f32>, pad0: f32, z: vec3<f32>, pad1: f32 }\n" : ""}struct DrawInfo {
  clip_from_local: mat4x4<f32>, color: vec4<f32>, options: vec4<f32>, uv_x: vec4<f32>, uv_y: vec4<f32>,
  world_from_local: mat4x4<f32>, normal_from_local: ${phong ? "PhongNormal" : occluded || normalMapped ? "OcclusionNormal" : "mat3x3<f32>"}, emission_roughness: vec4<f32>${clippingCapacity ? animationClippingFields(clippingCapacity) : ""}${textureTransforms ? animationUvFields(uvSlots) : ""}${threeLights ? ", physical_specular_color: vec4<f32>, physical_specular_params: vec4<f32>" : ""}${mrtActive ? ", motion_current: mat4x4<f32>, motion_previous: mat4x4<f32>" : ""}${pennerSssFields ? ", sss_params: vec4<f32>, sss_tint: vec4<f32>, sss_body: vec4<f32>" : ""}
}
${
  instanceStride
    ? `struct InstanceDraw { @size(${instanceStride}) info: DrawInfo }
@group(0) @binding(0) var<storage, read> instance_draws: array<InstanceDraw>;
var<private> draw_info: DrawInfo;`
    : "@group(0) @binding(0) var<uniform> draw_info: DrawInfo;"
}
${usePennerSss ? emitPennerSssWgsl(0, 7, 8) + "\n" : ""}${declarations}${coated ? "\n@group(1) @binding(16) var<uniform> clearcoat_info: vec4<f32>;" : ""}${srgbOutput && !depthOnly ? SRGB_OETF_WGSL : ""}${useHashedAlpha ? "\n" + HASHED_ALPHA_3D_WGSL : ""}${useAerialBlend ? `
struct AerialBlendParams { cam: vec4<f32>, flags: vec4<f32>, froxel: vec4<f32> } // cam=(w,h,near,far), flags=(aerialEn,ortho,reversedZ,froxelEn), froxel=(fNear,fFar,fGridD,0)
@group(0) @binding(2) var<uniform> aerial_blend_info: AerialBlendParams;
@group(0) @binding(3) var aerial_blend_3d: texture_3d<f32>;
@group(0) @binding(4) var aerial_blend_scale: texture_2d<f32>;
@group(0) @binding(5) var aerial_blend_sampler: sampler;
@group(0) @binding(6) var froxel_blend_3d: texture_3d<f32>;
fn f3d_apply_aerial_blend(rgb_in: vec3<f32>, frag_pos: vec4<f32>) -> vec3<f32> {
  if (aerial_blend_info.flags.w > 1.5) { return max(rgb_in, vec3f(0)); }
  if (aerial_blend_info.flags.x < 0.5 && aerial_blend_info.flags.w < 0.5) { return rgb_in; }
  let ortho_d = select(clamp(frag_pos.z, 0.0, 1.0), 1.0 - clamp(frag_pos.z, 0.0, 1.0), aerial_blend_info.flags.z > 0.5);
  let z_lin = select(1.0 / max(frag_pos.w, 1e-6), mix(aerial_blend_info.cam.z, aerial_blend_info.cam.w, ortho_d), aerial_blend_info.flags.y > 0.5);
  let uv = clamp(frag_pos.xy / max(aerial_blend_info.cam.xy, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
  var out_rgb = max(rgb_in, vec3<f32>(0.0));
  if (aerial_blend_info.flags.x >= 0.5) {
    let sc = textureLoad(aerial_blend_scale, vec2<i32>(0, 0), 0);
    let max_dist = max(sc.x, 40.0);
    let strength = clamp(sc.y, 0.0, 1.0);
    if (strength > 1e-4) {
      let slice_t = clamp(sqrt(clamp(z_lin / max_dist, 0.0, 1.0)), 0.0, 1.0);
      let aerial = textureSampleLevel(aerial_blend_3d, aerial_blend_sampler, vec3<f32>(uv, slice_t), 0.0);
      out_rgb = out_rgb * mix(1.0, clamp(aerial.a, 0.0, 1.0), strength) + max(aerial.rgb, vec3<f32>(0.0)) * strength;
    }
  }
  if (aerial_blend_info.flags.w >= 0.5) {
    let f_near = max(aerial_blend_info.froxel.x, 0.05);
    let f_far = max(aerial_blend_info.froxel.y, f_near + 1.0);
    let f_d = max(aerial_blend_info.froxel.z, 1.0);
    let f_slice = clamp(log2(max(z_lin, f_near) / f_near) / max(log2(f_far / f_near), 1e-4), 0.0, 1.0);
    let near_fade = smoothstep(0.0, 1.0 / f_d, f_slice);
    let w_coord = clamp((f_slice * f_d - 0.5) / f_d, 0.5 / f_d, (f_d - 0.5) / f_d);
    let fr = textureSampleLevel(froxel_blend_3d, aerial_blend_sampler, vec3<f32>(uv, w_coord), 0.0);
    let f_trans = mix(1.0, clamp(fr.a, 0.0, 1.0), near_fade);
    out_rgb = out_rgb * f_trans + max(fr.rgb, vec3<f32>(0.0)) * near_fade;
  }
  return out_rgb;
}` : ""}${mrtActive ? `
fn f3d_mrt_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
  let len = length(n_in);
  let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, len > 1e-6);
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xy / max(l1, 1e-6);
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
  }
  return p;
}
struct MrtFragmentOutput {
  @location(0) color: vec4<f32>,
  @location(1) normal_material: vec4<f32>,
  @location(2) albedo_ao: vec4<f32>,
  @location(3) motion: ${mrtGbuffer.objectDepth ? "vec4<f32>" : "vec2<f32>"},
  @location(4) reactive_flags: vec2<f32>,${mrtExtended ? "\n  @location(5) emissive: vec4<f32>," : ""}
}` : ""}
${lighting}${fogCode}${clippingCapacity ? animationClippingWgsl() : ""}
struct VertexOutput {${mrtActive ? "\n  @location(14) current_xyw: vec3<f32>, @location(15) delta_xyw: vec3<f32>," : ""}${hashPosLocation !== null ? `\n  @location(${hashPosLocation}) hash_pos: vec3<f32>,` : ""}
  @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) color: vec4<f32>,${instanceStride ? `\n  @location(${drawLocation}) @interpolate(flat) draw_index: u32,` : ""}
  ${lit || clippingCapacity ? "@location(2) world: vec3<f32>," : ""}${lit ? " @location(3) normal: vec3<f32>," : ""}
  ${finishPosition ? "@location(4) finish_pos: vec3f," : ""}
  ${exterior ? "@location(5) panel: vec4f," : ""}
  ${tangentAttribute ? "@location(4) tangent: vec4<f32>," : ""}${fogCode ? `\n  @location(${fogLocation}) fog_depth: f32,` : ""}
  ${(packedMapUvs ? Array.from({length: Math.ceil(varyingMaps.length / 2)}, (_, i) => i) : varyingMaps)
    .map((slot) => packedMapUvs ? `@location(${5 + slot}) map_uv_${slot}: vec4<f32>,` : `@location(${5 + slot}) uv_${slot}: vec2<f32>,`)
    .join("\n  ")}
}
@vertex fn vertex_main(@location(0) position: vec3<f32>${normalInput ? ", @location(1) normal: vec3<f32>" : ""}${tangentAttribute ? ", @location(2) tangent: vec4<f32>" : ""}${uvAttribute ? ", @location(3) uv: vec2<f32>" : ""}${vertexAo ? ", @location(4) asset_ao: f32" : colorWidth ? `, @location(4) color: vec${colorWidth}<f32>` : ""}${mapSlots(
    coordinateMask,
  )
    .map((slot) => `, @location(${coordinateLocation(slot)}) uv_${slot}: vec2<f32>`)
    .join(
      "",
    )}${sourceChannels.map(c => `, @location(${9 + c}) uv${c}: vec2<f32>`).join("")}${nativeInstances ? ", @location(5) instance_0: vec4<f32>, @location(6) instance_1: vec4<f32>, @location(7) instance_2: vec4<f32>, @location(8) instance_3: vec4<f32>" : ""}${instanceColor ? ", @location(9) instance_color: vec3<f32>" : ""}${instanceStride || (exterior && nativeInstances) ? ", @builtin(instance_index) draw_index: u32" : ""}${previousInputs}) -> VertexOutput {
  var out: VertexOutput;${instanceStride ? "\n  draw_info = instance_draws[draw_index].info;\n  out.draw_index = draw_index;" : ""}
  ${nativeInstances ? `let instance_matrix = mat4x4<f32>(instance_0, instance_1, instance_2, instance_3);
  let instance_position = instance_matrix * vec4<f32>(position, 1.0);
  ${lit || tangentAttribute ? "let instance_basis = mat3x3<f32>(instance_0.xyz, instance_1.xyz, instance_2.xyz);" : ""}
  ${normalInput ? `// Pinned r186 defaultnormal_vertex: supports nonuniform scale, not shear.
  let instance_normal = instance_basis * (normal / vec3<f32>(dot(instance_0.xyz, instance_0.xyz), dot(instance_1.xyz, instance_1.xyz), dot(instance_2.xyz, instance_2.xyz)));` : ""}` : ""}
  out.position = draw_info.clip_from_local * ${localPosition};${fogCode ? "\n  out.fog_depth = dot(fog_info.depth_from_clip, out.position);" : ""}${hashPosLocation !== null ? `\n  out.hash_pos = (${localPosition}).xyz;` : ""}${mrtActive ? `
  out.current_xyw = (draw_info.motion_current * ${localPosition}).xyw;
  out.delta_xyw = ((draw_info.motion_current - draw_info.motion_previous) * ${localPosition}).xyw;${motionLocations ? `
  let previous_local = ${nativeInstances ? "mat4x4<f32>(previous_0, previous_1, previous_2, previous_3) * vec4<f32>(position, 1.0)" : "vec4<f32>(previous_0, 1.0)"};
  out.delta_xyw += (draw_info.motion_previous * (${localPosition} - previous_local)).xyw;` : ""}` : ""}
  ${vertexAo ? "out.uv = vec2<f32>(1.0 - asset_ao, 0.0);" : uvAttribute ? "out.uv = vec2<f32>(dot(draw_info.uv_x.xyz, vec3<f32>(uv, 1.0)), dot(draw_info.uv_y.xyz, vec3<f32>(uv, 1.0)));" : "out.uv = vec2<f32>(0.0);"}
  out.color = ${colorWidth === 3 ? "vec4<f32>(color, 1.0)" : colorWidth === 4 ? "color" : "vec4<f32>(1.0)"};${glRows ? "\n  out.position.y = -out.position.y;" : ""}
  ${instanceColor ? "out.color = vec4<f32>(out.color.rgb * instance_color, out.color.a);" : ""}
  ${lit || clippingCapacity ? "out.world = (draw_info.world_from_local * " + localPosition + ").xyz;" : ""}
  ${finishPosition ? "out.finish_pos = position;" : ""}
  ${lit && !normalInput ? "out.normal = vec3<f32>(0.0);" : ""}${normalInput ? `out.normal = ${varyingNormal};` : ""}
  ${exterior ? `out.panel=vec4f(0);
  if(draw_info.world_from_local[0].w==1.0){
    // Stable per-instance variation in a spare untextured interpolant.
    out.uv.y=${nativeInstances ? "fract(f32(draw_index)*0.618034)*53.0" : "0.0"};
    let axis=unit_vector(out.normal);
    let rel=(draw_info.world_from_local*vec4f(${nativeInstances ? "instance_basis*position" : "position"},0)).xyz;
    // The second private affine-row flag admits candidate windows. Measure
    // thickness separately for every face after the instance transform.
    ${vertexAo ? "" : "out.uv.x=select(-1.0,abs(dot(rel,axis)),draw_info.world_from_local[1].w!=0.0);"}
    var u=cross(vec3f(0,1,0),axis);
    if(axis.y>0.999){u=(draw_info.world_from_local*vec4f(${nativeInstances ? "instance_basis[0]" : "vec3f(1,0,0)"},0)).xyz;}
    let t=unit_vector(u);
    let face=vec2f(dot(rel,t),dot(rel,cross(axis,t)));
    out.panel=vec4f(face,abs(face));
  }` : ""}
  ${tangentAttribute ? "out.tangent = vec4<f32>((draw_info.world_from_local * vec4<f32>(" + localTangent + ", 0.0)).xyz, tangent.w * draw_info.uv_y.w);" : ""}
  ${mapSlots(mappedMask)
    .map(slot => {
      const value = textureTransforms
        ? `vec2<f32>(dot(draw_info.map_uv[${slot * 2}].xyz, vec3<f32>(${sourceUv(slot)}, 1.0)), dot(draw_info.map_uv[${slot * 2 + 1}].xyz, vec3<f32>(${sourceUv(slot)}, 1.0)))`
        : `vec2<f32>(dot(draw_info.uv_x.xyz, vec3<f32>(uv_${slot}, 1.0)), dot(draw_info.uv_y.xyz, vec3<f32>(uv_${slot}, 1.0)))`;
      if (!packedMapUvs) return `out.uv_${slot} = ${value};`;
      const index = varyingMaps.indexOf(slot), field = `out.map_uv_${Math.floor(index / 2)}`;
      return `${field} = vec4<f32>(${index % 2 ? `${field}.xy, ${value}` : `${value}, vec2<f32>(0.0)`});`;
    })
    .join("\n  ")}
  return out;
}
${(() => {
  const buildFragmentFn = (forBlend) => {
    const emitMrt = mrtActive && !forBlend;
    const deferCall = emitMrt && mrtDeferredEligible;
    const fnName = forBlend ? "fragment_main_blend" : "fragment_main";
    const retSig = depthOnly ? "" : emitMrt ? " -> MrtFragmentOutput" : " -> @location(0) vec4<f32>";
    const needMatOcclusion = ambientOcclusion || (emitMrt && occluded);
    const stdIlluminateArgs = `${ambientOcclusion ? ", occlusion" : ""}, physical_dielectric, physical_f90${mrtDeferredEligible ? `, ${deferCall ? "defer_pbr" : "false"}` : ""}${shadowTerminatorStrength > 0 ? ", f3d_shadow_pos" : ""}${useHorizonSpec ? ", f3d_horizon_geo_n" : ""}${usePennerSss ? ", f3d_sss_curv" : ""}`;
    const otherIlluminateArgs = `${ambientOcclusion ? ", occlusion" : ""}${phong ? mapMask & 2 ? ", specular_texel.r" : ", 1.0" : ""}${sourcePhysical ? ", physical_dielectric, physical_f90" : ""}${sourceCoat ? ", false, normal" : ""}${mrtDeferredEligible ? `, ${deferCall ? "defer_pbr" : "false"}` : ""}${shadowTerminatorStrength > 0 ? ", f3d_shadow_pos" : ""}${useHorizonSpec ? ", f3d_horizon_geo_n" : ""}${usePennerSss ? ", f3d_sss_curv" : ""}`;
    const alphaDiscardCode = useHashedAlpha && !forBlend
      ? `if (draw_info.options.y <= -0.5) {
    let f3d_h_frame = select(-1.0, -draw_info.options.y - 2.0, draw_info.options.y <= -1.5);
    let f3d_h_thresh = f3d_hashed_alpha_3d(${hashPosExpr}, input.position.xy, f3d_hash_dpos, f3d_h_frame);
    let f3d_h_alpha = f3d_hashed_alpha_effective(rgba.a, max(draw_info.options.x, 0.0));
    if (f3d_h_alpha < f3d_h_thresh) { discard; }
  } else if (draw_info.options.x >= 0.0 && rgba.a < draw_info.options.x) { discard; }`
      : `if (draw_info.options.x >= 0.0 && rgba.a < draw_info.options.x) { discard; }`;
    const emissionForLit = emitMrt && mrtExtended && mrtDeferredEligible
      ? "select(emission, vec3<f32>(0.0), defer_pbr)"
      : "emission";
    const finalExpr = (() => {
      if (depthOnly) return "";
      if (!emitMrt) {
        const inAir = roomLighting?.glazing ? "select(sun_air(rgb,air),rgb,draw_info.options.z == 5.0)" : "rgb";
        const shaded = roomLighting?.water ? `pool_view(${inAir},lighting.camera,input.world,input.position.xy)` : inAir;
        const opacity = roomLighting?.water ? "max(select(pane_opacity,smoothstep(0.0,0.3,rgba.a),water_resolved && lighting.camera.w<=0.0),water_reflection)" : roomLighting?.glazing ? "pane_opacity" : "rgba.a";
        const baseColorExpr = fogCode ? `apply_distance_fog(${shaded}, input.fog_depth)` : shaded;
        const blendColorExpr = useAerialBlend && forBlend ? `f3d_apply_aerial_blend(${baseColorExpr}, input.position)` : baseColorExpr;
        if (premultipliedAlpha) {
          return `let output_alpha = select(1.0, ${opacity}, draw_info.options.y > 0.0);\n  return vec4<f32>(${encode(blendColorExpr)} * output_alpha, output_alpha);`;
        }
        return `return vec4<f32>(${encode(blendColorExpr)}, select(1.0, ${opacity}, draw_info.options.y > 0.0));`;
      }
      const viewNormalExpr = lit
        ? (threeLights
            ? "unit_vector(vec3<f32>(dot(lighting.view_x.xyz, normal), dot(lighting.view_y.xyz, normal), dot(lighting.view_z.xyz, normal)))"
            : "normal")
        : "vec3<f32>(0.0, 0.0, 1.0)";
      const roughExpr = lit && !matcap ? (phong ? "clamp(1.0 - sqrt(clamp(roughness / 256.0, 0.0, 1.0)), 0.08, 1.0)" : "clamp(roughness, 0.045, 1.0)") : "1.0";
      const metalExpr = lit && !matcap && !phong && !toon ? "clamp(metallic, 0.0, 1.0)" : "0.0";
      const matAoExpr = needMatOcclusion ? "clamp(occlusion, 0.0, 1.0)" : "1.0";
      const emissiveExpr = lit && !matcap ? "max(emission, vec3<f32>(0.0))" : "vec3<f32>(0.0)";
      const outColorExpr = deferCall
        ? (fogCode ? "select(apply_distance_fog(rgb, input.fog_depth), rgb, defer_pbr)" : "rgb")
        : (fogCode ? "apply_distance_fog(rgb, input.fog_depth)" : "rgb");
      return `let output_alpha = select(1.0, rgba.a, draw_info.options.y > 0.0);
  let mrt_view_n = ${viewNormalExpr};
  let mrt_emission = ${emissiveExpr};
  let mrt_em_luma = dot(mrt_emission, vec3<f32>(0.2126, 0.7152, 0.0722));
  let mrt_col_luma = dot(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
  var mrt_flags: u32 = 8u;${fogCode ? "\n  if (fog_info.parameters.w == 0.0) { mrt_flags = mrt_flags | 16u; }" : "\n  mrt_flags = mrt_flags | 16u;"}${deferCall ? "\n  if (!defer_pbr) { mrt_flags = mrt_flags | 1u; }" : "\n  mrt_flags = mrt_flags | 1u;"}${lit && !matcap ? "\n  if (mrt_em_luma > max(mrt_col_luma * 0.35, 0.05) || draw_info.options.z == 5.0) { mrt_flags = mrt_flags | 2u; }" : "\n  mrt_flags = mrt_flags | 2u;"}
  ${deferCall && !mrtExtended ? "if (any(mrt_emission > vec3<f32>(0.0))) { mrt_flags = mrt_flags | 32u; }\n  " : ""}let mrt_rgb = ${encode(outColorExpr)}${premultipliedAlpha ? " * output_alpha" : ""};
  // Divide after interpolation, with the same top-down UV convention as
  // the camera velocity pass. Missing or behind-camera history uses its fallback.
  var velocity = vec2<f32>(100.0);
  var reactive = 1.0;
  let previous_w = input.current_xyw.z - input.delta_xyw.z;
  if (input.current_xyw.z > 1e-5 && previous_w > 1e-5) {
    // Interpolate the delta itself to avoid subtracting two rounded positions.
    let candidate = (input.delta_xyw.xy - (input.current_xyw.xy / input.current_xyw.z) * input.delta_xyw.z)
      / previous_w * vec2<f32>(0.5, -0.5);
    if (all(abs(candidate) < vec2<f32>(10.0))) {
      velocity = candidate;
      reactive = 0.0;
    }
  }${deferCall ? `
  ${contactPairs ? `var flag_word = f32(mrt_flags) / 255.0;
  // Both words are finite normal half-floats. R stores two 6-bit slots
  // or bit 12 and the combined share of the first two. Its sign preserves
  // reactivity. Negative G stores the first RGB share and material flags.
  if (f3d_contact_second != 0u && (mrt_flags & ~(2u | 16u)) == 8u) {
    var slots = f3d_three_shares >> 12u;
    var weights = f3d_three_shares & 0xfffu;
    if (f3d_three_shares == 0u) {
      slots = (f3d_contact_owner - 1u) | ((f3d_contact_second - 1u) << 6u);
      weights = f3d_contact_share(f3d_first_rgb, f3d_first_rgb + f3d_second_rgb);
    }
    weights |= ((mrt_flags & 2u) << 11u) | ((mrt_flags & 16u) << 9u);
    let pair = unpack2x16float((0x3c00u + slots) | select(0x8000u, 0u, reactive > 0.5)
        | ((0xbc00u + weights) << 16u));
    reactive = pair.x;
    flag_word = pair.y;
  } else ` : ""}if (f3d_contact_owner != 0u) {
    // TSR tests r > 0.5. Keep that bit and use the low seven bits for
    // the sole contributing lamp (1..64) or inseparable direct light (65).
    reactive = (128.0 * reactive + f32(${contactPairs ? "select(f3d_contact_owner, 65u, f3d_contact_second != 0u)" : "f3d_contact_owner"})) / 255.0;
  }` : ""}
  return MrtFragmentOutput(
    vec4<f32>(mrt_rgb, output_alpha),
    vec4<f32>(f3d_mrt_oct_encode(mrt_view_n), ${roughExpr}, ${metalExpr}),
    vec4<f32>(clamp(rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), ${matAoExpr}),
    ${mrtGbuffer.objectDepth ? "vec4f(velocity,select(0.0,previous_w,previous_w>=0.00006103515625 && previous_w<=65504.0),0.0)" : "velocity"},
    vec2<f32>(reactive, ${deferCall && contactPairs ? "flag_word" : "f32(mrt_flags) / 255.0"})${mrtExtended ? `,\n    vec4<f32>(${deferCall ? "select(vec3<f32>(0.0), mrt_emission, defer_pbr)" : "vec3<f32>(0.0)"}, 1.0)` : ""}
  );`;
    })();
    return `@fragment fn ${fnName}(input: VertexOutput${lit ? ", @builtin(front_facing) front: bool" : ""})${retSig} {${instanceStride ? "\n  draw_info = instance_draws[input.draw_index].info;" : ""}${shadowed ? "\n  f3d_frag_coord = input.position.xy;" : ""}
  ${roomLighting?.glazing ? "let air = sun_filter(input.world, lighting.camera, input.position.xy);" : ""}
  ${roomLighting?.water ? "water_pixel = mat2x3f(dpdx(input.world),dpdy(input.world));" : ""}
  ${roomLighting && lit && !flat ? "normal_spread = max(length(dpdx(input.normal)),length(dpdy(input.normal)));" : ""}
  ${roomLighting && lit && normalMapped ? "perturbed_normal = true;" : ""}
  ${mipVariance ? `let bump_pixels = fwidth(${coordinates(2)}) * vec2f(textureDimensions(normal_map_texture));` : ""}
  // Sample every map before discard or nonuniform lighting flow: implicit
  // derivatives must be evaluated in uniform control flow.
  ${samples}${flat ? `\n  let flat_normal = unit_vector(cross(${dy}dpdy(input.world), dpdx(input.world)));` : ""}${useHashedAlpha && !forBlend ? `\n  let f3d_hash_dpos = max(length(dpdx(${hashPosExpr})), length(dpdy(${hashPosExpr})));` : ""}${shadowTerminatorStrength > 0 ? `\n  let f3d_term_dpos = max(length(dpdx(input.world)), length(dpdy(input.world)));\n  let f3d_term_n_raw = unit_vector(input.normal);\n  let f3d_term_dn = max(length(dpdx(f3d_term_n_raw)), length(dpdy(f3d_term_n_raw)));\n  let f3d_term_geom_raw = unit_vector(cross(${dy}dpdy(input.world), dpdx(input.world)));` : ""}${usePennerSss ? `\n  let f3d_sss_curv = f3d_sss_surface_curvature(${flat ? "flat_normal" : "unit_vector(input.normal)"}, input.world, draw_info.sss_params.z);` : ""}
  ${
    derivative && normalMapped
      ? `let position_dx = dpdx(input.world);
  let position_dy = ${dy}dpdy(input.world);
  let uv_dx = dpdx(${coordinates(2)});
  let uv_dy = ${dy}dpdy(${coordinates(2)});`
      : ""
  }${
    derivative && coatNormalMapped
      ? `\n  let coat_position_dx = dpdx(input.world);
  let coat_position_dy = ${dy}dpdy(input.world);
  let coat_uv_dx = dpdx(${coordinates(7)});
  let coat_uv_dy = ${dy}dpdy(${coordinates(7)});`
      : ""
  }
  ${mapMask & 256 ? "var" : "let"} rgba = draw_info.color * input.color ${mapMask & 1 ? "* color_texel" : ""};${mapMask & 256 ? `\n  // Native r186 MaterialNode converts its opacity vec4 to float through red;\n  // the explicit/WebGL profile keeps its green-component contract.\n  rgba.a *= alpha_texel.${alphaTextureComponent};` : ""}
  ${roomLighting?.glazing ? "pane_opacity = select(1.0,rgba.a,draw_info.options.y > 0.0);" : ""}
  ${deriveFinish ? `let finish = surface_finish(${flat ? "flat_normal" : "unit_vector(input.normal)"}, input.world,
    ${coordinates(0)}, color_texel.rgb, draw_info.emission_roughness.w, draw_info.world_from_local[1].w);` : ""}
  ${exterior ? `let panel=exterior_finish(input.panel,input.world,${finishNormal},input.uv.y,${vertexAo ? "-1.0" : "input.uv.x"});` : ""}
  ${solidFinish ? `${exterior ? "var" : "let"} finish = solid_finish(${finishNormal}, ${finishPosition ? "input.finish_pos" : hashPosExpr}, input.world,
    draw_info.emission_roughness.w, draw_info.options.w,
    ${exterior ? "panel.w < 0.0 && " : ""}draw_info.options.z == 2.0 && draw_info.options.y <= 0.0 && all(draw_info.emission_roughness.rgb == vec3f(0)));` : ""}
  ${exterior ? "if(panel.w>=0.0){finish=panel;}" : ""}
  ${roomLighting && (solidFinish || deriveFinish) ? "perturbed_normal = any(fwidth(finish.xyz)>vec3f(0));" : ""}
  ${toon || matcap ? "// Generated-map derivatives/samples run before alpha discard, including instanced MASK draws." : alphaDiscardCode}
  ${
    lit
      ? `var normal = ${flat ? "flat_normal" : "unit_vector(input.normal)"};${coated ? "\n  var coat_normal = normal;" : ""}${sourcePhysical ? "\n  let input_geometry_normal = normal;" : ""}${useHorizonSpec ? `\n  let f3d_horizon_geo_n = normal${flat ? "" : " * select(-1.0, 1.0, front)"};` : ""}
  ${
    normalMapped
      ? `${
          derivative
            ? `// Common positive rescaling keeps the cotangent calculation bounded while
  // preserving its relative T/B lengths. Correct raster Y orientation using
  // the surface normal rather than assuming one viewport/front-face convention.
  let position_scale = max(max(max(abs(position_dx.x), abs(position_dx.y)), abs(position_dx.z)), max(max(abs(position_dy.x), abs(position_dy.y)), abs(position_dy.z)));
  let uv_scale = max(max(abs(uv_dx.x), abs(uv_dx.y)), max(abs(uv_dy.x), abs(uv_dy.y)));
  let q0 = position_dx / max(position_scale, 1e-20);
  let q1 = position_dy / max(position_scale, 1e-20);
  let st0 = uv_dx / max(uv_scale, 1e-20);
  let st1 = uv_dy / max(uv_scale, 1e-20);
  let orientation = select(-1.0, 1.0, dot(cross(q0, q1), normal) >= 0.0);
  let q1perp = cross(q1, normal);
  let q0perp = cross(normal, q0);
  let raw_tangent = (q1perp * st0.x + q0perp * st1.x) * orientation;
  let raw_bitangent = (q1perp * st0.y + q0perp * st1.y) * orientation;
  let frame_length2 = max(dot(raw_tangent, raw_tangent), dot(raw_bitangent, raw_bitangent));
  var frame_scale = 0.0;
  if (frame_length2 > 0.0) { frame_scale = inverseSqrt(frame_length2); }
  let tangent = raw_tangent * frame_scale;
  let bitangent = raw_bitangent * frame_scale;`
            : `// Re-orthogonalize after interpolation and nonuniform world transforms.
  let tangent = unit_vector(input.tangent.xyz - normal * dot(normal, input.tangent.xyz));
  let bitangent = cross(normal, tangent) * select(-1.0, 1.0, input.tangent.w >= 0.0);`
        }
  var mapped = normal_map_texel.xyz * 2.0 - vec3<f32>(1.0);${packedNormalMap ? `
  mapped.z = sqrt(saturate(1.0 - dot(mapped.xy, mapped.xy)));` : ""}${mipVariance ? `
  // The length of the averaged tangent normal falls as its lobes diverge.
  // Recover that subpixel variance before normalizing. Ignore quantization
  // near unit length and respect independent X/Y normal-map strengths.
  let bump_scale = vec2f(draw_info.uv_x.w, draw_info.normal_from_local.pad0);
  let subpixel = smoothstep(1.0, 2.0, max(bump_pixels.x,bump_pixels.y));
  let slope_variance = subpixel * max(0.0, 0.985 - dot(mapped,mapped)) * 0.5 * dot(bump_scale,bump_scale);` : ""}
  mapped = vec3<f32>(mapped.xy * vec2<f32>(draw_info.uv_x.w, ${phong ? "draw_info.world_from_local[2].w" : "draw_info.normal_from_local.pad0"}), mapped.z);
  normal = unit_vector(tangent * mapped.x + bitangent * mapped.y + normal * mapped.z);`
      : ""
  }
  ${coatNormalMapped ? clearcoatNormalCode(derivative) + "\n  " : ""}${flat ? "" : "normal *= select(-1.0, 1.0, front);"}${coated && !flat ? "\n  coat_normal *= select(-1.0, 1.0, front);" : ""}${shadowTerminatorStrength > 0 ? `\n  let f3d_term_smooth_n = f3d_term_n_raw * select(-1.0, 1.0, front);\n  let f3d_term_geom_n = select(-f3d_term_geom_raw, f3d_term_geom_raw, dot(f3d_term_geom_raw, f3d_term_smooth_n) >= 0.0);\n  let f3d_shadow_pos = input.world + f3d_shadow_terminator_offset(f3d_term_smooth_n, f3d_term_geom_n, f3d_term_dpos, f3d_term_dn, ${shadowTerminatorStrength});` : ""}
  ${matcap ? matcapColor : `let metallic = draw_info.options.w ${!phong && !toon && mapMask & 2 ? "* metallic_roughness_texel.b" : mapMask & (1 << 11) ? "* metallic_texel.b" : ""};
  ${sourcePhysical ? `// r186 MeshPhysicalNodeMaterial.setupSpecular and MaterialNode: color RGB
  // modulates dielectric F0 before min(1), intensity uses the map's ALPHA.
  let physical_ratio = (draw_info.physical_specular_params.x - 1.0) / (draw_info.physical_specular_params.x + 1.0);
  let physical_intensity = draw_info.physical_specular_params.y${mapMask & (1 << 9) ? " * specular_intensity_texel.a" : ""};
  let physical_color = draw_info.physical_specular_color.rgb${mapMask & (1 << 10) ? " * specular_color_texel.rgb" : ""};
  let physical_dielectric = select(vec3<f32>(0.04), min(physical_ratio * physical_ratio * physical_color, vec3<f32>(1.0)) * physical_intensity, draw_info.physical_specular_params.z > 0.0);
  let physical_f90 = mix(physical_intensity, 1.0, metallic);
  ` : ""}
  ${deriveFinish || solidFinish ? `normal = finish.xyz${flat ? "" : " * select(-1.0, 1.0, front)"};` : ""}
  ${solidFinish && roomLighting ? `if(draw_info.options.z == 2.0){
    normal=box_finish(i32(draw_info.world_from_local[0].w), input.world, normal);
  }` : ""}
  ${threeLights && !phong && !toon ? "let source_roughness" : useKaplanyanAA ? "let source_roughness" : "let roughness"} = ${deriveFinish || solidFinish ? "finish.w" : "draw_info.emission_roughness.w"} ${!phong && !toon && mapMask & 2 ? "* metallic_roughness_texel.g" : mapMask & (1 << 12) ? "* roughness_texel.g" : ""};${useKaplanyanAA ? `
  ${mipVariance || pairedVariance ? `let source_alpha = source_roughness * source_roughness;
  var extra_variance = ${mipVariance ? "min(0.15,0.24*slope_variance)" : "0.0"};${pairedVariance ? `
  // Mode 1 already folds the variance into green. Mode 2 retains authored
  // green and adds the variance after multiplication by material roughness.
  if(draw_info.normal_from_local.pad1>0.0){
    let width=1.0-${mapMask & 2 ? "metallic_roughness" : "roughness"}_texel.a;
    let variance_alpha=width*width;
    extra_variance=select(0.0,variance_alpha*variance_alpha,draw_info.normal_from_local.pad1==2.0);
  }` : ""}
  let mip_roughness = select(source_roughness, sqrt(sqrt(min(1.0,source_alpha*source_alpha+extra_variance))), extra_variance>0.0);` : ""}
  let roughness = select(source_roughness, max(f3d_kaplanyan_hill_roughness(max(${mipVariance || pairedVariance?"mip_roughness":"source_roughness"}, 0.045), normal, ${specAAVariance}, ${specAAThreshold}), 0.045), draw_info.options.z == 2.0);` : threeLights && !phong && !toon ? `
  // r186 getRoughness: max(roughness, 0.0525) + geometry roughness, clamped to
  // one. Geometry roughness uses world-space (not view-space) normal
  // derivatives here: equal footprint, but the per-axis maximum can differ.
  let normal_dxy = max(abs(dpdx(input_geometry_normal)), abs(dpdy(input_geometry_normal)));
  let roughness = select(source_roughness, min(max(source_roughness, 0.0525) + max(max(normal_dxy.x, normal_dxy.y), normal_dxy.z), 1.0), draw_info.options.z == 2.0);` : ""}
  let emission = draw_info.emission_roughness.rgb ${mapMask & 8 ? "* emissive_texel.rgb" : ""};${deferCall ? `\n  let defer_pbr = (draw_info.options.z == 2.0)${sourcePhysical ? " && !any(abs(physical_dielectric - vec3<f32>(0.04)) > vec3<f32>(1e-4)) && abs(physical_f90 - 1.0) <= 1e-4" : ""};` : ""}
  ${needMatOcclusion ? `// Occlusion affects indirect light, never emission or punctual light.\n  let occlusion = 1.0 + draw_info.normal_from_local.strength * (${vertexAo ? "input.uv.x" : "occlusion_texel.r"} - 1.0);\n  ` : ""}${threeLights && !toon && !phong && !coated ? `var rgb = vec3<f32>(0.0);
  if (draw_info.options.z == 5.0) {
    // r186 MeshNormalMaterial: colorSpaceToWorking(packNormalToRGB(normalView), sRGB).
    let view_normal = unit_vector(vec3<f32>(dot(lighting.view_x.xyz, normal), dot(lighting.view_y.xyz, normal), dot(lighting.view_z.xyz, normal)));
    let packed = view_normal * 0.5 + vec3<f32>(0.5);
    rgb = select(pow(packed * 0.9478672986 + vec3<f32>(0.0521327014), vec3<f32>(2.4)), packed * 0.0773993808, packed <= vec3<f32>(0.04045));
  } else {
    rgb = illuminate(rgba.rgb${deriveFinish ? " * glaze_albedo" : solidFinish ? " * finish_albedo" : ""}, input.world, normal, metallic, roughness, ${emissionForLit}${stdIlluminateArgs});
  }` : `${coated ? "var" : "let"} rgb = illuminate(rgba.rgb${deriveFinish ? " * glaze_albedo" : ""}, input.world, normal, metallic, roughness, ${sourceCoat ? "vec3<f32>(0.0)" : emissionForLit}${otherIlluminateArgs});`}${
    coated
      ? sourceCoat ? `
  // r186 MaterialNode uses R for both coating strength and coating roughness.
  // Its native convention differs from the generic glTF G-channel profile.
  let coat_factor = clearcoat_info.x${mapMask & 32 ? " * clearcoat_texel.r" : ""};
  let coat_source_roughness = clearcoat_info.y${mapMask & 64 ? " * clearcoat_roughness_texel.r" : ""};
  ${geometryChannels?.normal === false ? "let coat_geometry_roughness = 0.0;" : `let coat_geometry_normal = vec3<f32>(dot(lighting.view_x.xyz, input_geometry_normal), dot(lighting.view_y.xyz, input_geometry_normal), dot(lighting.view_z.xyz, input_geometry_normal));
  let coat_dxy = max(abs(dpdx(coat_geometry_normal)), abs(dpdy(coat_geometry_normal)));
  let coat_geometry_roughness = max(max(coat_dxy.x, coat_dxy.y), coat_dxy.z);`}
  let coat_roughness = min(max(coat_source_roughness, 0.0525) + coat_geometry_roughness, 1.0);
  var coat_view = unit_vector(lighting.camera.xyz - input.world);
  if (lighting.camera.w > 0.0) { coat_view = lighting.camera.xyz; }
  let coat_nv = clamp(dot(coat_normal, coat_view), 0.0, 1.0);
  let coat_schlick = exp2((-5.55473 * coat_nv - 6.98316) * coat_nv);
  let coat_fresnel = 0.04 * (1.0 - coat_schlick) + coat_schlick;
  let coat_light = illuminate(vec3<f32>(0.04), input.world, coat_normal, 1.0, coat_roughness, vec3<f32>(0.0)${ambientOcclusion ? ", occlusion" : ""}, vec3<f32>(0.04), 1.0, true, normal${shadowTerminatorStrength > 0 ? ", f3d_shadow_pos" : ""}${useHorizonSpec ? ", f3d_horizon_geo_n" : ""}${usePennerSss ? ", 0.0" : ""});
  // PhysicalLightingModel.finish layers reflected light; NodeMaterial adds
  // emission afterwards. A coating must not dim a self-emitting surface.
  rgb = rgb * (1.0 - coat_factor * coat_fresnel) + coat_light * coat_factor + emission;` : `
  let coat_factor = clearcoat_info.x${mapMask & 32 ? " * clearcoat_texel.r" : ""};
  let coat_roughness = clearcoat_info.y${mapMask & 64 ? " * clearcoat_roughness_texel.g" : ""};
  var coat_view = unit_vector(lighting.camera.xyz - input.world);
  if (lighting.camera.w > 0.0) { coat_view = lighting.camera.xyz; }
  if (coat_factor > 0.0 && dot(coat_normal, coat_normal) > 0.0 && dot(coat_view, coat_view) > 0.0) {
    // KHR_materials_clearcoat simple Fresnel layering, fixed coating IOR 1.5.
    // A white metal is the existing F=1 GGX lobe, including its matching IBL
    // quadrature. Weight it here once; attenuate the entire base, also emission.
    let edge = 1.0 - clamp(abs(dot(coat_normal, coat_view)), 0.0, 1.0);
    let weight = coat_factor * (0.04 + 0.96 * edge * edge * edge * edge * edge);
    let coat_light = illuminate(vec3<f32>(1.0), input.world, coat_normal, 1.0, coat_roughness, vec3<f32>(0.0)${ambientOcclusion ? ", occlusion" : ""}${shadowTerminatorStrength > 0 ? ", f3d_shadow_pos" : ""}${useHorizonSpec ? ", f3d_horizon_geo_n" : ""}${usePennerSss ? ", 0.0" : ""});
    rgb = rgb * (1.0 - weight) + coat_light * weight;
  }`
      : ""
  }`}`
      : "let rgb = rgba.rgb;"
  }
  ${toon || matcap ? alphaDiscardCode + "\n  " : ""}${clippingCapacity ? "if (animation_clipped(input.world)) { discard; }\n  " : ""}${finalExpr}
}`;
  };
  return mrtActive ? `${buildFragmentFn(false)}\n${buildFragmentFn(true)}` : buildFragmentFn(false);
})()}
`;
}
function packLighting(input, output, indirectLights, threeLights, capacity, bulbHighlights, forwardStudio) {
  keys(input, ["cameraPosition", "viewDirection", "lights", ...(threeLights ? ["viewMatrix", "contactSlots"] : []),
    ...(forwardStudio ? ["fixtures", "daylight"] : [])], "lighting");
  const orthographic = input.viewDirection !== undefined;
  if (orthographic && input.cameraPosition !== undefined)
    fail("ANIMATION_RENDER_LIGHT", "Choose cameraPosition or viewDirection, not both");
  const camera = array(
      orthographic ? input.viewDirection : input.cameraPosition,
      3,
      "Camera position/direction",
    ),
    lights = input.lights ?? [];
  if (!Array.isArray(lights) || lights.length > capacity)
    fail("ANIMATION_RENDER_LIMIT", `At most ${capacity === MAX_LIGHTS ? "eight" : capacity} frame lights are supported`);
  output.fill(0);
  output.set(camera, 0);
  output[4] = lights.length;
  // Three six-bit indices fit exactly in one f32.
  // Deferred contact slots and the forward fixture count share this word.
  if (threeLights && !forwardStudio && input.contactSlots !== undefined)
    output[5] = integer(input.contactSlots, 0, 0x3ffff, "Contact light slots");
  if (threeLights && input.viewMatrix !== undefined) {
    // Column-major source matrixWorldInverse -> three row vectors after the lights.
    const v = array(input.viewMatrix, 16, "View matrix");
    for (let r = 0; r < 3; r++) output.set([v[r], v[4 + r], v[8 + r], v[12 + r]], 8 + capacity * 16 + r * 4);
  }
  if (orthographic) {
    const scale = Math.max(...camera.map(Math.abs));
    if (scale === 0) fail("ANIMATION_RENDER_LIGHT", "View direction must be nonzero");
    const length = Math.hypot(camera[0] / scale, camera[1] / scale, camera[2] / scale);
    for (let c = 0; c < 3; c++) output[c] = camera[c] / scale / length;
    output[3] = 1;
  }
  for (let i = 0; i < lights.length; i++) {
    const light = lights[i];
    keys(
      light,
      [
        "type",
        "color",
        "intensity",
        "position",
        "direction",
        "range",
        "innerConeAngle",
        "outerConeAngle",
        "groundColor",
        "decay",
      ],
      "light",
    );
    const type = ["directional", "point", "spot", "ambient", "hemisphere"].indexOf(light.type);
    if (type < 0) fail("ANIMATION_RENDER_LIGHT", "Unknown light type");
    if (type >= 3 && !indirectLights)
      fail("ANIMATION_RENDER_LIGHT", "Enable indirectLights before using ambient/hemisphere lights");
    if (
      (![1, 2].includes(type) && (light.position !== undefined || light.range !== undefined)) ||
      ([1, 3].includes(type) && light.direction !== undefined) ||
      (type !== 2 && (light.innerConeAngle !== undefined || light.outerConeAngle !== undefined)) ||
      (type !== 4 && light.groundColor !== undefined) ||
      (light.decay !== undefined && (!threeLights || (type !== 1 && type !== 2)))
    ) {
      fail("ANIMATION_RENDER_LIGHT", "Light fields do not apply to this type");
    }
    const at = 8 + i * 16,
      rgb = array(light.color ?? [1, 1, 1], 3, "Light color");
    const intensity = finite(light.intensity ?? 1, "Light intensity");
    if (intensity < 0 || rgb.some((v) => v < 0 || v > 1))
      fail("ANIMATION_RENDER_LIGHT", "Invalid light color/intensity");
    for (let c = 0; c < 3; c++) output[at + 4 + c] = rgb[c] * intensity;
    output[at + 7] = type;
    if (type === 1 || type === 2) output.set(array(light.position, 3, "Light position"), at);
    if (threeLights && (type === 1 || type === 2)) {
      const decay = finite(light.decay ?? 2, "Light decay");
      if (decay < 0 || !Number.isFinite(Math.fround(decay))) fail("ANIMATION_RENDER_LIGHT", "Invalid light decay");
      output[at + 14] = decay;
      // r186 punctual lights have no emitter radius. Use the spare cone word
      // for an enhanced-only estimate in world units, capped at 5 cm at 1 m/unit.
      if (bulbHighlights) output[at + 15] = Math.min(0.05, 0.005 * Math.sqrt(intensity));
    }
    if (type === 0 || type === 2 || type === 4) {
      const direction = array(light.direction ?? (type === 4 ? [0, 1, 0] : [0, 0, -1]), 3, "Light direction");
      const scale = Math.max(...direction.map(Math.abs));
      if (scale === 0) fail("ANIMATION_RENDER_LIGHT", "Light direction must be nonzero");
      const length = Math.hypot(direction[0] / scale, direction[1] / scale, direction[2] / scale);
      for (let c = 0; c < 3; c++)
        output[at + (type === 2 ? 8 : 0) + c] = direction[c] / scale / length;
    }
    if (type === 4) {
      const ground = array(light.groundColor ?? [0, 0, 0], 3, "Ground color");
      if (ground.some(v => v < 0 || v > 1))
        fail("ANIMATION_RENDER_LIGHT", "Invalid hemisphere ground color");
      for (let c = 0; c < 3; c++) output[at + 8 + c] = ground[c] * intensity;
    }
    if (light.range !== undefined) {
      const range = finite(light.range, "Light range");
      if (!(Math.fround(range) > 0))
        fail("ANIMATION_RENDER_LIGHT", "Light range must be positive representable f32");
      output[at + 11] = range;
    }
    if (type === 2) {
      const inner = finite(light.innerConeAngle ?? 0, "Inner cone angle"),
        outer = finite(light.outerConeAngle ?? Math.PI / 4, "Outer cone angle");
      if (inner < 0 || (threeLights ? inner > outer : inner >= outer) || outer > Math.PI / 2)
        fail("ANIMATION_RENDER_LIGHT", "Invalid spot cone angles");
      // The negative squared chord is affine in cosine and retains the
      // source ramp even when both cosines would round to 1 in f32.
      if (threeLights && bulbHighlights && outer > 0 && outer <= 0.125) {
        output[at + 12] = -4 * Math.sin(inner / 2) ** 2;
        output[at + 13] = -4 * Math.sin(outer / 2) ** 2;
      } else {
        output[at + 12] = Math.cos(inner);
        output[at + 13] = Math.cos(outer);
      }
    }
  }
  // The forward shader reads finite emitters after the authored lights.
  // Keep light count, cluster masks and shadow indices entirely source-owned.
  if (forwardStudio && input.fixtures !== undefined) {
    if (!Array.isArray(input.fixtures)) fail("ANIMATION_RENDER_LIGHT", "Invalid fixture list");
    const count = integer(input.fixtures.length, 0, Math.min(4, capacity - lights.length), "Fixture count");
    output[5] = count;
    for (let i = 0; i < count; i++) {
      const at = 8 + (lights.length + i) * 16;
      output.set(array(input.fixtures[i], 16, "Fixture"), at);
      if (!(output[at + 3] > 0 && output[at + 7] > 0)) fail("ANIMATION_RENDER_LIGHT", "Invalid fixture size");
    }
  }
  for (const v of output)
    if (!Number.isFinite(v)) fail("ANIMATION_RENDER_VALUE", "Lighting exceeds finite f32");
}
/** Source normalScale: a number (both axes) or an [x, y] pair, e.g. GLTFLoader's
 * (1, -1) for derivative tangent frames. */
function normalScalePair(value) {
  let pair;
  if (typeof value === "number") pair = [value, value];
  else if ((Array.isArray(value) || value instanceof Float32Array || value instanceof Float64Array) && value.length === 2) pair = [value[0], value[1]];
  else fail("ANIMATION_RENDER_VALUE", "Normal scale requires a number or two components");
  for (const v of pair)
    if (typeof v !== "number" || !Number.isFinite(Math.fround(v)))
      fail("ANIMATION_RENDER_VALUE", "Normal scale must be finite f32");
  return pair;
}

function packNormal(world, determinant, output, offset) {
  if (determinant === 0) fail("ANIMATION_RENDER_NORMAL", "Lit world matrix must be invertible");
  // Columns of inverse-transpose: cross(b,c), cross(c,a), cross(a,b) / det.
  // The cross products, division and world matrix are snapshotted before writes.
  for (let column = 0; column < 3; column++) {
    const a = ((column + 1) % 3) * 4,
      b = ((column + 2) % 3) * 4;
    for (let row = 0; row < 3; row++) {
      const u = (row + 1) % 3,
        v = (row + 2) % 3;
      const value = (world[a + u] * world[b + v] - world[a + v] * world[b + u]) / determinant;
      if (!Number.isFinite(Math.fround(value)))
        fail("ANIMATION_RENDER_NORMAL", "Normal transform exceeds f32");
      output[offset + column * 4 + row] = value;
    }
    output[offset + column * 4 + 3] = 0;
  }
}

function uvTransform(value) {
  array(value, 6, "UV transform");
  for (const v of value)
    if (!Number.isFinite(Math.fround(v)))
      fail("ANIMATION_RENDER_VALUE", "UV transform exceeds f32");
  return value;
}
function finite(value, label) {
  if (typeof value !== "number" || !Number.isFinite(value))
    fail("ANIMATION_RENDER_VALUE", `${label} must be finite`);
  return value;
}
function integer(value, min, max, label) {
  if (!Number.isSafeInteger(value) || value < min || value > max)
    fail("ANIMATION_RENDER_RANGE", `Invalid ${label}`);
  return value;
}
function arrayStorage(value, length, label) {
  if ((!Array.isArray(value) && !ArrayBuffer.isView(value)) || value.length !== length)
    fail("ANIMATION_RENDER_SHAPE", `Invalid ${label} shape`);
  if (ArrayBuffer.isView(value)) {
    if (!(value.buffer instanceof ArrayBuffer) || value.buffer.resizable)
      fail("ANIMATION_RENDER_STORAGE", `${label} must have fixed unshared storage`);
    try {
      new Uint8Array(value.buffer, 0, 0);
    } catch {
      fail("ANIMATION_RENDER_STORAGE", `${label} is detached`);
    }
  }
}
function array(value, length, label) {
  arrayStorage(value, length, label);
  for (let i = 0; i < length; i++) finite(value[i], label);
  return value;
}
function validateViewport(value) {
  array(value, 6, "Viewport");
  if (value[0] < 0 || value[1] < 0 || value[2] < 0 || value[3] < 0 ||
      value[4] < 0 || value[5] > 1 || value[4] > value[5])
    fail("ANIMATION_RENDER_RANGE", "Invalid viewport");
}
function color(value, signed = false) {
  array(value, 4, "Linear RGBA color");
  for (let i = 0; i < 4; i++)
    if (value[i] < 0 && (!signed || i === 3) || !Number.isFinite(Math.fround(value[i])))
      fail("ANIMATION_RENDER_VALUE", "Color must be finite f32 with nonnegative alpha and admitted RGB sign");
  if (value[3] > 1) fail("ANIMATION_RENDER_VALUE", "Alpha must be in [0,1]");
  return value;
}
function specularColor(value) {
  array(value, 3, "Linear specular color");
  if (value.some((v) => v < 0 || !Number.isFinite(Math.fround(v))))
    fail("ANIMATION_RENDER_VALUE", "Specular color must be nonnegative finite f32");
  return value;
}
function physicalSpecular(input, defaults = PHYSICAL_SPECULAR_DEFAULT) {
  const color = specularColor(input.specularColor === undefined ? defaults.slice(0, 3) : input.specularColor);
  const ior = finite(input.ior === undefined ? defaults[4] : input.ior, "IOR");
  const intensity = finite(input.specularIntensity === undefined ? defaults[5] : input.specularIntensity, "Specular intensity");
  if (ior <= 0 || intensity < 0 || !Number.isFinite(Math.fround(ior)) || !Number.isFinite(Math.fround(intensity)))
    fail("ANIMATION_RENDER_VALUE", "IOR must be positive finite f32 and specular intensity nonnegative finite f32");
  const enabled = defaults[6] || ["ior", "specularIntensity", "specularColor"].some(key => input[key] !== undefined) ||
    input.specularIntensityTexture != null || input.specularColorTexture != null;
  return Float64Array.from([...color, 0, ior, intensity, Number(enabled), 0]);
}
function phongShininess(value) {
  if (finite(value, "Shininess") < 0 || !Number.isFinite(Math.fround(value)))
    fail("ANIMATION_RENDER_VALUE", "Shininess must be nonnegative finite f32");
  // r186 WebGLMaterials clamps here to prevent the undefined pow(0, 0).
  return Math.max(value, 1e-4);
}
function keys(object, allowed, label, receiverMasks = null) {
  if (!object || typeof object !== "object" || Array.isArray(object))
    fail("ANIMATION_RENDER_OPTIONS", `Invalid ${label}`);
  const isSet = allowed instanceof Set;
  for (const key of Object.keys(object))
    if ((isSet ? !allowed.has(key) : !allowed.includes(key)) &&
        !(receiverMasks && (key === "receiveShadow" || key === "receiveEnvironment")))
      fail("ANIMATION_RENDER_OPTIONS", `Unsupported ${label} field: ${key}`);
}

// A few hundred detailed parts can cost more vertex work than thousands
// of boxes. Use the staged draw count, including any range or group cut.
function trimInstanceEnds(instances, count) {
  return instances > 512 || (instances >= 64 && instances * count >= 131_072);
}

// A translated stock GL vertex shader rounds after both matrix products.
// Read its actual packed f32 values and bound error before cancellation.
function programInstanceRange(record, input, geometry, count) {
  if (!geometry.programInstances || record.points || record.provoking || record.topology!=='triangles' ||
      count>geometry.instanceCapacity) return null;
  const matrix = name => {
    const u=record.reflection.uniforms.find(field=>field.name===name && field.blockName===undefined)?.node;
    return u?.k==='mat' && u.c===4 && u.r===4 && u.colStride===16 ?
      new Float32Array(input.programUniforms.buffer,input.programUniforms.byteOffset+u.offset,16) : null;
  };
  const p=matrix('projectionMatrix'), v=matrix('modelViewMatrix');
  if (!p || !v) return null;
  const clip=new Float64Array(16);
  let error=0;
  for (let col=0;col<16;col+=4) {
    for (let r=0;r<4;r++) {
      let size=0;
      for (let j=0;j<4;j++) {
        const term=p[j*4+r]*v[col+j];
        size+=Math.abs(term);
        clip[col+r]+=term;
      }
      error=Math.max(error,size);
    }
    clip[col+2]=(clip[col+2]+clip[col+3])*0.5;
  }
  return error<1e12 ? geometry.programInstances(clip,count,4e-6*error) : null;
}

const CORE_DRAW_KEYS = new Set([
  "mesh", "source", "worldMatrix", "motionClip", "baseColor", "first", "count",
  "uvTransform", "mapTransforms", "normalScale", "occlusionStrength", "metallicFactor",
  "roughnessFactor", "emissiveFactor", "specularColor", "ior", "specularIntensity",
  "shininess", "alphaCutoff", "hashedAlphaFrame", "sssParams", "clippingPlanes",
  "clipIntersection", "blendConstant", "stencilReference", "flipShadowSide", "trimInstances",
]);
const RENDER_FRAME_KEYS = new Set([
  "colorView", "colorViews", "depthSlice", "depthView", "resolveTarget", "resolveTargets",
  "viewProjection", "draws", "receiverPlanes", "loadOp", "loadOps", "storeOp", "depthLoadOp", "depthStoreOp",
  "clearColor", "clearColors", "clearDepth",
  "stencilLoadOp", "stencilStoreOp", "clearStencil", "clearStencilMask",
  "clearAttachmentsBeforeScissor", "viewport", "drawViewports", "drawViewProjections", "scissor", "lighting", "shadow", "hizCull",
  "environment", "fog", "aerialPerspective", "mipLodBias", "renderBundles", "clippingPlanes", "occlusion", "timestamp", "operations",
]);
/** A private 16-byte clearcoat material snapshot. No GPU work or source ownership.
 * Scalar normal scales remain supported; a pair controls tangent X/Y separately.
 * The renderer supplies its error factory so existing public error codes survive.
 */
const ANIMATION_CLEARCOAT_FIELDS = Object.freeze([
  'clearcoatFactor', 'clearcoatRoughnessFactor', 'clearcoatNormalScale',
]);
const reject = (code, message) => {
  throw Object.assign(new Error(`${code}: ${message}`), {code});
};
export function snapshotAnimationClearcoat(input, normalMapped, previous, fail = reject) {
  const options = message => fail('ANIMATION_RENDER_OPTIONS', message);
  const value = message => fail('ANIMATION_RENDER_VALUE', message);
  if (!input || typeof input !== 'object' || Array.isArray(input))
    options('Expected clearcoat parameters');
  const descriptors = Object.getOwnPropertyDescriptors(input), fields = {};
  for (const key of Reflect.ownKeys(descriptors)) {
    if (!ANIMATION_CLEARCOAT_FIELDS.includes(key)) options('Unknown clearcoat parameter');
    const descriptor = descriptors[key];
    if (!Object.hasOwn(descriptor, 'value')) options('Clearcoat parameters must be ordinary data properties');
    fields[key] = descriptor.value;
  }
  const number = n => {
    if (typeof n !== 'number' || !Number.isFinite(Math.fround(n)))
      value('Clearcoat parameters must be finite f32 numbers');
    return n;
  };
  const result = new Float32Array(previous ?? [0, 0, 1, 1]);
  for (const [i, key] of ANIMATION_CLEARCOAT_FIELDS.slice(0, 2).entries()) {
    if (fields[key] === undefined) continue;
    const n = number(fields[key]);
    if (n < 0 || n > 1) value('Clearcoat factors must be in [0,1]');
    result[i] = n;
  }
  const scale = fields.clearcoatNormalScale;
  if (scale !== undefined) {
    if (!normalMapped) options('Clearcoat normal scale requires its normal map');
    if (typeof scale === 'number') result[2] = result[3] = number(scale);
    else {
      if ((!Array.isArray(scale) && !(scale instanceof Float32Array) && !(scale instanceof Float64Array)) || scale.length !== 2)
        value('Clearcoat normal scale requires a number or two components');
      if (ArrayBuffer.isView(scale) && (!(scale.buffer instanceof ArrayBuffer) || scale.buffer.resizable))
        options('Clearcoat normal scale requires fixed unshared storage');
      for (let i = 0; i < 2; i++) {
        const descriptor = Object.getOwnPropertyDescriptor(scale, String(i));
        if (!descriptor || !Object.hasOwn(descriptor, 'value'))
          options('Clearcoat normal components must be ordinary data properties');
        result[2 + i] = number(descriptor.value);
      }
    }
  }
  return result;
}

function scoped(device, operation) {
  let value, error, depth = 0;
  const reports = [];
  try {
    device.pushErrorScope("validation"); depth++;
    device.pushErrorScope("out-of-memory"); depth++;
    value = operation();
  } catch (caught) {
    error = caught;
    reports.push(Promise.reject(caught));
  } finally {
    // Close only the scopes this call opened, before yielding the shared device.
    while (depth-- > 0) {
      try { reports.push(Promise.resolve(device.popErrorScope())); }
      catch (caught) { reports.push(Promise.reject(caught)); }
    }
  }
  // A GPUError is a fulfilled scope result. Reject it on arrival so a stalled
  // sibling cannot mask a known failure. Success still requires every report.
  const errors = Promise.all(reports.map(report => report.then(reported => {
    if (reported) fail("ANIMATION_RENDER_DEVICE", reported.message || "WebGPU operation failed");
  }))).then(() => {});
  return { value, error, errors };
}
function deformerShape(gpu, device) {
  const geometry = bufferGeometrySnapshot(gpu, device);
  if (geometry) return geometry;
  if (
    !gpu ||
    !gpu.vertexBuffer ||
    !Number.isSafeInteger(gpu.vertexCount) ||
    gpu.vertexCount < 1 ||
    gpu.vertexLayout?.arrayStride !== 40 ||
    gpu.vertexLayout?.stepMode !== "vertex" ||
    !gpu.vertexLayout.attributes?.some(
      (a) => a.shaderLocation === 0 && a.offset === 0 && a.format === "float32x3",
    ) ||
    typeof gpu.whenIdle !== "function"
  )
    fail("ANIMATION_RENDER_GEOMETRY", "Expected an animation GPU deformer");
  if (gpu.disposed || gpu.failed)
    fail("ANIMATION_RENDER_GEOMETRY", "GPU deformer is disposed or failed");
}

/** Create reusable unlit render pipelines; never initializes browser services. */
export async function createGpuAnimationRenderer(
  device,
  {
    format = "rgba8unorm",
    colorFormats = format === null ? [] : [format],
    depthFormat = "depth24plus",
    sampleCount = 1,
    shadows = false,
    shadowMode = "standard",
    environment = false,
    fog = false,
    clipping = false,
    maxClippingPlanes = 8,
    textureTransforms = false,
    alphaMaps = false,
    alphaTextureComponent = "g",
    indirectLights = false,
    threeLights = false,
    drawLightReceivers = false,
    instancing = false,
    renderBundles = false,
    deferDrawArena = false,
    fixedMaterials = [],
    shadowPalette,
    casterLayouts,
    preparedPrograms = [],
    maxRenderBundles = 4,
    maxDraws = 1024,
    maxMeshes = 1024,
    maxBytes: byteLimit,
    label = "f3d-animation-draw",
    outputTransfer = "linear",
    glRows = false,
    visualQuality = null,
    mrtGbuffer = null,
    createUniformPageAllocator,
  } = {},
) {
  const maxBytes = byteLimit === undefined ? 64 * 1024 * 1024 : byteLimit;
  if (mrtGbuffer !== null) {
    if (!mrtGbuffer || typeof mrtGbuffer !== "object" || Array.isArray(mrtGbuffer) ||
        !["core", "extended"].includes(mrtGbuffer.mode) || typeof mrtGbuffer.deferredIndirect !== "boolean")
      fail("ANIMATION_RENDER_OPTIONS", "Invalid Thin-MRT G-buffer options");
    const minTargets = mrtGbuffer.mode === "extended" ? 6 : 5;
    if (!Array.isArray(colorFormats) || colorFormats.length < minTargets)
      fail("ANIMATION_RENDER_OPTIONS", `Thin-MRT ${mrtGbuffer.mode} requires at least ${minTargets} color attachments`);
    mrtGbuffer = {...mrtGbuffer, contactPairs: colorFormats[4] === "rg16float" && sampleCount === 1,
      objectDepth: colorFormats[3] === "rgba16float" && sampleCount === 1};
  }
  // 'srgb': shaders apply the sRGB OETF and write a non-sRGB 8-bit attachment,
  // so blending operates on encoded values (the WebGL default-framebuffer model).
  if (!["linear", "srgb"].includes(outputTransfer) ||
      (outputTransfer === "srgb" && !["rgba8unorm", "bgra8unorm"].includes(format)))
    fail("ANIMATION_RENDER_OPTIONS", "sRGB output transfer requires a non-sRGB 8-bit color attachment");
  const srgbOutput = outputTransfer === "srgb";
  if (typeof glRows !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "glRows must be a boolean");
  if (shadowMode !== "standard" && shadowMode !== "csm3" && shadowMode !== "spots")
    fail("ANIMATION_RENDER_OPTIONS", `Unsupported shadowMode: ${shadowMode}`);
  if (shadowMode !== "standard" && (!shadows || !threeLights))
    fail("ANIMATION_RENDER_OPTIONS", "Layered shadowMode requires shadows and threeLights");
  const csm3ShadowMode = shadows && shadowMode === "csm3";
  const spotShadowMode = shadows && shadowMode === "spots";
  // The Three.js light profile appends the camera view rotation (three vec4
  // rows: view_x/y/z = rows of matrixWorldInverse) used by view-space
  // shading models such as MeshNormalMaterial. Other profiles keep 544 bytes.
  const clusters = threeLights ? visualQuality?.clusters : null;
  const surfaceLight = threeLights ? visualQuality?.surfaceLight : null;
  // Fixed receiver variants share a single light packet. Forward Studio and
  // layered spot shadows change the packet itself when a map is absent.
  const mixedLighting = drawLightReceivers && threeLights && (shadows || environment) &&
    !visualQuality?.forwardStudio && !surfaceLight && !spotShadowMode;
  // Internal ablation only. Ordinary builds keep the existing color trim.
  const trialInstanceGaps = visualQuality?.trialInstanceGaps === true && format !== null && !mrtGbuffer;
  let surfaceEntries = [];
  const lightCapacity = clusters?.FORWARD_LIGHTS ?? MAX_LIGHTS;
  const lightBytes = LIGHT_BYTES + (lightCapacity - MAX_LIGHTS) * 64 + (threeLights ? 48 : 0);
  const shadowHeaderBytes = csm3ShadowMode
    ? CSM3_SHADOW_UNIFORM_BYTES
    : spotShadowMode ? 3 * SHADOW_UNIFORM_BYTES
    : SHADOW_UNIFORM_BYTES + (threeLights ? SUN_SHADOW_EXTRA_BYTES : 0);
  if (
    !device?.queue ||
    !device.limits ||
    typeof device.createRenderPipelineAsync !== "function" ||
    typeof device.lost?.then !== "function"
  )
    fail("ANIMATION_RENDER_DEVICE", "Lend a live WebGPU device");
  const colorTarget = createAnimationColorTargetProfile(device, {format, sampleCount},
    message => fail("ANIMATION_RENDER_OPTIONS", message));
  if (!Array.isArray(colorFormats) || (format === null ? colorFormats.length !== 0 : colorFormats[0] !== format))
    fail("ANIMATION_RENDER_OPTIONS", "Color attachment formats must retain the primary format");
  colorFormats = colorFormats.length > 1 ? inspectGpuRenderTargetColors(device, colorFormats) : Object.freeze(colorFormats.slice());
  const colorTargets = colorFormats.map((attachmentFormat, index) => index === 0 ? colorTarget
    : createAnimationColorTargetProfile(device, {format: attachmentFormat, sampleCount},
      message => fail("ANIMATION_RENDER_OPTIONS", message)));
  if (
    ![null, "depth24plus", "depth32float", "depth16unorm", "depth24plus-stencil8", "depth32float-stencil8"].includes(depthFormat) ||
    typeof label !== "string"
  )
    fail("ANIMATION_RENDER_OPTIONS", "Unsupported attachment configuration");
  const stencilAttachment = hasAnimationStencil(depthFormat);
  if (depthFormat === "depth32float-stencil8" && !device.features?.has("depth32float-stencil8"))
    fail("ANIMATION_RENDER_OPTIONS", "depth32float-stencil8 requires its device feature");
  if (format === null && depthFormat === null)
    fail("ANIMATION_RENDER_OPTIONS", "Depth-only rendering requires a depth format");
  if (typeof shadows !== "boolean" || (shadows && format === null))
    fail("ANIMATION_RENDER_OPTIONS", "Shadows require a color renderer");
  if (typeof environment !== "boolean" || (environment && format === null))
    fail("ANIMATION_RENDER_OPTIONS", "Environment lighting requires a color renderer");
  if (typeof fog !== "boolean" || (fog && format === null))
    fail("ANIMATION_RENDER_OPTIONS", "Fog requires a color renderer and a boolean option");
  if (typeof indirectLights !== "boolean" || (indirectLights && format === null))
    fail("ANIMATION_RENDER_OPTIONS", "Indirect lights require a color renderer");
  if (typeof threeLights !== "boolean" || (threeLights && format === null))
    fail("ANIMATION_RENDER_OPTIONS", "Three light falloff requires a color renderer");
  if (typeof instancing !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "instancing must be boolean");
  if (typeof renderBundles !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "renderBundles must be boolean");
  if (typeof deferDrawArena !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "deferDrawArena must be boolean");
  integer(maxRenderBundles, 1, 64, "render bundle capacity");
  if (renderBundles && typeof device.createRenderBundleEncoder !== "function")
    fail("ANIMATION_RENDER_DEVICE", "Render bundles require a WebGPU bundle encoder");
  integer(maxDraws, 1, 65536, "draw capacity");
  integer(maxMeshes, 1, 65536, "mesh capacity");
  integer(maxBytes, 1, Number.MAX_SAFE_INTEGER, "byte budget");
  if (typeof clipping !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "clipping must be boolean");
  const clippingBytes = animationClippingBytes(maxClippingPlanes);
  if (typeof textureTransforms !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "textureTransforms must be boolean");
  if (typeof alphaMaps !== "boolean")
    fail("ANIMATION_RENDER_OPTIONS", "alphaMaps must be boolean");
  if (alphaTextureComponent !== "g" && alphaTextureComponent !== "r")
    fail("ANIMATION_RENDER_OPTIONS", "alphaTextureComponent must be g or r");
  const uvSlots = threeLights ? 13 : alphaMaps ? 9 : 8;
  const uvOffset = UNIFORM_BYTES + (clipping ? clippingBytes : 0);
  const physicalOffset = uvOffset + (textureTransforms ? animationUvBytes(uvSlots) : 0);
  // An unmapped draw still owns its entire row. Restore every slot when
  // reusing space occupied by a previous draw with authored transforms.
  const identityMaps = textureTransforms ? new Float32Array(uvSlots * 8) : null;
  if (identityMaps) {
    const empty = snapshotAnimationMapTransforms(undefined, [], 0, 0, uvSlots);
    packAnimationMapTransforms(empty, empty, UV_IDENTITY, identityMaps, 0);
  }
  const motionOffset = physicalOffset + (threeLights ? PHYSICAL_SPECULAR_BYTES : 0);
  const pennerSssEnabled = visualQuality?.pennerSss === true && format !== null &&
    typeof device.createTexture === "function" && typeof device.createSampler === "function" &&
    typeof device.queue?.writeTexture === "function";
  const sssOffset = motionOffset + (mrtGbuffer ? 128 : 0);
  const packetBytes = sssOffset + (pennerSssEnabled ? 48 : 0);
  const limits = device.limits;
  const limit = (name, needed) => {
    if (!Number.isSafeInteger(limits[name]) || limits[name] < needed)
      fail("ANIMATION_RENDER_LIMIT", `Insufficient ${name}`);
  };
  const alignment = integer(limits.minUniformBufferOffsetAlignment, 4, 65536, "uniform alignment");
  if ((alignment & (alignment - 1)) !== 0)
    fail("ANIMATION_RENDER_LIMIT", "Uniform alignment must be a power of two");
  if ((alignment & (alignment - 1)) !== 0)
    fail("ANIMATION_RENDER_LIMIT", "Uniform alignment must be a power of two");
  const stride = Math.ceil(packetBytes / alignment) * alignment,
    arenaBytes = stride * maxDraws;
  if (createUniformPageAllocator && arenaBytes > 0xfffffffc)
    fail("ANIMATION_RENDER_LIMIT", "Draw arena exceeds the uniform allocator page capacity");
  limit("maxBufferSize", arenaBytes);
  limit("maxUniformBufferBindingSize", packetBytes);
  limit("maxDynamicUniformBuffersPerPipelineLayout", 1);
  limit("maxBindGroups", 1);
  if (clipping) limit("maxInterStageShaderVariables", 3);
  limit("maxUniformBuffersPerShaderStage", 1 + Number(fog));
  if (fog) {
    limit("maxBindingsPerBindGroup", 2);
    // Location 14 does not overlap any authored UV, tangent or instance index.
    limit("maxInterStageShaderVariables", 15);
  }
  limit("maxVertexBuffers", 1);
  limit("maxVertexAttributes", 1);
  limit("maxVertexBufferArrayStride", 40);
  if (arenaBytes > maxBytes) fail("ANIMATION_RENDER_LIMIT", "Uniform arena exceeds byte budget");
  // An explicit cap can already be spoken for by meshes added later.
  // Preserve the original allocation in that case by sharing the cascade
  // payload with an 8x8 table instead of reserving another 384 bytes.
  const tileLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxUniformBufferBindingSize, limits.maxBufferSize);
  const tileSize = byteLimit !== undefined || tileLimit < TILED_SHADOW_BYTES ||
    maxBytes < arenaBytes + lightBytes + TILED_SHADOW_BYTES ? 128 : 64;
  const shadowTiles = shadows && threeLights && shadowMode === "standard" && visualQuality?.forwardStudio &&
    typeof device.createComputePipeline === "function" && limits.maxComputeInvocationsPerWorkgroup >= 256 &&
    limits.maxComputeWorkgroupSizeX >= 16 && limits.maxComputeWorkgroupSizeY >= 16 &&
    limits.maxComputeWorkgroupStorageSize >= 4096 && tileLimit >= shadowHeaderBytes
      ? createShadowTiles(device, tileSize) : null;
  const shadowBytes = shadowTiles && tileSize === 64 ? TILED_SHADOW_BYTES : shadowHeaderBytes;
  const effectiveVisualQuality = visualQuality ?
    {...visualQuality, pennerSss:pennerSssEnabled, shadowTiles:shadowTiles ? tileSize : 0} : null;
  if (instancing) {
    limit("maxStorageBuffersPerShaderStage", 1);
    if (limits.maxStorageBuffersInVertexStage !== undefined) limit("maxStorageBuffersInVertexStage", 1);
    if (limits.maxStorageBuffersInFragmentStage !== undefined) limit("maxStorageBuffersInFragmentStage", 1);
    limit("maxStorageBufferBindingSize", arenaBytes);
    limit("maxInterStageShaderVariables", 11);
  }
  const rasterStates = new Map(), rasterIds = new Map();
  const commands = [];
  const receiverMasks = mixedLighting ? new Uint8Array(maxDraws) : null;
  let staged, drawArenaReady;
  const records = new Set(),
    owned = new WeakMap(),
    buffers = new Map(),
    pipelines = new Map(),
    pipelineChoices = new Map(),
    shaderSources = new Map();
  let allocatedBytes = 0,
    pendingMeshes = 0,
    disposed = false,
    terminal = null,
    busy = false;
  let drawCallCount = 0, bundleCache = null, fixedUniformAllocator = null, fixedUniformPlan = null;
  let releaseDeviceLoss = null;
  let version = 0,
    drawCount = 0,
    completion = Promise.resolve(),
    uniformBuffer,
    bindGroup,
    uniformLayout,
    instanceUniformLayout,
    instanceBindGroup,
    lightBuffer,
    lightingLayouts,
    lightGroup,
    lightingReady, clusterGrid;
  const lightWords = new Float32Array(lightBytes / 4),
    shadowWords = new Float32Array(shadowHeaderBytes / 4);
  let shadowBuffer, shadowGroup, shadowView, shadowSampler;
  let fogReceiver, fogBuffer, fogCode = "";
  const fogLayoutEntries = () => fog ? [{binding: 1, visibility: VERTEX_STAGE | FRAGMENT_STAGE,
    buffer: {type: "uniform", minBindingSize: fogReceiver.FOG_UNIFORM_BYTES}}] : [];
  const fogBindingEntries = () => fog ? [{binding: 1,
    resource: {buffer: fogBuffer, size: fogReceiver.FOG_UNIFORM_BYTES}}] : [];
  const pennerLut = pennerSssEnabled ? getOrCreatePennerSssLut(device, visualQuality?.presetName ?? "studio") : null;
  const pennerSssLayoutEntries = () => pennerLut ? [
    {binding: 7, visibility: FRAGMENT_STAGE, texture: {sampleType: "float", viewDimension: "2d", multisampled: false}},
    {binding: 8, visibility: FRAGMENT_STAGE, sampler: {type: "filtering"}},
  ] : [];
  const pennerSssBindingEntries = () => pennerLut ? [
    {binding: 7, resource: pennerLut.view},
    {binding: 8, resource: pennerLut.sampler},
  ] : [];
  const aerialBlendEnabled = visualQuality?.aerialPerspective === true && mrtGbuffer !== null && format !== null;
  const AERIAL_BLEND_BYTES = 48;
  let aerialBuffer = null, aerialFallback3d = null, aerialFallback3dView = null,
    aerialFallbackScale = null, aerialFallbackScaleView = null, aerialFallbackSampler = null;
  let aerialGroupCache = null, aerialInstanceGroupCache = null;
  const aerialWords = aerialBlendEnabled ? new Float32Array(AERIAL_BLEND_BYTES / 4) : null;
  const aerialLayoutEntries = () => aerialBlendEnabled ? [
    {binding: 2, visibility: FRAGMENT_STAGE, buffer: {type: "uniform", minBindingSize: AERIAL_BLEND_BYTES}},
    {binding: 3, visibility: FRAGMENT_STAGE, texture: {sampleType: "float", viewDimension: "3d", multisampled: false}},
    {binding: 4, visibility: FRAGMENT_STAGE, texture: {sampleType: "float", viewDimension: "2d", multisampled: false}},
    {binding: 5, visibility: FRAGMENT_STAGE, sampler: {type: "filtering"}},
    {binding: 6, visibility: FRAGMENT_STAGE, texture: {sampleType: "float", viewDimension: "3d", multisampled: false}},
  ] : [];
  const aerialBindingEntries = (
    view = aerialFallback3dView,
    scaleView = aerialFallbackScaleView,
    sampler = aerialFallbackSampler,
    froxelView = aerialFallback3dView,
  ) =>
    aerialBlendEnabled ? [
      {binding: 2, resource: {buffer: aerialBuffer, size: AERIAL_BLEND_BYTES}},
      {binding: 3, resource: view},
      {binding: 4, resource: scaleView},
      {binding: 5, resource: sampler},
      {binding: 6, resource: froxelView ?? aerialFallback3dView},
    ] : [];
  let environmentReceiver,
    environmentBytes = 0,
    environmentWords,
    environmentBuffer;
  // Only the latest bindings for each of the two environment variants survive.
  // Switching maps cannot accumulate an unbounded cache of borrowed textures.
  const environmentGroups = new Map();
  const variants = new Map(),
    textureLayouts = new Map(), geometryLayouts = new Map(), geometryLayoutIds = new Map();
  // A single palette can predict both vertex-color settings. Charge each
  // to the layout budget only when an actual registration matches it.
  const predictedLayouts = new Map();
  function geometryVariant(geometry, colors, instances = null, predict = false) {
    const key = geometry.signature + ":colors=" + colors + ":instances=" + (instances?.signature ?? "none");
    if (!geometryLayoutIds.has(key)) {
      if (predict && predictedLayouts.has(key)) return "~" + predictedLayouts.get(key);
      if (geometryLayoutIds.size >= maxMeshes)
        fail("ANIMATION_RENDER_LIMIT", "Mutable geometry layout capacity exceeded");
      if (predict) predictedLayouts.set(key, "palette" + predictedLayouts.size);
      const id = predictedLayouts.get(key) ?? String(geometryLayoutIds.size);
      if (!predict) geometryLayoutIds.set(key, id);
      geometryLayouts.set(id, {layouts: instances ? [...geometry.layouts, ...instances.layouts] : geometry.layouts,
        channels: {...geometry.channels, ...instances?.channels, colorSize: colors ? geometry.channels.colorSize : 0}});
      return "~" + id;
    }
    return "~" + geometryLayoutIds.get(key);
  }
  // Only validated, immutable streams enter these caches. Retain one CPU byte
  // view per unique GPU buffer for collision-safe equality, bounded by maxBytes.
  // Pending registrations own private allocations until all error scopes settle.
  const sharedBuffers = instancing ? new Map() : null,
    sharedGroups = instancing ? new Map() : null;
  const textureIds = instancing ? new WeakMap() : null;
  let nextTextureId = 0;
  function bufferPlan(values, usage) {
    if (!values) return null;
    const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
    let hash = 2166136261;
    for (const byte of bytes) hash = Math.imul(hash ^ byte, 16777619) >>> 0;
    const plan = { key: `${usage}/${bytes.length}/${hash}`, bytes, usage };
    plan.existing = findBuffer(plan);
    return plan;
  }
  function findBuffer(plan) {
    return sharedBuffers
      .get(plan.key)
      ?.find(
        (entry) =>
          entry.refs > 0 &&
          buffers.has(entry.buffer) &&
          entry.bytes.every((byte, i) => byte === plan.bytes[i]),
      );
  }
  function acquireBuffer(plan, name) {
    if (!plan) return null;
    const existing = findBuffer(plan);
    if (existing) {
      existing.refs++;
      return existing;
    }
    if (allocatedBytes + plan.bytes.length > maxBytes)
      fail("ANIMATION_RENDER_LIMIT", "Shared material buffers exceed byte budget");
    const buffer = remember(
      device.createBuffer({
        label: `${label}/${name}`,
        size: plan.bytes.length,
        usage: plan.usage,
        mappedAtCreation: true,
      }),
      plan.bytes.length,
    );
    try {
      new Uint8Array(buffer.getMappedRange()).set(plan.bytes);
      buffer.unmap();
      return { key: plan.key, bytes: plan.bytes, buffer, refs: 1, published: false };
    } catch (error) {
      forget(buffer);
      throw error;
    }
  }
  function releaseBuffer(entry) {
    if (!entry || entry.refs === 0) return;
    if (--entry.refs) return;
    forget(entry.buffer);
    if (entry.published) {
      const bucket = sharedBuffers.get(entry.key);
      if (bucket) {
        const at = bucket.indexOf(entry);
        if (at >= 0) bucket.splice(at, 1);
        if (!bucket.length) sharedBuffers.delete(entry.key);
      }
    }
    entry.bytes = null;
  }
  function publishBuffer(entry) {
    if (!entry || entry.published) return entry;
    // A concurrently admitted stream may have completed first. Merge now, never
    // lending another registration an unvalidated buffer or failed allocation.
    const existing = findBuffer(entry);
    if (existing) {
      existing.refs++;
      releaseBuffer(entry);
      return existing;
    }
    let bucket = sharedBuffers.get(entry.key);
    if (!bucket) sharedBuffers.set(entry.key, (bucket = []));
    bucket.push(entry);
    entry.published = true;
    return entry;
  }
  function groupKey(textures) {
    const id = (object) => {
      if (!textureIds.has(object)) textureIds.set(object, ++nextTextureId);
      return textureIds.get(object);
    };
    return textures.map((t) => (t ? `${id(t.view)}:${id(t.sampler)}` : "-")).join("/");
  }
  function releaseGroup(entry) {
    if (entry && entry.refs > 0 && --entry.refs === 0) {
      forget(entry.coatBuffer);
      if (sharedGroups.get(entry.key) === entry) sharedGroups.delete(entry.key);
    }
  }
  function publishGroup(entry) {
    if (!entry || sharedGroups.get(entry.key) === entry) return entry;
    const existing = sharedGroups.get(entry.key);
    if (existing) {
      existing.refs++;
      releaseGroup(entry);
      return existing;
    }
    sharedGroups.set(entry.key, entry);
    return entry;
  }
  function remember(buffer, bytes) {
    buffers.set(buffer, bytes);
    allocatedBytes += bytes;
    // Optional reflection data must yield to new scene resources.
    if (surfaceLight?.cacheBytes && allocatedBytes + surfaceLight.cacheBytes > maxBytes)
      surfaceLight.dropCache();
    return buffer;
  }
  function forget(buffer) {
    if (buffers.has(buffer)) {
      allocatedBytes -= buffers.get(buffer);
      buffers.delete(buffer);
      buffer.destroy();
    }
  }
  function release() {
    // Scene/target rebuilds may retire this owner while its borrowed device
    // remains healthy. Do not retain its CPU arenas until GPUDevice.lost.
    releaseDeviceLoss?.(); releaseDeviceLoss = null;
    bundleCache?.dispose();
    programs?.dispose();
    nodePrograms?.dispose();
    surfaceLight?.dropCache?.();
    const previousAllocator = fixedUniformAllocator; fixedUniformAllocator = null;
    fixedUniformPlan = null;
    previousAllocator?.dispose();
    for (const buffer of buffers.keys()) forget(buffer);
    if (sharedBuffers)
      for (const bucket of sharedBuffers.values())
        for (const entry of bucket) {
          entry.bytes = null;
          entry.refs = 0;
        }
    shadowGroup = shadowView = shadowSampler = null;
    instanceBindGroup = instanceUniformLayout = null;
    staged = uniformBuffer = bindGroup = null;
    aerialGroupCache = aerialInstanceGroupCache = null;
    aerialFallback3d?.destroy?.(); aerialFallback3d = null; aerialFallback3dView = null;
    aerialFallbackScale?.destroy?.(); aerialFallbackScale = null; aerialFallbackScaleView = null;
    aerialFallbackSampler = null;
    environmentGroups.clear();
    rasterStates.clear(); rasterIds.clear();
    for (const choices of pipelineChoices.values()) choices.length = 0;
    pipelineChoices.clear(); pipelines.clear(); variants.clear(); shaderSources.clear();
    sharedBuffers?.clear();
    sharedGroups?.clear();
    clearPipelines?.clear(); clearUniform = null;
  }
  let rejectLost;
  const lost = new Promise((_, reject) => { rejectLost = reject; });
  const stopForLoss = error => {
    terminal ??= error;
    try { release(); } finally { rejectLost(terminal); }
  };
  releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
    info => stopForLoss(new AnimationRenderError("ANIMATION_RENDER_LOST", info?.message || "WebGPU device lost")),
    stopForLoss);
  lost.catch(() => {});
  // Cancelling a host wait must not settle the native submission completion.
  // Keep `lost` for fence/error tracking and use `stopped` at publication waits.
  let rejectDisposed;
  const stopped = Promise.race([lost, new Promise((_, reject) => { rejectDisposed = reject; })]);
  stopped.catch(() => {});
  // Compiled source programs (ShaderMaterial) share this renderer's passes/order.
  const programs = createProgramMeshes({device, format, colorFormats, depthFormat, sampleCount, maxDraws, label, fail, scoped, lost,
    initialDraws: deferDrawArena ? 1 : maxDraws,
    createUniformPageAllocator, preparedPrograms, prepareFixedLayout: fixedMaterials.length ? prepareFixedLayout : null});
  // Native Three node builders provide WGSL and bind-group layouts directly.
  // Keep their group order/uniform arenas separate from ESSL-reflected programs.
  let nodePrograms = null, nodeDraws = maxDraws;
  async function prepareNodeDraws(count) {
    live();
    integer(count, 1, maxDraws, "Native draw reservation");
    if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot reserve uniforms during submission");
    if (nodePrograms) await nodePrograms.reserveDraws(count);
    else nodeDraws = count;
  }
  /** One full-target triangle clears selected aspects; an optional rectangle
   * limits its coverage and a stencil mask preserves unselected bits. */
  let clearPipelines = null, clearUniform = null;
  function scissorClear(pass, rectangle, {colors, depth, stencil, stencilMask = 0xff}) {
    clearPipelines ??= new Map();
    const mask = stencil !== null ? stencilMask : 0;
    const key = `${colors !== null}|${depth !== null}|${mask}`, slots = Math.max(1, colorFormats.length);
    const clearBytes = (slots + 1) * 16;
    if (!clearUniform && allocatedBytes + (uniformBuffer ? 0 : arenaBytes) + clearBytes > maxBytes)
      fail("ANIMATION_RENDER_LIMIT", "Clear uniforms exceed byte budget");
    let entry = clearPipelines.get(key);
    if (!entry) {
      const module = device.createShaderModule({label: `${label}/scissor-clear`, code: `
struct ClearInfo { colors: array<vec4<u32>, ${slots}>, depth: vec4<f32> };
@group(0) @binding(0) var<uniform> info: ClearInfo;
struct Out { ${[...colorTargets.map((target, index) => `@location(${index}) color${index}: vec4<${target.componentType}>`),
  ...(depthFormat ? ["@builtin(frag_depth) depth: f32"] : [])].join(", ")} };
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> Out { return Out(${[...colorTargets.map((target, index) => `bitcast<vec4<${target.componentType}>>(info.colors[${index}])`),
  ...(depthFormat ? ["info.depth.x"] : [])].join(", ")}); }`});
      const pipeline = device.createRenderPipeline({label: `${label}/scissor-clear`, layout: "auto",
        vertex: {module, entryPoint: "vs"},
        fragment: {module, entryPoint: "fs", targets: colorFormats.map(format => ({format, writeMask: colors !== null ? 0xf : 0}))},
        ...(depthFormat ? {depthStencil: {format: depthFormat, depthWriteEnabled: depth !== null, depthCompare: "always",
          ...(stencilAttachment ? {stencilFront: {compare: "always", passOp: stencil !== null ? "replace" : "keep"},
            stencilBack: {compare: "always", passOp: stencil !== null ? "replace" : "keep"}, stencilWriteMask: mask} : {})}} : {}),
        multisample: {count: sampleCount}});
      clearUniform ??= remember(device.createBuffer({label: `${label}/scissor-clear`, size: clearBytes, usage: 64 | 8}), clearBytes);
      entry = {pipeline, group: device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: clearUniform}}]})};
      clearPipelines.set(key, entry);
    }
    // Written before this render's own submission (queue order per frame).
    // Keep integer clear words exact, including values beyond f32 precision.
    // WebGPU converts finite integer clear components with EnforceRange:
    // truncation toward zero, followed by a signed/unsigned range check.
    const clearValues = new ArrayBuffer(clearBytes);
    if (colors) for (let index = 0; index < colors.length; index++) {
      const Type = colorTargets[index].componentType === 'u32' ? Uint32Array
        : colorTargets[index].componentType === 'i32' ? Int32Array : Float32Array;
      new Type(clearValues, index * 16, 4).set(colors[index]);
    }
    new Float32Array(clearValues, slots * 16, 4)[0] = depth ?? 1;
    device.queue.writeBuffer(clearUniform, 0, new Uint8Array(clearValues));
    if (rectangle) {
      const [x, y, w, h] = rectangle;
      if (w === 0 || h === 0) return;
      // The scissor rectangle as viewport: the triangle covers exactly that area.
      pass.setViewport(x, y, w, h, 0, 1);
    }
    pass.setPipeline(entry.pipeline);
    pass.setBindGroup(0, entry.group);
    if (stencil !== null) pass.setStencilReference(stencil);
    pass.draw(3);
    if (stencil !== null) pass.setStencilReference(0);
  }
  function checkProgramMesh(options) {
    live();
    keys(options, ["program", "textures", "raster", "topology", "stripIndexFormat"], "program mesh");
    if (records.size + pendingMeshes >= maxMeshes) fail("ANIMATION_RENDER_LIMIT", "Mesh capacity exceeded");
  }
  function publishProgramMesh(record) {
    live();
    const mesh = Object.freeze({
      get disposed() { return record.disposed || disposed; },
      dispose() {
        if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot dispose a mesh during submission");
        if (!record.disposed) { record.disposed = true; records.delete(record); bundleCache?.clear(); }
      },
    });
    owned.set(mesh, record); records.add(record); return mesh;
  }
  async function addProgramMesh(gpu, options) {
    checkProgramMesh(options);
    pendingMeshes++;
    try {
      const record = await programs.add(gpu, options);
      return publishProgramMesh(record);
    } finally { pendingMeshes--; }
  }
  function addProgramMeshImmediate(gpu, options) {
    checkProgramMesh(options);
    if (busy) fail("ANIMATION_RENDER_REENTRANT", "Immediate registration requires a completed draw submission boundary");
    const mesh = publishProgramMesh(programs.addImmediate(gpu, options));
    completion = Promise.all([completion, programs.whenIdle()]).catch(error => {
      terminal ??= error;
      throw error;
    });
    completion.catch(() => {});
    return mesh;
  }
  async function addNodeProgramMesh(gpu, options) {
    keys(options, ["nodeProgram", "raster", "topology", "stripIndexFormat"], "node program mesh");
    if (records.size + pendingMeshes >= maxMeshes) fail("ANIMATION_RENDER_LIMIT", "Mesh capacity exceeded");
    pendingMeshes++;
    let record;
    try {
      nodePrograms ??= createThreeNodeProgramMeshes({device, format, colorFormats, depthFormat, sampleCount, maxDraws, initialDraws: nodeDraws, label, fail, scoped, lost,
        createUniformPageAllocator, maxBindGroups: Math.min(4, device.limits.maxBindGroups)});
      record = await nodePrograms.add(gpu, options);
      live();
      const mesh = Object.freeze({
        get disposed() { return record.disposed || disposed; },
        dispose() {
          if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot dispose a mesh during submission");
          if (!record.disposed) {
            records.delete(record);
            bundleCache?.clear();
            nodePrograms.remove(record);
          }
        },
      });
      owned.set(mesh, record);
      records.add(record);
      return mesh;
    } catch (error) {
      if (record) nodePrograms.remove(record);
      throw error;
    } finally { pendingMeshes--; }
  }
  function live() {
    if (disposed) fail("ANIMATION_RENDER_DISPOSED", "Animation renderer has been disposed");
    if (terminal) throw terminal;
  }
  const motionPipelines = mrtGbuffer ? new WeakSet() : null;
  // Forward Studio can start with only a sky or program draws. These use
  // their own bindings. Aerial MRT still binds the fixed arena per frame.
  const deferFixed = deferDrawArena && (visualQuality === null || (visualQuality.forwardStudio === true && !aerialBlendEnabled));
  // A small first scene (often a loading frame) may never draw another fixed
  // mesh. Only grow where every preceding encoder has already been submitted.
  // Joined visual passes must keep their original bindings through submission.
  let drawBufferBytes = deferFixed && visualQuality === null && !mrtGbuffer
    ? stride * Math.min(maxDraws, Math.max(1, Math.floor(65536 / stride))) : arenaBytes;
  const hasPalette = fixedMaterials.length > 0;
  function compilePipelines(variantKey) {
    const [variant, geometryKey] = variantKey.split("~");
    const raster = rasterStates.get(Number(/raster-(\d+)-/.exec(variant)?.[1]));
    // Do not eagerly compile illegal BLEND pipelines for an unblended float32
    // target. Explicit blend:null still has both alpha/depth-write variants.
    const opaqueFront = variant.includes("opaque-front-");
    const blendModes = opaqueFront ? [false] : colorTarget.blendModes(raster);
    const geometry = geometryKey === undefined ? null : geometryLayouts.get(geometryKey);
    const nativeInstances = geometry?.channels.instanced === true;
    // Native instance_index addresses source matrix/color streams, never the
    // logical draw arena. A dynamic uniform view of that SAME arena supplies
    // one object/material packet to every hardware instance, without repacking.
    if (nativeInstances && instancing && !instanceUniformLayout) {
      const layout = device.createBindGroupLayout({label, entries: [{binding: 0,
        visibility: VERTEX_STAGE | FRAGMENT_STAGE,
        buffer: {type: "uniform", hasDynamicOffset: true, minBindingSize: packetBytes}}, ...fogLayoutEntries(), ...aerialLayoutEntries(), ...pennerSssLayoutEntries()]});
      const group = drawGroup(layout, packetBytes);
      instanceUniformLayout = layout; instanceBindGroup = group;
    }
    const drawLayout = nativeInstances && instancing ? instanceUniformLayout : uniformLayout;
    const coated = variant.includes("coat-");
    const phong = variant.includes("phong-"), flat = variant.includes("flat-");
    const toon = variant.includes("toon-"), matcap = variant.includes("matcap-");
    // Defaults preserve the pre-existing direct API (BLEND disables depth
    // writes). Explicit state is part of the pipeline and therefore bundle key.
    const state = Number(/state-(\d+)-/.exec(variant)?.[1] ?? 3);
    const depthTest = (state & 1) !== 0, colorWrite = (state & 2) !== 0;
    const depthWrite = state & 12 ? (state & 8) !== 0 : null;
    const depthCompare = DEPTH_COMPARE[Number(/compare-(\d+)-/.exec(variant)?.[1] ?? 0)];
    const backSide = variant.includes("back-");
    const topologyMatch = /topo-(lines|line-strip|points)(?:-(uint16|uint32))?-/.exec(variant);
    const primitiveTopology = topologyMatch
      ? { lines: "line-list", "line-strip": "line-strip", points: "point-list" }[topologyMatch[1]]
      : "triangle-list";
    const lit = variant.startsWith("lit-"),
      attributes = !variant.endsWith("plain") && !variant.includes("no-surface-"),
      mapMask = mapMaskFor(variant),
      textured = mapMask !== 0 || coated;
    const layoutKey = mapMask | (coated ? COAT_LAYOUT : 0);
    const derivative = variant.includes("derivative-"),
      coordinateMask = coordinateMaskFor(variant),
      shadowed = variant.startsWith("lit-shadow-");
    const environmentLit = variant.includes("environment-");
    if (attributes && !geometry) {
      limit("maxVertexBuffers", 2);
      limit("maxVertexAttributes", 5);
    }
    if (textured) {
      const slots = mapSlots(mapMask);
      limit("maxBindGroups", lit ? 3 : 2);
      limit("maxSamplersPerShaderStage", slots.length);
      limit("maxSampledTexturesPerShaderStage", slots.length);
      if (!textureLayouts.has(layoutKey))
        textureLayouts.set(
          layoutKey,
          device.createBindGroupLayout({
            label,
            entries: [
              ...slots.flatMap((slot) => [
                { binding: mapBinding(slot), visibility: FRAGMENT_STAGE, sampler: { type: "filtering" } },
                {
                  binding: mapBinding(slot) + 1,
                  visibility: FRAGMENT_STAGE,
                  texture: { sampleType: "float", viewDimension: "2d", multisampled: false },
                },
              ]),
              ...(coated
                ? [
                    {
                      binding: 16,
                      visibility: FRAGMENT_STAGE,
                      buffer: { type: "uniform", minBindingSize: COAT_BYTES },
                    },
                  ]
                : []),
            ],
          }),
        );
    }
    const bindGroupLayouts = textured
      ? [drawLayout, textureLayouts.get(layoutKey)]
      : [drawLayout];
    if (lit)
      bindGroupLayouts.push(
        environmentLit ? lightingLayouts.environment.get(shadowed) : shadowed ? lightingLayouts.shadow : lightingLayouts.direct,
      );
    const pipelineLayout = device.createPipelineLayout({ label, bindGroupLayouts });
    // Mutable geometry already declares all of its source streams. Fused
    // deformers have a stable 40-byte output plus an optional surface stream.
    let motionLocations = null;
    if (mrtGbuffer && (nativeInstances || !geometry) &&
        (geometry?.layouts.length ?? (attributes ? 2 : 1)) < limits.maxVertexBuffers) {
      const occupied = new Set(geometry ? geometry.layouts.flatMap(l => l.attributes.map(a => a.shaderLocation))
        : [0, 1, 2, 3, 4, ...mapSlots(coordinateMask).map((slot, i) => 5 + (mapMask & SEPARATE_PBR_MAPS ? i : slot))]);
      const needed = nativeInstances ? 4 : 1, available = [];
      for (let i = 0; i < limits.maxVertexAttributes && available.length < needed; i++)
        if (!occupied.has(i)) available.push(i);
      if (available.length === needed) motionLocations = available;
    }
    const code =
        visualQuality?.hashedAlpha || mrtGbuffer || srgbOutput || glRows || raster?.premultipliedAlpha || textureTransforms || clipping || fog || nativeInstances || instancing || lit || attributes || format === null
          ? surfaceShader(
              mapMask,
              lit,
              attributes,
              derivative,
              coordinateMask,
              format === null,
              shadowed && !matcap,
              environmentLit && !matcap ? environmentReceiver : null,
              instancing && !nativeInstances ? stride : 0,
              coated,
              geometry?.channels,
              phong,
              flat,
              toon,
              indirectLights,
              threeLights,
              fogCode,
              clipping ? maxClippingPlanes : 0,
              textureTransforms,
              Number(/channels-(\d+)-/.exec(variant)?.[1] ?? 0),
              uvSlots,
              raster?.premultipliedAlpha ?? false,
              srgbOutput,
              alphaTextureComponent,
              matcap,
              effectiveVisualQuality,
              mrtGbuffer,
              shadowMode,
              motionLocations,
              glRows,
              variant.includes("panel-"),
              variant.includes("catcher-"),
              variant.includes("packed-rg-"),
            )
          : ANIMATION_RENDER_WGSL;
    const module = device.createShaderModule({label, code});
    let vertexBuffers = [
      {
        arrayStride: 40,
        stepMode: "vertex",
        attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
      },
    ];
    if (lit)
      vertexBuffers[0].attributes.push({ shaderLocation: 1, offset: 12, format: "float32x3" });
    if (mapMask & 132 && !derivative)
      vertexBuffers[0].attributes.push({ shaderLocation: 2, offset: 24, format: "float32x4" });
    if (attributes)
      vertexBuffers.push({
        arrayStride: 24 + mapSlots(coordinateMask).length * 8,
        stepMode: "vertex",
        attributes: [
          { shaderLocation: 3, offset: 0, format: "float32x2" },
          { shaderLocation: 4, offset: 8, format: "float32x4" },
          ...mapSlots(coordinateMask).map((slot, i) => ({
            shaderLocation: 5 + (mapMask & SEPARATE_PBR_MAPS ? i : slot),
            offset: 24 + i * 8,
            format: "float32x2",
          })),
        ],
      });
    if (geometry) {
      // The shader consumes source Float32 streams directly. Extra source
      // attributes may be present without being used by this material variant.
      vertexBuffers = geometry.layouts;
      limit("maxVertexBuffers", vertexBuffers.length);
      limit("maxVertexAttributes", Math.max(...vertexBuffers.flatMap(layout =>
        layout.attributes.map(attribute => attribute.shaderLocation + 1))));
      for (const layout of vertexBuffers) limit("maxVertexBufferArrayStride", layout.arrayStride);
    }
    if (motionLocations) vertexBuffers = [...vertexBuffers, {
      arrayStride: nativeInstances ? 64 : 40, stepMode: nativeInstances ? 'instance' : 'vertex',
      attributes: motionLocations.map((shaderLocation, i) => ({
        shaderLocation, offset: i * 16, format: nativeInstances ? 'float32x4' : 'float32x3',
      })),
    }];
    const created = [];
    // The determinant can still change per draw. Blend and side are captured
    // at registration and a changed material must request a different key.
    // A back-side depth key is never selected by a double-sided draw.
    const windings = opaqueFront || (format === null && backSide) ? ["ccw", "cw"]
      : lit ? ["ccw", "cw", "none", "none-cw"] : ["ccw", "cw", "none"];
    try {
      for (const blend of blendModes) for (const winding of windings) {
        const key = `${variantKey}/${blend}:${winding}`;
        const blendState = raster?.blend !== undefined ? raster.blend : blend
          ? raster?.premultipliedAlpha ? {color: {...ANIMATION_NORMAL_BLEND.color, srcFactor: "one"}, alpha: ANIMATION_NORMAL_BLEND.alpha}
            : ANIMATION_NORMAL_BLEND : null;
        created.push(
          device
            .createRenderPipelineAsync({
              label: `${label}/${key}`,
              layout: pipelineLayout,
              vertex: { module, entryPoint: "vertex_main", buffers: vertexBuffers },
              fragment: {
                module,
                entryPoint: mrtGbuffer && format !== null && blend ? "fragment_main_blend" : "fragment_main",
                targets: colorFormats.map((targetFormat, index) => {
                  if (index === 0) {
                    return {format: targetFormat, ...(colorWrite ? {} : {writeMask: 0}), ...(blendState ? {blend: blendState} : {})};
                  }
                  if (mrtGbuffer && !blend) {
                    return {format: targetFormat, writeMask: colorWrite ? 0xf : 0};
                  }
                  return {format: targetFormat, writeMask: 0};
                }),
              },
              primitive: {
                topology: primitiveTopology,
                ...(topologyMatch?.[2] ? { stripIndexFormat: topologyMatch[2] } : {}),
                cullMode: winding.startsWith("none") || topologyMatch ? "none" : backSide ? "front" : "back",
                frontFace: (winding === "cw" || winding === "none-cw") !== glRows ? "cw" : "ccw",
              },
              ...(depthFormat
                ? {
                    depthStencil: {
                      format: depthFormat,
                      depthWriteEnabled: depthTest && (depthWrite ?? !blend),
                      depthCompare: depthTest ? depthCompare : "always",
                      ...(raster?.stencil ?? {}),
                      ...(raster?.bias ?? {}),
                    },
                  }
                : {}),
              multisample: { count: sampleCount },
            })
            .then((pipeline) => {
              if (motionLocations) motionPipelines.add(pipeline);
              return [key, pipeline];
            }),
        );
      }
    } catch (error) {
      // A later descriptor can throw before the batch reaches Promise.all.
      // Observe already issued work without delaying or replacing that error.
      for (const pending of created) pending.catch(() => {});
      throw error;
    }
    shaderSources.set(variantKey, {vertex: code, fragment: code});
    return Promise.all(created);
  }
  // A failed prediction may outlive its retry. Publish the complete set only
  // after every winding and both device error scopes have succeeded.
  function publishPipelines([entries]) {
    live();
    for (const [key, pipeline] of entries) pipelines.set(key, pipeline);
  }
  // Only called after all requested variants have passed their device scopes.
  // Each pair holds the two windings for one lighting combination. Blend and
  // side are fixed at registration, while the frame and transform remain live.
  function preparedPipelines(variant, lit, blend, doubleSided) {
    const key = `${variant}/${blend}:${doubleSided}`;
    const cached = pipelineChoices.get(key);
    if (cached) return cached;
    const choices = [];
    for (let mode = 0; mode < 4; mode++) {
      const shadowed = !!(mode & 1), environmentLit = !!(mode & 2);
      if ((shadowed && !shadows) || (environmentLit && !environment)) continue;
      const prefix = `${lightingVariant(variant, shadowed, environmentLit)}/${blend}:`;
      choices[mode * 2] = pipelines.get(prefix + (doubleSided ? "none" : "ccw"));
      choices[mode * 2 + 1] = pipelines.get(prefix + (doubleSided ? (lit ? "none-cw" : "none") : "cw"));
    }
    pipelineChoices.set(key, choices);
    return choices;
  }
  // The pipeline needs only the layouts. Allocate light data and bind groups
  // on the first real lit registration, including after a program-only start.
  function createLightingLayouts() {
    const lights = [
      {binding: 0, visibility: FRAGMENT_STAGE, buffer: {type: "uniform", minBindingSize: lightBytes}},
      ...(clusterGrid?.layoutEntries ?? []),
      ...(surfaceLight?.layouts ?? []),
    ];
    const layout = entries => device.createBindGroupLayout({label, entries});
    const result = {direct: layout(lights), environment: new Map()};
    const projected = shadows ? [
      ...lights,
      {binding: 1, visibility: FRAGMENT_STAGE, buffer: {type: "uniform", minBindingSize: shadowBytes}},
      {binding: 2, visibility: FRAGMENT_STAGE, texture: {sampleType: "depth",
        viewDimension: csm3ShadowMode || spotShadowMode ? "2d-array" : "2d", multisampled: false}},
      {binding: 3, visibility: FRAGMENT_STAGE, sampler: {type: "comparison"}},
    ] : null;
    if (projected) result.shadow = layout(projected);
    if (environment) {
      const ambient = [
        {binding: 4, visibility: FRAGMENT_STAGE, buffer: {type: "uniform", minBindingSize: environmentBytes}},
        {binding: 5, visibility: FRAGMENT_STAGE, sampler: {type: "filtering"}},
        ...[6, 7, 8].map(binding => ({binding, visibility: FRAGMENT_STAGE,
          texture: {sampleType: "float", viewDimension: binding === 8 ? "2d" : "cube", multisampled: false}})),
      ];
      result.environment.set(false, layout([...lights, ...ambient]));
      if (projected) result.environment.set(true, layout([...projected, ...ambient]));
    }
    return result;
  }
  function ensureLighting() {
    if (!lightingReady) {
      const gridBuffers = [];
      const allocated = scoped(device, () => {
        clusterGrid = clusters?.createForwardClusters(device, (buffer, size) => {
          gridBuffers.push(buffer);
          return remember(buffer, size);
        });
        lightBuffer = remember(
          device.createBuffer({
            label: `${label}/lights`,
            size: lightBytes,
            usage: UNIFORM | COPY_DST,
          }),
          lightBytes,
        );
        lightingLayouts ??= createLightingLayouts();
        if (surfaceLight && allocatedBytes + surfaceLight.bytes > maxBytes)
          fail("ANIMATION_RENDER_LIMIT", "Room lighting exceeds the renderer byte budget");
        if (surfaceLight) surfaceEntries = surfaceLight.allocate((buffer, size) => {
          gridBuffers.push(buffer);
          return remember(buffer, size);
        });
        lightGroup = device.createBindGroup({
          label,
          layout: lightingLayouts.direct,
          entries: [{ binding: 0, resource: { buffer: lightBuffer, size: lightBytes } }, ...(clusterGrid?.entries ?? []), ...surfaceEntries],
        });
        if (shadows) {
          shadowBuffer = remember(
            device.createBuffer({
              label: `${label}/shadow`,
              size: shadowBytes,
              usage: UNIFORM | COPY_DST | (shadowTiles ? STORAGE : 0),
            }),
            shadowBytes,
          );
        }
        if (environment) {
          environmentBuffer = remember(
            device.createBuffer({
              label: `${label}/environment`,
              size: environmentBytes,
              usage: UNIFORM | COPY_DST,
            }),
            environmentBytes,
          );
        }
      });
      lightingReady = allocated.errors.catch((error) => {
        gridBuffers.forEach(forget);
        clusterGrid = null;
        forget(lightBuffer);
        forget(shadowBuffer);
        forget(environmentBuffer);
        lightBuffer = shadowBuffer = environmentBuffer = null;
        lightingLayouts = null;
        lightingReady = null;
        throw error;
      });
      lightingReady.catch(() => {});
    }
    return lightingReady;
  }
  function ensureVariant(variant, predict) {
    const cached = variants.get(variant);
    if (cached) {
      if (!cached.predict || predict) return cached.ready;
      // A real registration can arrive before a speculative request fails.
      // Retry once on demand, sharing that attempt with concurrent callers.
      return cached.ready.catch(() => {
        live();
        return ensureVariant(variant, false);
      });
    }
    const built = scoped(device, () => compilePipelines(variant));
    const ready = waitForGpuWork(Promise.all([built.value, built.errors]), stopped).then(publishPipelines);
    const entry = {ready, predict};
    variants.set(variant, entry);
    ready.then(() => { entry.predict = false; }, () => variants.delete(variant));
    return ready;
  }
  function prepareVariants(variant, lit, predict = false) {
    const work = [ensureVariant(variant, predict)];
    if (lit && shadows) work.push(ensureVariant(lightingVariant(variant, true, false), predict));
    if (lit && environment) {
      work.push(ensureVariant(lightingVariant(variant, false, true), predict));
      if (shadows) work.push(ensureVariant(lightingVariant(variant, true, true), predict));
    }
    return Promise.all(work);
  }
  function preparePalette(geometry, prefix) {
    const palette = fixedMaterials;
    fixedMaterials = [];
    for (const choice of palette) {
      if ((choice.map && !geometry.channels.uv) || (choice.vertexColors && !geometry.channels.colorSize)) continue;
      const surface = choice.map ? "texture" : geometry.channels.uv || choice.vertexColors ? "color" : "plain";
      const key = prefix + (choice.phong ? "phong-" : "") + surface + geometryVariant(geometry, choice.vertexColors, null, true);
      prepareVariants(key, true, true).catch(() => {});
    }
  }
  function prepareFixedLayout(streams, attributes) {
    if (!fixedMaterials.length || lightingLayouts || clusters || colorTarget.integer ||
        streams.length !== 3 || attributes?.length !== 3) return;
    // Use only the validated program inputs, never read additional user
    // attributes. Fixed shaders bind UV at 3 and optional RGB at 4. An
    // interleaved, missing or differently sized stream will miss this key.
    const layouts = [];
    for (const [location, name] of ["position", "normal", "uv"].entries()) {
      const stream = streams[location], a = stream.attributes[0];
      if (stream.stepMode !== "vertex" || stream.attributes.length !== 1 ||
          a.shaderLocation !== location || attributes[location].name !== name ||
          a.format !== (name === "uv" ? "float32x2" : "float32x3")) return;
      layouts.push(name === "uv" ? {...stream, attributes: [{...a, shaderLocation: 3}]} : stream);
    }
    const colorSize = fixedMaterials.some(m => m.vertexColors) ? 3 : 0;
    if (colorSize) layouts.push({arrayStride: 12, stepMode: "vertex",
      attributes: [{shaderLocation: 4, offset: 0, format: "float32x3"}]});
    // Share descriptors only. The depth owner supplies its own attachments,
    // bindings and error scopes and still requires a complete layout match.
    if (shadowPalette) shadowPalette.layouts = layouts;
    const prepared = scoped(device, createLightingLayouts);
    prepared.errors.then(() => {
      if (disposed || terminal || lightingLayouts || !fixedMaterials.length || geometryLayoutIds.size >= maxMeshes) return;
      lightingLayouts = prepared.value;
      // Default opaque front faces with depth test, writes and less-equal.
      preparePalette({layouts, signature: JSON.stringify(layouts),
        channels: {normal: true, tangent: false, uv: true, colorSize}}, "lit-opaque-front-state-11-");
    }).catch(() => { /* Real registration still creates and validates its own layouts on a miss. */ });
  }
  function drawGroup(layout, size) {
    return device.createBindGroup({label, layout, entries: [
      {binding: 0, resource: {buffer: uniformBuffer, size}},
      ...fogBindingEntries(), ...aerialBindingEntries(), ...pennerSssBindingEntries(),
    ]});
  }
  function allocateDrawBuffer() {
    // Reserve the full page against maxBytes so later mesh registration can
    // never spend the capacity guaranteed to the uniform allocator.
    uniformBuffer = remember(device.createBuffer({
      label, size: drawBufferBytes, usage: UNIFORM | (instancing ? STORAGE : 0) | COPY_DST,
    }), arenaBytes);
    bindGroup = drawGroup(uniformLayout, instancing ? drawBufferBytes : packetBytes);
  }
  function allocateDrawArena() {
    staged = new Float32Array(drawBufferBytes / 4);
    allocateDrawBuffer();
  }
  function growDrawBuffer(count) {
    const previous = bindGroup;
    forget(uniformBuffer);
    drawBufferBytes = arenaBytes;
    allocateDrawBuffer();
    if (instanceUniformLayout) instanceBindGroup = drawGroup(instanceUniformLayout, packetBytes);
    for (let i = 0; i < count; i++)
      if (commands[i].instanceBindGroup) commands[i].instanceBindGroup = instancing ? instanceBindGroup : bindGroup;
    bundleCache?.installDrawGroup(bindGroup, previous);
  }
  function ensureDrawArena() {
    if (uniformBuffer || drawArenaReady) return;
    const allocation = scoped(device, allocateDrawArena);
    drawArenaReady = allocation.errors.then(() => {
      live();
      bundleCache?.installDrawGroup(bindGroup);
      drawArenaReady = null;
    }, error => {
      // Instance layouts may already reference this failed allocation.
      // No mesh waiting on it may publish or reuse those bindings.
      terminal ??= error;
      forget(uniformBuffer);
      staged = uniformBuffer = bindGroup = null;
      throw terminal;
    });
    drawArenaReady.catch(() => {});
    if (allocation.error) throw allocation.error;
  }
  try {
    if (fog) {
      fogReceiver = await import("./animation_fog.mjs");
      live();
      if (arenaBytes + fogReceiver.FOG_UNIFORM_BYTES > maxBytes)
        fail("ANIMATION_RENDER_LIMIT", "Draw arena and fog uniform exceed byte budget");
      fogCode = fogReceiver.animationFogWgsl();
    }
    if (environment) {
      environmentReceiver = await import("./animation_environment_receiver.mjs");
      live();
      environmentBytes = environmentReceiver.ENVIRONMENT_UNIFORM_BYTES;
      environmentWords = new Float32Array(environmentBytes / 4);
    }
    const initialized = scoped(device, () => {
      if (fog) fogBuffer = remember(device.createBuffer({label: `${label}/fog`,
        size: fogReceiver.FOG_UNIFORM_BYTES, usage: UNIFORM | COPY_DST}), fogReceiver.FOG_UNIFORM_BYTES);
      if (aerialBlendEnabled) {
        aerialBuffer = remember(device.createBuffer({label: `${label}/aerial`,
          size: AERIAL_BLEND_BYTES, usage: UNIFORM | COPY_DST}), AERIAL_BLEND_BYTES);
        aerialFallback3d = device.createTexture({label: `${label}/aerial-fb-3d`, dimension: "3d", size: [1, 1, 1], format: "rgba16float", usage: 4 | 8});
        aerialFallback3dView = aerialFallback3d.createView({dimension: "3d"});
        aerialFallbackScale = device.createTexture({label: `${label}/aerial-fb-scale`, size: [1, 1, 1], format: "rgba16float", usage: 4 | 8});
        aerialFallbackScaleView = aerialFallbackScale.createView();
        aerialFallbackSampler = device.createSampler({label: `${label}/aerial-fb-samp`, magFilter: "linear", minFilter: "linear"});
      }
      uniformLayout = device.createBindGroupLayout({
        label,
        entries: [
          {
            binding: 0,
            visibility: VERTEX_STAGE | FRAGMENT_STAGE,
            buffer: instancing
              ? { type: "read-only-storage", minBindingSize: stride }
              : { type: "uniform", hasDynamicOffset: true, minBindingSize: packetBytes },
          },
          ...fogLayoutEntries(),
          ...aerialLayoutEntries(),
          ...pennerSssLayoutEntries(),
        ],
      });
      // Program draws own their pipelines and uniform pages. Keep the layout
      // ready, but defer both fixed resources until a mesh needs them.
      if (!deferFixed) allocateDrawArena();
      // Integer attachments require the source program's typed fragment output.
      return deferFixed || colorTarget.integer ? [] : compilePipelines("plain");
    });
    publishPipelines(await Promise.race([Promise.all([initialized.value, initialized.errors]), lost]));
    if (format === null && casterLayouts) {
      // Default source front faces cast with reversed culling. Alpha-tested
      // textures, vertex colors, instances and explicit sides keep their keys.
      const geometry = {layouts: casterLayouts, signature: JSON.stringify(casterLayouts),
        channels: {normal: true, tangent: false, uv: true}};
      ensureVariant("back-color" + geometryVariant(geometry, false, null, true), true).catch(() => {});
    }
    if (renderBundles) bundleCache = createAnimationRenderBundleCache(device, {
      format, colorFormats, depthFormat, sampleCount, bindGroup, stride, instancing,
      maxBundles: maxRenderBundles, maxDraws, label: `${label}/bundle`,
    });
  } catch (error) {
    disposed = true;
    release();
    throw error;
  }

  async function addMesh(gpu, options = {}) {
    live();
    if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot register a mesh during submission");
    if (options?.nodeProgram !== undefined) return addNodeProgramMesh(gpu, options);
    if (options?.program !== undefined) return addProgramMesh(gpu, options);
    if (colorTarget.integer)
      fail("ANIMATION_RENDER_OPTIONS", "Integer color targets require a typed source fragment program");
    keys(
      options,
      [
        "indices",
        "instances",
        "baseColor",
        "doubleSided",
        "side",
        "depthTest",
        "depthWrite",
        "depthCompare",
        "colorWrite",
        "alphaMode",
        "alphaCutoff",
        "alphaTest",
        "blend", "blendConstant", "premultipliedAlpha", "stencil", "stencilReference",
        "depthBias", "depthBiasSlopeScale", "depthBiasClamp",
        "texCoords",
        "vertexColors",
        "mapCoordinates",
        "mapChannels",
        "mapTransforms",
        ...MAP_FIELDS,
        ...COAT_FIELDS,
        "mutableClearcoat",
        "normalScale",
        "packedNormalMap",
        "occlusionStrength",
        "uvTransform",
        "shading",
        "flatShading",
        "specularColor",
        "ior",
        "specularIntensity",
        "shininess",
        "specularTexture",
        "gradientTexture",
        "matcapTexture",
        "metallicFactor",
        "roughnessFactor",
        "emissiveFactor",
        "sssParams",
        "topology",
      ],
      "material/geometry",
    );
    const raster = snapshotAnimationRaster(options, {format, depthFormat});
    colorTarget.assertBlend(raster.blend === undefined ? options.alphaMode === "BLEND" : raster.blend);
    const mutable = deformerShape(gpu, device);
    // Line and point primitives are one-pixel WebGPU primitives, as in the
    // source WebGPU backend: no line width or point size is emulated. Indexed
    // line strips carry their index format as fixed pipeline state.
    const topology = options.topology ?? "triangles";
    if (!["triangles", "lines", "line-strip", "points"].includes(topology))
      fail("ANIMATION_RENDER_OPTIONS", "Topology must be triangles, lines, line-strip or points");
    if (topology !== "triangles") {
      if (!mutable || options.instances != null || format === null)
        fail("ANIMATION_RENDER_OPTIONS", "Line/point topologies require color output and source BufferGeometry residency");
      // Line lists (including source wireframes) may be lit and textured: they
      // carry the same vertex streams. Strips/points stay unlit and untextured.
      const surfaceLines = topology === "lines";
      if ((!surfaceLines && ((options.shading ?? "unlit") !== "unlit" || MAP_FIELDS.some((f) => options[f] != null))) ||
          COAT_FIELDS.some((f) => options[f] != null) || options.flatShading)
        fail("ANIMATION_RENDER_OPTIONS", "Line strips/points admit unlit untextured materials; no line admits clearcoat or flat shading");
    }
    const topologyKey = topology === "triangles" ? "" :
      `topo-${topology}${topology === "line-strip" && mutable.indexFormat ? "-" + mutable.indexFormat : ""}-`;
    const instanceHandle = options.instances ?? null;
    if (instanceHandle && !mutable)
      fail("ANIMATION_RENDER_OPTIONS", "Source instances require source BufferGeometry residency");
    const instances = instanceHandle === null ? null : instanceAttributesSnapshot(instanceHandle, device);
    if (mutable) {
      for (const field of ["indices", "texCoords", "mapCoordinates"])
        if (options[field] != null)
          fail("ANIMATION_RENDER_OPTIONS", "Mutable geometry owns its index/UV streams");
      if (options.vertexColors !== undefined && typeof options.vertexColors !== "boolean")
        fail("ANIMATION_RENDER_OPTIONS", "Mutable vertexColors is a boolean, not another CPU stream");
    }
    const geometryColors = options.vertexColors !== false;
    if (records.size + pendingMeshes >= maxMeshes)
      fail("ANIMATION_RENDER_LIMIT", "Mesh capacity exceeded");
    ensureDrawArena();
    const {
      indices = null,
      baseColor = [1, 1, 1, 1],
      doubleSided = false,
      alphaMode = "OPAQUE",
      alphaCutoff = 0.5,
    } = options;
    const alphaTest = options.alphaTest === undefined ? alphaMode === "MASK" : options.alphaTest;
    if (typeof alphaTest !== "boolean" || (alphaMode === "MASK" && !alphaTest))
      fail("ANIMATION_RENDER_OPTIONS", "MASK requires alpha testing; alphaTest must be boolean");
    if (options.alphaTexture !== undefined && !alphaMaps)
      fail("ANIMATION_RENDER_OPTIONS", "Enable alphaMaps before supplying an opacity texture");
    const side = options.side ?? (doubleSided ? "double" : "front");
    if (options.side === null || !["front", "back", "double"].includes(side) ||
        (options.side !== undefined && options.doubleSided !== undefined))
      fail("ANIMATION_RENDER_OPTIONS", "Choose side or doubleSided, not both");
    const depthTest = options.depthTest ?? true, colorWrite = options.colorWrite ?? true;
    for (const field of ["depthTest", "depthWrite", "colorWrite"])
      if (options[field] !== undefined && typeof options[field] !== "boolean")
        fail("ANIMATION_RENDER_OPTIONS", `${field} must be boolean`);
    const depthWrite = options.depthWrite;
    const state = Number(depthTest) | (Number(colorWrite) << 1) |
      (depthWrite === undefined ? 0 : depthWrite ? 8 : 4);
    const comparison = options.depthCompare === undefined ? 0 : DEPTH_COMPARE.indexOf(options.depthCompare);
    if (comparison < 0) fail("ANIMATION_RENDER_OPTIONS", "Unsupported depth comparison");
    const rgba = Float64Array.from(color(baseColor)),
      shading = options.shading ?? "unlit";
    const mode = ["unlit", "lambert", "metallic-roughness", "phong", "toon", "normal", "matcap"].indexOf(shading),
      lit = mode > 0;
    const phong = mode === 3, toon = mode === 4, matcap = mode === 6, flat = options.flatShading ?? false;
    if ((mode === 5 || matcap) && !threeLights)
      fail("ANIMATION_RENDER_OPTIONS", "View-space normal/Matcap shading requires the Three.js light profile");
    if (typeof flat !== "boolean" || (flat && !lit) || options.flatShading === null)
      fail("ANIMATION_RENDER_OPTIONS", "flatShading requires a lit material and a boolean");
    if (
      mode < 0 ||
      ((!lit || matcap) && options.emissiveFactor !== undefined) ||
      (mode !== 2 &&
        (options.metallicFactor !== undefined || options.roughnessFactor !== undefined)) ||
      (!phong && (options.shininess !== undefined || options.specularTexture != null)) ||
      (!(threeLights && mode === 2) && (options.ior !== undefined || options.specularIntensity !== undefined ||
        options.specularIntensityTexture != null || options.specularColorTexture != null ||
        options.metallicTexture != null || options.roughnessTexture != null ||
        (!phong && options.specularColor !== undefined))) ||
      ((phong || toon || matcap) && options.metallicRoughnessTexture != null) ||
      (!toon && options.gradientTexture != null) ||
      (!matcap && options.matcapTexture != null)
    )
      fail("ANIMATION_RENDER_OPTIONS", "Material parameters do not apply to shading model");
    if (format === null && (lit || alphaMode === "BLEND"))
      fail("ANIMATION_RENDER_OPTIONS", "Depth-only materials must be unlit OPAQUE or MASK");
    // Snapshot every borrowed resource descriptor before the first await.
    const mapFields = matcap ? MATCAP_MAP_FIELDS : toon ? TOON_MAP_FIELDS : phong ? PHONG_MAP_FIELDS : MAP_FIELDS;
    const textures = mapFields.map((field) => {
      const descriptor = options[field];
      if (descriptor == null) return null;
      keys(descriptor, ["view", "sampler"], field);
      const { view, sampler } = descriptor;
      if (!view || typeof view !== "object" || !sampler || typeof sampler !== "object")
        fail("ANIMATION_RENDER_OPTIONS", "Texture requires a borrowed view and sampler");
      return { view, sampler };
    });
    const mapMask = textures.reduce((mask, texture, slot) => mask | (texture ? 1 << slot : 0), 0);
    if ((mapMask & 2) && (mapMask & SEPARATE_PBR_MAPS))
      fail("ANIMATION_RENDER_OPTIONS", "Combined and independent metallic/roughness maps are mutually exclusive");
    const mutableClearcoat = options.mutableClearcoat === undefined ? false : options.mutableClearcoat;
    if (typeof mutableClearcoat !== "boolean")
      fail("ANIMATION_RENDER_OPTIONS", "mutableClearcoat must be boolean");
    // Retain descriptors so accessors are rejected rather than invoked by copying.
    const coatInput = Object.create(null);
    for (const field of COAT_FIELDS) {
      const descriptor = Object.getOwnPropertyDescriptor(options, field);
      if (descriptor) Object.defineProperty(coatInput, field, descriptor);
    }
    const coated = mutableClearcoat || (mapMask & 224) !== 0 ||
      Object.values(Object.getOwnPropertyDescriptors(coatInput)).some(d => !Object.hasOwn(d, "value") || d.value !== undefined);
    if (coated && mode !== 2)
      fail("ANIMATION_RENDER_OPTIONS", "Clearcoat requires metallic-roughness shading");
    const coatData = coated ? snapshotAnimationClearcoat(coatInput, !!(mapMask & 128), null, fail) : null;
    if (coated) {
      limit("maxBindGroups", 3);
      limit("maxUniformBuffersPerShaderStage", 3 + Number(shadows) + Number(environment) + Number(fog));
      limit("maxBindingsPerBindGroup", mapSlots(mapMask).length * 2 + 1);
      if (instancing) limit("maxInterStageShaderVariables", 14);
    }
    const layoutKey = mapMask | (coated ? COAT_LAYOUT : 0);
    if (
      (!lit && mapMask & 30) ||
      (mode !== 2 && !phong && !toon && !matcap && mapMask & 2) ||
      (matcap && mapMask & 24) ||
      (!(mapMask & 4) && (options.normalScale !== undefined || options.packedNormalMap !== undefined)) ||
      (options.packedNormalMap !== undefined && typeof options.packedNormalMap !== "boolean") ||
      (!(mapMask & 16) && options.occlusionStrength !== undefined)
    ) {
      fail("ANIMATION_RENDER_OPTIONS", "Texture parameters do not apply to shading model");
    }
    const occlusionStrength = finite(options.occlusionStrength ?? 1, "Occlusion strength");
    if (occlusionStrength < 0 || occlusionStrength > 1)
      fail("ANIMATION_RENDER_VALUE", "Occlusion strength must be in [0,1]");
    const normalScale = normalScalePair(options.normalScale ?? 1);
    const derivative =
      (mapMask & 132) !== 0 &&
      (flat || !(mutable ? mutable.channels.tangent : gpu.vertexLayout.attributes.some(
        (a) => a.shaderLocation === 2 && a.offset === 24 && a.format === "float32x4",
      )));
    if (mapMask & 256) limit("maxBindingsPerBindGroup", 19);
    if (mapMask & EXTENDED_MAPS) limit("maxBindingsPerBindGroup", mapBinding(mapSlots(mapMask).at(-1)) + 2);
    if (mapMask) {
      limit("maxBindGroups", lit ? 3 : 2);
      limit("maxSamplersPerShaderStage", mapSlots(mapMask).length);
      limit("maxSampledTexturesPerShaderStage", mapSlots(mapMask).length);
    }
    const metallic = mode === 2 ? finite(options.metallicFactor ?? 1, "Metallic factor") : 0;
    const roughness = mode === 2 ? finite(options.roughnessFactor ?? 1, "Roughness factor") : 1;
    const specular = phong ? Float64Array.from(specularColor(options.specularColor ?? PHONG_SPECULAR)) : null;
    const physical = threeLights && mode === 2 ? physicalSpecular(options) : null;
    const shininess = phong ? phongShininess(options.shininess ?? 30) : 0;
    const emission = Float64Array.from(
      array(options.emissiveFactor ?? [0, 0, 0], 3, "Emissive factor"),
    );
    if (
      metallic < 0 ||
      metallic > 1 ||
      roughness < 0 ||
      roughness > 1 ||
      emission.some((v) => v < 0 || !Number.isFinite(Math.fround(v)))
    )
      fail("ANIMATION_RENDER_VALUE", "Invalid material factors");
    if (lit) {
      if (!matcap && rgba.some((v) => v > 1))
        fail("ANIMATION_RENDER_VALUE", "Lit reflectance factors must be in [0,1]");
      // Flat shading never reads vertex normals: mutable geometry omits the
      // input, and the fixed 40-byte deformer/rigid stride keeps an unread slot.
      if (
        !flat &&
        !(mutable ? mutable.channels.normal : gpu.vertexLayout.attributes.some(
          (a) => a.shaderLocation === 1 && a.offset === 12 && a.format === "float32x3",
        ))
      )
        fail("ANIMATION_RENDER_NORMAL", "Lit meshes require deformed normals");
      if (shadows || environment || surfaceLight) {
        limit(
          "maxSamplersPerShaderStage",
          mapSlots(mapMask).length + Number(shadows) + Number(environment) +
            (surfaceLight?.layouts.filter(entry=>entry.sampler).length ?? 0),
        );
        limit(
          "maxSampledTexturesPerShaderStage",
          mapSlots(mapMask).length + Number(shadows) + (environment ? 3 : 0) +
            (surfaceLight?.layouts.filter(entry=>entry.texture).length ?? 0),
        );
      }
      if (clusters) {
        // Two read-only inputs and one mask output in forward assignment.
        limit("maxStorageBuffersPerShaderStage", 3);
        limit("maxBufferSize", clusters.FORWARD_MAX_BUFFER_BYTES);
        limit("maxStorageBufferBindingSize", clusters.FORWARD_MAX_BUFFER_BYTES);
        limit("maxBindingsPerBindGroup", 11);
      }
      limit("maxUniformBuffersPerShaderStage", 2 + Number(shadows) + Number(environment) + Number(fog) + Number(!!clusters));
      limit("maxUniformBufferBindingSize", lightBytes);
      limit("maxBufferSize", lightBytes);
      limit("maxBindGroups", mapMask ? 3 : 2);
      limit("maxVertexAttributes", 2);
    }
    if (
      typeof doubleSided !== "boolean" ||
      !["OPAQUE", "MASK", "BLEND"].includes(alphaMode) ||
      finite(alphaCutoff, "Alpha cutoff") < 0 ||
      alphaCutoff > 1
    )
      fail("ANIMATION_RENDER_OPTIONS", "Invalid unlit material");
    let data = null,
      indexBuffer = null,
      indexFormat = null;
    if (indices !== null) {
      integer(indices.length, 1, Math.floor(maxBytes / 2), "index count");
      array(indices, indices.length, "Indices");
      let maximum = 0;
      for (const index of indices)
        maximum = Math.max(maximum, integer(index, 0, gpu.vertexCount - 1, "vertex index"));
      indexFormat = maximum <= 65535 ? "uint16" : "uint32";
      const C = indexFormat === "uint16" ? Uint16Array : Uint32Array;
      const bytes = Math.ceil((indices.length * C.BYTES_PER_ELEMENT) / 4) * 4;
      limit("maxBufferSize", bytes);
      if ((instancing ? 0 : allocatedBytes) + bytes > maxBytes)
        fail("ANIMATION_RENDER_LIMIT", "Index buffers exceed byte budget");
      data = new C(bytes / C.BYTES_PER_ELEMENT);
      data.set(indices);
    }
    const { texCoords = null, vertexColors = null } = options;
    // Toon and Matcap coordinates are generated from lighting/view normals.
    // Their maps alone bind no synthetic UV/color stream, including mutable geometry.
    const generatedMask = toon || matcap ? 2 : 0;
    const noSurface = generatedMask && mapMask === 2 && (mutable
      ? !mutable.channels.uv && !(geometryColors && mutable.channels.colorSize)
      : texCoords === null && vertexColors === null);
    const initialUv = options.uvTransform ?? UV_IDENTITY;
    const transform = initialUv === UV_IDENTITY ? UV_IDENTITY : Float64Array.from(uvTransform(initialUv));
    const attributeVariant = mapMask
      ? mapMask === 1
        ? "texture"
        : `maps-${mapMask}`
      : mutable ? mutable.channels.uv || (geometryColors && mutable.channels.colorSize) ? "color" : "plain"
      : vertexColors !== null || texCoords !== null
        ? "color"
        : "plain";
    if (!textureTransforms && (options.mapTransforms !== undefined || options.mapChannels !== undefined))
      fail("ANIMATION_RENDER_OPTIONS", "Enable textureTransforms before supplying map transforms/channels");
    const mapDefaults = textureTransforms ? snapshotAnimationMapTransforms(options.mapTransforms, mapFields, mapMask, toon ? 2 : 0, uvSlots) : null;
    const channelKey = textureTransforms ? animationMapChannelKey(options.mapChannels, mapFields, mapMask, mutable?.channels, generatedMask, uvSlots) : 0;
    const coordinateInput = options.mapCoordinates ?? {};
    keys(coordinateInput, mapFields, "map coordinates");
    const coordinates = [];
    for (const [slot, field] of mapFields.entries())
      if (Object.hasOwn(coordinateInput, field)) {
        if (generatedMask && slot === 1)
          fail("ANIMATION_RENDER_OPTIONS", "Toon/Matcap coordinates are generated, not geometry UVs");
        if (!(mapMask & (1 << slot)))
          fail("ANIMATION_RENDER_OPTIONS", `Coordinates require ${field}`);
        const input = coordinateInput[field];
        keys(input, ["texCoords", "uvTransform"], field + " coordinates");
        const values = array(
          input.texCoords === undefined ? texCoords : input.texCoords,
          gpu.vertexCount * 2,
          field + "UVs",
        );
        const local = Float64Array.from(uvTransform(input.uvTransform ?? UV_IDENTITY));
        coordinates.push({ slot, values, transform: local });
      }
    const coordinateMask = coordinates.reduce((mask, entry) => mask | (1 << entry.slot), 0);
    const packedMapUvs = !!(mapMask & EXTENDED_MAPS);
    if (packedMapUvs) {
      const varyings = mapSlots(coordinateMask | (textureTransforms ? mapMask : 0));
      limit("maxInterStageShaderVariables", 5 + Math.ceil(varyings.length / 2) + Number(fog) + Number(instancing && !instances));
    }
    if (!packedMapUvs && instancing && !instances && (mapMask & 256)) limit("maxInterStageShaderVariables", 16);
    if (!packedMapUvs && textureTransforms && (mapMask & ~generatedMask))
      limit("maxInterStageShaderVariables", 6 + mapSlots(mapMask & ~generatedMask).at(-1));
    if (coordinates.length) {
      const needed = mapMask & SEPARATE_PBR_MAPS ? 5 + coordinates.length : 6 + coordinates.at(-1).slot;
      limit("maxVertexAttributes", needed);
      if (!packedMapUvs) limit("maxInterStageShaderVariables", needed);
    }
    const surfaceWords = 6 + coordinates.length * 2;
    let rasterId = rasterIds.get(raster.key);
    if (raster.key && rasterId === undefined) {
      if (rasterStates.size >= maxMeshes) fail("ANIMATION_RENDER_LIMIT", "Fixed-function material state capacity exceeded");
      rasterId = rasterStates.size + 1; rasterIds.set(raster.key, rasterId); rasterStates.set(rasterId, raster);
    }
    // A reflected transform can reverse winding. Blend and side stay fixed
    // for this registration, including when a deformer supplies the vertices.
    const opaqueFront = lit && !raster.key && side === "front" && alphaMode === "OPAQUE" &&
      ((hasPalette && Boolean(mutable)) || (deferFixed && visualQuality?.forwardStudio === true));
    const prefix =
      (lit ? "lit-" : "") +
      (opaqueFront ? "opaque-front-" : "") +
      topologyKey +
      (raster.key ? `raster-${rasterId}-` : "") +
      (state === 3 ? "" : `state-${state}-`) +
      (comparison === 0 ? "" : `compare-${comparison}-`) +
      (side === "back" ? "back-" : "");
    // Only the forward, untextured path has both a spare UV varying and
    // vertex slot 4. Author AO, screen AO and room lighting take precedence.
    const bake = visualQuality?.forwardStudio && !mrtGbuffer && (!surfaceLight || surfaceLight.singlePlane) &&
      mutable && !instances && !mutable.channels.colorSize && mode === 2 &&
      !coated && !flat && !mapMask && topology === "triangles" && alphaMode === "OPAQUE"
      ? visualQuality.dracoOcclusion?.(mutable.source) : null;
    const vertexAo = bake && bake.data.length === mutable.vertexCount ? bake : null;
    // Keep the daylight field and its derivatives out of unrelated shaders.
    // Check the resident corner counts again at submission for mutable geometry.
    const panel = visualQuality?.forwardStudio && visualQuality.daylightSky && !surfaceLight &&
      mutable && !instances?.channels.instanceColor && mode === 2 && !coated && !mapMask &&
      topology === "triangles" && alphaMode === "OPAQUE" && !geometryColors
      ? (mutable.source.type === "BoxGeometry" ? BOX_PANEL : mutable.source.type === "PlaneGeometry" ? PLANE_PANEL : null) : null;
    const layout = vertexAo ? {
      signature: mutable.signature + ":vertex-ao",
      layouts: [...mutable.layouts, {arrayStride: 4, stepMode: "vertex",
        attributes: [{shaderLocation: 4, offset: 0, format: "float32"}]}],
      channels: {...mutable.channels, vertexAo: true},
    } : mutable;
    const variant = prefix +
      (panel ? "panel-" : "") +
      (visualQuality?.forwardStudio && phong && !mapMask && !geometryColors && !instances &&
        options.depthWrite === false && options.depthTest !== false && alphaMode === "OPAQUE" &&
        !raster.blend && mutable?.source.type === "PlaneGeometry" ? "catcher-" : "") +
      (phong ? "phong-" : "") +
      (toon ? "toon-" : "") +
      (matcap ? "matcap-" : "") +
      (flat ? "flat-" : "") +
      (noSurface ? "no-surface-" : "") +
      (coated ? "coat-" : "") +
      (derivative ? "derivative-" : "") +
      (options.packedNormalMap ? "packed-rg-" : "") +
      (coordinateMask ? `uv-${coordinateMask}-` : "") +
      (channelKey ? `channels-${channelKey}-` : "") +
      attributeVariant + (mutable ? geometryVariant(layout, geometryColors, instances) : "");
    const textureKey =
      instancing && (mapMask || coated)
        ? mutableClearcoat ? {} : groupKey(textures) +
          (coated ? "/coat:" + [...new Uint32Array(coatData.buffer)].join(",") : "")
        : null;
    const coatReserve = coated && !sharedGroups?.has(textureKey) ? COAT_BYTES : 0;
    const lightReserve =
      lit && !lightBuffer
        ? lightBytes + (clusters?.FORWARD_GRID_BYTES ?? 0) + (shadows ? shadowBytes : 0) + environmentBytes
        : 0;
    if (
      (instancing ? 0 : allocatedBytes + (vertexAo?.data.byteLength ?? 0)) + (data?.byteLength ?? 0) + lightReserve + coatReserve >
      maxBytes
    )
      fail("ANIMATION_RENDER_LIMIT", "Material buffers exceed byte budget");
    let surfaceData = vertexAo?.data ?? null,
      surfaceBuffer = null,
      textureGroup = null,
      coatBuffer = null;
    for (const slot of mapSlots(mapMask & ~coordinateMask & ~generatedMask)) {
      const channel = (channelKey >>> (slot * 2)) & 3;
      if (mutable ? !mutable.channels[channel ? 'uv' + channel : 'uv'] : texCoords === null)
        fail("ANIMATION_RENDER_GEOMETRY", "Material textures require their selected UV coordinates");
    }
    if (!mutable && !noSurface && attributeVariant !== "plain") {
      limit("maxVertexBuffers", 2);
      limit("maxVertexAttributes", 5);
      const bytes = gpu.vertexCount * surfaceWords * 4;
      limit("maxBufferSize", bytes);
      limit("maxVertexBufferArrayStride", surfaceWords * 4);
      if (
        (instancing ? 0 : allocatedBytes) +
          (data?.byteLength ?? 0) +
          lightReserve +
          coatReserve +
          bytes >
        maxBytes
      )
        fail("ANIMATION_RENDER_LIMIT", "Surface/index buffers exceed byte budget");
      if (texCoords !== null) array(texCoords, gpu.vertexCount * 2, "UV coordinates");
      let width = 0;
      if (vertexColors !== null) {
        width = vertexColors.length / gpu.vertexCount;
        if (width !== 3 && width !== 4)
          fail("ANIMATION_RENDER_SHAPE", "Vertex colors require RGB or RGBA per vertex");
        array(vertexColors, gpu.vertexCount * width, "Vertex colors");
      }
      surfaceData = new Float32Array(gpu.vertexCount * surfaceWords);
      for (let v = 0; v < gpu.vertexCount; v++) {
        for (let c = 0; c < 2; c++) surfaceData[v * surfaceWords + c] = texCoords?.[v * 2 + c] ?? 0;
        for (let c = 0; c < 4; c++) {
          const value = c < width ? vertexColors[v * width + c] : 1;
          if (value < 0 || ((c === 3 || lit) && value > 1))
            fail("ANIMATION_RENDER_VALUE", "Invalid linear vertex color");
          surfaceData[v * surfaceWords + 2 + c] = value;
        }
        for (let i = 0; i < coordinates.length; i++) {
          const { values, transform: t } = coordinates[i],
            u = values[v * 2],
            w = values[v * 2 + 1];
          surfaceData[v * surfaceWords + 6 + i * 2] = t[0] * u + t[2] * w + t[4];
          surfaceData[v * surfaceWords + 7 + i * 2] = t[1] * u + t[3] * w + t[5];
        }
      }
      for (const v of surfaceData)
        if (!Number.isFinite(v)) fail("ANIMATION_RENDER_VALUE", "Surface attributes exceed f32");
    }
    const extent = mutable ? mutable.indexBuffer ? mutable.indexCount : mutable.vertexCount
      : indices === null ? gpu.vertexCount : indices.length;
    const plans = instancing ? [bufferPlan(data, INDEX), bufferPlan(surfaceData, VERTEX)] : null;
    if (
      instancing &&
      allocatedBytes +
        lightReserve +
        coatReserve +
        plans.reduce((sum, p) => sum + (p && !p.existing ? p.bytes.length : 0), 0) >
        maxBytes
    ) {
      fail("ANIMATION_RENDER_LIMIT", "Unique material buffers exceed byte budget");
    }
    let indexLease = null,
      surfaceLease = null,
      textureLease = null;
    const retireMaterial = () => {
      if (instancing) {
        releaseBuffer(indexLease);
        releaseBuffer(surfaceLease);
        releaseGroup(textureLease);
      } else {
        forget(indexBuffer);
        forget(surfaceBuffer);
        forget(coatBuffer);
      }
    };
    pendingMeshes++;
    try {
      const needsVariant = deferFixed || variant !== "plain";
      if (data || surfaceData || lit || mutable || needsVariant) {
        const lightsReady = lit ? ensureLighting() : Promise.resolve();
        const ready = needsVariant ? prepareVariants(variant, lit) : Promise.resolve();
        const allocated = scoped(device, () => {
          if (instancing) {
            indexLease = acquireBuffer(plans[0], "indices");
            indexBuffer = indexLease?.buffer ?? null;
            surfaceLease = acquireBuffer(plans[1], "surface");
            surfaceBuffer = surfaceLease?.buffer ?? null;
          } else
            for (const [values, usage, name] of [
              [data, INDEX, "indices"],
              [surfaceData, VERTEX, "surface"],
            ])
              if (values) {
                const buffer = remember(
                  device.createBuffer({
                    label: `${label}/${name}`,
                    size: values.byteLength,
                    usage,
                    mappedAtCreation: true,
                  }),
                  values.byteLength,
                );
                if (name === "indices") indexBuffer = buffer;
                else surfaceBuffer = buffer;
                new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(values.buffer));
                buffer.unmap();
              }
          if (mapMask || coated) {
            const key = textureKey,
              existing = sharedGroups?.get(key);
            if (existing) {
              textureLease = existing;
              textureLease.refs++;
              textureGroup = existing.group;
            } else {
              if (coated) {
                if (allocatedBytes + COAT_BYTES > maxBytes)
                  fail("ANIMATION_RENDER_LIMIT", "Clearcoat buffer exceeds byte budget");
                coatBuffer = remember(
                  device.createBuffer({
                    label: `${label}/clearcoat`,
                    size: COAT_BYTES,
                    usage: UNIFORM | (mutableClearcoat ? COPY_DST : 0),
                    mappedAtCreation: true,
                  }),
                  COAT_BYTES,
                );
                if (instancing) textureLease = { key, group: null, coatBuffer, refs: 1 };
                new Float32Array(coatBuffer.getMappedRange()).set(coatData);
                coatBuffer.unmap();
              }
              textureGroup = device.createBindGroup({
                label,
                layout: textureLayouts.get(layoutKey),
                entries: [
                  ...mapSlots(mapMask).flatMap((slot) => [
                    { binding: mapBinding(slot), resource: textures[slot].sampler },
                    { binding: mapBinding(slot) + 1, resource: textures[slot].view },
                  ]),
                  ...(coated
                    ? [{ binding: 16, resource: { buffer: coatBuffer, size: COAT_BYTES } }]
                    : []),
                ],
              });
              if (instancing) textureLease = { key, group: textureGroup, coatBuffer, refs: 1 };
            }
          }
        });
        await waitForGpuWork(Promise.all([allocated.errors, ready, lightsReady, drawArenaReady]), stopped);
      } else if (drawArenaReady) await waitForGpuWork(drawArenaReady, stopped);
      live();
      const latest = deformerShape(gpu, device);
      if (mutable && latest.signature !== mutable.signature)
        fail("ANIMATION_RENDER_GEOMETRY", "Geometry layout changed during material registration");
      if (instances && instanceAttributesSnapshot(instanceHandle, device).signature !== instances.signature)
        fail("ANIMATION_RENDER_GEOMETRY", "Instance layout changed during material registration");
      // Use the validated layout and this owner's attachments. Later
      // registrations still compute their full key and await validation.
      if (fixedMaterials.length && geometryLayoutIds.size < maxMeshes && opaqueFront && mutable?.channels.normal &&
          !instances && !topologyKey && !flat && !toon && !matcap && !coated && !derivative && !channelKey && !coordinateMask) {
        preparePalette(mutable, prefix);
      }
      if (instancing) {
        indexLease = publishBuffer(indexLease);
        indexBuffer = indexLease?.buffer ?? null;
        surfaceLease = publishBuffer(surfaceLease);
        surfaceBuffer = surfaceLease?.buffer ?? null;
        textureLease = publishGroup(textureLease);
        textureGroup = textureLease?.group ?? null;
      }
      const record = {
        gpu,
        geometrySignature: mutable?.signature ?? null,
        vertexAo,
        instanceHandle,
        instanceSignature: instances?.signature ?? null,
        rgba,
        doubleSided: side === "double",
        alphaMode,
        alphaCutoff,
        alphaTest,
        raster,
        hizCompare: depthTest && depthWrite !== false && colorWrite && alphaMode !== "BLEND" &&
          !raster.blend && !raster.stencil && !raster.bias.depthBias && !raster.bias.depthBiasSlopeScale
          ? DEPTH_COMPARE[comparison] : null,
        blended: raster.blend === undefined ? alphaMode === "BLEND" : raster.blend !== null,
        extent,
        indexBuffer,
        indexFormat,
        variant,
        pipelines: preparedPipelines(variant, lit, alphaMode === "BLEND", side === "double"),
        transform,
        mapDefaults,
        mapFields,
        uvExcluded: toon ? 2 : 0,
        // The legacy surface stream always binds at slot 1. Mutable geometry
        // owns that slot, so append the private stream after all its buffers.
        surfaceBuffer: vertexAo ? null : surfaceBuffer,
        aoBuffer: vertexAo ? surfaceBuffer : null,
        textureGroup,
        panel,
        // Only this rigid variant can bound the filtered roughness by
        // the draw factor. Solid grain starts just above 0.055.
        plainPlane: surfaceLight?.singlePlane && mode === 2 && mutable && !flat && !coated &&
          !instances && !mapMask && topology === "triangles",
        planeGrain: !(geometryColors && mutable?.channels.colorSize),
        lit,
        mode,
        metallic,
        roughness,
        specular,
        physical,
        shininess,
        emission,
        mapMask,
        normalScale,
        occlusionStrength,
        disposed: false,
      };
      const registeredVertexCount = gpu.vertexCount;
      const mesh = Object.freeze({
        get instanceCount() { return instanceHandle === null ? 1 : instanceAttributesSnapshot(instanceHandle, device).instanceCount; },
        get vertexCount() { return mutable ? gpu.vertexCount : registeredVertexCount; },
        get indexCount() { return mutable ? bufferGeometrySnapshot(gpu, device).indexCount : indices === null ? 0 : extent; },
        get disposed() {
          return record.disposed || disposed;
        },
        /** Submit all prior uses before changing this handle's material. Cached
         * bundles retain the binding, never an old copy of its buffer contents.
         * Partial updates preserve omitted fields; this is not a per-draw override.
         */
        setClearcoat(parameters) {
          live();
          if (record.disposed) fail("ANIMATION_RENDER_DISPOSED", "Mesh is disposed");
          if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot update clearcoat during submission");
          if (!mutableClearcoat) fail("ANIMATION_RENDER_OPTIONS", "Enable mutableClearcoat at registration");
          busy = true;
          try {
            // Host input failures leave the renderer reusable and issue no writes.
            const next = snapshotAnimationClearcoat(parameters, !!(mapMask & 128), coatData, fail);
            if (next.every((v, i) => Object.is(v, coatData[i]))) return mesh;
            let issued;
            try {
              issued = scoped(device, () => device.queue.writeBuffer(textureLease?.coatBuffer ?? coatBuffer, 0, next));
              if (issued.error) throw issued.error;
              const work = [completion, issued.errors, device.queue.onSubmittedWorkDone()];
              completion = waitForGpuWork(Promise.all(work), lost).then(
                () => { if (terminal) throw terminal; },
                error => { terminal ??= error; bundleCache?.clear(); throw terminal; },
              );
              completion.catch(() => {});
              coatData.set(next);
            } catch (error) {
              issued?.errors.catch(() => {});
              terminal ??= error;
              bundleCache?.clear();
              throw terminal;
            }
            return mesh;
          } finally { busy = false; }
        },
        dispose() {
          if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot dispose a mesh during submission");
          if (!record.disposed) {
            record.disposed = true;
            records.delete(record);
            bundleCache?.clear();
            retireMaterial();
          }
        },
      });
      owned.set(mesh, record);
      records.add(record);
      return mesh;
    } catch (error) {
      retireMaterial();
      throw error;
    } finally {
      pendingMeshes--;
    }
  }
  function copyShadowLayers(encoder, {source, destination, width, height, indices}) {
    for (const z of indices) {
      const origin = {x: 0, y: 0, z};
      encoder.copyTextureToTexture({texture: source, origin}, {texture: destination, origin},
        {width, height, depthOrArrayLayers: 1});
    }
  }
  // Shadow capture supplies prepared depth passes only. Each logical use
  // gets a separate arena slot, even for one caster seen by all cameras.
  function renderDepthLayers(layers, copies) {
    if (format !== null || renderBundles || !layers.length)
      fail("ANIMATION_RENDER_OPTIONS", "Expected direct depth layers");
    if (layers.reduce((sum, layer) => sum + layer.draws.length, 0) > maxDraws) {
      // Retain the per-layer capacity and submission order for large scenes.
      for (let i = 0; i < layers.length; i++) {
        if (copies?.before === i) {
          const encoder = device.createCommandEncoder({label: `${label}/static-to-working`});
          copyShadowLayers(encoder, copies);
          device.queue.submit([encoder.finish()]);
        }
        render(layers[i]);
      }
      return renderer;
    }
    const draws = layers.flatMap(layer => layer.draws);
    return render({...layers[0], draws}, null, {layers, copies});
  }
  function render(frame, continueScene = null, depthPlan = null) {
    live();
    if ((!mrtGbuffer && !visualQuality?.forwardStudio) || typeof continueScene !== "function") continueScene = null;
    if (busy) fail("ANIMATION_RENDER_REENTRANT", "Render submission cannot be reentered");
    busy = true;
    let usedCommands = 0;
    try {
      keys(frame, RENDER_FRAME_KEYS, "frame");
      const globalPlanes = snapshotAnimationClipping(frame.clippingPlanes, maxClippingPlanes);
      if (!clipping && globalPlanes.length)
        fail("ANIMATION_RENDER_OPTIONS", "Enable clipping before supplying planes");
      const {
        colorView,
        depthSlice,
        depthView,
        resolveTarget,
        viewProjection,
        draws,
        loadOp = "clear",
        storeOp = "store",
        depthLoadOp = "clear",
        depthStoreOp = "store",
        clearColor = [0, 0, 0, 0],
        clearDepth = 1,
        stencilLoadOp = depthLoadOp,
        stencilStoreOp = "store",
        clearStencil = 0,
        clearStencilMask = 0xff,
        clearAttachmentsBeforeScissor = false,
        viewport = null,
        drawViewports,
        drawViewProjections,
        scissor = null,
        lighting = null,
        shadow: frameShadow = null,
        environment: frameEnvironment = null,
        fog: fogInput = null,
        renderBundles: useBundles = renderBundles,
      } = frame;
      const colorViews = frame.colorViews ?? (colorView ? [colorView] : []);
      if (!Array.isArray(colorViews) || colorViews.length !== colorFormats.length || colorViews.some(view => !view))
        fail("ANIMATION_RENDER_ATTACHMENT", "Color attachments must match the pipeline layout");
      const resolveTargets = frame.resolveTargets ?? colorViews.map((_, index) => index === 0 ? resolveTarget : undefined),
        clearColors = frame.clearColors ?? colorViews.map(() => clearColor),
        loadOps = frame.loadOps ?? colorViews.map(() => loadOp);
      if (!Array.isArray(resolveTargets) || resolveTargets.length !== colorFormats.length ||
          !Array.isArray(clearColors) || clearColors.length !== colorFormats.length ||
          !Array.isArray(loadOps) || loadOps.length !== colorFormats.length ||
          loadOps.some(op => !["clear", "load"].includes(op)) ||
          colorView != null && colorView !== colorViews[0] || resolveTarget != null && resolveTarget !== resolveTargets[0])
        fail("ANIMATION_RENDER_ATTACHMENT", "Color attachments, resolves, load ops and clear values must match the pipeline layout");
      if (depthSlice !== undefined && (!Number.isSafeInteger(depthSlice) || depthSlice < 0 || depthSlice > 0xffffffff ||
          sampleCount !== 1 || colorViews.length === 0 || resolveTargets.some(Boolean)))
        fail("ANIMATION_RENDER_ATTACHMENT", "Volume slices require a nonnegative integer and single-sample color attachments");
      if (typeof useBundles !== "boolean" || (useBundles && !renderBundles))
        fail("ANIMATION_RENDER_OPTIONS", "Enable renderer renderBundles before using bundled frames");
      if (
        (format === null && (colorView || resolveTarget)) ||
        (depthFormat && !depthView) ||
        (!depthFormat && depthView) ||
        (sampleCount === 1 && resolveTargets.some(Boolean))
      )
        fail("ANIMATION_RENDER_ATTACHMENT", "Attachment configuration differs from pipeline");
      if (!["clear", "load"].includes(loadOp) || !["clear", "load"].includes(depthLoadOp))
        fail("ANIMATION_RENDER_ATTACHMENT", "Invalid load operation");
      if (!["store", "discard"].includes(storeOp) || !["store", "discard"].includes(depthStoreOp))
        fail("ANIMATION_RENDER_ATTACHMENT", "Invalid store operation");
      if (typeof clearAttachmentsBeforeScissor !== "boolean")
        fail("ANIMATION_RENDER_ATTACHMENT", "clearAttachmentsBeforeScissor must be boolean");
      if (!stencilAttachment && (frame.stencilLoadOp !== undefined || frame.stencilStoreOp !== undefined || frame.clearStencil !== undefined || frame.clearStencilMask !== undefined))
        fail("ANIMATION_RENDER_ATTACHMENT", "Stencil controls require a depth-stencil attachment");
      if (stencilAttachment) {
        if (!["clear", "load"].includes(stencilLoadOp)) fail("ANIMATION_RENDER_ATTACHMENT", "Invalid stencil load operation");
        if (!["store", "discard"].includes(stencilStoreOp)) fail("ANIMATION_RENDER_ATTACHMENT", "Invalid stencil store operation");
        integer(clearStencil, 0, 255, "clear stencil");
        integer(clearStencilMask, 0, 255, "clear stencil mask");
      }
      if (!colorTarget.integer) color(clearColor, format?.endsWith('float') === true);
      for (const [index, value] of clearColors.entries()) {
        array(value, 4, "Attachment clear value");
        const target = colorTargets[index];
        if (target.integer) {
          const min = target.componentType === 'i32' ? -2147483648 : 0;
          const max = target.componentType === 'i32' ? 2147483647 : 4294967295;
          if (value.some(component => Math.trunc(component) < min || Math.trunc(component) > max))
            fail("ANIMATION_RENDER_VALUE", "Integer attachment clear values exceed the component range");
        } else if (value.some(component => !Number.isFinite(Math.fround(component))))
            fail("ANIMATION_RENDER_VALUE", "Attachment clear values must be finite f32");
      }
      finite(clearDepth, "Clear depth");
      if (clearDepth < 0 || clearDepth > 1)
        fail("ANIMATION_RENDER_RANGE", "Clear depth must be in [0,1]");
      // A collapsed setViewOffset can produce infinities and NaNs. Native
      // node draws carry their own camera uniforms. Keep the public matrix
      // and check every consumer of the separate fixed projection.
      arrayStorage(viewProjection, 16, "View-projection matrix");
      let nonfiniteProjection = false;
      for (let i = 0; i < 16; i++) {
        const value = viewProjection[i];
        if (Number.isFinite(value)) continue;
        if (typeof value !== "number" || !nodePrograms || depthPlan || surfaceLight || "hizCull" in frame)
          finite(value, "View-projection matrix");
        nonfiniteProjection = true;
      }
      if (!Array.isArray(draws) || draws.length > maxDraws)
        fail("ANIMATION_RENDER_LIMIT", "Draw list exceeds capacity");
      let shadow = frameShadow, environmentInput = frameEnvironment;
      if (receiverMasks) {
        // Snapshot each flag once. Do not sample or validate a map if none
        // of the draws would have selected it in the split-pass route.
        let any = 0;
        for (let i = 0; i < draws.length; i++) {
          const draw = draws[i];
          const s = shadows && draw?.receiveShadow, e = environment && draw?.receiveEnvironment;
          if (typeof s !== "boolean" || typeof e !== "boolean")
            fail("ANIMATION_RENDER_OPTIONS", "Expected explicit light receiver flags");
          const mask = (s && shadow ? 1 : 0) | (e && environmentInput ? 2 : 0);
          receiverMasks[i] = mask;
          any |= mask;
        }
        if (!(any & 1)) shadow = null;
        if (!(any & 2)) environmentInput = null;
      }
      if (viewport !== null) validateViewport(viewport);
      if (drawViewports !== undefined) {
        if (useBundles || !Array.isArray(drawViewports) || drawViewports.length !== draws.length)
          fail("ANIMATION_RENDER_OPTIONS", "Per-draw viewports require one viewport per direct draw");
        for (const value of drawViewports) validateViewport(value);
      }
      if (drawViewProjections !== undefined && (!drawViewports || !Array.isArray(drawViewProjections) ||
          drawViewProjections.length !== draws.length || fogInput !== null))
        fail("ANIMATION_RENDER_OPTIONS", "Per-draw projections require one unfogged view per direct draw");
      if (scissor !== null) {
        array(scissor, 4, "Scissor");
        for (const v of scissor) integer(v, 0, 0xffffffff, "scissor component");
      }
      if (fogInput !== null && !fog)
        fail("ANIMATION_RENDER_OPTIONS", "Enable renderer fog before supplying frame fog");
      const fogWords = fog ? fogReceiver.packAnimationFog(fogInput) : null;
      const dependencies = new Set();
      let usesLighting = false;
      if (lighting !== null) {
        packLighting(lighting, lightWords, indirectLights, threeLights, lightCapacity, visualQuality?.bulbHighlights,
          visualQuality?.forwardStudio && threeLights);
        if (visualQuality?.forwardStudio && threeLights && lighting.viewMatrix) {
          // Respect low-key rooms lit only by local lamps and dim skylight.
          // Derive the rig from this frame's uploaded radiance, never mutate scene lights.
          const minimum = 0.08, ramp = 1.2;
          const shadowedKey = shadow !== null && !spotShadowMode;
          let daylight = 0, skyChroma = 0, sunR = 0, sunG = 0, sunB = 0;
          for (let i = 0; i < lightWords[4]; i++) {
            const k = 12 + 16 * i;
            if (lightWords[k + 3] === 0 || lightWords[k + 3] >= 3)
              daylight = Math.max(daylight, lightWords[k], lightWords[k + 1], lightWords[k + 2]);
            if (lightWords[k + 3] === 4) {
              // Both halves of a hemisphere can set the color of shadows.
              // Use radiance so a disabled or very dim light has no veto.
              for (let offset = k; offset <= k + 4; offset += 4) {
                const r = lightWords[offset], g = lightWords[offset + 1], b = lightWords[offset + 2];
                skyChroma = Math.max(skyChroma, Math.max(r, g, b) - Math.min(r, g, b));
              }
            }
            if (shadowedKey && lightWords[k + 3] === 0) {
              sunR += lightWords[k];
              sunG += lightWords[k + 1];
              sunB += lightWords[k + 2];
            }
          }
          // A pipeline can support IBL while its panorama is still loading.
          // Reduce the fallback fill only when this pass has a bound map.
          lightWords[6] = lightWords[4] ? Math.min(1, Math.max(0, (daylight - minimum) / ramp)) : environmentInput ? 0.12 : 0.6;
          // Fade the camera-relative rig and its attenuation of the original
          // light together as the sky tint rises above the low-light floor.
          if (skyChroma > 0) lightWords[6] *= minimum / (minimum + skyChroma);
          // Let the actual sun set the contrast outdoors. As the sky's
          // bounded solar radiance rises, retire the camera-relative fill
          // and its direct-light attenuation together, once per view.
          if (lighting.daylight !== undefined) {
            const solar = Math.max(0, Math.min(1, finite(lighting.daylight, "Daylight") * 1.5));
            lightWords[6] *= 1 - 0.88 * solar * solar * (3 - 2 * solar);
          }
          // Directional lights use vector.xyz for their axis. Pack their RGB
          // share into the unused direction.xyz once per view. A dim sun next
          // to a bright sky only controls a fraction of the full Studio key.
          if (shadowedKey && lightWords[6] > 0) {
            const fullKey = minimum + ramp;
            for (let i = 0; i < lightWords[4]; i++) {
              const k = 12 + 16 * i;
              if (lightWords[k + 3] !== 0) continue;
              lightWords[k + 4] = lightWords[k] / Math.max(fullKey, sunR);
              lightWords[k + 5] = lightWords[k + 1] / Math.max(fullKey, sunG);
              lightWords[k + 6] = lightWords[k + 2] / Math.max(fullKey, sunB);
            }
          }
        }
        if (visualQuality !== null && frame.mipLodBias !== undefined) {
          const bias = finite(frame.mipLodBias, "Texture mip-LOD bias");
          lightWords[7] = Math.max(-2.0, Math.min(0.0, bias));
        }
      }
      if (shadow !== null && (!shadows || lighting === null))
        fail(
          "ANIMATION_RENDER_SHADOW",
          "Enable shadows and provide lighting before receiving a map",
        );
      const projected =
        shadow === null
          ? null
          : csm3ShadowMode
            ? packCsm3Shadow(device, shadow, lightWords, shadowWords, fail)
            : packProjectedShadow(device, shadow, lightWords, shadowWords, fail, spotShadowMode);
      // A one-based layer in the spare vector word survives clustered list
      // compaction. packLighting clears the entire packet on every use.
      if (projected && spotShadowMode) {
        for (let layer = 0; layer < shadow.spots.length; layer++)
          lightWords[8 + shadowWords[layer * 24 + 16] * 16 + 3] = layer + 1;
      }
      if (
        projected &&
        [depthView, ...colorViews, ...resolveTargets].includes(projected.snapshot.view)
      ) {
        fail("ANIMATION_RENDER_SHADOW", "A sampled shadow map cannot also be a frame attachment");
      }
      if (environmentInput !== null && (!environment || lighting === null))
        fail(
          "ANIMATION_RENDER_ENVIRONMENT",
          "Enable environment lighting and provide a frame camera",
        );
      const ambient =
        environmentInput === null
          ? null
          : environmentReceiver.packAnimationEnvironment(
              device,
              environmentInput,
              environmentWords,
              fail,
            );
      if (
        ambient &&
        ["diffuseView", "specularView", "brdfView"].some((key) =>
          [...colorViews, depthView, ...resolveTargets].includes(ambient.snapshot[key]),
        )
      ) {
        fail(
          "ANIMATION_RENDER_ENVIRONMENT",
          "Sampled environment views cannot also be frame attachments",
        );
      }
      programs.begin(draws.length);
      nodePrograms?.begin();
      const frameLighting = (projected ? 1 : 0) | (ambient ? 2 : 0);
      let usedLightingModes = 0;
      if (!fixedUniformPlan) fixedUniformAllocator?.begin();
      let fixedDrawIndex = 0;
      let firstCoreOffset = -1, lastCoreOffset = -1;
      let depthLayer = 0, depthEnd = depthPlan?.layers[0].draws.length;
      for (let i = 0; i < draws.length; i++) {
        const input = owned.has(draws[i]) ? { mesh: draws[i] } : draws[i];
        const programRecord = owned.get(input?.mesh);
        const command = commands[i] ?? (commands[i] = {});
        usedCommands = i + 1;
        command.source = input?.source;
        command.cullIndirect = null;
        if (drawViewports && (drawViewProjections ? programRecord?.nodeProgram || programRecord?.program ||
            programRecord?.lit : !programRecord?.nodeProgram))
          fail("ANIMATION_RENDER_OPTIONS", "Viewports require native node draws or unlit draws with per-view projections");
        if (programRecord?.nodeProgram) {
          keys(input, ["mesh", "first", "count", "instanceCount", "firstInstance", "nodeUniforms", "nodeResources", "nodeIndirect", "frontFaceCW", "nodeRangeCaptured", "source"], "node program draw", receiverMasks);
          if (programRecord.disposed) fail("ANIMATION_RENDER_MESH", "Mesh is not live in this renderer");
          if (input.nodeRangeCaptured !== undefined && typeof input.nodeRangeCaptured !== "boolean")
            fail("ANIMATION_RENDER_OPTIONS", "nodeRangeCaptured must be boolean");
          command.program = null;
          command.firstInstance = 0;
          nodePrograms.stage(programRecord, input, command, drawViewports !== undefined);
          dependencies.add(programRecord.gpu);
          continue;
        }
        if (nonfiniteProjection)
          fail("ANIMATION_RENDER_VALUE", "View-projection matrix must be finite");
        if (programRecord?.program) {
          keys(input, ["mesh", "first", "count", "programUniforms", "frontFaceCW", "instanceCount", "programDrawRange", "programRangeCaptured", "programRangeGroup", "source"], "program draw", receiverMasks);
          if (programRecord.disposed) fail("ANIMATION_RENDER_MESH", "Mesh is not live in this renderer");
          const geometry = programs.stage(programRecord, input, command);
          if (input.source?.trimProgramInstances && command.instanceCount > 512 && command.count > 0 &&
              !frame.occlusion && (!frame.operations || frame.operations.canEncodeDirectly?.())) {
            const span = programInstanceRange(programRecord, input, geometry, command.instanceCount);
            if (span) {
              command.firstInstance = span.count ? span.first : command.instanceCount;
              command.instanceCount = span.count;
            }
          }
          dependencies.add(programRecord.gpu);
          continue;
        }
        keys(input, CORE_DRAW_KEYS, "draw", receiverMasks);
        if (input.flipShadowSide !== undefined && (format !== null || typeof input.flipShadowSide !== "boolean"))
          fail("ANIMATION_RENDER_OPTIONS", "flipShadowSide is a depth-only boolean");
        const record = owned.get(input.mesh);
        if (!record || record.disposed)
          fail("ANIMATION_RENDER_MESH", "Mesh is not live in this renderer");
        const rasterUse = snapshotAnimationRasterUse(record.raster, input);
        const gpu = record.gpu;
        const geometry = deformerShape(gpu, device);
        if (geometry && geometry.signature !== record.geometrySignature)
          fail("ANIMATION_RENDER_GEOMETRY", "Geometry layout changed; register its new material layout");
        const instances = record.instanceHandle === null ? null : instanceAttributesSnapshot(record.instanceHandle, device);
        if (instances && instances.signature !== record.instanceSignature)
          fail("ANIMATION_RENDER_GEOMETRY", "Instance layout changed; register its new material layout");
        const world = array(input.worldMatrix ?? gpu.worldMatrix, 16, "World matrix");
        if (world[3] !== 0 || world[7] !== 0 || world[11] !== 1 - 1 || world[15] !== 1)
          fail("ANIMATION_RENDER_VALUE", "World matrix must be affine");
        const rgba = color(input.baseColor ?? record.rgba);
        let uniformOffset = i * stride;
        if (createUniformPageAllocator) {
          if (!fixedUniformAllocator) {
            let candidate, plan = null;
            try {
              candidate = createUniformPageAllocator({alignment, maxBytes: arenaBytes});
              if (!candidate || ['addPages', 'allocate', 'begin', 'dispose'].some(name => typeof candidate[name] !== 'function'))
                fail("ANIMATION_RENDER_OPTIONS", "Uniform page allocator has an invalid interface");
              // This buffer completed GPU validation before renderer publication.
              // Reserve complete slots so storage instance indices stay integral.
              candidate.addPages(Uint32Array.of(arenaBytes));
              candidate.begin();
              if (typeof candidate.allocateRun === 'function') {
                const run = candidate.allocateRun(stride, maxDraws);
                if (run === null) fail("ANIMATION_RENDER_LIMIT", "Draw uniform allocator exhausted the fixed plan capacity");
                const {pageIndex, offset, stride: step, count} = run ?? {};
                if (pageIndex !== 0 || !Number.isSafeInteger(offset) || offset < 0 || offset % alignment ||
                    step !== stride || count !== maxDraws || offset + count * step > arenaBytes ||
                    instancing && offset % stride)
                  fail("ANIMATION_RENDER_VALUE", "Uniform allocator returned an invalid fixed draw plan");
                plan = Object.freeze({offset, stride: step, count});
              }
            } catch (error) {
              if (typeof candidate?.dispose === 'function') candidate.dispose();
              throw error;
            }
            fixedUniformAllocator = candidate;
            fixedUniformPlan = plan;
          }
          let pageIndex;
          if (fixedUniformPlan) {
            // The immutable one-page layout is reused only after the preceding
            // commands were submitted or discarded. Program draws do not consume
            // these slots, and no source getter is read early to count them.
            if (fixedDrawIndex >= fixedUniformPlan.count)
              fail("ANIMATION_RENDER_LIMIT", "Fixed draw plan exhausted the frame capacity");
            pageIndex = 0;
            uniformOffset = fixedUniformPlan.offset + fixedDrawIndex * fixedUniformPlan.stride;
          } else {
            const slice = fixedUniformAllocator.allocate(stride);
            if (slice === null) fail("ANIMATION_RENDER_LIMIT", "Draw uniform allocator exhausted the frame capacity");
            pageIndex = slice?.pageIndex; uniformOffset = slice?.offset;
          }
          fixedDrawIndex++;
          if (pageIndex !== 0 || !Number.isSafeInteger(uniformOffset) || uniformOffset < 0 ||
              uniformOffset % alignment || instancing && uniformOffset % stride ||
              uniformOffset + stride > arenaBytes || lastCoreOffset !== -1 && uniformOffset < lastCoreOffset + stride)
            fail("ANIMATION_RENDER_VALUE", "Uniform allocator returned an invalid draw slice");
        }
        const offset = uniformOffset / 4;
        // Only actual fixed uses consume the page. Preserve already staged
        // packets without reading later draws or replaying their getters.
        if (uniformOffset + stride > staged.byteLength) {
          const full = new Float32Array(arenaBytes / 4);
          full.set(staged);
          staged = full;
        }
        if (firstCoreOffset === -1) firstCoreOffset = uniformOffset;
        lastCoreOffset = uniformOffset;
        if (mrtGbuffer) {
          const start = offset + motionOffset / 4;
          if (input.motionClip) {
            staged.set(array(input.motionClip.current, 16, "Current unjittered clip"), start);
            staged.set(array(input.motionClip.previous, 16, "Previous unjittered clip"), start + 16);
          } else staged.fill(0, start, start + 32);
        }
        if (depthPlan) {
          while (i >= depthEnd) depthEnd += depthPlan.layers[++depthLayer].draws.length;
        }
        const projection = depthPlan ? depthPlan.layers[depthLayer].viewProjection :
          drawViewProjections ? array(drawViewProjections[i], 16, "Draw projection") : viewProjection;
        for (let column = 0; column < 4; column++)
          for (let row = 0; row < 4; row++) {
            const value =
              projection[row] * world[column * 4] +
              projection[4 + row] * world[column * 4 + 1] +
              projection[8 + row] * world[column * 4 + 2] +
              projection[12 + row] * world[column * 4 + 3];
            if (!Number.isFinite(Math.fround(value)))
              fail("ANIMATION_RENDER_VALUE", "Clip matrix overflows f32");
            staged[offset + column * 4 + row] = value;
          }
        if (clipping) {
          packAnimationClipping(globalPlanes, input.clippingPlanes, input.clipIntersection === undefined ? false : input.clipIntersection,
            staged, offset + UNIFORM_BYTES / 4, maxClippingPlanes);
          for (let k = 0; k < 16; k++) {
            if (!Number.isFinite(Math.fround(world[k])))
              fail("ANIMATION_RENDER_VALUE", "World transform exceeds f32");
            staged[offset + 32 + k] = world[k];
          }
        } else if (input.clippingPlanes !== undefined || input.clipIntersection !== undefined) {
          fail("ANIMATION_RENDER_OPTIONS", "Enable clipping before supplying draw planes");
        }
        staged.set(rgba, offset + 16);
        if (input.alphaCutoff !== undefined && !record.alphaTest)
          fail("ANIMATION_RENDER_OPTIONS", "Alpha cutoff override requires alpha testing");
        const cutoff = finite(input.alphaCutoff ?? record.alphaCutoff, "Alpha cutoff");
        if (cutoff < 0 || cutoff > 1) fail("ANIMATION_RENDER_VALUE", "Alpha cutoff must be in [0,1]");
        staged[offset + 20] = record.alphaTest ? cutoff : -1;
        if (input.hashedAlphaFrame !== undefined && input.hashedAlphaFrame !== null) {
          if (visualQuality?.hashedAlpha !== true || record.alphaMode === "BLEND")
            fail("ANIMATION_RENDER_OPTIONS", "hashedAlphaFrame requires hashedAlpha renderer support and non-BLEND draw");
          const hf = finite(input.hashedAlphaFrame, "Hashed alpha frame");
          staged[offset + 21] = hf < 0 ? -1 : -(2 + (Math.trunc(hf) % 64));
        } else {
          staged[offset + 21] = record.alphaMode === "BLEND" ? 1 : 0;
        }
        const useUv = input.uvTransform ?? record.transform;
        const uv = useUv === UV_IDENTITY ? UV_IDENTITY : uvTransform(useUv);
        staged[offset + 24] = uv[0]; staged[offset + 25] = uv[2]; staged[offset + 26] = uv[4]; staged[offset + 27] = 0;
        staged[offset + 28] = uv[1]; staged[offset + 29] = uv[3]; staged[offset + 30] = uv[5]; staged[offset + 31] = 0;
        if (textureTransforms) {
          const maps = input.mapTransforms;
          if (!record.mapMask && maps === undefined && uv === UV_IDENTITY) {
            staged.set(identityMaps, offset + uvOffset / 4);
          } else {
            const overrides = snapshotAnimationMapTransforms(maps, record.mapFields, record.mapMask, record.uvExcluded, uvSlots);
            packAnimationMapTransforms(record.mapDefaults, overrides, uv, staged, offset + uvOffset / 4);
          }
        } else if (input.mapTransforms !== undefined) {
          fail("ANIMATION_RENDER_OPTIONS", "Enable textureTransforms before supplying draw map transforms");
        }
        const determinant =
          world[0] * (world[5] * world[10] - world[9] * world[6]) -
          world[4] * (world[1] * world[10] - world[9] * world[2]) +
          world[8] * (world[1] * world[6] - world[5] * world[2]);
        finite(determinant, "World determinant");
        if (input.occlusionStrength !== undefined && !(record.mapMask & 16))
          fail("ANIMATION_RENDER_OPTIONS", "Occlusion strength requires an occlusion map");
        if (input.normalScale !== undefined && !(record.mapMask & 4))
          fail("ANIMATION_RENDER_OPTIONS", "Normal scale requires a normal map");
        if (record.mapMask & 128 && !(record.mapMask & 4))
          staged[offset + 31] = determinant < 0 ? -1 : 1;
        let normalScaleY;
        if (record.mapMask & 4) {
          const scale = input.normalScale === undefined ? record.normalScale : normalScalePair(input.normalScale);
          normalScaleY = scale[1];
          staged[offset + 27] = scale[0];
          staged[offset + 31] = determinant < 0 ? -1 : 1;
        }
        if (
          ((!record.lit || record.mode === 6) && input.emissiveFactor !== undefined) ||
          (record.mode !== 2 &&
            (input.metallicFactor !== undefined || input.roughnessFactor !== undefined)) ||
          (record.mode !== 3 && input.shininess !== undefined) ||
          (!record.physical && (input.ior !== undefined || input.specularIntensity !== undefined ||
            (record.mode !== 3 && input.specularColor !== undefined)))
        ) {
          fail("ANIMATION_RENDER_OPTIONS", "Draw parameters do not apply to shading model");
        }
        if (threeLights) staged.set(record.physical ? physicalSpecular(input, record.physical) : PHYSICAL_SPECULAR_DEFAULT, offset + physicalOffset / 4);
        if (pennerSssEnabled) {
          const sp = input.sssParams;
          const sBase = offset + sssOffset / 4;
          if (sp && sp.length === 12) staged.set(sp, sBase);
          else {
            staged[sBase] = 0; staged[sBase + 1] = 0; staged[sBase + 2] = 1; staged[sBase + 3] = 0.35;
            staged[sBase + 4] = 0; staged[sBase + 5] = 0; staged[sBase + 6] = 0; staged[sBase + 7] = 4;
            staged.fill(0, sBase + 8, sBase + 12);
          }
        }
        if (record.lit) {
          if (lighting === null)
            fail("ANIMATION_RENDER_LIGHT", "Lit draws require explicit frame lighting");
          if (record.mode !== 6 && rgba.some((v) => v > 1))
            fail("ANIMATION_RENDER_VALUE", "Lit reflectance factors must be in [0,1]");
          for (let k = 0; k < 16; k++) {
            if (!Number.isFinite(Math.fround(world[k])))
              fail("ANIMATION_RENDER_VALUE", "World transform exceeds f32");
            staged[offset + 32 + k] = world[k];
          }
          packNormal(world, determinant, staged, offset + 48);
          // Only xyz is read from affine products. Reuse the unused bottom
          // row of this private copy, keeping the clip transform untouched.
          if (surfaceLight) staged[offset + 35] = surfaceLight.chart(input.source?.object);
          // Untextured, non-room draws have no UV map transforms. Reuse
          // their two rows for exactly the sky seen by this camera.
          if (record.panel) {
            const simple = geometry.vertexCount === record.panel.vertices && geometry.indexCount === record.panel.indices;
            const sky = simple ? input.source?.daylight : null;
            staged[offset + 35] = sky ? 1 : 0;
            if (sky) {
              // Unmapped affine padding. A negative half-height restricts
              // the shade to matching emitters. The third column stores
              // shop height for batches or a stable room seed for single
              // panes, independent of camera sorting and automatic batching.
              const {windowRows, paneHeight, desc, object} = input.source;
              staged[offset + 39] = paneHeight ? -paneHeight : windowRows?.shopRow != null ? 2 :
                windowRows || desc?.[0]?.glazing ? 1 : 0;
              staged[offset + 43] = desc?.[0]?.glazing && object && !object.isInstancedMesh
                ? (Math.imul(object.id, 0x9e3779b1) >>> 0) * (53 / 4294967296)
                : windowRows?.shopRow ?? 0;
              for (let k = 0; k < 4; k++) staged[offset + 24 + k] = sky[8 + k];
              for (let k = 0; k < 3; k++) staged[offset + 28 + k] = sky[12 + k];
              staged[offset + 31] = sky[7];
              // The affine transform only consumes xyz. Preserve the
              // unattenuated key for glazing's own reflected cloud field.
              staged[offset + 47] = 1 - (input.source.cloudShade ?? 0);
            }
          }
          if (visualQuality?.forwardStudio && (record.mapMask & 1)) {
            const finish = input.source?.desc?.[0]?.finish ?? 0;
            const grid = finish && surfaceLight?.tileGrid?.(input.source.object);
            staged[offset + 39] = grid >= 2 ? grid : finish;
          }
          // Phong stores specular G at 55. Its normal-mapped draws can use
          // affine word 43 instead, since only unmapped panels need it.
          if (record.mapMask & 4) staged[offset + (record.mode === 3 ? 43 : 55)] = normalScaleY;
          if (visualQuality?.forwardStudio && record.mode === 2 && (record.mapMask & 4))
            staged[offset + 59] = input.source?.desc?.[0]?.roughnessBinding?.roughnessMode ?? 0;
          if (record.mapMask & 16) {
            const strength = finite(
              input.occlusionStrength ?? record.occlusionStrength,
              "Occlusion strength",
            );
            if (strength < 0 || strength > 1)
              fail("ANIMATION_RENDER_VALUE", "Occlusion strength must be in [0,1]");
            staged[offset + 51] = strength;
          }
          const metallic = finite(input.metallicFactor ?? record.metallic, "Metallic factor"),
            roughness = finite(input.roughnessFactor ?? record.roughness, "Roughness factor");
          const emission = array(input.emissiveFactor ?? record.emission, 3, "Emissive factor");
          if (
            metallic < 0 ||
            metallic > 1 ||
            roughness < 0 ||
            roughness > 1 ||
            emission.some((v) => v < 0 || !Number.isFinite(Math.fround(v)))
          )
            fail("ANIMATION_RENDER_VALUE", "Invalid material factors");
          staged[offset + 22] = record.mode;
          staged[offset + 23] = metallic;
          staged.set(emission, offset + 60);
          staged[offset + 63] = roughness;
          if (record.mode === 3) {
            const specular = specularColor(input.specularColor ?? record.specular);
            // Word 51 remains AO strength. Specular R uses the non-PBR metallic
            // word; G/B use named matrix padding. Every logical use has its own
            // 256-byte slice, including instanced and bundled submissions.
            staged[offset + 23] = specular[0];
            staged[offset + 55] = specular[1];
            staged[offset + 59] = specular[2];
            staged[offset + 63] = phongShininess(input.shininess ?? record.shininess);
          }
          usesLighting = true;
        } else if (visualQuality !== null) {
          const bias = frame.mipLodBias !== undefined ? finite(frame.mipLodBias, "Texture mip-LOD bias") : 0;
          staged[offset + 63] = Math.max(-2.0, Math.min(0.0, bias));
        }
        const extent = geometry ? geometry.indexBuffer ? geometry.indexCount : geometry.vertexCount : record.extent;
        let first = integer(input.first ?? 0, 0, extent, "draw start");
        let count = integer(input.count ?? extent - first, 0, extent - first, "draw count");
        if (geometry) {
          const end = Math.min(first + count, geometry.drawRange.first + geometry.drawRange.count);
          first = Math.max(first, geometry.drawRange.first);
          count = Math.max(0, end - first);
        }
        if (record.vertexAo) {
          staged[offset + 51] = first === 0 && count === extent &&
            record.vertexAo.active(input.source?.object, world) ? 1 : 0;
        }
        command.record = record;
        command.uniformOffset = uniformOffset;
        command.program = null;
        command.nodeProgram = null;
        command.blendConstant = rasterUse.blendConstant;
        command.stencilReference = rasterUse.stencilReference;
        command.first = first;
        command.count = count;
        command.vertexBuffers = record.vertexAo ? [...geometry.vertexBuffers, record.aoBuffer] :
          instances ? [...geometry.vertexBuffers, ...instances.vertexBuffers] : geometry?.vertexBuffers ?? [gpu.vertexBuffer];
        command.instanceCount = instances?.instanceCount ?? null;
        command.instanceBindGroup = instances ? (instancing ? instanceBindGroup : bindGroup) : null;
        command.indexBuffer = geometry ? geometry.indexBuffer : record.indexBuffer;
        command.indexFormat = geometry ? geometry.indexFormat : record.indexFormat;
        const reflected = (determinant < 0) !== (!record.doubleSided && input.flipShadowSide === true);
        const mode = receiverMasks ? receiverMasks[i] : frameLighting;
        if (record.lit) usedLightingModes |= 1 << mode;
        command.pipeline = record.pipelines[mode * 2 + Number(reflected)];
        if (surfaceLight?.singlePlane && staged[offset + 35] === 0 && record.mode === 2 && count) {
          const r = staged[offset + 63];
          const grain = record.planeGrain && r > 0.055 && staged[offset + 21] <= 0 &&
            !staged[offset + 60] && !staged[offset + 61] && !staged[offset + 62];
          surfaceLight.planeRoughness(record.plainPlane && !grain && geometry?.constantNormal?.()
            ? Math.max(0.0525, r) : 1);
        }
        surfaceLight?.collect?.(command, input.source?.object, geometry, world, rgba, instances);
        // The room and reflection collectors above need the whole source.
        // Use this pass's actual f32 clip matrix (including jitter and Z
        // convention) only for the fixed, direct vertex-fetch command.
        command.firstInstance = 0;
        if (instances && input.trimInstances === true && count > 0 && trimInstanceEnds(instances.instanceCount, count) &&
            !frame.occlusion && !frame.hizCull?.objectBounds?.[i] &&
            (!frame.operations || frame.operations.canEncodeDirectly?.())) {
          // Keep smaller draws contiguous, including shadow draws.
          const large = instances.instanceCount > 512;
          const receivers = large && format === null && count * instances.instanceCount >= 32768 ? frame.receiverPlanes : null;
          const trialCount = large && trialInstanceGaps && record.alphaMode === "OPAQUE" && record.hizCompare &&
            !record.alphaTest && !record.blended && !record.raster.key && !input.clippingPlanes?.length ? count : 0;
          const span = instances.visibleInstances?.(geometry, staged, offset, instances.instanceCount, receivers, trialCount, !large);
          if (span) {
            command.instanceSpans=span.spans;
            command.firstInstance = span.count ? span.first : instances.instanceCount;
            command.instanceCount = span.count;
          }
        }
        if (motionPipelines?.has(command.pipeline)) {
          if (record.surfaceBuffer) command.vertexBuffers.push(record.surfaceBuffer);
          command.vertexBuffers.push(input.motionClip?.buffer ?? instances?.vertexBuffers[0] ?? gpu.vertexBuffer);
        } else if (mrtGbuffer && (instances || !geometry)) {
          // Vertex layout has no available history slot. Force camera fallback.
          const start = offset + motionOffset / 4;
          staged.fill(0, start, start + 32);
        }
        dependencies.add(gpu);
        if (record.instanceHandle !== null) dependencies.add(record.instanceHandle);
      }
      nodePrograms?.validateCommands(commands, draws.length);
      projected?.check();
      ambient?.check();
      let submittedDrawCalls = 0;
      let phaseDone;
      const submitted = scoped(device, () => {
        if (lastCoreOffset !== -1 && lastCoreOffset + stride > drawBufferBytes) growDrawBuffer(draws.length);
        // Native resources were admitted/snapshotted with every logical draw.
        // Create changed mixed bind groups only inside the submission scope.
        nodePrograms?.prepare();
        if (
          (usedLightingModes & (1 << 1)) &&
          (shadowView !== projected.snapshot.view || shadowSampler !== projected.snapshot.sampler)
        ) {
          const { view, sampler } = projected.snapshot;
          shadowGroup = device.createBindGroup({
            label,
            layout: lightingLayouts.shadow,
            entries: [
              { binding: 0, resource: { buffer: lightBuffer, size: lightBytes } },
              ...(clusterGrid?.entries ?? []),
              ...surfaceEntries,
              { binding: 1, resource: { buffer: shadowBuffer, size: shadowBytes } },
              { binding: 2, resource: view },
              { binding: 3, resource: sampler },
            ],
          });
          shadowView = view;
          shadowSampler = sampler;
        }
        // Modes 0/1 are direct and shadowed, 2/3 add the environment.
        // Only build bind groups for combinations present in this pass.
        for (let mode = 2; mode <= 3; mode++) {
          if (!(usedLightingModes & (1 << mode))) continue;
          const shadowed = mode === 3,
            snapshot = ambient.snapshot,
            view = shadowed ? projected.snapshot.view : undefined,
            sampler = shadowed ? projected.snapshot.sampler : undefined;
          let cached = environmentGroups.get(shadowed);
          if (
            !cached ||
            cached.snapshot !== snapshot ||
            cached.view !== view ||
            cached.sampler !== sampler
          ) {
            const group = device.createBindGroup({
              label,
              layout: lightingLayouts.environment.get(shadowed),
              entries: [
                { binding: 0, resource: { buffer: lightBuffer, size: lightBytes } },
                ...(clusterGrid?.entries ?? []),
                ...surfaceEntries,
                ...(shadowed
                  ? [
                      {
                        binding: 1,
                        resource: { buffer: shadowBuffer, size: shadowBytes },
                      },
                      { binding: 2, resource: view },
                      { binding: 3, resource: sampler },
                    ]
                  : []),
                { binding: 4, resource: { buffer: environmentBuffer, size: environmentBytes } },
                { binding: 5, resource: snapshot.sampler },
                { binding: 6, resource: snapshot.diffuseView },
                { binding: 7, resource: snapshot.specularView },
                { binding: 8, resource: snapshot.brdfView },
              ],
            });
            cached = { snapshot, view, sampler, group };
            environmentGroups.set(shadowed, cached);
          }
        }
        const groupFor = mode => mode < 2 ? (mode ? shadowGroup : lightGroup) : environmentGroups.get(mode === 3)?.group;
        const frameLightGroup = groupFor(frameLighting);
        if (receiverMasks && (usedLightingModes & ~(1 << frameLighting))) {
          for (let i = 0; i < draws.length; i++) {
            if (commands[i].record.lit) commands[i].lightGroup = groupFor(receiverMasks[i]);
          }
        }
        const encoder = device.createCommandEncoder({ label });
        const tiled = usesLighting && projected && shadowTiles?.(encoder, shadowBuffer, projected.snapshot, shadowWords);
        if (usesLighting && clusterGrid) clusterGrid.encode(encoder, lightWords);
        if (usesLighting && surfaceLight) surfaceLight.encode(encoder, viewProjection, maxBytes - allocatedBytes);

        // F3D-VQ2.28: Optional 2-phase GPU frustum + conservative Hi-Z occlusion culling
        const hizCullSpec = frame.hizCull ?? null;
        let hizCullPlan = null;
        if (
          hizCullSpec?.culler &&
          !hizCullSpec.culler.disposed &&
          hizCullSpec.depthTexture &&
          depthFormat &&
          sampleCount === 1 &&
          depthStoreOp === "store" &&
          storeOp === "store" &&
          !frame.occlusion &&
          draws.length >= 2 &&
          Array.isArray(hizCullSpec.objectBounds)
        ) {
          const culler = hizCullSpec.culler;
          const allowFirstInst = culler.hasIndirectFirstInstance;
          const cullObjects = [];
          const cullDrawIndices = [];
          // Recovery draws run after the entire first pass. Never move one
          // across an overlay, blend, stencil effect or nonstandard depth
          // operation, even when that later draw has no culling bounds.
          let occlusionStart = draws.length;
          while (occlusionStart > 0) {
            const cmd = commands[occlusionStart - 1];
            if (cmd.program || cmd.nodeProgram) break;
            const compare = cmd.record?.hizCompare;
            if (hizCullSpec.reversedZ
              ? compare !== "greater" && compare !== "greater-equal"
              : compare !== "less" && compare !== "less-equal") break;
            occlusionStart--;
          }
          for (let ci = 0; ci < draws.length; ci++) {
            const cmd = commands[ci];
            const b = hizCullSpec.objectBounds[ci];
            if (!b || !cmd || cmd.program || cmd.nodeProgram || cmd.record?.alphaMode === "BLEND" || cmd.record?.blended === true || cmd.count <= 0) {
              continue;
            }
            const native = cmd.instanceCount != null;
            const firstInst = instancing && !native ? ci : 0;
            if (firstInst !== 0 && !allowFirstInst) continue;
            const instCnt = native ? cmd.instanceCount : 1;
            if (!(instCnt > 0)) continue;
            // CULL_FLAG_VISIBLE (1) | CULL_FLAG_OCCLUSION_TEST (2) | CULL_FLAG_NON_INDEXED (16)
            const flags = 1 | (ci >= occlusionStart ? 2 : 0) | (cmd.indexBuffer ? 0 : 16);
            cullObjects.push({
              boundSphere: b.boundSphere,
              aabbHalfExtents: b.aabbHalfExtents,
              indexCount: cmd.count,
              firstIndex: cmd.first,
              baseVertex: 0,
              objectSlot: firstInst,
              flags,
              instanceCount: instCnt,
            });
            cullDrawIndices.push(ci);
          }
          if (cullObjects.length >= 2) {
            const p1 = culler.encodePass1(encoder, {
              objects: cullObjects,
              curViewProj: hizCullSpec.curViewProj ?? viewProjection,
              curViewZRow: hizCullSpec.curViewZRow,
              depthWidth: hizCullSpec.depthWidth,
              depthHeight: hizCullSpec.depthHeight,
              texWidth: hizCullSpec.texWidth ?? hizCullSpec.depthTexture.width,
              texHeight: hizCullSpec.texHeight ?? hizCullSpec.depthTexture.height,
              near: hizCullSpec.near ?? 0.1,
              far: hizCullSpec.far ?? 1000.0,
              reversedZ: Boolean(hizCullSpec.reversedZ),
              orthographic: Boolean(hizCullSpec.orthographic),
              depthBias: hizCullSpec.depthBias ?? 0.02,
            });
            for (let s = 0; s < cullDrawIndices.length; s++) {
              commands[cullDrawIndices[s]].cullIndirect = { buffer: p1.indirectBuffer, offset: s * p1.stride };
            }
            // A frustum-only pass has no deferred draws to recover.
            const recover = p1.needsPass2 && cullDrawIndices.at(-1) >= occlusionStart;
            hizCullPlan = { culler, spec: hizCullSpec, cullDrawIndices, recover };
          }
        }
        // GL clears honor the scissor test; native WebGPU load-op clears cover
        // the whole attachment, even when later draws use a scissor rectangle.
        const stencilClear = stencilAttachment && stencilLoadOp === "clear" && clearStencilMask !== 0;
        const maskedStencilClear = stencilAttachment && stencilLoadOp === "clear" && clearStencilMask !== 0xff;
        const scissoredClear = !clearAttachmentsBeforeScissor && scissor !== null &&
          ((format !== null && loadOp === "clear") || (depthFormat && depthLoadOp === "clear") || stencilClear);
        if (scissoredClear || maskedStencilClear && stencilClear) {
          // Its own pass, ahead of the frame's, so no pass state leaks into draws.
          const clearDescriptor = {label: `${label}/scissor-clear`,
            timestampWrites: frame.timestamp?.writes(),
            colorAttachments: colorViews.map(view => ({view, ...(depthSlice === undefined ? {} : {depthSlice}), loadOp: "load", storeOp: "store"})),
            ...(depthFormat ? {depthStencilAttachment: {view: depthView, depthLoadOp: "load", depthStoreOp: "store",
              ...(stencilAttachment ? {stencilLoadOp: "load", stencilStoreOp: "store"} : {})}} : {})};
          const clearPass = frame.operations ? frame.operations.backend.beginRender(frame.operations.context, encoder, clearDescriptor)
            : encoder.beginRenderPass(clearDescriptor);
          if (scissoredClear) clearPass.setScissorRect(...scissor);
          // A full-target partial stencil clear leaves color/depth load ops in
          // the main pass. The default clear viewport covers the attachment,
          // even when the following source draw selects a smaller viewport.
          scissorClear(clearPass, scissoredClear ? scissor : null, {colors: scissoredClear && format !== null && loadOp === "clear" ? clearColors : null,
            depth: scissoredClear && depthFormat && depthLoadOp === "clear" ? clearDepth : null,
            stencil: stencilClear ? clearStencil : null, stencilMask: clearStencilMask});
          if (frame.operations) frame.operations.backend.finishRender(frame.operations.context, clearPass);
          else clearPass.end();
        }
        const queryPlan = frame.occlusion?.session.plan(frame.occlusion.objects, exposeAnimationCommands(commands), draws.length);
        const descriptor = {
          label,
          timestampWrites: frame.timestamp?.writes(),
          ...(queryPlan ? {occlusionQuerySet: queryPlan.querySet} : {}),
          colorAttachments: colorViews.map((view, index) => ({view,
            ...(depthSlice === undefined ? {} : {depthSlice}),
            ...(resolveTargets[index] ? {resolveTarget: resolveTargets[index]} : {}),
            loadOp: scissoredClear ? "load" : loadOps[index], storeOp,
            clearValue: {r: clearColors[index][0], g: clearColors[index][1], b: clearColors[index][2], a: clearColors[index][3]},
          })),
          ...(depthFormat
            ? {
                depthStencilAttachment: {
                  view: depthView,
                  depthLoadOp: scissoredClear ? "load" : depthLoadOp,
                  depthStoreOp,
                  depthClearValue: clearDepth,
                  ...(stencilAttachment ? {stencilLoadOp: scissoredClear || maskedStencilClear ? "load" : stencilLoadOp, stencilStoreOp, stencilClearValue: clearStencil} : {}),
                },
              }
            : {}),
        };
        if (depthPlan?.copies?.before === 0) copyShadowLayers(encoder, depthPlan.copies);
        const pass = frame.operations ? frame.operations.backend.beginRender(frame.operations.context, encoder, descriptor)
          : encoder.beginRenderPass(descriptor);
        if (viewport) pass.setViewport(...viewport);
        if (scissor) pass.setScissorRect(...scissor);
        const aerialFrame = aerialBlendEnabled ? (frame.aerialPerspective ?? null) : null;
        let frameBindGroup = bindGroup;
        let frameInstanceBindGroup = instanceBindGroup;
        if (aerialBlendEnabled) {
          if (aerialFrame?.view && aerialFrame?.scaleView && aerialFrame?.sampler) {
            const fView = aerialFrame.froxelView ?? aerialFallback3dView;
            aerialWords[0] = Math.max(1, aerialFrame.width || 1);
            aerialWords[1] = Math.max(1, aerialFrame.height || 1);
            aerialWords[2] = aerialFrame.near ?? 0.1;
            aerialWords[3] = aerialFrame.far ?? 200;
            aerialWords[4] = aerialFrame.applyAerial === false ? 0.0 : 1.0;
            aerialWords[5] = aerialFrame.orthographic ? 1.0 : 0.0;
            aerialWords[6] = aerialFrame.reversedZ ? 1.0 : 0.0;
            aerialWords[7] = aerialFrame.froxelActive ? 1.0 : 0.0;
            aerialWords[8] = aerialFrame.froxelNear ?? 0.25;
            aerialWords[9] = aerialFrame.froxelFar ?? 96.0;
            aerialWords[10] = aerialFrame.froxelGridD ?? 48;
            aerialWords[11] = 0;
            if (!aerialGroupCache || aerialGroupCache.view !== aerialFrame.view || aerialGroupCache.scaleView !== aerialFrame.scaleView || aerialGroupCache.sampler !== aerialFrame.sampler || aerialGroupCache.froxelView !== fView) {
              aerialGroupCache = {
                view: aerialFrame.view,
                scaleView: aerialFrame.scaleView,
                sampler: aerialFrame.sampler,
                froxelView: fView,
                group: device.createBindGroup({
                  label: `${label}/aerial-bg`,
                  layout: uniformLayout,
                  entries: [
                    { binding: 0, resource: { buffer: uniformBuffer, size: instancing ? arenaBytes : packetBytes } },
                    ...fogBindingEntries(),
                    ...aerialBindingEntries(aerialFrame.view, aerialFrame.scaleView, aerialFrame.sampler, fView),
                    ...pennerSssBindingEntries(),
                  ],
                }),
              };
            }
            frameBindGroup = aerialGroupCache.group;
            if (instanceUniformLayout) {
              if (!aerialInstanceGroupCache || aerialInstanceGroupCache.view !== aerialFrame.view || aerialInstanceGroupCache.scaleView !== aerialFrame.scaleView || aerialInstanceGroupCache.sampler !== aerialFrame.sampler || aerialInstanceGroupCache.froxelView !== fView) {
                aerialInstanceGroupCache = {
                  view: aerialFrame.view,
                  scaleView: aerialFrame.scaleView,
                  sampler: aerialFrame.sampler,
                  froxelView: fView,
                  group: device.createBindGroup({
                    label: `${label}/aerial-inst-bg`,
                    layout: instanceUniformLayout,
                    entries: [
                      { binding: 0, resource: { buffer: uniformBuffer, size: packetBytes } },
                      ...fogBindingEntries(),
                      ...aerialBindingEntries(aerialFrame.view, aerialFrame.scaleView, aerialFrame.sampler, fView),
                      ...pennerSssBindingEntries(),
                    ],
                  }),
                };
              }
              frameInstanceBindGroup = aerialInstanceGroupCache.group;
            }
            for (let k = 0; k < draws.length; k++) {
              if (commands[k]?.instanceBindGroup) commands[k].instanceBindGroup = instancing ? frameInstanceBindGroup : frameBindGroup;
            }
          } else {
            aerialWords.fill(0);
            if (aerialFrame?.clampOnly) aerialWords[7] = 2;
          }
        }
        // Bundle keys record structural inputs only. Live uploads still precede
        // the consuming submit, including when presentation finishes this pass.
        const firstCount = depthPlan ? depthPlan.layers[0].draws.length : draws.length;
        submittedDrawCalls = encodeAnimationRenderSpans(pass, commands, firstCount, {
          bindGroup: frameBindGroup, lightGroup: frameLightGroup, stride, instancing, drawViewports, queryIndices: queryPlan?.indices, operations: frame.operations,
        }, useBundles && frameBindGroup === bindGroup && frameInstanceBindGroup === instanceBindGroup && !hizCullPlan ? bundleCache : null);
        if (frame.operations) frame.operations.backend.finishRender(frame.operations.context, pass);
        else pass.end();
        if (depthPlan) {
          let start = firstCount;
          for (let i = 1; i < depthPlan.layers.length; i++) {
            if (depthPlan.copies?.before === i) copyShadowLayers(encoder, depthPlan.copies);
            const layer = depthPlan.layers[i];
            const next = encoder.beginRenderPass({label, colorAttachments: [],
              depthStencilAttachment: {...descriptor.depthStencilAttachment, view: layer.depthView, depthLoadOp: layer.depthLoadOp}});
            submittedDrawCalls += encodeAnimationRenderSpans(next, commands, layer.draws.length, {start, bindGroup, stride, instancing});
            next.end();
            start += layer.draws.length;
          }
        }
        if (hizCullPlan) {
          const { culler, spec, cullDrawIndices, recover } = hizCullPlan;
          if (recover) {
            const p2 = culler.encodePass2Disocclusion(encoder, {
              depthTexture: spec.depthTexture,
              objectCount: cullDrawIndices.length,
              curViewProj: spec.curViewProj ?? viewProjection,
              curViewZRow: spec.curViewZRow,
              depthWidth: spec.depthWidth,
              depthHeight: spec.depthHeight,
              near: spec.near ?? 0.1,
              far: spec.far ?? 1000.0,
              reversedZ: Boolean(spec.reversedZ),
              orthographic: Boolean(spec.orthographic),
              logarithmicDepthBuffer: Boolean(spec.logarithmicDepthBuffer),
              logarithmicDepthMode: spec.logarithmicDepthMode ?? "webgpu",
              depthBias: spec.depthBias ?? 0.02,
            });
            for (let s = 0; s < cullDrawIndices.length; s++) {
              commands[cullDrawIndices[s]].cullIndirect = { buffer: p2.indirectBuffer, offset: s * p2.stride };
            }
            const pass2Desc = {
              label: `${label}/hiz-disocclusion-pass2`,
              timestampWrites: frame.timestamp?.writes(),
              colorAttachments: colorViews.map((view, index) => ({
                view,
                ...(depthSlice === undefined ? {} : { depthSlice }),
                ...(resolveTargets[index] ? { resolveTarget: resolveTargets[index] } : {}),
                loadOp: "load",
                storeOp,
              })),
              depthStencilAttachment: {
                view: depthView,
                depthLoadOp: "load",
                depthStoreOp,
                ...(stencilAttachment ? { stencilLoadOp: "load", stencilStoreOp } : {}),
              },
            };
            const pass2 = frame.operations
              ? frame.operations.backend.beginRender(frame.operations.context, encoder, pass2Desc)
              : encoder.beginRenderPass(pass2Desc);
            if (viewport) pass2.setViewport(...viewport);
            if (scissor) pass2.setScissorRect(...scissor);
            encodeAnimationRenderSpans(pass2, commands, draws.length, {
              bindGroup: frameBindGroup, lightGroup: frameLightGroup, stride, instancing, onlyCullIndirect: true, operations: frame.operations,
            }, null);
            if (frame.operations) frame.operations.backend.finishRender(frame.operations.context, pass2);
            else pass2.end();
          }
          for (let s = 0; s < cullDrawIndices.length; s++) {
            commands[cullDrawIndices[s]].cullIndirect = null;
          }
          culler.encodeFinishOpaque(encoder, {
            depthTexture: spec.depthTexture,
            curViewProj: spec.curViewProj ?? viewProjection,
            curViewZRow: spec.curViewZRow,
            depthWidth: spec.depthWidth,
            depthHeight: spec.depthHeight,
            near: spec.near ?? 0.1,
            far: spec.far ?? 1000.0,
            reversedZ: Boolean(spec.reversedZ),
            orthographic: Boolean(spec.orthographic),
            logarithmicDepthBuffer: Boolean(spec.logarithmicDepthBuffer),
            logarithmicDepthMode: spec.logarithmicDepthMode ?? "webgpu",
          });
        }
        queryPlan?.resolve(encoder);
        const command = continueScene ? null : encoder.finish();
        // Node/ESSL programs upload their own arenas. Core packets use the same
        // selected offsets as their bindings/bundles, while omitting unused ends
        // (or the entire core upload for a frame containing only program draws).
        if (firstCoreOffset !== -1)
          device.queue.writeBuffer(
            uniformBuffer,
            firstCoreOffset,
            staged,
            firstCoreOffset / 4,
            (lastCoreOffset - firstCoreOffset + packetBytes) / 4,
          );
        // Reset disabled frames too: a prior fogged submission must not leak
        // into a later unfogged span. Queue writes precede their consuming submit.
        if (fog) device.queue.writeBuffer(fogBuffer, 0, fogWords);
        if (aerialBlendEnabled) device.queue.writeBuffer(aerialBuffer, 0, aerialWords);
        programs.write();
        nodePrograms?.write();
        if (usesLighting) device.queue.writeBuffer(lightBuffer, 0, lightWords);
        if (usesLighting && projected)
          device.queue.writeBuffer(shadowBuffer, 0, shadowWords, 0, tiled ? SHADOW_UNIFORM_BYTES / 4 : shadowWords.length);
        if (usesLighting && ambient)
          device.queue.writeBuffer(environmentBuffer, 0, environmentWords);
        if (continueScene) phaseDone = continueScene(encoder);
        else if (glRows) submitCanvasDraw(device.queue, command, descriptor);
        else device.queue.submit([command]);
      });
      frame.timestamp?.validate(submitted.errors);
      if (submitted.error) {
        submitted.errors.catch(() => {});
        terminal ??= submitted.error;
        bundleCache?.clear();
        throw terminal;
      }
      if (usesLighting && projected) dependencies.add(projected.map);
      if (usesLighting && ambient) dependencies.add(ambient.map);
      let work;
      try {
        const queueDone = phaseDone ?? device.queue.onSubmittedWorkDone();
        const fence = {device, done: queueDone};
        work = [
          completion,
          submitted.errors,
          queueDone,
          ...[...dependencies].map((gpu) => gpu.whenIdle(fence)),
        ];
        // The draw has submitted every sampled target use. An encoder
        // continuation instead owns the eventual submission and its fence.
        if (frame.operations?.targetRead)
          frame.operations.targetRead.fence = continueScene ? null : fence;
      } catch (error) {
        submitted.errors.catch(() => {});
        terminal ??= error;
        bundleCache?.clear();
        throw terminal;
      }
      const encodedGrid = usesLighting && clusterGrid;
      completion = waitForGpuWork(Promise.all(work), lost).then(
        () => {
          if (terminal) throw terminal;
          if (encodedGrid) encodedGrid.confirmBuild();
        },
        (error) => {
          terminal ??= error;
          bundleCache?.clear();
          throw terminal;
        },
      );
      completion.catch(() => {});
      version += depthPlan?.layers.length ?? 1;
      drawCount = draws.length;
      drawCallCount = submittedDrawCalls;
      return renderer;
    } finally {
      nodePrograms?.releaseStaging();
      // A small pass after a large one touches only its own slots. Include a
      // partially staged command when a later input getter throws.
      const recycle = nodePrograms && canRecycleNodeBindings(commands);
      for (let i = 0; i < usedCommands; i++) {
        const command = commands[i];
        if (recycle && command.nodeProgram) nodePrograms.releaseCommand(command);
        else command.nodeProgram = null;
        command.record = null;
        command.pipeline = null;
        command.lightGroup = undefined;
        // Bundle identity includes both fields, even when the next use is
        // an ordinary draw with no native starting instance or argument buffer.
        command.firstInstance = 0;
        command.instanceSpans = null;
        command.nodeIndirect = null;
        command.vertexBuffers = null;
        command.indexBuffer = null;
        command.indexFormat = null;
        command.instanceBindGroup = null;
        command.uniformOffset = null;
        command.program = null;
        command.source = null;
        command.cullIndirect = null;
      }
      busy = false;
    }
  }
  const renderer = Object.freeze({
    format,
    colorFormats,
    depthFormat,
    sampleCount,
    shadows,
    environment,
    fog,
    indirectLights,
    threeLights,
    instancing,
    renderBundles,
    textureTransforms,
    alphaMaps,
    mrtGbuffer,
    drawLightReceivers: mixedLighting,
    get colorPassCount() { return version ? 1 : 0; },
    get bundleDiagnostics() { return bundleCache?.diagnostics ?? null; },
    clearRenderBundles() {
      live();
      if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot clear bundles during submission");
      bundleCache?.clear();
      return renderer;
    },
    addMesh,
    addProgramMeshImmediate,
    prepareNodeDraws,
    getShader(mesh) {
      live();
      const record = owned.get(mesh);
      if (!record || record.disposed) fail("ANIMATION_RENDER_DISPOSED", "Shader inspection requires a live mesh owned by this renderer");
      const source = record.shaderSource ?? shaderSources.get(record.variant);
      // Return the actual module strings, including both entry points when the
      // fixed material owner compiles one WGSL module for its two stages.
      return {fragmentShader: source.fragment, vertexShader: source.vertex};
    },
    render(frame, continueScene) { return render(frame, continueScene); },
    renderDepthLayers,
    get drawCallCount() {
      return drawCallCount;
    },
    get allocatedBytes() {
      return allocatedBytes - (uniformBuffer ? arenaBytes - drawBufferBytes : 0) + (surfaceLight?.cacheBytes ?? 0);
    },
    get version() {
      return version;
    },
    get drawCount() {
      return drawCount;
    },
    get nodeDrawCapacity() {
      return nodePrograms?.drawCapacity ?? 0;
    },
    get meshCount() {
      return records.size;
    },
    get disposed() {
      return disposed;
    },
    get failed() {
      return terminal !== null;
    },
    async whenIdle() {
      live();
      await waitForGpuWork(completion, stopped);
      live();
      return renderer;
    },
    dispose() {
      if (busy) fail("ANIMATION_RENDER_REENTRANT", "Cannot dispose during submission");
      if (!disposed) {
        disposed = true;
        rejectDisposed(new AnimationRenderError("ANIMATION_RENDER_DISPOSED", "Animation renderer has been disposed"));
        records.clear();
        release();
      }
    },
  });
  return renderer;
}
