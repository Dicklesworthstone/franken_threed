/** Source ShaderMaterial / RawShaderMaterial programs on the new WebGPU backend.
 *
 * threeProgramSources() reproduces r186 WebGLProgram's source assembly for the
 * parameters a ShaderMaterial can reach (WebGLPrograms.getParameters): precision
 * block, SHADER_TYPE/NAME, material.defines, instancing/fog/vertex-attribute
 * defines, built-in uniform/attribute declarations, ESSL 3.00 conversion macros,
 * #include resolution against the live ShaderChunk, light/clipping count
 * substitution and `#pragma unroll_loop` unrolling, tone-mapping and output
 * encoding functions. The resulting GLSL is what WebGLRenderer would hand to the
 * driver; essl_wgsl.mjs compiles it.
 *
 * threeProgramRaster() maps material state with WebGLState semantics (blend
 * table, BACK culling with frontFace flips for BackSide / negative determinant,
 * depth/color masks), because ShaderMaterial is a WebGLRenderer feature.
 *
 * packThreeProgramUniforms() writes current uniform values (built-ins from the
 * camera/object, material.uniforms otherwise; undeclared values stay zero, as GL
 * leaves them) into the reflected uniform-buffer layout every frame.
 *
 * Not admitted yet (explicit errors): material.lights, skinning, morph targets,
 * batching, clipping planes, uniformsGroups, custom
 * extensions, onBeforeCompile hooks. No performance claim.
 */
import {compileEsslProgram} from './essl_wgsl.mjs';
import {threeUniformGroupState} from './three_uniform_group_state.mjs';
import {SHADER_IDS, replaceLightNums, webglParameters, webglProgramSources, webglLights, webglMaterialUniforms, refreshWebGLMaterialUniforms, materialNeedsLights} from './three_webgl_program.mjs';
import {createGpuProgramGeometry, programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {studioEnvironmentEdit, studioGlassEdit, surfaceLightingEdits} from './visual_preset.mjs';
import {animationDfgHalves} from './animation_dfg.mjs';
import {threeProgramStencil} from './three_program_stencil.mjs';

export class ThreeProgramError extends Error {
  constructor(code, message) { super(`THREE_PROGRAM_${code}: ${message}`); this.name = 'ThreeProgramError'; this.code = 'THREE_PROGRAM_' + code; }
}
const fail = (code, message) => { throw new ThreeProgramError(code, message); };

/** Admission of a source program material/object pair on this backend. */
export function inspectThreeProgram(T, material, object) {
  const builtin = SHADER_IDS[material?.type] !== undefined;
  if (!material?.isShaderMaterial && !builtin) fail('SOURCE', 'Expected a ShaderMaterial, RawShaderMaterial or ShaderLib material');
  if (material.isShaderMaterial && (typeof material.vertexShader !== 'string' || typeof material.fragmentShader !== 'string')) fail('SOURCE', 'Program sources must be strings');
  if (object.isSkinnedMesh && !(object.skeleton instanceof T.Skeleton)) fail('OBJECT', 'Skinned program objects need their skeleton');
  if (material.extensions?.clipCullDistance || material.extensions?.multiDraw) fail('EXTENSION', 'Program extensions are not admitted');
}

// The program path owns cube-environment materials, including their PMREM
// lookup. Add reflected area lights in view space before clearcoat and fog.
// Run only on a program cache miss, and identically during pretranslation.
export function studioStandardFragment(fragment, lights) {
  const output = 'vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;';
  if (!lights.directional.length) {
    if (!lights.point.length && !lights.spot.length) return fragment.replace(...studioEnvironmentEdit(true));
    // Preserve the program's point-shadow sampling. The extra emitters
    // are the diffuse return from the surfaces nearest the lamp.
    const point = 'getPointLightInfo( pointLight, geometryPosition, directLight );';
    if (lights.point.length !== 1 || !fragment.includes(point)) return fragment;
    return fragment.replace(point, point + ' vec3 studioLamp = directLight.color;')
      .replace('void main() {','uniform vec4 f3dRadiantPanels[12];\nvoid main() {')
      .replace(output, output + `
        if (f3dRadiantPanels[0].w > 0.0) {
          for (int j = 0; j < 12; j += 3) {
            vec4 patchPos = f3dRadiantPanels[j];
            vec3 offset = (viewMatrix * vec4(patchPos.xyz,1.0)).xyz - geometryPosition;
            float d2 = max(dot(offset, offset), 1e-6);
            vec3 wi = offset * inversesqrt(d2);
            vec3 patchN = mat3(viewMatrix) * f3dRadiantPanels[j+1].xyz;
            float solidAngle = patchPos.w / (d2 + patchPos.w);
            float wrap = 0.5 * sqrt(solidAngle);
            float factor = saturate((dot(normal, wi)+wrap)/(1.0+wrap)) * saturate(dot(patchN, -wi)) * solidAngle;
            float gloss = saturate(dot(reflect(-geometryViewDir, normal), wi));
            float spread = max(0.02, material.roughness * material.roughness + solidAngle);
            float lobe = spread / (spread + 1.0 - gloss);
            outgoingLight += factor * f3dRadiantPanels[j+2].rgb *
              (material.diffuseContribution + material.specularColorBlended * lobe * lobe);
          }
        } else {
          float studioFacing = saturate(dot(normal, geometryViewDir));
          vec3 studioBounce = mix(vec3(1.0,0.66,0.39), vec3(0.38,0.56,1.0), 0.5 + 0.5 * normal.y);
          outgoingLight += studioLamp * studioBounce * (0.055 * material.diffuseContribution +
            0.012 * (1.0 - studioFacing) * (1.0 - studioFacing) * material.specularColorBlended);
        }
      `);
  }
  // Shadow sorting and intensity edits can put a dark sun first. Match
  // the fixed renderer's peak daylight, evaluated from live uniforms.
  let daylight = 'max3(directionalLights[0].color)';
  for (let i = 1; i < lights.directional.length; i++) {
    daylight = `max(${daylight}, max3(directionalLights[${i}].color))`;
  }
  return fragment.replace(output, output + `
    vec3 studioRay = reflect(-geometryViewDir, normal);
    float studioAlpha = material.roughness * material.roughness;
    float edge = 1.0 - saturate(dot(normal, geometryViewDir));
    vec3 studioF = mix(material.specularColorBlended, vec3(1.0 - 0.75 * studioAlpha), edge * edge * edge * edge * edge);
    vec2 keyUV = vec2(dot(studioRay, vec3(0.466, 0.0, 0.885)), dot(studioRay, vec3(0.606, 0.729, -0.319)));
    vec2 stripUV = vec2(dot(studioRay, vec3(0.462, 0.0, 0.887)), dot(studioRay, vec3(-0.346, 0.921, 0.18)));
    vec2 wide = max(abs(keyUV) - vec2(0.41, 0.22), vec2(0.0));
    vec2 strip = max(abs(stripUV) - vec2(0.065, 0.57), vec2(0.0));
    vec2 width = vec2(0.045, 0.024) + studioAlpha;
    vec2 falloff = width * width / (width * width + vec2(dot(wide,wide), dot(strip,strip)));
    vec2 energy = falloff * falloff / (vec2(1.0) + studioAlpha * vec2(6.0, 17.0));
    vec3 studioL = (vec3(0.035, 0.058, 0.11) + vec3(0.87, 0.73, 0.63) * smoothstep(0.05, 0.88, studioRay.y))
      * smoothstep(-0.88, 0.10, studioRay.z);
    vec3 cards = vec3(19.0,16.8,14.0) * energy.x * smoothstep(0.0,0.55,dot(studioRay, vec3(-0.645,0.685,0.34)))
               + vec3(12.0,24.0,39.0) * energy.y * smoothstep(0.0,0.55,dot(studioRay, vec3(0.817,0.39,-0.425)));
    outgoingLight += (studioF * studioL + max(studioF, vec3(0.04)) * cards) * saturate(${daylight} * 0.75);
  `);
}

/** The exact GLSL r186 WebGLProgram builds for (material, object) in this context.
 * ctx: {fog, envMap, lights (webglLights().state), toneMapping, toneMappingChunk,
 * outputColorSpace, side}. toneMappingChunk is an optional request-local source. */
export function threeProgramSources(T, material, object, ctx = {}) {
  inspectThreeProgram(T, material, object);
  const lights = ctx.lights ?? EMPTY_LIGHTS;
  const parameters = webglParameters(T, material, object, {...ctx, lights, shadowMapEnabled: ctx.shadowMapEnabled === true,
    clipping: ctx.clipping ?? {numPlanes: 0, numIntersection: 0}});
  // WebGLRenderer.getProgram: material.onBeforeCompile(parameters, renderer) may
  // rewrite the shader sources and add uniforms before the program is built.
  const sourceOptions = {toneMappingChunk: ctx.toneMappingChunk};
  if (ctx.beforeCompile) {
    const initialSources = webglProgramSources(T, parameters, sourceOptions);
    const origVertex = parameters.vertexShader, origFragment = parameters.fragmentShader;
    const hookHit = ctx.beforeCompile(parameters, sourceOptions, initialSources);
    if (hookHit === true && parameters.vertexShader === origVertex && parameters.fragmentShader === origFragment) {
      return {...initialSources, parameters};
    }
  }
  return {...webglProgramSources(T, parameters, sourceOptions), parameters};
}
const EMPTY_LIGHTS = Object.freeze({ambient: [0, 0, 0], probe: [], sun: [], sunShadowMap: [], directional: [], directionalShadowMap: [], point: [],
  pointShadowMap: [], spot: [], spotShadowMap: [], spotLightMap: [], rectArea: [], hemi: [], numSpotLightShadowsWithMaps: 0, numLightProbes: 0});

/** r186 WebGLClipping.setState for one draw: {numPlanes, numIntersection, planes}.
 * controls: {planes: renderer.clippingPlanes, localClippingEnabled} or null when
 * clipping is off. Planes are view space for `camera` (global first, then local);
 * shadow passes (WebGLClipping.beginShadows) drop global planes and apply local
 * ones only with material.clipShadows. `planes` is null when there are none. */
export function threeClippingState(T, controls, material, camera, {shadows = false} = {}) {
  const global = shadows || !controls ? [] : controls.planes ?? [];
  const local = material.clippingPlanes;
  const useLocal = !!controls?.localClippingEnabled && local !== null && local !== undefined && local.length !== 0 && !(shadows && !material.clipShadows);
  const list = useLocal ? [...global, ...local] : global;
  if (!list.length) return {numPlanes: 0, numIntersection: 0, planes: null};
  // Preparation before a camera is selected uses the identity view. An
  // actual Camera would consume a public object id and a random UUID.
  const viewMatrix = camera ? camera.matrixWorldInverse : new T.Matrix4();
  const normalMatrix = new T.Matrix3().getNormalMatrix(viewMatrix), plane = new T.Plane();
  const planes = new Float32Array(list.length * 4);
  list.forEach((p, i) => { plane.copy(p).applyMatrix4(viewMatrix, normalMatrix); plane.normal.toArray(planes, i * 4); planes[i * 4 + 3] = plane.constant; });
  return {numPlanes: list.length, numIntersection: useLocal && material.clipIntersection ? local.length : 0, planes};
}
/** Whether WebGLRenderer binds the clipping uniform for this material. */
export const bindsClippingPlanes = m => (!m.isShaderMaterial && !m.isRawShaderMaterial) || m.clipping === true;

const rasterTables = new WeakMap();
function getRasterTables(T) {
  let tables = rasterTables.get(T);
  if (tables) return tables;
  tables = {
    factor: new Map([[T.ZeroFactor, 'zero'], [T.OneFactor, 'one'], [T.SrcColorFactor, 'src'], [T.OneMinusSrcColorFactor, 'one-minus-src'],
      [T.SrcAlphaFactor, 'src-alpha'], [T.OneMinusSrcAlphaFactor, 'one-minus-src-alpha'], [T.DstAlphaFactor, 'dst-alpha'], [T.OneMinusDstAlphaFactor, 'one-minus-dst-alpha'],
      [T.DstColorFactor, 'dst'], [T.OneMinusDstColorFactor, 'one-minus-dst'], [T.SrcAlphaSaturateFactor, 'src-alpha-saturated'],
      [T.ConstantColorFactor, 'constant'], [T.OneMinusConstantColorFactor, 'one-minus-constant'], [T.ConstantAlphaFactor, 'constant'], [T.OneMinusConstantAlphaFactor, 'one-minus-constant']]),
    equation: new Map([[T.AddEquation, 'add'], [T.SubtractEquation, 'subtract'], [T.ReverseSubtractEquation, 'reverse-subtract'], [T.MinEquation, 'min'], [T.MaxEquation, 'max']]),
    depth: {[T.NeverDepth]: 'never', [T.AlwaysDepth]: 'always', [T.LessDepth]: 'less', [T.LessEqualDepth]: 'less-equal',
      [T.EqualDepth]: 'equal', [T.GreaterEqualDepth]: 'greater-equal', [T.GreaterDepth]: 'greater', [T.NotEqualDepth]: 'not-equal'},
  };
  rasterTables.set(T, tables);
  return tables;
}
const REVERSED_DEPTH_COMPARE = {never: 'always', always: 'never', less: 'greater', 'less-equal': 'greater-equal',
  equal: 'not-equal', 'greater-equal': 'less-equal', greater: 'less', 'not-equal': 'equal'};
/** WebGLState.setMaterial raster state as WebGPU pipeline fragments. */
export function threeProgramRaster(T, m, {frontFaceCW = false, topology = 'triangles', side = m.side, reversedDepthBuffer = false} = {}) {
  const {factor, equation, depth: DEPTH} = getRasterTables(T);
  const set = (src, dst, srcA, dstA) => ({color: {operation: 'add', srcFactor: src, dstFactor: dst}, alpha: {operation: 'add', srcFactor: srcA, dstFactor: dstA}});
  let blend = null, blendConstant = null;
  if (!(m.blending === T.NormalBlending && m.transparent === false) && m.blending !== T.NoBlending) {
    const pre = m.premultipliedAlpha;
    if (m.blending === T.NormalBlending) blend = pre ? set('one', 'one-minus-src-alpha', 'one', 'one-minus-src-alpha') : set('src-alpha', 'one-minus-src-alpha', 'one', 'one-minus-src-alpha');
    else if (m.blending === T.AdditiveBlending) blend = pre ? set('one', 'one', 'one', 'one') : set('src-alpha', 'one', 'one', 'one');
    else if (m.blending === T.SubtractiveBlending && pre) blend = set('zero', 'one-minus-src', 'zero', 'one');
    else if (m.blending === T.MultiplyBlending && pre) blend = set('dst', 'one-minus-src-alpha', 'zero', 'one');
    else if (m.blending === T.CustomBlending) {
      const f = x => { const v = factor.get(x); if (!v) fail('MATERIAL', 'Unsupported blend factor'); return v; };
      const e = x => { const v = equation.get(x); if (!v) fail('MATERIAL', 'Unsupported blend equation'); return v; };
      const eqA = m.blendEquationAlpha || m.blendEquation, srcA = m.blendSrcAlpha || m.blendSrc, dstA = m.blendDstAlpha || m.blendDst;
      const comp = (op, s, d) => (op === 'min' || op === 'max') ? {operation: op, srcFactor: 'one', dstFactor: 'one'} : {operation: op, srcFactor: f(s), dstFactor: f(d)};
      blend = {color: comp(e(m.blendEquation), m.blendSrc, m.blendDst), alpha: comp(e(eqA), srcA, dstA)};
      // WebGL's single blend color: constant alpha factors read its alpha.
      const alphaOnly = [m.blendSrc, m.blendDst, srcA, dstA].some(x => x === T.ConstantAlphaFactor || x === T.OneMinusConstantAlphaFactor);
      const colorOnly = [m.blendSrc, m.blendDst, srcA, dstA].some(x => x === T.ConstantColorFactor || x === T.OneMinusConstantColorFactor);
      if (alphaOnly && colorOnly) fail('MATERIAL', 'Mixed constant-color and constant-alpha factors are not expressible in WebGPU');
      if (alphaOnly) blendConstant = [m.blendAlpha, m.blendAlpha, m.blendAlpha, m.blendAlpha];
      else if (colorOnly) blendConstant = [m.blendColor.r, m.blendColor.g, m.blendColor.b, m.blendAlpha];
    } else fail('MATERIAL', `Blending ${m.blending} with premultipliedAlpha=${pre} is a WebGLState error, not admitted`);
  }
  const depth = DEPTH[m.depthFunc];
  if (!depth) fail('MATERIAL', 'Unsupported depth function');
  const depthCompare = reversedDepthBuffer ? REVERSED_DEPTH_COMPARE[depth] : depth;
  let flip = side === T.BackSide;
  if (frontFaceCW) flip = !flip;
  const triangles = topology === 'triangles';
  return {
    ...threeProgramStencil(T, m, fail),
    blend, blendConstant, writeMask: m.colorWrite ? 0xf : 0,
    // GL disables depth writes together with DEPTH_TEST, even if depthMask is true.
    depthCompare: m.depthTest ? depthCompare : 'always', depthWriteEnabled: m.depthTest && m.depthWrite,
    cullMode: side === T.DoubleSide || !triangles ? 'none' : 'back', frontFace: flip ? 'cw' : 'ccw',
    depthBias: m.polygonOffset && triangles ? m.polygonOffsetUnits : 0,
    depthBiasSlopeScale: m.polygonOffset && triangles ? m.polygonOffsetFactor * (reversedDepthBuffer ? -1 : 1) : 0,
    // SAMPLE_ALPHA_TO_COVERAGE: GL ignores it on single-sampled framebuffers;
    // the pipeline enables it only when its target is multisampled.
    alphaToCoverage: m.alphaToCoverage === true,
  };
}

// ---- uniform values ---------------------------------------------------------
const BUILTIN = new Set(['modelMatrix', 'modelViewMatrix', 'projectionMatrix', 'viewMatrix', 'normalMatrix', 'cameraPosition', 'isOrthographic', 'toneMappingExposure', 'receiveShadow',
  'bindMatrix', 'bindMatrixInverse', 'morphTargetBaseInfluence', 'morphTargetInfluences', 'morphTargetsTextureSize', 'center', 'logDepthBufFC']);

// ---- WebGLMorphtargets (retained-JS port) -----------------------------------
const morphCaches = new WeakMap();
const morphBindings = new WeakMap();
const morphAttributeOf = g => g.morphAttributes.position || g.morphAttributes.normal || g.morphAttributes.color;
let zeroMorphBuffer = new Float32Array(8);
function zeroMorphInfluences(count) {
  if (count > zeroMorphBuffer.length) zeroMorphBuffer = new Float32Array(count);
  return zeroMorphBuffer.subarray(0, count);
}
/** Queued private geometry borrows an accepted atlas generation. Its lifecycle
 * never disposes the source atlas; the pass owner retains the accepted input. */
export function bindThreeMorphTargets(T, geometry, entry) {
  let bindings = morphBindings.get(T);
  if (!bindings) {
    if (entry === null) return;
    morphBindings.set(T, bindings = new WeakMap());
  }
  if (entry === null) bindings.delete(geometry);
  else bindings.set(geometry, {entry});
}
/** A private geometry reused by a live draw must consult the original source
 * history lazily. Clearing its snapshot must not rebuild unchanged-count data
 * from CPU edits that the pinned renderer has not uploaded. */
export function linkThreeMorphTargets(T, geometry, source) {
  if (geometry === source) { bindThreeMorphTargets(T, geometry, null); return; }
  let bindings = morphBindings.get(T);
  if (!bindings) morphBindings.set(T, bindings = new WeakMap());
  bindings.set(geometry, {source});
}
/** The geometry's morph DataArrayTexture (Float32 RGBA texels: position, normal,
 * color per vertex), built once per geometry and target count, as r186 does. */
export function threeMorphTargets(T, geometry, maxTextureSize = 8192) {
  const binding = morphBindings.get(T)?.get(geometry);
  if (binding) return binding.entry ?? threeMorphTargets(T, binding.source, maxTextureSize);
  let cache = morphCaches.get(T);
  if (!cache) morphCaches.set(T, cache = new WeakMap());
  const morphAttribute = morphAttributeOf(geometry), count = morphAttribute !== undefined ? morphAttribute.length : 0;
  let entry = cache.get(geometry);
  if (entry === undefined || entry.count !== count) {
    if (entry !== undefined) entry.texture.dispose();
    const hasPosition = geometry.morphAttributes.position !== undefined, hasNormal = geometry.morphAttributes.normal !== undefined, hasColor = geometry.morphAttributes.color !== undefined;
    const targets = geometry.morphAttributes.position || [], normals = geometry.morphAttributes.normal || [], colors = geometry.morphAttributes.color || [];
    const vertexDataCount = hasColor ? 3 : hasNormal ? 2 : hasPosition ? 1 : 0;
    let width = geometry.attributes.position.count * vertexDataCount, height = 1;
    if (width > maxTextureSize) { height = Math.ceil(width / maxTextureSize); width = maxTextureSize; }
    const buffer = new Float32Array(width * height * 4 * count), texture = new T.DataArrayTexture(buffer, width, height, count);
    texture.type = T.FloatType; texture.needsUpdate = true; texture.isF3DMorphTexture = true;
    const stride = vertexDataCount * 4, v = new T.Vector4();
    for (let i = 0; i < count; i++) {
      const offset = width * height * 4 * i, target = targets[i], normal = normals[i], color = colors[i];
      for (let j = 0; j < (target ?? normal ?? color).count; j++) {
        const at = offset + j * stride;
        if (hasPosition) { v.fromBufferAttribute(target, j); buffer[at] = v.x; buffer[at + 1] = v.y; buffer[at + 2] = v.z; buffer[at + 3] = 0; }
        if (hasNormal) { v.fromBufferAttribute(normal, j); buffer[at + 4] = v.x; buffer[at + 5] = v.y; buffer[at + 6] = v.z; buffer[at + 7] = 0; }
        if (hasColor) { v.fromBufferAttribute(color, j); buffer[at + 8] = v.x; buffer[at + 9] = v.y; buffer[at + 10] = v.z; buffer[at + 11] = color.itemSize === 4 ? v.w : 1; }
      }
    }
    entry = {count, texture, size: new T.Vector2(width, height)};
    cache.set(geometry, entry);
    const disposeTexture = () => { texture.dispose(); cache.delete(geometry); geometry.removeEventListener('dispose', disposeTexture); };
    geometry.addEventListener('dispose', disposeTexture);
  }
  return entry;
}

/** Write one frame's uniform values for one draw from a WebGLRenderer-style
 * uniforms object (material.uniforms, or a refreshed ShaderLib clone). Values
 * the program declares but nothing sets stay zero, as GL leaves them.
 * Returns the texture (or null) for each reflected sampler binding. */
export function packThreeProgramUniforms(T, reflection, uniforms, object, camera, bytes, {toneMappingExposure = 1, targetSize = null, samplers = null, textureBindings = null, values = null, logarithmicDepthBuffer = false, retainedUniforms = null} = {}) {
  if (retainedUniforms) bytes.set(retainedUniforms.bytes); else bytes.fill(0);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const cameraPosition = new T.Vector3().setFromMatrixPosition(camera.matrixWorld);
  const builtin = {
    modelMatrix: object.matrixWorld, modelViewMatrix: object.modelViewMatrix, projectionMatrix: camera.projectionMatrix,
    viewMatrix: camera.matrixWorldInverse, normalMatrix: object.normalMatrix, cameraPosition, isOrthographic: camera.isOrthographicCamera === true,
    toneMappingExposure, receiveShadow: object.receiveShadow === true,
    // r186 setProgram uploads this camera coefficient before material uniforms.
    logDepthBufFC: logarithmicDepthBuffer ? 2.0 / (Math.log(camera.far + 1.0) / Math.LN2) : null,
    // setProgram: setOptional(object, 'bindMatrix' / 'bindMatrixInverse') for skinned meshes.
    bindMatrix: object.isSkinnedMesh ? object.bindMatrix : null, bindMatrixInverse: object.isSkinnedMesh ? object.bindMatrixInverse : null,
    morphTargetBaseInfluence: null, morphTargetInfluences: null, morphTargetsTextureSize: null,
    // setProgram: SpriteMaterial programs read the sprite's center.
    center: object.isSprite ? object.center : null,
  };
  const geometry = object.geometry;
  const morphAttr = geometry ? morphAttributeOf(geometry) : undefined;
  if (morphAttr !== undefined) {
    // WebGLMorphtargets.update: base influence and influences, except for an
    // InstancedMesh with morphTexture (its program reads them per instance).
    if (!(object.isInstancedMesh === true && object.morphTexture !== null)) {
      const influences = object.morphTargetInfluences;
      if (influences) {
        const sum = influences.reduce((a, b) => a + b, 0);
        builtin.morphTargetBaseInfluence = geometry.morphTargetsRelative ? 1 : 1 - sum;
        builtin.morphTargetInfluences = influences;
      } else {
        builtin.morphTargetBaseInfluence = 1;
        builtin.morphTargetInfluences = zeroMorphInfluences(morphAttr.length);
      }
    }
    builtin.morphTargetsTextureSize = threeMorphTargets(T, geometry).size;
  }
  for (const u of reflection.uniforms) {
    if (u.blockName !== undefined) continue; // UniformsGroup owns this namespace, even if a default uniform has the same name.
    // Consecutive renderBufferDirect calls retain custom uniform uploads until
    // uniformsNeedUpdate or a source program/material/camera switch. Common
    // object matrices and deformation inputs still upload on every call.
    if (retainedUniforms && !['modelMatrix', 'modelViewMatrix', 'normalMatrix', 'bindMatrix', 'bindMatrixInverse',
      'morphTargetBaseInfluence', 'morphTargetInfluences', 'morphTargetsTextureSize'].includes(u.name) &&
      !(u.name === 'receiveShadow' && retainedUniforms.receiveShadow !== object.receiveShadow) &&
      !(values && Object.hasOwn(values, u.name))) continue;
    // These source built-ins are set before ordinary material uniforms, which
    // may override them by name (WebGLRenderer.setProgram order).
    const authored = !retainedUniforms && (u.name === 'receiveShadow' || u.name === 'logDepthBufFC') && uniforms?.[u.name];
    const overridden = authored && (u.name !== 'logDepthBufFC' || authored.needsUpdate !== false);
    const own = BUILTIN.has(u.name) && !overridden ? builtin[u.name] : null;
    const value = own ?? (values && Object.hasOwn(values, u.name) ? values[u.name] : uniforms?.[u.name]?.value);
    if (value === undefined || value === null) continue;
    write(view, u.node, value, u.name);
  }
  if (reflection.targetOffset !== null) {
    if (!targetSize || targetSize.length !== 4) fail('FRAME', 'gl_FragCoord and point sprites need the framebuffer and viewport size');
    for (let i = 0; i < 4; i++) view.setFloat32(reflection.targetOffset + 4 * i, targetSize[i], true);
  }
  if (retainedUniforms) return retainedUniforms.desc.programTextures;
  return reflection.textures.map((t, index) => {
    const v = samplers?.[t.name] ?? uniforms?.[t.name]?.value;
    const texture = t.element === null ? v ?? null : v?.[t.element] ?? null;
    if (t.samplingOffset !== undefined) {
      // A borrowed binding can retain an older uploaded sampler after public
      // property edits. Its owner is the authority for the installed controls.
      const descriptor = textureBindings?.[index]?.samplerDescriptor;
      if (textureBindings && reflection.integerSampling && !descriptor)
        fail('TEXTURE', 'Normalized integer sampling needs the bound sampler descriptor');
      const wrap = value => value === T.RepeatWrapping || value === 'repeat' ? 1 : value === T.MirroredRepeatWrapping || value === 'mirror-repeat' ? 2 : 0;
      const controls = descriptor
        ? [wrap(descriptor.addressModeU), wrap(descriptor.addressModeV), wrap(descriptor.addressModeW), descriptor.lodMaxClamp > 0 ? 1 : 0]
        : [wrap(texture?.wrapS), wrap(texture?.wrapT), wrap(texture?.wrapR), texture?.minFilter === T.NearestMipmapNearestFilter ? 1 : 0];
      for (let i = 0; i < 4; i++) view.setUint32(t.samplingOffset + i * 4, controls[i], true);
    }
    if (t.depthReferenceClampOffset !== undefined) {
      // Comparison replicas can use depth32float for fixed-point source images.
      // Public texture edits cannot override the admitted image's depth domain;
      // private floating shadow owners need no clamp and omit this flag.
      const clamp = textureBindings?.[index]?.depthReferenceClamp === true;
      for (let i = 0; i < 4; i++) view.setUint32(t.depthReferenceClampOffset + i * 4, i === 0 && clamp ? 1 : 0, true);
    }
    return texture;
  });
}
function components(value, n, name) {
  if (typeof value === 'number' || typeof value === 'boolean') return [Number(value)];
  if (value.isColor) return n === 4 ? [value.r, value.g, value.b, 1] : [value.r, value.g, value.b];
  if (value.isVector2) return [value.x, value.y];
  if (value.isVector3) return [value.x, value.y, value.z];
  if (value.isVector4 || value.isQuaternion) return [value.x, value.y, value.z, value.w];
  if (value.isMatrix3 || value.isMatrix4 || value.isMatrix2) return value.elements;
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return value;
  fail('VALUE', `Unsupported value for uniform ${name}`);
}
function writeScalar(view, offset, s, v) {
  if (s === 'float') view.setFloat32(offset, v, true);
  else if (s === 'int') view.setInt32(offset, v, true);
  else view.setUint32(offset, s === 'bool' ? (v ? 1 : 0) : v >>> 0, true);
}
function write(view, node, value, name, base = 0) {
  switch (node.k) {
    case 'num': {
      const list = components(value, node.n, name);
      for (let i = 0; i < node.n; i++) writeScalar(view, base + node.offset + i * 4, node.s, list[i] ?? 0);
      return;
    }
    case 'mat': {
      const e = components(value, node.c * node.r, name);
      for (let c = 0; c < node.c; c++) for (let r = 0; r < node.r; r++) view.setFloat32(base + node.offset + c * node.colStride + r * 4, e[c * node.r + r] ?? 0, true);
      return;
    }
    case 'array': {
      // Arrays: one value per element, or a flat numeric array (WebGLUniforms flatten).
      const elementValues = Array.isArray(value) && value.length && typeof value[0] === 'object' ? value : null;
      if (elementValues) { for (let i = 0; i < Math.min(node.n, elementValues.length); i++) write(view, node.elem, elementValues[i], name, base + node.offset + i * node.stride); return; }
      const flat = components(value, 0, name), per = node.elem.k === 'num' ? node.elem.n : node.elem.k === 'mat' ? node.elem.c * node.elem.r : null;
      if (per === null) fail('VALUE', `Uniform ${name} needs one object per struct element`);
      for (let i = 0; i < node.n; i++) {
        const slice = Array.prototype.slice.call(flat, i * per, i * per + per);
        if (!slice.length) break;
        write(view, node.elem, per === 1 ? slice[0] : slice, name, base + node.offset + i * node.stride);
      }
      return;
    }
    case 'struct':
      for (const f of node.fields) if (value[f.name] !== undefined && value[f.name] !== null) write(view, f.node, value[f.name], `${name}.${f.name}`, base);
      return;
  }
}

// DFGLUTData.js owns one texture per source module, including across
// renderers and target disposal. GPU residencies still belong to each device.
const dfgTextures = new WeakMap();
export function threeProgramDFGLUT(T) {
  let texture = dfgTextures.get(T.DataTexture);
  if (!texture) {
    texture = new T.DataTexture(animationDfgHalves(), 16, 16, T.RGFormat, T.HalfFloatType);
    texture.name = 'DFG_LUT'; texture.minFilter = T.LinearFilter; texture.magFilter = T.LinearFilter;
    texture.wrapS = T.ClampToEdgeWrapping; texture.wrapT = T.ClampToEdgeWrapping;
    texture.generateMipmaps = false; texture.needsUpdate = true;
    dfgTextures.set(T.DataTexture, texture);
  }
  return texture;
}

/** Injectable program support for the source-scene bridge (three_scene.mjs).
 * state() reports renderer-level inputs: {toneMapping, toneMappingExposure,
 * outputColorSpace, pixelRatio, height (drawing-buffer height)}. One instance
 * owns one WebGLLights state (setLights/setLightsView per frame, as
 * WebGLRenderer.render does) and per-material ShaderLib uniform clones.
 * Compiled programs are cached by their exact assembled source text (bounded). */
export function createThreeProgramSupport({three: T, state, prepared = [], maxPrograms = 256, maxPointSize = 1024, pmrem = null, shadows = null, shadowState = null, transmission = null,
  instanceMorphTexture = texture => texture}) {
  const compiled = new Map(), lights = webglLights(T, {floatLinear: () => state().floatLinear === true});
  let clones = new WeakMap();
  const uniformBlocks = createUniformBlocks();
  let lightList = [];
  /** shadows: renderer.shadowMap is enabled and this frame has shadow-casting
   * lights (WebGLPrograms shadowMapEnabled). renderTarget: an offscreen pass
   * (shadow depth): no tone mapping, linear output, GL row order. */
  /** onBeforeCompile runs once per program (keyed, like WebGLPrograms, by the
   * assembled pre-hook program and customProgramCacheKey). Each new program
   * starts with getUniforms(material), and a replacement dictionary becomes
   * the material's active uniform owner, as WebGLRenderer.getProgram does. */
  const hookResults = new Map();
  function onMaterialDispose({target: material}) {
    material.removeEventListener('dispose', onMaterialDispose);
    hookResults.delete(material); clones.delete(material);
  }
  function shaderCallback(callback) {
    const renderer = state().renderer ?? null;
    if (renderer?._shaderEncodedOutput !== true) return callback(renderer);
    const depth = renderer._programCompileCallbackDepth ?? 0;
    renderer._programCompileCallbackDepth = depth + 1;
    try { return callback(renderer); }
    finally { renderer._programCompileCallbackDepth = depth; }
  }
  function beforeCompile(material, parameters, sourceOptions, initialSources) {
    const baseKey = (initialSources ?? webglProgramSources(T, parameters, sourceOptions)).key;
    const customKey = shaderCallback(() => String(material.customProgramCacheKey()));
    let byBase = hookResults.get(material);
    if (!byBase) {
      hookResults.set(material, byBase = new Map());
      material.addEventListener('dispose', onMaterialDispose);
    }
    let byCustom = byBase.get(baseKey);
    let result = byCustom?.get(customKey), publish = null;
    const hit = result !== undefined;
    if (!result) {
      // A cold queued render chooses its accepted source dictionary. Publish
      // the original only after successful compilation; later queued requests
      // retain snapshots for every still-possible dictionary identity.
      parameters.uniforms = state().uniformSnapshots?.sourceFor(material) ?? webglMaterialUniforms(T, material);
      shaderCallback(renderer => material.onBeforeCompile(parameters, renderer));
      result = {vertexShader: parameters.vertexShader, fragmentShader: parameters.fragmentShader};
      // Source getProgram publishes only after acquireProgram has assembled
      // the shader. A failed include, translation or callback must not replace
      // the last usable dictionary or prevent a later retry of this variant.
      publish = () => {
        if (!byCustom) byBase.set(baseKey, byCustom = new Map());
        byCustom.set(customKey, result);
        clones.set(material, parameters.uniforms);
      };
    }
    // Selecting a cached variant leaves the latest dictionary installed. The
    // source assigns materialProperties.uniforms only for a new program.
    parameters.vertexShader = result.vertexShader; parameters.fragmentShader = result.fragmentShader;
    return {publish, hit};
  }
  const compiledBySourceKey = new Map();
  const pretranslated = new Set();
  function compile(source, object, {materialValues: material = source, fog = null, side = material.side, envMap = null, shadows = false, renderTarget = false, glRows = false, clipping = null, vertexAo = false} = {}) {
    const s = state();
    let publishHook;
    const sources = threeProgramSources(T, material, object, {fog, side, envMap, lights: lights.state, clipping, dataMaps: s.dataMaps,
      beforeCompile: (p, sourceOptions, initialSources) => {
        const res = beforeCompile(source, p, sourceOptions, initialSources);
        publishHook = res.publish;
        return res.hit;
      },
      toneMapping: renderTarget ? T.NoToneMapping : s.toneMapping, outputColorSpace: renderTarget ? T.LinearSRGBColorSpace : s.outputColorSpace,
      toneMappingChunk: renderTarget ? undefined : s.toneMappingChunk,
      // A disabled WebGLShadowMap has not converted the published texture.
      // A retained receiver still uses the filter and sampler it compiled with.
      shadowMapEnabled: shadows, shadowMapType: shadows && shadowState && s.shadowMap?.enabled === false
        ? shadowState.previousType : s.shadowMapType ?? T.PCFShadowMap,
      logarithmicDepthBuffer: s.logarithmicDepthBuffer === true, reversedDepthBuffer: s.reversedDepthBuffer === true});
    // GL rasterizes Points as gl_PointSize squares: compile the point-sprite form.
    const points = object.isPoints === true, clipDepth = s.reversedDepthBuffer === true ? 'webgpu' : 'gl';
    const forwardMrt = !renderTarget && s.forwardMrt === true && !material.transparent;
    // HDR environment programs shade reflections here, before the full
    // pipeline sees their color. Local light bounce stays forward-only.
    const studio = !renderTarget && material.isMeshStandardMaterial && !material.transparent && !material.transmission &&
      (lights.state.directional.length ? s.forwardStudio || (s.studioReflections && envMap != null)
        : s.forwardStudio && (lights.state.point.length === 1 ||
          (envMap != null && !lights.state.point.length && !lights.state.spot.length))) &&
      material.onBeforeCompile === T.Material.prototype.onBeforeCompile;
    // GL storage orientation is independent of the canvas transfer and tone map.
    const rows = renderTarget || glRows ? 'gl' : 'webgpu';
    // A purely punctual pass has no indirect term. Reuse its exact stock
    // program, including the raster interpolation of the existing varyings.
    vertexAo = vertexAo && (envMap != null || lights.state.hemi.length > 0 ||
      lights.state.numLightProbes > 0 || lights.state.ambient.some(x => x !== 0));
    const surface = s.surfaceLighting && ['physical', 'phong', 'lambert'].includes(SHADER_IDS[material.type]) &&
      material.onBeforeCompile === T.Material.prototype.onBeforeCompile;
    const glass = s.forwardStudio && !renderTarget && envMap != null && material.isMeshPhysicalMaterial &&
      material.transmission > 0 && material.onBeforeCompile === T.Material.prototype.onBeforeCompile;
    const modeSuffix = (glass ? '\u0000glass' : '') + (surface ? '\u0000surface' : '') + (vertexAo ? '\u0000vertex-ao' : '') + (points ? '\u0000points' : '') + (rows === 'gl' ? '\u0000gl-rows' : '') +
      (forwardMrt ? '\u0000forward-mrt' : '') + (studio ? '\u0000studio' : '') + '\u0000' + clipDepth;
    let byMode = compiledBySourceKey.get(sources.key);
    let entry = byMode?.get(modeSuffix);
    if (entry !== undefined && compiled.get(entry.key) === entry) {
      publishHook?.();
      return entry;
    }
    const key = sources.key + modeSuffix;
    entry = compiled.get(key);
    if (!entry) {
      if (sources.fallbackTone !== undefined) T.warn('WebGLProgram: Unsupported toneMapping:', sources.fallbackTone);
      // Only the final sources, after the material hook and chunk expansion,
      // can select a prepared program. Uniforms still belong to this material.
      let vertex = sources.vertex, fragment = studio ? studioStandardFragment(sources.fragment, lights.state) : sources.fragment;
      if (glass) fragment = fragment.replace(...studioGlassEdit);
      // The original shader already went through r186's light substitution.
      // Resolve counts in the new snippets too, before preprocessing to WGSL.
      if (surface) for (const [source, shaded] of surfaceLightingEdits)
        fragment = fragment.replace(source, replaceLightNums(shaded, sources.parameters));
      const diffuse = 'vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;';
      vertexAo = vertexAo && sources.vertex.includes('void main() {') && sources.fragment.includes('void main() {') &&
        sources.fragment.includes(diffuse);
      if (vertexAo) {
        // GL's default missing float attribute is zero. Bind occluded fraction
        // so an invalidated stream is neutral even during queued preparation.
        vertex = vertex.replace('void main() {', `attribute float f3dAssetAo;
varying float f3dOccluded;
uniform float f3dAoStrength;
void main() { f3dOccluded = f3dAoStrength * f3dAssetAo;`);
        fragment = fragment.replace('void main() {', 'varying float f3dOccluded;\nvoid main() {')
          .replace(diffuse, 'reflectedLight.indirectDiffuse *= 1.0 - f3dOccluded; reflectedLight.indirectSpecular *= 1.0 - f3dOccluded;\n' + diffuse);
      }
      const match = !points && clipDepth === 'gl' && prepared.length
        ? prepared.find(p => p.vertex === vertex && p.fragment === fragment) : null;
      const variant = match?.variants.find(v => v.forwardMrt === forwardMrt && v.program.reflection.rows === rows);
      const program = variant?.program ?? compileEsslProgram(vertex, fragment, {points, maxPointSize, clipDepth, forwardMrt, rows});
      if (variant) pretranslated.add(match.name);
      entry = {key, program, attributesKey: (vertexAo ? 'asset-ao:' : '') + JSON.stringify(program.reflection.attributes),
        sourceKey: sources.key, modeSuffix, vertexAo};
      if (compiled.size >= maxPrograms) {
        const oldestKey = compiled.keys().next().value;
        const oldest = compiled.get(oldestKey);
        compiled.delete(oldestKey);
        if (oldest?.sourceKey !== undefined) {
          const m = compiledBySourceKey.get(oldest.sourceKey);
          m?.delete(oldest.modeSuffix);
          if (m && m.size === 0) compiledBySourceKey.delete(oldest.sourceKey);
        }
      }
      compiled.set(key, entry);
    }
    if (!byMode) compiledBySourceKey.set(sources.key, byMode = new Map());
    byMode.set(modeSuffix, entry);
    publishHook?.();
    return entry;
  }
  /** materialProperties.uniforms, or the source getUniforms before first use. */
  function uniformsSourceFor(material) {
    if (clones.has(material)) return clones.get(material);
    if (material.isShaderMaterial) return material.uniforms;
    const u = webglMaterialUniforms(T, material); clones.set(material, u);
    return u;
  }
  function uniformsFor(material) {
    const source = uniformsSourceFor(material);
    return state().uniformSnapshots?.uniformsFor(material, source) ?? source;
  }
  /** WebGLRenderer.setProgram binds shadow maps from the light state by uniform
   * name for every material that needs lights (not from material uniforms). */
  function shadowSamplers(material) {
    if (!materialNeedsLights(material)) return null;
    const st = lights.state;
    return {sunShadowMap: st.sunShadowMap, directionalShadowMap: st.directionalShadowMap, spotShadowMap: st.spotShadowMap, pointShadowMap: st.pointShadowMap};
  }
  /** Samplers WebGLRenderer.setProgram binds by name outside material uniforms:
   * light-state shadow maps, and a skinned mesh's bone texture (computed on
   * first use, as setProgram does). */
  function objectSamplers(material, object) {
    let out = material ? shadowSamplers(material) : null;
    if (object?.isSkinnedMesh) {
      const skeleton = object.skeleton;
      if (skeleton.boneTexture === null) skeleton.computeBoneTexture();
      out = {...out, boneTexture: skeleton.boneTexture};
    }
    if (object?.geometry && morphAttributeOf(object.geometry) !== undefined) out = {...out, morphTargetsTexture: threeMorphTargets(T, object.geometry).texture};
    // setProgram: a BatchedMesh's matrices, indirect ids and optional colors.
    if (object?.isBatchedMesh) out = {...out, batchingTexture: object._matricesTexture, batchingIdTexture: object._indirectTexture,
      ...(object._colorsTexture !== null ? {batchingColorTexture: object._colorsTexture} : {})};
    // WebGLMorphtargets.update: an InstancedMesh's per-instance influence texture.
    if (object?.isInstancedMesh && object.morphTexture) out = {...out, morphTexture: instanceMorphTexture(object.morphTexture)};
    return out;
  }
  /** setProgram's refreshMaterial work: lights, fog and material values. */
  function refresh(material, {materialValues = material, fog = null, envMap = null, envMapRotation, environmentIntensity, distanceLight = null, transmissionRenderTarget = null} = {}) {
    const uniforms = uniformsFor(material), s = state();
    refreshWebGLMaterialUniforms(T, uniforms, materialValues, {fog, lights: lights.state, envMap, envMapRotation, environmentIntensity, distanceLight, transmissionRenderTarget,
      pixelRatio: s.pixelRatio ?? 1, height: s.height ?? 1, unlitColorSpace: s.outputColorSpace, dataMaps: s.dataMaps});
    if (uniforms.dfgLUT !== undefined) uniforms.dfgLUT.value = threeProgramDFGLUT(T);
    return uniforms;
  }
  const support = Object.freeze({
    compile, uniformsFor, uniformsSourceFor, refresh, needsLights: materialNeedsLights,
    get pretranslatedShaders() { return [...pretranslated]; },
    /** r186 PMREM owner (three_program_pmrem.mjs) when injected. */
    createPMREM: pmrem ? (device, bindingOf) => pmrem({three: T, device, bindingOf}) : null,
    /** r186 WebGLShadowMap port (three_program_shadows.mjs) when injected. */
    createShadows: shadows ? (device, options) => shadows({three: T, device, support, shadowState, ...options}) : null,
    // Keep the exact two triangles of PlaneGeometry(2,2). A single oversize
    // triangle changes ray interpolation near the horizon. Use private views
    // of the renderer's fullscreen pass so the stage consumes no source IDs.
    createBackdropMesh: shadowState ? parameters => {
      const template = shadowState.fullScreenMesh;
      const geometry = Object.create(template.geometry);
      const position = Object.create(template.geometry.attributes.position);
      position.array = new Float32Array([-1,1,0, -1,-1,0, 1,1,0, -1,-1,0, 1,-1,0, 1,1,0]);
      position.count = 6;
      geometry.attributes = {position};
      const material = Object.assign(Object.create(shadowState.shadowMaterialVertical),
        {defines: {}, version: 0, _listeners: undefined}, parameters);
      return Object.create(template, {
        geometry: {value: geometry},
        material: {value: material}, layers: {value: new T.Layers()},
        modelViewMatrix: {value: new T.Matrix4()}, normalMatrix: {value: new T.Matrix3()},
      });
    } : undefined,
    shadowBinding: texture => shadowState?.binding(texture),
    fixedShadowPublications: shadowState?.fixedPublications ?? new WeakSet(),
    /** r186 renderTransmissionPass port (three_program_transmission.mjs) when injected. */
    createTransmission: transmission ? (device, options) => transmission({three: T, device, support, ...options}) : null,
    get lightList() { return lightList; }, shaderLibMaterial: m => SHADER_IDS[m?.type] !== undefined,
    /** WebGLLights.setup for this frame's light list (source traversal order). */
    setLights(list) { lightList = [...list]; lights.setup(lightList); return lights.state.version; },
    setLightsView(camera) { lights.setupView(lightList, camera); },
    get lightsVersion() { return lights.state.version; },
    get lightsLayout() { return lights.signature; },
    raster: (material, options) => threeProgramRaster(T, material, {...options, reversedDepthBuffer: state().reversedDepthBuffer === true}),
    /** options.material: lit materials read shadow maps from the light state. */
    pack: (reflection, uniforms, object, camera, bytes, {material = null, ...options} = {}) => {
      const s = state();
      // WebGLRenderer.setProgram changes the source camera immediately before
      // packing its projection, after the object's before-render callback.
      // Fullscreen snapshots keep their captured projection and also publish
      // the one-way transition to the original camera at this boundary.
      if (s.reversedDepthBuffer === true) for (const current of [camera,
        s.cameraSnapshot === camera ? s.cameraSource : null]) {
        if (current && current.reversedDepth !== true) {
          current._reversedDepth = true; current.updateProjectionMatrix();
        }
      }
      const textures = packThreeProgramUniforms(T, reflection, uniforms, object, camera, bytes, {toneMappingExposure: s.toneMappingExposure ?? 1,
        logarithmicDepthBuffer: s.logarithmicDepthBuffer === true,
        samplers: objectSamplers(material, object), ...options});
      uniformBlocks.pack(reflection, material, bytes, s.uniformSnapshots?.groupsFor(material));
      return textures;
    },
    /** One renderer.render() call: r186 uploads each UniformsGroup at most once per frame. */
    beginFrame() { uniformBlocks.frame++; },
    shadowSamplers, objectSamplers,
    state,
    clippingState: (controls, material, camera, options) => threeClippingState(T, controls, material, camera, options),
    bindsClippingPlanes,
    dispose() {
      for (const material of hookResults.keys()) onMaterialDispose({target: material});
      clones = new WeakMap(); compiled.clear();
    },
    createGeometry: (device, source, attributes, options) => createGpuProgramGeometry(device, source, attributes, options),
    geometrySnapshot: (gpu, device) => programGeometrySnapshot(gpu, device),
  });
  return support;
}

/** r186 WebGLUniformsGroups (port, MIT three.js authors): each UniformsGroup owns
 * one std140 buffer laid out once on first use (prepareUniformsGroup), written
 * through r186's change cache (updateBufferData) at most once per frame, and
 * bound to the program block whose name equals group.name. The GL buffer is an
 * ArrayBuffer here; each draw decodes the block's bytes into the flattened block
 * members of its own uniform slice (std140 member offsets from the reflection
 * layout), so mid-frame group edits after the first use stay invisible exactly
 * as they are in r186. Integer members read the same bytes as int, as GL does. */
function createUniformBlocks() {
  const states = new WeakMap();
  const self = {frame: 0, pack};
  function uniformSize(value) {
    if (typeof value === 'number' || typeof value === 'boolean') return {boundary: 4, storage: 4};
    if (value?.isVector2) return {boundary: 8, storage: 8};
    if (value?.isVector3 || value?.isColor) return {boundary: 16, storage: 12};
    if (value?.isVector4) return {boundary: 16, storage: 16};
    if (value?.isMatrix3) return {boundary: 48, storage: 48};
    if (value?.isMatrix4) return {boundary: 64, storage: 64};
    if (ArrayBuffer.isView(value)) return {boundary: 16, storage: value.byteLength};
    fail('UNIFORMS', value?.isTexture ? 'Texture samplers can not be part of an uniforms group' : 'Unsupported uniforms group value type');
  }
  function prepare(group, identity) {
    let offset = 0;
    const chunkSize = 16;
    for (const item of group.uniforms) for (const uniform of Array.isArray(item) ? item : [item]) {
      for (const value of Array.isArray(uniform.value) ? uniform.value : [uniform.value]) {
        const info = uniformSize(value);
        const chunkOffset = offset % chunkSize, chunkPadding = chunkOffset % info.boundary, chunkStart = chunkOffset + chunkPadding;
        offset += chunkPadding;
        if (chunkStart !== 0 && (chunkSize - chunkStart) < info.storage) offset += chunkSize - chunkStart;
        const source = identity.uniforms?.get(uniform) ?? uniform;
        source.__data = new Float32Array(info.storage / 4);
        source.__offset = offset;
        offset += info.storage;
      }
    }
    if (offset % chunkSize > 0) offset += chunkSize - offset % chunkSize;
    identity.source.__size = offset; identity.source.__cache = {};
    const buffer = new ArrayBuffer(offset);
    return {buffer, bytes: new Uint8Array(buffer), view: new DataView(buffer), frame: -1};
  }
  function writeValue(value, data, offset) {
    if (typeof value === 'number' || typeof value === 'boolean') data[0] = value;
    else if (value.isMatrix3) {
      const e = value.elements;
      data.set([e[0], e[1], e[2], 0, e[3], e[4], e[5], 0, e[6], e[7], e[8], 0]);
    } else if (ArrayBuffer.isView(value)) data.set(new value.constructor(value.buffer, value.byteOffset, data.length));
    else value.toArray(data, offset);
  }
  function changed(value, index, indexArray, cache) {
    const key = index + '_' + indexArray, cached = cache[key];
    if (cached === undefined) {
      cache[key] = typeof value === 'number' || typeof value === 'boolean' ? value : ArrayBuffer.isView(value) ? value.slice() : value.clone();
      return true;
    }
    if (typeof value === 'number' || typeof value === 'boolean') { if (cached !== value) { cache[key] = value; return true; } return false; }
    if (ArrayBuffer.isView(value)) return true;
    if (cached.equals(value) === false) { cached.copy(value); return true; }
    return false;
  }
  function update(state, group, identity) {
    const write = (uniform, i, j) => {
      const value = uniform.value;
      if (!changed(value, i, j, identity.source.__cache)) return;
      const source = identity.uniforms?.get(uniform) ?? uniform;
      if (Array.isArray(value)) {
        let arrayOffset = 0;
        for (const v of value) {
          const info = uniformSize(v);
          writeValue(v, source.__data, arrayOffset);
          if (typeof v !== 'number' && typeof v !== 'boolean' && !v.isMatrix3 && !ArrayBuffer.isView(v)) arrayOffset += info.storage / 4;
        }
      } else writeValue(value, source.__data, 0);
      // gl.bufferSubData: a write past the buffer end is an INVALID_VALUE no-op.
      const data = new Uint8Array(source.__data.buffer, source.__data.byteOffset, source.__data.byteLength);
      if (source.__offset + data.byteLength <= state.bytes.byteLength) state.bytes.set(data, source.__offset);
    };
    group.uniforms.forEach((item, i) => { if (Array.isArray(item)) item.forEach((u, j) => write(u, i, j)); else write(item, i, 0); });
  }
  function bytesOf(group) {
    const identity = threeUniformGroupState(group);
    let state = states.get(identity.generation);
    if (!state) states.set(identity.generation, state = prepare(group, identity));
    if (state.frame !== self.frame) { update(state, group, identity); state.frame = self.frame; }
    return state;
  }
  // std140 alignment/size of a reflection layout node.
  const roundUp = (a, v) => Math.ceil(v / a) * a;
  function std140(node) {
    switch (node.k) {
      case 'num': return node.n === 1 ? {align: 4, size: 4} : node.n === 2 ? {align: 8, size: 8} : {align: 16, size: node.n * 4};
      case 'mat': return {align: 16, size: 16 * node.c};
      case 'array': { const e = std140(node.elem); const stride = roundUp(16, e.size); return {align: 16, size: stride * node.n, stride}; }
      case 'struct': {
        let end = 0, align = 16;
        for (const f of node.fields) { const l = std140(f.node); end = roundUp(l.align, end) + l.size; align = Math.max(align, roundUp(16, l.align)); }
        return {align, size: roundUp(align, end)};
      }
    }
    fail('UNIFORMS', 'Unsupported uniform block member');
  }
  function copy(view, node, src, at, base) {
    const read = (offset, s) => offset + 4 > src.byteLength ? 0 : s === 'float' ? src.getFloat32(offset, true) : s === 'int' ? src.getInt32(offset, true) : src.getUint32(offset, true);
    switch (node.k) {
      case 'num': for (let i = 0; i < node.n; i++) writeScalar(view, base + node.offset + i * 4, node.s, read(at + i * 4, node.s === 'bool' ? 'uint' : node.s)); return;
      case 'mat': for (let c = 0; c < node.c; c++) for (let r = 0; r < node.r; r++) view.setFloat32(base + node.offset + c * node.colStride + r * 4, read(at + c * 16 + r * 4, 'float'), true); return;
      case 'array': { const {stride} = std140(node); for (let i = 0; i < node.n; i++) copy(view, node.elem, src, at + i * stride, base + node.offset + i * node.stride); return; }
      case 'struct': {
        let cursor = 0;
        for (const f of node.fields) { const l = std140(f.node); cursor = roundUp(l.align, cursor); copy(view, f.node, src, at + cursor, base); cursor += l.size; }
        return;
      }
    }
  }
  function pack(reflection, material, bytes, groups = material?.uniformsGroups ?? []) {
    // WebGLRenderer.setProgram updates every group the material lists.
    const updated = new Map(groups.map(g => [g, bytesOf(g)]));
    if (!reflection.blocks?.length) return;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (const block of reflection.blocks) {
      const group = groups.find(g => g.name === block.name);
      if (!group) fail('UNIFORMS', `Uniform block ${block.name} has no uniforms group of that name`);
      const src = updated.get(group).view;
      let cursor = 0;
      for (const member of block.members) {
        const l = std140(member.node);
        cursor = roundUp(l.align, cursor);
        copy(view, member.node, src, cursor, 0);
        cursor += l.size;
      }
    }
  }
  return self;
}
