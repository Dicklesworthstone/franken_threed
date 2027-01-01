/** GLSL ES 3.00 (ESSL) -> WGSL compiler for source ShaderMaterial programs.
 *
 * compileEsslProgram(vertexSource, fragmentSource, options) preprocesses, parses
 * and type-checks both stages, then emits two WGSL modules with a shared
 * resource interface and a reflection record:
 *
 *   group(0) binding(0)   one uniform buffer: every non-sampler uniform of both
 *                         stages, in a generated layout (reflection.uniforms
 *                         gives each leaf's byte offset; bool -> u32, scalar and
 *                         vec2 arrays -> vec4 elements, structs @align(16)).
 *   group(1) 2k / 2k+1    texture / sampler pair for the k-th sampler uniform
 *                         (arrays expand per element; indices must be constant,
 *                         as ESSL 3.00 already requires).
 *
 * Semantics preserved explicitly (not by regex substitution):
 * - GLSL global stage I/O becomes private variables copied by generated entry
 *   points, so helper functions keep reading/writing them as globals.
 * - Clip depth: gl_Position.z is remapped from GL [-w, w] to WebGPU [0, w]
 *   (option clipDepth:'gl', the default); gl_FragCoord is reported in GL window
 *   coordinates (bottom-left origin) using the internal f3d_target uniform
 *   (framebuffer width/height), and dFdy keeps GL's upward sign.
 * - Vector == / != reduce with all()/any() as in GLSL; `mod` uses GLSL's
 *   floor definition; out/inout parameters copy in/out through temporaries at
 *   the call, in source evaluation order; side-effecting ?:, &&, || and ++/--
 *   inside expressions are lowered to statements; swizzle stores are split per
 *   component; combined samplers split into texture + sampler, including as
 *   function parameters.
 * - Implicit-derivative sampling inside non-uniform control flow keeps the GL
 *   behavior (derivatives undefined in divergent quads, identical to ESSL) by
 *   disabling WGSL's derivative_uniformity diagnostic. This is the same
 *   semantics, not a hidden approximation.
 * Points (option points:true): each vertex is drawn as an instanced quad of
 * gl_PointSize pixels (clamped to [1, maxPointSize]), a clipped center drops the
 * whole point as GL does, and gl_PointCoord uses GL's upper-left origin.
 * Switch fallthrough expands reachable case suffixes without replacing native
 * break/continue targets; switch-local storage is shared across source labels.
 * ESSL 3.00 struct varyings flatten numeric members into inter-stage locations,
 * preserving matrix columns and smooth/flat/centroid interpolation.
 * Integer cube samplers use a layered view of the same owned image, retaining
 * source face selection, nearest texels and derivative/explicit mip levels.
 * Unsupported constructs (gl_ClipDistance, ...)
 * throw EsslError; nothing is dropped.
 * No performance claim.
 */
import {preprocess, EsslError, essError} from './essl_preprocess.mjs';
import {parse} from './essl_parse.mjs';
import {evaluateEsslConstant} from './essl_constants.mjs';
export {EsslError};

// ---------------------------------------------------------------------------
// Types
const S = s => ({k: 's', s}), V = (s, n) => ({k: 'v', s, n}), M = (c, r) => ({k: 'm', c, r});
const VOID = {k: 'void'}, FLOAT = S('float'), INT = S('int'), UINT = S('uint'), BOOL = S('bool');
// Blocks flatten into distinct reflected fields. Bound this expansion before
// allocating element tables; ordinary uniform arrays stay compact in the IR.
const MAX_UNIFORM_BLOCK_MEMBERS = 4096;
// Sampler arrays become individual resource parameters, not WGSL value arrays.
const MAX_SAMPLER_PARAMETER_ELEMENTS = 4096;
// A fragment array expands into individual WGSL entry-point members. The
// renderer checks the device's smaller attachment limit; bound compilation too.
const MAX_FRAGMENT_OUTPUT_LOCATIONS = 4096;
const SCALAR_PREFIX = {float: '', int: 'i', uint: 'u', bool: 'b'};
const WGSL_SCALAR = {float: 'f32', int: 'i32', uint: 'u32', bool: 'bool'};
const SAMPLERS = {
  sampler2D: {dim: '2d', s: 'float'}, sampler3D: {dim: '3d', s: 'float'}, samplerCube: {dim: 'cube', s: 'float'},
  sampler2DArray: {dim: '2d-array', s: 'float'}, sampler2DShadow: {dim: '2d', s: 'float', shadow: true},
  samplerCubeShadow: {dim: 'cube', s: 'float', shadow: true}, sampler2DArrayShadow: {dim: '2d-array', s: 'float', shadow: true},
  isampler2D: {dim: '2d', s: 'int'}, isampler3D: {dim: '3d', s: 'int'}, isamplerCube: {dim: 'cube', s: 'int'}, isampler2DArray: {dim: '2d-array', s: 'int'},
  usampler2D: {dim: '2d', s: 'uint'}, usampler3D: {dim: '3d', s: 'uint'}, usamplerCube: {dim: 'cube', s: 'uint'}, usampler2DArray: {dim: '2d-array', s: 'uint'},
};
const integerSampler = type => type.s === 'int' || type.s === 'uint';
const samplerElement = type => type.k === 'smp' ? type : type.k === 'a' && type.of.k === 'smp' ? type.of : null;
function basicType(name) {
  if (name === 'void') return VOID;
  if (WGSL_SCALAR[name]) return S(name);
  let m = /^(b|i|u)?vec([234])$/.exec(name);
  if (m) return V({b: 'bool', i: 'int', u: 'uint'}[m[1]] ?? 'float', Number(m[2]));
  m = /^mat([234])(?:x([234]))?$/.exec(name);
  if (m) return M(Number(m[1]), Number(m[2] ?? m[1]));
  if (SAMPLERS[name]) return {k: 'smp', name, ...SAMPLERS[name]};
  return null;
}
const isScalar = t => t.k === 's', isVec = t => t.k === 'v', isMat = t => t.k === 'm';
const isNumeric = t => (t.k === 's' || t.k === 'v') && t.s !== 'bool';
const comps = t => t.k === 's' ? 1 : t.k === 'v' ? t.n : t.k === 'm' ? t.c * t.r : 0;
const scalarOf = t => t.k === 's' || t.k === 'v' ? t.s : t.k === 'm' ? 'float' : t.k === 'a' ? scalarOf(t.of) : null;
/** Inter-stage slots: matrices by column, arrays by element, structs by member. */
function ioSlots(t, shared) {
  const plain = x => x.k === 's' || x.k === 'v';
  if (plain(t)) return [{suffix: '', access: '', type: t}];
  if (t.k === 'm') return Array.from({length: t.c}, (_, i) => ({suffix: `_c${i}`, access: `[${i}]`, type: V('float', t.r)}));
  if (t.k === 'a' && plain(t.of)) return Array.from({length: t.n}, (_, i) => ({suffix: `_e${i}`, access: `[${i}]`, type: t.of}));
  if (t.k === 'a' && t.of.k === 'm') return Array.from({length: t.n * t.of.c}, (_, k) => ({suffix: `_e${Math.floor(k / t.of.c)}_c${k % t.of.c}`, access: `[${Math.floor(k / t.of.c)}][${k % t.of.c}]`, type: V('float', t.of.r)}));
  if (t.k === 'st') return shared.structs.get(t.name).fields.flatMap((f, i) =>
    ioSlots(f.type, shared).map(slot => ({...slot, suffix: `_f${i}${slot.suffix}`, access: `.${safe(f.name)}${slot.access}`})));
  essError(`Invalid stage I/O type (${glslName(t)})`);
}
const withScalar = (t, s) => t.k === 's' ? S(s) : t.k === 'v' ? V(s, t.n) : t;
const vecOf = (s, n) => n === 1 ? S(s) : V(s, n);
function same(a, b) {
  if (a.k !== b.k) return false;
  switch (a.k) {
    case 's': return a.s === b.s; case 'v': return a.s === b.s && a.n === b.n; case 'm': return a.c === b.c && a.r === b.r;
    case 'st': return a.name === b.name; case 'a': return a.n === b.n && same(a.of, b.of); case 'smp': return a.name === b.name;
    default: return true;
  }
}
function glslName(t) {
  switch (t.k) {
    case 's': return t.s; case 'v': return SCALAR_PREFIX[t.s] + 'vec' + t.n;
    case 'm': return t.c === t.r ? `mat${t.c}` : `mat${t.c}x${t.r}`;
    case 'st': return t.name; case 'a': return `${glslName(t.of)}[${t.n}]`; case 'smp': return t.name; default: return 'void';
  }
}
const typeKey = glslName;

// Possible exits of a source case, used only to stop suffix duplication.
// Break/continue inside a nested loop stay there; a nested switch consumes
// its own breaks. Conditional exits retain the reachable fallthrough path.
function switchCaseFlow(list) {
  const union = (a, b) => new Set([...a, ...b]);
  const sequence = (before, after) => {
    const exits = new Set(before);
    if (exits.delete('next')) for (const exit of after) exits.add(exit);
    return exits;
  };
  const statement = node => {
    if (['break', 'continue', 'return', 'discard'].includes(node.k)) return new Set([node.k]);
    if (node.k === 'block') return switchCaseFlow(node.list);
    if (node.k === 'if') return union(statement(node.a), node.b ? statement(node.b) : new Set(['next']));
    if (['while', 'do', 'for'].includes(node.k))
      return new Set(['next', ...[...statement(node.body)].filter(exit => ['return', 'discard'].includes(exit))]);
    if (node.k === 'switch') {
      let next = new Set(['next']), exits = new Set();
      for (const c of [...node.cases].reverse()) {
        next = sequence(switchCaseFlow(c.body), next);
        exits = union(exits, next);
      }
      const breaks = exits.delete('break');
      if (!node.cases.some(c => c.value === null) || breaks) exits.add('next');
      return exits;
    }
    return new Set(['next']);
  };
  let exits = new Set(['next']);
  for (const node of list) exits = sequence(exits, statement(node));
  return exits;
}


// Every WGSL keyword, reserved word, predeclared type and builtin function this
// compiler may emit. User identifiers matching one gain a trailing underscore.
const RESERVED = new Set(`alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while
NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become binding_array cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield
bool f16 f32 i32 u32 vec2 vec3 vec4 mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 array atomic ptr sampler sampler_comparison texture_1d texture_2d texture_2d_array texture_3d texture_cube texture_cube_array texture_depth_2d texture_depth_cube texture_depth_2d_array texture_multisampled_2d texture_storage_2d
vec2f vec3f vec4f vec2i vec3i vec4i vec2u vec3u vec4u vec2h vec3h vec4h mat2x2f mat3x3f mat4x4f
abs acos acosh all any arrayLength asin asinh atan atan2 atanh bitcast ceil clamp cos cosh countLeadingZeros countOneBits countTrailingZeros cross degrees determinant distance dot dpdx dpdxCoarse dpdxFine dpdy dpdyCoarse dpdyFine exp exp2 extractBits faceForward firstLeadingBit firstTrailingBit floor fma fract frexp fwidth fwidthCoarse fwidthFine insertBits inverseSqrt ldexp length log log2 max min mix modf normalize pack2x16float pack2x16snorm pack2x16unorm pack4x8snorm pack4x8unorm pow quantizeToF16 radians reflect refract reverseBits round saturate select sign sin sinh smoothstep sqrt step storageBarrier tan tanh textureDimensions textureGather textureGatherCompare textureLoad textureNumLayers textureNumLevels textureNumSamples textureSample textureSampleBias textureSampleCompare textureSampleCompareLevel textureSampleGrad textureSampleLevel textureSampleBaseClampToEdge transpose trunc unpack2x16float unpack2x16snorm unpack2x16unorm unpack4x8snorm unpack4x8unorm workgroupBarrier main`.split(/\s+/));
const safe = name => (RESERVED.has(name) || name.startsWith('__') || name.startsWith('f3d_') ? name + '_' : name);

// ---------------------------------------------------------------------------
// Uniform-buffer representation and layout (WGSL uniform address space rules)
const roundUp = (k, n) => Math.ceil(n / k) * k;

/** Compile one program. Returns {vertex, fragment, reflection}. */
export function compileEsslProgram(vertexSource, fragmentSource, {defines = {}, clipDepth = 'gl', points = false, maxPointSize = 1024, rows = 'webgpu', forwardMrt = false} = {}) {
  if (clipDepth !== 'gl' && clipDepth !== 'webgpu') essError('clipDepth must be gl or webgpu');
  if (rows !== 'gl' && rows !== 'webgpu') essError('rows must be gl or webgpu');
  if (typeof points !== 'boolean' || !(maxPointSize >= 1)) essError('Invalid point options');
  const shared = {
    forwardMrt,
    uniforms: new Map(),      // name -> {type, field}
    uniformOrder: [],
    samplers: new Map(),      // name -> {type, count, bindings: [k...]}
    samplerCount: 0,
    blocks: new Map(),        // uniform block name -> flattened member uniform names, in order
    structs: new Map(),       // name -> {fields:[{name, type}], wname}
    needsTarget: false,
    // rows:'gl' stores framebuffer rows bottom-up as GL does (clip Y negated), so
    // a texture rendered here is sampled with GL's uv convention. The caller
    // swaps the pipeline's frontFace to keep GL winding.
    glRows: rows === 'gl',
  };
  const units = {};
  for (const stage of ['vertex', 'fragment']) {
    const source = stage === 'vertex' ? vertexSource : fragmentSource;
    const pre = preprocess(source, {defines});
    units[stage] = new Unit(stage, parse(pre.tokens), shared, esslVersion(pre.version));
    units[stage].points = points;
    units[stage].declare();
  }
  // Link stage interfaces before emitting either entry point.
  const varyings = [];
  for (const out of units.vertex.outputs) {
    if (out.builtin) continue;
    varyings.push({name: out.name, type: out.type, flat: out.flat, centroid: out.centroid, location: null});
  }
  let location = 0;
  for (const v of varyings) {
    const input = units.fragment.inputs.find(i => i.name === v.name);
    if (input && !same(input.type, v.type)) essError(`Varying ${v.name} type differs between stages`);
    if (input && v.type.k === 'st' && (input.flat !== v.flat || input.centroid !== v.centroid))
      essError(`Varying ${v.name} interpolation differs between stages`);
    const slots = ioSlots(v.type, shared);
    v.flat = v.flat || input?.flat || slots.some(slot => scalarOf(slot.type) !== 'float');
    v.centroid ||= input?.centroid ?? false;
    v.location = location;
    location += slots.length;
  }
  // GL links a fragment input without a vertex output only if the input is never
  // used; fragmentEntry() enforces that after translation (unused inputs vanish).
  // Point sprites: GL rasterizes each vertex as a gl_PointSize square; here an
  // instanced quad per vertex, with gl_PointCoord as one extra varying.
  if (points) shared.needsTarget = true;
  const pointCoordLocation = points ? location : null;
  const vertex = units.vertex.emit({varyings, clipDepth, pointCoordLocation, maxPointSize});
  const fragment = units.fragment.emit({varyings, clipDepth, pointCoordLocation});
  const reflection = reflect(shared, units, varyings);
  if (forwardMrt) {
    reflection.outputs = reflection.outputs.filter(o => o.location === 0);
    if (reflection.outputs.length) reflection.outputs.push(
      {name: 'f3d_motion', glslType: 'vec4', location: 3},
      {name: 'f3d_flags', glslType: 'vec2', location: 4});
  }
  return {vertex, fragment, reflection: {...reflection, points, maxPointSize: points ? maxPointSize : null, rows}};
}

/** Compile one stage without a partner (corpus validation and diagnostics):
 * stage I/O locations follow declaration order. */
export function compileEsslStage(stage, source, {defines = {}, clipDepth = 'gl'} = {}) {
  const shared = {uniforms: new Map(), uniformOrder: [], samplers: new Map(), samplerCount: 0, blocks: new Map(), structs: new Map(), needsTarget: false};
  const pre = preprocess(source, {defines});
  const unit = new Unit(stage, parse(pre.tokens), shared, esslVersion(pre.version));
  unit.declare();
  const io = stage === 'vertex' ? unit.outputs : unit.inputs;
  let location = 0;
  const varyings = io.map(v => {
    const slots = ioSlots(v.type, shared);
    const r = {name: v.name, type: v.type, flat: v.flat || slots.some(slot => scalarOf(slot.type) !== 'float'), centroid: v.centroid, location};
    location += slots.length; return r;
  });
  return unit.emit({varyings, clipDepth});
}

function esslVersion(v) {
  if (v === null || /^100\b/.test(v)) return 100;
  if (/^300\s+es\b/.test(v)) return 300;
  essError(`Unsupported #version ${v}`);
}
// ESSL 1.00 texture builtins and their ESSL 3.00 equivalents.
const ESSL1_TEXTURE = {texture2D: 'texture', textureCube: 'texture', texture2DProj: 'textureProj', texture2DLod: 'textureLod',
  textureCubeLod: 'textureLod', texture2DProjLod: 'textureProjLod', texture2DLodEXT: 'textureLod', textureCubeLodEXT: 'textureLod',
  texture2DProjLodEXT: 'textureProjLod', texture2DGradEXT: 'textureGrad', texture2DProjGradEXT: 'textureProjGrad', textureCubeGradEXT: 'textureGrad'};
const TEXTURE_SAMPLE_FORMS = new Set(['texture', 'textureLod', 'textureGrad', 'textureOffset', 'textureLodOffset', 'textureGradOffset',
  'textureProj', 'textureProjLod', 'textureProjGrad', 'textureProjOffset', 'textureProjLodOffset', 'textureProjGradOffset']);

function reflect(shared, units, varyings) {
  // Layout must match Unit.uniformStruct(); computed once here.
  const fields = [];
  const fieldsByKey = new Map();
  let offset = 0, align = 16;
  for (const name of shared.uniformOrder) {
    const u = shared.uniforms.get(name);
    const lay = layoutOf(u.repr, shared);
    offset = roundUp(lay.align, offset);
    const field = {name: u.reflectionName ?? name, glslType: glslName(u.type), offset, size: lay.size,
      node: describe(u.type, u.repr, offset, shared), ...(u.blockName ? {blockName: u.blockName, memberName: u.memberName} : {})};
    fields.push(field); fieldsByKey.set(name, field);
    offset += lay.size; align = Math.max(align, lay.align);
  }
  const samplingOffsets = new Map(), depthReferenceClampOffsets = new Map();
  for (const sampler of shared.samplers.values()) if (integerSampler(sampler.type) || sampler.type.shadow) {
    const offsets = sampler.type.shadow ? depthReferenceClampOffsets : samplingOffsets;
    for (const binding of sampler.bindings) {
      offset = roundUp(16, offset); offsets.set(binding, offset); offset += 16;
    }
  }
  let targetOffset = null;
  if (shared.needsTarget) { offset = roundUp(16, offset); targetOffset = offset; offset += 16; }
  const size = Math.max(16, roundUp(16, offset));
  const textures = [];
  for (const [name, s] of shared.samplers) s.bindings.forEach((binding, element) => textures.push({
    name, element: s.count === null ? null : element, glslType: s.type.name, dimension: s.type.dim,
    ...(integerSampler(s.type) && s.type.dim === 'cube' ? {viewDimension: '2d-array'} : {}),
    sampleType: s.type.shadow ? 'depth' : s.type.s === 'float' ? 'float' : s.type.s === 'int' ? 'sint' : 'uint',
    comparison: !!s.type.shadow, textureBinding: binding * 2, samplerBinding: binding * 2 + 1,
    ...(samplingOffsets.has(binding) ? {samplingOffset: samplingOffsets.get(binding)} : {}),
    ...(depthReferenceClampOffsets.has(binding) ? {depthReferenceClampOffset: depthReferenceClampOffsets.get(binding)} : {})}));
  return {
    uniformBufferSize: size, uniforms: fields, targetOffset, integerSampling: shared.integerSampling === true,
    blocks: [...shared.blocks].map(([name, members]) => ({name, members: members.map(m => fieldsByKey.get(m))})),
    textures,
    attributes: units.vertex.inputs.filter(i => !i.builtin).map(i => ({name: i.name, glslType: glslName(i.type), location: i.location,
      locations: i.type.k === 'm' ? i.type.c : 1, components: i.type.k === 'm' ? i.type.r : comps(i.type), scalar: scalarOf(i.type)})),
    varyings: varyings.map(v => ({name: v.name, glslType: glslName(v.type), location: v.location, flat: v.flat, centroid: v.centroid})),
    outputs: units.fragment.outputs.filter(o => !o.builtin).flatMap(o =>
      ioSlots(o.type, shared).map((slot, i) => ({name: o.name + slot.access,
        glslType: glslName(slot.type), location: o.location + i}))),
    writesPointSize: units.vertex.used.has('gl_PointSize'),
    usesFragCoord: units.fragment.used.has('gl_FragCoord'),
    ...(shared.implicitCubeLod ? {implicitCubeLod: true} : {}),
    ...(shared.viewDx && shared.viewDy && varyings.some(v => v.name === 'vViewPosition' && same(v.type, V('float', 3)))
      ? {viewPositionDerivatives: true} : {}),
    ...(shared.normalDx && shared.normalDy && varyings.some(v => v.name === 'vNormal' && same(v.type, V('float', 3)))
      ? {normalDerivatives: true} : {}),
    ...(shared.bumpDx && shared.bumpDy && varyings.some(v => v.name === 'vBumpMapUv' && same(v.type, V('float', 2)))
      ? {bumpDerivatives: true} : {}),
    writesFragDepth: units.fragment.used.has('gl_FragDepth'),
    usesFrontFacing: units.fragment.used.has('gl_FrontFacing'),
    discards: units.fragment.discards,
    usesVertexIndex: units.vertex.used.has('gl_VertexID'), usesInstanceIndex: units.vertex.used.has('gl_InstanceID'),
  };
}

/** Uniform-address-space representation of a GLSL type. */
function uniformRepr(t, shared) {
  switch (t.k) {
    case 's': return t.s === 'bool' ? {k: 's', s: 'uint', fromBool: true} : t;
    case 'v': return t.s === 'bool' ? {k: 'v', s: 'uint', n: t.n, fromBool: true} : t;
    case 'm': return t;
    case 'st': return {k: 'st', name: t.name, uniform: needsStructConversion(t.name, shared)};
    case 'a': {
      const of = t.of;
      if ((of.k === 's') || (of.k === 'v' && of.n <= 2)) return {k: 'a', n: t.n, of: V(of.s === 'bool' ? 'uint' : of.s, 4), wrapped: of};
      if (of.k === 'v' && of.s === 'bool') return {k: 'a', n: t.n, of: V('uint', 4), wrapped: of};
      // Two-row matrices have 8-byte columns. Uniform arrays still require
      // 16-byte alignment/stride: wrap each matrix without padding its columns.
      // mat3x2 therefore occupies 32 bytes per array element, not 24 or 48.
      if (of.k === 'm' && of.r === 2) return {k: 'a', n: t.n, of: {...of, arrayElement: true}, wrapped: of};
      if (of.k === 'a') essError('Arrays of arrays are not ESSL 3.00');
      return {k: 'a', n: t.n, of: uniformRepr(of, shared)};
    }
    default: essError(`Type ${glslName(t)} cannot be a uniform`);
  }
}
function needsStructConversion(name, shared) {
  const s = shared.structs.get(name);
  return s.fields.some(f => { const r = uniformRepr(f.type, shared); return r.fromBool || r.wrapped || r.uniform || (r.k === 'a' && r.of.uniform); });
}
function layoutOf(t, shared) {
  switch (t.k) {
    case 's': return {align: 4, size: 4};
    case 'v': return {align: t.n === 2 ? 8 : 16, size: t.n * 4};
    case 'm': {
      const col = layoutOf(V('float', t.r), shared), stride = roundUp(col.align, col.size), size = stride * t.c;
      return {align: t.arrayElement ? 16 : col.align, size: t.arrayElement ? roundUp(16, size) : size, colStride: stride};
    }
    case 'a': { const e = layoutOf(t.of, shared); const stride = roundUp(e.align, e.size); return {align: e.align, size: stride * t.n, stride}; }
    case 'st': {
      const s = shared.structs.get(t.name);
      let offset = 0, align = 16;
      for (const f of s.fields) {
        const r = t.uniform !== undefined || true ? uniformRepr(f.type, shared) : f.type;
        const l = layoutOf(r, shared);
        offset = roundUp(l.align, offset) + l.size; align = Math.max(align, l.align);
      }
      return {align, size: roundUp(align, offset)};
    }
    default: essError('Unsized layout');
  }
}
/** CPU packing plan node for a GLSL-typed value at a byte offset. */
function describe(t, repr, offset, shared) {
  switch (t.k) {
    case 's': case 'v': return {k: 'num', s: t.s, n: comps(t), offset};
    case 'm': { const l = layoutOf(t, shared); return {k: 'mat', c: t.c, r: t.r, offset, colStride: l.colStride}; }
    case 'a': {
      const l = layoutOf(repr, shared);
      return {k: 'array', n: t.n, stride: l.stride, offset, elem: describe(t.of, repr.wrapped ? repr.of : repr.of, 0, shared)};
    }
    case 'st': {
      const s = shared.structs.get(t.name), fields = [];
      let o = 0;
      for (const f of s.fields) {
        const r = uniformRepr(f.type, shared), l = layoutOf(r, shared);
        o = roundUp(l.align, o);
        fields.push({name: f.name, node: describe(f.type, r, offset + o, shared)});
        o += l.size;
      }
      return {k: 'struct', name: t.name, offset, fields};
    }
  }
}

// ---------------------------------------------------------------------------
const BUILTIN_VARS = {
  vertex: {gl_Position: {type: V('float', 4), w: 'f3d_Position', out: true}, gl_PointSize: {type: FLOAT, w: 'f3d_PointSize', out: true},
    gl_VertexID: {type: INT, w: 'f3d_VertexID'}, gl_InstanceID: {type: INT, w: 'f3d_InstanceID'}},
  fragment: {gl_FragCoord: {type: V('float', 4), w: 'f3d_FragCoord'}, gl_FrontFacing: {type: BOOL, w: 'f3d_FrontFacing'},
    gl_PointCoord: {type: V('float', 2), w: 'f3d_PointCoord'},
    gl_FragDepth: {type: FLOAT, w: 'f3d_FragDepth', out: true}},
};

class Unit {
  constructor(stage, decls, shared, version = 300) {
    Object.assign(this, {stage, decls, shared, version});
    this.globals = new Map();     // name -> symbol
    this.functions = new Map();   // name -> [{params, ret, wname, decl}]
    this.userFunctionNames = new Set(decls.filter(d => d.k === 'func' || d.k === 'proto').map(d => d.name));
    this.inputs = []; this.outputs = [];
    this.privates = [];           // module-scope var<private> lines
    this.consts = [];             // module-scope const lines
    this.deferredInit = [];       // global initializers evaluated at entry
    this.used = new Set();
    this.usedGlobals = new Set();
    this.helpers = new Map();
    this.uniformMatrixElements = new Map();
    this.localStructs = [];
    this.temp = 0;
    this.discards = false;
  }
  // ---- declarations -------------------------------------------------------
  resolveType(spec, arraySpec = null, scope = null) {
    let t;
    if (spec.struct) { this.defineStruct(spec.struct, scope); t = {k: 'st', name: spec.struct.name}; }
    else {
      t = basicType(spec.name);
      if (!t) {
        if (!this.shared.structs.has(spec.name)) essError(`Unknown type ${spec.name}`);
        t = {k: 'st', name: spec.name};
      }
    }
    for (const a of [spec.array, arraySpec]) {
      if (a === null || a === undefined) continue;
      if (a === 'unsized') { t = {k: 'a', of: t, n: null}; continue; }
      const n = this.constInt(a, scope);
      if (!(n > 0)) essError('Array size must be a positive constant', a.line);
      t = {k: 'a', of: t, n};
    }
    return t;
  }
  defineStruct(st) {
    const existing = this.shared.structs.get(st.name);
    const fields = st.fields.map(f => ({name: f.name, type: this.resolveType(f.type, f.array)}));
    if (existing) {
      if (existing.fields.length !== fields.length || existing.fields.some((f, i) => f.name !== fields[i].name || !same(f.type, fields[i].type)))
        essError(`Struct ${st.name} differs between declarations`, st.line);
      return;
    }
    this.shared.structs.set(st.name, {fields, wname: safe(st.name)});
  }
  constInt(e, scope) {
    const constant = this.constant(e, scope);
    if (constant?.type.k !== 's' || !['int', 'uint'].includes(constant.type.s) || !Number.isSafeInteger(constant.value))
      essError('Expected a constant integer expression', e.line);
    return constant.value;
  }
  constant(e, scope) {
    return evaluateEsslConstant(e, {lookup: name => this.lookup(name, scope), basicType, parseNumber, same,
      structs: this.shared.structs,
      // Declarations may precede a user overload; lexical variables can also
      // hide a builtin name and must never be evaluated as the builtin.
      isUserFunction: name => this.userFunctionNames.has(name) || this.lookup(name, scope) !== undefined});
  }
  constValue(e, scope) {
    return this.constant(e, scope)?.value;
  }
  lookup(name, scope) {
    for (let s = scope; s; s = s.parent) if (s.vars.has(name)) return s.vars.get(name);
    return this.globals.get(name);
  }
  declare() {
    for (const d of this.decls) {
      if (d.k === 'struct') { this.defineStruct(d.struct); continue; }
      if (d.k === 'ublock') { this.declareBlock(d); continue; }
      if (d.k === 'proto') { this.signature(d); continue; }
      if (d.k === 'func') { this.signature(d); continue; }
      if (d.k === 'var') this.declareGlobal(d);
    }
  }
  signature(d) {
    let samplerElements = 0;
    const params = d.params.map(p => {
      const type = this.resolveType(p.type, p.array);
      if (samplerElement(type)) {
        if (p.q === 'out' || p.q === 'inout') essError('Samplers cannot be out or inout parameters', p.line);
        const count = type.k === 'a' ? type.n : 1;
        if (type.k === 'a') {
          const size = p.array ?? p.type.array, scalar = size && size !== 'unsized' ? this.expr(size, {scope: null, pre: []}).t : null;
          if (!Number.isSafeInteger(count) || count < 1 || scalar?.k !== 's' || !['int', 'uint'].includes(scalar.s))
            essError('Sampler array parameters require a positive constant integer size', p.line);
        }
        samplerElements += count;
        if (samplerElements > MAX_SAMPLER_PARAMETER_ELEMENTS)
          essError(`Sampler parameter expansion exceeds ${MAX_SAMPLER_PARAMETER_ELEMENTS} elements`, p.line);
      }
      return {q: p.q, name: p.name, type};
    });
    const ret = this.resolveType(d.ret);
    const list = this.functions.get(d.name) ?? [];
    let f = list.find(x => x.params.length === params.length && x.params.every((p, i) => same(p.type, params[i].type)));
    if (!f) { f = {name: d.name, params, ret, decl: null}; list.push(f); this.functions.set(d.name, list); }
    if (d.k === 'func') {
      if (f.decl) essError(`Function ${d.name} redefined`, d.line);
      f.decl = d; f.params = params;
    }
  }
  declareBlock(d) {
    // Block members flatten into the default uniform buffer; the reflection keeps
    // each block's member order so a caller can fill it from its std140 group.
    // Link by the source block name and ordered member types. Instance names
    // are stage-local and need not match between vertex and fragment shaders.
    if (this.version !== 300) essError('Uniform blocks require ESSL 3.00', d.line);
    if (d.array === 'unsized') essError('Uniform block arrays require an explicit size', d.line);
    const count = d.array === null ? null : this.constValue(d.array, null);
    if (d.array !== null) {
      const type = this.expr(d.array, {scope: null, pre: []}).t;
      if (!Number.isSafeInteger(count) || count <= 0 || type.k !== 's' || !['int', 'uint'].includes(type.s))
        essError('Uniform block array size must be a positive constant integer', d.line);
    }
    const fields = d.fields.map(f => ({name: f.name, type: this.resolveType(f.type, f.array)}));
    if (fields.length === 0) essError('Uniform blocks need at least one member', d.line);
    const declarations = this.shared.blockDeclarations ??= new Map();
    let known = declarations.get(d.name);
    if (known && (known.count !== count || known.hasInstance !== Boolean(d.instance) || known.fields.length !== fields.length ||
        fields.some((f, i) => f.name !== known.fields[i].name || !same(f.type, known.fields[i].type))))
      essError(`Uniform block ${d.name} differs between stages`, d.line);
    if (!known) {
      const memberCount = (count ?? 1) * fields.length, previousCount = this.shared.blockMemberCount ?? 0;
      if (!Number.isSafeInteger(memberCount) || memberCount > MAX_UNIFORM_BLOCK_MEMBERS - previousCount)
        essError(`Uniform block expansion exceeds ${MAX_UNIFORM_BLOCK_MEMBERS} members`, d.line);
      this.shared.blockMemberCount = previousCount + memberCount;
      const elements = Array.from({length: count ?? 1}, (_, i) => {
        // Punctuation keeps these private keys outside the source identifier
        // namespace, including implementation-reserved spellings. Preserve
        // the source block/member names separately in reflection diagnostics.
        const blockName = count === null ? d.name : `${d.name}[${i}]`;
        const members = fields.map((_, j) => `@f3d:block:${declarations.size}:${i}:${j}`);
        fields.forEach((f, j) => {
          this.addUniform(members[j], f.type, d.line);
          Object.assign(this.shared.uniforms.get(members[j]), {field: `f3d_block${declarations.size}_${i}_${j}`,
            blockName, memberName: f.name, reflectionName: count === null ? d.instance ? `${d.instance}_${f.name}` : f.name
              : `${blockName}.${f.name}`});
        });
        this.shared.blocks.set(blockName, members);
        return {fields: new Map(fields.map((f, j) => [f.name, members[j]]))};
      });
      known = {count, fields, elements, hasInstance: Boolean(d.instance)}; declarations.set(d.name, known);
    }
    if (d.instance) this.globals.set(d.instance, {kind: 'ublock',
      ...(count === null ? known.elements[0] : {elements: known.elements})});
    else for (const f of fields) {
      this.globals.set(f.name, {kind: 'uniform', type: f.type, name: known.elements[0].fields.get(f.name)});
    }
  }
  addUniform(name, type, line) {
    const existing = this.shared.uniforms.get(name);
    if (existing) { if (!same(existing.type, type)) essError(`Uniform ${name} has different types in the two stages`, line); return; }
    this.shared.uniforms.set(name, {type, repr: uniformRepr(type, this.shared), field: safe(name)});
    this.shared.uniformOrder.push(name);
  }
  declareGlobal(d) {
    const storage = d.q.storage === 'varying' ? (this.stage === 'vertex' ? 'out' : 'in') : d.q.storage;
    for (const v of d.list) {
      let type = this.resolveType(d.type, v.array);
      if (type.k === 'a' && type.n === null) {
        if (!v.init) essError('Unsized array needs an initializer', v.line);
        const n = v.init.k === 'ctor' ? v.init.args.length : null;
        if (!n) essError('Cannot size array', v.line);
        type = {k: 'a', of: type.of, n};
      }
      if (storage === 'uniform') {
        if (type.k === 'smp' || (type.k === 'a' && type.of.k === 'smp')) {
          const smp = type.k === 'smp' ? type : type.of;
          let s = this.shared.samplers.get(v.name);
          if (s && (s.type.name !== smp.name || s.count !== (type.k === 'a' ? type.n : null))) essError(`Sampler ${v.name} differs between stages`, v.line);
          if (!s) {
            const count = type.k === 'a' ? type.n : null;
            s = {type: smp, count, bindings: Array.from({length: count ?? 1}, () => this.shared.samplerCount++)};
            this.shared.samplers.set(v.name, s);
          }
          this.globals.set(v.name, {kind: 'sampler', type, name: v.name, sampler: s});
          continue;
        }
        this.addUniform(v.name, type, v.line);
        this.globals.set(v.name, {kind: 'uniform', type, name: v.name});
        continue;
      }
      if (type.k === 'smp' || (type.k === 'a' && type.of.k === 'smp')) essError('Samplers must be uniforms', v.line);
      const w = safe(v.name);
      if (storage === 'in' || storage === 'out') {
        if (type.k === 'a' && type.of.k === 'st') essError('Arrays of structs are not ESSL stage I/O', v.line);
        if (type.k === 'st') {
          if (this.version !== 300 || (this.stage === 'vertex') !== (storage === 'out'))
            essError('Struct stage I/O requires ESSL 3.00 vertex outputs or fragment inputs', v.line);
          const fields = this.shared.structs.get(type.name).fields;
          if (fields.some(f => !['s', 'v', 'm'].includes(f.type.k) || scalarOf(f.type) === 'bool'))
            essError('ESSL struct varyings require numeric scalar, vector or matrix members', v.line);
          if (fields.some(f => scalarOf(f.type) !== 'float') && d.q.interp !== 'flat')
            essError('Integer struct varyings require flat interpolation', v.line);
        }
        if (storage === 'in' && this.stage === 'vertex' && type.k === 'a') essError('Vertex inputs cannot be arrays', v.line);
        if (type.k === 's' && type.s === 'bool' || type.k === 'v' && type.s === 'bool') essError('Boolean stage I/O is not ESSL', v.line);
        const fragmentOutput = this.stage === 'fragment' && storage === 'out';
        if (fragmentOutput) {
          const element = type.k === 'a' ? type.of : type;
          if (!['s', 'v'].includes(element.k) || !['float', 'int', 'uint'].includes(element.s))
            essError('Fragment outputs require numeric scalars, vectors or one-dimensional arrays of them', v.line);
          if (d.q.centroid) essError('Fragment outputs cannot use centroid interpolation', v.line);
          if (type.k === 'a') {
            if (this.version !== 300) essError('Fragment output arrays require ESSL 3.00', v.line);
            const size = v.array ?? d.type.array, scalar = size && size !== 'unsized' ? this.expr(size, {scope: null, pre: []}).t : null;
            if (!Number.isSafeInteger(type.n) || type.n < 1 || scalar?.k !== 's' || !['int', 'uint'].includes(scalar.s))
              essError('Fragment output arrays require a positive constant integer size', v.line);
          }
        }
        const io = {name: v.name, type, w, flat: d.q.interp === 'flat', centroid: d.q.centroid, location: d.q.layout?.location ?? null, line: v.line};
        (storage === 'in' ? this.inputs : this.outputs).push(io);
        this.privates.push(`var<private> ${w}: ${this.wgsl(type)};`);
        this.globals.set(v.name, {kind: 'global', type, w, fragmentOutputArray: fragmentOutput && type.k === 'a'});
        continue;
      }
      if (storage === 'const') {
        if (!v.init) essError('const needs an initializer', v.line);
        const value = this.constValue(v.init, null);
        const sym = {kind: 'global', type, w, constValue: value, isConst: true,
          textureBiasRange: this.textureBiasRange(v.init, null)};
        this.globals.set(v.name, sym);
        sym.pendingInit = {decl: v, type, w};
        continue;
      }
      const sym = {kind: 'global', type, w};
      this.globals.set(v.name, sym);
      this.privates.push(`var<private> ${w}: ${this.wgsl(type)};`);
      if (v.init) this.deferredInit.push({decl: v, type, w});
    }
  }
  // ---- type strings -------------------------------------------------------
  wgsl(t, uniform = false) {
    if (uniform) return this.wgslUniform(uniformRepr(t, this.shared));
    switch (t.k) {
      case 's': return WGSL_SCALAR[t.s];
      case 'v': return `vec${t.n}<${WGSL_SCALAR[t.s]}>`;
      case 'm': return `mat${t.c}x${t.r}<f32>`;
      case 'st': return this.shared.structs.get(t.name).wname;
      case 'a': return `array<${this.wgsl(t.of)}, ${t.n}>`;
      case 'void': return '';
      default: essError(`No WGSL value type for ${glslName(t)}`);
    }
  }
  wgslUniform(r) {
    switch (r.k) {
      case 's': return WGSL_SCALAR[r.s];
      case 'v': return `vec${r.n}<${WGSL_SCALAR[r.s]}>`;
      case 'm': {
        if (!r.arrayElement) return `mat${r.c}x${r.r}<f32>`;
        const name = `f3d_uniform_mat${r.c}x${r.r}`;
        this.uniformMatrixElements.set(name, r);
        return name;
      }
      case 'st': return this.shared.structs.get(r.name).wname + (r.uniform ? '_u' : '');
      case 'a': return `array<${this.wgslUniform(r.of)}, ${r.n}>`;
    }
  }
  // ---- emission -----------------------------------------------------------
  emit({varyings, clipDepth, pointCoordLocation = null, maxPointSize = 1024}) {
    const body = [];
    // Functions (user definitions only; prototypes merge into definitions).
    const groups = new Map();
    for (const [name, list] of this.functions) {
      const defined = list.filter(f => f.decl);
      defined.forEach((f, i) => { f.wname = defined.length > 1 ? `${safe(name)}_${f.params.map(p => typeKey(p.type).replace(/\W/g, '')).join('_') || 'v'}` : safe(name); });
      groups.set(name, defined);
    }
    // Global const initializers: WGSL module const when const-evaluable, else
    // a private initialized at entry before main(), in declaration order.
    const deferredConsts = [];
    for (const sym of this.globals.values()) {
      if (!sym.pendingInit) continue;
      const {decl, type, w} = sym.pendingInit;
      const ctx = this.context(null, null);
      const value = this.coerce(this.expr(decl.init, ctx), type, decl.line);
      if (!ctx.pre.length && !ctx.runtime && this.constEvaluable(decl.init)) { sym.wgslConst = true; this.consts.push(`const ${w}: ${this.wgsl(type)} = ${value.c};`); }
      else { this.privates.push(`var<private> ${w}: ${this.wgsl(type)};`); deferredConsts.push({decl, type, w}); }
    }
    this.deferredInit = [...deferredConsts, ...this.deferredInit];
    const fnLines = [];
    for (const list of groups.values()) for (const f of list) fnLines.push(...this.func(f));
    const initLines = [];
    for (const {decl, type, w} of this.deferredInit) {
      const ctx = this.context(null, null);
      const value = this.coerce(this.expr(decl.init, ctx), type, decl.line);
      initLines.push(...ctx.pre, `${w} = ${value.c};`);
    }
    const mainList = groups.get('main');
    if (!mainList?.length) essError(`${this.stage} shader has no main()`);
    const entry = this.stage === 'vertex' ? this.vertexEntry(varyings, initLines, clipDepth, pointCoordLocation, maxPointSize) : this.fragmentEntry(varyings, initLines, pointCoordLocation);
    // Structs used by this unit (all known structs; unused ones are harmless).
    for (const [name, s] of this.shared.structs) {
      const fields = s.fields.map((f, i) => `${i === 0 ? '@align(16) ' : ''}${safe(f.name)}: ${this.wgsl(f.type)},`);
      body.push(`struct ${s.wname} {`, ...fields.map(x => '  ' + x), '};');
      if (needsStructConversion(name, this.shared)) {
        body.push(`struct ${s.wname}_u {`, ...s.fields.map((f, i) => `  ${i === 0 ? '@align(16) ' : ''}${safe(f.name)}: ${this.wgsl(f.type, true)},`), '};');
        body.push(`fn f3d_from_u_${s.wname}(v: ${s.wname}_u) -> ${s.wname} {`, `  var r: ${s.wname};`,
          ...s.fields.map(f => `  r.${safe(f.name)} = ${this.fromUniform(`v.${safe(f.name)}`, f.type)};`), '  return r;', '}');
      }
    }
    const uniformFields = this.shared.uniformOrder.map(n => { const u = this.shared.uniforms.get(n); return `  ${u.field}: ${this.wgslUniform(u.repr)},`; });
    for (const sampler of this.shared.samplers.values()) if (integerSampler(sampler.type) || sampler.type.shadow)
      for (const binding of sampler.bindings) uniformFields.push(`  f3d_${sampler.type.shadow ? 'depth_reference_clamp' : 'sampling'}_${binding}: vec4<u32>,`);
    if (this.shared.needsTarget) uniformFields.push('  f3d_target: vec4<f32>,');
    if (!uniformFields.length) uniformFields.push('  f3d_pad: vec4<f32>,');
    body.push('struct F3DUniforms {', ...uniformFields, '};', '@group(0) @binding(0) var<uniform> f3d_u: F3DUniforms;');
    for (const [, s] of this.shared.samplers) {
      // Declared in both modules so binding numbers are identical everywhere.
    }
    for (const [name, s] of this.shared.samplers) s.bindings.forEach((b, i) => {
      const base = s.count === null ? safe(name) : `${safe(name)}_${i}`;
      body.push(`@group(1) @binding(${b * 2}) var ${base}_texture: ${textureType(s.type)};`,
        `@group(1) @binding(${b * 2 + 1}) var ${base}_sampler: ${s.type.shadow ? 'sampler_comparison' : 'sampler'};`);
    });
    const matrixElements = [...this.uniformMatrixElements].map(([name, t]) =>
      `struct ${name} { @align(16) value: mat${t.c}x${t.r}<f32>, };`);
    const out = ['diagnostic(off, derivative_uniformity);', ...matrixElements, ...body, ...this.consts, ...this.privates, ...this.localStructs,
      ...[...this.helpers.values()], ...fnLines, ...entry];
    return out.join('\n') + '\n';
  }
  constEvaluable(e, scope = null) {
    const constant = a => this.constEvaluable(a, scope);
    switch (e.k) {
      case 'num': case 'bool': return true;
      case 'paren': return constant(e.e);
      case 'id': return !!this.lookup(e.name, scope)?.wgslConst;
      case 'unary': return constant(e.a);
      case 'bin': return constant(e.a) && constant(e.b);
      case 'cond': return constant(e.c) && constant(e.a) && constant(e.b);
      case 'ctor': return e.args.every(constant);
      case 'field': return constant(e.a);
      case 'index': return constant(e.a) && constant(e.index);
      case 'call': return !this.functions.has(e.name) && ['sin', 'cos', 'sqrt', 'pow', 'normalize', 'abs', 'sign', 'min', 'max', 'clamp', 'exp', 'log', 'exp2', 'log2', 'radians', 'degrees', 'tan', 'floor', 'ceil', 'fract', 'length', 'dot', 'cross'].includes(e.name) && e.args.every(constant);
      default: return false;
    }
  }
  vertexEntry(varyings, initLines, clipDepth, pointCoordLocation = null, maxPointSize = 1024) {
    const fields = [], copy = [];
    let location = 0;
    for (const i of this.inputs) {
      if (i.location !== null) location = i.location;
      i.location = location;
      if (i.type.k === 'm') {
        for (let c = 0; c < i.type.c; c++) fields.push(`@location(${location + c}) ${i.w}_c${c}: vec${i.type.r}<f32>,`);
        copy.push(`${i.w} = mat${i.type.c}x${i.type.r}<f32>(${Array.from({length: i.type.c}, (_, c) => `input.${i.w}_c${c}`).join(', ')});`);
        location += i.type.c;
      } else { fields.push(`@location(${location}) ${i.w}: ${this.wgsl(i.type)},`); copy.push(`${i.w} = input.${i.w};`); location++; }
    }
    const points = pointCoordLocation !== null;
    if (points) {
      // One instance per source vertex; vertex_index selects the quad corner.
      fields.push('@builtin(vertex_index) f3d_corner_index: u32,', '@builtin(instance_index) f3d_point_index: u32,');
      if (this.used.has('gl_VertexID')) copy.push('f3d_VertexID = i32(input.f3d_point_index);');
      if (this.used.has('gl_InstanceID')) copy.push('f3d_InstanceID = 0;');
      this.builtinPrivate('gl_PointSize', BUILTIN_VARS.vertex.gl_PointSize);
      copy.push('f3d_PointSize = 1.0;');
    } else {
      if (this.used.has('gl_VertexID')) { fields.push('@builtin(vertex_index) f3d_vertex_index: u32,'); copy.push('f3d_VertexID = i32(input.f3d_vertex_index);'); }
      if (this.used.has('gl_InstanceID')) { fields.push('@builtin(instance_index) f3d_instance_index: u32,'); copy.push('f3d_InstanceID = i32(input.f3d_instance_index);'); }
    }
    const outFields = ['@builtin(position) f3d_position: vec4<f32>,'], outCopy = [];
    for (const v of varyings) {
      const o = this.outputs.find(x => x.name === v.name);
      const interp = v.flat ? ' @interpolate(flat)' : v.centroid ? ' @interpolate(perspective, centroid)' : '';
      ioSlots(v.type, this.shared).forEach((slot, k) => {
        // Generated member names cannot collide with user varying identifiers.
        const field = v.type.k === 'st' ? `f3d_v${v.location + k}` : o.w + slot.suffix;
        outFields.push(`@location(${v.location + k})${interp} ${field}: ${this.wgsl(slot.type)},`);
        outCopy.push(`out.${field} = ${o.w}${slot.access};`);
      });
    }
    if (points) outFields.push(`@location(${pointCoordLocation}) f3d_point_coord: vec2<f32>,`);
    const lines = [];
    if (fields.length) lines.push('struct F3DVertexIn {', ...fields.map(f => '  ' + f), '};');
    lines.push('struct F3DVertexOut {', ...outFields.map(f => '  ' + f), '};');
    const pointLines = !points ? [] : [
      // GL clips a point by its vertex: a center outside the clip volume drops the whole point.
      '  let f3d_p = f3d_Position;',
      clipDepth === 'gl'
        ? '  let f3d_inside = all(abs(f3d_p.xyz) <= vec3<f32>(f3d_p.w)) && f3d_p.w > 0.0;'
        : '  let f3d_inside = all(abs(f3d_p.xy) <= vec2<f32>(f3d_p.w)) && f3d_p.z >= 0.0 && f3d_p.z <= f3d_p.w && f3d_p.w > 0.0;',
      `  let f3d_size = clamp(f3d_PointSize, 1.0, ${Number(maxPointSize).toFixed(1)});`,
      '  let f3d_corner = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0))[input.f3d_corner_index];',
      // Half-size in NDC is size / viewport (f3d_target.zw = viewport width/height in pixels).
      '  let f3d_offset = f3d_corner * f3d_size / f3d_u.f3d_target.zw * f3d_p.w;',
      '  out.f3d_position = select(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec4<f32>(out.f3d_position.xy + f3d_offset, out.f3d_position.zw), f3d_inside);',
      // GL gl_PointCoord: origin at the upper-left of the point square.
      '  out.f3d_point_coord = vec2<f32>(0.5 + 0.5 * f3d_corner.x, 0.5 - 0.5 * f3d_corner.y);'];
    lines.push(`@vertex fn f3d_vertex(${fields.length ? 'input: F3DVertexIn' : ''}) -> F3DVertexOut {`,
      ...copy.map(x => '  ' + x), ...initLines.map(x => '  ' + x), `  ${this.mainName()}();`, '  var out: F3DVertexOut;',
      // Remap the completed GL clip vector. On Metal the scalar sum can
      // contract with the projection and change which touching face wins
      // the depth test (r186 webgl_materials_video under camera motion).
      clipDepth === 'gl' ? '  out.f3d_position = vec4<f32>(f3d_Position.xy, dot(f3d_Position.zw, vec2<f32>(0.5)), f3d_Position.w);'
        : '  out.f3d_position = f3d_Position;',
      ...pointLines, ...(this.shared.glRows ? ['  out.f3d_position.y = -out.f3d_position.y;'] : []), ...outCopy.map(x => '  ' + x), '  return out;', '}');
    return lines;
  }
  fragmentEntry(varyings, initLines, pointCoordLocation = null) {
    const fields = [], copy = [];
    for (const i of this.inputs) if (!varyings.some(v => v.name === i.name) && this.usedGlobals.has(i.name))
      essError(`Fragment input ${i.name} is used but not written by the vertex stage`);
    if (this.used.has('gl_PointCoord')) {
      if (pointCoordLocation === null) essError('gl_PointCoord is only defined for point primitives');
      fields.push(`@location(${pointCoordLocation}) f3d_point_coord: vec2<f32>,`);
      copy.push('f3d_PointCoord = input.f3d_point_coord;');
    }
    for (const i of this.inputs) {
      const v = varyings.find(x => x.name === i.name);
      if (!v) continue;
      i.location = v.location;
      const interp = v.flat ? ' @interpolate(flat)' : v.centroid ? ' @interpolate(perspective, centroid)' : '';
      ioSlots(i.type, this.shared).forEach((slot, k) => {
        const field = i.type.k === 'st' ? `f3d_v${v.location + k}` : i.w + slot.suffix;
        fields.push(`@location(${v.location + k})${interp} ${field}: ${this.wgsl(slot.type)},`);
        copy.push(`${i.w}${slot.access} = input.${field};`);
      });
    }
    if (this.used.has('gl_FragCoord')) {
      fields.push('@builtin(position) f3d_frag_position: vec4<f32>,');
      // GL window coordinates: bottom-left origin of the framebuffer.
      copy.push(this.shared.glRows ? 'f3d_FragCoord = input.f3d_frag_position;'
        : 'f3d_FragCoord = vec4<f32>(input.f3d_frag_position.x, f3d_u.f3d_target.y - input.f3d_frag_position.y, input.f3d_frag_position.z, input.f3d_frag_position.w);');
    }
    if (this.used.has('gl_FrontFacing')) { fields.push('@builtin(front_facing) f3d_front_facing: bool,'); copy.push('f3d_FrontFacing = input.f3d_front_facing;'); }
    const outFields = [], outCopy = [];
    const locations = new Set();
    let outputCount = 0;
    for (const o of this.outputs) {
      if (o.location === null) {
        if (this.outputs.length !== 1) essError('Multiple fragment outputs require explicit locations', o.line);
        o.location = 0;
      }
      const count = o.type.k === 'a' ? o.type.n : 1;
      if (!Number.isSafeInteger(o.location) || o.location < 0 || !Number.isSafeInteger(o.location + count - 1))
        essError('Fragment output location must be a nonnegative integer', o.line);
      outputCount += count;
      if (outputCount > MAX_FRAGMENT_OUTPUT_LOCATIONS)
        essError(`Fragment output expansion exceeds ${MAX_FRAGMENT_OUTPUT_LOCATIONS} locations`, o.line);
      ioSlots(o.type, this.shared).forEach((slot, i) => {
        const location = o.location + i;
        if (locations.has(location)) essError(`Fragment output location ${location} is already occupied`, o.line);
        locations.add(location);
        // The WebGL drawing buffer exposes only location zero. The other
        // attachments of this internal pass are private to the renderer.
        if (this.shared.forwardMrt && location !== 0) return;
        // A private array retains normal GLSL value/copy semantics. Only the
        // final interface expands; generated member names cannot alias a user
        // output such as colors_e0 next to an array called colors.
        const field = o.type.k === 'a' ? `f3d_o${location}` : o.w;
        outFields.push(`@location(${location}) ${field}: ${this.wgsl(slot.type)},`);
        outCopy.push(`out.${field} = ${o.w}${slot.access};`);
      });
    }
    if (this.shared.forwardMrt && locations.has(0)) {
      // Overwriting an opaque PBR fragment must also invalidate its velocity
      // and deferred-lighting flag. Discard and depth tests cover all outputs.
      // A pretranslated program may run on either motion layout. RG keeps
      // the velocity sentinel and RGBA also invalidates object depth.
      outFields.push('@location(3) f3d_motion: vec4<f32>,', '@location(4) f3d_flags: vec2<f32>,');
      outCopy.push('out.f3d_motion = vec4<f32>(100.0, 100.0, 0.0, 0.0);', 'out.f3d_flags = vec2<f32>(0.0, 1.0 / 255.0);');
    }
    if (this.used.has('gl_FragDepth')) { outFields.push('@builtin(frag_depth) f3d_frag_depth: f32,'); outCopy.push('out.f3d_frag_depth = f3d_FragDepth;'); }
    const lines = [];
    if (fields.length) lines.push('struct F3DFragmentIn {', ...fields.map(f => '  ' + f), '};');
    if (outFields.length) lines.push('struct F3DFragmentOut {', ...outFields.map(f => '  ' + f), '};');
    lines.push(`@fragment fn f3d_fragment(${fields.length ? 'input: F3DFragmentIn' : ''})${outFields.length ? ' -> F3DFragmentOut' : ''} {`,
      ...copy.map(x => '  ' + x), ...initLines.map(x => '  ' + x), `  ${this.mainName()}();`,
      ...(outFields.length ? ['  var out: F3DFragmentOut;', ...outCopy.map(x => '  ' + x), '  return out;'] : []), '}');
    return lines;
  }
  mainName() { return this.functions.get('main').find(f => f.decl).wname; }

  // ---- functions & statements --------------------------------------------
  context(fn, scope) { return {fn, scope, pre: []}; }
  func(f) {
    const scope = {vars: new Map(), parent: null};
    const params = [];
    for (const p of f.params) {
      const sampler = samplerElement(p.type);
      // Keep generated names out of the source parameter namespace. Unnamed
      // formals retain their physical slots without adding source locals.
      const w = sampler && (p.type.k === 'a' || p.name === null) ? `f3d_samplers_${params.length}`
        : p.name === null ? `f3d_parameter_${params.length}` : safe(p.name);
      if (sampler) {
        const count = p.type.k === 'a' ? p.type.n : null;
        for (let i = 0; i < (count ?? 1); i++) {
          const base = count === null ? w : `${w}_${i}`;
          params.push(`${base}_texture: ${textureType(sampler)}`, `${base}_sampler: ${sampler.shadow ? 'sampler_comparison' : 'sampler'}`);
          if (integerSampler(sampler)) params.push(`${base}_sampling: vec4<u32>`);
          if (sampler.shadow) params.push(`${base}_depth_reference_clamp: u32`);
        }
        if (p.name !== null) scope.vars.set(p.name, {kind: 'samplerParam', type: p.type, w, count});
      } else if (p.q === 'out' || p.q === 'inout') {
        params.push(`${w}: ptr<function, ${this.wgsl(p.type)}>`);
        if (p.name !== null) scope.vars.set(p.name, {kind: 'pparam', type: p.type, w});
      } else {
        // Parameters are mutable locals in GLSL: copy into a var.
        params.push(`${w}_in: ${this.wgsl(p.type)}`);
        if (p.name !== null) scope.vars.set(p.name, {kind: 'local', type: p.type, w, paramCopy: true});
      }
    }
    const ret = f.ret.k === 'void' ? '' : ` -> ${this.wgsl(f.ret)}`;
    const ctx = this.context(f, scope);
    const copies = [...scope.vars.values()].filter(v => v.paramCopy).map(v => `var ${v.w}: ${this.wgsl(v.type)} = ${v.w}_in;`);
    const body = this.statements(f.decl.body.list, ctx, scope);
    // WGSL requires a return at the end of non-void functions reached by flow analysis.
    const tail = f.ret.k !== 'void' && !endsWithReturn(body) ? [`return ${zero(this, f.ret)};`] : [];
    return [`fn ${f.wname}(${params.join(', ')})${ret} {`, ...[...copies, ...body, ...tail].map(x => '  ' + x), '}'];
  }
  statements(list, ctx, scope) {
    const out = [];
    for (const s of list) out.push(...this.statement(s, ctx, scope));
    return out;
  }
  block(s, ctx, scope) {
    const inner = {vars: new Map(), parent: scope};
    if (s.k === 'block') return this.statements(s.list, ctx, s.scoped ? inner : scope);
    return this.statement(s, ctx, inner);
  }
  hoisted(ctx, fn) {
    const saved = ctx.pre; ctx.pre = [];
    const result = fn();
    const pre = ctx.pre; ctx.pre = saved;
    return {pre, result};
  }
  statement(s, ctx, scope) {
    ctx.scope = scope;
    switch (s.k) {
      case 'empty': return [];
      case 'struct': {
        this.defineStruct(s.struct);
        return [];
      }
      case 'block': {
        if (!s.scoped) return this.statements(s.list, ctx, scope);
        const inner = this.statements(s.list, ctx, {vars: new Map(), parent: scope});
        return ['{', ...inner.map(x => '  ' + x), '}'];
      }
      case 'var': return this.localVar(s, ctx, scope);
      case 'expr': {
        const {pre, result} = this.hoisted(ctx, () => this.exprStatement(s.e, ctx));
        return [...pre, ...result];
      }
      case 'if': {
        const {pre, result} = this.hoisted(ctx, () => this.coerceBool(this.expr(s.c, ctx), s.line));
        const a = this.block(s.a, ctx, scope), b = s.b ? this.block(s.b, ctx, scope) : null;
        return [...pre, `if (${result.c}) {`, ...a.map(x => '  ' + x), ...(b ? ['} else {', ...b.map(x => '  ' + x)] : []), '}'];
      }
      case 'while': {
        const inner = {vars: new Map(), parent: scope};
        const {pre, result} = this.hoisted(ctx, () => this.condition(s.c, ctx, inner));
        const body = this.block(s.body, ctx, inner);
        return ['loop {', ...[...pre, ...result.decl, `if (!(${result.c})) { break; }`, ...body].map(x => '  ' + x), '}'];
      }
      case 'do': {
        const body = this.block(s.body, ctx, scope);
        const {pre, result} = this.hoisted(ctx, () => this.coerceBool(this.expr(s.c, ctx), s.line));
        return ['loop {', ...body.map(x => '  ' + x), '  continuing {', ...[...pre, `break if !(${result.c});`].map(x => '    ' + x), '  }', '}'];
      }
      case 'for': {
        const inner = {vars: new Map(), parent: scope};
        ctx.scope = inner;
        const init = s.init ? this.statement(s.init, ctx, inner) : [];
        let cond = {pre: [], result: {c: 'true', decl: []}};
        if (s.cond) cond = this.hoisted(ctx, () => this.condition(s.cond, ctx, inner));
        const step = s.step ? this.hoisted(ctx, () => this.exprStatement(s.step, ctx)) : {pre: [], result: []};
        const body = this.block(s.body, ctx, inner);
        const stepLines = [...step.pre, ...step.result];
        return ['{', ...init.map(x => '  ' + x), '  loop {',
          ...[...cond.pre, ...cond.result.decl, `if (!(${cond.result.c})) { break; }`, ...body].map(x => '    ' + x),
          ...(stepLines.length ? ['    continuing {', ...stepLines.map(x => '      ' + x), '    }'] : []), '  }', '}'];
      }
      case 'switch': return this.switchStatement(s, ctx, scope);
      case 'break': return ['break;'];
      case 'continue': return ['continue;'];
      case 'discard': this.discards = true; return ['discard;'];
      case 'return': {
        if (!s.e) return ['return;'];
        const {pre, result} = this.hoisted(ctx, () => this.coerce(this.expr(s.e, ctx), ctx.fn.ret, s.line));
        return [...pre, `return ${result.c};`];
      }
      default: essError(`Unsupported statement ${s.k}`, s.line);
    }
  }
  condition(c, ctx, scope) {
    if (c.k === 'condDecl') {
      const type = this.resolveType(c.type, null, scope), w = this.local(c.name, type, scope);
      const v = this.coerce(this.expr(c.init, ctx), type, c.line);
      return {c: w, decl: [`var ${w}: ${this.wgsl(type)} = ${v.c};`]};
    }
    return {...this.coerceBool(this.expr(c, ctx), c.line), decl: []};
  }
  switchStatement(s, ctx, scope) {
    const {pre, result} = this.hoisted(ctx, () => this.expr(s.e, ctx));
    if (!(result.t.k === 's' && (result.t.s === 'int' || result.t.s === 'uint'))) essError('switch needs an integer selector', s.line);
    // Source labels share one lexical scope. Mutable storage moves out of the
    // cases, but its initializers stay at their original execution point.
    // Named compile-time constants remain available when entered at a later label.
    const inner = {vars: new Map(), parent: scope, switchDeclarations: []};
    const groups = [], seen = new Set();
    let labels = [], hasDefault = false;
    for (const [i, c] of s.cases.entries()) {
      if (c.value === null) {
        if (hasDefault) essError('Duplicate switch default', s.line);
        hasDefault = true; labels.push(null);
      } else {
        ctx.scope = inner;
        const label = this.hoisted(ctx, () => this.expr(c.value, ctx));
        const constant = this.constant(c.value, inner);
        if (!same(label.result.t, result.t) || (!constant && (label.pre.length || !this.constEvaluable(c.value, inner))))
          essError('case needs a constant integer matching the switch selector', c.value.line);
        const value = constant?.value;
        let code = label.result.c;
        if (Number.isInteger(value)) {
          const integer = result.t.s === 'uint' ? value >>> 0 : value | 0;
          if (seen.has(integer)) essError('Duplicate switch case', c.value.line);
          seen.add(integer);
          code = String(integer) + (result.t.s === 'uint' ? 'u' : '');
        }
        labels.push(code);
      }
      if (!c.body.length && i < s.cases.length - 1) continue;
      const code = [];
      let falls = true;
      for (const node of c.body) {
        const emitted = this.statement(node, ctx, inner); // Still check unreachable declarations/types.
        if (falls) code.push(...emitted);
        falls &&= switchCaseFlow([node]).has('next');
      }
      groups.push({labels, code, falls});
      labels = [];
    }
    const lines = ['switch (' + result.c + ') {'];
    let duplicatedBytes = 0;
    for (const [i, g] of groups.entries()) {
      const body = [];
      for (let j = i; j < groups.length; j++) {
        body.push(...groups[j].code);
        if (j > i) {
          duplicatedBytes += groups[j].code.reduce((n, line) => n + line.length + 1, 0);
          if (duplicatedBytes > 1024 * 1024)
            essError('switch fallthrough expansion exceeds 1 MiB', s.line);
        }
        if (!groups[j].falls) break;
      }
      if (body.at(-1) === 'break;') body.pop(); // WGSL cases already break.
      const values = g.labels.filter(value => value !== null);
      const label = g.labels.includes(null) ? (values.length ? 'case ' + values.join(', ') + ', default' : 'default')
        : 'case ' + values.join(', ');
      lines.push('  ' + label + ': {', ...body.map(line => '    ' + line), '  }');
    }
    if (!hasDefault) lines.push('  default: {}');
    lines.push('}');
    if (!inner.switchDeclarations.length) return [...pre, ...lines];
    return ['{', ...[...pre, ...inner.switchDeclarations, ...lines].map(line => '  ' + line), '}'];
  }
  local(name, type, scope) {
    if (scope.switchDeclarations && scope.vars.has(name)) essError('Duplicate switch-local declaration ' + name);
    let w = scope.switchDeclarations ? this.tmp() + '_' + safe(name) : safe(name);
    // Avoid WGSL redeclaration in the same scope after GLSL shadowing a parameter.
    scope.vars.set(name, {kind: 'local', type, w});
    return w;
  }
  localVar(s, ctx, scope) {
    const out = [];
    for (const v of s.list) {
      if (s.type.struct) this.defineStruct(s.type.struct);
      let type = this.resolveType(s.type, v.array, scope);
      if (type.k === 'a' && type.n === null) {
        if (v.init?.k !== 'ctor') essError('Cannot size array', v.line);
        type = {k: 'a', of: type.of, n: v.init.args.length};
      }
      let init = null, wgslConst = false;
      if (v.init) {
        const {pre, result} = this.hoisted(ctx, () => this.coerce(this.expr(v.init, ctx), type, v.line));
        (scope.switchDeclarations && s.q.storage === 'const' ? scope.switchDeclarations : out).push(...pre);
        init = result.c;
        wgslConst = s.q.storage === 'const' && !pre.length && this.constEvaluable(v.init, scope);
      }
      const constant = s.q.storage === 'const' ? this.constValue(v.init, scope) : undefined;
      const textureBiasRange = s.q.storage === 'const' ? this.textureBiasRange(v.init, scope) : null;
      const w = this.local(v.name, type, scope);
      const sym = scope.vars.get(v.name);
      if (s.q.storage === 'const') {
        if (constant !== undefined) sym.constValue = constant;
        sym.textureBiasRange = textureBiasRange;
        sym.readonly = true; sym.wgslConst = wgslConst;
      }
      const binding = wgslConst ? 'const' : 'let';
      if (scope.switchDeclarations) {
        if (s.q.storage === 'const') scope.switchDeclarations.push(`${binding} ${w}: ${this.wgsl(type)} = ${init};`);
        else {
          scope.switchDeclarations.push(`var ${w}: ${this.wgsl(type)};`);
          if (init !== null) out.push(`${w} = ${init};`);
        }
      } else if (s.q.storage === 'const') out.push(`${binding} ${w}: ${this.wgsl(type)} = ${init};`);
      else out.push(`var ${w}: ${this.wgsl(type)}${init !== null ? ` = ${init}` : ''};`);
    }
    return out;
  }
  /** Expression statement: assignments and increments become WGSL statements. */
  exprStatement(e, ctx) {
    switch (e.k) {
      case 'paren': return this.exprStatement(e.e, ctx);
      case 'seq': return e.list.flatMap(x => { const r = this.exprStatement(x, ctx); const pre = ctx.pre.splice(0); return [...pre, ...r]; });
      case 'assign': return this.assign(e.target, e.op, e.value, ctx, e.line);
      case 'preinc': case 'postinc': return this.assign(e.a, e.op === '++' ? '+=' : '-=', {k: 'num', v: '1', line: e.line, inc: true}, ctx, e.line);
      default: {
        const r = this.expr(e, ctx);
        if (!r.c) return [];
        if (e.k === 'call' && r.t.k === 'void') return [`${r.c};`];
        if (this.impure(e)) return [`_ = ${r.c};`];
        return []; // pure expression statement: no effect
      }
    }
  }
  isUserCall(e) { return e.k === 'call' && this.functions.has(e.name); }
  /** Emit an assignment (simple or compound) including swizzle stores. */
  assign(target, op, valueExpr, ctx, line) {
    const lv = this.lvalue(target, ctx);
    return this.storeLvalue(lv, op, valueExpr, ctx, line);
  }
  lvalueRead(lv) { return lv.swizzle ? `${lv.base}.${lv.swizzle.join('')}` : lv.c; }
  storeLvalue(lv, op, valueExpr, ctx, line) {
    let value = valueExpr.inc ? {c: lv.t.k === 's' && lv.t.s === 'float' || scalarOf(lv.t) === 'float' ? '1.0' : scalarOf(lv.t) === 'uint' ? '1u' : '1', t: S(scalarOf(lv.t))} : this.expr(valueExpr, ctx);
    const binop = op === '=' ? null : op.slice(0, -1);
    if (binop === null) value = this.coerce(value, lv.t, line);
    if (lv.swizzle && lv.swizzle.length > 1) {
      const t = this.tmp();
      const lines = [`let ${t} = ${value.c};`];
      lv.swizzle.forEach((comp, i) => {
        const src = value.t.k === 'v' ? `${t}.${'xyzw'[i]}` : t;
        lines.push(binop === null ? `${lv.base}.${comp} = ${src};`
          : `${lv.base}.${comp} = ${this.binaryCode(binop, {c: `${lv.base}.${comp}`, t: S(scalarOf(lv.t))}, {c: src, t: S(scalarOf(value.t))}, line, ctx).c};`);
      });
      return ['{', ...lines.map(x => '  ' + x), '}'];
    }
    if (binop === null) return [`${lv.c} = ${value.c};`];
    const r = this.binaryCode(binop, {c: lv.c, t: lv.t}, value, line, ctx);
    return [`${lv.c} = ${r.c};`];
  }
  lvalue(e, ctx, indices = null) {
    switch (e.k) {
      case 'paren': return this.lvalue(e.e, ctx, indices);
      case 'id': {
        const s = this.lookup(e.name, ctx.scope);
        if (this.version === 100 && this.stage === 'fragment' && (e.name === 'gl_FragColor' || e.name === 'gl_FragData') && !s)
          return this.essl1FragColor(e.name, e.line);
        const b = BUILTIN_VARS[this.stage][e.name];
        if (b) { this.used.add(e.name); this.builtinPrivate(e.name, b); return {c: b.w, t: b.type}; }
        if (!s) essError(`Undeclared identifier ${e.name}`, e.line);
        if (s.kind === 'pparam') return {c: `(*${s.w})`, t: s.type};
        if (s.kind === 'local' || s.kind === 'global') { if (s.readonly || s.isConst) essError(`Cannot assign to const ${e.name}`, e.line); return {c: s.w, t: s.type, fragmentOutputArray: s.fragmentOutputArray}; }
        essError(`${e.name} is not assignable`, e.line);
      }
      case 'index': {
        const base = this.lvalue(e.a, ctx, indices);
        if (base.fragmentOutputArray) {
          const index = this.fragmentOutputIndex(e.index, base.t, ctx);
          return {c: `${base.c}[${index}]`, t: base.t.of};
        }
        let index = indices?.get(e);
        if (index === undefined) {
          const code = this.indexCode(e.index, ctx);
          index = this.tmp(); ctx.pre.push(`let ${index} = ${code};`);
        }
        if (base.swizzle) {
          const components = base.swizzle.map(component => 'xyzw'.indexOf(component)).join(', ');
          return {c: `${base.base}[array<i32, ${base.swizzle.length}>(${components})[${index}]]`, t: elementType(base.t, e.line)};
        }
        return {c: `${base.c}[${index}]`, t: elementType(base.t, e.line)};
      }
      case 'field': {
        const base = this.lvalue(e.a, ctx, indices);
        if (base.t.k === 'st') {
          const f = this.shared.structs.get(base.t.name).fields.find(x => x.name === e.name);
          if (!f) essError(`No field ${e.name}`, e.line);
          return {c: `${base.c}.${safe(e.name)}`, t: f.type};
        }
        if (base.t.k === 'v') {
          let sw = swizzle(e.name, base.t.n, e.line);
          if (new Set(sw).size !== sw.length) essError('Repeated swizzle components cannot be assigned', e.line);
          if (base.swizzle) sw = sw.map(component => base.swizzle['xyzw'.indexOf(component)]);
          const code = base.swizzle ? base.base : base.c;
          if (sw.length === 1) return {c: `${code}.${sw[0]}`, t: S(base.t.s)};
          return {base: code, swizzle: sw, t: V(base.t.s, sw.length), c: null};
        }
        essError(`Cannot access .${e.name}`, e.line);
      }
      default: essError('Expression is not assignable', e.line);
    }
  }
  builtinPrivate(name, b) {
    const line = `var<private> ${b.w}: ${this.wgsl(b.type)};`;
    if (!this.privates.includes(line)) this.privates.push(line);
    if (name === 'gl_FragCoord') this.shared.needsTarget = true;
  }
  /** GLSL's gl_DepthRange: WebGL's depthRange is never set by r186, and WebGPU
   * viewports are recorded with minDepth 0 / maxDepth 1, so the values are the
   * GL defaults near=0, far=1, diff=1 (read-only, both stages). */
  depthRange() {
    const name = 'gl_DepthRangeParameters';
    if (!this.shared.structs.has(name))
      this.shared.structs.set(name, {fields: ['near', 'far', 'diff'].map(n => ({name: n, type: FLOAT})), wname: 'F3DDepthRange'});
    const line = 'var<private> f3d_DepthRange: F3DDepthRange = F3DDepthRange(0.0, 1.0, 1.0);';
    if (!this.privates.includes(line)) this.privates.push(line);
    return {c: 'f3d_DepthRange', t: {k: 'st', name}};
  }
  tmp() { return `f3d_t${this.temp++}`; }
  indexCode(e, ctx) {
    const r = this.expr(e, ctx);
    if (!(r.t.k === 's' && (r.t.s === 'int' || r.t.s === 'uint'))) essError('Index must be an integer', e.line);
    return r.c;
  }

  // ---- expressions --------------------------------------------------------
  /** Translate an expression to {c, t}; may append hoisted statements to ctx.pre. */
  expr(e, ctx) {
    const r = this.exprRaw(e, ctx);
    return r.u ? this.uniformValue(r) : r;
  }
  uniformValue(r) { return {c: this.fromUniform(r.c, r.t), t: r.t, ref: true}; }
  fromUniform(code, t) {
    switch (t.k) {
      case 's': return t.s === 'bool' ? `(${code} != 0u)` : code;
      case 'v': return t.s === 'bool' ? `(${code} != vec${t.n}<u32>(0u))` : code;
      case 'm': return code;
      case 'st': return needsStructConversion(t.name, this.shared) ? `f3d_from_u_${this.shared.structs.get(t.name).wname}(${code})` : code;
      case 'a': {
        const r = uniformRepr(t, this.shared);
        if (!r.wrapped && !(t.of.k === 'st' && needsStructConversion(t.of.name, this.shared))) return code;
        const name = `f3d_from_u_${typeKey(t).replace(/\W/g, '_')}`;
        const element = r.wrapped ? `v[i].${t.of.k === 'm' ? 'value' : 'xyzw'.slice(0, comps(t.of))}` : 'v[i]';
        if (!this.helpers.has(name)) this.helpers.set(name, [`fn ${name}(v: ${this.wgslUniform(r)}) -> ${this.wgsl(t)} {`, `  var r: ${this.wgsl(t)};`,
          `  for (var i = 0; i < ${t.n}; i++) { r[i] = ${this.fromUniform(element, t.of)}; }`, '  return r;', '}'].join('\n'));
        return `${name}(${code})`;
      }
    }
    return code;
  }
  /** Capture an already-translated operand in a temp when later operands hoisted statements. */
  sequence(ctx, parts) {
    const out = [];
    for (const part of parts) {
      const mark = ctx.pre.length;
      const r = part();
      if (ctx.pre.length > mark) {
        // Earlier operands must be evaluated before these hoisted effects.
        let insertion = mark;
        for (let k = 0; k < out.length; k++) {
          if (out[k].smp || !out[k].c || isLiteralCode(out[k].c)) continue;
          const t = this.tmp();
          ctx.pre.splice(insertion++, 0, `let ${t} = ${out[k].c};`);
          out[k] = {...out[k], c: t};
        }
      }
      out.push(r);
    }
    return out;
  }
  exprRaw(e, ctx) {
    switch (e.k) {
      case 'num': { const n = parseNumber(e.v); return {c: n.code, t: n.type}; }
      case 'bool': return {c: String(e.v), t: BOOL};
      case 'paren': { const r = this.exprRaw(e.e, ctx); return r.u || r.block ? r : {c: `(${r.c})`, t: r.t, smp: r.smp, ref: r.ref, fragmentOutputArray: r.fragmentOutputArray}; }
      case 'id': return this.identifier(e, ctx);
      case 'seq': {
        for (const x of e.list.slice(0, -1)) ctx.pre.push(...this.exprStatement(x, ctx));
        return this.expr(e.list.at(-1), ctx);
      }
      case 'assign': {
        const lv = this.lvalue(e.target, ctx), result = this.tmp();
        ctx.pre.push(...this.storeLvalue(lv, e.op, e.value, ctx, e.line), `let ${result} = ${this.lvalueRead(lv)};`);
        return {c: result, t: lv.t};
      }
      case 'preinc': {
        const lv = this.lvalue(e.a, ctx), result = this.tmp();
        ctx.pre.push(...this.storeLvalue(lv, e.op === '++' ? '+=' : '-=', {inc: true}, ctx, e.line),
          `let ${result} = ${this.lvalueRead(lv)};`);
        return {c: result, t: lv.t};
      }
      case 'postinc': {
        const lv = this.lvalue(e.a, ctx), t = this.tmp();
        ctx.pre.push(`let ${t} = ${this.lvalueRead(lv)};`,
          ...this.storeLvalue(lv, e.op === '++' ? '+=' : '-=', {inc: true}, ctx, e.line));
        return {c: t, t: lv.t};
      }
      case 'unary': {
        const a = this.expr(e.a, ctx);
        if (e.op === '+') return a;
        if (e.op === '-') { if (!isNumeric(a.t) && a.t.k !== 'm') essError('Bad operand for -', e.line); return {c: `(-${a.c})`, t: a.t}; }
        if (e.op === '!') { if (!same(a.t, BOOL)) essError('! needs a bool', e.line); return {c: `(!${a.c})`, t: BOOL}; }
        if (e.op === '~') return {c: `(~${a.c})`, t: a.t};
        break;
      }
      case 'bin': return this.binary(e, ctx);
      case 'cond': return this.conditional(e, ctx);
      case 'index': return this.index(e, ctx);
      case 'field': return this.field(e, ctx);
      case 'method': {
        if (e.name !== 'length' || e.args.length) essError(`Unsupported method .${e.name}()`, e.line);
        const a = this.exprRaw(e.a, ctx);
        if (a.block?.elements) return {c: String(a.block.elements.length), t: INT};
        if (a.t.k === 'a') return {c: String(a.t.n), t: INT};
        if (a.t.k === 'v') return {c: String(a.t.n), t: INT};
        if (a.t.k === 'm') return {c: String(a.t.c), t: INT};
        essError('length() needs an array, vector or matrix', e.line);
      }
      case 'ctor': return this.constructor_(e, ctx);
      case 'call': return this.call(e, ctx);
    }
    essError(`Unsupported expression ${e.k}`, e.line);
  }
  essl1FragColor(name, line) {
    if (name === 'gl_FragData') essError('gl_FragData is not supported; use ESSL 3.00 outputs', line);
    if (!this.outputs.some(o => o.name === 'gl_FragColor')) {
      this.outputs.push({name: 'gl_FragColor', type: V('float', 4), w: 'f3d_FragColor', flat: false, location: 0});
      this.privates.push('var<private> f3d_FragColor: vec4<f32>;');
    }
    return {c: 'f3d_FragColor', t: V('float', 4), ref: true};
  }
  identifier(e, ctx) {
    if (this.version === 100 && this.stage === 'fragment' && (e.name === 'gl_FragColor' || e.name === 'gl_FragData') && !this.lookup(e.name, ctx.scope))
      return this.essl1FragColor(e.name, e.line);
    const b = BUILTIN_VARS[this.stage][e.name];
    if (b && !this.lookup(e.name, ctx.scope)) { this.used.add(e.name); this.builtinPrivate(e.name, b); return {c: b.w, t: b.type, ref: true}; }
    if (e.name === 'gl_DepthRange' && !this.lookup(e.name, ctx.scope)) return this.depthRange();
    if (e.name === 'gl_PointCoord' && !this.points) essError('gl_PointCoord is only defined when drawing points (compile with points: true)', e.line);
    const s = this.lookup(e.name, ctx.scope);
    if (!s) essError(`Undeclared identifier ${e.name}`, e.line);
    switch (s.kind) {
      case 'uniform': return {c: `f3d_u.${this.shared.uniforms.get(s.name).field}`, t: s.type, u: true};
      case 'sampler': return {c: null, t: s.type, smp: {kind: 'global', name: s.name, sampler: s.sampler}};
      case 'samplerParam': return {c: null, t: s.type, smp: {kind: 'param', w: s.w, count: s.count}};
      case 'pparam': return {c: `(*${s.w})`, t: s.type, ref: true};
      case 'ublock': return {c: null, t: {k: 'ublock'}, block: s};
      default: if (this.globals.get(e.name) === s) this.usedGlobals.add(e.name); return {c: s.w, t: s.type, ref: true, fragmentOutputArray: s.fragmentOutputArray};
    }
  }
  samplerNames(r, line) {
    if (!r.smp) essError('Expected a sampler', line);
    if (r.t.k === 'a') essError('Sampler arrays must be indexed with a constant', line);
    if (r.smp.kind === 'param') {
      const base = r.smp.count === null ? r.smp.w : `${r.smp.w}_${r.smp.element}`;
      return {tex: `${base}_texture`, smp: `${base}_sampler`, type: r.t,
        sampling: `${base}_sampling`, depthReferenceClamp: `${base}_depth_reference_clamp`};
    }
    const s = r.smp.sampler, base = s.count === null ? safe(r.smp.name) : `${safe(r.smp.name)}_${r.smp.element}`;
    if (s.count !== null && r.smp.element === undefined) essError('Sampler arrays must be indexed with a constant', line);
    return {tex: `${base}_texture`, smp: `${base}_sampler`, type: s.type,
      sampling: `f3d_u.f3d_sampling_${s.bindings[r.smp.element ?? 0]}`,
      depthReferenceClamp: `f3d_u.f3d_depth_reference_clamp_${s.bindings[r.smp.element ?? 0]}.x`};
  }
  index(e, ctx) {
    const a = this.exprRaw(e.a, ctx);
    if (a.fragmentOutputArray) {
      const index = this.fragmentOutputIndex(e.index, a.t, ctx);
      return {c: `${a.c}[${index}]`, t: a.t.of, ref: true};
    }
    if (a.block?.elements) {
      const index = this.expr(e.index, ctx), k = this.constValue(e.index, ctx.scope);
      if (!['int', 'uint'].includes(index.t.s) || index.t.k !== 's' || !Number.isSafeInteger(k))
        essError('Uniform block array index must be a constant integer expression', e.line);
      if (k < 0 || k >= a.block.elements.length) essError('Uniform block array index out of range', e.line);
      return {c: null, t: {k: 'ublock'}, block: a.block.elements[k]};
    }
    if (a.smp) {
      if (a.t.k !== 'a') essError('Sampler indexing requires an array', e.line);
      const index = this.expr(e.index, ctx), k = this.constValue(e.index, ctx.scope);
      if (index.t.k !== 's' || !['int', 'uint'].includes(index.t.s) || !Number.isSafeInteger(k))
        essError('Sampler array index must be a constant integer expression', e.line);
      if (k < 0 || k >= a.t.n) essError('Sampler array index out of range', e.line);
      return {c: null, t: a.t.of, smp: {...a.smp, element: k}};
    }
    // A stored aggregate contributes its address, not an early value copy:
    // the index expression may itself change its eventual selected element.
    const base = a.u || a.ref || this.constEvaluable(e.a, ctx.scope) ? a : this.capture(a, ctx);
    let index = this.expr(e.index, ctx);
    if (!(index.t.k === 's' && (index.t.s === 'int' || index.t.s === 'uint'))) essError('Index must be an integer', e.line);
    if (!this.constEvaluable(e.index, ctx.scope)) {
      const code = this.tmp(); ctx.pre.push(`let ${code} = ${index.c};`);
      index = {...index, c: code};
    }
    ctx.argumentIndices?.set(e, index.c);
    const t = elementType(a.t, e.line);
    if (a.u) {
      const repr = uniformRepr(a.t, this.shared);
      if (repr.wrapped) {
        const code = `${base.c}[${index.c}].${t.k === 'm' ? 'value' : 'xyzw'.slice(0, comps(t))}`;
        return {c: this.fromUniform(code, t), t, ref: true};
      }
      return {c: `${base.c}[${index.c}]`, t, u: true};
    }
    return {c: `${base.c}[${index.c}]`, t, ref: a.ref};
  }
  /** ESSL 3.00 §4.3.6 restricts the output array's own subscript, not a
   * copied function parameter/local array or a vector component inside it. */
  fragmentOutputIndex(expression, type, ctx) {
    const index = this.expr(expression, ctx), value = this.constValue(expression, ctx.scope);
    if (index.t.k !== 's' || !['int', 'uint'].includes(index.t.s) || !Number.isSafeInteger(value))
      essError('Fragment output array index must be a constant integer expression', expression.line);
    if (value < 0 || value >= type.n) essError('Fragment output array index out of range', expression.line);
    return String(value) + (index.t.s === 'uint' ? 'u' : '');
  }
  field(e, ctx) {
    const a = this.exprRaw(e.a, ctx);
    if (a.block) {
      if (a.block.elements) essError('Uniform block arrays must be indexed before selecting a member', e.line);
      const name = a.block.fields.get(e.name);
      if (!name) essError(`No block member ${e.name}`, e.line);
      const u = this.shared.uniforms.get(name);
      return {c: `f3d_u.${u.field}`, t: u.type, u: true};
    }
    if (a.t.k === 'st') {
      const f = this.shared.structs.get(a.t.name).fields.find(x => x.name === e.name);
      if (!f) essError(`No field ${e.name} in ${a.t.name}`, e.line);
      if (a.u) {
        const r = uniformRepr(f.type, this.shared);
        return {c: `${a.c}.${safe(e.name)}`, t: f.type, u: true, repr: r};
      }
      return {c: `${a.c}.${safe(e.name)}`, t: f.type, ref: a.ref};
    }
    const v = a.u ? this.uniformValue(a) : a;
    if (v.t.k === 'v') {
      const sw = swizzle(e.name, v.t.n, e.line);
      return {c: `${v.c}.${sw.join('')}`, t: vecOf(v.t.s, sw.length), ref: v.ref};
    }
    if (v.t.k === 's') {
      const sw = swizzle(e.name, 1, e.line);
      return {c: sw.length === 1 ? v.c : `vec${sw.length}<${WGSL_SCALAR[v.t.s]}>(${v.c})`, t: vecOf(v.t.s, sw.length)};
    }
    essError(`Cannot access .${e.name}`, e.line);
  }
  impure(e) {
    if (!e || typeof e !== 'object') return false;
    if (e.k === 'assign' || e.k === 'preinc' || e.k === 'postinc') return true;
    if (e.k === 'call' && (this.functions.has(e.name) || e.name === 'modf' || e.name === 'frexp')) return true;
    for (const v of Object.values(e)) {
      if (Array.isArray(v)) { if (v.some(x => this.impure(x))) return true; }
      else if (v && typeof v === 'object' && v.k && this.impure(v)) return true;
    }
    return false;
  }
  conditional(e, ctx) {
    const c = this.coerceBool(this.expr(e.c, ctx), e.line);
    const a = this.hoisted(ctx, () => this.expr(e.a, ctx)), b = this.hoisted(ctx, () => this.expr(e.b, ctx));
    if (!same(a.result.t, b.result.t)) essError('?: branches have different types', e.line);
    const t = a.result.t;
    if (!a.pre.length && !b.pre.length && !this.impure(e.a) && !this.impure(e.b) && (t.k === 's' || t.k === 'v'))
      return {c: `select(${b.result.c}, ${a.result.c}, ${c.c})`, t};
    const tmp = this.tmp();
    ctx.pre.push(`var ${tmp}: ${this.wgsl(t)};`, `if (${c.c}) {`, ...[...a.pre, `${tmp} = ${a.result.c};`].map(x => '  ' + x), '} else {',
      ...[...b.pre, `${tmp} = ${b.result.c};`].map(x => '  ' + x), '}');
    return {c: tmp, t};
  }
  binary(e, ctx) {
    if (e.op === '&&' || e.op === '||') {
      const a = this.coerceBool(this.expr(e.a, ctx), e.line);
      const b = this.hoisted(ctx, () => this.coerceBool(this.expr(e.b, ctx), e.line));
      if (!b.pre.length && !this.impure(e.b)) return {c: `(${a.c} ${e.op} ${b.result.c})`, t: BOOL};
      const tmp = this.tmp();
      ctx.pre.push(`var ${tmp}: bool = ${a.c};`, `if (${e.op === '&&' ? '' : '!'}${tmp}) {`, ...[...b.pre, `${tmp} = ${b.result.c};`].map(x => '  ' + x), '}');
      return {c: tmp, t: BOOL};
    }
    const [a, b] = this.sequence(ctx, [() => this.expr(e.a, ctx), () => this.expr(e.b, ctx)]);
    const constantOperands = (isMat(a.t) || isMat(b.t)) && this.constEvaluable(e, ctx.scope);
    const result = this.binaryCode(e.op, a, b, e.line, ctx, constantOperands);
    // User-defined WGSL helper calls are not module constant expressions.
    // Existing entry initialization also handles constants depending on them.
    ctx.runtime ||= result.runtime;
    return result;
  }
  binaryCode(op, a, b, line, ctx, constantOperands = false) {
    const ta = a.t, tb = b.t;
    switch (op) {
      case '^^': return {c: `(${a.c} != ${b.c})`, t: BOOL};
      case '==': case '!=': {
        if (!same(ta, tb)) essError(`Cannot compare ${glslName(ta)} with ${glslName(tb)}`, line);
        if (ta.k === 's') return {c: `(${a.c} ${op} ${b.c})`, t: BOOL};
        if (ta.k === 'v') return {c: `${op === '==' ? 'all' : 'any'}(${a.c} ${op} ${b.c})`, t: BOOL};
        const equal = this.equalityCode(ta, a.c, b.c, line);
        return {c: op === '==' ? equal : `(!${equal})`, t: BOOL, runtime: true};
      }
      case '<': case '>': case '<=': case '>=':
        if (!same(ta, tb) || ta.k !== 's') essError('Relational operators need matching scalars', line);
        return {c: `(${a.c} ${op} ${b.c})`, t: BOOL};
      case '<<': case '>>': {
        const rhs = scalarOf(tb) === 'uint' ? b.c : tb.k === 'v' ? `vec${tb.n}<u32>(${b.c})` : `u32(${b.c})`;
        return {c: `(${a.c} ${op} ${ta.k === 'v' && tb.k === 's' ? `vec${ta.n}<u32>(${rhs})` : rhs})`, t: ta};
      }
      case '&': case '|': case '^': case '%': {
        const t = ta.k === 'v' ? ta : tb;
        return {c: `(${a.c} ${op} ${b.c})`, t};
      }
      case '+': case '-': case '*': case '/': {
        let t;
        if (ta.k === 'm' && tb.k === 'm') {
          if (op === '*') { if (ta.c !== tb.r) essError('Matrix size mismatch', line); t = M(tb.c, ta.r); }
          else if (op === '/') return {c: this.helperMatDiv(a, b, ctx, constantOperands), t: ta};
          else t = ta;
        } else if (ta.k === 'm' && tb.k === 'v') { if (op !== '*') essError('Bad matrix-vector operator', line); t = V('float', ta.r); }
        else if (ta.k === 'v' && tb.k === 'm') { if (op !== '*') essError('Bad vector-matrix operator', line); t = V('float', tb.c); }
        else if (ta.k === 'm' && tb.k === 's') {
          if (op === '/') return {c: `(${a.c} * (1.0 / ${b.c}))`, t: ta};
          if (op === '+' || op === '-') return {c: this.matScalar(op, a, b, false, ctx, constantOperands), t: ta};
          t = ta;
        } else if (ta.k === 's' && tb.k === 'm') {
          if (op === '+' || op === '-' || op === '/') return {c: this.matScalar(op, b, a, true, ctx, constantOperands), t: tb};
          t = tb;
        } else {
          if (scalarOf(ta) !== scalarOf(tb) || scalarOf(ta) === 'bool') essError(`Operator ${op} on ${glslName(ta)} and ${glslName(tb)}`, line);
          if (ta.k === 'v' && tb.k === 'v' && ta.n !== tb.n) essError('Vector size mismatch', line);
          t = ta.k === 'v' ? ta : tb;
        }
        return {c: `(${a.c} ${op} ${b.c})`, t};
      }
    }
    essError(`Unsupported operator ${op}`, line);
  }
  /** Compare aggregate values through typed parameters: evaluate each operand
   * once, then inspect its copied value. Array size does not expand the shader. */
  equalityCode(type, left, right, line) {
    if (type.k === 's') return `(${left} == ${right})`;
    if (type.k === 'v') return `all(${left} == ${right})`;
    if (!['m', 'a', 'st'].includes(type.k)) essError(`Equality is not defined for ${glslName(type)}`, line);
    if (type.k === 'a' && this.version === 100) essError('Array equality requires ESSL 3.00', line);
    // Escape type-name punctuation injectively; a user struct named like an
    // encoded array must not share that array's helper signature.
    const name = 'f3d_equal_' + typeKey(type).replace(/[_\[\]]/g, c => ({_: '_0', '[': '_1', ']': '_2'}[c]));
    if (!this.helpers.has(name)) {
      const body = [];
      if (type.k === 'a') {
        const equal = this.equalityCode(type.of, 'a[i]', 'b[i]', line);
        body.push(`  for (var i = 0; i < ${type.n}; i++) {`, `    if (!${equal}) { return false; }`, '  }');
      } else {
        const members = type.k === 'm'
          ? Array.from({length: type.c}, (_, i) => ({access: `[${i}]`, type: V('float', type.r)}))
          : this.shared.structs.get(type.name).fields.map(f => ({access: '.' + safe(f.name), type: f.type}));
        for (const member of members) {
          const equal = this.equalityCode(member.type, 'a' + member.access, 'b' + member.access, line);
          body.push(`  if (!${equal}) { return false; }`);
        }
      }
      this.helpers.set(name, [`fn ${name}(a: ${this.wgsl(type)}, b: ${this.wgsl(type)}) -> bool {`,
        ...body, '  return true;', '}'].join('\n'));
    }
    return `${name}(${left}, ${right})`;
  }
  matScalar(op, m, s, scalarFirst, ctx, constantOperands) {
    // Per-column expansion must not repeat calls or reread operands after a
    // later source operand mutates them. Constants stay valid in case labels
    // and texture offsets; other operands are snapshotted in source order.
    if (!constantOperands) {
      const first = this.capture(scalarFirst ? s : m, ctx, true);
      const second = this.capture(scalarFirst ? m : s, ctx, true);
      m = scalarFirst ? second : first; s = scalarFirst ? first : second;
    }
    const cols = Array.from({length: m.t.c}, (_, i) => scalarFirst ? `(${s.c} ${op} ${m.c}[${i}])` : `(${m.c}[${i}] ${op} ${s.c})`);
    return `mat${m.t.c}x${m.t.r}<f32>(${cols.join(', ')})`;
  }
  helperMatDiv(a, b, ctx, constantOperands) {
    if (!constantOperands) {
      a = this.capture(a, ctx, true); b = this.capture(b, ctx, true);
    }
    const cols = Array.from({length: a.t.c}, (_, i) => `(${a.c}[${i}] / ${b.c}[${i}])`);
    return `mat${a.t.c}x${a.t.r}<f32>(${cols.join(', ')})`;
  }
  coerceBool(r, line) { if (!same(r.t, BOOL)) essError(`Expected bool, found ${glslName(r.t)}`, line); return r; }
  /** ESSL 3.00 has no implicit conversions; only array sizes inferred from constructors. */
  coerce(r, t, line) {
    if (same(r.t, t)) return r;
    essError(`Type mismatch: expected ${glslName(t)}, found ${glslName(r.t)}`, line);
  }
  constructor_(e, ctx) {
    let type = this.resolveType({...e.type, array: null});
    if (e.type.array !== null) {
      const n = e.type.array === 'unsized' ? e.args.length : this.constInt(e.type.array, ctx.scope);
      const args = this.sequence(ctx, e.args.map(a => () => this.expr(a, ctx)));
      args.forEach(a => this.coerce(a, type, e.line));
      const at = {k: 'a', of: type, n};
      return {c: `${this.wgsl(at)}(${args.map(a => a.c).join(', ')})`, t: at};
    }
    const args = this.sequence(ctx, e.args.map(a => () => this.expr(a, ctx)));
    if (type.k === 'st') {
      const fields = this.shared.structs.get(type.name).fields;
      if (fields.length !== args.length) essError(`Constructor ${type.name} needs ${fields.length} arguments`, e.line);
      args.forEach((a, i) => this.coerce(a, fields[i].type, e.line));
      return {c: `${this.wgsl(type)}(${args.map(a => a.c).join(', ')})`, t: type};
    }
    if (type.k === 's') {
      if (args.length !== 1) essError('Scalar constructors take one argument', e.line);
      let a = args[0];
      if (a.t.k === 'v') a = {c: `${a.c}.x`, t: S(a.t.s)};
      else if (a.t.k === 'm') a = {c: `${a.c}[0].x`, t: FLOAT};
      if (a.t.k !== 's') essError('Bad scalar constructor argument', e.line);
      return {c: convertScalar(a, type.s), t: type};
    }
    if (type.k === 'v') return this.vectorCtor(type, args, ctx, e.line);
    if (type.k === 'm') return this.matrixCtor(type, args, ctx, e.line);
    essError(`Cannot construct ${glslName(type)}`, e.line);
  }
  vectorCtor(type, args, ctx, line) {
    const ws = `vec${type.n}<${WGSL_SCALAR[type.s]}>`;
    if (args.length === 1) {
      const a = args[0];
      if (a.t.k === 's') return {c: `${ws}(${convertScalar(a, type.s)})`, t: type};
      if (a.t.k === 'v') {
        if (a.t.n < type.n) essError('Too few components in vector constructor', line);
        const src = a.t.n > type.n ? `${a.c}.${'xyzw'.slice(0, type.n)}` : a.c;
        return {c: a.t.s === type.s ? (a.t.n > type.n ? src : a.c) : `${ws}(${src})`, t: type};
      }
      if (a.t.k === 'm') return this.flattenCtor(type, args, ctx, line);
    }
    let total = 0;
    for (const a of args) { if (a.t.k !== 's' && a.t.k !== 'v') return this.flattenCtor(type, args, ctx, line); total += comps(a.t); }
    if (total !== type.n) return this.flattenCtor(type, args, ctx, line);
    const parts = args.map(a => a.t.s === type.s ? a.c : a.t.k === 's' ? convertScalar(a, type.s) : `vec${a.t.n}<${WGSL_SCALAR[type.s]}>(${a.c})`);
    return {c: `${ws}(${parts.join(', ')})`, t: type};
  }
  flattenCtor(type, args, ctx, line) {
    const scalars = this.components(args, ctx);
    const need = comps(type);
    if (scalars.length < need) essError('Too few constructor components', line);
    const s = type.k === 'm' ? 'float' : type.s;
    const list = scalars.slice(0, need).map(x => convertScalar(x, s));
    return {c: `${this.wgsl(type)}(${list.join(', ')})`, t: type};
  }
  components(args, ctx) {
    const out = [];
    for (const a of args) {
      let base = a.c;
      if (!isTrivialCode(base) && comps(a.t) > 1) { const t = this.tmp(); ctx.pre.push(`let ${t} = ${base};`); base = t; }
      if (a.t.k === 's') out.push(a);
      else if (a.t.k === 'v') for (let i = 0; i < a.t.n; i++) out.push({c: `${base}.${'xyzw'[i]}`, t: S(a.t.s)});
      else if (a.t.k === 'm') for (let c = 0; c < a.t.c; c++) for (let r = 0; r < a.t.r; r++) out.push({c: `${base}[${c}][${r}]`, t: FLOAT});
      else essError('Bad constructor argument');
    }
    return out;
  }
  matrixCtor(type, args, ctx, line) {
    const wt = this.wgsl(type);
    if (args.length === 1 && args[0].t.k === 's') {
      const a = this.capture(args[0], ctx), v = convertScalar(a, 'float');
      const list = [];
      for (let c = 0; c < type.c; c++) for (let r = 0; r < type.r; r++) list.push(c === r ? v : '0.0');
      return {c: `${wt}(${list.join(', ')})`, t: type};
    }
    if (args.length === 1 && args[0].t.k === 'm') {
      const src = args[0], m = this.capture(src, ctx);
      const cols = [];
      for (let c = 0; c < type.c; c++) {
        const col = [];
        for (let r = 0; r < type.r; r++) col.push(c < src.t.c && r < src.t.r ? `${m.c}[${c}][${r}]` : c === r ? '1.0' : '0.0');
        cols.push(`vec${type.r}<f32>(${col.join(', ')})`);
      }
      return {c: `${wt}(${cols.join(', ')})`, t: type};
    }
    if (args.length === type.c && args.every(a => a.t.k === 'v' && a.t.n === type.r && a.t.s === 'float'))
      return {c: `${wt}(${args.map(a => a.c).join(', ')})`, t: type};
    if (args.length === type.c * type.r && args.every(a => a.t.k === 's'))
      return {c: `${wt}(${args.map(a => convertScalar(a, 'float')).join(', ')})`, t: type};
    return this.flattenCtor(type, args, ctx, line);
  }
  capture(r, ctx, force = false) {
    if (!force && isTrivialCode(r.c)) return r;
    const t = this.tmp(); ctx.pre.push(`let ${t} = ${r.c};`); return {c: t, t: r.t};
  }

  // ---- calls --------------------------------------------------------------
  call(e, ctx) {
    if (this.functions.has(e.name)) return this.userCall(e, ctx);
    return this.builtin(e, ctx);
  }
  callArgument(e, ctx) {
    const previous = ctx.argumentIndices, indices = new Map();
    ctx.argumentIndices = indices;
    try { return {...this.hoisted(ctx, () => this.exprRaw(e, ctx)), indices}; }
    finally { ctx.argumentIndices = previous; }
  }
  userCall(e, ctx) {
    const list = this.functions.get(e.name).filter(f => f.decl);
    // Resolve the overload from one translation per argument, then publish
    // each argument's effects and copied value/address in source order.
    // An out argument evaluates its address without loading its old value.
    const arguments_ = e.args.map(a => this.callArgument(a, ctx));
    const raw = arguments_.map(a => a.result), parts = raw.map(r => r.smp || !r.u ? r : this.uniformValue(r));
    const f = list.find(x => x.params.length === parts.length && x.params.every((p, i) =>
      !!samplerElement(p.type) === !!parts[i].smp && same(p.type, parts[i].t)));
    if (!f) essError(`No matching overload for ${e.name}(${parts.map(p => glslName(p.t)).join(', ')})`, e.line);
    const callArgs = [], writeback = [];
    f.params.forEach((p, i) => {
      ctx.pre.push(...arguments_[i].pre);
      const sampler = samplerElement(p.type);
      if (sampler) {
        for (let element = 0; element < (p.type.k === 'a' ? p.type.n : 1); element++) {
          const argument = p.type.k === 'a' ? {...raw[i], t: sampler, smp: {...raw[i].smp, element}} : raw[i];
          const s = this.samplerNames(argument, e.line); callArgs.push(s.tex, s.smp);
          if (integerSampler(sampler)) callArgs.push(s.sampling);
          if (sampler.shadow) callArgs.push(s.depthReferenceClamp);
        }
        return;
      }
      if (p.q === 'out' || p.q === 'inout') {
        const lv = this.lvalue(e.args[i], ctx, arguments_[i].indices), t = this.tmp();
        ctx.pre.push(`var ${t}: ${this.wgsl(p.type)}${p.q === 'inout' ? ` = ${parts[i].c}` : ''};`);
        callArgs.push(`&${t}`);
        writeback.push(() => this.storeLvalue(lv, '=', {k: 'f3d_code', c: t, t: p.type}, ctx, e.line));
        return;
      }
      const value = this.tmp(); ctx.pre.push(`let ${value} = ${parts[i].c};`);
      callArgs.push(value);
    });
    const code = `${f.wname}(${callArgs.join(', ')})`;
    if (!writeback.length) return {c: code, t: f.ret};
    let result = {c: '', t: f.ret};
    if (f.ret.k === 'void') ctx.pre.push(`${code};`);
    else { const t = this.tmp(); ctx.pre.push(`let ${t} = ${code};`); result = {c: t, t: f.ret}; }
    for (const w of writeback) ctx.pre.push(...w());
    return result;
  }
  builtin(e, ctx) {
    const name = e.name;
    let outIndices;
    const raw = this.sequence(ctx, e.args.map((a, i) => () => {
      let r;
      if (name === 'modf' && i === 1) {
        const argument = this.callArgument(a, ctx); outIndices = argument.indices;
        ctx.pre.push(...argument.pre); r = argument.result;
      } else r = this.exprRaw(a, ctx);
      return r.smp || !r.u ? r : this.uniformValue(r);
    }));
    const args = raw;
    const line = e.line;
    const n = args.length;
    const need = (...counts) => { if (!counts.includes(n)) essError(`${name} expects ${counts.join(' or ')} arguments`, line); };
    const widest = () => args.reduce((w, a) => (comps(a.t) > comps(w.t) && a.t.k === 'v' ? a : w), args[0]).t;
    const splat = (a, t) => (a.t.k === 's' && t.k === 'v' ? `vec${t.n}<${WGSL_SCALAR[t.s]}>(${a.c})` : a.c);
    const simple = (w, rt) => ({c: `${w}(${args.map(a => a.c).join(', ')})`, t: rt});
    const genericF = w => { const t = widest(); return {c: `${w}(${args.map(a => splat(a, t)).join(', ')})`, t}; };
    switch (name) {
      case 'radians': case 'degrees': case 'sin': case 'cos': case 'tan': case 'asin': case 'acos': case 'sinh': case 'cosh': case 'tanh':
      case 'asinh': case 'acosh': case 'atanh': case 'exp': case 'log': case 'exp2': case 'log2': case 'sqrt': case 'floor': case 'ceil':
      case 'fract': case 'trunc':
        need(1); return simple(name, args[0].t);
      case 'round': case 'roundEven': need(1); return simple('round', args[0].t);
      case 'inversesqrt': need(1); return simple('inverseSqrt', args[0].t);
      case 'abs': case 'sign': need(1); return simple(name, args[0].t);
      case 'pow': need(2); return genericF('pow');
      case 'atan': need(1, 2); return n === 1 ? simple('atan', args[0].t) : genericF('atan2');
      case 'min': case 'max': need(2); return genericF(name);
      case 'clamp': need(3); return genericF('clamp');
      case 'mix': {
        need(3);
        if (scalarOf(args[2].t) === 'bool') {
          const t = args[0].t;
          return {c: `select(${args[0].c}, ${args[1].c}, ${t.k === 'v' && args[2].t.k === 's' ? `vec${t.n}<bool>(${args[2].c})` : args[2].c})`, t};
        }
        const t = widest();
        return {c: `mix(${splat(args[0], t)}, ${splat(args[1], t)}, ${splat(args[2], t)})`, t};
      }
      case 'step': need(2); return genericF('step');
      case 'smoothstep': need(3); return genericF('smoothstep');
      case 'mod': {
        need(2);
        const t = widest();
        const x = this.capture(args[0], ctx), y = this.capture(args[1], ctx);
        return {c: `(${splat(x, t)} - ${splat(y, t)} * floor(${splat(x, t)} / ${splat(y, t)}))`, t};
      }
      case 'modf': {
        need(2);
        const r = this.tmp();
        ctx.pre.push(`let ${r} = modf(${args[0].c});`);
        const target = this.lvalue(e.args[1], ctx, outIndices);
        ctx.pre.push(...this.storeLvalue(target, '=', {k: 'f3d_code', c: `${r}.whole`, t: args[0].t}, ctx, line));
        return {c: `${r}.fract`, t: args[0].t};
      }
      case 'length': case 'distance': case 'dot': case 'cross':
      case 'normalize': case 'faceforward': case 'reflect': case 'refract':
        return this.geometricBuiltin(name, args, line,
          name === 'dot' && args[0]?.t.n === 2 && !this.constEvaluable(e, ctx.scope));
      case 'transpose': need(1); return {c: `transpose(${args[0].c})`, t: M(args[0].t.r, args[0].t.c)};
      case 'determinant': need(1); return {c: `determinant(${args[0].c})`, t: FLOAT};
      case 'inverse': need(1); return {c: `${this.inverseHelper(args[0].t, line)}(${args[0].c})`, t: args[0].t};
      case 'matrixCompMult': {
        need(2); const t = args[0].t, a = this.capture(args[0], ctx), b = this.capture(args[1], ctx);
        return {c: `mat${t.c}x${t.r}<f32>(${Array.from({length: t.c}, (_, i) => `${a.c}[${i}] * ${b.c}[${i}]`).join(', ')})`, t};
      }
      case 'outerProduct': {
        need(2); const c = this.capture(args[0], ctx), r = this.capture(args[1], ctx), t = M(r.t.n, c.t.n);
        return {c: `mat${t.c}x${t.r}<f32>(${Array.from({length: t.c}, (_, i) => `${c.c} * ${r.c}[${i}]`).join(', ')})`, t};
      }
      case 'lessThan': case 'lessThanEqual': case 'greaterThan': case 'greaterThanEqual': case 'equal': case 'notEqual': {
        need(2);
        const op = {lessThan: '<', lessThanEqual: '<=', greaterThan: '>', greaterThanEqual: '>=', equal: '==', notEqual: '!='}[name];
        return {c: `(${args[0].c} ${op} ${args[1].c})`, t: V('bool', args[0].t.n)};
      }
      case 'any': case 'all': need(1); return {c: `${name}(${args[0].c})`, t: BOOL};
      case 'not': need(1); return {c: `(!${args[0].c})`, t: args[0].t};
      case 'isnan': case 'isinf': {
        need(1); const t = args[0].t, u = t.k === 'v' ? `vec${t.n}<u32>` : 'u32';
        const bits = `(bitcast<${u}>(${args[0].c}) & ${u}(0x7fffffffu))`;
        return {c: name === 'isnan' ? `(${bits} > ${u}(0x7f800000u))` : `(${bits} == ${u}(0x7f800000u))`, t: withScalar(t, 'bool')};
      }
      case 'floatBitsToInt': need(1); return {c: `bitcast<${this.wgsl(withScalar(args[0].t, 'int'))}>(${args[0].c})`, t: withScalar(args[0].t, 'int')};
      case 'floatBitsToUint': need(1); return {c: `bitcast<${this.wgsl(withScalar(args[0].t, 'uint'))}>(${args[0].c})`, t: withScalar(args[0].t, 'uint')};
      case 'intBitsToFloat': case 'uintBitsToFloat': need(1); return {c: `bitcast<${this.wgsl(withScalar(args[0].t, 'float'))}>(${args[0].c})`, t: withScalar(args[0].t, 'float')};
      case 'packHalf2x16': need(1); return {c: `pack2x16float(${args[0].c})`, t: UINT};
      case 'unpackHalf2x16': need(1); return {c: `unpack2x16float(${args[0].c})`, t: V('float', 2)};
      case 'packSnorm2x16': need(1); return {c: `pack2x16snorm(${args[0].c})`, t: UINT};
      case 'unpackSnorm2x16': need(1); return {c: `unpack2x16snorm(${args[0].c})`, t: V('float', 2)};
      case 'packUnorm2x16': need(1); return {c: `pack2x16unorm(${args[0].c})`, t: UINT};
      case 'unpackUnorm2x16': need(1); return {c: `unpack2x16unorm(${args[0].c})`, t: V('float', 2)};
      case 'dFdx': case 'dFdy': {
        need(1);
        // r186 differentiates view position for flat normals and the
        // unperturbed interpolated normal for physical geometry roughness.
        const dx = name === 'dFdx';
        if (this.stage === 'fragment' && args[0].c === 'vViewPosition') this.shared[dx ? 'viewDx' : 'viewDy'] = true;
        if (this.stage === 'fragment' && args[0].c === 'nonPerturbedNormal') this.shared[dx ? 'normalDx' : 'normalDy'] = true;
        // dHdxy_fwd uses these offsets for two adjacent height samples.
        if (this.stage === 'fragment' && args[0].c === 'vBumpMapUv') this.shared[dx ? 'bumpDx' : 'bumpDy'] = true;
        const code = `${dx ? 'dpdx' : 'dpdy'}(${args[0].c})`;
        return {c: dx || this.shared.glRows ? code : `(-${code})`, t: args[0].t};
      }
      case 'fwidth': need(1); return {c: `fwidth(${args[0].c})`, t: args[0].t};
    }
    if (this.version === 100 && ESSL1_TEXTURE[name]) return this.textureCall(ESSL1_TEXTURE[name], args, ctx, line, e.args);
    if (/^texture|^texelFetch/.test(name)) return this.textureCall(name, args, ctx, line, e.args);
    essError(`Unknown function ${name}`, line);
  }
  textureCall(name, args, ctx, line, expressions) {
    if (!args[0]?.smp) essError(`${name} needs a sampler`, line);
    const s = this.samplerNames(args[0], line), st = s.type, rest = args.slice(1);
    const vec4 = st.s === 'float' ? V('float', 4) : V(st.s, 4);
    const coordNeed = {'2d': 2, '3d': 3, 'cube': 3, '2d-array': 3}[st.dim] + (st.shadow ? 1 : 0);
    const isInt = st.s !== 'float';
    if (st.shadow && ['textureLod', 'textureLodOffset', 'textureProjLod', 'textureProjLodOffset'].includes(name))
      return this.shadowLodTextureCall(name, s, rest, ctx, line, expressions.slice(1));
    if (st.shadow && name.startsWith('textureProj'))
      return this.projectedShadowTextureCall(name, s, rest, ctx, line, expressions.slice(1));
    if (st.shadow && ['textureLod', 'textureLodOffset', 'textureGrad', 'textureGradOffset'].includes(name))
      essError('Shadow sampling with explicit LOD or gradients is not supported', line);
    if (isInt && TEXTURE_SAMPLE_FORMS.has(name))
      return this.integerTextureCall(name, s, rest, ctx, line, expressions.slice(1));
    if (!st.shadow && TEXTURE_SAMPLE_FORMS.has(name)) {
      return this.floatTextureCall(name, s, rest, ctx, line, expressions.slice(1));
    }
    if (name === 'texelFetch' || name === 'texelFetchOffset') {
      if (st.shadow || st.dim === 'cube') essError(`${name} needs a non-shadow 2D, 3D or array sampler`, line);
      const offset = name === 'texelFetchOffset', n = st.dim === '2d' ? 2 : 3;
      if (rest.length !== (offset ? 3 : 2) || !same(rest[0].t, V('int', n)) || !same(rest[1].t, INT))
        essError(`${name} needs ivec${n} coordinates and an int LOD${offset ? ', followed by a constant offset' : ''}`, line);
      const p = this.capture(rest[0], ctx);
      const delta = offset ? this.textureOffset(expressions[3], rest[2], st.dim === '3d' ? 3 : 2, ctx, line) : null;
      const xy = st.dim === '2d-array' ? `${p.c}.xy` : p.c;
      return {c: `textureLoad(${s.tex}, ${delta ? `(${xy} + ${delta})` : xy}${st.dim === '2d-array' ? `, ${p.c}.z` : ''}, ${rest[1].c})`, t: vec4};
    }
    const coords = (p, n) => {
      // Split coordinate (+ array layer / depth reference) per WGSL signatures.
      const c = this.capture(p, ctx);
      if (st.dim === '2d-array') return {xy: `${c.c}.xy`, layer: `i32(floor(${c.c}.z + 0.5))`, ref: st.shadow ? `${c.c}.w` : null};
      if (st.shadow) return {xy: st.dim === 'cube' ? `${c.c}.xyz` : `${c.c}.xy`, ref: st.dim === 'cube' ? `${c.c}.w` : `${c.c}.z`};
      void n; return {xy: c.c};
    };
    const call = (fn, extra = []) => {
      const p = coords(rest[0], coordNeed);
      const list = [s.tex, s.smp, p.xy, ...(p.layer ? [p.layer] : []), ...(p.ref ? [this.depthReference(s, p.ref)] : []), ...extra];
      return `${fn}(${list.join(', ')})`;
    };
    switch (name) {
      case 'texture': {
        if (isInt) essError('Filtered sampling of integer textures is not supported; use texelFetch', line);
        if (st.shadow) {
          if (rest.length > 1) essError('Shadow sampling with bias is not supported', line);
          if (rest.length !== 1 || !same(rest[0].t, V('float', coordNeed)))
            essError(`Shadow texture sampling needs vec${coordNeed} coordinates`, line);
        }
        // Outside fragment shaders ESSL implicit LOD is the base level.
        if (this.stage !== 'fragment') return st.shadow ? {c: call('textureSampleCompareLevel'), t: FLOAT} : {c: call('textureSampleLevel', ['0.0']), t: vec4};
        if (st.shadow) return {c: call('textureSampleCompare'), t: FLOAT};
        if (rest.length === 2) return {c: call('textureSampleBias', [rest[1].c]), t: vec4};
        return {c: call('textureSample'), t: vec4};
      }
      case 'textureLod': {
        if (isInt) essError('Filtered sampling of integer textures is not supported', line);
        if (st.shadow) return {c: call('textureSampleCompareLevel'), t: FLOAT};
        return {c: call('textureSampleLevel', [rest[1].c]), t: vec4};
      }
      case 'textureGrad': if (st.shadow) essError('textureGrad on shadow samplers is not supported', line); return {c: call('textureSampleGrad', [rest[1].c, rest[2].c]), t: vec4};
      case 'textureOffset': {
        if (st.shadow) {
          if (this.version !== 300) essError('Shadow offset sampling requires ESSL 3.00', line);
          if (!['2d', '2d-array'].includes(st.dim)) essError('Shadow textureOffset requires a 2D or 2D-array depth sampler', line);
          if (rest.length !== 2) essError('Shadow textureOffset expects a coordinate and constant offset; bias is not supported', line);
          if (!same(rest[0].t, V('float', coordNeed))) essError(`Shadow textureOffset needs vec${coordNeed} coordinates`, line);
          const delta = this.textureOffset(expressions[2], rest[1], 2, ctx, line);
          return {c: call(this.stage === 'fragment' ? 'textureSampleCompare' : 'textureSampleCompareLevel', [delta]), t: FLOAT};
        }
        return {c: call('textureSample', [rest[1].c]), t: vec4};
      }
      case 'textureLodOffset': return {c: call('textureSampleLevel', [rest[1].c, rest[2].c]), t: vec4};
      case 'textureProj': case 'textureProjLod': {
        if (st.dim !== '2d' || st.shadow) essError(`${name} is supported for sampler2D only`, line);
        const p = this.capture(rest[0], ctx), w = p.t.n === 4 ? `${p.c}.w` : `${p.c}.z`;
        const uv = `(${p.c}.xy / ${w})`;
        if (name === 'textureProj' && this.stage === 'fragment') return {c: `textureSample(${s.tex}, ${s.smp}, ${uv})`, t: vec4};
        return {c: `textureSampleLevel(${s.tex}, ${s.smp}, ${uv}, ${name === 'textureProj' ? '0.0' : rest[1].c})`, t: vec4};
      }
      case 'textureSize': {
        const dims = st.dim === '2d' || st.dim === 'cube' ? 2 : 3;
        if (st.dim === '2d-array') return {c: `vec3<i32>(vec3<u32>(textureDimensions(${s.tex}, ${rest[0].c}), textureNumLayers(${s.tex})))`, t: V('int', 3)};
        return {c: `vec${dims}<i32>(textureDimensions(${s.tex}, ${rest[0].c}))`, t: V('int', dims)};
      }
    }
    essError(`Unsupported texture function ${name}`, line);
  }
  // GLES clamps Dref for fixed-point depth, but leaves floating depth references
  // unchanged. The binding owner identifies the source image even when its UV
  // replica uses depth32float; helper parameters retain that per-image flag.
  depthReference(sampler, reference) {
    return `select(${reference}, clamp(${reference}, 0.0, 1.0), ${sampler.depthReferenceClamp} != 0u)`;
  }
  /** ES 3.00's four explicit-LOD comparison overloads are 2D-only.
   * WGSL comparison levels have no LOD operand and always sample level zero.
   * Admit only a closed zero expression; never discard a dynamic/nonzero LOD.
   * Reuse the narrow numeric proof, not the integer constant evaluator. */
  shadowLodTextureCall(name, sampler, args, ctx, line, expressions) {
    if (this.version !== 300) essError('Explicit shadow LOD requires ESSL 3.00', line);
    if (sampler.type.dim !== '2d') essError(`${name} needs a sampler2DShadow`, line);
    const projected = name.includes('Proj'), offset = name.endsWith('Offset');
    if (args.length !== (offset ? 3 : 2)) essError(`${name} expects ${offset ? 4 : 3} arguments`, line);
    if (!same(args[0].t, V('float', projected ? 4 : 3)))
      essError(`${name} needs vec${projected ? 4 : 3} comparison coordinates`, line);
    if (!same(args[1].t, FLOAT)) essError(`${name} needs a float LOD`, line);
    const range = this.textureBiasRange(expressions[1], ctx.scope);
    if (!range?.constant || range.min !== 0 || range.max !== 0)
      essError('Explicit shadow LOD must be a proven constant zero; other levels need separate comparison lowering', line);
    const point = this.capture(args[0], ctx);
    let coordinates = point.c;
    if (projected) {
      coordinates = this.tmp();
      ctx.pre.push(`let ${coordinates} = ${point.c}.xyz / ${point.c}.w;`);
    }
    const delta = offset ? this.textureOffset(expressions[2], args[2], 2, ctx, line) : null;
    return {c: `textureSampleCompareLevel(${sampler.tex}, ${sampler.smp}, ${coordinates}.xy, ${this.depthReference(sampler, `${coordinates}.z`)}${delta ? `, ${delta}` : ''})`, t: FLOAT};
  }
  /** ES 3.00 section 8.8 projects both the sample coordinate and Dref. The
   * native comparison sampler keeps source filtering and comparison semantics;
   * explicit LOD/gradients/bias need their own lowering, never a level-zero substitute. */
  projectedShadowTextureCall(name, sampler, args, ctx, line, expressions) {
    if (this.version !== 300) essError('Projected shadow sampling requires ESSL 3.00', line);
    if (sampler.type.dim !== '2d') essError(`${name} needs a sampler2DShadow`, line);
    if (!['textureProj', 'textureProjOffset'].includes(name))
      essError('Projected shadow sampling with explicit LOD or gradients is not supported', line);
    const offset = name === 'textureProjOffset', count = offset ? 2 : 1;
    if (args.length === count + 1) {
      if (this.stage !== 'fragment') essError(`${name} bias is only valid in fragment shaders`, line);
      essError('Projected shadow sampling with bias is not supported', line);
    }
    if (args.length !== count) essError(`${name} expects ${count + 1} arguments without bias`, line);
    if (!same(args[0].t, V('float', 4))) essError(`${name} needs vec4 coordinates for sampler2DShadow`, line);
    const point = this.capture(args[0], ctx), projected = this.tmp();
    ctx.pre.push(`let ${projected} = ${point.c}.xyz / ${point.c}.w;`);
    const delta = offset ? this.textureOffset(expressions[1], args[1], 2, ctx, line) : null;
    const fn = this.stage === 'fragment' ? 'textureSampleCompare' : 'textureSampleCompareLevel';
    return {c: `${fn}(${sampler.tex}, ${sampler.smp}, ${projected}.xy, ${this.depthReference(sampler, `${projected}.z`)}${delta ? `, ${delta}` : ''})`, t: FLOAT};
  }
  /** Floating-point ES 3.00 section 8.8 sampling forms share the same operation
   * after projection and array-layer splitting. Explicit projected gradients
   * are already divided by the source projection and must not be divided again. */
  floatTextureCall(name, sampler, args, ctx, line, expressions) {
    const {type, tex, smp} = sampler, dim = type.dim;
    const projected = name.includes('Proj'), offset = name.endsWith('Offset');
    const operation = name.includes('Grad') ? 'grad' : name.includes('Lod') ? 'lod' : 'implicit';
    const count = (operation === 'grad' ? 3 : operation === 'lod' ? 2 : 1) + Number(offset);
    const bias = operation === 'implicit' && args.length === count + 1;
    if (args.length !== count && !bias) essError(`${name} expects ${count + 1}${operation === 'implicit' ? ` or ${count + 2}` : ''} arguments`, line);
    if (bias && this.stage !== 'fragment') essError(`${name} bias is only valid in fragment shaders`, line);
    if (offset && dim === 'cube') essError(`${name} does not support cube samplers`, line);
    if (projected && dim !== '2d' && dim !== '3d') essError(`${name} needs a 2D or 3D sampler`, line);
    const dimensions = dim === '2d' || dim === '2d-array' ? 2 : 3;
    const sizes = projected ? dim === '2d' ? [3, 4] : [4] : [dim === '2d-array' ? 3 : dimensions];
    if (!sizes.some(n => same(args[0].t, V('float', n)))) essError(`${name} needs ${sizes.map(n => `vec${n}`).join(' or ')} coordinates`, line);
    if (operation === 'lod' && !same(args[1].t, FLOAT)) essError(`${name} needs a float LOD`, line);
    if (operation === 'grad' && args.slice(1, 3).some(a => !same(a.t, V('float', dimensions))))
      essError(`${name} needs vec${dimensions} derivatives`, line);
    if (bias && !same(args.at(-1).t, FLOAT)) essError(`${name} needs a float bias`, line);
    const p = this.capture(args[0], ctx);
    let uv = dim === '2d-array' ? `${p.c}.xy` : p.c;
    if (projected) uv = `(${p.c}.${'xyz'.slice(0, dimensions)} / ${p.c}.${args[0].t.n === 4 ? 'w' : 'z'})`;
    const list = [tex, smp, uv];
    if (dim === '2d-array') list.push(`i32(floor(${p.c}.z + 0.5))`);
    let fn;
    if (operation === 'grad') { fn = 'textureSampleGrad'; list.push(args[1].c, args[2].c); }
    else if (operation === 'lod' || this.stage !== 'fragment') { fn = 'textureSampleLevel'; list.push(operation === 'lod' ? args[1].c : '0.0'); }
    else if (bias) { fn = 'textureSampleBias'; list.push(args.at(-1).c); }
    else fn = 'textureSample';
    if (dim === 'cube' && operation === 'implicit' && this.stage === 'fragment') this.shared.implicitCubeLod = true;
    if (offset) list.push(this.textureOffset(expressions[count - 1], args[count - 1], dimensions, ctx, line));
    return {c: `${fn}(${list.join(', ')})`, t: V('float', 4)};
  }
  textureOffset(expression, value, dimensions, ctx, line) {
    if (!same(value.t, V('int', dimensions))) essError(`Texture offset needs ivec${dimensions}`, line);
    const constant = this.constant(expression, ctx.scope);
    if (constant && same(constant.type, value.t) && !this.constEvaluable(expression, ctx.scope))
      return `vec${dimensions}<i32>(${constant.value.join(', ')})`;
    if (!this.constEvaluable(expression, ctx.scope)) essError('Texture offset must be a constant expression', line);
    // Argument sequencing may have captured this expression before a later
    // side effect. Regenerate the pure constant to meet WGSL's const-offset rule.
    const {pre, result} = this.hoisted(ctx, () => this.expr(expression, ctx));
    if (pre.length) {
      if (constant && same(constant.type, value.t)) return `vec${dimensions}<i32>(${constant.value.join(', ')})`;
      essError('Texture offset is not a WGSL constant expression', line);
    }
    return result.c;
  }
  /** GLES guarantees a shader bias range of at least [-2, 2]; its larger limit
   * is implementation-defined and is not a WebGPU device capability. Admit
   * only literal/sign/const aliases and explicit builtin clamps proven inside
   * that portable range. Do not use the structural constant-expression
   * evaluator to prove floating-point bounds or bake one driver's bias limit. */
  textureBiasRange(expression, scope) {
    if (!expression) return null;
    switch (expression.k) {
      case 'num': {
        const number = parseNumber(expression.v);
        // Unsigned signs wrap modulo 2^32; they are outside this narrow proof.
        if (number.type.s === 'uint') return null;
        const value = Math.fround(number.value);
        return Number.isFinite(value) ? {min: value, max: value, constant: true} : null;
      }
      case 'paren': return this.textureBiasRange(expression.e, scope);
      case 'id': return this.lookup(expression.name, scope)?.textureBiasRange ?? null;
      case 'unary': {
        const value = this.textureBiasRange(expression.a, scope);
        return !value ? null : expression.op === '+' ? value : expression.op === '-'
          ? {...value, min: -value.max, max: -value.min} : null;
      }
      case 'ctor': return expression.type.name === 'float' && expression.type.array === null && expression.args.length === 1 &&
        !this.decls.some(decl => ['func', 'proto'].includes(decl.k) && decl.name === 'float')
        ? this.textureBiasRange(expression.args[0], scope) : null;
      case 'call': {
        // Global const initializers are declared before later function bodies;
        // include those declarations when rejecting a shadowed builtin.
        if (expression.name !== 'clamp' || expression.args.length !== 3 ||
            this.decls.some(decl => ['func', 'proto'].includes(decl.k) && decl.name === 'clamp')) return null;
        const lo = this.textureBiasRange(expression.args[1], scope), hi = this.textureBiasRange(expression.args[2], scope);
        // Even equal runtime bounds are not closed source constants.
        return lo?.constant && hi?.constant && lo.min <= hi.min
          ? {min: lo.min, max: hi.min, constant: false} : null;
      }
      default: return null;
    }
  }
  /** Integer samplers admit only nearest texels/mips. WGSL's filtered sample
   * builtins accept float textures, so carry the source wrap/mip controls in
   * the draw's uniform snapshot and load the selected integer texel directly.
   * OpenGL ES 3.0 sections 3.8.10/3.8.13 define these selection rules. */
  integerTextureCall(name, sampler, args, ctx, line, expressions) {
    const {type, tex, sampling} = sampler, dim = type.dim;
    if (this.version !== 300) essError('Integer texture sampling requires ESSL 3.00', line);
    this.shared.integerSampling = true;
    const projected = name.includes('Proj'), offset = name.endsWith('Offset');
    const operation = name.includes('Grad') ? 'grad' : name.includes('Lod') ? 'lod' : 'implicit';
    const count = (operation === 'grad' ? 3 : operation === 'lod' ? 2 : 1) + Number(offset);
    const bias = operation === 'implicit' && args.length === count + 1;
    if (args.length !== count && !bias) essError(`${name} integer sampling expects ${count + 1}${operation === 'implicit' ? ` or ${count + 2}` : ''} arguments`, line);
    if (bias) {
      if (this.stage !== 'fragment') essError(`${name} bias is only valid in fragment shaders`, line);
      if (!same(args.at(-1).t, FLOAT)) essError(`${name} needs a float bias`, line);
      const range = this.textureBiasRange(expressions.at(-1), ctx.scope);
      if (!range || range.min < -2 || range.max > 2)
        essError('Integer texture bias must be proven within [-2, 2] by a literal, const alias or explicit builtin clamp', line);
    }
    if (projected && dim !== '2d' && dim !== '3d') essError(`${name} needs a 2D or 3D sampler`, line);
    if (offset && dim === 'cube') essError(`${name} does not support cube samplers`, line);
    if (dim === 'cube' && operation === 'grad') essError('Integer cube gradients need native cube LOD selection', line);
    const dimensions = dim === '3d' || dim === 'cube' ? 3 : 2, coordinates = dim === '2d' ? 2 : 3;
    const sizes = projected ? dim === '2d' ? [3, 4] : [4] : [coordinates];
    if (!sizes.some(n => same(args[0].t, V('float', n)))) essError(`${name} needs ${sizes.map(n => `vec${n}`).join(' or ')} coordinates`, line);
    if (operation === 'lod' && !same(args[1].t, FLOAT)) essError(`${name} needs a float LOD`, line);
    if (operation === 'grad' && args.slice(1, 3).some(a => !same(a.t, V('float', dimensions))))
      essError(`${name} needs vec${dimensions} derivatives`, line);
    const delta = offset ? this.textureOffset(expressions[count - 1], args[count - 1], dimensions, ctx, line) : null;
    // Integer LOD lowering emits statements for gradients. Copy the coordinate
    // first even when it is a plain variable that a gradient-producing call can
    // change, then compute a projected coordinate once for derivatives and load.
    let point = this.tmp(); ctx.pre.push(`let ${point} = ${args[0].c};`);
    if (projected) {
      const p = this.tmp();
      ctx.pre.push(`let ${p} = ${point}.${'xyz'.slice(0, dimensions)} / ${point}.${args[0].t.n === 4 ? 'w' : 'z'};`);
      point = p;
    }
    if (dim === 'cube') return this.integerCubeTextureCall(sampler, args, operation, bias, point, ctx);
    const uv = dim === '2d-array' ? `${point}.xy` : point;
    let lod = operation === 'lod' ? args[1].c : '0.0';
    if (operation === 'grad' || operation === 'implicit' && this.stage === 'fragment') {
      const size = this.tmp(), dx = this.tmp(), dy = this.tmp();
      ctx.pre.push(`let ${size} = vec${dimensions}<f32>(textureDimensions(${tex}, 0));`,
        `let ${dx} = ${operation === 'grad' ? args[1].c : `dpdx(${uv})`} * ${size};`,
        `let ${dy} = ${operation === 'grad' ? args[2].c : `dpdy(${uv})`} * ${size};`);
      lod = `(0.5 * log2(max(max(dot(${dx}, ${dx}), dot(${dy}, ${dy})), 1e-30)))`;
    }
    if (bias) lod = `(${lod} + ${args.at(-1).c})`;
    const wrap = offset ? 'f3d_integer_nearest_offset_index' : 'f3d_integer_nearest_index';
    if (offset && !this.helpers.has(wrap)) this.helpers.set(wrap, `fn ${wrap}(p: f32, size: u32, mode: u32, delta: i32) -> i32 {
  // Offset the selected mip's texel coordinate before wrapping. As in the
  // ordinary nearest helper, mirror the continuous coordinate before flooring
  // to retain the pinned source's choice at exact reflected texel boundaries.
  let coordinate = p * f32(size) + f32(delta);
  let extent = f32(size);
  var wrapped = clamp(coordinate, 0.0, extent);
  if (mode == 1u) { wrapped = coordinate - extent * floor(coordinate / extent); }
  else if (mode == 2u) {
    let period = 2.0 * extent;
    wrapped = extent - abs(coordinate - period * floor(coordinate / period) - extent);
  }
  return min(i32(floor(wrapped)), i32(size) - 1);
}`);
    else if (!this.helpers.has(wrap)) this.helpers.set(wrap, `fn ${wrap}(p: f32, size: u32, mode: u32) -> i32 {
  var uv = clamp(p, 0.0, 1.0);
  if (mode == 1u) { uv = fract(p); }
  else if (mode == 2u) { uv = 1.0 - abs(2.0 * fract(p * 0.5) - 1.0); }
  return min(i32(floor(uv * f32(size))), i32(size) - 1);
}`);
    const helper = `f3d_integer_sample_${dim.replace('-', '_')}_${type.s}${offset ? '_offset' : ''}`;
    if (!this.helpers.has(helper)) {
      const components = 'xyz'.slice(0, dimensions).split('').map(c => `${wrap}(p.${c}, size.${c}, control.${c}${offset ? `, delta.${c}` : ''})`);
      const layer = dim === '2d-array'
        ? ', i32(clamp(floor(p.z + 0.5), 0.0, f32(textureNumLayers(image) - 1u)))' : '';
      this.helpers.set(helper, `fn ${helper}(image: ${textureType(type)}, control: vec4<u32>, p: vec${coordinates}<f32>, lod: f32${offset ? `, delta: vec${dimensions}<i32>` : ''}) -> vec4<${WGSL_SCALAR[type.s]}> {
  // ES 3.0 equation 3.23, footnote 4 permits floor for minification;
  // the pinned ANGLE path uses it. The base-level half tie stays at zero.
  let level = select(0, i32(clamp(floor(lod + 0.5), 0.0, f32(textureNumLevels(image) - 1u))), control.w != 0u && lod > 0.5);
  let size = textureDimensions(image, level);
  let point = vec${dimensions}<i32>(${components.join(', ')});
  return textureLoad(image, point${layer}, level);
}`);
    }
    return {c: `${helper}(${tex}, ${sampling}, ${point}, ${lod}${delta ? `, ${delta}` : ''})`, t: V(type.s, 4)};
  }
  /** GLES 3.0 §§3.8.9–3.8.10: select one face, project its direction and
   * gradients, and clamp nearest texels regardless of the cube's wrap modes.
   * The array view aliases the source image; no conversion or float payload
   * round trip is involved. Ties use a deterministic X/Y/Z priority, permitted
   * by the source contract; the zero direction has no defined source result. */
  integerCubeTextureCall(sampler, args, operation, bias, point, ctx) {
    const {type, tex, sampling} = sampler;
    if (!this.helpers.has('f3d_integer_cube_face')) {
      this.helpers.set('f3d_integer_cube_face', `fn f3d_integer_cube_face(p: vec3<f32>) -> u32 {
  let a = abs(p);
  if (a.x >= a.y && a.x >= a.z) { return select(1u, 0u, p.x >= 0.0); }
  if (a.y >= a.z) { return select(3u, 2u, p.y >= 0.0); }
  return select(5u, 4u, p.z >= 0.0);
}`);
      this.helpers.set('f3d_integer_cube_project', `fn f3d_integer_cube_project(p: vec3<f32>, face: u32) -> vec3<f32> {
  switch (face) {
    case 0u: { return vec3<f32>(-p.z, -p.y, p.x); }
    case 1u: { return vec3<f32>(p.z, -p.y, -p.x); }
    case 2u: { return vec3<f32>(p.x, p.z, p.y); }
    case 3u: { return vec3<f32>(p.x, -p.z, -p.y); }
    case 4u: { return vec3<f32>(p.x, -p.y, p.z); }
    default: { return vec3<f32>(-p.x, -p.y, -p.z); }
  }
}`);
    }
    const face = this.tmp(), projected = this.tmp(), uv = this.tmp();
    ctx.pre.push(`let ${face} = f3d_integer_cube_face(${point});`,
      `let ${projected} = f3d_integer_cube_project(${point}, ${face});`,
      `let ${uv} = ${projected}.xy / ${projected}.z;`);
    let lod = operation === 'lod' ? args[1].c : '0.0';
    if (operation === 'implicit' && this.stage === 'fragment') {
      const size = this.tmp(), gx = this.tmp(), gy = this.tmp(), dx = this.tmp(), dy = this.tmp();
      ctx.pre.push(`let ${size} = vec2<f32>(textureDimensions(${tex}, 0));`,
        `let ${gx} = f3d_integer_cube_project(dpdx(${point}), ${face});`,
        `let ${gy} = f3d_integer_cube_project(dpdy(${point}), ${face});`,
        `let ${dx} = (${gx}.xy - ${uv} * ${gx}.z) * (0.5 / ${projected}.z) * ${size};`,
        `let ${dy} = (${gy}.xy - ${uv} * ${gy}.z) * (0.5 / ${projected}.z) * ${size};`);
      lod = `(0.5 * log2(max(max(dot(${dx}, ${dx}), dot(${dy}, ${dy})), 1e-30)))`;
    }
    if (bias) lod = `(${lod} + ${args.at(-1).c})`;
    const helper = `f3d_integer_sample_cube_${type.s}`;
    if (!this.helpers.has(helper)) this.helpers.set(helper, `fn ${helper}(image: ${textureType(type)}, control: vec4<u32>, uv: vec2<f32>, face: u32, lod: f32) -> vec4<${WGSL_SCALAR[type.s]}> {
  let level = select(0, i32(clamp(floor(lod + 0.5), 0.0, f32(textureNumLevels(image) - 1u))), control.w != 0u && lod > 0.5);
  let size = textureDimensions(image, level);
  let point = min(vec2<i32>(floor(clamp(uv * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size))), vec2<i32>(size) - vec2<i32>(1));
  return textureLoad(image, point, i32(face), level);
}`);
    return {c: `${helper}(${tex}, ${sampling}, ${uv}, ${face}, ${lod})`, t: V(type.s, 4)};
  }
  /** ESSL geometric genType includes float; WGSL's direction operators only
   * accept vectors. Scalar helpers take copied values so repeated terms do not
   * repeat user calls or observe later changes to an argument. */
  geometricBuiltin(name, args, line, orderedDot) {
    const count = {length: 1, distance: 2, dot: 2, cross: 2, normalize: 1, faceforward: 3, reflect: 2, refract: 3}[name];
    if (args.length !== count) essError(`${name} expects ${count} arguments`, line);
    const type = args[0].t;
    if (!['s', 'v'].includes(type.k) || type.s !== 'float' ||
        name === 'cross' && !same(type, V('float', 3)) ||
        args.some((arg, i) => !same(arg.t, name === 'refract' && i === 2 ? FLOAT : type)))
      essError(`${name} requires matching floating-point ${name === 'cross' ? 'vec3' : 'scalar or vector'} arguments${name === 'refract' ? ' and a scalar float ratio' : ''}`, line);
    let builtin = name === 'faceforward' ? 'faceForward' : name;
    if (type.k === 's') {
      if (name === 'dot') return {c: `(${args[0].c} * ${args[1].c})`, t: FLOAT};
      // For nonzero scalars the unit direction is their sign. Keep this a
      // WGSL constant expression when the ESSL argument is constant.
      if (name === 'normalize') builtin = 'sign';
      else if (SCALAR_GEOMETRIC[name]) {
        builtin = `f3d_${name}_scalar`;
        if (!this.helpers.has(builtin)) this.helpers.set(builtin, SCALAR_GEOMETRIC[name]);
      }
    } else if (orderedDot) {
      // A single ULP changes r186 rand()'s grain. Match the WebGL accumulation
      // observed on Metal and evaluate each operand just once. Constant dots
      // must remain legal WGSL constant expressions.
      builtin = 'f3d_dot2';
      if (!this.helpers.has(builtin)) this.helpers.set(builtin,
        'fn f3d_dot2(a: vec2<f32>, b: vec2<f32>) -> f32 { return fma(a.y, b.y, a.x * b.x); }');
    }
    return {c: `${builtin}(${args.map(arg => arg.c).join(', ')})`,
      t: ['length', 'distance', 'dot'].includes(name) ? FLOAT : type};
  }
  inverseHelper(t, line) {
    if (t.k !== 'm' || t.c !== t.r) essError('inverse needs a square matrix', line);
    const name = `f3d_inverse${t.c}`;
    if (!this.helpers.has(name)) this.helpers.set(name, INVERSE[t.c]);
    return name;
  }
}

// Handle synthesized code operands (writebacks/modf) in expr().
const baseExprRaw = Unit.prototype.exprRaw;
Unit.prototype.exprRaw = function (e, ctx) { return e.k === 'f3d_code' ? {c: e.c, t: e.t} : baseExprRaw.call(this, e, ctx); };

const SCALAR_GEOMETRIC = {
  faceforward: `fn f3d_faceforward_scalar(n: f32, i: f32, nref: f32) -> f32 {
  return select(-n, n, nref * i < 0.0);
}`,
  reflect: `fn f3d_reflect_scalar(i: f32, n: f32) -> f32 {
  return i - 2.0 * (n * i) * n;
}`,
  refract: `fn f3d_refract_scalar(i: f32, n: f32, eta: f32) -> f32 {
  let d = n * i;
  let k = 1.0 - eta * eta * (1.0 - d * d);
  if (k < 0.0) { return 0.0; }
  return eta * i - (eta * d + sqrt(k)) * n;
}`,
};

const INVERSE = {
  2: `fn f3d_inverse2(m: mat2x2<f32>) -> mat2x2<f32> {
  let d = 1.0 / determinant(m);
  return mat2x2<f32>(m[1][1] * d, -m[0][1] * d, -m[1][0] * d, m[0][0] * d);
}`,
  3: `fn f3d_inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
  let r0 = cross(m[1], m[2]);
  let r1 = cross(m[2], m[0]);
  let r2 = cross(m[0], m[1]);
  return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / dot(m[0], r0));
}`,
  4: `fn f3d_inverse4(m: mat4x4<f32>) -> mat4x4<f32> {
  let a00 = m[0][0]; let a01 = m[0][1]; let a02 = m[0][2]; let a03 = m[0][3];
  let a10 = m[1][0]; let a11 = m[1][1]; let a12 = m[1][2]; let a13 = m[1][3];
  let a20 = m[2][0]; let a21 = m[2][1]; let a22 = m[2][2]; let a23 = m[2][3];
  let a30 = m[3][0]; let a31 = m[3][1]; let a32 = m[3][2]; let a33 = m[3][3];
  let b00 = a00 * a11 - a01 * a10; let b01 = a00 * a12 - a02 * a10; let b02 = a00 * a13 - a03 * a10;
  let b03 = a01 * a12 - a02 * a11; let b04 = a01 * a13 - a03 * a11; let b05 = a02 * a13 - a03 * a12;
  let b06 = a20 * a31 - a21 * a30; let b07 = a20 * a32 - a22 * a30; let b08 = a20 * a33 - a23 * a30;
  let b09 = a21 * a32 - a22 * a31; let b10 = a21 * a33 - a23 * a31; let b11 = a22 * a33 - a23 * a32;
  let inv = 1.0 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  return mat4x4<f32>(
    vec4<f32>(a11 * b11 - a12 * b10 + a13 * b09, a02 * b10 - a01 * b11 - a03 * b09, a31 * b05 - a32 * b04 + a33 * b03, a22 * b04 - a21 * b05 - a23 * b03) * inv,
    vec4<f32>(a12 * b08 - a10 * b11 - a13 * b07, a00 * b11 - a02 * b08 + a03 * b07, a32 * b02 - a30 * b05 - a33 * b01, a20 * b05 - a22 * b02 + a23 * b01) * inv,
    vec4<f32>(a10 * b10 - a11 * b08 + a13 * b06, a01 * b08 - a00 * b10 - a03 * b06, a30 * b04 - a31 * b02 + a33 * b00, a21 * b02 - a20 * b04 - a23 * b00) * inv,
    vec4<f32>(a11 * b07 - a10 * b09 - a12 * b06, a00 * b09 - a01 * b07 + a02 * b06, a31 * b01 - a30 * b03 - a32 * b00, a20 * b03 - a21 * b01 + a22 * b00) * inv);
}`,
};

function textureType(t) {
  if (t.shadow) return {'2d': 'texture_depth_2d', cube: 'texture_depth_cube', '2d-array': 'texture_depth_2d_array'}[t.dim];
  const s = WGSL_SCALAR[t.s];
  if (integerSampler(t) && t.dim === 'cube') return `texture_2d_array<${s}>`;
  return `${{'2d': 'texture_2d', '3d': 'texture_3d', cube: 'texture_cube', '2d-array': 'texture_2d_array'}[t.dim]}<${s}>`;
}
function elementType(t, line) {
  if (t.k === 'a') return t.of;
  if (t.k === 'v') return S(t.s);
  if (t.k === 'm') return V('float', t.r);
  essError(`Cannot index ${glslName(t)}`, line);
}
function swizzle(name, n, line) {
  const sets = ['xyzw', 'rgba', 'stpq'];
  const set = sets.find(s => [...name].every(ch => s.includes(ch)));
  if (!set || name.length > 4) essError(`Invalid swizzle .${name}`, line);
  return [...name].map(ch => { const i = set.indexOf(ch); if (i >= n) essError(`Swizzle .${name} out of range`, line); return 'xyzw'[i]; });
}
function convertScalar(a, s) {
  if (a.t.s === s) return a.c;
  if (s === 'bool') return a.t.s === 'float' ? `(${a.c} != 0.0)` : a.t.s === 'uint' ? `(${a.c} != 0u)` : `(${a.c} != 0)`;
  return `${WGSL_SCALAR[s]}(${a.c})`;
}
function parseNumber(text) {
  let v = text;
  const isFloat = /[.eE]/.test(v) && !/^0[xX]/.test(v) || /[fF]$/.test(v) && !/^0[xX]/.test(v);
  if (isFloat) {
    v = v.replace(/[fF]$/, '');
    let code = v;
    if (code.startsWith('.')) code = '0' + code;
    if (/\.$/.test(code)) code += '0';
    if (/\.[eE]/.test(code)) code = code.replace('.', '.0');
    if (!/[.eE]/.test(code)) code += '.0';
    return {code, type: FLOAT, value: Number(v)};
  }
  const unsigned = /[uU]$/.test(v);
  v = v.replace(/[uU]$/, '');
  const value = /^0[xX]/.test(v) ? parseInt(v, 16) : /^0[0-7]+$/.test(v) ? parseInt(v, 8) : parseInt(v, 10);
  if (unsigned) return {code: `${value >>> 0}u`, type: UINT, value: value >>> 0};
  if (value > 0x7fffffff) return {code: `bitcast<i32>(${value >>> 0}u)`, type: INT, value: value | 0};
  return {code: String(value), type: INT, value};
}
function zero(unit, t) {
  return `${unit.wgsl(t)}()`;
}
function endsWithReturn(lines) {
  const last = lines.filter(l => l.trim()).at(-1)?.trim() ?? '';
  return last.startsWith('return') || last === 'discard;';
}
const isLiteralCode = c => /^-?[\d.]+[uf]?$/.test(c) || c === 'true' || c === 'false';
const isTrivialCode = c => /^[A-Za-z_][\w]*$/.test(c) || isLiteralCode(c);
