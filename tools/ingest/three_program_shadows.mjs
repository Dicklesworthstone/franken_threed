/** r186 WebGLShadowMap on the WebGL-surface program route.
 *
 * Route: a retained-JavaScript port (MIT, three.js authors) of r186
 * `WebGLShadowMap.render` / `getDepthMaterial` / `renderObject`, operating on the
 * application's own THREE classes: it allocates `light.shadow.map` as r186 does
 * (WebGLRenderTarget + DepthTexture, or WebGLCubeRenderTarget + CubeDepthTexture
 * for point lights; LessEqual/GreaterEqual compare and linear filtering for PCF, nearest for
 * Basic), updates shadow cameras/matrices/frustums, culls casters per face,
 * selects MeshDepthMaterial / MeshDistanceMaterial (or the object's custom
 * depth/distance material, or a per-material clone when alpha test, displacement
 * or clipping state must be reflected), mirrors side/shadowSide, and calls
 * onBeforeShadow / onAfterShadow around each caster draw, in source order.
 *
 * Each recorded caster draw is that depth material's ShaderLib program (r186
 * WebGLProgram source, three_program.mjs) compiled with `rows: 'gl'`, drawn into
 * a depth32float map (cube maps: one 2D layer per face) with the shadow
 * camera's uniforms packed at the draw's source call. Receivers bind the same
 * map: PCF as `sampler2DShadow` / `samplerCubeShadow` (comparison sampler,
 * less-equal or reversed greater-equal, linear), Basic as an unfilterable
 * `sampler2D` / `samplerCube`.
 *
 * Differences stated, not hidden: maps are depth32float where r186 WebGL
 * allocates 24-bit DEPTH_COMPONENT24 (UnsignedIntType); comparisons are at least
 * as precise. Line casters draw gl.LINES / gl.LINE_STRIP (a LineLoop's closing
 * strip) with the depth/distance program.
 *
 * VSM (directional/spot lights, as r186): casters write the depth32float
 * `shadow.map.depthTexture` (r186: FloatType DEPTH_COMPONENT32F), then r186's own
 * `vsm` ShaderMaterial runs as two full-screen passes, vertical (depth ->
 * `shadow.mapPass`, RG16F) and horizontal (mapPass -> `shadow.map.texture`,
 * RG16F, with the depth texture still attached), compiled by the same program
 * route. Receivers sample `shadow.map.texture` (linear filtering) as r186's
 * WebGLLights selects. Caster passes skip the RG color writes r186 makes with
 * the depth material: the horizontal pass clears and covers every texel, so the
 * final map contents are the same. VSM point lights warn and are skipped as in
 * r186. Point casters use the existing source-sized quad program; mesh
 * wireframes share the scene's derived edge indices. Reversed depth preserves
 * the source camera projection, comparison sampler and zero depth clears.
 * Explicit errors: a point light whose existing map changes to VSM.
 * A new light, a map-size change or a shadow-type change is a
 * preparation boundary (the map's GPU texture and the receivers' programs change).
 * No performance claim.
 */
import {createProgramMeshes} from './animation_program_mesh.mjs';
import {scopedGpuOperation} from './gpu_device_loss.mjs';
import {encodeAnimationProgramDraw} from './animation_render_bundles.mjs';
import {applyThreePassClear, applyThreePassMaterial} from './three_pass_state.mjs';

// r186 src/renderers/shaders/ShaderLib/vsm.glsl.js (MIT, three.js authors), verbatim;
// it is not reachable from the public THREE namespace.
const VSM_VERTEX = /* glsl */`
void main() {

	gl_Position = vec4( position, 1.0 );

}
`;
const VSM_FRAGMENT = /* glsl */`
uniform sampler2D shadow_pass;
uniform vec2 resolution;
uniform float radius;

void main() {

	const float samples = float( VSM_SAMPLES );

	float mean = 0.0;
	float squared_mean = 0.0;

	float uvStride = samples <= 1.0 ? 0.0 : 2.0 / ( samples - 1.0 );
	float uvStart = samples <= 1.0 ? 0.0 : - 1.0;
	for ( float i = 0.0; i < samples; i ++ ) {

		float uvOffset = uvStart + i * uvStride;

		#ifdef HORIZONTAL_PASS

			vec2 distribution = texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( uvOffset, 0.0 ) * radius ) / resolution ).rg;
			mean += distribution.x;
			squared_mean += distribution.y * distribution.y + distribution.x * distribution.x;

		#else

			float depth = texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( 0.0, uvOffset ) * radius ) / resolution ).r;
			mean += depth;
			squared_mean += depth * depth;

		#endif

	}

	mean = mean / samples;
	squared_mean = squared_mean / samples;

	float std_dev = sqrt( max( 0.0, squared_mean - mean * mean ) );

	gl_FragColor = vec4( mean, std_dev, 0.0, 1.0 );

}
`;

export class ThreeProgramShadowError extends Error {
  constructor(code, message) { super(`THREE_PROGRAM_SHADOW_${code}: ${message}`); this.name = 'ThreeProgramShadowError'; this.code = 'THREE_PROGRAM_SHADOW_' + code; }
}
const fail = (code, message) => { throw new ThreeProgramShadowError(code, message); };
const DEPTH_FORMAT = 'depth32float';

function scoped(device, operation) {
  const {value, checks} = scopedGpuOperation(device, operation,
    error => fail('DEVICE', error.message || 'WebGPU operation failed'), {throwOnPop: true});
  return {value, errors: Promise.all(checks)};
}

function createTarget(T, light, type, {x, y}) {
  const vsm = type === T.VSMShadowMap;
  if (light.isPointLight) {
    const map = new T.WebGLCubeRenderTarget(x);
    map.depthTexture = new T.CubeDepthTexture(x, T.UnsignedIntType);
    return map;
  }
  const map = new T.WebGLRenderTarget(x, y, vsm ? {format: T.RGFormat, type: T.HalfFloatType,
    minFilter: T.LinearFilter, magFilter: T.LinearFilter, generateMipmaps: false} : undefined);
  map.depthTexture = new T.DepthTexture(x, y, vsm ? T.FloatType : T.UnsignedIntType);
  return map;
}

function configureTarget(T, map, light, type, reversedDepth) {
  const depth = map.depthTexture;
  if (type === T.VSMShadowMap) map.texture.name = light.name + '.shadowMap';
  depth.name = light.name + (type === T.VSMShadowMap ? '.shadowMapDepth' : '.shadowMap');
  depth.format = T.DepthFormat;
  depth.compareFunction = type !== T.PCFShadowMap ? null : reversedDepth ? T.GreaterEqualCompare : T.LessEqualCompare;
  depth.minFilter = depth.magFilter = type === T.PCFShadowMap ? T.LinearFilter : T.NearestFilter;
}

function vsmPassTarget(T, shadow) {
  const {width, height} = shadow.map;
  if (shadow.mapPass === null) shadow.mapPass = new T.WebGLRenderTarget(width, height, {format: T.RGFormat, type: T.HalfFloatType});
  else if (shadow.mapPass.width !== width || shadow.mapPass.height !== height) shadow.mapPass.setSize(width, height);
  return shadow.mapPass;
}

/** Physical shadow maps belong to the source renderer, not a destination's
 * scene/program owner. Frozen maps and public depth samplers can be consumed
 * by another target after the producer's local owner has been disposed.
 * Keep source-disposed generations resident for accepted queued draws, as the
 * individual shadow owners did; the renderer releases the shared residency. */
export function createThreeProgramShadowState({three: T}) {
  const maps = new Map(), colorBindings = new Map(), pendingTargets = new WeakMap();
  const cubeDirections = [new T.Vector3(1, 0, 0), new T.Vector3(-1, 0, 0), new T.Vector3(0, 1, 0), new T.Vector3(0, -1, 0), new T.Vector3(0, 0, 1), new T.Vector3(0, 0, -1)];
  const cubeUps = [new T.Vector3(0, -1, 0), new T.Vector3(0, -1, 0), new T.Vector3(0, 0, 1), new T.Vector3(0, 0, -1), new T.Vector3(0, -1, 0), new T.Vector3(0, -1, 0)];
  const projScreenMatrix = new T.Matrix4(), lookTarget = new T.Vector3();
  // WebGLShadowMap constructs these before the XR cameras. Keep the source
  // identities with the renderer even when a different destination compiles
  // the first caster. Only GPU pipelines and bindings are per destination.
  const depthMaterialBase = new T.MeshDepthMaterial(), distanceMaterialBase = new T.MeshDistanceMaterial();
  // WebGLShadowMap owns one pair of variants per source material for
  // the entire renderer. A queued view keeps its selection across disposal.
  const variants = new Map(), selected = new WeakMap();
  function depthVariant(material, point, view) {
    const key = material.uuid;
    let entry = selected.get(material) ?? variants.get(key);
    if (!entry) {
      const release = () => {
        material.removeEventListener('dispose', release);
        variants.delete(key);
        entry.depth?.dispose();
        entry.distance?.dispose();
      };
      variants.set(key, entry = {release});
      material.addEventListener('dispose', release);
    }
    if (view) selected.set(view, entry);
    return point ? entry.distance ??= distanceMaterialBase.clone() : entry.depth ??= depthMaterialBase.clone();
  }
  const shadowMaterialVertical = new T.ShaderMaterial({defines: {VSM_SAMPLES: 8},
    uniforms: {shadow_pass: {value: null}, resolution: {value: new T.Vector2()}, radius: {value: 4.0}}, vertexShader: VSM_VERTEX, fragmentShader: VSM_FRAGMENT});
  const shadowMaterialHorizontal = shadowMaterialVertical.clone();
  shadowMaterialHorizontal.defines.HORIZONTAL_PASS = 1;
  const fullScreenTri = new T.BufferGeometry();
  fullScreenTri.setAttribute('position', new T.BufferAttribute(new Float32Array([-1, -1, 0.5, 3, -1, 0.5, -1, 3, 0.5]), 3));
  const fullScreenMesh = new T.Mesh(fullScreenTri, shadowMaterialVertical);
  let disposed = false;
  function destroy(map) {
    map.texture.destroy();
    if (map.vsm) {
      map.vsm.map.destroy(); map.vsm.pass.destroy(); map.vsm.passDepth.destroy();
      colorBindings.delete(map.vsm.texture);
      if (map.vsm.passTexture) colorBindings.delete(map.vsm.passTexture);
    }
  }
  return {
    // A fixed map is private. Its first successful update still belongs to
    // the source LightShadow across scene and render-target bridge changes.
    maps, colorBindings, pendingTargets, fixedPublications: new WeakSet(), previousType: T.PCFShadowMap,
    // Public material versions advance at acceptance. The pipeline owner
    // tracks its own previousType as pending frames reach preparation.
    publicType: T.PCFShadowMap,
    publishType(scene, type, materials) {
      if (this.publicType === type) return;
      const invalidate = material => {
        material.needsUpdate = true;
        const view = materials?.get(material);
        if (view && view !== material) view.version = material.version;
      };
      scene.traverse(object => {
        if (Array.isArray(object.material)) object.material.forEach(invalidate);
        else if (object.material) invalidate(object.material);
      });
      this.publicType = type;
    },
    vsmPassTarget: shadow => vsmPassTarget(T, shadow),
    // Public projection and queued draws must cull against the same six
    // faces. Only the last face remains on the application's shadow camera.
    projectPointFace(light, face) {
      const shadow = light.shadow, c = shadow.camera, far = light.distance || c.far;
      if (far !== c.far) { c.far = far; c.updateProjectionMatrix(); }
      c.position.setFromMatrixPosition(light.matrixWorld);
      lookTarget.copy(c.position).add(cubeDirections[face]);
      c.up.copy(cubeUps[face]); c.lookAt(lookTarget); c.updateMatrixWorld();
      shadow.matrix.makeTranslation(-c.position.x, -c.position.y, -c.position.z);
      projScreenMatrix.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
      shadow._frustum.setFromProjectionMatrix(projScreenMatrix, c.coordinateSystem, c.reversedDepth);
    },
    reserveTarget(light, shadow, type) {
      if (shadow.map !== null || pendingTargets.has(shadow)) return;
      const extents = light.shadow.getFrameExtents();
      const size = light.shadow.mapSize.clone().multiply(extents);
      pendingTargets.set(shadow, {type, extents, map: createTarget(T, light, type, size)});
    },
    publishTarget(light, shadow, reversedDepth) {
      const pending = pendingTargets.get(shadow);
      if (!pending || shadow.map !== null) return;
      configureTarget(T, pending.map, light, pending.type, reversedDepth);
      shadow.map = pending.map;
    },
    depthMaterialBase, distanceMaterialBase, depthVariant, shadowMaterialVertical, shadowMaterialHorizontal, fullScreenMesh,
    get disposed() { return disposed; },
    binding: texture => maps.get(texture)?.binding ?? colorBindings.get(texture),
    destroy,
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const map of maps.values()) destroy(map);
      maps.clear(); colorBindings.clear();
      for (const {release} of variants.values()) release();
      fullScreenTri.dispose(); shadowMaterialVertical.dispose(); shadowMaterialHorizontal.dispose();
      depthMaterialBase.dispose(); distanceMaterialBase.dispose();
    },
  };
}

/** support: createThreeProgramSupport(); bindingOf(texture, reflection, object) -> {view, sampler, sampleType};
 * sourceOf(object, wireframe) -> the attribute source a program reads, including
 * the scene's derived edge index when wireframe is true. Indexed points keep
 * their source index and use the existing bounded point-run draw lowering.
 * captureBatch(object) captures uploaded batch textures and returns an encoder
 * callback restoring those bytes outside a render pass before its subdraws. */
export function createThreeProgramShadows({three: T, device, support, bindingOf, sourceOf = (o, wireframe) => {
  if (wireframe) fail('CASTER', 'Wireframe shadows require the source edge-index adapter');
  return o.geometry;
}, clipping = () => null, updateObject = () => {}, captureBatch = null, instanceHistory = null, shadowState = null,
  sourceAttributeCallbacks = true, label = 'f3d-program-shadows',
  maxDraws = 4096, maxGeometryBytes = 256 * 1024 * 1024, createUniformPageAllocator}) {
  const maxTextureSize = device.limits.maxTextureDimension2D ?? 8192;
  const distanceLights = new WeakMap();
  const shadowSide = {[T.FrontSide]: T.BackSide, [T.BackSide]: T.FrontSide, [T.DoubleSide]: T.DoubleSide};
  const shadowMapSize = new T.Vector2(), viewportSize = new T.Vector2(), viewport = new T.Vector4();
  const ownsShadowState = shadowState === null;
  shadowState ??= createThreeProgramShadowState({three: T});
  const {maps, colorBindings, pendingTargets, depthMaterialBase, distanceMaterialBase,
    shadowMaterialVertical, shadowMaterialHorizontal, fullScreenMesh} = shadowState;
  let disposed = false;
  const geometries = new Map(), recordsByProgram = new Map(), lost = new Promise(() => {});
  const meshFail = (code, message) => { throw new ThreeProgramShadowError(code.replace(/^ANIMATION_RENDER_/, ''), message); };
  const meshes = createProgramMeshes({device, format: null, depthFormat: DEPTH_FORMAT, sampleCount: 1, maxDraws,
    initialDraws: 1, label, fail: meshFail, scoped, lost, createUniformPageAllocator});
  // ---- VSM blur (WebGLShadowMap's shadowMaterialVertical/Horizontal + VSMPass) --
  const VSM_FORMAT = 'rg16float';
  const blurMeshes = createProgramMeshes({device, format: VSM_FORMAT, depthFormat: DEPTH_FORMAT, sampleCount: 1, maxDraws: 64, label: `${label}/vsm`, fail: meshFail, scoped, lost, createUniformPageAllocator});
  const fullScreenTri = fullScreenMesh.geometry;
  const blurGeometries = new Map();
  const isVSMTarget = target => target.isWebGLCubeRenderTarget !== true && target.texture.format === T.RGFormat;

  const ids = new WeakMap();
  let nextId = 0;
  const idOf = o => { let id = ids.get(o); if (id === undefined) ids.set(o, id = ++nextId); return id; };
  // A compiled descriptor can be evicted and recreated with the same shader source.
  // Keep its full key once per program. Each record also owns its geometry residency.
  const recordKey = (gpu, geometry, glRaster, textures) =>
    [idOf(gpu), geometry.signature, JSON.stringify(glRaster), ...textures.map(t => idOf(t.view) + ':' + idOf(t.sampler))].join('\u0001');
  function storeRecord(programKey, key, entry) {
    let records = recordsByProgram.get(programKey);
    if (!records) {
      records = new Map();
      recordsByProgram.set(programKey, records);
    }
    records.set(key, entry);
  }
  const live = () => { if (disposed || shadowState.disposed) fail('DISPOSED', 'Program shadow owner is disposed'); };
  const normalizedType = settings => settings.type === T.PCFSoftShadowMap ? T.PCFShadowMap : settings.type;
  const reversedDepth = () => support.state().reversedDepthBuffer === true;
  const runs = settings => settings.enabled === true && !(settings.autoUpdate === false && settings.needsUpdate === false);
  const updates = light => !(light.shadow.autoUpdate === false && light.shadow.needsUpdate === false);

  // ---- WebGLShadowMap.getDepthMaterial (port) ------------------------------
  function getDepthMaterial(object, material, light, type, renderer) {
    let result = null;
    const customMaterial = light.isPointLight === true ? object.customDistanceMaterial : object.customDepthMaterial;
    if (customMaterial !== undefined) result = customMaterial;
    else {
      result = light.isPointLight === true ? distanceMaterialBase : depthMaterialBase;
      if ((clipping()?.localClippingEnabled && material.clipShadows === true && Array.isArray(material.clippingPlanes) && material.clippingPlanes.length !== 0) ||
        (material.displacementMap && material.displacementScale !== 0) || (material.alphaMap && material.alphaTest > 0) ||
        (material.map && material.alphaTest > 0) || material.alphaToCoverage === true) {
        result = shadowState.depthVariant(material, light.isPointLight);
      }
    }
    result.visible = material.visible; result.wireframe = material.wireframe;
    result.side = type === T.VSMShadowMap ? (material.shadowSide !== null ? material.shadowSide : material.side)
      : (material.shadowSide !== null ? material.shadowSide : shadowSide[material.side]);
    result.alphaMap = material.alphaMap;
    result.alphaTest = material.alphaToCoverage === true ? 0.5 : material.alphaTest;
    result.map = material.map;
    result.clipShadows = material.clipShadows; result.clippingPlanes = material.clippingPlanes; result.clipIntersection = material.clipIntersection;
    result.displacementMap = material.displacementMap; result.displacementScale = material.displacementScale; result.displacementBias = material.displacementBias;
    result.wireframeLinewidth = material.wireframeLinewidth; result.linewidth = material.linewidth;
    if (light.isPointLight === true && result.isMeshDistanceMaterial === true) distanceLights.set(result, light);
    return result;
  }

  // ---- map allocation (the first part of WebGLShadowMap.render's light loop) --
  // The source constructs the target before setting any caster uniforms.
  // Reserve only the source descriptors during the texture scan. Keep the
  // existing publication, disposal and GPU allocation boundary in prepare().
  function dimensions(shadow, frameExtents) {
    viewportSize.copy(shadow.mapSize);
    if (viewportSize.x * frameExtents.x > maxTextureSize) viewportSize.x = Math.floor(maxTextureSize / frameExtents.x);
    if (viewportSize.y * frameExtents.y > maxTextureSize) viewportSize.y = Math.floor(maxTextureSize / frameExtents.y);
    shadowMapSize.copy(viewportSize).multiply(frameExtents);
  }
  function allocate(light, type, typeChanged) {
    const shadow = light.shadow, pending = pendingTargets.get(shadow);
    pendingTargets.delete(shadow);
    dimensions(shadow, pending?.extents ?? shadow.getFrameExtents());
    if (shadow.mapSize.x !== viewportSize.x) shadow.mapSize.x = viewportSize.x;
    if (shadow.mapSize.y !== viewportSize.y) shadow.mapSize.y = viewportSize.y;
    shadow.camera._reversedDepth = reversedDepth();
    // The first queued shadow render already published the descriptor
    // for its exact map type. Keep that identity through device setup.
    const published = pending?.type === type && shadow.map === pending.map;
    if (shadow.map === null || (typeChanged === true && !published)) {
      if (shadow.map !== null) {
        if (shadow.map.depthTexture !== null) { shadow.map.depthTexture.dispose(); shadow.map.depthTexture = null; }
        shadow.map.dispose();
      }
      if (type === T.VSMShadowMap && light.isPointLight) {
        if (shadow.map !== null) fail('TYPE', 'A point light whose shadow map changes to VSM keeps a disposed map in r186; not admitted');
        return false;
      }
      shadow.map = pending?.type === type && pending.map.width === shadowMapSize.x &&
        pending.map.height === (light.isPointLight ? shadowMapSize.x : shadowMapSize.y)
        ? pending.map : createTarget(T, light, type, shadowMapSize);
      configureTarget(T, shadow.map, light, type, reversedDepth());
      shadow.camera.updateProjectionMatrix();
    }
    if (light.isPointLight && type === T.VSMShadowMap && shadow.map === null) return false;
    if (shadow.map.isWebGLCubeRenderTarget !== true && (shadow.map.width !== shadowMapSize.x || shadow.map.height !== shadowMapSize.y))
      shadow.map.setSize(shadowMapSize.x, shadowMapSize.y);
    return true;
  }
  function destroyMap(m) {
    shadowState.destroy(m);
  }
  /** shadow.mapPass, created and sized as VSMPass does; it binds the owned RG16F pass texture. */
  function mapPassOf(shadow, m) {
    vsmPassTarget(T, shadow);
    if (m.vsm.passTexture !== shadow.mapPass.texture) {
      if (m.vsm.passTexture) colorBindings.delete(m.vsm.passTexture);
      m.vsm.passTexture = shadow.mapPass.texture;
      colorBindings.set(m.vsm.passTexture, m.vsm.passBinding);
    }
    return shadow.mapPass;
  }
  function blurMaterials(shadow) {
    if (shadowMaterialVertical.defines.VSM_SAMPLES !== shadow.blurSamples) {
      shadowMaterialVertical.defines.VSM_SAMPLES = shadow.blurSamples;
      shadowMaterialHorizontal.defines.VSM_SAMPLES = shadow.blurSamples;
      shadowMaterialVertical.needsUpdate = true;
      shadowMaterialHorizontal.needsUpdate = true;
    }
  }
  function setBlurUniforms(material, shadow, source) {
    material.uniforms.shadow_pass.value = source;
    material.uniforms.resolution.value.set(shadow.map.width, shadow.map.height);
    material.uniforms.radius.value = shadow.radius;
  }
  /** One record per (blur program, source binding); built at preparation, looked up by frames. */
  function blurLookup(material, create) {
    fullScreenMesh.material = material;
    const compiled = support.compile(material, fullScreenMesh, {renderTarget: true});
    let gpu = blurGeometries.get(compiled.attributesKey);
    if (!gpu) {
      if (!create) fail('PREPARE', 'VSM blur geometry needs prepare()');
      gpu = support.createGeometry(device, fullScreenTri, compiled.program.reflection.attributes, {maxBytes: 4096, label: `${label}/vsm-geometry`});
      blurGeometries.set(compiled.attributesKey, gpu);
      gpu.update({maxAdditionalBytes: 4096});
    }
    const geometry = support.geometrySnapshot(gpu, device);
    const uniforms = support.refresh(material);
    const textures = compiled.program.reflection.textures.map(t => {
      const texture = uniforms[t.name]?.value, b = texture && (maps.get(texture)?.depthBinding ?? colorBindings.get(texture));
      if (!b) fail('PREPARE', 'VSM blur source texture is not prepared');
      return {view: b.view, sampler: b.sampler, sampleType: b.sampleType,
        samplerDescriptor: b.samplerDescriptor, depthReferenceClamp: b.depthReferenceClamp, texture};
    });
    const raster = support.raster(material, {side: material.side});
    const glRaster = {...raster, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw', blend: null};
    const key = 'vsm\u0001' + recordKey(gpu, geometry, glRaster, textures);
    return {key, compiled, gpu, textures, glRaster, entry: recordsByProgram.get(compiled.key)?.get(key)};
  }
  async function blurRecord(material) {
    const {key, compiled, gpu, textures, glRaster, entry} = blurLookup(material, true);
    if (entry) return entry;
    const options = {program: compiled.program, textures, raster: glRaster, topology: 'triangles'};
    const created = {record: await blurMeshes.add(gpu, options), textures, gpu, options};
    storeRecord(compiled.key, key, created);
    return created;
  }
  function blurRecordSync(material) {
    return blurLookup(material, false).entry ?? fail('PREPARE', 'A VSM blur program or binding changed; call prepare()');
  }
  function passRecord(entry, material, owner, passState, color) {
    if (!passState) return entry.record;
    // Shadow targets have no stencil attachment, but setMaterial still updates
    // the source stencil machine for later targets. Preserve those effects and
    // bake only the effective color/depth masks into this target's pipeline.
    const {stencil, stencilReference, ...raster} = applyThreePassMaterial(passState, material, entry.options.raster);
    if (!color) raster.writeMask = 0;
    if (raster.writeMask === entry.options.raster.writeMask &&
        raster.depthWriteEnabled === entry.options.raster.depthWriteEnabled) return entry.record;
    const key = `${raster.writeMask}:${raster.depthWriteEnabled}`;
    entry.passVariants ??= new Map();
    if (!entry.passVariants.has(key)) entry.passVariants.set(key,
      owner.addImmediate(entry.gpu, {...entry.options, textures: entry.textures, raster}));
    return entry.passVariants.get(key);
  }
  function passClear(clear, passState) {
    const frame = {loadOp: clear ? 'clear' : 'load', depthLoadOp: clear ? 'clear' : 'load'};
    // WebGLRenderer.clear resets unlocked depth/stencil masks even when the
    // target has no stencil attachment. A later destination observes the reset.
    return clear ? applyThreePassClear(passState, frame, {depth: true, stencil: true}) : frame;
  }
  function blurCommand(entry, material, camera, width, height, passState) {
    const record = passRecord(entry, material, blurMeshes, passState, true);
    const reflection = record.reflection, bytes = new Uint8Array(reflection.uniformBufferSize);
    const current = support.pack(reflection, support.refresh(material), fullScreenMesh, camera, bytes,
      {targetSize: [width, height, width, height], textureBindings: entry.textures});
    if (current.some((t, k) => (t ?? null) !== entry.textures[k].texture)) fail('PREPARE', 'VSM blur textures changed; call prepare()');
    const command = {};
    blurMeshes.stage(record, {programUniforms: bytes, first: 0, count: 3, frontFaceCW: false, instanceCount: 1}, command);
    return command;
  }
  function mapState(target) {
    const depth = target.depthTexture, cube = target.isWebGLCubeRenderTarget === true;
    let m = maps.get(depth);
    if (m && m.width === target.width && m.height === target.height && m.cube === cube) return m;
    if (m) destroyMap(m);
    const texture = device.createTexture({label: `${label}/${depth.name}`, size: [target.width, target.height, cube ? 6 : 1], format: DEPTH_FORMAT, usage: 16 | 4});
    const compare = depth.compareFunction != null;
    if (compare && depth.compareFunction !== T.LessEqualCompare && depth.compareFunction !== T.GreaterEqualCompare)
      fail('MAP', 'Source shadow maps require LessEqual or GreaterEqual depth comparisons');
    const samplerDescriptor = Object.freeze({...(compare ? {
      compare: depth.compareFunction === T.GreaterEqualCompare ? 'greater-equal' : 'less-equal', magFilter: 'linear', minFilter: 'linear'} : {}),
      addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge'});
    m = {texture, width: target.width, height: target.height, cube, depth,
      faces: Array.from({length: cube ? 6 : 1}, (_, face) => texture.createView({dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1})),
      binding: {view: texture.createView({dimension: cube ? 'cube' : '2d'}),
        sampler: device.createSampler({label, ...samplerDescriptor}), samplerDescriptor,
        depthReferenceClamp: depth.type !== T.FloatType,
        sampleType: compare ? 'depth' : 'unfilterable-float'}};
    if (isVSMTarget(target)) {
      // map.texture / mapPass.texture: RG16F with linear filtering (r186 options);
      // mapPass also owns a depth buffer that VSMPass clears and tests against.
      const color = name => device.createTexture({label: `${label}/${name}`, size: [target.width, target.height], format: VSM_FORMAT, usage: 16 | 4});
      const linearDescriptor = Object.freeze({magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
      const linear = device.createSampler({label, ...linearDescriptor});
      m.vsm = {map: color(target.texture.name), pass: color(`${target.texture.name}.pass`),
        passDepth: device.createTexture({label: `${label}/vsm-pass-depth`, size: [target.width, target.height], format: DEPTH_FORMAT, usage: 16})};
      m.vsm.mapBinding = {view: m.vsm.map.createView(), sampler: linear, samplerDescriptor: linearDescriptor, sampleType: 'float'};
      m.vsm.passBinding = {view: m.vsm.pass.createView(), sampler: linear, samplerDescriptor: linearDescriptor, sampleType: 'float'};
      m.vsm.texture = target.texture;
      colorBindings.set(target.texture, m.vsm.mapBinding);
    }
    // The VSM vertical pass samples the depth texture as a regular (non-comparison) texture.
    m.depthBinding = compare ? null : m.binding;
    maps.set(depth, m);
    return m;
  }

  // ---- caster traversal (renderObject port) --------------------------------
  function casters(object, camera, light, type, frustum, visit) {
    if (object.visible === false) return;
    const visible = object.layers.test(camera.layers);
    if (visible && (object.isMesh || object.isLine || object.isPoints)) {
      if ((object.castShadow || (object.receiveShadow && type === T.VSMShadowMap)) && (frustum === null || !object.frustumCulled || object.intersectsFrustum(frustum))) {
        const material = object.material;
        if (Array.isArray(material)) {
          for (const group of object.geometry.groups) {
            const groupMaterial = material[group.materialIndex];
            if (groupMaterial && groupMaterial.visible) visit(object, groupMaterial, group);
          }
        } else if (material.visible) visit(object, material, null);
      }
    }
    for (const child of object.children) casters(child, camera, light, type, frustum, visit);
  }
  // renderBufferDirect selects primitive mode after deriving wireframe indices.
  const topologyOf = (object, material) => object.isPoints ? 'points' :
    object.isLineSegments || object.isMesh && material.wireframe === true ? 'lines' : object.isLine ? 'line-strip' : 'triangles';
  const stripFormat = (object, topology) => topology === 'line-strip' && sourceOf(object).index ? (sourceOf(object).index.array instanceof Uint32Array ? 'uint32' : 'uint16') : undefined;
  function compile(depthMaterial, object) {
    // WebGLClipping during shadows: local planes only, and only with clipShadows.
    const clip = support.clippingState(clipping(), depthMaterial, null, {shadows: true});
    return support.compile(depthMaterial, object, {renderTarget: true, clipping: {numPlanes: clip.numPlanes, numIntersection: clip.numIntersection}});
  }
  function geometryFor(object, compiled, depthMaterial) {
    const source = sourceOf(object, depthMaterial.wireframe === true);
    let byKey = geometries.get(source);
    if (!byKey) geometries.set(source, byKey = new Map());
    let gpu = byKey.get(compiled.attributesKey);
    if (!gpu) {
      // A caster outside the color camera may be the renderer's first user of
      // these bytes. Share that upload history so later color/captured passes
      // cannot promote CPU edits without the source's needsUpdate request.
      gpu = support.createGeometry(device, source, compiled.program.reflection.attributes, {
        maxBytes: maxGeometryBytes, label: `${label}/geometry`, instanceHistory, sourceAttributeCallbacks, sceneOwnedBuffers: true});
      byKey.set(compiled.attributesKey, gpu);
    }
    return gpu;
  }
  function textureBindings(reflection, uniforms, object) {
    const samplers = support.objectSamplers?.(null, object) ?? null;
    return reflection.textures.map(t => {
      const value = samplers?.[t.name] ?? uniforms?.[t.name]?.value, texture = t.element === null ? value : value?.[t.element];
      if (!texture) fail('TEXTURE', `Depth program sampler ${t.name} has no texture`);
      const b = bindingOf(texture, t, object);
      return {view: b.view, sampler: b.sampler, sampleType: b.sampleType ?? 'float',
        samplerDescriptor: b.samplerDescriptor, depthReferenceClamp: b.depthReferenceClamp, texture};
    });
  }
  function refresh(depthMaterial) {
    return support.refresh(depthMaterial, {distanceLight: distanceLights.get(depthMaterial)});
  }
  /** Captured passes may select a caster which has no color draw. Include its
   * actual depth-program samplers in the caller's existing texture scan before
   * preparing pipelines; bone/morph textures cannot depend on color visibility. */
  function scanTextures(lights, scene, camera, settings, renderer) {
    live();
    if (!runs(settings)) return;
    const type = normalizedType(settings);
    let moments;
    for (const light of lights) {
      const shadow = light.shadow;
      if (shadow === undefined || !updates(light)) continue;
      // The public VSM attachments can already be visible to receivers
      // before prepare() has installed their actual color bindings.
      if (type === T.VSMShadowMap && shadow.map && isVSMTarget(shadow.map)) {
        (moments ??= new Set()).add(shadow.map.texture);
        if (shadow.mapPass) moments.add(shadow.mapPass.texture);
      }
      if (shadow.map === null && !pendingTargets.has(shadow) && !(light.isPointLight && type === T.VSMShadowMap)) {
        const extents = shadow.getFrameExtents();
        dimensions(shadow, extents);
        pendingTargets.set(shadow, {type, extents, map: createTarget(T, light, type, shadowMapSize)});
      }
      casters(scene, camera, light, type, null, (object, material) => {
        const depth = getDepthMaterial(object, material, light, type, renderer);
        textureBindings(compile(depth, object).program.reflection, refresh(depth), object);
      });
    }
    return moments;
  }
  /** One record per (program, geometry layout, textures, side); built at preparation. */
  async function recordFor(depthMaterial, object) {
    const compiled = compile(depthMaterial, object);
    const gpu = geometryFor(object, compiled, depthMaterial);
    gpu.update({maxAdditionalBytes: maxGeometryBytes});
    const geometry = support.geometrySnapshot(gpu, device);
    const uniforms = refresh(depthMaterial), textures = textureBindings(compiled.program.reflection, uniforms, object);
    const topology = topologyOf(object, depthMaterial), raster = support.raster(depthMaterial, {side: depthMaterial.side, topology});
    // rows:'gl' mirrors clip Y: GL's counter-clockwise front faces are clockwise here.
    const glRaster = {...raster, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw', blend: null, writeMask: 0};
    const key = recordKey(gpu, geometry, glRaster, textures) + '\u0001' + topology;
    let entry = recordsByProgram.get(compiled.key)?.get(key);
    if (entry) {
      // Accepted snapshots can use distinct source descriptors for the same
      // immutable GPU image. Keep the physical binding cache, but validate
      // this use's uniforms against its own descriptor identities.
      entry.textures = textures; return entry;
    }
    const strip = stripFormat(object, topology);
    const options = {program: compiled.program, textures, raster: glRaster, topology, ...(strip ? {stripIndexFormat: strip} : {})};
    const record = await meshes.add(gpu, options);
    entry = {record, textures, gpu, options};
    storeRecord(compiled.key, key, entry);
    return entry;
  }

  /** Preparation: allocate maps as the next render would, and build every
   * caster program/pipeline it can reach (no callbacks, no frustum culling). */
  async function prepare(lights, scene, camera, settings, renderer) {
    live();
    const type = normalizedType(settings);
    if (!runs(settings) || lights.length === 0) return;
    const typeChanged = shadowState.previousType !== type;
    if (!settings.projectedShadows) shadowState.publishType(scene, type);
    for (const light of lights) {
      if (light.shadow === undefined || !updates(light)) continue;
      if (allocate(light, type, typeChanged) === false) continue;
      mapState(light.shadow.map);
    }
    shadowState.previousType = type;
    for (const light of lights) {
      if (light.shadow === undefined || !light.shadow.map || !updates(light)) continue;
      const pending = [];
      casters(scene, camera, light, type, null, (object, material) => pending.push([object, material]));
      // The shared depth/distance material is re-stated per caster (as each
      // render does) right before its record captures program and bindings.
      for (const [object, material] of pending) await recordFor(getDepthMaterial(object, material, light, type, renderer), object);
      if (light.isPointLight !== true && type === T.VSMShadowMap && isVSMTarget(light.shadow.map)) {
        const shadow = light.shadow, m = mapState(shadow.map);
        blurMaterials(shadow);
        setBlurUniforms(shadowMaterialVertical, shadow, shadow.map.depthTexture);
        await blurRecord(shadowMaterialVertical);
        setBlurUniforms(shadowMaterialHorizontal, shadow, mapPassOf(shadow, m).texture);
        await blurRecord(shadowMaterialHorizontal);
      }
    }
  }

  /** WebGLShadowMap.render for this frame: source-visible effects (shadow cameras,
   * matrices, modelViewMatrix, callbacks, needsUpdate flags) happen now; the
   * returned function submits the recorded depth passes (after texture uploads). */
  function render(lights, scene, camera, settings, renderer, {passState = null, countSource} = {}) {
    live();
    if (settings.enabled === false) return null;
    if (settings.autoUpdate === false && settings.needsUpdate === false) return null;
    if (lights.length === 0) return null;
    if (settings.type === T.PCFSoftShadowMap) {
      (T.warn ?? console.warn)('WebGLShadowMap: PCFSoftShadowMap has been removed. Using PCFShadowMap instead.');
      settings.type = T.PCFShadowMap;
    }
    const type = settings.type;
    if (shadowState.previousType !== type) fail('PREPARE', 'Shadow map type changed; call prepare()');
    // An onAfterShadow exception can abandon a recording before submit().
    // Only updates made during this render count for subsequent casters.
    updated.clear();
    meshes.begin(); blurMeshes.begin();
    const passes = [];
    for (const light of lights) {
      const shadow = light.shadow;
      if (shadow === undefined) { (T.warn ?? console.warn)('WebGLShadowMap:', light, 'has no shadow.'); continue; }
      if (!updates(light)) continue;
      if (type === T.VSMShadowMap && light.isPointLight && shadow.map === null) {
        (T.warn ?? console.warn)('WebGLShadowMap: VSM shadow maps are not supported for PointLights. Use PCF or BasicShadowMap instead.');
        continue;
      }
      if (shadow.map === null) fail('PREPARE', 'A new shadow light needs prepare()');
      allocate(light, type, false);
      const map = maps.get(shadow.map.depthTexture);
      if (!map || map.width !== shadow.map.width || map.height !== shadow.map.height) fail('PREPARE', 'Shadow map size changed; call prepare()');
      // Live hooks can observe the bound target. Queued projections already
      // registered that generation and may have disposed it before submission.
      const history = settings.projectedShadows ? null : renderer?._textureHistory;
      if (history?.textures?.webglInfo) history.projectTarget(shadow.map);
      const cube = shadow.map.isWebGLCubeRenderTarget === true;
      const faceCount = cube ? 6 : shadow.getViewportCount();
      if (light.isPointLight !== true && !settings.projectedShadows) shadow.updateMatrices(light, camera);
      for (let face = 0; face < faceCount; face++) {
        const shadowCamera = shadow.getCamera(face);
        if (light.isPointLight) shadowState.projectPointFace(light, face);
        let rect;
        if (cube) rect = [0, 0, map.width, map.height];
        else {
          const v = shadow.getViewport(face);
          viewport.set(viewportSize.x * v.x, viewportSize.y * v.y, viewportSize.x * v.z, viewportSize.y * v.w);
          rect = [viewport.x, viewport.y, viewport.z, viewport.w];
        }
        // r186 clears each cube face, and a 2D map once before its first viewport.
        const pass = {view: map.faces[cube ? face : 0], ...passClear(cube || face === 0, passState), rect, commands: []};
        const frustum = shadow.getFrustum(face);
        casters(scene, camera, light, type, frustum, (object, material, group) => {
          object.modelViewMatrix.multiplyMatrices(shadowCamera.matrixWorldInverse, object.matrixWorld);
          const depthMaterial = getDepthMaterial(object, material, light, type, renderer);
          const geometry = object.geometry;
          object.onBeforeShadow(renderer, object, camera, shadowCamera, geometry, depthMaterial, group);
          // renderBufferDirect(shadowCamera, null, geometry, depthMaterial, object, group)
          pass.commands.push(...draw(object, depthMaterial, group, shadowCamera, [map.width, map.height, rect[2], rect[3]], passState, countSource));
          object.onAfterShadow(renderer, object, camera, shadowCamera, geometry, depthMaterial, group);
        });
        passes.push(pass);
      }
      // do blur pass for VSM
      if (shadow.isPointLightShadow !== true && type === T.VSMShadowMap) {
        const m = map.vsm ?? fail('PREPARE', 'VSM shadow map needs prepare()');
        blurMaterials(shadow);
        const mapPass = mapPassOf(shadow, map);
        if (mapPass.width !== map.width || mapPass.height !== map.height) fail('PREPARE', 'VSM pass size changed; call prepare()');
        // vertical pass - read from native depth texture
        if (history?.textures?.webglInfo) {
          history.projectTarget(mapPass);
          renderer._passInstances.history.projectGeometry(fullScreenMesh.geometry);
        }
        setBlurUniforms(shadowMaterialVertical, shadow, shadow.map.depthTexture);
        fullScreenMesh.material = shadowMaterialVertical;
        passes.push({color: m.pass.createView(), view: m.passDepth.createView(), ...passClear(true, passState), rect: [0, 0, map.width, map.height],
          commands: [blurCommand(blurRecordSync(shadowMaterialVertical), shadowMaterialVertical, camera, map.width, map.height, passState)]});
        // horizontal pass
        setBlurUniforms(shadowMaterialHorizontal, shadow, mapPass.texture);
        fullScreenMesh.material = shadowMaterialHorizontal;
        passes.push({color: m.map.createView(), view: map.faces[0], ...passClear(true, passState), rect: [0, 0, map.width, map.height],
          commands: [blurCommand(blurRecordSync(shadowMaterialHorizontal), shadowMaterialHorizontal, camera, map.width, map.height, passState)]});
        // WebGLShadowMap draws the same full-screen triangle for each axis.
        countSource?.('triangles', null, 0, 3, 1, false, 2);
      }
      shadow.needsUpdate = false;
    }
    shadowState.previousType = type;
    settings.needsUpdate = false;
    const depthClearValue = reversedDepth() ? 0 : 1;
    return () => submit(passes, depthClearValue);
  }
  const updated = new Set();
  function batchRanges(object, source) {
    const size = object._multiDrawCount, starts = object._multiDrawStarts, counts = object._multiDrawCounts;
    const index = source.index, extent = index?.count ?? source.attributes.position?.count;
    const stride = index ? index.array?.BYTES_PER_ELEMENT : 1;
    if (!(starts instanceof Int32Array) || !(counts instanceof Int32Array) ||
        !Number.isSafeInteger(size) || size < 0 || size > maxDraws || size > starts.length || size > counts.length ||
        !Number.isSafeInteger(extent) || extent < 0 || ![1, 2, 4].includes(stride))
      fail('BATCH', 'Shadow batches require bounded source draw arrays and vertex/index storage');
    const ranges = [];
    for (let id = 0; id < size; id++) {
      const first = starts[id] / stride, count = counts[id];
      if (!Number.isSafeInteger(first) || first < 0 || count < 0 || first + count > extent)
        fail('BATCH', 'Shadow batch subdraws must fit their source geometry');
      ranges.push({id, first, count});
    }
    return ranges;
  }
  function draw(object, depthMaterial, group, shadowCamera, targetSize, passState, countSource) {
    const {entry, geometry, uniforms} = recordForSync(depthMaterial, object);
    const record = passRecord(entry, depthMaterial, meshes, passState, false);
    const reflection = record.reflection;
    updateObject(object);
    const clip = support.clippingState(clipping(), depthMaterial, shadowCamera, {shadows: true});
    const g = object.geometry;
    const batch = object.isBatchedMesh === true;
    const rangeFactor = depthMaterial.wireframe === true ? 2 : 1;
    const source = sourceOf(object, depthMaterial.wireframe === true);
    const ranges = batch ? batchRanges(object, source) : [{first: (group?.start ?? 0) * rangeFactor,
      count: group && group.count !== Infinity ? group.count * rangeFactor : 0xffffffff}];
    // WebGLShadowMap calls renderBufferDirect directly: material.onBeforeRender
    // is not part of this lifecycle. onBeforeShadow has already selected the
    // batch for this face; later faces must not replace its uploaded texels.
    const encodeBatch = batch ? captureBatch?.(object) : null;
    if (batch && typeof encodeBatch !== 'function') fail('BATCH', 'Shadow batches require captured texture history');
    // Culling, hooks and BatchedMesh select the actual ranges per face.
    // Reserve their slices now, before staging or encoding any of this caster.
    meshes.reserveAdditional(ranges.length);
    const instanceCount = object.isInstancedMesh ? object.count : g.isInstancedBufferGeometry ? g.instanceCount : 1;
    const commands = [];
    for (const {id, first, count} of ranges) {
      const bytes = new Uint8Array(reflection.uniformBufferSize);
      const values = {...(support.bindsClippingPlanes(depthMaterial) ? {clippingPlanes: clip.planes} : {}), ...(batch ? {_gl_DrawID: id} : {})};
      const current = support.pack(reflection, uniforms, object, shadowCamera, bytes, {values, targetSize, textureBindings: entry.textures});
      if (current.some((t, k) => (t ?? null) !== entry.textures[k].texture)) fail('PREPARE', 'Shadow caster textures changed; call prepare()');
      const command = {};
      meshes.stage(record, {programUniforms: bytes, first, count, programRangeCaptured: batch,
        ...(batch && group ? {programRangeGroup: {start: group.start * rangeFactor, count: group.count * rangeFactor}} : {}),
        frontFaceCW: object.isMesh === true && object.matrixWorld.determinant() < 0, instanceCount}, command);
      countSource?.(entry.options.topology, geometry, first, count, instanceCount, batch);
      if (batch && commands.length === 0) command.encodeBatch = encodeBatch;
      commands.push(command);
    }
    return commands;
  }
  function recordForSync(depthMaterial, object) {
    // The source program/bindings must be prepared. Private pass masks may add
    // only a finite color/depth raster variant of that prepared registration.
    const compiled = compile(depthMaterial, object);
    const source = sourceOf(object, depthMaterial.wireframe === true), gpu = geometries.get(source)?.get(compiled.attributesKey);
    if (!gpu) fail('PREPARE', 'A shadow caster geometry needs prepare()');
    // Same state as preparation: current residency before its layout signature.
    if (!updated.has(gpu)) { gpu.update({maxAdditionalBytes: maxGeometryBytes}); updated.add(gpu); }
    const geometry = support.geometrySnapshot(gpu, device);
    const uniforms = refresh(depthMaterial), textures = textureBindings(compiled.program.reflection, uniforms, object);
    const topology = topologyOf(object, depthMaterial), raster = support.raster(depthMaterial, {side: depthMaterial.side, topology});
    const glRaster = {...raster, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw', blend: null, writeMask: 0};
    const key = recordKey(gpu, geometry, glRaster, textures) + '\u0001' + topology;
    const entry = recordsByProgram.get(compiled.key)?.get(key);
    if (!entry) fail('PREPARE', 'A shadow caster program or binding changed; call prepare()');
    entry.textures = textures;
    return {entry, geometry, uniforms};
  }
  function submit(passes, depthClearValue) {
    if (!passes.length) return;
    meshes.write(); blurMeshes.write();
    const encoder = device.createCommandEncoder({label});
    for (const pass of passes) {
      let p = null, previous = null, first = true, emitted = false;
      const begin = () => {
        previous = null;
        // Replay copies cannot occur inside a render pass. A resumed face
        // loads its earlier depth/color instead of clearing those draws away.
        const colorAttachments = pass.color ? [{view: pass.color, clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: first ? pass.loadOp : 'load', storeOp: 'store'}] : [];
        const next = encoder.beginRenderPass({label, colorAttachments,
          depthStencilAttachment: {view: pass.view, depthClearValue, depthLoadOp: first ? pass.depthLoadOp : 'load', depthStoreOp: 'store'}});
        first = false; emitted = true;
        // rows:'gl': WebGPU row index equals GL's bottom-up window y.
        const [x, y, w, h] = pass.rect; next.setViewport(x, y, w, h, 0, 1);
        return next;
      };
      for (const c of pass.commands) {
        if (c.encodeBatch) { if (p) { p.end(); p = null; } c.encodeBatch(encoder); }
        if (!c.count || !c.instanceCount) continue;
        p ??= begin();
        encodeAnimationProgramDraw(p, c, previous);
        previous = c;
      }
      if (p) p.end();
      else if (!emitted) begin().end(); // Empty faces still perform their source clear.
    }
    device.queue.submit([encoder.finish()]);
  }
  return Object.freeze({
    prepare, render,
    async whenIdle() { await Promise.all([meshes.whenIdle(), blurMeshes.whenIdle()]); },
    /** Receiver binding of a shadow map's depth texture, or undefined. */
    binding: texture => shadowState.binding(texture),
    scanTextures,
    dispose() {
      disposed = true;
      if (ownsShadowState) shadowState.dispose();
      for (const gpu of blurGeometries.values()) gpu.dispose();
      blurGeometries.clear(); blurMeshes.dispose();
      for (const byKey of geometries.values()) for (const gpu of byKey.values()) gpu.dispose();
      geometries.clear(); recordsByProgram.clear(); meshes.dispose();
    },
  });
}
