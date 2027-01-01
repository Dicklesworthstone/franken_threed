/** r186 PMREM environments for ShaderLib programs on the new WebGPU backend.
 *
 * Route: the application's own r186 `PMREMGenerator` (retained JavaScript, MIT,
 * three.js authors) runs unchanged against a recording host that implements the
 * renderer calls it makes (setRenderTarget / render / autoClear / xr). Each
 * recorded draw is one of PMREMGenerator's ShaderMaterials (CubemapToCubeUV,
 * EquirectToCubeUV, PMREMGGXConvolution) assembled as r186 WebGLProgram does
 * (three_program.mjs), compiled by essl_wgsl.mjs with `rows: 'gl'` so render
 * targets hold GL's bottom-up rows and the receiving `textureCubeUV` code
 * samples them with GL's uv convention, then replayed in recording order as one
 * WebGPU command buffer: one render pass per draw, the target's viewport and
 * scissor, `load` of everything outside them, a per-draw uniform slice (the
 * GGX passes reuse one material with different values), and the ping-pong /
 * cube-UV textures as rgba16float (HalfFloatType RGBA targets).
 *
 * Cache semantics follow r186 WebGLEnvironments.getPMREM: one cube-UV target per
 * source texture, generated once the source is complete (cube: six images;
 * equirect: image height > 0). Render-target sources regenerate into that same
 * atlas when pmremVersion changes; ordinary texture edits keep their first
 * bake. GPU source bindings stay leased through preparation and submission.
 * No performance claim.
 */
import {threeProgramSources, threeProgramRaster, packThreeProgramUniforms, createThreeProgramSupport} from './three_program.mjs';
import {compileEsslProgram} from './essl_wgsl.mjs';
import {createGpuProgramGeometry, programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {animationDfgHalves} from './animation_dfg.mjs';
import {scopedGpuOperation, subscribeGpuDeviceLoss, waitForGpuWork} from './gpu_device_loss.mjs';

export class ThreeProgramPMREMError extends Error {
  constructor(code, message) { super(`THREE_PMREM_${code}: ${message}`); this.name = 'ThreeProgramPMREMError'; this.code = 'THREE_PMREM_' + code; }
}
const fail = (code, message) => { throw new ThreeProgramPMREMError(code, message); };
const VERTEX = 1, FRAGMENT = 2, ALIGN = 256;

/** WebGLEnvironments source classification: 'pmrem' (equirect/cube needing
 * conversion), 'direct' (already a cube-UV or other texture, used as is). */
export function pmremSourceKind(T, texture) {
  const m = texture?.mapping;
  if (m === T.EquirectangularReflectionMapping || m === T.EquirectangularRefractionMapping) return 'equirect';
  if (m === T.CubeReflectionMapping || m === T.CubeRefractionMapping) return 'cube';
  return 'direct';
}
/** r186 readiness: equirect image height > 0; cube: all six faces assigned. */
export function pmremSourceComplete(T, texture) {
  const kind = pmremSourceKind(T, texture), image = texture.image;
  if (kind === 'equirect') return !!image && image.height > 0;
  if (kind === 'cube') { let n = 0; for (let i = 0; i < 6; i++) if (image?.[i] !== undefined) n++; return n === 6; }
  return true;
}

/** r186 WebGLEnvironments.getCube readiness for equirect sources: image height > 0. */
export function cubeSourceComplete(T, texture) { return pmremSourceKind(T, texture) === 'equirect' && !!texture.image && texture.image.height > 0; }

/** bindingOf(texture) -> {view, sampler} for a source texture (the scene's texture owner). */
export function createThreeProgramPMREM({three: T, device, bindingOf, recorded, label = 'f3d-pmrem'}) {
  const host = createHost();
  const generator = new T.PMREMGenerator(host);
  const done = new Map(), outputs = new Map(), targets = new Map(), programs = new Map(), retired = [], cubes = new Map(), scenes = new Map();
  let failure, stop, constant = null, mipper = null, capture = null, dfg = null, captureRoot = null;
  const residencies = new Map(), scenePipelines = new Map(), frustum = new T.Frustum(), projScreen = new T.Matrix4(), zVector = new T.Vector3();
  const stopped = new Promise(resolve => { stop = resolve; });
  const lost = info => dispose(new ThreeProgramPMREMError('DEVICE_LOST', info?.message ?? 'device lost'));
  const deviceLoss = device?.lost;
  const unsubscribe = deviceLoss?.then && subscribeGpuDeviceLoss(deviceLoss, lost, lost);
  const live = () => { if (failure) throw failure; };
  const gpuError = error => fail('GPU', error.message);
  const wait = work => waitForGpuWork(work, stopped);

  function dispose(reason) {
    if (failure) return;
    failure = reason ?? new ThreeProgramPMREMError('DISPOSED', 'PMREM owner is disposed');
    unsubscribe?.();
    stop(failure);
    for (const map of [done, cubes, scenes]) {
      for (const entry of map.values()) entry.unlink?.();
      map.clear();
    }
    for (const t of targets.values()) { t.texture.destroy(); t.depth?.destroy(); }
    for (const byKey of residencies.values()) for (const gpu of byKey.values()) gpu.dispose();
    residencies.clear(); dfg?.texture.destroy(); dfg = null;
    targets.clear(); outputs.clear(); constant?.destroy(); constant = null;
    retired.length = 0; programs.clear(); scenePipelines.clear(); samplerCache.clear(); mipper?.clear();
    generator.dispose(); capture?.dispose(); capture = null;
  }

  /** The renderer calls PMREMGenerator and CubeCamera make, recorded in order. */
  function createHost() {
    let target = null, face = 0, recording = null, firstDraw;
    return {
      isWebGLRenderer: true, coordinateSystem: T.WebGLCoordinateSystem,
      autoClear: true, toneMapping: T.NoToneMapping, xr: {enabled: false},
      state: {buffers: {depth: {getReversed: () => false}}},
      getRenderTarget: () => target, getActiveCubeFace: () => face, getActiveMipmapLevel: () => 0,
      setRenderTarget(t, activeCubeFace = 0, activeMipmapLevel = 0) {
        if (activeMipmapLevel !== 0) fail('STATE', 'Rendering into a target mip level is not admitted yet');
        target = t; face = activeCubeFace;
      },
      getClearColor: color => color.setRGB(0, 0, 0), clear() {}, compile() {},
      render(scene, camera) {
        if (!recording) fail('STATE', 'Offscreen draws outside a generation');
        if (!target) fail('STATE', 'Offscreen draws need a render target');
        // A scene capture's own root may be any Object3D (fromScene(sky)).
        if (scene?.isScene || (captureRoot !== null && scene === captureRoot)) { for (const d of renderScene(target, face, scene, camera, this.autoClear)) recording.push(d); return; }
        if (!scene?.isMesh) fail('STATE', 'Only meshes and scenes render offscreen');
        // WebGLRenderer.render: world matrices, then the object's view matrices.
        if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
        if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
        scene.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, scene.matrixWorld);
        scene.normalMatrix.getNormalMatrix(scene.modelViewMatrix);
        recording.push(record(target, face, scene, camera, this.autoClear));
        if (recording.length === 1) firstDraw?.();
      },
      begin(accept) { recording = []; firstDraw = accept; },
      end() { const r = recording; recording = null; firstDraw = null; return r; },
    };
  }
  function program(material, mesh) {
    // Render targets: no tone mapping, linear output (WebGLRenderer.getProgram).
    const sources = threeProgramSources(T, material, mesh, {toneMapping: T.NoToneMapping, outputColorSpace: T.LinearSRGBColorSpace});
    let entry = programs.get(sources.key);
    if (!entry) {
      const compiled = compileEsslProgram(sources.vertex, sources.fragment, {rows: 'gl'});
      entry = {compiled, pipeline: null};
      programs.set(sources.key, entry);
    }
    return entry;
  }
  /** Snapshot one draw at its source call: values, target rectangle, textures. */
  function record(target, face, mesh, camera, autoClear) {
    const material = mesh.material, entry = program(material, mesh), {reflection} = entry.compiled;
    const bytes = new Uint8Array(reflection.uniformBufferSize);
    const textures = packThreeProgramUniforms(T, reflection, material.uniforms, mesh, camera, bytes);
    const v = target.viewport, s = target.scissorTest ? target.scissor : target.viewport;
    // Source sampler state at the draw (fromEquirectangularTexture lowers
    // minFilter for the conversion and restores it afterwards).
    const samplers = textures.map(t => t ? samplerState(t) : null);
    // autoClear clears the target (a scissored clear only touches the drawn rectangle).
    return {target, face, entry, bytes, textures, samplers, geometry: mesh.geometry, raster: threeProgramRaster(T, material),
      viewport: [v.x, v.y, v.z, v.w], scissor: [s.x, s.y, s.z, s.w], clear: autoClear && !target.scissorTest};
  }
  /** WebGLRenderer.render(scene, camera) into an offscreen target for PMREM
   * scene captures (PMREMGenerator.fromScene): world matrices, projectObject
   * (visibility, layers, frustum culling), painter-sorted opaque then
   * back-to-front transparent lists, WebGLLights setup/setupView for this
   * camera, each draw the material's ShaderLib program (linear output, no tone
   * mapping) with uniforms refreshed and packed at the draw. Explicit errors:
   * shadows, textured backgrounds, environments, overrides, lines/points,
   * custom render hooks, transmission. */
  function renderScene(target, face, scene, camera, autoClear) {
    capture ??= createThreeProgramSupport({three: T, state: () => ({toneMapping: T.NoToneMapping, toneMappingExposure: 1,
      outputColorSpace: T.LinearSRGBColorSpace, pixelRatio: 1, height: target.height})});
    if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
    if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
    // WebGLRenderer.render takes any Object3D root; only a Scene has a background,
    // environment, override material, fog and scene-level render hooks.
    const isScene = scene.isScene === true;
    if (isScene && scene.background !== null && !scene.background?.isColor) fail('CAPTURE', 'Captured scenes with texture backgrounds are not admitted yet');
    if (isScene && (scene.environment !== null || scene.overrideMaterial !== null)) fail('CAPTURE', 'Captured scenes with environments or override materials are not admitted yet');
    if (isScene && scene.onBeforeRender !== T.Object3D.prototype.onBeforeRender) fail('CAPTURE', 'Scene render hooks need their original renderer');
    projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    frustum.setFromProjectionMatrix(projScreen, camera.coordinateSystem, camera.reversedDepth);
    const lights = [], opaque = [], transparent = [];
    const walk = (object, groupOrder) => {
      if (object.visible === false) return;
      if (object.layers.test(camera.layers)) {
        if (object.isGroup) groupOrder = object.renderOrder;
        else if (object.isLight) { if (object.castShadow) fail('CAPTURE', 'Shadow-casting lights in captured scenes are not admitted yet'); lights.push(object); }
        else if (object.isLine || object.isPoints || object.isSprite) fail('CAPTURE', `${object.type} in captured scenes is not admitted yet`);
        else if (object.isMesh && (!object.frustumCulled || object.intersectsFrustum(frustum))) {
          if (object.onBeforeRender !== T.Object3D.prototype.onBeforeRender) fail('CAPTURE', 'Object render hooks need their original renderer');
          const bounds = object.boundingSphere !== undefined ? object : object.geometry;
          if (bounds.boundingSphere === null) bounds.computeBoundingSphere();
          const z = zVector.copy(bounds.boundingSphere.center).applyMatrix4(object.matrixWorld).applyMatrix4(projScreen).z;
          const push = (material, group) => { if (material?.visible) (material.transparent ? transparent : opaque).push({object, material, group, groupOrder, z}); };
          if (Array.isArray(object.material)) for (const group of object.geometry.groups) push(object.material[group.materialIndex], group);
          else push(object.material, null);
        }
      }
      for (const child of object.children) walk(child, groupOrder);
    };
    walk(scene, 0);
    const order = (a, b) => a.groupOrder - b.groupOrder || a.object.renderOrder - b.object.renderOrder;
    opaque.sort((a, b) => order(a, b) || a.material.id - b.material.id || a.z - b.z || a.object.id - b.object.id);
    transparent.sort((a, b) => order(a, b) || b.z - a.z || a.object.id - b.object.id);
    capture.setLights(lights); capture.setLightsView(camera);
    const out = [];
    let first = autoClear;
    for (const item of [...opaque, ...transparent]) {
      const m = item.material, object = item.object;
      if (m.transmission > 0) fail('CAPTURE', 'Transmission in captured scenes is not admitted yet');
      object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
      object.normalMatrix.getNormalMatrix(object.modelViewMatrix);
      const sides = m.transparent && m.side === T.DoubleSide && !m.forceSinglePass ? [T.BackSide, T.FrontSide] : [m.side];
      for (const side of sides) {
        const compiled = capture.compile(m, object, {fog: scene.fog, side, renderTarget: true});
        const uniforms = capture.refresh(m, {fog: scene.fog});
        const {reflection} = compiled.program, bytes = new Uint8Array(reflection.uniformBufferSize);
        const textures = capture.pack(reflection, uniforms, object, camera, bytes, {material: m});
        const g = object.geometry, start = item.group ? item.group.start : 0, count = item.group ? item.group.count : Infinity;
        out.push({kind: 'scene', target, face, compiled, object, bytes, textures, samplers: textures.map(t => t ? samplerState(t) : null),
          raster: capture.raster(m, {side, frontFaceCW: object.matrixWorld.determinant() < 0}), start, count,
          instanceCount: object.isInstancedMesh ? object.count : g.isInstancedBufferGeometry ? g.instanceCount : 1,
          viewport: [target.viewport.x, target.viewport.y, target.viewport.z, target.viewport.w],
          scissor: target.scissorTest ? [target.scissor.x, target.scissor.y, target.scissor.z, target.scissor.w] : [target.viewport.x, target.viewport.y, target.viewport.z, target.viewport.w],
          clear: first && !target.scissorTest});
        first = false;
      }
    }
    return out;
  }
  /** The attribute source a program reads (InstancedMesh adds its instance streams). */
  const sourceViews = new WeakMap();
  function sourceOf(object) {
    if (!object.isInstancedMesh) return object.geometry;
    let view = sourceViews.get(object);
    if (!view || view.geometry !== object.geometry) {
      const g = object.geometry;
      view = {geometry: g, attributes: {...g.attributes, instanceMatrix: object.instanceMatrix, ...(object.instanceColor ? {instanceColor: object.instanceColor} : {})},
        get index() { return g.index; }, get drawRange() { return g.drawRange; }, morphAttributes: g.morphAttributes, isInstancedBufferGeometry: false};
      sourceViews.set(object, view);
    }
    return view;
  }
  function residencyFor(object, compiled) {
    const source = sourceOf(object);
    let byKey = residencies.get(source);
    if (!byKey) residencies.set(source, byKey = new Map());
    let gpu = byKey.get(compiled.attributesKey);
    if (!gpu) byKey.set(compiled.attributesKey, gpu = createGpuProgramGeometry(device, source, compiled.program.reflection.attributes, {label: `${label}/capture`}));
    else gpu.update();
    return gpu;
  }
  /** Internal textures of captured programs (the DFG LUT) bind their own copy. */
  function createDfg(sampler) {
    const texture = device.createTexture({label: `${label}/dfg`, size: [16, 16, 1], format: 'rg16float', usage: 4 | 2});
    try {
      device.queue.writeTexture({texture}, animationDfgHalves(), {bytesPerRow: 16 * 4}, [16, 16, 1]);
      return {texture, view: texture.createView(), sampler};
    } catch (error) { texture.destroy(); throw error; }
  }
  const FILTER = () => new Map([[T.NearestFilter, ['nearest', null]], [T.NearestMipmapNearestFilter, ['nearest', 'nearest']], [T.NearestMipmapLinearFilter, ['nearest', 'linear']],
    [T.LinearFilter, ['linear', null]], [T.LinearMipmapNearestFilter, ['linear', 'nearest']], [T.LinearMipmapLinearFilter, ['linear', 'linear']]]);
  const WRAP = () => new Map([[T.RepeatWrapping, 'repeat'], [T.ClampToEdgeWrapping, 'clamp-to-edge'], [T.MirroredRepeatWrapping, 'mirror-repeat']]);
  const samplerCache = new Map();
  /** WebGLTextures sampler parameters for a texture's current fields. */
  function samplerState(t) {
    const filters = FILTER(), wraps = WRAP(), [mag] = filters.get(t.magFilter) ?? ['linear'], [min, mip] = filters.get(t.minFilter) ?? ['linear', 'linear'];
    return {magFilter: mag, minFilter: min, mipmapFilter: mip ?? 'nearest', addressModeU: wraps.get(t.wrapS) ?? 'clamp-to-edge', addressModeV: wraps.get(t.wrapT) ?? 'clamp-to-edge',
      addressModeW: 'clamp-to-edge', ...(mip ? {} : {lodMaxClamp: 0})};
  }
  /** WebGLTextures render-target storage: RGBA of the texture's type; 8-bit sRGB
   * targets are sRGB-encoded storage (SRGB8_ALPHA8); cube targets keep 6 layers. */
  function targetFormat(texture) {
    if (texture.format !== T.RGBAFormat) fail('FORMAT', 'Expected RGBA offscreen targets');
    if (texture.type === T.HalfFloatType) return 'rgba16float';
    if (texture.type === T.FloatType) return 'rgba32float';
    if (texture.type === T.UnsignedByteType) return T.ColorManagement.getTransfer(texture.colorSpace) === T.SRGBTransfer ? 'rgba8unorm-srgb' : 'rgba8unorm';
    fail('FORMAT', 'Unsupported offscreen target type');
  }
  function targetTexture(target, allocated = targets) {
    let t = allocated.get(target) ?? targets.get(target);
    if (!t) {
      const cube = target.isWebGLCubeRenderTarget === true, format = targetFormat(target.texture), tex = target.texture;
      const mips = tex.generateMipmaps && tex.minFilter !== T.NearestFilter && tex.minFilter !== T.LinearFilter ? Math.floor(Math.log2(Math.max(target.width, target.height))) + 1 : 1;
      if (format === 'rgba32float' && !device.features?.has?.('float32-filterable') && tex.minFilter !== T.NearestFilter) fail('FORMAT', 'Linear float32 targets need float32-filterable');
      const texture = device.createTexture({label: `${label}/${tex.name}`, size: [target.width, target.height, cube ? 6 : 1], format, mipLevelCount: mips, usage: 16 | 4});
      const layers = cube ? 6 : 1;
      let depth = null;
      try {
        if (target.depthBuffer === true) depth = device.createTexture({label: `${label}/${tex.name}-depth`, size: [target.width, target.height, layers], format: 'depth24plus', usage: 16});
        t = {texture, format, cube, mips, view: texture.createView({dimension: cube ? 'cube' : '2d'}),
          faces: Array.from({length: layers}, (_, f) => texture.createView({dimension: '2d', baseArrayLayer: f, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1})),
          depth, depthReady: new Array(layers).fill(false),
          depthFaces: depth ? Array.from({length: layers}, (_, f) => depth.createView({dimension: '2d', baseArrayLayer: f, arrayLayerCount: 1})) : null};
        allocated.set(target, t);
      } catch (error) { texture.destroy(); depth?.destroy(); throw error; }
    }
    return t;
  }
  const linearFilter = {magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'};
  function pipelineOf(entry, raster, geometry, format, depth, stages) {
    const pipelines = stages(entry.pipelines ??= new Map());
    const key = format + '|' + depth + '|' + JSON.stringify(raster);
    const cached = pipelines.get(key);
    const attributeSet = entry.compiled.reflection.attributes.map(a => !!geometry.attributes[a.name]).join();
    if (cached) {
      if (cached.attributeSet !== attributeSet) fail('FORMAT', 'PMREM geometry attributes changed');
      return cached;
    }
    const {reflection} = entry.compiled;
    const uniformLayout = device.createBindGroupLayout({label, entries: [{binding: 0, visibility: VERTEX | FRAGMENT, buffer: {type: 'uniform'}}]});
    const textureLayout = device.createBindGroupLayout({label, entries: reflection.textures.flatMap(t => [
      {binding: t.textureBinding, visibility: VERTEX | FRAGMENT, texture: {sampleType: 'float', viewDimension: t.dimension}},
      {binding: t.samplerBinding, visibility: VERTEX | FRAGMENT, sampler: {type: 'filtering'}}])});
    // Locations the geometry lacks read GL's constant default attribute (0, 0, 0, 1).
    const buffers = reflection.attributes.map(a => geometry.attributes[a.name]
      ? {arrayStride: a.components * 4, stepMode: 'vertex', attributes: [{shaderLocation: a.location, offset: 0, format: a.components === 1 ? 'float32' : `float32x${a.components}`}]}
      : {arrayStride: 0, stepMode: 'vertex', attributes: [{shaderLocation: a.location, offset: 0, format: 'float32x4'}]});
    const pipeline = device.createRenderPipelineAsync({label, layout: device.createPipelineLayout({label, bindGroupLayouts: [uniformLayout, textureLayout]}),
      vertex: {module: device.createShaderModule({label: `${label}/vertex`, code: entry.compiled.vertex}), entryPoint: 'f3d_vertex', buffers},
      fragment: {module: device.createShaderModule({label: `${label}/fragment`, code: entry.compiled.fragment}), entryPoint: 'f3d_fragment',
        targets: [{format, ...(raster.blend ? {blend: raster.blend} : {}), writeMask: raster.writeMask}]},
      // rows:'gl' mirrors clip Y, so GL's counter-clockwise front faces are clockwise here.
      primitive: {topology: 'triangle-list', cullMode: raster.cullMode, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw'},
      ...(depth ? {depthStencil: {format: depth, depthWriteEnabled: raster.depthWriteEnabled, depthCompare: raster.depthCompare}} : {})});
    const built = {pipeline, uniformLayout, textureLayout, attributeSet};
    pipelines.set(key, built);
    return built;
  }
  function vertexBuffers(geometry, attributes, owned, constantBuffer) {
    return attributes.map(a => {
      const source = geometry.attributes[a.name];
      if (!source) return constantBuffer();
      if (!(source.array instanceof Float32Array) || source.itemSize !== a.components || source.isInterleavedBufferAttribute) fail('FORMAT', 'Expected PMREM float attributes');
      const b = device.createBuffer({label: `${label}/${a.name}`, size: Math.max(4, source.array.byteLength), usage: 32 | 8});
      owned.push(b);
      device.queue.writeBuffer(b, 0, source.array);
      return b;
    });
  }
  /** Replay recorded draws in order as one command buffer, then generate the
   * mips of targets that ask for them (WebGL generateMipmap; box-filtered).
   * Targets with a depth buffer get a depth24plus attachment per layer, cleared
   * to 1.0 on first use (WebGL initializes depth attachments) or by autoClear. */
  async function execute(draws, read, outputFilter = linearFilter) {
    const owned = [], borrowed = [], external = new Map();
    const checks = [], pending = new Map(), allocated = new Map();
    let retiring = false, newConstant, newDfg;
    const constantBuffer = () => constant ?? (newConstant ??= createConstant());
    const release = () => {
      for (const b of owned) b.destroy();
      for (const lease of borrowed) lease.release?.();
    };
    const issue = operation => {
      live();
      const scoped = scopedGpuOperation(device, operation, gpuError);
      checks.push(...scoped.checks);
      return scoped.value;
    };
    // Repeated faces share a pipeline within this batch. Keep unfinished
    // variants private until both compilation and the device reports succeed.
    function stages(cache) {
      if (pending.has(cache)) return pending.get(cache);
      const entries = new Map();
      const stage = {
        entries,
        get: key => entries.get(key) ?? cache.get(key),
        set(key, built) {
          entries.set(key, built);
          if (built.pipeline?.then) checks.push(built.pipeline.then(p => { built.pipeline = p; }));
        },
      };
      pending.set(cache, stage);
      return stage;
    }
    try {
      const stride = draws.reduce((m, d) => Math.max(m, Math.ceil(d.bytes.byteLength / ALIGN) * ALIGN), ALIGN);
      const staged = new Uint8Array(stride * draws.length);
      draws.forEach((d, i) => staged.set(d.bytes, i * stride));
      const prepared = [], byTexture = new Map(draws.map(d => [d.target.texture, d.target]));
      // The source filter was captured at each draw. Create the native
      // samplers here so a failed bake cannot leave an invalid one cached.
      const samplers = stages(samplerCache);
      function samplerFor(state) {
        if (!state) return null;
        const key = JSON.stringify(state);
        let value = samplers.get(key);
        if (!value) samplers.set(key, value = device.createSampler({label, ...state}));
        return value;
      }
      let outputSampler;
      const uniforms = issue(() => {
        for (const draw of draws) draw.samplers = draw.samplers.map(samplerFor);
        outputSampler = samplerFor(outputFilter);
        const buffer = device.createBuffer({label: `${label}/uniforms`, size: staged.byteLength, usage: 64 | 8});
        owned.push(buffer);
        device.queue.writeBuffer(buffer, 0, staged);
        for (const target of byTexture.values()) targetTexture(target, allocated);
        return buffer;
      });
      const views = d => d.textures.map((t, k) => {
        if (!t) fail('TEXTURE', 'Offscreen pass without its input texture');
        const rt = byTexture.get(t);
        if (rt) return {view: targetTexture(rt, allocated).view, sampler: outputSampler, sampleType: 'float'};
        if (t.isDataTexture && t.name === 'DFG_LUT') {
          const internal = dfg ?? (newDfg ??= issue(() => createDfg(outputSampler)));
          return {view: internal.view, sampler: internal.sampler, sampleType: 'float'};
        }
        let b = external.get(t);
        if (!b) {
          b = read(t);
          if (!b?.view || !b.sampler) fail('TEXTURE', 'Offscreen source texture has no binding');
          // Public render targets can resize/dispose while a pipeline compiles.
          // Keep the accepted native generation alive and validate it again at
          // submission; never refresh individual draws to different storage.
          borrowed.push({binding: b, release: b.retain?.()});
          external.set(t, b);
        }
        const reflection = d.kind === 'scene' ? d.compiled.program.reflection : d.entry.compiled.reflection;
        const layeredCube = reflection.textures[k].viewDimension === '2d-array' && reflection.textures[k].dimension === 'cube';
        if (layeredCube && !b.cubeArrayView && b.viewDimension !== '2d-array') fail('TEXTURE', 'Integer cube input needs a layered view of its acknowledged image');
        return {view: layeredCube ? b.cubeArrayView ?? b.view : b.view, sampler: d.samplers[k] ?? b.sampler, sampleType: b.sampleType ?? 'float'};
      });
      // Resolve source leases and geometry callbacks outside our scopes.
      const bindings = draws.map(views);
      const geometries = draws.map(d => d.kind === 'scene'
        ? programGeometrySnapshot(residencyFor(d.object, d.compiled), device) : null);
      issue(() => draws.forEach((d, i) => {
        const out = targetTexture(d.target, allocated), depth = out.depth ? 'depth24plus' : null;
        if (d.kind === 'scene') {
          const geometry = geometries[i], reflection = d.compiled.program.reflection;
          const bound = bindings[i];
          const built = scenePipeline(d.compiled, geometry, d.raster, bound, out.format, depth, stages);
          const range = geometry.drawRange, extent = geometry.indexBuffer ? geometry.indexCount : geometry.vertexCount;
          const first = Math.max(d.start, range.first), end = Math.min(d.start + d.count, range.first + range.count, extent);
          prepared.push({d, out, kind: 'scene', built, first, count: Math.max(0, end - first),
            instanceCount: geometry.instanced ? Math.min(d.instanceCount, geometry.instanceCapacity) : d.instanceCount,
            buffers: [...geometry.vertexBuffers, ...geometry.channels.missing.map(() => constantBuffer())], index: geometry.indexBuffer, indexFormat: geometry.indexFormat,
            uniformGroup: device.createBindGroup({label, layout: built.uniformLayout, entries: [{binding: 0, resource: {buffer: uniforms, offset: i * stride, size: reflection.uniformBufferSize}}]}),
            textureGroup: built.textureLayout ? device.createBindGroup({label, layout: built.textureLayout, entries: reflection.textures.flatMap((t, k) => [
              {binding: t.textureBinding, resource: bound[k].view}, {binding: t.samplerBinding, resource: bound[k].sampler}])}) : null});
          return;
        }
        const built = pipelineOf(d.entry, d.raster, d.geometry, out.format, depth, stages);
        const {uniformLayout, textureLayout} = built;
        const bound = bindings[i], reflection = d.entry.compiled.reflection;
        prepared.push({d, out, kind: 'mesh', built, buffers: vertexBuffers(d.geometry, reflection.attributes, owned, constantBuffer),
          uniformGroup: device.createBindGroup({label, layout: uniformLayout, entries: [{binding: 0, resource: {buffer: uniforms, offset: i * stride, size: reflection.uniformBufferSize}}]}),
          textureGroup: device.createBindGroup({label, layout: textureLayout, entries: reflection.textures.flatMap((t, k) => [
            {binding: t.textureBinding, resource: bound[k].view}, {binding: t.samplerBinding, resource: bound[k].sampler}])}),
          index: d.geometry.index, first: 0, count: d.geometry.index ? d.geometry.index.count : d.geometry.attributes.position.count, instanceCount: 1});
      }));
      await wait(Promise.all(checks));
      live();
      checks.length = 0;
      for (const {binding} of borrowed) binding.validate?.();
      issue(() => submit(prepared));
      // Owner disposal cancels publication, but submitted reads keep their
      // leases until the queue settles or the device itself is lost.
      const completion = Promise.resolve(device.queue.onSubmittedWorkDone());
      const acknowledged = deviceLoss?.then ? waitForGpuWork(completion, deviceLoss) : completion;
      acknowledged.then(release, error => {
        release();
        if (!failure) dispose(new ThreeProgramPMREMError('GPU', error?.message ?? 'queue completion failed'));
      });
      retiring = true;
      await wait(Promise.all(checks));
      live();
      for (const {binding} of borrowed) binding.validate?.();
      live();
      for (const [cache, {entries}] of pending) for (const [key, built] of entries) cache.set(key, built);
      for (const [target, out] of allocated) targets.set(target, out);
      allocated.clear();
      constant ??= newConstant;
      dfg ??= newDfg;
      return outputSampler;
    } finally {
      if (newConstant !== constant) newConstant?.destroy();
      if (newDfg !== dfg) newDfg?.texture.destroy();
      for (const out of allocated.values()) { out.texture.destroy(); out.depth?.destroy(); }
      if (!retiring) {
        // A synchronous failure may follow earlier async shader requests.
        Promise.all(checks).catch(() => {});
        release();
      }
    }
    function submit(prepared) {
      const encoder = device.createCommandEncoder({label});
      for (const p of prepared) {
        const [x, y, w, h] = p.d.viewport, [sx, sy, sw, sh] = p.d.scissor, layer = p.out.cube ? p.d.face : 0;
        const depthClear = p.out.depth && (p.d.clear || !p.out.depthReady[layer]);
        if (p.out.depth) p.out.depthReady[layer] = true;
        const pass = encoder.beginRenderPass({label, colorAttachments: [{view: p.out.faces[layer],
          loadOp: p.d.clear ? 'clear' : 'load', clearValue: [0, 0, 0, 0], storeOp: 'store'}],
          ...(p.out.depth ? {depthStencilAttachment: {view: p.out.depthFaces[layer], depthLoadOp: depthClear ? 'clear' : 'load', depthClearValue: 1, depthStoreOp: 'store'}} : {})});
        // rows:'gl': WebGPU row index equals GL's bottom-up window y, so GL rectangles apply unchanged.
        pass.setViewport(x, y, w, h, 0, 1);
        pass.setScissorRect(sx, sy, sw, sh);
        pass.setPipeline(p.built.pipeline);
        pass.setBindGroup(0, p.uniformGroup); if (p.textureGroup) pass.setBindGroup(1, p.textureGroup);
        p.buffers.forEach((b, k) => pass.setVertexBuffer(k, b));
        if (p.kind === 'scene') {
          if (p.count && p.instanceCount) {
            if (p.index) { pass.setIndexBuffer(p.index, p.indexFormat); pass.drawIndexed(p.count, p.instanceCount, p.first, 0, 0); }
            else pass.draw(p.count, p.instanceCount, p.first, 0);
          }
        } else if (p.index) {
          const array = p.index.array, u32 = array instanceof Uint32Array;
          const ib = device.createBuffer({label: `${label}/index`, size: Math.ceil(array.byteLength / 4) * 4, usage: 16 | 8});
          owned.push(ib);
          const data = u32 ? array : new Uint16Array(Math.ceil(array.length / 2) * 2);
          if (!u32) data.set(array);
          device.queue.writeBuffer(ib, 0, data, 0);
          pass.setIndexBuffer(ib, u32 ? 'uint32' : 'uint16'); pass.drawIndexed(p.count);
        } else pass.draw(p.count);
        pass.end();
      }
      for (const out of new Set(prepared.map(p => p.out))) {
        if (out.mips > 1) generateMips(encoder, out, stages(mipper ??= new Map()));
      }
      device.queue.submit([encoder.finish()]);
    }
  }
  function createConstant() {
    const b = device.createBuffer({label: `${label}/default-attribute`, size: 16, usage: 32 | 8});
    try { device.queue.writeBuffer(b, 0, new Float32Array([0, 0, 0, 1])); }
    catch (error) { b.destroy(); throw error; }
    return b;
  }
  /** Pipelines for captured-scene programs, keyed by everything they bake in. */
  function scenePipeline(compiled, geometry, raster, bound, format, depth, stages) {
    const {reflection} = compiled.program;
    const sampleTypeOf = (t, i) => t.sampleType === 'float' && bound[i].sampleType === 'unfilterable-float' ? 'unfilterable-float' : t.sampleType;
    const key = [compiled.key, geometry.signature, JSON.stringify(raster), format, depth, reflection.textures.map(sampleTypeOf).join()].join('\u0001');
    const pipelines = stages(scenePipelines);
    let built = pipelines.get(key);
    if (built) return built;
    const layouts = [...geometry.layouts, ...geometry.channels.missing.map(location => ({arrayStride: 0, stepMode: 'vertex', attributes: [{shaderLocation: location, offset: 0, format: 'float32x4'}]}))];
    const uniformLayout = device.createBindGroupLayout({label, entries: [{binding: 0, visibility: VERTEX | FRAGMENT, buffer: {type: 'uniform'}}]});
    const textureLayout = reflection.textures.length ? device.createBindGroupLayout({label, entries: reflection.textures.flatMap((t, i) => [
      {binding: t.textureBinding, visibility: VERTEX | FRAGMENT, texture: {sampleType: sampleTypeOf(t, i), viewDimension: t.viewDimension ?? t.dimension}},
      {binding: t.samplerBinding, visibility: VERTEX | FRAGMENT, sampler: {type: t.comparison ? 'comparison' : sampleTypeOf(t, i) === 'float' ? 'filtering' : 'non-filtering'}}])}) : null;
    const pipeline = device.createRenderPipelineAsync({label, layout: device.createPipelineLayout({label, bindGroupLayouts: textureLayout ? [uniformLayout, textureLayout] : [uniformLayout]}),
      vertex: {module: device.createShaderModule({label: `${label}/capture-vertex`, code: compiled.program.vertex}), entryPoint: 'f3d_vertex', buffers: layouts},
      fragment: {module: device.createShaderModule({label: `${label}/capture-fragment`, code: compiled.program.fragment}), entryPoint: 'f3d_fragment',
        targets: [{format, ...(raster.blend ? {blend: raster.blend} : {}), writeMask: raster.writeMask}]},
      // rows:'gl' mirrors clip Y: GL's front faces flip.
      primitive: {topology: 'triangle-list', cullMode: raster.cullMode, frontFace: raster.frontFace === 'ccw' ? 'cw' : 'ccw'},
      ...(depth ? {depthStencil: {format: depth, depthWriteEnabled: raster.depthWriteEnabled, depthCompare: raster.depthCompare,
        depthBias: raster.depthBias ?? 0, depthBiasSlopeScale: raster.depthBiasSlopeScale ?? 0}} : {})});
    built = {pipeline, uniformLayout, textureLayout};
    pipelines.set(key, built);
    return built;
  }
  function generateMips(encoder, out, pipelines) {
    let m = pipelines.get(out.format);
    if (!m) {
      const module = device.createShaderModule({label: `${label}/mips`, code: `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(xy.x, 1.0 - xy.y));
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return textureSampleLevel(src, smp, v.uv, 0.0); }`});
      const pipeline = device.createRenderPipeline({label, layout: 'auto', vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format: out.format}]}});
      m = {pipeline, sampler: device.createSampler({label, minFilter: 'linear', magFilter: 'linear'})};
      pipelines.set(out.format, m);
    }
    for (let layer = 0; layer < (out.cube ? 6 : 1); layer++) for (let level = 1; level < out.mips; level++) {
      const view = l => out.texture.createView({dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: l, mipLevelCount: 1});
      const group = device.createBindGroup({layout: m.pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: view(level - 1)}, {binding: 1, resource: m.sampler}]});
      const pass = encoder.beginRenderPass({label, colorAttachments: [{view: view(level), loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store'}]});
      pass.setPipeline(m.pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
    }
  }
  // A queued WebGL render can reach the material before a device exists.
  // Run the source helper now and keep its per-draw uniforms for submission.
  function recordTexture(source, destination) {
    live();
    const kind = pmremSourceKind(T, source);
    if (kind === 'direct') fail('SOURCE', 'Expected an equirectangular or cube environment');
    let target, draws;
    host.begin();
    try { target = kind === 'equirect' ? generator.fromEquirectangular(source, destination) : generator.fromCubemap(source, destination); }
    finally { draws = host.end(); }
    return {target, draws};
  }
  /** Run r186 PMREMGenerator for one complete source and execute its passes. */
  async function generate(source, read = bindingOf) {
    live();
    const packet = recorded?.(source, true);
    // Disposal can precede publication of the previous queued bake. Its
    // listener could not have seen that event. The new recording owns a
    // distinct output even though the public source identity is unchanged.
    const resident = done.get(source);
    if (packet && resident && packet.target !== resident.target) resident.release();
    const previous = done.get(source), version = source.pmremVersion;
    const versioned = source.isRenderTargetTexture && version !== (previous?.target.texture.pmremVersion ?? 0);
    const {target, draws} = packet || recordTexture(source, previous?.target);
    // execute resolves sampler descriptors to device-local objects. A second
    // scene may still need the same immutable source recording.
    const sampler = await execute(packet ? draws.map(draw => ({...draw})) : draws, read);
    live();
    target.texture.pmremVersion = version;
    const out = targetTexture(target);
    releaseTemporaryTargets(target);
    // WebGLEnvironments reuses its existing target for versioned GPU inputs.
    // Keeping the binding identity also avoids rebuilding receiver programs.
    const entry = previous ?? {target, binding: {view: out.view, sampler, sampleType: 'float'}};
    if (!previous) {
      done.set(source, entry); outputs.set(target.texture, entry);
      // r186 installs its source-disposal listener only in the initial image-
      // readiness branch. An initial versioned render-target bake skips it.
      if (!versioned) releaseWith(source, done, entry, packet?.lifetime);
    }
    return target.texture;
  }
  function releaseTemporaryTargets(target) {
    // Retired outputs can still be bound until prepare publishes. Only
    // collect() can release them, even if another bake has already run.
    const keep = new Set([target, generator._pingPongRenderTarget, ...retired]);
    for (const map of [done, cubes, scenes]) for (const entry of map.values()) keep.add(entry.target);
    for (const [rt, t] of targets) if (!keep.has(rt)) {
      t.texture.destroy(); t.depth?.destroy(); targets.delete(rt);
    }
  }
  function releaseWith(source, map, entry, lifetime) {
    const onDispose = () => {
      entry.unlink();
      if (map.get(source) !== entry) return;
      map.delete(source); outputs.delete(entry.target.texture);
      // Live meshes may still bind it until the next preparation publishes.
      retired.push(entry.target);
      entry.target.dispose();
    };
    entry.release = onDispose;
    if (lifetime) {
      // The recorder observes disposal even before the first GPU bake.
      entry.unlink = () => lifetime.releases.delete(onDispose);
      lifetime.releases.add(onDispose);
    } else {
      entry.unlink = () => source.removeEventListener('dispose', onDispose);
      source.addEventListener('dispose', onDispose);
    }
  }
  /** PMREMGenerator.fromScene for a renderer-route capture texture
   * (createPMREMGeneratorClass): the application's own generator renders the
   * captured scene through the host at this preparation boundary. */
  async function generateScene(texture, read = bindingOf) {
    live();
    const c = texture.f3dCapture;
    if (!c?.scene?.isObject3D) fail('SOURCE', 'Expected a PMREM scene capture');
    let target, draws;
    host.begin(); captureRoot = c.scene;
    try { target = generator.fromScene(c.scene, c.sigma, c.near, c.far, {size: c.size, position: c.position}); }
    finally { draws = host.end(); captureRoot = null; }
    const sampler = await execute(draws, read);
    live();
    const out = targetTexture(target);
    releaseTemporaryTargets(target);
    const entry = {target, binding: {view: out.view, sampler, sampleType: 'float'}};
    scenes.set(texture, entry); outputs.set(target.texture, entry);
    releaseWith(texture, scenes, entry);
    return target.texture;
  }
  /** WebGLEnvironments.getCube: r186 WebGLCubeRenderTarget(image.height)
   * .fromEquirectangularTexture(renderer, texture), run unchanged against the
   * recording host (CubeCamera's six face renders), then mipmaps if requested. */
  function recordCube(source, accept) {
    live();
    if (!cubeSourceComplete(T, source)) fail('SOURCE', 'Expected a ready equirectangular texture');
    const target = new T.WebGLCubeRenderTarget(source.image.height);
    let draws;
    host.begin(accept);
    try { target.fromEquirectangularTexture(host, source); }
    finally { draws = host.end(); }
    return {target, draws};
  }
  async function convert(source, read = bindingOf) {
    live();
    const packet = recorded?.(source, true, true);
    const previous = cubes.get(source);
    if (packet && previous && packet.target !== previous.target) previous.release();
    const {target, draws} = packet ?? recordCube(source);
    const sampler = await execute(packet ? draws.map(draw => ({...draw})) : draws, read, samplerState(target.texture));
    live();
    const out = targetTexture(target), tex = target.texture;
    const entry = {target, binding: {view: out.view, sampler, sampleType: 'float'}};
    cubes.set(source, entry); outputs.set(tex, entry);
    releaseWith(source, cubes, entry, packet?.lifetime);
    return tex;
  }
  if (!device) return Object.freeze({recordTexture, recordCube, dispose: () => dispose()});
  const cache = {
    /** {state: 'ready', texture} | {state: 'incomplete'} | {state: 'needed'} | {state: 'direct'} */
    lookup(source) {
      const kind = pmremSourceKind(T, source);
      if (kind === 'direct') return {state: 'direct'};
      const entry = done.get(source);
      // A recorded conversion owns its accepted upload. onUpdate may
      // already have discarded the public pixels before preparation.
      const packet = recorded?.(source);
      if (packet && packet.target !== entry?.target) return {state: 'needed'};
      if (source.isRenderTargetTexture && source.pmremVersion !== (entry?.target.texture.pmremVersion ?? 0)) return {state: 'needed'};
      if (entry) return {state: 'ready', texture: entry.target.texture};
      return pmremSourceComplete(T, source) ? {state: 'needed'} : {state: 'incomplete'};
    },
    /** A renderer-route PMREMGenerator.fromScene result: ready once generated. */
    lookupScene(texture) {
      const entry = scenes.get(texture);
      return entry ? {state: 'ready', texture: entry.target.texture} : {state: 'needed'};
    },
    /** WebGLEnvironments.getCube for equirect sources: {state: 'ready', texture} |
     * {state: 'incomplete'} | {state: 'needed'}; the ready texture's mapping follows
     * the source's reflection/refraction mapping (mapTextureMapping). */
    lookupCube(source) {
      const entry = cubes.get(source);
      const packet = recorded?.(source, false, true);
      if (packet && packet.target !== entry?.target) return {state: 'needed'};
      if (entry) {
        entry.target.texture.mapping = source.mapping === T.EquirectangularRefractionMapping ? T.CubeRefractionMapping : T.CubeReflectionMapping;
        return {state: 'ready', texture: entry.target.texture};
      }
      return cubeSourceComplete(T, source) ? {state: 'needed'} : {state: 'incomplete'};
    },
    /** The native binding of a generated cube-UV texture, or undefined. */
    binding: texture => outputs.get(texture)?.binding,
    /** Destroy textures of disposed sources once no published mesh uses them. */
    collect() { for (const rt of retired.splice(0)) { targets.get(rt)?.texture.destroy(); targets.get(rt)?.depth?.destroy(); targets.delete(rt); } },
  };
  return Object.freeze({...cache, generate, convert, generateScene,
    // WebGLEnvironments belongs to a renderer. Each bridge supplies its
    // own texture bindings for new conversions without taking ownership
    // of the completed targets or leaving its scene in the shared cache.
    forScene(read) {
      return Object.freeze({...cache,
        generate: source => generate(source, read),
        convert: source => convert(source, read),
        generateScene: texture => generateScene(texture, read),
        dispose() { read = null; },
      });
    },
    dispose() { dispose(); },
  });
}
