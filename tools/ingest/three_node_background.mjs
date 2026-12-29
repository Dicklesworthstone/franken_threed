/** Native authored-node, screen, cube and PMREM backgrounds. The graph and sphere match the pinned
 * r186 common Background; the existing native capture/submit path owns draws.
 */
import {ThreeNodeProgramError} from './three_node_program.mjs';

export function createThreeNodeBackgrounds(three, renderer) {
  const N = three.TSL, scenes = new WeakMap(), records = new Set();
  // A texture hidden by backgroundNode may never own GPU resources. Retain
  // only a weak reference for removing its listener on renderer disposal.
  const textureModes = new WeakMap(), watched = new Set();
  const collected = new FinalizationRegistry(ref => watched.delete(ref));
  let disposed = false;
  function forgetTexture({target}) {
    const selected = textureModes.get(target);
    if (!selected) return; // A nested dispose can run first.
    target.removeEventListener('dispose', forgetTexture);
    const {ref} = selected;
    watched.delete(ref); collected.unregister(ref);
    textureModes.delete(target);
    selected.cubeNode?.dispose();
  }
  function get(scene) {
    if (disposed) throw new ThreeNodeProgramError('DISPOSED', 'Native node backgrounds are disposed');
    const authored = scene?.isScene && scene.backgroundNode?.isNode ? scene.backgroundNode : null;
    const texture = scene?.isScene ? scene.background : null;
    const textured = texture instanceof three.Texture;
    let state = scenes.get(scene);
    if (!state && (authored || textured || texture?.isColor)) {
      state = {byInput: null, texture: null, blur: undefined, mode: null};
      scenes.set(scene, state);
    }
    if (!textured) {
      // Clearing a texture preserves the last blur. A color selects its own.
      if (state) {
        state.texture = null; state.cubeNode = null;
        if (texture?.isColor) state.blur = scene.backgroundBlurriness;
      }
      if (!authored) return null;
    }
    const cube = texture?.isCubeTexture === true;
    const panoramic = texture?.mapping === three.EquirectangularReflectionMapping ||
      texture?.mapping === three.EquirectangularRefractionMapping;
    // CubeRenderTarget forces mip generation even for a nearest-filtered
    // input. Keep the direct HDR path where float32 mips cannot be filtered.
    if (!authored && !cube && texture.mapping === three.EquirectangularReflectionMapping &&
        scene.backgroundBlurriness === 0 && texture.type === three.FloatType &&
        !renderer.hasFeature('float32-filterable')) return null;
    if (!Number.isFinite(scene.backgroundBlurriness) || scene.backgroundBlurriness < 0 || scene.backgroundBlurriness > 1 ||
        !Number.isFinite(scene.backgroundIntensity) || scene.backgroundIntensity < 0)
      throw new ThreeNodeProgramError('BACKGROUND', 'Native backgrounds require finite blur in [0,1] and nonnegative intensity');
    // Keep each generator alive while earlier draws still reference its atlas.
    // Resizing one source PMREM generator retires its previous filtering targets.
    const input = authored ?? texture;
    // r186 caches the graph by texture across scenes. Crossing zero blur
    // forces a new selection. Other scenes retain their current selection
    // until their own texture or blur category changes.
    const blur = scene.backgroundBlurriness;
    const force = blur === 0 && state.blur > 0 || blur > 0 && state.blur === 0;
    // Even an overriding backgroundNode leaves the source texture cache live.
    if (textured && (state.texture !== texture || force)) {
      let selected = textureModes.get(texture);
      if (!selected) {
        const ref = new WeakRef(texture);
        selected = {ref, mode: null};
        watched.add(ref); collected.register(texture, ref, ref);
        textureModes.set(texture, selected);
        texture.addEventListener('dispose', forgetTexture);
      }
      if (!selected.mode || force) {
        if (texture.mapping === three.CubeUVReflectionMapping || (cube || panoramic) && blur > 0)
          selected.mode = 'pmrem';
        else selected.mode = cube || panoramic ? 'cube' : 'screen';
        // r186 wraps even a ready cube in CubeMapNode. Its default texture
        // and UUIDs belong to this shared selection, not each scene mesh.
        selected.cubeNode = selected.mode === 'cube' && cube ? new three.CubeMapNode(N.cubeTexture(texture)) : null;
      }
      state.cubeNode = selected.cubeNode;
      state.mode = selected.mode; state.texture = texture; state.blur = blur;
    }
    const byInput = state.byInput ??= new WeakMap(), mode = authored ? 'authored' : state.mode;
    let modes = byInput.get(input);
    if (!modes) { modes = new Map(); byInput.set(input, modes); }
    let record = modes.get(mode);
    if (!record) {
      // Each private mesh owns its conversion node. The texture cache owns
      // the direct cube node shared by scenes.
      let node = null;
      if (mode === 'screen') node = N.texture(texture, N.screenUV.flipY()).setUpdateMatrix(true);
      else if (mode === 'pmrem') node = N.pmremTexture(texture);
      else if (mode === 'cube' && !cube) node = new three.CubeMapNode(N.texture(texture));
      const color = N.vec4(authored ?? node ?? state.cubeNode).mul(N.backgroundIntensity).context({
        getUV: () => N.backgroundRotation.mul(N.normalWorldGeometry),
        getTextureLevel: () => N.backgroundBlurriness,
      });
      const projection = N.cameraProjectionMatrix;
      const orthographic = projection.element(3).element(3).equal(1);
      const scale = N.div(1, projection.element(1).element(1)).mul(3);
      const position = orthographic.select(N.positionLocal.mul(scale), N.positionLocal);
      // A zero view-space w removes camera translation; restore w before
      // projection for orthographic cameras and place the sky at the far plane.
      const view = N.modelViewMatrix.mul(N.vec4(position, 0));
      const clip = projection.mul(N.vec4(view.xyz, 1));
      const material = new three.NodeMaterial();
      material.name = 'Background.material'; material.side = three.BackSide;
      material.depthTest = false; material.depthWrite = false;
      material.allowOverride = false; material.fog = false; material.lights = false;
      material.vertexNode = clip.setZ(clip.w); material.colorNode = color;
      const mesh = new three.Mesh(new three.SphereGeometry(1, 32, 32), material);
      mesh.name = 'Background.mesh'; mesh.frustumCulled = false;
      // A disposed source can be used again. Drop each cached mode and
      // its private program, leaving the caller's texture or node alone.
      const release = () => {
        if (!records.delete(record)) return;
        input.removeEventListener('dispose', release);
        modes.delete(mode);
        material.dispose(); mesh.geometry.dispose(); node?.dispose();
      };
      record = {mesh, release}; modes.set(mode, record); records.add(record);
      input.addEventListener('dispose', release);
    }
    return record.mesh;
  }
  return Object.freeze({get, dispose() {
    if (disposed) return; disposed = true;
    for (const ref of watched) {
      const target = ref.deref();
      if (target) forgetTexture({target});
      else collected.unregister(ref);
    }
    watched.clear();
    for (const record of records) record.release();
  }});
}
