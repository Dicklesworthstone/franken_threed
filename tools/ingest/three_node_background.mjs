/** Native authored-node, screen, cube and PMREM backgrounds. The graph and sphere match the pinned
 * r186 common Background; the existing native capture/submit path owns draws.
 */
import {ThreeNodeProgramError} from './three_node_program.mjs';

export function createThreeNodeBackgrounds(three, renderer) {
  const N = three.TSL, scenes = new WeakMap(), records = new Set();
  let disposed = false;
  function get(scene) {
    if (disposed) throw new ThreeNodeProgramError('DISPOSED', 'Native node backgrounds are disposed');
    const authored = scene?.isScene && scene.backgroundNode?.isNode ? scene.backgroundNode : null;
    const texture = scene?.isScene ? scene.background : null;
    if (!authored && !(texture instanceof three.Texture)) return null;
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
    // Crossing zero blur switches the source graph between direct cube sampling
    // and PMREM. Keep both graphs alive: earlier accepted draws still own their
    // selected program and textures while later frames select another mode.
    let mode = 'authored';
    if (!authored) {
      if (texture.mapping === three.CubeUVReflectionMapping || (cube || panoramic) && scene.backgroundBlurriness > 0)
        mode = 'pmrem';
      else mode = cube || panoramic ? 'cube' : 'screen';
    }
    let byInput = scenes.get(scene);
    if (!byInput) { byInput = new WeakMap(); scenes.set(scene, byInput); }
    let modes = byInput.get(input);
    if (!modes) { modes = new Map(); byInput.set(input, modes); }
    let record = modes.get(mode);
    if (!record) {
      // A sharp panorama goes through the same six cube faces and renderer
      // cache as a material using CubeMapNode. Direct cubes need only RGB.
      let node = null;
      if (mode === 'screen') node = N.texture(texture, N.screenUV.flipY()).setUpdateMatrix(true);
      else if (mode === 'pmrem') node = N.pmremTexture(texture);
      else if (mode === 'cube' && !cube) node = new three.CubeMapNode(N.texture(texture));
      const color = N.vec4(authored ?? node ?? N.cubeTexture(texture).rgb).mul(N.backgroundIntensity).context({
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
    for (const record of records) record.release();
  }});
}
