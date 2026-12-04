/** Reconstruct device-local animation resources while the application retains
 * its pose, controller, actions and clock. No update is replayed on recovery.
 * Geometry, material texture requests and encoded image providers stay available
 * for reconstruction. Each generation owns its own uploaded textures.
 */
import {createRecoverableGpuCanvasRenderer, createRecoverableGpuHdrCanvasRenderer} from './gpu_canvas_recovery.mjs';
import {createGpuAnimationScene} from './animation_scene.mjs';
import {GpuCanvasError} from './gpu_canvas.mjs';
import {createGltfTextureResources} from './gltf_textures.mjs';

const fail = (code, message) => { throw new GpuCanvasError(code, message); };
const object = (value, label) => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('OPTIONS', `Expected ${label}`);
  return value;
};
const TEXTURES = ['baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'emissiveTexture',
  'occlusionTexture', 'clearcoatTexture', 'clearcoatRoughnessTexture', 'clearcoatNormalTexture',
  'specularTexture', 'gradientTexture'];

export function createRecoverableGpuAnimationCanvas(canvas, controller, drawables, options = {}) {
  return animationCanvas(createRecoverableGpuCanvasRenderer, canvas, controller, drawables, options);
}

/** The existing whole-image HDR output policy applies; accumulated GPU history
 * is not reconstructed. Each new frame supplies its own lighting/output data.
 */
export function createRecoverableGpuAnimationHdrCanvas(canvas, controller, drawables, options = {}) {
  return animationCanvas(createRecoverableGpuHdrCanvasRenderer, canvas, controller, drawables, options);
}

function animationCanvas(createCanvas, canvas, controller, drawables, options) {
  const {scene: selected = {}, textures: textureInput = null, ...canvasOptions} = object(options, 'animation canvas options');
  const textures = textureInput === null ? null : {...object(textureInput, 'texture options')};
  if (textures && (typeof textures.readImage !== 'function' || Object.hasOwn(textures, 'signal')))
    fail('OPTIONS', 'Supply textures.readImage and use the canvas lifetime signal');
  const pose = controller?.pose;
  function source(snapshot = false) {
    if (!pose || pose.disposed || controller.pose !== pose || controller.disposed !== false ||
        typeof controller.update !== 'function') fail('RECOVERY_CONTROLLER', 'Lend a live animation controller and pose');
    if (!Array.isArray(drawables) || !drawables.length || drawables.length > 4096)
      fail('OPTIONS', 'Expected bounded retained animation drawables');
    const inputs = snapshot && textures ? drawables.map(drawable => ({...object(drawable, 'animation drawable')})) : drawables;
    for (const drawable of inputs) {
      object(drawable, 'animation drawable');
      for (const field of TEXTURES) {
        const request = drawable[field];
        if (request == null) continue;
        if (!textures || typeof request !== 'object' || 'view' in request ||
            !Number.isSafeInteger(request.imageIndex) || request.imageIndex < 0 ||
            !Number.isSafeInteger(request.textureIndex) || request.textureIndex < 0)
          fail('RECOVERY_BINDINGS', 'Lend glTF texture source requests with textures.readImage, or rebuild native bindings in a renderer factory');
      }
    }
    return inputs;
  }
  source();
  const settings = {...object(selected, 'animation scene options')};
  if (Object.hasOwn(settings, 'controller') || Object.hasOwn(settings, 'signal'))
    fail('OPTIONS', 'Supply the borrowed controller and lifetime signal at the canvas boundary');
  // Capture configuration before device acquisition. Source pose/geometry stay
  // caller-owned and live, while budgets and LOD/shadow policy remain fixed.
  for (const key of ['renderer', 'deformer', 'shadow', 'lod']) {
    if (settings[key] === undefined || settings[key] === null && ['shadow', 'lod'].includes(key)) continue;
    settings[key] = {...object(settings[key], key + ' options')};
  }
  if (settings.renderer?.colorFormats !== undefined) {
    if (!Array.isArray(settings.renderer.colorFormats)) fail('OPTIONS', 'Expected color format array');
    settings.renderer.colorFormats = [...settings.renderer.colorFormats];
  }
  if (settings.shadow?.casters !== undefined) {
    if (!Array.isArray(settings.shadow.casters) || settings.shadow.casters.length !== drawables.length)
      fail('OPTIONS', 'Expected one shadow caster flag per drawable');
    settings.shadow.casters = [...settings.shadow.casters];
  }
  if (settings.lod) {
    const groups = settings.lod.groups;
    if (!Array.isArray(groups) || !groups.length || groups.length > drawables.length)
      fail('OPTIONS', 'Expected bounded LOD groups');
    let levels = 0, indices = 0;
    settings.lod.groups = groups.map(group => {
      object(group, 'LOD group');
      if (!Array.isArray(group.levels) || !group.levels.length || (levels += group.levels.length) > drawables.length)
        fail('OPTIONS', 'Expected bounded LOD levels');
      return {...group, levels: group.levels.map(level => {
        object(level, 'LOD level');
        if (!Array.isArray(level.drawIndices) || !level.drawIndices.length || (indices += level.drawIndices.length) > drawables.length)
          fail('OPTIONS', 'Expected bounded LOD draw indices');
        return {...level, drawIndices: [...level.drawIndices]};
      })};
    });
  }
  return createCanvas(canvas, async (device, attachments, {signal}) => {
    const inputs = source(true);
    const renderer = settings.renderer ?? {};
    for (const [key, value] of Object.entries(attachments))
      if (renderer[key] !== undefined && renderer[key] !== value)
        fail('FORMAT', `Animation renderer ${key} differs from the canvas attachment`);
    // Resolve a generation's descriptors together so meshes share image storage
    // and the source sampler/transfer settings, without mutating caller fields.
    let resources = null, scene;
    try {
      if (textures) {
        const requests = new Map(), bindings = [];
        for (const input of inputs) {
          for (const field of TEXTURES) {
            const request = input[field];
            if (request == null) continue;
            if (!requests.has(request)) requests.set(request, {...request});
            bindings.push({input, field, request: requests.get(request)});
          }
        }
        if (requests.size) {
          resources = await createGltfTextureResources(device, [...requests.values()], textures.readImage,
            {...textures, signal});
          for (const {input, field, request} of bindings) input[field] = resources.resolveTexture(request);
        }
      }
      signal.throwIfAborted();
      scene = await createGpuAnimationScene(device, pose, inputs,
        {...settings, controller, renderer: {...renderer, ...attachments}});
    } catch (error) {
      resources?.dispose();
      throw error;
    }
    const upload = () => {
      if (pose.disposed || controller.disposed) fail('RECOVERY_CONTROLLER', 'Borrowed animation state has been disposed');
      if (scene.poseVersion !== pose.version) scene.upload();
    };
    return {
      get disposed() { return scene.disposed; }, get failed() { return scene.failed; },
      get diagnostics() { return Object.freeze({poseVersion: scene.poseVersion, bufferBytes: scene.bufferBytes,
        textureCount: resources?.textureCount ?? 0, textureBytes: resources?.textureBytes ?? 0}); },
      prepare: upload,
      render(input, frame) {
        if ((!Array.isArray(input) && !ArrayBuffer.isView(input)) || input.length !== 16)
          fail('FRAME', 'Supply a view-projection matrix and separate frame options');
        const viewProjection = Array.from(input), packet = {...frame};
        if (viewProjection.some(value => typeof value !== 'number' || !Number.isFinite(value)))
          fail('FRAME', 'Expected sixteen finite view-projection elements');
        for (const key of ['viewProjection', 'colorViews', 'resolveTargets', 'depthSlice'])
          if (Object.hasOwn(packet, key)) fail('FRAME', 'Canvas attachment and matrix selection cannot be overridden');
        if (packet.draws != null)
          fail('FRAME', 'Recoverable animation canvases render their retained drawables');
        upload();
        scene.render({...packet, viewProjection});
      },
      whenIdle: () => scene.whenIdle(),
      dispose() {
        try { scene.dispose(); } finally { resources?.dispose(); }
      },
    };
  }, canvasOptions);
}
