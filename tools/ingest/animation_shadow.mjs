/**
 * Reusable projected depth shadows from existing GPU-deformed geometry.
 * Owns one depth32float texture and a depth-only animation renderer. Never owns
 * the device, deformers or alpha textures, and never samples/advances a pose.
 * Call render() after deformation and before a receiving color submission.
 * The light camera is explicit, column-major, with WebGPU clip depth 0..1.
 * Directional/spot projections are supported; point-light cubemaps, cascades,
 * automatic fitting and translucent shadow transmission are not synthesized.
 * MASK draws may override alphaCutoff without rebuilding their caster binding.
 */
import { AnimationRenderError, createGpuAnimationRenderer } from "./animation_render.mjs";
import { checkedGpuOperation, subscribeGpuDeviceLoss } from "./gpu_device_loss.mjs";

const fail = (message, code = "ANIMATION_SHADOW_INPUT") => {
  throw new AnimationRenderError(code, message);
};
const fields = (value, allowed) => {
  if (!value || typeof value !== "object" || Array.isArray(value))
    fail("Expected an options object");
  for (const key of Object.keys(value))
    if (!allowed.includes(key)) fail(`Unsupported shadow field: ${key}`);
};
function matrix(value) {
  if ((!Array.isArray(value) && !ArrayBuffer.isView(value)) || value.length !== 16)
    fail("Expected a 16-component matrix");
  if (
    ArrayBuffer.isView(value) &&
    (!(value.buffer instanceof ArrayBuffer) || value.buffer.resizable)
  )
    fail("Matrix requires fixed unshared storage");
  const copy = Array.from(value);
  if (copy.some((v) => typeof v !== "number" || !Number.isFinite(Math.fround(v))))
    fail("Matrix exceeds finite f32");
  return copy;
}

/** Create a bounded depth map. OPAQUE/MASK caster material options match addMesh(). */
export async function createGpuAnimationShadowMap(device, options = {}) {
  fields(options, ["width", "height", "arrayLayers", "maxBytes", "maxDraws", "maxMeshes", "label", "clipping", "maxClippingPlanes", "textureTransforms", "alphaMaps", "alphaTextureComponent", "filter", "hashedAlpha", "casterLayouts"]);
  const {
    width = 1024,
    height = width,
    arrayLayers = 1,
    maxBytes = 64 * 1024 * 1024,
    maxDraws = 1024,
    maxMeshes = 1024,
    label = "f3d-animation-shadow",
    // 'linear' compare filtering is hardware 2x2 PCF per tap, as r186 sets
    // LinearFilter on PCF shadow depth textures; 'nearest' is the explicit profile.
    filter = "nearest",
  } = options;
  if (!["nearest", "linear"].includes(filter)) fail("Shadow filter must be nearest or linear");
  if (arrayLayers !== 1 && arrayLayers !== 3) fail("Shadow arrayLayers must be 1 or 3");
  const maximum = device?.limits?.maxTextureDimension2D;
  const maxArrayLayers = device?.limits?.maxTextureArrayLayers ?? 256;
  if (
    !Number.isSafeInteger(maximum) ||
    ![width, height].every((v) => Number.isSafeInteger(v) && v >= 1 && v <= maximum) ||
    arrayLayers > maxArrayLayers ||
    !Number.isSafeInteger(maxBytes) ||
    maxBytes < 1 ||
    typeof label !== "string"
  )
    fail("Invalid shadow extent or byte budget");
  const textureBytes = width * height * 4 * arrayLayers;
  if (!Number.isSafeInteger(textureBytes) || textureBytes >= maxBytes)
    fail("Depth map exceeds byte budget", "ANIMATION_SHADOW_LIMIT");
  const renderer = await createGpuAnimationRenderer(device, {
    format: null,
    depthFormat: "depth32float",
    casterLayouts: options.casterLayouts,
    sampleCount: 1,
    maxBytes: maxBytes - textureBytes,
    maxDraws,
    maxMeshes,
    label,
    textureTransforms: options.textureTransforms === undefined ? false : options.textureTransforms,
    alphaMaps: options.alphaMaps === undefined ? false : options.alphaMaps,
    alphaTextureComponent: options.alphaTextureComponent === undefined ? 'g' : options.alphaTextureComponent,
    clipping: options.clipping === undefined ? false : options.clipping,
    maxClippingPlanes: options.maxClippingPlanes === undefined ? 8 : options.maxClippingPlanes,
    ...(options.hashedAlpha === true ? { visualQuality: { hashedAlpha: true } } : {}),
  });
  let texture,
    view,
    layerViews = null,
    workingTexture = null,
    workingView = null,
    workingLayerViews = null,
    sampler,
    disposed = false,
    terminal = null,
    busy = false,
    snapshot = null,
    dependencies = [],
    snapshotVersion = 0;
  const staticLayerVersions = new Int32Array(arrayLayers);
  const workingSyncedVersions = new Int32Array(arrayLayers).fill(-1);
  const workingHasDynamic = Array.from({ length: arrayLayers }, () => false);
  const staticLayerDeps = Array.from({ length: arrayLayers }, () => []);
  const dynamicLayerDeps = Array.from({ length: arrayLayers }, () => []);
  const owned = new WeakMap();
  let releaseDeviceLoss = null;
  function release() {
    releaseDeviceLoss?.();
    releaseDeviceLoss = null;
    renderer.dispose();
    texture?.destroy();
    texture = null;
    view = sampler = null;
    layerViews = null;
    workingTexture?.destroy();
    workingTexture = null;
    workingView = null;
    workingLayerViews = null;
    dependencies = [];
    for (let i = 0; i < arrayLayers; i++) {
      staticLayerDeps[i] = [];
      dynamicLayerDeps[i] = [];
    }
    snapshot = null;
  }
  function live() {
    if (disposed) fail("Shadow map has been disposed", "ANIMATION_SHADOW_DISPOSED");
    if (terminal) throw terminal;
    if (renderer.failed) {
      terminal = new AnimationRenderError("ANIMATION_SHADOW_DEVICE", "Shadow rendering failed");
      release();
      throw terminal;
    }
  }
  function exclusive(operation) {
    live();
    if (busy) fail("Shadow operation cannot be reentered", "ANIMATION_SHADOW_REENTRANT");
    busy = true;
    try {
      return operation();
    } finally {
      busy = false;
    }
  }
  function current(dependency) {
    const { gpu, version, poseVersion, contentUploads, contentGen, world } = dependency;
    if (gpu.disposed || gpu.failed) return false;
    const diag = gpu.diagnostics;
    if (diag && diag.sharedAttributes === 0 && contentUploads !== undefined) {
      if (diag.uploads !== contentUploads || diag.generation !== contentGen) return false;
    } else if (gpu.version !== version || gpu.poseVersion !== poseVersion) {
      return false;
    }
    if (world) {
      const now = gpu.worldMatrix;
      if (!now || now.length !== 16 || world.some((v, i) => v !== now[i])) return false;
    }
    return true;
  }
  try {
    // Keep one removable subscription from allocation through retirement.
    // A lost device must also wake an allocation stalled on a scope report.
    const lost = new Promise((_, reject) => {
      const stop = error => {
        terminal ??= error;
        try { release(); } finally { reject(terminal); }
      };
      releaseDeviceLoss = subscribeGpuDeviceLoss(device.lost,
        info => stop(new AnimationRenderError("ANIMATION_SHADOW_DEVICE", info?.message || "Device lost")),
        stop);
    });
    const ready = checkedGpuOperation(device, () => {
      texture = device.createTexture({
        label,
        size: { width, height, depthOrArrayLayers: arrayLayers },
        dimension: "2d",
        format: "depth32float",
        sampleCount: 1,
        mipLevelCount: 1,
        usage: arrayLayers > 1 ? (1 | 2 | 4 | 16) : (4 | 16),
      });
      if (arrayLayers > 1) {
        view = texture.createView({
          dimension: "2d-array",
          aspect: "depth-only",
          baseArrayLayer: 0,
          arrayLayerCount: arrayLayers,
        });
        layerViews = Array.from({ length: arrayLayers }, (_, i) =>
          texture.createView({
            dimension: "2d",
            aspect: "depth-only",
            baseArrayLayer: i,
            arrayLayerCount: 1,
          }),
        );
      } else {
        view = texture.createView({ dimension: "2d", aspect: "depth-only" });
      }
      sampler = device.createSampler({
        label,
        compare: "less-equal",
        minFilter: filter,
        magFilter: filter,
        addressModeU: "clamp-to-edge",
        addressModeV: "clamp-to-edge",
      });
    }, error => fail(error.message || "Shadow allocation failed", "ANIMATION_SHADOW_DEVICE"));
    await Promise.race([ready, lost]);
    live();
  } catch (error) {
    disposed = true;
    release();
    throw error;
  }
  function prepareDraws(list, depOut) {
    if (!Array.isArray(list) || list.length > maxDraws) fail("Invalid caster draw list");
    return list.map((value) => {
      const input = owned.has(value) ? { mesh: value } : value;
      fields(input, ["mesh", "worldMatrix", "baseColor", "first", "count", "uvTransform", "alphaCutoff", "hashedAlphaFrame", "clippingPlanes", "clipIntersection", "mapTransforms", "flipShadowSide", "trimInstances"]);
      const record = owned.get(input.mesh);
      if (!record || record.mesh.disposed) fail("Caster does not belong to this live map");
      const { gpu, mesh } = record,
        world = matrix(input.worldMatrix ?? gpu.worldMatrix);
      const diag = gpu.diagnostics;
      depOut.push({
        gpu,
        version: gpu.version,
        poseVersion: gpu.poseVersion,
        contentUploads: diag && diag.sharedAttributes === 0 ? diag.uploads : undefined,
        contentGen: diag && diag.sharedAttributes === 0 ? diag.generation : undefined,
        world: input.worldMatrix === undefined ? world : null,
      });
      const draw = { mesh, worldMatrix: world };
      if (input.trimInstances === true) draw.trimInstances = true;
      if (input.flipShadowSide !== undefined) draw.flipShadowSide = input.flipShadowSide;
      for (const key of ["baseColor", "uvTransform"])
        if (input[key] !== undefined) {
          const values = input[key];
          if (
            (!Array.isArray(values) && !ArrayBuffer.isView(values)) ||
            (ArrayBuffer.isView(values) &&
              (!(values.buffer instanceof ArrayBuffer) || values.buffer.resizable))
          )
            fail(`Invalid ${key} storage`);
          draw[key] = Array.from(values);
        }
      for (const key of ["first", "count", "alphaCutoff", "hashedAlphaFrame", "clippingPlanes", "clipIntersection", "mapTransforms"])
        if (input[key] !== undefined) draw[key] = input[key];
      return draw;
    });
  }
  function ensureWorkingTexture() {
    if (workingTexture) return;
    const needed = renderer.allocatedBytes + textureBytes * 2;
    if (needed > maxBytes)
      fail("Working shadow depth array exceeds byte budget", "ANIMATION_SHADOW_LIMIT");
    workingTexture = device.createTexture({
      label: `${label}/working`,
      size: { width, height, depthOrArrayLayers: arrayLayers },
      dimension: "2d",
      format: "depth32float",
      sampleCount: 1,
      mipLevelCount: 1,
      usage: 2 | 4 | 16,
    });
    workingView = workingTexture.createView({
      dimension: "2d-array",
      aspect: "depth-only",
      baseArrayLayer: 0,
      arrayLayerCount: arrayLayers,
    });
    workingLayerViews = Array.from({ length: arrayLayers }, (_, i) =>
      workingTexture.createView({
        dimension: "2d",
        aspect: "depth-only",
        baseArrayLayer: i,
        arrayLayerCount: 1,
      }),
    );
  }

  const shadow = Object.freeze({
    width,
    height,
    arrayLayers,
    get workingAtlasAllocated() {
      return workingTexture !== null;
    },
    get version() {
      return Math.max(renderer.version, snapshotVersion);
    },
    get allocatedBytes() {
      return renderer.allocatedBytes + (texture ? textureBytes : 0) + (workingTexture ? textureBytes : 0);
    },
    get disposed() {
      return disposed;
    },
    get failed() {
      return terminal !== null || renderer.failed;
    },
    async addMesh(gpu, material = {}) {
      live();
      if (busy) fail("Cannot add a caster during a shadow operation", "ANIMATION_SHADOW_REENTRANT");
      // The depth-only renderer validates and snapshots the same indices, alpha
      // maps, vertex colors and independent base-color UV transforms as color.
      const mesh = await renderer.addMesh(gpu, material);
      try {
        live();
      } catch (error) {
        mesh.dispose();
        throw error;
      }
      const handle = Object.freeze({
        vertexCount: mesh.vertexCount,
        indexCount: mesh.indexCount,
        get disposed() {
          return mesh.disposed || disposed;
        },
        dispose() {
          if (busy)
            fail("Cannot dispose a caster during a shadow operation", "ANIMATION_SHADOW_REENTRANT");
          mesh.dispose();
        },
      });
      owned.set(handle, { mesh, gpu });
      return handle;
    },
    render(frame) {
      return exclusive(() => {
        fields(frame, ["viewProjection", "draws", "cascades", "receiverPlanes"]);
        // cascades: [{viewProjection, viewport: [x, y, w, h]}] render into tiles of
        // one atlas (top-left pixel rects); each tile is its own submission.
        const cascades = frame.cascades === undefined ? null : frame.cascades.map((c) => {
          fields(c, ["viewProjection", "viewport"]);
          if (!Array.isArray(c.viewport) || c.viewport.length !== 4 || !c.viewport.every((v) => Number.isFinite(v) && v >= 0))
            fail("Invalid cascade viewport");
          return { viewProjection: matrix(c.viewProjection), viewport: [...c.viewport] };
        });
        if (cascades && (cascades.length < 1 || cascades.length > 4)) fail("Expected one to four cascades");
        const viewProjection = matrix(cascades ? cascades[0].viewProjection : frame.viewProjection),
          list = frame.draws;
        if (arrayLayers !== 1) fail("Use renderLayers() for multi-layer depth-array shadow maps");
        const nextDependencies = [],
          draws = prepareDraws(list, nextDependencies);
        if (!nextDependencies.every(current))
          fail("Caster changed during shadow preparation", "ANIMATION_SHADOW_STALE");
        if (!cascades) renderer.render({ depthView: view, viewProjection, draws, clearDepth: 1, receiverPlanes:frame.receiverPlanes });
        else cascades.forEach((c, i) => renderer.render({ depthView: view, viewProjection: c.viewProjection, draws, clearDepth: 1,
          depthLoadOp: i === 0 ? "clear" : "load", viewport: [...c.viewport, 0, 1] }));
        dependencies = nextDependencies;
        snapshotVersion = Math.max(snapshotVersion + 1, renderer.version);
        snapshot = Object.freeze({
          view,
          sampler,
          viewProjection: Object.freeze(viewProjection),
          width,
          height,
          arrayLayers: 1,
          viewDimension: "2d",
          version: snapshotVersion,
        });
        return shadow;
      });
    },
    /**
     * Render a 3-layer `texture_depth_2d_array` frame with split static/dynamic
     * caching and lazy `workingTexture` allocation.
     *
     * When all `dynamicDraws` are empty, samples `staticTexture` directly with
     * zero `workingTexture` allocation and zero copies.
     */
    renderLayers(frame) {
      return exclusive(() => {
        if (arrayLayers <= 1) fail("renderLayers() requires arrayLayers > 1");
        fields(frame, ["layers"]);
        if (!Array.isArray(frame.layers) || frame.layers.length !== arrayLayers)
          fail(`Expected exactly ${arrayLayers} layer descriptors`);
        const parsed = frame.layers.map((layer, index) => {
          fields(layer, ["viewProjection", "rebuildStatic", "staticDraws", "dynamicDraws"]);
          const vp = matrix(layer.viewProjection);
          if (typeof layer.rebuildStatic !== "boolean")
            fail("Layer rebuildStatic must be boolean");
          const sDeps = [];
          const sDraws = layer.rebuildStatic ? prepareDraws(layer.staticDraws ?? [], sDeps) : null;
          const dDeps = [];
          const dDraws = prepareDraws(layer.dynamicDraws ?? [], dDeps);
          return { index, vp, rebuildStatic: layer.rebuildStatic, sDraws, sDeps, dDraws, dDeps };
        });
        for (const p of parsed) {
          if (p.rebuildStatic && !p.sDeps.every(current))
            fail("Static caster changed during shadow preparation", "ANIMATION_SHADOW_STALE");
          if (!p.dDeps.every(current))
            fail("Dynamic caster changed during shadow preparation", "ANIMATION_SHADOW_STALE");
        }
        const passes = [];
        let copies = null;
        const anyDynamic = parsed.some(p => p.dDraws.length > 0);
        // With no static casters anywhere, clear the primary atlas and draw
        // directly into it. There is no static depth to preserve or copy.
        const dynamicOnly = anyDynamic && parsed.every(p =>
          (p.rebuildStatic ? p.sDeps : staticLayerDeps[p.index]).length === 0);
        for (const p of parsed) {
          p.refresh = p.rebuildStatic || staticLayerVersions[p.index] === 0;
          if (p.refresh || (dynamicOnly && p.dDraws.length)) {
            passes.push({
              depthView: layerViews[p.index],
              viewProjection: p.vp,
              draws: dynamicOnly ? p.dDraws : p.sDraws ?? [],
              clearDepth: 1,
              depthLoadOp: "clear",
            });
          }
        }
        let activeView = view;
        if (anyDynamic && !dynamicOnly) {
          ensureWorkingTexture();
          const layersToCopy = [];
          for (const p of parsed) {
            const idx = p.index;
            if (
              p.refresh || p.dDraws.length > 0 ||
              workingHasDynamic[idx] ||
              workingSyncedVersions[idx] !== staticLayerVersions[idx]
            ) {
              layersToCopy.push(idx);
            }
          }
          copies = {before: passes.length, source: texture, destination: workingTexture,
            width, height, indices: layersToCopy};
          for (const p of parsed) {
            if (p.dDraws.length > 0) {
              passes.push({
                depthView: workingLayerViews[p.index],
                viewProjection: p.vp,
                draws: p.dDraws,
                clearDepth: 1,
                depthLoadOp: "load",
              });
            }
          }
          activeView = workingView;
        }
        if (passes.length) renderer.renderDepthLayers(passes, copies);
        for (const p of parsed) {
          if (p.refresh) {
            staticLayerVersions[p.index]++;
            staticLayerDeps[p.index] = p.sDeps;
          }
          if (dynamicOnly && p.dDraws.length) {
            // The next static use must clear this layer even when its empty
            // caster list hasn't changed. Invalidate both sides of the copy.
            staticLayerVersions[p.index] = 0;
            workingSyncedVersions[p.index] = -1;
          }
          dynamicLayerDeps[p.index] = p.dDeps;
        }
        if (copies) for (const idx of copies.indices) {
          workingSyncedVersions[idx] = staticLayerVersions[idx];
          workingHasDynamic[idx] = parsed[idx].dDraws.length > 0;
        }
        dependencies = [];
        for (let i = 0; i < arrayLayers; i++) {
          for (const dep of staticLayerDeps[i]) dependencies.push(dep);
          for (const dep of dynamicLayerDeps[i]) dependencies.push(dep);
        }
        if (passes.length || !snapshot || snapshot.view !== activeView) {
          snapshotVersion = Math.max(snapshotVersion + 1, renderer.version);
          snapshot = Object.freeze({
            view: activeView,
            sampler,
            viewProjection: Object.freeze(parsed[0].vp),
            width,
            height,
            arrayLayers,
            viewDimension: "2d-array",
            version: snapshotVersion,
          });
        }
        return shadow;
      });
    },
    /** A same-device, current-pose snapshot for a subsequent receiver pass. */
    sample(borrowedDevice) {
      return exclusive(() => {
        if (borrowedDevice !== device) fail("Shadow and receiver must use the same GPU device");
        if (!snapshot) fail("Render the shadow map before sampling", "ANIMATION_SHADOW_UNRENDERED");
        if (!dependencies.every(current))
          fail("Caster pose changed; render the shadow map again", "ANIMATION_SHADOW_STALE");
        return snapshot;
      });
    },
    async whenIdle() {
      live();
      try {
        await renderer.whenIdle();
      } catch (error) {
        terminal ??= error;
        release();
        throw terminal;
      }
      live();
      return shadow;
    },
    dispose() {
      if (busy) fail("Cannot dispose during a shadow operation", "ANIMATION_SHADOW_REENTRANT");
      if (!disposed) {
        disposed = true;
        release();
      }
    },
  });
  return shadow;
}
