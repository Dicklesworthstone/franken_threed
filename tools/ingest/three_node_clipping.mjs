/** Native ClippingGroup projection. The source NodeMaterial/ClippingNode owns
 * all shader equations. Dispatchers see stable live contexts. Accepted draws
 * retain the projected values selected at their own call boundary.
 */
const contextOwners = new WeakMap(), snapshotSources = new WeakMap(), types = new WeakMap();

// ClippingContext is private in three.webgpu.js. Use the application's actual
// math classes and keep its context IDs and shared projection scratch local.
function createRoot(three) {
  if (types.has(three)) return new (types.get(three))();
  let nextId = 0;
  const plane = new three.Plane();
  class ClippingContext {
    constructor(parent = null) {
      this.id = nextId++;
      this.version = 0;
      this.clipIntersection = null;
      this.cacheKey = '';
      this.shadowPass = parent?.shadowPass ?? false;
      this.viewMatrix = parent?.viewMatrix ?? new three.Matrix4();
      this.viewNormalMatrix = parent?.viewNormalMatrix ?? new three.Matrix3();
      this.clippingGroupContexts = parent?.clippingGroupContexts ?? new WeakMap();
      this.intersectionPlanes = [];
      this.unionPlanes = [];
      this.parentVersion = null;
    }
    get unionClippingCount() { return this.unionPlanes.length; }
    updateGlobal(scene, camera, shadow = scene.overrideMaterial !== null && scene.overrideMaterial.isShadowPassMaterial) {
      this.shadowPass = shadow;
      this.viewMatrix.copy(camera.matrixWorldInverse);
      this.viewNormalMatrix.getNormalMatrix(this.viewMatrix);
    }
    projectPlanes(source, destination, offset) {
      for (let i = 0, n = source.length; i < n; i++) {
        plane.copy(source[i]).applyMatrix4(this.viewMatrix, this.viewNormalMatrix);
        const point = destination[offset + i];
        point.x = -plane.normal.x; point.y = -plane.normal.y; point.z = -plane.normal.z; point.w = plane.constant;
      }
    }
    getGroupContext(group) {
      if (this.shadowPass && !group.clipShadows) return this;
      let context = this.clippingGroupContexts.get(group);
      if (!context) this.clippingGroupContexts.set(group, context = new ClippingContext(this));
      context.update(this, group);
      return context;
    }
    update(parent, group) {
      if (this.parentVersion !== parent.version) {
        this.unionPlanes = Array.from(parent.unionPlanes);
        this.intersectionPlanes = Array.from(parent.intersectionPlanes);
        this.parentVersion = parent.version;
      }
      if (this.clipIntersection !== group.clipIntersection) {
        this.clipIntersection = group.clipIntersection;
        const other = this.clipIntersection ? 'unionPlanes' : 'intersectionPlanes';
        this[other].length = parent[other].length;
      }
      const key = this.clipIntersection ? 'intersectionPlanes' : 'unionPlanes';
      const values = this[key], offset = parent[key].length, source = group.clippingPlanes;
      const changed = values.length !== offset + source.length;
      if (changed) {
        values.length = offset + source.length;
        for (let i = offset; i < values.length; i++) values[i] = new three.Vector4();
      }
      this.projectPlanes(source, values, offset);
      if (changed) {
        this.version++;
        this.cacheKey = `${this.id}:${this.intersectionPlanes.length}:${this.unionPlanes.length}`;
      }
    }
  }
  types.set(three, ClippingContext);
  return new ClippingContext();
}

export function liveThreeNodeClipping(snapshot) {
  return snapshotSources.get(snapshot) ?? snapshot;
}

export function snapshotThreeNodeClipping(context) {
  const value = {cacheKey: context.cacheKey, unionPlanes: context.unionPlanes.map(plane => plane.clone()),
    intersectionPlanes: context.intersectionPlanes.map(plane => plane.clone())};
  snapshotSources.set(value, context);
  return value;
}

/** Renderer disposal clears source RenderContexts. Already captured snapshots
 * and builders retain their arrays; later ownership starts fresh contexts. */
export function releaseThreeNodeClipping(contextOwner) {
  contextOwners.delete(contextOwner);
}

export function captureThreeNodeClipping(three, {root, camera, hierarchy, visibility,
  shadowPass = false, maxPlanes = 8192, backgroundMesh = null, contextOwner = root,
  renderContext = 'default', fail} = {}) {
  let scopes = contextOwners.get(contextOwner);
  if (!scopes) contextOwners.set(contextOwner, scopes = new Map());
  let global = scopes.get(renderContext);
  if (!global) scopes.set(renderContext, global = createRoot(three));
  global.updateGlobal(root, camera, shadowPass);
  const contexts = new Map(), snapshots = new Map();
  // Source ClippingContext owns stable group IDs and plane arrays per render
  // context. Snapshot those arrays for this accepted call; later projection
  // must not change either queued coefficients or the captured cache key.
  const snapshot = context => {
    let value = snapshots.get(context);
    if (!value) snapshots.set(context, value = snapshotThreeNodeClipping(context));
    return value;
  };
  const stack = [{object: root, context: global}];
  let planeCount = 0;
  if (backgroundMesh) contexts.set(backgroundMesh, snapshot(global));
  while (stack.length) {
    const item = stack.pop(), object = item.object;
    let context = item.context;
    if (!visibility.get(object)) continue;
    // A group's layer mask controls its own clipping contribution, not whether
    // its descendants are traversed. Group transforms do not transform planes:
    // ClippingGroup planes are world-space source values.
    if (object.layers.test(camera.layers) && object.isGroup && object.isClippingGroup && object.enabled &&
        (!shadowPass || object.clipShadows)) {
      if (!(object instanceof three.ClippingGroup) || !Array.isArray(object.clippingPlanes) ||
          object.clippingPlanes.some(value => !(value instanceof three.Plane)))
        fail('CLIPPING', 'Native clipping requires source ClippingGroup Plane arrays');
      planeCount += object.clippingPlanes.length;
      if (planeCount > maxPlanes) fail('LIMIT', 'Native clipping exceeds its projected plane budget');
      context = context.getGroupContext(object);
    }
    contexts.set(object, snapshot(context));
    const children = hierarchy.get(object);
    for (let i = children.length - 1; i >= 0; i--) stack.push({object: children[i], context});
  }
  return contexts;
}

/** Shared source builders close over one clipping context's uniform arrays.
 * Counts alone cannot distinguish equally-sized groups with different planes.
 * Public scene projection supplies this key; explicit callers can pass the
 * pinned ClippingContext directly, without evaluating application getters.
 */
export function threeNodeClippingCacheKey(context, fail) {
  const clipping = context.clippingContext;
  if (clipping == null) return '';
  const descriptor = Object.getOwnPropertyDescriptor(clipping, 'cacheKey');
  if (!descriptor && !clipping.unionPlanes.length && !clipping.intersectionPlanes.length) return '';
  if (typeof descriptor?.value !== 'string')
    fail('CLIPPING', 'Shared native clipping requires the captured source context cache key');
  return descriptor.value;
}

/** Source UniformArrayNode closes over the arrays selected at construction,
 * even if a later ClippingContext update replaces those arrays. Keep that
 * relationship private while public captures retain detached plane values. */
export function threeNodeClippingSource(context) {
  const clipping = context.clippingContext;
  const source = liveThreeNodeClipping(clipping);
  return {unionPlanes: source?.unionPlanes ?? [], intersectionPlanes: source?.intersectionPlanes ?? []};
}

export function inspectThreeNodeClipping(three, context, maxPlanes, fail) {
  const clipping = context.clippingContext;
  if (clipping == null) return '0/0';
  if (!Array.isArray(clipping.unionPlanes) || !Array.isArray(clipping.intersectionPlanes) ||
      clipping.unionPlanes.length + clipping.intersectionPlanes.length > maxPlanes ||
      [...clipping.unionPlanes, ...clipping.intersectionPlanes].some(plane => !(plane instanceof three.Vector4)))
    fail('CLIPPING', 'Native clipping requires bounded projected Vector4 plane arrays');
  return `${clipping.intersectionPlanes.length}/${clipping.unionPlanes.length}`;
}

/** A compiled source UniformArrayNode retains its input array. Copy the next
 * projection into those stable values before its source RENDER update, rather
 * than replacing the array or rebuilding shaders when only planes move.
 */
export function updateThreeNodeClipping(clipping, context, retained = null) {
  for (const key of ['unionPlanes', 'intersectionPlanes'])
    // A source material version comparison can retain its old builder for one
    // draw while the selected clipping context changes. UniformArrayNode keeps
    // its allocation in that case: longer arrays truncate and shorter arrays
    // leave the previously uploaded tail unchanged.
    for (let i = 0, length = retained ? Math.min(clipping[key].length, retained[key].length) : clipping[key].length; i < length; i++)
      clipping[key][i].copy((retained ?? context.clippingContext)[key][i]);
}
