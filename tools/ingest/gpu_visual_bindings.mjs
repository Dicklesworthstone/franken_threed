// Allocate synchronously after compilation. A failed extension (e.g. another
// uniform slot) releases only its new resources, preserving the active frame.
export function allocateVisualResources(device, build) {
  const owned = [];
  const keep = resource => { owned.push(resource); return resource; };
  function release(start) {
    while (owned.length > start) owned.pop().destroy();
  }
  const resources = {
    texture: descriptor => keep(device.createTexture(descriptor)),
    buffer: descriptor => keep(device.createBuffer(descriptor)),
    destroy: () => release(0),
    group(allocate) {
      const start = owned.length;
      try { return allocate(resources); }
      catch (error) { release(start); throw error; }
    },
  };
  return resources.group(build);
}

// Two independent encoders may be outstanding. A longer batch on either
// encoder needs another uniform per use, even for the same logical frame.
export function createVisualUniformSlots(allocate) {
  const slots = [allocate(), allocate()];
  const offsets = new WeakMap();
  let bank = 0;
  return {
    slots,
    next(encoder) {
      let index = offsets.get(encoder);
      if (index === undefined) {
        index = bank;
        bank ^= 1;
      }
      while (slots.length <= index) slots.push(allocate());
      offsets.set(encoder, index + 2);
      return slots[index];
    },
  };
}

// One raw depth view and the corresponding projection for this render.
export class VisualDepth {
  constructor(view, params) {
    this.view = view;
    this.params = params;
  }
}

/** Per-device, per-owner bindings for internal visual passes. All buffers
 * here are whole bindings. Never pass a presentation texture to this cache. */
export function createVisualBindings(device) {
  const pipelines = new Map();
  // Each pass uses dense bindings. Match actual handles, including the current
  // history and uniform slots. New inputs of identical dimensions still miss.
  function group(pipe, resources, index = 0) {
    let groups = pipelines.get(pipe);
    if (!groups) pipelines.set(pipe, groups = []);
    const variants = groups[index] ??= [];
    const hit = variants.find(v => v.resources.length === resources.length &&
      resources.every((r, i) => r === v.resources[i]));
    if (hit) return hit.binding;
    const entries = resources.map((r, binding) => {
      if (r instanceof VisualDepth) return {binding, resource: r.view};
      // Binding zero is always a parameter buffer. Other buffers arrive
      // as stable GPUBufferBinding objects alongside samplers and views.
      const resource = binding === 0 ? {buffer: r} : r.createView ? r.createView() : r;
      return {binding, resource};
    });
    const depth = resources.find(r => r instanceof VisualDepth);
    if (depth) entries.push({binding: 10, resource: {buffer: depth.params}});
    const binding = device.createBindGroup({layout: pipe.getBindGroupLayout(index), entries});
    // Two history phases for both radiance and bent-normal passes.
    if (variants.length === 4) variants.shift();
    variants.push({resources, binding});
    return binding;
  }
  return {group, clear: () => pipelines.clear()};
}
