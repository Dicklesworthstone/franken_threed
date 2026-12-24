/** Device-local WGSL modules shared by source-program warmup and real draws.
 * Pipelines, bindings and geometry keep their existing owners. Shader modules
 * have no destroy operation; retain only a bounded LRU of exact source strings.
 * Failed compilation never poisons a later retry, and devices never share GPU
 * handles. Every device error scope closes before any promise is awaited.
 */
import {GpuCanvasError} from './gpu_canvas.mjs';
import {waitForGpuWork} from './gpu_device_loss.mjs';

const devices = new WeakMap(), MAX_MODULES = 256, MAX_SOURCE_BYTES = 16 * 1024 * 1024;

// Issue both windings inside the caller's device scopes. If the second
// call throws, the usual Promise.all never sees the first compilation.
export function programWindingPair(create, frontFace) {
  const first = create(frontFace);
  try {
    return [first, create(frontFace === 'ccw' ? 'cw' : 'ccw')];
  } catch (error) {
    Promise.resolve(first).catch(() => {});
    throw error;
  }
}

function failure(message) {
  const error = new Error(`GPU_PROGRAM_MODULE_DEVICE: ${message}`);
  error.code = 'GPU_PROGRAM_MODULE_DEVICE';
  return error;
}

export function gpuProgramModule(device, {code, label}) {
  if (typeof code !== 'string') throw new TypeError('Program shader source must be WGSL text');
  let cache = devices.get(device);
  if (!cache) {
    cache = {modules: new Map(), bytes: 0}; devices.set(device, cache);
    // Compilation diagnostics and popped scopes can both outlive the device.
    // Stop pending modules even if the LRU already evicted their entries.
    const stop = error => {
      cache.modules.clear(); cache.bytes = 0; cache.loss = error;
      return error;
    };
    cache.stopped = device.lost?.then(
      info => stop(new GpuCanvasError('DEVICE_LOST', info?.message ?? 'Device lost')), stop);
  }
  if ('loss' in cache) throw cache.loss;
  const cached = cache.modules.get(code);
  if (cached) {
    cache.modules.delete(code); cache.modules.set(code, cached);
    return cached;
  }
  let module, caught, scopes = 0;
  const validation = [];
  try {
    device.pushErrorScope('validation'); scopes++;
    device.pushErrorScope('out-of-memory'); scopes++;
    module = device.createShaderModule({code, label});
  } catch (error) { caught = error; }
  finally {
    while (scopes-- > 0) {
      try { validation.push(Promise.resolve(device.popErrorScope())); }
      catch (error) { validation.push(Promise.reject(error)); }
    }
  }
  const compilation = Promise.resolve().then(() => module?.getCompilationInfo?.()).then(info => {
    const errors = info?.messages?.filter(message => message.type === 'error') ?? [];
    if (errors.length) throw failure(errors.map(error => error.message).join('\n'));
  });
  // A reported scope error already invalidates this module. Reject and evict
  // it even if another scope or compilation diagnostics never finishes.
  const checks = validation.map(scope => scope.then(reported => {
    if (reported) throw failure(reported.message || 'Shader module creation failed');
  }));
  const checked = Promise.all([...checks, compilation]).then(() => {
    if (caught) throw caught;
    return module;
  });
  const ready = cache.stopped ? waitForGpuWork(checked, cache.stopped) : checked;
  const entry = Object.freeze({module, ready}), bytes = code.length * 2;
  ready.catch(() => {
    if (cache.modules.get(code) === entry) { cache.modules.delete(code); cache.bytes -= bytes; }
  });
  if (caught) throw caught;
  if (bytes <= MAX_SOURCE_BYTES) {
    while (cache.modules.size >= MAX_MODULES || cache.bytes + bytes > MAX_SOURCE_BYTES) {
      const oldest = cache.modules.keys().next().value;
      cache.modules.delete(oldest); cache.bytes -= oldest.length * 2;
    }
    cache.modules.set(code, entry); cache.bytes += bytes;
  }
  return entry;
}
