/** GPU-only mip reduction of every layer of a storage texture array.
 * Layers never filter into one another. Each dependent level has its own
 * compute pass with nonoverlapping mip views of the same allocation.
 * The caller owns validation scopes, resource lifetime and the pipeline cache. */
const FORMATS = new Set(['r8unorm', 'rg8unorm', 'rgba8unorm', 'r8snorm', 'rg8snorm', 'rgba8snorm', 'r16float', 'rg16float', 'rgba16float',
  'r32float', 'rg32float', 'rgba32float']);
export function storageArrayMipShader(format, filterable = false) {
  if (!FORMATS.has(format)) throw new Error('Unsupported storage mip format');
  // r186 samples at the output pixel center. Explicit level zero addresses
  // the single source mip in this pass. Four loads and f32 mixes can round
  // differently, so reserve them for formats without linear filtering.
  return `
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var destination: texture_storage_2d_array<${format}, write>;
${filterable ? '@group(0) @binding(2) var linearSampler: sampler;' : ''}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let output_size = textureDimensions(destination);
  if (any(id.xy >= output_size) || id.z >= textureNumLayers(destination)) { return; }
  let layer = i32(id.z);
${filterable ? `
  let uv = (vec2f(id.xy) + 0.5) / vec2f(output_size);
  textureStore(destination, vec2i(id.xy), layer, textureSampleLevel(source, linearSampler, uv, layer, 0.0));` : `
  let size = vec2i(textureDimensions(source));
  let uv = (vec2f(id.xy) + 0.5) / vec2f(output_size) * vec2f(size) - 0.5;
  let base = vec2i(floor(uv)); let f = fract(uv); let hi = size - 1;
  let a = textureLoad(source, clamp(base, vec2i(0), hi), layer, 0);
  let b = textureLoad(source, clamp(base + vec2i(1,0), vec2i(0), hi), layer, 0);
  let c = textureLoad(source, clamp(base + vec2i(0,1), vec2i(0), hi), layer, 0);
  let d = textureLoad(source, clamp(base + vec2i(1,1), vec2i(0), hi), layer, 0);
  textureStore(destination, vec2i(id.xy), layer, mix(mix(a,b,f.x), mix(c,d,f.x), f.y));`}
}`;
}

export function submitStorageArrayMips(device, texture, shape, pipelines) {
  const {width, height, depth, format, mipLevelCount} = shape;
  // Validate the entire dispatch sequence before encoding/submitting its prefix.
  const limit = device.limits.maxComputeWorkgroupsPerDimension ?? 65535;
  const steps = Array.from({length: mipLevelCount - 1}, (_, i) => {
    const level = i + 1;
    const size = [Math.ceil(Math.max(1, Math.floor(width / 2 ** level)) / 8),
      Math.ceil(Math.max(1, Math.floor(height / 2 ** level)) / 8), depth];
    if (size.some(n => n > limit)) throw new Error('Storage mip dispatch exceeds device limits');
    return {level, size};
  });
  if (!steps.length) return;
  const key = `array/${format}`;
  let program = pipelines.get(key);
  if (!program) {
    const filterable = !shape.float32 || device.features?.has('float32-filterable');
    const module = device.createShaderModule({label: 'f3d-storage-array-mips', code: storageArrayMipShader(format, filterable)});
    const layout = device.createBindGroupLayout({entries: [
      {binding: 0, visibility: 4, texture: {sampleType: filterable ? 'float' : 'unfilterable-float', viewDimension: '2d-array'}},
      {binding: 1, visibility: 4, storageTexture: {access: 'write-only', format, viewDimension: '2d-array'}},
      ...(filterable ? [{binding: 2, visibility: 4, sampler: {type: 'filtering'}}] : []),
    ]});
    const pipeline = device.createComputePipeline({layout: device.createPipelineLayout({bindGroupLayouts: [layout]}), compute: {module, entryPoint: 'main'}});
    program = {pipeline, sampler: filterable ? device.createSampler({minFilter: 'linear', magFilter: 'linear'}) : null};
    pipelines.set(key, program);
  }
  const {pipeline, sampler} = program;
  const encoder = device.createCommandEncoder({label: 'f3d-storage-array-mips'});
  for (const {level, size} of steps) {
    const view = mip => texture.createView({dimension: '2d-array', baseMipLevel: mip, mipLevelCount: 1});
    const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [
      {binding: 0, resource: view(level - 1)}, {binding: 1, resource: view(level)},
      ...(sampler ? [{binding: 2, resource: sampler}] : []),
    ]});
    const pass = encoder.beginComputePass({label: `f3d-storage-array-mip-${level}`});
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(...size); pass.end();
  }
  device.queue.submit([encoder.finish()]);
}
