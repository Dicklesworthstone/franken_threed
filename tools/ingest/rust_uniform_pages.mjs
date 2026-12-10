/** Renderer-owned adapter over the initialized, shared f3d-runtime module.
 * Rust chooses uniform page slices. GPU buffers, bytes, bindings and submission
 * keep their existing owners in animation_program_uniforms.mjs. */
export function createRustUniformPageOwner(wasm) {
  if (typeof wasm?.WasmUniformPageAllocator !== 'function')
    throw new TypeError('RUST_CORE_WASM_ABI: initialized runtime must export WasmUniformPageAllocator');
  const allocators = new Set();
  let disposed = false, wasmCalls = 0, allocations = 0, allocatedBytes = 0, pageCount = 0, runReservations = 0;
  function live() { if (disposed) throw new Error('RUST_CORE_DISPOSED: uniform allocation owner is disposed'); }
  function createUniformPageAllocator({alignment, maxBytes}) {
    live();
    const core = new wasm.WasmUniformPageAllocator(BigInt(alignment), BigInt(maxBytes)); wasmCalls++;
    if (['add_pages', 'allocate', 'begin', 'free'].some(name => typeof core?.[name] !== 'function')) {
      if (typeof core?.free === 'function') core.free();
      throw new TypeError('RUST_CORE_WASM_ABI: uniform allocator is missing a required runtime method');
    }
    let released = false;
    function invoke(method, ...args) {
      live();
      if (released) throw new Error('RUST_CORE_DISPOSED: uniform page allocator is disposed');
      wasmCalls++; return core[method](...args);
    }
    const allocator = Object.freeze({
      addPages(capacities) { invoke('add_pages', capacities); pageCount += capacities.length; },
      allocate(byteLength) {
        const result = invoke('allocate', byteLength);
        if (result.length === 0) return null;
        if (result.length !== 2) throw new Error('RUST_CORE_WASM_ABI: uniform allocation must contain page index and offset');
        allocations++; allocatedBytes += byteLength;
        return {pageIndex: result[0], offset: result[1]};
      },
      // Older generated runtime packages still use their scalar allocator.
      // A run reserves slots once; telemetry counts reservations, not uploads
      // or how many later frames reuse the same fixed plan.
      ...(typeof core.allocate_run === 'function' ? {allocateRun(byteStride, count) {
        if (!Number.isSafeInteger(byteStride) || byteStride < 4 || byteStride > 0xffffffff ||
            byteStride % alignment || !Number.isSafeInteger(count) || count < 1 || count > 0xffffffff)
          throw new RangeError('RUST_CORE_VALUE: uniform runs need aligned slot sizes and positive u32 counts');
        const result = invoke('allocate_run', byteStride, count);
        if (result.length === 0) return null;
        if (result.length !== 4 || result[2] !== byteStride || result[3] !== count)
          throw new Error('RUST_CORE_WASM_ABI: uniform run must contain its page, offset, stride and count');
        allocations += count; allocatedBytes += byteStride * count; runReservations++;
        return Object.freeze({pageIndex: result[0], offset: result[1], stride: result[2], count: result[3]});
      }} : {}),
      begin() { invoke('begin'); },
      dispose() {
        if (released) return;
        released = true; allocators.delete(allocator); wasmCalls++; core.free();
      },
    });
    allocators.add(allocator); return allocator;
  }
  return Object.freeze({
    createUniformPageAllocator,
    getTelemetry() {
      return Object.freeze({enabled: true, initialized: true, disposed, component: 'program-uniform-allocation',
        implementationOwner: 'rust-wasm-f3d-runtime', liveAllocators: allocators.size,
        wasmCalls, allocations, allocatedBytes, pageCount, runReservations});
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const allocator of allocators) allocator.dispose();
    },
  });
}
