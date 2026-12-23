/** Renderer-owned adapter over the initialized, shared f3d-runtime module.
 * Rust chooses uniform page slices. Its deterministic, append-only page layout
 * can be reused across submission windows without asking Rust per draw again.
 * GPU buffers, bytes, bindings and submission keep their existing owners in
 * animation_program_uniforms.mjs; the cached plan contains no source values. */
export function createRustUniformPageOwner(wasm) {
  if (typeof wasm?.WasmUniformPageAllocator !== 'function')
    throw new TypeError('RUST_CORE_WASM_ABI: initialized runtime must export WasmUniformPageAllocator');
  const allocators = new Set();
  let disposed = false, wasmCalls = 0, allocations = 0, allocatedBytes = 0, pageCount = 0, runReservations = 0;
  let planReuses = 0, planRebuilds = 0, planBatchReplays = 0;
  function live() { if (disposed) throw new Error('RUST_CORE_DISPOSED: uniform allocation owner is disposed'); }
  function createUniformPageAllocator({alignment, maxBytes}) {
    live();
    const core = new wasm.WasmUniformPageAllocator(BigInt(alignment), BigInt(maxBytes)); wasmCalls++;
    if (['add_pages', 'allocate', 'begin', 'free'].some(name => typeof core?.[name] !== 'function')) {
      if (typeof core?.free === 'function') core.free();
      throw new TypeError('RUST_CORE_WASM_ABI: uniform allocator is missing a required runtime method');
    }
    const plan = [];
    let released = false, cursor = 0, synchronized = true, planError = null;
    function available() {
      live();
      if (released) throw new Error('RUST_CORE_DISPOSED: uniform page allocator is disposed');
      if (planError) throw planError;
    }
    function invoke(method, ...args) {
      available();
      wasmCalls++; return core[method](...args);
    }
    function reserve(method, first, second) {
      available();
      const cached = plan[cursor];
      if (cached?.method === method && cached.args[0] === first && cached.args[1] === second) {
        cursor++; planReuses++;
        return cached.result;
      }
      if (!synchronized) {
        // No source operation is replayed. Reconstruct only Rust's cursors for
        // the slices already accepted in this window, then allocate the changed
        // tail. This also releases unused suffix capacity after a shorter frame.
        try {
          invoke('begin');
          for (let i = 0; i < cursor; i++) {
            let accepted = plan[i];
            if (accepted.method === 'allocate' && typeof core.allocate_run === 'function') {
              const stride = Math.ceil(accepted.args[0] / alignment) * alignment;
              const [page, offset] = accepted.result;
              let end = i + 1;
              while (end < cursor) {
                const next = plan[end];
                if (next.method !== 'allocate' || Math.ceil(next.args[0] / alignment) * alignment !== stride ||
                    next.result[0] !== page || next.result[1] !== offset + (end - i) * stride) break;
                end++;
              }
              if (end - i >= 3) {
                // The cached final slice proves this run fits the same page.
                // Earlier pages could not fit its first payload, so they cannot
                // fit the larger run either. Keep the final scalar allocation:
                // reserving its padding would consume valid trailing capacity.
                const count = end - i - 1, run = invoke('allocate_run', stride, count);
                if (!run || run.length !== 4 || run[0] !== page || run[1] !== offset ||
                    run[2] !== stride || run[3] !== count)
                  throw new Error('Rust changed an already accepted uniform run');
                planBatchReplays++;
                i = end - 1; accepted = plan[i];
              }
            }
            const result = invoke(accepted.method, ...accepted.args);
            if (!result || result.length !== accepted.result.length ||
                accepted.result.some((value, index) => value !== result[index]))
              throw new Error('Rust changed an already accepted uniform slice');
          }
        } catch (cause) {
          // A partially reconstructed cursor must never serve another request:
          // it could alias a slice whose bytes/bindings are already captured.
          planError = new Error('RUST_CORE_WASM_ABI: uniform allocation plan could not be reconstructed', {cause});
          throw planError;
        }
        synchronized = true;
        if (plan.length) planRebuilds++;
      }
      plan.length = cursor;
      const args = method === 'allocate' ? [first] : [first, second];
      const result = invoke(method, ...args);
      // Exhaustion is transient: an appended page or a smaller next request can
      // succeed. It neither advances the cursor nor becomes a cached decision.
      if (result?.length === 0) return null;
      const width = method === 'allocate' ? 2 : 4;
      if (!result || result.length !== width ||
          Array.from(result).some(value => !Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) ||
          result[1] % alignment || width === 4 && (result[2] !== args[0] || result[3] !== args[1])) {
        planError = new Error('RUST_CORE_WASM_ABI: uniform allocator returned an invalid slice plan');
        throw planError;
      }
      // Copy the ABI result before any further Wasm call can grow memory or
      // reuse its result storage. Callers receive separate binding metadata.
      const owned = Object.freeze(Array.from(result));
      plan.push({method, args, result: owned}); cursor++;
      return owned;
    }
    const allocator = Object.freeze({
      addPages(capacities) { invoke('add_pages', capacities); pageCount += capacities.length; },
      allocate(byteLength) {
        if (!Number.isSafeInteger(byteLength) || byteLength < 4 || byteLength > 0xffffffff || byteLength % 4)
          throw new RangeError('RUST_CORE_VALUE: uniform slices need positive four-byte u32 lengths');
        const result = reserve('allocate', byteLength);
        if (result === null) return null;
        allocations++; allocatedBytes += byteLength;
        return {pageIndex: result[0], offset: result[1]};
      },
      // Older generated runtime packages still use their scalar allocator.
      // A run reserves slots once; telemetry counts reservations, not uploads
      // or how many later frames reuse the same fixed plan.
      // The Rust first-fit allocator can also reserve a program prefix at
      // offset zero and reconstruct its used portion when packet sizes change.
      ...(typeof core.allocate_run === 'function' ? {programRuns: true, allocateRun(byteStride, count) {
        if (!Number.isSafeInteger(byteStride) || byteStride < 4 || byteStride > 0xffffffff ||
            byteStride % alignment || !Number.isSafeInteger(count) || count < 1 || count > 0xffffffff)
          throw new RangeError('RUST_CORE_VALUE: uniform runs need aligned slot sizes and positive u32 counts');
        const result = reserve('allocate_run', byteStride, count);
        if (result === null) return null;
        allocations += count; allocatedBytes += byteStride * count; runReservations++;
        return Object.freeze({pageIndex: result[0], offset: result[1], stride: result[2], count: result[3]});
      }} : {}),
      begin() {
        available();
        cursor = 0;
        // The Rust cursor still describes the cached plan. Reset it only when a
        // new request diverges, not once per frame or once per reused packet.
        synchronized = false;
      },
      dispose() {
        if (released) return;
        released = true; plan.length = 0; allocators.delete(allocator); wasmCalls++; core.free();
      },
    });
    allocators.add(allocator); return allocator;
  }
  return Object.freeze({
    createUniformPageAllocator,
    getTelemetry() {
      return Object.freeze({enabled: true, initialized: true, disposed, component: 'program-uniform-allocation',
        implementationOwner: 'rust-wasm-f3d-runtime', liveAllocators: allocators.size,
        wasmCalls, allocations, allocatedBytes, pageCount, runReservations, planReuses, planRebuilds, planBatchReplays});
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const allocator of allocators) allocator.dispose();
    },
  });
}
