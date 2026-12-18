// Compile the page's one module before passing it to wasm-bindgen. Timing an
// ordinary init() would also charge the download and compilation to instantiation.
export async function startBridgeWasm(init, url) {
  const start = performance.now();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Bridge Wasm fetch failed (HTTP ${response.status})`);
  const module = WebAssembly.compileStreaming && response.headers.get("content-type") === "application/wasm"
    ? await WebAssembly.compileStreaming(response)
    : await WebAssembly.compile(await response.arrayBuffer());
  const compiled = performance.now();
  const runtime = await init({ module_or_path: module });
  const ready = performance.now();
  const resource = performance.getEntriesByName?.(url.href, "resource").at(-1);
  return {
    runtime,
    startup: {
      wasm_fetch_ms: resource?.duration ?? "unavailable",
      wasm_fetch_compile_ms: compiled - start,
      wasm_instantiate_ms: ready - compiled,
    },
  };
}

export const startupNotes = {
  wasm_fetch_ms: "Resource Timing for the Wasm request if available, included in wasm_fetch_compile_ms",
  wasm_fetch_compile_ms: "From fetch start through compilation of the shared Wasm module",
  wasm_instantiate_ms: "One wasm-bindgen initialization with the compiled module, before preflight and variant init",
};

// Keep two credits within each phase. A pending warmup submission cannot
// consume a measured credit or report a late failure inside the timed window.
export async function measureBridgeRound(warmup, measured, submit, now = () => performance.now()) {
  const pending = [];
  const rows = [];
  let failure;
  let cpuMs = 0;
  let start;
  for (let f = 0; f < warmup + measured; f++) {
    if (f === warmup) {
      await Promise.all(pending);
      pending.length = 0;
      if (failure) break;
      start = now();
    } else if (pending.length === 2) {
      await pending.shift();
      if (failure) break;
    }
    const frameStart = now();
    try {
      const completion = submit(f);
      const cpu = now() - frameStart;
      if (f >= warmup) cpuMs += cpu;
      pending.push(completion.then(() => {
        if (f >= warmup) {
          const frame = f - warmup;
          rows[frame] = { frame, cpu_ms: cpu, gpu_elapsed_ms: now() - frameStart };
        }
      }, (error) => { failure ??= error || new Error("Frame completion failed"); }));
    } catch (error) {
      await Promise.all(pending);
      throw error;
    }
  }
  await Promise.all(pending);
  if (failure) throw failure;
  const elapsed = now() - start;
  if (!(elapsed > 0) || !Number.isFinite(elapsed)) throw new Error("Invalid measurement duration");
  return {
    warmup_count: warmup, measured_count: rows.length, cpu_duration_ms: cpuMs,
    elapsed_ms: elapsed, throughput_fps: rows.length * 1000 / elapsed, per_frame: rows,
  };
}
