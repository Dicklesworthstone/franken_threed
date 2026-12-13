import { scenarios } from './scenarios.js';

// The two canvas entry points must request the same default sample count.
export function usesCanvasMSAA(name) {
  return ['native_pipeline_msaa_depth', 'native_pipeline_mrt_updates', 'native_clipping_msaa',
    'native_clipping_extensions_msaa', 'native_pipeline_history_accumulation',
    'native_batches_array_camera_msaa'].includes(name);
}

// Renders one scenario (location.hash) in the page's renderer, then publishes
// a pixel grid sampled through a 2D canvas in the same animation frame.
export async function run(THREE, createRenderer) {
  const name = location.hash.slice(1);
  const canvas = document.querySelector('canvas');
  const state = (window.__f3d = { name, frames: 0, error: null, pixels: null });
  try {
    const renderer = createRenderer(canvas);
    renderer.setPixelRatio(1); renderer.setSize(320, 240, false);
    // WebGPU apps initialize before PMREM/compute work; WebGLRenderer has no init().
    if (typeof renderer.init === 'function' && !renderer.isWebGLRenderer) await renderer.init();
    const { scene, camera, precompile = true } = scenarios[name](THREE, renderer);
    // Pixel comparisons start after both renderers' asynchronous pipeline warmup;
    // slow software-GPU compilation must not saturate the deferred-frame queue.
    // Explicit cold-render scenarios can still reproduce precompile differences.
    const shouldPrecompile = precompile || new URLSearchParams(location.search).has('forcePrecompile');
    if (shouldPrecompile && typeof renderer.compileAsync === 'function') await renderer.compileAsync(scene, camera);
    await renderer.setAnimationLoop(() => {
      try {
        renderer.render(scene, camera); state.frames++;
        // The new backend may defer its first frames to a preparation boundary;
        // sample only after it has presented for a while.
        const presented = renderer.info.f3d ? renderer.info.f3d.presentedRenders : state.frames;
        if (state.frames >= 30 && presented >= 30 && !state.pixels) state.pixels = sample(canvas);
      } catch (e) { state.error ??= String(e?.message ?? e); }
    });
  } catch (e) { state.error = String(e?.message ?? e); }
}
function sample(canvas) {
  const o = document.createElement('canvas'); o.width = canvas.width; o.height = canvas.height;
  const g = o.getContext('2d'); g.drawImage(canvas, 0, 0);
  return Array.from(g.getImageData(0, 0, o.width, o.height).data);
}
