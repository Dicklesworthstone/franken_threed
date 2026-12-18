/**
 * What the two Rust figures share: one instance of FrankenThreeD's runtime compiled to WebAssembly (the
 * wasm-bindgen package `f3d-runtime` builds into out/browser-probe), and the copy of Three.js r186 the
 * live scenes already load. Both load once, whichever figure asks first.
 */
import init, { F3dMarchingCubes, F3dTransformHierarchy } from "../../../../out/browser-probe/f3d_runtime.js";

export { F3dMarchingCubes, F3dTransformHierarchy };

// Three.js is served beside the scenes and loaded at run time, so it is typed loosely here.
export type Three = any;

let wasm: Promise<unknown> | undefined;
let three: Promise<Three> | undefined;

/** Starts the Wasm module at `url`; later calls share the first. */
export const rust = (url: string) => (wasm ??= init({ module_or_path: url }));

/** Three.js r186 and the stock MarchingCubes addon, as the live scenes serve them. */
// These are files on the site, not modules here: src/build.ts marks /scenes/ as external to the bundle.
export function loadThree(): Promise<Three> {
  return (three ??= import("/scenes/three/three.module.js"));
}
/** One of the stock Three.js addons copied beside it. */
export function loadAddon(name: "MarchingCubes" | "RoomEnvironment"): Promise<Record<string, Three>> {
  return name === "MarchingCubes" ? import("/scenes/three/addons/MarchingCubes.js") : import("/scenes/three/addons/RoomEnvironment.js");
}

/** FNV-1a over the bits of the first `floats` values: the same 32-bit words give the same hash. */
export function fnv(a: Float32Array, floats: number, h = 0x811c9dc5) {
  const words = new Uint32Array(a.buffer, a.byteOffset, floats);
  for (let i = 0; i < floats; i++) {
    h ^= words[i]!;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}
export const hex = (h: number) => h.toString(16).padStart(8, "0");

/** True when no 32-bit word differs between the first `floats` values of `a` and `b`. */
export function sameBits(a: Float32Array, b: Float32Array, floats: number) {
  const x = new Uint32Array(a.buffer, a.byteOffset, floats);
  const y = new Uint32Array(b.buffer, b.byteOffset, floats);
  for (let i = 0; i < floats; i++) if (x[i] !== y[i]) return false;
  return true;
}

/**
 * A WebGL canvas that sizes itself to its box and only draws while on screen and while the tab is visible.
 * `frame` gets the time in seconds; return false to skip presenting.
 */
export function stage(THREE: Three, canvas: HTMLCanvasElement, frame: (t: number, dt: number) => void) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const state = { visible: false, running: false, playing: true, last: 0, t: 0, camera: null as Three, scene: null as Three };
  const fit = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    if (state.camera) {
      state.camera.aspect = w / h;
      state.camera.updateProjectionMatrix();
    }
  };
  new ResizeObserver(fit).observe(canvas);
  const loop = (now: number) => {
    if (!state.visible || document.hidden) {
      state.running = false;
      return;
    }
    const dt = state.last ? Math.min((now - state.last) / 1000, 0.1) : 0;
    state.last = now;
    if (state.playing) state.t += dt;
    frame(state.t, state.playing ? dt : 0);
    renderer.render(state.scene, state.camera);
    requestAnimationFrame(loop);
  };
  const wake = () => {
    if (state.running || !state.visible || document.hidden) return;
    state.running = true;
    state.last = 0;
    requestAnimationFrame(loop);
  };
  new IntersectionObserver(([e]) => {
    state.visible = !!e?.isIntersecting;
    wake();
  }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  return {
    renderer,
    state,
    use(scene: Three, camera: Three) {
      state.scene = scene;
      state.camera = camera;
      fit();
      wake();
    },
    /** Draws once, for a paused figure whose inputs changed. */
    draw() {
      if (state.running || !state.scene || !state.camera) return;
      frame(state.t, 0);
      renderer.render(state.scene, state.camera);
    },
  };
}
