/**
 * A 1,023-node tree whose world matrices come from f3d-runtime's `F3dTransformHierarchy` (Wasm). One
 * node sways; Rust re-solves only the subtree under it, and the page checks every matrix against
 * Three.js r186's `Object3D.updateMatrixWorld` on the same tree.
 */
import { $, reduced, seg } from "./lib";
import { F3dTransformHierarchy, loadThree, rust, stage, type Three } from "./rust/runtime";

const DEPTH = 10; // a full binary tree: 2^10 - 1 nodes
const N = 2 ** DEPTH - 1;
const depthOf = (i: number) => Math.floor(Math.log2(i + 1));
/** How many nodes hang under node i, itself included. */
const subtree = (i: number) => 2 ** (DEPTH - depthOf(i)) - 1;

export default async function graph(root: HTMLElement) {
  const box = $(root, "[data-wasm]");
  const [THREE] = await Promise.all([loadThree(), rust(box.dataset.wasm!)]);

  // The same tree twice: Object3D nodes for Three.js, and packed parents and local matrices for Rust.
  const nodes: Three[] = [];
  const parents = new Int32Array(N);
  const rest = new Float64Array(N);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < N; i++) {
    const o = new THREE.Object3D();
    const d = depthOf(i);
    parents[i] = i ? Math.floor((i - 1) / 2) : -1;
    if (i) {
      o.position.set(0, 1, 0);
      const side = i % 2 ? 1 : -1;
      o.rotation.set(0.18 * rand(), 2.39996 * d + 0.4 * rand(), side * (0.42 + 0.12 * rand()));
      o.scale.setScalar(0.74 + 0.05 * rand());
      nodes[parents[i]!].add(o);
    } else {
      o.position.set(0, -1.35, 0);
      o.scale.setScalar(0.78);
    }
    rest[i] = o.rotation.z;
    nodes.push(o);
  }
  nodes[0].updateMatrixWorld(true);
  const locals = new Float64Array(N * 16);
  nodes.forEach((o, i) => locals.set(o.matrix.elements, i * 16));
  const tree = new F3dTransformHierarchy(parents, locals, new Float64Array(0), new Uint8Array(0));
  let revision = tree.solve();

  // Each node draws as a tapered segment along its own +Y, so a child starts where its parent ends.
  const segment = new THREE.CylinderGeometry(0.055, 0.085, 1, 7, 1).translate(0, 0.5, 0);
  const mesh = new THREE.InstancedMesh(segment, new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.1 }), N);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  const base = Array.from({ length: N }, (_, i) => new THREE.Color().lerpColors(new THREE.Color(0x6b5a4c), new THREE.Color(0x46d4e6), depthOf(i) / (DEPTH - 1)));
  const hot = new THREE.Color(0xff8547);
  const heat = new Float32Array(N);
  const colour = new THREE.Color();
  const worldInto = (w: Float64Array, i: number) => {
    const dst = mesh.instanceMatrix.array as Float32Array;
    for (let k = 0; k < 16; k++) dst[i * 16 + k] = w[i * 16 + k]!;
  };
  let world = tree.worldMatrices(revision);
  for (let i = 0; i < N; i++) {
    worldInto(world, i);
    mesh.setColorAt(i, base[i]);
  }

  const canvas = $<HTMLCanvasElement>(box, "canvas");
  const view = stage(THREE, canvas, frame);
  const scene = new THREE.Scene();
  scene.add(mesh, new THREE.HemisphereLight(0xcfe3ff, 0x221a14, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(3, 4, 2);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 50);

  // Which node sways: one of the presets, or any node tapped on the canvas.
  let swaying = Number(box.dataset.start ?? 2);
  const pick = seg(box, "node", (v) => choose(Number(v)));
  function choose(i: number) {
    if (swaying >= 0 && swaying !== i) {
      nodes[swaying].rotation.z = rest[swaying]!;
      push(swaying);
    }
    swaying = i;
    pick.set(String(i));
    view.draw();
  }
  const push = (i: number) => {
    nodes[i].updateMatrix();
    tree.setLocalMatrices(new Uint32Array([i]), new Float64Array(nodes[i].matrix.elements));
  };
  // Tapping picks the node whose middle is nearest the pointer on screen.
  const probe = new THREE.Vector3();
  canvas.addEventListener("click", (event) => {
    const r = canvas.getBoundingClientRect();
    const x = ((event.clientX - r.left) / r.width) * 2 - 1, y = -((event.clientY - r.top) / r.height) * 2 + 1;
    let best = -1, bestD = 0.0035;
    for (let i = 0; i < N; i++) {
      probe.set(0, 0.5, 0).applyMatrix4(nodes[i].matrixWorld).project(camera);
      const d = (probe.x - x) ** 2 + ((probe.y - y) * r.height / r.width) ** 2;
      if (d < bestD) (bestD = d), (best = i);
    }
    if (best >= 0) choose(best);
  });

  const read = (name: string) => $(box, `[data-r="${name}"]`);
  const bar = $(box, "[data-bar]");
  const tally = { frames: 0, worst: 0, ms: 0, n: 0 };
  function frame(t: number, dt: number) {
    if (swaying >= 0 && dt > 0) {
      const d = depthOf(swaying);
      nodes[swaying].rotation.z = rest[swaying]! + (0.06 + 0.05 * d) * Math.sin(t * 2.4);
      push(swaying);
    }
    const s = performance.now();
    revision = tree.solve();
    const ms = performance.now() - s;
    const visited = tree.solveStats()[0]!;
    const changed = tree.changedIndices(revision);
    world = tree.worldMatrices(revision);
    for (const i of changed) {
      worldInto(world, i);
      heat[i] = 1;
    }
    mesh.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < N; i++) {
      if (heat[i]! <= 0) continue;
      heat[i] = Math.max(0, heat[i]! - dt * 2.5);
      mesh.setColorAt(i, colour.lerpColors(base[i], hot, Math.min(1, heat[i]! * 1.2)));
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;

    // The check: Three.js solves the same tree its own way, and every number must agree exactly.
    nodes[0].updateMatrixWorld(true);
    let worst = 0;
    for (let i = 0; i < N; i++) {
      const e = nodes[i].matrixWorld.elements;
      for (let k = 0; k < 16; k++) worst = Math.max(worst, Math.abs(e[k] - world[i * 16 + k]!));
    }
    tally.frames++;
    tally.worst = Math.max(tally.worst, worst);
    tally.ms += ms;
    tally.n++;

    const a = 0.12 * t + 0.6;
    camera.position.set(Math.sin(a) * 5.2, 0.5, Math.cos(a) * 5.2);
    camera.lookAt(0, 0.05, 0);
    if (tally.frames % 5 === 1 || dt === 0) {
      read("visited").textContent = visited.toLocaleString("en-US");
      bar.style.width = `${((visited / N) * 100).toFixed(2)}%`;
      read("skipped").textContent = `${(N - visited).toLocaleString("en-US")} nodes`;
      box.dataset.solveMs = (tally.ms / tally.n).toFixed(4);
      read("diff").textContent = String(tally.worst);
      read("frames").textContent = `${tally.frames.toLocaleString("en-US")} frames · ${(N * 16).toLocaleString("en-US")} numbers each`;
      read("which").textContent =
        swaying < 0 ? "Nothing moves, so Rust solves nothing" : swaying === 0 ? "The trunk: every node hangs from it" : `Node ${swaying}, ${depthOf(swaying)} levels up: ${subtree(swaying).toLocaleString("en-US")} nodes hang from it`;
      box.dataset.same = String(tally.worst === 0);
      read("same").textContent = tally.worst === 0 ? "Every matrix matches Three.js exactly" : "Some matrices differ from Three.js";
      tally.ms = tally.n = 0;
    }
  }

  const play = $<HTMLButtonElement>(box, "[data-play]");
  const setPlaying = (on: boolean) => {
    view.state.playing = on;
    play.setAttribute("aria-pressed", String(on));
    $(play, "span").textContent = on ? "Pause" : "Play";
  };
  play.addEventListener("click", () => setPlaying(!view.state.playing));
  view.use(scene, camera);
  if (reduced) setPlaying(false);
  view.draw();
  box.dataset.running = "";
}
