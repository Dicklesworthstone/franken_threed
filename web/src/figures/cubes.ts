/**
 * Three.js's metaballs, polygonized by FrankenThreeD's Rust. Every frame the same field goes through
 * f3d-runtime's `F3dMarchingCubes` (Wasm) and Three.js r186's own `MarchingCubes.js`, and the page
 * compares the two meshes word for word. The ball motion is `updateCubes` from three.js's
 * webgl_marchingcubes example.
 */
import { $, reduced, seg } from "./lib";
import { F3dMarchingCubes, fnv, hex, loadAddon, loadThree, rust, sameBits, stage, type Three } from "./rust/runtime";

export const MAX_POLYS = 100000; // the example's maxPolyCount
export const PALETTE = [0xff5470, 0xffb056, 0xffe066, 0x88e05a, 0x46d4e6, 0x6ea4ff, 0xb9a2ff];

/**
 * `updateCubes` from webgl_marchingcubes, for either kernel: the Rust one takes a colour as three numbers,
 * Three.js's takes a `Color`. Exported for the test that holds the figure to its claim.
 */
export function fillField(target: Three, isRust: boolean, time: number, count: number, floor: boolean, colours: { r: number; g: number; b: number }[]) {
  target.reset();
  const subtract = 12;
  const strength = 1.2 / ((Math.sqrt(count) - 1) / 4 + 1);
  for (let i = 0; i < count; i++) {
    const x = Math.sin(i + 1.26 * time * (1.03 + 0.5 * Math.cos(0.21 * i))) * 0.27 + 0.5;
    const y = Math.abs(Math.cos(i + 1.12 * time * Math.cos(1.22 + 0.1424 * i))) * 0.77;
    const z = Math.cos(i + 1.32 * time * 0.1 * Math.sin(0.92 + 0.53 * i)) * 0.27 + 0.5;
    const c = colours[i % colours.length]!;
    if (isRust) target.addBall(x, y, z, strength, subtract, true, c.r, c.g, c.b);
    else target.addBall(x, y, z, strength, subtract, c);
  }
  if (floor) target.addPlaneY(2, 12);
}

export default async function cubes(root: HTMLElement) {
  const box = $(root, "[data-wasm]");
  const [THREE] = await Promise.all([loadThree(), rust(box.dataset.wasm!)]);
  const [{ MarchingCubes }, { RoomEnvironment }] = await Promise.all([loadAddon("MarchingCubes"), loadAddon("RoomEnvironment")]);
  const colours = PALETTE.map((c) => new THREE.Color(c));

  let resolution = Number(box.dataset.res ?? 28);
  const rs = new F3dMarchingCubes(resolution, false, true, MAX_POLYS);
  const js = new MarchingCubes(resolution, new THREE.MeshBasicMaterial(), false, true, MAX_POLYS);
  const floats = MAX_POLYS * 9;
  const pos = new Float32Array(floats), nor = new Float32Array(floats), col = new Float32Array(floats);

  // The mesh on screen is drawn from the Rust output.
  const geometry = new THREE.BufferGeometry();
  const attr = (a: Float32Array) => new THREE.BufferAttribute(a, 3).setUsage(THREE.DynamicDrawUsage);
  const attrs = { position: attr(pos), normal: attr(nor), color: attr(col) };
  for (const [k, a] of Object.entries(attrs)) geometry.setAttribute(k, a);
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 2);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.18, metalness: 0.05, clearcoat: 1, clearcoatRoughness: 0.08 }));
  mesh.position.y = 0.2;

  const canvas = $<HTMLCanvasElement>(box, "canvas");
  const view = stage(THREE, canvas, frame);
  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(view.renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.add(mesh);
  const key = new THREE.DirectionalLight(0xffffff, 1.4);
  key.position.set(2, 3, 2);
  scene.add(key);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 50);
  camera.position.set(0, 0.9, 3.6);
  camera.lookAt(0, -0.2, 0);

  // Controls.
  const input = (name: string) => $<HTMLInputElement>(box, `[data-${name}]`);
  const blobs = input("blobs"), iso = input("iso"), floor = input("floor");
  const out = (name: string) => $(box, `[data-o="${name}"]`);
  const read = (name: string) => $(box, `[data-r="${name}"]`);
  // Times average from the last settings change: Safari's 1 ms clock needs many frames to resolve a 0.2 ms step.
  const tally = { frames: 0, differ: 0, rust: 0, three: 0, n: 0 };
  const retime = () => void (tally.rust = tally.three = tally.n = 0);
  const sync = () => {
    out("blobs").textContent = blobs.value;
    out("iso").textContent = iso.value;
    rs.isolation = js.isolation = Number(iso.value);
    retime();
    view.draw();
  };
  for (const el of [blobs, iso, floor]) el.addEventListener("input", sync);
  seg(box, "res", (v) => {
    resolution = Number(v);
    rs.init(resolution);
    js.init(resolution);
    retime();
    view.draw();
  });
  const play = $<HTMLButtonElement>(box, "[data-play]");
  const setPlaying = (on: boolean) => {
    view.state.playing = on;
    play.setAttribute("aria-pressed", String(on));
    $(play, "span").textContent = on ? "Pause" : "Play";
  };
  play.addEventListener("click", () => setPlaying(!view.state.playing));

  const fill = (target: Three, isRust: boolean, time: number) => fillField(target, isRust, time, Number(blobs.value), floor.checked, colours);

  function frame(t: number) {
    const time = 0.6 * t + 4;
    let s = performance.now();
    fill(rs, true, time);
    const vertices = rs.update(false);
    rs.copyActivePositions(pos);
    rs.copyActiveNormals(nor);
    rs.copyActiveColors(col);
    const rustMs = performance.now() - s;
    s = performance.now();
    fill(js, false, time);
    js.update();
    const threeMs = performance.now() - s;

    const n = vertices * 3;
    for (const a of Object.values(attrs)) {
      a.clearUpdateRanges();
      a.addUpdateRange(0, n);
      a.needsUpdate = true;
    }
    geometry.setDrawRange(0, vertices);
    mesh.rotation.y = t * 0.25;
    // Narrow views step back so the blobs stay in frame.
    camera.position.set(0, 0.8, camera.aspect < 1.3 ? 4.7 : 3.6);
    camera.lookAt(0, 0.15, 0);

    const same = js.count === vertices && sameBits(pos, js.positionArray, n) && sameBits(nor, js.normalArray, n) && sameBits(col, js.colorArray, n);
    tally.frames++;
    if (!same) tally.differ++;
    tally.rust += rustMs;
    tally.three += threeMs;
    tally.n++;
    if (tally.frames % 6 === 1 || !view.state.playing) {
      read("tris").textContent = Math.round(vertices / 3).toLocaleString("en-US");
      read("ms").textContent = `${(tally.rust / tally.n).toFixed(2)} ms`;
      box.dataset.threeMs = (tally.three / tally.n).toFixed(3);
      read("frames").textContent = `${tally.frames.toLocaleString("en-US")} frames compared · ${tally.differ.toLocaleString("en-US")} differ`;
      read("hr").textContent = hex(fnv(col, n, fnv(nor, n, fnv(pos, n))));
      read("hj").textContent = hex(fnv(js.colorArray, n, fnv(js.normalArray, n, fnv(js.positionArray, n))));
      box.dataset.same = String(tally.differ === 0);
      read("same").textContent = tally.differ === 0 ? "Bit for bit the same as Three.js" : `${tally.differ} frames differ from Three.js`;
    }
  }

  view.use(scene, camera);
  sync();
  if (reduced) setPlaying(false);
  box.dataset.running = "";
}
