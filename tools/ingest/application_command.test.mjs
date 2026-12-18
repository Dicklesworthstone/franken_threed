// `f3d build` runs this adapter. Its renderer and numeric options must reach the build
// exactly as cli.mjs delivers them, and bad values must fail before any output.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const adapter = path.join(here, "application_command.mjs");
const three = path.resolve(here, "../../upstream/three.js");

const BOX = `import * as THREE from 'three';
const renderer = new THREE.WebGLRenderer({canvas: document.getElementById('c')});
const scene = new THREE.Scene();
scene.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial()));
renderer.setAnimationLoop(() => renderer.render(scene, new THREE.PerspectiveCamera()));`;

// Metaballs, so both numeric options have something to act on.
const BLOB = `import * as THREE from 'three';
import { MarchingCubes } from 'three/addons/objects/MarchingCubes.js';
const renderer = new THREE.WebGLRenderer({canvas: document.getElementById('c')});
const scene = new THREE.Scene();
const blob = new MarchingCubes(28, new THREE.MeshStandardMaterial(), true, true, 20000);
scene.add(blob);
renderer.setAnimationLoop((t) => {
  blob.reset();
  for (let i = 0; i < 4; i++) blob.addBall(0.5 + 0.3 * Math.sin(t / 900 + i), 0.5, 0.5 + 0.3 * Math.cos(t / 700 + i), 0.5, 12);
  blob.update();
  renderer.render(scene, new THREE.PerspectiveCamera());
});`;

function page(main = BOX) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-application-command-"));
  fs.symlinkSync(three, path.join(root, "three"), "dir");
  fs.writeFileSync(path.join(root, "index.html"), `<canvas id="c"></canvas>
<script type="importmap">{"imports":{"three":"./three/build/three.module.js","three/addons/":"./three/examples/jsm/"}}</script>
<script type="module" src="main.mjs"></script>`);
  fs.writeFileSync(path.join(root, "main.mjs"), main);
  return root;
}

/** Every emitted file, by path relative to the output directory. */
function emitted(dir) {
  const out = new Map();
  const walk = (d) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) walk(p);
      else out.set(path.relative(dir, p), fs.readFileSync(p));
    }
  };
  walk(dir);
  return out;
}
const sameFiles = (a, b) => a.size === b.size && [...a].every(([name, bytes]) => b.get(name)?.equals(bytes));

const facade = (dir) => {
  const runtime = fs.readdirSync(dir).find((f) => f.startsWith("f3d-renderer-runtime-"));
  return fs.readFileSync(path.join(dir, runtime), "utf8").match(/createWebGLRendererClass\(F3D_THREE, \{.*\}\);/)?.[0];
};

const OPTIONS = ["--visual-preset", "cinematic", "--render-scale", "0.75", "--dof-focus", "4", "--dof-fstop", "2.8",
  "--visual-hiz-cull", "auto", "--visual-motion-blur", "0.5", "--agx-look", "punchy", "--visual-staging", "ground",
  "--sky-backdrop", "--visual-adaptive-governor", "--visual-idle-refine", "off", "--visual-shader-f16", "auto"];

test("f3d build hands every renderer option to a routed build, as cli.mjs does", () => {
  const root = page(), out = path.join(root, "dist"), legacy = path.join(root, "legacy");
  const built = spawnSync(process.execPath, [adapter, "build", "json", path.join(root, "index.html"), "--out", out,
    "--route-webgl-renderer", ...OPTIONS], { encoding: "utf8" });
  assert.equal(built.status, 0, built.stderr);
  const { application } = JSON.parse(built.stdout);
  assert.equal(application.renderer_route.routed, true);
  assert.equal(application.visual_preset, "cinematic");
  assert.deepEqual(application.visual_options, {
    visualStaging: "ground", agxLook: "punchy", dof: { enabled: true, focusDistance: 4, fStop: 2.8 },
    renderScale: 0.75, idleRefine: false, shaderF16: "auto", adaptiveGovernor: true, motionBlur: 0.5,
    hizCulling: true, skyBackdrop: true,
  });
  const routed = facade(out);
  for (const literal of ['visualPreset: "cinematic"', "skyBackdrop: true", 'visualStaging: "ground"', 'agxLook: "punchy"',
    '"focusDistance":4,"fStop":2.8', "renderScale: 0.75", "idleRefine: false", 'shaderF16: "auto"',
    "adaptiveGovernor: true", "motionBlur: 0.5", "hizCulling: true"])
    assert.ok(routed.includes(literal), `${literal} missing from ${routed}`);

  const old = spawnSync(process.execPath, [path.join(here, "cli.mjs"), "--entry", path.join(root, "index.html"),
    "--build-app", legacy, "--route-webgl-renderer", ...OPTIONS], { encoding: "utf8" });
  assert.equal(old.status, 0, old.stderr);
  assert.equal(facade(legacy), routed);
});

test("f3d build emits what cli.mjs emits for the numeric options, and each option counts", () => {
  const root = page(BLOB), entry = path.join(root, "index.html");
  const build = (name, args) => {
    const out = path.join(root, name);
    const result = spawnSync(process.execPath, [adapter, "build", "json", entry, "--out", out, ...args], { encoding: "utf8" });
    assert.equal(result.status, 0, result.stderr);
    return emitted(out);
  };
  const NUMERIC = ["--specialize-numeric", "--specialize-library-all", "--marching-cubes-kernels", "fields"];
  const both = build("both", NUMERIC);
  const old = spawnSync(process.execPath, [path.join(here, "cli.mjs"), "--entry", entry, "--build-app", path.join(root, "legacy"), ...NUMERIC],
    { encoding: "utf8" });
  assert.equal(old.status, 0, old.stderr);
  assert.ok(sameFiles(both, emitted(path.join(root, "legacy"))), "f3d build and cli.mjs emitted different files");

  // Equal output would prove nothing if the options were ignored: dropping either one must change it.
  assert.ok(!sameFiles(both, build("reachable", ["--specialize-numeric", "--marching-cubes-kernels", "fields"])),
    "--specialize-library-all changed nothing");
  assert.ok(!sameFiles(both, build("no-kernels", ["--specialize-numeric", "--specialize-library-all", "--marching-cubes-kernels", "none"])),
    "--marching-cubes-kernels changed nothing");
});

test("f3d build refuses bad renderer options before writing anything", () => {
  const root = page();
  const cases = [
    [["--render-scale", "2"], /--render-scale expects a number from 0.5 to 1/],
    [["--render-scale", "0.5x"], /--render-scale expects/],
    [["--visual-hiz-cull", "maybe"], /--visual-hiz-cull expects auto, off/],
    [["--agx-look", "loud"], /--agx-look expects none, medium-high, punchy/],
    [["--dof-fstop", "2"], /--dof-fstop requires --dof-focus/],
    [["--dof-focus", "0.05"], /--dof-focus expects a number above 0.05/],
    [["--visual-motion-blur", "3"], /--visual-motion-blur expects on, off or a shutter scale/],
    [["--specialize-library-all"], /--specialize-library-all requires --specialize-numeric/],
    [["--marching-cubes-kernels", "fields"], /--marching-cubes-kernels requires --specialize-numeric/],
    [["--visual-preset", "parity", "--render-scale", "0.75"], /F3D_RENDER_SCALE_PRESET/],
    [["--visual-preset", "parity", "--dof-focus", "3"], /F3D_DOF_PRESET/],
    [["--visual-preset", "studio", "--sky-backdrop"], /F3D_SKY_BACKDROP_PRESET/],
  ];
  cases.forEach(([args, message], i) => {
    const out = path.join(root, `out-${i}`);
    const preset = args.includes("--visual-preset") ? [] : ["--visual-preset", "studio"];
    const result = spawnSync(process.execPath, [adapter, "build", "json", path.join(root, "index.html"), "--out", out,
      "--route-webgl-renderer", ...preset, ...args], { encoding: "utf8" });
    assert.equal(result.status, 1, args.join(" "));
    assert.match(result.stderr, message);
    assert.equal(fs.existsSync(out), false, `${args.join(" ")} left output behind`);
  });
});
