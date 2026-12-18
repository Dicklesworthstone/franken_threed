/**
 * The Rust figures tell visitors that FrankenThreeD's Wasm kernels match Three.js r186 bit for bit. These
 * tests run the same package and the same stock code outside the browser, so a rebuilt package that drifts
 * fails here before the page says something untrue.
 */
import { plugin } from "bun";
import { beforeAll, describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { initSync, F3dMarchingCubes, F3dTransformHierarchy } from "../../out/browser-probe/f3d_runtime.js";
import { fillField, MAX_POLYS, PALETTE } from "./figures/cubes";

const repo = resolve(import.meta.dir, "../..");
const threePath = resolve(repo, "upstream/three.js/build/three.module.js");
// The stock addons import 'three'; point that at the pinned build.
plugin({ name: "three", setup: (b) => void b.onResolve({ filter: /^three$/ }, () => ({ path: threePath })) });

let THREE: any;
let MarchingCubes: any;
beforeAll(async () => {
  initSync({ module: readFileSync(resolve(repo, "out/browser-probe/f3d_runtime_bg.wasm")) });
  THREE = await import(threePath);
  ({ MarchingCubes } = await import(resolve(repo, "upstream/three.js/examples/jsm/objects/MarchingCubes.js")));
});

const bits = (a: Float32Array, n: number) => new Uint32Array(a.buffer, a.byteOffset, n);

describe("marching cubes figure", () => {
  for (const [resolution, count, floor] of [
    [28, 12, false],
    [56, 24, true],
  ] as const) {
    test(`Rust and MarchingCubes.js agree on every bit at ${resolution}³ with ${count} balls${floor ? " and the floor" : ""}`, () => {
      const colours = PALETTE.map((c) => new THREE.Color(c));
      const rs = new F3dMarchingCubes(resolution, false, true, MAX_POLYS);
      const js = new MarchingCubes(resolution, new THREE.MeshBasicMaterial(), false, true, MAX_POLYS);
      const out = { pos: new Float32Array(MAX_POLYS * 9), nor: new Float32Array(MAX_POLYS * 9), col: new Float32Array(MAX_POLYS * 9) };
      for (let frame = 0; frame < 40; frame++) {
        const time = 4 + frame * 0.37;
        fillField(rs, true, time, count, floor, colours);
        fillField(js, false, time, count, floor, colours);
        const vertices = rs.update(false);
        js.update();
        expect(vertices).toBe(js.count);
        expect(vertices).toBeGreaterThan(0);
        rs.copyActivePositions(out.pos);
        rs.copyActiveNormals(out.nor);
        rs.copyActiveColors(out.col);
        const n = vertices * 3;
        expect(bits(out.pos, n)).toEqual(bits(js.positionArray, n));
        expect(bits(out.nor, n)).toEqual(bits(js.normalArray, n));
        expect(bits(out.col, n)).toEqual(bits(js.colorArray, n));
      }
      rs.free();
    });
  }
});

describe("scene graph figure", () => {
  test("Rust re-solves only the moved subtree and equals updateMatrixWorld exactly", () => {
    const N = 1023;
    const nodes: any[] = [];
    const parents = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      const o = new THREE.Object3D();
      parents[i] = i ? Math.floor((i - 1) / 2) : -1;
      o.position.set(0, i ? 1 : -1.35, 0);
      o.rotation.set(0.1 * Math.sin(i), 2.4 * i, (i % 2 ? 1 : -1) * 0.45);
      o.scale.setScalar(i ? 0.75 : -0.8); // a negative scale at the root, as the repository's suite uses
      if (i) nodes[parents[i]!].add(o);
      nodes.push(o);
    }
    nodes[0].updateMatrixWorld(true);
    const locals = new Float64Array(N * 16);
    nodes.forEach((o, i) => locals.set(o.matrix.elements, i * 16));
    const tree = new F3dTransformHierarchy(parents, locals, new Float64Array(0), new Uint8Array(0));
    const same = (revision: bigint) => {
      const w = tree.worldMatrices(revision);
      return nodes.every((o, i) => o.matrixWorld.elements.every((v: number, k: number) => Object.is(v, w[i * 16 + k])));
    };
    expect(same(tree.solve())).toBe(true);
    for (const [node, size] of [
      [5, 255],
      [40, 31],
      [1, 511],
    ] as const) {
      nodes[node].rotation.z += 0.3;
      nodes[node].updateMatrix();
      nodes[0].updateMatrixWorld(true);
      tree.setLocalMatrices(new Uint32Array([node]), new Float64Array(nodes[node].matrix.elements));
      const revision = tree.solve();
      expect(tree.solveStats()[0]).toBe(size);
      expect(same(revision)).toBe(true);
    }
    tree.solve();
    expect(tree.solveStats()[0]).toBe(0);
    tree.free();
  });
});
