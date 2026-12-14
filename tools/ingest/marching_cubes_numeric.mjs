/**
 * Closed numeric body of the pinned r186 MarchingCubes.update triangulation.
 * The build-time compiler lowers this entire body to one import-free Wasm call.
 * Fixed cube edges, endpoints and vector channels expand during compilation.
 * Only grid traversal and the live triangle table remain runtime loops.
 *
 * Arrays are independent, fixed, unshared storage. All floating arrays,
 * INCLUDING the three edge lists, are Float32Array; tables are Int32Array.
 * Number arithmetic and every intermediate Float32 store retain source order.
 * Loop order is z/y/x, edges 0..11, then the upstream triangle-table order.
 * The caller supplies the ORIGINAL edge lists and normal cache, not substitutes:
 * they retain stale entries across calls, including after public table edits.
 *
 * This body does not own public objects, materials, upload versions or callbacks.
 * Normal modes 0/1 use the live cache for smooth/flat shading. Modes 2/3
 * use two endpoint triples and a 16-point touch mask per following Float32.
 * The adapter verifies zero X sentinels before selecting these latter modes.
 * The guarded adapter must retain original JS for aliases/accessors/unsupported
 * storage. Capacity/bounds/fuel failures abort private execution before publish.
 * No mesh welding, normal normalization, new topology or speedup is implied.
 *
 * Algorithm reference: Three.js r186 148ef33ecb6d2502ff796d4554abd1549c95d519,
 * examples/jsm/objects/MarchingCubes.js (MIT, see MARCHING_CUBES.md).
 */
// Orient each edge in the same positive-axis direction as upstream VIntX/Y/Z.
// Reversing one is algebraically equivalent but can round differently.
const edges = [
  [0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1],
  [0, 0, 1, 0], [1, 0, 1, 1], [0, 1, 1, 0], [0, 0, 1, 1],
  [0, 0, 0, 2], [1, 0, 0, 2], [1, 1, 0, 2], [0, 1, 0, 2],
];
const components = [0, 1, 2];

function edgeSource([cx, cy, cz, axis], edge) {
  const coordinates = [cx ? 'fx2' : 'fx', cy ? 'fy2' : 'fy', cz ? 'fz2' : 'fz'];
  return `if ((bits & ${1 << edge}) !== 0) {
    const a = q + ${cx} + ${cy} * yd + ${cz} * zd;
    const b = a + ${['1', 'yd', 'zd'][axis]};
    ${['a', 'b'].map((point, endpoint) => `{
      const point = ${point};
      const at = compactNormals ? ${endpoint * 3} : point * 3;
      // Upstream's sentinel is ONLY the X component. Preserve zero gradients.
      if (compactNormals || normalCache[at] === 0) {
        normalCache[at] = field[point - 1] - field[point + 1];
        normalCache[at + 1] = field[point - yd] - field[point + yd];
        normalCache[at + 2] = field[point - zd] - field[point + zd];
        if (compactNormals) {
          const word = 6 + (point >>> 4);
          normalCache[word] = normalCache[word] | (1 << (point & 15));
        }
      }
    }`).join('\n')}
    const mu = (isolation - field[a]) / (field[b] - field[a]);
    const at = ${edge * 3}, a3 = a * 3, b3 = b * 3;
    ${coordinates.map((value, component) =>
      `vlist[at + ${component}] = ${component === axis ? value + ' + mu * delta' : value};`).join('\n')}
    const normalA = compactNormals ? 0 : a3, normalB = compactNormals ? 3 : b3;
    ${components.map(component => `nlist[at + ${component}] = normalCache[normalA + ${component}] +
      (normalCache[normalB + ${component}] - normalCache[normalA + ${component}]) * mu;`).join('\n')}
    // Disabled vertex colors still retain the final private edge history.
    if (enableColors === -1) {
      clist[at] = a;
      clist[at + 1] = b;
    } else {
      ${components.map(component => `clist[at + ${component}] = palette[a3 + ${component}] +
        (palette[b3 + ${component}] - palette[a3 + ${component}]) * mu;`).join('\n')}
    }
  }`;
}

/** Source generation specializes only the fixed topology of one cube. Grid
 * sizes, modes, fields, edge/triangle tables and private histories stay live. */
export function marchingCubesKernelSource() {
  return `function triangulateMarchingCubes(
  field, normalCache, palette, position, normal, uv, color,
  vlist, nlist, clist, edgeTable, triTable,
  size, size2, halfsize, delta, yd, zd, isolation,
  flatShading, enableUvs, enableColors, cells, gridOrigin,
) {
  let count = 0;
  const end = size - 2;
  // A live table edit can make even a uniform cube update the edge lists.
  // In that case consume every cube in the original order.
  const indexed = cells.length > 0 && edgeTable[0] === 0 && edgeTable[255] === 0;
  let next = 0;
  const compactNormals = flatShading === 2 || flatShading === 3 ? 1 : 0;
  const flatNormals = flatShading === 1 || flatShading === 3 ? 1 : 0;
  for (let z = 1; z < end; z++) {
    const zOffset = size2 * z;
    const fz = (z - halfsize) / halfsize;
    for (let y = 1; y < end; y++) {
      const yOffset = zOffset + size * y;
      const fy = (y - halfsize) / halfsize;
      // Adjacent cubes share one face. Classify that face once and carry its
      // four bits to the next cube. The field is read-only for this transaction.
      const first = yOffset + 1;
      let left = 0;
      if (!indexed) {
        if (field[first] < isolation) left += 1;
        if (field[first + yd] < isolation) left += 8;
        if (field[first + zd] < isolation) left += 16;
        if (field[first + yd + zd] < isolation) left += 128;
      }
      for (let x = 1; x < end; x++) {
        let cube = left;
        if (indexed) {
          const cell = cells[next];
          if (cell === -1) return count;
          x = (cell >>> 8) - yOffset;
          if (x >= end) break;
          cube = cell & 255;
          next++;
        } else {
          const right = yOffset + x + 1;
          left = 0;
          if (field[right] < isolation) { cube += 2; left += 1; }
          if (field[right + yd] < isolation) { cube += 4; left += 8; }
          if (field[right + zd] < isolation) { cube += 32; left += 16; }
          if (field[right + yd + zd] < isolation) { cube += 64; left += 128; }
        }
        const bits = edgeTable[cube];
        if (bits === 0) continue;
        // Geometry coordinates stay global. Only storage indices are relative.
        const q = yOffset + x - gridOrigin;
        const fx = (x - halfsize) / halfsize;
        const fx2 = fx + delta, fy2 = fy + delta, fz2 = fz + delta;
        ${edges.map(edgeSource).join('\n')}
        const row = cube << 4;
        for (let entry = 0; triTable[row + entry] !== -1; entry += 3) {
          const o1 = 3 * triTable[row + entry];
          const o2 = 3 * triTable[row + entry + 1];
          const o3 = 3 * triTable[row + entry + 2];
          const at = count * 3;
          ${components.map(component => `{
            position[at + ${component}] = vlist[o1 + ${component}];
            position[at + 3 + ${component}] = vlist[o2 + ${component}];
            position[at + 6 + ${component}] = vlist[o3 + ${component}];
            if (flatNormals) {
              const mean = (nlist[o1 + ${component}] + nlist[o2 + ${component}] + nlist[o3 + ${component}]) / 3;
              normal[at + ${component}] = mean;
              normal[at + 3 + ${component}] = mean;
              normal[at + 6 + ${component}] = mean;
            } else {
              normal[at + ${component}] = nlist[o1 + ${component}];
              normal[at + 3 + ${component}] = nlist[o2 + ${component}];
              normal[at + 6 + ${component}] = nlist[o3 + ${component}];
            }
            if (enableColors === 1) {
              color[at + ${component}] = clist[o1 + ${component}];
              color[at + 3 + ${component}] = clist[o2 + ${component}];
              color[at + 6 + ${component}] = clist[o3 + ${component}];
            }
          }`).join('\n')}
          if (enableUvs === 1) {
            const atUv = count * 2;
            uv[atUv] = vlist[o1];
            uv[atUv + 1] = vlist[o1 + 2];
            uv[atUv + 2] = vlist[o2];
            uv[atUv + 3] = vlist[o2 + 2];
            uv[atUv + 4] = vlist[o3];
            uv[atUv + 5] = vlist[o3 + 2];
          }
          count += 3;
        }
      }
    }
  }
  return count;
}`;
}
