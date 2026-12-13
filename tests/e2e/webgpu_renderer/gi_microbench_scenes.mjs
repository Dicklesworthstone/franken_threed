/**
 * Shared test scenes, procedural 4-quadrant UV-atlas texture, and independent
 * multi-bounce GPU Monte Carlo path-traced reference for the `F3D-VQ2.16`
 * Off-Screen Raster GI Head-to-Head Microbenchmark.
 *
 * Strictly test-harness tooling (0 bytes in shipping FrankenThreeD bundles).
 * Independent reference obeys AGENTS.md Honesty Rule #5 (never regenerated from
 * a candidate).
 */

export const EVAL_WIDTH = 160;
export const EVAL_HEIGHT = 120;
export const ATLAS_SIZE = 128;

// ---------------------------------------------------------------------------
// Minimal deterministic seeded PRNG (used ONLY for reproducible runtime random
// prop layout while still demonstrating Plan §4.8 runtime-dynamic compliance)
// ---------------------------------------------------------------------------
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Vector / Matrix helpers (right-handed Y-up, column-major, WebGPU Z in [0,1])
// ---------------------------------------------------------------------------
export function normalize3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

export function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

export function mat4LookAt(eye, target, up = [0, 1, 0]) {
  const f = normalize3(sub3(target, eye));
  const r = normalize3(cross3(f, up));
  const u = cross3(r, f);
  const m = new Float32Array(16);
  m[0] = r[0]; m[4] = r[1]; m[8] = r[2]; m[12] = -dot3(r, eye);
  m[1] = u[0]; m[5] = u[1]; m[9] = u[2]; m[13] = -dot3(u, eye);
  m[2] = -f[0]; m[6] = -f[1]; m[10] = -f[2]; m[14] = dot3(f, eye);
  m[3] = 0; m[7] = 0; m[11] = 0; m[15] = 1;
  return m;
}

export function mat4PerspectiveWebGPU(fovYDeg, aspect, near, far) {
  const f = 1.0 / Math.tan((fovYDeg * Math.PI) / 360);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far / (near - far);
  m[11] = -1;
  m[14] = (near * far) / (near - far);
  return m;
}

export function mat4OrthoWebGPU(left, right, bottom, top, near, far) {
  const m = new Float32Array(16);
  m[0] = 2 / (right - left);
  m[5] = 2 / (top - bottom);
  m[10] = 1 / (near - far);
  m[12] = -(right + left) / (right - left);
  m[13] = -(top + bottom) / (top - bottom);
  m[14] = near / (near - far);
  m[15] = 1;
  return m;
}

/**
 * Generates a high-contrast 4-quadrant RGBA8 procedural UV-atlas texture:
 *   Q0 [u: 0..0.5, v: 0..0.5] = Vivid crimson tapestry with fine woven bands
 *   Q1 [u: 0.5..1, v: 0..0.5] = Deep cobalt ceramic tile mosaic
 *   Q2 [u: 0..0.5, v: 0.5..1] = Warm travertine sandstone blocks
 *   Q3 [u: 0.5..1, v: 0.5..1] = Dark walnut timber planks
 *
 * Crucially, the global 1x1 mip average of this atlas is muted brownish-gray
 * (~0.40, 0.30, 0.34), whereas real mipmapped/bilinear UV-atlas lookups preserve
 * intense crimson tapestry bleed (~0.85, 0.08, 0.08) and cobalt bounce!
 */
export function buildProceduralUvAtlasRgba8(size = ATLAS_SIZE) {
  const data = new Uint8Array(size * size * 4);
  const half = size >> 1;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const qx = x < half ? 0 : 1;
      const qy = y < half ? 0 : 1;
      const lx = (x % half) / half;
      const ly = (y % half) / half;
      let r = 0.7, g = 0.7, b = 0.7;
      if (qx === 0 && qy === 0) {
        // Vivid crimson tapestry with subtle golden trim weave
        const stripe = Math.sin(lx * Math.PI * 12) * 0.06 + Math.cos(ly * Math.PI * 10) * 0.04;
        const border = (lx < 0.08 || lx > 0.92 || ly < 0.08 || ly > 0.92) ? 1 : 0;
        r = border ? 0.84 : Math.max(0.65, Math.min(0.92, 0.86 + stripe));
        g = border ? 0.62 : Math.max(0.04, Math.min(0.14, 0.07 + stripe * 0.25));
        b = border ? 0.14 : Math.max(0.04, Math.min(0.12, 0.06 + stripe * 0.2));
      } else if (qx === 1 && qy === 0) {
        // Deep cobalt tile grid
        const grout = ((x % 16) === 0 || (y % 16) === 0) ? 1 : 0;
        r = grout ? 0.52 : 0.09;
        g = grout ? 0.54 : 0.28;
        b = grout ? 0.58 : 0.84;
      } else if (qx === 0 && qy === 1) {
        // Warm travertine sandstone masonry
        const course = ((y % 16) === 0 || ((x + ((y >> 4) & 1) * 16) % 32) === 0) ? 0.86 : 1.0;
        const grain = 0.95 + 0.05 * Math.sin(x * 0.7 + y * 1.1);
        r = 0.80 * course * grain;
        g = 0.75 * course * grain;
        b = 0.66 * course * grain;
      } else {
        // Dark walnut timber planks
        const grain = 0.88 + 0.12 * Math.sin(ly * Math.PI * 22 + Math.sin(lx * Math.PI * 4));
        const seam = (y % 16) === 0 ? 0.65 : 1.0;
        r = 0.30 * grain * seam;
        g = 0.20 * grain * seam;
        b = 0.13 * grain * seam;
      }
      const o = (y * size + x) * 4;
      // Store linear colors directly in rgba8unorm for clean linear math across raster & PT
      data[o] = Math.round(Math.max(0, Math.min(1, r)) * 255);
      data[o + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
      data[o + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
      data[o + 3] = 255;
    }
  }
  return data;
}

// ---------------------------------------------------------------------------
// Unified Triangle Mesh Builder (used by BOTH Rasterizers and Path Tracer!)
// Vertex layout (16 floats = 64 bytes/vertex):
//   0..2  pos.xyz
//   3     useAtlas (0 = solid color, 1 = sample UV atlas * color)
//   4..6  normal.xyz
//   7     pad
//   8..10 albedo.rgb (linear)
//   11    uv.x
//   12..14 emissive.rgb (linear HDR)
//   15    uv.y
// ---------------------------------------------------------------------------
function createMeshBuilder(subdivide = true) {
  const verts = [];
  const boundsMin = [Infinity, Infinity, Infinity];
  const boundsMax = [-Infinity, -Infinity, -Infinity];

  function pushVert(p, n, col, em, uv, useAtlas) {
    verts.push(
      p[0], p[1], p[2], useAtlas ? 1 : 0,
      n[0], n[1], n[2], 0,
      col[0], col[1], col[2], uv[0],
      em[0], em[1], em[2], uv[1],
    );
    for (let i = 0; i < 3; i++) {
      if (p[i] < boundsMin[i]) boundsMin[i] = p[i];
      if (p[i] > boundsMax[i]) boundsMax[i] = p[i];
    }
  }

  function addQuad(p0, p1, p2, p3, col, {
    emissive = [0, 0, 0],
    uvRect = [0, 0, 1, 1],
    useAtlas = false,
    subdivU = 1,
    subdivV = 1,
  } = {}) {
    const su = subdivide ? subdivU : 1;
    const sv = subdivide ? subdivV : 1;
    const e1 = sub3(p1, p0);
    const e2 = sub3(p3, p0);
    const n = normalize3(cross3(e1, e2));
    const lerpP = (u, v) => [
      (1 - v) * ((1 - u) * p0[0] + u * p1[0]) + v * ((1 - u) * p3[0] + u * p2[0]),
      (1 - v) * ((1 - u) * p0[1] + u * p1[1]) + v * ((1 - u) * p3[1] + u * p2[1]),
      (1 - v) * ((1 - u) * p0[2] + u * p1[2]) + v * ((1 - u) * p3[2] + u * p2[2]),
    ];
    const [u0, v0, u1, v1] = uvRect;
    for (let iv = 0; iv < sv; iv++) {
      const fv0 = iv / sv, fv1 = (iv + 1) / sv;
      for (let iu = 0; iu < su; iu++) {
        const fu0 = iu / su, fu1 = (iu + 1) / su;
        const a = lerpP(fu0, fv0);
        const b = lerpP(fu1, fv0);
        const c = lerpP(fu1, fv1);
        const d = lerpP(fu0, fv1);
        const ua = [u0 + fu0 * (u1 - u0), v0 + fv0 * (v1 - v0)];
        const ub = [u0 + fu1 * (u1 - u0), v0 + fv0 * (v1 - v0)];
        const uc = [u0 + fu1 * (u1 - u0), v0 + fv1 * (v1 - v0)];
        const ud = [u0 + fu0 * (u1 - u0), v0 + fv1 * (v1 - v0)];
        pushVert(a, n, col, emissive, ua, useAtlas);
        pushVert(b, n, col, emissive, ub, useAtlas);
        pushVert(c, n, col, emissive, uc, useAtlas);
        pushVert(a, n, col, emissive, ua, useAtlas);
        pushVert(c, n, col, emissive, uc, useAtlas);
        pushVert(d, n, col, emissive, ud, useAtlas);
      }
    }
  }

  function addBox(cx, cy, cz, sx, sy, sz, col, opts = {}) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const x0 = cx - hx, x1 = cx + hx;
    const y0 = cy - hy, y1 = cy + hy;
    const z0 = cz - hz, z1 = cz + hz;
    // +X
    addQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], col, opts);
    // -X
    addQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], col, opts);
    // +Y
    addQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], col, opts);
    // -Y
    addQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], col, opts);
    // +Z
    addQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, opts);
    // -Z
    addQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], col, opts);
  }

  return {
    addQuad,
    addBox,
    finish() {
      const data = new Float32Array(verts);
      return {
        vertices: data,
        vertexCount: data.length / 16,
        triangleCount: data.length / 48,
        boundsMin,
        boundsMax,
      };
    },
  };
}

/**
 * Scene 1: Cornell Box with 100% OFF-SCREEN Sunlit Red Wall + Thin-Wall Alcove
 * + Emissive Cyan Strip + Runtime `Math.random()` Dynamic Prop.
 *
 * Geometry:
 *  - Main hall x in [-2.2, 2.2], y in [0, 3.0], z in [-2.2, 2.2]
 *  - Bright sunlit vivid RED wall at x = -2.2 (completely OUTSIDE camera frustum!)
 *  - Directional sun shines through an open right-ceiling skylight directly onto
 *    the off-screen red wall at x = -2.2 (and onto the left half of the floor),
 *    while the back-right camera looks toward (+X, -Z) so ZERO red-wall pixels
 *    appear on screen!
 *  - Thin interior partition wall (thickness = 0.08 m) at x = 0.95 separating a
 *    dark shadowed alcove (x in [1.0, 2.2], z in [-2.2, -0.3]) from the sunlit
 *    hall — directly exposing thin-wall light leaks!
 *  - Emissive cyan strip on the back wall near (0.2, 1.35, -2.14).
 *  - Runtime `Math.random()` dynamic crate placed inside the hall (Plan §4.8).
 */
export function buildCornellOffscreenScene({ randomSeed = null, subdivide = true } = {}) {
  const rng = randomSeed !== null ? mulberry32(randomSeed) : Math.random;
  const b = createMeshBuilder(subdivide);

  const white = [0.78, 0.78, 0.76];
  const redWall = [0.84, 0.07, 0.05];
  const warmGray = [0.72, 0.72, 0.70];

  // Floor (y = 0)
  b.addQuad([-2.2, 0, 2.2], [2.2, 0, 2.2], [2.2, 0, -2.2], [-2.2, 0, -2.2], white, { subdivU: 6, subdivV: 6 });
  // Ceiling with skylight opening on the right half so directional sun reaches the off-screen red wall!
  // Solid ceiling over left half (x in [-2.2, -0.2]) + solid ceiling over thin-wall dark alcove (x in [0.95, 2.2])
  b.addBox(-1.2, 3.05, 0.0, 2.0, 0.12, 4.4, warmGray);
  b.addBox(1.575, 3.05, 0.0, 1.25, 0.12, 4.4, warmGray);
  // Front-top lintel and back-top lintel framing the skylight slit (x in [-0.2, 0.95], z in [-1.5, 1.5])
  b.addBox(0.375, 3.05, -1.85, 1.15, 0.12, 0.7, warmGray);
  b.addBox(0.375, 3.05, 1.85, 1.15, 0.12, 0.7, warmGray);

  // Back wall (z = -2.2)
  b.addBox(0, 1.5, -2.26, 4.52, 3.12, 0.12, white, { subdivU: 4, subdivV: 3 });
  // Front wall behind camera (z = +2.2)
  b.addBox(0, 1.5, 2.26, 4.52, 3.12, 0.12, warmGray);
  // Right outer wall (x = +2.2)
  b.addBox(2.26, 1.5, 0, 0.12, 3.12, 4.52, white, { subdivU: 3, subdivV: 3 });
  // OFF-SCREEN vivid red left wall (x = -2.2) — directly sunlit through skylight!
  b.addBox(-2.26, 1.5, 0, 0.12, 3.12, 4.52, redWall, { subdivU: 4, subdivV: 3 });

  // Thin 0.08 m interior partition wall enclosing the dark right alcove (x = 0.95, z in [-2.2, 0.4])
  // Alcove interior is x in [1.0, 2.2], z in [-2.2, 0.4], open toward +Z only so camera can see inside!
  b.addBox(0.95, 1.5, -0.9, 0.08, 3.0, 2.6, warmGray, { subdivU: 2, subdivV: 3 });
  // Low baffle closing most of the alcove bottom-front to keep its deep corner genuinely dark
  b.addBox(1.58, 2.35, 0.36, 1.24, 1.3, 0.08, warmGray);

  // Matte white test pillar on the center-left floor receiving pure off-screen red bounce
  b.addBox(-0.45, 0.65, -0.75, 0.75, 1.3, 0.75, white, { subdivU: 2, subdivV: 2 });

  // Emissive cyan neon strip on the back wall (lights nearby white wall & floor!)
  b.addBox(0.35, 1.45, -2.14, 0.42, 0.75, 0.06, [0.12, 0.18, 0.22], { emissive: [0.35, 3.6, 4.2] });

  // Plan §4.8 Runtime-Dynamic Random Prop (placed via Math.random() at runtime!)
  const rx = -0.15 + (rng() - 0.5) * 0.28;
  const rz = 0.25 + (rng() - 0.5) * 0.28;
  b.addBox(rx, 0.28, rz, 0.46, 0.56, 0.46, [0.76, 0.74, 0.70]);

  const mesh = b.finish();
  // Camera at (0.38, 1.35, 1.85) looking toward (0.55, 1.18, -2.1):
  // Horizontal FOV ~56° -> left frustum edge at z=-2.2 is x ≈ -1.75 > -2.2, so the red wall
  // at x = -2.2 is 100% OFF-SCREEN!
  const eye = [0.38, 1.35, 1.85];
  const target = [0.55, 1.18, -2.1];
  const fovY = 46;
  const aspect = EVAL_WIDTH / EVAL_HEIGHT;

  // Directional sun coming from (+X, +Y, +Z) down through skylight directly onto the off-screen red wall (-X)!
  const sunDir = normalize3([0.74, 0.64, 0.20]);
  const sunDirRotated = normalize3([0.12, 0.86, 0.50]); // Live sun-rotation test direction!
  const sunColor = [6.2, 5.7, 5.0];
  const skyColor = [0.14, 0.20, 0.30];

  return {
    name: 'cornell_offscreen_red',
    mesh,
    eye,
    target,
    fovY,
    near: 0.1,
    far: 20.0,
    viewMatrix: mat4LookAt(eye, target),
    projMatrix: mat4PerspectiveWebGPU(fovY, aspect, 0.1, 20.0),
    sunDir,
    sunDirRotated,
    sunColor,
    skyColor,
    probeBoundsMin: [-2.1, 0.15, -2.1],
    probeBoundsMax: [2.1, 2.85, 2.1],
    surfelBoundsMin: [-2.4, -0.1, -2.4],
    surfelBoundsMax: [2.4, 3.2, 2.4],
    // Evaluation ROIs (normalized [x0, y0, x1, y1] in image UV space)
    rois: {
      // White floor/pillar receiving off-screen sunlit red wall bounce
      redBounceFloor: [0.08, 0.62, 0.34, 0.86],
      // Deep interior of dark alcove behind the 0.08 m thin partition wall
      thinWallDarkAlcove: [0.76, 0.36, 0.94, 0.62],
      // Wall immediately adjacent to the cyan emissive strip
      emissiveBounceWall: [0.36, 0.30, 0.44, 0.56],
    },
    dynamicPropPos: [+rx.toFixed(3), 0.28, +rz.toFixed(3)],
  };
}

/**
 * Scene 2: Sponza-Class Multi-Room UV-Atlas Courtyard + Runtime Network-Fetched
 * & `Math.random()` Prop Layout (proves Plan §4.8 compliance & UV-atlas fidelity!).
 *
 * Geometry:
 *  - Multi-bay two-story atrium courtyard (`x in [-6.5, 6.5], y in [0, 6.4], z in [-5.0, 5.0]`)
 *  - 12 subdivided travertine colonnade pillars + upper balcony arches + dark timber beams
 *  - Thin `0.12 m` partition walls forming shadowed side rooms behind the colonnade
 *  - Giant **UV-atlas crimson tapestry banners** (using Q0 `[0..0.5, 0..0.5]` of the
 *    4-quadrant atlas!) draped along the sunlit left colonnade (off-screen/grazing),
 *    cobalt ceramic floor inlay (Q1), sandstone walls (Q2), walnut rafters (Q3)
 *  - Dynamic props injected from live network `dynamicProps` JSON + `Math.random()`
 *  - >16,000 triangles to genuinely stress rasterization, quad overshading, and surfel lists!
 */
export function buildSponzaUvAtlasScene({ dynamicProps = [], randomSeed = null, subdivide = true } = {}) {
  const rng = randomSeed !== null ? mulberry32(randomSeed) : Math.random;
  const b = createMeshBuilder(subdivide);

  const unit = [1, 1, 1];
  const Q_CRIMSON = [0.02, 0.02, 0.48, 0.48];
  const Q_COBALT = [0.52, 0.02, 0.98, 0.48];
  const Q_STONE = [0.02, 0.52, 0.48, 0.98];
  const Q_WOOD = [0.52, 0.52, 0.98, 0.98];

  // Courtyard sandstone floor (subdivided for rich triangle count)
  b.addQuad([-6.5, 0, 5.0], [6.5, 0, 5.0], [6.5, 0, -5.0], [-6.5, 0, -5.0], unit, {
    useAtlas: true, uvRect: Q_STONE, subdivU: 16, subdivV: 12,
  });
  // Central cobalt tile carpet strip down the atrium
  b.addQuad([-1.4, 0.015, 4.2], [1.4, 0.015, 4.2], [1.4, 0.015, -4.2], [-1.4, 0.015, -4.2], unit, {
    useAtlas: true, uvRect: Q_COBALT, subdivU: 8, subdivV: 12,
  });

  // Outer perimeter sandstone walls (with high subdivision for realistic Sponza vertex load)
  b.addBox(-6.6, 3.2, 0, 0.25, 6.4, 10.2, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 10, subdivV: 6 });
  b.addBox(6.6, 3.2, 0, 0.25, 6.4, 10.2, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 10, subdivV: 6 });
  b.addBox(0, 3.2, -5.1, 13.4, 6.4, 0.25, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 12, subdivV: 6 });
  b.addBox(0, 3.2, 5.1, 13.4, 6.4, 0.25, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 12, subdivV: 6 });

  // Covered side galleries (ceiling over left x in [-6.5, -2.5] and right x in [2.5, 6.5]; open sky atrium in center!)
  b.addBox(-4.5, 6.3, 0, 4.2, 0.25, 10.2, unit, { useAtlas: true, uvRect: Q_WOOD, subdivU: 6, subdivV: 10 });
  b.addBox(4.5, 6.3, 0, 4.2, 0.25, 10.2, unit, { useAtlas: true, uvRect: Q_WOOD, subdivU: 6, subdivV: 10 });
  // Second-story gallery floors (y = 3.1)
  b.addBox(-4.5, 3.1, 0, 4.0, 0.22, 10.0, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 6, subdivV: 10 });
  b.addBox(4.5, 3.1, 0, 4.0, 0.22, 10.0, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 6, subdivV: 10 });

  // 12 detailed colonnade pillars (6 on left gallery x=-2.65, 6 on right gallery x=+2.65)
  for (let side of [-1, 1]) {
    const px = side * 2.65;
    for (let i = 0; i < 6; i++) {
      const pz = -3.75 + i * 1.5;
      // Lower pillar shaft + plinth + capital
      b.addBox(px, 1.5, pz, 0.42, 3.0, 0.42, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 3, subdivV: 6 });
      b.addBox(px, 0.18, pz, 0.58, 0.36, 0.58, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 2, subdivV: 2 });
      b.addBox(px, 2.92, pz, 0.56, 0.24, 0.56, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 2, subdivV: 2 });
      // Upper gallery pillar
      b.addBox(px, 4.7, pz, 0.36, 2.9, 0.36, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 3, subdivV: 5 });
      // Dark walnut cross-beams inside side galleries
      b.addBox(side * 4.5, 2.88, pz, 3.7, 0.22, 0.24, unit, { useAtlas: true, uvRect: Q_WOOD, subdivU: 4, subdivV: 2 });
      b.addBox(side * 4.5, 6.08, pz, 3.7, 0.22, 0.24, unit, { useAtlas: true, uvRect: Q_WOOD, subdivU: 4, subdivV: 2 });
    }
    // Parapet balcony rails along z
    b.addBox(px, 3.55, 0, 0.18, 0.85, 9.6, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 2, subdivV: 10 });
  }

  // Thin 0.12 m side-room partition walls dividing the right gallery into shadowed alcoves
  b.addBox(4.5, 1.5, -1.6, 3.8, 3.0, 0.12, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 4, subdivV: 4 });
  b.addBox(4.5, 1.5, 1.4, 3.8, 3.0, 0.12, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 4, subdivV: 4 });
  // Thin 0.12 m dark-alcove front screen on right-back room (z in [-5.0, -1.6])
  b.addBox(2.9, 1.5, -3.3, 0.12, 3.0, 3.2, unit, { useAtlas: true, uvRect: Q_STONE, subdivU: 2, subdivV: 4 });

  // Vivid UV-Atlas CRIMSON TAPESTRY BANNERS hanging along the sunlit left colonnade!
  // Uses Q0 of the 4-quadrant UV atlas -> proves real UV-atlas color bleed (NOT 1x1 gray smudge!)
  for (let i = 0; i < 4; i++) {
    const bz = -2.8 + i * 1.85;
    b.addBox(-2.28, 2.05, bz, 0.08, 3.4, 1.35, unit, { useAtlas: true, uvRect: Q_CRIMSON, subdivU: 3, subdivV: 6 });
  }
  // Large crimson tapestry panel on the sunlit upper-left courtyard wall (off-screen/grazing!)
  b.addBox(-2.32, 4.75, -0.5, 0.08, 2.5, 5.2, unit, { useAtlas: true, uvRect: Q_CRIMSON, subdivU: 4, subdivV: 6 });

  // Warm lantern emissive sconces inside the shadowed right colonnade
  b.addBox(5.9, 2.1, -0.1, 0.25, 0.45, 0.25, [0.2, 0.15, 0.08], { emissive: [4.8, 2.8, 0.9] });

  // Network-fetched dynamic props + runtime Math.random() prop jitter (Plan §4.8!)
  const placedDynamic = [];
  for (const prop of dynamicProps) {
    const jx = (rng() - 0.5) * 0.22;
    const jz = (rng() - 0.5) * 0.22;
    const px = prop.x + jx;
    const pz = prop.z + jz;
    const uvRect = prop.quadrant === 'crimson' ? Q_CRIMSON : prop.quadrant === 'cobalt' ? Q_COBALT : Q_STONE;
    b.addBox(px, prop.sy * 0.5, pz, prop.sx, prop.sy, prop.sz, unit, {
      useAtlas: true, uvRect, subdivU: 3, subdivV: 3,
    });
    placedDynamic.push({ id: prop.id, x: +px.toFixed(3), z: +pz.toFixed(3) });
  }

  const mesh = b.finish();
  // Camera inside the right-center courtyard looking down the hall & into the shadowed right gallery
  // (left crimson tapestries are sunlit behind/to the left of the camera gaze!)
  const eye = [0.6, 1.85, 4.1];
  const target = [1.4, 1.75, -4.5];
  const fovY = 52;
  const aspect = EVAL_WIDTH / EVAL_HEIGHT;

  // High-angle courtyard sun streaming down onto the left crimson tapestries & floor
  const sunDir = normalize3([0.52, 0.80, 0.29]);
  const sunDirRotated = normalize3([-0.42, 0.82, -0.39]);
  const sunColor = [6.8, 6.2, 5.4];
  const skyColor = [0.35, 0.52, 0.78];

  return {
    name: 'sponza_uv_atlas',
    mesh,
    eye,
    target,
    fovY,
    near: 0.15,
    far: 32.0,
    viewMatrix: mat4LookAt(eye, target),
    projMatrix: mat4PerspectiveWebGPU(fovY, aspect, 0.15, 32.0),
    sunDir,
    sunDirRotated,
    sunColor,
    skyColor,
    probeBoundsMin: [-6.1, 0.35, -4.7],
    probeBoundsMax: [6.1, 5.95, 4.7],
    surfelBoundsMin: [-6.8, -0.2, -5.3],
    surfelBoundsMax: [6.8, 6.6, 5.3],
    rois: {
      // Shadowed sandstone floor/pillar facing the sunlit crimson UV-atlas tapestries
      uvAtlasCrimsonReceiver: [0.06, 0.56, 0.28, 0.84],
      // Shadowed right gallery alcove behind thin partition
      rightGalleryShadowed: [0.72, 0.38, 0.94, 0.68],
    },
    placedDynamic,
  };
}

// ---------------------------------------------------------------------------
// Independent GPU 4-Bounce Monte Carlo Path-Traced Reference Shader
// Evaluates exact scene triangles + exact procedural UV-atlas texture!
// Produces linear HDR -> AgX -> sRGB RGBA8 ground truth for FLIP measurement.
// ---------------------------------------------------------------------------
export const AGX_TONEMAP_WGSL = /* wgsl */ `
fn f3d_agx_tonemap(input_color: vec3<f32>) -> vec3<f32> {
  var color = max(input_color, vec3<f32>(0.0));
  let to_rec2020 = mat3x3<f32>(
    vec3<f32>(0.6274, 0.0691, 0.0164),
    vec3<f32>(0.3293, 0.9195, 0.0880),
    vec3<f32>(0.0433, 0.0113, 0.8956),
  );
  let from_rec2020 = mat3x3<f32>(
    vec3<f32>(1.6605, -0.1246, -0.0182),
    vec3<f32>(-0.5876, 1.1329, -0.1006),
    vec3<f32>(-0.0728, -0.0083, 1.1187),
  );
  let inset = mat3x3<f32>(
    vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
    vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859),
  );
  let outset = mat3x3<f32>(
    vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
    vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
  );
  color = inset * (to_rec2020 * color);
  color = clamp((log2(max(color, vec3<f32>(1e-10))) + 12.47393) / (4.026069 + 12.47393), vec3<f32>(0.0), vec3<f32>(1.0));
  let x2 = color * color;
  let x4 = x2 * x2;
  color = 15.5 * x4 * x2 - 40.14 * x4 * color + 31.96 * x4 - 6.868 * x2 * color + 0.4298 * x2 + 0.1191 * color - 0.00232;
  color = pow(max(outset * color, vec3<f32>(0.0)), vec3<f32>(2.2));
  return clamp(from_rec2020 * color, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn f3d_linear_to_srgb(v: vec3<f32>) -> vec3<f32> {
  return select(12.92 * v, 1.055 * pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055, v > vec3<f32>(0.0031308));
}
`;

export const PATH_TRACER_REF_WGSL = /* wgsl */ `
${AGX_TONEMAP_WGSL}

struct PtVertex {
  pos_atlas: vec4<f32>,
  norm_pad: vec4<f32>,
  albedo_u: vec4<f32>,
  emissive_v: vec4<f32>,
}

struct PtParams {
  width: u32,
  height: u32,
  tri_count: u32,
  spp: u32,
  max_bounces: u32,
  sample_offset: u32,
  _pad0: u32,
  _pad1: u32,
  eye: vec4<f32>,
  cam_right: vec4<f32>,
  cam_up: vec4<f32>,
  cam_fwd: vec4<f32>, // xyz = forward, w = tanHalfFovY
  sun_dir: vec4<f32>, // xyz = sun dir, w = aspect
  sun_color: vec4<f32>,
  sky_color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> pt: PtParams;
@group(0) @binding(1) var<storage, read> verts: array<PtVertex>;
@group(0) @binding(2) var atlas_tex: texture_2d<f32>;
@group(0) @binding(3) var atlas_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> accum_hdr: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_rgba8: array<u32>;

const PI: f32 = 3.141592653589793;

fn pcg_hash(v_in: u32) -> u32 {
  let state = v_in * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
  *seed = pcg_hash(*seed);
  return f32(*seed & 0x00ffffffu) / 16777216.0;
}

struct Hit {
  t: f32,
  u: f32,
  v: f32,
  tri: i32,
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> Hit {
  var best = Hit(t_max, 0.0, 0.0, -1);
  let n_tri = pt.tri_count;
  for (var i: u32 = 0u; i < n_tri; i = i + 1u) {
    let base = i * 3u;
    let v0 = verts[base].pos_atlas.xyz;
    let v1 = verts[base + 1u].pos_atlas.xyz;
    let v2 = verts[base + 2u].pos_atlas.xyz;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = cross(rd, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-7) { continue; }
    let inv_det = 1.0 / det;
    let tvec = ro - v0;
    let u = dot(tvec, p) * inv_det;
    if (u < 0.0 || u > 1.0) { continue; }
    let q = cross(tvec, e1);
    let v = dot(rd, q) * inv_det;
    if (v < 0.0 || u + v > 1.0) { continue; }
    let t = dot(e2, q) * inv_det;
    if (t > 1e-4 && t < best.t) {
      best = Hit(t, u, v, i32(i));
    }
  }
  return best;
}

fn trace_any_hit(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> bool {
  let n_tri = pt.tri_count;
  for (var i: u32 = 0u; i < n_tri; i = i + 1u) {
    let base = i * 3u;
    let v0 = verts[base].pos_atlas.xyz;
    let v1 = verts[base + 1u].pos_atlas.xyz;
    let v2 = verts[base + 2u].pos_atlas.xyz;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = cross(rd, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-7) { continue; }
    let inv_det = 1.0 / det;
    let tvec = ro - v0;
    let u = dot(tvec, p) * inv_det;
    if (u < 0.0 || u > 1.0) { continue; }
    let q = cross(tvec, e1);
    let v = dot(rd, q) * inv_det;
    if (v < 0.0 || u + v > 1.0) { continue; }
    let t = dot(e2, q) * inv_det;
    if (t > 1e-4 && t < t_max) { return true; }
  }
  return false;
}

fn sample_cosine_hemisphere(n: vec3<f32>, r1: f32, r2: f32) -> vec3<f32> {
  let phi = 2.0 * PI * r1;
  let cos_t = sqrt(max(1.0 - r2, 0.0));
  let sin_t = sqrt(max(r2, 0.0));
  let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return normalize(t * (cos(phi) * sin_t) + b * (sin(phi) * sin_t) + n * cos_t);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= pt.width || gid.y >= pt.height) { return; }
  let pix = gid.y * pt.width + gid.x;
  var seed = pcg_hash(pix * 1973u + pt.sample_offset * 9277u + 12345u);
  let sun_dir = normalize(pt.sun_dir.xyz);
  let aspect = pt.sun_dir.w;
  let tan_y = pt.cam_fwd.w;
  let tan_x = tan_y * aspect;

  var sum_rad = select(accum_hdr[pix].rgb, vec3<f32>(0.0), pt.sample_offset == 0u);
  var total_spp = select(accum_hdr[pix].w, 0.0, pt.sample_offset == 0u);

  for (var s: u32 = 0u; s < pt.spp; s = s + 1u) {
    let jx = rand_f32(&seed);
    let jy = rand_f32(&seed);
    let u = (f32(gid.x) + jx) / f32(pt.width);
    let v = (f32(gid.y) + jy) / f32(pt.height);
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;
    var ro = pt.eye.xyz;
    var rd = normalize(pt.cam_fwd.xyz + pt.cam_right.xyz * (ndc_x * tan_x) + pt.cam_up.xyz * (ndc_y * tan_y));
    var throughput = vec3<f32>(1.0);
    var rad = vec3<f32>(0.0);

    for (var bounce: u32 = 0u; bounce <= pt.max_bounces; bounce = bounce + 1u) {
      let hit = trace_scene(ro, rd, 100.0);
      if (hit.tri < 0) {
        rad += throughput * pt.sky_color.rgb;
        break;
      }
      let base = u32(hit.tri) * 3u;
      let v0 = verts[base];
      let v1 = verts[base + 1u];
      let v2 = verts[base + 2u];
      let w0 = 1.0 - hit.u - hit.v;
      let pos = v0.pos_atlas.xyz * w0 + v1.pos_atlas.xyz * hit.u + v2.pos_atlas.xyz * hit.v;
      var n = normalize(v0.norm_pad.xyz * w0 + v1.norm_pad.xyz * hit.u + v2.norm_pad.xyz * hit.v);
      if (dot(n, rd) > 0.0) { n = -n; }
      var albedo = v0.albedo_u.rgb * w0 + v1.albedo_u.rgb * hit.u + v2.albedo_u.rgb * hit.v;
      if (v0.pos_atlas.w > 0.5) {
        let uv = vec2<f32>(
          v0.albedo_u.w * w0 + v1.albedo_u.w * hit.u + v2.albedo_u.w * hit.v,
          v0.emissive_v.w * w0 + v1.emissive_v.w * hit.u + v2.emissive_v.w * hit.v,
        );
        albedo *= textureSampleLevel(atlas_tex, atlas_sampler, uv, 0.0).rgb;
      }
      let emissive = v0.emissive_v.rgb * w0 + v1.emissive_v.rgb * hit.u + v2.emissive_v.rgb * hit.v;
      rad += throughput * emissive;

      // Direct sun shadow ray (NEE)
      let ndotl = max(dot(n, sun_dir), 0.0);
      if (ndotl > 1e-4) {
        let shadowed = trace_any_hit(pos + n * 1e-3, sun_dir, 100.0);
        if (!shadowed) {
          rad += throughput * (albedo / PI) * pt.sun_color.rgb * ndotl;
        }
      }

      if (bounce == pt.max_bounces) { break; }
      throughput *= albedo;
      ro = pos + n * 1e-3;
      rd = sample_cosine_hemisphere(n, rand_f32(&seed), rand_f32(&seed));
    }
    sum_rad += rad;
    total_spp += 1.0;
  }

  accum_hdr[pix] = vec4<f32>(sum_rad, total_spp);
  let mean_hdr = sum_rad / max(total_spp, 1.0);
  let srgb = clamp(f3d_linear_to_srgb(f3d_agx_tonemap(mean_hdr)), vec3<f32>(0.0), vec3<f32>(1.0));
  let r8 = u32(round(srgb.r * 255.0));
  let g8 = u32(round(srgb.g * 255.0));
  let b8 = u32(round(srgb.b * 255.0));
  out_rgba8[pix] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
`;
