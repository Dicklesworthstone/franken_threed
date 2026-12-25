//! Safe-Rust semantic port of pinned Three.js r186
//! `examples/jsm/objects/MarchingCubes.js` (commit
//! `148ef33ecb6d2502ff796d4554abd1549c95d519`, Bead `F3D-09.1` / `fb3.1`).
//!
//! ## Semantic Equivalence Guarantees
//! - Storage arrays (`field`, `normal_cache`, `palette`, `vlist`, `nlist`,
//!   `clist`, `position_array`, `normal_array`, `uv_array`, `color_array`) are
//!   `f32`, while all intermediate arithmetic executes in IEEE-754 `f64` with
//!   narrowing to `f32` strictly at array stores — matching JavaScript's
//!   `Number` + `Float32Array` semantics bit-for-bit.
//! - Output vertex ordering, triangle winding, topology, `count`, `draw_range`,
//!   and fixed `bounding_sphere` (`center = [0, 0, 0]`, `radius = 1.0`) match
//!   pinned r186 `MarchingCubes`.
//! - Host JS-owned `Float32Array` identities can be preserved across frames by
//!   copying active slices via [`MarchingCubesKernel::copy_outputs_to_host`]
//!   without reallocating or detaching external typed-array buffers.
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "std")]
pub use crate::marching_cubes_field::{
    MarchingCubesError, marching_cubes_cleared_grid, marching_cubes_field,
    marching_cubes_field_windows,
};
use f3d_math::{Sphere, Vector3, js_sign};

use crate::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};

/// Default maximum polygon count matching r186 `MarchingCubes` constructor default.
pub const DEFAULT_MAX_POLY_COUNT: usize = 10_000;

/// Default isosurface threshold matching r186 `MarchingCubes.init`.
pub const DEFAULT_ISOLATION: f64 = 80.0;

// Each row ends with -1 after at most five triples of edge indices.
const TRIANGLES: [u8; 256] = {
    let mut counts = [0; 256];
    let mut case = 0;
    while case < counts.len() {
        while TRI_TABLE[case * 16 + counts[case] as usize * 3] != -1 {
            counts[case] += 1;
        }
        case += 1;
    }
    counts
};

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x < 0.0 || x.is_nan() {
            return f64::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        // IEEE-754 exponent halving initial guess + 6 Newton-Raphson iterations
        // converges to 53-bit precision across the entire finite range.
        let bits = x.to_bits();
        let guess_bits = (bits >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1);
        let mut y = f64::from_bits(guess_bits);
        for _ in 0..6 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[inline]
fn floor_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(not(feature = "std"))]
    {
        if !x.is_finite() {
            return x;
        }
        // Values with |x| >= 2^52 are already exact integers in IEEE-754 f64.
        const TWO_52: f64 = 4_503_599_627_370_496.0;
        if x.abs() >= TWO_52 {
            return x;
        }
        let trunc = (x as i64) as f64;
        if x < trunc { trunc - 1.0 } else { trunc }
    }
}

#[inline]
fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Draw range metadata matching `THREE.BufferGeometry.drawRange`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DrawRange {
    /// Starting vertex index (always `0` after `MarchingCubes.update()`).
    pub start: usize,
    /// Active vertex count (`3 * emitted_triangles`).
    pub count: usize,
}

/// Attribute upload dirty flags set by [`MarchingCubesKernel::update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AttributeDirtyFlags {
    /// `geometry.getAttribute('position').needsUpdate`
    pub position: bool,
    /// `geometry.getAttribute('normal').needsUpdate`
    pub normal: bool,
    /// `geometry.getAttribute('uv').needsUpdate`
    pub uv: bool,
    /// `geometry.getAttribute('color').needsUpdate`
    pub color: bool,
}

/// Output summary returned by [`MarchingCubesKernel::update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarchingCubesUpdateReport {
    /// Active vertex count (`3 * emitted_triangles`).
    pub vertex_count: usize,
    /// Geometry draw range (`start = 0, count = vertex_count`).
    pub draw_range: DrawRange,
    /// Attribute dirty flags raised by `update()`.
    pub dirty: AttributeDirtyFlags,
    /// True if `vertex_count / 3 > max_poly_count` (matching r186 overflow warning condition).
    pub buffer_overflowed: bool,
}

/// Safe-Rust semantic kernel for pinned Three.js r186 `MarchingCubes`.
#[derive(Clone, Debug)]
pub struct MarchingCubesKernel {
    /// Grid resolution along each axis (`resolution` / `size`).
    pub resolution: usize,
    /// Isosurface threshold (`isolation`, default `80.0`).
    pub isolation: f64,
    /// Whether UV coordinates are emitted into `uv_array`.
    pub enable_uvs: bool,
    /// Whether vertex colors are emitted into `color_array`.
    pub enable_colors: bool,
    /// Maximum triangle capacity of preallocated geometry arrays.
    pub max_poly_count: usize,

    size: usize,
    size2: usize,
    size3: usize,
    halfsize: f64,
    delta: f64,
    yd: usize,
    zd: usize,

    field: Vec<f32>,
    normal_cache: Vec<f32>,
    // Only populated during a private update of a verified reset grid.
    normal_touches: Vec<u16>,
    palette: Vec<f32>,

    vlist: [f32; 36],
    nlist: [f32; 36],
    clist: [f32; 36],

    count: usize,
    draw_range: DrawRange,
    dirty: AttributeDirtyFlags,
    buffer_overflowed: bool,
    bounding_sphere: Sphere,

    position_array: Vec<f32>,
    normal_array: Vec<f32>,
    uv_array: Vec<f32>,
    color_array: Vec<f32>,
}

impl MarchingCubesKernel {
    /// Constructs and initializes a `MarchingCubesKernel` matching r186
    /// `new MarchingCubes(resolution, material, enableUvs, enableColors, maxPolyCount)`.
    #[must_use]
    pub fn new(
        resolution: usize,
        enable_uvs: bool,
        enable_colors: bool,
        max_poly_count: usize,
    ) -> Self {
        let mut kernel = Self {
            resolution: 0,
            isolation: DEFAULT_ISOLATION,
            enable_uvs,
            enable_colors,
            max_poly_count,
            size: 0,
            size2: 0,
            size3: 0,
            halfsize: 0.0,
            delta: 0.0,
            yd: 0,
            zd: 0,
            field: Vec::new(),
            normal_cache: Vec::new(),
            normal_touches: Vec::new(),
            palette: Vec::new(),
            vlist: [0.0; 36],
            nlist: [0.0; 36],
            clist: [0.0; 36],
            count: 0,
            draw_range: DrawRange::default(),
            dirty: AttributeDirtyFlags::default(),
            buffer_overflowed: false,
            bounding_sphere: Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0),
            position_array: Vec::new(),
            normal_array: Vec::new(),
            uv_array: Vec::new(),
            color_array: Vec::new(),
        };
        kernel.init(resolution);
        kernel
    }

    fn set_grid(&mut self, resolution: usize) {
        self.resolution = resolution;
        self.isolation = DEFAULT_ISOLATION;

        self.size = resolution;
        self.size2 = self.size.saturating_mul(self.size);
        self.size3 = self.size2.saturating_mul(self.size);
        self.halfsize = (self.size as f64) / 2.0;

        self.delta = if self.size == 0 {
            f64::INFINITY
        } else {
            2.0 / (self.size as f64)
        };
        self.yd = self.size;
        self.zd = self.size2;
    }

    /// Reinitializes grid and geometry storage for `resolution`, matching r186 `this.init(resolution)`.
    pub fn init(&mut self, resolution: usize) {
        self.set_grid(resolution);
        self.field = vec![0.0_f32; self.size3];
        self.normal_cache = vec![0.0_f32; self.size3.saturating_mul(3)];
        self.palette = vec![0.0_f32; self.size3.saturating_mul(3)];

        self.count = 0;
        self.draw_range = DrawRange::default();
        self.dirty = AttributeDirtyFlags::default();
        self.buffer_overflowed = false;

        let max_vertex_count = self.max_poly_count.saturating_mul(3);
        self.position_array = vec![0.0_f32; max_vertex_count.saturating_mul(3)];
        self.normal_array = vec![0.0_f32; max_vertex_count.saturating_mul(3)];
        self.uv_array = if self.enable_uvs {
            vec![0.0_f32; max_vertex_count.saturating_mul(2)]
        } else {
            Vec::new()
        };
        self.color_array = if self.enable_colors {
            vec![0.0_f32; max_vertex_count.saturating_mul(3)]
        } else {
            Vec::new()
        };

        self.bounding_sphere = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
    }

    /// Resets `normal_cache[i * 3]`, `field`, and `palette` to `0.0`, matching r186 `this.reset()`.
    pub fn reset(&mut self) {
        for i in 0..self.size3 {
            self.normal_cache[i * 3] = 0.0;
            self.field[i] = 0.0;
            let p = i * 3;
            self.palette[p] = 0.0;
            self.palette[p + 1] = 0.0;
            self.palette[p + 2] = 0.0;
        }
    }

    /// Adds a reciprocal metaball contribution to `field` and `palette`, matching r186 `this.addBall(...)`.
    ///
    /// When `color` is `None`, defaults to `[ballx, bally, ballz]` matching
    /// `new THREE.Color(ballx, bally, ballz)`.
    pub fn add_ball(
        &mut self,
        ballx: f64,
        bally: f64,
        ballz: f64,
        strength: f64,
        subtract: f64,
        color: Option<[f64; 3]>,
    ) {
        let sign = js_sign(strength);
        let strength = strength.abs();
        let ball_color = color.unwrap_or([ballx, bally, ballz]);

        let size_f = self.size as f64;
        let radius = size_f * sqrt_f64(strength / subtract);
        let zs = ballz * size_f;
        let ys = bally * size_f;
        let xs = ballx * size_f;

        if !radius.is_finite() || self.size <= 1 {
            return;
        }
        let size_minus_1 = (self.size - 1) as isize;

        let mut min_z = floor_f64(zs - radius) as isize;
        if min_z < 1 {
            min_z = 1;
        }
        let mut max_z = floor_f64(zs + radius) as isize;
        if max_z > size_minus_1 {
            max_z = size_minus_1;
        }

        let mut min_y = floor_f64(ys - radius) as isize;
        if min_y < 1 {
            min_y = 1;
        }
        let mut max_y = floor_f64(ys + radius) as isize;
        if max_y > size_minus_1 {
            max_y = size_minus_1;
        }

        let mut min_x = floor_f64(xs - radius) as isize;
        if min_x < 1 {
            min_x = 1;
        }
        let mut max_x = floor_f64(xs + radius) as isize;
        if max_x > size_minus_1 {
            max_x = size_minus_1;
        }

        for z_i in min_z..max_z {
            let z = z_i as usize;
            let z_f = z as f64;
            let z_offset = self.size2 * z;
            let fz = z_f / size_f - ballz;
            let fz2 = fz * fz;
            let dz = z_f - zs;
            let dz2 = dz * dz;

            for y_i in min_y..max_y {
                let y = y_i as usize;
                let y_f = y as f64;
                let y_offset = z_offset + self.size * y;
                let fy = y_f / size_f - bally;
                let fy2 = fy * fy;
                let dy = y_f - ys;
                let dy2 = dy * dy;

                for x_i in min_x..max_x {
                    let x = x_i as usize;
                    let x_f = x as f64;
                    let fx = x_f / size_f - ballx;
                    let val = strength / (0.000_001 + fx * fx + fy2 + fz2) - subtract;
                    if val > 0.0 {
                        let idx = y_offset + x;
                        self.field[idx] = ((self.field[idx] as f64) + val * sign) as f32;

                        let dx = x_f - xs;
                        let ratio = sqrt_f64(dx * dx + dy2 + dz2) / radius;
                        let contrib =
                            1.0 - ratio * ratio * ratio * (ratio * (ratio * 6.0 - 15.0) + 10.0);
                        let p = idx * 3;
                        self.palette[p] =
                            ((self.palette[p] as f64) + ball_color[0] * contrib) as f32;
                        self.palette[p + 1] =
                            ((self.palette[p + 1] as f64) + ball_color[1] * contrib) as f32;
                        self.palette[p + 2] =
                            ((self.palette[p + 2] as f64) + ball_color[2] * contrib) as f32;
                    }
                }
            }
        }
    }

    /// Adds a plane along the X axis, matching r186 `this.addPlaneX(strength, subtract)`.
    pub fn add_plane_x(&mut self, strength: f64, subtract: f64) {
        let size = self.size;
        let size_f = size as f64;
        let yd = self.yd;
        let zd = self.zd;
        let mut dist = size_f * sqrt_f64(strength / subtract);
        if dist > size_f {
            dist = size_f;
        }

        let mut x = 0usize;
        while (x as f64) < dist {
            let xdiv = (x as f64) / size_f;
            let xx = xdiv * xdiv;
            let val = strength / (0.0001 + xx) - subtract;
            if val > 0.0 {
                for y in 0..size {
                    let cxy = x + y * yd;
                    for z in 0..size {
                        let idx = zd * z + cxy;
                        self.field[idx] = ((self.field[idx] as f64) + val) as f32;
                    }
                }
            }
            x += 1;
        }
    }

    /// Adds a plane along the Y axis, matching r186 `this.addPlaneY(strength, subtract)`.
    pub fn add_plane_y(&mut self, strength: f64, subtract: f64) {
        let size = self.size;
        let size_f = size as f64;
        let yd = self.yd;
        let zd = self.zd;
        let mut dist = size_f * sqrt_f64(strength / subtract);
        if dist > size_f {
            dist = size_f;
        }

        let mut y = 0usize;
        while (y as f64) < dist {
            let ydiv = (y as f64) / size_f;
            let yy = ydiv * ydiv;
            let val = strength / (0.0001 + yy) - subtract;
            if val > 0.0 {
                let cy = y * yd;
                for x in 0..size {
                    let cxy = cy + x;
                    for z in 0..size {
                        let idx = zd * z + cxy;
                        self.field[idx] = ((self.field[idx] as f64) + val) as f32;
                    }
                }
            }
            y += 1;
        }
    }

    /// Adds a plane along the Z axis, matching r186 `this.addPlaneZ(strength, subtract)`.
    pub fn add_plane_z(&mut self, strength: f64, subtract: f64) {
        let size = self.size;
        let size_f = size as f64;
        let yd = self.yd;
        let zd = self.zd;
        let mut dist = size_f * sqrt_f64(strength / subtract);
        if dist > size_f {
            dist = size_f;
        }

        let mut z = 0usize;
        while (z as f64) < dist {
            let zdiv = (z as f64) / size_f;
            let zz = zdiv * zdiv;
            let val = strength / (0.0001 + zz) - subtract;
            if val > 0.0 {
                let cz = zd * z;
                for y in 0..size {
                    let cyz = cz + y * yd;
                    for x in 0..size {
                        let idx = cyz + x;
                        self.field[idx] = ((self.field[idx] as f64) + val) as f32;
                    }
                }
            }
            z += 1;
        }
    }

    /// Sets the scalar field cell value at `(x, y, z)`, matching r186 `this.setCell(x, y, z, value)`.
    ///
    /// Out-of-bounds indices are silently ignored, matching JS `Float32Array` writes.
    pub fn set_cell(&mut self, x: usize, y: usize, z: usize, value: f64) {
        let index = self
            .size2
            .saturating_mul(z)
            .saturating_add(self.size.saturating_mul(y))
            .saturating_add(x);
        if let Some(slot) = self.field.get_mut(index) {
            *slot = value as f32;
        }
    }

    /// Reads the scalar field cell value at `(x, y, z)`, matching r186 `this.getCell(x, y, z)`.
    ///
    /// Returns `None` if `(x, y, z)` maps outside `field` (JS `undefined`).
    #[must_use]
    pub fn get_cell(&self, x: usize, y: usize, z: usize) -> Option<f32> {
        let index = self
            .size2
            .saturating_mul(z)
            .saturating_add(self.size.saturating_mul(y))
            .saturating_add(x);
        self.field.get(index).copied()
    }

    /// Applies the 8-diagonal-neighbor blur filter with `intensity`, matching r186 `this.blur(intensity)`.
    pub fn blur(&mut self, intensity: f64) {
        let field_copy = self.field.clone();
        let size = self.size;
        let size_i = size as isize;
        let size2 = self.size2;

        for x in 0..size {
            let x_i = x as isize;
            for y in 0..size {
                let y_i = y as isize;
                for z in 0..size {
                    let z_i = z as isize;
                    let index = size2 * z + size * y + x;
                    let mut val = field_copy[index] as f64;
                    let mut count = 1usize;

                    for &x2 in &[-1isize, 1] {
                        let x3 = x2 + x_i;
                        if x3 < 0 || x3 >= size_i {
                            continue;
                        }
                        for &y2 in &[-1isize, 1] {
                            let y3 = y2 + y_i;
                            if y3 < 0 || y3 >= size_i {
                                continue;
                            }
                            for &z2 in &[-1isize, 1] {
                                let z3 = z2 + z_i;
                                if z3 < 0 || z3 >= size_i {
                                    continue;
                                }
                                let index2 =
                                    size2 * (z3 as usize) + size * (y3 as usize) + (x3 as usize);
                                let val2 = field_copy[index2] as f64;
                                count += 1;
                                val += intensity * (val2 - val) / (count as f64);
                            }
                        }
                    }

                    self.field[index] = val as f32;
                }
            }
        }
    }

    /// Update a JS-owned grid without assuming the preceding frame's contents.
    /// Scratch holds the three 36-float edge lists followed by the live edge
    /// and triangle tables. The result contains the cache, all edge lists,
    /// then active position, normal, UV and color prefixes. On refusal the
    /// caller still owns an untouched source state and can use its live tables.
    /// With colors disabled an empty palette requests the final (a, b) edge
    /// indices instead of RGB triples. A negative a leaves that edge untouched.
    /// Pass `None` only after checking that every live cache X sentinel is
    /// zero. The cache prefix then reserves two scratch normals and one 16-bit
    /// touch mask per 16 points, matching the source-derived Wasm kernel.
    /// Only marked triples may be recomputed in the caller's public cache.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn update_owned(
        field: Vec<f32>,
        normal_cache: impl Into<Option<Vec<f32>>>,
        palette: Vec<f32>,
        scratch: &[f32],
        size: usize,
        isolation: f64,
        flat_shading: bool,
        enable_uvs: bool,
        enable_colors: bool,
        max_polys: usize,
    ) -> Option<Vec<f32>> {
        Self::update_owned_streams(
            field,
            normal_cache.into(),
            palette,
            scratch,
            size,
            isolation,
            flat_shading,
            enable_uvs,
            enable_colors,
            max_polys,
            None,
        )
    }

    /// Same transaction as [`Self::update_owned`]. With a separate destination,
    /// return only the cache and edge lists and move the completed vertex
    /// allocation into `vertices` on success. A refusal leaves it untouched.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn update_owned_streams(
        field: Vec<f32>,
        normal_cache: Option<Vec<f32>>,
        palette: Vec<f32>,
        scratch: &[f32],
        size: usize,
        isolation: f64,
        flat_shading: bool,
        enable_uvs: bool,
        enable_colors: bool,
        max_polys: usize,
        vertices: Option<&mut Vec<f32>>,
    ) -> Option<Vec<f32>> {
        if !(1..=128).contains(&size)
            || field.len() != size.pow(3)
            || normal_cache
                .as_ref()
                .is_some_and(|cache| cache.len() != 3 * field.len())
            || (enable_colors || !palette.is_empty()) && palette.len() != 3 * field.len()
            || max_polys > 100_000
            || scratch.len() != 108 + EDGE_TABLE.len() + TRI_TABLE.len()
        {
            return None;
        }
        let (edges, triangles) = scratch[108..].split_at(EDGE_TABLE.len());
        if edges
            .iter()
            .zip(EDGE_TABLE.iter())
            .any(|(&a, &b)| a != b as f32)
            || triangles
                .iter()
                .zip(TRI_TABLE.iter())
                .any(|(&a, &b)| a != f32::from(b))
        {
            return None;
        }
        // Adopt the input allocations. Allocating another zeroed grid here
        // would double the largest transfer on a resolution change.
        let mut grid = Self::new(0, enable_uvs, enable_colors, 0);
        grid.set_grid(size);
        grid.isolation = isolation;
        grid.field = field;
        // Count using samples alone. Refuse an over-capacity surface before
        // allocating gradients or retaining scratch beside the row walk.
        let (cells, triangles) = grid.surface_cells(max_polys)?;
        if let Some(cache) = normal_cache {
            grid.normal_cache = cache;
        } else {
            // The walk visits cubes in increasing Z. Every edge endpoint
            // belongs to plane z or z+1, so no two live points can collide
            // in a ring at least two planes long. Touch bits use global IDs.
            let slots = (2 * grid.size2).next_power_of_two();
            grid.normal_cache = vec![0.0; 3 * slots];
            grid.normal_touches = vec![0; grid.size3.div_ceil(16)];
        }
        grid.palette = palette;
        grid.vlist.copy_from_slice(&scratch[..36]);
        grid.nlist.copy_from_slice(&scratch[36..72]);
        if grid.palette.is_empty() {
            grid.clist.fill(-1.0);
        } else {
            grid.clist.copy_from_slice(&scratch[72..108]);
        }
        let dense = grid.normal_touches.is_empty();
        let prefix = if dense {
            grid.normal_cache.len()
        } else {
            6 + grid.normal_touches.len()
        };
        let header = prefix + 108;
        let rgb = triangles * 9;
        let uv = if enable_uvs { triangles * 6 } else { 0 };
        let floats = 2 * rgb + uv + if enable_colors { rgb } else { 0 };
        // The direct binding keeps the vertex allocation. A contiguous
        // reply that won't fit either input needs room for its own prefix.
        let reuse = dense
            || vertices.is_some()
            || grid.field.capacity().max(grid.palette.capacity()) >= header + floats;
        let offset = if reuse { 0 } else { header };
        let mut out = Vec::new();
        out.try_reserve_exact(offset + floats).ok()?;
        out.resize(offset + floats, 0.0);
        let (positions, rest) = out[offset..].split_at_mut(rgb);
        let (normals, rest) = rest.split_at_mut(rgb);
        let (uvs, colors) = rest.split_at_mut(uv);
        let mut streams = [positions, normals, uvs, colors];
        let h = grid.halfsize;
        let coord = |i: u8| (f64::from(i) - h) / h;
        for [x, y, z, case] in cells {
            let q = usize::from(z) * grid.zd + usize::from(y) * grid.yd + usize::from(x);
            grid.polygonize(
                [coord(x), coord(y), coord(z)],
                q,
                flat_shading,
                Some((case, &mut streams)),
            );
        }
        debug_assert_eq!(grid.count, triangles * 3);
        let mut separate = Vec::new();
        if reuse {
            let mut storage = if dense {
                // No field samples or palette reads remain. Make their
                // storage available before growing the cache allocation.
                drop(grid.field);
                drop(grid.palette);
                grid.normal_cache
            } else if grid.palette.capacity() > grid.field.capacity() {
                grid.palette
            } else {
                grid.field
            };
            let required = header + if vertices.is_some() { 0 } else { floats };
            storage
                .try_reserve_exact(required.saturating_sub(storage.len()))
                .ok()?;
            storage.resize(header, 0.0);
            if vertices.is_some() {
                separate = out;
            } else {
                storage.extend_from_slice(&out);
            }
            out = storage;
        }
        if !dense {
            out[..6].fill(0.0);
            for (dst, bits) in out[6..prefix].iter_mut().zip(grid.normal_touches) {
                *dst = f32::from(bits);
            }
        }
        out[prefix..prefix + 36].copy_from_slice(&grid.vlist);
        out[prefix + 36..prefix + 72].copy_from_slice(&grid.nlist);
        out[prefix + 72..header].copy_from_slice(&grid.clist);
        // NaN payloads are observable through public typed array aliases.
        if out.iter().chain(&separate).any(|v| v.is_nan()) {
            return None;
        }
        if let Some(vertices) = vertices {
            *vertices = separate;
        }
        Some(out)
    }

    // Each bit is the exact f64 source comparison at a corner. Four rows
    // and their x-neighbors identify cells with both inside and outside
    // corners. Only canonical tables admit skipping cases 0 and 255.
    fn surface_cells(&self, max_polys: usize) -> Option<(Vec<[u8; 4]>, usize)> {
        if self.size <= 3 {
            return Some((Vec::new(), 0));
        }
        let width = self.size - 3;
        let blocks = width.div_ceil(31);
        let plane = blocks * (width + 1);
        let mut rows = vec![0u32; 2 * plane];
        // The private update accepts at most 128 samples per axis. Four bytes
        // per mixed cell preserve source order and give us an exact stream
        // size before allocating positions, normals and the optional channels.
        let mut cells = Vec::new();
        let mut triangles = 0;
        for z in 1..=width + 1 {
            let base = (z & 1) * plane;
            for y in 1..=width + 1 {
                for block in 0..blocks {
                    let first = 1 + block * 31;
                    let start = z * self.zd + y * self.yd + first;
                    let n = (width + 1 - first).min(31);
                    let mut row = 0u32;
                    for (i, &sample) in self.field[start..=start + n].iter().enumerate() {
                        row |= u32::from(f64::from(sample) < self.isolation) << i;
                    }
                    let at = (y - 1) * blocks + block;
                    rows[base + at] = row;
                    if z == 1 || y == 1 {
                        continue;
                    }
                    let prior = plane - base + at;
                    let a = rows[prior - blocks];
                    let b = rows[prior];
                    let c = rows[base + at - blocks];
                    let any = a | b | c | row;
                    let all = a & b & c & row;
                    let mut mixed = (any | any >> 1) & !(all & all >> 1) & ((1 << n) - 1);
                    while mixed != 0 {
                        let x = mixed.trailing_zeros() as usize;
                        mixed &= mixed - 1;
                        // r186 numbers each XY face around its perimeter,
                        // reversing the pair in the second row of each face.
                        let lo = (a >> x & 3) | (c >> x & 3) << 4;
                        let hi = (b >> x & 3) | (row >> x & 3) << 4;
                        let case = (lo | (hi & 0x11) << 3 | (hi & 0x22) << 1) as u8;
                        triangles += usize::from(TRIANGLES[usize::from(case)]);
                        if triangles > max_polys {
                            return None;
                        }
                        cells.push([(first + x) as u8, (y - 1) as u8, (z - 1) as u8, case]);
                    }
                }
            }
        }
        Some((cells, triangles))
    }

    /// Polygonizes the scalar field into `position_array`, `normal_array`, and
    /// optional `uv_array`/`color_array`, matching r186 `this.update()`.
    pub fn update(&mut self, flat_shading: bool) -> MarchingCubesUpdateReport {
        self.count = 0;

        let smin2 = self.size.saturating_sub(2);
        let halfsize = self.halfsize;

        for z in 1..smin2 {
            let z_offset = self.size2 * z;
            let fz = ((z as f64) - halfsize) / halfsize;

            for y in 1..smin2 {
                let y_offset = z_offset + self.size * y;
                let fy = ((y as f64) - halfsize) / halfsize;

                for x in 1..smin2 {
                    let fx = ((x as f64) - halfsize) / halfsize;
                    let q = y_offset + x;
                    self.polygonize([fx, fy, fz], q, flat_shading, None);
                }
            }
        }

        self.draw_range = DrawRange {
            start: 0,
            count: self.count,
        };
        self.dirty = AttributeDirtyFlags {
            position: true,
            normal: true,
            uv: self.enable_uvs,
            color: self.enable_colors,
        };
        self.buffer_overflowed = self.count / 3 > self.max_poly_count;

        MarchingCubesUpdateReport {
            vertex_count: self.count,
            draw_range: self.draw_range,
            dirty: self.dirty,
            buffer_overflowed: self.buffer_overflowed,
        }
    }

    #[inline]
    fn comp_norm(&mut self, q: usize) -> usize {
        let q3 = if self.normal_touches.is_empty() {
            if self.normal_cache[q * 3] != 0.0 {
                return q * 3;
            }
            q * 3
        } else {
            let slot = 3 * (q & (self.normal_cache.len() / 3 - 1));
            let word = &mut self.normal_touches[q / 16];
            let bit = 1 << (q % 16);
            // Even a zero X gradient is reusable within this one call:
            // the private field cannot change between neighboring cubes.
            if *word & bit != 0 {
                return slot;
            }
            *word |= bit;
            slot
        };
        self.normal_cache[q3] = ((self.field[q - 1] as f64) - (self.field[q + 1] as f64)) as f32;
        self.normal_cache[q3 + 1] =
            ((self.field[q - self.yd] as f64) - (self.field[q + self.yd] as f64)) as f32;
        self.normal_cache[q3 + 2] =
            ((self.field[q - self.zd] as f64) - (self.field[q + self.zd] as f64)) as f32;
        q3
    }

    #[inline]
    fn normal_edge(&mut self, offset: usize, a: usize, b: usize, mu: f64) {
        let i = self.comp_norm(a);
        let j = self.comp_norm(b);
        let nc = &self.normal_cache;
        for k in 0..3 {
            self.nlist[offset + k] = lerp_f64(nc[i + k] as f64, nc[j + k] as f64, mu) as f32;
        }
    }

    #[inline]
    fn color_edge(&mut self, offset: usize, a: usize, b: usize, mu: f64) {
        if self.palette.is_empty() {
            // Both indices fit exactly in f32 for admitted grids.
            self.clist[offset] = a as f32;
            self.clist[offset + 1] = b as f32;
            return;
        }
        for i in 0..3 {
            let left = f64::from(self.palette[3 * a + i]);
            let right = f64::from(self.palette[3 * b + i]);
            self.clist[offset + i] = lerp_f64(left, right, mu) as f32;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn v_int_x(
        &mut self,
        offset: usize,
        isol: f64,
        x: f64,
        y: f64,
        z: f64,
        valp1: f64,
        valp2: f64,
        c_offset1: usize,
        c_offset2: usize,
    ) {
        let mu = (isol - valp1) / (valp2 - valp1);

        self.vlist[offset] = (x + mu * self.delta) as f32;
        self.vlist[offset + 1] = y as f32;
        self.vlist[offset + 2] = z as f32;

        self.normal_edge(offset, c_offset1, c_offset2, mu);
        self.color_edge(offset, c_offset1, c_offset2, mu);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn v_int_y(
        &mut self,
        offset: usize,
        isol: f64,
        x: f64,
        y: f64,
        z: f64,
        valp1: f64,
        valp2: f64,
        c_offset1: usize,
        c_offset2: usize,
    ) {
        let mu = (isol - valp1) / (valp2 - valp1);

        self.vlist[offset] = x as f32;
        self.vlist[offset + 1] = (y + mu * self.delta) as f32;
        self.vlist[offset + 2] = z as f32;

        self.normal_edge(offset, c_offset1, c_offset2, mu);
        self.color_edge(offset, c_offset1, c_offset2, mu);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn v_int_z(
        &mut self,
        offset: usize,
        isol: f64,
        x: f64,
        y: f64,
        z: f64,
        valp1: f64,
        valp2: f64,
        c_offset1: usize,
        c_offset2: usize,
    ) {
        let mu = (isol - valp1) / (valp2 - valp1);

        self.vlist[offset] = x as f32;
        self.vlist[offset + 1] = y as f32;
        self.vlist[offset + 2] = (z + mu * self.delta) as f32;

        self.normal_edge(offset, c_offset1, c_offset2, mu);
        self.color_edge(offset, c_offset1, c_offset2, mu);
    }

    fn polygonize(
        &mut self,
        [fx, fy, fz]: [f64; 3],
        q: usize,
        flat_shading: bool,
        mut surface: Option<(u8, &mut [&mut [f32]; 4])>,
    ) {
        let isol = self.isolation;
        let q1 = q + 1;
        let qy = q + self.yd;
        let qz = q + self.zd;
        let q1y = q1 + self.yd;
        let q1z = q1 + self.zd;
        let qyz = q + self.yd + self.zd;
        let q1yz = q1 + self.yd + self.zd;

        let field0 = self.field[q] as f64;
        let field1 = self.field[q1] as f64;
        let field2 = self.field[qy] as f64;
        let field3 = self.field[q1y] as f64;
        let field4 = self.field[qz] as f64;
        let field5 = self.field[q1z] as f64;
        let field6 = self.field[qyz] as f64;
        let field7 = self.field[q1yz] as f64;

        let cubeindex = if let Some((case, _)) = &surface {
            usize::from(*case)
        } else {
            usize::from(field0 < isol)
                | usize::from(field1 < isol) << 1
                | usize::from(field2 < isol) << 3
                | usize::from(field3 < isol) << 2
                | usize::from(field4 < isol) << 4
                | usize::from(field5 < isol) << 5
                | usize::from(field6 < isol) << 7
                | usize::from(field7 < isol) << 6
        };

        let bits = EDGE_TABLE[cubeindex];
        if bits == 0 {
            return;
        }

        let d = self.delta;
        let fx2 = fx + d;
        let fy2 = fy + d;
        let fz2 = fz + d;

        if (bits & 1) != 0 {
            self.v_int_x(0, isol, fx, fy, fz, field0, field1, q, q1);
        }
        if (bits & 2) != 0 {
            self.v_int_y(3, isol, fx2, fy, fz, field1, field3, q1, q1y);
        }
        if (bits & 4) != 0 {
            self.v_int_x(6, isol, fx, fy2, fz, field2, field3, qy, q1y);
        }
        if (bits & 8) != 0 {
            self.v_int_y(9, isol, fx, fy, fz, field0, field2, q, qy);
        }

        if (bits & 16) != 0 {
            self.v_int_x(12, isol, fx, fy, fz2, field4, field5, qz, q1z);
        }
        if (bits & 32) != 0 {
            self.v_int_y(15, isol, fx2, fy, fz2, field5, field7, q1z, q1yz);
        }
        if (bits & 64) != 0 {
            self.v_int_x(18, isol, fx, fy2, fz2, field6, field7, qyz, q1yz);
        }
        if (bits & 128) != 0 {
            self.v_int_y(21, isol, fx, fy, fz2, field4, field6, qz, qyz);
        }

        if (bits & 256) != 0 {
            self.v_int_z(24, isol, fx, fy, fz, field0, field4, q, qz);
        }
        if (bits & 512) != 0 {
            self.v_int_z(27, isol, fx2, fy, fz, field1, field5, q1, q1z);
        }
        if (bits & 1024) != 0 {
            self.v_int_z(30, isol, fx2, fy2, fz, field3, field7, q1y, q1yz);
        }
        if (bits & 2048) != 0 {
            self.v_int_z(33, isol, fx, fy2, fz, field2, field6, qy, qyz);
        }

        let tri_base = cubeindex << 4;
        let mut i = 0usize;
        while TRI_TABLE[tri_base + i] != -1 {
            let o1 = (TRI_TABLE[tri_base + i] as usize) * 3;
            let o2 = (TRI_TABLE[tri_base + i + 1] as usize) * 3;
            let o3 = (TRI_TABLE[tri_base + i + 2] as usize) * 3;
            self.posnormtriv(
                [o1, o2, o3],
                flat_shading,
                surface.as_mut().map(|s| &mut *s.1),
            );
            i += 3;
        }
    }

    #[inline]
    fn posnormtriv(
        &mut self,
        offsets: [usize; 3],
        flat_shading: bool,
        streams: Option<&mut [&mut [f32]; 4]>,
    ) {
        let [positions, normals, uvs, colors] = match streams {
            Some(buffers) => buffers.each_mut().map(|buffer| &mut **buffer),
            None => [
                self.position_array.as_mut_slice(),
                self.normal_array.as_mut_slice(),
                self.uv_array.as_mut_slice(),
                self.color_array.as_mut_slice(),
            ],
        };
        let c = self.count * 3;
        if c + 8 < positions.len() {
            let flat = flat_shading.then(|| {
                let [a, b, c] = offsets;
                [0, 1, 2].map(|i| {
                    ((f64::from(self.nlist[a + i])
                        + f64::from(self.nlist[b + i])
                        + f64::from(self.nlist[c + i]))
                        / 3.0) as f32
                })
            });
            for (index, offset) in offsets.into_iter().enumerate() {
                let dst = c + 3 * index;
                positions[dst..dst + 3].copy_from_slice(&self.vlist[offset..offset + 3]);
                let normal: &[f32] = match &flat {
                    Some(value) => value,
                    None => &self.nlist[offset..offset + 3],
                };
                normals[dst..dst + 3].copy_from_slice(normal);
                if self.enable_colors && c + 8 < colors.len() {
                    colors[dst..dst + 3].copy_from_slice(&self.clist[offset..offset + 3]);
                }
            }
        }

        if self.enable_uvs {
            let d = self.count * 2;
            if d + 5 < uvs.len() {
                for (index, offset) in offsets.into_iter().enumerate() {
                    uvs[d + 2 * index] = self.vlist[offset];
                    uvs[d + 2 * index + 1] = self.vlist[offset + 2];
                }
            }
        }

        self.count += 3;
    }

    /// Number of emitted vertices from the last [`Self::update`] call (`this.count`).
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Geometry draw range from the last [`Self::update`] call (`geometry.drawRange`).
    #[must_use]
    pub const fn draw_range(&self) -> DrawRange {
        self.draw_range
    }

    /// Attribute dirty flags set by the last [`Self::update`] call.
    #[must_use]
    pub const fn dirty_flags(&self) -> AttributeDirtyFlags {
        self.dirty
    }

    /// True if the last [`Self::update`] exceeded `max_poly_count` triangles.
    #[must_use]
    pub const fn buffer_overflowed(&self) -> bool {
        self.buffer_overflowed
    }

    /// Fixed bounding sphere (`center = [0, 0, 0], radius = 1.0`), matching r186 `init()`.
    #[must_use]
    pub const fn bounding_sphere(&self) -> Sphere {
        self.bounding_sphere
    }

    /// Read-only view of the scalar field (`size^3` elements).
    #[must_use]
    pub fn field(&self) -> &[f32] {
        &self.field
    }

    /// Mutable view of the scalar field for direct host sync / escape observation.
    pub fn field_mut(&mut self) -> &mut [f32] {
        &mut self.field
    }

    /// Read-only view of the color palette (`size^3 * 3` elements).
    #[must_use]
    pub fn palette(&self) -> &[f32] {
        &self.palette
    }

    /// Full preallocated position buffer (`max_poly_count * 9` floats).
    #[must_use]
    pub fn position_array(&self) -> &[f32] {
        &self.position_array
    }

    /// Active emitted vertex positions (`min(count, max_poly_count * 3) * 3` floats).
    #[must_use]
    pub fn active_positions(&self) -> &[f32] {
        let n = (self.count * 3).min(self.position_array.len());
        &self.position_array[..n]
    }

    /// Full preallocated normal buffer (`max_poly_count * 9` floats).
    #[must_use]
    pub fn normal_array(&self) -> &[f32] {
        &self.normal_array
    }

    /// Active emitted vertex normals (`min(count, max_poly_count * 3) * 3` floats).
    #[must_use]
    pub fn active_normals(&self) -> &[f32] {
        let n = (self.count * 3).min(self.normal_array.len());
        &self.normal_array[..n]
    }

    /// Full preallocated UV buffer (empty when `enable_uvs == false`).
    #[must_use]
    pub fn uv_array(&self) -> &[f32] {
        &self.uv_array
    }

    /// Active emitted UVs (`min(count, max_poly_count * 3) * 2` floats when enabled).
    #[must_use]
    pub fn active_uvs(&self) -> &[f32] {
        let n = (self.count * 2).min(self.uv_array.len());
        &self.uv_array[..n]
    }

    /// Full preallocated color buffer (empty when `enable_colors == false`).
    #[must_use]
    pub fn color_array(&self) -> &[f32] {
        &self.color_array
    }

    /// Active emitted colors (`min(count, max_poly_count * 3) * 3` floats when enabled).
    #[must_use]
    pub fn active_colors(&self) -> &[f32] {
        let n = (self.count * 3).min(self.color_array.len());
        &self.color_array[..n]
    }

    /// Copies active emitted attribute slices into caller-owned host buffers
    /// in place so JavaScript `Float32Array` buffer identities remain preserved
    /// across frames (`F3D-09.1` synchronous observation & identity contract).
    ///
    /// Returns the number of active vertices copied (capped to the smallest
    /// destination capacity).
    pub fn copy_outputs_to_host(
        &self,
        dst_positions: &mut [f32],
        dst_normals: &mut [f32],
        mut dst_uvs: Option<&mut [f32]>,
        mut dst_colors: Option<&mut [f32]>,
    ) -> usize {
        let active_verts = self.count.min(self.max_poly_count * 3);
        let mut verts = active_verts
            .min(dst_positions.len() / 3)
            .min(dst_normals.len() / 3);
        if self.enable_uvs
            && let Some(ref uvs) = dst_uvs
        {
            verts = verts.min(uvs.len() / 2);
        }
        if self.enable_colors
            && let Some(ref cols) = dst_colors
        {
            verts = verts.min(cols.len() / 3);
        }

        let n3 = verts * 3;
        dst_positions[..n3].copy_from_slice(&self.position_array[..n3]);
        dst_normals[..n3].copy_from_slice(&self.normal_array[..n3]);
        if self.enable_uvs
            && let Some(ref mut uvs) = dst_uvs
        {
            let n2 = verts * 2;
            uvs[..n2].copy_from_slice(&self.uv_array[..n2]);
        }
        if self.enable_colors
            && let Some(ref mut cols) = dst_colors
        {
            cols[..n3].copy_from_slice(&self.color_array[..n3]);
        }
        verts
    }
}
