//! Thin runtime/Wasm facade over `f3d-scene::marching_cubes` and
//! `f3d-scene::marching_cubes_upload` (`F3D-09.1` & `F3D-09.2`).
//!
//! Exposes `F3dMarchingCubes` to browser Wasm (`#[cfg(all(feature = "browser", target_arch = "wasm32"))]`)
//! with bulk metaball submission (`addBallBatch`) and in-place JS `Float32Array` output copy
//! (`copyActivePositions` / `copyActiveNormals` / `copyActiveUvs` / `copyActiveColors`) so
//! JavaScript-owned attribute array identities remain strictly preserved (`===`) across frames.
#![forbid(unsafe_code)]

pub use f3d_scene::marching_cubes::{
    AttributeDirtyFlags, DEFAULT_ISOLATION, DEFAULT_MAX_POLY_COUNT, DrawRange, MarchingCubesKernel,
    MarchingCubesUpdateReport,
};
pub use f3d_scene::marching_cubes_upload::{
    MarchingCubesUploadFrame, MarchingCubesUploadPlanner, MarchingCubesUploadPolicy,
};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
mod browser {
    use super::MarchingCubesKernel;
    use wasm_bindgen::prelude::*;

    /// Stateful Wasm boundary for bit-exact pinned Three.js r186 `MarchingCubes`.
    #[wasm_bindgen(js_name = F3dMarchingCubes)]
    pub struct WasmMarchingCubes {
        inner: MarchingCubesKernel,
        residency_generation: u32,
    }

    #[wasm_bindgen(js_class = F3dMarchingCubes)]
    impl WasmMarchingCubes {
        /// Constructs a `MarchingCubes` kernel matching r186 constructor parameters.
        #[wasm_bindgen(constructor)]
        pub fn new(
            resolution: u32,
            enable_uvs: bool,
            enable_colors: bool,
            max_poly_count: u32,
        ) -> Self {
            Self {
                inner: MarchingCubesKernel::new(
                    resolution as usize,
                    enable_uvs,
                    enable_colors,
                    max_poly_count as usize,
                ),
                residency_generation: 1,
            }
        }

        /// Reinitializes grid storage for a new resolution and bumps residency generation.
        pub fn init(&mut self, resolution: u32) {
            self.inner.init(resolution as usize);
            self.residency_generation = self.residency_generation.saturating_add(1);
        }

        /// Resets field, palette, and normal cache to zero.
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Current isosurface isolation threshold (default `80.0`).
        #[wasm_bindgen(getter)]
        pub fn isolation(&self) -> f64 {
            self.inner.isolation
        }

        /// Sets the isosurface isolation threshold.
        #[wasm_bindgen(setter)]
        pub fn set_isolation(&mut self, value: f64) {
            self.inner.isolation = value;
        }

        /// Current GPU residency generation (constant in steady state; increments on `init`).
        #[wasm_bindgen(getter, js_name = residencyGeneration)]
        pub fn residency_generation(&self) -> u32 {
            self.residency_generation
        }

        /// Active vertex count from the last `update()` call.
        #[wasm_bindgen(getter)]
        pub fn count(&self) -> u32 {
            self.inner.count() as u32
        }

        /// True if the last `update()` exceeded `maxPolyCount` triangles.
        #[wasm_bindgen(getter, js_name = bufferOverflowed)]
        pub fn buffer_overflowed(&self) -> bool {
            self.inner.buffer_overflowed()
        }

        /// Adds one metaball matching r186 `addBall(...)`.
        #[wasm_bindgen(js_name = addBall)]
        #[allow(clippy::too_many_arguments)]
        pub fn add_ball(
            &mut self,
            ballx: f64,
            bally: f64,
            ballz: f64,
            strength: f64,
            subtract: f64,
            has_color: bool,
            r: f64,
            g: f64,
            b: f64,
        ) {
            let color = has_color.then_some([r, g, b]);
            self.inner
                .add_ball(ballx, bally, ballz, strength, subtract, color);
        }

        /// Adds a batch of metaballs in ONE Wasm boundary crossing.
        ///
        /// `packed` is a flat sequence of 9-element tuples:
        /// `[ballx, bally, ballz, strength, subtract, has_color (0.0 or 1.0), r, g, b]`.
        #[wasm_bindgen(js_name = addBallBatch)]
        pub fn add_ball_batch(&mut self, packed: &[f64]) -> Result<u32, JsValue> {
            if !packed.len().is_multiple_of(9) {
                return Err(JsValue::from_str(
                    "addBallBatch expects packed length divisible by 9",
                ));
            }
            let mut count = 0u32;
            for chunk in packed.chunks_exact(9) {
                let color = (chunk[5] != 0.0).then_some([chunk[6], chunk[7], chunk[8]]);
                self.inner
                    .add_ball(chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], color);
                count = count.saturating_add(1);
            }
            Ok(count)
        }

        /// Adds a plane along the X axis.
        #[wasm_bindgen(js_name = addPlaneX)]
        pub fn add_plane_x(&mut self, strength: f64, subtract: f64) {
            self.inner.add_plane_x(strength, subtract);
        }

        /// Adds a plane along the Y axis.
        #[wasm_bindgen(js_name = addPlaneY)]
        pub fn add_plane_y(&mut self, strength: f64, subtract: f64) {
            self.inner.add_plane_y(strength, subtract);
        }

        /// Adds a plane along the Z axis.
        #[wasm_bindgen(js_name = addPlaneZ)]
        pub fn add_plane_z(&mut self, strength: f64, subtract: f64) {
            self.inner.add_plane_z(strength, subtract);
        }

        /// Sets one scalar field cell `(x, y, z)`.
        #[wasm_bindgen(js_name = setCell)]
        pub fn set_cell(&mut self, x: u32, y: u32, z: u32, value: f64) {
            self.inner
                .set_cell(x as usize, y as usize, z as usize, value);
        }

        /// Reads one scalar field cell `(x, y, z)` (`NaN` if out of bounds).
        #[wasm_bindgen(js_name = getCell)]
        pub fn get_cell(&self, x: u32, y: u32, z: u32) -> f64 {
            self.inner
                .get_cell(x as usize, y as usize, z as usize)
                .map_or(f64::NAN, f64::from)
        }

        /// Applies the 8-diagonal-neighbor blur filter.
        pub fn blur(&mut self, intensity: f64) {
            self.inner.blur(intensity);
        }

        /// Polygonizes the scalar field and returns emitted vertex count (`drawRange.count`).
        pub fn update(&mut self, flat_shading: bool) -> u32 {
            self.inner.update(flat_shading).vertex_count as u32
        }

        /// Copies ONLY the active emitted position floats directly into a caller-owned
        /// JS `Float32Array` via `js_sys::Float32Array::copy_from` — zero inbound JS->Wasm
        /// copy, zero temporary Wasm allocation, preserving TypedArray buffer identity (`===`).
        #[wasm_bindgen(js_name = copyActivePositions)]
        pub fn copy_active_positions(&self, dst: &js_sys::Float32Array) -> u32 {
            let src = self.inner.active_positions();
            let n = src.len().min(dst.length() as usize);
            if n > 0 {
                dst.subarray(0, n as u32).copy_from(&src[..n]);
            }
            n as u32
        }

        /// Copies ONLY the active emitted normal floats directly into a caller-owned JS `Float32Array`.
        #[wasm_bindgen(js_name = copyActiveNormals)]
        pub fn copy_active_normals(&self, dst: &js_sys::Float32Array) -> u32 {
            let src = self.inner.active_normals();
            let n = src.len().min(dst.length() as usize);
            if n > 0 {
                dst.subarray(0, n as u32).copy_from(&src[..n]);
            }
            n as u32
        }

        /// Copies ONLY the active emitted UV floats directly into a caller-owned JS `Float32Array`.
        #[wasm_bindgen(js_name = copyActiveUvs)]
        pub fn copy_active_uvs(&self, dst: &js_sys::Float32Array) -> u32 {
            let src = self.inner.active_uvs();
            let n = src.len().min(dst.length() as usize);
            if n > 0 {
                dst.subarray(0, n as u32).copy_from(&src[..n]);
            }
            n as u32
        }

        /// Copies ONLY the active emitted color floats directly into a caller-owned JS `Float32Array`.
        #[wasm_bindgen(js_name = copyActiveColors)]
        pub fn copy_active_colors(&self, dst: &js_sys::Float32Array) -> u32 {
            let src = self.inner.active_colors();
            let n = src.len().min(dst.length() as usize);
            if n > 0 {
                dst.subarray(0, n as u32).copy_from(&src[..n]);
            }
            n as u32
        }
    }
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use browser::WasmMarchingCubes;

pub use f3d_scene::marching_cubes::{MarchingCubesError, marching_cubes_field};

/// Run a private polygonization transaction. Even an empty surface has a cache
/// and edge history, so a zero-length reply unambiguously means refusal.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_update(
    field: Vec<f32>,
    normal_cache: Vec<f32>,
    palette: Vec<f32>,
    scratch: &[f32],
    size: u32,
    isolation: f64,
    flat_shading: bool,
    enable_uvs: bool,
    enable_colors: bool,
    max_polys: u32,
) -> Vec<f32> {
    MarchingCubesKernel::update_owned(
        field,
        normal_cache,
        palette,
        scratch,
        size as usize,
        isolation,
        flat_shading,
        enable_uvs,
        enable_colors,
        max_polys as usize,
    )
    .unwrap_or_default()
}

/// Polygonize a grid whose public cache X sentinels were all checked as zero.
/// Return the compact endpoint and touch mask prefix instead of a dense cache.
/// After the field step publishes its windows, the adapter can lend us that
/// private JS allocation. Larger surfaces still get their own exact result.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_update_reset(
    field: Vec<f32>,
    palette: Vec<f32>,
    scratch: &[f32],
    size: u32,
    isolation: f64,
    flat_shading: bool,
    enable_uvs: bool,
    enable_colors: bool,
    max_polys: u32,
    storage: Option<js_sys::ArrayBuffer>,
) -> js_sys::Float32Array {
    let mesh = MarchingCubesKernel::update_owned(
        field,
        None,
        palette,
        scratch,
        size as usize,
        isolation,
        flat_shading,
        enable_uvs,
        enable_colors,
        max_polys as usize,
    )
    .unwrap_or_default();
    let len = mesh.len() as u32;
    if let Some(buffer) = storage
        && buffer.byte_length() / 4 >= len
    {
        let result = js_sys::Float32Array::new_with_byte_offset_and_length(&buffer, 0, len);
        result.copy_from(&mesh);
        return result;
    }
    js_sys::Float32Array::from(mesh.as_slice())
}

/// One synchronous ball batch followed immediately by its verified update.
/// No Wasm view escapes. The caller releases this owner even on a guard miss.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub struct MarchingCubesStep {
    size: u32,
    field: Vec<f32>,
    palette: Vec<f32>,
    pending: Option<PreparedMesh>,
}

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
struct PreparedMesh {
    mesh: Vec<f32>,
    lengths: [usize; 4],
}

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
impl MarchingCubesStep {
    /// Consume the samples once. A second attempt fails the grid length check.
    pub fn finish(
        &mut self,
        scratch: &[f32],
        isolation: f64,
        flat_shading: bool,
        enable_uvs: bool,
        max_polys: u32,
        storage: js_sys::ArrayBuffer,
    ) -> js_sys::Float32Array {
        let colors = !self.palette.is_empty();
        self.pending = None;
        f3d_marching_cubes_update_reset(
            core::mem::take(&mut self.field),
            core::mem::take(&mut self.palette),
            scratch,
            self.size,
            isolation,
            flat_shading,
            enable_uvs,
            colors,
            max_polys,
            Some(storage),
        )
    }

    /// Retain the streams until the adapter has validated the touch mask,
    /// edge endpoints, public capacities and all backing stores. Only this
    /// compact reply uses the first reserved mask slot as the vertex count.
    pub fn prepare_mesh(
        &mut self,
        scratch: &[f32],
        isolation: f64,
        flat_shading: bool,
        enable_uvs: bool,
        max_polys: u32,
        storage: js_sys::ArrayBuffer,
    ) -> js_sys::Float32Array {
        self.pending = None;
        let colors = !self.palette.is_empty();
        let size = self.size as usize;
        let mut mesh = Vec::new();
        let Some(mut prefix) = MarchingCubesKernel::update_owned_streams(
            core::mem::take(&mut self.field),
            None,
            core::mem::take(&mut self.palette),
            scratch,
            size,
            isolation,
            flat_shading,
            enable_uvs,
            colors,
            max_polys as usize,
            Some(&mut mesh),
        ) else {
            return js_sys::Float32Array::new_with_length(0);
        };
        // update_owned bounds size at 128 and triangles at 100,000.
        let header = 6 + size.pow(3).div_ceil(16) + 108;
        let width = 6 + 2 * usize::from(enable_uvs) + 3 * usize::from(colors);
        if prefix.len() != header || storage.byte_length() as usize / 4 < header {
            return js_sys::Float32Array::new_with_length(0);
        }
        let floats = mesh.len();
        if !floats.is_multiple_of(3 * width) || floats / width > 3 * max_polys as usize {
            return js_sys::Float32Array::new_with_length(0);
        }
        let count = floats / width;
        let xyz = 3 * count;
        prefix[0] = count as f32;
        let reply =
            js_sys::Float32Array::new_with_byte_offset_and_length(&storage, 0, header as u32);
        reply.copy_from(&prefix);
        self.pending = Some(PreparedMesh {
            mesh,
            lengths: [
                xyz,
                xyz,
                if enable_uvs { 2 * count } else { 0 },
                if colors { xyz } else { 0 },
            ],
        });
        reply
    }

    /// Consume the result once, even on refusal. The host provides fresh
    /// native views over isolated, fixed arrays, as in begin_step_into.
    /// False guarantees that none of the four destinations were touched.
    pub fn publish_mesh(
        &mut self,
        positions: js_sys::Float32Array,
        normals: js_sys::Float32Array,
        uvs: js_sys::Float32Array,
        colors: js_sys::Float32Array,
    ) -> bool {
        let Some(prepared) = self.pending.take() else {
            return false;
        };
        let outputs = [positions, normals, uvs, colors];
        for (i, view) in outputs.iter().enumerate() {
            if view.length() as usize != prepared.lengths[i]
                || prepared.lengths[i] != 0
                    && outputs[..i]
                        .iter()
                        .any(|other| view.buffer() == other.buffer())
            {
                return false;
            }
        }
        let mut offset = 0;
        for (view, len) in outputs.iter().zip(prepared.lengths) {
            if len != 0 {
                view.copy_from(&prepared.mesh[offset..offset + len]);
                offset += len;
            }
        }
        true
    }
}

/// Publish only the touched windows to private JS storage. Retain the exact
/// grid allocations needed by the next polygonizer in this application.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_begin_step(
    field_len: u32,
    palette_len: u32,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
    storage: js_sys::ArrayBuffer,
    colors: bool,
) -> Result<MarchingCubesStep, wasm_bindgen::JsValue> {
    let len = field_len.saturating_add(palette_len);
    if len > storage.byte_length() / 4 {
        return Err(wasm_bindgen::JsValue::from_str("field reply too small"));
    }
    let reply = js_sys::Float32Array::new_with_byte_offset_and_length(&storage, 0, len);
    f3d_marching_cubes_begin_step_into(
        reply.subarray(0, field_len),
        reply.subarray(field_len, len),
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
        colors,
    )
}

/// Write the two verified, cleared windows only after computing the whole
/// batch. The host supplies ordinary fixed subviews with native copy methods.
/// Neither view is retained by the polygonizer.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_begin_step_into(
    samples_out: js_sys::Float32Array,
    rgb_out: js_sys::Float32Array,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
    colors: bool,
) -> Result<MarchingCubesStep, wasm_bindgen::JsValue> {
    let field_len = samples_out.length();
    let palette_len = rgb_out.length();
    if field_len != 0 && palette_len != 0 && samples_out.buffer() == rgb_out.buffer() {
        let a = samples_out.byte_offset();
        let b = rgb_out.byte_offset();
        if a < b.saturating_add(rgb_out.byte_length())
            && b < a.saturating_add(samples_out.byte_length())
        {
            return Err(wasm_bindgen::JsValue::from_str("overlapping field windows"));
        }
    }
    let range = |base: u32, n| base as usize..base.saturating_add(n) as usize;
    let samples = range(field_base, field_len);
    let rgb = range(palette_base, palette_len);
    let (field, palette) = f3d_scene::marching_cubes::marching_cubes_cleared_grid(
        size,
        balls,
        planes,
        samples.clone(),
        rgb.clone(),
        colors,
        max_iterations,
    )
    .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))?;
    samples_out.copy_from(&field[samples]);
    rgb_out.copy_from(if colors { &palette[rgb] } else { &palette });
    Ok(MarchingCubesStep {
        size,
        field,
        palette: if colors { palette } else { Vec::new() },
        pending: None,
    })
}

/// Copy both completed windows into one private JS result without first
/// concatenating them in linear memory. No public grid is touched here.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_field_windows(
    field: Vec<f32>,
    palette: Vec<f32>,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
) -> Result<js_sys::Float32Array, wasm_bindgen::JsValue> {
    f3d_marching_cubes_field_into(
        field,
        palette,
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
        None,
    )
}

/// The adapter proved both live windows contain only positive zero. Rebuild
/// those exact inputs locally, bounded by the grid and private reply storage.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_cleared_field_into(
    field_len: u32,
    palette_len: u32,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
    storage: js_sys::ArrayBuffer,
) -> Result<js_sys::Float32Array, wasm_bindgen::JsValue> {
    if !(1..=256).contains(&size) {
        return Err(wasm_bindgen::JsValue::from_str("invalid field size"));
    }
    let points = size.pow(3);
    if field_base.saturating_add(field_len) > points
        || palette_base.saturating_add(palette_len) > 3 * points
        || field_len + palette_len > storage.byte_length() / 4
    {
        return Err(wasm_bindgen::JsValue::from_str("invalid cleared windows"));
    }
    f3d_marching_cubes_field_into(
        vec![0.0; field_len as usize],
        vec![0.0; palette_len as usize],
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
        Some(storage),
    )
}

/// Fill a compiler-private JS buffer after both windows have succeeded. Create
/// the exact-length view here so no caller-owned typed array receives a Wasm
/// memory view. The public grids remain separate until host validation.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_field_into(
    field: Vec<f32>,
    palette: Vec<f32>,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
    storage: Option<js_sys::ArrayBuffer>,
) -> Result<js_sys::Float32Array, wasm_bindgen::JsValue> {
    let (field, palette) = f3d_scene::marching_cubes::marching_cubes_field_windows(
        field,
        palette,
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
    )
    .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))?;
    let len = field
        .len()
        .checked_add(palette.len())
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| wasm_bindgen::JsValue::from_str("field result too large"))?;
    let split = field.len() as u32;
    let result = match storage {
        Some(buffer) if buffer.byte_length() / 4 < len => {
            return Err(wasm_bindgen::JsValue::from_str("field reply too small"));
        }
        Some(buffer) => js_sys::Float32Array::new_with_byte_offset_and_length(&buffer, 0, len),
        None => js_sys::Float32Array::new_with_length(len),
    };
    result.subarray(0, split).copy_from(&field);
    result.subarray(split, len).copy_from(&palette);
    Ok(result)
}

/// Evaluates an admitted ball/plane span, returning field then palette values.
/// Inputs and the output are owned copies, never borrowed Wasm memory views.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn f3d_marching_cubes_field(
    field: Vec<f32>,
    palette: Vec<f32>,
    size: u32,
    balls: &[f64],
    planes: &[f64],
    field_base: u32,
    palette_base: u32,
    max_iterations: u32,
) -> Result<Vec<f32>, wasm_bindgen::JsValue> {
    marching_cubes_field(
        field,
        palette,
        size,
        balls,
        planes,
        field_base,
        palette_base,
        max_iterations,
    )
    .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))
}
