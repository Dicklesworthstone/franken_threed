//! Thin shared-runtime boundary for an owned MarchingCubes field transaction.
//! Source object guards, memory admission and atomic publication remain in the
//! host adapter. This call performs no host callback or asynchronous yield.

pub use f3d_scene::marching_cubes::{MarchingCubesError, marching_cubes_field};

/// Evaluates an admitted ball/plane span, returning field then palette values.
/// Inputs and the output are owned copies, never borrowed Wasm memory views.
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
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
