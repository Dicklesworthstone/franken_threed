//! Thin runtime/Wasm facade over `f3d-scene::simd_compose`.
//!
//! Core scalar and portable SIMD flat-slice batch matrix composition lives in
//! `crates/f3d-scene/src/simd_compose.rs`. This module retains only public
//! re-exports and the browser `wasm-bindgen` exports.
#![forbid(unsafe_code)]

pub use f3d_scene::simd_compose::{
    ComposeMode, SimdComposeError, batch_compose_f64_scalar, batch_compose_f64_simd,
};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
/// WebAssembly export: executes scalar batch matrix composition over flat `f64` slices.
pub fn f3d_batch_compose_scalar(
    positions: &[f64],
    quaternions: &[f64],
    scales: &[f64],
) -> Result<Vec<f64>, wasm_bindgen::JsValue> {
    batch_compose_f64_scalar(positions, quaternions, scales)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

/// Composes automatic local matrices with sparse Object3D pivots in one call.
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_batch_compose_pivoted(
    positions: &[f64],
    quaternions: &[f64],
    scales: &[f64],
    rows: &[u32],
    pivots: &[f64],
) -> Result<Vec<f64>, wasm_bindgen::JsValue> {
    f3d_scene::simd_compose::batch_compose_f64_pivoted(positions, quaternions, scales, rows, pivots)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
/// WebAssembly export: executes SIMD batch matrix composition over flat `f64` slices.
pub fn f3d_batch_compose_simd(
    positions: &[f64],
    quaternions: &[f64],
    scales: &[f64],
) -> Result<Vec<f64>, wasm_bindgen::JsValue> {
    batch_compose_f64_simd(positions, quaternions, scales)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Native host export matching the Wasm signature for host test verification.
pub fn f3d_batch_compose_scalar(
    positions: &[f64],
    quaternions: &[f64],
    scales: &[f64],
) -> Result<Vec<f64>, SimdComposeError> {
    batch_compose_f64_scalar(positions, quaternions, scales)
}

#[cfg(not(all(feature = "browser", target_arch = "wasm32")))]
/// Native host export matching the Wasm signature for host test verification.
pub fn f3d_batch_compose_simd(
    positions: &[f64],
    quaternions: &[f64],
    scales: &[f64],
) -> Result<Vec<f64>, SimdComposeError> {
    batch_compose_f64_simd(positions, quaternions, scales)
}
