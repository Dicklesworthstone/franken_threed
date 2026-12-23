//! Thin runtime boundary for one synchronous, owned transform transaction.
//! Object guards and publication remain with the caller; no host callback or
//! asynchronous yield occurs while the parent's numeric input slice is borrowed.

pub use f3d_scene::transform_batch::{
    TRANSFORM_BATCH_STRIDE, TransformBatchError, update_transform_batch,
    update_transform_batch_owned,
};

/// Evaluates a guarded transform batch in the application's shared Rust runtime.
/// The owned input is validated, updated and returned without a second Rust copy.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_update_transform_batch(
    state: Vec<f64>,
    parent: &[f64],
    force: bool,
) -> Result<Vec<f64>, wasm_bindgen::JsValue> {
    update_transform_batch_owned(state, parent, force)
        .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))
}
