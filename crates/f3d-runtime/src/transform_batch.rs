//! Thin runtime boundary for one synchronous, owned transform transaction.
//! Object guards and publication remain with the caller; no host callback or
//! asynchronous yield occurs while the parent's numeric input slice is borrowed.

pub use f3d_scene::transform_batch::{
    AUTOMATIC_TRANSFORM_STRIDE, TRANSFORM_BATCH_STRIDE, TransformBatchError,
    update_automatic_transforms, update_transform_batch, update_transform_batch_owned,
};

/// Returns the local and world matrices of a guarded automatic subtree.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_update_automatic_transforms(
    state: &[f64],
    parent: &[f64],
) -> Result<Vec<f64>, wasm_bindgen::JsValue> {
    update_automatic_transforms(state, parent)
        .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))
}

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
