//! Thin runtime boundary for one synchronous, owned transform transaction.
//! Object guards and publication remain with the caller; no host callback or
//! asynchronous yield occurs while the parent's numeric input slice is borrowed.

pub use f3d_scene::transform_batch::{
    AUTOMATIC_TRANSFORM_STRIDE, TRANSFORM_BATCH_STRIDE, TransformBatchError,
    update_automatic_transforms, update_transform_batch, update_transform_batch_owned,
};

// The packet belongs to this transaction. Consume seven doubles before
// writing four, so the reply never overwrites a subsequent input row.
#[cfg(any(test, all(feature = "browser-app", target_arch = "wasm32")))]
fn euler_quaternions(packet: &mut [f64]) -> Result<&[f64], &'static str> {
    use f3d_math::{EulerOrder, Quaternion};

    if !packet.len().is_multiple_of(7) {
        return Err("incomplete Euler row");
    }
    let mut out = 0;
    for i in (0..packet.len()).step_by(7) {
        // Branch order of the pinned Quaternion.setFromEuler switch.
        let order = match packet[i + 6] {
            0.0 => EulerOrder::XYZ,
            1.0 => EulerOrder::YXZ,
            2.0 => EulerOrder::ZXY,
            3.0 => EulerOrder::ZYX,
            4.0 => EulerOrder::YZX,
            5.0 => EulerOrder::XZY,
            _ => return Err("invalid Euler order"),
        };
        let mut q = Quaternion::identity();
        q.set_from_euler_half_angles(
            order,
            [packet[i], packet[i + 1], packet[i + 2]],
            [packet[i + 3], packet[i + 4], packet[i + 5]],
        );
        packet[out..out + 4].copy_from_slice(&[q.x, q.y, q.z, q.w]);
        out += 4;
    }
    Ok(&packet[..out])
}

/// The host computes native half-angle trig before entry. wasm-bindgen
/// copies the packet so the private JS reply may reuse its input storage.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_euler_quaternions_into(
    mut packet: Vec<f64>,
    reply: js_sys::Float64Array,
) -> Result<js_sys::Float64Array, wasm_bindgen::JsValue> {
    let quaternions = euler_quaternions(&mut packet).map_err(wasm_bindgen::JsValue::from_str)?;
    if reply.length() as usize != quaternions.len() {
        return Err(wasm_bindgen::JsValue::from_str(
            "invalid Euler reply length",
        ));
    }
    reply.copy_from(quaternions);
    Ok(reply)
}

#[test]
fn euler_packet_checks_each_order_before_returning_a_reply() {
    assert!(euler_quaternions(&mut []).unwrap().is_empty());
    assert!(euler_quaternions(&mut [0.0; 8]).is_err());
    let row = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    for order in [-1.0, 0.5, 6.0, f64::NAN, f64::INFINITY] {
        let mut packet = row.repeat(2);
        packet[13] = order;
        assert!(euler_quaternions(&mut packet).is_err());
    }
    let mut packet = row.repeat(2);
    packet[7] = 0.0;
    packet[10] = 1.0;
    packet[13] = 5.0;
    assert_eq!(
        euler_quaternions(&mut packet).unwrap(),
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    );
}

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

/// Return only nine basis cells per guarded identity-parent row. Refusal
/// leaves the private input packet untouched for the general path.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_automatic_identity_bases_into(
    state: &[f64],
    storage: js_sys::ArrayBuffer,
) -> Option<js_sys::Float64Array> {
    let bases = f3d_scene::transform_batch::automatic_identity_bases(state)?;
    if bases.len() > (storage.byte_length() / 8) as usize {
        return None;
    }
    let reply =
        js_sys::Float64Array::new_with_byte_offset_and_length(&storage, 0, bases.len() as u32);
    reply.copy_from(&bases);
    Some(reply)
}

/// Return nine local basis elements and the complete world matrix in the
/// caller's private packet. Only callers opting into shared matrices can
/// receive nine elements alone. The binding copies its inputs before this call.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_update_automatic_transforms_into(
    state: &[f64],
    parent: &[f64],
    storage: js_sys::ArrayBuffer,
    share_identical: Option<bool>,
) -> Result<js_sys::Float64Array, wasm_bindgen::JsValue> {
    let matrices = if share_identical == Some(true) {
        f3d_scene::transform_batch::update_automatic_transform_packet(state, parent)
    } else {
        f3d_scene::transform_batch::update_automatic_transform_columns(state, parent)
    }
    .map_err(|error| wasm_bindgen::JsValue::from_str(&error.to_string()))?;
    if matrices.len() > (storage.byte_length() / 8) as usize {
        return Err(wasm_bindgen::JsValue::from_str("transform reply too small"));
    }
    let reply =
        js_sys::Float64Array::new_with_byte_offset_and_length(&storage, 0, matrices.len() as u32);
    reply.copy_from(&matrices);
    Ok(reply)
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
