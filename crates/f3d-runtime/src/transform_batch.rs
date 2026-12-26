//! Thin runtime boundary for one synchronous, owned transform transaction.
//! Object guards and publication remain with the caller; no host callback or
//! asynchronous yield occurs while the parent's numeric input slice is borrowed.

pub use f3d_scene::transform_batch::{
    AUTOMATIC_TRANSFORM_STRIDE, TRANSFORM_BATCH_STRIDE, TransformBatchError,
    update_automatic_transforms, update_transform_batch, update_transform_batch_owned,
};

// The source loop leaves its last Matrix4 and sphere visible to earlier
// callbacks that captured them. Sphere.union also writes two shared vectors,
// but only for nonempty operands with distinct centers. Leave that last
// vector-writing iteration and the rest of the loop to the source. When no
// vector was written, only the final matrix and sphere need materialization.
#[cfg(any(test, all(feature = "browser-app", target_arch = "wasm32")))]
fn instance_sphere_prefix(
    matrices: &[f32],
    local: f3d_math::Sphere,
) -> Option<(usize, f3d_math::Sphere)> {
    use f3d_math::{Matrix4, Sphere};

    let (rows, tail) = matrices.as_chunks::<16>();
    if !tail.is_empty() || rows.len() < 2 {
        return None;
    }
    let finite = |s: &Sphere| {
        s.radius.is_finite()
            && s.center.x.is_finite()
            && s.center.y.is_finite()
            && s.center.z.is_finite()
    };
    let mut bounds = Sphere::empty();
    let mut prefix = None;
    for (i, row) in rows.iter().enumerate() {
        let mut next = local;
        next.apply_matrix4(&Matrix4 {
            elements: row.map(f64::from),
        });
        if !finite(&next) {
            return None;
        }
        if !bounds.is_empty() && !next.is_empty() && bounds.center != next.center {
            prefix = Some((i, bounds));
        }
        if i == rows.len() - 1 {
            return prefix.or(Some((i, bounds)));
        }
        bounds.union(&next);
        if !finite(&bounds) {
            return None;
        }
    }
    None
}

// InstancedMesh.raycast visits instances in ascending order. Stop before
// the first Mesh.raycast that can reach the far check or any geometry code.
// Keep the last miss in JS, too: it materializes the source's shared
// matrices, sphere, ray and scratch vector before any observable hit.
#[cfg(any(test, all(feature = "browser-app", target_arch = "wasm32")))]
fn instance_ray_prefix(matrices: &[f32], query: &[f64]) -> usize {
    use f3d_math::{Matrix4, Ray, Sphere, Vector3};

    let (rows, tail) = matrices.as_chunks::<16>();
    let Some((world, [x, y, z, radius, ox, oy, oz, dx, dy, dz, near])) =
        query.split_first_chunk::<16>()
    else {
        return 0;
    };
    if !tail.is_empty() || *radius < 0.0 || !query.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let world = Matrix4 { elements: *world };
    let local = Sphere::new(Vector3::new(*x, *y, *z), *radius);
    let mut ray = Ray::new(Vector3::new(*ox, *oy, *oz), Vector3::new(*dx, *dy, *dz));
    ray.recast(*near);
    for (i, row) in rows.iter().enumerate() {
        let mut matrix = Matrix4::identity();
        matrix.multiply_matrices(
            &world,
            &Matrix4 {
                elements: row.map(f64::from),
            },
        );
        let mut sphere = local;
        sphere.apply_matrix4(&matrix);
        if !sphere.radius.is_finite()
            || sphere.contains_point(&ray.origin)
            || ray.intersect_sphere(&sphere).is_some()
        {
            return i.saturating_sub(1);
        }
    }
    rows.len().saturating_sub(1)
}

/// Prefix of definite sphere misses. Query is world[16], sphere center/radius,
/// ray origin/direction and near distance, in the caller's original precision.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_instance_ray_prefix(matrices: Vec<f32>, query: Vec<f64>) -> u32 {
    instance_ray_prefix(&matrices, &query) as u32
}

#[test]
fn instance_picking_retains_the_last_miss_and_every_possible_hit() {
    use f3d_math::Matrix4;
    let mut query = Matrix4::identity().elements.to_vec();
    query.extend([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0]);
    let mut row = Matrix4::identity().elements.map(|v| v as f32);
    row[12] = 4.0;
    let mut rows = row.repeat(6);
    assert_eq!(instance_ray_prefix(&rows, &query), 5);
    rows[3 * 16 + 12] = 1.0; // Tangency is a candidate.
    assert_eq!(instance_ray_prefix(&rows, &query), 2);
    query[26] = 8.0; // All six are now behind the ray.
    assert_eq!(instance_ray_prefix(&rows, &query), 5);
    query[26] = 5.0;
    query[12] = -4.0; // The recast origin is inside the first instance.
    assert_eq!(instance_ray_prefix(&rows, &query), 0);
    assert_eq!(instance_ray_prefix(&rows, &query[..26]), 0);
    assert_eq!(instance_ray_prefix(&rows[1..], &query), 0);
}

/// Reduce complete column-major Float32 instance rows in source order.
/// A zero return keeps the entire loop in JS and leaves the reply unchanged.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_instance_sphere_prefix(
    matrices: Vec<f32>,
    x: f64,
    y: f64,
    z: f64,
    radius: f64,
    reply: js_sys::Float64Array,
) -> u32 {
    let local = f3d_math::Sphere::new(f3d_math::Vector3::new(x, y, z), radius);
    if reply.length() == 4
        && let Some((count, result)) = instance_sphere_prefix(&matrices, local)
    {
        let c = result.center;
        reply.copy_from(&[c.x, c.y, c.z, result.radius]);
        return count as u32;
    }
    0
}

#[test]
fn instance_bounds_leave_the_last_scratch_writes_to_the_source() {
    use f3d_math::{Matrix4, Sphere, Vector3};

    let local = Sphere::new(Vector3::zero(), 1.0);
    let row = Matrix4::identity().elements.map(|cell| cell as f32);
    let mut rows = row.repeat(4);
    assert_eq!(instance_sphere_prefix(&rows, local), Some((3, local)));
    rows[16 + 12] = 4.0;
    rows[32 + 12] = 2.0;
    rows[48 + 12] = 2.0;
    assert_eq!(instance_sphere_prefix(&rows, local), Some((1, local)));
    rows[48 + 12] = -16.0;
    let combined = Sphere::new(Vector3::new(2.0, 0.0, 0.0), 3.0);
    assert_eq!(instance_sphere_prefix(&rows, local), Some((3, combined)));
    assert_eq!(
        instance_sphere_prefix(&rows, Sphere::empty()),
        Some((3, Sphere::empty()))
    );
    for length in [0, 16, 31, 63] {
        assert!(instance_sphere_prefix(&rows[..length], local).is_none());
    }
    rows[63] = 0.0;
    assert!(instance_sphere_prefix(&rows, local).is_none());
}

// One action at a common interval. Each row holds the lane count, two
// four-lane samples and the two browser SLERP weights (unused for lerp).
// The binding owns a copy, so compact results into already consumed rows.
#[cfg(any(test, all(feature = "browser-app", target_arch = "wasm32")))]
fn action_samples(packet: &mut [f64], alpha: f64) -> Result<&[f64], &'static str> {
    if !packet.len().is_multiple_of(11) {
        return Err("incomplete animation sample");
    }
    let mut out = 0;
    for i in (0..packet.len()).step_by(11) {
        let sample = match packet[i] {
            3.0 => {
                let mut value = [0.0; 4];
                for j in 0..3 {
                    value[j] = packet[i + 1 + j] * (1.0 - alpha) + packet[i + 5 + j] * alpha;
                }
                value
            }
            4.0 => f3d_math::Quaternion::slerp_flat_with_weights(
                core::array::from_fn(|j| packet[i + 1 + j]),
                core::array::from_fn(|j| packet[i + 5 + j]),
                alpha,
                |_| [packet[i + 9], packet[i + 10]],
            ),
            _ => return Err("unsupported animation sample"),
        };
        packet[out..out + 4].copy_from_slice(&sample);
        out += 4;
    }
    Ok(&packet[..out])
}

/// Sample a contiguous action packet without entering the application.
/// The private destination can overlap the original JS input buffer.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_action_samples_into(
    mut packet: Vec<f64>,
    alpha: f64,
    reply: js_sys::Float64Array,
) -> Result<js_sys::Float64Array, wasm_bindgen::JsValue> {
    let result = action_samples(&mut packet, alpha).map_err(wasm_bindgen::JsValue::from_str)?;
    if reply.length() as usize != result.len() {
        return Err(wasm_bindgen::JsValue::from_str(
            "invalid action reply length",
        ));
    }
    reply.copy_from(result);
    Ok(reply)
}

#[test]
fn action_samples_preserve_lane_order_and_source_quaternion_branches() {
    let mut input = [
        [3., -0., 3., 8., 7., -0., 11., -4., 9., 0., 0.],
        [4., 1., 0., 0., 0., -0.6, -0.8, 0., 0., 0.5, 0.25],
        [4., 0., 0., 0., 1., 0., 0., 0., 2., f64::NAN, f64::NAN],
    ]
    .concat();
    let result = action_samples(&mut input, 0.25).unwrap();
    assert!(result[0].is_sign_negative());
    assert_eq!(
        result,
        &[-0., 5., 5., 0., 0.65, 0.2, 0., 0., 0., 0., 0., 1.]
    );
    assert!(action_samples(&mut [0.; 11], 0.5).is_err());
    assert!(action_samples(&mut [3.; 12], 0.5).is_err());
}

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
