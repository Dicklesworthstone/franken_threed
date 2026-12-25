//! 4D quaternion primitive with `f64` public semantics matching Three.js r186 `Quaternion`.

use crate::jsnum::{js_max, js_min};
use crate::matrix4::Matrix4;
use crate::narrowing::{NarrowingError, NarrowingTolerance, check_narrow_f64};
use crate::vector3::Vector3;
use core::fmt;

#[inline]
fn clamp_scalar(value: f64, min: f64, max: f64) -> f64 {
    js_max(min, js_min(max, value))
}

/// A quaternion represented by components `(x, y, z, w)`.
///
/// Note: Quaternions are not automatically normalized on construction or in `compose`
/// to preserve authored non-unit quaternions and match Three.js r186 exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quaternion {
    /// X component.
    pub x: f64,
    /// Y component.
    pub y: f64,
    /// Z component.
    pub z: f64,
    /// W (scalar) component.
    pub w: f64,
}

impl Quaternion {
    /// Constructs a new quaternion with explicit `(x, y, z, w)` components.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// Constructs the identity quaternion `(0.0, 0.0, 0.0, 1.0)`.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }

    /// Sets the components of this quaternion.
    #[inline]
    pub fn set(&mut self, x: f64, y: f64, z: f64, w: f64) -> &mut Self {
        self.x = x;
        self.y = y;
        self.z = z;
        self.w = w;
        self
    }

    /// Copies components from another quaternion into this instance.
    #[inline]
    pub fn copy(&mut self, q: &Self) -> &mut Self {
        self.x = q.x;
        self.y = q.y;
        self.z = q.z;
        self.w = q.w;
        self
    }

    /// Computes the dot product with quaternion `v`.
    #[inline]
    pub fn dot(&self, v: &Self) -> f64 {
        self.x * v.x + self.y * v.y + self.z * v.z + self.w * v.w
    }

    /// Computes the squared Euclidean length of the 4D quaternion.
    #[inline]
    pub fn length_sq(&self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    /// Computes the Euclidean length of the 4D quaternion.
    #[inline]
    pub fn length(&self) -> f64 {
        self.length_sq().sqrt()
    }

    /// Normalizes this quaternion.
    ///
    /// If length is zero, resets to identity `(0.0, 0.0, 0.0, 1.0)` matching Three.js r186.
    #[inline]
    pub fn normalize(&mut self) -> &mut Self {
        let l = self.length();
        if l == 0.0 {
            self.x = 0.0;
            self.y = 0.0;
            self.z = 0.0;
            self.w = 1.0;
        } else {
            let inv_l = 1.0 / l;
            self.x *= inv_l;
            self.y *= inv_l;
            self.z *= inv_l;
            self.w *= inv_l;
        }
        self
    }

    /// Inverts this quaternion via conjugate (assumes unit length, matching Three.js r186).
    #[inline]
    pub fn invert(&mut self) -> &mut Self {
        self.conjugate()
    }

    /// Returns the rotational conjugate of this quaternion (`x = -x, y = -y, z = -z`).
    #[inline]
    pub fn conjugate(&mut self) -> &mut Self {
        self.x = -self.x;
        self.y = -self.y;
        self.z = -self.z;
        self
    }

    /// Multiplies quaternion `a` by `b` and stores the result in this instance (`self = a * b`).
    #[inline]
    pub fn multiply_quaternions(&mut self, a: &Self, b: &Self) -> &mut Self {
        let qax = a.x;
        let qay = a.y;
        let qaz = a.z;
        let qaw = a.w;

        let qbx = b.x;
        let qby = b.y;
        let qbz = b.z;
        let qbw = b.w;

        self.x = qax * qbw + qaw * qbx + qay * qbz - qaz * qby;
        self.y = qay * qbw + qaw * qby + qaz * qbx - qax * qbz;
        self.z = qaz * qbw + qaw * qbz + qax * qby - qay * qbx;
        self.w = qaw * qbw - qax * qbx - qay * qby - qaz * qbz;

        self
    }

    /// Multiplies this quaternion by `q` (`self = self * q`).
    #[inline]
    pub fn multiply(&mut self, q: &Self) -> &mut Self {
        let a = *self;
        self.multiply_quaternions(&a, q)
    }

    /// Premultiplies this quaternion by `q` (`self = q * self`).
    #[inline]
    pub fn premultiply(&mut self, q: &Self) -> &mut Self {
        let b = *self;
        self.multiply_quaternions(q, &b)
    }

    /// Sets this quaternion from the given axis and angle.
    ///
    /// Follows Three.js r186 `Quaternion.setFromAxisAngle` scalar operation order:
    /// `half_angle = angle / 2.0`, `s = sin(half_angle)`, `x = axis.x * s`,
    /// `y = axis.y * s`, `z = axis.z * s`, `w = cos(half_angle)`.
    /// Note: Does not normalize `axis` or the resulting quaternion, preserving authored
    /// non-unit inputs matching Three.js r186. Platform libm `sin`/`cos` may exhibit
    /// floating-point tolerance variations against browser JS engines.
    pub fn set_from_axis_angle(&mut self, axis: &Vector3, angle: f64) -> &mut Self {
        let half_angle = angle / 2.0;
        let s = half_angle.sin();

        self.x = axis.x * s;
        self.y = axis.y * s;
        self.z = axis.z * s;
        self.w = half_angle.cos();

        self
    }

    /// Extracts rotation from a 4x4 matrix assuming the upper 3x3 is pure rotation (unscaled).
    ///
    /// Evaluates using the standard Shoemake algorithm matching Three.js r186.
    pub fn set_from_rotation_matrix(&mut self, m: &Matrix4) -> &mut Self {
        let te = &m.elements;
        let m11 = te[0];
        let m12 = te[4];
        let m13 = te[8];
        let m21 = te[1];
        let m22 = te[5];
        let m23 = te[9];
        let m31 = te[2];
        let m32 = te[6];
        let m33 = te[10];

        let trace = m11 + m22 + m33;

        if trace > 0.0 {
            let s = 0.5 / (trace + 1.0).sqrt();
            self.w = 0.25 / s;
            self.x = (m32 - m23) * s;
            self.y = (m13 - m31) * s;
            self.z = (m21 - m12) * s;
        } else if m11 > m22 && m11 > m33 {
            let s = 2.0 * (1.0 + m11 - m22 - m33).sqrt();
            self.w = (m32 - m23) / s;
            self.x = 0.25 * s;
            self.y = (m12 + m21) / s;
            self.z = (m13 + m31) / s;
        } else if m22 > m33 {
            let s = 2.0 * (1.0 + m22 - m11 - m33).sqrt();
            self.w = (m13 - m31) / s;
            self.x = (m12 + m21) / s;
            self.y = 0.25 * s;
            self.z = (m23 + m32) / s;
        } else {
            let s = 2.0 * (1.0 + m33 - m11 - m22).sqrt();
            self.w = (m21 - m12) / s;
            self.x = (m13 + m31) / s;
            self.y = (m23 + m32) / s;
            self.z = 0.25 * s;
        }

        self
    }

    /// Sets this quaternion from Euler angles matching Three.js r186 `Quaternion.setFromEuler`.
    pub fn set_from_euler(&mut self, euler: &crate::euler::Euler) -> &mut Self {
        let x = euler.x;
        let y = euler.y;
        let z = euler.z;
        let order = euler.order;

        let c1 = (x / 2.0).cos();
        let c2 = (y / 2.0).cos();
        let c3 = (z / 2.0).cos();

        let s1 = (x / 2.0).sin();
        let s2 = (y / 2.0).sin();
        let s3 = (z / 2.0).sin();

        self.set_from_euler_half_angles(order, [c1, c2, c3], [s1, s2, s3])
    }

    /// Assembles a quaternion from the cosines and sines of the XYZ half angles.
    /// Browser kernels can supply the host's exact trigonometric results without
    /// changing the subsequent arithmetic or importing browser code here.
    pub fn set_from_euler_half_angles(
        &mut self,
        order: crate::euler::EulerOrder,
        [c1, c2, c3]: [f64; 3],
        [s1, s2, s3]: [f64; 3],
    ) -> &mut Self {
        match order {
            crate::euler::EulerOrder::XYZ => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            crate::euler::EulerOrder::YXZ => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
            crate::euler::EulerOrder::ZXY => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            crate::euler::EulerOrder::ZYX => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
            crate::euler::EulerOrder::YZX => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            crate::euler::EulerOrder::XZY => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
        }

        self
    }

    /// Sets this quaternion to the rotation required to rotate the direction vector
    /// `v_from` to the direction vector `v_to`.
    ///
    /// Follows Three.js r186 `Quaternion.setFromUnitVectors` logic:
    /// - Assumes `v_from` and `v_to` are normalized unit vectors.
    /// - Computes `r = v_from.dot(v_to) + 1.0`.
    /// - If `r < 1e-8` (opposite directions), chooses an orthogonal axis depending on
    ///   whether `|v_from.x| > |v_from.z|` and sets `w = 0.0`.
    /// - Otherwise, sets `(x, y, z)` to `v_from.cross(v_to)` and `w = r`.
    /// - Concludes with `self.normalize()`.
    /// Note: Platform libm `sqrt` may exhibit standard floating-point tolerance variations.
    pub fn set_from_unit_vectors(&mut self, v_from: &Vector3, v_to: &Vector3) -> &mut Self {
        let mut r = v_from.dot(v_to) + 1.0;

        if r < 1e-8 {
            r = 0.0;

            if v_from.x.abs() > v_from.z.abs() {
                self.x = -v_from.y;
                self.y = v_from.x;
                self.z = 0.0;
                self.w = r;
            } else {
                self.x = 0.0;
                self.y = -v_from.z;
                self.z = v_from.y;
                self.w = r;
            }
        } else {
            self.x = v_from.y * v_to.z - v_from.z * v_to.y;
            self.y = v_from.z * v_to.x - v_from.x * v_to.z;
            self.z = v_from.x * v_to.y - v_from.y * v_to.x;
            self.w = r;
        }

        self.normalize()
    }

    /// Computes the orientation angle in radians between this quaternion and `q`.
    ///
    /// Follows Three.js r186 `Quaternion.angleTo` scalar operation order:
    /// `2.0 * acos(|clamp(this.dot(q), -1.0, 1.0)|)`.
    /// Note: Platform libm `acos` may exhibit standard floating-point tolerance variations against browser JS engines.
    #[inline]
    #[must_use]
    pub fn angle_to(&self, q: &Self) -> f64 {
        2.0 * clamp_scalar(self.dot(q), -1.0, 1.0).abs().acos()
    }

    /// Rotates this quaternion by an angular step towards `q` in radians.
    ///
    /// Follows Three.js r186 `Quaternion.rotateTowards` scalar logic.
    /// Ensures that the rotation does not overshoot `q`.
    pub fn rotate_towards(&mut self, q: &Self, step: f64) -> &mut Self {
        let angle = self.angle_to(q);

        if angle == 0.0 {
            return self;
        }

        let t = js_min(1.0, step / angle);
        self.slerp(q, t);
        self
    }

    /// Performs a spherical linear interpolation between this quaternion and `qb` by factor `t`.
    ///
    /// Follows Three.js r186 `Quaternion.slerp` scalar operation order and branching logic:
    /// - If `dot(qb) < 0.0`, flips the sign of `qb` to follow the shortest rotational arc.
    /// - For small angles (`dot >= 0.9995`), performs linear interpolation followed by normalization.
    /// - For spherical interpolation (`dot < 0.9995`), evaluates trigonometric slerp factors.
    /// Note: Platform libm `acos` and `sin` may exhibit floating-point tolerance variations against browser JS engines.
    pub fn slerp(&mut self, qb: &Self, t: f64) -> &mut Self {
        let mut x = qb.x;
        let mut y = qb.y;
        let mut z = qb.z;
        let mut w = qb.w;

        let mut dot = self.dot(qb);

        if dot < 0.0 {
            x = -x;
            y = -y;
            z = -z;
            w = -w;
            dot = -dot;
        }

        let s = 1.0 - t;

        if dot < 0.9995 {
            // slerp
            let theta = dot.acos();
            let sin = theta.sin();

            let s_factor = (s * theta).sin() / sin;
            let t_factor = (t * theta).sin() / sin;

            self.x = self.x * s_factor + x * t_factor;
            self.y = self.y * s_factor + y * t_factor;
            self.z = self.z * s_factor + z * t_factor;
            self.w = self.w * s_factor + w * t_factor;
        } else {
            // for small angles, lerp then normalize
            self.x = self.x * s + x * t;
            self.y = self.y * s + y * t;
            self.z = self.z * s + z * t;
            self.w = self.w * s + w * t;

            self.normalize();
        }

        self
    }

    /// Sets this quaternion to the spherical linear interpolation between `qa` and `qb` by factor `t`.
    ///
    /// Follows Three.js r186 `Quaternion.slerpQuaternions`.
    #[inline]
    pub fn slerp_quaternions(&mut self, qa: &Self, qb: &Self, t: f64) -> &mut Self {
        self.copy(qa);
        self.slerp(qb, t)
    }

    /// Flat buffer spherical linear interpolation following Three.js r186 `Quaternion.slerpFlat`.
    pub fn slerp_flat(
        dst: &mut [f64],
        dst_offset: usize,
        src0: &[f64],
        src_offset0: usize,
        src1: &[f64],
        src_offset1: usize,
        t: f64,
    ) {
        assert!(
            dst.len() >= dst_offset + 4,
            "dst slice too short for slerp_flat"
        );
        assert!(
            src0.len() >= src_offset0 + 4,
            "src0 slice too short for slerp_flat"
        );
        assert!(
            src1.len() >= src_offset1 + 4,
            "src1 slice too short for slerp_flat"
        );

        let a = core::array::from_fn(|i| src0[src_offset0 + i]);
        let b = core::array::from_fn(|i| src1[src_offset1 + i]);
        let value = Self::slerp_flat_with_weights(a, b, t, |dot| {
            let theta = dot.acos();
            let sin = theta.sin();
            [((1.0 - t) * theta).sin() / sin, (t * theta).sin() / sin]
        });
        dst[dst_offset..dst_offset + 4].copy_from_slice(&value);
    }

    /// r186 flat SLERP with a choice of transcendental implementation.
    /// Only the spherical branch requests weights, using the sign-corrected
    /// dot product. Browser batches supply the original JS Math results.
    pub fn slerp_flat_with_weights(
        [mut x0, mut y0, mut z0, mut w0]: [f64; 4],
        [mut x1, mut y1, mut z1, mut w1]: [f64; 4],
        t: f64,
        spherical_weights: impl FnOnce(f64) -> [f64; 2],
    ) -> [f64; 4] {
        if w0 != w1 || x0 != x1 || y0 != y1 || z0 != z1 {
            let mut dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1;

            if dot < 0.0 {
                x1 = -x1;
                y1 = -y1;
                z1 = -z1;
                w1 = -w1;
                dot = -dot;
            }

            let s = 1.0 - t;

            if dot < 0.9995 {
                let [s_factor, t_factor] = spherical_weights(dot);

                x0 = x0 * s_factor + x1 * t_factor;
                y0 = y0 * s_factor + y1 * t_factor;
                z0 = z0 * s_factor + z1 * t_factor;
                w0 = w0 * s_factor + w1 * t_factor;
            } else {
                x0 = x0 * s + x1 * t;
                y0 = y0 * s + y1 * t;
                z0 = z0 * s + z1 * t;
                w0 = w0 * s + w1 * t;

                let f = 1.0 / (x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0).sqrt();
                x0 *= f;
                y0 *= f;
                z0 *= f;
                w0 *= f;
            }
        }

        [x0, y0, z0, w0]
    }

    /// Flat buffer quaternion multiplication following Three.js r186 `Quaternion.multiplyQuaternionsFlat`.
    ///
    /// Multiplies the quaternion at `src0[src_offset0..src_offset0 + 4]` by the quaternion
    /// at `src1[src_offset1..src_offset1 + 4]` and writes the resulting 4-component quaternion
    /// into `dst[dst_offset..dst_offset + 4]`.
    ///
    /// Returns the destination slice `dst` for chaining, matching Three.js r186 `return dst;`.
    ///
    /// # Safety and Invariants
    /// - Follows Three.js r186 scalar operation order exactly:
    ///   `dst[0] = x0 * w1 + w0 * x1 + y0 * z1 - z0 * y1`
    ///   `dst[1] = y0 * w1 + w0 * y1 + z0 * x1 - x0 * z1`
    ///   `dst[2] = z0 * w1 + w0 * z1 + x0 * y1 - y0 * x1`
    ///   `dst[3] = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1`
    /// - Validates bounds of `dst`, `src0`, and `src1` before mutating `dst`. If any slice is too short,
    ///   the function panics before any write, preventing partial destination corruption.
    /// - Reads all 8 input components before writing any destination component.
    ///
    /// # Panics
    /// Panics if `dst.len() < dst_offset + 4`, `src0.len() < src_offset0 + 4`, or `src1.len() < src_offset1 + 4`.
    pub fn multiply_quaternions_flat<'a>(
        dst: &'a mut [f64],
        dst_offset: usize,
        src0: &[f64],
        src_offset0: usize,
        src1: &[f64],
        src_offset1: usize,
    ) -> &'a mut [f64] {
        assert!(
            dst.len() >= dst_offset + 4,
            "dst slice too short for multiply_quaternions_flat (len: {}, required: {})",
            dst.len(),
            dst_offset + 4
        );
        assert!(
            src0.len() >= src_offset0 + 4,
            "src0 slice too short for multiply_quaternions_flat (len: {}, required: {})",
            src0.len(),
            src_offset0 + 4
        );
        assert!(
            src1.len() >= src_offset1 + 4,
            "src1 slice too short for multiply_quaternions_flat (len: {}, required: {})",
            src1.len(),
            src_offset1 + 4
        );

        let x0 = src0[src_offset0];
        let y0 = src0[src_offset0 + 1];
        let z0 = src0[src_offset0 + 2];
        let w0 = src0[src_offset0 + 3];

        let x1 = src1[src_offset1];
        let y1 = src1[src_offset1 + 1];
        let z1 = src1[src_offset1 + 2];
        let w1 = src1[src_offset1 + 3];

        dst[dst_offset] = x0 * w1 + w0 * x1 + y0 * z1 - z0 * y1;
        dst[dst_offset + 1] = y0 * w1 + w0 * y1 + z0 * x1 - x0 * z1;
        dst[dst_offset + 2] = z0 * w1 + w0 * z1 + x0 * y1 - y0 * x1;
        dst[dst_offset + 3] = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1;

        dst
    }

    /// Returns true if all components equal `q`.
    #[inline]
    #[must_use]
    pub fn equals(&self, q: &Self) -> bool {
        self.x == q.x && self.y == q.y && self.z == q.z && self.w == q.w
    }

    /// Returns components as a fixed-size 4-element array `[x, y, z, w]`.
    #[inline]
    pub const fn to_array(&self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Constructs a `Quaternion` from an array `[x, y, z, w]`.
    #[inline]
    pub const fn from_array(a: [f64; 4]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
    }

    /// Resets this quaternion to identity `(0, 0, 0, 1)`.
    ///
    /// Matches Three.js r186 `Quaternion.identity()`.
    #[inline]
    pub fn set_identity(&mut self) -> &mut Self {
        *self = Self::identity();
        self
    }

    /// Sets the components of this quaternion from slice `array` starting at `offset`.
    ///
    /// Validates bounds upfront to guarantee no partial mutation on out-of-range input.
    /// Matches Three.js r186 `Quaternion.fromArray(array, offset)` in the valid native slice domain.
    #[inline]
    pub fn from_slice_offset(&mut self, array: &[f64], offset: usize) -> &mut Self {
        assert!(
            offset + 4 <= array.len(),
            "slice too short for quaternion read"
        );
        self.x = array[offset];
        self.y = array[offset + 1];
        self.z = array[offset + 2];
        self.w = array[offset + 3];
        self
    }

    /// Writes the components of this quaternion into `array` starting at `offset`.
    ///
    /// Validates bounds upfront to guarantee no partial mutation on out-of-range destination.
    /// Matches Three.js r186 `Quaternion.toArray(array, offset)` in the valid native slice domain.
    #[inline]
    pub fn to_slice_offset<'a>(&self, array: &'a mut [f64], offset: usize) -> &'a mut [f64] {
        assert!(
            offset + 4 <= array.len(),
            "destination slice too short for quaternion write"
        );
        array[offset] = self.x;
        array[offset + 1] = self.y;
        array[offset + 2] = self.z;
        array[offset + 3] = self.w;
        array
    }

    /// Narrows this `f64` quaternion into `[f32; 4]`, verifying that precision loss does not
    /// exceed `max_abs_err` or `max_rel_err`. Non-finite values (`NaN`, `Infinity`) are preserved.
    pub fn to_f32_checked(
        &self,
        max_abs_err: f64,
        max_rel_err: f64,
    ) -> Result<[f32; 4], NarrowingError> {
        self.to_f32_with_policy(max_abs_err, max_rel_err, false)
    }

    /// Strict narrowing: rejects non-finite components (`NaN`, `Infinity`) and checks tolerance.
    pub fn to_f32_strict(
        &self,
        max_abs_err: f64,
        max_rel_err: f64,
    ) -> Result<[f32; 4], NarrowingError> {
        self.to_f32_with_policy(max_abs_err, max_rel_err, true)
    }

    /// Narrows this quaternion with explicit `NarrowingTolerance` parameters.
    pub fn to_f32_with_tolerance(
        &self,
        tolerance: NarrowingTolerance,
        strict: bool,
    ) -> Result<[f32; 4], NarrowingError> {
        self.to_f32_with_policy(tolerance.max_abs_err, tolerance.max_rel_err, strict)
    }

    /// Checked narrowing helper evaluating each component with optional strict non-finite rejection.
    pub fn to_f32_with_policy(
        &self,
        max_abs_err: f64,
        max_rel_err: f64,
        strict: bool,
    ) -> Result<[f32; 4], NarrowingError> {
        let x = check_narrow_f64(self.x, 0, max_abs_err, max_rel_err, strict)?;
        let y = check_narrow_f64(self.y, 1, max_abs_err, max_rel_err, strict)?;
        let z = check_narrow_f64(self.z, 2, max_abs_err, max_rel_err, strict)?;
        let w = check_narrow_f64(self.w, 3, max_abs_err, max_rel_err, strict)?;
        Ok([x, y, z, w])
    }
}

impl fmt::Display for Quaternion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Quaternion({}, {}, {}, {})",
            self.x, self.y, self.z, self.w
        )
    }
}

impl Default for Quaternion {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiply_quaternions_flat_basic_identity() {
        let src_ident = [0.0, 0.0, 0.0, 1.0];
        let src_q = [1.5, -2.5, 3.0, 0.5];
        let mut dst = [0.0; 4];

        Quaternion::multiply_quaternions_flat(&mut dst, 0, &src_q, 0, &src_ident, 0);
        assert_eq!(dst, [1.5, -2.5, 3.0, 0.5]);

        let mut dst2 = [0.0; 4];
        Quaternion::multiply_quaternions_flat(&mut dst2, 0, &src_ident, 0, &src_q, 0);
        assert_eq!(dst2, [1.5, -2.5, 3.0, 0.5]);
    }

    #[test]
    fn test_multiply_quaternions_flat_nonzero_offsets_sentinels_nonunit() {
        let src0 = [100.0, 200.0, 1.5, -2.5, 3.0, 0.5, 300.0];
        let src_offset0 = 2;

        let src1 = [-10.0, -20.0, -30.0, 2.0, 1.0, -1.5, 4.0, -40.0];
        let src_offset1 = 3;

        let mut dst = [999.0, 888.0, 0.0, 0.0, 0.0, 0.0, 777.0, 666.0];
        let dst_offset = 2;

        let ret = Quaternion::multiply_quaternions_flat(
            &mut dst,
            dst_offset,
            &src0,
            src_offset0,
            &src1,
            src_offset1,
        );

        assert_eq!(ret.len(), 8);

        // Sentinels untouched
        assert_eq!(dst[0], 999.0);
        assert_eq!(dst[1], 888.0);
        assert_eq!(dst[6], 777.0);
        assert_eq!(dst[7], 666.0);

        // Literal expected values derived from Three.js r186 pinned node oracle
        assert_eq!(dst[2], 7.75);
        assert_eq!(dst[3], -1.25);
        assert_eq!(dst[4], 17.75);
        assert_eq!(dst[5], 6.0);

        // Consistency with Quaternion::multiply_quaternions
        let q0 = Quaternion::new(1.5, -2.5, 3.0, 0.5);
        let q1 = Quaternion::new(2.0, 1.0, -1.5, 4.0);
        let mut q_check = Quaternion::default();
        q_check.multiply_quaternions(&q0, &q1);
        assert_eq!(q_check.x, 7.75);
        assert_eq!(q_check.y, -1.25);
        assert_eq!(q_check.z, 17.75);
        assert_eq!(q_check.w, 6.0);
    }

    #[test]
    fn test_multiply_quaternions_flat_second_oracle_case() {
        let src0 = [0.0, 0.25, -0.75, 1.25, -2.0, 0.0];
        let src1 = [0.0, 0.0, 3.5, 0.5, -1.0, 2.5, 0.0];
        let mut dst = [-1.0, -2.0, -3.0, 0.0, 0.0, 0.0, 0.0, -4.0, -5.0];

        Quaternion::multiply_quaternions_flat(&mut dst, 3, &src0, 1, &src1, 2);

        // Sentinels preserved
        assert_eq!(dst[0], -1.0);
        assert_eq!(dst[1], -2.0);
        assert_eq!(dst[2], -3.0);
        assert_eq!(dst[7], -4.0);
        assert_eq!(dst[8], -5.0);

        // Expected literal components from pinned Three.js
        assert_eq!(dst[3], -6.25);
        assert_eq!(dst[4], 1.75);
        assert_eq!(dst[5], 7.875);
        assert_eq!(dst[6], -4.25);
    }

    #[test]
    fn test_multiply_quaternions_flat_invalid_dst_no_partial_mutation() {
        let mut dst = [11.0, 22.0, 33.0, 44.0, 55.0];
        let src0 = [1.0, 2.0, 3.0, 4.0];
        let src1 = [5.0, 6.0, 7.0, 8.0];

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Quaternion::multiply_quaternions_flat(&mut dst, 2, &src0, 0, &src1, 0);
        }));
        assert!(result.is_err(), "must panic when dst slice is too short");
        assert_eq!(
            dst,
            [11.0, 22.0, 33.0, 44.0, 55.0],
            "dst must have zero partial mutation"
        );

        let mut dst2 = [11.0, 22.0, 33.0, 44.0, 55.0, 66.0];
        let src0_short = [1.0, 2.0];
        let result2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Quaternion::multiply_quaternions_flat(&mut dst2, 1, &src0_short, 0, &src1, 0);
        }));
        assert!(result2.is_err(), "must panic when src0 slice is too short");
        assert_eq!(
            dst2,
            [11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
            "dst must have zero partial mutation on invalid src0"
        );

        let mut dst3 = [11.0, 22.0, 33.0, 44.0, 55.0, 66.0];
        let src1_short = [5.0, 6.0, 7.0];
        let result3 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Quaternion::multiply_quaternions_flat(&mut dst3, 1, &src0, 0, &src1_short, 0);
        }));
        assert!(result3.is_err(), "must panic when src1 slice is too short");
        assert_eq!(
            dst3,
            [11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
            "dst must have zero partial mutation on invalid src1"
        );
    }

    #[test]
    fn test_quaternion_identity_and_array_slice_io_with_oracles() {
        // Node oracle 1: identity on nonunit quaternion resets to (0, 0, 0, 1)
        let mut q = Quaternion::new(1.5, -2.5, 3.0, 0.5);
        q.set_identity();
        assert_eq!(q.x, 0.0);
        assert_eq!(q.y, 0.0);
        assert_eq!(q.z, 0.0);
        assert_eq!(q.w, 1.0);
        assert_eq!(q, Quaternion::identity());

        // Node oracle 2: fromArray with offset 3 from sentinel buffer
        // Input: [99.0, 88.0, 77.0, 0.1, 0.2, 0.3, 0.4, 66.0]
        let buf = [99.0, 88.0, 77.0, 0.1, 0.2, 0.3, 0.4, 66.0];
        let mut q_from = Quaternion::default();
        q_from.from_slice_offset(&buf, 3);
        assert_eq!(q_from.x, 0.1);
        assert_eq!(q_from.y, 0.2);
        assert_eq!(q_from.z, 0.3);
        assert_eq!(q_from.w, 0.4);

        // Node oracle 3: toArray into sentinel buffer at offset 2 preserving sentinels
        // Input q = (0.5, -0.5, 0.7071, 0.25)
        let q_to = Quaternion::new(0.5, -0.5, 0.7071, 0.25);
        let mut dst = [100.0, 200.0, 0.0, 0.0, 0.0, 0.0, 300.0, 400.0];
        q_to.to_slice_offset(&mut dst, 2);
        assert_eq!(dst[0], 100.0);
        assert_eq!(dst[1], 200.0);
        assert_eq!(dst[2], 0.5);
        assert_eq!(dst[3], -0.5);
        assert_eq!(dst[4], 0.7071);
        assert_eq!(dst[5], 0.25);
        assert_eq!(dst[6], 300.0);
        assert_eq!(dst[7], 400.0);

        // Out-of-range bounds checks guarantee zero partial mutation in native slice domain
        let mut q_err = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        let short_src = [99.0, 88.0, 77.0, 0.1, 0.2];
        let res_read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            q_err.from_slice_offset(&short_src, 2);
        }));
        assert!(
            res_read.is_err(),
            "from_slice_offset must panic on out-of-range read"
        );
        assert_eq!(
            q_err,
            Quaternion::new(1.0, 2.0, 3.0, 4.0),
            "quaternion must have zero partial mutation on read failure"
        );

        let mut short_dst = [10.0, 20.0, 30.0, 40.0, 50.0];
        let res_write = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            q_to.to_slice_offset(&mut short_dst, 2);
        }));
        assert!(
            res_write.is_err(),
            "to_slice_offset must panic on out-of-range write"
        );
        assert_eq!(
            short_dst,
            [10.0, 20.0, 30.0, 40.0, 50.0],
            "dst buffer must have zero partial mutation on write failure"
        );
    }
}
