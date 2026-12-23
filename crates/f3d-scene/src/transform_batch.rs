//! Synchronous numeric transaction for guarded Three.js r186 descendant updates.
//!
//! The host retains object identity, alias checks, callback barriers and public
//! publication. Both row layouts evaluate parents before children and return
//! owned results without touching public host objects.

use alloc::vec::Vec;
use core::fmt;

use f3d_math::{Matrix4, Quaternion, Vector3};

/// Number of f64 values in one guarded transform row.
pub const TRANSFORM_BATCH_STRIDE: usize = 51;

/// Position, quaternion, scale and parent row for an automatic update.
pub const AUTOMATIC_TRANSFORM_STRIDE: usize = 11;

/// A malformed transaction; no partial result is returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransformBatchError {
    /// The state is malformed or its result does not fit in memory.
    StateLength {
        /// Observed number of f64 values.
        length: usize,
    },
    /// The external parent is not a complete column-major matrix.
    ParentLength {
        /// Observed number of f64 values.
        length: usize,
    },
    /// A parent is neither -1 nor an integral index of an earlier row.
    Parent {
        /// Row containing the invalid parent reference.
        row: usize,
    },
    /// A Boolean layout field is neither zero nor one.
    Flag {
        /// Row containing the invalid flag.
        row: usize,
        /// Offset of the Boolean field within that row.
        field: usize,
    },
}

impl fmt::Display for TransformBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateLength { length } => write!(f, "invalid transform batch length {length}"),
            Self::ParentLength { length } => {
                write!(f, "parent matrix needs 16 values, got {length}")
            }
            Self::Parent { row } => {
                write!(f, "transform row {row} needs an earlier parent row or -1")
            }
            Self::Flag { row, field } => {
                write!(f, "transform row {row} field {field} must be zero or one")
            }
        }
    }
}

impl core::error::Error for TransformBatchError {}

fn matrix(values: &[f64]) -> Matrix4 {
    let mut elements = [0.0; 16];
    elements.copy_from_slice(values);
    Matrix4::from_elements(elements)
}

fn compose(trs: &[f64]) -> Matrix4 {
    let mut local = Matrix4::identity();
    local.compose(
        &Vector3::new(trs[0], trs[1], trs[2]),
        &Quaternion::new(trs[3], trs[4], trs[5], trs[6]),
        &Vector3::new(trs[7], trs[8], trs[9]),
    );
    local
}

/// Evaluates complete automatic, pivot-free subtrees. The caller proves both
/// automatic flags. Composition always marks the world dirty, so the incoming
/// force and previous matrices have no effect on any row.
///
/// Each input has XYZ, XYZW, XYZ and an earlier row index (-1 for the external
/// parent). Each result has 16 local then 16 world elements, both column-major.
/// No affine assumption is made about the external parent.
pub fn update_automatic_transforms(
    state: &[f64],
    parent: &[f64],
) -> Result<Vec<f64>, TransformBatchError> {
    const STRIDE: usize = AUTOMATIC_TRANSFORM_STRIDE;
    validate_rows(state, parent, STRIDE, 10)?;
    let count = state.len() / STRIDE;
    let mut output = Vec::new();
    output
        .try_reserve_exact(count * 32)
        .map_err(|_| TransformBatchError::StateLength {
            length: state.len(),
        })?;
    for row in state.chunks_exact(STRIDE) {
        let local = compose(row);
        let p = row[10];
        let parent = if p < 0.0 {
            matrix(parent)
        } else {
            let offset = p as usize * 32 + 16;
            matrix(&output[offset..offset + 16])
        };
        let mut world = Matrix4::zero();
        world.multiply_matrices(&parent, &local);
        output.extend_from_slice(&local.elements);
        output.extend_from_slice(&world.elements);
    }
    Ok(output)
}

/// Evaluates the numeric portion of pinned `updateMatrixWorld` / `updateWorldMatrix`.
///
/// Each row contains flags at 0..3; position/quaternion/scale at 3..13; local
/// and world matrices at 13..29 and 29..45; parent index at 45; outgoing force
/// at 46; and pivot presence/XYZ at 47..51. Parent -1 denotes the already-updated
/// external owner, not an identity root. Both matrices keep all 16 components.
///
/// Layout, parents and flags are validated for the entire batch before evaluation.
/// Numeric payloads retain signed zero, exceptional values and non-unit quaternions.
/// Disabled automatic world updates preserve the supplied world matrix while an
/// update still clears its dirty flag and propagates force to its descendants.
/// The host must publish only the fields that the original source operation writes.
pub fn update_transform_batch(
    state: &[f64],
    parent: &[f64],
    force: bool,
) -> Result<Vec<f64>, TransformBatchError> {
    validate(state, parent)?;
    Ok(evaluate(state.to_vec(), parent, force))
}

/// Evaluates an owned state buffer in place, retaining its allocation.
///
/// This has the same transaction contract as [`update_transform_batch`]. It
/// avoids a second Rust-side copy when the host boundary already owns the state.
/// Every row is validated before any numerical or flag update is performed.
pub fn update_transform_batch_owned(
    state: Vec<f64>,
    parent: &[f64],
    force: bool,
) -> Result<Vec<f64>, TransformBatchError> {
    validate(&state, parent)?;
    Ok(evaluate(state, parent, force))
}

fn validate(state: &[f64], parent: &[f64]) -> Result<(), TransformBatchError> {
    validate_rows(state, parent, TRANSFORM_BATCH_STRIDE, 45)
}

fn validate_rows(
    state: &[f64],
    parent: &[f64],
    stride: usize,
    parent_field: usize,
) -> Result<(), TransformBatchError> {
    if state.len() % stride != 0 {
        return Err(TransformBatchError::StateLength {
            length: state.len(),
        });
    }
    if parent.len() != 16 {
        return Err(TransformBatchError::ParentLength {
            length: parent.len(),
        });
    }
    for (row, values) in state.chunks_exact(stride).enumerate() {
        if stride == TRANSFORM_BATCH_STRIDE {
            for field in [0, 1, 2, 46, 47] {
                if values[field] != 0.0 && values[field] != 1.0 {
                    return Err(TransformBatchError::Flag { row, field });
                }
            }
        }
        let p = values[parent_field];
        if p != -1.0 && (!p.is_finite() || p < 0.0 || p as usize >= row || (p as usize) as f64 != p)
        {
            return Err(TransformBatchError::Parent { row });
        }
    }
    Ok(())
}

fn evaluate(mut output: Vec<f64>, parent: &[f64], force: bool) -> Vec<f64> {
    for base in (0..output.len()).step_by(TRANSFORM_BATCH_STRIDE) {
        let p = output[base + 45];
        let parent_base = if p < 0.0 {
            None
        } else {
            Some(p as usize * TRANSFORM_BATCH_STRIDE)
        };
        let mut child_force = parent_base.map_or(force, |offset| output[offset + 46] == 1.0);
        if output[base] == 1.0 {
            let mut local = compose(&output[base + 3..base + 13]);
            if output[base + 47] == 1.0 {
                let [px, py, pz] = [output[base + 48], output[base + 49], output[base + 50]];
                let te = &mut local.elements;
                te[12] += px - te[0] * px - te[4] * py - te[8] * pz;
                te[13] += py - te[1] * px - te[5] * py - te[9] * pz;
                te[14] += pz - te[2] * px - te[6] * py - te[10] * pz;
            }
            output[base + 13..base + 29].copy_from_slice(&local.elements);
            output[base + 2] = 1.0;
        }
        if output[base + 2] == 1.0 || child_force {
            if output[base + 1] == 1.0 {
                let parent =
                    matrix(parent_base.map_or(parent, |offset| &output[offset + 29..offset + 45]));
                let local = matrix(&output[base + 13..base + 29]);
                let mut world = Matrix4::zero();
                world.multiply_matrices(&parent, &local);
                output[base + 29..base + 45].copy_from_slice(&world.elements);
            }
            output[base + 2] = 0.0;
            child_force = true;
        }
        output[base + 46] = if child_force { 1.0 } else { 0.0 };
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(parent: f64) -> [f64; TRANSFORM_BATCH_STRIDE] {
        let mut values = [0.0; TRANSFORM_BATCH_STRIDE];
        values[0] = 1.0;
        values[1] = 1.0;
        values[9..13].fill(1.0);
        values[13..29].copy_from_slice(&Matrix4::identity().elements);
        values[29..45].copy_from_slice(&Matrix4::identity().elements);
        values[45] = parent;
        values
    }

    fn translation(x: f64, y: f64, z: f64) -> [f64; 16] {
        let mut matrix = Matrix4::identity().elements;
        matrix[12..15].copy_from_slice(&[x, y, z]);
        matrix
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn automatic_matrices_match_full_rows_with_projective_parent_and_siblings() {
        let mut parent = translation(-1.0, 4.0, 0.5);
        parent[3] = -0.25;
        parent[15] = 2.0;
        for x in [-0.0, -5.0, 1e16, f64::INFINITY, f64::NAN] {
            let mut rows = [row(-1.0), row(0.0), row(0.0), row(1.0), row(-1.0)];
            rows[0][3..13].copy_from_slice(&[x, -0.0, 3.0, 1.0, -0.3, 0.0, 2.0, -1.0, 0.0, 1.5]);
            rows[1][4] = -3.0;
            rows[2][3] = 2.0;
            let mut packed = Vec::new();
            for row in &rows {
                packed.extend_from_slice(&row[3..13]);
                packed.push(row[45]);
            }
            let matrices = update_automatic_transforms(&packed, &parent).unwrap();
            for force in [false, true] {
                let full = update_transform_batch(&rows.concat(), &parent, force).unwrap();
                for (i, row) in full.chunks_exact(TRANSFORM_BATCH_STRIDE).enumerate() {
                    assert_eq!(bits(&row[13..45]), bits(&matrices[i * 32..(i + 1) * 32]));
                }
            }
        }
    }

    #[test]
    fn automatic_transform_layout_rejects_invalid_tail_and_forward_parent() {
        let mut rows = [0.0; 22];
        rows[10] = -1.0;
        let parent = [0.0; 16];
        assert!(update_automatic_transforms(&rows[..21], &parent).is_err());
        assert!(update_automatic_transforms(&rows, &parent[..15]).is_err());
        for p in [-2.0, 0.5, 1.0, f64::NAN, f64::INFINITY] {
            rows[21] = p;
            assert_eq!(
                update_automatic_transforms(&rows, &parent),
                Err(TransformBatchError::Parent { row: 1 })
            );
        }
    }

    #[test]
    fn owned_transaction_reuses_its_allocation_and_matches_borrowed_results() {
        let mut input = Vec::with_capacity(256);
        input.extend([row(-1.0), row(0.0)].concat());
        let expected = update_transform_batch(&input, &translation(1.0, 2.0, 3.0), true).unwrap();
        let (pointer, capacity) = (input.as_ptr(), input.capacity());
        let result =
            update_transform_batch_owned(input, &translation(1.0, 2.0, 3.0), true).unwrap();
        assert_eq!((result.as_ptr(), result.capacity()), (pointer, capacity));
        assert_eq!(bits(&result), bits(&expected));
    }

    #[test]
    fn parent_before_child_hierarchy_and_sibling_roots_use_current_results() {
        let mut rows = [row(-1.0), row(0.0), row(1.0), row(-1.0)];
        for (node, position) in rows.iter_mut().zip([
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [4.0, 0.0, 0.0],
        ]) {
            node[3..6].copy_from_slice(&position);
        }
        let input = rows.concat();
        let original = bits(&input);
        let output = update_transform_batch(&input, &translation(10.0, 20.0, 30.0), false).unwrap();
        for (node, expected) in output.chunks_exact(51).zip([
            [11.0, 20.0, 30.0],
            [11.0, 22.0, 30.0],
            [11.0, 22.0, 33.0],
            [14.0, 20.0, 30.0],
        ]) {
            assert_eq!(&node[41..44], &expected);
            assert_eq!((node[2], node[46]), (0.0, 1.0));
        }
        assert_eq!(bits(&input), original);
    }

    #[test]
    fn manual_world_boundaries_propagate_force_without_leaking_into_siblings() {
        let mut rows = [row(-1.0), row(0.0), row(-1.0)];
        for node in &mut rows {
            node[0] = 0.0;
        }
        rows[0][1] = 0.0;
        rows[0][2] = 1.0;
        rows[0][29..45].copy_from_slice(&translation(7.0, 8.0, 9.0));
        rows[1][13..29].copy_from_slice(&translation(1.0, 2.0, 3.0));
        rows[2][13..29].copy_from_slice(&translation(100.0, 200.0, 300.0));
        rows[2][29..45].copy_from_slice(&translation(42.0, 43.0, 44.0));
        let output =
            update_transform_batch(&rows.concat(), &Matrix4::identity().elements, false).unwrap();
        assert_eq!(&output[29..45], &translation(7.0, 8.0, 9.0));
        assert_eq!(&output[51 + 29..51 + 45], &translation(8.0, 10.0, 12.0));
        assert_eq!(&output[102 + 29..102 + 45], &translation(42.0, 43.0, 44.0));
        assert_eq!(
            (output[2], output[46], output[51 + 46], output[102 + 46]),
            (0.0, 1.0, 1.0, 0.0)
        );
        let forced =
            update_transform_batch(&rows.concat(), &Matrix4::identity().elements, true).unwrap();
        assert_eq!(
            &forced[102 + 29..102 + 45],
            &translation(100.0, 200.0, 300.0)
        );
    }

    #[test]
    fn pivots_use_nonunit_quaternion_and_negative_scale_without_normalizing() {
        let mut input = row(-1.0);
        input[3..6].copy_from_slice(&[8.0, -3.0, 7.0]);
        input[6] = 2.0;
        input[10..13].copy_from_slice(&[-1.0, 2.0, 3.0]);
        input[47..51].copy_from_slice(&[1.0, 3.0, 4.0, 5.0]);
        let output = update_transform_batch(&input, &Matrix4::identity().elements, false).unwrap();
        let expected = [
            -1.0, -0.0, -0.0, 0.0, 0.0, -14.0, 8.0, 0.0, 0.0, -12.0, -21.0, 0.0, 14.0, 117.0, 85.0,
            1.0,
        ];
        assert_eq!(bits(&output[13..29]), bits(&expected));
        assert_eq!(&output[29..45], &expected);

        // r186 subtracts pivot products from left to right. Grouping the dot
        // product first would lose the unit offset and incorrectly yield zero.
        input[3..6].fill(0.0);
        input[6..10].copy_from_slice(&[1.0, 1.0, 0.0, 0.0]);
        input[10..13].copy_from_slice(&[-1.0, 0.5, 1.0]);
        input[48..51].copy_from_slice(&[1e16, 1.0, 0.0]);
        let output = update_transform_batch(&input, &Matrix4::identity().elements, false).unwrap();
        assert_eq!(output[25], -1.0);
    }

    #[test]
    fn manual_projective_matrices_keep_the_full_fourth_row() {
        let mut input = row(-1.0);
        input[0] = 0.0;
        input[2] = 1.0;
        input[13..29].copy_from_slice(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 6.0, 7.0, 8.0, 5.0,
        ]);
        let parent = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let output = update_transform_batch(&input, &parent, false).unwrap();
        assert_eq!(
            &output[29..45],
            &[
                2.0, 4.0, 6.0, 8.0, 15.0, 18.0, 21.0, 24.0, 36.0, 40.0, 44.0, 48.0, 178.0, 204.0,
                230.0, 256.0
            ]
        );
    }

    #[test]
    fn exceptional_numeric_payloads_are_accepted_and_untouched_values_keep_bits() {
        let mut input = row(-1.0);
        input[0] = 0.0;
        input[13..17].copy_from_slice(&[
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0042),
        ]);
        input[29..33].copy_from_slice(&[-0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
        assert_eq!(
            bits(&update_transform_batch(&input, &Matrix4::identity().elements, false).unwrap()),
            bits(&input)
        );
        input[0] = 1.0;
        input[3] = -0.0;
        input[4] = f64::INFINITY;
        input[6] = f64::NAN;
        let output = update_transform_batch(&input, &Matrix4::identity().elements, false).unwrap();
        assert_eq!(output[25].to_bits(), (-0.0f64).to_bits());
        assert!(output[14].is_nan());
        assert_eq!(output[26], f64::INFINITY);
    }

    #[test]
    fn invalid_late_rows_return_no_partial_result_or_input_mutation() {
        let valid = [row(-1.0), row(0.0), row(1.0)].concat();
        for parent in [-2.0, 0.5, 2.0, f64::NAN, f64::INFINITY] {
            let mut input = valid.clone();
            input[102 + 45] = parent;
            let before = bits(&input);
            assert_eq!(
                update_transform_batch(&input, &Matrix4::identity().elements, false),
                Err(TransformBatchError::Parent { row: 2 })
            );
            assert_eq!(bits(&input), before);
        }
        for field in [0, 1, 2, 46, 47] {
            let mut input = valid.clone();
            input[102 + field] = 2.0;
            assert_eq!(
                update_transform_batch(&input, &Matrix4::identity().elements, false),
                Err(TransformBatchError::Flag { row: 2, field })
            );
        }
        assert!(matches!(
            update_transform_batch(&valid[..50], &[0.0; 16], false),
            Err(TransformBatchError::StateLength { length: 50 })
        ));
        assert!(matches!(
            update_transform_batch(&valid, &[0.0; 15], false),
            Err(TransformBatchError::ParentLength { length: 15 })
        ));
        assert!(
            update_transform_batch(&[], &[0.0; 16], false)
                .unwrap()
                .is_empty()
        );
    }
}
