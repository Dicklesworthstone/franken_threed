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
    automatic_matrices(state, parent, AutomaticOutput::Matrices)
}

/// Like [`update_automatic_transforms`], with nine local basis elements
/// followed by all 16 world elements. The host already has the translation
/// and the local bottom row is always positive zero, zero, zero, one.
pub fn update_automatic_transform_columns(
    state: &[f64],
    parent: &[f64],
) -> Result<Vec<f64>, TransformBatchError> {
    automatic_matrices(state, parent, AutomaticOutput::Columns)
}

/// Like [`update_automatic_transform_columns`], but return only the nine
/// local basis elements per row when every world matrix matches its local
/// matrix bit for bit. The returned length distinguishes the two layouts.
pub fn update_automatic_transform_packet(
    state: &[f64],
    parent: &[f64],
) -> Result<Vec<f64>, TransformBatchError> {
    automatic_matrices(state, parent, AutomaticOutput::ShareIdentical)
}

enum AutomaticOutput {
    Matrices,
    Columns,
    ShareIdentical,
}

// Rows have already passed parent-before-child validation. A root identity
// and canonical identity transforms on every referenced ancestor suffice;
// leaves may have arbitrary transforms. Check a run of siblings just once.
fn identity_parents(state: &[f64], parent: &[f64]) -> bool {
    if parent != Matrix4::identity().elements {
        return false;
    }
    let mut verified = -1.0;
    for row in state.chunks_exact(AUTOMATIC_TRANSFORM_STRIDE) {
        let p = row[10];
        if p >= 0.0 && p != verified {
            let start = p as usize * AUTOMATIC_TRANSFORM_STRIDE;
            if state[start..start + 10] != [0., 0., 0., 0., 0., 0., 1., 1., 1., 1.] {
                return false;
            }
            verified = p;
        }
    }
    true
}

fn append_basis(output: &mut Vec<f64>, local: &Matrix4) {
    for column in [0, 4, 8] {
        output.extend_from_slice(&local.elements[column..column + 3]);
    }
}

// Each identity dot product adds three signed zeros. A nonfinite value or
// negative zero requires the complete multiplication and world matrix check.
fn identity_preserves(local: &Matrix4) -> bool {
    local
        .elements
        .iter()
        .all(|x| x.is_finite() && x.to_bits() != (-0.0f64).to_bits())
}

/// Compose only the local bases of automatic rows. The host must prove the
/// identity ancestors and the omitted translations. Each input is XYZW, XYZ
/// (quaternion, scale). A refusal requires the ordinary transform packet.
pub fn automatic_identity_bases(state: &[f64]) -> Option<Vec<f64>> {
    let rows = state.chunks_exact(7);
    if !rows.remainder().is_empty() {
        return None;
    }
    let mut output = Vec::new();
    output.try_reserve_exact(rows.len().checked_mul(9)?).ok()?;
    for row in rows {
        let mut local = Matrix4::identity();
        local.compose(
            &Vector3::zero(),
            &Quaternion::new(row[0], row[1], row[2], row[3]),
            &Vector3::new(row[4], row[5], row[6]),
        );
        if !identity_preserves(&local) {
            return None;
        }
        append_basis(&mut output, &local);
    }
    Some(output)
}

fn automatic_matrices(
    state: &[f64],
    parent: &[f64],
    layout: AutomaticOutput,
) -> Result<Vec<f64>, TransformBatchError> {
    const STRIDE: usize = AUTOMATIC_TRANSFORM_STRIDE;
    validate_rows(state, parent, STRIDE, 10)?;
    let count = state.len() / STRIDE;
    let basis_only = !matches!(layout, AutomaticOutput::Matrices);
    let mut shared = matches!(layout, AutomaticOutput::ShareIdentical);
    let local_width = if basis_only { 9 } else { 16 };
    let result_stride = local_width + 16;
    let mut output = Vec::new();
    let too_large = |_| TransformBatchError::StateLength {
        length: state.len(),
    };
    if shared && identity_parents(state, parent) {
        output.try_reserve_exact(count * 9).map_err(too_large)?;
        for row in state.chunks_exact(STRIDE) {
            let local = compose(row);
            if !identity_preserves(&local) {
                break;
            }
            append_basis(&mut output, &local);
        }
        if output.len() == count * 9 {
            return Ok(output);
        }
        // Only private arithmetic ran. Keep the original bitwise decision
        // for the complete packet, including a late exceptional row.
        output.clear();
    }
    output
        .try_reserve_exact(count * result_stride)
        .map_err(too_large)?;
    for row in state.chunks_exact(STRIDE) {
        let local = compose(row);
        let p = row[10];
        let parent = if p < 0.0 {
            matrix(parent)
        } else {
            let offset = p as usize * result_stride + local_width;
            matrix(&output[offset..offset + 16])
        };
        let mut world = Matrix4::zero();
        world.multiply_matrices(&parent, &local);
        // Even multiplication by identity can change a signed zero or a
        // non-finite element. Compare the actual results of the source math.
        shared = shared
            && local
                .elements
                .iter()
                .zip(&world.elements)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if basis_only {
            append_basis(&mut output, &local);
        } else {
            output.extend_from_slice(&local.elements);
        }
        output.extend_from_slice(&world.elements);
    }
    // Descendants can refer to any earlier world row until the last multiply.
    // Compact in place only after the proof covers the entire batch.
    if shared {
        for i in 1..count {
            let start = i * result_stride;
            output.copy_within(start..start + local_width, i * local_width);
        }
        output.truncate(count * local_width);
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
            let columns = update_automatic_transform_columns(&packed, &parent).unwrap();
            let packet = update_automatic_transform_packet(&packed, &parent).unwrap();
            assert_eq!(bits(&packet), bits(&columns));
            assert_eq!(columns.len(), rows.len() * 25);
            for (i, output) in columns.chunks_exact(25).enumerate() {
                let mut local = Matrix4::identity().elements;
                for column in 0..3 {
                    local[4 * column..4 * column + 3]
                        .copy_from_slice(&output[3 * column..3 * column + 3]);
                }
                local[12..15].copy_from_slice(&rows[i][3..6]);
                assert_eq!(bits(&local), bits(&matrices[i * 32..i * 32 + 16]));
                assert_eq!(
                    bits(&output[9..]),
                    bits(&matrices[i * 32 + 16..(i + 1) * 32])
                );
            }
            for force in [false, true] {
                let full = update_transform_batch(&rows.concat(), &parent, force).unwrap();
                for (i, row) in full.chunks_exact(TRANSFORM_BATCH_STRIDE).enumerate() {
                    assert_eq!(bits(&row[13..45]), bits(&matrices[i * 32..(i + 1) * 32]));
                }
            }
        }
    }

    #[test]
    fn basis_inputs_preserve_signed_cells_or_refuse_before_reply() {
        let mut rows = [
            [0., 0., 0., 1., 1., 1., 1.],
            [0.6, -0.2, 0.1, 0.75, -2., 0.3, 1.2],
        ];
        let mut full = Vec::new();
        for row in &rows {
            full.extend_from_slice(&[1., 0., 2.]);
            full.extend_from_slice(row);
            full.push(-1.);
        }
        let reference =
            update_automatic_transform_packet(&full, &Matrix4::identity().elements).unwrap();
        let packet = automatic_identity_bases(rows.as_flattened()).unwrap();
        assert_eq!(bits(&packet), bits(&reference));
        assert!(automatic_identity_bases(&rows.as_flattened()[..13]).is_none());
        for value in [-0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            rows[1] = [0., 0., 0., 1., value, 1., 1.];
            assert!(automatic_identity_bases(rows.as_flattened()).is_none());
        }
    }

    #[test]
    fn automatic_packet_shares_only_identical_matrices_across_the_entire_batch() {
        let parent = Matrix4::identity().elements;
        let mut rows = [
            [0., 0., 0., 0., 0., 0., 1., 1., 1., 1., -1.],
            [2., 3., 4., 0., 0., 0., 1., 2., 3., 4., 0.],
            [5., 6., 7., 0., 0., 0., 1., 5., 6., 7., 0.],
        ];
        let columns = update_automatic_transform_columns(rows.as_flattened(), &parent).unwrap();
        let packet = update_automatic_transform_packet(rows.as_flattened(), &parent).unwrap();
        assert_eq!(packet.len(), 27);
        for (shared, full) in packet.chunks_exact(9).zip(columns.chunks_exact(25)) {
            assert_eq!(bits(shared), bits(&full[..9]));
        }
        // The last translation has a negative zero locally, but not after
        // multiplying by its identity parent. No earlier row may be elided.
        rows[2][0] = -0.0;
        let packet = update_automatic_transform_packet(rows.as_flattened(), &parent).unwrap();
        let columns = update_automatic_transform_columns(rows.as_flattened(), &parent).unwrap();
        assert_eq!(bits(&packet), bits(&columns));
        assert_eq!(packet[2 * 25 + 9 + 12].to_bits(), 0);
    }

    #[test]
    fn identity_subtrees_need_only_basis_storage_and_keep_late_exceptions_exact() {
        let parent = Matrix4::identity().elements;
        let tiny = f64::from_bits(1);
        let mut rows = [
            [0., 0., 0., 0., 0., 0., 1., 1., 1., 1., -1.],
            [0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 0.],
            [2., 3., 4., 0.5, 0.25, 0.125, 0.75, 2., 3., 4., 1.],
            [tiny, -2., f64::MAX, 0., 0., 0., 1., 1., 1., 1., 0.],
        ];
        let packet = update_automatic_transform_packet(rows.as_flattened(), &parent).unwrap();
        let columns = update_automatic_transform_columns(rows.as_flattened(), &parent).unwrap();
        assert_eq!(packet.len(), rows.len() * 9);
        assert_eq!(packet.capacity(), packet.len());
        for (basis, full) in packet.chunks_exact(9).zip(columns.chunks_exact(25)) {
            assert_eq!(bits(basis), bits(&full[..9]));
        }
        for (slot, value) in [(10, 2.), (0, -0.), (2, f64::INFINITY), (4, f64::NAN)] {
            let original = rows[3][slot];
            rows[3][slot] = value;
            let packet = update_automatic_transform_packet(rows.as_flattened(), &parent).unwrap();
            let columns = update_automatic_transform_columns(rows.as_flattened(), &parent).unwrap();
            assert_eq!(bits(&packet), bits(&columns));
            rows[3][slot] = original;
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
