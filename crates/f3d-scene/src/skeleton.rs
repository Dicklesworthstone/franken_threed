//! Pure Rust/Wasm skeleton bone-palette evaluation for `f3d-scene`.

use alloc::vec::Vec;
use core::fmt;

use f3d_core::layout::{AffineRows, LayoutError};
use f3d_math::Matrix4;

/// Errors produced during skeleton joint-palette evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum SkeletonBatchError {
    /// `bone_world_matrices` and `bone_inverses` have mismatched lengths.
    LengthMismatch {
        /// Number of bone world matrices provided.
        world_count: usize,
        /// Number of inverse bind matrices provided.
        inverse_count: usize,
    },
    /// A bone palette transform is non-affine when affine packing was requested.
    NonAffineBone {
        /// Bone index.
        bone_index: usize,
        /// Underlying layout error.
        layout: LayoutError,
    },
}

impl fmt::Display for SkeletonBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                world_count,
                inverse_count,
            } => {
                write!(
                    f,
                    "skeleton bone count mismatch: {world_count} world vs {inverse_count} inverse"
                )
            }
            Self::NonAffineBone { bone_index, layout } => {
                write!(f, "bone {bone_index} transform is non-affine: {layout}")
            }
        }
    }
}

/// Evaluates Three.js-compatible bone palette matrices (`inv_bind_root * bone_world * bone_inverse`)
/// in `f64` and narrows each matrix to 16 column-major `f32` scalars for GPU skinning textures/storage.
pub fn evaluate_skeleton_palette_mat4(
    inv_mesh_world: &Matrix4,
    bone_world_matrices: &[Matrix4],
    bone_inverses: &[Matrix4],
) -> Result<Vec<[f32; 16]>, SkeletonBatchError> {
    if bone_world_matrices.len() != bone_inverses.len() {
        return Err(SkeletonBatchError::LengthMismatch {
            world_count: bone_world_matrices.len(),
            inverse_count: bone_inverses.len(),
        });
    }
    let mut out = Vec::with_capacity(bone_world_matrices.len());
    for (world, inv_bind) in bone_world_matrices.iter().zip(bone_inverses.iter()) {
        let mut local_bone = Matrix4::identity();
        local_bone.multiply_matrices(inv_mesh_world, world);
        let mut final_mat = Matrix4::identity();
        final_mat.multiply_matrices(&local_bone, inv_bind);
        let mut f32_elems = [0.0f32; 16];
        for (dst, &src) in f32_elems.iter_mut().zip(final_mat.elements.iter()) {
            *dst = src as f32;
        }
        out.push(f32_elems);
    }
    Ok(out)
}

/// Evaluates bone palette matrices and packs them into 48-byte [`AffineRows`] records
/// (25% smaller than 64-byte `mat4x4<f32>` for rigid/affine skinning rigs).
pub fn evaluate_skeleton_palette_affine(
    inv_mesh_world: &Matrix4,
    bone_world_matrices: &[Matrix4],
    bone_inverses: &[Matrix4],
) -> Result<Vec<AffineRows>, SkeletonBatchError> {
    if bone_world_matrices.len() != bone_inverses.len() {
        return Err(SkeletonBatchError::LengthMismatch {
            world_count: bone_world_matrices.len(),
            inverse_count: bone_inverses.len(),
        });
    }
    let mut out = Vec::with_capacity(bone_world_matrices.len());
    for (bone_index, (world, inv_bind)) in bone_world_matrices
        .iter()
        .zip(bone_inverses.iter())
        .enumerate()
    {
        let mut local_bone = Matrix4::identity();
        local_bone.multiply_matrices(inv_mesh_world, world);
        let mut final_mat = Matrix4::identity();
        final_mat.multiply_matrices(&local_bone, inv_bind);
        let affine = final_mat
            .to_affine_rows()
            .map_err(|layout| SkeletonBatchError::NonAffineBone { bone_index, layout })?;
        out.push(affine);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use f3d_math::{Quaternion, Vector3};

    #[test]
    fn skeleton_palette_evaluates_exact_affine_and_mat4() {
        let mut inv_root = Matrix4::identity();
        inv_root.compose(
            &Vector3::new(-1.0, 0.0, 0.0),
            &Quaternion::identity(),
            &Vector3::new(1.0, 1.0, 1.0),
        );
        let mut bone_world = Matrix4::identity();
        bone_world.compose(
            &Vector3::new(4.0, 2.0, 0.0),
            &Quaternion::identity(),
            &Vector3::new(1.0, 1.0, 1.0),
        );
        let mut bone_inv = Matrix4::identity();
        bone_inv.compose(
            &Vector3::new(-1.0, -2.0, 0.0),
            &Quaternion::identity(),
            &Vector3::new(1.0, 1.0, 1.0),
        );

        let mat4s = evaluate_skeleton_palette_mat4(&inv_root, &[bone_world], &[bone_inv]).unwrap();
        assert_eq!(mat4s.len(), 1);
        // (-1 + 4 - 1) = 2, (0 + 2 - 2) = 0
        assert!((mat4s[0][12] - 2.0).abs() < 1e-6);
        assert!(mat4s[0][13].abs() < 1e-6);

        let affines =
            evaluate_skeleton_palette_affine(&inv_root, &[bone_world], &[bone_inv]).unwrap();
        assert_eq!(affines.len(), 1);
        assert!((affines[0].r0[3] - 2.0).abs() < 1e-6);
        assert!(affines[0].r1[3].abs() < 1e-6);
    }
}
