//! `f3d-shader`: Build-time WGSL dead-feature specialization, inter-stage
//! varying packing, material cache keying, and structural WGSL validation.
//!
//! Position in dependency direction: `f3d-core` <- `f3d-shader`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod material_key;
pub mod specializer;
pub mod validator;

pub use material_key::{
    MaterialFeatureFlags, PackedVarying, PackedVaryingLayout, ShaderError, VaryingKind,
    VaryingPacker,
};
pub use specializer::{
    SpecializedShader, emit_specialized_pbr_wgsl, fnv1a_64, specialize_wgsl_template,
};
pub use validator::{
    BindingSlot, ShaderStage, ValidationReport, WorkgroupSize, validate_wgsl_module,
};
