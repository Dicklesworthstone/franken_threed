//! `f3d-compiler`: Route/island admission analysis and typed application
//! specialization tying `f3d-scene`, `f3d-shader`, and `f3d-graph` together.
//!
//! Position in dependency direction:
//! `f3d-core`, `f3d-scene`, `f3d-shader`, `f3d-graph` <- `f3d-compiler`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod codegen;
pub mod route;

pub use codegen::{
    CompiledAppArtifact, CompiledPipeline, CompilerError, MaterialSpec, compile_specialized_app,
};
pub use route::{
    ImportRequirement, RouteDecision, RoutePlan, VisualPresetMode, analyze_application_routes,
};
