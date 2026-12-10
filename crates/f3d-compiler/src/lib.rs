//! `f3d-compiler`: Semantic IR, bounded worklist optimizer, Plan §4.3 island/effect
//! analysis, Plan §4.8 partial-evaluation environment rules, irreversible renderer
//! route/escape analysis, and typed application specialization tying `f3d-scene`,
//! `f3d-shader`, and `f3d-graph` together.
//!
//! Position in dependency direction:
//! `f3d-core`, `f3d-scene`, `f3d-shader`, `f3d-graph` <- `f3d-compiler`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod bundle_reader;
pub mod codegen;
pub mod ir;
pub mod island_analysis;
pub mod partial_eval;
pub mod route;
pub mod worklist;

pub use bundle_reader::{BundleReadError, INGEST_BUNDLE_SCHEMA_VERSION};
#[cfg(feature = "serde")]
pub use bundle_reader::{read_ingested_bundle_json, read_ingested_bundle_value};
pub use codegen::{
    CompiledAppArtifact, CompiledPipeline, CompilerError, MaterialSpec, compile_specialized_app,
};
pub use ir::{
    EffectId, EffectKind, ExprId, ExprKind, ForceWebGlState, FunctionId, IrArena, IrEffect,
    IrExpr, IrFunction, IrImport, IrModule, IrObject, IrObservation, IrProperty, IrStmt,
    IrSummary, IrValue, ModuleId, NumericOp, NumericType, ObjectId, ObjectShape, ObservationId,
    ObservationKind, PropertyId, RendererSite, SemanticIr, SiteId, StmtId, StmtKind,
    UnboundSource, ValueId, file_span,
};
pub use island_analysis::{
    AdmissionAnswers, IslandAnalysisReport, IslandCandidate, IslandKind, IslandRefusal,
    IslandRefusalReason, MutatorRecord, NumericSemanticsSummary, ObjectOwnershipDecision,
    ObservationBoundarySummary, PropertyReadRecord, PropertyWriteRecord, analyze_islands,
};
pub use partial_eval::{
    ALL_UNBOUND_SOURCES, BranchDecision, CaptureAdvisory, CounterAdvancePrologue, CounterClass,
    FoldDecision, PartialEvalReport, RuntimeEnvironment, analyze_partial_eval,
};
pub use route::{
    ImportRequirement, RendererSiteDecision, RouteDecision, RoutePlan, SiteRouteClass,
    SiteRouteReason, VisualPresetMode, analyze_application_routes, classify_renderer_sites,
};
pub use worklist::{
    CompilerPass, FixpointStatus, PassTraceEntry, WorklistConfig, WorklistOptimizer,
    WorklistOutcome,
};
