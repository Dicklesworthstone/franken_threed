//! `f3d-compiler`: Semantic IR, bounded worklist optimizer, Plan §4.3 island/effect
//! analysis, Plan §4.5 guards/deopt/materialization/cost model, Plan §4.8 partial-evaluation
//! environment rules, Plan §4.9 synchronous run-to-completion enforcement, Plan §5.6
//! irreversible renderer route/escape analysis, kernel codegen, versioned build reports,
//! and typed application specialization tying `f3d-scene`, `f3d-shader`, and `f3d-graph` together.
//!
//! Position in dependency direction:
//! `f3d-core`, `f3d-scene`, `f3d-shader`, `f3d-graph` <- `f3d-compiler`.
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

pub mod barriers;
pub mod build_cache;
pub mod bundle_reader;
pub mod codegen;
pub mod guards;
pub mod ir;
pub mod island_analysis;
pub mod kernel_emit;
pub mod partial_eval;
pub mod report;
pub mod route;
pub mod sync_contract;
pub mod worklist;

pub use barriers::{
    BarrierPlanSummary, CompoundOp, DirtyBatchBitset, EmittedWriteRewrite, WriteSiteKind,
    WriteSiteSpec, plan_write_barriers, rewrite_write_site,
};
pub use build_cache::{
    ArtifactDigestMismatch, BuildArtifactManifest, BuildUnitCache, BuildUnitKind, BuildUnitSpec,
    CacheEvent, CacheHitStatus, CachedBuildUnit, DEFAULT_BUILD_CACHE_MAX_ENTRIES,
    DeterminismCheckReport, SemanticBuildInputs, derive_unit_cache_key, hash_bytes_hex128,
    verify_deterministic_rebuild,
};
pub use bundle_reader::{BundleReadError, INGEST_BUNDLE_SCHEMA_VERSION};
#[cfg(feature = "serde")]
pub use bundle_reader::{read_ingested_bundle_json, read_ingested_bundle_value};
pub use codegen::{
    CompiledAppArtifact, CompiledPipeline, CompilerError, MaterialSpec, compile_specialized_app,
    lower_material_flags_for_preset,
};
pub use guards::{
    CostModelConstants, CostModelDecision, CostModelInputs, DeoptPlan, DualEmissionPlan,
    GuardCheck, GuardKind, GuardRuntimeState, MaterializationBoundary, MaterializationPlan,
    RuntimeAssumptionSnapshot, evaluate_island_cost, synthesize_guard_plan,
};
pub use ir::{
    EffectId, EffectKind, ExprId, ExprKind, ForceWebGlState, FunctionId, IrArena, IrEffect, IrExpr,
    IrFunction, IrImport, IrModule, IrObject, IrObservation, IrProperty, IrStmt, IrSummary,
    IrValue, LightKind, ModuleId, NumericOp, NumericType, ObjectId, ObjectShape, ObservationId,
    ObservationKind, PropertyId, RendererSite, SemanticIr, SiteId, StmtId, StmtKind, UnboundSource,
    ValueId, file_span,
};
pub use island_analysis::{
    AdmissionAnswers, IslandAnalysisReport, IslandCandidate, IslandKind, IslandRefusal,
    IslandRefusalReason, LightClassification, MutatorRecord, NumericSemanticsSummary,
    ObjectOwnershipDecision, ObservationBoundarySummary, PropertyReadRecord, PropertyWriteRecord,
    analyze_islands, classify_scene_lights,
};
pub use kernel_emit::{
    EmittedKernelBundle, GeneratedCodeSummary, GeneratedSourceMapEntry, emit_application_kernels,
};
pub use partial_eval::{
    ALL_UNBOUND_SOURCES, BranchDecision, CaptureAdvisory, CounterAdvancePrologue, CounterClass,
    FoldDecision, PartialEvalReport, RuntimeEnvironment, analyze_partial_eval,
};
pub use report::{
    AttachedMeasurementSummary, BUILD_REPORT_SCHEMA_VERSION, BarrierCategory, BarrierReportEntry,
    BarriersSection, BuildReport, OwnershipSummary, ReportHeader, StructuralEstimatesSection,
    build_compiler_report,
};
pub use route::{
    ImportRequirement, RendererSiteDecision, RouteDecision, RoutePlan, SiteRouteClass,
    SiteRouteReason, VisualPresetMode, analyze_application_routes, classify_renderer_sites,
};
pub use sync_contract::{
    CancellationLatencyBound, CommitStrategy, LONG_KERNEL_DISCLOSURE_THRESHOLD_US,
    SyncContractReport, SyncViolation, SyncViolationKind, execute_with_commit_strategy,
    verify_synchronous_island,
};
pub use worklist::{
    CompilerPass, FixpointStatus, PassTraceEntry, WorklistConfig, WorklistOptimizer,
    WorklistOutcome,
};
