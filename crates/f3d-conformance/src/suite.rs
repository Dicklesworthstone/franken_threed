//! Executable cross-crate conformance suite exercising real product paths across
//! `f3d-core`, `f3d-math`, `f3d-scene`, `f3d-assets`, `f3d-shader`, `f3d-graph`,
//! `f3d-gpu`, and `f3d-compiler`.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use f3d_assets::{
    build_glb, compute_acmr, decode_octahedral_normal_snorm16, encode_octahedral_normal_snorm16,
    optimize_vertex_cache_forsyth, parse_glb, validate_accessor_range,
};
use f3d_compiler::{ImportRequirement, MaterialSpec, VisualPresetMode, compile_specialized_app};
use f3d_core::capability::DeviceLimits;
use f3d_core::manifest::{FeatureEntry, FeatureManifest, FeatureRoute, FeatureStatus};
use f3d_core::ownership::{DataVersion, Epoch};
use f3d_gpu::StagingRing;
use f3d_graph::{ResourceId, build_red_a_blue_b_render_plan};
use f3d_scene::SceneState;
use f3d_shader::{
    ChunkTable, CoordinateConventionOptions, MaterialFeatureFlags, ProgramAssemblyOptions,
    ToonGraphSpec, ToonNodeKind, compile_essl_program_with_conventions, emit_specialized_pbr_wgsl,
    lower_mesh_toon_node_graph,
};

use crate::honesty::{
    BenchmarkClaim, HonestyViolation, audit_feature_manifest, validate_benchmark_claim,
};

/// Result of one executable cross-crate conformance check.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConformanceCheckResult {
    /// Stable check identifier.
    pub name: String,
    /// Implementation owner exercised by this check.
    pub owner: String,
    /// Whether the invariant passed cleanly.
    pub passed: bool,
    /// Concise diagnostic detail.
    pub detail: String,
}

/// Aggregated result of running the workspace conformance suite.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConformanceSuiteReport {
    /// Total checks executed.
    pub total: usize,
    /// Passing check count.
    pub passed: usize,
    /// Failing check count (never dropped from denominator).
    pub failed: usize,
    /// True iff `total > 0 && failed == 0`.
    pub all_passed: bool,
    /// Per-check details.
    pub checks: Vec<ConformanceCheckResult>,
}

fn check_red_a_blue_b_queue_ordering() -> ConformanceCheckResult {
    let mut ring = match StagingRing::new(3, 4096) {
        Ok(r) => r,
        Err(e) => {
            return ConformanceCheckResult {
                name: String::from("red_a_blue_b_queue_ordering"),
                owner: String::from("f3d-gpu+f3d-graph"),
                passed: false,
                detail: format!("ring init failed: {e}"),
            };
        }
    };
    let epoch = Epoch::from_words(0, 1);
    let red_v = DataVersion::from_words(0, 1);
    let blue_v = DataVersion::from_words(0, 2);

    let ok = (|| -> Result<String, String> {
        let slot = ring.begin_frame(epoch).map_err(|e| format!("{e}"))?;
        let slice_a = ring
            .allocate_write(64, 256, red_v)
            .map_err(|e| format!("{e}"))?;
        let slice_b = ring
            .allocate_write(64, 256, blue_v)
            .map_err(|e| format!("{e}"))?;
        if slice_a.frame_slot != slot || slice_b.frame_slot != slot {
            return Err(String::from("slices placed in different slots"));
        }
        if slice_a.byte_offset + slice_a.byte_len > slice_b.byte_offset {
            return Err(String::from("Red-A and Blue-B uniform slices aliased!"));
        }
        let plan = build_red_a_blue_b_render_plan(
            ResourceId::new(1),
            ResourceId::new(2),
            ResourceId::new(3),
            red_v,
            blue_v,
            slice_a.byte_offset as u32,
            slice_b.byte_offset as u32,
            1,
        )
        .map_err(|e| format!("{e:?}"))?;
        ring.finish_frame().map_err(|e| format!("{e}"))?;
        ring.retire_completed_epoch(epoch)
            .map_err(|e| format!("{e}"))?;
        Ok(format!(
            "disjoint offsets {} and {} across {} graph segments",
            slice_a.byte_offset,
            slice_b.byte_offset,
            plan.segment_count()
        ))
    })();

    match ok {
        Ok(detail) => ConformanceCheckResult {
            name: String::from("red_a_blue_b_queue_ordering"),
            owner: String::from("f3d-gpu+f3d-graph"),
            passed: true,
            detail,
        },
        Err(detail) => ConformanceCheckResult {
            name: String::from("red_a_blue_b_queue_ordering"),
            owner: String::from("f3d-gpu+f3d-graph"),
            passed: false,
            detail,
        },
    }
}

fn check_assets_glb_and_mesh_opt() -> ConformanceCheckResult {
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16}]}"#;
    let payload = [0u8; 16];
    let glb = build_glb(json, Some(&payload));
    let parsed = match parse_glb(&glb) {
        Ok(v) => v,
        Err(e) => {
            return ConformanceCheckResult {
                name: String::from("assets_glb_and_mesh_opt"),
                owner: String::from("f3d-assets"),
                passed: false,
                detail: format!("GLB roundtrip failed: {e}"),
            };
        }
    };
    let bin_len = parsed.bin.map_or(0, <[u8]>::len);
    if validate_accessor_range(bin_len, 0, 4, 4, 4, 4).is_err() {
        return ConformanceCheckResult {
            name: String::from("assets_glb_and_mesh_opt"),
            owner: String::from("f3d-assets"),
            passed: false,
            detail: String::from("valid accessor range rejected"),
        };
    }

    // 8x8 scrambled grid: verify Forsyth reduces ACMR and octahedral normal error is tiny.
    let n = 8usize;
    let mut tris = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let i0 = (y * (n + 1) + x) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + (n + 1) as u32;
            let i3 = i2 + 1;
            tris.push([i0, i1, i2]);
            tris.push([i1, i3, i2]);
        }
    }
    let mut seed = 42u32;
    for i in (1..tris.len()).rev() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let j = (seed as usize) % (i + 1);
        tris.swap(i, j);
    }
    let raw: Vec<u32> = tris.into_iter().flatten().collect();
    let before = compute_acmr(&raw, 32);
    let opt = optimize_vertex_cache_forsyth(&raw, (n + 1) * (n + 1));
    let after = compute_acmr(&opt, 32);

    let enc = encode_octahedral_normal_snorm16([0.577_350_26, 0.577_350_26, -0.577_350_26]);
    let dec = decode_octahedral_normal_snorm16(enc);
    let dot = (0.577_350_26 * dec[0] + 0.577_350_26 * dec[1] - 0.577_350_26 * dec[2]).abs();

    let passed = parsed.json == json && after < before && dot > 0.999_999;
    ConformanceCheckResult {
        name: String::from("assets_glb_and_mesh_opt"),
        owner: String::from("f3d-assets"),
        passed,
        detail: format!("GLB ok, ACMR {before:.3} -> {after:.3}, oct_dot={dot:.7}"),
    }
}

fn check_compiler_and_shader_specialization() -> ConformanceCheckResult {
    let mut scene = SceneState::with_capacity(4);
    let root = match scene.insert_node(None) {
        Ok(h) => h,
        Err(e) => {
            return ConformanceCheckResult {
                name: String::from("compiler_and_shader_specialization"),
                owner: String::from("f3d-compiler+f3d-shader+f3d-scene"),
                passed: false,
                detail: format!("scene insert failed: {e:?}"),
            };
        }
    };
    let _ = scene.insert_node(Some(root));

    let plan = match build_red_a_blue_b_render_plan(
        ResourceId::new(1),
        ResourceId::new(2),
        ResourceId::new(3),
        DataVersion::from_words(0, 1),
        DataVersion::from_words(0, 2),
        0,
        256,
        1,
    ) {
        Ok(p) => p,
        Err(e) => {
            return ConformanceCheckResult {
                name: String::from("compiler_and_shader_specialization"),
                owner: String::from("f3d-compiler+f3d-shader+f3d-scene"),
                passed: false,
                detail: format!("plan build failed: {e:?}"),
            };
        }
    };

    let flags = MaterialFeatureFlags::LIT
        .union(MaterialFeatureFlags::PBR_STANDARD)
        .union(MaterialFeatureFlags::NORMAL_MAP)
        .union(MaterialFeatureFlags::TANGENT_ATTR)
        .union(MaterialFeatureFlags::VERTEX_COLORS)
        .union(MaterialFeatureFlags::INSTANCING);
    let limits = DeviceLimits::default_webgpu_limits();
    if let Err(e) = emit_specialized_pbr_wgsl(flags, &limits) {
        return ConformanceCheckResult {
            name: String::from("compiler_and_shader_specialization"),
            owner: String::from("f3d-compiler+f3d-shader+f3d-scene"),
            passed: false,
            detail: format!("shader emit failed: {e}"),
        };
    }

    let reqs = vec![ImportRequirement {
        symbol: String::from("MeshStandardMaterial"),
        category: String::from("material"),
        requires_native_webgl_handle: false,
        is_host_or_tool_component: false,
        uses_dynamic_shader_hook: false,
        supports_static_specialization: true,
    }];
    let mats = vec![
        MaterialSpec {
            label: String::from("m0"),
            flags,
        },
        MaterialSpec {
            label: String::from("m1"),
            flags,
        },
    ];
    match compile_specialized_app(
        "conformance_app",
        VisualPresetMode::Parity,
        &reqs,
        &mats,
        &scene,
        &plan,
        &limits,
    ) {
        Ok(artifact) => {
            let passed = artifact.pipelines.len() == 1
                && artifact.scene_node_count == 2
                && artifact.route_plan.allow_parity_benchmark_claim;
            ConformanceCheckResult {
                name: String::from("compiler_and_shader_specialization"),
                owner: String::from("f3d-compiler+f3d-shader+f3d-scene"),
                passed,
                detail: format!(
                    "deduped 2 materials -> {} pipeline(s), {} varyings, {} nodes",
                    artifact.pipelines.len(),
                    artifact.pipelines[0].varying_locations,
                    artifact.scene_node_count
                ),
            }
        }
        Err(e) => ConformanceCheckResult {
            name: String::from("compiler_and_shader_specialization"),
            owner: String::from("f3d-compiler+f3d-shader+f3d-scene"),
            passed: false,
            detail: format!("{e}"),
        },
    }
}

fn check_four_promises_and_honesty_gates() -> ConformanceCheckResult {
    let mut manifest = FeatureManifest::new_pinned();
    manifest.add_feature(FeatureEntry {
        symbol: String::from("MeshStandardMaterial"),
        category: String::from("material"),
        route: FeatureRoute::SpecializedWebGpu,
        status: FeatureStatus::Verified,
        notes: None,
    });
    manifest.add_feature(FeatureEntry {
        symbol: String::from("OrbitControls"),
        category: String::from("controls"),
        route: FeatureRoute::RetainedJs,
        status: FeatureStatus::Verified,
        notes: None,
    });
    let clean = audit_feature_manifest(&manifest);

    // Non-parity visual preset MUST be rejected by the benchmark honesty gate.
    let studio_claim = BenchmarkClaim {
        workload: String::from("H7"),
        visual_preset: VisualPresetMode::Studio,
        route: FeatureRoute::SpecializedWebGpu,
        hardware_verified: true,
        total_cells: 4,
        failed_cells: 0,
        speedup_ratio_median: 2.0,
        ci95_low: 1.8,
        ci95_high: 2.2,
    };
    let rejected_studio = matches!(
        validate_benchmark_claim(&studio_claim),
        Err(HonestyViolation::NonParityVisualPreset(
            VisualPresetMode::Studio
        ))
    );

    // ExactBackend route MUST be rejected for acceleration claims.
    let exact_claim = BenchmarkClaim {
        visual_preset: VisualPresetMode::Parity,
        route: FeatureRoute::ExactBackend,
        ..studio_claim.clone()
    };
    let rejected_exact = matches!(
        validate_benchmark_claim(&exact_claim),
        Err(HonestyViolation::RouteCannotClaimAcceleration(
            FeatureRoute::ExactBackend
        ))
    );

    // Failed candidate cells MUST block speedup claim.
    let failed_cell_claim = BenchmarkClaim {
        visual_preset: VisualPresetMode::Parity,
        route: FeatureRoute::SpecializedWebGpu,
        failed_cells: 1,
        ..studio_claim
    };
    let rejected_failed = matches!(
        validate_benchmark_claim(&failed_cell_claim),
        Err(HonestyViolation::FailedCellsPresent {
            failed: 1,
            total: 4
        })
    );

    let passed = clean.release_ready
        && clean.verified_specialized_webgpu == 1
        && clean.verified_retained_js == 1
        && rejected_studio
        && rejected_exact
        && rejected_failed;
    ConformanceCheckResult {
        name: String::from("four_promises_and_honesty_gates"),
        owner: String::from("f3d-conformance+f3d-core"),
        passed,
        detail: String::from(
            "separated route counts + studio/exact/failed-cell honesty gates enforced",
        ),
    }
}

fn check_essl_and_toon_lowering() -> ConformanceCheckResult {
    let limits = DeviceLimits::default_webgpu_limits();
    let ok = (|| -> Result<String, String> {
        let mut chunks = ChunkTable::new();
        chunks.insert(
            String::from("scale_chunk"),
            String::from("vec4 applyScale(vec4 v, float s) { return vec4(v.xyz * s, v.w); }\n"),
        );
        let vert = "\
#include <scale_chunk>
attribute vec3 position;
attribute vec2 uv;
uniform mat4 mvp;
uniform float gain;
varying vec2 vUv;
void main() {
    vUv = uv;
    gl_Position = mvp * applyScale(vec4(position, 1.0), gain);
}
";
        let frag = "\
precision highp float;
uniform sampler2D maps[2];
uniform bvec2 flipMask;
varying vec2 vUv;
void main() {
    vec2 u = vec2(flipMask.x ? 1.0 - vUv.x : vUv.x, vUv.y);
    gl_FragColor = texture2D(maps[0], u) * 0.5 + texture2D(maps[1], u) * 0.5;
}
";
        let opts = ProgramAssemblyOptions {
            is_raw_shader: true,
            ..ProgramAssemblyOptions::default()
        };
        let compiled = compile_essl_program_with_conventions(
            "conformance_essl",
            vert,
            frag,
            &chunks,
            &opts,
            &CoordinateConventionOptions::webgl_source(),
            &limits,
        )
        .map_err(|e| format!("{e}"))?;
        if compiled.link.matched_varyings.len() != 1
            || compiled.fragment.normalized.interface.samplers.len() != 2
            || !compiled
                .vertex
                .normalized
                .glsl450
                .contains("gl_Position.z=gl_Position.z*0.5+gl_Position.w*0.5;")
        {
            return Err(String::from(
                "unexpected ESSL link/sampler/clip-Z normalization",
            ));
        }

        let toon_ok = lower_mesh_toon_node_graph(&ToonGraphSpec::h1_instanced(true), &limits)
            .map_err(|e| format!("{e:?}"))?;
        if !toon_ok.fully_translated || toon_ok.wgsl.is_none() {
            return Err(String::from("H1 instanced-color toon failed full lowering"));
        }
        let mut fallback_spec = ToonGraphSpec::h1_regular();
        fallback_spec.nodes.push(ToonNodeKind::CustomOrUnsupported {
            node_class: String::from("CustomCheckNode"),
            reason: String::from("conformance fail-closed probe"),
        });
        let toon_fb =
            lower_mesh_toon_node_graph(&fallback_spec, &limits).map_err(|e| format!("{e:?}"))?;
        if toon_fb.fully_translated || toon_fb.wgsl.is_some() || toon_fb.fallback_count != 1 {
            return Err(String::from("custom TSL node did not fail closed"));
        }

        Ok(format!(
            "ESSL linked {} varying(s), scalarized {} sampler(s), H1 toon {} nodes + custom fallback closed",
            compiled.link.matched_varyings.len(),
            compiled.fragment.normalized.interface.samplers.len(),
            toon_ok.translated_count,
        ))
    })();

    match ok {
        Ok(detail) => ConformanceCheckResult {
            name: String::from("essl_and_toon_lowering"),
            owner: String::from("f3d-shader"),
            passed: true,
            detail,
        },
        Err(detail) => ConformanceCheckResult {
            name: String::from("essl_and_toon_lowering"),
            owner: String::from("f3d-shader"),
            passed: false,
            detail,
        },
    }
}

/// Runs the executable cross-crate workspace conformance suite.
#[must_use]
pub fn run_workspace_conformance_suite() -> ConformanceSuiteReport {
    let checks = vec![
        check_red_a_blue_b_queue_ordering(),
        check_assets_glb_and_mesh_opt(),
        check_compiler_and_shader_specialization(),
        check_essl_and_toon_lowering(),
        check_four_promises_and_honesty_gates(),
    ];
    let total = checks.len();
    let passed = checks.iter().filter(|c| c.passed).count();
    let failed = total - passed;
    ConformanceSuiteReport {
        total,
        passed,
        failed,
        all_passed: total > 0 && failed == 0,
        checks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_conformance_suite_passes_all_invariants() {
        let report = run_workspace_conformance_suite();
        for check in &report.checks {
            assert!(
                check.passed,
                "check '{}' failed: {}",
                check.name, check.detail
            );
        }
        assert!(report.all_passed);
        assert_eq!(report.failed, 0);
        assert_eq!(report.total, 5);
    }

    #[test]
    fn manifest_audit_blocks_every_no_cut_status_variant() {
        let blocking_variants = [
            FeatureStatus::Unclassified,
            FeatureStatus::Unimplemented,
            FeatureStatus::Untested,
            FeatureStatus::KnownRegression,
            FeatureStatus::Stub,
            FeatureStatus::NoOpSubstitute,
            FeatureStatus::CandidateRefusalOnValidSource,
        ];
        let mut manifest = FeatureManifest::new_pinned();
        for (i, status) in blocking_variants.iter().enumerate() {
            manifest.add_feature(FeatureEntry {
                symbol: format!("sym_{i}"),
                category: String::from("test"),
                route: FeatureRoute::SpecializedWebGpu,
                status: *status,
                notes: None,
            });
        }
        let report = audit_feature_manifest(&manifest);
        assert!(!report.release_ready);
        assert_eq!(report.blocking.total(), blocking_variants.len());
        assert_eq!(report.blocking_symbols.len(), blocking_variants.len());

        // Duplicate symbols must block release_ready even when every entry is Verified!
        let mut dup = FeatureManifest::new_pinned();
        for _ in 0..2 {
            dup.add_feature(FeatureEntry {
                symbol: String::from("MeshStandardMaterial"),
                category: String::from("material"),
                route: FeatureRoute::SpecializedWebGpu,
                status: FeatureStatus::Verified,
                notes: None,
            });
        }
        let dup_report = audit_feature_manifest(&dup);
        assert!(!dup_report.release_ready);
        assert_eq!(dup_report.duplicate_symbols, vec!["MeshStandardMaterial"]);
    }
}
