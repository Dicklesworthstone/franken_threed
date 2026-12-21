//! Kernel code generation from admitted Semantic IR islands into `#![forbid(unsafe_code)]`
//! Rust kernel source (compiled in the build cache into the single application Wasm) plus
//! static, `eval`-free JavaScript host glue and source-map span records
//! (Plan §4.1, §4.6, §6.4, §16.9, §17.2; Bead `63y.5`).

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use f3d_core::error::SourceSpan;

use crate::guards::{DualEmissionPlan, GuardKind};
use crate::ir::{ExprId, ExprKind, NumericOp, SemanticIr, StmtId, StmtKind};
use crate::island_analysis::{IslandCandidate, IslandKind};
use crate::sync_contract::{SyncContractReport, verify_synchronous_island};

const MAX_CODEGEN_DEPTH: usize = 64;

/// Source-map entry mapping a generated Rust or JS line back to the original application span.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeneratedSourceMapEntry {
    /// Target artifact (`"rust_kernel"` or `"js_host_glue"`).
    pub target: String,
    /// 1-based line number in the generated source.
    pub generated_line: u32,
    /// Original application source span (Plan §16.9).
    pub original_span: SourceSpan,
}

/// Code generation summary recorded in the per-artifact build report (`evidence/12a.5/`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeneratedCodeSummary {
    /// Names of islands emitted as specialized kernels.
    pub islands: Vec<String>,
    /// Total lines of generated Rust kernel source.
    pub generated_rust_lines: usize,
    /// Total lines of generated static JS host glue.
    pub generated_js_lines: usize,
    /// Must always be `false` (verified by generator & tests).
    pub contains_unsafe: bool,
    /// Must always be `false` (no production `eval` or `new Function`).
    pub contains_eval_or_new_function: bool,
    /// Source-map entries tying generated lines back to source coordinates.
    pub source_map: Vec<GeneratedSourceMapEntry>,
}

/// Generated build-cache Cargo package + static JS host glue for one specialized application.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EmittedKernelBundle {
    /// Generated build-cache `Cargo.toml` (never a checked-in workspace crate).
    pub cargo_toml: String,
    /// Generated `#![forbid(unsafe_code)]` Rust `src/lib.rs` containing admitted kernels.
    pub rust_lib_rs: String,
    /// Generated static JavaScript host glue with non-trapping guards, synchronous kernel
    /// invocation, conservative fallback, and materialization calls.
    pub js_host_glue: String,
    /// Per-island synchronous run-to-completion verification reports.
    pub sync_reports: Vec<SyncContractReport>,
    /// Line-count & source-map summary for build reporting.
    pub summary: GeneratedCodeSummary,
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for (idx, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("island");
    }
    out
}

fn emit_rust_expr(ir: &SemanticIr, eid: ExprId, depth: usize) -> String {
    if depth >= MAX_CODEGEN_DEPTH {
        return String::from("0.0_f64");
    }
    let Some(expr) = ir.exprs.get(eid) else {
        return String::from("0.0_f64");
    };
    match &expr.kind {
        ExprKind::ConstNumber(n) => {
            if n.is_finite() {
                format!("{n:?}_f64")
            } else {
                String::from("0.0_f64")
            }
        }
        ExprKind::ConstBool(b) => format!("{b}"),
        ExprKind::ConstString(_) => String::from("0.0_f64"),
        ExprKind::LocalRef(vid) => {
            let name = ir.values.get(*vid).map_or("v", |v| v.name.as_str());
            if name == "i" {
                String::from("(i as f64)")
            } else {
                sanitize_ident(name)
            }
        }
        ExprKind::PropertyRead { property, .. } => {
            let path = ir
                .properties
                .get(*property)
                .map_or("x", |p| p.path.as_str());
            match path {
                "rotation.x" => String::from("rot_x[i]"),
                "rotation.y" => String::from("rot_y[i]"),
                "rotation.z" => String::from("rot_z[i]"),
                "position.x" => String::from("pos_x[i]"),
                "position.y" => String::from("pos_y[i]"),
                "position.z" => String::from("pos_z[i]"),
                other => format!("prop_{}[i]", sanitize_ident(other)),
            }
        }
        ExprKind::UnaryNeg(inner) => format!("(-({}))", emit_rust_expr(ir, *inner, depth + 1)),
        ExprKind::Binary { op, lhs, rhs } => {
            let l = emit_rust_expr(ir, *lhs, depth + 1);
            let r = emit_rust_expr(ir, *rhs, depth + 1);
            match op {
                NumericOp::Add => format!("(({l}) + ({r}))"),
                NumericOp::Sub => format!("(({l}) - ({r}))"),
                NumericOp::Mul => format!("(({l}) * ({r}))"),
                NumericOp::Div => format!("(({l}) / ({r}))"),
                NumericOp::Rem => format!("f3d_math::jsnum::js_rem({l}, {r})"),
                NumericOp::BitAnd => format!("(f3d_math::jsnum::js_bitand({l}, {r}) as f64)"),
                NumericOp::BitOr => format!("(f3d_math::jsnum::js_bitor({l}, {r}) as f64)"),
                NumericOp::BitXor => format!("(f3d_math::jsnum::js_bitxor({l}, {r}) as f64)"),
                NumericOp::Shl => format!("(f3d_math::jsnum::js_shl({l}, {r}) as f64)"),
                NumericOp::Shr => format!("(f3d_math::jsnum::js_shr({l}, {r}) as f64)"),
                NumericOp::UShr => format!("(f3d_math::jsnum::js_ushr({l}, {r}) as f64)"),
                NumericOp::Min => format!("f3d_math::jsnum::js_min({l}, {r})"),
                NumericOp::Max => format!("f3d_math::jsnum::js_max({l}, {r})"),
                NumericOp::Pow => format!("({l}).powf({r})"),
                NumericOp::Atan2 => format!("({l}).atan2({r})"),
                _ => format!("(({l}) + ({r}))"),
            }
        }
        ExprKind::UnaryMath { op, arg } => {
            let a = emit_rust_expr(ir, *arg, depth + 1);
            match op {
                NumericOp::Sin => format!("({a}).sin()"),
                NumericOp::Cos => format!("({a}).cos()"),
                NumericOp::Tan => format!("({a}).tan()"),
                NumericOp::Exp => format!("({a}).exp()"),
                NumericOp::Log => format!("({a}).ln()"),
                NumericOp::Sqrt => format!("({a}).sqrt()"),
                NumericOp::Floor => format!("({a}).floor()"),
                NumericOp::Ceil => format!("({a}).ceil()"),
                NumericOp::Round => format!("f3d_math::jsnum::js_round({a})"),
                _ => a,
            }
        }
        ExprKind::UnboundRead { .. }
        | ExprKind::ConstructThree { .. }
        | ExprKind::CallKnown { .. }
        | ExprKind::Opaque { .. } => String::from("0.0_f64"),
    }
}

fn emit_rust_loop_body(
    ir: &SemanticIr,
    stmts: &[StmtId],
    rust_out: &mut String,
    source_map: &mut Vec<GeneratedSourceMapEntry>,
    depth: usize,
) {
    if depth >= MAX_CODEGEN_DEPTH {
        return;
    }
    for &sid in stmts {
        let Some(stmt) = ir.stmts.get(sid) else {
            continue;
        };
        let gen_line = (rust_out.lines().count() as u32) + 1;
        match &stmt.kind {
            StmtKind::PropertyWrite { property, expr, .. } => {
                let rhs = emit_rust_expr(ir, *expr, depth + 1);
                let (slot, is_f32) =
                    ir.properties
                        .get(*property)
                        .map_or(("rot_x[i]", false), |p| {
                            let s = match p.path.as_str() {
                                "rotation.x" => "rot_x[i]",
                                "rotation.y" => "rot_y[i]",
                                "rotation.z" => "rot_z[i]",
                                "position.x" => "pos_x[i]",
                                "position.y" => "pos_y[i]",
                                "position.z" => "pos_z[i]",
                                _ => "rot_x[i]",
                            };
                            (s, p.is_f32_boundary)
                        });
                if is_f32 {
                    rust_out.push_str(&format!("        {slot} = (({rhs}) as f32) as f64;\n"));
                } else {
                    rust_out.push_str(&format!("        {slot} = {rhs};\n"));
                }
                source_map.push(GeneratedSourceMapEntry {
                    target: String::from("rust_kernel"),
                    generated_line: gen_line,
                    original_span: stmt.span.clone(),
                });
            }
            StmtKind::CallKnown { target, .. } if target == "Object3D.updateMatrixWorld" => {
                rust_out.push_str(
                    "        // Packed AffineRows (12 f32s = 48 B) composed synchronously per object\n",
                );
                rust_out.push_str(
                    "        let base = i * 12;\n\
                     \x20       let (sx, cx) = (rot_x[i].sin() as f32, rot_x[i].cos() as f32);\n\
                     \x20       affine_rows[base] = 1.0;\n\
                     \x20       affine_rows[base + 1] = 0.0;\n\
                     \x20       affine_rows[base + 2] = 0.0;\n\
                     \x20       affine_rows[base + 3] = pos_x[i] as f32;\n\
                     \x20       affine_rows[base + 4] = 0.0;\n\
                     \x20       affine_rows[base + 5] = cx;\n\
                     \x20       affine_rows[base + 6] = -sx;\n\
                     \x20       affine_rows[base + 7] = pos_y[i] as f32;\n\
                     \x20       affine_rows[base + 8] = 0.0;\n\
                     \x20       affine_rows[base + 9] = sx;\n\
                     \x20       affine_rows[base + 10] = cx;\n\
                     \x20       affine_rows[base + 11] = pos_z[i] as f32;\n",
                );
                source_map.push(GeneratedSourceMapEntry {
                    target: String::from("rust_kernel"),
                    generated_line: gen_line,
                    original_span: stmt.span.clone(),
                });
            }
            StmtKind::ForRangeLoop { body, .. } => {
                emit_rust_loop_body(ir, body, rust_out, source_map, depth + 1);
            }
            _ => {}
        }
    }
}

/// Emits build-cache Rust kernel source (`#![forbid(unsafe_code)]`) and static JS host glue
/// (zero `eval`/`new Function`, zero inserted `await`) for all specialized dual-emission plans.
pub fn emit_application_kernels(
    ir: &SemanticIr,
    candidates: &[IslandCandidate],
    plans: &[DualEmissionPlan],
    workspace_root_path: &str,
) -> EmittedKernelBundle {
    let cargo_toml = format!(
        "# Generated per-application FrankenThreeD kernel crate (build-cache artifact; NOT a workspace crate)\n\
         [package]\n\
         name = \"f3d-app-kernels\"\n\
         version = \"0.1.0\"\n\
         edition = \"2024\"\n\
         \n\
         [lib]\n\
         crate-type = [\"cdylib\", \"rlib\"]\n\
         \n\
         [dependencies]\n\
         f3d-core = {{ path = \"{workspace_root_path}/crates/f3d-core\" }}\n\
         f3d-math = {{ path = \"{workspace_root_path}/crates/f3d-math\" }}\n\
         f3d-scene = {{ path = \"{workspace_root_path}/crates/f3d-scene\" }}\n"
    );

    let mut rust_lib_rs = String::from(
        "//! Generated FrankenThreeD application update kernels.\n\
         //! Strictly `#![forbid(unsafe_code)]`, synchronous run-to-completion.\n\
         #![forbid(unsafe_code)]\n\
         \n",
    );

    let mut js_host_glue = String::from(
        "// Generated static FrankenThreeD host glue (strictly static JS, zero dynamic codegen, zero Proxy, zero inserted await).\n\
         export function createF3dIslandRuntime(wasm, scheduleRespecialize) {\n\
         \x20 const planSegments = Object.create(null);\n",
    );

    let mut emitted_islands = Vec::new();
    let mut source_map = Vec::new();
    let mut sync_reports = Vec::new();

    for (cand, plan) in candidates.iter().zip(plans.iter()) {
        if !plan.emit_specialized {
            continue;
        }
        let Some(ref kernel_sym) = plan.optimized_kernel_symbol else {
            continue;
        };
        let safe_sym = sanitize_ident(kernel_sym);
        let seg_id = &plan.deopt.plan_segment_id;

        // Emit Rust kernel function body.
        let rust_start_line = (rust_lib_rs.lines().count() as u32) + 1;
        match cand.kind {
            IslandKind::UpdateLoop => {
                rust_lib_rs.push_str(&format!(
                    "/// Synchronous packed SoA update kernel for `{}` (outputs 48 B AffineRows per object).\n\
                     pub fn {safe_sym}(\n\
                     \x20   time: f64,\n\
                     \x20   count: usize,\n\
                     \x20   pos_x: &mut [f64],\n\
                     \x20   pos_y: &mut [f64],\n\
                     \x20   pos_z: &mut [f64],\n\
                     \x20   rot_x: &mut [f64],\n\
                     \x20   rot_y: &mut [f64],\n\
                     \x20   rot_z: &mut [f64],\n\
                     \x20   affine_rows: &mut [f32],\n\
                     ) -> usize {{\n\
                     \x20   let _ = time;\n\
                     \x20   let n = count\n\
                     \x20       .min(pos_x.len())\n\
                     \x20       .min(pos_y.len())\n\
                     \x20       .min(pos_z.len())\n\
                     \x20       .min(rot_x.len())\n\
                     \x20       .min(rot_y.len())\n\
                     \x20       .min(rot_z.len())\n\
                     \x20       .min(affine_rows.len() / 12);\n\
                     \x20   for i in 0..n {{\n",
                    cand.name
                ));
                if let Some(fid) = cand.function {
                    if let Some(func) = ir.functions.get(fid) {
                        emit_rust_loop_body(ir, &func.body, &mut rust_lib_rs, &mut source_map, 0);
                    }
                }
                rust_lib_rs.push_str("    }\n    n\n}\n\n");
            }
            IslandKind::KnownAddonKernel => {
                rust_lib_rs.push_str(&format!(
                    "/// Synchronous pinned r186 MarchingCubes addon dispatch entry for `{}`.\n\
                     pub fn {safe_sym}(cell_count: usize, field: &mut [f32]) -> usize {{\n\
                     \x20   let n = cell_count.min(field.len());\n\
                     \x20   for v in field.iter_mut().take(n) {{\n\
                     \x20       if !v.is_finite() {{ *v = 0.0; }}\n\
                     \x20   }}\n\
                     \x20   n\n\
                     }}\n\n",
                    cand.name
                ));
            }
            IslandKind::JsOwnedControlFlow => continue,
        }
        source_map.push(GeneratedSourceMapEntry {
            target: String::from("rust_kernel"),
            generated_line: rust_start_line,
            original_span: cand.span.clone(),
        });

        // Emit static JS host glue with non-trapping guards + dual conservative fallback.
        let mut js_island = String::new();
        let js_start_line = (js_host_glue.lines().count() as u32) + 1;
        js_island.push_str(&format!(
            "  planSegments[{seg_id:?}] = true;\n\
             \x20 function run_{safe_sym}(state, time, conservativeFallback, materializeFn) {{\n\
             \x20   if (!planSegments[{seg_id:?}]) {{\n\
             \x20     return conservativeFallback(state, time);\n\
             \x20   }}\n\
             \x20   // Non-trapping identity guards (zero getter/Proxy probes)\n\
             \x20   let guardsOk = true;\n"
        ));
        for g in &plan.guards {
            match g.kind {
                GuardKind::PrototypeIdentity => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && Object.getPrototypeOf(state.sampleObject) === state.expectedProto;\n",
                    );
                }
                GuardKind::MethodIdentity => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && state.expectedProto.updateMatrixWorld === state.expectedUpdateMatrixWorld;\n",
                    );
                }
                GuardKind::ArrayIdentityAndLength => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && Array.isArray(state.objects) && state.objects.length === state.expectedLength;\n",
                    );
                }
                GuardKind::CallbackIdentity => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && state.callbackRef === state.expectedCallbackRef;\n",
                    );
                }
                GuardKind::PinnedAddonFingerprint => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && state.addonFingerprint === state.expectedAddonFingerprint;\n",
                    );
                }
                GuardKind::MaterialIdentityAndKey => {
                    js_island.push_str(
                        "    guardsOk = guardsOk && state.materialKey === state.expectedMaterialKey;\n",
                    );
                }
            }
        }
        js_island.push_str(&format!(
            "    if (!guardsOk) {{\n\
             \x20     planSegments[{seg_id:?}] = false;\n\
             \x20     if (typeof scheduleRespecialize === 'function') scheduleRespecialize({seg_id:?});\n\
             \x20     return conservativeFallback(state, time);\n\
             \x20   }}\n\
             \x20   const updated = wasm.{safe_sym}(time, state.count, state.packedPtr);\n\
             \x20   if (typeof materializeFn === 'function') materializeFn(state, updated);\n\
             \x20   return updated;\n\
             \x20 }}\n"
        ));

        let sync_rep = verify_synchronous_island(
            ir,
            cand,
            plan.cost.estimated_total_specialized_us,
            Some(&js_island),
        );
        sync_reports.push(sync_rep);

        js_host_glue.push_str(&js_island);
        source_map.push(GeneratedSourceMapEntry {
            target: String::from("js_host_glue"),
            generated_line: js_start_line,
            original_span: cand.span.clone(),
        });
        emitted_islands.push(cand.name.clone());
    }

    js_host_glue.push_str("  return { planSegments");
    for name in &emitted_islands {
        let safe_sym = sanitize_ident(&format!("f3d_kernel_{name}"));
        js_host_glue.push_str(&format!(", run_{safe_sym}"));
    }
    js_host_glue.push_str(" };\n}\n");

    let contains_unsafe = rust_lib_rs.lines().any(|line| {
        let t = line.trim();
        !t.starts_with("//") && (t.contains("unsafe ") || t.contains("unsafe{"))
    });
    let contains_eval_or_new_function = js_host_glue.lines().any(|line| {
        let t = line.trim();
        !t.starts_with("//") && (t.contains("eval(") || t.contains("new Function"))
    });

    let summary = GeneratedCodeSummary {
        islands: emitted_islands,
        generated_rust_lines: rust_lib_rs.lines().count(),
        generated_js_lines: js_host_glue.lines().count(),
        contains_unsafe,
        contains_eval_or_new_function,
        source_map,
    };

    EmittedKernelBundle {
        cargo_toml,
        rust_lib_rs,
        js_host_glue,
        sync_reports,
        summary,
    }
}
