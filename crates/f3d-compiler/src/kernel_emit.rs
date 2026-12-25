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
use crate::ir::{
    ExprId, ExprKind, NumericOp, NumericType, ObjectId, PropertyId, SemanticIr, StmtKind, ValueId,
};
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
    /// Checked islands, including any rejected by the final synchronous check.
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

struct Bindings {
    time: ValueId,
    index: ValueId,
    receiver: ObjectId,
}

fn packed_slot(ir: &SemanticIr, id: PropertyId) -> Option<(&'static str, bool)> {
    let p = ir.properties.get(id)?;
    if !p.is_ordinary_data_property
        || !matches!(p.ty, NumericType::JsNumber | NumericType::F32Stored)
    {
        return None;
    }
    let slot = match p.path.as_str() {
        "rotation.x" => "rot_x[i]",
        "rotation.y" => "rot_y[i]",
        "rotation.z" => "rot_z[i]",
        "position.x" => "pos_x[i]",
        "position.y" => "pos_y[i]",
        "position.z" => "pos_z[i]",
        _ => return None,
    };
    Some((slot, p.is_f32_boundary))
}

fn emit_rust_expr(
    ir: &SemanticIr,
    b: &Bindings,
    eid: ExprId,
    depth: usize,
    remaining: &mut usize,
) -> Option<String> {
    if depth >= MAX_CODEGEN_DEPTH {
        return None;
    }
    // A shared subexpression can occur twice per level in the emitted tree.
    *remaining = remaining.checked_sub(1)?;
    let expr = ir.exprs.get(eid)?;
    if matches!(expr.ty, NumericType::Boolean | NumericType::Unknown) {
        return None;
    }
    let mut lower = |id| emit_rust_expr(ir, b, id, depth + 1, remaining);
    Some(match &expr.kind {
        ExprKind::ConstNumber(n) if n.is_finite() => format!("{n:?}_f64"),
        ExprKind::ConstNumber(n) => format!("f64::from_bits({})", n.to_bits()),
        ExprKind::LocalRef(id) if *id == b.time => String::from("time"),
        ExprKind::LocalRef(id) if *id == b.index => String::from("(i as f64)"),
        ExprKind::PropertyRead { object, property } if *object == b.receiver => {
            String::from(packed_slot(ir, *property)?.0)
        }
        ExprKind::UnaryNeg(inner) => format!("(-({}))", lower(*inner)?),
        ExprKind::Binary { op, lhs, rhs } => {
            let l = lower(*lhs)?;
            let r = lower(*rhs)?;
            match op {
                NumericOp::Add => format!("(({l}) + ({r}))"),
                NumericOp::Sub => format!("(({l}) - ({r}))"),
                NumericOp::Mul => format!("(({l}) * ({r}))"),
                NumericOp::Div => format!("(({l}) / ({r}))"),
                NumericOp::Rem => format!("f3d_math::jsnum::js_rem({l}, {r})"),
                NumericOp::BitAnd | NumericOp::BitOr | NumericOp::BitXor => {
                    let operator = match op {
                        NumericOp::BitAnd => "&",
                        NumericOp::BitOr => "|",
                        _ => "^",
                    };
                    format!(
                        "((f3d_math::jsnum::to_int32({l}) {operator} f3d_math::jsnum::to_int32({r})) as f64)"
                    )
                }
                NumericOp::Shl => format!("(f3d_math::jsnum::js_shift_left({l}, {r}) as f64)"),
                NumericOp::Shr => format!("(f3d_math::jsnum::js_shift_right({l}, {r}) as f64)"),
                NumericOp::UShr => {
                    format!("(f3d_math::jsnum::js_shift_unsigned_right({l}, {r}) as f64)")
                }
                NumericOp::Min => format!("f3d_math::jsnum::js_min({l}, {r})"),
                NumericOp::Max => format!("f3d_math::jsnum::js_max({l}, {r})"),
                NumericOp::Pow => format!("HostMath::powf({l}, {r})"),
                NumericOp::Atan2 => format!("HostMath::atan2({l}, {r})"),
                _ => return None,
            }
        }
        ExprKind::UnaryMath { op, arg } => {
            let a = lower(*arg)?;
            match op {
                NumericOp::Sin => format!("HostMath::sin({a})"),
                NumericOp::Cos => format!("HostMath::cos({a})"),
                NumericOp::Tan => format!("HostMath::tan({a})"),
                NumericOp::Exp => format!("HostMath::exp({a})"),
                NumericOp::Log => format!("HostMath::ln({a})"),
                NumericOp::Sqrt => format!("({a}).sqrt()"),
                NumericOp::Floor => format!("({a}).floor()"),
                NumericOp::Ceil => format!("({a}).ceil()"),
                NumericOp::Round => format!("f3d_math::jsnum::js_round({a})"),
                _ => return None,
            }
        }
        _ => return None,
    })
}

pub(crate) struct PackedLoop<'a> {
    count: u32,
    lines: Vec<(&'a SourceSpan, String)>,
}

// The packed ABI has one scalar parameter, one index, and one object per row.
// Keep all writes private until the final matrix operation is lowerable too.
pub(crate) fn lower_packed_loop<'a>(
    ir: &'a SemanticIr,
    candidate: &IslandCandidate,
) -> Option<PackedLoop<'a>> {
    let f = ir.functions.get(candidate.function?)?;
    let ([time], [sid]) = (f.params.as_slice(), f.body.as_slice()) else {
        return None;
    };
    let StmtKind::ForRangeLoop {
        iter_var,
        count_expr,
        body,
    } = &ir.stmts.get(*sid)?.kind
    else {
        return None;
    };
    let ExprKind::ConstNumber(count) = ir.exprs.get(*count_expr)?.kind else {
        return None;
    };
    if f.is_async
        || f.name != candidate.name
        || time == iter_var
        || ir.values.get(*time)?.ty != NumericType::JsNumber
        || !matches!(
            ir.values.get(*iter_var)?.ty,
            NumericType::Int32Coerced | NumericType::Uint32Coerced | NumericType::JsNumber
        )
        || !(1.0..=f64::from(i32::MAX)).contains(&count)
        || count != f64::from(count as i32)
    {
        return None;
    }
    let (&last, writes) = body.split_last()?;
    let matrix = ir.stmts.get(last)?;
    let StmtKind::CallKnown {
        target,
        receiver: Some(receiver),
        args,
    } = &matrix.kind
    else {
        return None;
    };
    if target != "Object3D.updateMatrixWorld" || !args.is_empty() || writes.is_empty() {
        return None;
    }
    ir.objects.get(*receiver)?;
    let bindings = Bindings {
        time: *time,
        index: *iter_var,
        receiver: *receiver,
    };
    let mut lines = Vec::new();
    let mut remaining = 4096;
    for &sid in writes {
        let stmt = ir.stmts.get(sid)?;
        let StmtKind::PropertyWrite {
            object,
            property,
            expr,
        } = stmt.kind
        else {
            return None;
        };
        if object != *receiver {
            return None;
        }
        let (slot, is_f32) = packed_slot(ir, property)?;
        let rhs = emit_rust_expr(ir, &bindings, expr, 0, &mut remaining)?;
        let line = if is_f32 {
            format!("        {slot} = (({rhs}) as f32) as f64;\n")
        } else {
            format!("        {slot} = {rhs};\n")
        };
        lines.push((&stmt.span, line));
    }
    lines.push((
        &matrix.span,
        String::from(
            "        let p = Vector3::new(pos_x[i], pos_y[i], pos_z[i]);
        let half = [rot_x[i], rot_y[i], rot_z[i]].map(|x| x / 2.0);
        let mut q = Quaternion::identity();
        q.set_from_euler_half_angles(EulerOrder::XYZ, half.map(HostMath::cos), half.map(HostMath::sin));
        let mut m = Matrix4::identity();
        m.compose(&p, &q, &Vector3::new(1.0, 1.0, 1.0));
        let rows = Affine3x4::from_matrix4_unchecked(&m).to_affine_rows();
        let base = i * 12;
        affine_rows[base..base + 4].copy_from_slice(&rows.r0);
        affine_rows[base + 4..base + 8].copy_from_slice(&rows.r1);
        affine_rows[base + 8..base + 12].copy_from_slice(&rows.r2);
",
        ),
    ));
    Some(PackedLoop {
        count: count as u32,
        lines,
    })
}

/// Emits build-cache Rust kernel source (`#![forbid(unsafe_code)]`) and static JS host glue
/// (zero `eval`/`new Function`, zero inserted `await`) for all specialized dual-emission plans.
pub fn emit_application_kernels(
    ir: &SemanticIr,
    candidates: &[IslandCandidate],
    plans: &[DualEmissionPlan],
    workspace_root_path: &str,
) -> EmittedKernelBundle {
    emit_indexed_kernels(ir, candidates, plans, workspace_root_path).0
}

// Names need not be unique across modules. Keep the input positions of the
// checked candidates for the build report, without changing the bundle format.
pub(crate) fn emit_indexed_kernels(
    ir: &SemanticIr,
    candidates: &[IslandCandidate],
    plans: &[DualEmissionPlan],
    workspace_root_path: &str,
) -> (EmittedKernelBundle, Vec<usize>) {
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
         f3d-scene = {{ path = \"{workspace_root_path}/crates/f3d-scene\" }}\n\
         \n\
         [target.'cfg(target_arch = \"wasm32\")'.dependencies]\n\
         wasm-bindgen = \"=0.2.128\"\n"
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
    let mut symbols = Vec::new();
    let mut source_map = Vec::new();
    let mut sync_reports = Vec::new();
    let mut checked = Vec::new();

    for (index, (cand, plan)) in candidates.iter().zip(plans).enumerate() {
        if !plan.emit_specialized
            || !cand.admitted
            || cand.name != plan.island_name
            || cand.kind != plan.kind
            || cand.span != plan.span
        {
            continue;
        }
        let Some(ref kernel_sym) = plan.optimized_kernel_symbol else {
            continue;
        };
        let safe_sym = sanitize_ident(kernel_sym);
        if !safe_sym.starts_with("f3d_kernel_") || symbols.contains(&safe_sym) {
            continue;
        }
        let seg_id = &plan.deopt.plan_segment_id;

        // Emit Rust kernel function body.
        if cand.kind != IslandKind::UpdateLoop {
            continue;
        }
        let Some(PackedLoop { count, lines }) = lower_packed_loop(ir, cand) else {
            continue;
        };
        // Stage the candidate, including any first-kernel prelude. No other
        // kernel may inherit its source lines or bindings if the glue fails.
        let start = (rust_lib_rs.len(), js_host_glue.len(), source_map.len());
        if symbols.is_empty() {
            rust_lib_rs.push_str(
                r#"#[cfg(not(target_arch = "wasm32"))]
type HostMath = f64;
#[cfg(target_arch = "wasm32")]
use host_math as HostMath;
#[cfg(target_arch = "wasm32")]
mod host_math {
    #[wasm_bindgen::prelude::wasm_bindgen(inline_js = "export const {sin,cos,tan,exp,log:ln,pow:powf,atan2} = Math;")]
    extern "C" {
        pub fn sin(x: f64) -> f64;
        pub fn cos(x: f64) -> f64;
        pub fn tan(x: f64) -> f64;
        pub fn exp(x: f64) -> f64;
        pub fn ln(x: f64) -> f64;
        pub fn powf(x: f64, y: f64) -> f64;
        pub fn atan2(y: f64, x: f64) -> f64;
    }
}

"#,
            );
        }
        let rust_start_line = (rust_lib_rs.lines().count() as u32) + 1;
        rust_lib_rs.push_str(&format!(
                    "/// Synchronous packed SoA update kernel for `{}` (outputs 48 B AffineRows per object).\n\
                     #[cfg_attr(target_arch = \"wasm32\", wasm_bindgen::prelude::wasm_bindgen)]\n\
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
                     \x20   use f3d_math::{{Affine3x4, EulerOrder, Matrix4, Quaternion, Vector3}};\n\
                     \x20   if count != {count} || [pos_x.len(), pos_y.len(), pos_z.len(), rot_x.len(), rot_y.len(), rot_z.len()] != [count; 6]\n\
                     \x20       || count.checked_mul(12) != Some(affine_rows.len()) {{ return 0; }}\n\
                     \x20   for i in 0..count {{\n",
                    safe_sym
                ));
        let mut generated_line = rust_lib_rs.lines().count() as u32 + 1;
        for (span, line) in lines {
            source_map.push(GeneratedSourceMapEntry {
                target: String::from("rust_kernel"),
                generated_line,
                original_span: span.clone(),
            });
            generated_line += line.lines().count() as u32;
            rust_lib_rs.push_str(&line);
        }
        rust_lib_rs.push_str("    }\n    count\n}\n\n");
        source_map.push(GeneratedSourceMapEntry {
            target: String::from("rust_kernel"),
            generated_line: rust_start_line,
            original_span: cand.span.clone(),
        });

        // Emit static JS host glue with non-trapping guards + dual conservative fallback.
        if symbols.is_empty() {
            js_host_glue.push_str(
                r#"  const math = Math;
  const intrinsics = ['sin', 'cos', 'tan', 'exp', 'log', 'pow', 'atan2'].map(k => [k, math[k]]);
  function packedInputsMatch(state, n, channels) {
    if (Object.getOwnPropertyDescriptor(globalThis, 'Math')?.value !== math ||
        intrinsics.some(([k, fn]) => Object.getOwnPropertyDescriptor(math, k)?.value !== fn)) return false;
    if (state.count !== n || state.rotationOrder !== 'XYZ' || state.unitScale !== true ||
        state.identityParent !== true || !Array.isArray(state.objects) ||
        state.objects !== state.expectedObjects || state.objects.length !== n ||
        state.expectedMembers?.length !== n || !state.prototypeChain?.length ||
        typeof state.expectedUpdateMatrixWorld !== 'function') return false;
    for (let i = 0; i < channels.length; i++) {
      const a = channels[i];
      if (!(a instanceof (i === 6 ? Float32Array : Float64Array)) ||
          !(a.buffer instanceof ArrayBuffer) || a.length !== (i === 6 ? 12 * n : n)) return false;
      for (let j = 0; j < i; j++) {
        const b = channels[j];
        if (a.buffer === b.buffer && a.byteOffset < b.byteOffset + b.byteLength &&
            b.byteOffset < a.byteOffset + a.byteLength) return false;
      }
    }
    // Only inspect captured ordinary receivers and prototypes after checking identity.
    for (let i = 0; i < n; i++) {
      const o = Object.getOwnPropertyDescriptor(state.objects, i)?.value;
      if (!o || o !== state.expectedMembers[i] || Object.hasOwn(o, 'updateMatrixWorld') ||
          Object.getPrototypeOf(o) !== state.prototypeChain[0]) return false;
    }
    for (let i = 0; i < state.prototypeChain.length; i++) {
      const proto = state.prototypeChain[i];
      const method = Object.getOwnPropertyDescriptor(proto, 'updateMatrixWorld');
      if (i + 1 === state.prototypeChain.length) return method?.value === state.expectedUpdateMatrixWorld;
      if (method || Object.getPrototypeOf(proto) !== state.prototypeChain[i + 1]) return false;
    }
    return false;
  }
"#,
            );
        }
        let mut js_island = String::new();
        let js_start_line = (js_host_glue.lines().count() as u32) + 1;
        js_island.push_str(&format!(
            "  planSegments[{seg_id:?}] = true;\n\
             \x20 function run_{safe_sym}(state, time, conservativeFallback, materializeFn) {{\n\
             \x20   if (!planSegments[{seg_id:?}]) {{\n\
             \x20     return conservativeFallback(state, time);\n\
             \x20   }}\n\
             \x20   const p = state.packed;\n\
             \x20   const channels = p && [p.posX, p.posY, p.posZ, p.rotX, p.rotY, p.rotZ, p.affineRows];\n\
             \x20   let guardsOk = typeof wasm?.{safe_sym} === 'function' && typeof time === 'number' &&\n\
             \x20     typeof materializeFn === 'function' && channels && packedInputsMatch(state, {count}, channels);\n"
        ));
        for g in &plan.guards {
            match g.kind {
                GuardKind::PrototypeIdentity
                | GuardKind::MethodIdentity
                | GuardKind::ArrayIdentityAndLength => {} // packedInputsMatch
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
             \x20   const updated = wasm.{safe_sym}(time, {count}, ...channels);\n\
             \x20   if (updated === 0) return conservativeFallback(state, time);\n\
             \x20   materializeFn(state, updated);\n\
             \x20   return updated;\n\
             \x20 }}\n"
        ));

        js_host_glue.push_str(&js_island);
        let sync_rep = verify_synchronous_island(
            ir,
            cand,
            plan.cost.estimated_total_specialized_us,
            Some(&js_host_glue[start.1..]),
        );
        checked.push(index);
        let valid = sync_rep.is_synchronous_valid;
        sync_reports.push(sync_rep);
        if !valid {
            rust_lib_rs.truncate(start.0);
            js_host_glue.truncate(start.1);
            source_map.truncate(start.2);
            continue;
        }

        source_map.push(GeneratedSourceMapEntry {
            target: String::from("js_host_glue"),
            generated_line: js_start_line,
            original_span: cand.span.clone(),
        });
        emitted_islands.push(cand.name.clone());
        symbols.push(safe_sym);
    }

    js_host_glue.push_str("  return { planSegments");
    for safe_sym in symbols {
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

    let bundle = EmittedKernelBundle {
        cargo_toml,
        rust_lib_rs,
        js_host_glue,
        sync_reports,
        summary,
    };
    (bundle, checked)
}
