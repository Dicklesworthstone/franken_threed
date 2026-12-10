//! Optional Naga GLSL frontend -> validator -> WGSL backend bridge
//! (Plan §9.5, §13.4; Bead `f3d-15a-early-shader-spike-7k8.5`).
//!
//! Enabled natively at build time (`f3d-cli`) and gated behind `feature = "naga-glsl"`
//! so deployed Wasm runtimes pay zero bytes unless reachable dynamic shaders require it.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::validator::ShaderStage;

/// Typed failure returned by [`translate_glsl_to_wgsl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NagaTranslateError {
    /// Pipeline phase (`"input"`, `"parse"`, `"validate"`, or `"emit"`).
    pub phase: &'static str,
    /// Human-readable diagnostic from Naga.
    pub message: String,
}

impl fmt::Display for NagaTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "naga {} error: {}", self.phase, self.message)
    }
}

impl core::error::Error for NagaTranslateError {}

/// Validated WGSL output produced by `naga::front::glsl` -> `naga::valid::Validator` ->
/// `naga::back::wgsl`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TranslatedWgsl {
    /// Emitted WGSL source text.
    pub wgsl: String,
    /// Number of entry points in the validated Naga IR module.
    pub entry_point_count: usize,
    /// Number of module-scope global variables (uniforms, storage, textures, samplers).
    pub global_variable_count: usize,
    /// Byte length of the emitted WGSL string.
    pub wgsl_bytes: usize,
}

const fn to_naga_stage(stage: ShaderStage) -> naga::ShaderStage {
    match stage {
        ShaderStage::Vertex => naga::ShaderStage::Vertex,
        ShaderStage::Fragment => naga::ShaderStage::Fragment,
        ShaderStage::Compute => naga::ShaderStage::Compute,
    }
}

/// Parses a GLSL 450/460 shader stage with Naga, validates the IR module with full
/// structural/type checks, and lowers it to WebGPU WGSL.
///
/// # Errors
/// Returns [`NagaTranslateError`] on empty input, parse, validation, or WGSL emission failure.
pub fn translate_glsl_to_wgsl(
    source: &str,
    stage: ShaderStage,
) -> Result<TranslatedWgsl, NagaTranslateError> {
    if source.trim().is_empty() {
        return Err(NagaTranslateError {
            phase: "input",
            message: String::from("GLSL shader source is empty"),
        });
    }
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(to_naga_stage(stage));
    let mut module = frontend
        .parse(&options, source)
        .map_err(|err| NagaTranslateError {
            phase: "parse",
            message: format!("{err:?}"),
        })?;

    lower_implicit_lod_samples_where_required(&mut module, stage);
    if stage == ShaderStage::Fragment {
        hoist_if_image_sample_derivatives(&mut module);
    }

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .map_err(|err| {
            // Pick the innermost (most specific) source span attached to `WithSpan`.
            let span_suffix = err
                .spans()
                .filter_map(|(span, _)| span.to_range())
                .last()
                .map_or_else(String::new, |r| {
                    format!(" [Span {{ start: {}, end: {} }}]", r.start, r.end)
                });
            NagaTranslateError {
                phase: "validate",
                message: format!("{} ({:?}){span_suffix}", err.as_inner(), err.as_inner()),
            }
        })?;

    let raw_wgsl =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|err| NagaTranslateError {
                phase: "emit",
                message: format!("{err}"),
            })?;
    let wgsl = restore_uniform_struct_align16(&module, raw_wgsl)?;

    Ok(TranslatedWgsl {
        wgsl_bytes: wgsl.len(),
        entry_point_count: module.entry_points.len(),
        global_variable_count: module.global_variables.len(),
        wgsl,
    })
}

/// Collects all helper function indices reachable from inside a potentially non-uniform
/// control-flow construct (`If`, `Switch`, `Loop`) in any fragment entry point, closed
/// transitively over helper-to-helper calls.
///
/// WGSL forbids both implicit-LOD `textureSample` and explicit `dpdx`/`dpdy` derivatives
/// anywhere inside a helper function that may be called from non-uniform control flow
/// (such as Three.js `getShadow`/`getPointShadow` called inside `if (directLight.visible && receiveShadow)`).
fn collect_non_uniform_callees(module: &naga::Module) -> BTreeSet<usize> {
    fn walk_block(
        block: &naga::Block,
        in_non_uniform: bool,
        uniform_out: &mut BTreeSet<usize>,
        non_uniform_out: &mut BTreeSet<usize>,
    ) {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::Block(inner) => {
                    walk_block(inner, in_non_uniform, uniform_out, non_uniform_out);
                }
                naga::Statement::If { accept, reject, .. } => {
                    walk_block(accept, true, uniform_out, non_uniform_out);
                    walk_block(reject, true, uniform_out, non_uniform_out);
                }
                naga::Statement::Switch { cases, .. } => {
                    for case in cases {
                        walk_block(&case.body, true, uniform_out, non_uniform_out);
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    walk_block(body, true, uniform_out, non_uniform_out);
                    walk_block(continuing, true, uniform_out, non_uniform_out);
                }
                naga::Statement::Call { function, .. } => {
                    if in_non_uniform {
                        non_uniform_out.insert(function.index());
                    } else {
                        uniform_out.insert(function.index());
                    }
                }
                _ => {}
            }
        }
    }

    let mut uniform = BTreeSet::new();
    let mut non_uniform = BTreeSet::new();
    for ep in &module.entry_points {
        if ep.stage == naga::ShaderStage::Fragment {
            walk_block(&ep.function.body, false, &mut uniform, &mut non_uniform);
        }
    }
    let mut expanded_uniform = BTreeSet::new();
    let mut expanded_non_uniform = BTreeSet::new();
    loop {
        let next_u: Vec<usize> = uniform.difference(&expanded_uniform).copied().collect();
        let next_nu: Vec<usize> = non_uniform
            .difference(&expanded_non_uniform)
            .copied()
            .collect();
        if next_u.is_empty() && next_nu.is_empty() {
            break;
        }
        for idx in next_u {
            expanded_uniform.insert(idx);
            if let Some((_, func)) = module.functions.iter().find(|(h, _)| h.index() == idx) {
                walk_block(&func.body, false, &mut uniform, &mut non_uniform);
            }
        }
        for idx in next_nu {
            expanded_non_uniform.insert(idx);
            if let Some((_, func)) = module.functions.iter().find(|(h, _)| h.index() == idx) {
                walk_block(&func.body, true, &mut uniform, &mut non_uniform);
            }
        }
    }
    non_uniform
}

/// Lowers implicit-LOD image samples (`SampleLevel::Auto`) to mip-0 (`SampleLevel::Zero`)
/// in the cases where WGSL requires explicit LOD while ESSL defines mip-0 sampling or
/// forbids implicit derivatives:
///
/// 1. **Depth comparison samplers (`depth_ref: Some(_)`):** Three.js shadow maps are single-mip
///    depth textures (`generateMipmaps = false`) sampled inside `if (inFrustum)` (non-uniform
///    control flow); lowering to `textureSampleCompareLevel` is valid everywhere on Dawn/WebKit.
/// 2. **Vertex and compute stages (`stage != ShaderStage::Fragment`):** GLSL ES 3.00 §8.9 defines
///    vertex/compute `texture(s, uv)` as mip level 0 (no 2×2 screen derivatives), whereas WGSL
///    forbids implicit-LOD `textureSample` outside `@fragment` (fixes e.g. `USE_DISPLACEMENTMAP`).
/// 3. **Fragment helper functions called from non-uniform control flow (`non_uniform_callees`):**
///    Interprocedural WGSL uniformity forbids both `textureSample` and hoisted `dpdx`/`dpdy`
///    inside helpers called under non-uniform branches (e.g. `BasicShadowMap` `getShadow` /
///    `getPointShadow` called under `if (directLight.visible && receiveShadow)`). Lowering to
///    `SampleLevel::Zero` (`textureSampleLevel(..., 0.0)`) is exact on single-mip shadow maps
///    and valid WGSL on both Dawn and WebKit.
///
/// Top-level fragment color `textureSample` calls and uniformly-called helpers are deliberately
/// left untouched here (preserving exact `textureSampleGrad` mip/anisotropy hoisting).
fn lower_implicit_lod_samples_where_required(module: &mut naga::Module, stage: ShaderStage) {
    let non_fragment = stage != ShaderStage::Fragment;
    let non_uniform_callees = if non_fragment {
        BTreeSet::new()
    } else {
        collect_non_uniform_callees(module)
    };
    let rewrite_fn = |func: &mut naga::Function, force_mip0: bool| {
        for (_, expr) in func.expressions.iter_mut() {
            if let naga::Expression::ImageSample {
                gather: None,
                level,
                depth_ref,
                clamp_to_edge: false,
                ..
            } = expr
                && (depth_ref.is_some() || non_fragment || force_mip0)
                && matches!(*level, naga::SampleLevel::Auto)
            {
                *level = naga::SampleLevel::Zero;
            }
        }
    };
    for (fh, func) in module.functions.iter_mut() {
        let force_mip0 = non_uniform_callees.contains(&fh.index());
        rewrite_fn(func, force_mip0);
    }
    for ep in &mut module.entry_points {
        rewrite_fn(&mut ep.function, false);
    }
}

#[derive(Default)]
struct MutatedVars {
    locals: BTreeSet<usize>,
    globals: BTreeSet<usize>,
    args: BTreeSet<u32>,
    all_non_uniform_globals: bool,
}

enum VarRoot {
    Local(usize),
    Global(usize),
    Arg(u32),
}

fn pointer_root_var(
    mut expr: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> Option<VarRoot> {
    loop {
        match expressions[expr] {
            naga::Expression::LocalVariable(lv) => return Some(VarRoot::Local(lv.index())),
            naga::Expression::GlobalVariable(gv) => return Some(VarRoot::Global(gv.index())),
            naga::Expression::FunctionArgument(idx) => return Some(VarRoot::Arg(idx)),
            naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
                expr = base;
            }
            _ => return None,
        }
    }
}

impl MutatedVars {
    fn mark(&mut self, root: VarRoot) {
        match root {
            VarRoot::Local(i) => {
                self.locals.insert(i);
            }
            VarRoot::Global(i) => {
                self.globals.insert(i);
            }
            VarRoot::Arg(i) => {
                self.args.insert(i);
            }
        }
    }
}

fn collect_mutated_vars_block(
    block: &naga::Block,
    expressions: &naga::Arena<naga::Expression>,
    out: &mut MutatedVars,
) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(inner) => collect_mutated_vars_block(inner, expressions, out),
            naga::Statement::If { accept, reject, .. } => {
                collect_mutated_vars_block(accept, expressions, out);
                collect_mutated_vars_block(reject, expressions, out);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_mutated_vars_block(&c.body, expressions, out);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                collect_mutated_vars_block(body, expressions, out);
                collect_mutated_vars_block(continuing, expressions, out);
            }
            naga::Statement::Store { pointer, .. } | naga::Statement::Atomic { pointer, .. } => {
                if let Some(root) = pointer_root_var(*pointer, expressions) {
                    out.mark(root);
                }
            }
            naga::Statement::Call { arguments, .. } => {
                // Conservatively assume any called function may write non-uniform globals and
                // any variable/parameter passed by pointer (`out` / `inout`).
                out.all_non_uniform_globals = true;
                for &arg in arguments {
                    if let Some(root) = pointer_root_var(arg, expressions) {
                        out.mark(root);
                    }
                }
            }
            naga::Statement::Emit(_)
            | naga::Statement::Break
            | naga::Statement::Continue
            | naga::Statement::Return { .. }
            | naga::Statement::Kill
            | naga::Statement::ControlBarrier(_)
            | naga::Statement::MemoryBarrier(_)
            | naga::Statement::ImageStore { .. } => {}
            _ => {
                out.all_non_uniform_globals = true;
            }
        }
    }
}

fn is_grad_eligible_image(
    image_expr: naga::Handle<naga::Expression>,
    func: &naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    globals: &naga::Arena<naga::GlobalVariable>,
) -> bool {
    let ty = match func.expressions[image_expr] {
        naga::Expression::GlobalVariable(gv) => globals[gv].ty,
        naga::Expression::FunctionArgument(idx) => {
            let Some(arg) = func.arguments.get(idx as usize) else {
                return false;
            };
            arg.ty
        }
        _ => return false,
    };
    matches!(
        types[ty].inner,
        naga::TypeInner::Image {
            dim: naga::ImageDimension::D2 | naga::ImageDimension::D3 | naga::ImageDimension::Cube,
            class: naga::ImageClass::Sampled {
                kind: naga::ScalarKind::Float,
                multi: false,
            },
            ..
        }
    )
}

fn is_pure_invariant_coord(
    expr: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    globals: &naga::Arena<naga::GlobalVariable>,
    pre_if_emitted: &BTreeSet<usize>,
    mutated: &MutatedVars,
) -> bool {
    if pre_if_emitted.contains(&expr.index()) {
        // Already evaluated before the enclosing `if`; reusing this SSA handle directly avoids
        // re-reading any variable overwritten between emission and `if` and never re-executes ops.
        return true;
    }
    match expressions[expr] {
        naga::Expression::Literal(_)
        | naga::Expression::Constant(_)
        | naga::Expression::Override(_)
        | naga::Expression::ZeroValue(_) => true,
        naga::Expression::FunctionArgument(idx) => !mutated.args.contains(&idx),
        naga::Expression::LocalVariable(lv) => !mutated.locals.contains(&lv.index()),
        naga::Expression::GlobalVariable(gv) => {
            globals[gv].space == naga::AddressSpace::Uniform
                || (!mutated.all_non_uniform_globals && !mutated.globals.contains(&gv.index()))
        }
        naga::Expression::Load { pointer } => {
            is_pure_invariant_coord(pointer, expressions, globals, pre_if_emitted, mutated)
        }
        naga::Expression::AccessIndex { base, .. } => {
            is_pure_invariant_coord(base, expressions, globals, pre_if_emitted, mutated)
        }
        naga::Expression::Swizzle { vector, .. } => {
            is_pure_invariant_coord(vector, expressions, globals, pre_if_emitted, mutated)
        }
        naga::Expression::Splat { value, .. } => {
            is_pure_invariant_coord(value, expressions, globals, pre_if_emitted, mutated)
        }
        naga::Expression::Unary { expr: inner, .. }
        | naga::Expression::As { expr: inner, .. }
        | naga::Expression::Relational {
            argument: inner, ..
        } => is_pure_invariant_coord(inner, expressions, globals, pre_if_emitted, mutated),
        naga::Expression::Binary { op, left, right } => {
            !matches!(
                op,
                naga::BinaryOperator::Divide | naga::BinaryOperator::Modulo
            ) && is_pure_invariant_coord(left, expressions, globals, pre_if_emitted, mutated)
                && is_pure_invariant_coord(right, expressions, globals, pre_if_emitted, mutated)
        }
        naga::Expression::Compose { ref components, .. } => components
            .iter()
            .all(|&c| is_pure_invariant_coord(c, expressions, globals, pre_if_emitted, mutated)),
        naga::Expression::Select {
            condition,
            accept,
            reject,
        } => {
            is_pure_invariant_coord(condition, expressions, globals, pre_if_emitted, mutated)
                && is_pure_invariant_coord(accept, expressions, globals, pre_if_emitted, mutated)
                && is_pure_invariant_coord(reject, expressions, globals, pre_if_emitted, mutated)
        }
        _ => false,
    }
}

fn collect_hoistable_samples_block(
    block: &naga::Block,
    func: &naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    globals: &naga::Arena<naga::GlobalVariable>,
    pre_if_emitted: &BTreeSet<usize>,
    mutated: &MutatedVars,
    out: &mut Vec<(naga::Handle<naga::Expression>, naga::Handle<naga::Expression>)>,
) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    if let naga::Expression::ImageSample {
                        image,
                        gather: None,
                        coordinate,
                        level: naga::SampleLevel::Auto,
                        depth_ref: None,
                        clamp_to_edge: false,
                        ..
                    } = func.expressions[h]
                        && is_grad_eligible_image(image, func, types, globals)
                        && is_pure_invariant_coord(
                            coordinate,
                            &func.expressions,
                            globals,
                            pre_if_emitted,
                            mutated,
                        )
                    {
                        out.push((h, coordinate));
                    }
                }
            }
            naga::Statement::Block(inner) => {
                collect_hoistable_samples_block(
                    inner,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    mutated,
                    out,
                );
            }
            naga::Statement::If { accept, reject, .. } => {
                collect_hoistable_samples_block(
                    accept,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    mutated,
                    out,
                );
                collect_hoistable_samples_block(
                    reject,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    mutated,
                    out,
                );
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_hoistable_samples_block(
                        &c.body,
                        func,
                        types,
                        globals,
                        pre_if_emitted,
                        mutated,
                        out,
                    );
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                collect_hoistable_samples_block(
                    body,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    mutated,
                    out,
                );
                collect_hoistable_samples_block(
                    continuing,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    mutated,
                    out,
                );
            }
            _ => {}
        }
    }
}

fn clone_pure_coord(
    orig: naga::Handle<naga::Expression>,
    expressions: &mut naga::Arena<naga::Expression>,
    pre_if_emitted: &BTreeSet<usize>,
    memo: &mut BTreeMap<usize, naga::Handle<naga::Expression>>,
    emitted_bounds: &mut Option<(
        naga::Handle<naga::Expression>,
        naga::Handle<naga::Expression>,
    )>,
) -> naga::Handle<naga::Expression> {
    if pre_if_emitted.contains(&orig.index()) {
        return orig;
    }
    if let Some(&cached) = memo.get(&orig.index()) {
        return cached;
    }
    let span = expressions.get_span(orig);
    let cloned = match expressions[orig].clone() {
        naga::Expression::Literal(_)
        | naga::Expression::Constant(_)
        | naga::Expression::Override(_)
        | naga::Expression::ZeroValue(_)
        | naga::Expression::FunctionArgument(_)
        | naga::Expression::LocalVariable(_)
        | naga::Expression::GlobalVariable(_) => {
            // Never inside `Statement::Emit`; reuse the pre-existing handle directly.
            memo.insert(orig.index(), orig);
            return orig;
        }
        naga::Expression::Load { pointer } => {
            let p = clone_pure_coord(pointer, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Load { pointer: p }
        }
        naga::Expression::AccessIndex { base, index } => {
            let b = clone_pure_coord(base, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::AccessIndex { base: b, index }
        }
        naga::Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            let v = clone_pure_coord(vector, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Swizzle {
                size,
                vector: v,
                pattern,
            }
        }
        naga::Expression::Splat { size, value } => {
            let v = clone_pure_coord(value, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Splat { size, value: v }
        }
        naga::Expression::Unary { op, expr } => {
            let e = clone_pure_coord(expr, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Unary { op, expr: e }
        }
        naga::Expression::As { expr, target } => {
            let e = clone_pure_coord(expr, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::As { expr: e, target }
        }
        naga::Expression::Relational { fun, argument } => {
            let a = clone_pure_coord(argument, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Relational { fun, argument: a }
        }
        naga::Expression::Binary { op, left, right } => {
            let l = clone_pure_coord(left, expressions, pre_if_emitted, memo, emitted_bounds);
            let r = clone_pure_coord(right, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Binary {
                op,
                left: l,
                right: r,
            }
        }
        naga::Expression::Compose { ty, components } => {
            let new_comps = components
                .into_iter()
                .map(|c| clone_pure_coord(c, expressions, pre_if_emitted, memo, emitted_bounds))
                .collect();
            naga::Expression::Compose {
                ty,
                components: new_comps,
            }
        }
        naga::Expression::Select {
            condition,
            accept,
            reject,
        } => {
            let c = clone_pure_coord(condition, expressions, pre_if_emitted, memo, emitted_bounds);
            let a = clone_pure_coord(accept, expressions, pre_if_emitted, memo, emitted_bounds);
            let r = clone_pure_coord(reject, expressions, pre_if_emitted, memo, emitted_bounds);
            naga::Expression::Select {
                condition: c,
                accept: a,
                reject: r,
            }
        }
        other => other,
    };
    let h = expressions.append(cloned, span);
    match emitted_bounds {
        Some((_, last)) => *last = h,
        None => *emitted_bounds = Some((h, h)),
    }
    memo.insert(orig.index(), h);
    h
}

fn hoist_block_uniform_ifs(
    block: naga::Block,
    func: &mut naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    globals: &naga::Arena<naga::GlobalVariable>,
    pre_if_emitted: &mut BTreeSet<usize>,
    hoisted_any: &mut bool,
) -> naga::Block {
    let mut out = naga::Block::with_capacity(block.len());
    for (stmt, span) in block.span_into_iter() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    pre_if_emitted.insert(h.index());
                }
                out.push(naga::Statement::Emit(range), span);
            }
            naga::Statement::Block(inner) => {
                // Transparent `{ ... }` block stays in the same uniform control flow,
                // while inner-block SSA handles cannot dominate statements after the block.
                let mut inner_emitted = pre_if_emitted.clone();
                let rewritten = hoist_block_uniform_ifs(
                    inner,
                    func,
                    types,
                    globals,
                    &mut inner_emitted,
                    hoisted_any,
                );
                out.push(naga::Statement::Block(rewritten), span);
            }
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                // `accept` and `reject` never both execute on the same invocation, so track
                // their mutations independently.
                let mut mutated_accept = MutatedVars::default();
                collect_mutated_vars_block(&accept, &func.expressions, &mut mutated_accept);
                let mut mutated_reject = MutatedVars::default();
                collect_mutated_vars_block(&reject, &func.expressions, &mut mutated_reject);

                let mut samples = Vec::new();
                collect_hoistable_samples_block(
                    &accept,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    &mutated_accept,
                    &mut samples,
                );
                collect_hoistable_samples_block(
                    &reject,
                    func,
                    types,
                    globals,
                    pre_if_emitted,
                    &mutated_reject,
                    &mut samples,
                );

                if !samples.is_empty() {
                    let mut memo = BTreeMap::new();
                    let mut deriv_memo: BTreeMap<
                        usize,
                        (
                            naga::Handle<naga::Expression>,
                            naga::Handle<naga::Expression>,
                        ),
                    > = BTreeMap::new();
                    let mut bounds = None;
                    let mut rewrites = Vec::with_capacity(samples.len());

                    for (sample_h, coord_h) in samples {
                        let (dx, dy) = if let Some(&pair) = deriv_memo.get(&coord_h.index()) {
                            pair
                        } else {
                            let hoisted = clone_pure_coord(
                                coord_h,
                                &mut func.expressions,
                                pre_if_emitted,
                                &mut memo,
                                &mut bounds,
                            );
                            let c_span = func.expressions.get_span(coord_h);
                            let dx = func.expressions.append(
                                naga::Expression::Derivative {
                                    axis: naga::DerivativeAxis::X,
                                    ctrl: naga::DerivativeControl::None,
                                    expr: hoisted,
                                },
                                c_span,
                            );
                            let dy = func.expressions.append(
                                naga::Expression::Derivative {
                                    axis: naga::DerivativeAxis::Y,
                                    ctrl: naga::DerivativeControl::None,
                                    expr: hoisted,
                                },
                                c_span,
                            );
                            match bounds {
                                Some((_, ref mut last)) => *last = dy,
                                None => bounds = Some((dx, dy)),
                            }
                            deriv_memo.insert(coord_h.index(), (dx, dy));
                            (dx, dy)
                        };
                        rewrites.push((sample_h, dx, dy));
                    }

                    if let Some((first, last)) = bounds {
                        let range = naga::Range::new_from_bounds(first, last);
                        for h in range.clone() {
                            pre_if_emitted.insert(h.index());
                        }
                        out.push(naga::Statement::Emit(range), span);
                        *hoisted_any = true;
                    }
                    for (sample_h, dx, dy) in rewrites {
                        if let naga::Expression::ImageSample { ref mut level, .. } =
                            func.expressions[sample_h]
                        {
                            *level = naga::SampleLevel::Gradient { x: dx, y: dy };
                        }
                    }
                }

                out.push(
                    naga::Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    out
}

fn mark_emitted_in_block(block: &naga::Block, emitted: &mut [bool]) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Emit(range) => {
                for h in range.clone() {
                    emitted[h.index()] = true;
                }
            }
            naga::Statement::Block(b) => mark_emitted_in_block(b, emitted),
            naga::Statement::If { accept, reject, .. } => {
                mark_emitted_in_block(accept, emitted);
                mark_emitted_in_block(reject, emitted);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases {
                    mark_emitted_in_block(&c.body, emitted);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                mark_emitted_in_block(body, emitted);
                mark_emitted_in_block(continuing, emitted);
            }
            _ => {}
        }
    }
}

fn block_has_exotic_stmt(block: &naga::Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(b) => {
                if block_has_exotic_stmt(b) {
                    return true;
                }
            }
            naga::Statement::If { accept, reject, .. } => {
                if block_has_exotic_stmt(accept) || block_has_exotic_stmt(reject) {
                    return true;
                }
            }
            naga::Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_has_exotic_stmt(&c.body)) {
                    return true;
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                if block_has_exotic_stmt(body) || block_has_exotic_stmt(continuing) {
                    return true;
                }
            }
            naga::Statement::Emit(_)
            | naga::Statement::Break
            | naga::Statement::Continue
            | naga::Statement::Return { .. }
            | naga::Statement::Kill
            | naga::Statement::ControlBarrier(_)
            | naga::Statement::MemoryBarrier(_)
            | naga::Statement::Store { .. }
            | naga::Statement::ImageStore { .. }
            | naga::Statement::Atomic { .. }
            | naga::Statement::ImageAtomic { .. }
            | naga::Statement::WorkGroupUniformLoad { .. }
            | naga::Statement::Call { .. } => {}
            _ => return true,
        }
    }
    false
}

fn collect_emits_preorder(
    block: &mut naga::Block,
    old_exprs: &naga::Arena<naga::Expression>,
    new_exprs: &mut naga::Arena<naga::Expression>,
    map: &mut [Option<naga::Handle<naga::Expression>>],
) {
    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::Emit(range) => {
                let mut bounds: Option<(
                    naga::Handle<naga::Expression>,
                    naga::Handle<naga::Expression>,
                )> = None;
                for old_h in range.clone() {
                    let new_h = if let Some(existing) = map[old_h.index()] {
                        existing
                    } else {
                        let span = old_exprs.get_span(old_h);
                        let h = new_exprs.append(old_exprs[old_h].clone(), span);
                        map[old_h.index()] = Some(h);
                        h
                    };
                    match bounds {
                        Some((_, ref mut last)) => *last = new_h,
                        None => bounds = Some((new_h, new_h)),
                    }
                }
                if let Some((first, last)) = bounds {
                    *range = naga::Range::new_from_bounds(first, last);
                }
            }
            naga::Statement::Block(inner) => {
                collect_emits_preorder(inner, old_exprs, new_exprs, map);
            }
            naga::Statement::If { accept, reject, .. } => {
                collect_emits_preorder(accept, old_exprs, new_exprs, map);
                collect_emits_preorder(reject, old_exprs, new_exprs, map);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emits_preorder(&mut c.body, old_exprs, new_exprs, map);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                collect_emits_preorder(body, old_exprs, new_exprs, map);
                collect_emits_preorder(continuing, old_exprs, new_exprs, map);
            }
            _ => {}
        }
    }
}

fn remap_expr_handle(
    h: &mut naga::Handle<naga::Expression>,
    map: &[Option<naga::Handle<naga::Expression>>],
) {
    if let Some(new_h) = map[h.index()] {
        *h = new_h;
    }
}

fn remap_opt_handle(
    opt: &mut Option<naga::Handle<naga::Expression>>,
    map: &[Option<naga::Handle<naga::Expression>>],
) {
    if let Some(h) = opt {
        remap_expr_handle(h, map);
    }
}

fn visit_expr_handles_mut(
    expr: &mut naga::Expression,
    f: &mut impl FnMut(&mut naga::Handle<naga::Expression>),
) {
    use naga::Expression as Ex;
    let opt = |o: &mut Option<naga::Handle<naga::Expression>>,
               f: &mut dyn FnMut(&mut naga::Handle<naga::Expression>)| {
        if let Some(h) = o {
            f(h);
        }
    };
    match expr {
        Ex::Literal(_)
        | Ex::Constant(_)
        | Ex::Override(_)
        | Ex::ZeroValue(_)
        | Ex::FunctionArgument(_)
        | Ex::GlobalVariable(_)
        | Ex::LocalVariable(_)
        | Ex::CallResult(_)
        | Ex::AtomicResult { .. }
        | Ex::WorkGroupUniformLoadResult { .. }
        | Ex::SubgroupBallotResult
        | Ex::SubgroupOperationResult { .. }
        | Ex::RayQueryProceedResult => {}
        Ex::Compose { components, .. } => components.iter_mut().for_each(f),
        Ex::Access { base, index } => {
            f(base);
            f(index);
        }
        Ex::AccessIndex { base, .. } => f(base),
        Ex::Splat { value, .. } => f(value),
        Ex::Swizzle { vector, .. } => f(vector),
        Ex::Load { pointer } => f(pointer),
        Ex::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            f(image);
            f(sampler);
            f(coordinate);
            opt(array_index, f);
            opt(offset, f);
            opt(depth_ref, f);
            match level {
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
            }
        }
        Ex::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(image);
            f(coordinate);
            opt(array_index, f);
            opt(sample, f);
            opt(level, f);
        }
        Ex::ImageQuery { image, query } => {
            f(image);
            if let naga::ImageQuery::Size { level } = query {
                opt(level, f);
            }
        }
        Ex::Unary { expr: e, .. }
        | Ex::Derivative { expr: e, .. }
        | Ex::Relational { argument: e, .. }
        | Ex::As { expr: e, .. }
        | Ex::Bitcast { expr: e, .. }
        | Ex::ArrayLength(e)
        | Ex::RayQueryGetIntersection { query: e, .. }
        | Ex::RayQueryVertexPositions { query: e, .. }
        | Ex::HitObjectQuery { hit_object: e, .. } => f(e),
        Ex::Binary { left, right, .. } => {
            f(left);
            f(right);
        }
        Ex::Select {
            condition,
            accept,
            reject,
        } => {
            f(condition);
            f(accept);
            f(reject);
        }
        Ex::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(arg);
            opt(arg1, f);
            opt(arg2, f);
            opt(arg3, f);
        }
        Ex::CooperativeLoad { data, .. } => {
            f(&mut data.pointer);
            f(&mut data.stride);
        }
        Ex::CooperativeMultiplyAdd { a, b, c } => {
            f(a);
            f(b);
            f(c);
        }
    }
}

fn remap_expr(expr: &mut naga::Expression, map: &[Option<naga::Handle<naga::Expression>>]) {
    visit_expr_handles_mut(expr, &mut |h| remap_expr_handle(h, map));
}

fn expr_deps_all_mapped(
    expr: &naga::Expression,
    map: &[Option<naga::Handle<naga::Expression>>],
) -> bool {
    let mut clone = expr.clone();
    let mut ok = true;
    visit_expr_handles_mut(&mut clone, &mut |h| {
        if map[h.index()].is_none() {
            ok = false;
        }
    });
    ok
}

fn remap_block_handles(block: &mut naga::Block, map: &[Option<naga::Handle<naga::Expression>>]) {
    for stmt in block.iter_mut() {
        match stmt {
            naga::Statement::Block(inner) => remap_block_handles(inner, map),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                remap_expr_handle(condition, map);
                remap_block_handles(accept, map);
                remap_block_handles(reject, map);
            }
            naga::Statement::Switch { selector, cases } => {
                remap_expr_handle(selector, map);
                for c in cases {
                    remap_block_handles(&mut c.body, map);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                remap_block_handles(body, map);
                remap_block_handles(continuing, map);
                remap_opt_handle(break_if, map);
            }
            naga::Statement::Return { value } => remap_opt_handle(value, map),
            naga::Statement::Store { pointer, value } => {
                remap_expr_handle(pointer, map);
                remap_expr_handle(value, map);
            }
            naga::Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                remap_expr_handle(image, map);
                remap_expr_handle(coordinate, map);
                remap_opt_handle(array_index, map);
                remap_expr_handle(value, map);
            }
            naga::Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                remap_expr_handle(pointer, map);
                if let naga::AtomicFunction::Exchange { compare } = fun {
                    remap_opt_handle(compare, map);
                }
                remap_expr_handle(value, map);
                remap_opt_handle(result, map);
            }
            naga::Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                value,
                ..
            } => {
                remap_expr_handle(image, map);
                remap_expr_handle(coordinate, map);
                remap_opt_handle(array_index, map);
                remap_expr_handle(value, map);
            }
            naga::Statement::WorkGroupUniformLoad { pointer, result } => {
                remap_expr_handle(pointer, map);
                remap_expr_handle(result, map);
            }
            naga::Statement::Call {
                arguments, result, ..
            } => {
                for arg in arguments {
                    remap_expr_handle(arg, map);
                }
                remap_opt_handle(result, map);
            }
            _ => {}
        }
    }
}

/// Renumbers `func.expressions` in leaf-first + statement-`Emit` execution order so hoisted
/// derivative expressions satisfy Naga's ascending-handle dependency invariant (`dep < subject`)
/// while keeping every `Statement::Emit` range contiguous.
fn reorder_function_expressions_by_emit(func: &mut naga::Function) {
    let old_exprs = core::mem::take(&mut func.expressions);
    let mut emitted = alloc::vec![false; old_exprs.len()];
    mark_emitted_in_block(&func.body, &mut emitted);

    let mut new_exprs = naga::Arena::new();
    let mut map: Vec<Option<naga::Handle<naga::Expression>>> = alloc::vec![None; old_exprs.len()];

    // Pass 1: copy all un-emitted leaf and constant compound expressions (e.g. const `Compose`/
    // `Splat` referenced by `Emit`s or `local_variables.init`) in ascending topological order.
    for (old_h, expr) in old_exprs.iter() {
        if !emitted[old_h.index()] && expr_deps_all_mapped(expr, &map) {
            let span = old_exprs.get_span(old_h);
            let new_h = new_exprs.append(expr.clone(), span);
            map[old_h.index()] = Some(new_h);
        }
    }
    // Pass 2: copy emitted expressions in statement-execution pre-order (keeping ranges contiguous).
    collect_emits_preorder(&mut func.body, &old_exprs, &mut new_exprs, &mut map);
    // Pass 3: copy any remaining dead un-emitted expressions that referenced emitted values.
    for (old_h, expr) in old_exprs.iter() {
        if map[old_h.index()].is_none() {
            let span = old_exprs.get_span(old_h);
            let new_h = new_exprs.append(expr.clone(), span);
            map[old_h.index()] = Some(new_h);
        }
    }
    for (_, expr) in new_exprs.iter_mut() {
        remap_expr(expr, &map);
    }
    for (_, lv) in func.local_variables.iter_mut() {
        remap_opt_handle(&mut lv.init, &map);
    }
    remap_block_handles(&mut func.body, &map);
    let old_named = core::mem::take(&mut func.named_expressions);
    for (mut h, name) in old_named {
        remap_expr_handle(&mut h, &map);
        func.named_expressions.insert(h, name);
    }
    func.expressions = new_exprs;
}

/// Soundly hoists `dpdx`/`dpdy` derivatives out of top-level fragment `if` branches for
/// implicit-LOD float `textureSample` calls whose coordinate DAG is pure, division-free,
/// dynamic-index-free, and invariant across the branch, rewriting them to `textureSampleGrad`.
///
/// Preserves exact mipmapping and anisotropic filtering (unlike a mip-0 hack). Reuses SSA
/// handles emitted prior to the `if` directly (avoiding read-after-write aliasing), tracks
/// `if` and `else` mutations independently, and leaves mutated or division-guarded coordinates
/// conservatively untouched.
fn hoist_if_image_sample_derivatives(module: &mut naga::Module) {
    let non_uniform_callees = collect_non_uniform_callees(module);
    let types = &module.types;
    let globals = &module.global_variables;
    let hoist_fn = |func: &mut naga::Function| {
        if block_has_exotic_stmt(&func.body) {
            return;
        }
        let body = core::mem::replace(&mut func.body, naga::Block::from_vec(Vec::new()));
        let mut pre_if_emitted = BTreeSet::new();
        let mut hoisted_any = false;
        func.body = hoist_block_uniform_ifs(
            body,
            func,
            types,
            globals,
            &mut pre_if_emitted,
            &mut hoisted_any,
        );
        if hoisted_any {
            reorder_function_expressions_by_emit(func);
        }
    };
    for (fh, func) in module.functions.iter_mut() {
        if !non_uniform_callees.contains(&fh.index()) {
            hoist_fn(func);
        }
    }
    for ep in &mut module.entry_points {
        hoist_fn(&mut ep.function);
    }
}

fn is_builtin_wgsl_struct(module: &naga::Module, ty: naga::Handle<naga::Type>) -> bool {
    module
        .special_types
        .predeclared_types
        .values()
        .any(|t| *t == ty)
        || Some(ty) == module.special_types.external_texture_params
        || Some(ty) == module.special_types.external_texture_transfer_function
}

fn collect_nested_uniform_structs(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    out: &mut BTreeSet<usize>,
) {
    match module.types[ty].inner {
        naga::TypeInner::Struct { ref members, .. } => {
            if out.insert(ty.index()) {
                for member in members {
                    collect_nested_uniform_structs(module, member.ty, out);
                }
            }
        }
        naga::TypeInner::Array { base, .. } | naga::TypeInner::BindingArray { base, .. } => {
            collect_nested_uniform_structs(module, base, out);
        }
        _ => {}
    }
}

fn natural_wgsl_align(module: &naga::Module, ty: naga::Handle<naga::Type>) -> u32 {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(scalar) | naga::TypeInner::Atomic(scalar) => {
            u32::from(scalar.width)
        }
        naga::TypeInner::Vector { size, scalar }
        | naga::TypeInner::Matrix {
            rows: size, scalar, ..
        } => {
            let comps = match size {
                naga::VectorSize::Bi => 2,
                naga::VectorSize::Tri | naga::VectorSize::Quad => 4,
            };
            comps * u32::from(scalar.width)
        }
        naga::TypeInner::Array { base, .. } => natural_wgsl_align(module, base),
        naga::TypeInner::Struct { ref members, .. } => members
            .iter()
            .map(|m| natural_wgsl_align(module, m.ty))
            .max()
            .unwrap_or(1),
        _ => 1,
    }
}

/// Restores WGSL 1.0 `uniform` address-space 16-byte struct alignment/stride that Naga 31's
/// `back::wgsl::Writer::write_struct` omits.
///
/// For every struct nested inside an `AddressSpace::Uniform` global (member or array element)
/// whose unannotated WGSL alignment is `< 16` (e.g. `DirectionalLightShadow`, `SpotLightShadow`,
/// `PointLightShadow`), prefixes its first member with `@align(16)`. This rounds the struct's
/// alignment to 16 and its size/array-stride up to a multiple of 16 (matching GLSL `std140`)
/// without altering internal member offsets or positional constructor arity.
fn restore_uniform_struct_align16(
    module: &naga::Module,
    wgsl: String,
) -> Result<String, NagaTranslateError> {
    let mut nested_uniform_structs = BTreeSet::new();
    for (_, gv) in module.global_variables.iter() {
        if gv.space != naga::AddressSpace::Uniform {
            continue;
        }
        match module.types[gv.ty].inner {
            naga::TypeInner::Struct { ref members, .. } => {
                for member in members {
                    collect_nested_uniform_structs(module, member.ty, &mut nested_uniform_structs);
                }
            }
            naga::TypeInner::Array { base, .. } | naga::TypeInner::BindingArray { base, .. } => {
                collect_nested_uniform_structs(module, base, &mut nested_uniform_structs);
            }
            _ => {}
        }
    }
    if nested_uniform_structs.is_empty() {
        return Ok(wgsl);
    }

    // `naga::back::wgsl::Writer::write` emits non-builtin structs in exact `module.types` order.
    let mut needs_align16 = Vec::new();
    let mut expected_annotations = 0usize;
    for (handle, ty) in module.types.iter() {
        if let naga::TypeInner::Struct { ref members, .. } = ty.inner
            && !is_builtin_wgsl_struct(module, handle)
        {
            let flag = nested_uniform_structs.contains(&handle.index())
                && members.first().is_some_and(|m| m.binding.is_none())
                && natural_wgsl_align(module, handle) < 16;
            if flag {
                expected_annotations += 1;
            }
            needs_align16.push(flag);
        }
    }
    if expected_annotations == 0 {
        return Ok(wgsl);
    }

    let mut out = String::with_capacity(wgsl.len() + expected_annotations * 11);
    let mut struct_idx = 0usize;
    let mut annotate_next_member = false;
    let mut applied = 0usize;

    for line in wgsl.split_inclusive('\n') {
        if annotate_next_member {
            annotate_next_member = false;
            let trimmed = line.trim_start_matches(' ');
            let indent_len = line.len() - trimmed.len();
            if indent_len > 0 && !trimmed.starts_with('}') && !trimmed.starts_with('@') {
                out.push_str(&line[..indent_len]);
                out.push_str("@align(16) ");
                out.push_str(trimmed);
                applied += 1;
                continue;
            }
        }
        if line.starts_with("struct ") && line.trim_end().ends_with('{') {
            if needs_align16.get(struct_idx).copied().unwrap_or(false) {
                annotate_next_member = true;
            }
            struct_idx += 1;
        }
        out.push_str(line);
    }

    if struct_idx != needs_align16.len() || applied != expected_annotations {
        return Err(NagaTranslateError {
            phase: "emit",
            message: format!(
                "uniform struct @align(16) patch mismatch (structs {struct_idx}/{}, annotations {applied}/{expected_annotations})",
                needs_align16.len()
            ),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_valid_glsl_vertex_and_fragment_to_wgsl() {
        let vert = r#"
            #version 450
            layout(location = 0) in vec3 position;
            layout(location = 1) in vec3 normal;
            layout(set = 0, binding = 0) uniform Camera {
                mat4 mvp;
            } u_cam;
            layout(location = 0) out vec3 v_normal;
            void main() {
                v_normal = normal;
                gl_Position = u_cam.mvp * vec4(position, 1.0);
            }
        "#;
        let out_v = translate_glsl_to_wgsl(vert, ShaderStage::Vertex).expect("vertex lowers");
        assert_eq!(out_v.entry_point_count, 1);
        assert!(out_v.wgsl.contains("@vertex"));
        assert!(out_v.wgsl_bytes > 0);

        let frag = r#"
            #version 450
            layout(location = 0) in vec3 v_normal;
            layout(set = 0, binding = 1) uniform Toon {
                vec4 base_color;
                vec4 rim_color;
            } u_toon;
            layout(location = 0) out vec4 frag_color;
            void main() {
                float ndl = max(dot(normalize(v_normal), normalize(vec3(0.4, 0.8, 0.3))), 0.0);
                float band = ndl > 0.5 ? 1.0 : 0.4;
                frag_color = vec4(u_toon.base_color.rgb * band, u_toon.base_color.a);
            }
        "#;
        let out_f = translate_glsl_to_wgsl(frag, ShaderStage::Fragment).expect("fragment lowers");
        assert_eq!(out_f.entry_point_count, 1);
        assert!(out_f.wgsl.contains("@fragment"));
        assert!(out_f.global_variable_count >= 1);
    }

    #[test]
    fn rejects_invalid_and_empty_glsl() {
        let e = translate_glsl_to_wgsl("", ShaderStage::Fragment).unwrap_err();
        assert_eq!(e.phase, "input");
        let bad = "#version 450\nvoid main() { gl_Position = vec3(1.0); }\n";
        assert!(translate_glsl_to_wgsl(bad, ShaderStage::Vertex).is_err());
    }

    #[test]
    fn restores_align16_on_nested_uniform_structs_and_preserves_already_aligned() {
        let glsl = r#"
            #version 450
            struct Shadow24 {
                float intensity;
                float bias;
                float normalBias;
                float radius;
                vec2 mapSize;
            };
            struct Light32 {
                vec3 dir;
                vec3 color;
            };
            struct LocalOnly {
                float a;
                vec2 b;
            };
            layout(std140, set = 0, binding = 0) uniform Uniforms {
                Light32 lights[1];
                Shadow24 shadows[1];
            } u;
            layout(location = 0) out vec4 fragColor;
            void main() {
                LocalOnly loc = LocalOnly(1.0, vec2(2.0, 3.0));
                Shadow24 s = u.shadows[0];
                fragColor = vec4(u.lights[0].color * s.intensity + vec3(loc.a), s.mapSize.x);
            }
        "#;
        let out = translate_glsl_to_wgsl(glsl, ShaderStage::Fragment).expect("lowers");
        // Naga's `Namer` appends `_` to digit-ending identifiers (`Shadow24` -> `Shadow24_`);
        // matching by `module.types` emission order must still annotate its first member.
        assert!(
            out.wgsl.contains("struct Shadow24_ {\n    @align(16) intensity: f32,"),
            "expected @align(16) on Shadow24_ first field, got:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct Light32_ {\n    @align(16)"),
            "already 16B-aligned struct should stay untouched:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct LocalOnly {\n    @align(16)"),
            "non-uniform local struct should stay untouched:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("struct Uniforms {\n    @align(16)"),
            "root uniform block should stay untouched:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn lowers_depth_compare_to_level_zero_without_touching_color_sample() {
        let glsl = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uShadowTex;
            layout(set = 0, binding = 1) uniform samplerShadow uShadowSmp;
            layout(set = 0, binding = 2) uniform texture2D uColorTex;
            layout(set = 0, binding = 3) uniform sampler uColorSmp;
            layout(location = 0) in vec3 vCoord;
            layout(location = 0) out vec4 fragColor;
            void main() {
                float lit = 1.0;
                if (vCoord.x > 0.0 && vCoord.x < 1.0) {
                    lit = texture(sampler2DShadow(uShadowTex, uShadowSmp), vCoord);
                }
                vec4 c = texture(sampler2D(uColorTex, uColorSmp), vCoord.xy);
                fragColor = vec4(c.rgb * lit, 1.0);
            }
        "#;
        let out = translate_glsl_to_wgsl(glsl, ShaderStage::Fragment).expect("lowers");
        assert!(
            out.wgsl.contains("textureSampleCompareLevel("),
            "expected textureSampleCompareLevel, got:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("textureSampleCompare("),
            "implicit-LOD textureSampleCompare should be rewritten:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSample("),
            "color textureSample must stay untouched:\n{}",
            out.wgsl
        );

        // Vertex-stage implicit-LOD `texture()` (e.g. `USE_DISPLACEMENTMAP`) must lower to mip-0
        // `textureSampleLevel(..., 0.0)` because WGSL forbids `textureSample` in `@vertex`.
        let vert_disp = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uDispTex;
            layout(set = 0, binding = 1) uniform sampler uDispSmp;
            layout(location = 0) in vec3 position;
            layout(location = 1) in vec2 uv;
            void main() {
                float h = texture(sampler2D(uDispTex, uDispSmp), uv).x;
                gl_Position = vec4(position + vec3(0.0, h, 0.0), 1.0);
            }
        "#;
        let out_v = translate_glsl_to_wgsl(vert_disp, ShaderStage::Vertex)
            .expect("vertex implicit-LOD texture lowers to textureSampleLevel");
        assert!(
            out_v.wgsl.contains("textureSampleLevel("),
            "expected vertex textureSampleLevel, got:\n{}",
            out_v.wgsl
        );
    }

    #[test]
    fn hoists_pure_if_color_sample_derivatives_and_skips_unsafe_or_mutated_coords() {
        let glsl_pure = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uTex;
            layout(set = 0, binding = 1) uniform sampler uSmp;
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 fragColor;
            void main() {
                vec2 uv = vUv * 2.0 + vec2(0.1, 0.2);
                vec4 col = vec4(0.0);
                if (uv.x >= 0.0 && uv.x <= 1.0) {
                    col = texture(sampler2D(uTex, uSmp), uv);
                }
                fragColor = col;
            }
        "#;
        let out_pure = translate_glsl_to_wgsl(glsl_pure, ShaderStage::Fragment).expect("lowers");
        assert!(
            out_pure.wgsl.contains("textureSampleGrad("),
            "expected hoisted textureSampleGrad, got:\n{}",
            out_pure.wgsl
        );
        assert!(
            !out_pure.wgsl.contains("textureSample("),
            "implicit textureSample inside if should be rewritten:\n{}",
            out_pure.wgsl
        );
        let dpdx_pos = out_pure.wgsl.find("dpdx(").expect("dpdx hoisted");
        let if_pos = out_pure.wgsl.find("if ").expect("if present");
        assert!(
            dpdx_pos < if_pos,
            "dpdx must execute before `if`:\n{}",
            out_pure.wgsl
        );

        // Division-guarded, branch-mutated local, and branch-mutated `inout` parameter coords
        // must stay conservatively untouched.
        let glsl_unsafe = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uTex;
            layout(set = 0, binding = 1) uniform sampler uSmp;
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 fragColor;
            vec4 sampleInout(inout vec2 p) {
                if (p.x > 0.25) {
                    p = p * 0.5;
                    return texture(sampler2D(uTex, uSmp), p);
                }
                return vec4(0.0);
            }
            void main() {
                vec2 mutUv = vUv;
                vec4 col = vec4(0.0);
                if (vUv.x > 0.01) {
                    col += texture(sampler2D(uTex, uSmp), vec2(1.0 / vUv.x, vUv.y));
                }
                if (vUv.y > 0.5) {
                    mutUv = mutUv * 0.5;
                    col += texture(sampler2D(uTex, uSmp), mutUv);
                }
                vec2 p = vUv;
                col += sampleInout(p);
                fragColor = col;
            }
        "#;
        let out_unsafe =
            translate_glsl_to_wgsl(glsl_unsafe, ShaderStage::Fragment).expect("naga validates");
        assert!(
            !out_unsafe.wgsl.contains("textureSampleGrad("),
            "division/mutated coords must NOT be hoisted:\n{}",
            out_unsafe.wgsl
        );

        // Mutating `uv` only in `else` must NOT block hoisting `accept`, and un-emitted const
        // compound vectors (`const vec2 OFF = vec2(...)`) must stay ordered before `Emit`.
        let glsl_split_branch = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uTex;
            layout(set = 0, binding = 1) uniform sampler uSmp;
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 fragColor;
            void main() {
                const vec2 OFF = vec2(0.25, 0.75);
                vec2 uv = vUv + OFF;
                vec4 col = vec4(0.0);
                if (vUv.x > 0.5) {
                    col = texture(sampler2D(uTex, uSmp), uv + OFF);
                } else {
                    uv = vec2(0.0);
                    col = vec4(uv, 0.0, 1.0);
                }
                fragColor = col;
            }
        "#;
        let out_split =
            translate_glsl_to_wgsl(glsl_split_branch, ShaderStage::Fragment).expect("lowers");
        assert!(
            out_split.wgsl.contains("textureSampleGrad("),
            "else-only mutation should allow accept branch hoisting:\n{}",
            out_split.wgsl
        );
    }

    #[test]
    fn lowers_non_uniform_callee_samples_to_mip0_without_dpdx_inside_helper() {
        let glsl = r#"
            #version 450
            layout(set = 0, binding = 0) uniform texture2D uShadowTex;
            layout(set = 0, binding = 1) uniform sampler uShadowSmp;
            layout(location = 0) in vec2 vUv;
            layout(location = 0) out vec4 fragColor;
            float sampleShadowHelper(vec2 uv) {
                if (uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0) {
                    return texture(sampler2D(uShadowTex, uShadowSmp), uv).r;
                }
                return 1.0;
            }
            void main() {
                float s = 1.0;
                if (vUv.x > 0.25) {
                    s = sampleShadowHelper(vUv);
                }
                fragColor = vec4(s, s, s, 1.0);
            }
        "#;
        let out = translate_glsl_to_wgsl(glsl, ShaderStage::Fragment).expect("naga validates");
        assert!(
            out.wgsl.contains("textureSampleLevel("),
            "non-uniformly-called helper must lower implicit-LOD sample to textureSampleLevel:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("dpdx(") && !out.wgsl.contains("dpdy("),
            "non-uniformly-called helper must not emit dpdx/dpdy:\n{}",
            out.wgsl
        );
    }
}
