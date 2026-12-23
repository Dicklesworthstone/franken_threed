#!/usr/bin/env node
/**
 * Performance protocol v1 validator and reference-vs-reference dry-run helper
 * (Plan §16.6; Bead F3D-03.6).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const frozenText = fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/protocol-v1.json'), 'utf8');
const frozen = JSON.parse(frozenText);

export const REQUIRED_SECTION_16_6_GATE_ROWS = Object.freeze([
  'equivalence_first',
  'eligibility_no_denominator_shrink',
  'cell_floor_2x',
  'stratum_geomean_3x',
  'paired_95_lower_bounds',
  'h7_h8_required',
  'frozen_tail_budgets',
  'control_regression_5pct',
  'startup_memory_budgets',
  'sustained_thermal_phone_floors',
  'portable_standalone_passes',
  'scored_gpu_new_renderer',
  'functional_closure_independent',
  'rust_245k_ceiling',
]);

export function validateProtocolV1(proto, { repoRoot = REPO_ROOT } = {}) {
  const errors = [];
  if (!proto || typeof proto !== 'object') return { valid: false, scored_run_allowed: false, errors: ['protocol must be an object'] };
  if (!isDeepStrictEqual(proto, frozen)) errors.push('protocol differs from frozen v1');
  if (proto.protocol_version !== '1.0.0' || proto.frozen_before_candidate !== true ||
      proto.upstream_release !== 'r186' || proto.upstream_source_commit !== '148ef33ecb6d2502ff796d4554abd1549c95d519')
    errors.push('version or source pin differs from frozen v1');
  if (proto.schema !== 'f3d-performance-protocol-v1') errors.push(`unexpected schema: ${proto.schema}`);
  if (proto.required_visual_preset !== 'parity') errors.push('required_visual_preset must be parity');

  const tg = proto.throughput_gates || {};
  if (tg.cell_floor_multiplier !== 2.0) errors.push('cell_floor_multiplier must be 2.0');
  if (tg.stratum_geomean_target !== 3.0) errors.push('stratum_geomean_target must be 3.0');
  if (tg.confidence_level !== 0.95) errors.push('confidence_level must be 0.95');
  if (tg.cell_paired_ci95_lower_min !== 2.0) errors.push('cell_paired_ci95_lower_min must be 2.0');
  if (tg.stratum_geomean_ci95_lower_gt !== 2.0) errors.push('stratum_geomean_ci95_lower_gt must be 2.0');
  if (tg.h7_h8_required !== true) errors.push('h7_h8_required must be true');
  if (tg.control_max_sustained_regression_fraction !== 0.05) errors.push('control_max_sustained_regression_fraction must be 0.05');

  const ids = Array.from({length: 8}, (_, i) => 'H' + (i + 1));
  if (!isDeepStrictEqual(tg.required_headline_cells, ids) || Object.keys(tg.cell_weights ?? {}).length !== 8 ||
      ids.some(id => tg.cell_weights[id] !== 1 / 8)) {
    errors.push('cell_weights must define 8 equal weights summing to 1.0');
  }

  const sb = proto.sampling_and_bootstrap || {};
  if (sb.paired_blocks_per_cell !== 8 || sb.warmup_frames_discarded !== 60 ||
      sb.measured_frames_per_half_block !== 240 || sb.max_in_flight_frames !== 2 ||
      !isDeepStrictEqual(sb.alternation_order, ['ref-first', 'cand-first']))
    errors.push('v1 requires eight alternating 60/240-frame pairs with two credits');
  if (sb.bootstrap_resamples !== 4000) errors.push('bootstrap_resamples must be 4000');
  if (sb.bootstrap_unit !== 'paired-block') errors.push('bootstrap_unit must be paired-block');

  const ifp = proto.infrastructure_failure_policy || {};
  if (ifp.unfavorable_valid_run_is_not_infra_failure !== true) {
    errors.push('unfavorable_valid_run_is_not_infra_failure must be true');
  }

  const eq = proto.equivalence_tolerances || {};
  if (eq.preserve_upstream_e2e_thresholds !== true) errors.push('preserve_upstream_e2e_thresholds must be true');
  if (eq.same_backend_max_pixels_over_tol_fraction !== 0.001) errors.push('upstream 0.1% pixel limit must be preserved');

  const therm = proto.sustained_thermal_segment || {};
  if (therm.sustained_duration_seconds !== 1200 || therm.cooldown_seconds !== 600) {
    errors.push('sustained_thermal_segment must specify 1200s sustained + 600s cooldown');
  }

  const strata = Object.keys(proto.tail_and_responsiveness_budgets_per_stratum || {});
  if (strata.length !== 5 || !['ios-iphone-17-pro-max-safari', 'macos-apple-m5-ultra-chrome',
    'macos-apple-m5-ultra-safari', 'windows-amd-discrete-chrome', 'windows-nvidia-discrete-chrome']
    .every(id => strata.includes(id))) errors.push('missing or different v1 tail budget strata');
  for (const s of strata) {
    const b = proto.tail_and_responsiveness_budgets_per_stratum[s] ?? {};
    if (![b.p95_frame_time_ms_max, b.p99_frame_time_ms_max, b.input_to_frame_response_p95_ms_max,
      b.target_frame_ms, b.missed_deadline_fraction_max].every(n => Number.isFinite(n) && n > 0) ||
        b.p99_frame_time_ms_max < b.p95_frame_time_ms_max || b.missed_deadline_fraction_max > 1) {
      errors.push(`invalid tail budget numbers for stratum ${s}`);
    }
  }

  const rows = proto.section_16_6_gate_rows || {};
  for (const row of REQUIRED_SECTION_16_6_GATE_ROWS) {
    if (!rows[row] || !rows[row].rule || !rows[row].type) {
      errors.push(`missing §16.6 gate row definition: ${row}`);
    }
  }

  const mem = proto.artifact_size_and_memory_budgets || {};
  const unsetBudgets = [];
  const classes = ['small_closed_scene', 'headline_artifact', 'runtime_extensible_app'];
  const limits = ['deployed_bytes_gzip_max', 'peak_js_wasm_heap_bytes_max', 'peak_gpu_bytes_max'];
  if (Object.keys(mem.classes ?? {}).length !== classes.length) errors.push('expected exactly three budget classes');
  for (const cls of classes) {
    const spec = mem.classes?.[cls] ?? {};
    if (Object.keys(spec).length !== limits.length) errors.push(`expected three byte limits for ${cls}`);
    for (const k of limits) {
      const v = spec[k];
      if (v == null) unsetBudgets.push(`${cls}.${k}`);
      if (v !== null && (!Number.isSafeInteger(v) || v <= 0)) errors.push(`invalid byte limit ${cls}.${k}`);
    }
  }
  if (mem.scored_run_allowed_while_unset !== false || mem.status !== 'pending-protocol-v1.1-from-10.2' ||
      unsetBudgets.length !== 9) {
    errors.push('frozen v1 has nine unset byte limits and forbids scoring until a versioned addendum');
  }

  // Verify corpus manifest v1 references protocol-v1.json
  const headlinePath = path.join(repoRoot, 'benchmarks/headline.toml');
  if (fs.existsSync(headlinePath)) {
    const toml = fs.readFileSync(headlinePath, 'utf8');
    if (!/^protocol = "benchmarks\/protocol-v1\.json"$/m.test(toml)) {
      errors.push('benchmarks/headline.toml must reference benchmarks/protocol-v1.json');
    }
  } else errors.push('missing benchmarks/headline.toml');

  return {
    valid: errors.length === 0,
    errors,
    gate_row_count: REQUIRED_SECTION_16_6_GATE_ROWS.length,
    unset_budget_fields: unsetBudgets,
    // Validating this frozen input never admits a batch. It predates the
    // artifact budgets and contains no evidence about a candidate.
    scored_run_allowed: false,
  };
}

/**
 * Construct a reference-vs-reference dry-run PairedBenchDataset JSON (matching f3d-conformance
 * bench_stats::PairedBenchDataset) from benchmarks/references/selection-v1.json.
 */
export function buildRefVsRefDryRunDataset(selection) {
  const cases = Object.entries(selection?.cases || {});
  const required_cells = cases.map(([id]) => id);
  const cells = cases.map(([id, entry]) => {
    const r0 = entry.published_configurations?.find(c => c.tier === 'R0') ?? entry.published_configurations?.[0];
    const blockFps = Array.isArray(r0?.block_fps) && r0.block_fps.length > 0 ? r0.block_fps : [60, 60, 60];
    const frames = 240;
    // Construct 6 paired alternating blocks from R0 block throughput samples (ref vs ref)
    const blocks = [];
    for (let i = 0; i < 6; i++) {
      const fRef = blockFps[i % blockFps.length];
      const fCand = blockFps[(i + 1) % blockFps.length];
      blocks.push({
        block_index: i,
        order: i % 2 === 0 ? 'ref-first' : 'cand-first',
        warmup_frames: 60,
        ref_completed_frames: frames,
        ref_elapsed_ms: +(frames * 1000 / fRef).toFixed(3),
        cand_completed_frames: frames,
        cand_elapsed_ms: +(frames * 1000 / fCand).toFixed(3),
        cand_failed: false,
      });
    }
    const cfg = {
      width: 640,
      height: 480,
      dpr_x100: 100,
      max_in_flight: 2,
      upstream_commit: '148ef33ecb6d2502ff796d4554abd1549c95d519',
      example_blob: r0?.sha1 || '0000000000000000000000000000000000000000',
      browser: 'chrome-159-m5-ultra',
      visual_preset: 'parity',
      is_fallback_adapter: false,
      route: 'reference-r0',
    };
    return {
      cell_id: id,
      workload: entry.name,
      is_control: false,
      reference_config: cfg,
      candidate_config: { ...cfg, route: 'reference-r0-dry-run' },
      blocks,
    };
  });
  return {
    schema_version: 1,
    batch_label: 'dry-run-ref-vs-ref',
    diagnostic: true,
    stratum: selection?.stratum || 'macos-apple-m5-ultra-chrome',
    required_cells,
    cells,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  // Read the u64 from the original decimal token, never a rounded Number.
  const proto = JSON.parse(frozenText, (k, v, context) => {
    if (k === 'bootstrap_seed_u64' && context.source !== String(0x4633445f53544154n))
      throw new Error('unexpected v1 bootstrap seed');
    return v;
  });
  const res = validateProtocolV1(proto);
  console.log(JSON.stringify(res, null, 2));
  if (!res.valid) process.exit(1);
}
