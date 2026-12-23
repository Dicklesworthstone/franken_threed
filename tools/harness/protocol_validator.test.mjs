import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  REQUIRED_SECTION_16_6_GATE_ROWS,
  validateProtocolV1,
  buildRefVsRefDryRunDataset,
} from './protocol_validator.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

test('benchmarks/protocol-v1.json passes full schema and §16.6 gate-row validation and blocks scored runs while v1.1 budgets are unset', () => {
  const proto = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/protocol-v1.json'), 'utf8'));
  const res = validateProtocolV1(proto, { repoRoot: REPO_ROOT });
  assert.equal(res.valid, true, `validation errors: ${res.errors.join('; ')}`);
  assert.equal(res.gate_row_count, REQUIRED_SECTION_16_6_GATE_ROWS.length);
  assert.equal(res.scored_run_allowed, false);
  assert.ok(res.unset_budget_fields.length === 9);
});

test('validateProtocolV1 rejects loosened pixel threshold or missing §16.6 row', () => {
  const proto = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/protocol-v1.json'), 'utf8'));
  proto.equivalence_tolerances.same_backend_max_pixels_over_tol_fraction = 0.01;
  delete proto.section_16_6_gate_rows.rust_245k_ceiling;
  const res = validateProtocolV1(proto, { repoRoot: REPO_ROOT });
  assert.equal(res.valid, false);
  assert.ok(res.errors.some(e => e.includes('0.1%')));
  assert.ok(res.errors.some(e => e.includes('rust_245k_ceiling')));
});

test('omissions, invented limits, changed sampling or a relabeled stratum cannot authorize v1 scoring', () => {
  const frozen = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/protocol-v1.json'), 'utf8'));
  for (const mutate of [
    m => delete m.classes, m => { m.classes = {}; }, m => delete m.classes.headline_artifact,
    m => { m.classes.small_closed_scene = {}; }, m => { m.scored_run_allowed_while_unset = true; },
    m => delete m.classes.headline_artifact.peak_gpu_bytes_max,
    ...[0, -1, 0.25, Infinity, '10'].map(n => m => { m.classes.headline_artifact.peak_gpu_bytes_max = n; }),
    m => { for (const spec of Object.values(m.classes)) for (const k of Object.keys(spec)) spec[k] = 1024; },
    (_, p) => delete p.tail_and_responsiveness_budgets_per_stratum['macos-apple-m5-ultra-safari'],
    (_, p) => { p.sampling_and_bootstrap.paired_blocks_per_cell = 5; },
    (_, p) => { p.throughput_gates.cell_weights.H7 = 0; p.throughput_gates.cell_weights.H8 = 0.25; },
    (_, p) => { p.upstream_source_commit = 'invented'; },
  ]) {
    const p = structuredClone(frozen);
    mutate(p.artifact_size_and_memory_budgets, p);
    const result = validateProtocolV1(p);
    assert.equal(result.valid, false, String(mutate));
    assert.equal(result.scored_run_allowed, false, String(mutate));
  }
});

test('buildRefVsRefDryRunDataset emits valid ref-vs-ref PairedBenchDataset from selection-v1.json', () => {
  const sel = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/references/selection-v1.json'), 'utf8'));
  const ds = buildRefVsRefDryRunDataset(sel);
  assert.equal(ds.batch_label, 'dry-run-ref-vs-ref');
  assert.equal(ds.diagnostic, true);
  assert.deepEqual(ds.required_cells, ['H1', 'H2', 'H7', 'H8']);
  assert.equal(ds.cells.length, 4);
  for (const c of ds.cells) {
    assert.equal(c.blocks.length, 6);
    assert.equal(c.reference_config.visual_preset, 'parity');
  }
});
