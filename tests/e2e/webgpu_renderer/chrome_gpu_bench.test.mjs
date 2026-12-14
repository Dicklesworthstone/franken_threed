import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computePairedSpeedup,
  summarizeSamples,
  runPairedHardwareBenchmarks,
  createH7SkinMorphBenchmarkWorkload,
  createH2MarchingCubesBenchmarkWorkload,
} from './chrome_gpu_bench.mjs';

test('Paired benchmark harness rejects non-parity visual presets (Honesty Guard)', async () => {
  for (const preset of ['studio', 'cinematic']) {
    await assert.rejects(
      () => runPairedHardwareBenchmarks({workloads: [], visualPreset: preset}),
      /parity/i,
      `preset=${preset} must be rejected from parity benchmarks`,
    );
  }
});

test('Paired speedup & bootstrap 95% CI statistics are deterministic and accurate', () => {
  const ref = [10, 10.2, 9.8, 10.1, 9.9, 10.0];
  const cand = [2.0, 2.04, 1.96, 2.02, 1.98, 2.0];
  const s1 = computePairedSpeedup(ref, cand, 500);
  const s2 = computePairedSpeedup(ref, cand, 500);
  assert.deepEqual(s1, s2, 'bootstrap CI must be 100% deterministic');
  assert.ok(Math.abs(s1.ratioMedian - 5.0) < 0.05);
  assert.ok(s1.ci95Low <= s1.ratioMedian && s1.ratioMedian <= s1.ci95High);

  const stats = summarizeSamples(ref);
  assert.equal(stats.count, 6);
  assert.ok(stats.medianMs >= 9.95 && stats.medianMs <= 10.05);
  assert.ok(stats.p99Ms >= stats.p95Ms && stats.p99Ms < stats.maxMs);
});

test('Paired benchmark harness rejects incomplete rounds, missing durations and invalid warmups', async () => {
  for (const [a, b] of [[[], []], [[1], [1, 2]], [[null], [1]], [[1], [0]], [[-1], [1]], [[1], [NaN]], [[Infinity], [1]]]) {
    assert.throws(() => computePairedSpeedup(a, b), RangeError);
  }
  for (const opts of [{warmupRounds: 0}, {measuredRounds: 1.5}, {framesPerRound: -1}]) {
    await assert.rejects(runPairedHardwareBenchmarks({workloads: [], ...opts}), /positive warmup/);
  }
});

test('Paired benchmark harness retains invalid cells without emitting partial ratios', async () => {
  // Exercise the CDP result boundary with fixed samples. No GPU timing here.
  const report = await runPairedHardwareBenchmarks({
    measuredRounds: 2,
    workloads: [[1, 2], [1], [1, null], [1, 0], [1, '2']].map((candRoundMs, i) => ({
      name: `sample-validation-${i}`, payload: {candRoundMs},
      script: 'async (_, p) => ({verifiedParity: true, refRoundMs: [2, 3], candRoundMs: p.candRoundMs})',
    })),
  });
  assert.equal(report.summary.totalCells, 5);
  assert.equal(report.summary.failedCells, 4);
  assert.equal(report.summary.hardwareSpeedupClaimPermitted, false);
  assert.deepEqual(report.cells[0].candRoundMs, [1, 2]);
  for (const cell of report.cells.slice(1)) {
    assert.equal(cell.status, 'failed');
    assert.equal(cell.pairedSpeedup, undefined);
  }
});

test('Paired real-hardware Apple Metal-3 benchmark runs H7 & H2 workloads with 2-credit pacing and keeps failed cells in denominator', async () => {
  const report = await runPairedHardwareBenchmarks({
    workloads: [
      createH7SkinMorphBenchmarkWorkload(4096),
      createH2MarchingCubesBenchmarkWorkload(20),
    ],
    visualPreset: 'parity',
    warmupRounds: 1,
    measuredRounds: 6,
    framesPerRound: 12,
  });

  assert.equal(report.schema, 'f3d-paired-hardware-benchmark-v1');
  assert.equal(report.machine.visualPreset, 'parity');
  assert.equal(report.machine.isParity, true);
  assert.equal(report.summary.totalCells, 2);
  assert.equal(report.summary.passedCells, 2, JSON.stringify(report.cells, null, 2));
  assert.equal(report.summary.failedCells, 0);
  assert.equal(report.summary.allCellsPassed, true);

  for (const cell of report.cells) {
    assert.equal(cell.status, 'ok');
    assert.equal(cell.verifiedParity, true);
    assert.ok(cell.referenceMsPerFrame.medianMs > 0);
    assert.ok(cell.candidateMsPerFrame.medianMs > 0);
    assert.ok(cell.pairedSpeedup.ci95Low > 0 && cell.pairedSpeedup.ci95High >= cell.pairedSpeedup.ci95Low);
  }

  // Verify failed-cell honesty: a deliberate failing workload MUST remain in totalCells & block aggregate claim
  const failReport = await runPairedHardwareBenchmarks({
    workloads: [
      {
        name: 'deliberate-failing-cell',
        referenceLabel: 'ref',
        candidateLabel: 'cand',
        payload: {},
        script: `async () => { throw new Error('deliberate candidate failure'); }`,
      },
    ],
    visualPreset: 'parity',
    warmupRounds: 1,
    measuredRounds: 2,
    framesPerRound: 2,
  });
  assert.equal(failReport.summary.totalCells, 1);
  assert.equal(failReport.summary.failedCells, 1);
  assert.equal(failReport.summary.allCellsPassed, false);
  assert.equal(failReport.summary.hardwareSpeedupClaimPermitted, false);
});
