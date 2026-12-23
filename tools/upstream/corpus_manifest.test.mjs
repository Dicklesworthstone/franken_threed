import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildFidelityToml, buildHeadlineToml } from './corpus_manifest.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

test('benchmarks/headline.toml matches deterministic generator and has equal weights summing to 1.0', () => {
  const generated = buildHeadlineToml(REPO_ROOT);
  const onDisk = fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/headline.toml'), 'utf8');
  assert.equal(onDisk, generated, 'headline.toml must be reproducible byte-for-byte');
  assert.equal(buildHeadlineToml(REPO_ROOT), generated);
  assert.match(generated, /^protocol = "benchmarks\/protocol-v1\.json"$/m);
  assert.match(onDisk, /^version = 1$/m);
  assert.match(onDisk, /^upstream_source_commit = "148ef33ecb6d2502ff796d4554abd1549c95d519"$/m);
  assert.match(onDisk, /^required_visual_preset = "parity"$/m);

  const ids = [...onDisk.matchAll(/^id = "(H[1-8])"$/gm)].map((m) => m[1]);
  assert.deepEqual(ids, ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8']);

  const weights = [...onDisk.matchAll(/^weight = ([0-9.]+)$/gm)].map((m) => Number(m[1]));
  assert.equal(weights.length, 8);
  assert.ok(weights.every(weight => weight === 1 / 8));
  const sum = weights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-12, `weights sum must be 1.0, got ${sum}`);
  assert.ok(onDisk.includes('uses_location_reload = true'), 'H1 reload branch must be recorded');
  assert.ok(onDisk.includes('"c969d0b5ca1e0aa57eed7f0a5fee7b1d01378a1c"'), 'H2 pinned git blob sha1 must match');
});

test('benchmarks/fidelity.toml matches generator and includes both authored controls', () => {
  const generated = buildFidelityToml(REPO_ROOT);
  const onDisk = fs.readFileSync(path.join(REPO_ROOT, 'benchmarks/fidelity.toml'), 'utf8');
  assert.equal(onDisk, generated, 'fidelity.toml must be reproducible byte-for-byte');
  assert.equal(buildFidelityToml(REPO_ROOT), generated);
  assert.equal((generated.match(/^category = "fidelity"$/gm) ?? []).length, 9);
  assert.match(generated, /^entry = "benchmarks\/controls\/negative_fullscreen_shader\.html"$/m);
  assert.match(generated, /^entry = "benchmarks\/controls\/startup_small_scene\.html"$/m);
  assert.match(onDisk, /^version = 1$/m);
  assert.ok(onDisk.includes('id = "C1"') && onDisk.includes('category = "control-negative"'));
  assert.ok(onDisk.includes('id = "C2"') && onDisk.includes('category = "control-startup"'));
  assert.ok(onDisk.includes('webgpu_vxgi_sponza'));
});
