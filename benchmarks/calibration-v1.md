# FrankenThreeD Reference Calibration Protocol v1

Authority: Plan §15.3–§15.6, §16.6; Bead `f3d-03-reference-profiles-and-bridge-tmt.3`.
Inherits / aligns with `benchmarks/headline.toml` (v1), `benchmarks/fidelity.toml` (v1), and `f3d bench analyze` (`crates/f3d-conformance/src/bench_stats.rs`).

## Reference Tiers

- **R0**: Exact pinned upstream Three.js r186 example (SHA1 verified against `benchmarks/headline.toml`) driven by the deterministic harness under `--visual-preset parity`.
- **R1**: Bounded Three.js optimization strictly obeying `benchmarks/r1-recipe-v1.md`, verified equivalent to R0 on pixels, controls, and declared observation invariants.
- **R2**: Equivalent current Three.js r186 `WebGPURenderer` migration preserving all materials, controls, and logical behavior — or an explicitly recorded `missing-reference` with technical justification (never invented).

## Calibration Run Design

1. **Equivalence gate first:** Every R1/R2 variant MUST pass pixel equivalence against R0 at deterministic checkpoints under the frozen `benchmarks/fidelity.toml` tolerances (`channelTol <= 4`, fraction over tol `<= 0.10%` or documented strict tolerance) AND preserve all GUI controls and observation invariants. Ineligible variants are archived (never deleted) and excluded from selection.
2. **Paired alternating blocks:** Run `B = 5` paired blocks (`AB` / `BA` alternating order), each with `16` warmup frames + `60` measured frames under the fair 2-credit uncapped offscreen completion lane (`tests/e2e/webgpu_renderer/completion_lane.mjs`).
3. **Statistical analysis:** Compute median throughput and paired 95% block-bootstrap confidence intervals via `f3d bench analyze` (`crates/f3d-conformance/src/bench_stats.rs`).
4. **Selection rule (frozen before execution):**
   - Select the eligible configuration (`R0`, `R1`, or `R2`) with the **highest median throughput whose 95% CI does not overlap** the runner-up's 95% CI (or ratio CI strictly `> 1.0` over `R0`).
   - Otherwise, tie-break to the **simpler configuration** (`R0` over `R1`, `R1` over `R2`).
5. **Contention honesty rule:** Calibration runs on a contended host are archived with `scored_eligible: false` and `provisional_contended: true` in `benchmarks/references/selection-v1.json`; uncontended re-calibration is required on each reserved physical stratum before scored Kill Gate 3 runs.
6. **Immutability:** No configuration or failed equivalence diff is ever deleted after calibration; every evaluated variant is published in `evidence/03.3/` and `benchmarks/references/selection-v1.json`.
