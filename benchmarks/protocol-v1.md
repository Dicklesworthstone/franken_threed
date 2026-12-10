# FrankenThreeD Performance Protocol v1 (Frozen)

- **Version:** `1.0.0` (machine-readable source of truth: [`benchmarks/protocol-v1.json`](protocol-v1.json))
- **Bead:** `f3d-03-reference-profiles-and-bridge-tmt.6`
- **Authority:** Plan §14.6, §15.6, §16.4, §16.5, §16.6, §17.4
- **Upstream Anchor:** Three.js **r186** (`148ef33ecb6d2502ff796d4554abd1549c95d519`)
- **Immutability Rule:** Any change to throughput rules, weights, tolerances, or sampling creates `protocol-v2` while retaining all `protocol-v1` results. Deployed-byte and peak-memory budgets per artifact class are added once compiled artifacts exist (`10.2`) as `protocol-v1.1` before any scored run (`11.4`). **`f3d bench analyze --protocol` refuses any scored batch while required budgets are unset (`null`).**

---

## 1. Scored Gates (§16.6 Complete Mapping)

1. **Equivalence first:** Visual, state, and control equivalence against pinned `R0` must pass before throughput is scored. Only `--visual-preset parity` is eligible (`studio`/`cinematic` are strictly excluded from parity claims).
2. **Eligibility & denominator integrity:** Every reference-valid headline cell (`H1`–`H8`, including `H7` and `H8`) is mandatory. Crashes, timeouts, unsupported paths, or fidelity failures remain in the denominator as `FAILED_CELL` and fail the stratum gate.
3. **Cell floor:** Paired block-median completed-frame throughput ratio `>= 2.0×` in every required cell.
4. **Stratum geometric mean:** Equal-weight (`0.125` each) log-space geometric mean `>= 3.0×` on each primary stratum (`ios-iphone-17-pro-max-safari`, `macos-apple-m5-ultra-safari`, `macos-apple-m5-ultra-chrome`, `windows-nvidia-discrete-chrome`, `windows-amd-discrete-chrome`).
5. **95% paired confidence lower bounds:** Block-level percentile bootstrap (`4,000` resamples, deterministic seed `0x4633_445f_5354_4154`) lower bound `>= 2.0×` per required cell and `> 2.0×` for stratum geometric mean.
6. **Control regression ceiling:** Valid controls (`C1`, `C2`) must sustain `<= 5%` (`0.05`) throughput regression with zero quality reduction. A control failing fidelity is a failure, not a 5%-budget case.
7. **Tail & responsiveness budgets:** Frozen per stratum in `protocol-v1.json`:
   - iPhone 17 Pro Max Safari: `p95 <= 16.67 ms`, `p99 <= 22.0 ms`, missed deadlines `<= 1.0%`, input-to-frame `p95 <= 33.34 ms`.
   - Desktop/Laptop strata (M5 Ultra Safari/Chrome, Windows NVIDIA/AMD Chrome): `p95 <= 12.0 ms`, `p99 <= 16.67 ms`, missed deadlines `<= 0.5%`, input-to-frame `p95 <= 25.0 ms`.
8. **Startup budgets (derived from 01.6/03.3/03.4 reference measurements):**
   - Small closed scene (`C2`): cold `<= 1,200 ms`, warm `<= 450 ms`, ratio `<= 1.15×` reference.
   - Headline applications (`H1`–`H8`): cold `<= 4,500 ms`, warm `<= 1,800 ms`, ratio `<= 1.25×` reference.
9. **Artifact deployed-byte & peak-memory budgets (`protocol-v1.1` addendum):** Set from actual compiled artifacts in `10.2` across three classes (`small_closed_scene`, `headline_artifact`, `runtime_extensible_app`) and frozen before `11.4`. Bounded caches and zero OOM are mandatory. An unset budget leaves the gate incomplete and causes `f3d bench` to refuse scored batches.
10. **Sustained thermal discipline:** `1,200 s` (20-minute) sustained session with `600 s` (10-minute) paired cooldown/recovery, recorded power/charging policy, initial vs final `300 s` steady segment reported separately. Phone cell floors must hold in the final steady segment. Energy per frame is reported only when a hardware instrument supports it.
11. **Standalone, backend ownership, functional closure, and size ceiling:** Portable single-file HTML passes independently where closed; scored GPU work executes on the new FrankenThreeD WebGPU backend (never an exact-backend fallback); full Three.js r186 functional closure is tracked independently; first-party Rust + charged Asupersync lines stay `<= 245,000`.

---

## 2. Pairing, Stopping, Retest, and Infrastructure-Failure Rules

- **Pairing:** `8` alternating paired blocks per cell (`ref-first`, `cand-first`, ...), `60` warmup frames discarded, `240` measured completed logical frames per half-block, `max_in_flight = 2` on the uncapped offscreen completion-ack lane (`03.2`).
- **Stopping rule:** Fixed sample size (`8` paired blocks). No peeking, no optional stopping, no cherry-picking of fast trials.
- **Infrastructure failures:** Only `webgpu-device-lost`, `webgpu-async-validation-error`, `rejected-queue-completion-ack`, `fallback-software-adapter-detected`, or `reserved-device-lock-violation-or-host-contention` invalidate a hardware session. Every invalidated session is **retained on disk with its reason** and rerun as a **complete pair**. An unfavorable valid run is **never** an infrastructure failure.

---

## 3. Preregistered Visual & State Equivalence Tolerances

- Preserves upstream Three.js E2E thresholds without loosening:
  - Same-backend: per-channel tolerance `<= 4 / 255`, fraction of pixels over tolerance `<= 0.001` (`0.1%`).
  - Cross-backend (WebGL2 reference vs WebGPU candidate): per-channel tolerance `<= 8 / 255`, fraction over tolerance `<= 0.001` (`0.1%`).
- Baseline repeatability anchor: `evidence/03.3/reference_calibration_chrome.json` (`H2`/`H7` `0 / 307,200`, `H1` `8 / 307,200 = 0.0026%`).
- Golden images are never regenerated from the candidate.
