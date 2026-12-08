# DEPENDENCY_ADMISSION.md - Candidate Dependency Allowlist & Admission Records

> Candidate dependency admission ledger for FrankenThreeD per AGENTS.md "Dependency Policy" and Plan §13.4.
>
> Invariant: Forbidden in the execution core: Bevy, a general `wgpu` stack, a new generic ECS framework,
> **Tokio**, a mandatory Rayon pool, native C/C++ FFI, BLAS, or a Python interpreter.
> Every candidate dependency must have a verified, unembellished record below.

---

## 1. Candidate Dependencies Status Table

| Crate | Candidate Pinned Version / Commit | Used API (Planned) | Native Compile Result | wasm32 Compile Result | Status / Verification Notes |
|---|---|---|---|---|---|
| `serde` | `=1.0.229` (`default-features = false`, `features = ["alloc", "derive"]`) | Serialization/deserialization for manifests and reports | PASS (remote check on `hz4` via RCH) | PASS (remote check on `hz4` at 2026-09-09T22:31:52Z via RCH, exit 0, `RCH_REQUIRE_REMOTE=1`) | Candidate admitted for offline metadata only; not in hot frame loop |
| `serde_json` | `=1.0.151` (`default-features = false`, `features = ["alloc"]`) | JSON format serialization for capability dumps and reports | PASS (remote check on `hz4` via RCH) | PASS (remote check on `hz4` at 2026-09-09T22:31:52Z via RCH, exit 0, `RCH_REQUIRE_REMOTE=1`) | Candidate admitted for offline metadata only; not in hot frame loop |
| `asupersync` | Published crates.io `=0.5.0` (`default-features = false`, `wasm-browser-minimal` under `browser`; `Cargo.lock` checksum `f34b1a19ffd6b74570339a156912436335bb09c594c675c62ea164b19a1f2511`; evolved from sibling `/Users/jemanuel/dp/asupersync` `5008e16fb` browser-host commits) | Structured concurrency regions, cooperative task polling, timer wakeups, explicit cancellation, `BrowserHostServices`, `BrowserWorkerPump` | PASS (RCH `ts1`: `f3d-runtime` 158/158 tests PASS) | PASS (RCH `ovh-a`: `cargo build -p f3d-runtime --features browser --target wasm32-unknown-unknown`, exit 0, bound with `wasm-bindgen 0.2.126` into `out/browser-probe/`) | Single-instance Wasm runtime linking published `asupersync = "=0.5.0"`. Live browser E2E (`58j.2` + `58j.3`, all 11 probes + non-vacuous negative generation check, Rust per-pump-turn max = `4 <= 4`, server-observed fetch abort disconnect): Chrome `evidence/02.2/2026-12-08T00-02-04.865Z-33790` + `evidence/02.3/2026-12-08T00-02-09.973Z-33770`; Safari `evidence/02.2/2026-12-08T00-02-16.991Z-39240` + `evidence/02.3/2026-12-08T00-02-41.980Z-39204` (M5 MacBook; physical iPhone 17 Pro Max run remains separate hardware scope). **Foundation Budget (Bead 58j.4)**: 1,409 lines consumed (1,409 ins, 107 del, 1,302 net across 9 commits; or 1,416 ins / 1,305 net with fetch abort `cc5547ee8`) vs 10,000 allocation (8,591 headroom, 14.1% consumed; within budget, no viability note required). |
| `wasm-bindgen` | `=0.2.126` (direct optional dependency in `crates/f3d-runtime` under `browser` feature) | External browser boundary, JS exception handling, Wasm export plumbing | N/A (wasm32 browser feature) | PASS on hz2 via strict RCH (RCH_REQUIRE_REMOTE=1), log rch_f3d_runtime_wasm_build13.log at 09:27:17Z exit 0 | Direct optional dependency of crates/f3d-runtime under browser feature with exact pin =0.2.126. wasm32 compile verified. |
| `js-sys` | `=0.3.103` (direct optional dependency in `crates/f3d-runtime` under `browser` feature) | Direct JavaScript global object bindings (`Function`, `Uint8Array`, `Promise`) | N/A (wasm32 browser feature) | PASS on hz2 via strict RCH (RCH_REQUIRE_REMOTE=1), log rch_f3d_runtime_wasm_build13.log at 09:27:17Z exit 0 | Direct optional dependency of crates/f3d-runtime under browser feature with exact pin =0.3.103. wasm32 compile verified. |
| `web-sys` | `=0.3.103` (direct optional dependency in `crates/f3d-runtime` under `browser` feature; features: `AbortController`, `AbortSignal`, `ReadableStream`, `ReadableStreamDefaultReader`, `RequestInit`, `Response`, `Window`) | WebGPU context, canvas acquisition, DOM event listener bindings | N/A (wasm32 browser feature) | Compiled on hz2 in build14 at 09:45Z (Compiling web-sys v0.3.103), consumer verification pending | Direct optional dependency of crates/f3d-runtime under browser feature with exact pin =0.3.103 and listed features. Compiled on wasm32; consumer verification pending (build failed later in f3d-runtime). |
| `wasm-bindgen-futures` | `=0.4.76` (direct optional dependency in `crates/f3d-runtime` under `browser` feature) | Bridge between Rust futures and JavaScript promises | N/A (wasm32 browser feature) | Compiled on hz2 in build14 at 09:45Z (Compiling wasm-bindgen-futures v0.4.76), consumer verification pending | Direct optional dependency of crates/f3d-runtime under browser feature with exact pin =0.4.76. Compiled on wasm32; consumer verification pending (build failed later in f3d-runtime). |
| `naga` | None claimed (absent from asupersync lockfile; version deferred to F3D-15) | WGSL validation, AST inspection, shader translation | Not run | Not run | Unmeasured; build-time dependency for shader translation pipeline (Plan §9.4); deferred to F3D-15 |
| Rollup / Acorn | Pinned via `tools/package-lock.json` | Parsing Three.js r186 ESM/CJS source, AST extraction, island analysis | Node.js host | N/A (Build-time JS) | Unmeasured; managed under `tools/` package; never bundled in deployed Wasm |
| `@rollup/plugin-commonjs` | Exact `29.0.3`, with its dependency closure locked in `tools/package-lock.json` | Browser build-time CommonJS normalization through the existing Rollup resolver; strict lazy require wrappers and source mappings | Focused nested/cyclic/lazy/singleton execution fixtures; `npm audit --omit=dev` reports zero vulnerabilities at admission | N/A (Build-time JS) | Compiler-only dependency; no new application interpreter. Inherited failed-initialization retry and Node-loader limits are documented in `tools/ingest/PACKED_MODULES.md`; opaque CommonJS source cannot authorize renderer substitution. |

---

## 2. Dependency Admission & Audit Protocol

1. **No Faked or Fabricated Evidence**:
   - Compile results are recorded only after an actual verified build run on the target architecture.
   - Binary sizes (KiB) and memory allocation costs must be measured from real artifacts, never guessed or asserted without profiler output.
   - Only crates confirmed to exist in the upstream repository may be listed (no speculative sub-crates).
2. **Target Requirements**:
   - All runtime execution crates must compile cleanly on `wasm32-unknown-unknown` under the pinned dated nightly toolchain.
   - Pure safe Rust (`#![forbid(unsafe_code)]`) is mandatory for first-party semantic, numerical, compiler, scene, and resource crates.
   - The browser-binding layer (`wasm-bindgen`/`web-sys`) is a named external boundary strictly isolated to runtime host adapters.
3. **Asupersync Foundation Constraint & Budget Allocation (Bead 58j.4)**:
   - Asupersync is the sole async foundation. Two independently instantiated Asupersync versions or forked runtimes are forbidden.
   - Pinned sibling revision: `/Users/jemanuel/dp/asupersync` at `5008e16fb` (evolved from initial workspace baseline `4232e302bfd971ffe4875dc44e29a31c32d7fa39`).
   - **Charged Foundation Allocation**: 10,000 lines budgeted for upstream browser-host completion and tests (Plan §11.2, §13.3, §17.1; AGENTS.md).
   - **Lines Consumed**: **1,409 lines** (insertions) / **1,302 net lines** (1,409 ins, 107 del, 1,516 total touched) across 9 browser-host commits; or **1,416 lines** (1,305 net lines; 1,416 ins, 111 del, 1,527 touched) including browser fetch abort controller commit `cc5547ee8`.
   - **Budget Status**: **WITHIN ALLOCATION** (1,409 / 10,000 = 14.1% consumed; 8,591 lines headroom remaining). Well below the 10,000-line ceiling; no viability note or reserve draw required.
   - **Accounting Method**: Computed via `git diff --stat` (and `git show --shortstat`) of the project-authored browser host commits in `/Users/jemanuel/dp/asupersync`.
   - **Commit Set (Sibling Repo `/Users/jemanuel/dp/asupersync`)**:
     1. `fff4532f9` (`feat(runtime): drive wasm RuntimeBuilder from a browser microtask pump`): +711, -9 (720 touched) — BrowserHostServices, BrowserWorkerPump, threadless single-worker pump step.
     2. `5e3472316` (`test(wasm): resolve a threadless RuntimeBuilder local future`): +27, -0 (27 touched) — threadless RuntimeBuilder local future integration test.
     3. `3ff2e5b74` (`feat(time): wasm monotonic Instant for epoch and sleep`): +81, -18 (99 touched) — wasm monotonic Instant without std::time, epoch tracker and sleep nanos.
     4. `fe4b4edcc` (`feat(runtime): drain spawn admissions on the browser microtask pump`): +222, -36 (258 touched) — pump turns, ThreeLaneWorker drain spawn/local admissions & region commands.
     5. `096f5a433` (`feat(obs): drive scheduler oracles from portable Instant`): +258, -29 (287 touched) — scheduler oracles timing samples on portable Instant.
     6. `e8eb45baf` (`chore(wasm): allow dead_code on cfg-gated reactor TCP fields`): +3, -0 (3 touched) — unsupported-host / cfg-gated reactor TCP fields on wasm32.
     7. `869483616` (`test(wasm): resolve a self-waking local future across pump burst yields`): +76, -2 (78 touched) — self-waking local future across pump burst yields.
     8. `adf51cd95` (`style: rustfmt reflows left by the wasm microtask-pump merge (5008e16fb)`): +27, -13 (40 touched) — formatting reflows across touched wasm/reactor files.
     9. `80480c8db` (`test(runtime): give the scheduler waker fixtures the coordinator field fe4b4edcc added`): +4, -0 (4 touched) — scheduler waker fixtures coordinator field repair.
     *(Optional precursor: `cc5547ee8` `fix(browser): abort released in-flight fetch controllers and remove redundant cfg in multipart`: +7, -4 [11 touched]).*

---

## 3. Strictly Forbidden Components

The following components are unconditionally forbidden from the execution core:
- **Tokio**: Incompatible with single-threaded browser cooperative execution; pulls in native thread pool.
- **Rayon**: Mandates native OS threads; cannot run in standard browser Wasm without shared-memory workers.
- **Bevy / Generic ECS Frameworks**: Unnecessary architectural abstraction violating the thin specializer contract.
- **Native Metal / Vulkan / D3D Direct FFI**: Bypasses WebGPU standard; breaks browser portability.
- **BLAS / LAPACK Native Libraries**: Breaks Wasm target compatibility.
- **Python Interpreter / Native Embeddings**: Not permitted in compiler or execution path.
