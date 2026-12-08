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
| `serde_json` | `=1.0.157` (`default-features = false`, `features = ["alloc"]`; `Cargo.lock` checksum `debc07d7854b58dfc9e9b75c1ed833dbc8fa7e5a1458fc0c7e33d217567eb9cc`) | JSON format serialization for capability dumps and reports | PASS (RCH `ts1`: 110/110 tests across `f3d-core`, `f3d-shader`, `f3d-compiler`, `f3d-conformance`, `f3d-cli`) | PASS (RCH `ovh-a` release wasm32 build of `f3d-runtime`) | Admitted for offline metadata only; not in hot frame loop |
| `asupersync` | Published crates.io `=0.7.0` (`default-features = false`, `wasm-browser-minimal` under `browser`; `Cargo.lock` checksum `dd9be531765145b804069bc42322f736ef5b03e73717f0ff139110126eca7bf2`; evolved from sibling `/Users/jemanuel/dp/asupersync` `5008e16fb` browser-host commits) | Structured concurrency regions, cooperative task polling, timer wakeups, explicit cancellation, `BrowserHostServices`, `BrowserWorkerPump` | PASS (RCH `ts1`: `f3d-runtime` 266/266 tests PASS) | PASS (RCH `ovh-a`: stripped release `cargo build -j 2 -p f3d-runtime --features browser --target wasm32-unknown-unknown --release` with `opt-level=s`, `debug=0`, `strip=symbols`, `codegen-units=16`, exit 0; bound with `wasm-bindgen 0.2.128` into `out/browser-probe/f3d_runtime_bg.wasm`: `1,764,052` B raw / `594,364` B gzip, sha256 `3299dd233fe416afe20987b88a21c7ac3c4900f8944ba2a861c75066cb8c1c23`) | Single-instance Wasm runtime linking published `asupersync = "=0.7.0"`. Live Chrome E2E re-verified on `0.7.0` (all 12 probes + negative `generation-check`, Rust per-turn max `4 <= 4`, starvation 3 rounds `max_pump_ms=2.15 <= 4`, `max_cancel_latency_ms=0.35 <= 8`): `evidence/02.2/2026-12-08T03-18-06.176Z-82073`, `evidence/02.3/2026-12-08T03-18-10.792Z-82741`, `evidence/02.5/2026-12-08T03-18-11.802Z-82025`, plus `rust_core_bridge.test.mjs` live Metal-3 Red-A/Blue-B PASS. **Live Safari 27.0.1 (`WebKit/605.1.15`) E2E re-verified on `0.7.0`** (`execution` 12/12 `max=4 <= 4`, `cancellation` 6/6 + negative `generation-check`, `starvation` 3/3 rounds `max_pump_ms=2.15 <= 4`, `max_cancel_latency_ms=0.35 <= 8`): `evidence/02.2/2026-12-08T04-27-10.421Z-40738`, `evidence/02.3/2026-12-08T04-27-36.486Z-46227`, `evidence/02.5/2026-12-08T04-27-37.366Z-40636` (physical iPhone 17 Pro Max run remains open). **Foundation Budget (Bead 58j.4)**: 1,409 lines consumed (1,409 ins, 107 del, 1,302 net across 9 commits; or 1,416 ins / 1,305 net with fetch abort `cc5547ee8`) vs 10,000 allocation (8,591 headroom, 14.1% consumed). Note: transitive `curve25519-dalek 4.1.3` (`RUSTSEC-2026-0620`, AVX-512 backend) remains pending upstream `asupersync` bump to `>=5.1.0` (inapplicable to `wasm32`/`aarch64`). |
| `wasm-bindgen` | `=0.2.128` (checksum `aecb87a33d3b0c5e3b7aa46336eaf486cffafbd281b195e4c8b80d50df2351bf`; aligned with local `wasm-bindgen 0.2.128` CLI; `0.2.130` held pending CLI upgrade) | External browser boundary, JS exception handling, Wasm export plumbing | N/A (wasm32 browser feature) | PASS on `ovh-a` release wasm32 + `wasm-bindgen 0.2.128` bind + live Chrome probes | Direct optional dependency of `crates/f3d-runtime` under `browser` feature. |
| `js-sys` | `=0.3.105` (checksum `ce57d20d1ea864ce2ac172ab472d409214f4fd359f0b2a2775abdf522e2af99e`; `0.3.107` held with `wasm-bindgen 0.2.128`) | Direct JavaScript global object bindings (`Function`, `Uint8Array`, `Promise`) | N/A (wasm32 browser feature) | PASS on `ovh-a` release wasm32 + live Chrome probes | Direct optional dependency of `crates/f3d-runtime` under `browser` feature. |
| `web-sys` | `=0.3.105` (checksum `9fbddc4a036f00ec4f18c83445bd3115cb306a91da554919a099d9222fe4a7f8`; features: `AbortController`, `AbortSignal`, `ReadableStream`, `ReadableStreamDefaultReader`, `RequestInit`, `Response`, `Window`) | WebGPU context, canvas acquisition, DOM event listener bindings | N/A (wasm32 browser feature) | PASS on `ovh-a` release wasm32 + live Chrome probes (incl. `fetch-abort`) | Direct optional dependency of `crates/f3d-runtime` under `browser` feature. |
| `wasm-bindgen-futures` | `=0.4.78` (checksum `6ef4c5d3d2cdf5c54f4231181768f5510842e350db025faf1f7163b1030ed928`; `0.4.80` held with `wasm-bindgen 0.2.128`) | Bridge between Rust futures and JavaScript promises | N/A (wasm32 browser feature) | PASS on `ovh-a` release wasm32 + live Chrome probes | Direct optional dependency of `crates/f3d-runtime` under `browser` feature. |
| `naga` | Pinned in workspace `Cargo.toml` / `Cargo.lock`: `=31.0.1` (MIT OR Apache-2.0, `rust-version 1.87`, checksum `17ba9a16a6cd50901d4f029de1ad351bd014bcc23d883c66f1911b0f27b7f508`, `default-features = false`, `features = ["glsl-in", "wgsl-out"]`); gated behind optional `f3d-shader/naga-glsl` (build-time default in `f3d-cli`; optional `f3d-runtime/runtime-shader-naga` OFF by default; **0 bytes** in default `f3d-runtime --features browser`) | `front::glsl::{Frontend, Options}`, `valid::{Validator, ValidationFlags, Capabilities}`, `back::wgsl::{write_string, WriterFlags}` (`crates/f3d-shader/src/naga_bridge.rs`) | PASS (RCH `vmi1153651`, 50.6s: `f3d-shader --features naga-glsl` 5/5 PASS; `f3d-cli` 5/5 PASS) | PASS (RCH `hz4`: stripped release `wasm32-unknown-unknown` with `browser,runtime-shader-naga`, 144 crates, `wasm-bindgen 0.2.128`: `2,685,503` B raw / `904,435` B gzip-9, delta **`+921,451` B raw (`+899.9 KiB`) / `+313,786` B gzip-9 (`+306.4 KiB`)** over `1,764,052` B baseline; sha256 `e4d613e5e58a78e5daa4ebe983572188e5a9bc139c2c4158514eeccee7ace159`) | **Admitted (build-time default; optional runtime-only when dynamic shaders reachable).** Full Plan §13.3 record: `evidence/15a.5/naga_admission_record.json`; tree: `evidence/15a.5/naga_31_0_1_tree.txt` (16 direct deps, 24 unique runtime crates incl. `naga`, 8 proc-macro/build crates = 32 total; **0** forbidden deps, **0** C/C++ FFI, `#![forbid(unsafe_code)]` in first-party wrapper; standard transitive Rust unsafe in crates like `bytemuck`/`zerocopy`/`hashbrown`/`once_cell` disclosed). Live browser E2E (`tests/e2e/shaders/naga_wasm_probe.mjs`): **Chrome 158** `init_ms=3.4`, `translate_vert_plus_frag_ms=8.3`, `invalid_rejected=true` (`evidence/15a.5/naga_wasm_chrome.json`); **Safari 27.0.1** `init_ms=9`, `translate_vert_plus_frag_ms=10`, `invalid_rejected=true` (`evidence/15a.5/naga_wasm_safari.json`). |
| Rollup / Acorn | `rollup@4.70.0`, `acorn@8.19.0`, `acorn-walk@8.3.5`, `magic-string@1.4.5` pinned via `tools/package-lock.json` | Parsing Three.js r186 ESM/CJS source, AST extraction, island analysis | Node.js host (`npm audit --omit=dev`: 0 vulnerabilities; `test_toolchain_pin.mjs` PASS) | N/A (Build-time JS) | Managed under `tools/` package; never bundled in deployed Wasm |
| `@rollup/plugin-commonjs` | Exact `29.1.0`, with its dependency closure locked in `tools/package-lock.json` | Browser build-time CommonJS normalization through the existing Rollup resolver; strict lazy require wrappers and source mappings | `commonjs_modules.test.mjs` 25/25 PASS (`TMPDIR=/private/tmp`); `npm audit --omit=dev`: 0 vulnerabilities | N/A (Build-time JS) | Compiler-only dependency; no new application interpreter. Inherited failed-initialization retry and Node-loader limits are documented in `tools/ingest/PACKED_MODULES.md`; opaque CommonJS source cannot authorize renderer substitution. |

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
