# UPGRADE_LOG.md — Dependency Updates (2026-12-08)

Executed one dependency at a time under strict pin discipline (`tools/package.json` + `Cargo.toml` / `crates/f3d-runtime/Cargo.toml`). The pinned Three.js compatibility oracle (**r186**, commit `148ef33ecb6d2502ff796d4554abd1549c95d519`) was intentionally **not** upgraded.

## Updated Dependencies

### Node Ingestion Toolchain (`tools/package.json`)

| Package | Old | New | Verification | Notes |
| --- | --- | --- | --- | --- |
| `acorn-walk` | `8.3.4` | `8.3.5` | `test_toolchain_pin`, `ast_routing`, `numeric_kernel` (**61/61 PASS**) | Updated sha512 in `tools/test_toolchain_pin.mjs` and `tools/INGESTION_TOOLCHAIN.md`. |
| `acorn` | `8.14.0` | `8.19.0` | `test_toolchain_pin`, `ast_routing`, `numeric_kernel`, `renderer_module_ownership` (**85/85 PASS**) | Updated sha512 pin. |
| `rollup` | `4.63.1` | `4.70.0` | `test_toolchain_pin`, `bundler`, `numeric_rollup` (**12/12 PASS**) | Updated sha512 pin. |
| `@rollup/plugin-commonjs` | `29.0.3` | `29.1.0` | `commonjs_modules`, `test_toolchain_pin` (**26/26 PASS**, `TMPDIR=/private/tmp`) | Keeps nested `magic-string@^0.30.3`. |
| `magic-string` | `0.30.21` | `1.4.5` | `numeric_sourcemaps`, `commonjs_modules`, `bundler`, `test_toolchain_pin` (**43/43 PASS**, `TMPDIR=/private/tmp`) | Major bump 0.30→1.x: API compatible, stricter range checks, ESM-first. |

- `npm outdated --prefix tools`: **0 outdated**.
- `npm audit --omit=dev --prefix tools`: **0 vulnerabilities** (`info: 0, low: 0, moderate: 0, high: 0, critical: 0`).

### Rust Workspace (`Cargo.toml`, `crates/f3d-runtime/Cargo.toml`, `Cargo.lock`)

| Crate | Old | New | Checksum (`Cargo.lock`) | Verification | Notes |
| --- | --- | --- | --- | --- | --- |
| `serde_json` | `=1.0.151` | `=1.0.157` | `debc07d7854b58dfc9e9b75c1ed833dbc8fa7e5a1458fc0c7e33d217567eb9cc` | RCH `ts1`: **110/110 PASS** (`f3d-core`, `f3d-shader`, `f3d-compiler`, `f3d-conformance`, `f3d-cli`) | Offline metadata only. |
| `asupersync` | `=0.5.0` | `=0.7.0` | `dd9be531765145b804069bc42322f736ef5b03e73717f0ff139110126eca7bf2` | RCH `ts1`: **266/266 PASS** (`f3d-runtime` native); RCH `ovh-a` release wasm32 exit 0; live Chrome `execution`/`cancellation`/`starvation` + `rust_core_bridge.test.mjs` PASS | Brings masked-poll self-wake fix under cancellation, browser-core region cleanup, and security updates. Safari re-run on `0.7.0` pending. |
| `wasm-bindgen` | `=0.2.126` | `=0.2.128` | `aecb87a33d3b0c5e3b7aa46336eaf486cffafbd281b195e4c8b80d50df2351bf` | RCH `ovh-a` release wasm32 + `wasm-bindgen 0.2.128` bind + live Chrome probes PASS | Aligned to installed `wasm-bindgen 0.2.128` CLI. |
| `js-sys` | `=0.3.103` | `=0.3.105` | `ce57d20d1ea864ce2ac172ab472d409214f4fd359f0b2a2775abdf522e2af99e` | Same | Matched to `wasm-bindgen 0.2.128`. |
| `web-sys` | `=0.3.103` | `=0.3.105` | `9fbddc4a036f00ec4f18c83445bd3115cb306a91da554919a099d9222fe4a7f8` | Same (incl. live `fetch-abort` probe) | Matched to `wasm-bindgen 0.2.128`. |
| `wasm-bindgen-futures` | `=0.4.76` | `=0.4.78` | `6ef4c5d3d2cdf5c54f4231181768f5510842e350db025faf1f7163b1030ed928` | Same | Matched to `wasm-bindgen 0.2.128`. |
| `ctutils` (transitive) | `0.4.2` | `0.4.9` | `46e5308b8efe0682b61acf9a49226e64aadfad52dfe9d6e21566550b0bc3ae13` | `cargo audit --no-fetch` | Cleared `RUSTSEC-2026-0385`. |
| `rustix` (transitive) | `1.1.4` | `1.1.6` | `e5e76742e5294153d4dde1207dbec5bdd81eef6fabdc0d2118babadabfd858aa` | `cargo audit --no-fetch` | Cleared `RUSTSEC-2026-0486` unsound warning. |
| `pin-project-lite` (transitive) | `0.2.17` | `0.2.19` | `f120c8d5021b34abd2f2ffd7ee96687cbcd6c54a3e68d86b169f4a5cd480ffe` | `cargo audit --no-fetch` | Cleared yanked crate warning. |

### Stripped Release Wasm Artifact

- Rebuilt `out/browser-probe/f3d_runtime_bg.wasm` on `ovh-a` (`--release`, `opt-level=s`, `debug=0`, `strip=symbols`, `codegen-units=16`, `lto=false`) and bound with `wasm-bindgen 0.2.128 --target web`:
  - Raw size: `8,269,565` B → **`1,764,052` B** (`−78.7%`, **4.69× smaller**)
  - Gzip size: **`594,364` B** (`580.4 KiB`)
  - SHA-256: `3299dd233fe416afe20987b88a21c7ac3c4900f8944ba2a861c75066cb8c1c23`

## Already Current / Intentionally Held

| Dependency | Pinned Version | Latest Available | Reason Held |
| --- | --- | --- | --- |
| `three` (oracle) | `r186` (`148ef33ecb6d2502ff796d4554abd1549c95d519`) | — | Immutable compatibility anchor per `AGENTS.md` / `upstream/pin.json`. |
| `serde` | `=1.0.229` | `1.0.229` | Already latest stable. |
| `wasm-bindgen` family | `0.2.128` / `0.3.105` / `0.4.78` | `0.2.130` / `0.3.107` / `0.4.80` | Held to match locally installed `wasm-bindgen 0.2.128` CLI binary. |
| `rust-toolchain.toml` | `nightly-2026-08-31` | — | Dated nightly release contract; must be validated in a separate lane before moving. |

## Remaining Security Advisories (`cargo audit`)

- **1 vulnerability, 0 warnings** (reduced from 2 vulnerabilities, 2 warnings):
  - `curve25519-dalek 4.1.3` — `RUSTSEC-2026-0620` (*Scalar Multiplication Arithmetic Bug in AVX-512 Backend*, requires semver-major `>=5.1.0`). Pulled in transitively by `ed25519-dalek 2.2.0` → `asupersync 0.7.0`. Requires upstream `asupersync` release; the AVX-512 backend is not used on `wasm32-unknown-unknown` or Apple Silicon (`aarch64`).
