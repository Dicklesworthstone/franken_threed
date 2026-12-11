# `f3d-assets` Contract

## 1. Purpose & Position in Dependency Direction

`f3d-assets` owns safe binary asset validation/preprocessing (glTF 2.0 `.glb`
chunk parsing, Forsyth vertex-cache optimization, octahedral `snorm16` normal
packing), content-addressed asset manifests and virtual resource resolution
(`F3D-10.1`), and strict standalone/networked closure validation including
external model index locking, resource limits, and path-traversal/private-network
rejection (`F3D-10.4`).

Dependency direction:

```text
f3d-core <- f3d-assets
```

`f3d-assets` MUST NOT depend on browser bindings (`web-sys`/`js-sys`), `f3d-gpu`,
`f3d-runtime`, or native C/C++ codec FFI.

## 2. Public Types & Semantics

- **`glb`**: `GlbView`, `AssetError`, `parse_glb`, `build_glb`, `try_build_glb`,
  `validate_accessor_range`.
- **`mesh_opt`**: `optimize_vertex_cache_forsyth`, `remap_vertex_fetch`,
  `compute_acmr`, `encode_octahedral_normal_snorm16`,
  `decode_octahedral_normal_snorm16`, `pack_octahedral_normals`.
- **`manifest` (`F3D-10.1`)**: `AssetRecord`, `AssetManifest`, `ResolverMode`,
  `ResolvedAsset`, `ManifestError`, `VirtualResourceResolver` (preserving
  relative bases, loader `setPath`/`setResourcePath`, `URLModifier`,
  `?query#fragment` semantics, `new URL(..., import.meta.url)` resolution, and
  explicit logical-to-physical identity maps without orphan blob URLs).
- **`closure` (`F3D-10.4`)**: `UrlExprClass`, `UrlReferenceSite`,
  `ClosureLimits`, `PathPolicy`, `ExternalIndexLock`, `CaptureNetworkPolicy`,
  `ClosureViolation`, `StrictClosureReport`, `validate_strict_closure`.

## 3. Core Invariants

1. **Identity-preserving virtual resolution:** Rewriting a physical URL for
   embedded or relocated deployment MUST keep the original logical URI in
   `AssetManifest` and preserve `?query#fragment` components inspected by
   Three.js loaders.
2. **Fail-loud strict standalone closure:** Any unresolvable URL expression or
   dynamic import fails strict standalone validation with its exact source span
   and an explicit hint pointing to networked/module mode.
3. **External model index locking:** External indexes (Sponza-style model
   indexes) MUST be content-pinned with selected entries; mutable branch URLs
   (`main`, `master`, `HEAD`) left unlocked in standalone output fail closure.
4. **Bounded expansion & traversal safety:** Asset counts, total bytes,
   decompressed bytes, geometry vertex/index counts, and shader source sizes
   are checked against `ClosureLimits`; path traversal (`..`, null bytes,
   backslash smuggling, out-of-root paths) and private-network capture fetches
   (loopback/RFC1918/link-local/metadata IPs unless explicitly allowlisted)
   are rejected deterministically.
5. **Untrusted capture boundary:** Dynamic capture outputs are treated as data
   only, never as proof of unreachability for unobserved branches (Plan §3.1).

## 4. Implementation Ownership Route

All code in `f3d-assets` is first-party `NewRust` (`no_std + alloc` compatible).
Upstream Three.js loader parsing semantics remain `RetainedJs` where invoked in
host packages; `f3d-assets` never claims retained JS parsers as Rust rewrites.

## 5. Error Model

Every fallible API returns typed `Result<_, AssetError>` /
`Result<_, ManifestError>` / `ClosureViolation` values with zero panics on
malformed input, untrusted paths, or integer overflows.

## 6. Determinism & Numeric-Fidelity Class

- Manifest lookups, path canonicalization, closure reports, and Forsyth cache
  optimization are 100% deterministic (`BTreeMap`/`BTreeSet` ordering; zero
  randomized hash maps).
- Octahedral normal packing uses exact bounded `snorm16` rounding verified via
  round-trip unit tests.

## 7. Cancellation Behavior

`f3d-assets` is purely synchronous, side-effect-free CPU computation with no
async runtime, timers, or I/O handles.

## 8. Unsafe Boundary

Strictly `#![forbid(unsafe_code)]` across the entire crate (enforced by
`f3d-core`'s `workspace_lints`).

## 9. Feature Flags

- `std` (default): enables `f3d-core/std`.
- `serde`: enables `serde::Serialize` / `serde::Deserialize` on manifest,
  closure, and diagnostic types for build-time JSON emission (never per-frame).

## 10. Conformance Tests

- `crates/f3d-assets/tests/manifest_and_closure_tests.rs` (unit + adversarial
  resolver, URL modifier, `?query#fragment`, `import.meta.url`, strict
  unresolvable span, Sponza external index lock, limit breaches, traversal &
  private-network capture rejections).
- `f3d-conformance` workspace suite GLB container round-trip invariant.

## 11. No-Claim Boundaries

Passing `f3d-assets` manifest/closure checks proves build-time resource
accounting and safety bounds only; it does not claim browser image/codec
decoding parity, GPU rendering parity, or performance speedups.
