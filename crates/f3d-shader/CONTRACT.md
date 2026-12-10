# `f3d-shader` Contract

> Authoritative crate contract per `AGENTS.md` ("Documentation and Contracts"), Plan §9.1–§9.5, §17.3, and Bead `f3d-15a-early-shader-spike-7k8.1`.

## 1. Purpose & Position in Dependency Direction

`f3d-shader` is FrankenThreeD's build-time (and optional runtime-gated) shader compilation, specialization, and validation crate targeting pinned **Three.js r186** (`148ef33ecb6d2502ff796d4554abd1549c95d519`):

- **WGSL material specialization:** dead-feature pruning (`specialize_wgsl_template`, `emit_specialized_pbr_wgsl`), deterministic 64-bit FNV-1a pipeline cache keying (`MaterialFeatureFlags`, `fnv1a_64`), and inter-stage `@location` varying packing (`VaryingPacker`).
- **ESSL 1.00 / 3.00 compatibility pipeline (`essl`):** Three.js r186 `WebGLProgram` prefix assembly, lexer-driven C-style preprocessing (comments, line continuations, recursive `#include <chunk>`, object & function-like macros with blue-paint recursion guards, `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` integer constant expressions, `#pragma unroll_loop_start/end`, light/clipping count substitution, `#version`/`#extension`/`#line`/`precision` metadata), token/declaration-AST semantic normalization into explicit `StageInterface` IR (legacy `attribute`/`varying`/`gl_FragColor`/`gl_VertexID`/`gl_InstanceID`/`texture2D`/`textureCube` upgrades, `F3dUniforms` std140 UBO packing with `bool -> uint`, combined sampler `(texture, sampler)` pairing, cross-stage `@location` linking), Vulkan GLSL 450 lowering, and source/chunk line-mapped diagnostics.
- **Naga compiler/validator bridge (`naga_bridge`, feature `naga-glsl`):** `naga::front::glsl::Frontend` → mip-0 implicit-LOD lowering (`SampleLevel::Auto` → `SampleLevel::Zero` for depth-comparison samplers in fragment shaders via `textureSampleCompareLevel` and for non-fragment vertex/compute samplers per GLSL ES 3.00 §8.9 via `textureSampleLevel`) → sound fragment-stage derivative hoisting (`if`-branch implicit-LOD float `textureSample` with pure, division-free, dynamic-index-free, branch-invariant coordinate DAG, reusing pre-`if` SSA handles and tracking `if`/`else` branch mutations independently → `dpdx`/`dpdy` before `if` + `textureSampleGrad`, followed by leaf-first / emit-order handle renumbering that keeps constant compound expressions before `Emit` ranges; mutated local/global/`inout`-arg or division-guarded coords left untouched, zero mip-0 color hacks) → `naga::valid::Validator` (`ValidationFlags::all()`) → `naga::back::wgsl::write_string` → nested uniform struct `@align(16)` restoration (restoring WGSL 1.0 16-byte struct alignment/array-stride omitted by Naga 31's WGSL writer).
- **Structural WGSL validation (`validator`):** pure-Rust `@group/@binding` collision and `@workgroup_size` limit checks against `f3d_core::DeviceLimits`.

**Dependency direction (Plan §17.3):**

```text
f3d-core <- f3d-shader
```

Zero browser bindings (`wasm-bindgen`/`web-sys`), zero GPU driver FFI, zero async runtime dependencies (`tokio`/`asupersync`), zero file-system requirements in core `no_std + alloc` modules.

## 2. Public Types & Semantics

- `material_key`: `MaterialFeatureFlags`, `PackedVarying`, `PackedVaryingLayout`, `VaryingKind`, `VaryingPacker`, `ShaderError`.
- `specializer`: `SpecializedShader`, `emit_specialized_pbr_wgsl`, `specialize_wgsl_template`, `fnv1a_64`.
- `validator`: `ShaderStage`, `BindingSlot`, `WorkgroupSize`, `ValidationReport`, `validate_wgsl_module`.
- `naga_bridge` (`#[cfg(feature = "naga-glsl")]`): `TranslatedWgsl`, `NagaTranslateError`, `translate_glsl_to_wgsl`.
- `essl`:
  - Assembly & preprocessing: `GlslVersion`, `LightCounts`, `ClippingCounts`, `ProgramAssemblyOptions` (incl. `output_srgb` for exact r186 `sRGBTransferOETF` and WebGL2 `WebGLProgram.js:821-830` `texture2DGradEXT`/`texture2DLodEXT` prefix aliases), `ChunkTable`, `SourceOrigin`, `LineMap`, `VersionDirective`, `ExtensionDirective`, `PrecisionRecord`, `PreprocessedShader`, `assemble_three_program_stage`, `preprocess_essl`, `extract_js_glsl_template`.
  - Coordinate-system & interface conventions (`essl::conventions`, Bead `7k8.4`): `SourceCoordinateSystem`, `FragCoordYPolicy`, `FrontFaceWindingPolicy`, `TextureFlipYPolicy`, `CoordinateConventionOptions` (`neutral()`, `webgl_source()`, `webgpu_source()`, `projection_already_adjusted` single-conversion guard), `TransformEvent`, `SAMPLER_FUNCTION_TABLE`, `VERTEX_ATTRIBUTE_NORMALIZATION_TABLE`, `STD140_WGSL_LAYOUT_TABLE`, `UniformFieldLayout`, `UniformBlockLayout`, `compute_std140_layout`, `PointSpriteQuadOptions`, `emit_point_sprite_quad_wgsl`, `WideLineRoute`, `classify_line_route`.
  - Normalization & stage interface: `StageIoVar`, `UniformVar`, `SamplerBinding` (incl. `is_shadow` & `is_integer`), `UniformBlockVar`, `BuiltinUsage`, `StageInterface` (with `uniform_layout`), `NormalizedStage` (with `applied_transforms`), `CrossStageLinkReport`, `BuiltinSemanticNote`, `BUILTIN_SEMANTIC_TABLE`, `normalize_essl_stage`, `normalize_essl_stage_with_conventions`, `cross_stage_link`. Includes reachable-function call-graph BFS pruning from `main`, ESSL 1.00 MRT `gl_FragData[N]` → `@location(N)` (incl. octal literals), auto-`flat` on integer inter-stage varyings, `<16B` scalar/`vec2` uniform-array 16B stride packing into `*vec4` (`pad-uniform-array-stride-16`, unlocking `USE_MORPHTARGETS` and Safari WGSL 1.0 compliance), on-demand IEEE-754 `floatBitsToUint` `f3d_isinf`/`f3d_isnan` polyfills (unlocking `USE_TRANSMISSION`), combined-sampler function-parameter & call-site splitting (`(sampler2D s)` → `(texture2D, sampler)`), explicit `int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)` base-instance emulation, `gl_FragCoord.y` bottom-left flip (`f3d_viewport_height`), `dFdy` sign negation, `f3d_flip_v`, and `f3d_textureProj` explicit divide.
  - End-to-end compilation & diagnostics: `NagaPath`, `EsslDiagnostic`, `PipelineStageEvent`, `CompiledStage`, `CompiledProgram`, `compile_essl_stage`, `compile_essl_stage_with_conventions`, `compile_essl_program`, `compile_essl_program_with_conventions`.
- `toon_node` (Bead `7k8.3`): `ToonNodeKind`, `NodeLowerStatus`, `NodeCoverageEntry`, `ToonGraphSpec` (`h1_regular`, `h1_instanced`, `h1_with_gradient_map`), `TypedIrOp`, `ToonLoweredProgram`, `lower_mesh_toon_node_graph` (exact r186 `getGradientIrradiance` + `ToonLightingModel` + `BRDF_Lambert` + `DoubleSide` normal flip + `sRGBTransferOETF`, failing closed to disclosed `RetainedBuilderFallback` on unknown TSL nodes).

## 3. Core Invariants

1. **Zero silent feature loss:** Unsupported constructs, unknown `#include <chunk>`, circular `#include` graphs, limit-exceeding bindings/varyings, `#error`, or Naga parse/validation failures return typed errors (`ShaderError`, `NagaTranslateError`, `EsslDiagnostic`) instead of silently dropping shader code or clamping limits.
2. **Exact chunk/line provenance:** Every emitted line in `PreprocessedShader` and `NormalizedStage` carries a `SourceOrigin { chunk, line }` entry (plus `include_stack` on failures). Naga parse/validation line references are mapped back through `LineMap` to the originating Three.js `ShaderChunk` name and 1-based line.
3. **Not regex-only:** Preprocessing uses a dedicated scanner/tokenizer with recursive-descent constant-expression evaluation and blue-paint macro expansion; normalization uses a token/declaration parser with balanced-parenthesis call rewriting and scope-aware identifier substitution (struct `.field` accesses, local variable shadows, and function parameters are never rewritten as UBO fields).
4. **Host-shareable std140 legality:** Bare GLSL `uniform bool` scalars are stored as `uint` inside `F3dUniforms` and rewritten to `(f3d_u.<name> != 0u)` because WGSL forbids `bool` in host-shareable uniform buffers.
5. **Combined-sampler explicit separation:** Every `sampler*` uniform is paired with two distinct `@binding` indices `(texture_binding, sampler_binding)` matching WebGPU's separate texture/sampler binding model.
6. **Cross-stage determinism:** `cross_stage_link` sorts and assigns matching `@location(N)` indices identically across vertex outputs and fragment inputs, pruning unreferenced unmatched fragment varyings with explicit diagnostic warnings.
7. **Deterministic output & cache keys:** Uses `BTreeMap` / `BTreeSet` (no randomized hash iteration). Identical inputs produce byte-identical GLSL 450, WGSL, and 64-bit hashes on both native and `wasm32-unknown-unknown`.

## 4. Implementation Ownership Route

- Build-time `f3d-shader` code belongs to **first-party Rust** (`specialized-webgpu` / `general-webgpu` build pipeline).
- `naga` (`=31.0.1`, MIT OR Apache-2.0) is an admitted third-party pure-Rust compiler/validator dependency (`evidence/15a.5/naga_admission_record.json`).
- **Build-time-only default:** `f3d-cli` enables `naga-glsl` natively. Default `f3d-runtime --features browser` links **0 bytes** of `naga`. Optional `f3d-runtime/runtime-shader-naga` (`+921,451` B raw / `+313,786` B gzip-9) is reserved strictly for applications whose reachable closure requires runtime dynamic GLSL compilation (F3D-15b.2).

## 5. Error Model

- Pure synchronous `Result<T, E>` APIs (`ShaderError`, `NagaTranslateError`, `EsslDiagnostic`). Zero panics on untrusted or malformed shader input.
- `EsslDiagnostic` contains `phase` (`"assemble" | "preprocess" | "normalize" | "link" | "parse" | "validate" | "emit" | "wgsl-validate"`), human-readable `message`, `origin: Option<SourceOrigin>`, `column: Option<u32>`, `include_stack: Vec<SourceOrigin>`, and `normalized_line: Option<u32>`.

## 6. Determinism & Numeric-Fidelity Class

- **Compilation determinism:** Strictly bit-deterministic (no wall-clock reads, randomness, or unordered map iteration).
- **Shader numeric semantics:** `BUILTIN_SEMANTIC_TABLE` documents exact GLSL-to-WGSL semantic differences (`mod` floor semantics vs WGSL truncating `%`, `atan(y, x)` → `atan2`, `inversesqrt` → `inverseSqrt`, `dFdx`/`dFdy` → `dpdx`/`dpdy`, integer `/` and `%` rounding, float→int saturation vs GLSL UB, negative-base `pow`, `min`/`max` with NaN, OpenGL `[-1,1]` vs WebGPU `[0,1]` depth range, and bottom-left `gl_FragCoord.y` origin). Full coordinate-system transforms are verified in F3D-15a.4 (`7k8.4`).

## 7. Cancellation Behavior

- All functions in `f3d-shader` are pure, synchronous, CPU-only, non-reentrant, and effect-free (no I/O, no GPU queue effects, no global mutable state). Callers invoking compilation inside an Asupersync region may cancel safely between stage calls with zero leaked resources.

## 8. Unsafe Boundary

- `#![forbid(unsafe_code)]` across the entire `f3d-shader` crate.
- Under optional `feature = "naga-glsl"`, standard pure-Rust transitive crates in `naga = "=31.0.1"`'s 32-crate closure (e.g., `arrayvec`, `bytemuck`, `half`, `hashbrown`, `once_cell`, `zerocopy`) contain audited internal unsafe Rust; zero native C/C++ FFI exists (`evidence/15a.5/naga_admission_record.json`).

## 9. Feature Flags

- `default = ["std"]`
- `std = ["f3d-core/std"]` (core crate builds cleanly with `--no-default-features` on `no_std + alloc`)
- `serde = ["dep:serde", "f3d-core/serde"]` (serializable diagnostics, interfaces, stage events, translated output)
- `naga-glsl = ["std", "dep:naga"]` (OFF by default in `f3d-shader`; enabled in native `f3d-cli`; gated behind `runtime-shader-naga` in `f3d-runtime`)

## 10. Conformance Tests

- Unit tests in `crates/f3d-shader/src/`: `material_key`, `specializer`, `validator`, `naga_bridge`, `toon_node`, `essl::preprocess`, `essl::normalize`, `essl::conventions`, `essl`.
- Integration corpus tests:
  - `crates/f3d-shader/tests/shaderlib_corpus.rs` (`7k8.1` + expanded coverage: all 110 pinned r186 `ShaderChunk/*.glsl.js`, **41 programs spanning all 18/18 pinned r186 `ShaderLib/*.glsl.js` files** plus `USE_INSTANCING`, `USE_SHADOWMAP` [basic RGBA, PCF, and VSM], multi-light dir+spot+point+hemi+rect-area+sun shadows, `USE_SKINNING`, `USE_MORPHTARGETS`, `USE_BATCHING`, `USE_DISPLACEMENTMAP`+`USE_BUMPMAP`, `ENVMAP_TYPE_CUBE_UV`, `USE_TRANSMISSION`+`USE_DISPERSION`, `USE_LOGDEPTHBUF`, tangent-space PBR maps, `USE_SHEEN`+`USE_IRIDESCENCE`, `USE_CLEARCOAT`, `USE_FOG`, `NUM_CLIPPING_PLANES`, and mapped diagnostics on broken parse/validate chunks).
  - `crates/f3d-shader/tests/f3d_15a_corpus.rs` (`7k8.2`, `7k8.3`, `7k8.4` + regression rounds 1–4: single clip-depth conversion, all sampler/texture-function table entries, std140 layout incl. `bvec2..4` & 2D arrays, 16B scalar/`vec2` uniform-array packing (`float[4]`, `vec2[2]`, `bool[N]`, `bvec2[N]`, `bool[M][N]`), IEEE-754 `isinf`/`isnan` polyfills, octal constant-index literals, MRT, auto-`flat` integer varyings, array `@location` sizing & fragment-only/overlapping explicit-slot collision checks, `bvecN` component / `.length()` `std140` lowering, scope/struct-shadow-aware constant-indexed 1D sampler-array scalarization with collision disambiguation & hex indices, matrix vertex-input column splitting, short-circuit `#if`, UTF-8-safe scanning & comment/string-aware JS export parsing, base-instance emulation, point-sprite quad expansion, dead-function pruning, 4 H1 `MeshToonNodeMaterial` variants + fallback probe, 4 legacy `ToonShader.js` variants + all 9 built-in H2 `ShaderLib` branches + `flat_shaded` + `shiny_direct`).
- Dual-browser WebGPU E2E suites (Chrome 159 Dawn Metal-3 + Safari 27.0.1 WebKit Metal):
  - `tests/e2e/shaders/essl_corpus_probe.mjs` → `evidence/15a.1/` (`12/12` compiled, live draws); expanded 41-program corpus compiles **`41/41` in Naga** and **`41/41` full programs (`82/82` WGSL modules, `0` compilation errors, `0` uncaptured GPU errors)** live on both Chrome 159 & Safari 27.0.1 — including `meshphong_point_spot_basic_shadow` via interprocedural non-uniform callee analysis (`collect_non_uniform_callees` lowering implicit-LOD samples inside helpers reachable from non-uniform fragment branches to `SampleLevel::Zero` without emitting `dpdx`/`dpdy` inside those helpers).
  - `tests/e2e/shaders/conventions_e2e.mjs` → `evidence/15a.4/` (`7/7` live GPU convention scenes incl. 16px point-sprite quad, `gl_FrontFacing`, nonzero `firstInstance=5`, `gl_FragDepth`, MRT `gl_FragData[0..1]`, single clip-depth remap, `gl_FragCoord.y` vs WebGL2).
  - `tests/e2e/shaders/h1_toon_diff.mjs` → `evidence/15a.3/` (`4/4` compiled, `3/3` differential renders vs pinned `THREE.WebGPURenderer` + `MeshToonNodeMaterial`, `maxChannelDiff <= 1`, `0.0000%` over tol 4).
  - `tests/e2e/shaders/h2-corpus.mjs` → `evidence/15a.2/` (`15/15` compiled, `18/18` differential renders on pinned `MarchingCubes` vs `THREE.WebGLRenderer` incl. all 4 `ToonShader.js` variants + real `PMREMGenerator` `336×256` `rgba16float` `shiny`, `maxChannelDiff <= 1`, `0.0000%` over tol 4).

## 11. Budget & F3D-15b / F3D-16 Line-Count Forecast (Epic `F3D-15a`)

- Current `f3d-shader` total (incl. tests): **`12,982 / 30,000` lines** (`43.3%` used; `17,018` headroom), of which the `F3D-15a` + expanded `ShaderLib` pipeline accounts for **`10,115` lines** (`essl` `6,744` + `toon_node` `841` + corpus tests `2,530`; core `material_key`/`specializer`/`validator`/`naga_bridge` `2,867`). Both `essl` and `toon_node` are exposed via `f3d-cli` (`f3d compile-essl` incl. position-independent `--shaderlib` & `--sun-lights`/`--rect-area-lights`, `f3d lower-toon`) and `f3d-conformance`.
- Forecast for full frontend (`F3D-15b`: unseen runtime ESSL 1.00/3.00, loop/switch/cross-call uniformity rewrites, `onBeforeCompile` hooks, fuzz/corpus tests): **`+6,500–10,000` lines**.
- Forecast for full TSL / `NodeMaterial` inventory (`F3D-16`): **`+5,000–7,500` lines**.
- Projected mature crate size: **`24,000–30,000 / 30,000` lines** (fits inside the planned `30,000`-line crate budget without drawing contingency, because Naga `=31.0.1` handles full GLSL parsing, IR validation, and WGSL emission).

## 12. No-Claim Boundaries

- Structural validation and Naga IR validation complement — and **never replace** — real WebGPU driver shader compilation and differential pixel tests on target browsers (Chrome/Dawn, Safari/WebKit Metal).
- F3D-15a covers a **bounded early corpus** (initial `ShaderLib` programs, H2 legacy `ShaderMaterial` variants, and H1 toon node lowering). Unseen arbitrary runtime ESSL programs, `onBeforeCompile` dynamic hooks, and full WebGL2 shader closure belong to F3D-15b and are NOT claimed here.
