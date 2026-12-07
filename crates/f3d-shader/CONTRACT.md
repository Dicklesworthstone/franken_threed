# `f3d-shader` Contract

- **Role:** Build-time WGSL material feature specialization, dead-branch pruning, inter-stage `@location` varying packing, pipeline cache keying, and pure-Rust structural WGSL validation against `f3d-core::DeviceLimits`.
- **Dependency direction (Plan §17.3):** `f3d-core` ← `f3d-shader`. Zero browser bindings, zero GPU driver FFI, zero async runtime dependencies.
- **Safety:** `#![forbid(unsafe_code)]`, `no_std + alloc`, deterministic across native and `wasm32-unknown-unknown`.
- **Invariants:**
  1. **Zero silent feature loss:** Any unsupported or limit-exceeding feature combination returns an explicit `ShaderError` rather than silently dropping a shader feature or clamping attributes.
  2. **Deterministic cache keys:** Identical `MaterialFeatureFlags` and template inputs always produce byte-identical WGSL and identical 64-bit content hashes.
  3. **Inter-stage budget safety:** `VaryingPacker` packs `vec2` channels pairwise into `vec4` slots and enforces `max_inter_stage_shader_variables` before emission.
  4. **Binding collision prevention:** `validate_wgsl_module` rejects duplicate `@group(g) @binding(b)` declarations and out-of-bounds `@workgroup_size` invocations prior to GPU submission.
- **Non-claims:** Structural validation in `f3d-shader` complements — and never replaces — real WebGPU Dawn/Metal/Vulkan driver shader compilation validation.
