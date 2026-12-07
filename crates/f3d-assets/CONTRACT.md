# `f3d-assets` Contract

- **Role**: Pure-Rust (`no_std + alloc`, `#![forbid(unsafe_code)]`) binary asset container validation (glTF 2.0 `.glb` header/chunk/accessor range checking) and geometry preprocessing (Forsyth post-transform vertex cache optimization, vertex-fetch remapping, and octahedral `snorm16` normal packing).
- **Dependency Direction**: `f3d-core <- f3d-assets` (no browser bindings, no `f3d-runtime`, no native C/C++ FFI).
- **Budget**: 20,000 lines planned (Plan §17.1).
- **Non-Claims**: Parsing `.glb` headers and optimizing triangle index buffers does not claim full glTF extension coverage (Draco, KTX2 Basis, Meshopt remain tracked separately in the feature manifest).
