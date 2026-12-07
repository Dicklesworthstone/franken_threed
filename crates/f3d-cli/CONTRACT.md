# `f3d-cli` Contract

- **Role**: Native command-line entry point (`f3d`) orchestrating `inspect`, `verify-shader`, and `conformance` checks across `f3d-core`, `f3d-shader`, `f3d-compiler`, and `f3d-conformance`.
- **Dependency Direction**: `compiler/conformance/shader/core <- f3d-cli` (binary leaf crate; never a dependency of any library crate or browser Wasm bundle).
- **Budget**: 7,000 lines planned (Plan §17.1).
- **Safety**: Strictly `#![forbid(unsafe_code)]`, zero external CLI parser bloat (`std::env::args`), structured deterministic JSON output.
