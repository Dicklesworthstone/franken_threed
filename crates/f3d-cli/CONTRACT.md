# `f3d-cli` Contract

- **Role**. Native `f3d` orchestrates application builds, serving, inspection, verification and benchmark analysis.
- **Dependency Direction**: `compiler/conformance/shader/core <- f3d-cli` (binary leaf crate; never a dependency of any library crate or browser Wasm bundle).
- **Budget**: 7,000 lines planned (Plan §17.1).
- **Safety**: Strictly `#![forbid(unsafe_code)]`, zero external CLI parser bloat (`std::env::args`), structured deterministic JSON output.

## Application commands

`run_cli` runs finite commands. `serve_command` prepares the foreground Node
server. On Unix the binary transfers its process to the server so SIGINT and
SIGTERM reach the listener. Source inspection, `build` and `serve` use Node on PATH and the
checkout's pinned tools. Set `F3D_INGEST_DIR` to an absolute installed
`tools/ingest` path when relocating the binary. No new runtime dependencies
or Cargo features are needed in deployed Wasm.

`inspect <entry>` runs the source graph reader and Rust analysis without
application execution, bundling, code generation or file output. It accepts
`--document-root`, `--target browser|node`, `--preset` and `--format text|json`.
The default is text. At parity the JSON matches the source analysis in a
build with the same inputs. It omits the `application` section and carries
no measurements or benchmark qualification. Optional `update_candidates` records
the Euler and instance-matrix loops matched by the emitter's syntax and lexical
checks, their inputs, writes and source fallback. Positions use UTF-16 offsets,
one-based lines and zero-based columns in the enclosing document for inline
scripts. Kernel selection, pinned allocations and live runtime guards still
apply. The graph covers module roots
and their dependencies. Classic scripts and asset closure need a build.
With no entry, `inspect [--preset ...]` keeps the pin and preset JSON.
`inspect-graph` still reads an existing ingestion bundle.

For `.ts` and `.mts` modules these commands share Node's optional strip-only
TypeScript frontend. Module hashes cover normalized JavaScript. Unsupported
type syntax or a missing host API fails the command.

`build` uses the Rollup application emitter, with optional in-memory HTML
packing. Rust analyzes the same normalized graph. The sibling
`<name>.f3d-report.json` contains the versioned compiler analysis and an
`application` section with the actual deployment, entry points, substitution
decision and compiled kernel count. Compiler estimates are structural.
No measurements are attached. The full compatibility policy preserves
reachable controls and does not certify equivalence. A JSON `--profile`
accepts `inputs`, `settings`, `permissions` and `workloads` as run metadata.
Build records the path and selected field names without baking values into code.

`build --visual-preset parity|studio|cinematic` passes the same normalized
selection to emission and compiler analysis. The optional
`application.visual_preset` records the selected mode even on a retained
route. `inspect` uses `--preset` and defaults to parity. With no preset or
route flags, eligible browser builds use Forward Studio. Use
`--visual-preset parity` to preserve the source look. An explicit route
flag without a preset also selects parity. For an automatic build, check
`application.renderer_route` for `visualFallback` and `surfaceEnhancement`
when the application controls the final image.
On browser builds, Studio and Cinematic request both eligible renderer
routes when neither route flag is present. Explicit route flags limit the
request to those constructors. Substitution requires a real construction
site and the usual graph checks. Check `application.renderer_route` for the
build decision and the live renderer diagnostics for applied effects.

Studio and Cinematic accept the renderer options `--render-scale`,
`--dof-focus` with `--dof-fstop`, `--visual-staging`, `--agx-look`,
`--visual-idle-refine`, `--visual-shader-f16`, `--visual-hiz-cull`,
`--visual-motion-blur`, `--visual-adaptive-governor` and, for Cinematic,
`--sky-backdrop`. They use `tools/ingest/cli.mjs` spellings and produce the
same routed output. Parity refuses them. `application.visual_options` records
the request. It reaches the renderer only when `renderer_route.routed` is true.
`--specialize-library-all` and `--marching-cubes-kernels <list>` refine
`--specialize-numeric`.

`--specialize-rust-core` requires `f3d_runtime.js` and `f3d_runtime_bg.wasm`
in the same directory. An explicit `--rust-wasm-pkg <dir>` is binding.
Otherwise prefer `out/browser-application` and fall back to `out/browser-probe`
in the compiler checkout. `application.rust_core` records the package selection,
input bytes, loader policy and any conditional numerical adapters.
For a routed build with a reachable Rust runtime, `new_device_preparation`
reports the selected path for new WebGPU devices, `rust-wasm-asupersync` or
`javascript-host`. Borrowed devices and exact WebGL skip that request.
Only a live renderer can confirm that a request ran.
Networked output includes the package and bridge. A single HTML file embeds
only reachable assets. `application.rust_core_wasm_bytes` records the emitted
runtime binary size once, excluding unrelated Wasm and generated numeric
kernels. It is absent when the option is off. Runtime use depends on the
renderer route, visual preset, device and package features.
`application.numeric_kernels` counts generic compilation separately from
`application.library_kernels`. Build-time `runtime_execution` is `unobserved`.
Euler, instance matrix and MarchingCubes ball loop locations keep their input
module `sourceSpan`. Unmodified inline scripts also carry a `documentSpan` in
the entry HTML. Lines start at one, columns and UTF-16 offsets at zero, and
the end offset is exclusive. Text output prefers document coordinates.

`build`, `serve` and `explain` default to text. `--format json` prints the
report or server URL on stdout and command failures on stderr. Exit 0 means
success and 1 means failure. Output files use exclusive creation. Failures
can leave emitted files, including the complete artifact when strict
acceleration verification is unavailable. Use a fresh destination on retry.

`serve --csp` selects a standalone HTML entry and its adjacent
`<name>.f3d-report.json`. A missing report, networked deployment or mismatch
with `application.single_html.outputSha256` fails before listening. The
listener serves a snapshot of that entry only. It uses the reported CSP
sources with a fresh response nonce on the matching Blob bootstrap when
present. The on-disk HTML stays unchanged. JSON startup output includes
`"csp": true` when enabled. `--isolate` is independent.

Run `F3D_BIN=/absolute/path/to/f3d node --test tests/e2e/packaging/cli.mjs`
for the native command and loopback tests.

## Verification and measurement

`verify` compares an imported dataset. It always reports `production_verified=false`.
Exit 0 requires an explicit `--unscored` and matching checkpoints. JSONL
events record comparison results and the same limitation. The CLI prints
the selected report on stderr on failure.

`verify-upstream` reads the pinned census from the checkout containing
`tools/ingest`. Serialized inputs can describe obligations and failures.
Only the executing runner can supply the matching lane observations. The
CLI has no such execution source yet, so it reports gaps and exits nonzero.

`bench analyze` computes paired statistics. A supplied batch or device
label cannot authorize a scored result. Read `scored_eligible` and
`score_blockers` separately from `statistical_verdict`.
