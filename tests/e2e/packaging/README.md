# Application tests

Use the pinned Three.js checkout at `upstream/three.js` and install the locked
dependencies with `npm ci --prefix tools`. Use Node 24 or later. Run these
commands from the repository root.

| Command | What runs |
| --- | --- |
| `npm --prefix tools test` | Portable runtime checks followed by the hardware checks |
| `npm --prefix tools run test:runtime` | Native geometry and rendering, numeric capture, CLI, Horse animation and compiled morph updates |
| `npm --prefix tools run test:browser` | Real Chrome applications, WebGL2, WebGPU compute and paired kernel diagnostics, one file at a time |
| `npm --prefix tools run test:optional` | Extended packaging, shader, lifecycle, transport, Inspector and Marching Cubes regressions |

Chrome must expose a hardware WebGPU adapter and WebGL2. Set `F3D_CHROME_BIN`
if needed. The native-runtime workflow runs the two portable selections.
Run the browser selection on a GPU host. An unavailable adapter fails the run.
To inspect one test, pass the Node runner options to its lane. For example,
`npm --prefix tools run test:browser -- --test-name-pattern='offline HTML'`.
Use a fresh `TMPDIR` to keep the builds and temporary Chrome profiles together.

## What the tests establish

- The JavaScript compiler builds the upstream pages. The tests move the outputs
  before serving them, compare the actual model and texture bytes and read
  pixels at native canvas size. The standalone cube opens in an isolated
  directory with Chrome offline. An unbounded Inspector import must fail
  without leaving a partial offline page.
- The lightmap test requires automatic Studio selection and changes in both
  directions as the original slider moves. Exposure is history dependent.
  The test checks the direction and magnitude of each response. It cannot
  decide whether a person would prefer the result.
- The 4,000-object example uses the explicit WebGPU route. The test counts
  calls forwarded to the real render pass and samples the moving image.
  A separate test checks the saved WebGL choice across a reload. A retained
  native renderer is expected for that choice.
- The Horse test reloads static GLBs through r186 and compares every triangle
  corner, vertex color and material settings at three animation times. The
  kernel test checks each numeric result and distinguishes Wasm executions
  from JavaScript fallback. These cases cover one morph asset.
- The GPU surface test counts oppositely directed edges using the exact
  coordinates read back from the GPU. It checks a closed frame, a displaced
  frame and a capacity that cannot hold a whole number of triangles.
  The paired H2 and H7 tests exercise kernels. Full application performance
  and device coverage remain separate measurements.

See the [purpose map](../../../purpose-map.json), [tier decisions](../../../suite-ledger.json)
and [fault results](fault-results.json). The fault trials ran in disposable
processes using Node module hooks. A marker recorded execution at the fault
site. For browser faults the hook changed emitted code before the first
write and read the marker through Chrome DevTools. The tests themselves ran
unchanged. `TRIP` in the report represents the marker.

## Local results on 2026-12-15

On an Apple M5 Ultra with Chrome 159.0.8154.59 and Node 26.8.1, seven of
the eight mapped flows caught two independent faults each. Five of the six
critical flows met that standard. **Matched full-application performance
remains untested across the target devices.** The previous workflow had
no two-fault evidence for any of the eight flows.

| Local selection | Passed | Skipped | Wall time |
| --- | ---: | ---: | ---: |
| Previous native-runtime job, one worker | 207 | 0 | 28.44 s |
| New default, including 13 hardware checks | 243 | 0 | 76.29 s |
| Extended Node selection | 828 | 0 | 75.99 s |

There was no previous npm test command. The new default kept all 207
cases. The six browser application tests accounted for 53.3 seconds of
the summed test durations. These single runs measure test cost on a busy
host. They say nothing about renderer speed.

The extended selection runs on matching pushes to main and manual dispatch.
Review it by 2027-01-15. The results above are local. The remaining workflow
selections for environment and glTF tests passed 432 Node checks locally,
including two parent tests. The inventory covered 757 files importing
`node:test`, of which these runs exercised 61. The Rust CLI and workspace,
hosted jobs and other GPU families remain unverified in this pass.
