# Marching-cubes numerical execution

`compileMarchingCubesKernel()` lowers an entire r186 volume triangulation to
one import-free Wasm call using the existing checked numeric ABI. The body is
in `marching_cubes_numeric.mjs`; no renderer or browser binding is needed to
compile it. This is new generated Wasm execution, not a Rust rewrite or a
measured-speedup claim.

The fixed twelve cube edges, endpoint pairs and vector channels expand during
compilation. Grid traversal and live triangle table lookup remain bounded
runtime loops. Field values, grid dimensions, material modes and edge history
are read from the current invocation. Expansion increases the kernel's Wasm
payload while removing the repeated edge-orientation tests and small loop
counters from each active cube.

The parameters are ten independent Float32 arrays (field, normal cache,
palette, positions, normals, UVs, colors, and the three original edge lists),
two live Int32 lookup tables, seven grid/isolation scalars, three numeric
flags, a private Int32 cell list and its grid storage origin in points.
`MARCHING_CUBES_PARAMETERS` records their exact ABI order.
The result is the logical vertex count. Array identities, unused tails,
source triangle order, intermediate Float32 rounding, and the original
normal-cache X-component sentinel are preserved. The cache and edge lists
are inputs as well as outputs, including after table edits or reinitialization.

The adapter compares the current field against the current isolation value
on each call. It packs 32 adjacent comparisons per word and combines four
neighboring rows to find up to 31 mixed cubes at once. Each cell entry holds
the grid index in its upper 24 bits and the r186 case in its low byte.
An entry of `-1` ends the list. Only cases 0 and 255 can be omitted, and only
when their live edge masks are both zero. The kernel otherwise visits the
whole grid. Small volumes and lists exceeding one eighth of the grid use the
same full traversal via an empty Int32Array. Interpolation, normal caching
and triangle emission always run in the original order.

The first and last mixed cubes bound the field, normal cache and active palette
needed by the kernel. Include every corner and one extra Z stride on either
side for gradient neighbors. When this interval saves at least one eighth of
the volume and the full views are independent, only that interval crosses the
Wasm boundary. An empty list with a terminator transfers no volume bytes.
Geometry stays in global coordinates and deferred color lookups restore the
origin. A tight heap can use this path when even the field and active palette
would exceed its budget. Otherwise the existing tight-heap traversal applies.

The existing numeric runtime must use its default alias refusal. Overlapping
write views are not legal for this body: ordering stores to independent
attributes is unobservable, but ordering stores to aliased attributes is not.
Every executed element access is checked. Memory/fuel/capacity failures publish
nothing; a public adapter must then execute the entire original operation.
In particular, upstream's insufficient-capacity count/warning behavior must
not become a partial mesh or a new user-facing refusal.

The MarchingCubes defaults are 128 MiB private Wasm memory and 100 million
loop-body entries. To set a smaller ceiling, use
`f3d build scene.html --out dist --specialize-numeric --max-memory-pages 9`.
The limit applies to each generated numeric kernel independently. Each page
holds 64 KiB. The option accepts 1 through 16384 pages.
The JavaScript fallback keeps the source application's original capacities.
With a smaller build-time memory budget the addon keeps its full public output
arrays and fits private vertex, normal, UV and color buffers to the available
pages. Each store checks its private buffer limit.

When one private invocation cannot fit a sparse surface, the adapter can
partition its ordered cell list into consecutive bands. Each band includes
the gradient neighbors and the exact vertex space required by the live
triangle rows. The same kernel runs synchronously for each band. The host
stages the emitted vertex prefixes, touch masks and edge history until all
bands succeed. This costs additional host memory outside the Wasm page limit.
The adapter counts one completed update, while kernel diagnostics count each
successful invocation, including private work discarded on a later failure.
Ineligible or failed batches leave the original update responsible for all
public writes. The draw range, upload versions and callbacks still run once.

When the full layout including vertex capacity exceeds the budget, the adapter
checks the live X component of each cached normal in the selected volume.
For a cropped surface, the mask follows the field window and writes through
the corresponding view of the public cache.
If every sentinel is zero and storage is independent, Wasm computes each
edge's two gradients in six Float32 scratch lanes and records touched grid
points in a packed mask. After success the adapter writes those gradients to
the original public cache. Untouched components and array tails keep their
bits. An edited nonzero or NaN sentinel retains the dense-cache behavior.
Buffers are copied by the current host, not zero-copy. No GPU submission,
attribute upload, material callback, render control, or performance gate is
established by numerical equivalence alone. Field-building methods remain
upstream JavaScript in this slice.

## Numerical tests

Obtain the existing pinned oracle with the repository's oracle checkout
procedure, or set `F3D_THREE_ROOT` to that checkout, then run:

```sh
node --test tools/ingest/marching_cubes_numeric.test.mjs
```

The harness verifies the original source's Git blob hash before loading it.
It uses small, explicit cold host doubles for Three.js allocation/publication
objects; the polygonization, fields, blur, cache and lookup tables are the
actual pinned source. Shared test-only instrumentation exposes the private
edge lists for comparison. This is not renderer or full public-API validation.

Tests cover all 256 cube configurations with eight flat/UV/color combinations,
animated metaballs/planes, blur, stale caches, re-init, seeded multi-cell fields,
NaN/infinity/signed zero, live table changes, deterministic code generation,
aliased outputs, insufficient capacity, memory budgets and native fuel rollback.
The F3D-09 bead remains open until the complete application and browser gates
(including every H2 control/material route) are demonstrated.

## Whole application ball loops

The existing `specializeNumeric: true` application build now recognizes closed
counted loops that prepare numeric arguments and call `addBall` once per
iteration. Recognition uses the application's syntax and bindings, with no
application filename or recorded metaball formula. It includes H2's original
conditional choice between default colors and a witnessed palette of genuine
Color objects.

The original scalar expressions still execute as JavaScript into private ball
records. Generated Wasm computes the radii, bounds, field contributions and
ordered Float32 stores, followed by any admitted floor and wall additions.
When the occupied field and palette fit, the whole batch uses one invocation.
Otherwise the adapter can stage independent Z slices on the host. Each slice
keeps the original ball and plane order at every grid point. Only array indices
are rebased. The radius and distance calculations still use global coordinates.
The fuel bound includes the outer plane loops repeated across slices.

The host publishes the field and palette together after every slice succeeds.
The public arrays retain their identity and are current before polygonization.
The ball-loop diagnostics count completed batches. The underlying kernel
counters measure individual Wasm invocations and bytes copied across that
boundary, excluding host staging.

Admission requires the witnessed addon instance and original method, primitive
numeric captures, intact native Math, plain storage and verified Color and
ColorManagement behavior. The bounded loop limit is 4096 balls; other counts or
shapes retain the original loop. Unknown getters, proxies, helpers, method
overrides and storage aliases also retain source execution. A failed Wasm
transaction publishes no partial field before the original loop executes once.
Pinned core Color definitions carry the required dependency proof; source-tree
Color imports currently retain the ordinary per-ball path.

`marching_cubes_ball_loops.test.mjs` and the existing field/adapter suites execute
the generated Wasm against the pinned source, including nonfinite values,
signed zeros, memory/fuel refusal and ESM cycles. The production Rollup and full
application-build tests in `marching_cubes_ball_loop_bundle.test.mjs` cover the
original H2 functions, all 13 material choices, changed controls and resolution,
exact OBJ export, relocated output, observer effects and unavailable Wasm.
These checks cover numerical behavior and transaction counts. Browser pixel
equivalence and measured hardware speedup remain open.

## Upstream attribution

Algorithm and conventions: Three.js r186, commit
`148ef33ecb6d2502ff796d4554abd1549c95d519`,
`examples/jsm/objects/MarchingCubes.js`, Git blob
`29a405be3eae30a7e2b1ff04827068921d31d5dc`.
The original credits its lookup tables to Paul Bourke and Cory Gene Bloyd.
No lookup table or modified oracle is vendored by this slice.

The MIT License

Copyright © 2010-2026 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
