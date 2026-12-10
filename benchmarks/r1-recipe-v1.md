# FrankenThreeD R1 Bounded Reference Optimization Recipe v1

Authority: Plan §15.3–§15.5, §16.6; Bead `f3d-03-reference-profiles-and-bridge-tmt.3`.
Upstream anchor: Three.js **r186** (`148ef33ecb6d2502ff796d4554abd1549c95d519`).

## Purpose

A candidate must beat a **strong, competent Three.js reference**, never a strawman.
R1 applies only the finite, documented list of standard Three.js optimizations below
without breaking the application's declared observation contract (pixels, public
object identities/transforms, controls, GUI, events, and backend modes).

## Permitted R1 Transformations (Allowlist)

Every R1 variant manifest (`benchmarks/references/<case>/r1.manifest.json`) MUST cite
only transformation IDs from this exact list:

| ID | Description | Mandatory Guard |
|---|---|---|
| `compile-warmup` | Call `renderer.compile(scene, camera)` or `await renderer.compileAsync(scene, camera)` / `compileComputeAsync(...)` prior to the timed window. | Must not alter scene graph, materials, or control state. |
| `bundle-group` | Wrap static/qualified draw groups in `THREE.BundleGroup`. | Disallowed if the upstream case already exposes `BundleGroup` as a user control (e.g., H1 — never double-apply). |
| `instanced-or-batched-mesh` | Replace repeated identical geometry/material draws with `InstancedMesh` or `BatchedMesh`. | Permitted **only** when individual child `Mesh` identities/properties are NOT observed by the application or observation contract. |
| `static-geometry-merge` | Merge static geometries via `BufferGeometryUtils.mergeGeometries`. | Permitted **only** when individual sub-mesh identities/transforms are NOT observed or mutated. |
| `resource-sharing` | Reuse identical immutable textures, geometries, or materials across draws. | Must preserve all per-object material parameter mutations and identities. |
| `frustum-culled-tuning` | Set `frustumCulled = false` on objects guaranteed inside view (or `true` where safe). | Must preserve exact visible pixel output across the scripted camera path. |
| `hoist-frame-allocations` | Hoist immutable per-frame JS temporary arrays/Colors allocated inside the hot loop to module/init scope. | Must preserve exact numerical values, GC-observable public APIs, and control behavior. |

## Explicitly Disallowed Transformations

1. Collapsing or removing observed `Object3D` / `Mesh` identities or breaking `group.children[i]` access.
2. Dropping or disabling GUI controls, `Inspector`, `OrbitControls`, reload links, or material switches (including H2's 4 legacy `ShaderMaterial` variants).
3. Lowering resolution, DPR, MSAA sample count, shadow map size, particle count, marching-cubes grid resolution, or switching visual presets away from `parity`.
4. Substituting custom hand-written WebGPU shaders not shipped in Three.js r186.
5. Double-applying an optimization already controlled by the upstream example (e.g. H1's `renderBundle` switch).
