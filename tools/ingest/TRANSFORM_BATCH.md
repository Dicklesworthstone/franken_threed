# Source-derived world-transform batches

Ordinary application builds with `specializeNumeric: true` can run guarded
Object3D descendant updates in one synchronous Wasm transaction. The pinned
Three.js r186 core supplies the actual matrix composition, pivot adjustment,
matrix multiplication and dirty/force propagation arithmetic. Both
`updateMatrixWorld(force)` and
`updateWorldMatrix(updateParents, updateChildren, force)` use that same kernel.

Both the pinned built core and direct `three/src/*` imports participate. Source
modules keep their original constructors, prototypes and module identities;
each `Object3D` transaction binds its actual imported `Matrix4`. The compiler
verifies the source bytes for both arithmetic owners, and pinned vector,
quaternion and descendant-class modules supply their own allocation and method
witnesses. Mixed source/core graphs do not merge distinct class families.
Modified arithmetic owners or an unregistered constructor keep the original
JavaScript traversal, without inspecting an unknown constructor.

H1’s default render-bundle group can participate in its parent scene’s transaction.
The source module and both distributed WebGPU builds register the pinned
`BundleGroup` prototype against its inherited world-update methods. The group’s
`static` flag and `needsUpdate` setter retain their original behavior.

Ordinary lights (including light probes and rectangle lights), lines and their
loop/segment variants, points, sprites and LOD objects can share the same
transaction with meshes and groups. Their pinned class modules register the
inherited Object3D transform methods; method identity, prototype ancestry and
source-family guards still apply on every call. Camera and SkinnedMesh classes
retain their original methods, including their additional world-update effects.

An observable child no longer excludes all its ordinary siblings from batching.
After the whole-subtree guard refuses, the original child loop can execute
contiguous spans of complete, guarded subtrees. Each successful span publishes
before the next camera, skinned mesh, getter, override or other source operation.
Following spans reread the current parent matrix, child slots, topology and
numeric state after that operation. A callback therefore sees completed earlier
matrices and can change the later work without losing its effects.

The loop retains its original captured child array and child count. Appending a
child does not extend the current traversal; replacing `children` does not switch
the in-progress loop to another array; shrinking it preserves any source error
at a subsequently missing slot. Child force stays local to its own subtree.
Exceptions stop at the same source operation. A failed speculative kernel
publishes none of that span and retains the remaining source loop, without
replaying already committed spans or callbacks.

The selective method keeps its ancestor updates and owner update in their
original JavaScript positions. Only its descendant loop is replaced, and only
when the source's `updateChildren === true` branch runs. Each descendant is
checked against the method the source would call; overriding the other method
does not create an observation or block the batch.

## Repeated automatic updates

When every descendant has both automatic matrix flags enabled, a subsequent
whole-subtree call can reuse the previous resident local and world matrices.
Admission still checks the current hierarchy, methods, writable cells, numeric
inputs, pivot presence and parent world matrix. A changed row invalidates
its descendants. Signed zero is significant and NaN inputs always force
arithmetic.

The generated kernel reads changed row indices from its workspace. The shared
Rust runtime packs the affected branches into one call when at most half the
rows need arithmetic. Busier updates use a dense transaction. For pivot-free
automatic updates, unchanged parents can share the external argument when
their cached world matrices match cell for cell, including signed zero.
Their public objects and matrices stay distinct. The compact Rust export
accepts 11 doubles per row (position, quaternion, scale and parent index).
The adapter opts into a nine-double reply when every computed world matrix
matches its local matrix bit for bit. With an identity external parent and
identity transforms on all referenced ancestors, dense and sparse packets
can send just seven doubles per row (quaternion and scale). The adapter
checks the translations and Rust writes the nine basis elements directly
if the composed elements are finite and contain no negative zero.
Otherwise Rust multiplies the matrices and compares the actual bits.
If any row differs or the caller omits the opt-in, each
row returns 25 doubles (nine local basis elements and the entire world matrix).
The adapter uses the original XYZ and the constant bottom row to complete
each local matrix and publishes two distinct matrices in either case. Input
and output share one private JS buffer. Earlier compact bindings return all
32 matrix elements in an independent buffer. Sparse
packets remap parent indices within the packet and scatter results back into
the original preorder.

The general Rust export carries 51 doubles each way. It handles pivots,
multiple external parents and packages without the compact export. The first
branch uses the external parent argument. Each additional unchanged parent
whose world differs from that argument supplies a cached world matrix in a
manual row. The adapter counts recomputed
objects in `rustObjects`, the compact subset in `rustAutomaticObjects` and
additional parent rows in `rustParentRows`.

The public matrix arrays can change between calls. On reuse the adapter checks
each output cell, repairs external edits from the previous calculation and
clears dirty flags. A stable H1 scene can therefore skip one Wasm dispatch and
128,096 descendant matrix-cell assignments across its 4,003 nodes. The owner
still runs its source update. The cache uses the existing resident workspace,
retains no scene objects and applies to a single most recent whole batch per
kernel. Manual matrix modes and partial sibling spans use their normal paths.
`reusedCalls` and `repairedMatrixCells` appear in the diagnostics on the
first successful reuse.

## Public state and pivot behavior

The transaction rebuilds a depth-first view of the current hierarchy. Insertion,
removal and reparenting are observed on the next call. Local and world matrices,
their backing arrays, and public vectors retain identity. Results and dirty
flags are published before returning, so cloning, serialization and synchronous
world-space queries see the current state.

An ordinary `Vector3` pivot uses the exact source translation adjustments after
composition, preserving Number operation order. Pivot values may change between
updates; replacing a pivot or setting it back to `null` needs no separate API.
Manual local matrices do not read the unused pivot. Negative/zero scales,
nonfinite Numbers and signed zero keep their source arithmetic.

Guarding uses existing allocation witnesses and own data descriptors. Unproved
objects, accessors, proxies, altered methods, aliased state, unwritable outputs
and unsupported numeric storage retain their original source operations.
Partial traversal checks numeric guards as each node is discovered, so a rejected
first child does not repeatedly scan the remaining siblings. Already performed
ancestor and owner effects are never replayed.

## Scope and checks

This remains a copying baseline that scans the hierarchy on every call. It does
not establish persistent dirty ownership, change the frame scheduler, replace
Three.js public objects, or claim a measured speedup. Runtime availability and
guards can select the retained JavaScript path on each call. Compiler reports
list the two public methods under `libraryKernels.transformBatches`.

```sh
node --max-old-space-size=256 --test --test-concurrency=1 \
  tools/ingest/transform_batch.test.mjs \
  tools/ingest/transform_batch_source.test.mjs \
  tools/ingest/transform_batch_application.test.mjs
```

The suite compares public matrices and observations against unmodified r186,
including mixed update flags, parent/descendant selection, dynamic topology,
pivot mutations, mixed native/custom barriers, callback mutations, exceptions
and budget failures after previously committed spans. Its application
case executes relocated output with and without WebAssembly. These are CPU/Wasm
equivalence checks; browser/GPU parity and hardware throughput are separate
requirements.
