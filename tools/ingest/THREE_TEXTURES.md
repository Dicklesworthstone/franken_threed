# Source texture residency

`createGpuThreeTextures(device, {three})` realizes source-owned r186 textures on
an explicitly borrowed WebGPU device. It does not fetch image URLs, decode files,
replace a source image or install a frame loop. The owner exposes synchronous
`prepare(textures)`, `update(textures)`, `binding(texture)`, and `retain(textures)`,
as well as `whenIdle()` and `dispose()`. Source decoding/loading must finish and
`texture.needsUpdate = true` must be set before first admission.

```js
const owner = createGpuThreeTextures(device, {three: THREE});
owner.prepare([texture]);
const {view, sampler} = owner.binding(texture);
// Bind view/sampler to the existing renderer. Later, before the next draw:
texture.image.data[0] = 128;
texture.needsUpdate = true;
owner.update([texture]);
// Submit draws before uploading the next source version.
await owner.whenIdle();
owner.dispose(); // Does not dispose texture, its image, or device.
```

## Data and sampling

Unsigned-byte DataTexture R, RG and RGBA storage maps to native unorm formats.
Both fixed, unshared `Uint8Array` and `Uint8ClampedArray` views, including
canvas `getImageData().data` from another window, provide the same byte storage.
Switching between these views preserves the last accepted pixels outside
requested row updates.
RGBA sRGB textures use an unorm upload texture and sRGB sampling/render views;
the encoded source bytes are not gamma-converted on the CPU. Linear-sRGB and
NoColorSpace are sampled as linear numeric channels. The WebGL-compatible
profile honors unpackAlignment and optional flipY without mutating source
arrays. For unsigned-byte RGBA data, `premultiplyAlpha` truncates each
encoded color byte times alpha divided by 255, preserving the alpha byte.
This applies to each uploaded face, authored mip and requested row range.
Generated mips use the resulting GPU pixels. Other typed formats still
require an explicit conversion profile for WebGL premultiplication.

Already decoded HTMLImageElement, HTMLCanvasElement, OffscreenCanvas and sRGB
ImageData use WebGPU external-image copies with the requested flip and alpha
premultiplication. This is the browser-managed **sRGB external-copy profile**,
not an assertion of raw embedded-profile equivalence with every WebGL image
upload. Wide-gamut/raw decode requirements can keep using caller-owned bindings.
The WebGL-compatible 2D path uses decoded ImageBitmap orientation and straight
alpha, including the default `ImageBitmapLoader` decode (`premultiplyAlpha: 'none'`).
It ignores public `flipY` and `premultiplyAlpha` on those bitmap levels. Private
bitmap captures of a mutable canvas still apply the canvas upload flags.
An ImageBitmap does not expose its decode options. Translucent bitmaps decoded
with premultiplied alpha can therefore differ from WebGL on this path.
WebGL cube bitmaps still require both flags false. The native WebGPU path
applies both public flags at copy time. Video, float, depth,
cube/array/3D, render-target, external and compressed textures also retain their
separate paths. These are implementation boundaries, not removed project goals.

All six source minification filters, nearest/linear magnification, clamp/repeat/
mirrored-repeat and admitted anisotropy are mapped to native samplers. In the
WebGL-compatible profile, mipmapped
filters require a complete pyramid. A nonmip filter clamps LOD to zero. Unsupported
anisotropic nearest minification is rejected rather than silently changed.

Authored DataTexture mip arrays include level zero. In the WebGL-compatible
profile, source generation must already be disabled. Generated pyramids use GPU render passes,
sampling each previous level into the next. sRGB mip filtering occurs through
sRGB views. The downsample profile is the same linear fullscreen pass used by
the existing glTF texture path; this is not a promise of byte-identical native
WebGL generateMipmap output, which needs native conformance measurements.

### Native WebGPU upload profile

The native renderer enables `nativeMedia: true` on this owner. Typed 2D,
array, volume and cube data use tightly packed rows regardless of
`unpackAlignment`; `premultiplyAlpha` has no effect on typed bytes. Both source
properties remain unchanged. Native ImageBitmap external copies instead apply
the requested `flipY` and `premultiplyAlpha`, as the pinned source does.

Native data arrays support `flipY`, including selected `layerUpdates`: rows
reverse within each requested layer, selection order is preserved, and
unrequested layers retain their accepted GPU contents. The owner uses at most
one private slice and never mutates source pixels. Source-invalid volume flips
and array formats that the source flip pass cannot filter/render remain refused.

Native samplers use the source's LOD range of 0–32. Anisotropy is enabled only
when minification, magnification and mip filtering are all linear; other filter
combinations retain anisotropy 1. Incomplete authored mip chains are admitted
and suppress generation without changing `generateMipmaps`. Typed authored 2D
and cube uploads preserve the pinned helper's unusual flip behavior: each mip
upload flips level zero again, so only the base level changes orientation,
according to the total number of uploaded levels. Higher mip rows stay intact.

`three_texture_native_uploads.test.mjs` compares upload layouts, sampler
descriptors and external-copy flags with the unchanged pinned WebGPU helpers,
then checks bytes, selected-layer updates and queued version ownership using
the existing recording device. It does not establish browser pixel parity.

## Packed HDR source data

`RGBFormat` with `UnsignedInt5999Type` or `UnsignedInt101111Type` uses
`rgb9e5ufloat` or `rg11b10ufloat`, respectively. DataTexture, DataArrayTexture,
Data3DTexture and data-backed CubeTexture inputs retain their original Uint32
words: each RGB texel occupies four bytes, including row offsets, layer updates,
authored 2D/cube mip levels and residency budgets. No CPU expansion to three
floats, precision conversion or source-array rewrite occurs. Color space must
be `NoColorSpace` or `LinearSRGBColorSpace`.

Both packed formats provide filterable floating-point samples without the
`float32-filterable` feature. Sampled RGB11F uploads do not require
`rg11b10ufloat-renderable`; generated RGB11F mip chains require that feature on
the supplied device. RGB9E5 is never allocated with render-attachment usage and
requires authored mip levels when mip filtering is requested. Source arrays and
volumes keep their existing base-upload/mip-generation contract.

Native node graphics retain the pinned source's texture declarations and
sampling code. Queued draws own their captured packed words; unrequested CPU
edits remain GPU-stale, and partial array layers compose from the preceding
accepted version. Native 2D requests upload the full image and preserve
`updateRanges`, matching the pinned native uploader. WebGL partial packed RGB
updates remain outside the RGBA row-update profile.

This is new WebGPU texture execution with retained JavaScript command
preparation and source shader construction, not a Rust rewrite or a speedup
measurement. The focused `three_texture_packed_hdr.test.mjs` and
`three_renderer_packed_hdr.test.mjs` suites check uploaded words, source WGSL,
queued histories and allocation capabilities with recording devices. They do
not establish browser pixel parity.

## Studio generated mipmaps

The routed renderer enables `texture.visualConditioning` for enhanced
scenes, including automatic Forward Studio. Parity leaves it off. These
filters apply only to generated levels of eligible 2D RGBA8 textures.
The application image, level zero and authored mipmaps keep their ordinary
upload semantics.

**Hard cutouts.** Transparent texels contribute less RGB when filtering
an alpha-tested color map. With clamp, repeat or mirrored repeat, the JavaScript
Kaiser filter handles full DataTexture uploads and readable decoded
masks of up to 16,384 pixels. For typed data, the filter excludes
padding between rows and any bytes beyond the last texel.
The filter divides the weighted color by the full filtered alpha before
clamping it to a byte. This keeps a solid foreground color consistent
at edges where the Kaiser weights would otherwise brighten it. When every
texel passes, the filter averages RGB directly so negative filter weights
cannot turn a visible foreground pixel black at a low cutoff.
A search adjusts quantized alpha toward the base level's
coverage at the shader's float32 cutoff. Linear sampling estimates the
area between texels. Nearest sampling and single-texel levels use discrete
coverage. Coarse levels can only approximate the original shape.
Mirrored seams reflect the filter taps around the texel boundary on each
mirrored axis. A GPU pass handles larger decoded images or those unreadable
as 2D pixels. It weights RGB by alpha and
keeps the ordinary bilinear alpha without an image readback.

Texture clones using the same hard cutoff can share filtered levels
even with different UV transforms. A different cutoff or ordinary use
of the source restores ordinary filtering for the whole group.

For small masks the owner keeps up to 64 KiB of accepted level-zero
bytes per eligible residency. A cutoff change or the removal of a
conflicting consumer can then restore coverage without a source upload.
Small nonopaque DataTexture and ImageData color maps can also recover
coverage when a material first enables alpha testing after upload.
Other newly eligible masks use the GPU color filter on resident pixels.
Larger typed masks can retain the original filtered chain under the
shared allowance described below. During a cutoff change they use the
GPU color filter. Returning to the original cutoff restores the saved
levels, even if the application has unsubmitted edits. For either size,
an identical upload with the same cutoff and saved pixels can keep the
mips and still invoke the upload callback. A matching full typed upload
while alpha testing is off keeps the saved chain for later use. Partial
updates and explicit GPU writes invalidate the saved bytes.

**Roughness.** A linear roughness map can fold tangent-space normal
variation into green. Linear RGBA8 normals supply XYZ directly. For
RG8 DataTexture normals, both the upload filter and the GPU mip pass
recover positive Z from XY before computing directional variation.
Both maps need matching dimensions, UV channel,
transform, wrapping and orientation. Each normal scale component must have
unit magnitude. Directional variation contributes less than isotropic
variation. Packed occlusion and metalness channels retain their usual
filtering. On the Forward Studio core path, a verified opaque and
unused alpha channel can carry the normal variance separately. This lets
each material scale its own roughness before adding the variance, even
when several materials share the map.

- Two complete DataTexture uploads in one batch use the JavaScript
  Kaiser filter in either order. A single-level normal map is sufficient.
  Matching power-of-two maps pass each completed pair of rows to the next
  level. Other sizes share a row of prefix sums across levels and weight
  each normal and its directional moments by the area it covers in the
  output texel, measured directly in the original map. Neither calculation
  needs a full image of decoded normals. The JavaScript Kaiser pass for
  both roughness and cutouts also recycles horizontal rows after their
  final vertical sample, including samples across a repeating edge.
- The owner reserves up to one eighth of the texture budget for typed
  pairs and large typed cutout chains combined. For pairs with a side
  longer than two texels, it keeps the accepted base pixels when both
  fit. A resident normal counts once across all roughness maps that
  share it. When the pairing and saved bytes match,
  a single-map upload leaves the derived levels in place and still
  notifies the application. A matching normal upload still writes
  level zero but can keep its ordinary mips. The same applies to
  repeated ordinary uploads while a pair or cutout is inactive.
  A changed full typed upload updates the saved base in place, even
  while pairing is paused. Later comparisons use those accepted pixels.
  A partial upload or native write invalidates the affected snapshot.
  For pairs up to 16,384 texels, a change to one
  map can also reuse the saved companion for Kaiser filtering. Larger
  single-map edits use the resident GPU filter. When the accepted
  packed base is available for comparison, the GPU rewrites only the
  affected channels of a still-active pair. Editing occlusion or
  metalness alone keeps roughness and variance intact. Editing roughness
  can keep independent variance in alpha when the base is still opaque.
  With a saved RGBA normal base, an alpha-only edit updates the normal
  texture without invalidating variance from unchanged directions. If both
  maps upload identical bytes in one batch, either order can preserve
  the existing levels unless a callback needs to see the intermediate result.
- For larger typed pairs, spare space in the same allowance can hold
  the derived roughness levels. A temporary change in normal strength,
  UV alignment or shared use restores ordinary filtering. Once eligible
  again, the pair can recover the original channels if the normal residency
  and variance channel still match. For a partially edited map, recovery
  writes the saved levels and rebuilds only the edited channels from GPU
  level zero. This costs one write per saved level in addition to the
  masked mip passes. Only a change to folded roughness needs the normal
  again. Re-uploading both maps unchanged preserves this mix of footprints
  even when an upload callback requires ordinary levels in between.
  Changing normal directions or retiring a normal releases its dependent
  chains. Remaining optional levels yield space to accepted bases and
  cutout chains first.
- Decoded images and mixed image/DataTexture pairs use the GPU.
  Each roughness level incorporates the spread between directions at
  the preceding normal level. Odd dimensions use area weights for normal
  statistics and independently stored variation. For example, reducing
  five texels to two gives the first output weights of 2/5, 2/5 and 1/5.
  Both outputs include half the middle texel. Authored channels keep
  their bilinear footprint. This estimate can differ from the full-resolution
  calculation, particularly for uneven footprints. If roughness arrives
  first, the owner can wait for the normal and generate the chain once.
  Upload callbacks still see complete levels in the original order.
- When the owner cannot restore or recompute the pair, a single-map update
  or a change back to unit normal strength uses the resident GPU levels.
  A normal-only refresh preserves packed channels outside the derived
  channel. The GPU estimate can differ from the original Kaiser result.
- For a single-level normal or an uneven reduction, the roughness pass
  can write its mean direction to a second attachment. The next pass
  samples that temporary level. An RGBA8 attachment can also keep the
  original green so subsequent levels can separate authored roughness
  from added variance. RG8 normals can use two-byte storage when space
  is tight or the variance already lives in a separate channel.
  These levels are released after submission. The public normal map
  retains its ordinary levels. If temporary levels exceed the remaining
  texture budget, the GPU uses the public normal chain when available.
  A base-only normal can instead use the CPU Kaiser filter when both
  accepted typed bases are still available. Otherwise the texture keeps
  ordinary roughness mips.
  An explicit GPU write to a map prevents the owner from
  treating it as a generated chain until a fresh upload.

Decoded sources include HTML images, ImageBitmap and ImageData. Canvas,
video, partial row updates, premultiplied inputs, nonmip destinations and
conflicting uses keep ordinary filtering. Cutouts also exclude blending,
vertex colors, separate alpha maps, alpha hashing and alpha-to-coverage.
If a use becomes incompatible, the owner restores the ordinary chain from
GPU level zero without exposing unrequested CPU edits or replaying the
upload callback. The diagnostic `conditionedUploads` counts filtered chains,
including regeneration from resident images.

In the WebGL profile, source sharing and wrap modes follow the last
accepted upload. Assigning a new source or changing a wrap mode affects
filtering when the texture requests an update. UV transform changes take
effect on the next draw.

## Source history and lifetime

Texture objects sharing a Source and complete upload/sampling description share
one native allocation. Different transfer/filter/upload domains never alias.
A source-only version bump does not force a previously acknowledged texture
version to upload; setting texture.needsUpdate follows the normal source API.
Unrequested CPU changes remain GPU-stale. Each upload-domain resource tracks its
own source generation, preventing accidental cross-domain acknowledgment.

RGBA partial updates admit normalized bytes, half/float values and signed/unsigned
8-, 16- and 32-bit integers. They execute the pinned uploader's component-to-pixel
rounding, in-place row-local merging and range clearing. Source offsets preserve
typed-array view offsets and byte-aligned row padding. Only the explicit
RGBA8 premultiplication above changes values. Row-crossing/unsupported ranges
are rejected before writes. The WebGL flip operates within each uploaded
rectangle, so a one-row patch keeps both its source and destination row
even when the full image was flipped. Only requested source pixels are published; an
initial partial upload leaves the other native pixels zero-initialized. Mips
are regenerated from GPU state after a partial update, not stale CPU neighbors.

The native WebGPU profile follows a different pinned DataTexture rule: a
requested version uploads the complete 2D image and leaves WebGL `updateRanges`
untouched. Its ordinary texture copies use that same accepted upload history.

Source generation is acknowledged before onUpdate(texture); texture version is
acknowledged after it. Callback exceptions retain successful writes and source
acknowledgment, not a fictitious rollback or repeated callback on retry. Reentrant
updates/disposal are refused. The stricter automatic scene integration rejects
custom upload callbacks before using this explicit owner.

Automatic WebGL-authored scenes enable `webglVersioning: true` on this owner.
For ordinary textures and frame-callback video, that profile retains each
Texture's accepted source, storage and sampler description until its
Texture.version changes. Versionless wrap/filter, image, Source, dimensions or
mip edits remain GPU-stale across inspection, preparation and draws. A requested
`needsUpdate` revalidates the current description, and disposal followed by
preparation admits current source state again. Source aliases retain shared
pixels and independent sampler histories. Cached descriptions contain metadata
without retaining obsolete image or mip upload arrays.

A WebGL video using `requestVideoFrameCallback` remains on the automatic default
binding until its first source version request, from a frame callback or an
explicit `needsUpdate`. Subsequent unrequested media and sampler changes retain
the accepted frame. Cache reuse checks the current image and the built-in
update hook: replacement with fallback media still invokes the source's
existing version-requesting hook after admission, and switching back retains
the latest accepted fallback frame. The owner installs no media callbacks and
does not control playback. The default/native video profile is unchanged.

Without that profile, sampling/storage/source identity changes require
prepare(). New allocations are charged before old ones retire, so the peak
budget is bounded. Defaults are
128 MiB total texel/mip storage, 256 texture identities and 16 million pixels per
image. Temporary flipped row copies are at most one admitted base/mip image.
Driver/native object overhead is not reported as exact bytes. Source dispose
releases that identity's reference; siblings survive, and prepare can recreate
the disposed identity. retain() prunes unused ownership without source mutation.

Allocation/view/sampler/write/mipmap errors, rejected scopes, queue completion
failure and device loss terminate residency and release owned native resources.
Invalid inputs/budgets are recoverable. whenIdle observes cumulative native
validation and completion. Disposal ends a pending owner wait without claiming
to cancel work already submitted to the device.

## Native texture color spaces

The native sampled profile (`nativeMedia: true`) accepts color spaces registered
with the supplied module's `ColorManagement`, including Display-P3, linear
Display-P3, linear Rec.2020 and extended-sRGB with their source addon definitions.
It uses the pinned `WebGPUTextureUtils.getFormat` transfer rule: registered
sRGB transfers select sRGB views for RGBA8 and compressed formats that have one;
linear transfers select linear views. HDR, R/RG, normalized integer and compressed
formats without an sRGB variant retain their source raw format. Source bytes and
the public `colorSpace` remain unchanged, including when color management is
disabled. The retained native shader graph is unchanged; this adds no implicit
conversion between color primaries. The external-image copy profile above and
the WebGL-compatible texture admission remain separate.

`three_texture_color_spaces.test.mjs` compares these formats with the pinned
source helper and checks exact bytes, shared residency and loading defaults for
2D, array, volume and cube textures. These recording checks do not establish
browser pixel parity.

## Native sampled texture copies

Native `renderer.copyTextureToTexture()` accepts ordinary sampled textures as
destinations for matching, uncompressed base-level 2D copies. DataTexture and
ready decoded-image destinations retain GPU patches without changing their CPU
pixels or public versions. The first write detaches shared Source storage once;
other Texture aliases keep their accepted pixels. Later patches reuse the
residency and encode only the requested rectangle, with no CPU readback or
per-copy submitted-work fence. Public `waitForGPU()` retains validation and
completion responsibility.

Ordinary 2D material maps select the existing native sampled owner from their
first draw, including maps whose loaders have not completed. A version-zero
texture binds the pinned source's one-texel default without reading pixels or
calling `onUpdate`; a requested `dataReady: false` version allocates full empty
storage and follows the source callback boundary. Loader completion requires
`needsUpdate`, and earlier queued draws retain their accepted default or empty
allocation. Object-space normal maps and Phong's nonuniform normal scale use
the same source-built material shader before and after loading.

This shared history also lets a future copy preserve uploaded pixels even after
unrequested CPU edits or Source replacement. Scene companions share that
capture path; scenes without these maps keep their existing selection. Static
bundles observe accepted GPU writes while preserving their sampler bindings.
New sampler bindings observe current parameters; existing bindings update when
their Texture version requests it. Filter edits preserve a program's constructed
texture-load or sampling choice until material invalidation; incompatible graph
and layout changes still trigger the existing checks. Decoded-image capture
waits for immutable bitmap pixels before allocating or uploading storage.

After loading, replacing an ordinary native 2D texture's `Source` also requires
`needsUpdate` before it changes the accepted GPU storage. An unrequested
replacement can still be empty or incomplete without erasing the earlier
pixels or replaying `onUpdate`. Disposal ends that accepted residency, so reuse
captures the current source again even when the public version did not change.

`three_renderer_pending_maps.test.mjs` checks these first-draw routes against
the pinned source WGSL and `Textures.updateTexture` allocation/callback policy,
including queued loading transitions, unchanged-version image/Source edits,
map removal and disposal. Its recording device establishes upload and binding
behavior; it does not execute browser loaders or measure rendered pixels.

Ordinary destinations with mip chains, compressed/layered/cube storage, media
lifetimes, or the WebGL-authored renderer surface remain outside this copy
profile. Run `node tests/e2e/webgpu_renderer/native_sampled_copy.mjs` for pinned
source comparisons covering data, images, aliases, bundles and prior uploads.

## Evidence

`F3D_THREE_ROOT=/path/to/pinned/three node --test tools/ingest/three_textures.test.mjs`
executes the actual source Texture classes and complete retained WebGLTextures
uploader from commit `148ef33ecb6d2502ff796d4554abd1549c95d519`. Eighty deterministic
update frames compare byte histories, source range mutations, callback traces
and requested/unrequested wrapping and magnification changes. Automatic binding
regressions also cover shared Source uploads, source/mip replacement, disposal
and callback acknowledgment. A second differential executes the actual pinned
VideoTexture and WebGLTextures to compare first-frame admission, upload and
sampler histories, explicit source replacement and fallback-media transitions.
The scalar-format differential additionally compares partial first allocations,
padded source rows, nonzero typed-array offsets, unrequested edits and range
mutation across all nine RGBA storage profiles. Native WebGPU regressions retain
its separate complete-image upload rule and unconsumed source range array.
Its media boundary records submission parameters; browser decoding and frame
pixels are not executed. Other tests cover pooling, sampling, mips, external-copy descriptors, exact
budgets, native errors, disposal and pending completion. The device boundary is
a byte/command recorder: mip shaders and external-image conversions are not
executed in those tests. No native pixel parity or measured speedup is claimed.
