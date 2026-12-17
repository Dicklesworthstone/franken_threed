# Native modules in single-HTML exports

`packHtml` closes the static module graph of an already emitted application.
The ordinary multi-file build is not modified. This is retained-JavaScript
packaging (F3D-10), not a renderer, compiler specialization or speedup claim.

For sources of 512 KiB or more in the document's module graph, the single HTML
file embeds the bytes and creates a short, document-local Blob URL for each module identity.
This lets Chromium link multi-megabyte renderer bundles. Static imports,
dynamic imports, directly loaded modules and module preloads share the same
URL for a given identity. When that bootstrap is already present, imported
text modules of at least 65,535 bytes can also use Blobs if the encoded
entry is smaller. This avoids wrapping Base64 loader tables in Base64
again. Direct script tags and preloads under 512 KiB keep their data URLs,
including when another module imports the same file. If the hosting
server supplies a Content Security Policy, it must allow the generated inline
bootstrap and the module URL schemes used by the document.

## Startup memory

For each large text module the packer compares the size of script-safe JSON
strings with Base64. It escapes non-ASCII characters so a page opened from
disk without a declared encoding still reconstructs the original UTF-8.
It uses text when smaller and when each 65,535-byte
slice is complete UTF-8. This avoids encoding embedded Wasm and assets twice.
`blobModules.textBytes` counts the original UTF-8 bytes carried this way.
Binary modules, split characters and text that expands too much when escaped
use Base64. Only this path allocates the shared 65,535-byte decode buffer.
Both paths snapshot each slice as an immutable Blob and check its length.
The import map retains one URL per module identity for later imports.
Equal transformed text with the same MIME type can share one immutable
Blob. Its URLs still evaluate separately and can be revoked independently.
`blobModules.moduleCount` counts URLs, while the byte and chunk counts
describe the stored bodies. The startup estimate charges decoded modules
and their source strings separately for each identity.

`application.single_html.startupMemory.payload` itemizes a build-time
estimate. `estimatedPeakPayloadBytes` sums the following costs as if they
were live together, including lazy modules.

- The HTML, inline scripts and styles, text and Base64 chunk literals and transformed
  script sources each occupy two bytes per UTF-16 code unit.
- Each document module, worker script and local asset identity contributes
  its decoded file size once. Each external classic script tag contributes
  its rewritten script size. `decodedWasmAssetBytes` counts separate Wasm
  assets and Wasm responses in the generated loader table.
- Loader URLs with the same MIME type and bytes can share an encoded body.
  Each logical URL still contributes one decoded response to the estimate
  because the application can retain them independently. `decodedLoaderAssetBytes`
  counts the non-Wasm responses. Other binary literals inside JavaScript
  count only as script content.
- Base64 modules add a shared decode buffer and one temporary binary string
  for the `atob` fallback. Both costs are zero when no Blob needs Base64.

Engines can share string and Blob storage or make additional copies. This
estimate gives neither a lower nor an upper bound on process memory.
`measuredPeakBytes` stays null at build time. Wasm linear memory, image
decoding, transcoding and GPU resources depend on the running application.

## Asynchronous module initialization

Application builds preserve top-level `await` and `for await`, including in
imported dependencies. Modules with asynchronous evaluation and their static
importers keep separate chunk boundaries so a lazy library import cannot wait
on the entry that is awaiting it. Synchronous sibling modules still execute
while an earlier dependency is suspended, including when a sibling resolves
that dependency's awaited Promise.

The native module loader owns evaluation order, live bindings, singleton identity
and initialization errors in both relocated builds and packed HTML. Genuine
source-level evaluation deadlocks remain source deadlocks. Asynchronous graphs
may emit additional chunks; ordinary synchronous builds keep their existing
bundling behavior. `bundler_async.test.mjs` exercises emitted files and packed
module maps with the original source and output directories made unavailable.

## Rust uniform allocation in routed applications

Supply a `wasm-bindgen --target web` package built from `f3d-runtime` to enable
Rust-owned program uniform page allocation in an admitted renderer route:

```sh
node tools/ingest/cli.mjs app/index.html --build-app dist \
  --route-webgpu-renderer --specialize-rust-core --rust-wasm-pkg out/browser-probe \
  --pack-html standalone.html
```

The package must contain `f3d_runtime.js`, `f3d_runtime_bg.wasm`, and the
`WasmUniformPageAllocator` export. The generated application imports and
initializes this module on its first native `renderer.init()`; subsequent
routed renderers share that initialization promise. Importing Three.js,
constructing a `WebGPURenderer`, CPU-only code, and exact-backend constructions
do not initialize Wasm. The WebGL-surface adapter uses the asynchronous startup
it already begins during construction. An incompatible package rejects the
asynchronous initialization.

The ordinary build includes the module and its binary as relocatable assets.
Standalone packing embeds this lazy dependency and its Wasm bytes along with the
rest of the closed application graph. No source package directory is needed at
runtime. The build report distinguishes `runtimeIntegrated: true` from merely
copying an optional package (`implementationOwner: "packaged-wasm-not-executed"`).
Its `singleWasmInstance` assertion is scoped to the generated routed renderers.
Allocation covers ordinary fixed materials as well as authored ESSL/native-node
programs and their auxiliary passes. Fixed draws use the Rust-selected offsets
for dynamic bindings and storage instance indices, including cached bundles.
GPU buffers, uniform bytes, command preparation and queue submission retain
their existing JavaScript owners; this option does not establish renderer-wide
Rust ownership or a measured speedup.

The JavaScript API accepts the same options as `specializeRustCore: true` and
`rustWasmPkgDir`. Set `requireRustWasm: true` to reject a missing package while
building; otherwise the report records `wasmBundled: false` and the existing
JavaScript allocator remains active.

## Live Inspector extensions

The r186 Inspector lets an application change an extension's URL at runtime.
To embed its built-in extensions and keep that live import available, build a
networked HTML page:

```sh
node tools/ingest/cli.mjs upstream/three.js/examples/webgpu_performance_renderbundle.html \
  --build-app dist --pack-html renderbundle.html --networked-imports
```

Both built-ins still load on demand. A custom relative URL uses the original
Settings module's location relative to the served page. Serve custom modules
and their dependencies at those authored locations. Global bare names mapped
directly to local ES modules in the bundle expose their complete exports to
live plugins. For H1, `three` and `three/webgpu` resolve to the same embedded
module and `three/tsl` uses the matching TSL module. A plugin therefore shares
the application's renderer and math constructors. Other source import-map
entries, including prefixes and scoped overrides, retain their host routes.
The report labels this deployment `networked-html`
and counts open absolute URL import sites. Strict standalone packing continues
to require closed module imports. The packed page retains the source renderer
and the Inspector's external TSL Graph editor service.

## Applications with origin-root URLs

Declare the local directory that corresponds to the browser origin root when an
application uses paths such as `/assets/main.js`, `/models/scene.gltf` or
`/workers/decoder.js`:

```bash
node tools/ingest/cli.mjs site/pages/demo.html --document-root site \
  --build-app dist --pack-html demo.html
```

The emitted HTML is `dist/pages/demo.html`. Serve `dist` at the origin root so
that `/assets/...` continues to mean the same application resource. Moving the
entire output directory to another origin root is supported; mounting it under
an arbitrary URL subdirectory requires the application's own URL changes. The
single packed `demo.html` can move independently of its source and build trees.

The `documentRoot` option is shared by `buildModuleGraph`, `bundleWithRollup`,
`buildApplication`, worker graph APIs and `packHtml`. Module entries, static and
bounded lazy imports, import-map keys/targets/scopes, module URL assets, HTML
resources, CSS imports/URLs, finite native GET requests and closed worker graphs
use the declared root. Pinned Three.js loader discovery includes rooted resources
and model sidecars; standalone preparation retains their original logical URL
bases even when the source HTML was nested. Both the ordinary build and standalone
packing support local `<base href>` paths, including root-relative paths when
`documentRoot` is declared.

Standalone packing preserves the original base elements, their target attributes,
and browser-owned navigation. The first `href` supplies the base for inline module
imports, import maps, markup, inline CSS, finite document fetches and string worker
URLs. Imported modules and external stylesheets retain their own resource bases.
Directory and file-shaped bases, queries, fragments and ignored later base elements
are supported. The effective base must precede scripts, styles and URL-bearing
markup: earlier execution or resource loading could observe a different base.
Remote bases, escaping paths and runtime base mutation still require ordinary
deployment. Packing does not create navigation destinations or reproduce live
HTTP behavior.

The packer's `rootDir` remains its independent read boundary. A direct API call
for nested source HTML should declare both mappings explicitly:

```js
packHtml('site/pages/demo.html', 'demo.html', {
  documentRoot: 'site',
  rootDir: 'site',
});
```

The CLI supplies this read boundary for `--document-root`, and switches both
roots to the emitted directory when building before packing. Mapped resources
must remain within the declared root both lexically and after following
symlinks. Normal installed packages and explicitly relative module dependencies
outside that directory retain their existing resolution rules. URL queries and
fragments keep their module identities. Protocol-relative and explicit remote
URLs retain their host routes; this option never downloads them. Omitting the
option preserves the existing local path and host-resource behavior.

CSS discovery is shared by ordinary builds and standalone packing. It includes
`url()`, `@import`, and quoted image candidates in `image-set()` and
`-webkit-image-set()`, including CSS escapes and continued quoted URLs. Normal
builds preserve stylesheet bytes and copy the referenced files; standalone
packing embeds them while preserving density/type descriptors and import
layer, supports, and media conditions. Comments and ordinary CSS strings do not
create dependencies. Missing or escaping images remain build errors, and a
standalone export rejects remote image candidates it cannot embed.

## Native constructed stylesheets

Component and shadow-DOM applications can initialize a fresh native
`CSSStyleSheet` with finite `replaceSync(css)` or `replace(css)` source strings.
Ordinary builds copy the sheet's local image and font resources at their document
paths. Standalone exports embed those resources in the replacement argument,
including CSS escapes, `image-set()` candidates, encoded names and declared
origin-root mappings. Font and other non-image bytes stay opaque regardless of
their file extension; SVG images keep the existing nested-resource checks.

The supported initialization is a direct construction-and-call expression or a
private `const` sheet followed immediately by its initial replacement in the
same block. Constant sheet aliases may intervene. The sheet can then be adopted
by a document or shadow root, returned or published by the application. Finite
imported primitive CSS selectors use the existing module string proof. An
effectful intervening statement, control-flow edge, exported live binding,
changed native prototype, open source or later replacement of that sheet stays
on the ordinary host route; strict standalone packing reports `STYLESHEET_URL`.
This closes these initialization sites, not arbitrary later CSSOM edits.

The base is the document's base captured at construction, including an authored
HTML `<base>`; it is never the containing JavaScript module directory. Options
are absent/null or a plain literal dictionary. A `baseURL` member is null or a
finite string proven to resolve to that same document base. Distinct explicit
bases, getters/coercing values and recognized runtime document-base changes
require ordinary deployment. Constructor options are left in place, and no
getter is evaluated during discovery. CSSOM `replace` and `replaceSync` discard
`@import`; ignored import preludes, including malformed ones, create no file
dependency and remain untouched in the authored CSS text.

Only the replacement argument is mapped at its original evaluation point.
Receiver/method lookup precedes selector effects, each selector runs once, other
reads of the original CSS string stay unchanged, and native sheet objects,
`replace()` promises, `replaceSync()` return values, parsing and adoption remain
browser-owned. CSSOM `cssText` and computed URL observations expose the embedded
resource URLs, as with other packed stylesheets. No constructor, method, Promise
or CSSOM getter wrapper is installed. The focused execution tests compare source,
relocated and direct/build-packed applications with a recording CSSOM host and
real HTTP/data resource bytes; the existing browser fixture separately exercises
native shadow-root adoption, stylesheet image decoding and Promise identity.

## Native font loading

Finite `new FontFace(family, source, descriptors)` CSS source strings now carry
their local font files with document builds and standalone HTML. Source strings
may contain multiple `url()` fallbacks, `local()` font names and `format()` or
`tech()` options. Existing CSS URL escaping, document bases, declared origin roots,
encoded filenames and URL suffixes use the same resource mapping as stylesheets.
Font bytes remain opaque even when their filename has a stylesheet or model
extension. Source strings assembled around closed `new URL(..., import.meta.url)`
operands retain the existing module-relative asset route.

Ordinary builds preserve constructor source strings and copy their font bytes.
Standalone packing changes only the constructor's source argument, leaving the
original selector and family/descriptor expressions in order. Primitive imported
string selectors use the existing bounded module proof. Other reads of those
strings keep their original values. FontFace objects, `load()`/`loaded` promises,
FontFaceSet membership, validation and canvas/DOM text stay browser-owned; no
FontFace constructor or font-set wrapper is installed. Local font fallbacks and
format/technology decisions remain native.

Known native ArrayBuffer and typed-array sources remain binary inputs. Open source
values, replaced constructors/prototypes and source syntax outside this finite
CSS URL profile require ordinary deployment. Missing or escaping local font files
fail before standalone publication; remote font URLs retain the normal networked
route. This document-level analysis does not close arbitrary font sources or font
loading inside workers. It adds retained JavaScript resource packaging, not a
font decoder or rendering acceleration.

## Runtime imports in ordinary module builds

HTML applications with an import map and an open `import(name)` can keep the
browser's native module route. The build retains those callers at their original relative URLs,
copies finite exact local import-map targets and their known dependencies, and
preserves inline callers in the document. Import maps, document bases, scoped
selection, query/fragment identities, lazy errors and shared module instances
remain source-owned. An affected importer chain also stays native when rewriting
an already resolved target would apply an import map a second time. Unaffected
closed entries still bundle and share retained dependencies with native callers.
Applications whose discovered dependencies require compiler-only npm resolution,
package replacements or CommonJS stay on their existing bundler route.

The project frontend still supplies retained JavaScript bytes; valid external
script integrity metadata follows changed bytes. Optional missing, blocked or
syntax-invalid modules keep their native lazy failures. A failing frontend hook
or escaping local resource remains a build error. The retained module/asset walk,
including CSS and model sidecars, is bounded to 4,096 physical files and 256 MiB.
Document fetch resources keep their existing independent collection bounds.

Exact map entries are finite addresses, not proof that every possible runtime
name is known. Prefix mappings, remote targets and arbitrary relative names keep
their network routes; the build does not enumerate directories or fetch remote
modules. Serve the retained source paths and any additional live resources the
application selects. Strict standalone packing still refuses an open dynamic
import rather than claiming a complete single-file graph.

## Classic-only HTML applications

An HTML application does not need an ESM script entry. With only classic scripts,
graph ingestion returns an empty ESM root set and the build uses its existing
retained-script and resource closure. Inline/external scripts keep their original
global scope, execution attributes and repeated script references. Relative lazy
module dependencies, stylesheets and their assets are emitted as before. The CLI
can build and then pack this application without injecting a synthetic module.
These scripts remain source-owned; an empty module graph claims no renderer
substitution or numeric specialization.

Inline and external classic scripts can launch dedicated classic or module
workers through the existing worker graph. Finite literal/conditional URL choices
keep their selector and constructor-option effects. String worker URLs resolve
from the document base, including when the constructor lives in an external
script in another directory. Worker imports, repeated `importScripts`, JSON and
static worker resources use the same native realm closure as module parents.
The ordinary build retains script order, attributes and global declarations,
updates supported valid external-script integrity metadata when bytes change,
and preserves failed-integrity and open worker host routes.

Packing these documents adds one parser-ordered classic factory script before
the source scripts. Its private lexical declarations create and cache worker
Blob URLs lazily, without new global-object properties. Repeated external scripts
share those factories; each source script keeps its directive prologue, globals,
`async` and `defer` attributes. Direct document host rebinding, dynamic `with`
scopes and sloppy block-function host bindings retain their source ownership;
packing refuses unsafe factory substitution before writing output.

## Project transforms before bundling

The Node build API accepts the project's existing synchronous TypeScript, JSX
or other JavaScript frontend before module analysis and Rollup linking:

```js
await buildApplication('./src/main.ts', './dist', {
  transformModule(source, { url, sourceType }) {
    // frontend is the application's already configured transformer.
    return frontend.transformSync(source, { filename: fileURLToPath(url), sourceType });
  },
  specializeNumeric: true,
  routeWebGPURenderer: true,
});
```

Return a JavaScript string, `{ code }`, or `null`/`undefined` to retain the input.
`buildModuleGraph`, `bundleWithRollup` and worker-graph APIs accept the same
option. A build caches one normalized source per exact URL and module/script
kind; analysis, source hashes, renderer decisions, retained file copies and
emission use that same snapshot. Query and fragment identities remain distinct.
Inline module entries, finite lazy dependencies, module workers and classic
worker `importScripts` dependencies participate. External classic scripts also
use their normalized bytes; inline classic HTML scripts remain source-owned.
Unchanged retained scripts and JSON/binary resources preserve their bytes.

Installed and linked workspace packages can export `.ts`, `.tsx`, `.mts`,
`.cts` or `.jsx` sources through their normal `exports`, `imports` and browser
maps. The selected canonical URL reaches the same cached frontend before the
package format check. Return JavaScript explicitly to handle that source;
returning `null`/`undefined` leaves an unsupported package format rejected.
An explicit unchanged string is accepted, so a type-free source module does not
need a cosmetic edit. The hook must preserve the intended module semantics.
Application builds additionally compile the bounded CommonJS route below;
an unchanged frontend result does not hide remaining CommonJS dependencies.
JSON and binary package targets do not enter the JavaScript frontend.

The CLI loads an explicitly selected local frontend module:

```sh
node tools/ingest/cli.mjs --entry ./src/main.ts --build-app ./dist \
  --transform-module ./frontend.mjs
```

That module must have a named `transformModule` function export with the same
signature and return contract as the Node API. It may await frontend setup at
module scope; each transform call must remain synchronous. The option also
works for graph-only ingestion and with `--build-app --pack-html`. Standalone
packing without a build, animation export and individual kernel compilation do
not consume this frontend option.

Imports and assets keep their original filesystem URL bases. Frontend-generated
assets must exist at the referenced paths, and imports must remain resolvable
through the existing file/package/import-map resolver. This handoff does not
implement Vite virtual modules, arbitrary plugin resolution, a TypeScript
compiler, or a source-map merger. Diagnostics and graph spans describe normalized
JavaScript. An asynchronous frontend can complete its work first and return
cached code through this synchronous hook; returning a Promise fails before
output publication.

Native renderer routing requires unchanged Three.js library input. A frontend
edit to an admitted build/core module preserves that actual transformed library
and prevents native substitution. Exact loader and numeric-library recognition
continues to use source hashes. Unchanged pinned imports retain their original
module identities, so typed applications can select the existing native renderer
and numeric Wasm routes before bundling removes those boundaries.

The focused integration executes real TypeScript normalization, numeric Wasm
calls, lazy/live bindings, assets, module workers and repeated classic imports.
Its packed application also runs with both source and emitted directories
unavailable. Separate checks construct the native renderer from typed source and
execute a modified pinned core through the retained route. These establish input
integration and execution ownership; they do not establish a rendering speedup.

## Browser CommonJS builds

`buildApplication` and CLI `--build-app` compile ordinary installed CommonJS
packages and direct `.cjs` utility entries to browser ESM using the exact pinned
`@rollup/plugin-commonjs` 29.0.3 compiler. `strictRequires: true` keeps ordinary
nested/cyclic requires, conditional initialization, and shared `module.exports`
instances behind lazy wrappers. Package exports and private imports select
`browser`/`require`/`default` for requires and `browser`/`import`/`default` for ESM
imports, in manifest order. Legacy CommonJS file/directory lookup and package
browser replacements use the existing resolver; no package download or Node
builtin polyfill is implied. Required source paths retain their real source
base, including literal percent, question-mark and hash filename characters.

The analysis graph labels CommonJS and mixed-source boundaries with
`source_format` and `analysis_complete: false`. They cannot prove dynamic closure
or authorize native renderer substitution. Source-level specialization leaves
CommonJS intact for its compiler. Build output can subsequently be packed when
its emitted ESM and resource graph closes.

Static requires of valid local JSON, including package export targets and
extensionless file lookup, share the host's native JSON-module instance with
static and lazy ESM imports of the same URL. Mutation stays visible through
every route, while different URLs keep distinct objects. Raw JSON bytes retain
BOM handling, duplicate keys, signed zero and own `__proto__` properties through
relocated builds and standalone packing. JSON never runs through the JavaScript
frontend or an application-replaced `JSON.parse`.

Unbounded require selection, synchronous requires of ESM/live external
modules, and CommonJS URL query/hash variants produce explicit build errors.
Malformed required JSON also remains a build error: eagerly linking invalid
JSON would change a conditional or caught synchronous require failure. Ordinary
native ESM JSON imports retain their existing host parsing/error boundaries.
Mixed ESM/CommonJS source needs normalization by the project frontend. Retained
ESM and module-worker sources also need frontend normalization; raw CommonJS is
not copied into those browser module paths. Classic scripts and classic workers
retain their existing browser execution, including UMD branches.

Failed CommonJS initializers discard their cached attempt. A later `require()`
runs the initializer again with fresh exports and module storage, while already
successful dependencies stay cached. Cyclic dependencies can keep the original
partial exports and their closures; retrying does not redirect those closures to
the new instance. Self-requires still reach the stable module entry. Exceptions
retain their original values, including primitive throws, and failed ancestors
also retry. This behavior is covered in relocated builds and packed output, with
the original source and build trees unavailable.

Finite `require()` selections can use conditional strings, immutable local
aliases, templates, concatenation and private constant lookup tables, including
the ordinary object destructuring described below. The build
presents each possible target to the pinned CommonJS compiler as a lazy literal
require. The original operand still executes once in its original scope;
selectors, `this`, `arguments`, nested requires, errors, `await` and `yield`
keep their source boundaries. Unselected modules do not initialize. Selected
modules retain shared exports, cyclic partial state, JSON identity and retry
after a failed initializer. Source maps retain the original source and operand
positions; the already-locked `magic-string` build dependency is pinned directly
for this normalization.

This proof does not admit mutable or escaping lookup tables, unknown selectors,
dynamic scope, require rebinding/escape, or CommonJS wrapper/module introspection.
Shadowed application functions named `require` remain untouched. Every finite
candidate must satisfy the existing static-require contract: missing targets,
malformed JSON and synchronous ESM requirements still fail before output is
written. The normalization does not introduce a runtime Node resolver.

This is a browser-bundler route, not a complete Node loader. Node module/cache
introspection and native host APIs need the existing frontend or native Node
route. The actual pinned Three.js `three.cjs` is a Node-only deprecation wrapper using `process.emitWarning`
and `require('./three.module.js')`; this browser build refuses that ESM require
rather than changing its condition, warning, or initialization order. Native
synchronous Three.js consumers can use the existing
[`emitPortablePackage`](../compat-facade/portable-package.mjs) package route.

## Node module applications

The application builder has an explicit Node deployment target for headless
Three.js utilities, exporters and other server-side ESM applications:

```sh
node tools/ingest/cli.mjs ./src/main.mjs --target node --build-app ./dist
node ./dist/main.js
```

The equivalent API is `buildApplication(entry, output, { target: 'node' })`;
`buildModuleGraph` and `bundleWithRollup` accept the same option. Browser remains
the default. Node builds emit an ESM package with its own `type: "module"`, so
moving the output beneath a CommonJS project does not change its entry format.
The build and graph reports include the selected target.

Native ESM `node:worker_threads` workers with module-relative URL entries also
include their transitive modules, nested workers, JSON and static file assets.
See [Node worker threads](MODULE_WORKERS.md#node-worker-threads) for the native
constructor/transfer behavior and supported closure boundaries.

Node package resolution selects `node`, `node-addons`, `module-sync`, and the
applicable `import` or `require` condition, in each package's declared key order.
It honors private `#imports`, self references and the explicit Three.js package
override. Legacy entry selection uses `main`; browser replacements and the
bundler-specific `module` field do not redirect Node dependencies. Node symlink
aliases resolve to the same canonical file while query and fragment instances
remain distinct. These are the ordinary modern Node defaults; deployment with
custom conditions or flags disabling those conditions requires a matching
project frontend.

Builtins remain native `node:` imports. Supported CommonJS calls use the pinned
compiler's native `createRequire` thunk so builtin initialization and caught
errors stay at their original synchronous call boundary. Finite lazy imports
keep native module identity and rejection. No browser polyfills, browser
renderer substitutions, GPU initialization or mandatory Wasm bootstrap are
added. Numeric specialization remains an explicit, independently guarded
opt-in. Existing JSON-module and static module-relative asset paths remain
available after relocation.

This is a Node ESM application output, not a replacement for the full Node
loader. CommonJS dependencies use the same bounded compiler route described
above; native addons, open runtime `require` graphs, module/cache introspection
and synchronous ESM `require` still need a native route or project frontend.
The retained portable Three.js package remains the synchronous `require('three')`
route. HTML packing, browser document roots and renderer-routing options cannot
be combined with the Node target. They fail before output is written.

## Native document fetch resources

HTML application builds include finite local GET resources requested by document
modules and retained classic scripts. Plain strings, immutable module `const`
aliases, conditional choices, string concatenation and template selectors use
the existing bounded expression analysis. Resources resolve from the document's
effective base, including supported local `<base>` paths,
regardless of which imported module contains the call. Normalized project source
participates before bundling. Missing files, remote URLs and unproved requests
keep their original networked routes.

Standalone packing maps admitted URL arguments to embedded resources and keeps
the original native `fetch` call. Selector bindings, query/fragment strings,
evaluation order, receiver, plain `RequestInit` expressions, abort signals,
integrity checks and response-body consumption remain source-owned. There is no
global fetch patch, synthetic Response or runtime request handler. Fetched
JavaScript, CSS, SVG and model files are raw response bytes: they are not executed,
passed through the project frontend, or recursively rewritten as active assets.
Wasm retains the exact `application/wasm` MIME needed by native streaming APIs.

After `const model = await (await fetch('models/scene.gltf')).json()`, a
page can fetch `model.buffers[0].uri` or pass `model.images[0].uri` to a
native `Request`. Both builds resolve these strings from the document base.
They include only the requested files and preserve the original JSON for
integrity checks. This requires a private result and fixed indices. An
escaped model, a runtime index or a replaced response parser prevents
standalone packing of these reads.

Locally bound or imported functions named `fetch` are not treated as the browser
API. Known host replacement, non-GET methods and opaque options prevent embedding
finite requests. Direct native `fetch(new Request(url, init), overrides)` calls
also close finite URL choices, including document classic scripts and native
global-qualified constructors. Only the constructor's URL operand is rewritten;
Request creation, inner and outer options, abort/integrity overrides and native
constructor failures retain their source ordering and host implementation.
Module-local `const` Request allocations and immutable aliases also close when
every object use is a native GET fetch or another confined const alias. Repeated
fetches share the original Request and one constructor URL mapping; the build
does not recreate the object or move its initialization. URL/property reads,
exports, opaque consumers, mutation, mixed methods and unknown fetch options
keep the Request on its host route and prevent standalone embedding. Classic
script bindings remain host-owned because other scripts can observe them.

Shadowed or replaced constructors, other existing Request values, constructor/fetch
function aliases and runtime-selected URLs keep the existing host path; their closure is
not newly proved. Remote requests and origin-root requests without an explicit
`documentRoot` still need ordinary deployment. Embedded Response URLs are data URLs; server HTTP headers, cache
behavior and live endpoints are not reproduced by this static-resource mode.

The focused execution compares source and emitted applications served over HTTP,
then closes both servers and runs the packed application with its source and build
trees unavailable. Native fetch checks raw bodies, cloned and streamed responses,
finite URL choices, abort reasons, invalid GET bodies and failed integrity, plus
audio bytes and `WebAssembly.instantiateStreaming()`. This proves resource
packaging and retained host execution, not rendering or acceleration.

The Request extension uses the same source/emitted/packed execution comparison
with actual native Request and fetch in packed output. It covers finite choices,
classic scripts, response clones, failed construction, aborts and integrity,
including outer fetch overrides. No new browser run is claimed for that extension.
The const Request comparison additionally executes direct-packed and relocated
build-then-pack artifacts, verifies one construction across repeated fetches,
and preserves alias effects, TDZ errors and aborted-request overrides.

An independent Chrome 151.0.7922.34 run opens that packed HTML with the browser
offline, both original trees unavailable, and no fetch or response interception.
All response/body and streaming-Wasm assertions pass with zero external requests,
page errors or unexpected console errors. The intentionally invalid integrity
request produces two expected console diagnostics and its caught native failure.
Native `AudioContext.decodeAudioData()` decodes the embedded 52-byte PCM WAV into
one channel at 8,000 Hz with four frames.

## Native document image, audio and video resources

HTML builds also collect finite local media URLs used by native `Image`,
`Audio` and `document.createElement('img' | 'audio' | 'video' | 'source')`.
This includes `src` and responsive-image `srcset` assignments, video `poster`, and the URL argument to
`new Audio(url)` or `Audio(url)`. Confined module `const` elements and aliases
can retain their native properties, decoding/playback methods and closed
callbacks. Finite imported string selectors use the existing bounded analysis.
Ordinary relative URLs resolve against the document's effective base, including
local `<base>` and explicit `documentRoot` mappings. Explicit
`new URL(..., import.meta.url)` resources retain their separate module base.

Normal builds copy admitted resources at their original document paths.
Standalone packing embeds their bytes at the original constructor or setter
evaluation. The browser still creates every element and owns native setters,
loading, decoding, events and playback. Receiver and URL selector effects run
once in source order, and a `src`, `srcset` or `poster` assignment expression still returns
its original logical value even though the setter receives the embedded URL.
Calls remain inside their original async setup or interaction callback.

Mutable or escaped element bindings, opaque event targets/listeners, replaced
hosts or prototypes, URL-property/attribute observations, runtime-selected URLs
retain the normal host route and prevent standalone
embedding. Shadowed constructors and custom elements do not become native media
sites. Remote resources and unmapped origin-root URLs require ordinary
deployment.

Finite `srcset` choices on images and source elements include every valid image
candidate while preserving the original `sizes`, media conditions, density/width
descriptors and setter timing. Only URL spans change; whitespace, separators and
invalid candidates remain as authored. Browser-ignored descriptors do not trigger
missing-file failures. HTML-authored `srcset` shares this candidate parser.
Data URLs keep their internal commas, and distinct source URLs keep distinct
embedded image identities even when their bytes match. URL-property observations,
including `srcset` and `currentSrc`, retain the existing host boundary.

The focused comparison executes source, relocated, direct-packed and
build-then-packed modules with the original source/build paths unavailable.
A recording DOM host verifies constructor/setter/method effects, callback order
and logical assignment results; native HTTP/data fetch verifies exact resource
bytes. These checks do not establish browser image decoding, media playback,
autoplay policy or pixel parity.

## Typed imports and source errors

Static imports, reexports and bounded lazy imports retain their original import
attributes. Document and worker module identities include the requested type as
well as the source URL, including query/fragment variants. JSON bytes are copied
unchanged: no object-literal wrapper, eager JSON parsing, BOM removal or numeric
round trip occurs during packing. An unselected malformed JSON dependency does
not fail the build; the native importer reports its error when selected.

Installed and linked workspace packages may select JSON through `exports`,
private `imports` and browser mappings. Those selected resources use the same
native JSON path as relative imports in application builds and module workers;
the project JavaScript frontend never receives their bytes. Missing attributes
do not relabel JSON as JavaScript, and requesting JSON does not relabel a
JavaScript resource. Static reexports and lazy imports share the selected URL's
instance, while query/fragment variants and separate files remain distinct.

Requested type and response MIME are separate. The emitted-file MIME table is
used, not an assumption that `type: 'json'` authorizes changing JavaScript into
JSON. Missing JSON attributes, incompatible types, named JSON exports and
unsupported extra attributes remain native errors. Files with unknown MIME
suffixes require the ordinary build (`MODULE_MIME`); custom server MIME rules
are not inferred from file contents. Module-worker entries require JavaScript
MIME before a Blob entry is generated.

Dynamic import options require a statically known plain dictionary, including a
plain `with` dictionary and a literal JSON type where present. Sequence-result
expressions are admitted without evaluating or removing their preceding effects.
Spreads, computed/accessor properties and unknown types fail before publication.
The original options and extra attributes are retained for native evaluation.

## Immutable lazy module selectors

Module ingestion, bundling and standalone packing follow lexical `const` string
bindings, including aliases captured by functions and finite conditional,
concatenation, template and sequence-result expressions:

```js
const mode = selectMode() ? 'viewer' : 'editor';
const entry = `./features/${mode}.mjs`;
export const open = () => import(entry);
```

Both modules are included while `selectMode()` and the chosen import still run
at their original boundaries. The source binding keeps its original value;
only the import argument receives a URL mapping. Native lazy evaluation, module
identity, live bindings, JSON attributes and temporal-dead-zone failures remain
host-owned. Document modules and packed module-worker helpers share this rule.

Private constant records also support ordinary own-field object destructuring:

```js
const routes = { viewer: './viewer.mjs', editor: './editor.mjs' };
const { viewer: entry, editor } = routes;
export const open = preview => import(preview ? entry : editor);
```

Aliases, direct object literals, renamed fields and exported extracted strings
keep the same bounded proof. Every field in the pattern must name an existing
own data property, including unused fields: a missing property could invoke a
prototype getter with the table as its receiver. The table and all its aliases
must remain private and unmodified. The source pattern and initializer run
unchanged; analysis does not freeze objects or replace runtime reads. This
shared rule also reaches module worker URLs, finite document fetches, Three
loader resources and finite CommonJS requires.

Resolved static imports can also carry finite primitive strings across module
boundaries. Named/default exports, explicit reexports, namespace member selections
and local immutable aliases share the ordinary import-map/package resolution and
normalized source snapshot:

```js
// routes.mjs
export const viewer = './viewer.mjs';
export default './editor.mjs';

// app.mjs
import editor, { viewer } from './routes.mjs';
export const open = preview => import(preview ? viewer : editor);

// Namespace reads and finite key choices use the same export proof.
import * as routes from './routes.mjs';
export const openNamed = preview => import(routes[preview ? 'viewer' : 'default']);
```

The URL strings still resolve from the importing application module. Module
ingestion and the ordinary application build include every finite target, and
direct standalone document/module-worker packing uses the same proof. Only the
consumed import operand receives a mapping; exported strings, initialization
effects, top-level await, live module identity and early cyclic TDZ errors remain
source-owned. The analysis inspects at most 128 exact module URLs and 2 MiB of source
per build pass, with a combined depth of at most 64 local aliases/export hops. It never evaluates
configuration modules. Namespace aliases and simple object destructuring may
select proved primitive exports without evaluating configuration code. Runtime
member/key reads and effects stay intact; a namespace's exported objects are not
assumed immutable. Unambiguous export-star chains use the same primitive export
proof; star exports do not forward a default export. Ambiguous bindings, missing
or unreadable star targets, and unresolved external branches remain conservative.
Namespace reexports can also carry those selectors through barrel modules:

```js
// assets.mjs
export const mesh = './models/scene.glb';
// resources.mjs
export * as assets from './assets.mjs';
// application.mjs
import { assets } from './resources.mjs';
fetch(assets.mesh);
```

Named/default reexports and nested namespace selections follow the actual ESM
namespace binding. Two star-export paths to the same module namespace agree;
different module URLs remain distinct even when their exported strings match.
Every intermediate member must be a proved namespace, so an exported mutable
object cannot masquerade as a resource table. The existing candidate and depth
limits apply, and the original imports and member reads remain executable.
Build output preserves an already-proved fetch selector's finite string choices
around that original read. Packing the build can therefore retain its resource
closure even when Rollup materializes an escaped namespace as a frozen object;
arbitrary frozen objects still do not establish this proof.
Unknown keys, mutable bindings, opaque values, JSON/CommonJS imports and
unresolved external modules do not prove a finite selector. Ordinary worker graphs share this proof for lazy imports,
worker entries, fetch requests, module-relative URL assets and nested worker
constructors. Document worker configuration uses the document import map; imports
inside worker graphs retain their independent package resolution. Imported URL
strings keep their original values and resolve at the consuming document, worker
realm or module boundary. Inspected configuration files are watched, and each
build refreshes the selector cache before discovering worker outputs.

The same primitive-string proof also discovers document `fetch()`/native
`Request` resources and Three loader URLs, paths, model sidecars and codec
directories. Bundled and retained document modules use the same import-map,
package and frontend source snapshot. Configuration imports resolve from the
consuming module; the resulting fetch/loader strings still resolve from the
document base and the loader's source path rules. Directly packed document fetches map only the request operand;
build-then-pack loader resources use the existing finite resource table. Selectors, configuration effects, callback ordering and native response
handling stay source-owned. Mutable exports, exported objects, custom managers
and unproved requests keep their existing conservative host boundaries.

Parameters, mutable bindings, unproved imported values, opaque property/call results,
array patterns, rest/default/nested/computed patterns and escaped tables are
not assumed constant. Lexical shadowing is respected, including
function defaults and switch discriminants. Alias cycles and excessive expansion
remain unresolved: analysis admits at most 128 candidates, 64 nested expression
or alias steps and 64 KiB per expanded string; packing retains its 64-target
limit. Classic scripts keep their existing conservative import analysis.

## URL-object imports

`import(new URL('./decoder.mjs', import.meta.url))` is an executable dependency,
not a raw asset copy. Literal conditional choices and sequence-result operands
are supported; selectors, URL construction and option effects remain in place.
URL operands use URL resolution, not bare-package or document import-map rules.

Workers use absolute embedded data-module URLs and never inherit document maps.
Document URL operands use absolute `f3d-packed:` aliases in the generated import
map, allowing native document cycles and live bindings to close without recursive
data-URL expansion. The aliases and ordinary import keys resolve to the same
module URL. Direct worker packing still rejects cycles; build-then-pack can
prepare the synchronous cycles described below. Source `import.meta` reflection outside admitted static URL
operands remains unsupported, as do reflective changes to host constructors.

## Immutable worker URL selectors

Module source can select a worker through immutable primitive strings, using the
same bounded lexical analysis as lazy imports:

```js
const directory = './workers/';
export function startWorker(mode) {
  const name = mode ? 'decode' : 'prepare';
  const entry = `${directory}${name}.mjs`;
  return new Worker(entry, { type: 'module' });
}
```

Normal application builds and standalone packing include both finite worker
graphs. Direct document strings keep the document base; `new URL(entry,
import.meta.url)` keeps the importing module's base. The same rules apply to
nested workers in module code and module helpers. Normal builds also discover
SharedWorker selectors through this path; their existing standalone boundary is
unchanged.

Only the constructor operand is mapped. Original constants, other reads of
their values, selector/initializer effects, URL-object construction, options and
temporal-dead-zone failures stay in place. The operand executes once, and an
embedded worker Blob URL is created only for the selected entry. A normal
build's generated mapping remains analyzable when that build is later packed.
Nested worker/resource edits inside a selector retain their own source order.

The same proof now closes dependencies and data inside module workers: finite
`import()`, `fetch()` and `new URL(..., import.meta.url)` operands may use private
constant records, aliases and supported object destructuring. ESM helpers in a
classic worker also support finite `importScripts()` operands. Imports and URL
assets keep their containing module's base; string fetch/script requests keep
the worker entry's base. The original selector, options and TDZ behavior remain
in place, including nested imports inside a resource selector. Normal relocated
builds and direct/build-then-pack output retain native lazy/JSON identity, query
variants, live bindings, response bodies and streaming Wasm. Unclosed worker
fetch operands now fail standalone packing explicitly before publication.

Mutable bindings, parameters, imported selectors, opaque property/call results and
aliases to mutable URL objects do not establish a finite string set. Classic
script aliases retain the existing conservative scope policy. Unproved normal
build routes stay host-owned; standalone packing still refuses open worker
graphs before writing output. The existing 128-candidate discovery and
64-target packing limits apply. This closes a source dependency pattern without
changing the worker host, introducing a runtime linker or claiming acceleration.

## Nested dedicated worker graphs

Dedicated workers may be constructed by document classic scripts and modules,
module workers, classic workers and ESM helpers inside classic workers. Finite literal,
conditional and sequence-result URLs are closed without executing selectors.
Native URL-object arguments stay URL objects. Omitted, null and empty/plain
options retain the classic default; type/name and option-expression effects
remain in the original constructor call. No Worker wrapper is emitted.

Each worker dependency graph records its entry URL and classic/module kind.
String worker URLs, `importScripts` and static GET fetches resolve from that
entry, including in shared helper modules. Explicit `new URL(...,import.meta.url)`
operands and ESM imports instead resolve from their containing module. Shared
helpers therefore receive separate closures where the worker environment differs.
JSON identities, source MIME, lazy imports and module-local bindings are retained.

Classic scripts are not concatenated, wrapped in ESM or made strict. A classic
entry that needs nested-worker factories receives private global lexical
declarations after its original directive prologue. Imported scripts share these
bindings without redeclaring them on repeated `importScripts` calls. Factory name
collisions and direct host-name rebinding across the classic closure fail before
output. Factories allocate Blob URLs lazily and cache them; they do not expose
new properties on the global object. The separate classic and ESM factory forms
have separate bounded caches. This does not establish cross-realm SharedWorker
identity or lifetime semantics; SharedWorker remains unsupported here.

Classic `importScripts` keeps native synchronous ordering, repeated evaluation
and global declarations, including calls from ESM helpers. Module-worker calls
with ordinary string arguments (or no arguments) retain their native TypeError
without reading those script targets. Static GET fetches may use plain options;
their selectors and option effects remain. Other runtime networking is unchanged,
not proved closed. Native errors for unsupported host operations are not converted
into successful module loads.

Native GET `Request` inputs now participate in the same worker resource closure.
Direct `fetch(new Request(url, init), overrides)` calls and confined module-local
const Request aliases retain their native constructor, object identity, options,
abort signals and repeated fetches. Only the original constructor URL operand is
mapped, once. Finite imported string choices use the worker entry base; explicit
`new URL(..., import.meta.url)` operands use their containing module. Response
bytes remain raw even when their filenames end in `.css` or a model extension.

A worker can fetch a relative `.gltf` literal, parse it with
`const model = await (await fetch('./scene.gltf')).json()` and fetch
`model.buffers[0].uri` or `model.images[0].uri`. The packer follows fixed
indices on a private result and maps only the URI passed to the next fetch.
Relative strings use the worker entry as their base, even in an imported
helper. The JSON retains its original bytes. Escaped or mutated models,
dynamic indices and detected changes to native response parsing require the
original host route.

Constructor/fetch replacement and inherited RequestInit mutations are checked
across every module in the worker realm, including aliased Object/Reflect
mutators. Escaped or URL-observed Requests, non-GET/opaque options, open URLs and
classic-script const Request aliases retain an explicit boundary. Uninspected
executable dependencies cannot justify rewriting a native Request URL; ordinary
document-string worker sites retain their original host route in that case.
Native-thread regressions compare source, relocated, directly packed and
build-then-packed execution after original paths become unavailable, including
raw bytes, request reuse, option order, aborts, integrity and streaming Wasm.
The test adapter supplies browser worker-relative URL resolution; actual browser
Worker execution and hardware performance are not established by these checks.

Unprepared worker module cycles, recursive classic script imports and cyclic worker
construction require the ordinary multi-file build. Closure identity,
nesting and finite-choice limits are enforced before publication. Realm-expanded
encoded worker resources also consume a cumulative byte budget, independently
of the final HTML size check. Open URL expressions, opaque host mutation and
location reflection remain outside this standalone route.

Build-then-pack output also supports the existing numeric Wasm opt-in inside
worker ESM; see [Numeric specialization in module workers](MODULE_WORKERS.md).

## Synchronous module-worker cycles

`--build-app dist --pack-html application.html` now prepares closed synchronous
module-worker cycles before standalone export. Programmatic callers select the
same route with `buildApplication(entry, outDir, {prepareStandaloneWorkers: true})`
and then pass the emitted HTML to `packHtml`. Ordinary builds keep their native
multi-file worker graphs, including asynchronous and reflective applications.

Preparation uses the existing Rollup compiler with tree shaking disabled. Only
cyclic static groups are coalesced; each original module keeps a native entry
facade and lazy imports continue to call native `import()`. The original worker
constructor, messaging, transfer and lifetime remain host-owned. Named live
bindings, hoisted functions, caught temporal-dead-zone errors, initialization
order and separate worker realms are preserved. Shared lazy dependencies remain
separate modules, so this route neither eagerly executes a lazy module nor
replaces its namespace with an ordinary object.

Resource closure runs first. Each worker realm already has its own output
directory, with module-relative assets and worker-entry-relative fetches resolved
from their original bases. Cycle chunks stay in that directory. Raw response
bytes, finite Request resources, nested workers and independent query instances
retain the existing ownership rules. Native JSON imports keep their original
bytes and import attributes. Prepared output is charged to the existing module
and byte bounds before any application files are published.

This route requires cycles reachable through the worker entry's static imports
whose member initialization is contiguous in native evaluation order. It refuses
top-level await/for-await, lazy-only cycles, dynamic imports into a coalesced
cycle, namespace imports/namespace reexports, observable `import.meta`, direct
eval and callable-name collisions that bundling would change. Interleaved outside
module initialization also remains native. These cases report
`F3D_WORKER_STANDALONE_CYCLE`; direct synchronous `packHtml` retains its existing
`WORKER_MODULE_CYCLE` boundary. No worker runtime linker is added.

Native-thread regressions compare source, relocated and offline packed execution,
including live state, lazy namespace descriptors, initialization errors, two
parent/two child realms and distinct module/worker resource bases. The actual
CLI build-and-pack route is exercised. These checks establish retained-JavaScript
packaging behavior, not browser pixel parity or acceleration.

## Loader resources inside application workers

Finite, confined `FileLoader` and `ImageBitmapLoader` requests now travel with
relocated worker graphs. Each worker realm receives an explicit virtual base
matching its original entry, so relative paths in imported helpers resolve from
that worker rather than the helper module or the generated Blob. Nested workers
keep separate resource maps even when they import the same source loader.
`setPath`, response type, MIME type, bitmap options, encoded filenames, URL
suffixes and private observation-only loading managers retain source behavior.

Ordinary output copies the original assets and uses native network requests.
Packing embeds those bytes at exact source-owned Request/fetch boundaries,
without replacing host globals or loader methods. The generated helper has an
exact source fingerprint, allowing raw FileLoader responses such as glTF JSON
and CSS to bypass format-specific asset rewriting. The source loader still owns
callbacks, parser errors, caches and logical manager URLs. Resource files,
generated modules, per-realm copies and output bytes count toward the existing
worker budgets and watched inputs.

This route requires complete constructor and receiver confinement. Dynamic or
missing relative resources, escaped namespaces/constructors/loaders, modified
source implementations, custom manager routing and arbitrary Request/fetch
consumers do not acquire a finite worker resource route. The strict graph is
refused and ordinary open graphs retain their previous host behavior. Public
parsers such as the mutable GLTF parser require their original host route.
Finite Draco/KTX2 codec configuration and pending path changes use the same
closure hooks, including guards against methods that expose their loader;
the focused worker regression does not claim runtime codec decoding coverage.

Native-thread tests execute source, relocated and packed FileLoader operations,
including nested realms and raw response bytes. The browser regression executes
real module workers and ImageBitmap decoding in all three modes, compares
OffscreenCanvas pixels and bitmap disposal, and denies every offline network
subresource after source/build directories become unavailable. These are
retained JavaScript and browser-host checks, not native rendering or speed claims.

## Retained Draco, KTX2 and Meshopt workers

Application builds retain finite glTF model and sidecar discovery through
`setDRACOLoader`, `setKTX2Loader` and `setMeshoptDecoder`. Authored finite Draco
decoder paths and Basis transcoder paths include their JavaScript and Wasm
resources at the original document-relative URLs. The pinned module-relative
defaults keep their existing `new URL(..., import.meta.url)` closure. Unproved
managers, escaping receivers and dynamic resource paths retain the host route.

With `prepareStandaloneLoaders`, the existing embedded resource resolver also
supports the retained Draco, KTX2 and Meshopt Blob workers. Exact pinned source-module
hashes identify their constructor sites before bundling. A small host function
forwards the original native Worker constructor and its arguments; the source
still creates the Blob payload, supplies the original Wasm bytes, schedules decoding,
maintains its worker pool and disposes workers and Blob URLs. The packer admits
that exact generated helper body. A matching filename or export name does not
admit a changed helper or arbitrary application Worker URL.

The Meshopt decoder keeps its embedded Wasm and source `useWorkers()` behavior.
Ordinary decoding and explicit worker pools share the same retained decoder;
worker reuse, transferred input/output buffers and shutdown stay source-owned.
No external Meshopt decoder-path mapping or alternate decoder is introduced.

Document-module Worker and URL checks use lexical bindings, so GLTFLoader's
unrelated local `URL` alias does not shadow a module-level codec asset URL.
Actual call-site shadows and global host writes still fail closure. Classic
worker realm checks retain their existing conservative behavior.

A Chromium offline run loaded real Draco-compressed geometry through both
retained JS and Wasm decoders and transcoded an ETC1S KTX2 texture. The packed
HTML ran after its source and emitted directories were made unavailable, using
three native Blob workers, zero application HTTP requests and no page errors.
This establishes that source decoder path; it does not replace the retained
loader or establish a decoder speedup.

An offline Meshopt check compared main-thread decoding and six real worker
decodes against the existing 48-byte golden output. The source GLTFLoader also
loaded an `EXT_meshopt_compression` / `KHR_mesh_quantization` model with four
points and identical backing bytes. Pool growth, reuse, shrinking and
`useWorkers(0)` shutdown created two native Blob workers in total; both closed,
and main-thread decoding still worked afterward. With source and build trees
unavailable, the packed application made no HTTP requests and reported no page
or console errors.

## Loader resource selectors

Three loader URLs, `setPath()`, `setResourcePath()`, decoder/transcoder paths and
cube-face entries use the same bounded string analysis as module imports,
workers and document fetches. Private constant records and dense arrays may
select resources through immutable aliases:

```js
const paths = { models: 'models/', buffers: 'geometry/' };
const models = { preview: 'preview.gltf', full: 'full.gltf' };
new GLTFLoader().setPath(paths.models).setResourcePath(paths.buffers)
  .loadAsync(models[preview ? 'preview' : 'full']);
```

Both possible models and their local sidecars enter the normal output and the
prepared standalone resource map. Discovery reads the complete module without
executing it. Original URL values, initialization and key-selection effects,
callback ordering, independent loaded objects and temporal-dead-zone errors
remain source-owned. Mutated or escaped tables, unknown keys, accessors,
unproved loading managers and escaped loaders keep their existing host route.

For a private module helper such as
`function atlas(url) { return new ImageLoader().loadAsync(url); }`, discovery
can follow the URL parameter back to direct calls. This includes the original
six-face and stereo panorama pages. All calls must supply finite strings
within the discovery budget. Exported helpers, callback escapes, parameter
writes and unknown callers keep the original host route. The helper and
image slicing code still execute in JavaScript.

For pinned lil-gui menus, discovery also follows a private selector's initial
string and its option dictionary or array through `gui.add(state, key, options)`
and the first argument of an `onChange` helper or inline callback. A loader
assigned once during initialization can use literal filename prefixes and
suffixes, as in the GCode, VRML and 3MF examples. The controls, loader
callbacks and archive decoding remain in the application. Embedded 3MF
textures require `img-src blob:`. Embedded SVGs contribute exact CSP
hashes for style elements and attributes read by SVGLoader. A networked
build can copy a literal image file even when a helper can observe the
image's URL. Standalone packing still requires a safe URL rewrite.

For standalone HTML with one module script and optional import maps, the
browser discards the entry's exports. A directly exported static Three.js
namespace alone does not disqualify the entry's local assets when Rollup
finds no importers. A second script, an import back into the entry, an opaque
dynamic import or an observable manager use keeps the conservative behavior.
The packed page's CSP report includes `connect-src data:` for embedded loader
tables with resources and `img-src data:` for embedded images.

The focused loader suites exercise discovery for files, models, cube faces and
runtime codecs. The packed execution regression uses the pinned FileLoader and
GLTFLoader after source and build directories become unavailable; it verifies
raw bytes, encoded filenames, URL suffixes and independent scene construction.
This is retained-loader resource closure, not browser image or GPU validation.

## In-memory glTF parsing

Finite immutable glTF 2.0 strings passed to pinned `GLTFLoader.parse()` and
`parseAsync()` now include their external buffers and images in normal output
and the existing embedded loader resource map. Discovery copies sidecar bytes;
the original JSON string, parser calls, callbacks and returned scene objects
remain source-owned. No synthetic model file is created.

Each parse captures its own resource base: a nonempty second argument wins,
otherwise the current `setResourcePath()` value applies, then the empty string.
`setPath()` does not supply this parse base. Later resource-path changes do not
alter an already captured base. Prefixes concatenate literally, including a
missing trailing slash or a sidecar URI beginning with a single slash. HTTP,
protocol-relative, data and Blob URLs keep their source host route.

The existing finite-string and loader-confinement checks apply. Runtime text,
mutable object or ArrayBuffer inputs, evaluated `JSON.stringify()` calls,
unknown paths, custom managers and unproved parser extensions retain their
existing behavior. Malformed inline JSON and unsupported resource records are
left for the retained parser's original runtime error path. Discovery preserves
the JavaScript string directly, including its UTF-16 contents, without an
intermediate UTF-8 conversion. This support does not widen application-worker
loader admission.

All 16 targeted Node tests passed; reproduce with `node --test tools/ingest/three_gltf_parse_assets.test.mjs tools/ingest/pack_gltf.test.mjs`.
Run `node tools/ingest/gltf_parse_package.browser.mjs` with `CHROMIUM_PATH` and
`PLAYWRIGHT_MODULE_DIR` configured, plus `F3D_CHROMIUM_PACKAGE` when using packaged
Chromium. Chromium 158.0.8127.0 matched original source, ordinary relocated output
and standalone HTML, including geometry, native image pixels `[255, 0, 0, 255]`,
captured parse paths, callbacks and parser errors. The offline comparison made
the source and both build directories unavailable and blocked network
subrequests. These checks establish retained-loader functionality and packaging;
they make no renderer or performance claim.

## Saved ObjectLoader scenes

Finite `ObjectLoader.load()` and `loadAsync()` requests now include external
images from the saved scene's `images` table, including cube-face URL arrays.
The model JSON remains byte-for-byte intact, and serialized data-image objects
and data URLs keep their source representation. The same closure copies image
files into normal application output and supplies the existing embedded loader
resource route when standalone preparation is enabled.

The source default image base is `setPath()` when nonempty, otherwise the first
load URL's directory. ObjectLoader retains that base on later loads until
`setResourcePath()` resets it. Shared loaders include all finite possible first
load bases and resource-path resets, so callbacks may execute in either order.
The path remains live while JSON is loading; a later reset also affects images
of an already pending scene. A dynamic base or reset,
custom manager, or escaping loader keeps its host-owned route; external URLs
are not downloaded. Explicit resource paths, encoded filenames and URL suffixes
retain their original logical identities. Invalid JSON is still delivered to
the source loader for its original parse failure.

The focused regression executes the retained source loader with external
requests rejected and source/build directories unavailable. It checks async and
callback loading, sticky image bases and pending resets, cube faces, embedded data textures,
independent instances, and editing/exporting/re-importing a loaded scene. Its
image host checks resource bytes and ownership, not browser image-decoder parity.

## Saved animations, materials and node scenes

Finite `AnimationLoader`, `MaterialLoader`, `NodeLoader`, `NodeMaterialLoader`
and `NodeObjectLoader` requests participate in the same resource closure.
Their JSON files are copied into normal output and embedded in standalone
output without rewriting the serialized contents. Discovery follows the
pinned core/WebGPU exports and each loader's actual source module, including
the default exports of the three node loaders. Aliases, finite paths and
confined `LoadingManager` observation callbacks retain their existing behavior.
The exact pinned `Loader.js` fallback is recognized by path and source hash,
so its internal default-manager assignment does not suppress every asset in a
source-module build. Changed source and application manager exposure retain
the existing conservative checks.

`setTextures()`, `setNodes()` and `setNodeMaterials()` keep the application's
original dictionaries and registered constructors. The retained parsers perform
UUID lookups and construct the resulting animations, materials and nodes;
packaging does not replace those objects or serialize a second copy of a texture
already supplied by the application. `NodeObjectLoader` inherits the saved
scene image closure, sticky image base and pending `setResourcePath()` behavior
described above. External image URLs are resolved using the source loader's
resource path, not the JSON module's import location. Unproved paths, changed
request methods and escaping managers retain their existing host route.

The serialized-loader regression compares original pinned source, relocated
application output and packed output with the original directories unavailable.
It exercises animation tracks, material texture identity, registered node
construction, node-material UUID references, image sidecars, independent scene
instances, callback ordering and original parse errors. This resource and
retained-parser coverage does not assert arbitrary runtime codec closure or
native shader support. The pinned source also has a `NodeLoader` limitation:
it assigns `uuid` during parsing, while built-in `Node` exposes a getter-only
property. That source `TypeError` is preserved. A source-valid registered node
class that accepts the assignment is covered separately; packaging does not
repair the pinned loader or alter the source oracle.

`serialized_loader_package.browser.mjs` repeats the five-loader workflow in
Chromium with real image decoding and `AnimationMixer` playback. It compares
original source, a relocated prepared build and the standalone HTML after the
source and build directories are unavailable. The offline run rejects external
requests and checks identical decoded RGBA pixels, animated positions, callback
ordering and independent scene objects. This browser check uses the retained
source loaders and does not require or claim GPU shader execution.

## Single-file addon assets

Finite `GaussianSplatPLYLoader`, `SPLATLoader`, `SPZLoader` and `KSPLATLoader`
model URLs use the same source-owned resource closure. Named and namespace
imports, constructor aliases, finite URL choices and `setPath()` preserve their
original semantics. The original model bytes are copied into networked output
and embedded by standalone preparation; decoding stays in the pinned loaders.
SPZ's gzip and asynchronous Zstd/Wasm decoder paths remain reachable through the
ordinary module graph, without a new runtime resource host or parser.

A new splat regression compares original source execution, relocated networked
output and packed output after source/build directories become unavailable. It
covers positions, covariance, normalized colors, packed spherical harmonics,
bounds, independent loaded geometry, pending path changes, progress/callback
ordering, runtime parsing and malformed-input errors. Custom managers, escaped
loaders and unproved URL paths retain their existing host route.

Validation on 2026-11-14 reproduced the missing resources in the discovery test.
The complete package execution regression did not finish: its test worker exited
during the run and the execution host became unavailable. That execution check
still needs a completed run; no browser/GPU or Gaussian-splat rendering coverage
is claimed by this resource-discovery change.

Finite document-relative loads through the pinned `HDRLoader`, `RGBELoader`,
`EXRLoader`, `FontLoader`, `STLLoader`, `PLYLoader`, `OBJLoader`, `PCDLoader`,
`VTKLoader`, `XYZLoader`, `BVHLoader`, `GCodeLoader`, `PDBLoader`, `DDSLoader`,
`KTXLoader`, `TGALoader`, `NRRDLoader`, `VOXLoader`, `LUTCubeLoader` and
`LUT3dlLoader` include their source files in application output and
the prepared standalone resource map. DDS and KTX also accept finite six-file
cube arrays under the same mutation/escape guards as `CubeTextureLoader`.
Named and namespace imports from their source modules or the addon aggregate
retain the same discovery rules. Decoder settings, including EXR part/format
selection and PLY property mappings, execute in the retained upstream loaders.
Original asset bytes, logical URL suffixes and callback ordering are preserved.

An executable packed regression decodes HDR and ZIP-compressed EXR pixels,
generates font outlines and loads STL/PLY/OBJ triangles after source/build files
are unavailable, with non-data requests rejected. This is retained-loader
packaging, not new renderer or browser GPU validation. Custom managers, escaping
loaders and unknown paths remain on their original host route; this does not
close material/texture sidecars for every model format.

Additional packed execution cases cover ASCII/binary/compressed point clouds,
VTK triangles and normals, BVH bones and animation tracks, GCode paths and layers,
PDB atoms and bonds, DDS/KTX mip and cube-face bytes, and raw/RLE TGA pixels.
PCD endianness, BVH animation switches and GCode layer splitting remain live
source options, including writes during pending loads. Parser errors, deprecated
loader warnings, callback and synchronous texture-return behavior stay upstream.
These tests run the original parsers with source/build files unavailable and
external requests rejected; they do not establish GPU format support.

Volume, voxel and color-grading resources use the same retained-parser path.
NRRD raw, gzip and ASCII samples preserve dimensions, spacing, transforms and
live segmentation options. VOX files preserve chunks, palettes, scene geometry
and the source `buildData3DTexture()` result. `.CUBE` and `.3dl` LUTs preserve
float/byte texture data, domains and sampler settings. NRRD `segmentation` and
LUT `type` changes during pending loads retain their parse-time source behavior.
Offline execution compares these results with the pinned parsers, verifies
independent loads and native parser errors, and rejects every external request.
This closes finite file selections; mutable runtime LUT registries and live
resource URLs still require the ordinary deployment path.

## Self-contained USDZ scene archives

Finite pinned `USDLoader` and legacy `USDZLoader` loads now include their original
archives in application output and the standalone resource map. Module and addon
imports, constructor aliases, `setPath`, finite URL choices and runtime `parse()`
retain the existing source-discovery rules. The original ZIP, USD layer parsers,
scene composer and embedded-image Blob lifecycle execute unchanged.

The packer moves the exact pinned composer's final `image.src` assignment into
the resource resolver's module. The CSP report includes `img-src blob:` when
this setter is present. Archive Blob URLs and manager-provided data URLs stay intact.
Fallback images use the embedded map only when that logical resource is already
declared. Missing USD layers retain the source's empty-reference behavior.
Unknown or external image URLs retain their host route and source error timing.
This archive path does not discover external USD layers or make an incomplete
archive self-contained. Standalone USDA and USDC images are covered below.

Packed tests execute after source and build directories become unavailable. They
check referenced geometry, transforms, physical materials, texture transforms,
completion callbacks, independent reloads, the upstream 75,000-vertex model, and
edited geometry/material/transform export through the original `USDZExporter`
followed by reimport. Native parser errors and the source color-space conversion
remain unchanged. The recording image host verifies original PNG bytes and
completion; browser image decoding and rendering are separate claims.

## Standalone USDA and USDC texture sidecars

Finite pinned `USDLoader` and compatibility `USDZLoader` text and binary loads include local
image sidecars declared by `UsdUVTexture`, MaterialX `ND_image_*`, and Arnold
image nodes. Build-time discovery uses the exact pinned, import-free
`USDAParser` or `USDCParser`; it verifies the loader, composer and parser source
identities before importing them. Applications without USD loads do not acquire
this preparation step. Modified or unavailable USD source reports an explicit
unsupported-source error for the corresponding standalone layer format.

Image discovery follows the pinned composer's attribute connections, default
values and time-zero (or first-sample) selection. Duplicate declarations,
comments and quoted asset names retain the source parser's rules. Original
USD and image bytes are copied unchanged. The runtime loader and composer
continue to own scene construction, texture setup and callback completion.

Sidecar URLs use the path captured when `load()` starts, including a missing
trailing slash and encoded names with query/fragment suffixes. Later
`setPath()` changes and `resourcePath` do not redirect that captured base.
The existing document-root confinement and embedded-resource resolver apply.
External image URLs remain on their original host route.

Binary discovery covers the pinned parser's compressed and legacy uncompressed
USDC tables and string identities. Instance-local build guards bound table sizes,
decompressed metadata, path expansion, recursive values and work before native
decoding; unrelated geometry values are not decoded for image discovery. The
64 MiB source/metadata limits, one-million-operation limit and depth-128 limit
are build admission bounds, not changes to the deployed USD parser. An unproved
binary metadata layout produces an explicit standalone error; ordinary builds
retain the host route for unresolved sidecars.

The binary packed regression loads both USDC table forms through the original
`USDLoader` and legacy `USDZLoader`, checks native geometry/material/texture
state, exact model and PNG bytes, independent reloads, pending path changes,
runtime `parse()` completion and a native malformed-file error. It moves the
build before packing and executes with both original trees unavailable and all
external resource requests rejected. This is finite standalone image closure;
it does not fetch external USD layers or change the existing USDZ archive path.
Runtime image decoding and rendered pixels remain separate from these
recording-host checks.

## 3MF manufacturing models

Finite `ThreeMFLoader.load()` and `loadAsync()` calls now include their complete
3MF archives in application output and the prepared standalone resource map.
Source discovery recognizes the actual `3MFLoader.js` module filename as well
as named and namespace addon-aggregate imports. Constructor aliases, finite URL
choices, `setPath`, query/fragment suffixes and ordinary `parse()` usage retain
the existing loader discovery rules. Custom extensions, custom managers and
escaping loaders keep their original host route.

The ZIP bytes are copied unchanged. The retained Three.js loader and fflate
decode the original model parts, materials and component hierarchy at runtime;
the source loader creates and retires its own image Blob URLs. Packaging does
not extract the archive, rewrite its XML, or substitute a model parser.

Three focused cases and the complete loader-asset suite pass (34/34).
`three_mf_package.browser.mjs` compares the original HTTP-loaded source models
with offline packed execution after source/build directories become unavailable.
The upstream truck fixture retains 40 meshes, 615,930 vertices, 205,310 triangles,
both component trees, transforms, material values, matching attribute/index
hashes and decoded pixels from its 1352-by-339 PNG. Repeated face-color model loads remain
independent, with source asynchronous callback ordering. Chromium 151.0.7922.34
reports zero external requests or browser errors. This proves retained-loader
packaging and browser image decoding; it does not claim new GPU execution or a
decoder speedup.

## Rhino3DM CAD models and runtime decoding

Finite `Rhino3dmLoader` requests from the pinned `3DMLoader.js` module or addon
aggregate include the original 3DM file and both runtime dependencies,
`rhino3dm.js` and `rhino3dm.wasm`. `setLibraryPath()` retains its literal prefix
semantics; the default empty path resolves from the document. Finite library
changes while a model request is pending are included because the retained loader
initializes its decoder after the model response arrives. `setPath()`, worker
limits and subdivision settings keep their source behavior.

The codec is also included for `parse()`, `parseAsync()` and `decodeObjects()`
with runtime bytes, so an offline application can open models that were not known
when it was built. Model and decoder bytes are unchanged. The source loader and
the application's actual rhino3dm library own geometry, curves, SubD processing,
instance definitions, material/image decoding, document metadata and errors;
this route does not preconvert the model or replace the CAD engine.

With `prepareStandaloneLoaders`, the exact pinned loader's Blob-worker constructor
uses the existing native worker forwarding boundary. Worker payload creation,
Wasm initialization, transferable buffers, task caching, worker pools and disposal
remain source-owned. Modified or foreign loader source receives no worker hook.
Custom managers, escaped receivers and unproved library paths retain their host
routes; a remote library path still requires the corresponding network deployment.

The focused browser comparison uses the source-recommended rhino3dm 8.32.1,
verified against its original JS and Wasm hashes. It compares the upstream Rhino
logo's CAD geometry, materials, layers and document metadata with packed offline
execution after the source and build directories become unavailable. A second
model, created after packing, exercises runtime mesh/curve parsing, an embedded
PNG, independent decoders, buffer transfer, malformed input and worker recreation
after disposal. This is retained CAD/runtime functionality, not Rust ownership or
renderer acceleration evidence.

## OBJ material libraries

Finite `MTLLoader.load()` and `loadAsync()` requests include their material
libraries and diffuse, specular, emissive, normal, bump, displacement and alpha
texture sidecars. `OBJLoader.setMaterials()` retains discovery of the OBJ model
itself, including fluent chains and separate setters. The original MTL and OBJ
bytes are unchanged; the retained source loaders still create materials, load
textures, parse geometry and preserve material-creator sharing or independent
instances.

Texture discovery follows the pinned MTL parser's repeated material/key rules,
first bump-map selection and `-bm`, `-mm`, `-s`, `-o` option handling. Unsupported
options remain part of the source URL instead of being interpreted by a new MTL
parser. A loader's default image base is captured when loading starts; finite
`setResourcePath()` changes also cover pending loads without applying
ObjectLoader's different sticky-base behavior. Encoded names and URL suffixes
retain their logical identities.

The exact pinned MTL module's read-only default-manager fallback does not count
as application exposure of that manager. This exception requires both its
canonical source path and full source hash. Modified or foreign modules and
actual application manager access retain the existing conservative route.

The packed regression runs the retained loaders after source and build files
are unavailable, with non-data requests rejected. It checks all seven texture
slots, UVs, texture transforms, material settings, async ordering, material
identity and a pending resource-path reset. Its image host verifies bytes and
loading completion; it does not establish browser decoder or renderer parity.
An independent Chrome 151 run of that packed artifact also passes with the
browser offline and every external request blocked: all 21 native PNG images
decode, all material/geometry assertions pass, and there are no browser errors.
This validates retained-loader packaging and native image decoding, not rendering
or acceleration.

## Collada scenes, textures and animation

Pinned `ColladaLoader` imports, aliases and addon-aggregate imports now participate
in finite standalone resource closure. The package preserves original DAE, image
and TGA bytes, the path captured when loading starts, and resource-path changes
while a model is pending. Image URLs retain the source's literal path-prefix
concatenation, query/fragment identity and XML text semantics.

A bounded metadata reader discovers the first direct image library and follows
the pinned duplicate-ID and `init_from` rules. The original XML parser, geometry,
skeletons, animation, kinematics, texture decoding and runtime `parse()` remain
source-owned. Malformed documents retain their native error behavior. Valid DTD
or custom-entity metadata is explicitly refused with `COLLADA_XML_UNSUPPORTED`
when closing a standalone package; it is not silently classified as a closed
resource graph or automatically redirected to another deployment mode. Unknown
paths, custom managers and escaped loaders retain their existing host boundaries.

Five focused loader cases cover discovery, metadata, texture bases, an actual
animated-model build and the valid-DTD refusal; all 38 adjacent loader checks
also pass. `node tools/ingest/collada_package.browser.mjs` compares the pinned
source with a packed page after the source/build directories and server become
unavailable. Chromium 151.0.7922.34 matches the skinned stormtrooper's 19,554
vertices, 6,518 triangles and three animated poses, independent reloads, the
42,624-vertex elf and four decoded 1024-by-1024 JPEG images, pending path resets,
callbacks, runtime TGA parsing and malformed XML. There are no external requests
or unexpected browser errors. The source's unsupported morph-animation warning
is preserved; this is retained loader functionality, without a performance or
complete loader-family claim.

## KMZ scenes

For finite `KMZLoader.load()` and `loadAsync()` URLs the build copies the
original archive, including its KML, Collada model and embedded images.
The retained r186 parser selects the model and resolves archive images with
its private loading manager. The build does not unpack the ZIP. Images absent
from the archive still use the source's external URL and need a host unless
packaged separately. Custom URL modifiers retain control of request routing.

## LDraw external part libraries

Finite `LDrawLoader.load()` and `loadAsync()` requests now package recursively
referenced local library parts as well as packed MPD models. Discovery preserves
the pinned loader's `parts/`, `p/`, `models/`, as-is, relative and lowercase retry
paths, including `s/` and `48/` standard folders, encoded URLs and internal MPD
cache names. Original model and part bytes remain unchanged; geometry,
materials, construction steps, parsing and runtime cache behavior stay in the
retained source loader.

Finite `setPartsLibraryPath()` changes and confined inline `setFileMap()` string
choices are included even when made after loading starts. Unknown paths,
aliased or accessor-based maps and custom manager boundaries keep their existing
host route. The metadata walk has byte, file and request-work bounds, so cyclic
references cannot cause unbounded build-time discovery.

`three_ldraw_loader_assets.test.mjs` compares actual pinned-source HTTP loading
with relocated output and packed execution after source/build directories
become unavailable. It checks recursive geometry/material values, independent
loads, callback order, each logical URL's manager lifecycle, pending path/map
changes and original malformed/missing-part errors. Successful known resources
come from embedded bytes in the packed test; missing search candidates still
attempt their original host URLs and fail before the source tries its next
candidate. This preserves source retry behavior and supports offline loading
when those failures resolve; it does not promise zero attempted host requests.
Browser rendering and hardware performance are not established by these Node
loader tests.

## 3DS models and material textures

Finite pinned `TDSLoader.load()` and `loadAsync()` requests now package the
original 3DS model and its diffuse, bump, opacity and specular image resources.
Named imports, aliases and addon-aggregate imports use the same resource closure.
The default texture path is captured when loading starts; a finite
`setResourcePath()` change remains live while the response is pending. Image
URLs keep the source's literal prefix concatenation, including leading slashes,
absolute-looking names and query/fragment identity.

A bounded metadata reader visits only the source-supported root, mesh-data,
material and texture-map chunks. It preserves byte-valued, NUL-terminated names,
every distinct duplicate map-name request, and the native reader's tolerance for
names extending past a declared chunk end. Unknown chunks are opaque. Byte,
chunk and string-work limits, including non-advancing chunks, fail explicitly
with `TDS_BUDGET`. The original model bytes, geometry/material parser, runtime
`parse()`, image loaders and malformed-input errors remain source-owned. Custom
managers, dynamic paths and modified or escaping loader instances retain their
existing host routes.

`three_tds_loader_assets.test.mjs` compares the retained source with a relocated
HTTP deployment and a packed application after source/build directories become
unavailable. The fixtures include a four-map triangle and the pinned portalgun
example, whose separately authored normal map follows the example's ordinary
`TextureLoader` path. Exact positions, indices, UVs, material-map settings,
callbacks, progress, independent reloads, runtime parsing and native parse
errors match; all 18 image requests preserve their original bytes, and packed
execution rejects non-embedded requests. The Node host supplies image completion
without decoding PNG/JPEG pixels, so this establishes retained-loader packaging,
not browser image-decoder, rendering or performance parity.

## VRML scenes and external images

Finite pinned `VRMLLoader.load()` and `loadAsync()` requests now package the
original VRML model and the external images its retained parser actually loads.
Named imports, aliases and addon imports use the same discovery. Default image
paths are captured when loading starts, while finite `setResourcePath()` changes
remain live for a pending response. Image URLs retain literal prefixing,
percent-encoded paths and query/fragment identity.

A bounded lexical reader follows the source's selected scene fields and
DEF/USE references, including last-definition lookup and standalone image
nodes. Each image URL field contributes its first entry only when nonempty; later
entries are not fallback requests. Unsupported node fields, collision proxies,
background URLs and a direct `Appearance.texture USE` remain ignored exactly as
in the pinned loader. Quote removal, literal backslashes, comments and Unicode
line separators follow the native grammar. Model bytes, geometry, cameras,
materials, embedded pixel textures, runtime parsing and native errors stay with
the original VRML/Chevrotain parser. Byte, token, node and reference-depth limits
report `VRML_BUDGET`; malformed metadata retains the source runtime error.

`three_vrml_loader_assets.test.mjs` compares actual source HTTP loading with
relocated output and offline packed execution after the original and build
directories become unavailable. It covers the pinned textured mesh, house,
cameras, extrusion and pixel-texture examples plus a textured DEF/USE scene.
Exact geometry, materials, camera projections, cloned/shared identities,
independent reloads, callbacks, progress, pending image-path changes and runtime
parse/error behavior match. All five external image requests retain their
original bytes, and packed execution rejects non-embedded requests. The Node
image host records completion and bytes without browser pixel decoding, so
these checks establish resource closure and retained parser behavior rather
than image-decoder, rendering or performance parity.

## MaterialX documents and texture resources

Finite pinned `MaterialXLoader.load()` and `loadAsync()` requests now package
original MaterialX documents and local image resources in ordinary and standalone
builds. Image inputs inherit the nearest `fileprefix`, including an explicitly
empty override. XML entities, encoded filenames and query/fragment identity keep
their source meaning; prefixes use the native loader's literal concatenation.

Both `loadAsync(url, options)` and `loadAsync(url, progress, options)` are
recognized when options are fresh, inspectable dictionaries. Inline `path`
overrides and finite pending `setPath()` changes contribute their possible image
bases because the source reads the loader path when parsing the response.
`setResourcePath()` retains its source behavior and does not choose these images.

A bounded XML metadata reader discovers resource names without rewriting the
document. The retained loader still owns material selection, node-material
construction, image decoding, callbacks, runtime parsing and errors. Malformed
metadata leaves original bytes for the source parser; byte, node and nesting
bounds report `MATERIALX_BUDGET`. DTD-based texture discovery refuses with
`MATERIALX_XML_UNSUPPORTED` rather than asserting standalone closure.

Mutable or opaque options, unproven progress bindings, unknown pending paths and
consumed `load()`/`dispose()` return aliases leave image discovery on the
existing host route. Custom managers and escaping loaders retain their existing
boundaries. Discarded ordinary loader returns and consumed `loadAsync()`
Promises remain eligible.

All ten cases in `three_materialx_loader_assets.test.mjs` pass, including actual
application build/pack byte preservation and the original MaterialX
parser/compiler requesting an ImageBitmap texture through recording host
interfaces. `materialx_package.browser.mjs` provides source, relocated and packed
browser comparisons, but was not executed because this environment has no browser
binary. Browser image decoding, rendered pixels and performance remain unverified.

## FBX scenes, textures and animation

Finite pinned `FBXLoader.load()` and `loadAsync()` requests now package their
original model bytes and connected external image files. ASCII FBX from version
7000 and binary FBX from version 6400 are inspected only for resource metadata,
including the 64-bit node headers introduced in version 7500. Geometry arrays,
compressed payloads, skeletal bindings, morph data and animations stay with the
retained source parser. Boolean `trimAnimationClips` assignments remain live
source settings; unknown mutations or replacing that field with a callable keep
the opaque host route.

The r186 FBX viewer keeps all 14 model choices, its private loading manager,
clip selection and nested morph controls. Escaped folders or controllers and
custom manager routing prevent menu discovery. The packed image policy follows
connected embedded content (`data:` for strings and `blob:` for binary data).
The pinned tree lacks the `ALPHA.png` requested by `Head_69.fbx`. Its requests
remain host-owned and fail under offline CSP. No replacement image is supplied.

Image discovery follows each Texture node's first connection to a Video node,
uses `RelativeFilename` before `Filename`, and applies the source's Windows-path
basename rule. Unused Videos and later connection children do not add resources.
Embedded image content stays embedded, including the source's shared-filename
deduplication across Video nodes. The metadata scanner does not use a Texture's
`FileName` as its image URL or decompress geometry to discover dependencies.

As with MTL, each load captures its default path while a finite resource-path
reset can affect an already pending parse. FBX uses the literal texture-loader
prefix, including for an authored HTTP URL; it does not inherit MTL's different
absolute-URL exception. Custom managers, unknown paths and escaping loaders
retain their source host behavior. Metadata inspection has explicit byte,
node, nesting, property-count and offset bounds. Malformed metadata leaves the
original model bytes intact for the source parse error; resource-budget failures
remain explicit.

The packed execution regression loads real pinned binary geometry and animation
plus an ASCII skinned model after source and build files are unavailable. It
checks texture completion, independent model instances, a pending resource-path
reset, a quaternion animation sample, skeletal bone motion and trimmed clips,
with non-data requests rejected. A complementary regression preserves ASCII,
compressed-array binary and embedded-image binary triangle models, checking
UVs, material color space, independent loader results and native Blob-image
loading. Both suites retain the original loader and model bytes.

Independent Chrome 151.0.7922.34 offline runs cover both applications. The
authored triangle case decodes five native PNG images, including the source
Blob image, and checks exact red RGBA bytes. The real-model case decodes three
1024-by-1024 PNG images and preserves Suzanne's 2,910 vertices, the animated
cube, and the skinned ball's two trimmed clips and animated bone sample. Both
runs report zero external requests and browser errors. This establishes
retained-loader packaging and native image decoding; rendering and acceleration
are separate claims.

## Validation and boundaries

```sh
node --test tools/ingest/dynamic_import_constants.test.mjs \
  tools/ingest/pack_module_graph.test.mjs \
  tools/ingest/pack_worker_realms.test.mjs \
  tools/ingest/pack_workers.test.mjs \
  tools/ingest/pack_classic_workers.test.mjs
```

The new module-graph suite compares original and emitted modules in separate
native Node worker threads. A resolve-only hook models the document import map;
Node owns ESM linking, JSON parsing, attributes, errors and module identity. The
existing production Blob factory is executed and its actual Blob is read for
worker-module tests. Positive emitted cases execute after their source directory
is renamed out of reach. No production source is substituted or rewritten by the
test harness.

The nested-worker suite executes original and emitted applications in real Node
threads, covering mixed classic/module descendants, repeated strict/sloppy classic
scripts, shared-helper bases, selected-only construction, transferable ArrayBuffer
ownership and native streaming Wasm. Its test-only host adapter supplies local
file responses, synchronous Script-goal importScripts, and browser-shaped message
events. Actual Blob source is read in its creating thread because Node Blob URLs
are thread-local. A raw-copy negative control fails after source removal.

Test teardown lets completed native modules exit or finish initial evaluation
before disposing their isolates. An earlier combined run exposed a Node/V8
SIGTRAP during forced termination at a result message; the original failure log
is retained rather than reported as a pass. No production behavior was changed
to avoid that test-host teardown race.

This is not browser HTML/Worker, HTTP/CORS, CSP, Trusted Types, SharedWorker or GPU
validation. The existing source-CSP refusal, root containment, fresh-output rule
and file/identity/depth/byte limits remain in force. No custom loader, evaluator,
fetch wrapper or worker runtime is added to the production artifact.

### Browser audio worklets

A browser application can register a processor and its static JavaScript
imports and reexports through the original Web Audio API:

```js
const context = new AudioContext();
await context.audioWorklet.addModule(new URL('./dsp/processor.js', import.meta.url));
const processor = new AudioWorkletNode(context, 'my-processor');
```

Direct AudioContext and OfflineAudioContext constructions and constant context
bindings are recognized. In ES modules, setup functions, interaction callbacks,
methods and nested blocks can use an enclosing context without losing the
processor closure. A nearer parameter, declaration, catch/loop binding or class
name still selects its own receiver; mutable or customized receivers retain
their original host route. Classic scripts keep the same-block binding rule.
Document-relative string arguments resolve from the document base.
Module-relative URL arguments resolve from the
calling module. The options and the returned Promise stay under host control.
Different processor entries share the same imported DSP module identity within
a context. Multi-file builds support static cycles; the standalone export
embeds acyclic graphs using worklet-local module URLs. Worklet source with
observable import.meta or typed module imports needs its original host route.
The document import map does not resolve worklet imports.
