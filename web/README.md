# frankenthreed.com

The project's website: one static page built with Bun and served by a Cloudflare Worker with static assets.

```bash
bun install
bun run facts      # evidence/ → src/data/facts.json (evidence/ is not in git; the JSON is)
bun run scenes     # builds both live scenes into .scenes/<build>/ and points scenes/manifest.json at it
bun run shots      # photographs stock and Studio versions of every view into media/scenes/
bun run test       # tsc, then bun test
bun run build      # out/, then check.ts
bun run smoke      # drives out/ in Chrome on a desktop and a phone viewport (add --live, --shots)
bun run deploy     # test, build, wrangler deploy
```

`scenes`, `shots` and the live checks need the pinned Three.js checkout in `../upstream/three.js`, the Node tooling in `../tools`, and Chrome with WebGPU.

## What the numbers come from

Nothing on the page is typed in by hand if it can be measured.

- Example and scenario results: `../evidence/flagships/*.json` and `../evidence/parity_metal3_*_strict.log`, through `src/facts.ts`.
- Speed: `../evidence/jmpe/results.json` and `../evidence/03.8/h2_metal3_analysis.md`.
- File sizes and module breakdown: the scene builds themselves, through `src/sizes.ts`.
- The guard figure's kernel: compiled at build time by `../tools/ingest/numeric_kernel.mjs` and run by the unmodified `numeric_kernel_runtime.mjs`.
- Routing rules: `../tools/ingest/renderer_route_build.test.mjs` and the fallback order in `build_application.mjs`; `src/site.test.ts` keeps the figure's logic in step.
- Relight diagrams in `src/relight.ts` illustrate the renderer. The light grid reads its current allocation from `gpu_clustered_lighting.mjs` and compares it with the list grid at `b9e1ae38`. The shadow sequence follows the cached spotlight case in `gpu_csm_pcss.test.mjs`. The lens diagram projects an evenly spaced ring through the contact basis in `animation_output.mjs`. The water diagram shows the four sample positions from `mirror_taps` in `gpu_surface_light.mjs` for four example ellipses.
- The chrome sphere in `src/highlights.ts` is an SVG illustration. The floor controls follow `plane_reflection` and the filter count in `gpu_surface_light.mjs` for a small rigid plane with uniform normals and no added grain. The blur is illustrative. The rim uses a slice of `indirect_visibility` in `animation_render.mjs` at 93° and roughness 0.20.
- The HDR bars show red-channel readings before tone mapping from the constant grey cases in `gpu_texture_visual_pipeline.test.mjs` (F3D-VQ2.1). Chrome WebGPU on Apple Metal 3 ran the same inputs with the 32-bit temporal filter from `aa9e95d5` and `f500e894`. The 16,384 case loses one corner with weight 1/16 to a depth mismatch. The 65,504 case uses the full filter. Each bar is relative to its own input.
- Fern cutouts in `src/coverage.ts` use the two filters in `asset_conditioning.mjs`. The site build samples both mip chains with clamped bilinear filtering, counts the passing pixels and encodes those same masks as PNGs.

`scenes/manifest.json` records the commit each scene build came from and any uncommitted files under `tools/`, `crates/` or `examples/` at the time.

## Scenes and licences

- High Street (`scenes/high-street/`) is procedural geometry written for this repository.
- Winter Baths is `../examples/winter-baths/`. Its panorama and textures come from Poly Haven; the build recompresses them.
- Both scenes ship with the project's `LICENSE` (MIT with the OpenAI/Anthropic rider) and Three.js's licence beside its files.

Builds never delete anything: `build.ts` writes a new folder, swaps it in, and moves the previous `out/` into `.previous/`.
