# Pilot results after the baseline

The initial review used `44ecea11`. The first fixes and captures used `beb05ab0`. The follow-up review below checks the revised filter and atmosphere handling. **The previous timing summaries are withdrawn.** The workstation was shared and the performance Bead is open again.

## What reached the browser

- **C018, f3d-01-upstream-pin-and-census-xd4q.7**. A Studio or Cinematic request alone now asks the existing whole-graph checks to consider both renderer families. Explicit switches still limit the search. Empty graphs cannot authorize a substitution through a hypothetical WebGL site. All nine combinations of H2, H1 and the lightmap app with zero, one applicable or both flags made the expected choice. Only H2 substituted. The two retained WebGPU apps presented successfully in Chrome. This establishes startup and output, with Inspector interactions still to qualify.
- **C015, f3d-01-upstream-pin-and-census-xd4q.4**. At frame 24 Cinematic suppressed the red material. Disabling volumetric fog left the PNG identical. Disabling aerial perspective restored red and matched the rebuilt Cinematic image. Automatic aerial perspective now follows generated sky ownership, preserving authored backgrounds and transparent embeds. Aerial dispatches fell from 24 to zero over those frames. A live GPU test switches backgrounds and checks haze returns. Review of poses, cuts, exposure and user preference remains open.
- **C014, f3d-01-upstream-pin-and-census-xd4q.3**. Studio can use a hardware sampler for half-precision Dual Kawase bloom when the visual pipeline produces nonnegative HDR. General inputs retain per-texel clamping before interpolation. The original sampler comparison changed 1,619 of 921,600 pixels at frame 24, by at most one 8-bit level per channel. It did not establish equal output.

## Fresh review

A constant HDR field exposed overflow in both half-precision filters. The two-level test produced red 36,832 instead of 30,720. The shader now sums the Karis groups in full precision and reserves range for additive upsampling. Both filters produced the expected RGB and alpha at one, two, five and six levels. The atmosphere test now switches backgrounds and fog without forcing history resets, reads the resulting pixels and verifies that stable frames keep their history.

On the same Chrome and Metal host, the rebuilt Studio module and single-file application produced identical PNGs at 1280×720 on Marching Cubes frame 24. Against the previous Studio build, 2,526 pixels changed by at most one 8-bit level per channel. Cinematic matched the previous corrected PNG byte for byte. Studio reported native bloom filtering enabled. Disabling shader-f16 disabled it as well. These observations cover one frame and do not establish a visual preference.

## Unscored timing archive

All eight trace files contain eight pairs each. I rechecked the arithmetic, presentation counts and matching start and end states for all 64 pairs, including [the prototype](paired-sampler.jsonl), [manual extraction](paired-guarded.jsonl), [the previous Studio comparison](paired-final.jsonl) and [the WebGL2 comparison](paired-stock.jsonl). The hardware was an Apple M5 Ultra running macOS 27.0.1, Chrome 159.0.8154.58 and Metal 3. There is no record of exclusive use. These traces predate the HDR fix. A new comparison needs a reserved device, separate frame-tail and quality checks, and current artifacts.

The [offline viewer](../../../evidence/route-xd4q.7-BQyekM/Compare.html) and observer scripts are local to this checkout. Only Marching Cubes is synchronized by frame number. The rest use fixed virtual time after load. The viewer pairs 4 original, 4 prior Cinematic and 8 new captures. The older Cinematic builds requested numeric specialization. The original and rebuilt H2 images used for comparison of the haze fix were also checked with that flag off.

## Reproduce the workload

For a fresh browser build, set `OUT` to a new output directory and run this from the repository root.

```sh
node tools/ingest/cli.mjs --entry upstream/three.js/examples/webgl_marchingcubes.html \
  --document-root upstream/three.js --package-root upstream/three.js \
  --visual-preset studio --build-app "$OUT/fast" --output "$OUT/fast.json"
```

The following commands refer only to the archived builds and observers in this checkout. The Studio builds used `web.json` and `fast.json` with runtime chunk SHA-256 prefixes `dbed93ec2dadae94` and `1ed5f59b7db42644`. The observers use the H2 canvas with two outstanding frames. Run timing trials only on a reserved, uncontended physical device.

```sh
OUT="$PWD/evidence/route-xd4q.7-BQyekM"
for OBS in final-pair stock latency
do
  F3D_H2_FRAMES=300 node --import "$OUT/$OBS.mjs" \
    tests/e2e/webgpu_renderer/h2_completed_frames.mjs --driver cdp --candidate-report "$OUT/fast.json"
done
```
