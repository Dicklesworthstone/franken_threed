# Pilot results after the baseline

The initial review used `44ecea11`. These follow-up measurements cover the changes in the implementation commit that contains this file. They are separate from the independent checks of the initial review.

## What reached the browser

- **C018, f3d-01-upstream-pin-and-census-xd4q.7**. A Studio or Cinematic request alone now asks the existing whole-graph checks to consider both renderer families. Explicit switches still limit the search. Empty graphs cannot authorize a substitution through a hypothetical WebGL site. All nine combinations of H2, H1 and the lightmap app with zero, one applicable or both flags made the expected choice. Only H2 substituted. The two retained WebGPU apps presented successfully in Chrome. This establishes startup and output, with Inspector interactions still to qualify.
- **C015, f3d-01-upstream-pin-and-census-xd4q.4**. At frame 24 Cinematic suppressed the red material. Disabling volumetric fog left the PNG identical. Disabling aerial perspective restored red and matched the rebuilt Cinematic image. Automatic aerial perspective now follows generated sky ownership, preserving authored backgrounds and transparent embeds. Aerial dispatches fell from 24 to zero over those frames. A live GPU test switches backgrounds and checks haze returns. Review of poses, cuts, exposure and user preference remains open.
- **C014, f3d-01-upstream-pin-and-census-xd4q.3**. The Studio trace covered 680 pass intervals in 20 frames. Some overlap, so summing them overstates costs. In the enhanced texture path the half-precision Dual Kawase shader now uses a linear sampler in place of four manual loads and interpolation per tap. It keeps all levels and taps. Its clamp occurs after sampling. General bloom, the full-precision path and parity retain their previous implementations. The filter can round differently. At frame 24, 1,619 of 921,600 pixels changed, by at most one 8-bit level per channel. This comparison is specific to that frame. No exact-output qualification follows.

## How much this changed

Apple M5 Ultra, macOS 27.0.1, Chrome 159.0.8154.58, Metal 3 hardware, 1280×720 canvas, fixed shiny r186 Marching Cubes, scale 1, two outstanding credits. No numeric specialization in these runs. Each row contains eight alternating pairs. Columns show median completed logical FPS, geometric mean paired throughput ratio, descriptive 95% interval by resampling four adjacent order blocks, and pairs won. Each reconstruction checks candidate presentations and the first and last scene state. This shared workstation run excludes startup and display pacing.

| Run | Warm + timed frames per side | Reference | Candidate | Ratio and interval | Wins |
|---|---:|---:|---:|---:|---:|
| [Filter prototype vs previous Studio](paired-sampler.jsonl) | 24 + 240 | 200.4 | 213.8 | 1.062 [1.045, 1.080] | 7/8 |
| [Keeping manual extraction vs previous Studio](paired-guarded.jsonl) | 24 + 240 | 205.7 | 212.3 | 1.025 [0.999, 1.050] | 5/8 |
| [Fresh Studio build vs previous Studio](paired-final.jsonl) | 72 + 300 | 192.6 | 201.8 | 1.035 [1.009, 1.053] | 6/8 |
| [Same fresh build vs unmodified WebGL2](paired-stock.jsonl) | 72 + 300 | 326.1 | 202.9 | 0.612 [0.605, 0.620] | 0/8 |

The fresh build comparison starts with the candidate, reversing prototype order. A separate two-pair trace of 600 credits per side showed median, p95 and p99 acknowledgment delays of 8.8, 17.7 and 23.1 ms for fresh Studio against 9.7, 19.5 and 27.0 ms previously. These include queueing and host scheduling. They do not estimate panel refresh or input latency. The large gap against WebGL2 remains.

The [offline viewer](../../../evidence/route-xd4q.7-BQyekM/Compare.html) and observer scripts are local to this checkout. Only Marching Cubes is synchronized by frame number. The rest use fixed virtual time after load. The viewer pairs 4 original, 4 prior Cinematic and 8 new captures. The older Cinematic builds requested numeric specialization. The original and rebuilt H2 images used for comparison of the haze fix were also checked with that flag off.

## Repeat the paired checks locally

Use the repository root and new output names for builds. The current browser build uses

```sh
node tools/ingest/cli.mjs --entry upstream/three.js/examples/webgl_marchingcubes.html \
  --document-root upstream/three.js --package-root upstream/three.js \
  --visual-preset studio --build-app "$OUT/fast" --output "$OUT/fast.json"
```

The earlier Studio comparator used the same options and emitted `web.json` before the bloom change. Runtime chunk SHA-256 prefixes were `dbed93ec2dadae94` and `1ed5f59b7db42644` for previous and fresh Studio. The local observers adapt the existing H2 completion runner to measure the actual canvas. They preserve the two-credit mechanism. Use the local evidence directory for the measured builds.

```sh
OUT="$PWD/evidence/route-xd4q.7-BQyekM"
for OBS in final-pair stock latency
do
  F3D_H2_FRAMES=300 node --import "$OUT/$OBS.mjs" \
    tests/e2e/webgpu_renderer/h2_completed_frames.mjs --driver cdp --candidate-report "$OUT/fast.json"
done
```
