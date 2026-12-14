# The same scene has to win twice

**[Implementation update](.mor/run-20261214T185043Z/repro/RESULTS.md)** · The opt-in route, Cinematic haze correction and Studio bloom changes are now in the browser build. The revised Studio still lost all eight pairs against WebGL2. The following review describes the baseline.

**Decision for the next two pilots · 14 December 2026 · 44ecea11**

Aim for an enhanced default that keeps the application working, wins a blind comparison in motion and completes substantially more frames on the same hardware. The owner explicitly prioritizes those outcomes over universal visual sameness (C001). **Withhold the default switch today.** The current Studio path lost every timed pair against Three.js on the first pilot, and Cinematic erased the defining red material in one of our captures. Keep a source-look option and the existing parity controls for diagnosis. Freeze unrelated compatibility expansion while testing these decisions. Working interactions, readbacks, shaders, exports and native handles remain required (C013, C027).

## What the current build did

On an Apple M5 Ultra running macOS 27.0.1, Chrome 159.0.8154.58 and Metal 3, I timed the ordinary shiny Marching Cubes app on the **canvas** at 1280×720. Each row is a separate session. The two FPS values are medians. The ratio is the geometric mean of eight paired throughput ratios, so it can differ from dividing the medians.

| Candidate and comparison | Reference FPS | Candidate FPS | Ratio and descriptive 95% interval | Wins |
|---|---:|---:|---:|---:|
| Studio with specialization vs r186 WebGL2 | 324.9 | 173.4 | 0.526× [0.504, 0.549] | 0/8 |
| Parity with specialization vs r186 WebGL2 | 325.5 | 283.7 | 0.875× [0.840, 0.919] | 0/8 |
| Studio specialization on vs off | 187.2 | 169.3 | 0.923× [0.863, 0.986] | 2/8 |
| Same comparison, longer warmup and reversed starting order | 194.2 | 175.0 | 0.911× [0.881, 0.939] | 0/8 |

C005 and C007 cover these observations. Each side took 24 warmup steps then 120 timed steps, or 96 and 240 in the last row. Two outstanding frames, GPU completion, presentation counts and matching endpoint state. The interval resamples four paired order blocks within each session. The workstation was shared. This measures completed logical frames, excludes startup and cannot establish actual display cadence, per-frame image equality, a particular kernel's cost or cross-device results. The earlier 0.948× paired median was a different offscreen comparison (C003). The short Safari bridge comparison likewise cannot select a real app architecture (C006).

[Compare the actual frames](evidence/enhanced-44ecea11/Compare.html) locally. Four stock WebGL applications produced 12 comparisons, including eight enhanced captures on the multi-target path at scale 1. The robot darkens and Cinematic turns the reflective red surface pale blue-white. Marching Cubes was captured at frame 24. The other scenes used a controlled clock after loading with unequal presentation counts. The separate WebGPU lightmap application did not enter the requested route in any of three builds. Only its reference is shown. These are stills, with no vote on preference or comparison to a Blender ground truth. The earlier 320×180 sphere-grid brightness test cannot supply that vote (C004, C008).

## First five priorities

1. **Select the final color image safely (C013).** The easiest way to fail this product is to improve a screenshot while breaking a selection mask or grading a UI twice. Classify what consumes a pass, keep data and authored output intact, and decide native ownership before canvas binding. Start with an explicit enhancement request. If separability cannot be proven, keep that renderer working through its original path.
2. **Find what Studio pays for (C014, partial).** Profile the actual canvas with effects enabled. Inspect CPU preparation, uploads, pass boundaries, texture stores and GPU completion together. Charge invalidation and warmup separately. The measurements identify an expensive configuration, not its cause. Only eliminate a proven redundant operation. Keep a change when an unchanged-picture paired lower bound exceeds 1 and state checks pass.
3. **Fix readability before adding effects (C015).** Isolate lighting, exposure, fog, bloom and the display transform on the robot, metal, lamp and helmet. Seek shaped highlights and readable shadow detail. Reject clipped surfaces, crushed faces, double grading and exposure jumps on cuts. Preserve the authored look where the image loses a blind comparison.
4. **Make specialization selective (C016).** Test field generation and polygonization independently at 28³ with 10 blobs and 40³ with 16. Include guard, conversion, copying, stale-byte handling, uploads and fallback costs. Keep the source path on ties or failure. Two losing on/off comparisons justify this experiment without identifying a losing kernel.
5. **Get the 4,000-object app onto a measurable route (C002, C017).** H1 retained the upstream backend. Preserve both URL and stored Inspector preferences, controls and navigation. Verify the real constructor first. Then compare stable and invalidated bundle replay against the actual bundled reference. Separate changing transforms from recorded command changes. Stop if checking membership costs more than the avoided work.

## Ten complementary decisions

6. **Make the enhanced request reach the renderer (C018).** A Studio build can still emit an upstream constructor. Surface actual ownership and bypass reasons.
7. **Judge motion independently (C019).** Blind randomized same-camera clips and interactions including an interior and held-out scenes. Keep ties and failures.
8. **Test missing-light fill (C020, hypothesis).** Add private indirect fill and contact cues only in their absence. Reject double shadows or altered exports.
9. **Connect one static asset bake (C011, C021).** Prove derived occlusion reaches indirect light on an eligible mesh. Protect existing occlusion and invalidate on edits.
10. **Reuse one stable lighting result (C022, hypothesis).** Test one measured shadow or reflection bottleneck against forced refresh. Stop on stale data or negative net savings.
11. **Protect motion history (C023).** Check motion vectors, disocclusion, jitter and resets at native resolution before experimenting with reconstruction.
12. **Feed the governor real completions (C012, C024).** Reject duplicates and stale samples. Lock quality for fixed comparisons. Report actual dimensions.
13. **Measure physical hardware separately (C010, C025).** Split GeForce, Radeon, M4, M5, recent iPhone and iPad results. Add M4 and iPad coverage. Check tail latency and sustained heat.
14. **Bound one GPU geometry experiment (C026, hypothesis).** The tetrahedral emitter has different pre-cap vertex counts on 248 of 256 possible sign masks by enumeration. This is not a frequency estimate. The export case observed 300,000 vertices against a draw count of 12,402. Require source topology, ordering and observable tails or use synchronous source execution before an escape.
15. **Make one promotion decision (C027).** Require working behavior, a clear preference in blind motion review and throughput on the same settings. Keep the existing matched-output score separate. A proposed hurdle is a 2× paired lower bound per required pilot with 3× geometric mean as a stretch. Those are proposed targets. Failures stay in the denominator. Narrow or reconsider the route if the pilots cannot pass together.

## Provenance

Run `20261214T185043Z`. [Case](MOR_CASE.md) · [Audited claims](MOR_CLAIMS.jsonl) · [Paired raw data and frame identities](.mor/run-20261214T185043Z/repro) · [Independent checks](.mor/run-20261214T185043Z/audit). The interactive comparison and local observer scripts live in the ignored evidence directory. No production renderer changes or cross-device qualification are implied.

## Execution order in Beads

Epic `f3d-01-upstream-pin-and-census-xd4q`. The first child records the baseline. Numbers below are child suffixes, with dependency order taking precedence over rank. A measured rejection can finish an experiment. A release still needs positive results.

| Child | Work | Needs |
|---:|---|---|
| .2 | Protect legacy behavior when enhancing final scene color | .7 |
| .3 | Profile Studio on the H2 canvas and remove one measured redundant operation | Ready at baseline |
| .4 | Restore red metal and character readability with one bounded finish | Ready at baseline |
| .5 | Make the H2 numeric dispatch decision with real app timings | Ready at baseline |
| .6 | Test warm reuse against the actual bundled 4,000-object H1 reference | .17 |
| .7 | Route explicit Studio and Cinematic builds through eligible constructors | Ready at baseline |
| .8 | Compare matched real motion, controls and interiors blind | Ready at baseline |
| .9 | Test private fill and contact shadows on underlit materials | .2, .4, .8 |
| .10 | Connect indirect-only occlusion to one static imported mesh | .2 |
| .11 | Reuse one expensive lighting result across stable frames | .3 |
| .12 | Keep moving edges stable at native scale through cuts and edits | .8 |
| .13 | Drive adaptive quality from uniquely completed frames | .3, .12 |
| .14 | Set up matched runs for GeForce, Radeon, M4, M5, iPhone and iPad | Ready at baseline |
| .15 | Test a GPU H2 surface only behind a synchronous escape boundary | .5 |
| .16 | Decide the enhanced default using the same artifact for all criteria | .18, .19, .20, .21, .22, .23 |
| .17 | Preserve Inspector choices while routing the real H1 app | .7 |
| .18 | Run paired app and motion trials on NVIDIA GeForce | .2, .3, .4, .5, .6, .12, .14 |
| .19 | Run paired app and motion trials on AMD Radeon | .2, .3, .4, .5, .6, .12, .14 |
| .20 | Run paired app and motion trials on Apple M4 | .2, .3, .4, .5, .6, .12, .14 |
| .21 | Run paired app and motion trials on Apple M5 | .2, .3, .4, .5, .6, .12, .14 |
| .22 | Run paired app and motion trials on late-model iPhone | .2, .3, .4, .5, .6, .12, .14 |
| .23 | Run paired app and motion trials on late-model iPad | .2, .3, .4, .5, .6, .12, .14 |
