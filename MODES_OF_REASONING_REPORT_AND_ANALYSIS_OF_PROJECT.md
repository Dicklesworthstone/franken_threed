# The same scene has to win twice

**[Implementation update](.mor/run-20261214T185043Z/repro/RESULTS.md)** · The browser build now routes eligible opt-in scenes and corrects Cinematic haze and HDR bloom. **Performance remains unverified.** The workstation was shared. The earlier timing summaries are withdrawn.

**Decision for the next two pilots · 14 December 2026 · 44ecea11**

Aim for an enhanced default that keeps the application working, wins a blind comparison in motion and completes substantially more frames on the same hardware. The owner prioritizes those outcomes over universal visual sameness (C001). **Withhold the default switch today.** The baseline Cinematic capture lost the defining red material. Neither motion preference nor a hardware speed gain has been established. Keep the source look and the existing parity controls for diagnosis. Working interactions, readbacks, shaders, exports and native handles remain required (C013, C027).

## What the current build did

The baseline used the shiny Marching Cubes application at 1280×720 on an Apple M5 Ultra running macOS 27.0.1, Chrome 159.0.8154.58 and Metal 3. C005 and C007 record the original shared-host observations. The traces compare Studio and parity with WebGL2 and toggle specialization within Studio. I checked paired start and end states, candidate presentation counts and completed logical frames. These checks leave intermediate image quality, display cadence and input latency unresolved.

The shared host disqualifies these timings under the project’s benchmark rules. Use the archived observations to reproduce the workloads only. Repeat on a reserved physical device before drawing a performance conclusion. The earlier offscreen comparison (C003) and Safari bridge probe (C006) also cannot establish application performance.

[Compare the actual frames](evidence/enhanced-44ecea11/Compare.html) locally. Four stock WebGL applications produced 12 comparisons, including eight enhanced captures on the multi-target path at scale 1. The robot darkens and Cinematic turns the reflective red surface pale blue-white. Marching Cubes was captured at frame 24. The other scenes used a controlled clock after loading with unequal presentation counts. The separate WebGPU lightmap application did not enter the requested route in any of three builds. Only its reference is shown. These are stills, with no vote on preference or comparison to a Blender ground truth. The earlier 320×180 sphere-grid brightness test cannot supply that vote (C004, C008).

## First five priorities

1. **Select the final color image safely (C013).** The easiest way to fail this product is to improve a screenshot while breaking a selection mask or grading a UI twice. Classify what consumes a pass, keep data and authored output intact, and decide native ownership before canvas binding. Start with an explicit enhancement request. If separability cannot be proven, keep that renderer working through its original path.
2. **Find what Studio pays for (C014, partial).** Profile the actual canvas with effects enabled. Inspect CPU preparation, uploads, pass boundaries, texture stores and GPU completion together. Charge invalidation and warmup separately. Only eliminate a proven redundant operation. Keep a change when an unchanged-picture paired lower bound exceeds 1 and state checks pass.
3. **Fix readability before adding effects (C015).** Isolate lighting, exposure, fog, bloom and the display transform on the robot, metal, lamp and helmet. Seek shaped highlights and readable shadow detail. Reject clipped surfaces, crushed faces, double grading and exposure jumps on cuts. Preserve the authored look where the image loses a blind comparison.
4. **Make specialization selective (C016).** Test field generation and polygonization independently at 28³ with 10 blobs and 40³ with 16. Include guard, conversion, copying, stale-byte handling, uploads and fallback costs. Keep the source path on ties or failure. A whole-application toggle cannot identify an individual kernel’s cost.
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
