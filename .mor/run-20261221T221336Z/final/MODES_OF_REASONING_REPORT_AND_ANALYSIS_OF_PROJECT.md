# Low Sun and the automatic Forward Studio renderer

**Fix the incorrect shadow-cache hit first. Test the sunset transitions independently.** A directional light or caster can move while the cache reports unchanged depth. A tiny change in sun elevation can also remove an entire inferred floor. Both problems have reproducible inputs. The large-draw, glare, mixed-shadow and actor proposals still need independent trials.

This is a decision for ordinary r186 apps at `027d958f`, with no new author settings. Preserve authored behavior and explicit source, parity and native paths. A changed appearance needs a separate visual evaluation. No new default or performance claim is approved here (C001, C002, C027).

## What changed the decision

| Evidence | Consequence |
| --- | --- |
| At world X = 2²⁴, moving a caster by 0.5 left a stale hit. Moving only the light and target did too. Forced refresh changed the staged clip translation in each case (C015–C017). | Check both inputs before composing in double precision or establish equality at every affected packed use. This is command evidence. Confirm depth and final pixels separately. |
| In the fixed 800×450 city, the step .12001 → .11999 changed 131,405 pixels by at least 10 in one RGB8 channel. The prototype changed 6. At .0001 → 0 the counts were 79,301 and 252 (C003). | Test the floor, the neutral lighting endpoint and every adjacent step. A good pair can hide a seam one frame later. |
| At .12001 the fitted map produced 25.959, 14.380 and 3.911 texels per radius for box heights 1, 2 and 8 (C004). | The prototype’s 4–16 ramp would suppress the tall fit. Validate existing good poses before setting a curve. |
| One recorded instance bundle encoded 3,168 instances. Its counterpart encoded 64 + 96 + 128 + 144. Images matched in 120 synthetic pairs and 24 H5 pairs. Ten publication states reported equality (C018). | A cached execution need not encode new ranges. Measure executed work. The separate instancing performance example chose the source renderer. |
| Changing a pooled span array in place replayed a stale interior start. The existing producer uses fresh arrays (C019). | Preserve immutable spans and include an A → B → A test with equal endpoints. Never infer a gap from samples. |
| In the 80° diagnostic the disc error fell from 3.183 to 1.779 percentage points, yet estimated visibility increased on three closing steps (C009). | Check the composited star through motion and occlusion. A smaller average error cannot prove stable output. |
| A skinned sphere received chart −1. An eligible lit core shader can still sample local lighting there (C011). | Prove the actual actor’s route before adding any approximation. The game’s own field error cannot establish a missing F3D cue. |

## Five highest-value steps

The order reflects the cost of a wrong default and how cheaply each idea can be falsified. Only the first is an established cache correctness repair.

1. **Repair the two transform comparisons** (C015–C017). Compare each changed pose to a forced refresh, then demand a real hit on the next identical pose. Keep explicit refresh and freeze semantics.
2. **Keep support through sunset** (C003–C007). Try a reversible blend of the full inferred contribution, including wet reflections. Reject any loss of tall-model support or jump at a new threshold. Preserve the no-fit endpoint.
3. **Skip only proven gaps in expensive fixed draws** (C018–C021). After end trimming, use samples to decline a scan. Every omitted block needs its own proof. Keep the original order, first instance, callbacks, picks and stats. Drop the change if the saved work fails to pay for refits, scans and bundle churn.
4. **Stabilize the compact solar highlight** (C005, C009–C010). Test the actual angular profile against current HDR and depth for an identifiable stock disc. Preserve exposure, clouds, broad scatter and other emitters. Retain the existing lens on uncertain attribution.
5. **Reproduce the first bad frame automatically in tests** (C025). Use the existing clock and input history. Repeat a sun crossing and a partial matrix upload in fresh contexts from the original initial data. The current CPU array alone can expose an unpublished edit. Require independent reproduction without editing the app.

## Ten useful extensions and their limits

| Order | Extension | Decisive check |
| --- | --- | --- |
| 6 | Consume the stock Sky snapshot once per use (C005) | Two queued views get their own published values, with no extra getters or double cloud loss. |
| 7 | Separate the zero-sun lighting limit (C007) | Match ordinary contact with fixed HDR through every 1× and 4× coverage pattern and pressure state. |
| 8 | Keep static depth under moving casters (C022–C023) | First show repeated costly work. A dedicated 2D base must match full redraw even after the last mover leaves. |
| 9 | Reuse resident bounds across views (C020) | Opposing cameras and light-only casters keep distinct membership after partial uploads. |
| 10 | Preserve local directional lighting on actors (C011–C012) | Test opposing normals, walls and apertures against the active shader before trying two heights. |
| 11 | Add only missing contact from a current pose (C013) | A lifted limb, empty gap or glass pane must show no new mark. Keep already shadowed energy intact. |
| 12 | Scissor the two mask filters independently (C008) | Compare scratch, mask, height and final bytes. Full clears, exact taps and a qualified benefit are required. |
| 13 | Retry optional work only with stable headroom (C026) | Use the current pressure owner if fixed guards are insufficient. No second controller or quality cuts. |
| 14 | Check unresolved private detail at grazing angles (C014) | Require lower moving error without softening resolved paving or filtering water twice. |
| 15 | Test a restricted cutout prepass (C024) | Stop before adding a pass unless overdraw, identical sample coverage, depth lifetime and net benefit are demonstrated. |

The remaining ideas were screened out (C028). Global grading, lens dirt, grain, blanket temporal reconstruction, reduced resolution and course-specific data impose assumptions ordinary applications never supplied. Avoid speculative omissions, scene mutations and always-on capture.

## Working from Beads

The epic is `f3d-01-upstream-pin-and-census-low-sun-y7oj`. Append the suffix below to that ID. Every card includes its own tests and fallback. Run the command on the first line to start with the reproduced defect.

```sh
br show f3d-01-upstream-pin-and-census-low-sun-y7oj.5.1 --json
br ready --label low-sun --json
br list --all --label low-sun --limit 0 --json
```

| Scope | Suffix | First useful result |
| --- | --- | --- |
| Ordinary route and controls | `.1` | Verify the selected backend without forcing it. |
| Sunset | `.2` | Check the existing per-use snapshot in `.2.1`. Test the floor and horizon separately. |
| Solar lens | `.3` | Establish disc ownership before adding a depth binding. |
| Instances | `.4` | Reproduce the hidden island and partial upload in `.4.1`. |
| Shadows | `.5` | Repair relative motion in `.5.1`. Independently screen real scenes in `.5.3`. |
| Actors | `.6` | Determine the live receiver in `.6.1` before changing its lighting. |
| Replay, pressure, private detail, cutouts | `.7`–`.14` | Each trial has a separate verification task. |
| Combined behavior and performance | `.15`, `.16` | Compare surviving changes without blocking independent correctness repairs. |

## What would justify promotion

Existing work on motion, fill, reuse, pressure and hardware retains its original decisions. An experiment may end with a documented rejection and a working fallback. A missing result stays visible.

Use an ordinary build without overrides alongside forced new submission and exact native controls. The current flagship and hero runners explicitly select renderer routes. A pass there alone cannot establish the default. Isolate every change and retest the survivors together at identical settings. Preserve failed cases and distinguish code ownership, functionality, visual preference and completed-frame throughput (C001, C027).

**The earlier timing estimates are withdrawn.** The study supplied no verified uncontended reservation. Rerun on named, reserved physical devices using frozen matched configurations, independent paired blocks, confidence bounds, cold and warm behavior, sustained controls and memory limits. A changed-look comparison cannot establish parity speed (C002, C027).

## Evidence and limits

The [original reference](https://claude.ai/artifact/Ad1AgixsAzWAp4y6p6zkCA) was inspected previously. This review rechecked the captured study data and project code. It did not refetch the game or independently verify its complete offline field. The study’s raw browser files are local and the tasks carry reproduction instructions.

[Current renderer checks](https://github.com/Dicklesworthstone/franken_threed/blob/main/.mor/run-20261221T221336Z/STATE.md) exercised all 29 test files named in the cards, with filters on some suites. All 588 selected tests passed, including three gated checks rerun with WebGPU enabled. Some checks allow a fallback adapter. The results establish a starting point for the proposed work. They give no release or benchmark qualification.

Run `20261221T221336Z` has 17 verified scoped statements, including recommendations to test, and 11 hypotheses. See the [case and evidence index](MOR_CASE.md), [claim ledger](MOR_CLAIMS.jsonl), [audits](https://github.com/Dicklesworthstone/franken_threed/tree/main/.mor/run-20261221T221336Z/audit) and [executable probes](https://github.com/Dicklesworthstone/franken_threed/tree/main/.mor/run-20261221T221336Z/raw). Claim identifiers apply only within this run. For earlier issue references use the [14 December report](https://github.com/Dicklesworthstone/franken_threed/blob/027d958f621684455cf4e2250e60df3c75a9b6fd/.mor/run-20261214T185043Z/final/MODES_OF_REASONING_REPORT_AND_ANALYSIS_OF_PROJECT.md), [case](https://github.com/Dicklesworthstone/franken_threed/blob/027d958f621684455cf4e2250e60df3c75a9b6fd/.mor/run-20261214T185043Z/final/MOR_CASE.md) and [ledger](https://github.com/Dicklesworthstone/franken_threed/blob/027d958f621684455cf4e2250e60df3c75a9b6fd/.mor/run-20261214T185043Z/final/MOR_CLAIMS.jsonl).
