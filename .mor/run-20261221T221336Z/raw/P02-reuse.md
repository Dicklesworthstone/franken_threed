RESULT_STATUS: MATERIAL_INCREMENT

# P02-reuse · 20261221T221336Z

## What I checked

At 027d958f621684455cf4e2250e60df3c75a9b6fd, I traced automatic Forward Studio from route selection through captured draws, resident bounds, bundles, shadow publication and receiver tiles (E001–E003, E006, E010, E015). I inspected .beads/issues.jsonl for xd4q.11, .85, .86, .105 and .114 (E014). I checked E007 and E012 against the two local JSON files with matching SHA-256 prefixes. E011 is limited here to the archived revision, module digests and scheduling context. The trace totals 1,800 rider passes, 104 static clears and 445 static loads. This establishes no F3D cost or product result (E016).

Node v26.8.1 from the repository root. Existing command and source fixtures passed 4/4 and 9/9. No browser, physical GPU, product build or timing qualification.

```sh
NODE_DISABLE_COMPILE_CACHE=1 node --test --test-name-pattern='fitted sun bounds|each depth view|instance block bounds|source byte versions' tools/ingest/{animation_render_native_instances,gpu_instance_attributes}.test.mjs
NODE_DISABLE_COMPILE_CACHE=1 node --test --test-name-pattern='manual first frame|frozen maps retain|buildStaticShadowSignature|Static shadow hits|Auto-CSM3: 3-layer array|Auto-CSM3 multi-group|a fitted map leaving|standard staticCache|cached spot layers' tools/ingest/{three_shadows,gpu_csm_pcss}.test.mjs
```

## Candidate claims

### P02-R1 · PROPOSED · observation · E010 E015 E017

The single-map owner accepted a hit in two cases where forced redraw staged a different clip transform. At x = 2²⁴, moving the box by 0.5 or moving the directional light and target together by 0.5 yielded render counts 1, 1, 2 and hit counts 0, 1, 1 across initial, moved, forced frames. The last submitted clip X translation stayed 0.000781250186 on the hit. Forced redraw gave +0.10078124702 or −0.10078124702 respectively.

This is a command-level result for native r186 light, F3D shadow owner, real packing and a recording device. No browser pixel delta or scene prevalence follows. A forced redraw at the identical moved pose rules out a change of requested pose between the compared frames. Recheck with E017 below. The mismatch matters before extending the same key to more frames.

### P02-R2 · PROPOSED · deductive · E002 E010 E017

Equal separately rounded transforms are insufficient to authorize depth reuse. In three_shadows.mjs:431–447,480–485 the key rounds each operand to f32. animation_shadow.mjs:22–33 copies the original numbers, and animation_render.mjs:4688–4698 multiplies before rounding the product into the staged array. Translation cancellation preserves differences invisible to the key. This follows for the current fixed path with double inputs. Either single-operand repair leaves the other E017 control failing.

The smallest prerequisite is to compare the full original numeric world and projection entries conservatively or prove equality at every consumed packed boundary. Keep stable hits for genuinely unchanged poses. Recheck cascades and layered mobility wherever the helper is shared. Require the two moved poses to match forced redraw, the next unchanged pose to hit and failed replacement to preserve the valid prior state. A renderer that actually consumes only rounded operands would change this deduction. Cost of stricter misses is unknown.

### P02-R3 · PROPOSED · deductive · E002 E006 E015 E018

A mutable pooled span array is unsafe with the present bundle cache. snapshot stores instanceSpans by reference, sameSequence accepts identity, and the bucket hash omits span contents (animation_render_bundles.mjs:143–164,183–184,211–259,312–341). E018 changed the middle start 320→448 with identical endpoints. Fresh storage recorded 448, mutation replayed 320. Current gpu_buffer_geometry.mjs:509 creates a fresh array, so this counterexample concerns a proposed allocation shortcut. It does not demonstrate stale output on the existing producer.

Retain owned immutable spans or copy at bundle capture before ever reusing scratch storage. Test A→B→A with identical envelopes, indexed and nonindexed commands, direct and bundled. Reject any incorrect interior start even when endpoints and totals match. Exact structural comparison already handles distinct arrays. Bucket collision alone is insufficient evidence of a defect. Native GPU cost remains unknown.

### P02-R4 · PROPOSED · design_option · supports P02-R3 · E001 E002 E003 E006 E007 E014 E015 E016

Try interior gaps only after existing end trimming on eligible fixed, native, direct color draws. Keep the full collector input, original firstInstance, order, per-object effects and logical statistics. Reuse local bounds from accepted matrix, position and index bytes, including sparse invalidations (gpu_buffer_geometry.mjs:455–527,706–708). Compute visibility afresh with each staged clip. Eye-invisible geometry can lie on a light ray reaching a visible surface. Keep receiver planes exclusive to shadow coverage. Avoid feeding dummy planes to activate splitting, which also selects 16-wide blocks and changes subsequent refit costs. Stock program draws have different projection error and no multi-span encoder (animation_render.mjs:2409–2433,4596–4607). Keep their existing path, as for observable operations, queries, indirect work, uncertain bounds, deformation and opted-out culling.

Treat E007's post-trim 2²⁰ references, samples at 1/6, 1/2 and 5/6, two consecutive outside blocks, ≥25% saved and ≤4 draws as trial settings. Samples can decline scanning. Each omitted block still needs its own proof. Count the references from the effective draw range. Compare with the existing end-only path. Repeat 4,096 colored r186 Suzanne instances as four ordered rows, i×673 mod 4096 permutation and dense 64², plus cheap boxes and animated H5. E007 logged 36/36 equal heavy checks, 10/10 equal publication checks and 24/24 equal H5 checks with zero useful H5 ranges. webgl_instancing_performance routed to source. Empty encoding logs may indicate bundle hits. Inspect executed spans.

Test a visible island between sampled misses, partial writes across blocks, CPU-only edits, truncated and regrown tails, opposing fixed views, shadow-only visibility, callbacks, colors and picking. Promote only if no visible omissions, unchanged observables, matched 1×/4× output and positive paired completed-frame benefit including scans, refits, bundle churn and control budgets. Otherwise retain end-only. Hardware crossover is unknown.

### P02-R5 · PROPOSED · deductive · E003 E006 E010 E015

The existing three-layer operation cannot be invoked unchanged for ordinary single maps. Forward Studio excludes CSM3 (three_renderer.mjs:390). The rigid shortcut emits a binding plus transform and range (three_scene.mjs:3431–3449,4032–4041), while the general path adds source caster keys only for CSM3 or spots (4122–4129). Shared geometry and material can resolve to the same caster binding. Using only that handle cannot distinguish two source uses. animation_shadow.mjs:164,182,225,258–285,378–381 lacks COPY_SRC on ordinary depth, accepts no mobility metadata in prepareDraws, creates a 2d-array working view and rejects one-layer renderLayers.

This affects a direct port assuming unchanged contracts. A new controlled 2D path can use the same ordering pattern. Test two objects sharing a binding, move only one, then remove it, reorder groups and try duplicate keys. Check old depth disappears and the static source remains. Alternative conservative handling is full redraw on ambiguous identity. No deployed defect is inferred from the separate existing APIs.

### P02-R6 · PROPOSED · design_option · supports P02-R1 P02-R2 P02-R5 · E001 E002 E003 E010 E011 E012 E014 E015 E016

Under xd4q.11, find a routed single directional map with repeated costly static draws plus moving casters before allocating anything. Preserve frozen-map semantics and the corrected unchanged whole-map hit first. Keep existing scene updates and callback order. Classify only the captured caster packet, using unambiguous source and group identity on both producers, stripped before core submission. Admit proven solid rigid static coverage. Put uncertain motion in the current dynamic set or redraw completely on unknown effects. Compare the complete static inputs and membership, including removed or demoted casters, pose, coverage, projection, light, device and target. Start with full static coverage or enforce the existing padded receiver containment and restore coverage on escape. Never substitute color spans.

On a worthwhile mixed update, copy pristine static depth to distinct budgeted 2D working depth and load current movers. One additional 1024² depth32float map costs 4 MiB before overhead. Preflight copy capabilities, bytes and valid dependencies before effects. A departing last mover must expose clean static depth. Publish a fresh snapshot on every composite change even with a reused view, because animation_shadow_receiver.mjs:44–75 caches PCSS tile bounds by snapshot identity. Never acknowledge failed refresh or reuse a partially written result. Fall back before submission on uncertainty. Avoid replaying effects after submission.

Compare forced redraw, today's whole-map cache and the split on identical poses. Exercise cuts, coverage escape, movement, deletion, promotion, alpha/UV/clipping edits, explicit refresh, freeze, device replacement, two queued views, failure and tight budgets. Check full receiver depth, tile-enabled PCSS, output and callbacks on mutation frames. Record real depth draws, copies and bytes separately from shadowStats.updated, which reports frame.update (three_scene.mjs:4477–4480). Retire on stale content, lost effects, budget breach, lack of routed workload or no positive paired completed-frame result including classification and copies. The reference game's schedule establishes none of these gates.

## Reproductions

### E017 · paired world and projection controls

```sh
NODE_DISABLE_COMPILE_CACHE=1 node --input-type=module <<'NODE'
import {geometryDevice} from './tools/ingest/fixtures/gpu_geometry_device.mjs';
import {createGpuThreeShadow} from './tools/ingest/three_shadows.mjs';
import {createGpuBufferGeometry} from './tools/ingest/gpu_buffer_geometry.mjs';
import * as T from './upstream/three.js/build/three.module.js';
for (const moveLight of [false,true]) {
  const d=geometryDevice(), l=new T.DirectionalLight(), x=2**24;
  d.limits.maxTextureDimension2D=8192;
  d.createTexture=p=>({...p,createView:v=>v,destroy(){}});
  d.createSampler=p=>p;
  const o=await createGpuThreeShadow(d,l,{three:T,staticCache:true,texelSnap:true,filter:'pcss',maxDraws:4});
  const g=createGpuBufferGeometry(d,new T.BoxGeometry()), mesh=await o.addMesh(g,{alphaMode:'OPAQUE'});
  for(const [dx,force] of [[0,false],[.5,false],[.5,true]]) {
    const a=moveLight?x+dx:x;
    l.position.set(a,0,5); l.target.position.set(a,0,0);
    l.updateMatrixWorld(); l.target.updateMatrixWorld(); l.shadow.needsUpdate=force;
    const worldMatrix=new T.Matrix4().makeTranslation(moveLight?x:x+dx,0,0).elements;
    const f=o.capture(); o.render(f,[{mesh,worldMatrix,first:0,count:36}]);
    const p=d.snapshots.at(-1)[0], b=p.groups.get(0).group.entries[0].resource.buffer;
    console.log(moveLight,dx,force,o.renderCount,o.cachedHitCount,new Float32Array(p.contents.get(b).buffer)[12]);
  }
  await o.whenIdle(); o.dispose(); g.dispose();
}
NODE
```

### E018 · fresh versus reused span storage

```sh
NODE_DISABLE_COMPILE_CACHE=1 node --input-type=module <<'NODE'
import {geometryDevice} from './tools/ingest/fixtures/gpu_geometry_device.mjs';
import {createAnimationRenderBundleCache} from './tools/ingest/animation_render_bundles.mjs';
for (const mutate of [false,true]) {
  const c=createAnimationRenderBundleCache(geometryDevice(),{format:'rgba8unorm',depthFormat:'depth32float',sampleCount:1,bindGroup:{},stride:256});
  const cmd={pipeline:{},first:0,count:3,vertexBuffers:[{}],indexBuffer:null,indexFormat:null,
    record:{lit:false,alphaMode:'OPAQUE'},firstInstance:0,instanceCount:832,instanceBindGroup:{},instanceSpans:[0,64,320,64,768,64]};
  const pass={executeBundles([b]){console.log(mutate,b.draws.map(d=>d.args[3]))}};
  c.execute(pass,[cmd],1,null);
  if (mutate) cmd.instanceSpans[2]=448; else cmd.instanceSpans=[0,64,448,64,768,64];
  c.execute(pass,[cmd],1,null);
}
NODE
```
