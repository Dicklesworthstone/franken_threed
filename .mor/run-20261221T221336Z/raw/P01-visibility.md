RESULT_STATUS: MATERIAL_INCREMENT

## What I checked

P01-visibility, 20261221T221336Z. I mapped the study's separate light fields and visibility tests to the current automatic Forward Studio route at 027d958f. E001–E004 constrain every proposal to admitted draws, immutable per-use data and unchanged source behavior. I inspected the referenced renderer, shader, test and Beads sources. I recomputed E005 and E009 results from the local records, including decoded PNG checks, and checked E012 trace totals and probe ablation labels. E011 is represented here by the study's recorded module identities and observations. I did not rerun the game. Node checks below exercise production JS with the existing recording-device seam. No GPU pixels or timing were generated. E016 leaves motion preference, device cost and promotion open.

### Reproductions for E019 (P01-V1) and E020 (P01-V5)

Run from the repository root. E019 prints height and texels per radius. E020 prints bone X, wall emission gain, chart IDs, actor prop admission, probes, sample cursor, reflection lobes and the uploaded sky flag. The recording device captures host decisions and packed bytes only.

```sh
node --input-type=module <<'JS'
import * as T from './upstream/three.js/build/three.core.js'
import {geometryDevice} from './tools/ingest/fixtures/gpu_geometry_device.mjs'
import {createGpuProgramGeometry,programGeometrySnapshot} from './tools/ingest/gpu_buffer_geometry.mjs'
import {createStudioFootprint,createSurfaceLight,isRoomProp,roomCandidate} from './tools/ingest/gpu_surface_light.mjs'
import {inspectThreeDeformation} from './tools/ingest/three_deformation_binding.mjs'
const device=geometryDevice(), cam=new T.PerspectiveCamera(45,1,.1,100)
cam.position.set(0,1,14)
cam.updateMatrixWorld()
for (const h of [1,2,8]) {
  const g=new T.BoxGeometry(2,h,2).translate(0,h/2,0), m=new T.MeshStandardMaterial()
  const gpu=createGpuProgramGeometry(device,g,[{name:'position',location:0,locations:1,components:3,scalar:'float'}])
  const group=new T.Group().add(new T.Mesh(g,m),new T.Mesh(g,m))
  group.updateMatrixWorld()
  const shape=programGeometrySnapshot(gpu,device), y=.12001, sun=new Float32Array(12)
  sun.set([Math.sqrt(1-y*y),y,0,1],8)
  const draws=group.children.map(object=>({object,material:m,studioShape:shape}))
  console.log('E019',h,320*createStudioFootprint()(draws,cam,undefined,sun).shadow.scale)
}
const d=geometryDevice()
d.limits.maxStorageTexturesPerShaderStage=1
d.createComputePipeline=()=>({getBindGroupLayout(){}})
const enc={beginComputePass:()=>({setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}})}
const m=new T.MeshStandardMaterial({roughness:.7}), floor=new T.Mesh(new T.PlaneGeometry(6,6),m)
floor.rotation.x=-Math.PI/2
const wall=new T.Mesh(new T.PlaneGeometry(6,4),new T.MeshStandardMaterial({emissive:0xff8844}))
wall.position.set(0,2,-3)
const g=new T.SphereGeometry(.3), n=4*g.attributes.position.count
g.setAttribute('skinIndex',new T.Uint16BufferAttribute(new Uint16Array(n),4))
g.setAttribute('skinWeight',new T.Float32BufferAttribute(Float32Array.from({length:n},(_,i)=>+(i%4===0)),4))
const actor=new T.SkinnedMesh(g,m), bone=new T.Bone()
actor.add(bone)
actor.bind(new T.Skeleton([bone]))
actor.position.y=1
const scene=new T.Scene().add(floor,wall,actor)
scene.updateMatrixWorld()
inspectThreeDeformation(actor,{three:T})
const profile=roomCandidate(scene,null,d.limits), owner=createSurfaceLight(d,profile)
owner.allocate(x=>x)
for (const [x,e] of [[0,1],[.45,1],[.45,0]]) {
  wall.material.emissiveIntensity=e
  bone.position.x=x
  scene.updateMatrixWorld()
  actor.skeleton.update()
  owner.update(scene.children,[{type:'ambient',color:[1,1,1],intensity:.4}])
  owner.encode(enc)
  const w=d.writes.filter(w=>w.buffer.label==='F3D room lightmaps' && !w.offset).at(-1)
  const {probes,samples,reflectionLobes}=owner.diagnostics
  console.log('E020',x,e,scene.children.map(o=>owner.chart(o)),isRoomProp(actor),
    probes,samples,reflectionLobes,new Float32Array(w.input.buffer)[15])
}
JS
```

## Candidate claims

### P01-V1 · PROPOSED · design_option

Use the existing footprint's **texels per radius** to test a continuous transition between the two shadow paths. E004, E005, E015. In `three_scene.mjs:254–272` the .12 cutoff precedes the fit. In `gpu_surface_light.mjs:5294–5327` the ratio is already `320 * shadow.scale`. At normalized sun Y=.12001, X positive, Z=0, two coincident r186 BoxGeometry(2,h,2) parts in a single Group translated in geometry by h/2 upward, perspective camera (0,1,14), program position snapshots and `createStudioFootprint` yielded 25.959, 14.380 and 3.911 texels for h=1,2,8. Thus merely moving the angle cutoff ignores shape. Conversely a 4–16 ramp can remove a previously enabled tall-model floor. These are fit measurements, with no rasterization.

Keep the current rigid, camera, floor and upload guards. With a finite positive sun and fit, test the 4–16 interval as a hypothesis. Weight the entire inferred ground including wet reflections, and blend height comparison toward the existing projected occlusion in the transition only. Preserve the scale for addressing both maps. Skip projection draws at zero weight. Compare both directions through .12003/.12001/.11999/.11997 and both ramp ends on short and tall subjects, varied azimuth, scales and camera orbit. Require no new discontinuity, identical full-strength controls, no clipped or lost useful shadows. Reject the ramp if it moves the jump or harms previously good low-detail fits. The study's 131,405→6 threshold count on one step coexists with 1→55 on the next.

### P01-V2 · PROPOSED · design_option

Test the **horizon** independently of ground. E003–E005, E015. At Y=0 `skySun` returns null. In `animation_output.mjs:1128–1188,1250–1295,1355–1360`, mode 3 protects its own beam from contact and returns early for partially uncovered pixels. Ordinary contact instead starts from depth sample zero. Across Y=.0001→0, decoded E005 PNGs gave 79,301 baseline and 252 softened pixels changing ≥10 in any RGB channel out of 360,000, with zero alpha changes. Of the 252, 228 have a neighbor in the 3×3 window of horizon-zero differing from the center by ≥20 in some RGB channel. This localizes a test. It cannot attribute the residual to MSAA.

Ease only the extra fill toward unity and extra direct and protected beam toward zero. Preserve the original angular silhouette and clouds. At fixed HDR and depth compare ordinary contact to the neutral limit of mode 3 on 1× and all 4× clear/covered sample permutations, including reversed depth, pressure and a no-ground control. Repeat with the stock Sky and fixed PMREM. Require the same neutral endpoint, retained contact and no new seams. If mixed coverage fails, isolate that branch before changing the curve. Do not smooth real camera cuts with history.

### P01-V3 · PROPOSED · design_option

Bound the two **blur passes** independently of the fade. E004, E005, E015. `createStudioMask` clears both destinations and reads ±18 texels per axis. From the accepted swept bounds and the same projection used for the draw, conservatively round outward including raster error. Expand X on the first pass and retain that expansion while adding Y on the second. Keep full clears, clamp to the 320² target and leave the height attachment alone. Fall back to full passes for unbounded precision, stale inputs or unhelpful bounds. On a pose hit encode neither blur.

Across 12 E005 rows I checked matching intermediate hash pairs and recorded final RGBA equality, with total rectangles of 29,000–177,480 versus 204,800 logical pixels. Large world translations with cancellation, rotations, thin parts, changed index or vertex uploads, and a large mask followed by a tiny shifted one can defeat an optimistic bound. Compare both intermediates, height and output bytewise with unscissored results and count actual passes. Reject any mismatch or stale fringe. Retain the full path absent a measured benefit.

### P01-V4 · PROPOSED · design_option

Use the **stock Sky direction** to locate a bounded visibility experiment for the lens, independent of scene shading. E003, E004, E008, E009, E015. Use the single validated draw's packed f32 uniforms, current shifted projection, HDR and available 1×/4× depth at `gpu_hdr_canvas.mjs:805–903`. The meter currently receives color. Supplying depth to its optional glare work requires an explicit legal binding. Test the r186 angular falloff against clear sample coverage and HDR evidence. Preserve disc strength, radiance, cloud attenuation and broader scatter separately. The emitter texel (383,143) holds a compact-source coefficient. It cannot identify the sun or replace visibility. Do not multiply cloud loss twice or create a second star. Keep generic emitters when identity or coverage is uncertain.

I recomputed disc-only mean absolute errors against E009's 25-position ideal edge. At 80° the sparse and weighted errors were 3.183 and 1.779 percentage points. Weighted visibility still rose on 3 closing steps by up to 1.980 points, and at 95° on 2 by up to 2.318 points. The broad rings differed. Before adoption compare the **composited** lens with identical meter bins, gain and controls under pans, edge reversal, shifted portrait cameras, cuts, pressure transitions, competing lamps, hidden disc, clouds, depthless bright geometry and transparent foreground. Require no false or doubled star, no change to authored sky or exposure, immediate full occlusion response and improved temporal behavior. Disarm this addition if the source cannot be isolated, samples are unavailable or lens ownership is manual.

### P01-V5 · PROPOSED · observation

**A skinned mesh excluded as a room producer can still be a candidate receiver.** E013, E015. `standardMesh`, `receivers`, `support` and mirror `collect` reject skinning. `animation_render.mjs:1266–1272,1685–1693,4790` passes the chart ID into lit core room draws. In `gpu_surface_light.mjs:3277–3296,2968–3000,7036` an uncharted nonmetallic receiver uses the local per-fragment region. Emissive rooms select directional lobes for diffuse. Otherwise the shader uses moments, with the lamp evaluated separately. No blanket conclusion applies to program-owned deformation, a single reflector or the full `gpu_probe_gi` path.

Read-only reproduction using `geometryDevice` and the compute recording pattern of `gpu_surface_light.test.mjs:260` used a 6×6 horizontal floor, 6×4 wall at (0,2,-3) emitting 0xff8844, standard roughness .7, white ambient intensity .4 and r186 SkinnedMesh SphereGeometry(.3) at y=1 with unit weights to one bone. After `owner.update` and `encode`, moving bone x=0→.45 then turning wall emission off gave chart IDs [0,1,-1], actor `isRoomProp=false`, 1,152 probes and 6,912 reflection lobes throughout. Samples were 8,16,8 and uploaded header float 15 was 3,2,1. Thus lobe counts alone cannot identify diffuse use. Verify actual automatic draw ownership, shader branch and pixels before assigning an implementation gap. A program-only actor or inactive room would invalidate applying this path to that actor.

### P01-V6 · PROPOSED · recommendation

**Compare against current per-fragment transport before trying two actor heights.** E011–E016. The game's 206,848 direction samples show a 33.72% normalized absolute luminance error with isotropic local light, 3.11% with averaged heights. Neither measures the difference from F3D's existing interpolation. Use an admitted lit actor crossing a colored opening and partial or oblique wall. Separate emission, no-emission and lamp-only cases. Compare opposing normals at base, torso and head against the existing visible corners and independent scene samples. Include exact boundary, zero support, a glossy receiver, mixed illumination, panel edits and queued bone poses. Hold path counts fixed. A two-height interpolation can cross an opaque divider or miss a narrow aperture between samples. Retain the current branch if there is no demonstrated missing cue or the approximation loses contrast, leaks or rebakes on motion. No new field by default.

### P01-V7 · PROPOSED · design_option

**Qualify contact separately from actor irradiance.** E002, E004, E010, E013–E016. The rigid support cache uses resident vertices and revisions. The deformation owner in `three_deformation.mjs` requires consumers before the next update. Bone motion under a fixed root can invalidate a contact without changing rigid geometry. Keep deformers out of static promotion. First isolate visible floating or doubled shading against existing screen contact and shadows. Only test a new contribution where a current per-use deformed output and a finite opaque supporting surface are both known. Never infer feet from root height or bind-pose bounds. Restrict any added loss to the missing indirect component.

Use an unchanged root with alternating planted and lifted limbs, a gap, step edge, glass pane, no receiver, authored AO and an existing keyed shadow. Compare identical poses on two queued views and after disposal or device replacement. Require no trailing or airborne mark, no second attenuation and unchanged callbacks. Keep existing rendering if per-use data, receiver identity, ownership or visible benefit is missing. This is independent of a static-depth split or new probe approximation.
