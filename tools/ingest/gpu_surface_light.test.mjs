import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createGpuAnimationRenderer,INDIRECT_HORIZON_WGSL} from './animation_render.mjs';
import {environmentLightingWgsl} from './animation_environment_receiver.mjs';
import {createSurfaceLight,captureRoomMasks,captureRoomSky,createFixtureCapture,createStudioFootprint,selectFixtures,isRoomProp,roomCandidate} from './gpu_surface_light.mjs';
import {createThreePassInstances} from './three_pass_instances.mjs';
import {createGpuBufferGeometry,createGpuInstanceAttributes,bufferGeometrySnapshot,instanceAttributesSnapshot,
  createGpuProgramGeometry,programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {captureThreeMaterialState} from './three_material_snapshot.mjs';
import * as THREE from '../../upstream/three.js/build/three.core.js';

test('studio supports rigid program positions, distinguishing an elevated label from a floor',()=>{
  const device=geometryDevice(), camera=new THREE.PerspectiveCamera(45,1,.1,100);
  camera.position.set(0,1,5);camera.updateMatrixWorld();
  const geometry=new THREE.BoxGeometry(),material=new THREE.MeshPhysicalMaterial();
  const shape=(name,options)=>createGpuProgramGeometry(device,geometry,[{name,location:0,locations:1,components:3,scalar:'float'}],options);
  const gpu=shape('position'), normal=shape('normal');
  const substitute=shape('position',{privateAttribute:{name:'position',attribute:geometry.attributes.position}});
  const model=new THREE.Mesh(geometry,material),label=new THREE.Mesh(geometry,material);
  const root=new THREE.Group().add(model,label);
  const measure=createStudioFootprint();
  const draw=(key=true)=>{
    root.updateMatrixWorld();
    const studioShape=programGeometrySnapshot(gpu,device);
    return measure([model,label].map(object=>({object,material,studioShape})),camera,undefined,key);
  };
  try{
    assert.equal(programGeometrySnapshot(normal,device).positionBounds,null);
    assert.equal(programGeometrySnapshot(substitute,device).positionBounds,null);
    label.scale.set(.2,.01,.2);
    const initial=draw();
    assert.equal(initial.shadow.casters.length,2);
    assert.equal(draw().shadow,initial.shadow);
    const sun=new Float32Array(12);
    sun.set([-.8,.19,.56,1],8);
    const morning=draw(sun).shadow;
    assert.notDeepEqual(morning.poses,initial.shadow.poses);
    for(const y of [0,-.1,Infinity,NaN,1e-45]){
      sun[9]=y;
      assert.equal(draw(sun).shadow,null);
    }
    sun[9]=.19;
    camera.position.x=1;camera.lookAt(0,0,0);camera.updateMatrixWorld();
    assert.equal(draw(sun).shadow,morning);
    sun[8]*=-1;
    assert.notDeepEqual(draw(sun).shadow.poses,morning.poses);
    const restored=draw().shadow;
    assert.deepEqual(restored.poses,initial.shadow.poses);
    geometry.attributes.position.array[1]=-2;
    assert.equal(draw().shadow,restored);
    geometry.attributes.position.needsUpdate=true;gpu.update();
    assert.notEqual(draw().shadow,restored);
    geometry.attributes.position.array[1]=.5;
    geometry.attributes.position.needsUpdate=true;gpu.update();
    label.position.y=-.5;
    assert.equal(draw(),null);
    label.position.y=0;label.scale.set(3,.01,3);
    assert.equal(draw(),null);
  }finally{gpu.dispose();normal.dispose();substitute.dispose();geometry.dispose();material.dispose();}
});

test('studio support follows interleaved uploads and the view without mutating source bounds',()=>{
  const geometry=new THREE.BufferGeometry(), material=new THREE.MeshStandardMaterial();
  const data=new THREE.InterleavedBuffer(new Float32Array([
    300,-1,-1,-1,400, 300,1,-1,-1,400, 300,-1,1,1,400, 300,1,1,1,400,
    300,1,-3,1,400,
  ]),5);
  geometry.setAttribute('position',new THREE.InterleavedBufferAttribute(data,3,1));
  geometry.setIndex([0,1,2,1,2,3]);
  const device=geometryDevice(), gpu=createGpuBufferGeometry(device,geometry);
  const object=new THREE.Mesh(geometry,material);
  const draws=[{object,material,get studioShape(){return bufferGeometrySnapshot(gpu,device);}}];
  const camera=new THREE.PerspectiveCamera(45,1,.1,100);
  camera.position.set(0,1,5);camera.updateMatrixWorld();
  const measure=createStudioFootprint();
  const capture=(...args)=>measure(...args)?.plane??null;
  const start=capture(draws,camera);
  const project=()=>measure(draws,camera,undefined,true).shadow;
  const mask=project(),stream=mask.casters[0];
  assert.deepEqual([stream.stride,stream.offset,stream.format,stream.count],[20,4,'uint16',6]);
  // One unit of height projects away from the key. Undo the clip-space
  // factor of two and compare with the direction used to shade the mesh.
  const [dx,dz]=[mask.poses[1],mask.poses[5]].map(v=>v/(2*mask.scale));
  assert.ok(Math.abs(dx-.645/.685)<1e-6 && Math.abs(dz+.34/.685)<1e-6);
  assert.equal(mask.poses[9],mask.poses[11]);
  camera.position.x=1;camera.updateMatrixWorld();
  assert.equal(project(),mask);
  camera.position.x=0;camera.updateMatrixWorld();
  object.rotation.y=Math.PI;object.updateMatrixWorld();
  assert.notEqual(project(),mask);
  object.rotation.y=0;object.updateMatrixWorld();
  const other=new THREE.Mesh(geometry,material);
  const pair=[...draws,{object:other,studioShape:draws[0].studioShape,material}];
  assert.equal(capture(pair,camera),null);
  new THREE.Group().add(object,other);
  assert.deepEqual(capture(pair,camera),start);
  assert.deepEqual([...start.slice(0,3)],[0,-2,-5]);
  assert.equal(start[7],2);assert.equal(start[11],1);
  assert.equal(geometry.boundingBox,null);
  geometry.index.array[5]=4;geometry.index.needsUpdate=true;gpu.update();
  assert.equal(capture(draws,camera)[1],-4);
  geometry.index.array[5]=3;geometry.index.needsUpdate=true;gpu.update();
  // A tilted mesh does not fill the corners of its bounding box.
  object.rotation.x=Math.PI/6;object.updateMatrixWorld();
  const tilted=capture(draws,camera);
  // Divide height by view depth to cancel the footprint radius.
  assert.ok(Math.abs(tilted[7]*5/-tilted[2]-(Math.sqrt(3)-1))<1e-5);
  object.rotation.x=0;object.updateMatrixWorld();
  data.array[2]=-2;
  data.addUpdateRange(6,1);data.needsUpdate=true;gpu.update();
  assert.deepEqual(capture(draws,camera),start);
  data.needsUpdate=true;gpu.update();
  assert.equal(capture(draws,camera)[1],-3);
  object.position.set(2,1,0);object.scale.set(-1,1,1);object.updateMatrixWorld();
  assert.deepEqual([...capture(draws,camera).slice(0,3)],[2,-2,-5]);
  camera.position.y=-3;camera.updateMatrixWorld();
  assert.equal(capture(draws,camera),null);
  camera.position.y=1;camera.updateMatrixWorld();
  material.transparent=true;
  assert.equal(capture(draws,camera),null);
  material.transparent=false;geometry.setDrawRange(0,3);
  assert.equal(capture(draws,camera),null);
  gpu.dispose();
});

test('a Studio arrangement tracks independent contacts, lift and the current metal finish',()=>{
  const geometry=new THREE.SphereGeometry(1,16,12),device=geometryDevice();
  const gpu=createGpuBufferGeometry(device,geometry),studioShape=bufferGeometrySnapshot(gpu,device);
  const camera=new THREE.PerspectiveCamera(45,2,.1,100);
  camera.position.set(0,1,8);camera.updateMatrixWorld();
  const measure=createStudioFootprint();
  const capture=(...args)=>measure(...args)?.plane??null;
  const draws=[-1.5,1.5,-3,3,0].map((x,i)=>{
    const material=new THREE.MeshStandardMaterial({metalness:i?0:1,roughness:.1});
    const object=new THREE.Mesh(geometry,material);
    object.position.set(x,0,i>1?-2:0);object.updateMatrixWorld();
    return {object,material,studioShape};
  });
  try{
    const pair=draws.slice(0,2);
    const first=capture(pair,camera);
    assert.equal(first.length,36);
    assert.deepEqual([...first.slice(20,24)],[-1.5,0,1,1]);
    assert.deepEqual([...first.slice(28,32)],[1.5,0,1,1]);
    assert.ok(first[24]>.8 && first[32]===0);
    pair[0].material.roughness=.9;
    pair[1].object.position.y=.45;pair[1].object.updateMatrixWorld();
    const moved=capture(pair,camera);
    assert.equal(moved[24],0);
    assert.ok(Math.abs(moved[17]-.45)<1e-5);
    assert.equal(first[17],0);
    assert.equal(capture(draws.slice(0,4),camera).length,52);
    assert.equal(capture(draws,camera),null);
    pair[1].object.position.y=4;pair[1].object.updateMatrixWorld();
    assert.equal(capture(pair,camera),null);
    pair[1].object.position.set(36,0,0);pair[1].object.updateMatrixWorld();
    assert.equal(capture(pair,camera),null);
  }finally{gpu.dispose();}
});

test('rotating Studio support matches all submitted vertices across complete and partial blocks',()=>{
  const mesh=new THREE.TorusKnotGeometry(.8,.2,32,7);
  for(const geometry of [mesh,mesh.toNonIndexed()]){
    const device=geometryDevice(),gpu=createGpuBufferGeometry(device,geometry);
    try{
      const g=bufferGeometrySnapshot(gpu,device),p=geometry.attributes.position;
      let previous;
      for(let i=0;i<24;i++){
        const axis=new THREE.Vector3(Math.sin(i*.7),Math.cos(i*.4),Math.sin(i*1.1)).normalize();
        const box=g.positionBounds(axis.x,axis.y,axis.z,previous);
        const ref=new THREE.Vector3();
        let lo=Infinity,hi=-Infinity;
        for(let j=0;j<g.drawRange.count;j++){
          const h=ref.fromBufferAttribute(p,geometry.index?.getX(j)??j).dot(axis);
          lo=Math.min(lo,h);hi=Math.max(hi,h);
        }
        assert.equal(box.bottom,lo);assert.equal(box.top,hi);
        if(previous)assert.equal(box.boxes,previous.boxes);
        previous=box;
      }
    }finally{gpu.dispose();}
  }
});

function interior(T){
  const floor=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({roughness:0.1}));
  floor.rotation.x=-Math.PI/2;
  const wall=new T.Mesh(new T.PlaneGeometry(6,4),new T.MeshStandardMaterial({color:0xff1008}));
  wall.position.set(0,2,-3);
  const scene=new T.Scene();
  scene.add(floor,wall);
  scene.updateMatrixWorld();
  return {scene,wall,floor};
}

function transportBits(seed){
  let v=(Math.imul(seed,747796405)+2891336453)>>>0;
  v=Math.imul((v>>>((v>>>28)+4))^v,277803737);
  return ((v>>>22)^v)>>>0;
}
function transportRandom(seed){
  return Math.fround(transportBits(seed))/2**32;
}
// Reconstruct one primary ray with the Sobol direction recurrence,
// independently of the shader's block transform and lookup table.
function chartSample(cell,index){
  let x=0,y=0,direction=0x80000000;
  for(let i=0;index;i++,index>>>=1){
    if(index&1){x^=0x80000000>>>i;y^=direction;}
    direction^=direction>>>1;
  }
  const value=(bits,seed)=>((bits^(bits>>>3)^transportBits(seed))>>>8)/2**24;
  return [value(x,cell*15731),value(y,cell*15731+3217)];
}

test('only bounded room geometry participates, without mutating public transforms',()=>{
  const {scene,floor,wall}=interior(THREE);
  const snapshot=floor.matrixWorld.clone();
  const bake=createSurfaceLight({});
  assert.deepEqual(roomCandidate(scene),{glossy:true});
  bake.update(scene.children,[]);
  assert.equal(bake.chart(floor),0);
  assert.equal(bake.chart(wall),1);
  assert.ok(floor.matrixWorld.equals(snapshot));
  wall.visible=false;
  assert.equal(roomCandidate(scene),null);
  wall.visible=true;
  wall.geometry.attributes.position.setZ(3,1);
  wall.geometry.attributes.position.needsUpdate=true;
  bake.update(scene.children,[]);
  assert.equal(bake.chart(wall),-1);
  assert.equal(bake.diagnostics.charts,0);
  for(let i=0;i<6;i++)scene.add(new THREE.Mesh(new THREE.BoxGeometry(),floor.material));
  assert.equal(roomCandidate(scene),null);
  bake.update(scene.children,[]);
  assert.equal(bake.diagnostics.charts,0);
});

test('lighting follows chart aspect and area, retaining the budget after a resize',()=>{
  const {floor,wall,scene}=interior(THREE);
  const owner=createSurfaceLight({});
  const update=()=>{scene.updateMatrixWorld();owner.update(scene.children,[]);};
  wall.scale.set(3,.3,1);
  update();
  const a=owner.chartSize(owner.chart(floor)),b=owner.chartSize(owner.chart(wall));
  assert.equal(a[0],a[1]);
  assert.ok(a[0]>16 && Math.max(...b)>a[0] && Math.min(...b)<a[0]);
  assert.equal(owner.diagnostics.texels,a[0]*a[1]+b[0]*b[1]);
  for(let i=0;i<30;i++)scene.add(wall.clone());
  update();
  assert.ok(owner.diagnostics.texels<=65536);
  for(let i=0;i<32;i++)for(const size of owner.chartSize(i)){
    assert.ok(size>=8 && size%8===0);
  }
  floor.scale.set(8,2,1);
  update();
  assert.notDeepEqual(owner.chartSize(owner.chart(floor)),a);
  assert.ok(owner.diagnostics.texels<=65536);
  assert.equal(owner.chartSize(32),null);
});

// Record production command selection separately from the hardware readbacks below.
function roomCommands(){
  const device=geometryDevice(),calls=[],scissors=[],reflected=[];
  const pipeline=({compute})=>({entry:compute?.entryPoint,getBindGroupLayout(){}});
  Object.assign(device,{createComputePipeline:pipeline,createRenderPipeline:pipeline,
    createTexture:()=>({createView:()=>({}),destroy(){}}),createSampler:()=>({})});
  const encoder={beginComputePass:()=>({setPipeline(p){calls.push(p.entry);},setBindGroup(){},dispatchWorkgroups(){},end(){}}),
    beginRenderPass({label}){
      calls.push(label);
      return {setScissorRect(...box){scissors.push(box);},setPipeline(){},setBindGroup(){},setVertexBuffer(){},setIndexBuffer(){},
        drawIndexed(count,instances,first,base,slot){if(label==='F3D mirrored props')reflected.push(slot);},
        draw(){},end(){}};
    }};
  return {device,calls,scissors,encoder,reflected};
}

test('virtual camera uses uploaded bounds while underwater capture follows the pool alone',t=>{
  const {device,encoder,calls,reflected}=roomCommands(),{floor,wall}=interior(THREE);
  encoder.copyTextureToBuffer=()=>{};
  const pool=floor.clone();
  pool.material=new THREE.MeshStandardMaterial({transparent:true,opacity:.6});
  pool.name='Water';pool.position.y=1;pool.updateMatrixWorld();
  const owner=createSurfaceLight(device,{water:true});
  owner.allocate(x=>x);
  const prop=new THREE.Mesh(new THREE.BoxGeometry(.5,.5,.5),new THREE.MeshStandardMaterial());
  const gpu=createGpuBufferGeometry(device,prop.geometry);
  t.after(()=>gpu.dispose());
  const camera=new THREE.PerspectiveCamera(60,1,.1,50);
  camera.position.set(0,3,5);
  function view(aim=1,tint=1){
    calls.length=reflected.length=0;
    camera.lookAt(0,aim,0);camera.updateMatrixWorld();
    owner.update([floor,wall,pool],[],camera.position.toArray(),null,1);
    gpu.update();
    const g=bufferGeometrySnapshot(gpu,device);
    for(const [x,y] of [[50,1],[0,2],[0,.25]]){
      const m=new THREE.Matrix4().makeTranslation(x,y,0);
      owner.collect({...g,first:0,count:g.indexCount},prop,g,m.elements,[tint,1,1,1]);
    }
    owner.encode(encoder,new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse).elements);
    return calls.includes('F3D refracted props');
  }
  assert.equal(view(),true);
  assert.deepEqual(reflected,[1],'an off-axis prop and a submerged prop are absent, with slot one intact');
  assert.equal(view(80,.5),false);
  assert.ok(calls.includes('F3D mirrored props'),'the deck still gets a mirror');
  assert.equal(view(1,.5),true,'return after an unseen tint edit');
  assert.equal(view(1,.5),false);
  const position=prop.geometry.attributes.position;
  for(let i=0;i<position.count;i++)position.setX(i,position.getX(i)-50);
  view(.9,.5);
  assert.deepEqual(reflected,[1],'CPU edits alone do not move reflected bounds');
  position.needsUpdate=true;
  view(.9,.5);
  assert.deepEqual(reflected,[0],'a resident position revision replaces cached bounds');
  camera.setViewOffset(1000,1000,4000,0,1000,1000);
  assert.equal(view(),false);
  camera.clearViewOffset();
  assert.equal(view(),true);
});

test('paused pool light follows the wave field, sun direction and active window layers',()=>{
  const {device,encoder,calls}=roomCommands(),{floor,wall}=interior(THREE);
  encoder.copyTextureToBuffer=()=>{};
  const pool=floor.clone(), pane=wall.clone();
  pool.material=new THREE.MeshStandardMaterial({transparent:true,opacity:.6});
  pool.name='Water';pool.position.y=1;
  pane.material=new THREE.MeshStandardMaterial({transparent:true,opacity:.45});
  pane.position.z=3;pane.rotation.y=Math.PI;
  const ball=new THREE.Mesh(new THREE.SphereGeometry(.36),floor.material);
  ball.geometry.computeBoundingSphere();ball.position.y=1;
  const sun={type:'directional',direction:[.2,-1,.1],intensity:3,color:[1,1,1]};
  const owner=createSurfaceLight(device,{water:true,glazing:true});
  owner.allocate(x=>x);
  const grid='wave_grid',beam='F3D water caustics',window='F3D window caustics';
  let surface=pool;
  function draw(time=.4){
    calls.length=0;
    const objects=[floor,wall,pane,surface,ball];
    for(const o of objects)o.updateMatrixWorld();
    owner.update(objects,[sun],[0,2,3],null,time);
    owner.encode(encoder,null,193*193*24);
    owner.encode(encoder,null,193*193*24);
    return calls.filter(c=>c===grid||c===beam||c===window);
  }
  assert.deepEqual(draw(0),[grid,beam,window]);
  ball.position.x=.28;
  draw(.2);draw();
  assert.equal(owner.diagnostics.wakeCount,1);
  assert.deepEqual(draw(),[]);
  surface=pool.clone();
  assert.deepEqual(draw(),[grid,beam,window],'new pool clears the old wake at the same time');
  sun.intensity=5;
  wall.material.color.setHex(0x777749);
  assert.deepEqual(draw(),[],'room radiance does not bend rays');
  sun.direction[0]*=-1;
  assert.deepEqual(draw(),[beam]);
  pane.material.transparent=false;
  assert.deepEqual(draw(),[]);
  pane.material.transparent=true;
  assert.deepEqual(draw(),[grid,window]);
  surface.scale.x=.95;
  assert.deepEqual(draw(),[grid,beam,window]);
  owner.dropCache();
  sun.direction[0]=.3;
  assert.deepEqual(draw(),[grid,beam],'a retired slope grid must be populated before reuse');
  floor.position.y=.35;
  assert.deepEqual(draw(),[grid,beam,window],'a raised bed changes the focal depths');
  wall.rotation.x=Math.PI/2;
  wall.position.set(0,3,0);
  assert.deepEqual(draw(),[grid,beam,window],'overhead cover changes the waves');
  sun.intensity=0;
  assert.deepEqual(draw(.5),[]);
  sun.intensity=3;
  assert.deepEqual(draw(.5),[grid,beam,window],'the clock advanced while the lights were off');
});

test('mirror culling follows the selected slot when collection order reverses',t=>{
  const {device,encoder,reflected}=roomCommands(),{floor}=interior(THREE);
  const owner=createSurfaceLight(device,{singlePlane:true});
  owner.allocate(x=>x);
  const near=new THREE.Mesh(new THREE.BoxGeometry(),new THREE.MeshStandardMaterial());
  const far=near.clone();
  near.position.y=far.position.y=1;far.position.x=50;
  near.updateMatrixWorld();far.updateMatrixWorld();
  const gpu=createGpuBufferGeometry(device,near.geometry);
  t.after(()=>gpu.dispose());
  const g=bufferGeometrySnapshot(gpu,device);
  const camera=new THREE.PerspectiveCamera(60,1,.1,50);
  for(const objects of [[near,far],[far,near]]){
    reflected.length=0;
    camera.position.set(0,2,objects[0]===near?5:6);
    camera.lookAt(0,0,0);camera.updateMatrixWorld();
    owner.update([floor],[],camera.position.toArray());
    for(const o of objects)owner.collect({...g,first:0,count:g.indexCount},o,g,o.matrixWorld.elements,[1,1,1,1]);
    owner.encode(encoder,new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse).elements);
    assert.deepEqual(reflected,[0]);
  }
});

test('a stationary mirror ignores hidden edits but clears departures and captures re-entry',t=>{
  const {device,encoder,calls,reflected}=roomCommands(),{floor}=interior(THREE);
  const owner=createSurfaceLight(device,{singlePlane:true});
  owner.allocate(x=>x);
  const prop=new THREE.Mesh(new THREE.BoxGeometry(),new THREE.MeshStandardMaterial());
  const gpu=createGpuBufferGeometry(device,prop.geometry);
  t.after(()=>gpu.dispose());
  const camera=new THREE.PerspectiveCamera(60,1,.1,50);
  camera.position.set(0,2,5);
  let scans=0;
  function frame(x,tint=1,known=true,away=false){
    calls.length=reflected.length=0;
    camera.lookAt(0,away?80:0,0);camera.updateMatrixWorld();
    owner.update([floor],[],camera.position.toArray());
    gpu.update();
    const g=bufferGeometrySnapshot(gpu,device);
    const bounds=known?(...args)=>{scans++;return g.positionBounds(...args);}:null;
    owner.collect({...g,first:0,count:g.indexCount},prop,{...g,positionBounds:bounds},
      new THREE.Matrix4().makeTranslation(x,1,0).elements,[1,tint,1,1]);
    owner.encode(encoder,new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse).elements);
    return [calls.includes('F3D mirrored props'),calls.filter(c=>c==='F3D mirror filter').length,reflected.length];
  }
  const idle=[false,0,0],visible=[true,3,1],clear=[true,3,0];
  assert.deepEqual(frame(0,1,true,true),idle);
  assert.equal(scans,0,'an invisible receiver needs no resident vertex scan');
  assert.deepEqual(frame(0),visible);
  assert.deepEqual(frame(50),clear);
  assert.deepEqual(frame(55),idle);
  assert.deepEqual(frame(55,.25),idle);
  assert.deepEqual(frame(0,.25),visible);
  assert.deepEqual(frame(0,.5),visible);
  assert.deepEqual(frame(0,.5),idle);
  assert.equal(scans,1);
  assert.deepEqual(frame(50),clear);
  assert.deepEqual(frame(50,1,false),visible,'lost bounds force a conservative capture');
  assert.deepEqual(frame(50),clear);
  const position=prop.geometry.attributes.position;
  for(let i=0;i<position.count;i++)position.setX(i,position.getX(i)-50);
  assert.deepEqual(frame(50),idle);
  position.needsUpdate=true;
  assert.deepEqual(frame(50),visible);
  assert.equal(scans,2);
  // Shrink the receiver. The uploaded box is centered at x-50. At x=53
  // it's inside the virtual camera, but beyond the padded reflection.
  floor.scale.x=.1;floor.updateMatrixWorld();
  assert.deepEqual(frame(50),visible);
  assert.deepEqual(frame(51),visible,'box overlaps the filter guard band');
  assert.deepEqual(frame(53),clear,'the old footprint must be erased');
  assert.deepEqual(frame(52.9),idle);
  assert.deepEqual(frame(53,.25),idle,'edits outside the scissor stay invisible');
  assert.deepEqual(frame(50,.25),visible,'a prop can re-enter the crop');
  floor.scale.x=1;floor.updateMatrixWorld();
  assert.deepEqual(frame(53,.25),visible,'the widened capture sees the same box');
});

test('the forward draw bounds polish only for uniform uploaded normals without procedural grain',async t=>{
  const {device}=roomCommands(),{floor}=interior(THREE);
  const prop=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial());
  const surfaceLight=createSurfaceLight(device,{singlePlane:true});
  const renderer=await createGpuAnimationRenderer(device,{threeLights:true,
    visualQuality:{forwardStudio:true,surfaceLight,specularAA:'kaplanyan-hill'}});
  t.after(()=>renderer.dispose());
  const draws=[];
  let floorGpu;
  for(const object of [floor,prop]){
    const gpu=createGpuBufferGeometry(device,object.geometry);
    if(object===floor)floorGpu=gpu;
    t.after(()=>gpu.dispose());
    const mesh=await renderer.addMesh(gpu,{shading:'metallic-roughness',vertexColors:false});
    draws.push({mesh,source:{object},worldMatrix:object.matrixWorld.elements});
  }
  const camera=new THREE.PerspectiveCamera(60,1,.1,80);
  function filters(x,roughness){
    camera.position.set(x,2,5);camera.lookAt(0,0,0);camera.updateMatrixWorld();
    const viewProjection=new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse).elements;
    const cameraPosition=camera.position.toArray();
    surfaceLight.update([floor],[],cameraPosition);
    draws[0].roughnessFactor=roughness;
    device.passes.length=0;
    renderer.render({draws,colorView:{},depthView:{},viewProjection,
      lighting:{cameraPosition,viewMatrix:camera.matrixWorldInverse.elements,lights:[]}});
    return device.passes.filter(p=>p.desc.label==='F3D mirror filter').length;
  }
  floor.material.roughness=.04;
  assert.equal(filters(0,.04),1);
  assert.equal(filters(0,.1),2,'a draw-only change needs the other levels for grain');
  assert.equal(surfaceLight.diagnostics.mirror.frames,1);
  floor.material.roughness=.1;
  assert.equal(filters(0,.1),3,'the material also controls the floor reflected in shiny props');
  assert.equal(surfaceLight.diagnostics.mirror.frames,2);
  floor.material.roughness=.04;
  floor.geometry.attributes.normal.setX(0,1);
  floorGpu.update();
  assert.equal(filters(.1,.04),1,'pending edits do not affect the GPU');
  floor.geometry.attributes.normal.needsUpdate=true;
  floorGpu.update();
  assert.equal(filters(.2,.04),3,'new normal variation can broaden the lobe');
});

test('turning away drops the mirror and three filters, re-entry refreshes the visible floor',()=>{
  const {device,calls,scissors,encoder}=roomCommands();
  const {floor}=interior(THREE);
  floor.scale.setScalar(2/3);floor.updateMatrixWorld();
  const far=floor.clone();far.scale.setScalar(4/3);far.position.z=13;far.updateMatrixWorld();
  const prop=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial());
  prop.position.set(0,2.2,-2);prop.updateMatrixWorld();
  const layout={layouts:[{arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]};
  const camera=new THREE.PerspectiveCamera(60,16/9,.1,80);
  camera.coordinateSystem=THREE.WebGPUCoordinateSystem;camera.updateProjectionMatrix();
  const vertex={};
  camera.position.set(0,2,5);
  function view(owner,panels,angle,...roughness){
    camera.lookAt(0,2+5*Math.tan(angle*Math.PI/180),0);camera.updateMatrixWorld();
    const vp=new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    calls.length=0;
    owner.update(panels,[],camera.position.toArray());
    for(const r of roughness)owner.planeRoughness(r);
    owner.collect({count:3,first:0,vertexBuffers:[vertex]},prop,layout,prop.matrixWorld.elements,[1,1,1,1]);
    owner.encode(encoder,vp.elements);
    return calls.filter(c=>c.startsWith('F3D')).length;
  }
  const solo=createSurfaceLight(device,{singlePlane:true});
  solo.allocate(x=>x);
  for(let angle=-27;angle<=32;angle++)assert.equal(view(solo,[floor],angle),angle<=14?4:0);
  assert.equal(scissors.length,42*4);
  assert.ok(scissors.at(-4)[3]<100);
  for(let i=0;i<scissors.length;i++)if(i%4){
    const dim=512>>(i%4),[x,y,w,h]=scissors[i-1];
    const a=Math.max(0,Math.floor(x/2)-1),b=Math.max(0,Math.floor(y/2)-1);
    assert.deepEqual(scissors[i],[a,b,Math.min(dim,Math.ceil((x+w)/2)+1)-a,Math.min(dim,Math.ceil((y+h)/2)+1)-b]);
  }
  assert.equal(view(solo,[floor],-25,.1),2);
  assert.equal(view(solo,[floor],-25,.16,.1),1,'only the newly reachable level');
  assert.equal(view(solo,[floor],-25,.1,.25),1);
  assert.equal(view(solo,[floor],-25,.1),0);
  assert.equal(view(solo,[floor],-24,.16),3);
  assert.equal(view(solo,[floor],-24),1,'unknown receiver needs every level');
  assert.equal(view(solo,[floor],-27),4);
  assert.equal(view(solo,[floor],-27),0);
  camera.far=2;camera.updateProjectionMatrix();
  assert.equal(view(solo,[floor],-27),0,'beyond the far plane');
  camera.near=8;camera.far=80;camera.updateProjectionMatrix();
  assert.equal(view(solo,[floor],-27),0,'inside the near plane');
  camera.near=.1;camera.updateProjectionMatrix();
  assert.equal(view(solo,[floor],-27),4);
  const room=createSurfaceLight(device,{glossy:true});
  room.allocate(x=>x);
  assert.equal(view(room,[floor,far],-22),1);
  const upload=device.writes.findLast(w=>w.offset>0 && w.input.length===40*4);
  assert.equal(new Float32Array(upload.input.buffer)[3],room.chart(floor)+1);
  // A large polygon crossing the eye plane can fill the viewport even
  // when none of the original corners are inside it.
  floor.scale.setScalar(100);floor.updateMatrixWorld();
  assert.equal(view(solo,[floor],-70),4);
});

test('fixed sun and beam gains preserve paths, independent lights and edits invalidate selectively',()=>{
  const {device,encoder,calls}=roomCommands(),{scene,wall}=interior(THREE);
  const pane=wall.clone();pane.position.z=2;
  pane.material=new THREE.MeshStandardMaterial({transparent:true,opacity:0.25});
  scene.add(pane);
  const sun={type:'directional',direction:[0,0,-1],intensity:5,color:[1,1,1]};
  const lamp={type:'spot',position:[0,2,1],direction:[0,0,-1],intensity:40,color:[1,1,1],outerConeAngle:.45};
  const lights=[sun,lamp],owner=createSurfaceLight(device,{glazing:true});
  owner.allocate(x=>x);
  function frame(){
    calls.length=0;scene.updateMatrixWorld();owner.update(scene.children,lights);owner.encode(encoder);
    return owner.diagnostics.samples;
  }
  assert.equal(frame(),8);
  sun.intensity=4;
  assert.equal(frame(),16);
  assert.deepEqual(calls,['bake_main']);
  for(let i=2;i<96;i++)frame();
  for(let i=0;i<60;i++){
    sun.intensity+=0.01;lamp.intensity+=1;
    assert.equal(frame(),768);assert.deepEqual(calls,[]);
  }
  lamp.position[0]=1;
  assert.equal(frame(),768);assert.deepEqual(calls,['beam_main','bake_main']);
  sun.direction[0]=0.5;
  assert.equal(frame(),8);assert.ok(calls.includes('sun_main'));
  lights.push({type:'ambient',intensity:1,color:[1,1,1]});
  frame();sun.intensity=2;
  assert.equal(frame(),8);assert.ok(!calls.includes('sun_main'));
  pane.position.z+=0.1;
  assert.equal(frame(),8);assert.ok(calls.includes('sun_main'));
  lamp.intensity=0;frame();assert.ok(!calls.includes('beam_main'));
  lamp.intensity=2;frame();assert.ok(calls.includes('beam_main'));
  lights.pop();wall.material.emissive.setRGB(.25,.1,0);frame();
  sun.intensity=1;assert.equal(frame(),8,'emission is independent of sunlight');
  sun.intensity=0;frame();sun.intensity=1;frame();
  assert.ok(calls.includes('sun_main'));
});

test('a lone panel and floor skip both link passes and ignore a former blocker',()=>{
  const {device,encoder,calls}=roomCommands(),{floor,wall}=interior(THREE);
  const light=wall.clone();
  light.material=new THREE.MeshStandardMaterial({emissive:0xffffff,emissiveIntensity:8});
  light.position.z=-2;light.updateMatrixWorld();
  const owner=createSurfaceLight(device);
  owner.allocate(x=>x);
  for(const objects of [[floor,light],[floor,light,wall],[floor,light]]){
    calls.length=0;
    owner.update(objects,[]);owner.encode(encoder);
    assert.deepEqual(calls,objects.length===2?['area_main','bake_main']:['link_main','area_main','pair_main','bake_main','resolve_main']);
  }
});

test('continuations skip only a complete direct receiver and keep probes and moving beams',()=>{
  const {device,encoder,calls}=roomCommands(),{floor,wall}=interior(THREE);
  const panel=new THREE.Mesh(new THREE.PlaneGeometry(.16,.16),
    new THREE.MeshBasicMaterial({color:new THREE.Color(300,300,300)}));
  panel.rotation.x=Math.PI/2;panel.position.y=3;panel.updateMatrixWorld();
  const owner=createSurfaceLight(device),lights=[],meshes=[panel,floor];
  owner.allocate(x=>x);
  const begin=encoder.beginComputePass;
  let groups;
  encoder.beginComputePass=()=>({...begin(),dispatchWorkgroups(n){
    if(calls.at(-1)==='bake_main')groups=n;
  }});
  function omitted(){
    groups=0;
    owner.update(meshes,lights);owner.encode(encoder);
    const {texels,probes}=owner.diagnostics;
    assert.ok(groups*64>=probes);
    return texels+probes-groups*64;
  }
  assert.equal(omitted(),0);
  assert.equal(omitted(),192**2);
  const lamp={type:'point',position:[0,2,1],intensity:4,color:[1,0,0]};
  lights.push(lamp);
  assert.equal(omitted(),0);
  assert.equal(omitted(),192**2);
  lamp.position[0]=1;
  assert.equal(omitted(),0);
  assert.equal(omitted(),192**2);
  lights.push({type:'ambient',intensity:1,color:[0,0,1]});
  assert.equal(omitted(),0);assert.equal(omitted(),0);
  lights.pop();meshes.push(wall);
  assert.equal(omitted(),0);assert.equal(omitted(),0);
  wall.material.color.setScalar(0);
  assert.equal(omitted(),0);assert.equal(omitted(),192**2);
  floor.material.color.setScalar(0);
  assert.equal(omitted(),0);
  assert.equal(omitted(),owner.diagnostics.texels);
  wall.material.transparent=true;wall.material.opacity=.5;
  assert.equal(omitted(),0);assert.equal(omitted(),0);
});

test('queued color and emission maps share one reservation per version and retain separate coordinates',()=>{
  const {scene,wall,floor}=interior(THREE),maps=new WeakMap();
  const texture=()=>{
    const t=new THREE.DataTexture(Uint8Array.of(255,0,0,255),1,1);
    t.needsUpdate=true;return t;
  };
  const base=wall.material.map=texture(),lamp=wall.material.emissiveMap=floor.material.map=texture();
  wall.material.emissive.setRGB(1,1,1);
  lamp.offset.x=.25;base.offset.x=.75;
  base.wrapS=THREE.RepeatWrapping;base.repeat.x=3;
  const bytes=4*(128*128+16*16);
  const capture=limit=>captureRoomMasks(captureThreeMaterialState(THREE,scene),null,maps,false,()=>roomCandidate(scene),limit);
  assert.equal(capture(2*bytes-1),false);
  assert.equal(maps.has(lamp),false);
  const {masks,remaining}=capture(2*bytes);
  assert.equal(masks.size,2);assert.equal(remaining,0);
  for(const [tex,{record}] of masks){maps.set(tex,record);record.pending++;}
  lamp.image.data.fill(0);base.repeat.x=1;
  lamp.wrapS=THREE.RepeatWrapping;lamp.magFilter=THREE.LinearFilter;
  lamp.offset.x=base.offset.x=0;
  const next=capture(0);
  assert.equal(next.masks.get(lamp).record,masks.get(lamp).record);
  assert.equal(masks.get(lamp).magFilter,THREE.NearestFilter);
  assert.equal(next.masks.get(lamp).magFilter,THREE.LinearFilter);
  assert.equal(masks.get(lamp).record.pixels[0],255);
  assert.equal(masks.get(lamp).matrix.elements[6],.25);
  assert.equal(masks.get(base).matrix.elements[6],.75);
  assert.equal(masks.get(base).repeat.x,3);
  assert.equal(next.masks.get(base).repeat.x,1);
  lamp.needsUpdate=true;
  assert.equal(capture(bytes-1),false);
  assert.equal(capture(bytes).masks.get(lamp).record.pixels[0],0);
  assert.equal(maps.get(lamp).pixels[0],255);
});

test('WebGPU room maps keep the bound sampler until texture publication or a new material',()=>{
  const {device,encoder}=roomCommands(),{scene,wall}=interior(THREE);
  const mask=wall.material.emissiveMap=new THREE.DataTexture(Uint8Array.of(255,0,0,255,0,255,0,255),2,1);
  wall.material.emissive.setRGB(4,4,4);
  mask.offset.x=1.25;mask.needsUpdate=true;
  const owner=createSurfaceLight(device);owner.allocate(x=>x);
  const frame=()=>{
    owner.update(scene.children,[],null,null,0,null,null,null,null,false);
    owner.encode(encoder);
    return owner.diagnostics.samples;
  };
  assert.equal(frame(),8);
  mask.image.data.fill(0);mask.wrapS=THREE.RepeatWrapping;
  assert.equal(frame(),16);
  wall.material=wall.material.clone();
  assert.equal(frame(),8);
  mask.magFilter=THREE.LinearFilter;
  assert.equal(frame(),16);
  mask.needsUpdate=true;assert.equal(frame(),0);
});

test('room emission uses the uploaded bytes before sRGB filtering and preserves untouched rows',()=>{
  const {scene,wall}=interior(THREE),maps=new WeakMap();
  wall.material.emissive.setRGB(1,1,1);
  const read=(tex,webgl)=>{
    wall.material.emissiveMap=tex;
    const owner=webgl?maps:new WeakMap();
    const frame=captureThreeMaterialState(THREE,scene);
    const {masks}=captureRoomMasks(frame,null,owner,webgl,()=>roomCandidate(scene),1<<20);
    const {record}=masks.get(tex);
    owner.set(tex,record);
    return record.pixels;
  };
  const data=new Uint8Array(16).subarray(2,14);
  data.set([253,3,128,128,0,255,0,255,0,0,255,0]);
  const mask=new THREE.DataTexture(data,1,2);
  mask.premultiplyAlpha=true;mask.unpackAlignment=8;mask.needsUpdate=true;
  const bottom=4*128*127;
  const gl=read(mask,true),native=read(mask,false);
  assert.deepEqual([...gl.slice(0,4)],[126,1,64,128]);
  assert.deepEqual([...gl.slice(bottom,bottom+4)],[0,0,0,0]);
  assert.deepEqual([...native.slice(0,4)],[253,3,128,128]);
  assert.deepEqual([...native.slice(bottom,bottom+4)],[0,255,0,255]);
  data.fill(0);data.set([0,0,255,128],8);
  mask.addUpdateRange(4,4);mask.needsUpdate=true;
  const partial=read(mask,true);
  assert.deepEqual(partial.slice(0,4*128*64),gl.slice(0,4*128*64));
  assert.deepEqual([...partial.slice(bottom,bottom+4)],[0,0,128,128]);
  assert.deepEqual(mask.updateRanges,[{start:4,count:4}]);
  mask.premultiplyAlpha=false;mask.needsUpdate=true;
  const fresh=read(mask,true);
  assert.deepEqual([...fresh.slice(0,4)],[0,0,0,0],'unwritten row of new storage');
  assert.deepEqual([...fresh.slice(bottom,bottom+4)],[0,0,255,128]);
  const stripe=new THREE.DataTexture(new Uint8Array(256*4),256,1);
  for(let i=0;i<256;i++)stripe.image.data.set([255,0,0,i%2?255:0],4*i);
  stripe.colorSpace=THREE.SRGBColorSpace;stripe.premultiplyAlpha=true;stripe.needsUpdate=true;
  assert.equal(read(stripe,true)[0],188,'half linear intensity after premultiplication');
  const rows=new THREE.DataTexture(new Uint8Array(192*2*4),192,2);
  for(let i=1;i<192;i+=3)rows.image.data[4*i]=255;
  rows.flipY=true;
  rows.addUpdateRange(768,768);rows.addUpdateRange(384,384);rows.addUpdateRange(0,384);
  rows.needsUpdate=true;
  const full=read(rows,true);
  assert.equal(full[0],85,'complete row requests integrate the footprint');
  assert.equal(full[bottom],0,'each row keeps its own orientation');
  rows.image.data.fill(255);rows.clearUpdateRanges();rows.addUpdateRange(768,768);
  rows.needsUpdate=true;
  const patch=read(rows,true);
  assert.equal(patch[0],85,'unpublished edits stay hidden');
  assert.equal(patch[bottom],255);
  assert.equal(read(stripe,false)[0],255);
});

test('only bright opaque unlit cards light a room without changing its display curve',()=>{
  const {scene,wall}=interior(THREE);
  const {device,encoder,calls}=roomCommands(),owner=createSurfaceLight(device);
  owner.allocate(x=>x);
  const m=wall.material=new THREE.MeshBasicMaterial();
  function frame(){
    calls.length=0;
    owner.update(scene.children,[]);
    owner.encode(encoder);
    assert.equal(owner.panelLighting,false);
    return owner.diagnostics.samples;
  }
  assert.equal(frame(),0);
  m.color.setRGB(12,6,3);
  assert.equal(frame(),8);
  assert.deepEqual(calls,['area_main','bake_main']);
  m.color.multiplyScalar(.5);
  assert.equal(frame(),16);
  assert.deepEqual(calls,['bake_main']);
  for(const key of ['vertexColors','transparent','alphaHash','alphaMap','aoMap','envMap','lightMap','colorWrite']){
    const original=m[key];
    m[key]=key.endsWith('Map')?new THREE.Texture():!original;
    assert.equal(frame(),0,key);
    m[key]=original;
  }
  const data=Float32Array.of(1,0,0,1);
  m.color.setRGB(1,1,1);
  m.map=new THREE.DataTexture(data,1,1,THREE.RGBAFormat,THREE.FloatType);
  m.map.needsUpdate=true;
  assert.equal(frame(),0);
  data[0]=8;
  assert.equal(frame(),0,'a CPU edit alone cannot make an ordinary display a lamp');
  m.map.needsUpdate=true;
  assert.equal(frame(),8);
  m.color.r=.125;
  assert.equal(frame(),0,'the tint filters the published HDR channel');
  m.color.setRGB(2,2,2);
  m.map=new THREE.DataTexture(Uint8Array.of(128,0,0,255,0,150,0,255),2,1);
  m.map.colorSpace=THREE.SRGBColorSpace;m.map.needsUpdate=true;
  assert.equal(frame(),0,'decode sRGB before testing brightness');
  m.color.g=8;
  assert.equal(frame(),8);
});

test('emission shares published map slots but has independent coordinates and invalidation',()=>{
  const {device,encoder,calls}=roomCommands(),{scene,wall,floor}=interior(THREE);
  const texture=()=>new THREE.DataTexture(new Uint8Array([255,0,0,255,0,0,255,255]),2,1);
  const mask=texture();
  mask.needsUpdate=true;
  wall.material.emissive.setRGB(6,6,6);
  wall.material.emissiveMap=mask;
  wall.material.map=texture();
  const owner=createSurfaceLight(device);
  owner.allocate(x=>x);
  function frame(){
    calls.length=0;
    owner.update(scene.children,[]);
    owner.encode(encoder);
    return owner.diagnostics.samples;
  }
  assert.equal(frame(),8);
  assert.deepEqual(calls,['area_main','bake_main']);
  mask.image.data.fill(0);
  assert.equal(frame(),16);
  wall.material.emissiveIntensity=.5;
  assert.equal(frame(),24);
  assert.deepEqual(calls,['bake_main']);
  mask.offset.x=.25;
  assert.equal(frame(),8);
  assert.equal(mask.matrix.elements[6],0,'preparation leaves the public matrix untouched');
  assert.equal(frame(),16);
  const uv=wall.geometry.attributes.uv;
  uv.setX(0,.125);
  assert.equal(frame(),24,'an unpublished vertex edit cannot move the light');
  uv.needsUpdate=true;
  assert.equal(frame(),8);
  mask.offset.x=NaN;
  assert.equal(frame(),0,'an invalid mapping cannot turn into full-power emission');
  mask.offset.x=.25;
  assert.equal(frame(),8);
  wall.material.emissive.setRGB(5,6,6);
  assert.equal(frame(),8,'patterned sources cannot scale a single directional moment by tint');
  mask.source.dataReady=false;
  mask.needsUpdate=true;
  assert.equal(frame(),16,'an unready source retains its last published version');
  mask.source.dataReady=true;
  assert.equal(frame(),0);
  assert.equal(owner.panelLighting,false);
  assert.deepEqual(calls,[]);
  wall.material.emissiveMap=new THREE.WebGLRenderTarget(4,4).texture;
  assert.equal(frame(),0,'a GPU-only mask cannot turn into a solid white source');
  const fresh=wall.material.emissiveMap=texture();
  assert.equal(frame(),0,'an uninitialized texture is not a published light');
  fresh.needsUpdate=true;
  assert.equal(frame(),8);
  wall.material.emissiveMap=wall.material.map;
  floor.material.map=texture();
  for(let j=0;j<2;j++){
    const other=wall.clone();
    other.material=wall.material.clone();
    other.material.map=texture();
    other.material.emissiveMap=texture();
    scene.add(other);
  }
  assert.equal(roomCandidate(scene).mapCount,6,'a shared texture uses one atlas slot');
});

test('a lamp alone updates the beam without scheduling empty diffuse batches',()=>{
  for(const type of ['spot','point']){
    const {device,encoder,calls}=roomCommands(),{scene,wall}=interior(THREE);
    const lamp={type,position:[0,2,1],direction:[0,0,-1],color:[1,1,1],intensity:40,outerConeAngle:.45};
    const owner=createSurfaceLight(device,{filteredProbes:true,mixedDaylight:true});
    owner.allocate(x=>x);
    function frame(...lights){
      calls.length=0;scene.updateMatrixWorld();
      owner.update(scene.children,[lamp,...lights]);owner.encode(encoder);
      const {budget,samples}=owner.diagnostics;
      return [budget,samples,...calls];
    }
    const beam=[0,0,'beam_main','bake_main'];
    assert.deepEqual(frame(),beam);
    for(let j=1;j<96;j++)assert.deepEqual(frame(),[0,0]);
    assert.equal(owner.diagnostics.uploads,1);
    lamp.intensity=10;assert.deepEqual(frame(),[0,0]);
    lamp.position[1]=3;assert.deepEqual(frame(),beam);
    wall.position.z=-1;assert.deepEqual(frame(),beam);
    const fill={type:'ambient',color:[1,1,1],intensity:.01};
    assert.deepEqual(frame(fill),[768,8,'beam_main','bake_main']);
    assert.deepEqual(frame(fill),[768,16,'bake_main']);
    assert.deepEqual(frame(),beam);
    const hemi={type:'hemisphere',color:[0,0,0],groundColor:[0,1,0],direction:[0,-1,0],intensity:1};
    assert.deepEqual(frame(hemi),[768,8,'beam_main','bake_main'],'the ground alone supplies light');
    hemi.direction[1]=-1e250;
    assert.deepEqual(frame(hemi),[768,16,'bake_main'],'only the unit axis matters');
    hemi.direction[1]=1e-250;
    assert.deepEqual(frame(hemi),[768,8,'beam_main','bake_main'],'same mean, opposite direction');
    assert.deepEqual(frame(),beam);
    wall.material.emissive.setRGB(4,0,0);
    assert.deepEqual(frame(),[768,8,'beam_main','area_main','bake_main']);
    wall.material.emissive.setRGB(0,0,0);
    assert.deepEqual(frame(),beam);
  }
});

test('a fixed lamp reuses bounce beside a panel and refreshes for changes beyond scalar gain',()=>{
  for(const type of ['spot','point']){
    const {device,encoder,calls}=roomCommands(),{scene,floor}=interior(THREE);
    floor.material.roughness=.7;
    const panel=new THREE.Mesh(new THREE.PlaneGeometry(2,1),new THREE.MeshStandardMaterial());
    panel.material.emissive.setRGB(2,1.4,.6);
    panel.position.y=3.8;panel.rotation.x=Math.PI/2;scene.add(panel);scene.updateMatrixWorld();
    const lamp={type,position:[0,2,1],direction:[0,0,-1],color:[1,1,1],intensity:40,outerConeAngle:.45};
    const owner=createSurfaceLight(device,roomCandidate(scene));
    owner.allocate(x=>x);
    function frame(){
      calls.length=0;owner.update(scene.children,[lamp]);owner.encode(encoder);
      return owner.diagnostics.samples;
    }
    assert.equal(frame(),8);
    lamp.intensity=20;assert.equal(frame(),16);
    assert.deepEqual(calls,['bake_main','resolve_main']);
    lamp.intensity=40;
    for(let i=2;i<120;i++)frame();
    for(let i=0;i<60;i++){
      lamp.intensity+=.25;
      assert.equal(frame(),768);assert.deepEqual(calls,[],type);
    }
    for(const edit of [{position:[1,2,1]},{color:[.5,1,.3]},{range:5},{decay:1},
        ...(type==='spot'?[{outerConeAngle:.3},{outerConeAngle:.00010},{outerConeAngle:.00011}]:[]),{intensity:.0001}]){
      Object.assign(lamp,edit);assert.equal(frame(),768);
      assert.deepEqual(calls,['beam_main','bake_main']);
    }
    lamp.intensity=0;frame();assert.ok(!calls.includes('beam_main'));
    lamp.intensity=30;frame();assert.deepEqual(calls,['beam_main','bake_main']);
    panel.material.emissiveIntensity=.5;assert.equal(frame(),768);
    assert.deepEqual(calls,[],'a panel fade beside the beam reuses both fields');
    panel.material.emissive.g=.3;assert.equal(frame(),8,'a colored wall changes the directional response to tint');
    assert.ok(calls.includes('area_main')&&calls.includes('beam_main'));
  }
});

test('a single polished plane needs a rigid prop and never promotes a room bake or shadow',()=>{
  const {scene,floor,wall}=interior(THREE);
  scene.remove(wall);
  scene.add(new THREE.DirectionalLight());
  const prop=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial({metalness:1,roughness:0.1}));
  scene.add(prop);
  const profile=roomCandidate(scene);
  assert.deepEqual(profile,{singlePlane:true,glossy:true});
  const owner=createSurfaceLight({},profile);
  const update=()=>owner.update(scene.children,[],[0,1,2]);
  update();
  assert.equal(owner.planeReceiver(prop),false);
  assert.equal(owner.planeReceiver(floor),true);
  assert.equal(owner.chart(floor),0);
  assert.equal(owner.chart(prop),-1);
  for(const [m,key,value] of [[floor.material,'roughness',0.4],[floor.material,'colorWrite',false],
      [floor.material,'transparent',true],[floor.material,'transmission',1],[floor.material,'alphaTest',0.2],
      [floor.material,'visible',false],[prop.material,'colorWrite',false],[prop,'visible',false],
      [prop.geometry.drawRange,'count',0],[prop,'isInstancedMesh',true]]){
    const previous=m[key];
    m[key]=value;
    assert.equal(roomCandidate(scene),null,key);
    if(key==='roughness')assert.equal(owner.planeReceiver(floor),true);
    update();
    if(m===floor.material)assert.equal(owner.chart(floor),-1,key);
    m[key]=previous;
  }
  scene.add(wall);
  assert.equal(roomCandidate(scene).singlePlane,undefined);
  update();
  assert.equal(owner.chart(floor),-1);
});

test('a BackSide room with six emissive boxes retains all faces under the bounded lighting profile',()=>{
  const scene=new THREE.Scene(), box=new THREE.BoxGeometry();
  const shell=new THREE.Mesh(box,new THREE.MeshStandardMaterial({side:THREE.BackSide}));
  shell.scale.setScalar(10);
  scene.add(shell);
  const lamp=new THREE.MeshLambertMaterial({color:0,emissive:0xffffff,emissiveIntensity:20});
  for(let i=0;i<6;i++)scene.add(new THREE.Mesh(box,lamp));
  scene.updateMatrixWorld();
  const profile=roomCandidate(scene);
  assert.equal(profile.large,true);
  const owner=createSurfaceLight({},profile);
  owner.update(scene.children,[]);
  assert.equal(owner.diagnostics.charts,42);
  assert.equal(owner.panelLighting,true);
  lamp.emissiveIntensity=0;
  owner.update(scene.children,[]);
  assert.equal(owner.panelLighting,false);
  assert.equal(owner.diagnostics.charts,42);
  scene.add(new THREE.Mesh(box,lamp),new THREE.Mesh(box,lamp));
  assert.equal(roomCandidate(scene).large,true);
  owner.update(scene.children,[]);
  assert.equal(owner.diagnostics.charts,48);
  assert.equal(owner.chart(shell),0);
  assert.equal(owner.chart(scene.children.at(-1)),-1);
  assert.equal(owner.panelLighting,false);
});

test('small panels cannot evict the water interface, floor or walls as a room grows',()=>{
  const {scene,wall,floor}=interior(THREE);
  const extras=Array.from({length:46},()=>new THREE.Mesh(new THREE.PlaneGeometry(.01,.01),wall.material));
  const pool=new THREE.Mesh(new THREE.PlaneGeometry(3,3),
    new THREE.MeshPhysicalMaterial({transmission:1,ior:1.333}));
  pool.rotation.x=-Math.PI/2;
  pool.position.y=1;
  scene.add(...extras.slice(0,-1),pool);
  scene.updateMatrixWorld();
  const profile=roomCandidate(scene);
  assert.ok(profile.large && profile.water);
  const owner=createSurfaceLight({},profile);
  const update=()=>{scene.updateMatrixWorld();owner.update(scene.children,[],[0,2,0]);};
  update();
  assert.equal(owner.chart(pool),47);
  scene.add(extras.at(-1));
  assert.deepEqual(roomCandidate(scene),profile);
  update();
  assert.equal(owner.chart(extras.at(-1)),-1);
  assert.equal(owner.chart(pool),47);
  extras.at(-1).scale.set(100,100,1);
  update();
  assert.ok(owner.chart(extras.at(-1))>=0);
  assert.equal(owner.chart(extras.at(-2)),-1);
  for(const object of [pool,wall,floor])assert.ok(owner.chart(object)>=0);
  assert.equal(owner.diagnostics.charts,48);
  scene.remove(...extras);
  update();
  assert.equal(owner.diagnostics.charts,3);
  assert.equal(owner.chart(pool),2);
  // A live renderer may already own a smaller atlas when the props arrive.
  const compact=createSurfaceLight({},roomCandidate(scene));
  compact.update(scene.children,[],[0,2,0]);
  scene.add(...extras);
  compact.update(scene.children,[],[0,2,0]);
  assert.equal(compact.diagnostics.charts,32);
  assert.equal(compact.chart(pool),2);
  assert.ok(compact.chart(extras.at(-1))>=0);
  assert.equal(compact.chart(extras.at(-2)),-1);
});

test('polished rigid props in dry rooms can use the grid independently of a planar mirror',()=>{
  const {scene,floor,wall}=interior(THREE);
  const prop=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial({roughness:0.2}));
  scene.add(prop);
  assert.equal(roomCandidate(scene).volume,undefined);
  prop.material.metalness=0.8;
  const profile=roomCandidate(scene);
  assert.equal(profile.volume,true);
  assert.equal(createSurfaceLight({},profile).bytes-createSurfaceLight({},{glossy:true}).bytes,8*128*64*128);
  assert.equal(roomCandidate(scene,null,{maxTextureDimension3D:64}).volume,undefined);
  const physical=new THREE.MeshPhysicalMaterial();
  for(const key of ['map','normalMap','emissiveMap','aoMap','roughnessMap','metalnessMap','alphaMap',
    'clearcoatMap','clearcoatNormalMap','clearcoatRoughnessMap'])physical[key]=new THREE.Texture();
  const heavy=new THREE.Mesh(new THREE.SphereGeometry(),physical);
  scene.add(heavy);
  assert.equal(roomCandidate(scene,null,{maxSampledTexturesPerShaderStage:16}).volume,undefined);
  assert.equal(roomCandidate(scene,null,{maxSampledTexturesPerShaderStage:17}).volume,true);
  scene.remove(heavy);
  prop.material.roughness=0.5;
  assert.equal(roomCandidate(scene).volume,undefined);
  prop.material.roughness=0.2;
  floor.material.roughness=0.6;
  const matte=roomCandidate(scene);
  assert.deepEqual(matte,{glossy:false,volume:true});
  const local=createSurfaceLight({},matte);
  assert.deepEqual(local.layouts.map(e=>e.binding),[12,14,16]);
  assert.equal(local.bytes-createSurfaceLight({}).bytes,8*128*64*128+4*128*128);
  assert.equal(roomCandidate(scene,null,{maxBufferSize:4194303}).volume,undefined);
  prop.material.transparent=true;
  assert.equal(roomCandidate(scene).volume,undefined);
  prop.material.transparent=false;
  floor.material.roughness=0.1;
  wall.name='water';wall.material.transparent=true;wall.material.opacity=0.4;
  const combined=roomCandidate(scene);
  assert.ok(combined.water && combined.volume);
  const bindings=createSurfaceLight({},combined).layouts;
  assert.equal(bindings.find(e=>e.binding===16).texture.viewDimension,'2d-array');
  assert.equal(bindings.find(e=>e.binding===19).texture.viewDimension,'3d');
  scene.add(heavy);
  assert.equal(roomCandidate(scene,null,{maxSampledTexturesPerShaderStage:18}).volume,undefined);
  assert.equal(roomCandidate(scene,null,{maxSampledTexturesPerShaderStage:19}).volume,true);
});

test('contact boxes follow published positions, topology, transforms and draw coverage',t=>{
  const {scene,wall}=interior(THREE);
  wall.material.emissive.set(0xffffff);
  const device=geometryDevice(), owner=createSurfaceLight(device);
  const g=new THREE.BoxGeometry(2,3,4), m=new THREE.MeshStandardMaterial();
  const props=new THREE.InstancedMesh(g,m,2);
  const gpu=createGpuBufferGeometry(device,g), instances=createGpuInstanceAttributes(device,props);
  t.after(()=>{gpu.dispose();instances.dispose();});
  function collect(count=36){
    gpu.update();
    instances.update();
    owner.update(scene.children,[]);
    const source=instanceAttributesSnapshot(instances,device);
    owner.collect({instanceCount:source.instanceCount,first:0,count},props,
      bufferGeometrySnapshot(gpu,device),props.matrixWorld.elements,null,source);
    return owner.diagnostics.boxCount;
  }
  assert.equal(collect(),2);
  assert.equal(collect(33),0);
  m.transparent=true;
  assert.equal(collect(),0);
  m.transparent=false;
  props.scale.x=-1;props.updateMatrixWorld();
  assert.equal(collect(),2);
  props.instanceMatrix.array[4]=0.5;
  assert.equal(collect(),2,'unpublished shear has no effect');
  props.instanceMatrix.needsUpdate=true;
  assert.equal(collect(),1);
  const position=g.attributes.position, x=position.getX(1);
  position.setX(1,x+1);
  assert.equal(collect(),1);
  position.needsUpdate=true;
  assert.equal(collect(),0);
  position.setX(1,x);position.needsUpdate=true;
  assert.equal(collect(),1);
  g.index.setX(1,0);
  assert.equal(collect(),1);
  g.index.needsUpdate=true;
  assert.equal(collect(),0);
});

test('rigid contacts use the current complete resident draw and cache only its published shape',t=>{
  const device=geometryDevice(),owner=createSurfaceLight(device);
  const {scene}=interior(THREE);
  const ball=new THREE.Mesh(new THREE.SphereGeometry(1,32,24),new THREE.MeshStandardMaterial());
  const g=ball.geometry, gpu=createGpuBufferGeometry(device,g);
  t.after(()=>gpu.dispose());
  function collect(count=g.index.count){
    ball.updateMatrixWorld();
    gpu.update();
    const shape=bufferGeometrySnapshot(gpu,device);
    owner.update(scene.children,[{type:'ambient',color:[1,1,1],intensity:1}]);
    owner.collect({first:0,count},ball,shape,ball.matrixWorld.elements);
    return owner.diagnostics.supportCount;
  }
  assert.equal(collect(),1);
  ball.scale.set(-1,1,2);ball.position.set(2,1,1);ball.rotation.y=0.4;
  assert.equal(collect(),1);
  const pos=g.attributes.position;
  const y=pos.getY(0);
  pos.setY(0,-200);
  assert.equal(collect(),1);
  assert.equal(owner.diagnostics.supportScans,1,'pose changes and unpublished edits reuse the resident shape');
  pos.addUpdateRange(1,1);pos.needsUpdate=true;
  assert.equal(collect(),0,'isolated outlier has no filled footprint');
  pos.setY(0,y);pos.needsUpdate=true;
  assert.equal(collect(),1);
  assert.equal(collect(g.index.count-3),0);
  ball.material.transparent=true;
  assert.equal(collect(),0);
  ball.material.transparent=false;ball.rotation.x=0.2;
  assert.equal(collect(),0,'tilted mesh');
  ball.rotation.x=0;
  g.index.array.fill(0);
  assert.equal(collect(),1);
  g.index.needsUpdate=true;
  assert.equal(collect(),0,'index-only upload invalidates cached coverage');
  const ring=new THREE.Mesh(new THREE.TorusGeometry(1,.18,24,48).rotateX(Math.PI/2),ball.material);
  const hollow=createGpuBufferGeometry(device,ring.geometry);
  t.after(()=>hollow.dispose());
  owner.collect({first:0,count:ring.geometry.index.count},ring,bufferGeometrySnapshot(hollow,device),ring.matrixWorld.elements);
  assert.equal(owner.diagnostics.supportCount,0,'do not shade an empty center');
});

test('touching round layers share a contact without bridging air gaps or offset bases',t=>{
  const device=geometryDevice(),owner=createSurfaceLight(device);
  const {scene}=interior(THREE);
  const slab=new THREE.Mesh(new THREE.CylinderGeometry(1,1,0.2,32),new THREE.MeshStandardMaterial());
  const gpu=createGpuBufferGeometry(device,slab.geometry);
  t.after(()=>gpu.dispose());
  const shape=bufferGeometrySnapshot(gpu,device);
  function stack(layers){
    owner.update(scene.children,[{type:'ambient',color:[1,1,1],intensity:1}]);
    for(const [y,r=1,x=0] of layers){
      slab.position.set(x,y,0);slab.scale.set(r,1,r);slab.updateMatrixWorld();
      owner.collect({first:0,count:shape.indexCount},slab,shape,slab.matrixWorld.elements);
    }
    return owner.diagnostics.supportCount;
  }
  assert.equal(stack([[0],[.4],[.2,1.02]]),1);
  assert.equal(stack([[.4],[.2],[0]]),1);
  assert.equal(stack([[0],[.23]]),2);
  assert.equal(stack([[0],[.2,1,.4]]),2);
  assert.equal(stack([[0],[.2,.3]]),2);
  assert.equal(owner.diagnostics.supportScans,1);
});

test('fixture rays skip only empty space and recheck moving or transparent panels',()=>{
  const {scene,wall}=interior(THREE);
  const bake=createSurfaceLight({});
  bake.update(scene.children,[]);
  const [x,y,z]=bake.fixtureClearance();
  assert.ok(x>2.9 && y>1.99 && y<2 && z>2.99 && z<3);
  const pane=wall.clone();
  pane.material=new THREE.MeshStandardMaterial({transparent:true,opacity:.3});
  scene.add(pane);
  pane.position.z=1;
  scene.updateMatrixWorld();
  bake.update(scene.children,[]);
  assert.ok(bake.fixtureClearance()[2]<1);
  pane.position.z=0;
  scene.updateMatrixWorld();
  bake.update(scene.children,[]);
  assert.deepEqual(bake.fixtureClearance(),[0,0,0]);
});

test('finite emitters track published shapes, world transforms and the current material',()=>{
  const capture=createFixtureCapture();
  const m=new THREE.MeshStandardMaterial({emissive:0xff0000,emissiveIntensity:8});
  const lamp=new THREE.Mesh(new THREE.CylinderGeometry(0.125,0.125,4,16).translate(0,1,0),m);
  const read=()=>{lamp.updateMatrixWorld();return capture(lamp,m,lamp.geometry);};
  lamp.rotation.z=-Math.PI/2;
  lamp.scale.y=2;
  const strip=read();
  assert.ok(Math.abs(strip[0]-2)<1e-6 && Math.abs(strip[8]-1)<1e-6);
  assert.equal(strip[11],4);
  assert.deepEqual(strip.slice(4,7),[8,0,0]);
  lamp.geometry.scale(1,0.5,1);
  assert.equal(read()[11],2);
  lamp.geometry.setDrawRange(0,3);
  assert.equal(read(),null);
  lamp.scale.setScalar(1);
  lamp.geometry=new THREE.TorusGeometry(2,.125,16,48);
  const ring=read();
  assert.ok(Math.abs(ring[11]+2)<1e-6);
  lamp.geometry=new THREE.TorusGeometry(2,.125,16,48,Math.PI*1.9);
  assert.equal(read(),null);
  lamp.geometry=new THREE.SphereGeometry(.25,32,16);
  lamp.position.set(1,2,3);
  m.emissive.set(0x00ff00);
  const bulb=read();
  assert.deepEqual(bulb.slice(0,7),[1,2,3,.25,0,8,0]);
  assert.equal(bulb[11],0);
  assert.deepEqual(selectFixtures([bulb],[{position:[1,2,3]}],8),[]);
  assert.deepEqual(selectFixtures([bulb,ring,strip],[{}],2),[ring]);
  assert.deepEqual(selectFixtures([bulb],[{}],1),[]);
  assert.equal(selectFixtures([bulb,ring,strip,ring,strip],[],8).length,4);
  m.emissiveIntensity=1;
  assert.equal(read(),null);
  m.emissiveIntensity=9;
  for(const [key,value] of [['emissiveMap',new THREE.Texture()],['visible',false],['transparent',true],['colorWrite',false]]){
    const old=m[key];m[key]=value;
    assert.equal(read(),null,key);
    m[key]=old;
  }
  assert.deepEqual(strip.slice(4,7),[8,0,0]);
});

test('room sky pixels and dimensions share a publication and a pending byte reservation',()=>{
  const skies=new WeakMap(),sky=new THREE.DataTexture(new Uint8Array(8).fill(255),2,1);
  sky.mapping=THREE.EquirectangularReflectionMapping;
  assert.equal(captureRoomSky(skies,sky),null);
  sky.needsUpdate=true;
  const first=captureRoomSky(skies,sky),room=createSurfaceLight({},{panorama:true},new WeakMap(),skies);
  assert.equal(first.width,512);
  assert.equal(captureRoomSky(skies,sky,undefined,first.pixels.byteLength-1),false);
  first.pending++;
  sky.image={data:new Uint8Array(4*2048*1024),width:2048,height:1024};
  assert.equal(captureRoomSky(skies,sky,undefined,0),first);
  assert.equal(room.fitsSky(sky),true);
  const {scene}=interior(THREE);
  const profile=()=>roomCandidate(scene,sky,undefined,undefined,{skies});
  assert.equal(profile().detailedSky,undefined);
  sky.needsUpdate=true;
  assert.equal(room.fitsSky(sky),false);
  assert.equal(profile().detailedSky,true);
  assert.equal(captureRoomSky(skies,sky,undefined,first.pixels.byteLength),false);
  assert.equal(skies.get(sky),first);
  const next=captureRoomSky(skies,sky);
  assert.equal(next.width,2048);
  assert.equal(next.pixels[0],0);
  assert.equal(first.pixels[0],255);
  assert.equal(first.pending,1);
  assert.equal(sky.version,2);
});

test('HDR preview uses one resolve per batch and survives camera motion and lighting resets',()=>{
  const hdr=new THREE.DataTexture(new Float32Array(8).fill(2),2,1,THREE.RGBAFormat,THREE.FloatType);
  const ldr=new THREE.DataTexture(new Uint8Array(8).fill(255),2,1);
  for(const sky of [hdr,ldr]){sky.mapping=THREE.EquirectangularReflectionMapping;sky.needsUpdate=true;}
  for(const limit of [8192,16384]){
    const {device,calls,encoder}=roomCommands(),{scene}=interior(THREE),rot=new THREE.Matrix4();
    device.limits.maxComputeWorkgroupStorageSize=limit;
    const owner=createSurfaceLight(device,{panorama:true});
    owner.allocate(x=>x);owner.setFramePressure(true);
    function frame(sky,samples){
      calls.length=0;scene.background=sky;
      owner.update(scene.children,[],[samples/64,1,2],null,0,null,scene,rot);
      owner.encode(encoder);
      assert.equal(owner.diagnostics.samples,samples);
      const preview=limit===16384 && sky===hdr && samples<128;
      assert.deepEqual(calls,['bake_main',preview?'resolve_hdr':'resolve_main']);
    }
    for(let n=8;n<=132;n+=4)frame(hdr,n);
    scene.backgroundRotation.y=1.4;frame(hdr,8);
    frame(ldr,8);frame(hdr,8);
  }
});

test('only typed WebGPU sky uploads can disregard WebGL unpack hints',()=>{
  const skies=new WeakMap(),sky=new THREE.DataTexture(Uint8Array.of(255,0,0,0,255,0,0,0),2,1);
  sky.mapping=THREE.EquirectangularReflectionMapping;
  sky.addUpdateRange(0,4);sky.premultiplyAlpha=true;sky.needsUpdate=true;
  const read=webgl=>captureRoomSky(skies,sky,undefined,Infinity,webgl);
  assert.equal(read(true),null);
  assert.equal(read(false).pixels[4*511],255);
  assert.deepEqual(sky.updateRanges,[{start:0,count:4}]);
  sky.onUpdate=()=>{};
  assert.equal(read(false),null);
  sky.onUpdate=null;sky.mipmaps.push(sky.image);
  assert.equal(read(false),null);
});

test('a hot sky texel between four lighting samples shares its energy across all four',()=>{
  const pixels=new Float32Array(768*384*4),skies=new WeakMap();
  const sky=new THREE.DataTexture(pixels,768,384,THREE.RGBAFormat,THREE.FloatType);
  sky.mapping=THREE.EquirectangularReflectionMapping;
  pixels[4*(289*768+193)]=9*1024;
  for(const flip of [false,true]){
    sky.flipY=flip;sky.needsUpdate=true;
    const {pixels:packed,mean,caps}=captureRoomSky(skies,sky);
    // Each 1.5 x 1.5 footprint covers a quarter of the source texel.
    for(const y of [192,193])for(const x of [128,129]){
      const p=packed[512*(flip?255-y:y)+x];
      assert.equal((p&511)*2**((p>>>27)-24),1024);
    }
    assert.ok(caps?.length && mean[0]>0);
  }
});

test('HDR sampling follows a bright core without losing a second light across the seam',()=>{
  const pixels=new Float32Array(512*256*4),skies=new WeakMap();
  const sky=new THREE.DataTexture(pixels,512,256,THREE.RGBAFormat,THREE.FloatType);
  sky.mapping=THREE.EquirectangularReflectionMapping;
  function publish(...lights){
    pixels.fill(0);
    for(const [x,y,power] of lights)pixels.fill(power,4*(y*512+x),4*(y*512+x)+3);
    sky.needsUpdate=true;
    return captureRoomSky(skies,sky).caps;
  }
  const core=[0,191,8192],halo=[11,191,64];
  const [fit]=publish(core,halo);
  assert.ok(fit[4]>1);
  assert.ok(fit[5]>.98 && fit[5]<=1,'the patch includes the halo across coarse cell boundaries');
  const [straddled]=publish([511,128,4096],[0,128,4096]);
  assert.ok(straddled[5]>.99 && straddled[5]<=1,'include both halves of a single seam light');
  const angle=Math.atan2(fit[2],fit[0]);
  assert.ok(Math.abs(angle+Math.PI-Math.PI/512)<1e-4);
  // The fitted cap reaches past the other peak. Both remain disjoint
  // with the original bounds for just the first light.
  const caps=publish(core,halo,[503,191,4096]);
  assert.equal(caps.length,2);
  assert.equal(caps[0][4],0);
  assert.ok(caps[1][4]>1);
  assert.ok(Math.abs(caps[0][5]/caps[1][5]-(8192+64)/4096)<1e-6);
  const [pole]=publish([511,255,8192]);
  assert.ok(pole.every(Number.isFinite) && pole[3]>0);
  assert.equal(pole[4],0);
});

test('ordinary windows stay glass and only water requests a caustic target',()=>{
  const {scene,wall}=interior(THREE);
  wall.material.transparent=true;
  wall.material.opacity=0.55;
  assert.deepEqual(roomCandidate(scene),{glossy:true,glazing:true});
  wall.name='waterproof enclosure';
  assert.equal(roomCandidate(scene).water,undefined);
  wall.name='Pool Water';
  assert.equal(roomCandidate(scene).water,true);
  const sky=new THREE.Texture({width:4096,height:2048});
  sky.mapping=THREE.EquirectangularReflectionMapping;
  const small=createSurfaceLight({},roomCandidate(scene));
  const detailed=createSurfaceLight({},roomCandidate(scene,sky));
  assert.equal(detailed.bytes-small.bytes,4*(2048*1024-512*256));
  sky.type=THREE.HalfFloatType;
  assert.equal(roomCandidate(scene,sky).detailedSky,undefined);
  wall.name='';
  const dry=createSurfaceLight({},roomCandidate(scene));
  sky.type=THREE.UnsignedByteType;
  const view=roomCandidate(scene,sky);
  assert.equal(view.panorama,true);
  assert.equal(view.water,undefined);
  assert.equal(createSurfaceLight({},view).bytes-dry.bytes,4*(2048*1024+128*64-4));
  sky.mapping=THREE.UVMapping;
  assert.equal(roomCandidate(scene,sky).panorama,undefined);
  wall.material=new THREE.MeshPhysicalMaterial({transmission:0.97,ior:1.333});
  assert.equal(roomCandidate(scene).water,true);
  wall.material.ior=1.51;
  const ball=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial());
  scene.add(ball,new THREE.DirectionalLight());
  assert.deepEqual(roomCandidate(scene),{glossy:true,glazing:true,propShadows:true});
  const limits={maxSampledTexturesPerShaderStage:16,maxSamplersPerShaderStage:16,maxStorageTexturesPerShaderStage:4};
  const full=roomCandidate(scene,null,limits);
  assert.equal(full.filteredProbes,true);
  assert.equal(full.filteredContacts,true);
  const basic=createSurfaceLight({},roomCandidate(scene));
  const advanced=createSurfaceLight({},full);
  assert.deepEqual(advanced.layouts.filter(e=>e.binding>=20).map(e=>e.binding).sort(),[20,21]);
  assert.equal(advanced.bytes-basic.bytes,12*8*12*6*8+16);
  assert.equal(roomCandidate(scene,null,{...limits,maxStorageTexturesPerShaderStage:0}).filteredProbes,undefined);
  assert.deepEqual(roomCandidate(scene,null,{...limits,maxSamplersPerShaderStage:8}),roomCandidate(scene));
  scene.add(new THREE.AmbientLight());
  assert.equal(roomCandidate(scene,null,limits).mixedDaylight,true);
  assert.equal(roomCandidate(scene,null,{...limits,maxBufferSize:1024}).mixedDaylight,undefined);
  ball.visible=false;
  assert.equal(roomCandidate(scene).propShadows,undefined);
  const single=roomCandidate(scene);
  scene.add(wall.clone());
  const paired=roomCandidate(scene);
  assert.equal(paired.layered,true);
  const compact=createSurfaceLight({},{...single,mixedDaylight:false});
  const dual=createSurfaceLight({},{...paired,mixedDaylight:false});
  assert.equal(dual.bytes-compact.bytes,256*256*8);
  const tight={limits:{maxStorageBufferBindingSize:compact.layouts.find(e=>e.binding===12).buffer.minBindingSize}};
  assert.equal(createSurfaceLight(tight,paired).bytes,compact.bytes);
});

test('pool filters share the texture limit with Phong and Toon maps, including material arrays',()=>{
  const {scene,floor}=interior(THREE);
  floor.material.transparent=true;
  floor.material.opacity=.5;
  floor.name='Water';
  const prop=new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial());
  scene.add(prop,new THREE.DirectionalLight());
  const limits={maxSampledTexturesPerShaderStage:16,maxSamplersPerShaderStage:16,maxStorageTexturesPerShaderStage:4};
  for(const m of [new THREE.MeshPhongMaterial(),new THREE.MeshToonMaterial()]){
    for(const key of ['map','normalMap','emissiveMap','aoMap',m.isMeshToonMaterial?'gradientMap':'specularMap'])
      m[key]=new THREE.Texture();
    const mesh=new THREE.Mesh(new THREE.BoxGeometry(),[prop.material,m]);
    scene.add(mesh);
    assert.equal(roomCandidate(scene,null,limits).filteredProbes,true);
    m.alphaMap=new THREE.Texture();
    const profile=roomCandidate(scene,null,limits);
    assert.ok(profile.water && profile.volume && profile.propShadows && profile.filteredContacts);
    assert.equal(profile.filteredProbes,undefined);
    const sampled=createSurfaceLight({},profile).layouts.filter(e=>e.texture).length;
    assert.equal(sampled+6+3+1,limits.maxSampledTexturesPerShaderStage);
    scene.remove(mesh);
  }
});

test('mixed sunlight must fit the whole room binding including the solar field',()=>{
  const {scene}=interior(THREE);
  scene.add(new THREE.DirectionalLight(),new THREE.AmbientLight(),
    new THREE.Mesh(new THREE.SphereGeometry(),new THREE.MeshStandardMaterial()));
  const limits={maxSampledTexturesPerShaderStage:16,maxSamplersPerShaderStage:16,maxStorageTexturesPerShaderStage:4};
  const profile=roomCandidate(scene,null,limits);
  assert.ok(profile.mixedDaylight && profile.filteredProbes && profile.filteredContacts);
  const size=surface=>surface.layouts.find(e=>e.binding===12).buffer.minBindingSize;
  for(const options of [profile,{...profile,filteredContacts:false,filteredProbes:false,glazing:true,mapCount:6}]){
    const compact=createSurfaceLight({},{...options,mixedDaylight:false});
    const full=createSurfaceLight({},options);
    assert.ok(size(compact)<size(full));
    for(const key of ['maxStorageBufferBindingSize','maxBufferSize']){
      const make=bytes=>createSurfaceLight({limits:{...limits,[key]:bytes}},options);
      assert.equal(size(make(size(full))),size(full));
      const limited=make(size(full)-1);
      assert.equal(size(limited),size(compact));
      assert.equal(limited.bytes,compact.bytes);
    }
  }
});

test('contact rejection follows the finite drawn pool in camera space',()=>{
  const {scene,floor}=interior(THREE);
  floor.material.transparent=true;
  floor.material.opacity=.45;
  floor.name='Water';
  floor.position.set(1,.5,0);
  floor.rotation.z=.37;
  const camera=new THREE.PerspectiveCamera(60,2,.1,100);
  camera.position.set(4,3,5);
  camera.lookAt(floor.position);
  camera.updateMatrixWorld();
  scene.updateMatrixWorld();
  const surface=createSurfaceLight({},roomCandidate(scene));
  surface.update(scene.children,[{type:'ambient',color:[1,1,1],intensity:1}],camera.position.toArray());
  assert.equal(surface.contactWater(camera),null);
  surface.collect({count:6},floor);
  const rows=surface.contactWater(camera);
  for(const [x,y] of [[0,0],[2.8,2.8],[3.2,0],[0,-3.2]]){
    const pt=new THREE.Vector3(x,y,0).applyMatrix4(floor.matrixWorld).applyMatrix4(camera.matrixWorldInverse);
    const hit=Array.from({length:4},(_,i)=>(rows[i]*pt.x+rows[i+4]*pt.y)/-pt.z-rows[i+8]);
    assert.equal(Math.max(Math.abs(hit[0]),Math.abs(hit[1]))<=hit[2],Math.max(Math.abs(x),Math.abs(y))<3);
    assert.ok(Math.abs(hit[3]+camera.near*camera.far/((camera.far-camera.near)*pt.z))<1e-7);
  }
});

test('a regular subdivided pool is one chart until positions, indices or draw coverage change',()=>{
  const {scene}=interior(THREE);
  const g=new THREE.PlaneGeometry(9,12,8,16);
  const pool=new THREE.Mesh(g,new THREE.MeshStandardMaterial({transparent:true,opacity:0.7}));
  pool.name='Pool Water'; pool.rotation.x=-Math.PI/2;
  pool.position.y=1; scene.add(pool);scene.updateMatrixWorld();
  const shapes=new WeakMap(),getIndex=g.index.getX.bind(g.index);
  let reads=0;
  g.index.getX=i=>{reads++;return getIndex(i);};
  const profile=()=>roomCandidate(scene,null,undefined,undefined,{shapes});
  const options=profile();
  assert.equal(options.water,true);
  const owner=createSurfaceLight({},options,undefined,undefined,shapes);
  const check=n=>{
    owner.update(scene.children,[]);
    assert.equal(owner.diagnostics.charts,n);
    assert.equal(owner.waterPlane(pool),n===3);
    assert.equal(Boolean(profile().water),n===3);
  };
  check(3);
  check(3);
  assert.equal(reads,g.index.count,'one grid validation across selection, lighting and repeated draws');
  g.attributes.position.setZ(17,0.06);g.attributes.position.needsUpdate=true;check(2);
  g.attributes.position.setZ(17,0);g.attributes.position.needsUpdate=true;check(3);
  const id=g.index.getX(51);
  g.index.setX(51,1);g.index.needsUpdate=true;check(2);
  g.index.setX(51,id);g.index.needsUpdate=true;check(3);
  g.setDrawRange(0,g.index.count-3);check(2);
  g.setDrawRange(0,g.index.count);
  pool.name='';
  pool.material=new THREE.MeshPhysicalMaterial({transmission:0.96,ior:1.333});
  check(3);
  pool.rotation.x=0;scene.updateMatrixWorld();
  assert.equal(owner.waterPlane(pool),false);
  pool.rotation.x=-Math.PI/2;scene.updateMatrixWorld();
  pool.material.ior=1.5;
  assert.equal(owner.waterPlane(pool),false);
});

test('box draw groups invalidate cached room corners even without a position edit',()=>{
  const {scene}=interior(THREE);
  const box=new THREE.Mesh(new THREE.BoxGeometry(),new THREE.MeshStandardMaterial());
  scene.add(box);scene.updateMatrixWorld();
  const owner=createSurfaceLight({},roomCandidate(scene));
  for(const count of [6,3,6]){
    box.geometry.groups[0].count=count;
    owner.update(scene.children,[]);
    assert.equal(owner.diagnostics.charts,count===6?8:2);
  }
});

test('a prop outside the camera retains its accepted lighting pose without a camera draw',t=>{
  const {scene}=interior(THREE);
  const camera=new THREE.PerspectiveCamera(45,1,0.1,50);
  const ring=new THREE.Mesh(new THREE.TorusGeometry(),new THREE.MeshStandardMaterial());
  ring.position.set(6,0,-2);
  const hidden=ring.clone(),excluded=ring.clone(),inside=ring.clone();
  hidden.visible=false;excluded.layers.set(1);inside.position.x=0;
  scene.add(ring,hidden,excluded,inside);
  scene.updateMatrixWorld();camera.updateMatrixWorld();
  const owner=createThreePassInstances(THREE);
  t.after(()=>owner.dispose());
  const frame=captureThreeMaterialState(THREE,scene,{camera,selectionOnly:true,allowInstances:true});
  const packet=owner.capture(scene,camera,frame,{selectRoomProp:isRoomProp,required:false});
  t.after(()=>packet.release());
  ring.position.x=9;
  scene.updateMatrixWorld();
  packet.install();
  const view=packet.objects.get(ring);
  assert.deepEqual([...packet.roomOnly.keys()],[view]);
  assert.equal(view.matrixWorld.elements[12],6);
  assert.equal(frame.objects.get(view),null);
  assert.equal(frame.objects.get(packet.objects.get(inside)),inside.material);
  assert.equal(packet.roomOnly.get(view),ring.material);
});

test('only moving water contacts start waves, never camera changes, pauses or teleports',()=>{
  const {scene,floor}=interior(THREE);
  const surface=new THREE.Mesh(new THREE.PlaneGeometry(6,6),
    new THREE.MeshStandardMaterial({transparent:true,opacity:0.6}));
  surface.name='Water';
  surface.rotation.x=-Math.PI/2;
  surface.position.y=1;
  const ball=new THREE.Mesh(new THREE.SphereGeometry(0.25),floor.material);
  ball.geometry.computeBoundingSphere();
  scene.add(surface,ball);
  const owner=createSurfaceLight({},roomCandidate(scene));
  const wakes=(t,x,y=1)=>{
    ball.position.set(x,y,0);
    scene.updateMatrixWorld();
    owner.update(scene.children,[],[t,2,3],null,t);
    const view=Object.create(ball);
    owner.update(scene.children.map(o=>o===ball?view:o),[],[t,2,3],null,t);
    return owner.diagnostics.wakeCount;
  };
  assert.equal(wakes(0,0),0);
  assert.equal(wakes(.2,0),0);
  assert.equal(wakes(.4,.3),1);
  assert.equal(wakes(.4,.3),1);
  assert.equal(wakes(.6,2),1);
  assert.equal(wakes(.8,1.9,2),1);
  assert.equal(wakes(1,1.8,1),1);
  assert.equal(wakes(1.2,1.6),2);
  assert.equal(wakes(1.2,1.6),2);
  assert.equal(wakes(1.35,1.4),3);
  surface.rotation.x=0;
  assert.equal(wakes(1.6,1.2),3);
  surface.rotation.x=-Math.PI/2;
  assert.equal(wakes(1.8,1.1),3);
  surface.position.x=0.5;
  assert.equal(wakes(2,1.1),3);
  surface.scale.x=1.25;
  assert.equal(wakes(2.2,1.1),3);
  assert.equal(wakes(2.2,0.1),3);
  assert.equal(wakes(2.4,0.1),3,'a paused edit cannot launch a wake on resume');
  assert.equal(wakes(2.45,2.5),3);
  assert.equal(wakes(2.6,2.5),3,'teleport resets the contact between samples');
  assert.equal(wakes(1,1.3),3,'rewinding invalidates contact history');
  assert.equal(wakes(1.05,1.3),3);
  assert.equal(wakes(1.05,1.6),3);
  assert.equal(wakes(1.25,1.6),3,'pausing between emissions also resets the anchor');
});

test('grout classification follows the published texture and repeat mode',()=>{
  const {floor,scene}=interior(THREE);
  const pixels=new Uint8Array(128*128*4).fill(220);
  for(let i=0;i<128;i++){
    pixels.fill(20,i*4,i*4+3);
    pixels.fill(20,i*512,i*512+3);
  }
  const tex=new THREE.DataTexture(pixels,128,128);
  tex.repeat.set(6,7);
  tex.wrapS=tex.wrapT=THREE.RepeatWrapping;
  tex.needsUpdate=true;
  floor.material.map=tex;
  const owner=createSurfaceLight({});
  const tiled=()=>{owner.update(scene.children,[]);return owner.tiled(floor);};
  assert.equal(tiled(),true);
  assert.equal(owner.tileGrid(floor),33);
  tex.wrapT=THREE.ClampToEdgeWrapping;
  assert.equal(tiled(),false);
  tex.needsUpdate=true;
  assert.equal(tiled(),false);
  tex.wrapT=THREE.RepeatWrapping;
  assert.equal(tiled(),false,'the sampler still clamps');
  tex.needsUpdate=true;
  assert.equal(tiled(),true);
  pixels.fill(220);
  assert.equal(tiled(),true);
  tex.needsUpdate=true;
  assert.equal(tiled(),false);
  for(let y=0;y<128;y++)for(let x=0;x<128;x+=16){
    const i=(128*y+x)*4;
    pixels.fill(70,i,i+3);
  }
  tex.needsUpdate=true;
  assert.equal(tiled(),false,'planks have seams on only one axis');
  for(let y=0;y<128;y+=32)pixels.fill(70,512*y,512*(y+1));
  assert.equal(tiled(),false,'the CPU map is ahead of the published one');
  tex.needsUpdate=true;
  assert.equal(tiled(),true);
  assert.equal(owner.tileGrid(floor),8+32*4);
  tex.repeat.set(1,1);
  assert.equal(tiled(),false);
  const uv=floor.geometry.attributes.uv;
  for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)*6,uv.getY(i)*7);
  uv.needsUpdate=true;
  assert.equal(tiled(),true,'baked repeats have the same joints as the texture transform');
});

test('thin grout survives reduction and distinct maps after the first four reach reflections',()=>{
  const pixels=new Uint8Array(1024*1024*4).fill(220);
  for(let y=0;y<1024;y++){
    if(y%128===0)pixels.fill(35,y*4096,(y+1)*4096);
    for(let i=y*4096;i<(y+1)*4096;i+=512)pixels.fill(35,i,i+3);
  }
  const sheet=new THREE.DataTexture(pixels,1024,1024);
  const panels=Array.from({length:9},(_,i)=>{
    const map=i>=7?sheet.clone():new THREE.DataTexture(new Uint8Array([25,25,25,255]),1,1);
    map.repeat.set(2,2);
    map.wrapS=map.wrapT=THREE.RepeatWrapping;
    map.needsUpdate=true;
    const mesh=new THREE.Mesh(new THREE.PlaneGeometry(),new THREE.MeshStandardMaterial({map}));
    mesh.position.x=i;
    mesh.updateMatrixWorld();
    return mesh;
  });
  const scene=new THREE.Scene();
  scene.add(...panels,panels[0].clone());
  const profile=roomCandidate(scene);
  assert.equal(profile.mapCount,9,'count shared maps once');
  const room=createSurfaceLight({},profile);
  const small=createSurfaceLight({},{glossy:profile.glossy});
  assert.equal(room.bytes-small.bytes,5*(128*128+16*16)*4);
  room.update(panels,[]);
  assert.equal(room.tileGrid(panels[7]),8+32*8);
  assert.equal(room.tileGrid(panels[8]),8+32*8);
  panels[8].material.map=new THREE.DataTexture(new Uint8Array([0,0,0,255]),1,1);
  room.update(panels,[]);
  assert.equal(room.tiled(panels[8]),false);
  assert.equal(room.tiled(panels[7]),true,'a ninth map must not alias the eighth');
});

test('box charts follow geometry and draw-range changes, not frustum membership',()=>{
  const {scene,floor,wall}=interior(THREE);
  const box=new THREE.Mesh(new THREE.BoxGeometry(),wall.material);
  scene.add(box);
  const bake=createSurfaceLight({});
  bake.update(scene.children,[]);
  assert.equal(bake.diagnostics.charts,8);
  assert.equal(bake.chart(box),2);
  box.geometry.setDrawRange(0,3);
  bake.update(scene.children,[]);
  assert.equal(bake.diagnostics.charts,2);
  assert.equal(bake.chart(floor),0);
  assert.equal(bake.chart(box),-1);
});

test('translated point-shadow materials receive bounded patches and drop them outside the light range',()=>{
  const {scene,floor,wall}=interior(THREE);
  floor.geometry=floor.geometry.toNonIndexed();
  const lighting=createSurfaceLight({});
  const bulb={position:[0,1,0],color:[1,1,1],intensity:12,decay:2,range:8};
  lighting.update(scene.children,[],null,bulb);
  assert.equal(lighting.diagnostics.pointPatches,2);
  assert.ok(lighting.patches[3]>0);
  assert.equal(lighting.diagnostics.probes,0);
  bulb.range=0.5;
  lighting.update(scene.children,[],null,bulb);
  assert.equal(lighting.patches,null);
  wall.material.transparent=true;
  wall.material.opacity=0;
  lighting.update(scene.children,[],null,bulb);
  assert.equal(lighting.diagnostics.charts,0);
});

if(process.env.F3D_SURFACE_GPU==='1')test('WebGPU chart sky converges against cosine integrals across split batches',async t=>{
  const {launchChromeWebGpuSession}=await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const chrome=await launchChromeWebGpuSession({requireHardware:true});
  const url=file=>'data:text/javascript;base64,'+readFileSync(new URL(file,import.meta.url)).toString('base64');
  try{
    const result=await chrome.runGpuScript(`async ({device})=>{
      const T=await import("${url('../../upstream/three.js/build/three.core.js')}");
      const {createSurfaceLight}=await import("${url('./gpu_surface_light.mjs')}");
      const {scene,floor,wall}= (${interior})(T);
      wall.geometry=new T.PlaneGeometry(2.4,2.4);
      wall.material.color.set(0);
      const white=new T.DataTexture(new Float32Array(8).fill(1),2,1,T.RGBAFormat,T.FloatType);
      white.mapping=T.EquirectangularReflectionMapping;white.needsUpdate=true;
      const fill=[{type:'ambient',intensity:Math.PI,color:[1,1,1]}],rot=new T.Matrix4();
      const owner=createSurfaceLight(device,{panorama:true});
      const b=owner.allocate(x=>x)[0].resource.buffer;
      const read=device.createBuffer({size:65536*48,usage:9});
      const resolved=device.createBuffer({size:65536*4,usage:132});
      const module=device.createShaderModule({code:owner.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> pixels:array<f32>;
        @compute @workgroup_size(64) fn chart(@builtin(global_invocation_id) id:vec3u){
          pixels[id.x]=room.radiance[id.x].r;
        }\`});
      const sample=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'chart'}});
      const group=device.createBindGroup({layout:sample.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:resolved}},{binding:12,resource:{buffer:b}}]});
      function copyChart(enc,n){
        const pass=enc.beginComputePass();
        pass.setPipeline(sample);pass.setBindGroup(0,group);pass.dispatchWorkgroups(n/64);pass.end();
        enc.copyBufferToBuffer(resolved,0,read,n*48,n*4);
      }
      // Reconstruct the ordinary 3x3 resolve from the raw paths, including
      // the clamped border at each edge of the first chart.
      function tent(data,w,h,i,channel=0){
        let value=0;
        for(let y=-1;y<=1;y++)for(let x=-1;x<=1;x++){
          const u=Math.min(w-1,Math.max(0,i%w+x)),v=Math.min(h-1,Math.max(0,Math.floor(i/w)+y));
          value+=data[12*(v*w+u)+channel]*(x?1:2)*(y?1:2)/16;
        }
        return value;
      }
      // Integral of cos(theta)^2 / (pi * distance^2) over a parallel
      // rectangle, with both lengths expressed in units of its height.
      function corner(x,y){
        const a=Math.sqrt(1+x*x),b=Math.sqrt(1+y*y);
        return (x/a*Math.atan(y/a)+y/b*Math.atan(x/b))/(2*Math.PI);
      }
      const errors=[],full=[];
      let scheduleError=0;
      for(const mode of ['floor','blocked','wall','split']){
        const up=mode!=='wall',blocked=mode==='blocked'||mode==='split';
        floor.rotation.x=up?-Math.PI/2:0;
        wall.rotation.x=up?Math.PI/2:0;
        wall.position.set(0,blocked?1.3:up?-1.3:0,up?0:-1.3);
        scene.updateMatrixWorld();scene.background=blocked?white:null;
        owner.setFramePressure(mode==='split');
        for(let j=0;j<(mode==='split'?15:8);j++){
          owner.update(scene.children,blocked?[]:fill,[0,1,2],null,0,null,scene,rot);
          const enc=device.createCommandEncoder();owner.encode(enc);
          const [w,h]=owner.chartSize(0),n=w*h,rays=owner.diagnostics.samples;
          const measure=rays===8||rays===64;
          if(measure)enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,n*48);
          if(measure && blocked)copyChart(enc,n);
          device.queue.submit([enc.finish()]);
          if(!measure)continue;
          const bytes=n*(blocked?52:48);
          await read.mapAsync(1,0,bytes);
          const data=new Float32Array(read.getMappedRange(0,bytes));
          let sum=0,square=0,smoothed=0,disagreement=0;
          for(let i=0;i<n;i++){
            const x=((i%w+.5)/w-.5)*6,z=((Math.floor(i/w)+.5)/h-.5)*6;
            const height=1.3-.0003; // account for the emitting ray's normal offset
            const a=(1.2-x)/height,b=(1.2-z)/height,c=(1.2+x)/height,d=(1.2+z)/height;
            const expected=blocked?1-corner(a,b)-corner(a,d)-corner(c,b)-corner(c,d)
              :.38+.62*(up?2/3:2/(3*Math.PI));
            const value=data[12*i],error=value-expected;
            sum+=error;square+=error*error;
            if(blocked){
              // The black blocker contributes no secondary radiance.
              const reference=tent(data,w,h,i);
              const pixel=data[n*12+i];
              disagreement=Math.max(disagreement,Math.abs(pixel-reference));
              smoothed+=(pixel-expected)**2;
            }
            if(mode==='blocked' && rays===64)full.push(value);
            if(mode==='split' && rays===64)scheduleError=Math.max(scheduleError,Math.abs(value-full[i]));
          }
          read.unmap();errors.push({mode,n,rays,bias:sum/n,rms:Math.sqrt(square/n),
            ...(blocked?{disagreement,filtered:Math.sqrt(smoothed/n)}:{})});
        }
      }
      // A small HDR source on a dim red sky. Integrate each bilinear
      // tent against the floor cosine and the uniform sphere separately.
      // Green contains only the source, so a missed or blocked ray is dark.
      const W=512,H=256,a=Math.PI/H,src=new Float32Array(W*H*4);
      const map=scene.background=new T.DataTexture(src,W,H,T.RGBAFormat,T.FloatType);
      map.mapping=T.EquirectangularReflectionMapping;
      floor.material.color.set(0);wall.position.y=0;
      const hdr=[],pairs=[];
      let expected,sphere,leak=0,replaced=0;
      function patch(size,col,base,firstRow=191){
        const hot=8192/(size*size);
        for(let i=0;i<src.length;i+=4){src[i]=base;src[i+1]=0;}
        expected=base;sphere=0;
        for(let y=0;y<size;y++)for(let x=0;x<size;x++){
          const row=firstRow+y,lat=a*(row+.5-H/2);
          const i=4*(W*row+(col+x)%W);
          src[i]=src[i+1]=hot;
          expected+=(hot-base)*Math.PI/(W*H)*Math.sin(2*lat)*(Math.sin(a)/a)**2;
          sphere+=hot*Math.PI/(2*W*H)*Math.cos(lat)*(Math.sin(a/2)/(a/2))**2;
        }
        map.needsUpdate=true;
      }
      full.length=0;
      for(const mode of [1,2,4,8,'split','turn','pair','rotatePair','coverPair','single','below','roof','replace']){
        const split=mode==='split',roof=mode==='roof'||mode==='coverPair',replace=mode==='replace';
        const pair=mode==='pair'||mode==='rotatePair'||mode==='coverPair';
        if(typeof mode==='number')patch(mode,mode===2?W-1:201,.125); // straddle the wrap seam
        else if(split)map.needsUpdate=true;
        if(mode==='turn')scene.backgroundRotation.y=1.93;
        if(mode==='pair'){
          // Equal color-channel power, different luminance. The second
          // peak was previously almost absent from a 64-ray bake.
          patch(1,310,0);
          src[4*(W*191+310)+1]=0;
          src[4*(W*191+77)+1]=8192;
        }
        if(mode==='rotatePair')scene.backgroundRotation.y=-1.05;
        if(mode==='single')patch(1,77,.125);
        if(mode==='below'){
          // The brightest patch is broad, red and below the floor.
          // The smaller one keeps its own fitted density when promoted.
          for(let y=60;y<68;y++)for(let x=300;x<308;x++)src[4*(W*y+x)]=4096;
          map.needsUpdate=true;
        }
        if(replace)scene.background=white;
        wall.position.y=roof?1.3:0;wall.scale.setScalar(roof?5:1);
        scene.updateMatrixWorld();owner.setFramePressure(split);
        for(let j=0;j<(split?15:roof||replace?1:8);j++){
          owner.update(scene.children,[],[0,1,2],null,0,null,scene,rot);
          const enc=device.createCommandEncoder();owner.encode(enc);
          const [w,h]=owner.chartSize(0),n=w*h,{samples:rays,texels,probes}=owner.diagnostics;
          const bytes=(texels+probes)*48,measure=rays===8||rays===64;
          if(measure)enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,bytes);
          device.queue.submit([enc.finish()]);
          if(!measure)continue;
          await read.mapAsync(1,0,bytes);
          const data=new Float32Array(read.getMappedRange(0,bytes));
          let sum=0,square=0,probeSum=0,probeSquare=0,count=0,missed=0;
          let greenSum=0,greenSquare=0,dark=0;
          for(let i=0;i<n;i++){
            const value=data[12*i],error=value-expected;
            sum+=error;square+=error*error;
            if(mode===8 && rays===64)full.push(value);
            if(split && rays===64)scheduleError=Math.max(scheduleError,Math.abs(value-full[i]));
            if(roof)leak=Math.max(leak,data[12*i+1]);
            if(pair){
              const green=data[12*i+1],delta=green-expected;
              greenSum+=delta;greenSquare+=delta*delta;
              if(value===0 || green===0)dark++;
              if(roof)leak=Math.max(leak,value);
            }
            if(replace)replaced=Math.max(replaced,Math.abs(value-1));
          }
          for(let i=0;i<probes;i++){
            if(Math.floor(i/12)%8<4)continue; // above the coplanar black surfaces
            const light=data[12*(texels+i)+1],error=light-sphere;
            if(light===0)missed++;
            probeSum+=error;probeSquare+=error*error;count++;
          }
          read.unmap();
          const stats={mode,rays,n,bias:sum/n,rms:Math.sqrt(square/n),count,missed,
            probeBias:probeSum/count,probeRms:Math.sqrt(probeSquare/count)};
          if(pair)pairs.push({...stats,greenBias:greenSum/n,greenRms:Math.sqrt(greenSquare/n),dark});
          else hdr.push(stats);
        }
      }
      // A black awning covers half the floor. Aim a one-texel sun along
      // the cut so that the two transition rows straddle a tile boundary.
      const shadow=[];
      scene.background=map;scene.backgroundRotation.y=0;
      patch(1,383,0);
      wall.scale.setScalar(5);wall.position.set(-6,1.3,0);
      scene.updateMatrixWorld();
      for(let j=0;j<8;j++){
        owner.update(scene.children,[],[0,1,2],null,0,null,scene,rot);
        const enc=device.createCommandEncoder();owner.encode(enc);
        const [w,h]=owner.chartSize(0),n=w*h,rays=owner.diagnostics.samples;
        const measure=rays===8||rays===64;
        if(measure){enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,n*48);copyChart(enc,n);}
        device.queue.submit([enc.finish()]);
        if(!measure)continue;
        await read.mapAsync(1,0,n*52);
        const data=new Float32Array(read.getMappedRange(0,n*52));
        let dark=0,edge=0,square=0,filtered=0,delta=0;
        for(let i=0;i<n;i++){
          const row=Math.floor(i/w)-h/2,reference=tent(data,w,h,i),value=data[12*n+i];
          if(row<-1 && reference===0 && value===0)dark++;
          if(row>=-1 && row<=1)edge=Math.max(edge,Math.abs(value-reference));
          if(row>=4){square+=(reference-expected)**2;filtered+=(value-expected)**2;}
          delta=Math.max(delta,Math.abs(value-reference));
        }
        shadow.push({w,h,rays,dark,edge,delta,ratio:Math.sqrt(filtered/square)});
        read.unmap();
      }
      wall.scale.setScalar(1);
      // A single chart row in shade, then the inverse. Opposite edges
      // have almost zero net gradient. Check the full cross section.
      const strips=[];
      for(const slit of [false,true]){
        patch(1,383,slit?0:.0125);
        const panels=[floor];
        for(const dx of slit?[-3.03,3.03]:[0]){
          const bar=new T.Mesh(new T.PlaneGeometry(slit?6:.06,12),wall.material);
          // Half a texel plus the sun's horizontal shift at this height.
          bar.position.set(1/32+.0031+dx,.5,0);bar.rotation.x=Math.PI/2;
          bar.updateMatrixWorld();panels.push(bar);
        }
        owner.update(panels,[],[0,1,2],null,0,null,scene,rot);
        const enc=device.createCommandEncoder();owner.encode(enc);
        const [w,h]=owner.chartSize(0),n=w*h;
        enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,n*48);copyChart(enc,n);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(1,0,n*52);
        const data=new Float32Array(read.getMappedRange(0,n*52));
        const profile=[];
        for(let y=h/2-4;y<=h/2+4;y++){
          let ordinary=0,filtered=0;
          for(let i=y*w;i<(y+1)*w;i++){ordinary+=tent(data,w,h,i);filtered+=data[12*n+i];}
          profile.push([ordinary/w,filtered/w]);
        }
        strips.push({slit,w,h,rays:owner.diagnostics.samples,profile});read.unmap();
      }
      // A black vertical wall receives one bounce from the grey floor.
      // The patch lies entirely in front of the wall, so every point of
      // the floor receives the same irradiance until the roof covers it.
      const bounce=[],indirect=[],objects=[wall,floor];
      wall.geometry=new T.PlaneGeometry(6,3);
      wall.position.set(0,1.5,-3);wall.rotation.x=0;
      floor.material.color.setRGB(.75,.75,.75);
      full.length=0;
      for(const mode of [1,2,4,8,'split','dawn','broad','roof']){
        const split=mode==='split',roof=mode==='roof',broad=mode==='broad';
        if(broad){
          for(let j=0;j<W*H;j++)src[4*j]=src[4*j+1]=Number(j%W>=W/2);
          expected=.5;map.needsUpdate=true;
        }else if(mode==='dawn'){
          // All four tents are above the horizon but the cap reaches
          // below it. The wall still needs well-sampled reflected light.
          patch(2,310,0,H/2+1);
        }else if(split)map.needsUpdate=true;
        else patch(roof?1:mode,310,0);
        if(roof){
          const shade=new T.Mesh(new T.PlaneGeometry(20,20),wall.material);
          shade.rotation.x=Math.PI/2;shade.position.y=3.5;
          scene.add(shade);objects.push(shade);
        }
        scene.updateMatrixWorld();owner.setFramePressure(split);
        for(let j=0;j<(split?15:broad?16:8);j++){
          owner.update(objects,[],[0,1,2],null,0,null,scene,rot);
          const enc=device.createCommandEncoder();owner.encode(enc);
          const [w,h]=owner.chartSize(0),n=w*h,rays=owner.diagnostics.samples;
          const measure=rays===8||rays===64||rays===128;
          if(measure)enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,n*48);
          if(measure && broad)copyChart(enc,n);
          device.queue.submit([enc.finish()]);
          if(!measure)continue;
          const bytes=n*(broad?52:48);
          await read.mapAsync(1,0,bytes);
          const data=new Float32Array(read.getMappedRange(0,bytes));
          let sum=0,square=0,ordinary=0,filtered=0,delta=0;
          for(let i=0;i<n;i++){
            // Integrate y*z/(pi*r^4) over the perpendicular rectangle.
            const x=((Math.floor(i/w)+.5)/h-.5)*6,y=3*(1-(i%w+.5)/w);
            const r=Math.hypot(y,6-.0003),span=z=>Math.atan((3-x)/z)+Math.atan((3+x)/z);
            const reference=roof?0:.75*expected*(span(y)-y/r*span(r))/(2*Math.PI);
            const value=data[12*i+4],error=value-reference;
            sum+=error;square+=error*error;
            if(broad){
              // No bright cap. Direct light still has the 3x3 footprint,
              // so isolate the reflected term and compare with the integral.
              const prior=tent(data,w,h,i,4),pixel=data[12*n+i]-tent(data,w,h,i);
              ordinary+=(prior-reference)**2;filtered+=(pixel-reference)**2;
              delta=Math.max(delta,Math.abs(pixel-prior));
            }
            if(mode===8 && rays===64)full.push(value);
            if(split && rays===64)scheduleError=Math.max(scheduleError,Math.abs(value-full[i]));
          }
          read.unmap();
          if(broad)indirect.push({rays,delta,ratio:Math.sqrt(filtered/ordinary)});
          if(rays<=64)bounce.push({mode,rays,n,bias:sum/n,rms:Math.sqrt(square/n),expected});
        }
      }
      // At cell 28220 the first bounce of ray 58 maps very close to the
      // horizon. On Metal the division can round the radial sample above
      // one. A single NaN would also poison the next lighting reset.
      const ceiling=objects[2];
      ceiling.geometry=floor.geometry;ceiling.position.y=3.2;
      wall.geometry=new T.PlaneGeometry(6,3.2);wall.position.y=1.6;
      floor.material.color.set(0xbeb8af);ceiling.material=wall.material=floor.material;
      scene.updateMatrixWorld();
      src.fill(9/256);
      const hot=4*(139*W+310);
      src.fill(8192,hot,hot+3);map.needsUpdate=true;
      for(let i=0;i<8;i++){
        owner.update([floor,ceiling,wall],[],[0,1,2],null,0,null,scene,rot);
        const enc=device.createCommandEncoder();owner.encode(enc);
        if(i===7)enc.copyBufferToBuffer(b,(32+32*32)*4,read,0,owner.diagnostics.texels*48);
        device.queue.submit([enc.finish()]);
      }
      const bytes=owner.diagnostics.texels*48;
      await read.mapAsync(1,0,bytes);
      const cells=new Float32Array(read.getMappedRange(0,bytes));
      const finite=cells.every(Number.isFinite) && cells[28220*12+4]>0 && owner.diagnostics.samples===64;
      read.unmap();read.destroy();resolved.destroy();b.destroy();
      return {errors,scheduleError,hdr,pairs,bounce,shadow,strips,indirect,leak,replaced,finite};
    }`);
    assert.ok(result.ok,JSON.stringify(result));
    const {errors,scheduleError,hdr,pairs,bounce,shadow,strips,indirect,leak,replaced}=result.result;
    t.diagnostic(JSON.stringify({adapter:chrome.adapterInfo,...result.result}));
    assert.ok(result.result.finite,'grazing bounce leaves finite chart values');
    assert.deepEqual(errors.map(e=>e.rays),[8,64,8,64,8,64,8,64]);
    const limits={floor:[.015,.002],wall:[.035,.004],blocked:[.09,.025],split:[.09,.025]};
    for(const {n,rays,mode,bias,rms,disagreement,filtered} of errors){
      assert.equal(n,192**2);
      assert.ok(Math.abs(bias)<.001 && rms<limits[mode][Number(rays===64)],JSON.stringify({mode,rays,bias,rms}));
      if(mode==='blocked'||mode==='split'){
        assert.ok(disagreement<1e-6 && filtered<.5*rms,JSON.stringify({mode,rays,rms,filtered,disagreement}));
      }
    }
    assert.ok(scheduleError<1e-6);
    assert.deepEqual(hdr.map(e=>[e.mode,e.rays]),[1,2,4,8,'split','turn','single','below'].flatMap(m=>[[m,8],[m,64]])
      .concat([['roof',8],['replace',8]]));
    for(const e of hdr.slice(0,-2)){
      assert.equal(e.n,192**2);
      assert.equal(e.count,576);
      assert.ok(Math.abs(e.bias)<.003 && e.rms<(e.rays===8?.20:.035),JSON.stringify(e));
      assert.ok(Math.abs(e.probeBias)<.003 && e.probeRms<(e.rays===8?.07:.012),JSON.stringify(e));
      if([1,2,'single','below'].includes(e.mode))assert.ok(e.rms<(e.rays===8?.082:.0065),JSON.stringify(e));
      if(e.rays===64)assert.equal(e.missed,0,JSON.stringify(e));
    }
    assert.equal(leak,0);
    assert.equal(replaced,0);
    assert.deepEqual(shadow.map(s=>s.rays),[8,64]);
    for(const s of shadow){
      assert.equal(s.dark,s.w*(s.h/2-1));
      assert.ok(s.edge<.002,JSON.stringify(s));
      assert.ok(s.rays===8?s.ratio<.6:s.delta<1e-6,JSON.stringify(s));
    }
    assert.deepEqual(strips.map(s=>[s.slit,s.w,s.h,s.rays]),[[false,96,96,8],[true,96,96,8]]);
    for(const {slit,profile} of strips){
      const contrast=profile[4][0]-profile[0][0];
      assert.ok((slit?contrast:-contrast)>.08);
      for(const [ordinary,filtered] of profile)assert.ok(Math.abs(filtered-ordinary)<.006,JSON.stringify(profile));
    }
    assert.deepEqual(indirect.map(s=>s.rays),[8,64,128]);
    for(const e of indirect)assert.ok(e.rays===128?e.delta<1e-6:e.ratio<.85,JSON.stringify(e));
    assert.deepEqual(pairs.map(e=>[e.mode,e.rays]),[['pair',8],['pair',64],['rotatePair',8],['rotatePair',64],['coverPair',8]]);
    for(const e of pairs.slice(0,-1)){
      assert.equal(e.n,192**2);
      assert.ok(Math.max(Math.abs(e.bias),Math.abs(e.greenBias))<.004,JSON.stringify(e));
      assert.ok(Math.max(e.rms,e.greenRms)<(e.rays===8?.16:.024),JSON.stringify(e));
      assert.equal(e.count,576);
      assert.ok(Math.abs(e.probeBias)<.004 && e.probeRms<(e.rays===8?.08:.015),JSON.stringify(e));
      if(e.rays===64){assert.equal(e.dark,0);assert.equal(e.missed,0);}
    }
    assert.deepEqual(bounce.map(e=>[e.mode,e.rays]),[1,2,4,8,'split','dawn','broad','roof'].flatMap(m=>[[m,8],[m,64]]));
    for(const e of bounce){
      if(e.mode==='roof'){
        assert.ok(e.n>0);assert.equal(e.rms,0);
      }else{
        assert.equal(e.n,96*192);
        assert.ok(Math.abs(e.bias)<.002 && e.rms<(e.rays===8?.10:.04),JSON.stringify(e));
        // A single concentrated patch reaches the whole floor. The
        // former fixed one-in-four proposal misses these error bounds.
        if(e.mode===1 || e.mode===2)assert.ok(e.rms<(e.rays===8?.056:.021),JSON.stringify(e));
        if(e.mode==='dawn'){
          assert.ok(Math.abs(e.bias)<e.expected*.01 && e.rms<e.expected*(e.rays===8?.5:.2),JSON.stringify(e));
        }
      }
    }
  }finally{await chrome.close();}
});

if(process.env.F3D_SURFACE_GPU==='1')test('WebGPU mapped panels agree across floor, probe, shadow and reflected hits',async t=>{
  const {launchChromeWebGpuSession}=await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const chrome=await launchChromeWebGpuSession({requireHardware:true});
  const url=file=>'data:text/javascript;base64,'+readFileSync(new URL(file,import.meta.url)).toString('base64');
  try{
    const result=await chrome.runGpuScript(`async ({device})=>{
      const T=await import("${url('../../upstream/three.js/build/three.core.js')}");
      const {createSurfaceLight,roomCandidate}=await import("${url('./gpu_surface_light.mjs')}");
      const {floor,scene,wall}= (${interior})(T);
      scene.remove(wall);floor.material.roughness=1;
      const mask=new T.DataTexture(new Uint8Array(8),2,1);
      mask.colorSpace=T.SRGBColorSpace;mask.channel=1;mask.needsUpdate=true;
      const mat=new T.MeshStandardMaterial({color:0,emissive:0xffffff,emissiveIntensity:16,emissiveMap:mask});
      const panel=new T.Mesh(new T.PlaneGeometry(2,2),mat);
      const uv=panel.geometry.attributes.uv;
      panel.geometry.setAttribute('uv1',uv.clone());
      mat.map=new T.DataTexture(new Uint8Array([0,255,0,255]),1,1);
      mat.map.needsUpdate=true;
      panel.rotation.x=Math.PI/2;panel.position.y=3;
      scene.add(panel);scene.updateMatrixWorld();
      const owner=createSurfaceLight(device,roomCandidate(scene));
      const entry=owner.allocate(x=>x)[0];
      const output=device.createBuffer({size:112,usage:132});
      const read=device.createBuffer({size:112,usage:9});
      const module=device.createShaderModule({code:owner.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> out:array<vec4f,7>;
        @compute @workgroup_size(1) fn sample_light(){
          let c=room.charts[0];
          let i=chart_index(c,c.xy/2u);
          out[0]=vec4f(cached_light(i),room.cells[i].bounce.r);
          let k=probe_index(vec3f(5,4,5));
          // Uniform color edits can reuse the paths at a new gain.
          out[1]=vec4f(axis_sample(k,2u,1),room.lobes[6u*k+2u].w);
          let d=vec3f(0,1,0);
          for(var j=0u;j<2u;j++){
            let x=vec3f(f32(j)-0.5,1,0);
            out[2u+j]=vec4f(reflected_light(x,d,room_hit(x,d,10),0,vec2f(0)),1);
          }
          out[4]=trace_panels(vec3f(-1,1,0),d,10,0.04,0).light;
          let center=vec3f(0,1,0);
          out[5]=vec4f(reflected_light(center,d,room_hit(center,d,10),0,vec2f(0)),f32(room.charts[1].w));
          out[6]=vec4f(panel_emission(1u,room.panels[1],vec2f(0),false,vec2f(.25),vec3f(1)),1);
        }\`});
      const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'sample_light'}});
      const bind=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[entry,{binding:0,resource:{buffer:output}}]});
      async function sample(frames=1,lights=[]){
        for(let j=0;j<frames;j++){
          owner.update(scene.children,lights);
          const enc=device.createCommandEncoder();owner.encode(enc);
          if(j===frames-1){
            const pass=enc.beginComputePass();pass.setPipeline(pipe);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(1);pass.end();
            enc.copyBufferToBuffer(output,0,read,0,output.size);
          }
          device.queue.submit([enc.finish()]);
        }
        await read.mapAsync(1);
        const data=Array.from(new Float32Array(read.getMappedRange()));read.unmap();
        return data;
      }
      const dark=[{type:'ambient',intensity:1,color:[0,0,0]}];
      const black=await sample(8,dark);
      mask.image.data.fill(255);mask.addUpdateRange(0,4);mask.needsUpdate=true;
      const half=await sample(1,dark);
      const outstanding=mask.updateRanges.length;
      mask.clearUpdateRanges();mask.needsUpdate=true;
      const white=await sample(8,dark);
      mat.emissiveMap=null;
      const plain=await sample(8,dark);
      mat.emissiveMap=mask;
      mask.image.data.set([255,0,0,0,0,0,128,255]);mask.needsUpdate=true;
      const hard=await sample();
      mask.magFilter=T.LinearFilter;mask.needsUpdate=true;
      const split=await sample();
      mask.repeat.x=0;mask.offset.x=.5;
      const midpoint=await sample();
      mask.repeat.x=1;
      mask.offset.x=.125;
      const quarter=await sample();
      mask.magFilter=T.NearestFilter;mask.wrapS=T.RepeatWrapping;mask.colorSpace=T.NoColorSpace;
      const pending=await sample();
      mask.wrapS=T.ClampToEdgeWrapping;mask.colorSpace=T.SRGBColorSpace;mask.needsUpdate=true;
      const nearest=await sample();
      mask.magFilter=T.LinearFilter;
      mask.wrapS=T.RepeatWrapping;mask.offset.x=.5;mask.needsUpdate=true;
      const seam=await sample();
      mask.wrapS=T.ClampToEdgeWrapping;mask.needsUpdate=true;
      mask.repeat.x=-1;mask.offset.x=1;
      const flipped=await sample();
      mask.repeat.x=1;mask.offset.x=0;
      const stop=new T.Mesh(new T.PlaneGeometry(1,2),new T.MeshStandardMaterial({color:0}));
      stop.rotation.x=Math.PI/2;stop.position.set(-.5,1.5,0);scene.add(stop);scene.updateMatrixWorld();
      const gradient=await sample();
      mask.magFilter=T.NearestFilter;mask.needsUpdate=true;
      const shaded=await sample();
      mask.offset.x=.25;const left=await sample();
      mask.offset.x=-.25;const right=await sample();
      mask.offset.x=0;mask.magFilter=T.LinearFilter;mask.needsUpdate=true;
      scene.remove(stop);
      mat.side=T.BackSide;const back=await sample();
      mat.side=T.DoubleSide;const both=await sample();
      const stripes=new T.DataTexture(new Uint8Array(4*128),128,1);
      for(let i=0;i<128;i+=2)stripes.image.data[4*i]=255;
      stripes.wrapS=T.RepeatWrapping;stripes.repeat.x=2;stripes.needsUpdate=true;
      mat.emissiveMap=stripes;
      const repeated=await sample();
      stripes.offset.x=1/128;
      const shifted=await sample();
      const fine=[];
      for(const [w,h] of [[1024,1],[1,2048],[1024,1024]]){
        const pixels=new Uint8Array(4*w*h);
        for(let y=0;y<h;y++)for(let x=0;x<w;x++)pixels[4*(y*w+x)+((x+y)&1)]=255;
        const texture=mat.emissiveMap=new T.DataTexture(pixels,w,h);
        texture.colorSpace=T.SRGBColorSpace;texture.needsUpdate=true;
        fine.push(await sample());
      }
      const fractional=[];
      for(const [w,h,hdr] of [[192,1],[1,320],[448,192],[192,320,true]]){
        const dx=w===1?1:w/64,dy=h===1?1:h/64;
        const pixels=hdr?new Float32Array(w*h*4):new Uint8Array(w*h*4);
        for(let y=dy>>1;y<h;y+=dy)for(let x=dx>>1;x<w;x+=dx)pixels[4*(w*y+x)]=hdr?dx*dy:255;
        const texture=mat.emissiveMap=new T.DataTexture(pixels,w,h,T.RGBAFormat,hdr?T.FloatType:T.UnsignedByteType);
        if(!hdr)texture.colorSpace=T.SRGBColorSpace;
        texture.needsUpdate=true;
        fractional.push(await sample());
      }
      mat.emissiveIntensity=2;
      const data=Float32Array.of(8,0,0,0,0,0,2,1);
      const hdr=mat.emissiveMap=new T.DataTexture(data,2,1,T.RGBAFormat,T.FloatType);
      hdr.needsUpdate=true;
      const bright=await sample();
      data[0]=0;data[6]=32;hdr.addUpdateRange(0,4);hdr.needsUpdate=true;
      const partial=await sample();
      hdr.clearUpdateRanges();hdr.needsUpdate=true;
      const full=await sample();
      const subview=Uint16Array.of(0x7c00,0x4800,0,0,0,0,0,0x4000,0x3c00,0x7c00).subarray(1,9);
      const fp16=mat.emissiveMap=new T.DataTexture(subview,2,1,T.RGBAFormat,T.HalfFloatType);
      fp16.needsUpdate=true;
      const halfFloat=await sample();
      subview[0]=0x7c00;fp16.needsUpdate=true;
      const invalid=await sample(1,dark);
      subview.fill(0x4800);fp16.needsUpdate=true;
      const restored=await sample(1,dark);
      const basic=panel.material=new T.MeshBasicMaterial({color:new T.Color(16,16,16),map:mask});
      const card=await sample();
      basic.side=T.BackSide;
      const reversed=await sample();
      basic.side=T.DoubleSide;
      basic.color.setRGB(1,1,1);
      basic.map=hdr;
      data.set([16,0,0,0,0,0,4,1]);hdr.needsUpdate=true;
      const display=await sample();
      basic.map=null;
      basic.color.setRGB(300,300,300);
      panel.scale.set(.08,.08,1);panel.updateMatrixWorld();
      const tiny=await sample();
      const accumulated=await sample(7,dark);
      basic.map=mask;
      mask.image.data.fill(0);mask.needsUpdate=true;
      const off=await sample(1,dark);
      entry.resource.buffer.destroy();read.destroy();output.destroy();
      return {card,reversed,display,tiny,accumulated,off,black,half,outstanding,white,plain,hard,split,midpoint,quarter,pending,nearest,seam,flipped,
        gradient,shaded,left,right,back,both,repeated,shifted,fine,fractional,bright,partial,full,halfFloat,invalid,restored};
    }`);
    assert.ok(result.ok,JSON.stringify(result));
    const {black,white,plain,split,flipped,shaded,back,both}=result.result;
    t.diagnostic(JSON.stringify({adapter:chrome.adapterInfo,black:black[0],white:white[0],plain:plain[0],split,shaded}));
    assert.deepEqual(black.slice(0,7),[0,0,0,0,0,0,0]);
    assert.equal(result.result.outstanding,1,'room lighting does not acknowledge a camera upload');
    assert.deepEqual(result.result.half.slice(8,11),[16,16,16]);
    assert.deepEqual(result.result.half.slice(12,15),[0,0,0]);
    const {hard,midpoint,gradient,left,right}=result.result;
    assert.ok(Math.abs(result.result.half[0]-hard[0])<1e-5);
    assert.ok(white[0]>1.9 && white[4]>0);
    assert.deepEqual(white.slice(0,7),plain.slice(0,7));
    assert.ok(plain[7]>white[7],'the probe retains its accumulated path weight across an equivalent white mask');
    assert.deepEqual(white.slice(8),plain.slice(8));
    const blue=((128/255+.055)/1.055)**2.4;
    for(const i of [0,4,8]){
      assert.ok(Math.abs(midpoint[i]-.5*white[i])<1e-5 && Math.abs(midpoint[i+2]-.5*blue*white[i+2])<1e-5,
        'a constant midpoint UV mixes both colors on the floor, probe and reflected image');
    }
    assert.equal(split[3],0,'no second contribution on a direct ray hit');
    assert.ok(Math.abs(split[0]+split[2]/blue-white[0])<1e-5 && split[1]===0);
    assert.ok(Math.abs(split[4]+split[6]/blue-white[4])<1e-5 && split[5]===0);
    assert.deepEqual(split.slice(8,11),[16,0,0],'emissiveMap alpha does not attenuate radiance');
    assert.ok(Math.abs(split[14]-16*blue)<1e-5 && split[12]===0);
    const {quarter,nearest}=result.result;
    assert.deepEqual(result.result.pending.slice(8),quarter.slice(8),'WebGL keeps its published sampler until needsUpdate');
    assert.ok(Math.abs(quarter[8]-12)<1e-5 && Math.abs(quarter[10]-4*blue)<1e-5,
      'linear interpolation spans the two original pixel centers');
    assert.deepEqual(nearest.slice(8,11),[16,0,0]);
    for(const hit of [split,result.result.seam]){
      assert.ok(Math.abs(hit[20]-8)<1e-5 && Math.abs(hit[22]-8*blue)<1e-5,
        'blend adjacent emission in linear light, including at a repeated edge');
    }
    assert.ok(split[16]>15 && split[18]===0 && Math.abs(split[19]-.5)<.001);
    assert.deepEqual(flipped.slice(8,12),split.slice(12,16));
    assert.ok(Math.abs(flipped[2]/blue-split[0])<1e-5);
    assert.ok(shaded[0]<.03*hard[0] && shaded[2]>.95*hard[2]);
    // Integrating a clamped two-pixel gradient over four equal regions
    // gives red weights [1,.75,.25,0]. Reconstruct them from three
    // sharp masks while keeping the same geometric shadow.
    for(const k of [0,2])assert.ok(Math.abs(gradient[k]-(left[k]+2*shaded[k]+right[k])/4)<1e-5);
    assert.deepEqual(back.slice(0,7),[0,0,0,0,0,0,0]);
    assert.equal(back[8],0);
    assert.deepEqual(both.slice(0,7),split.slice(0,7));
    for(const stripe of [result.result.repeated,result.result.shifted]){
      assert.ok(Math.abs(2*stripe[0]-white[0])<1e-5,'repeated one-texel stripes preserve mean power');
      assert.ok(Math.abs(2*stripe[4]-white[4])<1e-5);
      assert.equal(stripe[23],2,'identical patch means use the analytic area integral');
    }
    assert.equal(result.result.repeated[8],16);
    assert.equal(result.result.shifted[8],0,'the reflected image retains the stripe pattern');
    for(const light of result.result.fine){
      for(const k of [0,1,4,5,8,9]){
        assert.ok(Math.abs(light[k]/white[k]-.5)<.004,'equal stripe energy in linear light');
      }
    }
    const powers=[1/3,1/5,1/21,1];
    for(const [j,expected] of powers.entries())for(const k of [0,4,8,12,24]){
      const actual=result.result.fractional[j][k]/white[k];
      assert.ok(Math.abs(actual-expected)<.002,JSON.stringify({j,k,actual,expected}));
    }
    const {bright,partial,full,halfFloat,invalid,restored}=result.result;
    assert.deepEqual(halfFloat,bright,'the actual half-float subview agrees with linear float pixels');
    for(const k of [0,4]){
      assert.ok(Math.abs(bright[k]-hard[k])<1e-5 && Math.abs(bright[k]+4*bright[k+2]-white[k])<1e-5);
      assert.equal(partial[k],0);
      assert.equal(partial[k+2],bright[k+2]);
      assert.equal(full[k+2],16*partial[k+2]);
    }
    assert.deepEqual(bright.slice(8,15),[16,0,0,1,0,0,4]);
    assert.deepEqual(partial.slice(8,15),[0,0,0,1,0,0,4]);
    assert.equal(full[14],64);
    assert.deepEqual(bright.slice(24),[8,0,2,1],'filter HDR radiance at the wide reflection level');
    assert.deepEqual(partial.slice(24),[0,0,2,1]);
    assert.deepEqual(full.slice(24),[0,0,32,1]);
    assert.deepEqual(invalid.slice(0,7),black.slice(0,7));
    assert.deepEqual(restored.slice(0,7),white.slice(0,7));
    const {card,reversed,display,tiny,accumulated,off}=result.result;
    assert.deepEqual(card,split,'the same mask lights the floor, probe and reflected image');
    assert.deepEqual(reversed.slice(0,7),black.slice(0,7));
    assert.deepEqual(display,bright,'linear HDR display texels supply the same radiance');
    assert.deepEqual(off.slice(0,7),black.slice(0,7));
    // Parallel rectangle form factor at the center chart texel. Its
    // center is half a texel from both axes, offset above the floor.
    const z=3-6*5e-5;
    function primitive(x,y){
      const a=Math.hypot(x,z),b=Math.hypot(y,z);
      return (x/a*Math.atan(y/a)+y/b*Math.atan(x/b))/(2*Math.PI);
    }
    const lo=3/192-.08,hi=3/192+.08;
    const expected=300*(primitive(hi,hi)-2*primitive(lo,hi)+primitive(lo,lo));
    for(const light of [tiny,accumulated]){
      assert.ok(Math.abs(light[0]-expected)<1e-5);
      assert.equal(light[3],0,'a coincident path hit cannot add another copy');
    }
  }finally{await chrome.close();}
});

if(process.env.F3D_SURFACE_GPU==='1')test('WebGPU lamp gain keeps panel energy in charts and probes during and after convergence',async t=>{
  const {launchChromeWebGpuSession}=await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const chrome=await launchChromeWebGpuSession({requireHardware:true});
  const url=file=>'data:text/javascript;base64,'+readFileSync(new URL(file,import.meta.url)).toString('base64');
  try{
    const result=await chrome.runGpuScript(`async ({device})=>{
      const T=await import("${url('../../upstream/three.js/build/three.core.js')}");
      const {createSurfaceLight}=await import("${url('./gpu_surface_light.mjs')}");
      const {scene}=(${interior})(T);
      const panel=new T.Mesh(new T.PlaneGeometry(2,1),new T.MeshStandardMaterial({color:0,emissive:0x0000ff,emissiveIntensity:4}));
      panel.rotation.x=Math.PI/2;panel.position.y=3.8;scene.add(panel);scene.updateMatrixWorld();
      const lamp={type:'spot',position:[0,1.5,-1.5],direction:[0,0,-1],color:[1,0,0],intensity:40,outerConeAngle:.45};
      const owner=createSurfaceLight(device,{mixedDaylight:true,filteredProbes:true});
      const resources=[];
      const entries=owner.allocate(x=>{resources.push(x);return x;});
      const module=device.createShaderModule({code:owner.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> out:array<vec4f,3>;
        @group(0) @binding(15) var<storage,read_write> sweep:array<f32>;
        @compute @workgroup_size(64) fn angles(@builtin(global_invocation_id) gid:vec3u){
          let i=gid.x;
          if(i>=17388u){return;}
          let broad=i>=9828u;
          let j=select(i,i-9828u,broad);
          let tilt=radians(f32(j%21u)*2.0-20.0);
          let az=radians(f32(j/21u%36u)*10.0);
          let inc=radians(f32(j/756u)*5.0);
          let axis=vec3f(cos(az)*sin(inc),sin(az)*sin(inc),cos(inc))*select(1.0,cos(radians(45.0)),broad);
          let packed=f32(pack4x8snorm(vec4f(axis,0)));
          let n=vec3f(sin(tilt),0,cos(tilt));
          sweep[i]=1.0+lamp_tilt(vec4f(1,0,0,packed),n,vec3f(0,0,1),1).r;
        }
        @compute @workgroup_size(24) fn compare(@builtin(local_invocation_index) j:u32){
          let edge=j/6u;
          let i=probe_index(select(vec3f(0),probe_size-2.0,edge>=2u));
          let f=select(vec3f(.31,.62,.45),vec3f(f32(edge/2u)),edge%2u==0u);
          var n=vec3f(0);
          n[j%3u]=select(1.0,-1.0,j%2u!=0u);
          let dirs=select(vec3u(0,2,4),vec3u(1,3,5),n<vec3f(0));
          let normal=normalize(n+vec3f(.5));
          let axis=probe_corners(i,f,dirs,n*n);
          let gloss=probe_corners(i,f,dirs,normal*normal);
          sweep[j]=length(axis-probe_diffuse(i,f,n))/max(1.0,length(axis));
          sweep[j+24u]=length(gloss-probe_reflection(i,f,normal))/max(1.0,length(gloss));
          sweep[j+48u]=filtered_axis(i,f,dirs[j%3u]).a;
          sweep[j+72u]=length(axis);
        }
        @compute @workgroup_size(24) fn horizon(@builtin(local_invocation_index) j:u32){
          if(room.sunlight.b>0.0){
            let k=probe_index(vec3f(f32(j%12u),probe_size.y-1.0,f32(j/12u)));
            sweep[j]=axis_sample(k,2u,1.0).b;
            sweep[j+24u]=room.gridMin.w+f32(k);
            var minimum=1e8;
            var imbalance=0.0;
            for(var axis=j;axis<ROOM_LOBES;axis+=24u){
              let weight=room.lobes[axis].w;
              minimum=min(minimum,weight);
              imbalance=max(imbalance,abs(weight-room.lobes[axis^1u].w));
            }
            sweep[j+48u]=minimum;
            sweep[j+72u]=imbalance;
            return;
          }
          if(j==0u){
            let c=room.charts[0];
            let i=chart_index(c,c.xy/2u);
            out[0]=room.panelFlux[i];
            var both=0.0;
            var missing=0.0;
            for(var k=0u;k<ROOM_LOBES;k+=6u){
              both=max(both,min(room.panelAxes[k+2u].r,room.panelAxes[k+3u].r));
              // Indirect light is nonnegative. Even the first batch of
              // rays must return at least the analytical panel contribution.
              for(var a=0u;a<6u;a++){
                missing=max(missing,room.panelAxes[k+a].r-axis_sample(k/6u,a,1.0).r);
              }
            }
            let q=floor(probe_coord(vec3f(0,0.24,0)));
            let slot=6u*probe_index(q);
            out[0]=vec4f(out[0].r,probe_position(q));
            out[1]=vec4f(both,room.panelAxes[slot+2u].r,room.panelAxes[slot+3u].r,missing);
          }
          let k=probe_index(probe_coord(vec3f(0)));
          var n=vec3f(0);
          n[j%3u]=select(1.0,-1.0,(j&1u)!=0u);
          if(j>=18u){n[(j+1u)%3u]=0.01;}
          let f=vec3f(f32(j%2u),0.37,f32(j/6u)/3.0);
          let fast=probe_diffuse(k,f,n);
          let full=probe_reflection(k,f,n);
          sweep[j]=length(fast-full);
          sweep[j+24u]=length(full);
        }
        @compute @workgroup_size(1) fn sample_room(){
          if(room.cone.w<0.0 && room.cone.w>=-1.0){
            // Cross the cone one unit down its axis, then miss it by a full radius.
            let eye=room.lamp.xyz+vec3f(-2,0,-1);
            let ray=vec3f(1,0,0);
            out[0]=vec4f(beam(eye,ray,4).r,beam(eye+vec3f(0,.0002,0),ray,4).r,
              lamp_cone(normalize(vec3f(.0000875,0,-1))),lamp_cone(room.cone.xyz));
            out[1]=vec4f(room.emitters[0].radiance.r,room.emitters[0].hit.w,0,0);
            return;
          }
          let up=vec3f(0,1,0);
          let toward=lamp_relief(0u,vec2f(0),normalize(vec3f(0,1,-.25)),up,1);
          let away=lamp_relief(0u,vec2f(0),normalize(vec3f(0,1,.25)),up,1);
          out[0]=vec4f(chart_light(0u,vec2f(0)),toward.r);
          let eye=vec3f(0,0,1);
          let region=probe_region(vec3f(0,1,0));
          out[1]=vec4f(grid_light(region,up,eye,.5),away.r);
          out[2]=vec4f(grid_light(region,-eye,eye,.5).r,grid_light(region,eye,eye,.5).r,
            lamp_response(vec4f(0,0,0,2),eye),lamp_response(vec4f(0,0,.5,1),eye));
        }\`});
      const angles=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'angles'}});
      const size=17388*4;
      const sweep=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const results=device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
      pass.setPipeline(angles);
      pass.setBindGroup(0,device.createBindGroup({layout:angles.getBindGroupLayout(0),entries:[{binding:15,resource:{buffer:sweep}}]}));
      pass.dispatchWorkgroups(Math.ceil(17388/64));pass.end();
      encoder.copyBufferToBuffer(sweep,0,results,0,size);device.queue.submit([encoder.finish()]);
      await results.mapAsync(1);
      const values=Array.from(new Float32Array(results.getMappedRange()));results.unmap();
      const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'sample_room'}});
      const output=device.createBuffer({size:48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const read=device.createBuffer({size:48,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[...entries,{binding:0,resource:{buffer:output}}]});
      const lights=[lamp];
      function frame(power,objects=scene.children){
        lamp.intensity=power;owner.update(objects,lights);
        const enc=device.createCommandEncoder();owner.encode(enc);device.queue.submit([enc.finish()]);
      }
      async function sample(power,objects){
        frame(power,objects);
        const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
        pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(output,0,read,0,48);device.queue.submit([enc.finish()]);
        await read.mapAsync(1);const values=[...new Float32Array(read.getMappedRange())];read.unmap();return values;
      }
      lamp.outerConeAngle=.0001;
      lamp.innerConeAngle=.000075;
      const narrow=(await sample(40)).slice(0,4);
      // Close to the wall at 45 degrees, the tracing offset exceeds
      // the entire beam width. The center patch still sees the lamp.
      lamp.position=[0,1.5,-2.5];
      lamp.direction=[1,0,-1];
      const oblique=(await sample(40)).slice(4,6);
      lamp.position=[0,1.5,-1.5];
      lamp.direction=[0,0,-1];
      lamp.outerConeAngle=.45;
      lamp.innerConeAngle=0;
      const pairs=[];
      for(const type of ['spot','point']){
        lamp.type=type;
        frame(40);
        const half=await sample(20);
        while(owner.diagnostics.samples<owner.diagnostics.budget)frame(40);
        const base=await sample(40),gain=await sample(60),off=await sample(0),fresh=await sample(60);
        const barrier=new T.Mesh(new T.PlaneGeometry(6,4),panel.material.clone());
        barrier.material.emissive.set(0);
        barrier.position.set(0,2,-.8);scene.add(barrier);scene.updateMatrixWorld();
        const blocked=await sample(60);
        scene.remove(barrier);
        const clear=await sample(60);
        // Relighting from a dim bake must retain the same direction as
        // baking at the final power. A zero crossing forces a new bake.
        frame(0);frame(1e-6);
        const raised=await sample(.009);
        frame(0);
        const direct=await sample(.009);
        panel.material.emissiveIntensity=0;
        // Turning the emitter into a receiver changes the chart layout.
        // Compare equal geometry with a blue ambient source on and off.
        lights.push({type:'ambient',color:[0,0,1],intensity:2});
        const filled=await sample(40);
        lights.pop();
        const alone=await sample(40),dimmed=await sample(20);
        panel.material.emissiveIntensity=4;
        pairs.push({half,base,gain,off,fresh,blocked,clear,raised,direct,filled,alone,dimmed});
        frame(0);
      }
      // Sample a rippled diffuse finish with an identical fixed lighting cache.
      const sizeBytes=256*192*16;
      const shades=device.createBuffer({size:sizeBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const pixels=device.createBuffer({size:sizeBytes,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      const variants=[];
      for(const enabled of [false,true]){
        const source=owner.fragment(0);
        const module=device.createShaderModule({code:(enabled?source:source.replace(/relief=lamp_relief[^;]+;/,'relief=vec3f(0);'))+\`
          @group(0) @binding(0) var<storage,read_write> data:array<vec4f>;
          @compute @workgroup_size(8,8) fn shade(@builtin(global_invocation_id) gid:vec3u){
            let p=vec2f(gid.xy)/vec2f(256,192)-.5;
            let x=vec3f(5*p.x,0,5*p.y);
            let n=normalize(vec3f(.2*sin(p.x*34),1,.25*cos(p.y*45)));
            let v=normalize(vec3f(0,2,4)-x);
            data[gid.x+256u*gid.y]=vec4f(surface_light(0,x,n,v,vec3f(.8),0,.78,vec3f(.04),vec3f(0),4),1);
          }\`});
        const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'shade'}});
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[...entries,{binding:0,resource:{buffer:shades}}]});
        variants.push(async repeats=>{
          const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
          pass.setPipeline(pipeline);pass.setBindGroup(0,group);
          for(let r=0;r<repeats;r++)pass.dispatchWorkgroups(32,24);
          pass.end();
          if(repeats===1)enc.copyBufferToBuffer(shades,0,pixels,0,sizeBytes);
          device.queue.submit([enc.finish()]);await device.queue.onSubmittedWorkDone();
          if(repeats!==1)return;
          await pixels.mapAsync(1);
          const copy=new Float32Array(pixels.getMappedRange()).slice();pixels.unmap();return copy;
        });
      }
      lamp.type='spot';frame(40);
      const baseline=await variants[0](1),candidate=await variants[1](1);
      let changed=0,bad=0;
      for(let i=0;i<candidate.length;i+=4){
        if(Math.abs(candidate[i]-baseline[i])>1e-6)changed++;
        if(!Number.isFinite(candidate[i]) || candidate[i]<0 || candidate[i+2]!==baseline[i+2])bad++;
      }
      const times=[];
      for(let i=0;i<7;i++){
        const pair=[];
        for(const k of i%2?[1,0]:[0,1]){
          const start=performance.now();await variants[k](32);pair[k]=(performance.now()-start)/32;
        }
        if(i)times.push(pair);
      }
      shades.destroy();pixels.destroy();
      const horizon=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'horizon'}});
      const bind=device.createBindGroup({layout:horizon.getBindGroupLayout(0),entries:[...entries,{binding:0,resource:{buffer:output}},{binding:15,resource:{buffer:sweep}}]});
      const floor=new T.Mesh(new T.PlaneGeometry(2,2),new T.MeshStandardMaterial());
      floor.rotation.x=-Math.PI/2;floor.updateMatrixWorld();
      const emitter=new T.Mesh(new T.PlaneGeometry(2,2),new T.MeshStandardMaterial({emissive:0xffffff,emissiveIntensity:20}));
      const barrier=new T.Mesh(new T.PlaneGeometry(4,2),floor.material);
      const heights=[],deficits=[],positions=[];
      for(const [y,flip,wall,probe,height=.5] of [[0,1],[0,-1],[1.5,1],[-1.5,1],[0,1,0],[0,1,-.875],
        [0,1,undefined,true],[0,1,0,true],[0,1,-.375,true],[0,1,0,true,.75],[0,1,-.35625,true]]){
        // Keep the grid fixed while testing a probe above the floor.
        // At the original height the floor itself blocks the lower ray.
        if(probe){
          floor.position.y=-1;floor.updateMatrixWorld();
          barrier.scale.set(.5,height,1);
        }
        emitter.position.set(0,y,-2);emitter.scale.x=flip;emitter.updateMatrixWorld();
        barrier.position.set(0,wall??0,-1);barrier.updateMatrixWorld();
        owner.update(wall===undefined?[floor,emitter]:[floor,emitter,barrier],[],[0,2,5]);
        const enc=device.createCommandEncoder();owner.encode(enc);
        const pass=enc.beginComputePass();
        pass.setPipeline(horizon);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(output,0,results,0,32);
        enc.copyBufferToBuffer(sweep,0,results,32,48*4);device.queue.submit([enc.finish()]);
        await results.mapAsync(1);
        const data=new Float32Array(results.getMappedRange());
        heights.push([data[0],data[4],Math.max(...data.subarray(8,32)),Math.max(...data.subarray(32,56)),data[5],data[6]]);
        deficits.push(data[7]);
        positions.push([...data.slice(1,4)]);
        results.unmap();
      }
      // With two floor tiles every upward ray from the top row sees sky.
      // Double daylight during convergence, then halve it after convergence.
      const daylight=[],sun={type:'directional',direction:[0,-1,0],color:[1,1,1]};
      const tile=floor.clone();tile.position.x+=2;tile.updateMatrixWorld();
      // The expected direction of a cosine-weighted ray is 2/3 of
      // the normal. Test the full RGB gradient on this unobstructed floor.
      const hemispheres=[],hemi={type:'hemisphere',intensity:Math.PI,color:[1,0,0],groundColor:[0,0,1]};
      lights.push(hemi);
      for(const axis of [[0,1,0],[0,-1,0],[3,4,0]]){
        hemi.direction=axis;
        if(axis[0])lights.push({...hemi,direction:[0,-1,0],color:[0,0,0],groundColor:[0,1,0]});
        for(let i=0;i<7;i++)frame(0,[floor,tile]);
        hemispheres.push((await sample(0,[floor,tile])).slice(0,3));
      }
      lights.length=1;
      const pressureSamples=[];
      for(const [frames,intensity] of [[1,1],[2,2],[94,2],[1,1]]){
        sun.intensity=intensity;
        for(let i=0;i<frames;i++){
          owner.setFramePressure(frames===2 && i===0);
          owner.update([floor,tile],[sun]);
          const enc=device.createCommandEncoder();owner.encode(enc);device.queue.submit([enc.finish()]);
          if(frames===2)pressureSamples.push(owner.diagnostics.samples);
        }
        const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
        pass.setPipeline(horizon);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(sweep,0,results,0,96*4);device.queue.submit([enc.finish()]);
        await results.mapAsync(1);
        daylight.push({intensity,samples:owner.diagnostics.samples,axes:[...new Float32Array(results.getMappedRange(),0,96)]});
        results.unmap();
      }
      const sky={type:'ambient',color:[1,0,0],intensity:.5};
      sun.color=[0,1,0];
      lights.push(sun,sky,{...hemi,intensity:.5});
      const mixed=[];
      for(const power of [1,2,1]){
        sun.intensity=power;
        if(power===1 && !mixed.length){
          frame(30);
          while(owner.diagnostics.samples<owner.diagnostics.budget)frame(30);
        }
        mixed.push({rgb:await sample(30),frames:owner.diagnostics.frames});
      }
      sky.intensity=1;
      frame(30);
      const restarted=owner.diagnostics.samples;
      const compare=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'compare'}});
      const probes=device.createBindGroup({layout:compare.getBindGroupLayout(0),entries:[...entries,{binding:15,resource:{buffer:sweep}}]});
      const filtered=[];
      for(const intensity of [2,1e8]){
        owner.update([floor,tile],[{...sky,intensity}]);
        const enc=device.createCommandEncoder();owner.encode(enc);
        const pass=enc.beginComputePass();
        pass.setPipeline(compare);pass.setBindGroup(0,probes);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(sweep,0,results,0,96*4);device.queue.submit([enc.finish()]);
        await results.mapAsync(1);
        const data=new Float32Array(results.getMappedRange());
        filtered.push([Math.max(...data.subarray(0,48)),Math.max(...data.subarray(48,72)),Math.max(...data.subarray(72,96))]);
        results.unmap();
      }
      lights.length=0;
      const other=panel.clone();
      other.material=panel.material.clone();other.material.emissive.set(0xff0000);
      other.position.x=2.1;scene.add(other);scene.updateMatrixWorld();
      const fades=[];
      for(const [blue,red] of [[4,4],[4,8],[2,8],[4,4]]){
        panel.material.emissiveIntensity=blue;other.material.emissiveIntensity=red;
        fades.push({rgb:await sample(0),samples:owner.diagnostics.samples});
      }
      // Rebuild at the final powers of the third frame, then compare at
      // identical path counts. Include both a chart and a filtered probe.
      scene.remove(other);frame(0);scene.add(other);
      panel.material.emissiveIntensity=2;other.material.emissiveIntensity=8;
      frame(0);frame(0);
      const freshFade=await sample(0);
      scene.remove(other);
      // The blue emitter and ambient green occupy separate fields. A
      // black directional light changes the field assignment only.
      const pane=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({transparent:true,opacity:.5}));
      pane.rotation.x=-Math.PI/2;pane.position.y=1.2;
      scene.add(pane);scene.updateMatrixWorld();
      lights.push({type:'ambient',color:[0,1,0],intensity:Math.PI});
      const isolated=await sample(0);
      lights.push({type:'directional',color:[0,0,0],intensity:1,direction:[0,-1,0]});
      const combined=await sample(0);
      scene.remove(pane);lights.length=0;
      scene.children[1].material.color.set(0xffffff);
      panel.material.emissive.setRGB(1,1,1);frame(0);
      panel.material.emissive.setRGB(1,.75,.5);
      const warm=await sample(0),warmSamples=owner.diagnostics.samples;
      // Exchanging the two emitter slots must preserve the analytic
      // bounce between a black floor and a white ceiling at first light.
      const lower=new T.Mesh(new T.PlaneGeometry(2,2),new T.MeshStandardMaterial({color:0}));
      lower.rotation.x=-Math.PI/2;
      const upper=new T.Mesh(new T.PlaneGeometry(1,1),new T.MeshStandardMaterial());
      upper.rotation.x=Math.PI/2;upper.position.y=2;
      panel.material.emissive.set(0x0000ff);
      panel.rotation.set(0,-Math.PI/2,0);panel.position.set(2,1,0);
      other.rotation.set(0,Math.PI/2,0);other.position.set(-2,1,0);
      for(const mesh of [lower,upper,panel,other])mesh.updateMatrixWorld();
      const ordered=(await sample(0,[lower,upper,panel,other])).slice(0,3);
      const reversed=(await sample(0,[lower,upper,other,panel])).slice(0,3);
      const box=new T.Mesh(new T.BoxGeometry(.2,1,1),other.material);
      // The receiver sees the bottom and two sides of this box.
      box.position.set(-2,1,-1.8);box.updateMatrixWorld();
      const two=[lower,panel,box];
      const beforeBox=await sample(0,two);
      box.material.emissiveIntensity*=.5;
      const afterBox=await sample(0,two),boxSamples=owner.diagnostics.samples;
      // Uncharted receiver at (0,1,0). Black surfaces isolate the panel
      // contribution in the two opposed directions returned by sample_room.
      const room=(${interior})(T);
      room.floor.material.color.set(0);
      room.wall.material.color.set(0);
      room.wall.material.emissive.set(0xff8844);
      const g=new T.SphereGeometry(.3),n=g.attributes.position.count;
      const weights=new T.Float32BufferAttribute(new Float32Array(4*n),4);
      for(let i=0;i<n;i++)weights.setX(i,1);
      g.setAttribute('skinWeight',weights);
      g.setAttribute('skinIndex',new T.Uint16BufferAttribute(new Uint16Array(4*n),4));
      const actor=new T.SkinnedMesh(g,new T.MeshStandardMaterial()),bone=new T.Bone();
      actor.position.y=1;actor.add(bone);actor.bind(new T.Skeleton([bone]));
      function screen(x,y,z,w,h,angle=0){
        const p=new T.Mesh(new T.PlaneGeometry(w,h),room.floor.material);
        p.position.set(x,y,z);p.rotation.y=angle;p.updateMatrixWorld();return p;
      }
      const door=[screen(-1.7,2,-1.25,2.6,4),screen(1.7,2,-1.25,2.6,4),screen(0,3,-1.25,.8,2)];
      const openings=[];
      const bare=[room.floor,room.wall,actor];
      await sample(0,bare);
      bone.position.x=.45;actor.updateMatrixWorld();actor.skeleton.update();
      await sample(0,bare);
      const heldSamples=owner.diagnostics.samples;
      bone.position.x=0;actor.updateMatrixWorld();actor.skeleton.update();
      for(const panels of [[],door,door.slice().reverse(),[door[0],door[1],screen(0,3,-1.25,.799,2)],
        [screen(-1.25,2,-1.4,3.5,4,.4)],[screen(1.25,2,-1.4,3.5,4,-.4)],[screen(0,2,-1.25,6,4)]]){
        const rgb=await sample(0,[...bare,...panels]);
        openings.push([rgb[8],rgb[9],owner.chart(actor),owner.diagnostics.supportCount]);
      }
      room.wall.material.emissive.set(0);
      const dark=(await sample(0,bare)).slice(8,10);
      results.destroy();sweep.destroy();
      output.destroy();read.destroy();for(const resource of resources)resource.destroy();
      return {pairs,values,changed,bad,times,narrow,oblique,heights,positions,deficits,hemispheres,daylight,pressureSamples,
        mixed,restarted,filtered,fades,freshFade,warm,warmSamples,isolated,combined,ordered,reversed,beforeBox,afterBox,boxSamples,
        openings,heldSamples,dark};
    }`);
    assert.ok(result.ok,result.error);
    const {pairs,values,changed,bad,times,narrow}=result.result;
    const [[partial,both],[flipped],[above],[below],[hidden],[low]]=result.result.heights;
    assert.ok(result.result.heights.some(row=>row[3]>0));
    assert.ok(Math.max(...result.result.deficits)<1e-5,'missing panel light '+JSON.stringify(result.result.deficits));
    assert.deepEqual(result.result.daylight.map(s=>s.samples),[8,16,768,768]);
    assert.deepEqual(result.result.pressureSamples,[12,16]);
    const expected=[[5/6,0,1/6],[1/6,0,5/6],[.5+4/15,5/6,.5-4/15]];
    assert.equal(result.result.hemispheres.length,expected.length);
    for(const [j,rgb] of result.result.hemispheres.entries()){
      assert.ok(rgb.every((v,i)=>Math.abs(v-expected[j][i])<.005),JSON.stringify({j,rgb}));
    }
    const [dim,bright,restored]=result.result.mixed;
    assert.deepEqual(restored,dim);
    assert.equal(bright.frames,dim.frames);
    assert.equal(result.result.restarted,8);
    const {fades,freshFade,warm,warmSamples}=result.result;
    const {beforeBox,afterBox,boxSamples}=result.result;
    assert.equal(boxSamples,16,'dimming the second mesh keeps all six emitting faces together');
    assert.ok(beforeBox[0]>0 && beforeBox[2]>0);
    assert.equal(afterBox[0],beforeBox[0]*.5);
    assert.equal(afterBox[2],beforeBox[2]);
    // Independently integrate cos(receiver)*cos(light)/(pi*r^2) on
    // the 6x4 source. The jambs and lintel are 1.25 units from the actor.
    function integral(left,right,bottom=-1,top=3){
      let sum=0;
      for(let i=0;i<256;i++)for(let j=0;j<256;j++){
        const x=left+(right-left)*(i+.5)/256,y=bottom+(top-bottom)*(j+.5)/256;
        sum+=9/(x*x+y*y+9)**2;
      }
      return sum*(right-left)*(top-bottom)/(Math.PI*256**2);
    }
    const scale=3/1.25,jamb=.4*scale,lintel=.3995*scale;
    const door=integral(-jamb,jamb,-1,scale);
    const tilted=integral(3*(-1.25+1.75*Math.cos(.4))/(1.4+1.75*Math.sin(.4)),3);
    const source=[integral(-3,3),door,door,integral(-jamb,jamb)-integral(-lintel,lintel,scale),tilted,tilted,0];
    assert.equal(result.result.heldSamples,16,'moving the bone must not restart the room bake');
    assert.deepEqual(result.result.dark,[0,0]);
    assert.equal(result.result.openings.length,source.length);
    for(const [i,[toward,away,chart,support]] of result.result.openings.entries()){
      assert.deepEqual([away,chart,support],[0,-1,0]);
      assert.ok(Math.abs(toward-source[i])<.01,JSON.stringify({i,toward,expected:source[i]}));
    }
    assert.equal(result.result.openings.at(-1)[0],0);
    const {ordered,reversed}=result.result;
    for(const i of [0,2]){
      assert.ok(ordered[i]>0 && Math.abs(ordered[i]-reversed[i])<1e-6,JSON.stringify({i,ordered,reversed}));
    }
    const {isolated,combined}=result.result;
    for(const i of [1,5]){
      assert.ok(combined[i]>0 && Math.abs(isolated[i]-combined[i])<1e-5,JSON.stringify({i,isolated,combined}));
    }
    assert.deepEqual(fades.map(f=>f.samples),[8,16,24,32]);
    assert.equal(warmSamples,16);
    for(const i of [0,4]){
      assert.ok(fades[2].rgb[i]>0 && fades[2].rgb[i+2]>0 && warm[i]>0);
      for(let j=i;j<i+3;j++)assert.ok(Math.abs(fades[2].rgb[j]-freshFade[j])<.001,JSON.stringify({freshFade,fades}));
      assert.ok(Math.abs(warm[i+1]/warm[i]-.75)<.001 && Math.abs(warm[i+2]/warm[i]-.5)<.001,JSON.stringify(warm));
    }
    const [normal,hot]=result.result.filtered;
    assert.ok(normal[0]<.003 && normal[1]===0 && normal[2]>0,JSON.stringify(normal));
    assert.ok(hot[0]===0 && hot[1]===1 && hot[2]>65504,JSON.stringify(hot));
    for(const i of [0,4]){
      assert.equal(bright.rgb[i],dim.rgb[i]);
      assert.equal(bright.rgb[i+2],dim.rgb[i+2]);
      assert.ok(dim.rgb[i+1]>0 && Math.abs(bright.rgb[i+1]-2*dim.rgb[i+1])<1e-5,JSON.stringify({dim,bright}));
    }
    for(const {intensity,samples,axes} of result.result.daylight)for(let i=0;i<24;i++){
      assert.ok(axes[i+48]>=.02*samples,'all six lobes have support at every probe');
      assert.equal(axes[i+72],0,'opposite rays add identical weights to opposite probe lobes');
      // Integrate the original ray sequence in one sum, independent of
      // the number of batches and intermediate exposure changes.
      let sum=0,weight=0;
      for(let j=0;j<samples;j+=8){
        const seed=axes[i+24]*15731+j*19260817;
        const h=2*transportRandom(seed)-1,r=Math.sqrt(1-h*h),angle=transportRandom(seed+592137)*2*Math.PI;
        for(const a of [-1,1])for(const b of [-1,1])for(const c of [-1,1]){
          const y=Math.max(0,(a*r*Math.sin(angle)+b*r*Math.cos(angle)+c*h)/Math.sqrt(3));
          sum+=(.38+.62*y)*y**4;
          weight+=y**4;
        }
      }
      const expected=.31*intensity*sum/Math.max(.02*samples,weight);
      assert.ok(Math.abs(axes[i]-expected)<1e-5,JSON.stringify({i,samples,expected,actual:axes[i]}));
    }
    assert.ok(result.result.heights.every(row=>row[2]<1e-6),'axis and oblique probe samples match the full filter '+JSON.stringify(result.result.heights));
    assert.ok(partial>0 && above>partial && both>0,JSON.stringify(result.result.heights));
    assert.ok(Math.abs(partial-flipped)<1e-5);
    assert.deepEqual([below,hidden],[0,0]);
    assert.ok(low>0,'the center can be occluded while the upper half is visible');
    const [openProbe,sliver,gap,covered,step]=result.result.heights.slice(-5);
    // A half-height screen leaves some of the emitter above this probe
    // visible. Integrate each hemisphere over the actual projected edge.
    for(const [row,top,index] of [[sliver,.5,7],[gap,.125,8]]){
      const [x,y,z]=result.result.positions[index],depth=2+z;
      const edge=y+(top-y)*depth/(1+z);
      for(const sign of [1,-1]){
        const lo=sign>0?Math.max(y,edge):edge,hi=sign>0?1:Math.max(y,edge);
        let sum=0;
        for(let i=0;i<128;i++)for(let j=0;j<128;j++){
          const a=-1+2*(i+.5)/128-x,b=lo+(hi-lo)*(j+.5)/128-y;
          sum+=sign*b*depth/(a*a+b*b+depth*depth)**2;
        }
        const expected=sum*40*(hi-lo)/(Math.PI*128**2),actual=row[sign>0?4:5];
        assert.ok(Math.abs(expected-actual)<2e-5,JSON.stringify({expected,actual,x,y,z,edge}));
      }
    }
    assert.ok(openProbe[4]>0 && openProbe[5]>0,JSON.stringify(result.result.heights));
    assert.deepEqual(covered.slice(4),[0,0]);
    assert.deepEqual(step.slice(4),[openProbe[4],0],'the low wall blocks only the downward probe lobe');
    const [crossing,miss,penumbra,axis]=narrow;
    const [bounce,area]=result.result.oblique;
    assert.ok(area>0 && Math.abs(bounce-40*Math.SQRT2/Math.PI)<.01, JSON.stringify({bounce,area}));
    assert.ok(crossing>0 && Number.isFinite(crossing),JSON.stringify(narrow));
    assert.equal(miss,0);
    assert.equal(axis,1);
    const ramp=(Math.cos(.0000875)-Math.cos(.0001))/(Math.cos(.000075)-Math.cos(.0001));
    assert.ok(Math.abs(penumbra-ramp*ramp*(3-2*ramp))<1e-5);
    t.diagnostic(JSON.stringify({changed,bad,times,hemispheres:result.result.hemispheres,openings:result.result.openings}));
    assert.equal(bad,0);
    assert.ok(changed>0);
    let index=0;
    const rad=Math.PI/180;
    for(const spread of [0,45]){
      let before=0,after=0;
      const start=index;
      for(let inc=0;inc<=(spread?45:60);inc+=5)for(let az=0;az<360;az+=10)for(let tilt=-20;tilt<=20;tilt+=2){
        const sum=t=>[inc-spread,inc+spread].reduce((v,a)=>v+Math.max(0,
          Math.cos(t*rad)*Math.cos(a*rad)+Math.sin(t*rad)*Math.sin(a*rad)*Math.cos(az*rad)),0);
        const exact=sum(tilt)/sum(0),actual=values[index++];
        before+=(1-exact)**2;
        after+=(actual-exact)**2;
        if(!tilt || spread)assert.equal(actual,1);
      }
      assert.equal(index-start,spread?7560:9828);
      assert.ok(after<=before && (spread || Math.sqrt(after/(index-start))<0.001),String(after));
    }
    assert.equal(pairs.length,2);
    const spot=pairs[0];
    assert.ok(spot.base[8]>spot.base[9] && spot.base[9]>=0,JSON.stringify(spot));
    assert.ok(spot.direct[8]>spot.direct[9] && spot.direct[9]>=0,'a dim spotlight still has a direction');
    assert.deepEqual(spot.base.slice(10),[1,1],'cancelled and broad returns keep their mean');
    for(const {raised,direct} of pairs)for(const i of [3,4,7,8,9]){
      assert.ok(Math.abs(raised[i]-direct[i])<1e-8,JSON.stringify({i,raised:raised[i],direct:direct[i]}));
    }
    for(const i of [8,9]){
      assert.equal(spot.blocked[i],0);
      assert.equal(spot.off[i],0);
      assert.ok(Math.abs(spot.gain[i]-1.5*spot.base[i])<1e-5);
      assert.ok(Math.abs(spot.gain[i]-spot.fresh[i])<1e-5);
    }
    assert.ok(spot.base[3]>0 && spot.base[7]<0,JSON.stringify(spot));
    for(const i of [3,7]){
      assert.equal(spot.off[i],0);
      assert.equal(spot.blocked[i],0);
      assert.ok(Math.abs(spot.clear[i]-spot.gain[i])<1e-5);
      assert.ok(Math.abs(spot.gain[i]-1.5*spot.base[i])<1e-5);
      assert.ok(Math.abs(spot.fresh[i]-spot.gain[i])<1e-5);
    }
    for(const {half,base,gain,off,fresh,filled,alone,dimmed} of pairs)for(const i of [0,4]){
      assert.ok(base[i]>0 && base[i+2]>0,JSON.stringify({base,i}));
      assert.ok(filled[i]>0 && filled[i+2]>0);
      assert.deepEqual(alone.slice(i,i+3),[filled[i],0,0],'clear the blue light from the chart and probe');
      assert.equal(dimmed[i],alone[i]*.5);
      assert.ok(Math.abs(2*half[i]-base[i])<1e-5);
      assert.ok(Math.abs(gain[i]-1.5*base[i])<1e-5);
      assert.equal(off[i],0);
      assert.equal(off[i+2],base[i+2]);
      for(let j=i;j<i+3;j++)assert.ok(Math.abs(gain[j]-fresh[j])<1e-5);
    }
  }finally{await chrome.close();}
});

// Run with F3D_SURFACE_GPU=1 to read the production light buffer in Chrome.
if(process.env.F3D_SURFACE_GPU==='1')test('WebGPU transport preserves daylight, blocks flashlight spill and invalidates edits',async()=>{
  const {launchChromeWebGpuSession}=await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const chrome=await launchChromeWebGpuSession({requireHardware:true});
  const url=file=>'data:text/javascript;base64,'+readFileSync(new URL(file,import.meta.url)).toString('base64');
  const geometrySource=readFileSync(new URL('./gpu_buffer_geometry.mjs',import.meta.url),'utf8')
    .replace('./gpu_compute_attributes.mjs',url('./gpu_compute_attributes.mjs'))
    .replace('./gpu_device_loss.mjs',url('./gpu_device_loss.mjs'));
  try{
    const result=await chrome.evaluate(`(async()=>{
      const T=await import("${url('../../upstream/three.js/build/three.core.js')}");
      const {createSurfaceLight}=await import("${url('./gpu_surface_light.mjs')}");
      const {createGpuBufferGeometry,bufferGeometrySnapshot}=await import("data:text/javascript;base64,${Buffer.from(geometrySource).toString('base64')}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const {floor,wall,scene}=(${interior})(T);
      const owner=createSurfaceLight(device,{glazing:true,layered:true,panorama:true});
      const buffer=owner.allocate(x=>x)[0].resource.buffer;
      const sun={type:'directional',direction:[0,0,-1],color:[1,1,1],intensity:5};
      const lamp={type:'spot',direction:[0,0,-1],position:[0,1.5,-1.5],range:12,decay:2,
        innerConeAngle:0.3,outerConeAngle:0.45,color:[1,1,1],intensity:40};
      const frame=(eye=[0,1,2])=>{
        owner.update(scene.children,[sun,lamp],eye);
        const enc=device.createCommandEncoder();
        owner.encode(enc);
        device.queue.submit([enc.finish()]);
      };
      async function sample(){
        const read=device.createBuffer({size:48,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const enc=device.createCommandEncoder();
        const [w,h]=owner.chartSize(0);
        enc.copyBufferToBuffer(buffer,(8*4+32*32)*4+(w*h/2+w/2)*48,read,0,48);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const cell=Array.from(new Float32Array(read.getMappedRange()));
        read.unmap();read.destroy();
        return cell;
      }
      do{frame();}while(owner.diagnostics.samples<owner.diagnostics.budget);
      const lit=await sample(), settled=owner.diagnostics;
      frame([0.00001,1,2]);
      const moved=owner.diagnostics;
      const sampleModule=device.createShaderModule({code:owner.fragment(0,true)+
        ${JSON.stringify(INDIRECT_HORIZON_WGSL+environmentLightingWgsl(1,true,true,true))}+\`
        @group(0) @binding(0) var<storage,read_write> result:array<vec4f,14>;
        @compute @workgroup_size(1) fn sample_room(){
          let c=room.charts[0];
          result[0]=vec4f(cached_light(c.x*(c.y/2u)+c.x/2u),1);
          result[9]=sun_integral(vec3f(.1,2,-2.25),vec4f(-.1,2,-2.25,0),vec2f(0));
          result[10]=sun_integral(vec3f(.1,2,-2.75),vec4f(-.1,2,-2.75,0),vec2f(0));
          let i0=chart_index(c,c.xy/2u);
          result[11]=vec4f(bitcast<vec2f>(room.links[ROOM_PANELS]),room.pairs[1].minimum.r,room.radiance[i0].w);
          result[12]=vec4f(room.cells[i0].bounce.r,f32(c.x),room.state.z,f32(room.pairs[0].partner));
          let slot=6u*probe_index(floor(probe_coord(vec3f(0,.5,0))));
          result[13]=vec4f(room.panelAxes[slot].r,room.panelAxes[slot+1u].r,
            room.panelAxes[slot+2u].r,room.panelAxes[slot+4u].r);
          for(var i=0u;i<4u;i++){
            let x=vec3f(select(0.0,.22,i>=2u),1.5,select(-0.01,0.01,(i&1u)!=0u));
            let region=probe_region(x);
            var upper=0.0;
            for(var j=4u;j<8u;j++){
              if((region.visible&(1u<<j))!=0u){upper+=region.scale*corner_weight(region.f,corner_offset(j));}
            }
            result[1][i]=upper;
            if(i==0u){
              let up=vec3f(0,1,0);
              result[0].a=length(grid_light(region,up,up,.5))+length(rough_reflection(region,up));
              let cell=floor(probe_coord(x));
              let first=probe_region(vec3f(0,1.5,-2.98));
              let last=probe_region(vec3f(0,1.5,2.98));
              result[8]=vec4f(probe_position(cell).z,probe_position(cell+1.0).z,
                f32(region.visible),f32(first.visible | (last.visible<<8u)));
            }
          }
          result[2]=air_segment(vec2f(0,0.8),1,0.75,0.05);
          result[3]=air_segment(vec2f(0,0.8),-1,0.75,0.05);
          result[4]=vec4f(air_segment(vec2f(-1,1),0,0.05,0.05).r,
            air_segment(vec2f(-1,1),0,0.95,0.05).r,
            air_segment(vec2f(0.1,0.2),0,0.05,0.05).w,air_segment(vec2f(-1,-0.6),1,0.05,0.05).w);
          let n=vec3f(0,0,1);
          let tilt=normalize(vec3f(1.2,0,1));
          result[5]=vec4f(indirect_visibility(n,n,n,0),indirect_visibility(-n,-n,-n,0),
            indirect_visibility(n,vec3f(0),n,0),indirect_visibility(vec3f(0),tilt,n,0));
          result[6]=vec4f(indirect_visibility(n,tilt,n,0),indirect_visibility(n,tilt,n,1),
            indirect_visibility(-n,-tilt,-n,0),indirect_visibility(-n,-tilt,-n,1));
          // The interpolated normal of a visible triangle can face away at its silhouette.
          let grazing=normalize(vec3f(1,0,-0.18));
          let almost=normalize(vec3f(0.00001,0,1));
          result[7]=vec4f(indirect_visibility(n,n,grazing,0),indirect_visibility(n,almost,grazing,0),
            indirect_visibility(-n,-almost,-grazing,0),indirect_visibility(n,normalize(vec3f(-0.2,0,1)),grazing,0));
        }\`});
      const samplePipe=device.createComputePipeline({layout:'auto',compute:{module:sampleModule,entryPoint:'sample_room'}});
      const output=device.createBuffer({size:224,usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.STORAGE});
      const staging=device.createBuffer({size:output.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const selection=device.createBindGroup({layout:samplePipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:output}},{binding:12,resource:{buffer}}]});
      async function response(){
        const enc=device.createCommandEncoder(),pass=enc.beginComputePass();
        pass.setPipeline(samplePipe);pass.setBindGroup(0,selection);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(output,0,staging,0,output.size);device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const values=[...new Float32Array(staging.getMappedRange())];
        staging.unmap();return values;
      }
      const gains=[await response()];
      sun.intensity*=2;frame();gains.push(await response());
      lamp.intensity*=2;frame();gains.push(await response());
      sun.intensity/=2;lamp.intensity/=2;frame();
      lamp.direction=[1,0,0];
      frame();
      const off=await sample(),turn=owner.diagnostics;
      lamp.direction=[0,0,-1];
      const barrier=new T.Mesh(new T.PlaneGeometry(6,4),floor.material);
      barrier.position.set(0,2,-0.8);
      scene.add(barrier);
      scene.updateMatrixWorld();
      frame();
      const blocked=await sample(),edit=owner.diagnostics;
      scene.remove(barrier);
      // The beam straddles a blue seam. Move it onto the red and blue
      // halves in turn, then remove the bulb without touching the wall.
      const image=new Uint8Array([255,0,0,255,0,0,255,255]);
      const map=new T.DataTexture(image,2,1);
      map.needsUpdate=true;
      wall.material.color.set(0xffffff);
      wall.material.map=map;
      frame();
      const split=await sample();
      map.offset.x=-0.25;
      frame();
      const red=await sample();
      map.matrixAutoUpdate=false;
      map.matrix.setUvTransform(0.25,0,1,1,0,0,0);
      frame();
      const blue=await sample();
      image.set([0,255,0,255],4);
      lamp.intensity=41;
      frame();
      const stale=await sample();
      map.needsUpdate=true;
      frame();
      const green=await sample();
      lamp.intensity=0;
      frame();
      const dark=await sample();
      // Glass between the light and the wall must transmit, not become
      // an opaque emitter. A second tinted pane filters the first.
      wall.material.map=null;
      lamp.intensity=40;
      const glass=new T.Mesh(new T.PlaneGeometry(5,4),new T.MeshStandardMaterial({
        transparent:true,opacity:0.25,map:new T.DataTexture(new Uint8Array([255,255,0,255]),1,1)}));
      glass.position.set(0,2,-2);
      const glass2=glass.clone();
      glass2.material=glass.material.clone();
      glass2.material.map=new T.DataTexture(new Uint8Array([0,255,255,255]),1,1);
      glass2.position.z=-2.5;
      scene.add(glass,glass2);
      scene.updateMatrixWorld();
      frame();
      const transmitted=await sample();
      // The sun looks along +Z through both panes to the middle of the
      // wall. A moving lamp must not regenerate the directional field.
      async function column(){
        const read=device.createBuffer({size:8,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const encoder=device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer,buffer.size-256*256*8+8*(128*256+128),read,0,8);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const values=Array.from(new Uint8Array(read.getMappedRange()));
        read.unmap();read.destroy();
        return [owner.diagnostics.sunUpdates,...values];
      }
      const shafts=[await column()];
      const intervals=[(await response()).slice(36,44)];
      lamp.intensity=21;
      frame([1,1,2]);
      shafts.push(await column());
      scene.add(barrier);
      frame();
      shafts.push(await column());
      scene.remove(barrier);
      glass.material.map.image.data.set([255,0,0,255]);
      glass.material.map.needsUpdate=true;
      frame();
      shafts.push(await column());
      intervals.push((await response()).slice(36,44));
      // One dark grout texel in every four. A point sample would let
      // 100% of the green channel through this pattern at every repeat.
      const oldMap=glass.material.map;
      const stripes=new Uint8Array(512*4).fill(255);
      for(let i=0;i<512;i+=4)stripes[i*4+1]=0;
      glass.material.map=new T.DataTexture(stripes,512,1);
      glass.material.map.colorSpace=T.SRGBColorSpace;
      glass.material.map.needsUpdate=true;
      frame();
      const filtered=await column();
      glass.material.map=oldMap;
      const panes=Array.from({length:9},(_,k)=>{
        const pane=glass.clone();
        pane.material=new T.MeshStandardMaterial({transparent:true,opacity:.1});
        pane.position.z=-.3125*k;pane.updateMatrixWorld();
        return pane;
      });
      owner.update([floor,wall,...panes],[sun]);
      const stack=device.createCommandEncoder();owner.encode(stack);device.queue.submit([stack.finish()]);
      intervals.push((await response()).slice(36,44),await column());
      const divider=barrier.clone();
      divider.material=wall.material.clone();divider.position.z=0;
      const splits=[];
      for(const mode of ['solid','moved','opening','glass','tilted']){
        divider.position.z=mode==='moved'?1:0;
        divider.rotation.y=mode==='tilted' ? .25 : 0;
        divider.scale.x=mode==='opening'?0.04:1;
        divider.material.transparent=mode==='glass';divider.material.opacity=0.35;
        divider.updateMatrixWorld();
        owner.update([floor,wall,divider],[sun]);
        const enc=device.createCommandEncoder();owner.encode(enc);device.queue.submit([enc.finish()]);
        splits.push((await response()).slice(4,8));
      }
      // A narrow cavity has no reachable probe on either side. Neither
      // the diffuse nor the glossy path may normalize an empty set.
      divider.rotation.y=0;divider.position.z=-.04;divider.updateMatrixWorld();
      const secondWall=divider.clone();secondWall.position.z=.04;secondWall.updateMatrixWorld();
      owner.update([floor,wall,divider,secondWall],[sun]);
      const cavity=device.createCommandEncoder();owner.encode(cavity);device.queue.submit([cavity.finish()]);
      const pocket=await response();
      splits.push(pocket.slice(3,6));
      // A ray starting on a divider can pick up light from either side.
      // Neither winding may use those probes, even on the exact grid plane.
      for(const z of pocket.slice(32,34))for(const angle of [0,Math.PI]){
        divider.position.z=z;divider.rotation.y=angle;divider.updateMatrixWorld();
        owner.update([floor,wall,divider],[sun]);
        const enc=device.createCommandEncoder();owner.encode(enc);device.queue.submit([enc.finish()]);
        const taps=await response();
        splits.push([taps[34],taps[4],taps[5]]);
      }
      // Both receiver and partition can lie beyond the outermost probe.
      // Move the partition to either end, then leave both ends open.
      const edgeMasks=[];
      divider.rotation.y=0;divider.scale.x=.25;
      for(const [x,z] of [[0,-2.96],[0,2.96],[2,2.96]]){
        divider.position.set(x,2,z);divider.updateMatrixWorld();
        owner.update([floor,wall,divider],[sun]);
        const enc=device.createCommandEncoder();owner.encode(enc);device.queue.submit([enc.finish()]);
        const masks=(await response())[35];
        edgeMasks.push([masks&255,masks>>8]);
      }
      // The same floor must see the underside of a panel without a
      // Three.js light. Neither its back nor an intervening wall emits.
      const panel=new T.Mesh(new T.PlaneGeometry(2,2),
        new T.MeshStandardMaterial({color:0,emissive:0xff0000,emissiveIntensity:8}));
      panel.rotation.x=-Math.PI/2;
      panel.position.y=3;
      panel.updateMatrixWorld();
      const screen=new T.Mesh(new T.PlaneGeometry(4,4),new T.MeshStandardMaterial({color:0}));
      screen.rotation.x=Math.PI/2;
      screen.position.y=1.5;
      screen.updateMatrixWorld();
      async function illuminate(objects,lights=[],environment){
        owner.update(objects,lights,undefined,null,undefined,null,scene,new T.Matrix4(),environment);
        const encoder=device.createCommandEncoder();
        owner.encode(encoder);
        device.queue.submit([encoder.finish()]);
        return sample();
      }
      const panels=[floor,panel];
      const exchange=[];
      {
        const lower=new T.Mesh(new T.PlaneGeometry(2,2),screen.material);
        lower.rotation.x=-Math.PI/2;lower.updateMatrixWorld();
        const upper=new T.Mesh(new T.PlaneGeometry(1,1),new T.MeshStandardMaterial({color:0xffffff}));
        upper.rotation.x=Math.PI/2;upper.position.y=2;upper.updateMatrixWorld();
        const side=panel.clone();side.rotation.set(0,-Math.PI/2,0);side.position.set(2,1,0);side.updateMatrixWorld();
        const pair=[lower,upper,side];
        for(const objects of [pair,pair,[...pair,screen]]){
          await illuminate(objects);exchange.push((await response()).slice(44,52));
        }
        // An identity map routes the same geometry through ordinary
        // sampled bounce. It must differ only by the replaced hit term.
        lower.material=screen.material.clone();
        lower.material.map=new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);
        lower.material.map.needsUpdate=true;
        await illuminate(pair);await illuminate(pair);
        exchange.push((await response()).slice(44,52));
      }
      const away=await illuminate(panels);
      panel.material.side=T.BackSide;
      const toward=await illuminate(panels);
      const continued=await illuminate(panels);
      const screened=await illuminate([...panels,screen]);
      const bar=screen.clone(),penumbra=[];
      bar.scale.set(.05,.5,1);
      for(const x of [0,.08,.12,.2,.4,1]){
        bar.position.x=x;bar.updateMatrixWorld();
        penumbra.push([x,(await illuminate([...panels,bar]))[8]]);
      }
      bar.material=new T.MeshStandardMaterial({color:0xffffff,transparent:true,opacity:.5});
      bar.position.x=0;bar.updateMatrixWorld();
      const barTint=(await illuminate([...panels,bar]))[8];
      // A uniform map must not erase a thin post when glass forces
      // the visibility estimate to use multiple patches.
      const windowPane=screen.clone();
      windowPane.material=bar.material;
      windowPane.position.y=2.25;windowPane.updateMatrixWorld();
      bar.material=screen.material;
      const layeredBar=[];
      for(const texture of [null,new T.DataTexture(new Uint8Array([255,255,255,255]),1,1)]){
        if(texture)texture.needsUpdate=true;
        windowPane.material.map=texture;
        const cell=await illuminate([...panels,bar,windowPane]);
        layeredBar.push([cell[8],...(await response()).slice(52)]);
      }
      const crossbar=bar.clone();
      crossbar.scale.set(.5,.025,1);
      crossbar.updateMatrixWorld();
      const crossing=[];
      for(const blockers of [[bar,crossbar],[crossbar,bar]]){
        crossing.push((await illuminate([...panels,...blockers]))[8]);
      }
      output.destroy();staging.destroy();
      const ceilingStrip=new T.Mesh(new T.PlaneGeometry(6,0.15),panel.material);
      ceilingStrip.rotation.copy(panel.rotation);
      ceilingStrip.position.copy(panel.position);
      ceilingStrip.updateMatrixWorld();
      const centerPost=screen.clone();
      centerPost.scale.x=0.29;
      centerPost.updateMatrixWorld();
      const whole=await illuminate([floor,ceilingStrip]);
      const ends=await illuminate([floor,ceilingStrip,centerPost]);
      const coveredStrip=await illuminate([floor,ceilingStrip,screen]);
      // Keep the room bounds (and thus the receiver bias) fixed across edits.
      const box=new T.Mesh(new T.BoxGeometry(1.5,0.1,1.5),screen.material);
      box.rotation.y=0.4;
      box.scale.x=-1;
      box.position.set(2,1.5,0);
      box.updateMatrixWorld();
      const clear=await illuminate([...panels,box]);
      box.position.x=0;
      box.updateMatrixWorld();
      const shaded=await illuminate([...panels,box]);
      box.material.map=map;
      const mapped=await illuminate([...panels,box]);
      panel.material.side=T.DoubleSide;
      panel.material.emissive.set(0x0000ff);
      const recolored=await illuminate(panels);
      panel.material.emissiveIntensity=0;
      const beforeStop=owner.diagnostics.frames;
      await illuminate(panels);
      const afterStop=owner.diagnostics.frames;
      const extinguished=await illuminate(panels,[{type:'ambient',intensity:0}]);
      const area={away,toward,continued,screened,exchange,penumbra,barTint,layeredBar,crossing,whole,ends,coveredStrip,
        clear,shaded,mapped,recolored,beforeStop,afterStop,extinguished};
      // No water, no lamps. The only light comes through the open sides.
      const data=new Float32Array(32);
      for(let i=0;i<data.length;i+=4)data.set([4,2,1,1],i);
      const windowMap=scene.background=new T.DataTexture(data,4,2,T.RGBAFormat,T.FloatType);
      windowMap.mapping=T.EquirectangularReflectionMapping;
      windowMap.needsUpdate=true;
      const daylight=async env=>(await illuminate([floor,wall],[{type:'ambient',intensity:0}],env)).slice(0,3);
      area.daylight=await daylight();
      const env={map:{source:windowMap},intensity:0.5,rotation:[1,0,0,0,1,0,0,0,1]};
      area.dim=await daylight(env);
      area.separate=await daylight({...env,map:{source:new T.Texture()}});
      // Compare equal sample counts after a real lighting change. Merely
      // switching owners for identical lighting must preserve accumulation.
      area.auto=await daylight({...env,map:{autoIblSource:'scene.background'}});
      const beforeReuse=owner.diagnostics.samples;
      await daylight(env);
      area.reused=owner.diagnostics.samples>beforeReuse;
      scene.background=null;
      area.night=await daylight();
      // Two unlit cards meet on a vertical seam. A copper-like mirror
      // must reflect both colors at the edge, with no diffuse halo.
      const cards=[0xff0000,0x0000ff].map((color,i)=>{
        const card=new T.Mesh(new T.PlaneGeometry(2,2),new T.MeshBasicMaterial({color}));
        card.position.set(2*i-1,0,-1);card.updateMatrixWorld();return card;
      });
      const foot=new T.Mesh(new T.CylinderGeometry(.5,.5,.4,32),new T.MeshStandardMaterial());
      const resident=createGpuBufferGeometry(device,foot.geometry);
      const contactOut=device.createBuffer({size:32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const contactRead=device.createBuffer({size:32,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      const contactShader=device.createShaderModule({code:owner.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> values:array<vec4f,2>;
        fn metal(x:f32) -> vec3f {
          let n=vec3f(0,0,-1);
          return surface_light(-1,vec3f(x,0,0),n,n,vec3f(1),1,0.1,vec3f(1),vec3f(0),0);
        }
        @compute @workgroup_size(1) fn test_contact(){
          let up=vec3f(0,1,0);
          values[0]=vec4f(contact_visibility(vec3f(0),up).x,contact_visibility(vec3f(1,0,0),up).x,
            contact_visibility(vec3f(0,0.4,0),-up).y,room.boxCount.x);
          values[1]=vec4f(metal(-0.001).rb,metal(-0.5).rb);
        }\`});
      const check=device.createComputePipeline({layout:'auto',compute:{module:contactShader,entryPoint:'test_contact'}});
      const bindings=device.createBindGroup({layout:check.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:contactOut}},{binding:12,resource:{buffer}}]});
      async function ground(xs=[],y=.2){
        owner.update(cards,[{type:'ambient',color:[1,1,1],intensity:0}]);
        for(const x of xs){
          foot.position.set(x,y,0);foot.updateMatrixWorld();
          owner.collect({count:foot.geometry.index.count,first:0},foot,bufferGeometrySnapshot(resident,device),foot.matrixWorld.elements);
        }
        const encoder=device.createCommandEncoder();
        owner.encode(encoder);
        const pass=encoder.beginComputePass();
        pass.setPipeline(check);pass.setBindGroup(0,bindings);pass.dispatchWorkgroups(1);pass.end();
        encoder.copyBufferToBuffer(contactOut,0,contactRead,0,32);
        device.queue.submit([encoder.finish()]);
        await contactRead.mapAsync(GPUMapMode.READ);
        const row=Array.from(new Float32Array(contactRead.getMappedRange()));
        contactRead.unmap();return row;
      }
      area.contact=await ground([0]);
      const writes=owner.diagnostics.boxUploads;
      area.still=await ground([0]);
      area.noRewrite=owner.diagnostics.boxUploads===writes;
      area.slid=(await ground([1])).slice(0,4);
      area.raised=(await ground([0],1)).slice(0,4);
      const columns=Array.from({length:9},(_,i)=>i*2);
      area.full=(await ground(columns)).slice(0,4);
      const fullWrites=owner.diagnostics.boxUploads;
      area.reversed=(await ground(columns.reverse())).slice(0,4);
      area.stable=owner.diagnostics.boxUploads===fullWrites;
      area.gone=(await ground()).slice(0,4);
      resident.dispose();contactOut.destroy();contactRead.destroy();
      buffer.destroy();
      // A triangle above a negatively scaled floor reflects at its center.
      // Only a partition on the real half of the path should hide it.
      scene.remove(glass,glass2);
      floor.scale.x=-1;
      scene.updateMatrixWorld();
      const reflected=createSurfaceLight(device,{glossy:true,propShadows:true,panorama:true,volume:true,filteredContacts:true,filteredProbes:true});
      const resources=[];
      const propEntries=reflected.allocate(r=>{resources.push(r);return r;});
      const texture=resources.find(r=>r.format==='rgba16float' && r.dimension==='2d');
      const vertices=new Float32Array([-1,0,-2,1,0,-2,0,2,-2]);
      const vbo=device.createBuffer({size:vertices.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
      device.queue.writeBuffer(vbo,0,vertices);
      const prop=new T.Mesh(new T.BufferGeometry(),wall.material);
      prop.geometry.setAttribute('position',new T.BufferAttribute(vertices,3));
      const layout={layouts:[{arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]};
      const read=device.createBuffer({size:400,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      async function reflection(x,geometry=layout,lights=[sun]){
        reflected.update(scene.children,lights,[x,1,2],null,0,null,scene,new T.Matrix4());
        if(geometry)reflected.collect({count:3,first:0,vertexBuffers:[vbo]},prop,geometry,prop.matrixWorld.elements,[1,1,1,1]);
        const enc=device.createCommandEncoder();
        reflected.encode(enc);
        enc.copyTextureToBuffer({texture,origin:[256,256]}, {buffer:read,bytesPerRow:256},[1,1]);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const pixel=new Uint16Array(read.getMappedRange());
        const alpha=pixel[3];
        mirrorRed=pixel[0];
        read.unmap();
        const stats=reflected.diagnostics.mirror;
        return [alpha,stats.frames,stats.shadowFrames,stats.shadowDraws,stats.fixedFrames];
      }
      let mirrorRed;
      const mirror=[await reflection(0),await reflection(0),await reflection(0.00001),await reflection(-0.00001)];
      scene.add(barrier);
      mirror.push(await reflection(0));
      scene.remove(barrier);
      const still=new T.Mesh(prop.geometry,prop.material);
      // Project the same triangle onto the floor. Its footprint is stable
      // across camera motion and must disappear when the prop is lifted.
      const contactsMap=resources.find(r=>r.label==='F3D floor contacts');
      const bounded={...layout,vertexBuffers:[vbo],primaryRevision:1,vertexCount:3,indexCount:0,
        positionBounds:()=>({x:0,y:1,z:-2,dx:1,dy:1,dz:0})};
      async function footprint(x,y,geometry=bounded,lights){
        prop.rotation.x=Math.PI/2;
        prop.position.y=y-2;
        prop.updateMatrixWorld();
        await reflection(x,geometry,lights);
        const enc=device.createCommandEncoder();
        enc.copyTextureToBuffer({texture:contactsMap,origin:[768,1024]}, {buffer:read,bytesPerRow:256},[1,1]);
        enc.copyTextureToBuffer({texture:contactsMap,origin:[768,1024,1]}, {buffer:read,offset:256,bytesPerRow:256},[1,1]);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const values=new Float16Array(read.getMappedRange());
        const height=values[0],halo=values[128];
        read.unmap();
        return [height,reflected.diagnostics.mirror.supportFrames,halo];
      }
      const cohort=[];
      for(const dx of [0,0.2,0.4,0.4]){
        reflected.update(scene.children,[sun],[0,1,2]);
        prop.position.x=dx;
        prop.updateMatrixWorld();
        for(const o of [still,prop])reflected.collect({count:3,first:0,vertexBuffers:[vbo]},o,layout,o.matrixWorld.elements,[1,1,1,1]);
        const enc=device.createCommandEncoder();
        reflected.encode(enc);
        device.queue.submit([enc.finish()]);
        cohort.push(reflected.diagnostics.mirror);
      }
      prop.position.x=0;
      area.footprints=[await footprint(0,0),await footprint(1,0),await footprint(1,1)];
      area.footprints.push(await footprint(0,0),await footprint(0,0,bounded,[sun,{type:'ambient',color:[1,1,1],intensity:1}]));
      floor.scale.x=-1.5;scene.updateMatrixWorld();
      area.footprints.push(await footprint(0,0),await footprint(0,0,null));
      floor.scale.x=-1;scene.updateMatrixWorld();
      prop.rotation.x=0;
      prop.position.set(0,0,0);
      prop.updateMatrixWorld();
      await reflection(0);
      area.diffuseRed=mirrorRed;
      prop.material.metalness=1;
      await reflection(0);
      area.metalRed=mirrorRed;
      // At mirror center the triangle reflects toward longitude 0.75.
      // Narrow highlights should broaden with the reflected material.
      const hot=new Float32Array(512*256*4);
      for(let y=0;y<256;y++)for(const u of [383,384])hot[4*(y*512+u)]=8;
      scene.background=new T.DataTexture(hot,512,256,T.RGBAFormat,T.FloatType);
      scene.background.mapping=T.EquirectangularReflectionMapping;
      scene.background.needsUpdate=true;
      prop.material.roughness=0;
      const sharp=await reflection(0);
      area.sharp=[mirrorRed,sharp[1],sharp[2]];
      prop.material.roughness=0.5;
      const broad=await reflection(0);
      area.broad=[mirrorRed,broad[1],broad[2]];
      for(let y=0;y<256;y++)hot[4*(y*512+384)]=0;
      scene.background.needsUpdate=true;
      await reflection(0);
      area.isolatedPeak=mirrorRed;
      scene.background=null;
      prop.material.metalness=0;
      // The large triangle arrives after more than two full sets of
      // tiny fittings. Reverse the order, turn in place, then move it.
      const fittings=Array.from({length:70},()=>{
        const o=new T.Mesh(prop.geometry,prop.material);
        o.position.x=-2;o.scale.setScalar(0.02);o.updateMatrixWorld();
        return o;
      });
      const hero=new T.Mesh(prop.geometry.clone(),prop.material);
      const ranked=createGpuBufferGeometry(device,hero.geometry);
      const fixtureGpu=createGpuBufferGeometry(device,prop.geometry);
      const tiny=bufferGeometrySnapshot(fixtureGpu,device);
      const rankedCamera=new T.PerspectiveCamera(68,1,0.1,20);
      rankedCamera.position.set(0,1,2);
      area.orthographic=reflected.diagnostics.mirror.volumeFrames;
      const localOut=device.createBuffer({size:288,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const localTest=\`
        @group(0) @binding(0) var<storage,read_write> sample_out:array<vec4f,2>;
        @compute @workgroup_size(1) fn local_test(){
          let x=vec3f(0,0.5,-1.6);
          let n=vec3f(0,0,-1);
          sample_out[0]=nearby_prop(x,n,n,1.4,0.01);
          let rgb=surface_light(-1,x,n,n,vec3f(1),1,0.1,vec3f(1),vec3f(0),0);
          sample_out[1]=vec4f(rgb,nearby_prop(x,n,n,0.2,0.01).a);
        }\`;
      const localShader=device.createShaderModule({code:reflected.fragment(0)+localTest});
      const localPipe=device.createComputePipeline({layout:'auto',compute:{module:localShader,entryPoint:'local_test'}});
      const localGroup=device.createBindGroup({layout:localPipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:localOut}},...propEntries]});
      area.local=[];
      area.gridWork=[];
      let tint=[0,0,1,1];
      async function crowded(order,aim=0,source=ranked,{back,spare,lights=[sun]}={}){
        rankedCamera.lookAt(aim,0,0);rankedCamera.updateMatrixWorld();
        const vp=new T.Matrix4().multiplyMatrices(rankedCamera.projectionMatrix,rankedCamera.matrixWorldInverse);
        const center=new T.Vector3().applyMatrix4(vp);
        const pixel=[Math.floor(256*(1+0.92*center.x)),Math.floor(256*(1-0.92*center.y))];
        reflected.update(scene.children,lights,[0,1,2]);
        source.update();
        const large=bufferGeometrySnapshot(source,device);
        if(back)reflected.collect({...back.g,first:0,count:back.g.indexCount},back.o,back.g,back.o.matrixWorld.elements,back.tint);
        for(const o of order){
          const snapshot=o===hero?large:tiny;
          reflected.collect({count:3,first:0,vertexBuffers:snapshot.vertexBuffers},o,snapshot,o.matrixWorld.elements,tint);
        }
        const enc=device.createCommandEncoder();
        reflected.encode(enc,vp.elements,spare);
        const local=enc.beginComputePass();
        local.setPipeline(localPipe);local.setBindGroup(0,localGroup);local.dispatchWorkgroups(1);local.end();
        enc.copyBufferToBuffer(localOut,0,read,256,32);
        enc.copyTextureToBuffer({texture,origin:pixel},{buffer:read,bytesPerRow:256},[1,1]);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes=read.getMappedRange();
        const covered=new Uint16Array(bytes)[3]>0;
        const {volumeFrames,volumeDraws,volumeVertices,volumeReuses,frames,shadowFrames,draws,vertices}=reflected.diagnostics.mirror;
        const samples=[...new Float32Array(bytes,256,8)];
        read.unmap();
        const work=[volumeDraws,volumeVertices];
        if(spare!==undefined)return {work,hit:samples.slice(0,4),volumeReuses,shadowFrames,
          extra:reflected.diagnostics.bytes-reflected.bytes};
        area.local.push([volumeFrames,...samples]);
        area.gridWork.push(work);
        return {covered,frames,shadowFrames,draws,vertices};
      }
      const crowd=[...fittings,hero];
      hero.material=hero.material.clone();
      hero.material.metalness=0.85;hero.material.roughness=0.3;
      area.ranked=[await crowded(crowd),await crowded(crowd.reverse())];
      // The first recorded camera pass can hand over to private views
      // with the same source ids, bindings, geometry and transforms.
      const views=crowd.map(o=>o===hero?o:Object.create(o));
      area.handoff=await crowded(views);
      area.ranked.push(await crowded(crowd,0.92));
      hero.material.roughness=0.14;
      area.polished=await crowded(crowd,0.92);
      tint=[1,0,0,1];
      area.tinted=await crowded(crowd,0.92);
      tint=[0,0,1,1];
      hero.position.x=1.65;hero.updateMatrixWorld();
      area.ranked.push(await crowded(crowd,0.92));
      // CPU edits alone cannot evict a mesh. After the upload it ranks
      // below every fitting, so moving it no longer dirties either pass.
      const position=hero.geometry.attributes.position;
      position.array.fill(0);
      area.ranked.push(await crowded(crowd,0.92));
      position.needsUpdate=true;
      area.ranked.push(await crowded(crowd,0.92));
      hero.position.x=0;hero.updateMatrixWorld();
      area.ranked.push(await crowded(crowd,0.92));
      // A new buffer can carry different bytes at the same initial revision.
      // Restore the triangle, then change only the bound position stream.
      hero.geometry=prop.geometry.clone();
      const replacement=createGpuBufferGeometry(device,hero.geometry);
      area.restored=await crowded(crowd,0.92,replacement);
      hero.geometry=prop.geometry.clone().translate(1.65,0,0);
      const other=createGpuBufferGeometry(device,hero.geometry);
      area.rebound=await crowded(crowd,0.92,other);
      replacement.dispose();other.dispose();
      // Two dense props together exceed the reference budget by six.
      // Keep one and still admit a small draw after the one that did not fit.
      const heavy=prop.geometry.clone();
      const denseIndices=new Uint16Array(120003);
      denseIndices.set([0,1,2]);
      heavy.setIndex(new T.BufferAttribute(denseIndices,1));
      const denseGpu=createGpuBufferGeometry(device,heavy);
      const dense=bufferGeometrySnapshot(denseGpu,device);
      // Coincident triangles exercise the coverage tie break. Blue wins
      // until it moves aside and reveals the red indexed triangle.
      const back={o:new T.Mesh(heavy,prop.material),g:dense,tint:[1,0,0,1]};
      const cache=4*128*64*128;
      area.motion=[];
      async function pose(x,spare=cache,lights=[sun],fixed=back){
        prop.position.x=x;prop.updateMatrixWorld();
        area.motion.push(await crowded([prop],0,fixtureGpu,{back:fixed,spare,lights}));
      }
      await pose(0);
      await pose(1.65,cache-1);
      await pose(0);
      await pose(1.65);
      await pose(0);
      tint=[0,1,0,1];
      await pose(0);
      await pose(1.65,cache,[]);
      await pose(1.7,cache,[]);
      reflected.dropCache();
      await pose(1.65,0,[]);
      await pose(0);
      back.tint=[0,0,1,1];
      await pose(1.65);
      await pose(1.7,cache,[sun],null);
      reflected.update(scene.children,[sun],[0,1,2]);
      for(const o of [new T.Mesh(heavy,prop.material),new T.Mesh(heavy,prop.material)]){
        reflected.collect({...dense,first:0,count:dense.indexCount},o,dense,o.matrixWorld.elements,[1,1,1,1]);
      }
      reflected.collect({...tiny,first:0,count:3},fittings[0],tiny,fittings[0].matrixWorld.elements,[1,1,1,1]);
      const packed=device.createCommandEncoder();
      reflected.encode(packed);
      device.queue.submit([packed.finish()]);
      area.packed=reflected.diagnostics.mirror;
      denseGpu.dispose();
      // Without a glossy plane or shadow, only the volume wants these
      // vertices. Exercise both the local hit and its shaded consumer.
      const matte=createSurfaceLight(device,{volume:true});
      const matteEntries=matte.allocate(r=>{resources.push(r);return r;});
      const matteShader=device.createShaderModule({code:matte.fragment(0)+localTest});
      const mattePipe=device.createComputePipeline({layout:'auto',compute:{module:matteShader,entryPoint:'local_test'}});
      const matteGroup=device.createBindGroup({layout:mattePipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:localOut}},...matteEntries]});
      const ambient={type:'ambient',color:[1,1,1],intensity:5};
      const projection=rankedCamera.projectionMatrix.elements;
      // Hold the progressive indirect light constant across color checks.
      matte.update(scene.children,[ambient],null);
      for(let i=0;i<96 && matte.diagnostics.samples<matte.diagnostics.budget;i++){
        const enc=device.createCommandEncoder();
        matte.encode(enc);
        device.queue.submit([enc.finish()]);
      }
      area.matte=[];
      async function matteHit(color,eye=[0,1,2],clip=projection){
        matte.update(scene.children,[ambient],eye);
        if(color)matte.collect({count:3,first:0,vertexBuffers:[vbo]},still,layout,still.matrixWorld.elements,color);
        const enc=device.createCommandEncoder();
        matte.encode(enc,clip);
        const pass=enc.beginComputePass();
        pass.setPipeline(mattePipe);pass.setBindGroup(0,matteGroup);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(localOut,0,read,0,32);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const {frames,volumeFrames,volumeDraws}=matte.diagnostics.mirror;
        area.matte.push([frames,volumeFrames,volumeDraws,...new Float32Array(read.getMappedRange(),0,8)]);
        read.unmap();
      }
      const blueTint=[0,0,1,1];
      await matteHit(blueTint);
      await matteHit(blueTint,[1,1,2]);
      await matteHit(null);
      await matteHit([1,0,0,1]);
      await matteHit(blueTint,undefined,new T.Matrix4().elements);
      await matteHit(blueTint);
      await matteHit(blueTint,null);
      const solo=createSurfaceLight(device,{singlePlane:true});
      let bytes=0;
      const entries=solo.allocate((r,n)=>{resources.push(r);bytes+=n;return r;});
      const soloShader=device.createShaderModule({code:solo.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> hits:array<vec4f>;
        @compute @workgroup_size(1) fn sample_plane(){
          hits[0]=plane_reflection(vec3f(0),0.1);
          hits[1]=plane_reflection(vec3f(0),0.3);
          // The inclined side of the reflected triangle meets z=0 at x=0.25.
          for(var i=0u;i<64u;i++){
            let x=0.25+(f32(i)-32.0)*0.005;
            hits[2u+i/4u][i%4u]=plane_reflection(vec3f(x,0,0),0.175).a;
          }
        }\`});
      const pipe=device.createComputePipeline({layout:'auto',compute:{module:soloShader,entryPoint:'sample_plane'}});
      const soloGroup=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:localOut}},...entries]});
      rankedCamera.lookAt(0,0,0);rankedCamera.updateMatrixWorld();
      const clip=new T.Matrix4().multiplyMatrices(rankedCamera.projectionMatrix,rankedCamera.matrixWorldInverse).elements;
      area.plane=[];
      async function planeHit(color,view=clip,panels=[floor],output=area.plane){
        solo.update(panels,[ambient],[0,1,2]);
        if(color)solo.collect({count:3,first:0,vertexBuffers:[vbo]},still,layout,still.matrixWorld.elements,color);
        const enc=device.createCommandEncoder();
        solo.encode(enc,view);
        const pass=enc.beginComputePass();
        pass.setPipeline(pipe);pass.setBindGroup(0,soloGroup);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(localOut,0,read,0,288);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const {mirror}=solo.diagnostics;
        const samples=new Float32Array(read.getMappedRange(),0,72);
        if(!area.plane.length)area.edge=[...samples.subarray(8)];
        output.push([mirror.frames,...samples.subarray(0,8)]);
        read.unmap();
      }
      await planeHit(blueTint);
      await planeHit(blueTint);
      ambient.intensity=2.5;
      await planeHit(blueTint);
      await planeHit([1,0,0,1]);
      await planeHit(null);
      await planeHit(blueTint,new T.Matrix4().elements);
      await planeHit(blueTint);
      await planeHit(blueTint,clip,[]);
      // Aim the triangle at the virtual eye (0,-1,2) about its center.
      // Its return ray crosses the floor. Pure metal has no diffuse tint.
      const pivot=new T.Vector3(0,1,-2);
      still.rotation.x=Math.atan(0.5);
      still.position.copy(pivot).sub(pivot.clone().applyQuaternion(still.quaternion));
      still.updateMatrixWorld();
      const polished=floor.clone();
      polished.material=floor.material.clone();
      polished.material.metalness=1;
      still.material=still.material.clone();
      still.material.metalness=1;
      area.bounce=[];
      for(const tint of [0xff0000,0x0000ff,0x0000ff]){
        polished.material.color.setHex(tint);
        await planeHit([1,1,1,1],clip,[polished],area.bounce);
      }
      polished.material=new T.MeshPhysicalMaterial({color:0,roughness:0.12,ior:1.7});
      for(const intensity of [1,0]){
        polished.material.specularIntensity=intensity;
        await planeHit([1,1,1,1],clip,[polished],area.bounce);
      }
      area.solo={...solo.diagnostics,allocated:bytes};
      fixtureGpu.dispose();
      localOut.destroy();
      ranked.dispose();
      const pool=new T.Mesh(new T.PlaneGeometry(6,6),new T.MeshStandardMaterial({transparent:true,opacity:0.4}));
      pool.name='Water';
      pool.rotation.x=-Math.PI/2;
      pool.position.y=1;
      scene.add(pool);
      scene.updateMatrixWorld();
      const wet=createSurfaceLight(device,{water:true,propShadows:true});
      const wetBindings=wet.allocate(r=>{resources.push(r);return r;});
      const flux=resources.find(r=>r.label==='F3D pool light');
      const row=device.createBuffer({size:4096,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const waves=[];
      for(const t of [1,1,1.25,1.5,2]){
        if(t===1.5)sun.intensity=0;
        if(t===2){sun.intensity=4;pool.name='Ordinary glass';}
        sun.direction=[0,-1,0];
        wet.update(scene.children,[sun],[0,2,3],null,t);
        const enc=device.createCommandEncoder();
        const spare=t===1.25?193*193*24:0;
        wet.encode(enc,null,spare);
        enc.copyTextureToBuffer({texture:flux,origin:[0,256]}, {buffer:row,bytesPerRow:4096},[512,1]);
        device.queue.submit([enc.finish()]);
        const transparent=device.createCommandEncoder();
        wet.encode(transparent,null,spare);
        device.queue.submit([transparent.finish()]);
        await row.mapAsync(GPUMapMode.READ);
        const data=new Float16Array(row.getMappedRange());
        const layers=[0,1,2,3].map(c=>{
          const values=Array.from({length:448},(_,i)=>data[4*(i+32)+c]);
          return [Math.min(...values),Math.max(...values),values.reduce((a,b)=>a+b,0)/values.length];
        });
        waves.push({frames:wet.diagnostics.waterFrames,layers,samples:wet.diagnostics.samples,cache:wet.cacheBytes});
        wet.dropCache();
        if(wet.cacheBytes)throw Error('caustic cache still charged after eviction');
        row.unmap();
      }
      row.destroy();
      // Exercise the production optical functions with fixed rays. In an
      // open pool there is no window upstream of the sun field.
      pool.name='Water';
      const out=device.createBuffer({size:400,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const code=wet.fragment(0)+\`
        @group(0) @binding(0) var<storage,read_write> samples:array<vec4f,25>;
        @compute @workgroup_size(1) fn probe(){
          let id=i32(room.optics.x)-1;
          let p=room.panels[id];
          var tilePanel=p;
          tilePanel.n.w=66;
          tilePanel.tex_u=vec4f(1,0,0,1);
          tilePanel.tex_v=vec4f(0,1,0,0);
          let deck=p.center.xyz+vec3f(3.03,0,0);
          let east=panel_uv(p,deck);
          let sideId=select(select(2u,3u,east.y>0.0),select(0u,1u,east.x>0.0),abs(east.x)>abs(east.y));
          samples[20]=vec4f(rim_water(sideId,0),rim_water(sideId^1u,0));
          // Integrate across the coping. Some individual patches are
          // already saturated without a splash.
          var moisture=vec4f(0);
          for(var k=0;k<12;k++){
            let point=deck+vec3f(f32(k)*0.035,0,0);
            let face=deck_film(tilePanel,vec2f(-0.5),point,0.2);
            let joint=deck_film(tilePanel,vec2f(0,-0.5),point,0.2);
            moisture+=vec4f(face.xy,joint.xy);
          }
          samples[21]=moisture/12.0;
          var error=0.0;
          for(var j=0;j<12;j++){
            let q=vec3f(f32(j),f32(j%8),f32(11-j));
            error=max(error,length(probe_coord(probe_position(q))-q));
          }
          samples[22]=vec4f((probe_position(vec3f(0))-room.gridMin.xyz)/room.gridStep.xyz,error);
          if(room.sunlight.w>0.0){
            let mid=0.5*(room.sunRect.xy+room.sunRect.zw);
            let step=vec2f(0.0625,0);
            let forward=sun_steps(vec2f(0,mid.y),step);
            let reverse=sun_steps(vec2f(1,mid.y),-step);
            let miss=sun_steps(vec2f(0,room.sunRect.y-0.01),step);
            let along=sun_steps(mid,vec2f(0));
            samples[23]=vec4f(f32(forward.y-forward.x),f32(reverse.y-reverse.x),
              f32(miss.y-miss.x),f32(along.y-along.x));
          }
          if(room.gridStep.w>0.0){
            let roof=room_hit(p.center.xyz,vec3f(0,1,0),5.0);
            if(roof.id>=0 && room.panels[roof.id].color.w==0.0){
              let x=p.center.xyz+vec3f(0,roof.t,0);
              samples[0]=vec4f(window_return(u32(roof.id),roof.uv,x),pool_return(x,vec3f(0,-1,0)).r);
              var tile=p;
              tile.n.w=66.0;
              tile.tex_u=vec4f(1,0,0,1);
              tile.tex_v=vec4f(0,1,0,0);
              water_pixel=mat2x3f(p.u.xyz*.0001,p.v.xyz*.0001);
              let glazed=wet_glaze(tile,vec2f(-0.5),-p.n.xyz,p.n.xyz);
              let seam=wet_glaze(tile,vec2f(0,-0.5),-p.n.xyz,p.n.xyz);
              samples[1]=vec4f(glazed.roughness,seam.roughness,length(glazed.normal-p.n.xyz),seam.color.g);
              tile.tex_u.x=1.0;
              tile.tex_v.y=64.0;
              let pixels=mat2x3f(p.u.xyz*.1,p.v.xyz*.1);
              let row=tile_detail(tile,vec2f(0,-0.5),pixels);
              let face=tile_detail(tile,vec2f(-0.5),pixels);
              samples[2]=vec4f(row.grout,face.grout,row.fade);
              // Refracted view of a vertical wall. Horizontal water pixels
              // span many rows on the wall even though their world Y is zero.
              tile.n=vec4f(0,0,-1,66);
              tile.u=vec4f(1,0,0,1);
              tile.v=vec4f(0,1,0,1);
              water_pixel=mat2x3f(vec3f(.01,0,0),vec3f(0,0,.1));
              let wallRay=vec3f(0,-.8,.6);
              let wallTile=tile_detail(tile,vec2f(-.5,0),refracted_pixel(wallRay,tile.n.xyz));
              samples[3]=vec4f(wallTile.grout,wallTile.fade,wallTile.width.y);
              let up=vec3f(0,1,0);
              samples[4]=vec4f(f32(floor_receiver(id,up)),f32(floor_receiver(roof.id,up)),
                f32(floor_receiver(roof.id,-up)),f32(floor_receiver(-1,up)));
              return;
            }
          }
          if(room.exterior[0].w>0.0){
            samples[0]=vec4f(outdoor_light(vec3f(1,0,0)),1);
            samples[1]=vec4f(outdoor_light(vec3f(-1,0,0)),1);
            samples[2]=vec4f(outdoor_light(vec3f(0,1,0)),1);
            let dir=vec3f(0,0,-1);
            let on=trace_panels(vec3f(0,2,0),dir,3.5,0.1,0.0);
            let near=trace_panels(vec3f(0,2.1,0),dir,3.5,0.1,0.0);
            let far=trace_panels(vec3f(0,2.3,0),dir,3.5,0.1,0.0);
            let rough=trace_panels(vec3f(0,2,0),dir,3.5,0.1,0.1);
            let wing=trace_panels(vec3f(0,2.3,0),dir,3.5,0.1,0.1);
            samples[6]=vec4f(rough.light.w,wing.light.w,0,0);
            let pane=room_hit(vec3f(0,2,-1.1),dir,2.0);
            if(pane.id>=0){
              let tilt=normalize(vec3f(0.35,0,1));
              let opposite=tilt*vec3f(-1,1,1);
              samples[7]=vec4f(chart_response(u32(pane.id),pane.uv,tilt,-dir,tilt,0.7).x,
                chart_response(u32(pane.id),pane.uv,-dir,-dir,-dir,0.7).x,
                chart_response(u32(pane.id),pane.uv,opposite,-dir,opposite,0.7).x,
                chart_response(u32(pane.id),pane.uv,-dir,-dir,tilt,0.7).y-
                chart_response(u32(pane.id),pane.uv,-dir,-dir,opposite,0.7).y);
            }
            samples[3]=vec4f(on.light.w,near.light.w,far.light.w,on.hit.t);
            pane_opacity=0.25;
            let normal=surface_light(on.hit.id,vec3f(0,2,-2),-dir,-dir,vec3f(1),0,0.05,vec3f(0.04),vec3f(0),1);
            let a=pane_opacity;
            pane_opacity=0.25;
            let oblique=surface_light(on.hit.id,vec3f(0,2,-2),-dir,normalize(vec3f(1,0,0.1)),vec3f(1),0,0.05,vec3f(0.04),vec3f(0),1);
            samples[4]=vec4f(a,pane_opacity,normal.x,oblique.x);
            samples[5]=room.sky;
            samples[8]=vec4f(sky_reflection(vec3f(1,0,0),0.1),room.exterior[2].w);
            if(pane.id>=0){
              let point=vec3f(0,2,-2);
              pane_opacity=0.25;
              let sun=surface_light(pane.id,point,-dir,-room.sun.xyz,vec3f(1),0,0.05,vec3f(0.04),vec3f(0),1);
              pane_opacity=0.25;
              let parallel=surface_light(pane.id,point,-dir,-room.sun.xyz,vec3f(1),0,0.05,vec3f(0.04),vec3f(0),0);
              samples[9]=vec4f(sun-parallel,1);
            }
            return;
          }
          samples[18]=vec4f(water_surface(p,vec2f(0.36,-0.29)).xyz,room.boxCount.w);
          let rim=p.center.xyz+p.u.xyz*(p.u.w+0.012);
          samples[19]=vec4f(deck_film(p,vec2f(0),rim,0.4).x,deck_film(p,vec2f(0),rim+vec3f(0,1,0),0.4).x,
            deck_film(p,vec2f(0),p.center.xyz,0.4).x,deck_film(p,vec2f(0),rim+p.u.xyz*p.u.w,0.4).x);
          if(room.eye.y>p.center.y){
            let up=vec3f(0,1,0);
            if(projected_mirror()){
              let ray=reflect(normalize(p.center.xyz-room.eye.xyz),up);
              let hit=water_mirror(p,p.center.xyz,ray,vec2f(0.5));
              samples[0]=vec4f(hit,mirror_fraction(hit.xy,-1.0));
              samples[1]=submerged(p,p.center.xyz,up,-up,1.0);
              water_pixel=mat2x3f(vec3f(0.12,0,0.16),vec3f(0,0,0.0001));
              let k=mirror_kernel(p.center.xyz,up,ray,hit.z,0.0008);
              samples[24]=vec4f(k[0],length(k[1]),dot(k[0],k[1]));
              let axis=vec2f(3,0)/512.0;
              let thin=mirror_taps(mirror_ellipse(axis,axis,0.38/512.0));
              let rotated=mirror_taps(mirror_ellipse(sqrt(2.0)*axis,vec2f(0),0.38/512.0));
              samples[2]=512.0*vec4f(thin[0],thin[1]);
              samples[3]=512.0*vec4f(rotated[0],rotated[1]);
              let flat=mirror_ellipse(vec2f(0),vec2f(0),0.001);
              samples[4]=vec4f(flat[0],flat[1]);
              return;
            }
            samples[0]=submerged(p,p.center.xyz,up,-up,1.0);
            let nearer=submerged(p,p.center.xyz,up,-up,0.2);
            let rgb=surface_light(id,p.center.xyz,up,up,vec3f(1),0,0.08,vec3f(0.02),vec3f(0),1);
            samples[1]=vec4f(nearer.w,f32(water_resolved),rgb.r,rgb.b);
            return;
          }
          let a=vec3f(0,0.5,0);
          let b=vec3f(2,0.5,0);
          samples[0]=vec4f(water_column(vec3f(0),a,b,0.5),1);
          samples[1]=vec4f(water_column(vec3f(1),a,b,0.5),1);
          samples[2]=vec4f(water_column(vec3f(1),vec3f(4,0.5,0),vec3f(4,0.5,1),0.5),1);
          samples[3]=vec4f(wet_interval(p,vec3f(0,2,0),vec3f(0,-2,0)),
                           wet_interval(p,vec3f(-6,0.5,0),vec3f(6,0.5,0)));
          if(room.medium.w>0.0){
            samples[4]=vec4f(wet_filter(vec3f(0,2,0),vec3f(0,-4,0)),1);
            samples[5]=vec4f(room_visibility(a,vec3f(0,1,0),1.0),1);
            samples[6]=vec4f(wet_filter(a,vec3f(0)),1);
            let c=room.charts[0];
            samples[7]=room.cells[chart_index(c,c.xy/2u)].sky;
            samples[8]=textureLoad(mirror_map,vec2i(256),0);
            return;
          }
          let n=-water_surface(p,vec2f(0)).xyz;
          let tangent=normalize(cross(n,vec3f(1,0,0)));
          var color=surface_light(id,p.center.xyz,-p.n.xyz,n,vec3f(1),0,0.1,vec3f(0.02),vec3f(0),1);
          let normalF=water_reflection;
          color+=surface_light(id,p.center.xyz,-p.n.xyz,normalize(tangent+n*0.25),vec3f(1),0,0.1,vec3f(0.02),vec3f(0),1);
          samples[4]=vec4f(normalF,water_reflection,color.xy);
          let bed=vec3f(1.5,0.25,0);
          let near=vec3f(1.5,0.85,0);
          let solar=pool_ray(bed);
          samples[5]=vec4f(pool_sun(bed,solar),pool_sun(near,pool_ray(near)).b);
          let under=vec3f(0,-1,0);
          let point=vec3f(0,1.5,0);
          samples[6]=vec4f(pool_return(point,under),pool_return(point,-under).r);
          samples[7]=vec4f(pool_return(vec3f(3.1,1.5,0),under).r,pool_return(a,under).r,
            pool_focus(vec2f(0.5),0.0),water_fresnel(0.5,1.0/1.333));
          let uv=vec2f(0.5);
          let d=normalize(vec3f(0.1,-0.5,-2));
          let hit=water_mirror(p,p.center.xyz,d,uv);
          samples[8]=vec4f(mirror_fraction(uv,-1.0),length(hit.xy-uv),hit.z,
            water_gloss(-under,-under,-under,0.0008,0.0));
          let critical=sqrt(1.0-1.0/(1.333*1.333));
          let layers=textureSampleLevel(pool_flux,mirror_sampler,uv,0,0.0);
          let depth=room.optics.w;
          let resolved=vec3f(pool_focus(uv,0.25*depth),pool_focus(uv,0.58*depth),pool_focus(uv,depth));
          samples[9]=vec4f(water_fresnel(critical-0.001,1.333),water_fresnel(critical+0.001,1.333),
            length(resolved-layers.rgb),pool_focus(uv,0.415*depth)-0.5*(layers.r+layers.g));
          samples[10]=solar;
          samples[11]=vec4f(pool_irradiance(solar)*solar.y,pool_ray(vec3f(2.9,0.25,0)).w,
            pool_ray(vec3f(3.2,0.25,0)).w,pool_ray(vec3f(0,-0.1,0)).w);
          samples[12]=vec4f(surface_sun(bed,vec3f(0,1,0)).r,surface_sun(bed,vec3f(1,0,0)).r,
            surface_sun(bed,normalize(vec3f(-1,0.8,0))).r,pool_ray(point).w);
          let st=vec2f(0.27,0.44);
          let tiny=capillary(st,mat2x2f(),1);
          let wide=capillary(st,mat2x2f(0.1,0,0,0.1),1);
          let across=capillary(st,mat2x2f(0.1,0,0,0),1);
          let along=capillary(st,mat2x2f(0,0,0,0.1),1);
          samples[13]=vec4f(tiny.xyz,water_gloss(-under,-under,-under,0.00022+tiny.z,tiny.w));
          samples[14]=vec4f(wide.xyz,water_gloss(-under,-under,-under,0.00022+wide.z,wide.w));
          samples[15]=vec4f(across.xyz,along.z);
          let close=capillary(st,mat2x2f(0.01,0,0,0.01),1);
          samples[24]=vec4f(close.zw,wide.w,water_gloss(-under,-under,-under,0.00005+wide.z,wide.w));
          // The lifetime counter keeps advancing across rewinds. Only one
          // contact is live here, but it rotates through the four slots.
          var slot=0u;
          for(var i=1u;i<4u;i++){if(room.waves[i].w>0.0){slot=i;}}
          let pulse=room.waves[slot];
          let axis=vec2f(p.u.x,p.v.x);
          let side=vec2f(p.u.z,p.v.z);
          let shoulder=pulse.xy+side*(pulse.w+0.92*0.1+0.28*0.2);
          let left=wake_at(shoulder-0.2*axis);
          let right=wake_at(shoulder+0.2*axis);
          samples[16]=vec4f(left.z,right.z,dot(room.drift[slot],axis),dot(room.drift[slot],side));
          samples[17]=vec4f(wake_at(pulse.xy+side*(pulse.w+0.15)),foam_patch(st,1.0));
        }\`;
      const module=device.createShaderModule({code});
      const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
      if(errors.length)throw new Error(errors.map(m=>m.lineNum+' '+m.message).join('; '));
      const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'probe'}});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:[{binding:0,resource:{buffer:out}},...wetBindings]});
      let detail;
      async function underwater(propZ,blockX,blockY,time=3,eye=[0,0.5,2],tint=[1,1,1,1],projection,env){
        wet.update(scene.children,[sun],eye,null,time,null,scene,new T.Matrix4(),env);
        if(propZ!==undefined){
          if(blockX!==undefined){
            prop.rotation.x=-Math.PI/2;
            prop.scale.set(0.14,0.2,0.05);
            prop.position.set(blockX,blockY+0.1,0.1);
          }else{prop.position.set(0,0,propZ+2);}
          prop.updateMatrixWorld();
          wet.collect({count:3,first:0,vertexBuffers:[vbo]},prop,layout,prop.matrixWorld.elements,tint);
        }
        const enc=device.createCommandEncoder();
        wet.encode(enc,projection);
        const pass=enc.beginComputePass();
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();
        enc.copyBufferToBuffer(out,0,read,0,out.size);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const values=Array.from(new Float32Array(read.getMappedRange(),0,out.size/4));
        read.unmap();
        detail=values.splice(80);
        return values;
      }
      const clearPool=await underwater();
      area.probes=detail.slice(8,12);
      area.glint=detail.slice(16,20);
      const originalPool=pool.material;
      const physical=pool.material=new T.MeshPhysicalMaterial({transmission:1,ior:1.333,thickness:1,
        attenuationColor:new T.Color(.25,.5,0),attenuationDistance:1});
      area.absorption=[];
      for(const [thickness,distance] of [[1,1],[1,1],[1,2],[2,2],[0,1],[1,Infinity]]){
        physical.thickness=thickness;physical.attenuationDistance=distance;
        const values=await underwater();
        area.absorption.push([wet.diagnostics.samples,...values.slice(0,32)]);
      }
      // A vertical diffuse prop sees no overhead sun. With the same sky,
      // its mirror texel is the incident color before the wet view leg.
      area.wetMirror=[];
      for(const distance of [Infinity,1]){
        physical.attenuationDistance=distance;
        const values=await underwater(-0.5,undefined,undefined,3,undefined,[1,1,1,0]);
        area.wetMirror.push(values.slice(32,36));
      }
      pool.material=originalPool;
      area.resetPool=(await underwater()).slice(0,12);
      // The virtual eye is 0.5 above the water at z=2. A ray through
      // the centre travels 0.125 and 0.5 below water at z=-0.5 and -2.
      const nearMirror=(await underwater(-0.5)).slice(32);
      const farMirror=(await underwater(-2)).slice(32);
      floor.material.color.set(0);
      const blackBed=(await underwater())[29];
      floor.material.color.set(0xffffff);
      scene.remove(floor);
      const noBed=(await underwater())[29];
      scene.add(floor);
      const shelf=new T.Mesh(new T.PlaneGeometry(1,1),floor.material);
      shelf.rotation.x=-Math.PI/2;shelf.position.set(1.5,0.55,0);scene.add(shelf);scene.updateMatrixWorld();
      const shelfPool=await underwater();
      scene.remove(shelf);
      const roof=new T.Mesh(new T.PlaneGeometry(6,6),floor.material);
      roof.rotation.x=Math.PI/2;roof.position.y=2;scene.add(roof);scene.updateMatrixWorld();
      const coveredPool=await underwater();
      const sheltered=(await underwater(undefined,undefined,undefined,3.25)).slice(72);
      // At grazing incidence the flat reflected solar ray misses the
      // entire basin. The elevated window still illuminates the ceiling.
      const opening=new T.Mesh(new T.PlaneGeometry(5,.7),new T.MeshStandardMaterial({
        transparent:true,opacity:.08,color:0xff0000}));
      opening.position.set(2.95,1.48,0);opening.rotation.y=-Math.PI/2;
      scene.add(opening);scene.updateMatrixWorld();
      sun.direction=[-1,-.11,0];
      area.glassReturn=(await underwater()).slice(0,4);
      area.sunSteps=detail.slice(12,16);
      scene.background=windowMap;
      const daylightIntensity=sun.intensity;
      sun.intensity=0;
      area.overcast=(await underwater()).slice(0,4);
      sun.intensity=daylightIntensity;
      scene.background=null;
      const shutter=opening.clone();shutter.material=floor.material;
      shutter.position.x=3.05;scene.add(shutter);scene.updateMatrixWorld();
      area.closedReturn=(await underwater()).slice(0,4);
      scene.remove(shutter,opening);sun.direction=[0,-1,0];
      // With no exterior source, light can still cross from a submerged
      // fixture to the ceiling. Only the lamp's own color may arrive.
      const uplight=new T.Mesh(new T.PlaneGeometry(.24,.16),new T.MeshStandardMaterial({
        color:0,emissive:0x00ff00,emissiveIntensity:14}));
      uplight.position.set(-1,.45,0);uplight.rotation.y=Math.PI/2;
      scene.add(uplight);scene.updateMatrixWorld();
      sun.intensity=0;
      area.uplight=(await underwater()).slice(0,20);
      const cover=new T.Mesh(new T.PlaneGeometry(5,5),floor.material);
      cover.rotation.x=-Math.PI/2;cover.position.y=.84;
      scene.add(cover);scene.updateMatrixWorld();
      area.coveredLamp=(await underwater()).slice(0,3);
      scene.remove(cover,uplight);
      sun.intensity=daylightIntensity;
      roof.scale.x=0.59;scene.updateMatrixWorld();
      const partial=(await underwater()).slice(72);
      roof.scale.x=1;scene.updateMatrixWorld();
      // At y=2 the 45° ray from (1.5,0.25,0) would hit x=3.25
      // without refraction. Snell's law shifts it to x≈2.97.
      sun.direction=[-1,-1,0];
      roof.material=new T.MeshStandardMaterial({transparent:true,opacity:0.2,color:0xff0000});
      const skylight=(await underwater()).slice(72);
      roof.scale.x=0.05;
      roof.position.x=2.97;scene.updateMatrixWorld();
      const bentPane=(await underwater()).slice(20,23);
      roof.material.opacity=.6;
      area.dimPane=(await underwater()).slice(20,23);
      roof.material.opacity=.2;
      roof.position.x=3.25;scene.updateMatrixWorld();
      const straightPane=(await underwater()).slice(20,23);
      scene.remove(roof);
      const oblique=(await underwater()).slice(40,52);
      // A narrow horizontal triangle intersects only one continuation.
      // Repeat below the surface to test projection of wet casters too.
      const blockers=[];
      for(const [x,y] of [[2.97,2],[3.25,2],[1.875,0.85],[2.1,0.85]]){
        blockers.push((await underwater(0,x,y))[48]);
      }
      const ball=new T.Mesh(new T.SphereGeometry(0.24),floor.material);
      ball.geometry.computeBoundingSphere();
      scene.add(ball);
      async function trail(dx,dy=0){
        ball.position.set(0,1,0);
        scene.updateMatrixWorld();
        const sample=async t=>(await underwater(undefined,undefined,undefined,t)).slice(64,72);
        await sample(1);
        ball.position.set(dx,1+dy,0);
        scene.updateMatrixWorld();
        await sample(1.2);
        return [await sample(1.3),await sample(1.3),await sample(2.6)];
      }
      const trails=[await trail(0.36),await trail(-0.36),await trail(0,0.1),await trail(0.05)];
      roof.material=floor.material;roof.scale.x=1;roof.position.x=0;scene.add(roof);
      const indoorTrail=await trail(0.36);
      scene.remove(roof);
      area.moisture=[];
      async function splash(t,x){
        ball.position.set(x,1,0);scene.updateMatrixWorld();
        await underwater(undefined,undefined,undefined,t);
        area.moisture.push(detail.slice(0,8));
      }
      await splash(3,2.55);await splash(3.2,2.95);await splash(3.2,2.95);
      await splash(9,2.95);await splash(23,2.95);
      await splash(23.2,2.55);await splash(23.4,2.95);await splash(3,2.55);
      await splash(3.2,2.95);
      pool.scale.x=1.1;await splash(3.4,2.95);
      pool.scale.x=1;scene.updateMatrixWorld();
      scene.remove(ball);
      prop.material=prop.material.clone();
      prop.geometry.computeBoundingSphere();
      const refraction=[];
      for(const [time,y,alphaTest] of [[4,.5,0],[4.1,.5,0],[4.2,.5,.5],[4.3,.5,0],[4.4,2,0],[4.5,.75,0],[4.6,null,0]]){
        prop.material.alphaTest=alphaTest;
        const values=await underwater(y==null?undefined:0,0,y,time,[0,2,0],[1,0,0,1]);
        refraction.push([wet.diagnostics.mirror.wetFrames,...values.slice(0,8)]);
      }
      // A pure camera turn must reproject a prop, even with a stationary eye.
      const camera=new T.PerspectiveCamera(60,1,0.1,20);
      camera.position.set(0,1.5,2);
      prop.rotation.set(0,0,0);prop.scale.setScalar(1);
      const turns=[];
      for(const x of [0,0,0.6]){
        camera.lookAt(x,1,0);camera.updateMatrixWorld();
        const vp=new T.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
        const v=await underwater(-2,undefined,undefined,5,camera.position.toArray(),undefined,vp.elements);
        turns.push([...v.slice(0,4),wet.diagnostics.mirror.frames,wet.diagnostics.mirror.shadowFrames]);
        area.kernel=detail.slice(16,20);
        area.taps=v.slice(8,20);
      }
      const submergedTurns=[];
      camera.position.set(0,2,0);
      for(const [x,fov,dx,red,light] of [[0,60,0,1,4],[0,60,0,1,4],[0.6,60,0,1,4],
        [0.6,72,0,1,4],[0.6,72,0.2,1,4],[0.6,72,0.2,0.5,4],[0.6,72,0.2,0.5,2]]){
        camera.position.x=dx;camera.fov=fov;camera.updateProjectionMatrix();
        camera.lookAt(x,1,-2);camera.updateMatrixWorld();
        sun.intensity=light;
        const vp=new T.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
        const v=await underwater(0,0,0.5,5,camera.position.toArray(),[red,0,0,1],vp.elements);
        submergedTurns.push([wet.diagnostics.mirror.wetFrames,wet.diagnostics.mirror.frames,...v.slice(4,8)]);
      }
      sun.intensity=4;
      // A published panorama should follow the same rotation as the
      // background, filtering across the seam in linear light.
      const sky=new Uint8Array(8*4*4);
      for(let i=0;i<32;i++){
        const x=i%8;
        sky.set(i>=24?[0,0,255,255]:x===0?[255,0,0,255]:x===7?[0,255,0,255]:
          x<5?[128,0,0,255]:[0,255,0,255],4*i);
      }
      const pano=scene.background=new T.DataTexture(sky,8,4);
      pano.mapping=T.EquirectangularReflectionMapping;
      pano.colorSpace=T.SRGBColorSpace;
      pano.needsUpdate=true;
      const strip=new T.Mesh(new T.PlaneGeometry(2,0.1),
        new T.MeshStandardMaterial({emissive:0xffaa33,emissiveIntensity:4}));
      strip.position.set(0,2,-1);
      glass.material.map=null;
      scene.add(glass,strip);
      scene.updateMatrixWorld();
      const skyProbe=await underwater();
      // The original wall at z=-3 sits directly behind the pane at -2.
      const oldSun=sun.direction;
      sun.direction=[0,-0.2,1];
      area.shadedDisc=(await underwater())[36];
      scene.remove(wall);
      area.disc=(await underwater())[36];
      scene.add(wall);
      sun.direction=oldSun;
      const fromEnvironment=env=>underwater(undefined,undefined,undefined,3,undefined,undefined,undefined,env);
      area.rotated=(await fromEnvironment({map:{source:pano},intensity:2,
        rotation:[0,0,1,0,1,0,-1,0,0]})).slice(0,4);
      const skyRays=skyProbe.slice(0,20).concat(skyProbe.slice(24,26));
      const fill=skyProbe.slice(20,23);
      sky.fill(0);
      scene.backgroundRotation.y=Math.PI/2;
      scene.backgroundIntensity=2;
      const turned=await underwater();
      const rotated=turned.slice(0,4);
      const bright=turned.slice(20,23);
      pano.needsUpdate=true;
      const published=(await underwater()).slice(0,4);
      scene.background=null;
      const removed=(await underwater()).slice(0,4);
      // Aim the back of the strip at the pane, displaced toward +X.
      // The same chart cell must respond to the normal's tilt.
      scene.background=pano;
      strip.material.side=T.DoubleSide;
      strip.material.emissiveIntensity=40;
      strip.position.x=1.5;
      scene.updateMatrixWorld();
      area.tilt=(await underwater()).slice(28,32);
      const raw=new Uint16Array(8*4*4+4).subarray(4);
      for(let i=0;i<32;i++){
        raw.set(i>=24?[0,0,0x4000,0x3c00]:i%8===0?[0x4800,0,0,0x3c00]:
          i%8===7?[0,0x4000,0,0x3c00]:[0x4400,0,0,0x3c00],i*4);
      }
      const hdr=scene.background=new T.DataTexture(raw,8,4,T.RGBAFormat,T.HalfFloatType);
      hdr.mapping=T.EquirectangularReflectionMapping;
      hdr.needsUpdate=true;
      scene.backgroundIntensity=1.5;
      scene.backgroundRotation.set(0,0,0);
      area.hdr=(await underwater()).slice(0,12);
      scene.remove(wall);
      sun.direction=[0,-0.2,1];
      area.hdrDisc=(await underwater())[36];
      sun.direction=oldSun;
      scene.add(wall);
      raw.fill(0);
      area.cpuOnly=(await underwater()).slice(0,12);
      hdr.needsUpdate=true;
      area.replaced=(await underwater()).slice(0,4);
      data.fill(0);
      for(let i=0;i<16;i+=4)data.set([12,4,-1,1],i);
      windowMap.flipY=true;
      windowMap.needsUpdate=true;
      scene.background=windowMap;
      area.north=(await underwater()).slice(8,12);
      // The central pair of texels is bright red against black. A glossy
      // ray at the same angle integrates one bright sample per four.
      const stripe=new Float32Array(512*256*4);
      for(let i=0;i<256;i++)for(const x of [255,256])stripe[4*(i*512+x)]=8;
      const stripeMap=scene.background=new T.DataTexture(stripe,512,256,T.RGBAFormat,T.FloatType);
      stripeMap.mapping=T.EquirectangularReflectionMapping;
      stripeMap.needsUpdate=true;
      const spec=await fromEnvironment({...env,map:{source:stripeMap}});
      area.lobes=[spec[0],spec[32],spec[35]];
      area.unshared=(await underwater())[35];
      out.destroy();
      for(const r of [...resources,read,vbo])r.destroy();
      return {gains,splits,edgeMasks,lit,off,blocked,settled,moved,turn,edit,split,red,blue,stale,green,dark,transmitted,mirror,shafts,intervals,filtered,cohort,area,refraction,
        waves,clearPool,shelfPool,coveredPool,bentPane,straightPane,oblique,blockers,trails,nearMirror,farMirror,blackBed,noBed,uncapturedErrors,
        skyRays,rotated,published,removed,fill,bright,turns,submergedTurns,sheltered,partial,skylight,indoorTrail};
    })()`);
    console.log(JSON.stringify({adapter:chrome.adapterInfo,...result}));
    const {lit,off,blocked,settled,moved,turn,edit}=result;
    assert.deepEqual(result.uncapturedErrors,[]);
    const [solid,movedWall,opening,glassWall,tiltedWall]=result.splits;
    assert.deepEqual(solid,[0,1,0,1]);
    assert.deepEqual(opening.slice(0,2),[0,1],'thin pier blocks light directly behind it');
    assert.deepEqual(tiltedWall.slice(0,2),[0,1],'oblique wall blocks opposite corners');
    assert.deepEqual(result.splits[5],[0,0,0],'enclosed samples reject unreachable probe light');
    assert.deepEqual(result.edgeMasks,[[0,255],[255,0],[255,255]],'check both clamped ends of the probe grid');
    assert.deepEqual(result.splits.slice(6).map(t=>t[0]),[240,240,15,15],'exclude the coplanar probes for both windings');
    for(const [mask,...upper] of result.splits.slice(6)){
      for(const weight of upper)assert.ok(Math.abs(weight-(mask===240?1:0))<1e-6);
    }
    const segments=result.gains[0];
    assert.equal(segments[11],.5);assert.equal(segments[15],.5);
    for(const [i,density] of [.035,.039,.045].entries()){
      assert.ok(Math.abs(segments[8+i]-.5*Math.exp(-density*.7625))<1e-5);
      assert.ok(Math.abs(segments[12+i]-.5*Math.exp(-density*.7375))<1e-5);
    }
    assert.ok(segments[16]>segments[17] && segments[17]>0);
    assert.deepEqual(segments.slice(18,20),[0,0]);
    assert.deepEqual(segments.slice(20,24),[1,1,1,1]);
    assert.equal(segments[24],0);
    assert.ok(segments[25]>0 && segments[25]<1);
    assert.deepEqual(segments.slice(24,26),segments.slice(26,28));
    assert.deepEqual(segments.slice(28,32),[1,1,1,0],'a tiny perturbation must not black out a silhouette');
    for(const pair of [movedWall,opening.slice(2),glassWall]){
      assert.ok(pair[0]>0.45 && pair[1]<0.55 && pair[0]<pair[1],JSON.stringify(result.splits));
    }
    for(let i=0;i<3;i++){
      const [original,sunOnly,both]=result.gains.map(g=>g[i]);
      assert.ok(Math.abs(sunOnly-original-lit[i]-lit[4+i])<1e-5);
      assert.ok(Math.abs(both-2*original)<1e-5);
    }
    const a=result.area;
    assert.ok(a.probes.slice(0,3).every(v=>v>0 && v<0.5) && a.probes[3]<0.0002);
    const [left,right,outsideSteps,parallel]=a.sunSteps;
    assert.ok(left>0 && left<16 && left===right && outsideSteps===0 && parallel===16);
    const [dx,dy,minor,orthogonal]=a.kernel;
    assert.ok(dx*dy!==0 && Math.hypot(dx,dy)>minor && Math.hypot(dx,dy)<=2/512+1e-8);
    assert.ok(Math.abs(minor-0.0008)<1e-7 && Math.abs(orthogonal)<1e-9);
    const [kx,ky,lx,ly]=a.taps;
    assert.ok(Math.abs(kx*kx+lx*lx-3)<1e-5 && Math.abs(ky*ky+ly*ly-0.38**2)<1e-5);
    assert.ok(Math.abs(kx*ky+lx*ly)<1e-6 && Math.abs(kx+3*lx)<1e-5);
    for(let i=0;i<4;i++)assert.ok(Math.abs(a.taps[i]-a.taps[i+4])<1e-5);
    assert.deepEqual(a.taps.slice(8),[Math.fround(.001),0,0,Math.fround(.001)]);
    const [dryDeck,splash,held,porous,evaporated,,rewet,rewound,again,resized]=a.moisture;
    assert.ok(splash[0]>0.9 && splash[1]>0.9 && splash[2]===0 && splash[3]===0);
    assert.deepEqual(held,splash);
    assert.ok(splash[4]>dryDeck[4] && splash[4]>splash[6],'joint interrupts the wet highlight');
    assert.ok(porous[0]===0 && porous[1]>0 && porous[7]>porous[5],'joint retains moisture');
    assert.ok(rewet[0]>0 && again[0]>0);
    for(const dry of [evaporated,rewound,resized])assert.deepEqual(dry.slice(0,4),[0,0,0,0]);
    const [floorHit,cameraMove,lifted,back,relit,wider,emptyFloor]=a.footprints;
    assert.ok(floorHit[0]>.95);
    assert.ok(floorHit[2]>.45 && floorHit[2]<=.49);
    assert.deepEqual(cameraMove,floorHit);
    assert.deepEqual(lifted,[0,floorHit[1]+1,0]);
    assert.deepEqual(relit,back,'relighting alone reuses the contact field');
    assert.deepEqual(wider,[floorHit[0],back[1]+1,floorHit[2]],'floor projection changes rebuild the field');
    assert.deepEqual(emptyFloor,[0,wider[1]+1,0],'removing the last prop clears both layers');
    assert.ok(a.glassReturn[0]>0 && a.glassReturn.slice(1).every(v=>v===0),
      'the elevated red window lights the vault where the solar ray misses');
    assert.ok(a.overcast[0]>0 && a.overcast.slice(1).every(v=>v===0),
      'sky through tinted glass lights the vault without a directional sun');
    assert.deepEqual(a.closedReturn,[0,0,0,0],'an opaque shutter blocks the second path');
    assert.ok(a.uplight[1]>0 && a.uplight[0]===0 && a.uplight[2]===0,'the submerged lamp lights the roof without a sky');
    assert.ok(Math.abs(a.uplight[12]-.036)<.001 && a.uplight[13]===1 && a.uplight[14]===0,
      'refracted wall rows must converge to mean coverage '+a.uplight.slice(12));
    assert.ok(Math.abs(a.uplight[15]-.1*.8/.6*64/2)<.001,'wall footprint follows the refracted ray');
    assert.deepEqual(a.uplight.slice(16),[0,1,0,0],'floor contact excludes water, downward faces and uncharted props');
    assert.ok(a.uplight[4]<0.25 && a.uplight[5]>0.8 && a.uplight[6]>0 && a.uplight[7]<0.4,
      'submerged ceramics have a tilted glossy face and dark matte joint');
    assert.deepEqual(a.coveredLamp,[0,0,0],'the opaque shelf stops the underwater segment');
    const [base,clear,cap,contacts,r,b,centerRed,centerBlue]=a.contact;
    assert.ok(base>0 && base<0.25 && cap>0 && cap<0.06 && clear===1 && contacts===1);
    assert.deepEqual(a.still,a.contact);
    assert.ok(a.noRewrite);
    assert.deepEqual(a.slid,[1,base,1,1]);
    assert.deepEqual(a.raised,[1,1,1,1]);
    assert.deepEqual(a.full,[base,1,cap,8]);
    assert.deepEqual(a.reversed,a.full);
    assert.ok(a.stable);
    assert.deepEqual(a.gone,[1,1,1,0]);
    assert.ok(r>0.49 && b>0.4 && Math.abs(r+b-1)<0.0001);
    assert.deepEqual([centerRed,centerBlue],[1,0]);
    assert.deepEqual(a.hdr,[6,0,0,1,6,1.5,0,1,0,0,3,1]);
    assert.deepEqual(a.cpuOnly,a.hdr);
    assert.deepEqual(a.replaced,[0,0,0,1]);
    assert.deepEqual(a.north,[18,6,0,1]);
    assert.ok(a.daylight[0]>1);
    assert.deepEqual(a.dim,a.daylight.map(v=>v*0.5));
    assert.deepEqual(a.auto,a.dim);
    assert.ok(a.reused);
    assert.deepEqual(a.lobes,[4,1,1]);
    assert.equal(a.unshared,0);
    assert.deepEqual(a.separate,[0,0,0]);
    assert.deepEqual(a.night,a.separate);
    assert.notEqual(a.diffuseRed,a.metalRed);
    assert.ok(Math.abs(result.skyRays[0]-0.216)<0.003);
    assert.deepEqual(result.skyRays.slice(4,12),[0.5,0.5,0,1,0,0,1,1]);
    const [center,halo,miss,distance,normalAlpha,obliqueAlpha]=result.skyRays.slice(12);
    assert.ok(Math.abs(center-0.5)<0.001 && Math.abs(halo-0.25)<0.001);
    const [core,wing]=result.skyRays.slice(20);
    assert.ok(core>0.42 && core<center && wing>0 && wing<0.03,'rough glaze softens the core and retains a faint tail');
    assert.equal(miss,0);
    assert.equal(distance,2,'partially covered strip leaves the pane visible');
    assert.ok(Math.abs(normalAlpha-0.28)<0.001 && obliqueAlpha>0.6);
    assert.ok(result.skyRays.every(Number.isFinite));
    assert.deepEqual(result.rotated,[0,2,0,1]);
    assert.deepEqual(a.rotated,result.rotated);
    assert.deepEqual(result.published,[0,0,0,1]);
    assert.notDeepEqual(result.removed,result.published);
    const {away,toward,continued,screened,recolored,beforeStop,afterStop,extinguished}=result.area;
    assert.equal(away[8],0);
    assert.ok(toward[8]>0.8 && toward[8]<1.1,'bounded irradiance of a 2x2 panel three units above the floor');
    assert.equal(toward[4],0,'direct panel hit is not counted as an indirect bounce');
    assert.deepEqual(continued.slice(8),toward.slice(8));
    assert.equal(screened[8],0);
    const [pair0,pair1,obstructed,sampled]=result.area.exchange;
    const [ab,ba,low,form,bounce,pairWidth,bias,partner]=pair0;
    assert.ok(ab>0 && ba===4*ab && low>0 && partner===1,JSON.stringify(result.area.exchange));
    let projected=0;
    for(let i=0;i<128;i++)for(let j=0;j<128;j++){
      const x=(i+.5)/128-.5-1/pairWidth,z=(j+.5)/128-.5-1/pairWidth;
      projected+=(2-bias)**2/(Math.PI*(x*x+z*z+(2-bias)**2)**2*128**2);
    }
    assert.ok(Math.abs(form-projected)<1e-6 && pair1[3]===form);
    assert.ok(bounce>=low*form*.88*.82-1e-6);
    assert.deepEqual(obstructed.slice(0,4),[0,0,0,0]);
    let hits=0;
    for(let j=0;j<16;j++){
      const [r,turn]=chartSample(pairWidth**2/2+pairWidth/2,j),angle=2*Math.PI*turn;
      const span=(2-bias)*Math.sqrt(r/(1-r));
      if(Math.abs(1/pairWidth+span*Math.cos(angle))<.5 && Math.abs(1/pairWidth-span*Math.sin(angle))<.5)hits++;
    }
    assert.ok(hits>0 && sampled[3]===0 && sampled[4]>0);
    assert.ok(Math.abs(pair1[4]-sampled[4]-.82*.88*low*(form-hits/16))<1e-6,JSON.stringify(result.area.exchange));
    // Independent midpoint quadrature over the visible portions of the
    // 2x2 source. The sampled floor texel is half a cell off the origin.
    const origin=3/192,height=3-.0003,t=(1.5-.0003)/height;
    function integral(lo,hi,bottom=-1,top=1){
      let sum=0;
      const n=128;
      for(let i=0;i<n;i++)for(let j=0;j<n;j++){
        const x=lo+(hi-lo)*(i+.5)/n-origin,z=bottom+(top-bottom)*(j+.5)/n-origin;
        sum+=height**2/(x*x+z*z+height**2)**2;
      }
      return 8*sum*(hi-lo)*(top-bottom)/(Math.PI*n*n);
    }
    for(const [x,actual] of result.area.penumbra){
      const left=origin+(x-.1-origin)/t,right=origin+(x+.1-origin)/t;
      const expected=integral(-1,Math.min(1,left))+integral(Math.min(1,right),1);
      assert.ok(Math.abs(expected-actual)<2e-5,JSON.stringify({x,actual,expected}));
    }
    assert.ok(Math.abs(result.area.barTint-(result.area.penumbra[0][1]+toward[8])/2)<1e-5);
    const [plainPane,whiteMap]=a.layeredBar;
    assert.ok(Math.abs(plainPane[0]-a.penumbra[0][1]*.5)<1e-5 && plainPane[3]>0);
    assert.ok(plainPane.every((v,i)=>Math.abs(v-whiteMap[i])<1e-5),JSON.stringify(a.layeredBar));
    const clearSides=r=>[[-1,origin+(-r-origin)/t],[origin+(r-origin)/t,1]];
    let corners=0;
    for(const [x0,x1] of clearSides(.1))for(const [z0,z1] of clearSides(.05)){
      corners+=integral(x0,x1,z0,z1);
    }
    assert.ok(a.crossing.every(v=>Math.abs(v-corners)<2e-5),JSON.stringify({corners,crossing:a.crossing}));
    const {whole,ends,coveredStrip}=result.area;
    const [towardStrip,flat,awayFromStrip,glossyDelta]=result.area.tilt;
    assert.ok(towardStrip>flat && flat===1 && flat>awayFromStrip,JSON.stringify(result.area.tilt));
    assert.ok(glossyDelta>0,'rough reflection follows the off-axis strip even on a flat face');
    assert.ok(result.area.disc>20,'a clear pane transmits the finite sun in perspective');
    assert.ok(result.area.shadedDisc<1 && result.area.hdrDisc<1,'a blocker or an authored HDR sky excludes the added disc');
    assert.ok(whole[8]>ends[8] && ends[8]>0,'a center post leaves the ends of a strip visible');
    assert.equal(coveredStrip[8],0,'a broad screen covers the whole strip');
    assert.equal(result.area.clear[8],toward[8],'an off-axis box does not block the lamp');
    assert.equal(result.area.shaded[8],0,'a mirrored box moved into the beam still blocks it');
    assert.equal(result.area.mapped[8],0,'a mapped box uses its ordinary face records');
    assert.equal(recolored[8],0);
    assert.equal(recolored[10],toward[8]);
    assert.equal(beforeStop,afterStop,'no transport work when only the fallback is visible');
    assert.deepEqual(extinguished.slice(8,11),[0,0,0]);
    assert.ok(lit.every(Number.isFinite));
    assert.ok(lit[4]>lit[5]*2 && lit[4]>0.01,'red wall bounces sunlight onto floor');
    assert.ok(lit[8]>lit[9]*2 && lit[8]>0.01,'beam transfers wall color');
    assert.deepEqual(moved,settled);
    assert.equal(settled.samples,768);
    assert.deepEqual(off.slice(0,8),lit.slice(0,8));
    assert.equal(off[8],0);
    assert.equal(blocked[8],0);
    assert.equal(turn.frames,settled.frames+1);
    assert.equal(turn.samples,settled.samples);
    assert.equal(edit.samples,8);
    assert.equal(settled.beamUpdates,1);
    assert.equal(turn.beamUpdates,2);
    const {split,red,blue,stale,green,dark,transmitted}=result;
    assert.ok(split[8]>0.001 && split[10]>0.001,'both sides of a single beam contribute');
    assert.ok(red[8]>0.01 && red[10]===0);
    assert.ok(blue[10]>0.01 && blue[8]===0);
    assert.ok(stale[10]>0.01 && stale[9]===0);
    assert.ok(green[9]>0.01 && green[10]===0);
    assert.deepEqual(dark.slice(8,11),[0,0,0]);
    assert.ok(transmitted[9]>0 && transmitted[8]===0 && transmitted[10]===0);
    const [open,motion,closed,changed]=result.shafts;
    assert.deepEqual(open.slice(0,5),[1,0,143,0,255]);
    assert.deepEqual(motion,open);
    assert.deepEqual(closed,[2,0,0,0,0,0,0,0,0]);
    assert.deepEqual(changed,[3,0,0,0,0,0,0,0,0],'crossed color filters leave no illuminated interval');
    const [two,crossed,nine,deep]=result.intervals;
    assert.ok(two[0]>0 && two[1]>0 && two[2]===0 && two[4]===0 && two[5]>0 && two[6]===0,JSON.stringify(two));
    assert.ok(crossed[0]>0 && crossed[1]===0 && crossed[2]===0);
    assert.deepEqual(crossed.slice(4),[0,0,0,0]);
    assert.equal(deep[1],Math.round(255*.9**9));
    assert.ok(nine[0]>0 && Math.abs(nine[0]/two[0]-.9**8/(191/255))<.001,JSON.stringify(nine));
    assert.ok(Math.abs(nine[4]/nine[0]-.9)<.001);
    assert.ok(Math.abs(result.filtered[2]-0.75*open[2])<2,'minified grout filters linear light');
    assert.deepEqual(result.mirror.map(([a,f])=>[a>0,f]),[[true,1],[true,1],[true,2],[true,3],[false,4]]);
    assert.deepEqual(result.mirror.slice(0,4).map(r=>r[2]),[1,1,1,1],'eye motion reuses the sun view');
    assert.deepEqual(result.cohort.map(r=>r.shadowDraws),[2,2,1,0]);
    assert.deepEqual(result.cohort.map(r=>r.fixedFrames),[0,1,1,1]);
    assert.deepEqual([a.sharp[0],a.broad[0]],[0x4800,0x4000],'linear HDR peak 8 broadens to 2');
    assert.deepEqual(a.broad.slice(1),[a.sharp[1]+1,a.sharp[2]]);
    assert.ok(a.isolatedPeak>0 && a.isolatedPeak<0x3b00,'retain the isolated light below the unweighted peak');
    const [full,reordered,rotated,shifted,unpublished,evicted,absent]=a.ranked;
    assert.ok(full.covered && full.draws===32 && full.vertices===96);
    assert.deepEqual(reordered,full);
    assert.deepEqual(a.handoff,full);
    assert.deepEqual(rotated,{...full,frames:full.frames+1});
    assert.deepEqual(a.polished,{...rotated,frames:rotated.frames+1});
    assert.deepEqual(a.tinted,{...a.polished,frames:a.polished.frames+1});
    assert.deepEqual(shifted,{...a.tinted,covered:false,frames:a.tinted.frames+1,shadowFrames:a.tinted.shadowFrames+1});
    assert.equal(a.orthographic,0);
    assert.deepEqual(a.local.map(v=>v[0]),[1,1,1,1,1,2,3,3,4,4,5,6]);
    assert.ok(a.restored.covered && !a.rebound.covered);
    assert.equal(a.rebound.shadowFrames,a.restored.shadowFrames+1);
    assert.deepEqual(a.gridWork.slice(0,6),[[32,288],[0,0],[0,0],[0,0],[0,0],[32,288]]);
    const [blueHit,,,,,redHit,localMiss]=a.local;
    assert.ok(blueHit[3]>0 && blueHit[1]===0 && redHit[1]>0 && redHit[3]===0);
    assert.ok(blueHit[7]>redHit[7] && blueHit[5]<redHit[5],'the polished surface sees the changed prop');
    assert.equal(localMiss[4],0);
    assert.ok(a.local.every(v=>v[8]===0),'nearer panels terminate the search');
    assert.deepEqual(unpublished,shifted);
    assert.deepEqual(evicted,{...shifted,frames:shifted.frames+1,shadowFrames:shifted.shadowFrames+1});
    assert.deepEqual(absent,evicted);
    assert.deepEqual([a.packed.draws,a.packed.vertices],[2,120006]);
    const [both,limited,seed,revealed,overlap,tint,dim,dimReuse,evictedBase,litBase,repaint,noBack]=a.motion;
    const cache=4*128*64*128;
    assert.deepEqual(a.motion.map(m=>m.extra),[0,0,cache,cache,cache,cache,cache,cache,0,cache,0,0]);
    assert.deepEqual(a.motion.map(m=>m.volumeReuses),[0,0,0,1,2,3,3,4,4,4,4,4]);
    const allProps=[2,3*(120003+3)], mover=[1,9];
    assert.deepEqual(a.motion.map(m=>m.work),[allProps,allProps,allProps,mover,mover,mover,
      allProps,mover,allProps,allProps,allProps,mover]);
    assert.ok(both.hit[2]>0 && limited.hit[0]>0 && limited.hit[2]===0);
    assert.deepEqual(seed.hit,both.hit);
    assert.deepEqual(overlap.hit,both.hit);
    assert.deepEqual(revealed.hit,limited.hit);
    assert.equal(tint.shadowFrames,overlap.shadowFrames);
    assert.ok(tint.hit[1]>0 && tint.hit[2]===0);
    assert.deepEqual(dim.hit,dimReuse.hit);
    assert.deepEqual(dimReuse.hit,evictedBase.hit);
    assert.deepEqual(litBase.hit,tint.hit);
    assert.deepEqual(repaint.hit,both.hit);
    assert.equal(noBack.hit[3],0);
    const [matteBlue,matteTurn,emptyRoom,matteRed,ortho,backInView,hidden]=a.matte;
    assert.deepEqual(a.matte.map(m=>m.slice(0,3)),[[0,1,1],[0,1,0],[0,1,0],[0,2,1],[0,2,0],[0,3,1],[0,3,0]]);
    assert.ok(matteBlue[5]>0 && matteRed[3]>0 && matteBlue[9]>matteRed[9] && matteBlue[7]<matteRed[7]);
    assert.deepEqual(matteTurn.slice(3),matteBlue.slice(3));
    assert.deepEqual(backInView.slice(3),matteBlue.slice(3));
    for(const row of [emptyRoom,ortho,hidden])assert.equal(row[6],0);
    const [planeBlue,,planeDim,planeRed]=a.plane;
    assert.deepEqual(a.plane.map(row=>row[0]),[1,1,2,3,3,3,4,4]);
    assert.deepEqual(a.plane[1],planeBlue);
    assert.deepEqual(a.plane[6].slice(1),planeDim.slice(1));
    // Preserve the width of the 90%-10% transition (about 11 samples).
    // A wider blur alone could hide discontinuities at mip texel boundaries.
    const profile=a.edge;
    assert.ok(profile[0]>0.99 && profile.at(-1)<0.01);
    const width=profile.filter(v=>v>0.1 && v<0.9).length;
    assert.ok(width>=10 && width<=13,`reflection transition width: ${width}`);
    const bend=Math.max(...profile.slice(2).map((v,i)=>Math.abs(v-2*profile[i+1]+profile[i])));
    assert.ok(bend<0.025,`abrupt slope change along the reflected silhouette: ${bend}`);
    assert.ok(planeBlue[3]>0 && planeBlue[4]===1 && planeBlue[7]>0 && Math.abs(planeBlue[8]-0.5)<0.001);
    assert.ok(Math.abs(planeBlue[3]-2*planeDim[3])<0.001 && planeRed[1]>0 && planeRed[3]===0);
    for(const i of [4,5,7])assert.deepEqual(a.plane[i].slice(1),[0,0,0,0,0,0,0,0]);
    const [warm,cool,unchanged,dielectric,uncoated]=a.bounce;
    assert.ok(warm[1]>0.25 && warm[1]>4*warm[3] && cool[3]>0.25 && cool[3]>4*cool[1],
      `expected the reflected metal to pick up the polished floor tint: ${warm} / ${cool}`);
    assert.equal(cool[0],warm[0]+1);
    assert.deepEqual(unchanged,cool);
    assert.ok(dielectric[1]>0 && dielectric[1]<warm[1]);
    assert.equal(uncoated[1],0);
    assert.equal(uncoated[0],dielectric[0]+1);
    const {solo}=a;
    assert.equal(solo.bytes,solo.allocated);
    assert.equal(solo.mirror.volumeFrames,undefined);
    assert.deepEqual([solo.samples,solo.probes,solo.mirror.shadowFrames],[0,0,0]);
    assert.deepEqual(result.waves.map(r=>r.frames),[1,1,2,2,2]);
    assert.deepEqual(result.waves.map(r=>r.cache),[0,0,193*193*24,0,0]);
    const [start,paused,moving]=result.waves;
    assert.equal(new Set(start.layers.map(layer=>layer[1])).size,4,'distinct focal planes');
    for(const [i,[lo,hi,mean]] of start.layers.entries()){
      assert.ok(lo<1 && hi>1 && Math.abs(mean-1)<0.2,`layer ${i} concentrates and conserves light`);
      assert.deepEqual(paused.layers[i],start.layers[i]);
      assert.notDeepEqual(moving.layers[i],paused.layers[i]);
    }
    assert.ok(start.layers[2][0]<0.7 && start.layers[2][1]>1.4);
    assert.equal(moving.samples,24,'one diffuse batch per pool update across both submissions');
    const {clearPool:pool,coveredPool:roof,refraction}=result;
    assert.deepEqual(result.fill.map(c=>c*2),result.bright,'exposure scales cached sky irradiance');
    assert.ok(result.fill.every(c=>c>0 && c<1));
    const [centered,reused,panned]=result.turns;
    assert.deepEqual(centered,reused);
    assert.ok(Math.abs(centered[0]-0.5)<0.001 && Math.abs(panned[0]-0.5)>0.1);
    for(const hit of [centered,panned])assert.ok(Math.abs(hit[3]-0.5)<0.01,'same triangle in the reflected view');
    assert.equal(panned[4],reused[4]+1);
    assert.equal(panned[5],reused[5],'panning leaves the light view intact');
    const wetTurns=result.submergedTurns;
    assert.ok(wetTurns[0][2]>0 && Math.abs(wetTurns[0][5]-0.5)<0.001);
    assert.deepEqual(wetTurns.map(r=>r[0]-wetTurns[0][0]),[0,0,0,0,1,2,3]);
    assert.deepEqual(wetTurns.map(r=>r[1]-wetTurns[0][1]),[0,0,1,2,3,4,5]);
    for(const row of wetTurns.slice(1,4))assert.deepEqual(row.slice(2),wetTurns[0].slice(2));
    const exposed=pool.slice(72),covered=roof.slice(72);
    const slope=v=>Math.hypot(v[0],v[2]);
    assert.equal(exposed[3],0);
    assert.equal(covered[3],1);
    assert.ok(slope(covered)>0 && slope(covered)<0.12*slope(exposed));
    assert.notDeepEqual(covered,result.sheltered,'residual ripples still travel');
    assert.ok(slope(result.partial)>slope(covered) && slope(result.partial)<slope(exposed));
    assert.deepEqual(result.skylight,exposed,'glass alone does not qualify as an opaque ceiling');
    assert.deepEqual(result.indoorTrail,result.trails[0],'shelter damps wind but preserves the wake');
    assert.deepEqual(refraction.map(row=>row[0]),[1,1,1,2,2,3,3],'only refresh complete, changed submerged views');
    const [first,,cutout,restored,dry,raised,removed]=refraction;
    assert.ok(first[1]>0 && first[2]===0 && first[3]===0 && Math.abs(first[4]-.5)<.001);
    assert.equal(first[5],0,'nearer room panels occlude the submerged prop');
    assert.ok(first[6]===1 && first[7]>first[8],'the resolved surface sees the red prop');
    assert.equal(cutout[6],0,'incomplete views keep ordinary blending');
    assert.equal(restored[4],first[4]);
    assert.ok(Math.abs(raised[4]-.25)<.001);
    for(const row of [dry,removed])assert.deepEqual(row.slice(1,5),[0,0,0,0],'no stale underwater silhouette');
    assert.ok(pool.every(Number.isFinite) && roof.every(Number.isFinite));
    assert.ok(a.uplight[8]>.95 && Math.abs(a.uplight[9]-.036)<.001 && a.uplight[10]===1 && a.uplight[11]===0,
      'resolved seam survives while the compressed axis converges to mean coverage '+a.uplight.slice(8,12));
    assert.ok(pool[76]>0 && pool[76]<=1,'an exposed part of the rim carries a thin film');
    assert.deepEqual(pool.slice(77),[0,0,0],'the film excludes elevated surfaces, the water and distant ground');
    assert.ok(pool[2]>roof[2]+0.001,'a solid roof blocks the underwater sun shaft '+[pool[2],roof[2]]);
    assert.deepEqual(roof.slice(20,23),[0,0,0],'opaque cover blocks all wavelengths');
    assert.ok(pool[4]-pool[0]<pool[6]-pool[2],'red attenuates more than blue');
    assert.ok(a.wetMirror[0].every(v=>v>0));
    assert.deepEqual(a.wetMirror[1],a.wetMirror[0],'the reflected wet segment is filtered only by water_column');
    assert.deepEqual(a.absorption.map(v=>v[0]),[8,16,8,8,8,16]);
    for(const [j,[, ...v]] of a.absorption.entries()){
      const ratio=[1,1,.5,1,0,0][j];
      for(const [c,tint] of [.25,.5,0].entries()){
        const trans=tint**ratio;
        assert.ok(Math.abs(v[4+c]-v[c]-trans**2)<2e-6,'two wet units between the eye and object');
        assert.ok(Math.abs(v[16+c]-trans)<2e-6,'only one of four units is submerged');
        assert.ok(Math.abs(v[20+c]-.96*Math.sqrt(trans))<2e-6,'one crossing and half a wet unit');
        assert.equal(v[8+c],1);
        assert.equal(v[24+c],1);
      }
      if(ratio)assert.ok(v[28]>0 && v[30]===0,'underwater chart paths honor complete absorption');
      if(ratio)assert.equal(v[2],0,'fully absorbed blue cannot reappear in the sun shaft');
      else assert.deepEqual(v.slice(0,3),[0,0,0],'a clear volume adds no procedural haze');
    }
    assert.deepEqual(a.resetPool,pool.slice(0,12),'the default pool regains its original tint');
    assert.deepEqual(pool.slice(8,11),[1,1,1],'a ray alongside the pool remains dry');
    assert.deepEqual(pool.slice(12,16),[0.25,0.5,0.25,0.75],'both bottom and side walls limit the water path');
    assert.ok(Math.abs(pool[16]-((1.333-1)/(1.333+1))**2)<1e-6);
    assert.equal(pool[17],1,'a grazing ray from inside reflects completely');
    assert.ok(pool[22]>0.1 && result.shelfPool[23]>0.1);
    assert.deepEqual(result.shelfPool.slice(20,23),[0,0,0],'a submerged shelf blocks the floor but not the water above it');
    assert.ok(pool[24]>0 && pool[26]>0,'sunlight returns to a downward-facing receiver');
    assert.deepEqual(roof.slice(24,27),[0,0,0],'the roof blocks reflected sunlight');
    assert.deepEqual(pool.slice(27,29),[0,0],'no return on back faces or outside the pool');
    assert.ok(pool[29]>0 && roof[29]===0,'the lit pool bed illuminates submerged undersides');
    assert.equal(result.blackBed,0,'a black bed absorbs sunlight');
    assert.equal(result.noBed,0,'open water has no bed to return light');
    assert.equal(pool[30],1,'unit flux at entry');
    assert.ok(Math.abs(pool[31]-0.05969)<0.0001,'unpolarized water reflectance at 60 degrees');
    assert.equal(pool[32],-1,'empty reflection has no prop depth');
    assert.ok(pool[35]>0 && pool[35]<=12,'the finite source bounds the specular peak');
    assert.ok(pool[36]===1 && pool[37]>0.5 && pool[37]<1,'reflection either side of the critical angle');
    assert.ok(pool[38]<1e-5 && Math.abs(pool[39])<1e-5,'resolve each layer and interpolate between depths');
    for(const [hit,f] of [[result.nearMirror,0.2],[result.farMirror,0.5]]){
      assert.ok(Math.abs(hit[0]-f)<0.005,'captured projective depth');
      assert.ok(Math.abs(hit[1]-f*0.1/6)<0.0002,'distortion follows reflected depth');
      assert.ok(Math.abs(hit[2]-Math.hypot(0.1,0.5,2)*f/(1-f))<0.04,'second water segment stops at the prop');
    }
    assert.ok(result.bentPane[0]>0 && result.bentPane[2]===0,'the refracted ray crosses the red pane');
    assert.ok(Math.abs(a.dimPane[0]/result.bentPane[0]-.5)<1e-5,'half the red transmission still reaches the bed');
    assert.deepEqual(a.dimPane.slice(1),[0,0]);
    assert.ok(result.straightPane[2]>0,'a pane on the straight continuation misses the refracted ray');
    const [sx,sy,sz,path,flux,edge,outside,below,up,side,tilted,air]=result.oblique;
    assert.ok(Math.abs(sx-Math.SQRT1_2/1.333)<1e-5 && Math.abs(Math.hypot(sx,sy,sz)-1)<1e-6);
    assert.ok(Math.abs(path*sy-0.75)<1e-6 && Math.abs(flux-Math.SQRT1_2)<1e-6);
    assert.deepEqual([edge,outside,below,air],[0,0,0,0],'both ends of the wet segment must fit in the pool');
    assert.ok(tilted>0 && Math.abs(side/up-sx/sy)<1e-5,'a slope facing away from the air ray receives the bent light');
    for(const i of [0,2]){
      assert.ok(result.blockers[i]<up*0.05 && result.blockers[i+1]>up*0.95,'prop shadow follows the bent sun column');
    }
    const [tx,ty,sharp,peak,wx,wy,wide,broad,ax,ay,across,along]=pool.slice(52);
    assert.ok(Math.hypot(tx,ty)>0 && sharp===0 && peak>broad && broad>0,'resolved ripples have sharper glints');
    assert.deepEqual([wx,wy],[0,0]);
    const energy=0.5*(0.027**2+0.024**2+0.025**2+0.018**2);
    assert.ok(Math.abs(wide-energy)<1e-8 && Math.abs(along-wide)<1e-8,'unresolved bands transfer their slope variance');
    const [box,closeLoss,unresolved,glint]=result.area.glint;
    assert.ok(box>0 && closeLoss===0 && unresolved===wide,'only unresolved ripples need a cap correction');
    // Integrate the capped projected lobe by midpoint quadrature. Use
    // u=sin(theta) to sample the narrow peak densely at normal incidence.
    const scale=((1-0.75019)/(1+0.75019))**2/(4*Math.PI);
    const glintIntegral=width=>{
      let sum=0;
      for(let j=0;j<4096;j++){
        const u=(j+0.5)/4096;
        sum+=2*u*Math.min(12,scale*width/(width+(1-width)*u*u)**2);
      }
      return sum/4096;
    };
    const filteredWidth=0.00005+wide;
    assert.ok(Math.abs(glint*filteredWidth/scale-glintIntegral(0.00005)/glintIntegral(filteredWidth))<0.001,
      'transferring slope variance cannot recover light removed by the glint cap');
    assert.ok(Math.abs(broad*(0.00022+wide)/scale-1)<0.001,'an unclipped lobe keeps its energy');
    // Elongate only along U. The (9,-72) band remains resolved across V.
    assert.ok(across>0 && across<wide && Math.abs(ay/ax+8)<1e-4);
    for(const [active,paused,expired] of result.trails){
      assert.deepEqual(active,paused,'a second view at the same instant leaves the wake alone');
      assert.deepEqual(expired.slice(4),[0,0,0,0.5],'no residual slope or foam, subpixel pores average out');
      assert.ok(Math.hypot(...active.slice(4,6))>0.01,'all moving contacts radiate waves');
    }
    const [forward,reverse,vertical,slow]=result.trails.map(row=>row[0]);
    assert.ok(forward[0]>0.5 && forward[1]<0.2 && reverse[1]>0.5 && reverse[0]<0.2,'crest follows heading');
    assert.ok(Math.abs(forward[2]-3)<1e-5 && Math.abs(reverse[2]+3)<1e-5 && forward[3]===0);
    for(const row of [slow,vertical])assert.deepEqual([row[0],row[1],row[6]],[0,0,0]);
  }finally{await chrome.close();}
});
