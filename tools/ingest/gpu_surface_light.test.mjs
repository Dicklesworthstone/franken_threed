import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createSurfaceLight,roomCandidate} from './gpu_surface_light.mjs';
import * as THREE from '../../upstream/three.js/build/three.core.js';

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

// Run with F3D_SURFACE_GPU=1 to read the production light buffer in Chrome.
if(process.env.F3D_SURFACE_GPU==='1')test('WebGPU transport preserves daylight, blocks flashlight spill and invalidates edits',async()=>{
  const {launchChromeWebGpuSession}=await import('../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs');
  const chrome=await launchChromeWebGpuSession({requireHardware:true});
  const url=file=>'data:text/javascript;base64,'+readFileSync(new URL(file,import.meta.url)).toString('base64');
  try{
    const result=await chrome.evaluate(`(async()=>{
      const T=await import("${url('../../upstream/three.js/build/three.core.js')}");
      const {createSurfaceLight}=await import("${url('./gpu_surface_light.mjs')}");
      const {device,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const {floor,wall,scene}=(${interior})(T);
      const owner=createSurfaceLight(device);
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
        enc.copyBufferToBuffer(buffer,(8*4+32*32)*4+136*48,read,0,48);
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
      buffer.destroy();
      return {lit,off,blocked,settled,moved,turn,edit,uncapturedErrors};
    })()`);
    console.log(JSON.stringify({adapter:chrome.adapterInfo,...result}));
    const {lit,off,blocked,settled,moved,turn,edit}=result;
    assert.deepEqual(result.uncapturedErrors,[]);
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
  }finally{await chrome.close();}
});
