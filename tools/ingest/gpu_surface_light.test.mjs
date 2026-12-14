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
      const owner=createSurfaceLight(device,{glazing:true});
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
      buffer.destroy();
      // A triangle above a negatively scaled floor reflects at its center.
      // Only a partition on the real half of the path should hide it.
      scene.remove(glass,glass2);
      floor.scale.x=-1;
      scene.updateMatrixWorld();
      const reflected=createSurfaceLight(device,{glossy:true});
      const resources=[];
      reflected.allocate(r=>{resources.push(r);return r;});
      const texture=resources.find(r=>r.format==='rgba16float');
      const vertices=new Float32Array([-1,0,-2,1,0,-2,0,2,-2]);
      const vbo=device.createBuffer({size:vertices.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
      device.queue.writeBuffer(vbo,0,vertices);
      const prop=new T.Mesh(new T.BufferGeometry(),wall.material);
      prop.geometry.setAttribute('position',new T.BufferAttribute(vertices,3));
      const layout={layouts:[{arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]};
      const read=device.createBuffer({size:256,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      async function reflection(x){
        reflected.update(scene.children,[sun],[x,1,2]);
        reflected.collect({count:3,first:0,vertexBuffers:[vbo]},prop,layout,prop.matrixWorld.elements,[1,1,1,1]);
        const enc=device.createCommandEncoder();
        reflected.encode(enc);
        enc.copyTextureToBuffer({texture,origin:[256,256]}, {buffer:read,bytesPerRow:256},[1,1]);
        device.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const alpha=new Uint16Array(read.getMappedRange())[3];
        read.unmap();
        return [alpha,reflected.diagnostics.mirror.frames];
      }
      const mirror=[await reflection(0),await reflection(0),await reflection(0.00001),await reflection(-0.00001)];
      scene.add(barrier);
      mirror.push(await reflection(0));
      for(const r of [...resources,read,vbo])r.destroy();
      return {lit,off,blocked,settled,moved,turn,edit,split,red,blue,stale,green,dark,transmitted,mirror,shafts,uncapturedErrors};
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
    assert.deepEqual(result.mirror.map(([a,f])=>[a>0,f]),[[true,1],[true,1],[true,2],[true,3],[false,4]]);
  }finally{await chrome.close();}
});
