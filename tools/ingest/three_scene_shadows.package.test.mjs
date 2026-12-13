/** Run the real package builder and relocated modules against a recording device.
 * Browser pixel and native device checks are separate. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs/promises';
import {registerHooks} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import * as three from '../../upstream/three.js/build/three.module.js';
import {buildAnimation} from './build_animation.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
async function fixture(){
  const root=await fs.mkdtemp(path.join(os.tmpdir(),'f3d-source-shadow-package-'));
  const entry=path.join(root,'input.gltf');
  await fs.writeFile(entry,JSON.stringify({asset:{version:'2.0'},nodes:[{}]}));
  return {root,entry,buildAnimation};
}
test('source packages include exact shadow/scene bytes in the bounded artifact manifest',async()=>{
  const h=await fixture(),out=path.join(h.root,'out');
  const result=h.buildAnimation(h.entry,out,{webgpu:true,threeScene:true});
  for(const name of ['three_scene.mjs','three_shadows.mjs']){
    const bytes=await fs.readFile(path.join(out,name));assert.deepEqual(bytes,await fs.readFile(new URL(name,import.meta.url)));
    const artifact=result.artifacts.find(a=>a.file===name);assert.equal(artifact.bytes,bytes.length);assert.equal(artifact.sha256,hash(bytes));
  }
  assert.ok(result.emittedFiles.includes('animation_shadow.mjs'));
  assert.ok(!result.emittedFiles.includes('gpu_compute_pmrem.mjs'));
  assert.equal(result.accelerationClaim,false);
  const manifest=JSON.parse(await fs.readFile(path.join(out,'manifest.json'),'utf8'));
  assert.deepEqual(manifest.artifacts,result.artifacts);
});
for(const environment of [false,true]){
  test(`relocated GPU entry activates source shadows without toolkit access (environment=${environment})`,async t=>{
    const h=await fixture(),out=path.join(h.root,'out'),moved=path.join(h.root,'deployed');
    const result=h.buildAnimation(h.entry,out,{webgpu:true,threeScene:true,environment});
    await fs.rename(out,moved);
    const prefix=pathToFileURL(await fs.realpath(moved)+path.sep).href;
    const hooks=registerHooks({resolve(name,context,next){
      const result=next(name,context);
      if(context.parentURL?.startsWith(prefix))assert.ok(result.url.startsWith(prefix),result.url);
      return result;
    }});
    t.after(()=>hooks.deregister());
    const module=await import(pathToFileURL(path.join(moved,'gpu_playback.mjs')));
    const device=geometryDevice();assert.equal(device.buffers.length,0);
    const scene=await module.createGpuThreeScene(device,new three.Scene(),{three,shadow:{}});
    assert.equal(device.buffers.length,1);assert.equal(scene.diagnostics.shadowBytes,0);
    assert.equal(scene.diagnostics.colorPasses,0);await scene.whenIdle();scene.dispose();
    if(environment){
      const bytes=await fs.readFile(path.join(moved,'gpu_compute_pmrem.mjs'));
      assert.equal(hash(bytes),result.artifacts.find(a=>a.file==='gpu_compute_pmrem.mjs').sha256);
      const {extractDominantSunLight}=await import(pathToFileURL(path.join(moved,'gpu_compute_pmrem.mjs')));
      const light=new three.DirectionalLight();
      light.position.set(0,0,5);
      assert.deepEqual(extractDominantSunLight([light]).sunDirection,[0,0,1]);
    }
    // Exercise the actual relocated composition helper too, not a stub export.
    const {withThreeShadowReceivers}=await import(pathToFileURL(path.join(moved,'three_shadows.mjs')));
    const frames=[],renderer={disposed:false,drawCallCount:1,render:f=>frames.push(f)};
    withThreeShadowReceivers(renderer).render({draws:[{receiveShadow:true},{receiveShadow:false}],shadow:{map:{}},loadOp:'clear'});
    assert.equal(frames.length,2);assert.equal(frames[1].loadOp,'load');assert.equal(frames[1].depthLoadOp,'load');assert.equal(frames[1].shadow,null);
  });
  test(`package output budget includes lazy shadow bytes before publication (environment=${environment})`,async()=>{
    const h=await fixture(),out=path.join(h.root,'out');
    const options={webgpu:true,threeScene:true,environment};
    const full=h.buildAnimation(h.entry,out,options);
    const exact=h.buildAnimation(h.entry,path.join(h.root,'exact'),{...options,maxBytes:full.outputBytes});
    assert.equal(exact.outputBytes,full.outputBytes);
    const short=path.join(h.root,'too-small');
    assert.throws(()=>h.buildAnimation(h.entry,short,{...options,maxBytes:full.outputBytes-1}),{code:'GLTF_ANIMATION_LIMIT'});
    await assert.rejects(fs.stat(short),{code:'ENOENT'});
  });
}
test('CPU and ordinary GPU packages remain independent of source-shadow modules',async()=>{
  const h=await fixture();
  for(const options of [{webgpu:false},{webgpu:true},{webgpu:true,environment:true}]){
    const suffix=options.environment?'environment':String(options.webgpu);
    const a=path.join(h.root,'a'+suffix),b=path.join(h.root,'b'+suffix);
    const implicit=h.buildAnimation(h.entry,a,options),explicit=h.buildAnimation(h.entry,b,{...options,threeScene:false});
    assert.ok(!implicit.emittedFiles.includes('gpu_compute_pmrem.mjs'));
    assert.deepEqual(implicit.artifacts,explicit.artifacts);
    assert.ok(!implicit.emittedFiles.includes('three_shadows.mjs'));assert.ok(!implicit.emittedFiles.includes('three_scene.mjs'));
    for(const name of implicit.emittedFiles)assert.deepEqual(await fs.readFile(path.join(a,name)),await fs.readFile(path.join(b,name)));
  }
});
