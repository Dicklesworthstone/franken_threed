import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {before,test} from 'node:test';
import {rollup} from 'rollup';
import {marchingCubesRollupPlugin} from './marching_cubes_rollup.mjs';
import {specializeSkinnedBounds} from './skinned_bounds_specialization.mjs';
import {buildApplication} from './build_application.mjs';
import * as reference from '../../upstream/three.js/build/three.core.js';

const upstream=fileURLToPath(new URL('../../upstream/three.js/',import.meta.url));
const constructors={SkinnedMesh:'objects/SkinnedMesh.js',Bone:'objects/Bone.js',Skeleton:'objects/Skeleton.js',
  BufferGeometry:'core/BufferGeometry.js',BufferAttribute:'core/BufferAttribute.js',Matrix4:'math/Matrix4.js',
  Vector3:'math/Vector3.js',Vector4:'math/Vector4.js',Box3:'math/Box3.js',Sphere:'math/Sphere.js',
  InterleavedBuffer:'core/InterleavedBuffer.js',InterleavedBufferAttribute:'core/InterleavedBufferAttribute.js'};
function make(api,count=9) {
  const geometry=new api.BufferGeometry(),positions=[],indices=[],weights=[];
  for(let i=0;i<count;i++) {
    positions.push((i-3)/7,Math.sin(i)/3,i%3-1);indices.push(0,1,0,1);
    weights.push(i%2?.25:0,.8,-.15,.5);
  }
  geometry.setAttribute('position',new api.BufferAttribute(new Float64Array(positions),3));
  geometry.setAttribute('skinIndex',new api.BufferAttribute(new Uint16Array(indices),4));
  geometry.setAttribute('skinWeight',new api.BufferAttribute(new Float32Array(weights),4));
  const bones=[new api.Bone(),new api.Bone()];bones[0].add(bones[1]);bones[1].position.set(.5,1,-.25);
  bones[0].updateMatrixWorld(true);
  const mesh=new api.SkinnedMesh(geometry),skeleton=new api.Skeleton(bones);
  mesh.bind(skeleton,new api.Matrix4());
  bones[0].rotation.set(.2,.3,-.1);bones[1].scale.set(-.7,1.4,.8);bones[0].updateMatrixWorld(true);
  return mesh;
}
function morph(api,mesh,relative=false) {
  const base=mesh.geometry.attributes.position.array,first=new Float64Array(base.length),second=new Float32Array(base.length);
  for(let i=0;i<base.length;i++){first[i]=base[i]+(i%5-2)/7;second[i]=base[i]*.6+(i%3-1)/4;}
  mesh.geometry.morphAttributes.position=[new api.BufferAttribute(first,3),new api.BufferAttribute(second,3)];
  mesh.geometry.morphTargetsRelative=relative;mesh.updateMorphTargets();
  mesh.morphTargetInfluences[0]=1.25;mesh.morphTargetInfluences[1]=-.35;
  return mesh;
}
async function fixture(core=false,options={}) {
  const entry='\0skinned-bounds-fixture',plugin=marchingCubesRollupPlugin(options);
  const source=(core?`import {${Object.keys(constructors)}} from ${JSON.stringify(path.join(upstream,'build/three.core.js'))};`:
    Object.entries(constructors).map(([name,file])=>`import {${name}} from ${JSON.stringify(path.join(upstream,'src',file))};`).join('\n'))+
    `export {${Object.keys(constructors)}};const api={${Object.keys(constructors)}};`+make.toString()+morph.toString()+
    '\nexport const create=count=>make(api,count),withMorphs=(mesh,relative)=>morph(api,mesh,relative),array=(...values)=>[...values];'+
    `export {skinnedBoundsDiagnostics as diagnostics} from ${JSON.stringify('\0f3d-skinned-bounds-adapter')};`;
  const bundle=await rollup({input:entry,plugins:[{name:'skinned-bounds-fixture',resolveId:id=>id===entry?id:null,
    load:id=>id===entry?source:null},plugin]});
  try {
    const {output}=await bundle.generate({format:'es'}),code=output[0].code;
    return {api:await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64')),code,
      report:plugin.api.getSkinnedBoundsReport()};
  }finally{await bundle.close();}
}
let fixtures;
before(async()=>{fixtures=[await fixture(false),await fixture(true)];});
const values=mesh=>({box:mesh.boundingBox&&[...mesh.boundingBox.min,...mesh.boundingBox.max],
  sphere:mesh.boundingSphere&&[...mesh.boundingSphere.center,mesh.boundingSphere.radius]});
function runPair(pair) {for(const mesh of pair){assert.equal(mesh.computeBoundingBox(),undefined);assert.equal(mesh.computeBoundingSphere(),undefined);}assert.deepEqual(values(pair[0]),values(pair[1]));}
const pair=(api,count=9)=>[api.create(count),make(reference,count)];

test('pinned source/core bounds loops execute native kernels and preserve live state and identities',()=>{
  const edited=fs.readFileSync(path.join(upstream,'src/objects/SkinnedMesh.js'),'utf8')+'\n// modified';
  assert.equal(specializeSkinnedBounds(edited,{}).changed,false);
  for(const {api,report}of fixtures) {
    assert.equal(report.compiledModules,1);assert.equal(report.accelerationClaim,false);
    assert.deepEqual(report.modules.filter(x=>x.compiledMethods.length)[0].compiledMethods,
      ['SkinnedMesh.computeBoundingBox','SkinnedMesh.computeBoundingSphere']);
    const meshes=pair(api),identities=[];
    for(let frame=0;frame<5;frame++) {
      for(const mesh of meshes) {
        mesh.skeleton.bones[1].matrixWorld.elements[12]+=.25;
        mesh.skeleton.boneInverses[0].elements[5]-=.025;
        mesh.bindMatrix.elements[3]=frame/100;
        mesh.bindMatrixInverse.elements[12]=frame/7;
        mesh.geometry.attributes.position.array[1]=frame/9;
      }
      runPair(meshes);
      if(frame===0)identities.push(meshes[0].boundingBox,meshes[0].boundingBox.min,meshes[0].boundingBox.max,
        meshes[0].boundingSphere,meshes[0].boundingSphere.center);
      [meshes[0].boundingBox,meshes[0].boundingBox.min,meshes[0].boundingBox.max,
        meshes[0].boundingSphere,meshes[0].boundingSphere.center].forEach((value,index)=>assert.equal(value,identities[index]));
    }
    assert.equal(api.diagnostics(meshes[0]).wasmCalls,10);assert.equal(api.diagnostics(meshes[0]).vertices,90);
  }
});

test('one-page scans carry ordered bounds across windows and charge all vertex and morph loops',async()=>{
  const count=1511,{api}=await fixture(true,{maxMemoryPages:1,maxIterations:count*7});
  for(const relative of [null,false,true]) {
    const meshes=pair(api,count);
    if(relative!==null){api.withMorphs(meshes[0],relative);morph(reference,meshes[1],relative);}
    for(let frame=0;frame<2;frame++) {
      for(const mesh of meshes) {
        mesh.geometry.attributes.position.array[count*3-1]-=500;
        mesh.skeleton.bones[0].matrixWorld.elements[13]+=1;
        if(relative!==null&&frame)mesh.morphTargetInfluences[1]=-0;
      }
      runPair(meshes);
    }
    const stats=api.diagnostics(meshes[0]);
    assert.equal(stats.fallbackCalls,0);
    assert.equal(stats.vertices,4*count);
    assert.equal(stats.wasmCalls,4*(relative===null?3:4));
  }
  const over=pair(api,count+1);api.withMorphs(over[0]);morph(reference,over[1]);
  runPair(over);
  assert.equal(api.diagnostics(over[0]).wasmCalls,0);
  assert.equal(api.diagnostics(over[0]).fallbackCalls,2);

  // An invalid last bone runs the source loop, including its partial sphere.
  const late=pair(api,count),errors=[];
  for(const mesh of late) {
    mesh.geometry.attributes.skinIndex.array[count*4-1]=65535;
    try{mesh.computeBoundingSphere();}catch(error){errors.push([error.name,error.message]);}
  }
  assert.equal(errors.length,2);assert.deepEqual(errors[0],errors[1]);
  assert.deepEqual(values(late[0]),values(late[1]));
  assert.ok(late[0].boundingSphere.radius>0);
  const stats=api.diagnostics(late[0]);
  assert.equal(stats.wasmCalls,2);assert.equal(stats.fallbackCalls,1);assert.equal(stats.vertices,0);
});

test('empty scans and zero/non-normalized weights preserve source semantics',()=>{
  for(const {api}of fixtures) {
    const empty=pair(api,0);for(const mesh of empty){mesh.skeleton=null;mesh.geometry.deleteAttribute('skinIndex');mesh.geometry.deleteAttribute('skinWeight');}
    runPair(empty);assert.deepEqual(values(empty[0]),{box:[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity],sphere:[0,0,0,-1]});
    const meshes=pair(api);for(const mesh of meshes) {
      mesh.geometry.attributes.skinWeight.array.fill(0);mesh.geometry.attributes.skinIndex.array.fill(65535);
    }
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,2);
    for(const mesh of meshes){mesh.geometry.attributes.skinWeight.array[0]=2.5;mesh.geometry.attributes.skinIndex.array[0]=1;}
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,4);
  }
});

test('relative and absolute morphs execute native bounds with live influences, targets and bones',()=>{
  for(const {api}of fixtures)for(const relative of [false,true]) {
    const meshes=pair(api,6);api.withMorphs(meshes[0],relative);morph(reference,meshes[1],relative);
    for(let frame=0;frame<4;frame++) {
      for(const mesh of meshes) {
        mesh.morphTargetInfluences[0]=1.1-frame*.35;mesh.morphTargetInfluences[1]=frame===1?-0:-.15*frame;
        mesh.geometry.morphAttributes.position[0].array[frame]+=frame/9;
        mesh.geometry.attributes.position.array[frame+1]-=frame/17;
        mesh.skeleton.bones[1].matrixWorld.elements[13]+=frame/5;
        mesh.bindMatrix.elements[3]=frame/90;mesh.bindMatrixInverse.elements[14]=frame/8;
      }
      runPair(meshes);
    }
    assert.equal(api.diagnostics(meshes[0]).wasmCalls,8);
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],array=side===0?api.array:(...values)=>values;
      const targets=mesh.geometry.morphAttributes.position;
      mesh.geometry.morphAttributes.position=array(targets[1],targets[0]);
      mesh.morphTargetInfluences=array(-.75,1.8);mesh.geometry.morphTargetsRelative=!relative;
    }
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,10);
  }
});

test('copied meshes retain native morph bounds and custom influence slice runs once',()=>{
  for(const {api}of fixtures) {
    const source=pair(api,4);api.withMorphs(source[0]);morph(reference,source[1]);
    const copied=source.map(mesh=>mesh.clone());runPair(copied);
    assert.equal(api.diagnostics(copied[0]).wasmCalls,2);
    assert.notEqual(copied[0].morphTargetInfluences,source[0].morphTargetInfluences);
    const calls=[0,0];
    for(let side=0;side<2;side++)source[side].morphTargetInfluences.slice=function(){calls[side]++;return [this[1],this[0]];};
    const custom=source.map(mesh=>mesh.clone());runPair(custom);
    assert.deepEqual(calls,[1,1]);assert.equal(api.diagnostics(custom[0]).wasmCalls,0);
  }
});

test('morph scratch publication preserves skipped and empty targets, signed zero and alias feedback',()=>{
  for(const {api}of fixtures) {
    const meshes=pair(api,1),captured=[];api.withMorphs(meshes[0]);morph(reference,meshes[1]);
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],lib=side===0?api:reference,seen={};
      const add=lib.Vector3.prototype.addScaledVector,apply=lib.Vector4.prototype.applyMatrix4;
      lib.Vector3.prototype.addScaledVector=function(value,scale){
        if(value.isVector3){seen.sum=this;seen.point=value;}return add.call(this,value,scale);
      };
      lib.Vector4.prototype.applyMatrix4=function(matrix){if(matrix===mesh.bindMatrix)seen.base=this;return apply.call(this,matrix);};
      try{mesh.computeBoundingBox();}finally{lib.Vector3.prototype.addScaledVector=add;lib.Vector4.prototype.applyMatrix4=apply;}
      assert.ok(seen.sum&&seen.point&&seen.base);captured.push(seen);
    }
    for(const mesh of meshes){mesh.morphTargetInfluences[1]=.55;mesh.geometry.morphAttributes.position[1].array[0]+=1.3;}
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,2);
    const scratch=seen=>[seen.sum.toArray(),seen.point.toArray(),seen.base.toArray()];
    assert.deepEqual(scratch(captured[0]),scratch(captured[1]));
    const previousPoint=captured[0].point.toArray();
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],array=side===0?api.array:(...values)=>values;
      mesh.geometry.morphAttributes.position=array(null,undefined);mesh.morphTargetInfluences=array(0,-0);
    }
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,4);
    assert.deepEqual(captured[0].sum.toArray(),[0,0,0]);assert.deepEqual(captured[0].point.toArray(),previousPoint);
    assert.deepEqual(scratch(captured[0]),scratch(captured[1]));
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],array=side===0?api.array:(...values)=>values;
      mesh.geometry.morphAttributes.position=array();mesh.morphTargetInfluences=array();
      mesh.geometry.attributes.position.array.fill(-0);mesh.geometry.attributes.skinWeight.array.fill(0);
      const matrix=mesh.bindMatrix.elements;matrix[0]=matrix[4]=matrix[8]=1;matrix[12]=-0;
      captured[side].sum.set(2,3,4);
    }
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,6);
    assert.deepEqual(captured[0].sum.toArray(),[0,0,0]);assert.deepEqual(captured[0].point.toArray(),previousPoint);
    assert.equal(Object.is(captured[0].base.x,0),true);assert.deepEqual(scratch(captured[0]),scratch(captured[1]));
    for(let side=0;side<2;side++){meshes[side].morphTargetInfluences=null;captured[side].sum.set(7,8,9);}
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,8);
    assert.deepEqual(captured[0].sum.toArray(),[7,8,9]);assert.equal(Object.is(captured[0].base.x,-0),true);
    assert.deepEqual(scratch(captured[0]),scratch(captured[1]));
    api.withMorphs(meshes[0]);morph(reference,meshes[1]);
    for(let side=0;side<2;side++) {
      meshes[side].geometry.attributes.skinWeight.array.fill(.25);
      meshes[side].boundingBox.min=captured[side].sum;meshes[side].boundingSphere.center=captured[side].point;
    }
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,8);
    assert.deepEqual(scratch(captured[0]),scratch(captured[1]));
  }
});

test('morph getters, custom methods and unsupported storage retain exact effects and partial results',()=>{
  for(const {api}of fixtures)for(const mode of ['target-getter','influence-getter','relative-getter','skipped-getter',
    'short-target','short-influences','normalized','interleaved','method']) {
    const meshes=pair(api,4),logs=[[],[]],errors=[];
    api.withMorphs(meshes[0]);morph(reference,meshes[1]);
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],lib=side===0?api:reference,targets=mesh.geometry.morphAttributes.position;
      const influences=mesh.morphTargetInfluences,attribute=targets[0];
      if(mode==='target-getter') {
        const value=targets[1];Object.defineProperty(targets,1,{configurable:true,get(){
          logs[side].push('target');if(logs[side].length===3)throw new RangeError('morph stop');return value;
        }});
      }
      if(mode==='influence-getter')Object.defineProperty(influences,0,{configurable:true,get(){logs[side].push('influence');return 1.25;}});
      if(mode==='relative-getter')Object.defineProperty(mesh.geometry,'morphTargetsRelative',{configurable:true,get(){logs[side].push('relative');return false;}});
      if(mode==='skipped-getter') {
        influences[0]=-0;Object.defineProperty(targets,0,{configurable:true,get(){logs[side].push('skipped');return null;}});
      }
      if(mode==='short-target')targets[0]=new lib.BufferAttribute(new Float64Array([1,2,3]),3);
      if(mode==='short-influences')influences.length=1;
      if(mode==='normalized')attribute.normalized=true;
      if(mode==='interleaved')targets[0]=new lib.InterleavedBufferAttribute(new lib.InterleavedBuffer(attribute.array,3),3,0);
      if(mode==='method'){const original=attribute.getX;attribute.getX=function(index){logs[side].push(index);return original.call(this,index)*2;};}
      try{mesh.computeBoundingBox();mesh.computeBoundingSphere();}catch(error){errors[side]=[error.name,error.message];}
    }
    assert.deepEqual(values(meshes[0]),values(meshes[1]),mode);assert.deepEqual(logs[0],logs[1],mode);assert.deepEqual(errors[0],errors[1],mode);
    assert.equal(api.diagnostics(meshes[0]).wasmCalls,0,mode);
  }
});

test('unwitnessed morphs, normalized/interleaved attributes, overrides and invalid indices retain exact source effects',()=>{
  for(const {api}of fixtures)for(const mode of ['morph','normalized','interleaved','override','invalid']) {
    const meshes=pair(api),logs=[[],[]],errors=[];
    for(let side=0;side<2;side++) {
      const mesh=meshes[side],lib=side===0?api:reference,attribute=mesh.geometry.attributes.position;
      if(mode==='morph') {mesh.geometry.morphAttributes.position=[attribute.clone()];mesh.morphTargetInfluences=[.35];}
      if(mode==='normalized')mesh.geometry.attributes.skinWeight.normalized=true;
      if(mode==='interleaved')mesh.geometry.setAttribute('position',new lib.InterleavedBufferAttribute(new lib.InterleavedBuffer(attribute.array,3),3,0));
      if(mode==='override') {const original=mesh.getVertexPosition;mesh.getVertexPosition=function(i,target){logs[side].push(i);if(i===3)throw new RangeError('vertex stop');return original.call(this,i,target);};}
      if(mode==='invalid')mesh.geometry.attributes.skinIndex.array[7]=65535;
      try{mesh.computeBoundingBox();mesh.computeBoundingSphere();}catch(error){errors[side]=[error.name,error.message];}
    }
    assert.deepEqual(values(meshes[0]),values(meshes[1]));assert.deepEqual(logs[0],logs[1]);assert.deepEqual(errors[0],errors[1]);
    assert.equal(api.diagnostics(meshes[0]).wasmCalls,0,mode);
  }
});

test('private skinning and sphere scratch state survives native runs and alias feedback falls back',()=>{
  for(const {api}of fixtures) {
    const meshes=pair(api),captured=[];
    for(let side=0;side<2;side++) {
      const lib=side===0?api:reference,seen={vectors:[],matrix:null},restores=[];
      for(const [Class,name]of [[lib.Vector3,'fromBufferAttribute'],[lib.Vector3,'subVectors'],
        [lib.Vector4,'fromBufferAttribute'],[lib.Vector4,'applyMatrix4'],[lib.Matrix4,'multiplyMatrices']]) {
        const original=Class.prototype[name];
        Class.prototype[name]=function(...args){if(Class===lib.Matrix4)seen.matrix=this;else if(!seen.vectors.includes(this))seen.vectors.push(this);return original.apply(this,args);};
        restores.push(()=>{Class.prototype[name]=original;});
      }
      try{meshes[side].computeBoundingBox();meshes[side].computeBoundingSphere();}finally{for(const restore of restores)restore();}
      captured.push(seen);
    }
    for(const mesh of meshes)mesh.skeleton.bones[1].matrixWorld.elements[14]+=2;
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,2);
    assert.deepEqual(captured[0].vectors.map(v=>v.toArray()),captured[1].vectors.map(v=>v.toArray()));
    assert.deepEqual(captured[0].matrix.elements,captured[1].matrix.elements);
    for(let side=0;side<2;side++)meshes[side].skeleton.boneInverses[0]=captured[side].matrix;
    runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,2);
  }
});

test('inherited accessors and modified generator iteration perform only original-source observations',()=>{
  for(const {api}of fixtures)for(const mode of ['isVector4','morphTargetInfluences','position','iterator']) {
    const meshes=pair(api),counts=[];let calls=0;
    if(mode==='morphTargetInfluences')for(const mesh of meshes)delete mesh.morphTargetInfluences;
    const generator=Object.getPrototypeOf(Object.getPrototypeOf(api.Vector3.prototype[Symbol.iterator].call(new api.Vector3())));
    const target=mode==='iterator'?generator:Object.prototype,key=mode==='iterator'?'next':mode;
    const original=Object.getOwnPropertyDescriptor(target,key);
    try {
      Object.defineProperty(target,key,mode==='iterator'?{...original,value:function(...args){calls++;return original.value.apply(this,args);}}:
        {configurable:true,get(){calls++;return mode==='isVector4'?false:undefined;}});
      for(const mesh of meshes){calls=0;mesh.computeBoundingBox();mesh.computeBoundingSphere();counts.push(calls);}
    }finally{if(original)Object.defineProperty(target,key,original);else delete target[key];}
    assert.equal(counts[0],counts[1]);assert.ok(counts[0]>0,mode);assert.deepEqual(values(meshes[0]),values(meshes[1]));
    assert.equal(api.diagnostics(meshes[0]).wasmCalls,0,mode);
  }
});

test('an incompatible native-looking generator next before module initialization cannot authorize a kernel',async()=>{
  const generator=Object.getPrototypeOf(Object.getPrototypeOf((function*(){})())),original=Object.getOwnPropertyDescriptor(generator,'next');
  const arrayNext=Object.getPrototypeOf([][Symbol.iterator]()).next;
  let api;
  try {
    Object.defineProperty(generator,'next',{...original,value:arrayNext});
    api=await import('data:text/javascript;base64,'+Buffer.from(fixtures[1].code+'\n// foreign iterator next').toString('base64'));
    const meshes=pair(api),errors=[];
    for(const mesh of meshes)try{mesh.computeBoundingBox();}catch(error){errors.push([error.name,error.message]);}
    assert.equal(errors.length,2);assert.deepEqual(errors[0],errors[1]);assert.equal(api.diagnostics(meshes[0]).wasmCalls,0);
    assert.deepEqual(meshes[0].boundingBox.min.toArray(),meshes[1].boundingBox.min.toArray());
  }finally{Object.defineProperty(generator,'next',original);}
});

test('an async-generator intrinsic substituted before import is refused without an unhandled rejection',async()=>{
  const generator=Object.getPrototypeOf(Object.getPrototypeOf((function*(){})())),original=Object.getOwnPropertyDescriptor(generator,'next');
  const asyncNext=Object.getPrototypeOf(Object.getPrototypeOf((async function*(){})())).next;
  let api;
  try {
    Object.defineProperty(generator,'next',{...original,value:asyncNext});
    api=await import('data:text/javascript;base64,'+Buffer.from(fixtures[1].code+'\n// asynchronous iterator next').toString('base64'));
  }finally{Object.defineProperty(generator,'next',original);}
  await new Promise(resolve=>setImmediate(resolve));
  const meshes=pair(api);runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,0);
});

test('cold no-Wasm imports retain both source methods',async()=>{
  const original=Object.getOwnPropertyDescriptor(globalThis,'WebAssembly');
  try {
    Object.defineProperty(globalThis,'WebAssembly',{configurable:true,writable:true,value:undefined});
    const api=await import('data:text/javascript;base64,'+Buffer.from(fixtures[1].code+'\n// cold no Wasm').toString('base64'));
    const meshes=pair(api);runPair(meshes);assert.equal(api.diagnostics(meshes[0]).wasmCalls,0);
  }finally{Object.defineProperty(globalThis,'WebAssembly',original);}
});

test('ordinary relocated application reports and executes skinned bounds with matching no-Wasm output',async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'f3d-skinned-bounds-')),entry=path.join(root,'main.mjs'),out=path.join(root,'out');
  fs.writeFileSync(entry,`import * as api from 'three';${make.toString()}${morph.toString()}
    const mesh=morph(api,make(api,5),true);mesh.computeBoundingBox();mesh.computeBoundingSphere();
    export const result={box:[...mesh.boundingBox.min,...mesh.boundingBox.max],sphere:[...mesh.boundingSphere.center,mesh.boundingSphere.radius]};`);
  const built=await buildApplication(entry,out,{specializeNumeric:true,packageRootUrl:pathToFileURL(upstream+path.sep).href});
  const report=JSON.parse(fs.readFileSync(path.join(out,fs.readdirSync(out).find(name=>name.includes('numeric')&&name.endsWith('.json'))),'utf8'));
  assert.equal(report.libraryKernels.skinnedBounds.compiledModules,1);
  const moved=path.join(root,'relocated');fs.renameSync(out,moved);
  const url=pathToFileURL(path.join(moved,built.entryFiles[0])).href;
  const results=[];
  for(const disabled of [false,true]) {
    const script=(disabled?'globalThis.WebAssembly=undefined;':'')+`console.log(JSON.stringify((await import(${JSON.stringify(url)})).result));`;
    const child=spawnSync(process.execPath,['--max-old-space-size=256','--input-type=module','-e',script],{encoding:'utf8',timeout:30000});
    assert.equal(child.status,0,child.stderr);results.push(JSON.parse(child.stdout.trim()));
  }
  const expected=morph(reference,make(reference,5),true);expected.computeBoundingBox();expected.computeBoundingSphere();
  assert.deepEqual(results,[values(expected),values(expected)]);
});
