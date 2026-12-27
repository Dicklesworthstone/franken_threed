/** Opt-in library-kernel recognition in the real Rollup module graph. */
import fs from 'node:fs';
import {withNormalClassIndex} from './geometry_normals_compile.mjs';
import {EVENT_DISPATCHER_SOURCE_BLOB,marchingCubesStages,sourceBlob,specializeMarchingCubesModule,specializeMarchingCubesBase} from './marching_cubes_specialization.mjs';
import {specializeMarchingCubesBallLoops} from './marching_cubes_ball_loops.mjs';
import {addNumericAllocations,geometryNormalSourceRole,specializeGeometryNormals} from './geometry_normals_specialization.mjs';
import {specializeMatrixMultiply} from './matrix_multiply_specialization.mjs';
import {specializeTransformBatch,transformBatchSourceRole} from './transform_batch_specialization.mjs';
import {specializeEulerUpdateBase,specializeEulerUpdateLoops} from './euler_update_specialization.mjs';
import {instancedMatrixSourceRole,specializeInstancedMatrixBase,specializeInstancedMatrixLoops} from './instanced_matrix_update_specialization.mjs';
import {geometryTransformSourceRole,specializeGeometryTransforms} from './geometry_transforms_specialization.mjs';
import {specializeQuaternionFlat} from './quaternion_flat_specialization.mjs';
import {geometryBoundsSourceRole,specializeGeometryBounds} from './geometry_bounds_specialization.mjs';
import {specializeGeometryTangents} from './geometry_tangents_specialization.mjs';
import {animationInterpolantSourceRole,specializeAnimationInterpolants} from './animation_interpolants_specialization.mjs';
import {propertyMixerSourceRole,specializePropertyMixer} from './property_mixer_specialization.mjs';
import {skeletonUpdateSourceRole,specializeSkeletonUpdate,specializeSkeletonArrayWitnesses} from './skeleton_update_specialization.mjs';
import {skinnedBoundsSourceRole,specializeSkinnedBounds} from './skinned_bounds_specialization.mjs';
const ADAPTER='\0f3d-marching-cubes-adapter',RUNTIME='\0f3d-marching-cubes-runtime';
const NORMALS='\0f3d-geometry-normals-adapter',OBJECTS='\0f3d-numeric-objects';
const MATRICES='\0f3d-matrix-multiply-adapter',TRANSFORMS='\0f3d-transform-batch-adapter';
const ATTRIBUTE_TRANSFORMS='\0f3d-geometry-transforms-adapter';
const EULER_UPDATES='\0f3d-euler-update-adapter';
const INSTANCE_UPDATES='\0f3d-instanced-matrix-update-adapter';
const QUATERNIONS='\0f3d-quaternion-flat-adapter';
const BOUNDS='\0f3d-geometry-bounds-adapter';
const TANGENTS='\0f3d-geometry-tangents-adapter';
const INTERPOLANTS='\0f3d-animation-interpolants-adapter';
const PROPERTY_MIXER='\0f3d-property-mixer-adapter';
const SKELETON='\0f3d-skeleton-update-adapter';
const SKIN_BOUNDS='\0f3d-skinned-bounds-adapter';

// One closed set for pre-bundle analysis, Rollup and explicit adapter imports.
// Only compiler-owned importers may resolve these relative helper filenames.
const runtimeFiles = new Map(), runtimeIds = new Map(), runtimeKernels = new Map();
const graphUrl = id => 'f3d-internal:/' + id.slice(1);
for (const [id, file, family] of [
  [RUNTIME, './numeric_kernel_runtime.mjs'],
  [OBJECTS, './numeric_objects.mjs'],
  [ADAPTER, './marching_cubes_adapter.mjs', 'marchingCubes'],
  [NORMALS, './geometry_normals_adapter.mjs', 'geometryNormals'],
  [MATRICES, './matrix_multiply_adapter.mjs', 'matrixMultiplication'],
  [TRANSFORMS, './transform_batch_adapter.mjs', 'transformBatches'],
  [ATTRIBUTE_TRANSFORMS, './geometry_transforms_adapter.mjs', 'geometryTransforms'],
  [EULER_UPDATES, './euler_update_adapter.mjs', 'eulerUpdates'],
  [INSTANCE_UPDATES, './instanced_matrix_update_adapter.mjs', 'instancedMatrixUpdates'],
  [QUATERNIONS, './quaternion_flat_adapter.mjs', 'quaternionFlat'],
  [BOUNDS, './geometry_bounds_adapter.mjs', 'geometryBounds'],
  [TANGENTS, './geometry_tangents_adapter.mjs', 'geometryTangents'],
  [INTERPOLANTS, './animation_interpolants_adapter.mjs', 'animationInterpolants'],
  [PROPERTY_MIXER, './property_mixer_adapter.mjs', 'propertyMixers'],
  [SKELETON, './skeleton_update_adapter.mjs', 'skeletonUpdates'],
  [SKIN_BOUNDS, './skinned_bounds_adapter.mjs', 'skinnedBounds'],
]) {
  runtimeFiles.set(id, new URL(file, import.meta.url));
  runtimeIds.set(file, id);
  if (family) runtimeKernels.set(graphUrl(id), family);
}
export const numericRuntimeModules = Object.freeze({
  graphUrl,
  kernelForUrl: url => runtimeKernels.get(url),
  resolveId(source, importer) {
    if (runtimeFiles.has(source)) return source;
    return runtimeFiles.has(importer) ? runtimeIds.get(source) ?? null : null;
  },
  load(id) {
    const file = runtimeFiles.get(id);
    return file ? fs.readFileSync(file, 'utf8') : null;
  },
});

// A source-pinned base allocation is the guard against proxies and replacement
// superclasses. Keep it even when pruning the algorithm that also uses it.
// Register each constructor once, independently of the number of consumers.
function addAllocationWitnesses(code, enabled, edits, headers) {
  const scene = enabled('transformBatches') || enabled('eulerUpdates') ||
    enabled('instancedMatrixUpdates') || enabled('skeletonUpdates');
  const attributes = enabled('geometryNormals') || enabled('geometryTransforms') ||
    enabled('geometryBounds') || enabled('geometryTangents');
  const skin = enabled('skinnedBounds');
  const dispatcher = (scene || attributes || skin) && !enabled('marchingCubes');
  if (!(dispatcher && code.includes('class EventDispatcher') ||
        attributes && code.includes('class InterleavedBuffer') ||
        (attributes || skin) && code.includes('class Vector3') ||
        skin && !enabled('geometryBounds') && code.includes('class Box3'))) return;
  const box = skin && !enabled('geometryBounds');
  let role = geometryNormalSourceRole(code);
  if (!role && dispatcher && sourceBlob(code) === EVENT_DISPATCHER_SOURCE_BLOB) role = 'dispatcher';
  if (!role && box && geometryBoundsSourceRole(code) === 'box') role = 'box';
  addNumericAllocations(code,role,OBJECTS,edits,headers,{
    dispatcher, vector:attributes || skin, interleaved:attributes, box,
  });
  return dispatcher && (role === 'core' || role === 'dispatcher');
}

/**
 * Place before generic URL resolvers so these private virtual IDs never become
 * user asset paths. Only source-pinned addon/base modules are transformed. All
 * runtime imports are ordinary modules, so Rollup performs lexical deconfliction
 * before any later numeric chunk specialization. No browser parser/compiler ships.
 */
export function marchingCubesRollupPlugin(options={}) {
  if (!options || typeof options!=='object' || Array.isArray(options)) throw new TypeError('Expected marching-cubes options');
  for (const key of Object.keys(options)) {
    if (!['maxMemoryPages','maxIterations','enabledKernels','marchingCubesKernels','rustInstanceBounds','rustInstanceRaycast','rustActionSamples'].includes(key)) throw new TypeError(`Unknown marching-cubes option: ${key}`);
  }
  const {maxMemoryPages=2048,maxIterations=100000000,enabledKernels=null}=options;
  const {marchingCubesKernels}=options;
  const stages=marchingCubesStages(marchingCubesKernels);
  const kernelEnabled = (name) => (name!=='marchingCubes' || stages.length>0) &&
    (enabledKernels === null || enabledKernels.has(name));
  if (!Number.isInteger(maxMemoryPages) || maxMemoryPages<1 || maxMemoryPages>16384 ||
      !Number.isInteger(maxIterations) || maxIterations<1 || maxIterations>1000000000) {
    throw new RangeError('Invalid marching-cubes memory or iteration budget');
  }
  const reports=[],ballLoopReports=[],normalReports=[],matrixReports=[],transformReports=[],attributeReports=[],eulerReports=[],instanceReports=[],quaternionReports=[],boundsReports=[],tangentReports=[],interpolantReports=[],propertyMixerReports=[],skeletonReports=[],skinBoundsReports=[];let registrations=0,colorRegistrations=0;
  return {
    name:'f3d-marching-cubes',
    buildStart() {reports.length=0;ballLoopReports.length=0;normalReports.length=0;matrixReports.length=0;transformReports.length=0;attributeReports.length=0;eulerReports.length=0;instanceReports.length=0;quaternionReports.length=0;boundsReports.length=0;tangentReports.length=0;interpolantReports.length=0;propertyMixerReports.length=0;skeletonReports.length=0;skinBoundsReports.length=0;registrations=0;colorRegistrations=0;},
    resolveId: numericRuntimeModules.resolveId,
    load: numericRuntimeModules.load,
    transform(code,id) {
      if (runtimeFiles.has(id) || typeof code!=='string') return null;
      // Cheap discovery only. Complete source hashes, never this spelling or
      // the application's filename, authorize the transformation below.
      if ((kernelEnabled('marchingCubes') || !stages.length) && code.includes('class MarchingCubes')) {
        const result=specializeMarchingCubesModule(code,{runtimeModule:ADAPTER,maxMemoryPages,maxIterations,marchingCubesKernels});
        reports.push({id,...result.report});
        // The post-link generic pass must leave even disabled stages and the
        // fallback bodies alone. Only the verified source owns this boundary.
        if (result.changed || result.report.reason==='KERNELS_DISABLED') {
          return {code:result.code,map:null,meta:{f3dMarchingCubes:true}};
        }
      }
      const edits=[],headers=[];let tail='';
      if (kernelEnabled('marchingCubes') && (code.includes('class EventDispatcher') || code.includes('class Color') ||
          code.includes('class Material') || code.includes('class ShaderMaterial') || code.includes('class MeshBasicMaterial') ||
          code.includes('function createColorManagement'))) {
        const base=specializeMarchingCubesBase(code,{runtimeModule:ADAPTER,marchingCubesKernels});
        if (base.changed) {
          if (base.registeredClasses.includes('EventDispatcher')) registrations++;
          if (base.registeredClasses.includes('Color')) colorRegistrations++;
          edits.push(...base.edits);headers.push(base.header);
        }
      }
      const normalCandidate=code.includes('class BufferGeometry') || code.includes('class BufferAttribute') || code.includes('class Vector3');
      const finish=(sources={})=>withNormalClassIndex(code,()=>{
        if (addAllocationWitnesses(code,kernelEnabled,edits,headers)) registrations++;
        if(kernelEnabled('skinnedBounds') && ['SkinnedMesh','Mesh','Vector4','Sphere','Box3','Vector3','BufferAttribute','BufferGeometry'].some(name=>code.includes('class '+name))) {
          const skinned=specializeSkinnedBounds(code,{...sources,runtimeModule:SKIN_BOUNDS,maxMemoryPages,maxIterations});
          if(skinned.report)skinBoundsReports.push({id,...skinned.report});
          if(skinned.changed){edits.push(...skinned.edits);headers.push(skinned.header);tail+=skinned.tail;}
        }
        if(kernelEnabled('geometryNormals') && (normalCandidate || code.includes('class InterleavedBuffer'))) {
          const normals=specializeGeometryNormals(code,{...sources,runtimeModule:NORMALS,maxMemoryPages,maxIterations,
            constructorNormalsOnly:enabledKernels?.has('constructorNormalsOnly')});
          if(normals.report)normalReports.push({id,...normals.report});
          if(normals.changed){edits.push(...normals.edits);headers.push(normals.header);tail+=normals.tail;}
        }
        if(kernelEnabled('geometryTangents') && (normalCandidate || code.includes('class Vector2') || code.includes('class InterleavedBufferAttribute'))) {
          const tangents=specializeGeometryTangents(code,{...sources,runtimeModule:TANGENTS,maxMemoryPages,maxIterations});
          if(tangents.report)tangentReports.push({id,...tangents.report});
          if(tangents.changed){edits.push(...tangents.edits);headers.push(tangents.header);tail+=tangents.tail;}
        }
        if(kernelEnabled('geometryBounds') && (normalCandidate || code.includes('class Box3') || code.includes('class InterleavedBuffer'))) {
          const bounds=specializeGeometryBounds(code,{...sources,runtimeModule:BOUNDS,objectsModule:OBJECTS,maxMemoryPages,maxIterations,
            rustInstanceBounds:options.rustInstanceBounds===true && kernelEnabled('matrixMultiplication'),
            rustInstanceRaycast:options.rustInstanceRaycast===true,
            boxBoundsOnly:enabledKernels?.has('boxBoundsOnly'),ordinaryRadiusOnly:enabledKernels?.has('ordinaryRadiusOnly')});
          if(bounds.report)boundsReports.push({id,...bounds.report});
          if(bounds.changed){edits.push(...bounds.edits);headers.push(bounds.header);tail+=bounds.tail;}
        }
        if(kernelEnabled('matrixMultiplication') && code.includes('class Matrix4')) {
          const matrix=specializeMatrixMultiply(code,{runtimeModule:MATRICES,maxMemoryPages,maxIterations});
          if(matrix.report)matrixReports.push({id,...matrix.report});
          if(matrix.changed){edits.push(...matrix.edits);headers.push(matrix.header);tail+=matrix.tail;}
        }
        if(kernelEnabled('quaternionFlat') && code.includes('class Quaternion')) {
          const quaternion=specializeQuaternionFlat(code,{runtimeModule:QUATERNIONS,maxMemoryPages,maxIterations});
          if(quaternion.report)quaternionReports.push({id,...quaternion.report});
          if(quaternion.changed){edits.push(...quaternion.edits);headers.push(quaternion.header);tail+=quaternion.tail;}
        }
        if(kernelEnabled('animationInterpolants') && ['LinearInterpolant','CubicInterpolant','BezierInterpolant','QuaternionLinearInterpolant','GLTFCubicSplineInterpolant'].some(name=>code.includes('class '+name))) {
          const interpolants=specializeAnimationInterpolants(code,{...sources,runtimeModule:INTERPOLANTS,maxMemoryPages,maxIterations,
            rustActionSamples:options.rustActionSamples===true && kernelEnabled('quaternionFlat')});
          if(interpolants.report)interpolantReports.push({id,...interpolants.report});
          if(interpolants.changed){edits.push(...interpolants.edits);headers.push(interpolants.header);tail+=interpolants.tail;}
        }
        if(kernelEnabled('propertyMixers') && code.includes('class PropertyMixer')) {
          const propertyMixer=specializePropertyMixer(code,{...sources,runtimeModule:PROPERTY_MIXER,maxMemoryPages,maxIterations});
          if(propertyMixer.report)propertyMixerReports.push({id,...propertyMixer.report});
          if(propertyMixer.changed){edits.push(...propertyMixer.edits);headers.push(propertyMixer.header);tail+=propertyMixer.tail;}
        }
        if(kernelEnabled('skeletonUpdates') && (code.includes('class Skeleton')||code.includes('class Object3D'))) {
          const skeleton=specializeSkeletonUpdate(code,{...sources,runtimeModule:SKELETON,maxMemoryPages,maxIterations});
          if(skeleton.report)skeletonReports.push({id,...skeleton.report});
          if(skeleton.changed){edits.push(...skeleton.edits);headers.push(skeleton.header);tail+=skeleton.tail;}
        }
        if(kernelEnabled('transformBatches') && ['Object3D','Group','BundleGroup','Scene','Bone','Mesh','InstancedMesh','Matrix4','Vector3','Quaternion',
          'Light','AmbientLight','DirectionalLight','HemisphereLight','LightProbe','PointLight','RectAreaLight','SpotLight',
          'Line','LineLoop','LineSegments','Points','Sprite','LOD'].some(name=>code.includes('class '+name))) {
          const batch=specializeTransformBatch(code,{...sources,runtimeModule:TRANSFORMS,maxMemoryPages,maxIterations});
          if(batch.report)transformReports.push({id,...batch.report});
          if(batch.changed){edits.push(...batch.edits);headers.push(batch.header);}
        }
        if(kernelEnabled('eulerUpdates') && ['Object3D','Euler','Quaternion'].some(name=>code.includes('class '+name))) {
          const euler=specializeEulerUpdateBase(code,{...sources,runtimeModule:EULER_UPDATES,maxMemoryPages,maxIterations,
            witnessesOnly:enabledKernels?.has('eulerWitnessesOnly')});
          if(euler.report)eulerReports.push({id,...euler.report});
          if(euler.changed){edits.push(...euler.edits);headers.push(euler.header);}
        }
        if(kernelEnabled('instancedMatrixUpdates') && ['InstancedMesh','Matrix4'].some(name=>code.includes('class '+name))) {
          const instance=specializeInstancedMatrixBase(code,{...sources,runtimeModule:INSTANCE_UPDATES,maxMemoryPages,maxIterations,
            translationOnly:enabledKernels?.has('instanceTranslationOnly'),instanceTint:kernelEnabled('instanceTint')});
          if(instance.report)instanceReports.push({id,...instance.report});
          if(instance.changed){edits.push(...instance.edits);headers.push(instance.header);}
        }
        if(kernelEnabled('geometryTransforms') && (normalCandidate || code.includes('class Matrix3') || code.includes('class InterleavedBuffer'))) {
          const attributes=specializeGeometryTransforms(code,{...sources,runtimeModule:ATTRIBUTE_TRANSFORMS,maxMemoryPages,maxIterations,
            indirectTransformsOnly:enabledKernels?.has('indirectTransformsOnly')});
          if(attributes.report)attributeReports.push({id,...attributes.report});
          if(attributes.changed){edits.push(...attributes.edits);headers.push(attributes.header);tail+=attributes.tail;}
        }
        if(kernelEnabled('eulerUpdates') && !enabledKernels?.has('eulerWitnessesOnly')) {
          const eulerLoops=specializeEulerUpdateLoops(code,{runtimeModule:EULER_UPDATES});
          if(eulerLoops.report)eulerReports.push({id,...eulerLoops.report});
          if(eulerLoops.changed){edits.push(...eulerLoops.edits);headers.push(eulerLoops.header);}
        }
        if(kernelEnabled('instancedMatrixUpdates')) {
          const instanceLoops=specializeInstancedMatrixLoops(code,{runtimeModule:INSTANCE_UPDATES,maxMemoryPages,maxIterations});
          if(instanceLoops.report)instanceReports.push({id,...instanceLoops.report});
          if(instanceLoops.changed){edits.push(...instanceLoops.edits);headers.push(instanceLoops.header);}
        }
        if(kernelEnabled('marchingCubes') && stages.includes('batch')) {
          const ballLoops=specializeMarchingCubesBallLoops(code,{runtimeModule:ADAPTER});
          if(ballLoops.report)ballLoopReports.push({id,...ballLoops.report});
          if(ballLoops.changed){edits.push(...ballLoops.edits);headers.push(ballLoops.header);}
        }
        if(kernelEnabled('skeletonUpdates')) {
          const skeletonArrays=specializeSkeletonArrayWitnesses(code,{runtimeModule:SKELETON});
          if(skeletonArrays.changed){edits.push(...skeletonArrays.edits);headers.push(skeletonArrays.header);}
        }
        if(!headers.length)return null;
        let transformed=code;
        for(const edit of edits.sort((a,b)=>b.start-a.start))transformed=transformed.slice(0,edit.start)+edit.text+transformed.slice(edit.end);
        return {code:headers.join('')+transformed+tail,map:null};
      });
      if(code.includes('class SkinnedMesh')&&skinnedBoundsSourceRole(code)==='skin') {
        return Promise.all([['vectorSource','../math/Vector3.js'],['vector4Source','../math/Vector4.js'],
          ['matrixSource','../math/Matrix4.js'],['boxSource','../math/Box3.js'],['sphereSource','../math/Sphere.js'],
          ['meshSource','./Mesh.js'],['attributeSource','../core/BufferAttribute.js']].map(async([key,specifier])=>{
          const resolved=await this.resolve(specifier,id,{skipSelf:true});
          if(resolved&&!resolved.external)try{return [key,fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8')];}
          catch{/* A changed dependency keeps the original skinning loops. */}
          return [key,undefined];
        })).then(values=>finish(Object.fromEntries(values)));
      }
      if(code.includes('class Object3D')&&transformBatchSourceRole(code)==='Object3D') {
        return Promise.all([['matrixSource','../math/Matrix4.js'],['eulerSource','../math/Euler.js'],
          ['quaternionSource','../math/Quaternion.js']].map(async([key,specifier])=>{
          const resolved=await this.resolve(specifier,id,{skipSelf:true});
          if(resolved&&!resolved.external)try {
            return [key,fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8')];
          }catch{/* Unknown dependencies retain their source-owned update loops. */}
          return [key,undefined];
        })).then(values=>finish(Object.fromEntries(values)));
      }
      if((code.includes('class Skeleton')&&skeletonUpdateSourceRole(code)==='skeleton') ||
          (code.includes('class InstancedMesh')&&instancedMatrixSourceRole(code)==='InstancedMesh')) {
        return this.resolve('../math/Matrix4.js',id,{skipSelf:true}).then(resolved=>{
          let matrixSource;
          if(resolved&&!resolved.external)try {
            matrixSource=fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8');
          }catch{/* Modified or unavailable dependencies retain the source loop. */}
          return finish({matrixSource});
        });
      }
      if(code.includes('class PropertyMixer')&&propertyMixerSourceRole(code)==='property-mixer') {
        return this.resolve('../math/Quaternion.js',id,{skipSelf:true}).then(resolved=>{
          let quaternionSource;
          if(resolved&&!resolved.external)try {
            quaternionSource=fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8');
          }catch{/* Numeric mixing remains available when quaternion source is not pinned. */}
          return finish({quaternionSource});
        });
      }
      if(code.includes('class QuaternionLinearInterpolant')&&animationInterpolantSourceRole(code)==='QuaternionLinearInterpolant') {
        return this.resolve('../Quaternion.js',id,{skipSelf:true}).then(resolved=>{
          let quaternionSource;
          if(resolved&&!resolved.external)try {
            quaternionSource=fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8');
          }catch{/* Unknown helpers retain the source interpolation loop. */}
          return finish({quaternionSource});
        });
      }
      if(normalCandidate && geometryNormalSourceRole(code)==='geometry') {
        return Promise.all([['vectorSource','../math/Vector3.js'],['vector2Source','../math/Vector2.js'],['attributeSource','./BufferAttribute.js'],
          ['mathUtilsSource','../math/MathUtils.js']].map(async([key,specifier])=>{
          const resolved=await this.resolve(specifier,id,{skipSelf:true});
          if(resolved && !resolved.external)try {
            return [key,fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8')];
          }catch{/* An unavailable source retains its normal module route. */}
          return [key,undefined];
        })).then(values=>finish(Object.fromEntries(values)));
      }
      if((normalCandidate || code.includes('class InterleavedBufferAttribute')) &&
          ['attributes','interleaved-attributes'].includes(geometryTransformSourceRole(code))) {
        return Promise.all([['vectorSource','../math/Vector3.js'],['mathUtilsSource','../math/MathUtils.js']].map(async([key,specifier])=>{
          const resolved=await this.resolve(specifier,id,{skipSelf:true});
          if(resolved && !resolved.external)try {
            return [key,fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8')];
          }catch{/* An unavailable source retains the attribute methods. */}
          return [key,undefined];
        })).then(values=>finish(Object.fromEntries(values)));
      }
      if(code.includes('class Box3') && geometryBoundsSourceRole(code)==='box') {
        return Promise.all([['vectorSource','./Vector3.js'],['attributeSource','../core/BufferAttribute.js'],
          ['mathUtilsSource','./MathUtils.js']].map(async([key,specifier])=>{
          const resolved=await this.resolve(specifier,id,{skipSelf:true});
          if(resolved && !resolved.external)try {
            return [key,fs.readFileSync(resolved.id.startsWith('file:')?new URL(resolved.id):resolved.id,'utf8')];
          }catch{/* Unavailable or modified dependencies preserve the source scan. */}
          return [key,undefined];
        })).then(values=>finish(Object.fromEntries(values)));
      }
      return finish();
    },
    api:{getReport() {return {version:1,maxMemoryPages,maxIterations,compiledAddons:reports.filter(x=>x.route!=='retained-js').length,
      requestedStages:[...stages],compiledPolygonizers:reports.filter(x=>x.wasmBytes>0).length,
      registeredBaseModules:registrations,registeredColorModules:colorRegistrations,
      compiledBallLoops:ballLoopReports.reduce((sum,report)=>sum+report.compiledLoops,0),ballLoopModules:ballLoopReports.map(report=>({...report})),
      compiledFieldKernels:reports.reduce((sum,report)=>sum+(report.compiledFieldKernels??0),0),accelerationClaim:false,modules:reports.map(x=>({...x}))};},
      getGeometryNormalsReport(){return {version:1,accelerationClaim:false,
        compiledModules:normalReports.filter(report=>report.compiledMethods.length).length,modules:normalReports.map(report=>({...report}))};},
      getGeometryTangentsReport(){return {version:1,accelerationClaim:false,
        compiledModules:tangentReports.filter(report=>report.compiledMethods.length).length,modules:tangentReports.map(report=>({...report}))};},
      getMatrixMultiplicationReport(){return {version:1,accelerationClaim:false,
        compiledModules:matrixReports.length,modules:matrixReports.map(report=>({...report}))};},
      getQuaternionFlatReport(){return {version:1,accelerationClaim:false,
        compiledModules:quaternionReports.length,modules:quaternionReports.map(report=>({...report}))};},
      getAnimationInterpolantsReport(){return {version:1,accelerationClaim:false,
        compiledModules:interpolantReports.length,modules:interpolantReports.map(report=>({...report}))};},
      getPropertyMixerReport(){return {version:1,accelerationClaim:false,
        compiledModules:propertyMixerReports.length,modules:propertyMixerReports.map(report=>({...report}))};},
      getSkeletonUpdatesReport(){return {version:1,accelerationClaim:false,
        compiledModules:skeletonReports.length,modules:skeletonReports.map(report=>({...report}))};},
      getSkinnedBoundsReport(){return {version:1,accelerationClaim:false,
        compiledModules:skinBoundsReports.filter(report=>report.compiledMethods.length).length,modules:skinBoundsReports.map(report=>({...report}))};},
      getGeometryBoundsReport(){return {version:1,accelerationClaim:false,
        compiledModules:boundsReports.filter(report=>report.compiledMethods.length).length,modules:boundsReports.map(report=>({...report}))};},
      getTransformBatchesReport(){return {version:1,accelerationClaim:false,
        compiledModules:transformReports.length,modules:transformReports.map(report=>({...report}))};},
      getEulerUpdatesReport(){return {version:1,accelerationClaim:false,
        compiledModules:eulerReports.filter(report=>report.kind==='pinned-euler-kernel').length,
        compiledLoops:eulerReports.reduce((sum,report)=>sum+(report.compiledLoops??0),0),modules:eulerReports.map(report=>({...report}))};},
      getInstancedMatrixUpdatesReport(){return {version:1,accelerationClaim:false,
        compiledModules:instanceReports.filter(report=>report.kind==='pinned-instanced-matrix-kernel').length,
        compiledLoops:instanceReports.reduce((sum,report)=>sum+(report.compiledLoops??0),0),modules:instanceReports.map(report=>({...report}))};},
      getGeometryTransformsReport(){return {version:1,accelerationClaim:false,
        compiledModules:attributeReports.filter(report=>report.compiledMethods.length).length,modules:attributeReports.map(report=>({...report}))};}},
  };
}
