/** Exact source identities admit bounds scans; modified sources remain JS. */
import * as walk from 'acorn-walk';
import {sourceBlob} from './marching_cubes_specialization.mjs';
import {geometryNormalSourceRole} from './geometry_normals_specialization.mjs';
import {normalClasses,normalMethod,deriveAttributeDenormalizers,serializeGeometryVariants} from './geometry_normals_compile.mjs';
import {deriveGeometryBoxKernel,compileGeometryBoxKernels,deriveGeometryRadiusKernels,compileGeometryRadiusKernels} from './geometry_bounds_compile.mjs';
const boxBlob='675f74156954c1df38cafb2862d8bbd21a0e6b98';
const mathUtilsBlob='57534a9227d042e86d99cb4b38de718bb4a08c7b';
const fresh=(source,name)=>{let value='__f3d_bounds_'+name;while(source.includes(value))value+='_';return value;};
export function geometryBoundsSourceRole(source) {
  if(sourceBlob(source)===boxBlob)return 'box';
  const role=geometryNormalSourceRole(source);
  return ['core','vector','attributes','interleaved-attributes','geometry'].includes(role)?role:null;
}
export function specializeGeometryBounds(source,{runtimeModule,objectsModule,vectorSource,attributeSource,mathUtilsSource,
  boxBoundsOnly=false,ordinaryRadiusOnly=false,rustInstanceBounds=false,rustInstanceRaycast=false,
  maxMemoryPages=2048,maxIterations=100000000}={}) {
  const role=geometryBoundsSourceRole(source);
  if(!role || (boxBoundsOnly && role==='geometry'))return {changed:false,edits:[],header:'',tail:''};
  const classes=normalClasses(source),edits=[],headers=[],tails=[];
  const register=fresh(source,'class'),allocation=fresh(source,'allocation');
  if(role==='core'){vectorSource=source;attributeSource=source;mathUtilsSource=source;}
  const normalized=role==='core'||sourceBlob(mathUtilsSource??'')===mathUtilsBlob;
  const normalization=normalized?
    '{denormalize,resolveTypes:()=>[Float32Array,Uint32Array,Uint16Array,Uint8Array,Uint8ClampedArray,Int32Array,Int16Array,Int8Array]}':'null';
  headers.push('import {registerGeometryBoundsClass as '+register+'} from '+JSON.stringify(runtimeModule)+';');
  if(role==='vector' || role==='core')tails.push(register+'("vector",Vector3);');
  if(role==='attributes' || role==='core')tails.push(register+'("attribute",BufferAttribute,'+
    '[Float32BufferAttribute,Uint32BufferAttribute,Uint16BufferAttribute,Uint8BufferAttribute,Uint8ClampedBufferAttribute,'+
    'Int32BufferAttribute,Int16BufferAttribute,Int8BufferAttribute],"contiguous",'+normalization+');');
  if(role==='interleaved-attributes' || role==='core')
    tails.push(register+'("attribute",InterleavedBufferAttribute,[],"interleaved",'+normalization+');');
  const report={sourceBlob:sourceBlob(source),upstreamCommit:'148ef33ecb6d2502ff796d4554abd1549c95d519',role,
    compiledMethods:[],accelerationClaim:false};
  if((role==='box' || role==='geometry') && (geometryNormalSourceRole(vectorSource??'')!=='vector' ||
      geometryNormalSourceRole(attributeSource??'')!=='attributes'))
    return {changed:false,edits:[],header:'',tail:'',report:{...report,reason:'DEPENDENCY_PIN_MISMATCH'}};
  if(role==='box' || role==='core') {
    const derived=deriveGeometryBoxKernel(source,vectorSource,attributeSource);
    const variants=compileGeometryBoxKernels(derived,{denormalizers:normalized?deriveAttributeDenormalizers(mathUtilsSource):null,maxMemoryPages,maxIterations});
    const create=fresh(source,'create'),token=fresh(source,'token'),attempt=fresh(source,'try');
    headers.push('import {registerNumericObject as '+allocation+'} from '+JSON.stringify(objectsModule)+';',
      'import {createGeometryBoundsDispatch as '+create+',tryGeometryBoxBounds as '+attempt+'} from '+JSON.stringify(runtimeModule)+';var '+token+';');
    const ctor=normalMethod(classes.get('Box3'),'constructor');
    edits.push({start:ctor.body.start+1,end:ctor.body.start+1,text:'\n'+allocation+'(this);\n'},
      {...derived.span,text:'if(!'+attempt+'(this,'+token+',attribute,'+derived.scratchName+')){\n'+
        source.slice(derived.span.start,derived.span.end)+'\n}'});
    tails.push(register+'("box",Box3);',token+'='+create+'('+serializeGeometryVariants(variants)+',()=>Math);');
    report.compiledMethods=['Box3.setFromBufferAttribute'];report.sourceDerived=true;
    report.wasmVariants=variants.length;
    report.wasmBytes=variants.reduce((sum,variant)=>sum+Buffer.from(variant.base64,'base64').length,0);
  }
  if(!boxBoundsOnly && (role==='geometry' || role==='core')) {
    const derived=deriveGeometryRadiusKernels(source,vectorSource,attributeSource);
    // Only replace loops we actually compile. Morph targets discovered at
    // runtime still run their original radius reduction in source order.
    if(ordinaryRadiusOnly)derived.scans=derived.scans.filter(scan=>scan.method==='radius');
    const variants=compileGeometryRadiusKernels(derived,{denormalizers:normalized?deriveAttributeDenormalizers(mathUtilsSource):null,maxMemoryPages,maxIterations});
    const create=fresh(source,'create_radius'),token=fresh(source,'radius_token'),attempt=fresh(source,'try_radius');
    headers.push('import {createGeometryBoundsDispatch as '+create+',tryGeometryRadiusBounds as '+attempt+'} from '+JSON.stringify(runtimeModule)+';var '+token+';');
    for(const [index,scan]of derived.scans.entries()) {
      const result=fresh(source,'radius_result_'+index),morph=scan.method==='morph-radius';
      const args=['this',token,JSON.stringify(scan.method),scan.attribute,morph?derived.positionName:'null',derived.centerName,
        derived.scratchName,morph?derived.offsetName:'null',derived.reductionName,morph?derived.relativeName:'false'];
      edits.push({...scan.span,text:'{const '+result+'='+attempt+'('+args.join(',')+');\nif('+result+'===null){\n'+
        source.slice(scan.span.start,scan.span.end)+'\n}else '+derived.reductionName+'='+result+';}'});
    }
    tails.push(token+'='+create+'('+serializeGeometryVariants(variants)+',()=>Math);');
    report.compiledMethods.push('BufferGeometry.computeBoundingSphere');report.sourceDerived=true;
    report.wasmVariants=(report.wasmVariants??0)+variants.length;
    report.wasmBytes=(report.wasmBytes??0)+variants.reduce((sum,variant)=>sum+Buffer.from(variant.base64,'base64').length,0);
  }
  if(rustInstanceBounds && role==='core'){
    // Keep the source setup, including any callbacks from the geometry's
    // initial scan. Only the starting row of the final loop can change.
    const sphere=classes.get('Sphere'),ctor=normalMethod(sphere,'constructor');
    const loop=normalMethod(classes.get('InstancedMesh'),'computeBoundingSphere').body.body.at(-1);
    const initial=loop.init.declarations[0].init;
    const [read,copy]=loop.body.body.map(s=>s.expression);
    const scratch=method=>{
      let name;
      walk.simple(normalMethod(sphere,method).body,{MemberExpression(node){
        if(node.property.name==='subVectors')name=node.object.name;
      }});
      return name;
    };
    const names=[read.arguments[1].name,copy.callee.object.callee.object.name,scratch('expandByPoint'),scratch('union')];
    const scan=fresh(source,'instances'),create=fresh(source,'create_instances');
    headers.push('import {createInstanceSphereScan as '+create+'} from '+JSON.stringify(runtimeModule)+';var '+scan+';');
    edits.push({start:ctor.body.start+1,end:ctor.body.start+1,text:'\n'+allocation+'(this);\n'},
      {start:initial.start,end:initial.end,text:scan+'?.(this,geometry,count)??0'});
    const limit=Math.min(maxIterations,maxMemoryPages*1024);
    tails.push(scan+'='+create+'(InstancedMesh,Matrix4,Sphere,Vector3,'+names.join(',')+','+limit+');');
    report.compiledMethods.push('InstancedMesh.computeBoundingSphere');
    if(rustInstanceRaycast){
      for(const type of ['Ray','Raycaster']){
        const start=normalMethod(classes.get(type),'constructor').body.start+1;
        edits.push({start,end:start,text:'\n'+allocation+'(this);\n'});
      }
      // Resolve private names in the pinned core build, where Rollup renames
      // the scratch variables shared by Ray, Mesh and InstancedMesh.
      const call=(type,method,member)=>{
        let found;
        walk.simple(normalMethod(classes.get(type),method).body,{CallExpression(node){
          if(node.callee.property?.name===member)found=node;
        }});
        return found;
      };
      const test=call('Mesh','raycast','intersectSphere'),recast=call('Ray','recast','at');
      const instances=normalMethod(classes.get('InstancedMesh'),'raycast').body.body.at(-1);
      const [read,multiply,,invoke]=instances.body.body.map(node=>node.expression);
      const scratch=[read.arguments[1],multiply.callee.object,invoke.callee.object,invoke.arguments[1],
        test.callee.object,test.arguments[0],recast.arguments[1]].map(node=>node.name);
      const index=instances.init.declarations[0].id.name,start=instances.body.start+1;
      const seek=fresh(source,'ray_misses'),factory=fresh(source,'create_ray_misses');
      headers.push('import {createInstanceRayScan as '+factory+'} from '+JSON.stringify(runtimeModule)+';var '+seek+';');
      tails.push(seek+'='+factory+'(InstancedMesh,Mesh,Matrix4,Sphere,Vector3,Ray,'+scratch.join(',')+','+limit+');');
      // Keep the cursor local to this raycast, including through reentry
      // from intersects.push. Row zero handles lazy bounds and dispatch.
      const next=fresh(source,'ray_next'),run=fresh(source,'ray_run');
      const args=['this',invoke.arguments[0].name,multiply.arguments[0].name,instances.test.right.name,index];
      edits.push({start:instances.init.end,end:instances.init.end,text:','+next+'=1'},
        {start,end:start,text:'\nif('+index+'==='+next+'){const '+run+'='+seek+'?.('+args.join(',')+');'+
          'if('+run+'){'+index+'+='+run+'.skipped;'+next+'='+run+'.next;}}\n'});
      report.compiledMethods.push('InstancedMesh.raycast');
    }
  }
  return {changed:true,edits,header:headers.join('\n')+'\n',tail:'\n'+tails.join('\n')+'\n',report};
}
