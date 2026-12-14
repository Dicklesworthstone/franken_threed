/** Exact pinned source selects the loop lowering; names alone never authorize it. */
import {createHash} from 'node:crypto';
import {sourceBlob} from './marching_cubes_specialization.mjs';
import {normalClasses,normalMethod,deriveGeometryNormalKernels,compileGeometryNormalKernels,serializeGeometryVariants} from './geometry_normals_compile.mjs';
const blobs={geometry:'db7bfe67f8b159c9126da0c55e1cb5db66eca529',
  attributes:'958fb453e027aee4a048001b3232c92d6fd6716b',vector:'b2e4c4e65cc50afc89b6cd8f8e706a0d1001d71a',
  'interleaved-attributes':'f1b91a0893fd596669b02a31538e80d53aa73f93',
  'interleaved-buffer':'d74d26e5f2dd1ad84f443c26aa688074a3f9e2ef',
  'math-utils':'57534a9227d042e86d99cb4b38de718bb4a08c7b'};
const coreHash='9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
export function geometryNormalSourceRole(source) {
  const blob=sourceBlob(source);
  for(const [role,expected] of Object.entries(blobs))if(blob===expected)return role;
  return createHash('sha256').update(source).digest('hex')===coreHash?'core':null;
}
const fresh=(source,name)=>{let candidate='__f3d_geometry_'+name;while(source.includes(candidate))candidate+='_';return candidate;};

// Called only after matching the exact source role, before a derived class
// or callback can substitute a proxy for the original allocation.
export function addNumericAllocations(source,role,objectsModule,edits,headers,{
  dispatcher=false,vector=true,interleaved=true,box=false,
}={}) {
  if(!objectsModule)return;
  const names=[];
  if(dispatcher && (role==='core' || role==='dispatcher'))names.push('EventDispatcher');
  if(vector && (role==='core' || role==='vector'))names.push('Vector3');
  if(interleaved && (role==='core' || role==='interleaved-buffer'))names.push('InterleavedBuffer');
  if(interleaved && (role==='core' || role==='interleaved-attributes'))names.push('InterleavedBufferAttribute');
  if(box && (role==='core' || role==='box'))names.push('Box3');
  if(!names.length)return;
  const classes=normalClasses(source),register=fresh(source,'allocation');
  headers.push(`import {registerNumericObject as ${register}} from ${JSON.stringify(objectsModule)};\n`);
  for(const name of names) {
    const cls=classes.get(name),ctor=normalMethod(cls,'constructor');
    if(cls.superClass || (name==='EventDispatcher'?ctor:!ctor))
      throw new TypeError('Expected pinned base constructor for '+name);
    const start=(ctor??cls).body.start+1,call=`${register}(this);`;
    edits.push({start,end:start,text:ctor?`\n${call}\n`:`\nconstructor() { ${call} }\n`});
  }
}

/** Return original-coordinate edits so independently pinned library transforms
 * can share one core module without weakening either source fingerprint. */
export function specializeGeometryNormals(source,{runtimeModule,objectsModule,vectorSource,attributeSource,mathUtilsSource,
  maxMemoryPages=2048,maxIterations=100000000,constructorNormalsOnly=false}={}) {
  const role=geometryNormalSourceRole(source);
  if(!role)return {changed:false,edits:[],header:'',tail:''};
  const edits=[],imports=[],tail=[],report={sourceBlob:sourceBlob(source),
    upstreamCommit:'148ef33ecb6d2502ff796d4554abd1549c95d519',role,compiledMethods:[],accelerationClaim:false};
  const normalizationPinned=role==='core' || geometryNormalSourceRole(mathUtilsSource??'')==='math-utils';
  const normalizationProof=normalizationPinned?'()=>denormalize':'null';
  const registerVector=fresh(source,'register_vector'),registerAttributes=fresh(source,'register_attributes');
  addNumericAllocations(source,role,objectsModule,edits,imports);
  if(role==='core' || role==='vector') {
    imports.push(`import {registerGeometryNormalVector as ${registerVector}} from ${JSON.stringify(runtimeModule)};`);
    tail.push(`${registerVector}(Vector3);`);
  }
  if(role==='core' || role==='attributes') {
    imports.push(`import {registerGeometryNormalAttributes as ${registerAttributes}} from ${JSON.stringify(runtimeModule)};`);
    tail.push(`${registerAttributes}(BufferAttribute,[Float32BufferAttribute,Uint16BufferAttribute,Uint32BufferAttribute,`+
      `Int8BufferAttribute,Uint8BufferAttribute,Uint8ClampedBufferAttribute,Int16BufferAttribute,Int32BufferAttribute],"contiguous",${normalizationProof});`);
  }
  if(role==='core' || role==='interleaved-attributes') {
    if(role!=='core')imports.push(`import {registerGeometryNormalAttributes as ${registerAttributes}} from ${JSON.stringify(runtimeModule)};`);
    tail.push(`${registerAttributes}(InterleavedBufferAttribute,[],"interleaved",${normalizationProof});`);
  }
  if(role==='core' || role==='geometry') {
    if(role==='core'){vectorSource=source;attributeSource=source;mathUtilsSource=source;}
    if(role!=='core' && (geometryNormalSourceRole(vectorSource??'')!=='vector' ||
        geometryNormalSourceRole(attributeSource??'')!=='attributes')) {
      return {changed:false,edits:[],header:'',tail:'',report:{...report,reason:'DEPENDENCY_PIN_MISMATCH'}};
    }
    // A changed helper cannot authorize normalized decoding, but the original
    // unnormalized float kernels remain useful without that dependency.
    if(role!=='core' && geometryNormalSourceRole(mathUtilsSource??'')!=='math-utils')mathUtilsSource=undefined;
    const sources=deriveGeometryNormalKernels(source,vectorSource,attributeSource,mathUtilsSource);
    const variants=compileGeometryNormalKernels(sources,{maxMemoryPages,maxIterations,constructorNormalsOnly});
    const tryName=fresh(source,'try_normals'),create=fresh(source,'create_normals'),token=fresh(source,'normals');
    imports.push(`import {tryGeometryNormals as ${tryName},createGeometryNormalDispatch as ${create}} from ${JSON.stringify(runtimeModule)};var ${token};`);
    const {computeSpan,normalizeSpan}=sources;
    edits.push({...computeSpan,text:`if (!${tryName}(this,${token},'compute',positionAttribute,index,normalAttribute)) {\n`+
      source.slice(computeSpan.start,computeSpan.end)+'\n}'});
    edits.push({...normalizeSpan,text:`if (!${tryName}(this,${token},'normalize',null,null,normals,${sources.scratchName})) {\n`+
      source.slice(normalizeSpan.start,normalizeSpan.end)+'\n}'});
    tail.push(`${token}=${create}(${serializeGeometryVariants(variants)},Vector3,()=>Math);`);
    report.compiledMethods=['computeVertexNormals','normalizeNormals'];
    report.wasmVariants=variants.length;
    report.wasmBytes=variants.reduce((sum,variant)=>sum+Buffer.from(variant.base64,'base64').length,0);
    report.sourceDerived=true;
  }
  return {changed:edits.length>0 || imports.length>0,edits,header:imports.join('\n')+'\n',tail:'\n'+tail.join('\n')+'\n',report};
}
