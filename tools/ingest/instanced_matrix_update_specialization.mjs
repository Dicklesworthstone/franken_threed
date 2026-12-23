/** Source-derived instanced rotation/update islands. The original application
 * supplies the loop; pinned Matrix4 arithmetic supplies the closed kernel. */
import {createHash} from 'node:crypto';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {normalClasses,normalMethod} from './geometry_normals_compile.mjs';
import {compileNumericKernel} from './numeric_kernel.mjs';
import {numericLoopScopeBindings,visibleUpdateHazard} from './numeric_loop_islands.mjs';
import {sourceBlob} from './marching_cubes_specialization.mjs';

const CORE_HASH='9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
const SOURCE_BLOBS={InstancedMesh:'d55dc5d1311200f9ea7815c7cb7669a593f73948',
  Matrix4:'6522a6b57300d20bf6a36fbcbb3862e81291d060'};
// Each row holds the 16 live instance entries, the nine variable rotation
// coefficients, and an Euler order (negative when the coefficients are cached).
export const INSTANCE_MATRIX_STRIDE=26;
const fresh=(source,name,identifiers)=>{
  let value='__f3d_instance_update_'+name;
  while(identifiers?identifiers.has(value):source.includes(value))value+='_';
  return value;
};
const property=node=>node?.type!=='MemberExpression'||node.optional?null:
  !node.computed&&node.property.type==='Identifier'?node.property.name:
    node.computed&&node.property.type==='Literal'&&typeof node.property.value==='string'?node.property.value:null;
const identifier=(node,name)=>node?.type==='Identifier'&&(name===undefined||node.name===name);

export function instancedMatrixSourceRole(source) {
  if(typeof source!=='string')return null;
  const blob=sourceBlob(source);
  for(const [role,expected] of Object.entries(SOURCE_BLOBS))if(blob===expected)return role;
  return createHash('sha256').update(source).digest('hex')===CORE_HASH?'core':null;
}

export function specializeInstancedMatrixBase(source,{runtimeModule,matrixSource,maxMemoryPages=2048,maxIterations=100000000}={}) {
  const role=instancedMatrixSourceRole(source),unchanged={changed:false,edits:[],header:''};
  if(!role)return unchanged;
  const classes=normalClasses(source),register=fresh(source,'class');
  if(role==='Matrix4') {
    const cls=classes.get(role);
    return {changed:true,header:'import {registerInstancedMatrixClass as '+register+'} from '+JSON.stringify(runtimeModule)+';\n',
      edits:[{start:cls.end,end:cls.end,text:'\n'+register+'(null,"Matrix4",Matrix4);\n'}]};
  }
  if(role!=='core'&&instancedMatrixSourceRole(matrixSource)!=='Matrix4')return unchanged;
  const matrixText=role==='core'?source:matrixSource;
  const matrix=(role==='core'?classes:normalClasses(matrixText)).get('Matrix4'),mesh=classes.get('InstancedMesh');
  const rotation=normalMethod(matrix,'makeRotationFromEuler'),multiply=normalMethod(matrix,'multiplyMatrices');
  const branch=rotation.body.body.find(node=>node.type==='IfStatement'),orders=[];
  for(let current=branch;current?.type==='IfStatement';current=current.alternate)orders.push(current.test.right.value);
  // In the pinned source these trailing assignments set the homogeneous row
  // and translation column identically for every Euler order. Inline those
  // literal operands into multiplyMatrices, retaining every multiply and add
  // (including 0 * Infinity and signed zero). Only varying cells need storage.
  const tail=rotation.body.body.slice(rotation.body.body.indexOf(branch)+1,-1);
  const constants=new Map(tail.map(({expression})=>[expression.left.property.value,expression.right.value]));
  const coefficients=Array.from({length:16},(_,i)=>i).filter(i=>!constants.has(i));
  const rotationCell=index=>constants.has(index)?String(constants.get(index)):'state[offset+'+(16+coefficients.indexOf(index))+']';
  const orderCell='state[offset+'+(INSTANCE_MATRIX_STRIDE-1)+']';
  function rewrite(node,arrays,rotationOrder=false) {
    const edits=[];
    walk.simple(node,{MemberExpression(value){
      if(value.computed&&Object.hasOwn(arrays,value.object.name))
        edits.push({start:value.start,end:value.end,text:arrays[value.object.name](value.property.value)});
      else if(rotationOrder&&property(value)==='order'&&identifier(value.object,'euler'))
        edits.push({start:value.start,end:value.end,text:orderCell});
    },Literal(value){if(rotationOrder&&orders.includes(value.value))
      edits.push({start:value.start,end:value.end,text:String(orders.indexOf(value.value))});}});
    let text=matrixText.slice(node.start,node.end);
    for(const edit of edits.sort((a,b)=>b.start-a.start))text=text.slice(0,edit.start-node.start)+edit.text+text.slice(edit.end-node.start);
    return text;
  }
  const rotate=rewrite(branch,{te:rotationCell},true);
  // A shared multiplier can include translation and projective terms. Keep all
  // 16 cells once, before the contiguous instance rows. Only the Euler route
  // may substitute the constants from makeRotationFromEuler.
  const factor=index=>'(shared===1?state['+index+']:shared===2?state[offset+'+(16+index)+']:'+rotationCell(index)+')';
  const product=multiply.body.body.slice(3,-1).map(node=>rewrite(node,{
    ae:index=>'(reverse===0?state[offset+'+index+']:'+factor(index)+')',
    be:index=>'(reverse===0?'+factor(index)+':state[offset+'+index+'])',
    te:index=>'state[offset+'+index+']',
  })).join('\n');
  const kernelSource='function rotateInstanceMatrices(state,count,reverse,shared){for(let i=0;i<count;i++){const offset=shared===1?16+i*16:shared===2?i*32:i*'+INSTANCE_MATRIX_STRIDE+';'+
    'if(shared===0 && '+orderCell+'>=0){'+['a','b','c','d','e','f'].map((name,index)=>'const '+name+'=state[offset+'+(16+index)+'];').join('')+
    rotate+'}\n'+product+'}}';
  const artifact=compileNumericKernel(kernelSource,{parameterTypes:['f64[]','f64','f64','f64'],generalControl:true,
    maxMemoryPages,maxIterations,sourceName:'pinned Matrix4.makeRotationFromEuler / multiplyMatrices instanced loop'});
  const token=fresh(source,'kernel'),create=fresh(source,'create'),owner=fresh(source,'owner'),bind=fresh(source,'bind');
  const constructor=normalMethod(mesh,'constructor'),superCall=constructor.body.body.find(node=>node.expression?.callee?.type==='Super');
  const indexed=[],witness=fresh(source,'data'),registered=role==='core'?[matrix,mesh]:[mesh];
  if(role==='core'){
    // Only the pinned core closes the BatchedMesh / texture class graph.
    const batch=classes.get('BatchedMesh'),texture=classes.get('DataTexture'),sourceClass=classes.get('TextureSource');
    registered.push(batch,texture,classes.get('Texture'),sourceClass);
    const ctor=normalMethod(batch,'constructor').body.body;
    const afterSuper=ctor.find(node=>node.expression?.callee?.type==='Super').end;
    indexed.push({start:afterSuper,end:afterSuper,text:'\n'+owner+'(this,'+token+');\n'});
    const start=normalMethod(sourceClass,'constructor').body.start+1;
    indexed.push({start,end:start,text:'\n'+witness+'(this);\n'});
    const info=normalMethod(batch,'addInstance').body.body.find(node=>node.declarations?.[0].id.name==='instanceInfo');
    const image=normalMethod(texture,'constructor').body.body.find(node=>property(node.expression?.left)==='image');
    for(const node of [ctor.find(stmt=>property(stmt.expression?.left)==='_instanceInfo').expression.right,
      info.declarations[0].init,image.expression.right])
      indexed.push({start:node.start,end:node.end,text:witness+'('+source.slice(node.start,node.end)+')'});
  }
  return {changed:true,header:'import {createInstancedMatrixKernel as '+create+',registerInstancedMatrixClass as '+register+
    ',registerInstancedMatrixData as '+witness+
    ',registerInstancedMatrixOwner as '+owner+',bindInstancedMatrixClass as '+bind+'} from '+JSON.stringify(runtimeModule)+';\nvar '+token+'='+create+'('+
    JSON.stringify(Buffer.from(artifact.wasm).toString('base64'))+','+JSON.stringify(orders)+','+maxMemoryPages+','+
    JSON.stringify({stride:INSTANCE_MATRIX_STRIDE,coefficients,constants:[...constants]})+');\n',
    edits:[{start:superCall.end,end:superCall.end,text:'\n'+owner+'(this,'+token+');\n'},
      ...indexed,...registered.map(cls=>({start:cls.end,end:cls.end,text:'\n'+register+'('+token+','+JSON.stringify(cls.id.name)+','+cls.id.name+');\n'})),
      ...(role==='core'?[]:[{start:mesh.end,end:mesh.end,text:'\n'+bind+'('+token+',"Matrix4",Matrix4);\n'}])],
    report:{kind:'pinned-instanced-matrix-kernel',role,sourceDerived:true,wasmBytes:artifact.wasm.length,bytesPerInstance:INSTANCE_MATRIX_STRIDE*8,
      sharedMatrixLayout:{fixedBytes:128,bytesPerInstance:128},
      ...(role==='core'?{indexedMatrixLayout:{bytesPerInstance:256}}:{}),
      upstreamCommit:'148ef33ecb6d2502ff796d4554abd1549c95d519',retainedMath:['cos','sin'],accelerationClaim:false}};
}

function shape(loop) {
  const init=loop.init, index=init?.declarations?.[0],limit=init?.declarations?.[1];
  if(init?.type!=='VariableDeclaration'||init.kind!=='let'||init.declarations.length>2||!identifier(index.id)||
    index.init?.type!=='Literal'||index.init.value!==0||loop.test?.type!=='BinaryExpression'||loop.test.operator!=='<'||
    !identifier(loop.test.left,index.id.name)||
    loop.update?.type!=='UpdateExpression'||loop.update.operator!=='++'||!identifier(loop.update.argument,index.id.name)||
    loop.body.type!=='BlockStatement'||![3,4,5].includes(loop.body.body.length))return null;
  const body=loop.body.body,indexed=body.length===5;
  const calls=body.slice(indexed?2:0).map(node=>node.type==='ExpressionStatement'?node.expression:null);
  if(calls.some(call=>call?.type!=='CallExpression'||call.optional||!identifier(call.callee.object)))return null;
  const [read,multiply,write]=calls.slice(-3),mesh=read.callee.object.name,scratch=multiply.callee.object.name;
  const factor=multiply.arguments[0],slot=indexed?body[1].declarations?.[0].id.name:index.id.name;
  if(property(read.callee)!=='getMatrixAt'||read.arguments.length!==2||
    !slot||!identifier(read.arguments[0],slot)||!identifier(read.arguments[1],scratch)||
    !['multiply','premultiply'].includes(property(multiply.callee))||multiply.arguments.length!==1||!identifier(factor)||
    property(write.callee)!=='setMatrixAt'||!identifier(write.callee.object,mesh)||write.arguments.length!==2||
    !identifier(write.arguments[0],slot)||!identifier(write.arguments[1],scratch))return null;
  if(limit&&(!identifier(limit.id)||!identifier(loop.test.right,limit.id.name)))return null;
  const bound=limit?limit.init:loop.test.right;
  if(indexed){
    if(limit||!identifier(bound)||body.slice(0,2).some(node=>node.type!=='VariableDeclaration'||
      node.kind!=='const'||node.declarations.length!==1||!identifier(node.declarations[0].id)))return null;
    const factorDecl=body[0].declarations[0],values=factorDecl.init,ids=body[1].declarations[0].init;
    const atIndex=node=>node?.type==='MemberExpression'&&node.computed&&!node.optional&&identifier(node.property,index.id.name);
    if(!identifier(factorDecl.id,factor.name)||!atIndex(values)||!atIndex(ids)||!identifier(ids.object)||
      property(values.object)===null||property(values.object.object)!=='userData'||
      !identifier(values.object.object.object,mesh))return null;
    const captures=[mesh,bound.name,ids.object.name,scratch];
    if(new Set([...captures,index.id.name,slot,factor.name]).size!==7)return null;
    return {captures,mode:'indexed',field:property(values.object),reverse:property(multiply.callee)==='premultiply'};
  }
  const meshCount=property(bound)==='count'&&identifier(bound.object,mesh);
  let mode,operand;
  if(calls.length===4){
    const rotate=calls[0],speed=rotate.arguments[0];
    if(limit||!meshCount||!identifier(rotate.callee.object,factor.name)||property(rotate.callee)!=='makeRotationFromEuler'||
      rotate.arguments.length!==1||speed?.type!=='MemberExpression'||!speed.computed||speed.optional||
      !identifier(speed.object)||!identifier(speed.property,index.id.name))return null;
    mode='euler';operand=speed.object.name;
  }else{
    if(!meshCount&&!identifier(bound))return null;
    mode=meshCount?'shared-count':'shared';operand=meshCount?null:bound.name;
  }
  const captures=[mesh,operand,factor.name,scratch];
  if(new Set(captures).size!==4||captures.includes(index.id.name)||limit&&captures.includes(limit.id.name))return null;
  return {captures,mode,reverse:property(multiply.callee)==='premultiply'};
}

export const INSTANCE_FALLBACK='original-loop-before-publication';
export function instancedMatrixCandidate(node,ancestors,bindings,onRefusal) {
  if(ancestors.at(-2)?.type==='LabeledStatement')return null;
  const candidate=shape(node);if(!candidate)return null;
  const scopes=ancestors.slice(0,-1).reverse();
  if(candidate.captures.some(name=>name!==null&&(name==='arguments'||!scopes.some(scope=>bindings(scope,node).has(name)))))return null;
  const hazard=visibleUpdateHazard(node,ancestors,bindings,candidate.captures);
  if(hazard){onRefusal?.(hazard);return null;}
  return candidate;
}

export function specializeInstancedMatrixLoops(source,{runtimeModule,maxLoops=32}={}) {
  const unchanged={changed:false,edits:[],header:'',report:null};
  if(!source.includes('getMatrixAt')||!source.includes('setMatrixAt'))return unchanged;
  // Escaped names have the same lexical identity as their decoded spelling.
  const identifiers=new Set(),local=name=>fresh(source,name,identifiers);
  let ast;try{ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module',locations:true,onToken(token){
    if(token.type===acorn.tokTypes.name && token.value.startsWith('__f3d_instance_update_'))identifiers.add(token.value);
  }});}catch{return unchanged;}
  let evalCall=false;walk.simple(ast,{CallExpression(node){if(identifier(node.callee,'eval'))evalCall=true;}});
  if(evalCall)return unchanged;
  const bindings=numericLoopScopeBindings(),edits=[],loops=[],attempt=local('try_loop'),register=local('array');
  walk.fullAncestor(ast,(node,_state,ancestors)=>{
    if(node.type!=='ForStatement'||loops.length>=maxLoops)return;
    const candidate=instancedMatrixCandidate(node,ancestors,bindings);if(!candidate)return;
    const inputs=local('inputs_'+loops.length);
    loops.push({sourceSpan:{start:node.start,end:node.end,line:node.loc.start.line,column:node.loc.start.column},mode:candidate.mode,reverse:candidate.reverse});
    edits.push({start:node.start,end:node.end,text:'{let '+inputs+';try{'+inputs+'=['+candidate.captures.map(name=>name??'null').join(',')+'];}catch{}\n'+
      'if(!'+inputs+'||!'+attempt+'('+[0,1,2,3].map(index=>inputs+'['+index+']').join(',')+','+candidate.reverse+','+JSON.stringify(candidate.mode)+
      (candidate.field===undefined?'':','+JSON.stringify(candidate.field))+')){'+
      source.slice(node.start,node.end)+'}}'});
  });
  if(!loops.length)return unchanged;
  // Array literals are ordinary native allocations. Witnessing their identity
  // lets the runtime reject Proxy wrappers before inspecting indexed entries;
  // it does not infer ownership from shape or rewrite any array's properties.
  if(loops.some(loop=>loop.mode==='euler'||loop.mode==='indexed'))walk.simple(ast,{ArrayExpression(node){edits.push({start:node.start,end:node.start,text:'('+register+'('},
    {start:node.end,end:node.end,text:'))'});}});
  return {changed:true,edits,header:'import {tryInstancedMatrixLoop as '+attempt+',registerInstancedMatrixArray as '+register+
    '} from '+JSON.stringify(runtimeModule)+';\n',report:{kind:'source-instanced-matrix-loops',compiledLoops:loops.length,
      sourceDerived:true,accelerationClaim:false,loops:loops.map(loop=>({...loop,retainedMath:loop.mode==='euler'?['cos','sin']:[],
        ownership:'synchronous-copying-transaction',fallback:INSTANCE_FALLBACK}))}};
}
