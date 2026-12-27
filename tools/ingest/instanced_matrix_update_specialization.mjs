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

function compileInstancedRotation(matrix,matrixText,maxMemoryPages,maxIterations) {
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
  return {bytes:artifact.wasm.length,args:JSON.stringify(Buffer.from(artifact.wasm).toString('base64'))+','+
    JSON.stringify(orders)+','+maxMemoryPages+','+JSON.stringify({stride:INSTANCE_MATRIX_STRIDE,coefficients,constants:[...constants]})};
}

export function specializeInstancedMatrixBase(source,{runtimeModule,matrixSource,maxMemoryPages=2048,maxIterations=100000000,translationOnly=false,instanceTint=true}={}) {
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
  const kernel=translationOnly?null:compileInstancedRotation(matrix,matrixText,maxMemoryPages,maxIterations);
  const token=fresh(source,'kernel'),create=fresh(source,'create'),owner=fresh(source,'owner'),bind=fresh(source,'bind');
  const constructor=normalMethod(mesh,'constructor'),superCall=constructor.body.body.find(node=>node.expression?.callee?.type==='Super');
  const indexed=[],witness=fresh(source,'data'),registered=role==='core'?[matrix,mesh]:[mesh];
  let scratch='',tintImport='';
  if(role==='core'){
    registered.push(...['Object3D','Euler','Quaternion','Vector3'].map(name=>classes.get(name)));
    // These private temporaries can themselves have escaped through an
    // earlier method override. Capture their actual core-local identities.
    const receiver=(cls,name,key)=>{
      let id;
      walk.simple(normalMethod(cls,name),{CallExpression(node){
        if(property(node.callee)===key)id=node.callee.object.name;
      }});
      return id;
    };
    const defaults=normalMethod(matrix,'makeRotationFromQuaternion').body.body[0].argument.arguments;
    scratch=',['+[receiver(matrix,'decompose','set'),receiver(matrix,'decompose','copy'),
      receiver(classes.get('Euler'),'setFromQuaternion','makeRotationFromQuaternion'),defaults[0].name,defaults[2].name].join(',')+']';
    if(instanceTint){
      // Both allocations belong to the hash-pinned core. Capture the spaces
      // before define() passes them to Object.assign, and the Color before
      // its constructor can return a different object from an overridden set.
      const color=classes.get('Color'),tint=fresh(source,'tint');
      const start=normalMethod(color,'constructor').body.start+1;
      const definition=acorn.parseExpressionAt(source,source.indexOf('ColorManagement.define('),{ecmaVersion:'latest'});
      const spaces=definition.arguments[0];
      registered.push(color);
      tintImport=',registerInstanceTint as '+tint;
      indexed.push({start,end:start,text:'\n'+witness+'(this);\n'},
        {start:spaces.start,end:spaces.start,text:tint+'('+token+',ColorManagement,'},{start:spaces.end,end:spaces.end,text:')'});
    }
  }
  if(role==='core'&&!translationOnly){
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
    ',registerInstancedMatrixData as '+witness+tintImport+
    ',registerInstancedMatrixOwner as '+owner+',bindInstancedMatrixClass as '+bind+'} from '+JSON.stringify(runtimeModule)+';\nvar '+token+'='+create+'('+
    (kernel?.args??'')+');\n',
    edits:[{start:superCall.end,end:superCall.end,text:'\n'+owner+'(this,'+token+');\n'},
      ...indexed,...registered.map(cls=>({start:cls.end,end:cls.end,text:'\n'+register+'('+token+','+JSON.stringify(cls.id.name)+','+
        cls.id.name+(cls.id.name==='Object3D'?scratch:'')+');\n'})),
      ...(role==='core'?[]:[{start:mesh.end,end:mesh.end,text:'\n'+bind+'('+token+',"Matrix4",Matrix4);\n'}])],
    report:kernel&&{kind:'pinned-instanced-matrix-kernel',role,sourceDerived:true,wasmBytes:kernel.bytes,bytesPerInstance:INSTANCE_MATRIX_STRIDE*8,
      sharedMatrixLayout:{fixedBytes:128,bytesPerInstance:128},
      ...(role==='core'?{indexedMatrixLayout:{bytesPerInstance:256}}:{}),
      upstreamCommit:'148ef33ecb6d2502ff796d4554abd1549c95d519',retainedMath:['cos','sin'],accelerationClaim:false}};
}

// Only this closed side branch can share the translation prefix. Unify the
// lexical roles, including both palette choices, rather than matching names.
function distanceTint(branch,index,mesh,object,gate,control){
  const body=branch.consequent.body;
  if(!Array.isArray(body)||body.length!==5)return null;
  const [current,next,distance]=body.slice(0,3).map(s=>s.kind==='const'&&s.declarations.length===1?s.declarations[0]:null);
  const choice=body[3],write=body[4].expression;
  const slot=node=>node?.type==='MemberExpression'&&node.computed&&!node.optional&&identifier(node.object)&&identifier(node.property);
  const call=(node,key,n)=>node?.type==='CallExpression'&&!node.optional&&property(node.callee)===key&&node.arguments.length===n;
  if(![current,next,distance].every(d=>identifier(d?.id))||!slot(current.init)||!slot(next.init)||
    next.init.object.name!==current.init.object.name||!call(write,'setColorAt',2)||!identifier(write.callee.object,mesh)||
    !identifier(write.arguments[0],index)||!identifier(write.arguments[1]))return null;
  const ratio=distance.init,test=choice.test,color=write.arguments[1].name;
  if(ratio?.operator!=='/'||!identifier(ratio.right)||!call(ratio.left,'length',0)||
    property(ratio.left.callee.object)!=='position'||!identifier(ratio.left.callee.object.object,object)||
    choice.type!=='IfStatement'||test.operator!=='<='||!identifier(test.left,distance.id.name)||
    property(test.right)!==gate||!identifier(test.right.object,control))return null;
  function base(block,tint){
    const multiply=block?.body?.length===1&&block.body[0].expression;
    if(!call(multiply,'multiply',1)||!identifier(multiply.arguments[0],tint))return null;
    const set=multiply.callee.object;
    if(!call(set,'set',1)||!identifier(set.callee.object,color)||!slot(set.arguments[0])||
      !identifier(set.arguments[0].property,index))return null;
    return set.arguments[0].object.name;
  }
  const bases=base(choice.consequent,next.id.name);
  if(!bases||base(choice.alternate,current.id.name)!==bases)return null;
  const captures=[bases,current.init.object.name,current.init.property.name,next.init.property.name,ratio.right.name,color];
  const names=[index,mesh,object,control,current.id.name,next.id.name,distance.id.name,...captures];
  return new Set(names).size===names.length?captures:null;
}

// A decompose / replace one translation / recompose loop can leave all other
// columns in place on a proved diagonal basis. Rebuild just the numeric RHS
// over a private array, never the surrounding application or its color branch.
function translation(loop,index){
  const [read,decompose,assign,update,write,branch]=loop.body.body.map(s=>
    s.type==='ExpressionStatement'?s.expression:s);
  const call=(node,key,n)=>node.type==='CallExpression'&&!node.optional&&property(node.callee)===key&&node.arguments.length===n;
  if(!call(read,'getMatrixAt',2)||!identifier(read.callee.object)||!call(update,'updateMatrix',0)||
    !identifier(update.callee.object)||!call(decompose,'decompose',3)||!call(write,'setMatrixAt',2))return null;
  const mesh=read.callee.object.name,object=update.callee.object.name;
  const field=(node,key)=>property(node)===key&&identifier(node.object,object);
  const axis=['x','y','z'].indexOf(property(assign.left));
  if(property(loop.test.right)!=='count'||!identifier(loop.test.right.object,mesh)||!identifier(write.callee.object,mesh)||
    ![read,write].every(c=>identifier(c.arguments[0],index)&&field(c.arguments[1],'matrix'))||
    !field(decompose.callee.object,'matrix')||!['position','quaternion','scale'].every((key,i)=>field(decompose.arguments[i],key))||
    assign.type!=='AssignmentExpression'||assign.operator!=='='||axis<0||!field(assign.left.object,'position'))return null;
  let gate=null,control=null,array=null,scalar=null;
  if(branch){
    const test=branch.test;
    if(branch.type!=='IfStatement'||branch.alternate||test.type!=='BinaryExpression'||test.operator!=='>'||
      test.right.type!=='Literal'||test.right.value!==0||property(test.left)===null||!identifier(test.left.object))return null;
    gate=property(test.left);control=test.left.object.name;
  }
  function numeric(node){
    if(node.type==='Literal'&&Number.isFinite(node.value))return String(node.value);
    if(identifier(node)&&node.name===(scalar??=node.name))return 'factor';
    if(node.type==='MemberExpression'&&node.computed&&!node.optional&&identifier(node.property,index)&&
      identifier(node.object)&&node.object.name===(array??=node.object.name))return 'values[i]';
    if(node.type==='BinaryExpression'&&['+','-','*','/'].includes(node.operator)){
      const a=numeric(node.left),b=numeric(node.right);
      if(a&&b)return '('+a+node.operator+b+')';
    }
    if(['abs','sin','cos'].includes(property(node.callee))&&identifier(node.callee.object,'Math')&&
      node.type==='CallExpression'&&!node.optional&&node.arguments.length===1){
      const arg=numeric(node.arguments[0]);if(arg)return 'Math.'+property(node.callee)+'('+arg+')';
    }
    return null;
  }
  const expression=numeric(assign.right),captures=[mesh,object,array,scalar,control];
  const names=[index,'Math',...captures.filter(name=>name!==null)];
  if(!array||!expression||new Set(names).size!==names.length)return null;
  const tint=branch&&distanceTint(branch,index,mesh,object,gate,control);
  return {mode:'translation',captures,gate,axis,expression,tint};
}

function shape(loop) {
  const init=loop.init, index=init?.declarations?.[0],limit=init?.declarations?.[1];
  if(init?.type!=='VariableDeclaration'||init.kind!=='let'||init.declarations.length>2||!identifier(index.id)||
    index.init?.type!=='Literal'||index.init.value!==0||loop.test?.type!=='BinaryExpression'||loop.test.operator!=='<'||
    !identifier(loop.test.left,index.id.name)||
    loop.update?.type!=='UpdateExpression'||loop.update.operator!=='++'||!identifier(loop.update.argument,index.id.name)||
    loop.body.type!=='BlockStatement'||![3,4,5,6].includes(loop.body.body.length))return null;
  const body=loop.body.body,indexed=body.length===5;
  if(!limit&&body.length>=5&&body[0].type==='ExpressionStatement')return translation(loop,index.id.name);
  if(body.length===6)return null;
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
export const instancedMatrixFallback=mode=>mode==='translation'?'original-loop-from-first-unpublished-index':INSTANCE_FALLBACK;
export function instancedMatrixCandidate(node,ancestors,bindings,onRefusal) {
  if(ancestors.at(-2)?.type==='LabeledStatement')return null;
  const candidate=shape(node);if(!candidate)return null;
  const scopes=ancestors.slice(0,-1).reverse();
  if(candidate.captures.some(name=>name!==null&&(name==='arguments'||!scopes.some(scope=>bindings(scope,node).has(name)))))return null;
  if(candidate.tint?.some(name=>name==='arguments'||!scopes.some(scope=>bindings(scope,node).has(name))))candidate.tint=null;
  if(candidate.mode==='translation'&&scopes.some(scope=>bindings(scope,node).has('Math')))return null;
  // Passing the scratch matrix to setMatrixAt during *initialization* is
  // ordinary. Its live aliases and methods are checked again at each call.
  const hazard=visibleUpdateHazard(node,ancestors,bindings,candidate.mode==='translation'?
    candidate.captures.filter((_,i)=>i!==1):candidate.captures);
  if(hazard){onRefusal?.(hazard);return null;}
  return candidate;
}

export function specializeInstancedMatrixLoops(source,{runtimeModule,maxLoops=32,maxMemoryPages=2048,maxIterations=100000000}={}) {
  const unchanged={changed:false,edits:[],header:'',report:null};
  if(!source.includes('getMatrixAt')||!source.includes('setMatrixAt'))return unchanged;
  // Escaped names have the same lexical identity as their decoded spelling.
  const identifiers=new Set(),local=name=>fresh(source,name,identifiers);
  let ast;try{ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module',locations:true,onToken(token){
    if(token.type===acorn.tokTypes.name && token.value.startsWith('__f3d_instance_update_'))identifiers.add(token.value);
  }});}catch{return unchanged;}
  const bindings=numericLoopScopeBindings(),edits=[],loops=[],attempt=local('try_loop'),register=local('array');
  const translate=local('translate'),data=local('data'),controls=new Set(),plans=[];
  walk.fullAncestor(ast,(node,_state,ancestors)=>{
    if(node.type!=='ForStatement'||loops.length>=maxLoops)return;
    const candidate=instancedMatrixCandidate(node,ancestors,bindings);if(!candidate)return;
    const inputs=local('inputs_'+loops.length);
    if(candidate.mode==='translation'){
      const {expression,axis,gate,captures,tint}=candidate;
      const artifact=compileNumericKernel('function translate(values,count,factor){for(let i=0;i<count;i++){values[i]='+expression+';}}',
        {parameterTypes:['f64[]','f64','f64'],generalControl:true,allowMath:true,maxMemoryPages,maxIterations,
          sourceName:'instanced translation '+node.loc.start.line});
      const token=local('translation_'+loops.length),index=node.init.declarations[0].id.name;
      plans.push('var '+token+'={base64:'+JSON.stringify(Buffer.from(artifact.wasm).toString('base64'))+
        ',axis:'+axis+',gate:'+JSON.stringify(gate)+',resolveMath:()=>Math,attempted:false,kernel:null};\n');
      if(gate!==null)controls.add(captures[4]);
      loops.push({sourceSpan:{start:node.start,end:node.end,line:node.loc.start.line,column:node.loc.start.column},
        mode:candidate.mode,axis:'xyz'[axis],wasmBytes:artifact.wasm.length,retainedMath:artifact.manifest.mathImports??[],
        ...(tint?{retainedTint:'distance'}:{}),sourceTail:1,bytesPerInstance:8});
      // Re-read lexical inputs after a retained row. The cursor belongs to
      // this loop invocation, including through a reentrant seed getter.
      const next=local('next_'+loops.length),run=local('run_'+loops.length),start=node.body.start+1;
      const args=captures.concat(tint||[]).map((name,i)=>name??(i===3?'0':'null')).join(',');
      edits.push({start:node.init.end,end:node.init.end,text:','+next+'=0'},
        {start,end:start,text:'\nif('+index+'==='+next+'){let '+inputs+';try{'+inputs+'=['+args+'];}catch{}'+
          'const '+run+'='+inputs+'&&'+translate+'('+token+','+inputs+','+index+');'+
          'if('+run+'){'+index+'='+run+'.resume;'+next+'='+run+'.next;}}\n'});
      return;
    }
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
  if(plans.length||loops.some(loop=>loop.mode==='euler'||loop.mode==='indexed'))walk.simple(ast,{
    ArrayExpression(node){edits.push({start:node.start,end:node.start,text:'('+register+'('},{start:node.end,end:node.end,text:'))'});},
    VariableDeclarator({id,init}){
      if(controls.has(id.name)&&init?.type==='ObjectExpression')edits.push(
        {start:init.start,end:init.start,text:data+'('},{start:init.end,end:init.end,text:')'});
    },
  });
  return {changed:true,edits,header:'import {tryInstancedMatrixLoop as '+attempt+',registerInstancedMatrixArray as '+register+
    (plans.length?',tryInstancedTranslation as '+translate+',registerInstancedMatrixData as '+data:'')+
    '} from '+JSON.stringify(runtimeModule)+';\n'+plans.join(''),report:{kind:'source-instanced-matrix-loops',compiledLoops:loops.length,
      sourceDerived:true,accelerationClaim:false,loops:loops.map(loop=>({retainedMath:loop.mode==='euler'?['cos','sin']:[],...loop,
        ownership:'synchronous-copying-transaction',fallback:instancedMatrixFallback(loop.mode)}))}};
}
