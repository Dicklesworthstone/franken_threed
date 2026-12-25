/** Source-shaped object update islands. Pinned constructors establish allocation
 * and callback witnesses; application syntax supplies the actual component
 * operations. Trigonometry remains the guarded source Math implementation. */
import {createHash} from 'node:crypto';
import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import {normalClasses,normalMethod} from './geometry_normals_compile.mjs';
import {compileNumericKernel} from './numeric_kernel.mjs';
import {numericLoopScopeBindings,visibleUpdateHazard} from './numeric_loop_islands.mjs';
import {sourceBlob} from './marching_cubes_specialization.mjs';

const CORE_HASH='9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
const SOURCE_BLOBS={Object3D:'a0a09156f7e781130de6a361cf2c443b8c27d925',
  Euler:'5a19278c75a36e01454ae988d59c178a8295a14a',Quaternion:'c9faca31665218cee87a7110e2badc7ba868beca'};
const XYZ=['x','y','z'],OPERATORS=['+','-','*','/'];
export const EULER_UPDATE_STRIDE=7;
const generatedName=(role,isTaken)=>{
  let name='__f3d_euler_'+role;
  while(isTaken(name))name+='_';
  return name;
};
const property=node=>node?.type!=='MemberExpression' || node.optional?null:
  !node.computed && node.property.type==='Identifier'?node.property.name:
    node.computed && node.property.type==='Literal' && typeof node.property.value==='string'?node.property.value:null;
const identifier=(node,name)=>node?.type==='Identifier' && (name===undefined || node.name===name);

export function eulerUpdateSourceRole(source) {
  if(typeof source!=='string')return null;
  const blob=sourceBlob(source);
  for(const [role,expected] of Object.entries(SOURCE_BLOBS))if(blob===expected)return role;
  return createHash('sha256').update(source).digest('hex')===CORE_HASH?'core':null;
}

export function specializeEulerUpdateBase(source,{runtimeModule,eulerSource,quaternionSource,maxMemoryPages=2048,maxIterations=100000000}={}) {
  const role=eulerUpdateSourceRole(source),unchanged={changed:false,edits:[],header:''};
  if(!role)return unchanged;
  const fresh=role=>generatedName(role,name=>source.includes(name));
  const classes=normalClasses(source);
  if(role==='Euler' || role==='Quaternion') {
    const cls=classes.get(role),ctor=normalMethod(cls,'constructor');
    const register=fresh('class'),numeric=fresh('numeric');
    // The local class definition and its fresh instances are witnessed here.
    // An Object3D module later binds its actual imports through that identity;
    // it never probes a replaced constructor to infer compatible behavior.
    return {changed:true,header:'import {registerEulerUpdateClass as '+register+',registerEulerUpdateNumeric as '+numeric+
      '} from '+JSON.stringify(runtimeModule)+';\n',edits:[
      {start:ctor.body.start+1,end:ctor.body.start+1,text:'\n'+numeric+'(this,null,'+JSON.stringify(role)+','+role+');\n'},
      {start:cls.end,end:cls.end,text:'\n'+register+'(null,'+JSON.stringify(role)+','+role+');\n'},
    ]};
  }
  if(role!=='core' && (eulerUpdateSourceRole(eulerSource)!=='Euler' || eulerUpdateSourceRole(quaternionSource)!=='Quaternion'))return unchanged;
  const quaternionText=role==='core'?source:quaternionSource;
  const object=classes.get('Object3D'),quaternion=(role==='core'?classes:normalClasses(quaternionText)).get('Quaternion');
  const method=normalMethod(quaternion,'setFromEuler');
  const branches=method.body.body.find(node=>node.type==='SwitchStatement').cases.filter(node=>node.test);
  const orders=branches.map(node=>node.test.value),base='offset';
  const component=axis=>{
    const p=axis*3,left='state['+base+'+plan['+p+']]',right='state['+base+'+'+(3+axis)+']';
    return '(plan['+(p+2)+']===0?'+left+'+'+right+':plan['+(p+2)+']===1?'+left+'-'+right+
      ':plan['+(p+2)+']===2?'+left+'*'+right+':plan['+(p+2)+']===3?'+left+'/'+right+':'+left+')';
  };
  function arithmetic(node) {
    const edits=[];
    walk.simple(node,{MemberExpression(value){
      if(value.object.type==='ThisExpression' && ['_x','_y','_z','_w'].includes(property(value)))
        edits.push({start:value.start,end:value.end,text:'state['+base+'+'+(3+['_x','_y','_z','_w'].indexOf(property(value)))+']'});
    }});
    let text=quaternionText.slice(node.start,node.end);
    for(const edit of edits.sort((a,b)=>b.start-a.start))text=text.slice(0,edit.start-node.start)+edit.text+text.slice(edit.end-node.start);
    return text;
  }
  // The pinned source aliases Math.cos and Math.sin. Bind its original calls
  // to guarded native imports, preserving the exact arguments and call order.
  const trig=method.body.body.filter(node=>node.type==='VariableDeclaration' &&
    ['cos','sin'].includes(node.declarations[0].init?.callee?.name)).map(node=>{
    const call=node.declarations[0].init;
    return quaternionText.slice(node.start,call.start)+'Math.'+quaternionText.slice(call.start,node.end);
  }).join('\n');
  // Read the three Euler inputs, three velocity terms and order before writing
  // the seven public outputs into those same cells. No trig staging is needed.
  const kernelSource='function updateEulerChildren(state,plan,count){for(let i=0;i<count;i++){const offset=i*'+EULER_UPDATE_STRIDE+';'+
    'const order=state[offset+6];'+XYZ.map((axis,index)=>'const '+axis+'='+component(index)+';').join('')+trig+
    XYZ.map((axis,index)=>'state[offset+'+index+']='+axis+';').join('')+
    branches.map((branch,index)=>(index?'else ':'')+'if(order==='+index+'){'+
      branch.consequent.filter(node=>node.type!=='BreakStatement').map(arithmetic).join('\n')+'}').join('')+'}}';
  const artifact=compileNumericKernel(kernelSource,{parameterTypes:['f64[]','f64[]','f64'],generalControl:true,allowMath:true,
    maxMemoryPages,maxIterations,sourceName:'pinned Euler.set / Object3D.onRotationChange / Quaternion.setFromEuler'});
  const token=fresh('kernel'),create=fresh('create_kernel'),register=fresh('class');
  const numeric=fresh('numeric'),owner=fresh('owner'),data=fresh('data'),bind=fresh('bind'),edits=[];
  for(const name of role==='core'?['Euler','Quaternion']:[]) {
    const cls=classes.get(name),ctor=normalMethod(cls,'constructor');
    edits.push({start:ctor.body.start+1,end:ctor.body.start+1,text:'\n'+numeric+'(this,'+token+','+JSON.stringify(name)+');\n'});
    edits.push({start:cls.end,end:cls.end,text:'\n'+register+'('+token+','+JSON.stringify(name)+','+name+');\n'});
  }
  const ctor=normalMethod(object,'constructor');
  const userData=ctor.body.body.find(node=>node.expression?.left?.property?.name==='userData').expression.right;
  edits.push({start:userData.start,end:userData.end,text:data+'('+source.slice(userData.start,userData.end)+')'});
  edits.push({start:ctor.body.end-1,end:ctor.body.end-1,text:'\n'+owner+'(this,rotation,quaternion,onRotationChange,'+token+');\n'});
  if(role==='Object3D')edits.push({start:object.end,end:object.end,text:'\n'+bind+'('+token+',"Euler",Euler);\n'+
    bind+'('+token+',"Quaternion",Quaternion);\n'});
  return {changed:true,edits,header:'import {createEulerUpdateKernel as '+create+',registerEulerUpdateClass as '+register+
    ',registerEulerUpdateNumeric as '+numeric+',registerEulerUpdateOwner as '+owner+',registerEulerUpdateData as '+data+',bindEulerUpdateClass as '+bind+
    '} from '+JSON.stringify(runtimeModule)+';\nvar '+token+'='+create+'('+JSON.stringify(Buffer.from(artifact.wasm).toString('base64'))+
    ','+JSON.stringify(orders)+','+maxMemoryPages+','+EULER_UPDATE_STRIDE+','+artifact.manifest.maxIterations+');\n',
    report:{kind:'pinned-euler-kernel',role,sourceDerived:true,wasmBytes:artifact.wasm.length,bytesPerObject:EULER_UPDATE_STRIDE*8,
      maxIterations:artifact.manifest.maxIterations,
      upstreamCommit:'148ef33ecb6d2502ff796d4554abd1549c95d519',retainedMath:['cos','sin'],accelerationClaim:false}};
}

// A pinned Euler setter only writes its axis and calls onRotationChange.
// With the original callback and an unobserved, fully overwritten quaternion,
// only the last quaternion matters. Each axis must read its own original value.
function axisUpdates(loop,group,child) {
  const constants=[null,null,null],operations=[];
  // The copy operation preserves an untouched component, including negative zero.
  for(let i=0;i<3;i++)operations.push(i,i,OPERATORS.length);
  for(const statement of loop.body.body.slice(1)){
    const update=statement.expression;
    if(statement.type!=='ExpressionStatement' || update?.type!=='AssignmentExpression' ||
      !['+=','-='].includes(update.operator) || update.right.type!=='Literal' ||
      !Number.isFinite(update.right.value))return null;
    const axis=XYZ.indexOf(property(update.left));
    if(axis<0 || constants[axis]!==null || property(update.left.object)!=='rotation' ||
      !identifier(update.left.object.object,child))return null;
    operations[3*axis+2]=OPERATORS.indexOf(update.operator[0]);
    constants[axis]=update.right.value;
  }
  return {group,captures:[group],bound:'null',childrenBound:true,boundField:null,
    operations,constants,scale:null,path:[],scales:[]};
}

function shape(loop) {
  const declaration=loop.init;
  if(declaration?.type!=='VariableDeclaration' || declaration.kind!=='let' || declaration.declarations.length>2)return null;
  const [index,limit]=declaration.declarations;
  if(!identifier(index.id) || index.init?.type!=='Literal' || index.init.value!==0 ||
    loop.test?.type!=='BinaryExpression' || loop.test.operator!=='<' || !identifier(loop.test.left,index.id.name) ||
    loop.update?.type!=='UpdateExpression' || loop.update.operator!=='++' || !identifier(loop.update.argument,index.id.name) ||
    loop.body.type!=='BlockStatement' || loop.body.body.length<2 || loop.body.body.length>4)return null;
  const [objectStatement,speedStatement,callStatement]=loop.body.body;
  const local=statement=>statement.type==='VariableDeclaration' && ['const','let'].includes(statement.kind) &&
    statement.declarations.length===1 && identifier(statement.declarations[0].id)?statement.declarations[0]:null;
  const child=local(objectStatement),speed=local(speedStatement),element=child?.init;
  if(!child || element?.type!=='MemberExpression' || !element.computed || element.optional ||
    !identifier(element.property,index.id.name))return null;
  const direct=identifier(element.object);
  if(!direct && (property(element.object)!=='children' || !identifier(element.object.object)))return null;
  const group=(direct?element.object:element.object.object).name,path=[];
  if(child.id.name===index.id.name || [index.id.name,child.id.name].includes(group))return null;
  const bound=limit?limit.init:loop.test.right;
  const lengthBound=property(bound)==='length' && (direct?identifier(bound.object,group):
    property(bound.object)==='children' && identifier(bound.object.object,group));
  // A cached bound must read this very list. No other initializer may be
  // skipped on admission or repeated when the source resumes after a chunk.
  if(limit && (!lengthBound || !identifier(limit.id) || limit.id.name===group ||
    !identifier(loop.test.right,limit.id.name)))return null;
  if(!speed){
    const axes=lengthBound && axisUpdates(loop,group,child.id.name);
    return axes && {...axes,direct};
  }
  if(loop.body.body.length!==3 || speed.id.name===index.id.name || speed.id.name===group)return null;
  let current=speed.init;
  while(property(current)!==null){path.unshift(property(current));current=current.object;}
  if(!identifier(current,child.id.name) || path.length<1 || path.length>8)return null;
  const call=callStatement.type==='ExpressionStatement'?callStatement.expression:null;
  if(call?.type!=='CallExpression' || call.optional || call.arguments.length!==3 || property(call.callee)!=='set' ||
    property(call.callee.object)!=='rotation' || !identifier(call.callee.object.object,child.id.name))return null;
  const operations=[],scales=[];
  let scale=null;
  for(const argument of call.arguments){
    if(argument.type!=='BinaryExpression' || !OPERATORS.includes(argument.operator))return null;
    const left=argument.left;
    let velocity=argument.right,mode='none';
    // A declarative frame step may be read once while every row stays pure.
    // Preserve the operand order for each component, including division.
    if(velocity.type==='BinaryExpression'){
      const {left,right,operator}=velocity;
      const leading=operator==='*' && identifier(left);
      const trailing=['*','/'].includes(operator) && identifier(right);
      if(!leading && !trailing)return null;
      const name=leading?left.name:right.name;
      if([index.id.name,limit?.id.name,child.id.name,speed.id.name].includes(name) || (scale!==null && scale!==name))return null;
      scale=name;velocity=leading?right:left;
      mode=leading?'premultiply':operator==='*'?'multiply':'divide';
    }
    if(!XYZ.includes(property(left)) || property(left.object)!=='rotation' || !identifier(left.object.object,child.id.name) ||
      !XYZ.includes(property(velocity)) || !identifier(velocity.object,speed.id.name))return null;
    operations.push(XYZ.indexOf(property(left)),XYZ.indexOf(property(velocity)),OPERATORS.indexOf(argument.operator));
    scales.push(mode);
  }
  const shared={group,direct,path,operations,scales,scale,captures:scale===null?[group]:[group,scale]};
  if(identifier(bound))return bound.name===index.id.name?null:
    {...shared,bound:bound.name,boundField:null,captures:[...shared.captures,bound.name]};
  if(bound.type==='Literal' && typeof bound.value==='number')return {...shared,bound:bound.raw,boundField:null};
  if(lengthBound)return {...shared,bound:'null',boundField:null,childrenBound:true};
  if(property(bound)!==null && identifier(bound.object) && bound.object.name!==index.id.name)
    return {...shared,bound:bound.object.name,boundField:property(bound),captures:[...shared.captures,bound.object.name]};
  return null;
}

export const EULER_FALLBACK='original-loop-from-first-unpublished-index';
export function eulerUpdateCandidate(node,ancestors,bindings,onRefusal) {
  if(ancestors.at(-2)?.type==='LabeledStatement')return null;
  const candidate=shape(node);if(!candidate)return null;
  const scopes=ancestors.slice(0,-1).reverse();
  const owner=name=>scopes.find(scope=>bindings(scope,node).has(name));
  if(candidate.captures.some(name=>name==='arguments' || !owner(name)))return null;
  const hazard=visibleUpdateHazard(node,ancestors,bindings,candidate.captures);
  if(hazard){onRefusal?.(hazard);return null;}
  return {...candidate,owner};
}

/** Application spelling is irrelevant. Admission requires the exact ordinary
 * loop/call shape, declarative captures, then runtime allocation/alias/method
 * proofs. Unknown source, getters, callbacks and coercions keep the original. */
export function specializeEulerUpdateLoops(source,{runtimeModule,maxLoops=32}={}) {
  const unchanged={changed:false,edits:[],header:'',report:null};
  if(!source.includes('rotation') || !source.includes('for'))return unchanged;
  // A Unicode escape can spell any of our generated locals without those
  // literal bytes appearing in source. Reserve decoded token names, including
  // bindings in loop headers and module imports.
  const identifiers=new Set(),localName=role=>generatedName(role,name=>identifiers.has(name));
  let ast;
  try{ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module',locations:true,onToken(token){
    if(token.type===acorn.tokTypes.name && token.value.startsWith('__f3d_euler_'))identifiers.add(token.value);
  }});}catch{return unchanged;}
  const bindings=numericLoopScopeBindings(),edits=[],plans=[],literalRegistrations=new Set();
  const create=localName('create_plan'),attempt=localName('try_loop'),register=localName('literal');
  walk.fullAncestor(ast,(node,_state,ancestors)=>{
    if(node.type!=='ForStatement' || plans.length>=maxLoops)return;
    const candidate=eulerUpdateCandidate(node,ancestors,bindings);if(!candidate)return;
    const serial=plans.length,token=localName('plan_'+serial),args=localName('inputs_'+serial);
    // The source API/control object remains ordinary and keeps its identity.
    // Only its literal allocation is witnessed; a proxy or rebound unregistered
    // object can never acquire the witness by shape or prototype imitation.
    function witness(name,type){
      const scope=candidate.owner(name);
      for(const statement of scope?.body instanceof Array?scope.body:[]){
        const value=statement.declaration??statement;
        if(value.type!=='VariableDeclaration')continue;
        for(const d of value.declarations)if(identifier(d.id,name) && d.init?.type===type && !literalRegistrations.has(d.init)){
          literalRegistrations.add(d.init);edits.push({start:d.init.start,end:d.init.start,text:register+'('},{start:d.init.end,end:d.init.end,text:')'});
        }
      }
    }
    if(candidate.direct)witness(candidate.group,'ArrayExpression');
    if(candidate.boundField!==null)witness(candidate.bound,'ObjectExpression');
    const metadata={boundField:candidate.boundField,childrenBound:candidate.childrenBound===true,path:candidate.path,operations:candidate.operations,scales:candidate.scales,scaleBinding:candidate.scale};
    if(candidate.direct)metadata.direct=true;
    if(candidate.constants)metadata.constants=candidate.constants;
    plans.push({token,metadata,sourceSpan:{start:node.start,end:node.end,line:node.loc.start.line,column:node.loc.start.column}});
    // Capture failures (e.g. a zero-trip loop with a TDZ body binding) merely
    // retain the original. Dispatch/publication is outside this catch so a
    // post-publication exception can never replay source effects.
    const resume=localName('resume_'+serial),initial=node.init.declarations[0].init;
    const fallback=source.slice(node.start,initial.start)+resume+source.slice(initial.end,node.end);
    edits.push({start:node.start,end:node.end,text:'{let '+args+';try{'+args+'=['+candidate.group+','+candidate.bound+','+(candidate.scale??'1')+'];}catch{}\n'+
      'const '+resume+'='+args+'?'+attempt+'('+args+'[0],'+args+'[1],'+token+','+args+'[2]):0;'+
      'if('+resume+'>=0){'+fallback+'}}'});
  });
  if(!plans.length)return unchanged;
  return {changed:true,edits,header:'import {createEulerUpdatePlan as '+create+',tryEulerUpdateLoop as '+attempt+
    ',registerEulerUpdateData as '+register+'} from '+JSON.stringify(runtimeModule)+';\n'+
    plans.map(plan=>'var '+plan.token+'='+create+'('+JSON.stringify(plan.metadata)+');').join('\n')+'\n',
    report:{kind:'source-euler-update-loops',compiledLoops:plans.length,sourceDerived:true,accelerationClaim:false,
      loops:plans.map(({sourceSpan,metadata})=>({sourceSpan,...metadata,retainedMath:['cos','sin'],
        ownership:'synchronous-copying-transaction',fallback:EULER_FALLBACK,
        cancellationBoundary:'after-source-operation-returns-or-throws'}))}};
}
