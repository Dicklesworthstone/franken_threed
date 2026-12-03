/** Expand the pinned skinning and bounds arithmetic without changing its order.
 * The source methods keep allocation, makeEmpty and all conservative execution. */
import * as walk from 'acorn-walk';
import {normalClasses,normalMethod} from './geometry_normals_compile.mjs';
import {compileNumericKernel} from './numeric_kernel.mjs';

const path=node=>node?.type==='ThisExpression'?'this':node?.type==='Identifier'?node.name:
  node?.type==='MemberExpression'&&!node.computed?path(node.object)+'.'+node.property.name:null;
const cells=(name,offset,width=3)=>['x','y','z','w'].slice(0,width).map((axis,i)=>[name+'.'+axis,`state[${offset}+${i}]`]);
function rewrite(source,node,bindings=new Map(),replace=()=>null) {
  const edits=[];
  walk.fullAncestor(node,(value,_state,parents)=>{
    const parent=parents.at(-2);
    if(value.type==='Identifier'&&parent?.type==='MemberExpression'&&parent.property===value&&!parent.computed)return;
    const text=replace(value)??bindings.get(path(value));
    if(text!==undefined&&text!==null)edits.push({start:value.start,end:value.end,text});
  });
  const selected=[];let end=-1;
  for(const edit of edits.sort((a,b)=>a.start-b.start||b.end-a.end))if(edit.start>=end){selected.push(edit);end=edit.end;}
  let result=source.slice(node.start,node.end);
  for(const edit of selected.reverse())result=result.slice(0,edit.start-node.start)+edit.text+result.slice(edit.end-node.start);
  return result;
}

export function deriveSkinnedBounds(sources) {
  const definitions=new Map();
  for(const source of new Set(Object.values(sources)))for(const [name,cls]of normalClasses(source))definitions.set(name,{source,cls});
  const method=(Class,name)=>{const {source,cls}=definitions.get(Class);return {source,node:normalMethod(cls,name)};};
  const helpers=new Map();
  function helper(name,Class,methodName,parameters,bindings,replace=()=>null,filter=()=>true) {
    const {source,node}=method(Class,methodName);
    const body=node.body.body.filter(statement=>!(statement.type==='ReturnStatement'&&statement.argument?.type==='ThisExpression')&&filter(statement))
      .map(statement=>rewrite(source,statement,bindings,replace)).join('\n');
    helpers.set(name,`function ${name}(${parameters}){${body}}`);
  }
  for(const width of [3,4]) {
    const Class='Vector'+width,fields=new Map(cells('this','offset',width));
    // Every call supplies all components; Vector3's optional-z branch is dead.
    helper('set'+width,Class,'set','state,offset,'+['x','y','z','w'].slice(0,width),fields,()=>null,
      statement=>statement.type!=='IfStatement');
    helper('load'+width,Class,'fromBufferAttribute','state,offset,values,index',fields,node=>
      node.type==='CallExpression'&&path(node.callee)?.startsWith('attribute.get')?
        `values[index*${width}+${['getX','getY','getZ','getW'].indexOf(node.callee.property.name)}]`:null);
    helper('apply'+width,Class,'applyMatrix4','state,offset,matrices,base',fields,node=>
      node.type==='MemberExpression'&&node.computed&&node.object.name==='e'?`matrices[base+${node.property.value}]`:null,
    statement=>statement.declarations?.[0]?.id.name!=='e');
  }
  for(const [name,parameters,bindings]of [
    ['copy','state,offset,other',new Map([...cells('this','offset'),...cells('v','other')])],
    ['add','state,offset,other',new Map([...cells('this','offset'),...cells('v','other')])],
    ['sub','state,offset,other',new Map([...cells('this','offset'),...cells('v','other')])],
    ['min','state,offset,other',new Map([...cells('this','offset'),...cells('v','other')])],
    ['max','state,offset,other',new Map([...cells('this','offset'),...cells('v','other')])],
    ['subVectors','state,offset,a,b',new Map([...cells('this','offset'),...cells('a','a'),...cells('b','b')])],
    ['addScaledVector','state,offset,other,s',new Map([...cells('this','offset'),...cells('v','other')])],
    ['lengthSq','state,offset',new Map(cells('this','offset'))],
  ])helper(name==='lengthSq'?'vectorLengthSq':name,'Vector3',name,parameters,bindings);
  helper('copy4','Vector4','copy','state,offset,other',new Map([...cells('this','offset',4),...cells('v','other',4)]),
    node=>node.type==='ConditionalExpression'?`state[other+3]`:null);
  const product=method('Matrix4','multiplyMatrices');
  helpers.set('multiply',`function multiply(matrices,left,right,state,offset){`+
    product.node.body.body.slice(3,-1).map(node=>rewrite(product.source,node,new Map(),value=>{
      if(value.type!=='MemberExpression'||!value.computed)return null;
      return value.object.name==='ae'?`matrices[left+${value.property.value}]`:
        value.object.name==='be'?`matrices[right+${value.property.value}]`:
        value.object.name==='te'?`state[offset+${value.property.value}]`:null;
    })).join('\n')+'}');
  const sphere=method('Sphere','expandByPoint');
  const sphereScratch=sphere.node.body.body.find(node=>node.type==='ExpressionStatement').expression.callee.object.name;
  helper('sphereEmpty','Sphere','isEmpty','state',new Map([['this.radius','state[3]']]));
  helper('expandSphere','Sphere','expandByPoint','state',new Map([['this.radius','state[3]']]),node=>{
    if(node.type==='ReturnStatement'&&node.argument?.type==='ThisExpression')return 'return;';
    if(node.type!=='CallExpression')return null;
    const callee=path(node.callee);
    return callee==='this.isEmpty'?'sphereEmpty(state)':callee==='this.center.copy'?'copy(state,0,6)':
      callee===sphereScratch+'.subVectors'?'subVectors(state,41,6,0)':callee===sphereScratch+'.lengthSq'?'vectorLengthSq(state,41)':
      callee==='this.center.addScaledVector'?`addScaledVector(state,0,41,${sphere.source.slice(node.arguments[1].start,node.arguments[1].end)})`:null;
  });
  helper('expandBox','Box3','expandByPoint','state',new Map(),node=>node.type==='CallExpression'?
    path(node.callee)==='this.min.min'?'min(state,0,6)':path(node.callee)==='this.max.max'?'max(state,3,6)':null:null);
  const mesh=method('Mesh','getVertexPosition'),morphBranch=mesh.node.body.body.find(node=>node.type==='IfStatement');
  const morphLoop=morphBranch.consequent.body.find(node=>node.type==='ForStatement');
  const morphSum=morphBranch.consequent.body[0].expression.callee.object.name;
  const morphPoint=morphLoop.body.body.find(node=>node.type==='ExpressionStatement').expression.callee.object.name;
  const morphBindings=new Map([['morphPosition.length','morphCount'],['morphInfluences','influences'],['morphTargetsRelative','morphRelative']]);
  const morphing=rewrite(mesh.source,morphBranch,morphBindings,node=>{
    if(node===morphBranch.test)return 'morphEnabled';
    // The descriptor guard proves this read has no effects. Its actual value
    // is validated before packing, including entries whose influence is zero.
    if(node.type==='VariableDeclaration'&&node.declarations[0]?.id.name==='morphAttribute')return '';
    if(node.type!=='CallExpression')return null;
    const callee=path(node.callee);
    if(callee===morphSum+'.set')return 'set3(state,44,0,0,0)';
    if(callee===morphPoint+'.fromBufferAttribute')return 'load3(state,47,morphs,vertex+i*count)';
    if(callee===morphSum+'.addScaledVector')return node.arguments[0].type==='CallExpression'
      ? '{sub(state,47,6);addScaledVector(state,44,47,influence);}' : 'addScaledVector(state,44,47,influence)';
    if(callee==='target.add')return 'add(state,6,44)';
    return null;
  });
  const skin=method('SkinnedMesh','applyBoneTransform'),body=skin.node.body.body;
  const indexScratch=body[2].expression.callee.object.name,weightScratch=body[3].expression.callee.object.name;
  const branch=body.find(node=>node.type==='IfStatement'),baseScratch=branch.alternate.body[0].expression.callee.object.name;
  const boneLoop=body.find(node=>node.type==='ForStatement');
  const weighted=boneLoop.body.body[1].consequent.body;
  const matrixScratch=weighted[1].expression.callee.object.name;
  const vectorScratch=weighted[2].expression.arguments[0].callee.object.callee.object.name;
  const bindings=new Map([['index','vertex'],['target.isVector4','0']]);
  const skinCall=node=>{
    if(node.type!=='CallExpression')return null;
    const callee=path(node.callee);
    if(callee===indexScratch+'.fromBufferAttribute')return 'load4(state,9,indices,vertex)';
    if(callee===weightScratch+'.fromBufferAttribute')return 'load4(state,13,weights,vertex)';
    if(callee===baseScratch+'.set')return 'set4(state,17,state[6],state[7],state[8],1)';
    if(callee==='target.set')return 'set3(state,6,0,0,0)';
    if(callee===baseScratch+'.applyMatrix4')return 'apply4(state,17,matrices,0)';
    if(callee===weightScratch+'.getComponent')return `state[13+${skin.source.slice(node.arguments[0].start,node.arguments[0].end)}]`;
    if(callee===indexScratch+'.getComponent')return `state[9+${skin.source.slice(node.arguments[0].start,node.arguments[0].end)}]`;
    if(callee===matrixScratch+'.multiplyMatrices')return 'multiply(matrices,32+boneIndex*32,48+boneIndex*32,state,25)';
    if(callee==='target.addScaledVector')return '{copy4(state,21,17);apply4(state,21,state,25);addScaledVector(state,6,21,weight);}';
    if(callee==='target.applyMatrix4')return 'apply3(state,6,matrices,16)';
    return null;
  };
  const statements=[...body.slice(2,4),...branch.alternate.body,body[body.indexOf(branch)+1],boneLoop];
  const skinning=statements.map(node=>rewrite(skin.source,node,bindings,skinCall)).join('\n')+'\n'+
    rewrite(skin.source,body.at(-1).argument,bindings,skinCall)+';';
  const scans=['Box','Sphere'].map(kind=>{
    const {source,node}=method('SkinnedMesh','computeBounding'+kind),loop=node.body.body.find(value=>value.type==='ForStatement');
    const scratch=loop.body.body[0].expression.arguments[1].name;
    const header=source.slice(loop.start,loop.body.start).replace(/positionAttribute\.count/g,'count');
    const induction=loop.init.declarations[0].id.name;
    return {kind:kind.toLowerCase(),span:{start:loop.start,end:loop.end},scratch,
      source:`function bounds(positions,indices,weights,matrices,state,morphs,influences,count,morphCount,morphEnabled,morphRelative){${header}{const vertex=${induction};`+
        `load3(state,6,positions,vertex);${morphing}${skinning}expand${kind}(state);}}`};
  });
  return {helpers,scans,sphereScratch,scratches:[indexScratch,weightScratch,baseScratch,vectorScratch,matrixScratch]};
}

export function compileSkinnedBounds(derived,{maxMemoryPages=2048,maxIterations=100000000}={}) {
  return derived.scans.map(scan=>{
    const artifact=compileNumericKernel(scan.source,{parameterTypes:[...Array(7).fill('f64[]'),...Array(4).fill('f64')],
      helperSources:derived.helpers,generalControl:true,allowMath:true,maxMemoryPages,maxIterations,
      sourceName:'pinned SkinnedMesh.computeBounding'+scan.kind});
    return {kind:scan.kind,base64:Buffer.from(artifact.wasm).toString('base64')};
  });
}
