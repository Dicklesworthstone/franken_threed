/** Pinned class/source integration for synchronous CPU skinned-mesh bounds. */
import {sourceBlob} from './marching_cubes_specialization.mjs';
import {geometryNormalSourceRole} from './geometry_normals_specialization.mjs';
import {normalClasses,normalMethod} from './geometry_normals_compile.mjs';
import {deriveSkinnedBounds,compileSkinnedBounds} from './skinned_bounds_compile.mjs';
import * as walk from 'acorn-walk';
const pins={skin:'04280944f5a68ef5770d3b8109f23a7e3178f33b',mesh:'b80d3de8f403a696145ab131581b17263e510c59',
  sphere:'28f4eec887414b8f3d64be5e073ca06024f43f12',vector4:'0f43eb4c93eb01c219b625f4741131002b5dff9f',
  box:'675f74156954c1df38cafb2862d8bbd21a0e6b98',matrix:'6522a6b57300d20bf6a36fbcbb3862e81291d060'};
const fresh=(source,name)=>{let value='__f3d_skinned_bounds_'+name;while(source.includes(value))value+='_';return value;};
const unchanged=()=>({changed:false,edits:[],header:'',tail:''});
export function skinnedBoundsSourceRole(source) {
  const blob=sourceBlob(source);
  for(const role of ['skin','mesh','sphere','vector4','box'])if(blob===pins[role])return role;
  const role=geometryNormalSourceRole(source);
  return ['core','vector','attributes','geometry'].includes(role)?role:null;
}
export function specializeSkinnedBounds(source,{runtimeModule,vectorSource,vector4Source,matrixSource,boxSource,
  sphereSource,meshSource,attributeSource,maxMemoryPages=2048,maxIterations=100000000}={}) {
  const role=skinnedBoundsSourceRole(source);if(!role)return unchanged();
  const classes=normalClasses(source),edits=[],tails=[],headers=[];
  const register=fresh(source,'class'),witness=fresh(source,'allocation');
  headers.push(`import {registerSkinnedBoundsClass as ${register},registerSkinnedBoundsAllocation as ${witness}} from ${JSON.stringify(runtimeModule)};`);
  for(const [kind,Class,sourceRole]of [['vector','Vector3','vector'],['vector4','Vector4','vector4'],
    ['box','Box3','box'],['sphere','Sphere','sphere'],['geometry','BufferGeometry','geometry']]) {
    if(role!=='core'&&role!==sourceRole)continue;
    let scratch='null';
    if(kind==='sphere')scratch=normalMethod(classes.get(Class),'expandByPoint').body.body
      .find(node=>node.type==='ExpressionStatement').expression.callee.object.name;
    tails.push(`${register}(${JSON.stringify(kind)},${Class},${scratch});`);
    if(['vector4','sphere'].includes(kind)) {
      const ctor=normalMethod(classes.get(Class),'constructor');
      edits.push({start:ctor.body.start+1,end:ctor.body.start+1,text:`\n${witness}(this);\n`});
    }
    if(kind==='geometry')for(const statement of normalMethod(classes.get(Class),'constructor').body.body) {
      const assignment=statement.expression;
      if(assignment?.type==='AssignmentExpression'&&['attributes','morphAttributes'].includes(assignment.left.property?.name)) {
        if(assignment.right.type!=='ObjectExpression')throw new TypeError('Missing pinned geometry attribute allocation');
        edits.push({start:assignment.right.start,end:assignment.right.start,text:`${witness}(`},
          {start:assignment.right.end,end:assignment.right.end,text:')'});
      }
    }
  }
  if(role==='attributes'||role==='core')tails.push(`${register}("attribute",BufferAttribute,null,`+
    '[Float32BufferAttribute,Uint32BufferAttribute,Uint16BufferAttribute,Uint8BufferAttribute,Uint8ClampedBufferAttribute,Int32BufferAttribute,Int16BufferAttribute,Int8BufferAttribute]);');
  if(role==='mesh'||role==='core') {
    const mesh=classes.get('Mesh'),body=normalMethod(mesh,'getVertexPosition').body.body;
    const branch=body.find(node=>node.type==='IfStatement'),loop=branch.consequent.body.find(node=>node.type==='ForStatement');
    const sum=branch.consequent.body[0].expression.callee.object.name;
    const point=loop.body.body.find(node=>node.type==='ExpressionStatement').expression.callee.object.name;
    tails.push(`${register}("mesh",Mesh,[${sum},${point}]);`);
    const array=fresh(source,'array'),copy=fresh(source,'copy_array');
    headers.push(`import {registerSkinnedBoundsArray as ${array},copySkinnedBoundsArray as ${copy}} from ${JSON.stringify(runtimeModule)};`);
    walk.simple(mesh,{ArrayExpression(node){edits.push({start:node.start,end:node.start,text:`${array}(`},{start:node.end,end:node.end,text:')'});}});
    walk.simple(normalMethod(mesh,'copy'),{CallExpression(node){
      const receiver=node.callee.object;
      if(node.callee.property?.name==='slice'&&receiver?.property?.name==='morphTargetInfluences')
        edits.push({start:node.start,end:node.end,text:`${copy}(${source.slice(receiver.start,receiver.end)})`});
    }});
  }
  const report={sourceBlob:sourceBlob(source),role,compiledMethods:[],sourceDerived:true,accelerationClaim:false};
  if(role==='skin'||role==='core') {
    if(role==='core')vectorSource=vector4Source=matrixSource=boxSource=sphereSource=meshSource=attributeSource=source;
    else if(geometryNormalSourceRole(vectorSource??'')!=='vector'||geometryNormalSourceRole(attributeSource??'')!=='attributes'||
      [['vector4',vector4Source],['matrix',matrixSource],['box',boxSource],['sphere',sphereSource],['mesh',meshSource]]
        .some(([key,text])=>sourceBlob(text??'')!==pins[key]))return {...unchanged(),report:{...report,reason:'DEPENDENCY_PIN_MISMATCH'}};
    const derived=deriveSkinnedBounds({skin:source,mesh:meshSource,vector:vectorSource,vector4:vector4Source,matrix:matrixSource,box:boxSource,sphere:sphereSource});
    const variants=compileSkinnedBounds(derived,{maxMemoryPages,maxIterations});
    const create=fresh(source,'create'),attempt=fresh(source,'try'),token=fresh(source,'token');
    headers.push(`import {createSkinnedBoundsDispatch as ${create},trySkinnedBounds as ${attempt}} from ${JSON.stringify(runtimeModule)};var ${token};`);
    for(const scan of derived.scans)edits.push({...scan.span,text:
      `if(!${attempt}(this,${token},${JSON.stringify(scan.kind)},positionAttribute,${scan.scratch},${derived.scratches.join(',')})){`+
      source.slice(scan.span.start,scan.span.end)+'}'});
    tails.push(`${token}=${create}(SkinnedMesh,Mesh,Matrix4,Vector3,Vector4,Box3,Sphere,${JSON.stringify(variants)},${maxMemoryPages*65536},()=>Math);`);
    report.compiledMethods=['SkinnedMesh.computeBoundingBox','SkinnedMesh.computeBoundingSphere'];
    report.wasmBytes=variants.reduce((sum,value)=>sum+Buffer.from(value.base64,'base64').length,0);
  }
  return {changed:true,edits,header:headers.join('\n')+'\n',tail:'\n'+tails.join('\n')+'\n',report};
}
