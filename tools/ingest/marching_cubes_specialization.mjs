/**
 * Recognize a source-pinned library kernel, not an application filename/trace.
 * Only verified numeric loops are bypassed. The original public methods and
 * their prefixes/publication tails retain all callbacks, conversions and errors.
 * Build-time parsing never evaluates the addon or its table initializers.
 */
import {createHash} from 'node:crypto';
import * as acorn from 'acorn';
import {compileMarchingCubesKernel} from './marching_cubes_compile.mjs';
import {compileMarchingCubesFields,compileMarchingCubesBallBatch} from './marching_cubes_fields.mjs';
const MARCHING_CUBES_PIN='148ef33ecb6d2502ff796d4554abd1549c95d519';
export const MARCHING_CUBES_SOURCE_BLOB='29a405be3eae30a7e2b1ff04827068921d31d5dc';
export const EVENT_DISPATCHER_SOURCE_BLOB='ac793ea9081486b1b1e834c9df2480d18fb90e0c';
export const COLOR_SOURCE_BLOB='f42d664478a6952dd1889eebc9a16736a2c614ab';
export const COLOR_MANAGEMENT_SOURCE_BLOB='b4c1bd94f81a5852e83b01ae9557f1944e55068e';
// These materials can legitimately inherit an absent flatShading property.
// Register the exact class prototype, never an application-supplied instance.
const MATERIAL_PROTOTYPES=new Map([
  ['fe5bca948033d5f3fa5f8125d9ea2752430acde7','Material'],
  ['f557ef1aa2250b4c721c0dda132406b897ecc3ae','ShaderMaterial'],
  ['eb11ed13b5e4139c839d9889030ded731a7f3961','MeshBasicMaterial'],
]);
// Checked-in pinned build, also recorded in evidence/01.1/build_sha256.txt.
const CORE_BUILD_SHA256='9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6';
export function sourceBlob(source) {
  const bytes=Buffer.from(source);
  return createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
}
function parse(source) {return acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'});}
function fresh(source,role) {
  let name='__f3d_marching_'+role;
  while (source.includes(name)) name+='_';
  return name;
}
function constructor(ast,name) {
  const declaration=ast.body.find(node=>node.type==='ClassDeclaration' && node.id?.name===name);
  const method=declaration?.body.body.find(node=>node.kind==='constructor');
  if (!method) throw new TypeError(`Missing verified ${name} constructor`);
  return method.value;
}
const thisMember=(node,name)=>node?.type==='MemberExpression' && !node.computed &&
  node.object.type==='ThisExpression' && node.property.name===name;

// Choose at build time. A disabled stage keeps its original source loop, so
// it pays neither the per-call admission cost nor the embedded Wasm bytes.
export function marchingCubesStages(selection='polygonize,fields,batch') {
  if (selection==='none') return [];
  const names=typeof selection==='string'?selection.split(','):[];
  if (!names.length || new Set(names).size!==names.length ||
      names.some(name=>!['polygonize','fields','batch'].includes(name))) {
    throw new TypeError('Expected --marching-cubes-kernels none or a comma-separated subset of polygonize,fields,batch');
  }
  return names;
}

/**
 * expectedBlob is an explicit, independently audited source anchor. Its default
 * is the pinned upstream source. A mismatch leaves source byte-for-byte intact.
 * Supplying another hash does NOT establish that another algorithm is equivalent.
 */
export function specializeMarchingCubesModule(source,{
  runtimeModule='./marching_cubes_adapter.mjs',expectedBlob=MARCHING_CUBES_SOURCE_BLOB,maxMemoryPages=2048,maxIterations=100000000,
  marchingCubesKernels,
}={}) {
  if (typeof source!=='string' || typeof runtimeModule!=='string' || !runtimeModule ||
      typeof expectedBlob!=='string' || !/^[a-f0-9]{40}$/.test(expectedBlob)) throw new TypeError('Invalid marching-cubes source options');
  const hash=sourceBlob(source),report={upstreamCommit:MARCHING_CUBES_PIN,sourceBlob:hash,
    route:'retained-js',accelerationClaim:false,reason:null};
  if (hash!==expectedBlob) return {changed:false,code:source,report:{...report,reason:'SOURCE_PIN_MISMATCH'}};
  const stages=marchingCubesStages(marchingCubesKernels);
  const pinned=hash===MARCHING_CUBES_SOURCE_BLOB;
  if (!stages.includes('polygonize') && (!pinned || !stages.length)) {
    return {changed:false,code:source,report:{...report,reason:pinned?'KERNELS_DISABLED':'SOURCE_PIN_MISMATCH'}};
  }
  const ast=parse(source),ctor=constructor(ast,'MarchingCubes');
  const assignments=ctor.body.body.filter(node=>node.type==='ExpressionStatement').map(node=>node.expression);
  const update=assignments.find(node=>node.type==='AssignmentExpression' && node.operator==='=' && thisMember(node.left,'update'))?.right;
  if (update?.type!=='FunctionExpression' || update.params.length || update.async || update.generator) throw new TypeError('Invalid verified update function');
  const body=update.body.body;
  const tail=body.findIndex(node=>node.type==='ExpressionStatement' && node.expression.type==='CallExpression' &&
    node.expression.callee.type==='MemberExpression' && !node.expression.callee.computed &&
    node.expression.callee.property.name==='setDrawRange' && thisMember(node.expression.callee.object,'geometry'));
  if (tail<1 || !assignments.some(node=>node.type==='CallExpression' && thisMember(node.callee,'init'))) {
    throw new TypeError('Missing verified numeric/publication boundary');
  }
  const artifact=stages.includes('polygonize')?compileMarchingCubesKernel({maxMemoryPages,maxIterations}):null;
  // Fixture-specific expectedBlob overrides do not authorize field lifting.
  // Its own pin is independent and covers every original loop and prefix.
  const settings={maxMemoryPages,maxIterations,windowed:true};
  const fields=pinned&&stages.includes('fields')?compileMarchingCubesFields(source,settings):[];
  const balls=pinned&&stages.includes('batch')?compileMarchingCubesBallBatch(source,settings):null;
  const tryName=fresh(source,'try'),createName=fresh(source,'create'),token=fresh(source,'dispatch');
  const fieldTry=fresh(source,'field_try'),attach=fresh(source,'attach_fields');
  const attachBalls=fresh(source,'attach_balls'),ballOwner=fresh(source,'ball_owner');
  const prefix=source.slice(update.body.start+1,body[tail].start);
  const edits=[];
  if (artifact) edits.push({start:update.body.start+1,end:body[tail].start,
    text:`\nif (!${tryName}(this, scope, ${token}, vlist, nlist, clist)) {${prefix}\n}\n`});
  for (const field of fields) {
    const {start,end}=field.sourceSpan;
    edits.push({start,end,text:`if (!${fieldTry}(this, scope, ${token}, ${JSON.stringify(field.name)}, `+
      `[${field.locals.join(',')}], ${field.color?'ballColor':'null'})) {\n${source.slice(start,end)}\n}`});
  }
  if(balls) {
    for(const name of ['addBall','addPlaneX','addPlaneY','addPlaneZ',...(fields.length?['reset']:[]),...(artifact?['update']:[])]) {
      const method=assignments.find(node=>node.type==='AssignmentExpression'&&thisMember(node.left,name)).right;
      edits.push({start:method.start,end:method.start,text:`${ballOwner}(this,${token},Color,${JSON.stringify(name)},`},
        {start:method.end,end:method.end,text:')'});
    }
  }
  let transformed=source;
  for (const edit of edits.sort((a,b)=>b.start-a.start)) {
    transformed=transformed.slice(0,edit.start)+edit.text+transformed.slice(edit.end);
  }
  const imports=[`createMarchingCubesDispatch as ${createName}`];
  if (artifact) imports.push(`tryMarchingCubesUpdate as ${tryName}`);
  if (fields.length) imports.push(`tryMarchingCubesField as ${fieldTry}`,`attachMarchingCubesFields as ${attach}`);
  if (balls) imports.push(`attachMarchingCubesBallBatch as ${attachBalls}`,`registerMarchingCubesBallOwner as ${ballOwner}`);
  const header=`import { ${imports.join(', ')} } from ${JSON.stringify(runtimeModule)};\nvar ${token};\n`;
  // var is initialized before an ESM cycle can call the source method. Before
  // table/dispatch registration the original function supplies its own TDZ/error.
  const encoded=artifact?Buffer.from(artifact.wasm).toString('base64'):'';
  let registration=`\n${token}=${createName}(${JSON.stringify(encoded)},edgeTable,triTable,${maxMemoryPages},${pinned && artifact ? maxIterations : 0});\n`;
  if (fields.length) {
    const specifications=fields.map(field=>({name:field.name,parameters:field.parameters,locals:field.locals,resultPrefixWidths:field.resultPrefixWidths,
      ...(field.name==='reset'?{resetIterationLimit:field.manifest.maxIterations}:{}),
      base64:Buffer.from(field.wasm).toString('base64')}));
    registration+=`${attach}(${token},${JSON.stringify(specifications)},()=>Math);\n`;
  }
  if (balls) {
    registration+=`${attachBalls}(${token},${JSON.stringify(Buffer.from(balls.wasm).toString('base64'))},()=>Math,${maxMemoryPages},${maxIterations});\n`;
  }
  return {changed:true,code:header+transformed+registration,wasm:artifact?.wasm,report:{...report,
    route:artifact?'retained-addon-with-guarded-wasm-polygonizer':
      fields.length?'retained-addon-with-guarded-wasm-fields':'retained-addon-with-guarded-wasm-ball-batch',
    wasmBytes:artifact?.wasm.length??0,
    compiledFieldKernels:fields.length,fieldWasmBytes:fields.reduce((sum,field)=>sum+field.wasm.length,0),
    compiledBallBatch:!!balls,ballBatchWasmBytes:balls?.wasm.length??0,
    fieldKernels:fields.map(field=>({name:field.name,wasmBytes:field.wasm.length,sourceSpan:field.sourceSpan,
      numericSemantics:field.manifest.numericSemantics})),
    ...(artifact?{numericSourceSpan:{start:update.body.start+1,end:body[tail].start},
      preservedPublicationSpan:{start:body[tail].start,end:update.body.end-1}}:{})}};
}

/**
 * Register genuine allocations in the verified base EventDispatcher and Color. Checking
 * a constructor chain later is unsound: a derived constructor may return a Proxy
 * or mutate its superclass while executing. A WeakSet records the fresh identity
 * at allocation instead, and misses proxies without triggering their traps.
 * The pinned core build is recognized too, so normal `three` package imports work.
 */
export function specializeMarchingCubesBase(source,{
  allocationOnly=false,
  runtimeModule=allocationOnly?'./numeric_objects.mjs':'./marching_cubes_adapter.mjs',
  expectedBlob=EVENT_DISPATCHER_SOURCE_BLOB,
  marchingCubesKernels,
}={}) {
  if (typeof source!=='string' || typeof runtimeModule!=='string' || !runtimeModule ||
      typeof allocationOnly!=='boolean' || typeof expectedBlob!=='string' || !/^[a-f0-9]{40}$/.test(expectedBlob)) throw new TypeError('Invalid base source options');
  const hash=sourceBlob(source),defaultPin=expectedBlob===EVENT_DISPATCHER_SOURCE_BLOB;
  const core=defaultPin && createHash('sha256').update(source).digest('hex')===CORE_BUILD_SHA256;
  const colorSource=defaultPin && hash===COLOR_SOURCE_BLOB;
  const managementSource=defaultPin && hash===COLOR_MANAGEMENT_SOURCE_BLOB;
  const materialClass=defaultPin && MATERIAL_PROTOTYPES.get(hash);
  if (hash!==expectedBlob && !core && !colorSource && !managementSource && !materialClass) return {changed:false,code:source};
  // Ordinary transform/Euler batches need the fresh EventDispatcher identity
  // even when no MarchingCubes kernel or material/color support is reachable.
  if (allocationOnly && hash!==expectedBlob && !core) return {changed:false,code:source};
  const stages=allocationOnly?[]:marchingCubesStages(marchingCubesKernels);
  const polygonize=stages.includes('polygonize'),batch=stages.includes('batch');
  const color=(core||colorSource)&&(batch||stages.includes('fields'));
  const management=(core||managementSource)&&batch;
  if ((!allocationOnly && !stages.length) || (colorSource&&!color) || (managementSource&&!management) ||
      (materialClass&&!polygonize)) return {changed:false,code:source};
  const ast=parse(source),register=fresh(source,'register'),registerPrototype=fresh(source,'material_prototype');
  const registerBallColor=fresh(source,'ball_color'),registerManagement=fresh(source,'color_management');
  const edits=[],registeredClasses=[],registeredPrototypes=[];
  if (!colorSource && !managementSource && !materialClass) {
    const base=ast.body.find(node=>node.type==='ClassDeclaration' && node.id?.name==='EventDispatcher');
    if (!base || base.superClass || base.body.body.some(node=>node.kind==='constructor')) throw new TypeError('Expected verified default base constructor');
    edits.push({at:base.body.start+1,text:`\nconstructor() { ${register}(this); }\n`});
    registeredClasses.push('EventDispatcher');
  }
  if (color) {
    const declaration=ast.body.find(node=>node.type==='ClassDeclaration' && node.id?.name==='Color');
    if (!declaration || declaration.superClass) throw new TypeError('Expected verified base Color');
    const ctor=constructor(ast,'Color');
    // Color.set can be overridden and return a foreign object or Proxy. Record
    // the true allocation BEFORE that call, never the returned identity.
    edits.push({at:ctor.body.start+1,text:`\n${register}(this);\n`});
    registeredClasses.push('Color');
    if (batch) edits.push({at:declaration.end,text:`\n${registerBallColor}(Color,()=>ColorManagement,${core});\n`});
  }
  if(management) {
    const factory=ast.body.find(node=>node.type==='FunctionDeclaration' && node.id?.name==='createColorManagement');
    const literal=factory?.body.body.find(node=>node.type==='VariableDeclaration' &&
      node.declarations[0]?.id.name==='ColorManagement')?.declarations[0].init;
    if(literal?.type!=='ObjectExpression')throw new TypeError('Missing verified ColorManagement allocation');
    edits.push({at:literal.start,text:`${registerManagement}(`},{at:literal.end,text:')'});
    if(core) {
      // Only the pinned, self-contained core also closes the color constants
      // and transfer functions. Witness both literal spaces before define().
      const definition=factory.body.body.find(node=>node.expression?.callee?.property?.name==='define');
      const spaces=definition.expression.arguments[0];
      edits.push({at:spaces.start,text:`${registerManagement}(ColorManagement,`},{at:spaces.end,text:')'});
    }
  }
  const prototypeClasses=!polygonize?[]:core?['EventDispatcher',...MATERIAL_PROTOTYPES.values()]:
    materialClass?[materialClass]:
      defaultPin && hash===EVENT_DISPATCHER_SOURCE_BLOB?['EventDispatcher']:[];
  for(const name of prototypeClasses) {
    const declaration=ast.body.find(node=>node.type==='ClassDeclaration' && node.id?.name===name);
    if(!declaration)throw new TypeError('Missing verified material prototype '+name);
    // A class definition creates an ordinary prototype even when its imported
    // superclass is different. The runtime validates every parent independently.
    // Static registration precedes any caller receiving the class or instance.
    edits.push({at:declaration.body.start+1,text:`\nstatic { ${registerPrototype}(this.prototype); }\n`});
    registeredPrototypes.push(name);
  }
  let code=source;
  for (const edit of edits.sort((a,b)=>b.at-a.at)) code=code.slice(0,edit.at)+edit.text+code.slice(edit.at);
  const imports=[];
  if(registeredClasses.length)imports.push(`${allocationOnly?'registerNumericObject':'registerMarchingCubesObject'} as ${register}`);
  if(registeredPrototypes.length)imports.push(`registerMarchingCubesMaterialPrototype as ${registerPrototype}`);
  if(color&&batch)imports.push(`registerMarchingCubesBallColorClass as ${registerBallColor}`);
  if(management)imports.push(`registerMarchingCubesBallManagement as ${registerManagement}`);
  const header=`import { ${imports.join(', ')} } from ${JSON.stringify(runtimeModule)};\n`;
  return {changed:true,registeredClasses,registeredPrototypes,code:header+code,header,
    edits:edits.map(edit=>({start:edit.at,end:edit.at,text:edit.text}))};
}
