/** Build-time lifting of the pinned addon's field loops into the shared compiler.
 * Retain color conversion, scalar setup and blur's slice in the original method.
 * Only effect-free owner/color data loads are replaced by guarded ABI values.
 * No alternate metaball formula, reassociation or synthetic lookup table.
 */
import {createHash} from 'node:crypto';
import * as acorn from 'acorn';
import {compileNumericKernel} from './numeric_kernel.mjs';

const SOURCE_BLOB='29a405be3eae30a7e2b1ff04827068921d31d5dc';
const scalar=name=>({name,type:'f64',kind:'local',property:name});
const localArray=name=>({name,type:'f32[]',kind:'local',property:name});
const owner=(property,type='f64')=>({name:'__f3d_'+property,type,kind:'owner',property});
const color=property=>({name:'__f3d_color_'+property,type:'f64',kind:'color',property});
const planes=[localArray('field'),...['size','yd','zd','strength','subtract','dist'].map(scalar)];
const recipes={
  addBall:[owner('field','f32[]'),owner('palette','f32[]'),owner('size'),owner('size2'),
    ...['ballx','bally','ballz','strength','subtract','sign','radius','zs','ys','xs',
      'min_z','max_z','min_y','max_y','min_x','max_x'].map(scalar),...['r','g','b'].map(color)],
  addPlaneX:planes,addPlaneY:planes,addPlaneZ:planes,
  blur:[localArray('field'),localArray('fieldCopy'),...['size','size2','intensity'].map(scalar)],
  reset:[owner('normal_cache','f32[]'),owner('field','f32[]'),owner('palette','f32[]'),owner('size3')],
};

function visit(node,callback) {
  if (!node || typeof node.type!=='string') return;
  if (callback(node)===false) return;
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) for (const child of value) visit(child,callback);
    else if (value && typeof value==='object') visit(value,callback);
  }
}
const member=(node,object,property)=>node?.type==='MemberExpression' && !node.computed &&
  !node.optional && (object==='this' ? node.object.type==='ThisExpression'
    : node.object.type==='Identifier' && node.object.name===object) && node.property.name===property;

/** Source must be the independently pinned complete addon, not a caller hash. */
export function compileMarchingCubesFields(source,{maxMemoryPages=2048,maxIterations=100000000,windowed=false}={}) {
  if (typeof source!=='string') throw new TypeError('Expected pinned MarchingCubes source');
  const bytes=Buffer.from(source);
  const hash=createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
  if (hash!==SOURCE_BLOB) throw new TypeError('MarchingCubes field source pin mismatch');
  const ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'});
  const cls=ast.body.find(node=>node.type==='ClassDeclaration' && node.id.name==='MarchingCubes');
  const ctor=cls?.body.body.find(node=>node.kind==='constructor')?.value;
  if (!ctor) throw new TypeError('Missing pinned constructor');
  const result=[];
  for (const [name,bindings] of Object.entries(recipes)) {
    const moveOrigin=windowed && name==='addBall';
    const parameters=moveOrigin?[...bindings,{name:'__f3d_origin',type:'f64',kind:'origin',property:'origin'}]:bindings;
    const assignment=ctor.body.body.find(node=>node.type==='ExpressionStatement' &&
      node.expression.type==='AssignmentExpression' && member(node.expression.left,'this',name))?.expression;
    const fn=assignment?.right;
    const loops=fn?.body.body.filter(node=>node.type==='ForStatement');
    if (fn?.type!=='FunctionExpression' || loops?.length!==1 || fn.body.body.at(-1)!==loops[0]) {
      throw new TypeError(`Missing pinned ${name} loop boundary`);
    }
    const loop=loops[0],edits=[];
    const rename=text=>{
      const parsed=acorn.parse(`(${text})`,{ecmaVersion:'latest'}),changes=[];
      visit(parsed,node=>{
        for (const parameter of parameters) {
          if (parameter.kind==='local') continue;
          if (member(node,parameter.kind==='owner'?'this':'ballColor',parameter.property)) {
            changes.push({start:node.start-1,end:node.end-1,text:parameter.name});return false;
          }
        }
      });
      for (const change of changes.sort((a,b)=>b.start-a.start)) text=text.slice(0,change.start)+change.text+text.slice(change.end);
      return text;
    };
    visit(loop,node=>{
      // z_offset feeds only the field index and its RGB triple. Leave the
      // original x/y/z coordinates in every falloff and color calculation.
      if(moveOrigin && node.type==='AssignmentExpression' && node.left.name==='z_offset')
        edits.push({start:node.end,end:node.end,text:' - __f3d_origin'});
      // reset's chained zero stores have no observable reference evaluation
      // after descriptor/native-view guards. Preserve their right-to-left stores.
      if (node.type==='ExpressionStatement' && node.expression.type==='AssignmentExpression' &&
          node.expression.right.type==='AssignmentExpression') {
        const targets=[];let expr=node.expression;
        while (expr.type==='AssignmentExpression') {
          if (expr.operator!=='=' || expr.left.type!=='MemberExpression') throw new TypeError('Unexpected pinned assignment chain');
          targets.push(rename(source.slice(expr.left.start,expr.left.end)));expr=expr.right;
        }
        if (expr.type!=='Literal' || expr.value!==0) throw new TypeError('Only pinned zero-store chains are lifted');
        edits.push({start:node.start,end:node.end,text:targets.reverse().map(target=>`${target}=0;`).join('\n')});
        return false;
      }
      for (const parameter of parameters) {
        if (parameter.kind!=='local' && member(node,parameter.kind==='owner'?'this':'ballColor',parameter.property)) {
          edits.push({start:node.start,end:node.end,text:parameter.name});return false;
        }
      }
    });
    let body=source.slice(loop.start,loop.end);
    for (const edit of edits.sort((a,b)=>b.start-a.start)) {
      body=body.slice(0,edit.start-loop.start)+edit.text+body.slice(edit.end-loop.start);
    }
    // The pinned loops assign all these numeric scratch locals before reading
    // them. Their uninitialized JS values do not escape the method or loop.
    const scratch=fn.body.body.filter(node=>node.type==='VariableDeclaration' && node.start<loop.start)
      .flatMap(node=>node.declarations.filter(item=>item.init===null).map(item=>item.id.name));
    // reset overwrites every field and RGB palette cell in its iteration
    // domain. blur reads the separate source fieldCopy and writes a dense
    // prefix only on the ordinary cubic grid. An edited grid may leave holes:
    // a negative extent makes the checked host discard all private writes.
    let resultPrefixWidths=null,extent='';
    if(name==='reset'){
      resultPrefixWidths={__f3d_field:1,__f3d_palette:3};
      extent='\nreturn __f3d_size3;';
    }else if(name==='blur'){
      resultPrefixWidths={field:1};
      extent='\nreturn size === (size >>> 0) && size2 === size*size ? size*size2 : -1;';
    }
    const kernelSource=`function ${name}(${parameters.map(p=>p.name).join(',')}) {\n`+
      (scratch.length?`let ${scratch.map(local=>local+'=0').join(',')};\n`:'')+body+extent+'\n}';
    const artifact=compileNumericKernel(kernelSource,{parameterTypes:parameters.map(p=>p.type),
      sourceName:`f3d:marching-cubes-r186:${name}`,allowMath:true,generalControl:true,maxMemoryPages,maxIterations});
    const locals=parameters.filter(p=>p.kind==='local').map(p=>p.property);
    result.push(Object.freeze({name,...artifact,kernelSource,resultPrefixWidths,parameters:Object.freeze(parameters.map(p=>Object.freeze({...p}))),
      locals:Object.freeze(locals),color:parameters.some(p=>p.kind==='color'),
      sourceSpan:Object.freeze({start:loop.start,end:loop.end})}));
  }
  return Object.freeze(result);
}

/** One transaction for a closed application's sequence of addBall calls. The
 * caller supplies the original numeric arguments and already-guarded RGB data;
 * all radius, bounds, contribution and Float32-store arithmetic comes from the
 * independently verified addon, including the scalar prefix of each call. */
export function compileMarchingCubesBallBatch(source,{maxMemoryPages=2048,maxIterations=100000000,windowed=false}={}) {
  const bytes=Buffer.from(source);
  if(createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex')!==SOURCE_BLOB)
    throw new TypeError('MarchingCubes ball batch source pin mismatch');
  const ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'});
  const ctor=ast.body.find(node=>node.type==='ClassDeclaration'&&node.id.name==='MarchingCubes')
    .body.body.find(node=>node.kind==='constructor').value;
  const fn=ctor.body.body.find(node=>node.expression?.type==='AssignmentExpression'&&
    member(node.expression.left,'this','addBall')).expression.right;
  const statements=fn.body.body.filter(node=>!(node.type==='VariableDeclaration'&&
    node.declarations.some(d=>['userDefineColor','ballColor'].includes(d.id.name)))&&
    !(node.type==='IfStatement'&&node.test.type==='Identifier'&&node.test.name==='userDefineColor'));
  const body=statements.map(statement=>{
    const edits=[];
    visit(statement,node=>{
      if(node.type==='VariableDeclarator'&&node.init===null)
        edits.push({start:node.end,end:node.end,text:'=0'});
      if(windowed && node.type==='MemberExpression' && node.computed) {
        // Rebase only the final array index. Keep every grid coordinate and
        // source arithmetic expression in the addon's original index space.
        for(const name of ['field','palette'])if(member(node.object,'this',name)){
          edits.push({start:node.property.start,end:node.property.start,text:'('},
            {start:node.property.end,end:node.property.end,text:')-__f3d_'+name+'_base'});
        }
      }
      for(const [object,names] of [['this',['field','palette','size','size2']],['ballColor',['r','g','b']]])
        for(const name of names)if(member(node,object,name)) {
          edits.push({start:node.start,end:node.end,text:'__f3d_'+name});return false;
        }
    });
    let text=source.slice(statement.start,statement.end);
    for(const edit of edits.sort((a,b)=>b.start-a.start))
      text=text.slice(0,edit.start-statement.start)+edit.text+text.slice(edit.end-statement.start);
    // Different Z slices share no ball writes. Intersect only the outer
    // source loop, leaving all coordinates and per-cell arithmetic global.
    if(windowed && statement.type==='ForStatement')
      text='if(min_z<__f3d_first_z)min_z=__f3d_first_z;if(max_z>__f3d_end_z)max_z=__f3d_end_z;'+text;
    return text;
  }).join('\n');
  // Lift each pinned plane method after the ball loop. Its grid strides and
  // method identity are verified at the call site. Keep the source evaluation
  // order, distance clamp, and each rounding Float32 store.
  const planeBodies=['X','Y','Z'].map((axis,index)=>{
    const method=ctor.body.body.find(node=>member(node.expression?.left,'this','addPlane'+axis)).expression.right;
    const [cache,...statements]=method.body.body;
    const names=new Map([['size','__f3d_size'],['yd','__f3d_size'],['zd','__f3d_size2'],['field','__f3d_field'],
      ['strength','__f3d_plane_strength'],['subtract','__f3d_plane_subtract']]);
    if(cache.declarations.length!==4||cache.declarations.some(item=>!member(item.init,'this',item.id.name)||!names.has(item.id.name)))
      throw new TypeError('Unexpected pinned plane cache');
    for(const statement of statements)if(statement.type==='VariableDeclaration')
      for(const item of statement.declarations)names.set(item.id.name,'__f3d_plane_'+axis+'_'+item.id.name);
    const first=statements[0].start,last=statements.at(-1).end,edits=[];
    let zLimit;
    for(const statement of statements)visit(statement,node=>{
      if(node.type==='VariableDeclarator'&&node.init===null)edits.push({start:node.end,end:node.end,text:'=0'});
      // Z is the outer loop for addPlaneZ and the inner loop for X/Y.
      // Retain the source distance check and clamp only the slice interval.
      if(windowed && node.type==='ForStatement' && node.init.left.name==='z'){
        edits.push({start:node.init.right.start,end:node.init.right.end,text:'__f3d_first_z'});
        if(axis==='Z')edits.push({start:node.test.end,end:node.test.end,text:'&&'+names.get('z')+'<__f3d_end_z'});
        else zLimit=node.test.right; // The slice already ends at or before size.
      }
      if(windowed && node.type==='MemberExpression' && node.object.name==='field'){
        edits.push({start:node.property.start,end:node.property.start,text:'('},
          {start:node.property.end,end:node.property.end,text:')-__f3d_field_base'});
      }
      if(node.type==='Identifier'&&names.has(node.name))
        edits.push({start:node.start,end:node.end,text:node===zLimit?'__f3d_end_z':names.get(node.name)});
    });
    let body=source.slice(first,last);
    // A renamed stride can start exactly where the opening parenthesis
    // is inserted. Replace the identifier before inserting at that offset.
    for(const edit of edits.sort((a,b)=>b.start-a.start||b.end-a.end))
      body=body.slice(0,edit.start-first)+edit.text+body.slice(edit.end-first);
    return 'if(__f3d_axis==='+index+'){'+body+'}';
  });
  const bases=windowed?',__f3d_field_base,__f3d_palette_base,__f3d_first_z,__f3d_end_z':'';
  const kernelSource='function addBalls(__f3d_field,__f3d_palette,__f3d_size,__f3d_size2,__f3d_balls,__f3d_count,__f3d_planes'+bases+'){'+
    'for(let __f3d_ball=0;__f3d_ball<__f3d_count;__f3d_ball++){const __f3d_offset=__f3d_ball*8;'+
    ['ballx','bally','ballz','strength','subtract','__f3d_r','__f3d_g','__f3d_b'].map((name,index)=>
      'let '+name+'=__f3d_balls[__f3d_offset+'+index+'];').join('')+body+'}'+
    'for(let __f3d_p=0;__f3d_p<__f3d_planes.length;__f3d_p+=3){const __f3d_axis=__f3d_planes[__f3d_p],'+
    '__f3d_plane_strength=__f3d_planes[__f3d_p+1],__f3d_plane_subtract=__f3d_planes[__f3d_p+2];'+planeBodies.join('else ')+'}}';
  const artifact=compileNumericKernel(kernelSource,{parameterTypes:['f32[]','f32[]','f64','f64','f64[]','f64','f64[]',...(windowed?['f64','f64','f64','f64']:[])],
    allowMath:true,generalControl:true,maxMemoryPages,maxIterations,sourceName:'f3d:marching-cubes-r186:addBall-batch'});
  return Object.freeze({...artifact,kernelSource,sourceSpan:{start:fn.body.start,end:fn.body.end}});
}
