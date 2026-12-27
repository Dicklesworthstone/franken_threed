/** The native r186 material raster mapping shared by fixed and TSL programs. */
import {threeProgramStencil} from './three_program_stencil.mjs';
const FACTORS=[['ZeroFactor','zero'],['OneFactor','one'],['SrcColorFactor','src'],['OneMinusSrcColorFactor','one-minus-src'],
  ['SrcAlphaFactor','src-alpha'],['OneMinusSrcAlphaFactor','one-minus-src-alpha'],['DstColorFactor','dst'],['OneMinusDstColorFactor','one-minus-dst'],
  ['DstAlphaFactor','dst-alpha'],['OneMinusDstAlphaFactor','one-minus-dst-alpha'],['SrcAlphaSaturateFactor','src-alpha-saturated'],
  ['ConstantColorFactor','constant'],['ConstantAlphaFactor','constant'],['OneMinusConstantColorFactor','one-minus-constant'],['OneMinusConstantAlphaFactor','one-minus-constant']];
const EQUATIONS=[['AddEquation','add'],['SubtractEquation','subtract'],['ReverseSubtractEquation','reverse-subtract'],['MinEquation','min'],['MaxEquation','max']];
const DEPTH=['never','always','less','less-equal','equal','greater-equal','greater','not-equal'];
// Pinned ReversedDepthFuncs complements every source comparison, including
// Never/Always and Equal/NotEqual; preserve that public backend contract.
const REVERSED_DEPTH=['always','never','greater','greater-equal','not-equal','less-equal','less','equal'];
const DEFAULT_RASTER=Object.freeze({options:Object.freeze({}),values:Object.freeze({}),key:'{}'});
const straightBlend=dstFactor=>Object.freeze({
  color:Object.freeze({operation:'add',srcFactor:'src-alpha',dstFactor}),
  alpha:Object.freeze({operation:'add',srcFactor:'one',dstFactor}),
});
const NORMAL_BLEND=straightBlend('one-minus-src-alpha'),ADDITIVE_BLEND=straightBlend('one');
const rasterKeys=new WeakMap();
export const threeSceneRasterKey=state=>rasterKeys.get(state)??JSON.stringify(state);
export function createThreeSceneRaster(three,{stencilAttachment=false,fail}={}){
  const factors=new Map(FACTORS.map(([k,v])=>[three[k],v])),equations=new Map(EQUATIONS.map(([k,v])=>[three[k],v]));
  const finite=(n,key)=>{if(typeof n!=='number'||!Number.isFinite(n))fail('VALUE',`Invalid ${key}`);return n;};
  function describe(m,topology='triangles',complete=false){
    const blended=m.blending!==three.NoBlending&&(m.blending!==three.NormalBlending||m.transparent!==false);
    const premultiplied=m.premultipliedAlpha===true;
    if(m.premultipliedAlpha!==undefined&&typeof m.premultipliedAlpha!=='boolean')fail('MATERIAL','Expected boolean premultipliedAlpha');
    // Straight-alpha NormalBlending is implicit on the core route. Native
    // programs still need the complete state even for an ordinary surface.
    if(!complete&&m.blending===three.NormalBlending&&!premultiplied&&
        m.polygonOffset!==true&&(!stencilAttachment||!m.stencilWrite))return DEFAULT_RASTER;
    const options={},values={};
    const set=(src,dst,srcAlpha,dstAlpha)=>({color:{operation:'add',srcFactor:src,dstFactor:dst},alpha:{operation:'add',srcFactor:srcAlpha,dstFactor:dstAlpha}});
    if(!blended)options.blend=null;
    else if(m.blending===three.CustomBlending){
      const factor=f=>{const name=factors.get(f);if(!name)fail('MATERIAL','Unsupported source blend factor');return name;};
      const equation=e=>{const name=equations.get(e);if(!name)fail('MATERIAL','Unsupported source blend equation');return name;};
      options.blend={color:{operation:equation(m.blendEquation),srcFactor:factor(m.blendSrc),dstFactor:factor(m.blendDst)},
        alpha:{operation:equation(m.blendEquationAlpha??m.blendEquation),srcFactor:factor(m.blendSrcAlpha??m.blendSrc),dstFactor:factor(m.blendDstAlpha??m.blendDst)}};
      if([options.blend.color,options.blend.alpha].some(c=>[c.srcFactor,c.dstFactor].some(f=>f.includes('constant'))))
        values.blendConstant=[m.blendColor.r,m.blendColor.g,m.blendColor.b,m.blendAlpha];
    }else if(m.blending===three.NormalBlending)options.blend=premultiplied?set('one','one-minus-src-alpha','one','one-minus-src-alpha'):NORMAL_BLEND;
    else if(m.blending===three.AdditiveBlending)options.blend=premultiplied?set('one','one','one','one'):ADDITIVE_BLEND;
    else if(m.blending===three.SubtractiveBlending||m.blending===three.MultiplyBlending){
      if(premultiplied)options.blend=m.blending===three.SubtractiveBlending?set('zero','one-minus-src','zero','one'):set('dst','one-minus-src-alpha','zero','one');
      else{
        (three.error??console.error)(`WebGPURenderer: "${m.blending===three.SubtractiveBlending?'SubtractiveBlending':'MultiplyBlending'}" requires "material.premultipliedAlpha = true".`);
        options.blend=null;
      }
    }else fail('MATERIAL','Unsupported source blending mode');
    if(premultiplied)options.premultipliedAlpha=true;
    if(m.polygonOffset===true&&topology==='triangles'){
      for(const key of ['polygonOffsetUnits','polygonOffsetFactor'])finite(m[key],key);
      if(!Number.isSafeInteger(m.polygonOffsetUnits))fail('MATERIAL','polygonOffsetUnits must be an integer depth bias');
      Object.assign(options,{depthBias:m.polygonOffsetUnits,depthBiasSlopeScale:m.polygonOffsetFactor,depthBiasClamp:0});
    }
    // The core renderer supplies ordinary straight-alpha NormalBlending.
    if(!complete){
      if(m.blending===three.NormalBlending&&!premultiplied)delete options.blend;
      else if(m.blending===three.NormalBlending&&!m.transparent)options.blend=null;
    }
    if(stencilAttachment){
      const {stencil,stencilReference}=threeProgramStencil(three,m,fail,{webgpu:true});
      if(stencil){options.stencil=stencil;values.stencilReference=stencilReference;}
    }
    return complete?{options,values}:{options,values,key:JSON.stringify(options)};
  }
  // Native programs need the complete pipeline state rather than the core's
  // compact material defaults. Both routes use the same blend/bias/stencil map.
  const recent=new Map();
  describe.program=(m,{mrt=null,textures=null,topology='triangles',reversedDepthBuffer=false,compatibilityMode=false}={})=>{
    if(![three.FrontSide,three.BackSide,three.DoubleSide].includes(m.side)||!DEPTH[m.depthFunc])
      fail('MATERIAL','Unsupported native side/depth state');
    for(const key of ['transparent','depthWrite','depthTest','colorWrite','alphaToCoverage'])
      // Renderer.renderObject's inherited OR expression ends in a nullable
      // node slot for any opaque override, including Inspector overdraw.
      // Keep that field: source pipeline blending uses !== false, while source
      // list sorting and double-sided expansion use their separate checks.
      if(typeof m[key]!=='boolean'&&!(key==='transparent'&&m[key]==null))
        fail('MATERIAL',`Expected boolean ${key}`);
    const {options,values}=describe(m,topology,true),blend=options.blend;
    const writeMask=m.colorWrite?15:0,depthWriteEnabled=m.depthWrite,
      depthCompare=m.depthTest?(reversedDepthBuffer?REVERSED_DEPTH:DEPTH)[m.depthFunc]:'always',
      alphaToCoverageEnabled=m.alphaToCoverage,
      frontFace=m.side===three.BackSide?'cw':'ccw',cullMode=m.side===three.DoubleSide?'none':'back';
    // Read and validate live state on every dispatch. Only share the common
    // selections without nested mutable state or per-use constants.
    const share=!mrt&&!options.stencil&&!options.premultipliedAlpha&&options.depthBias===undefined&&
      (blend===null||blend===NORMAL_BLEND||blend===ADDITIVE_BLEND);
    const last=share&&recent.get(blend);
    if(last&&last.writeMask===writeMask&&last.depthWriteEnabled===depthWriteEnabled&&last.depthCompare===depthCompare&&
        last.alphaToCoverageEnabled===alphaToCoverageEnabled&&last.frontFace===frontFace&&last.cullMode===cullMode)return last;
    const state={...options,...values,writeMask,depthWriteEnabled,depthCompare,alphaToCoverageEnabled,frontFace,cullMode};
    if(share){
      recent.set(blend,Object.freeze(state));
      rasterKeys.set(state,JSON.stringify(state));
    }
    if(mrt&&textures){
      // The source render context controls attachment blending; material MRT
      // nodes override shader outputs without replacing that context.
      if(compatibilityMode)
        three.warnOnce('WebGPURenderer: Multiple Render Targets (MRT) blending configuration is not fully supported in compatibility mode. The material blending will be used for all render targets.');
      state.colorBlends=compatibilityMode?Array(textures.length).fill(state.blend):textures.map(texture=>{
        const mode=mrt.getBlendMode(texture.name);
        if(mode.blending===three.MaterialBlending)return state.blend;
        const mapped=describe({...m,...mode,transparent:true,premultipliedAlpha:mode.premultipliedAlpha===true},topology);
        return mapped.options.blend===undefined?NORMAL_BLEND:mapped.options.blend;
      });
      // WebGPUBackend advances this pass state for CustomBlending materials
      // only. An auxiliary constant-factor output on any other material uses
      // the preceding draw's constant, or the pass's initial zero value.
      state.blendConstant=m.blending===three.CustomBlending
        ?[m.blendColor.r,m.blendColor.g,m.blendColor.b,m.blendAlpha]:null;
    }
    return state;
  };
  return describe;
}
