// Retained r186 MaterialX compilation and decoded textures across source,
// relocated multi-file, and standalone offline applications. No GPU timing claim.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';

const upstream = fileURLToPath(new URL('../../upstream/three.js/', import.meta.url));
const root = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-materialx-package-'));
const source = path.join(root, 'source'), output = path.join(root, 'build'), packed = path.join(root, 'packed.html');
const xml = fs.readFileSync(path.join(upstream, 'examples/materialx/standard_surface_image_transform.mtlx'), 'utf8');
const grid = fs.readFileSync(path.join(upstream, 'examples/materialx/resources/Images/grid.png'));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="3" height="2"><rect width="3" height="2" fill="#23b86f"/></svg>';
const files = {'materials/surface.mtlx':xml, 'materials/svg.mtlx':xml.replace('resources/Images/grid.png','resources/paint.svg?color=1#image'),
  'materials/resources/Images/grid.png':grid, 'materials/resources/paint.svg':svg, 'later/resources/Images/grid.png':grid};
for (const [name, bytes] of Object.entries(files)) {
  const file = path.join(source, name);fs.mkdirSync(path.dirname(file), {recursive:true});fs.writeFileSync(file, bytes, {flag:'wx'});
}
function application(specifier) {
  return `import {MaterialXLoader} from ${JSON.stringify(specifier)};
function textures(material){const found=new Set();for(const value of Object.values(material))if(value?.isNode)
  value.traverse(node=>{if(node.isTextureNode&&node.value?.isTexture)found.add(node.value)});return [...found];}
async function summarize(result){
  const values=[];
  for(const [name,material] of Object.entries(result.materials)){
    const images=[];for(const texture of textures(material)){
      for(let i=0;i<200&&!texture.image;i++)await new Promise(resolve=>setTimeout(resolve,10));
      const image=texture.image;if(!image)throw Error('MaterialX image did not finish loading');
      if(image instanceof HTMLImageElement)await image.decode();
      const canvas=document.createElement('canvas');canvas.width=image.naturalWidth??image.width;canvas.height=image.naturalHeight??image.height;
      const context=canvas.getContext('2d');context.drawImage(image,0,0);const pixels=context.getImageData(0,0,canvas.width,canvas.height).data;
      let hash=2166136261;for(const byte of pixels)hash=Math.imul(hash^byte,16777619)>>>0;
      images.push({width:canvas.width,height:canvas.height,hash,firstPixel:[...pixels.slice(0,4)],
        bitmap:image instanceof ImageBitmap,wrap:[texture.wrapS,texture.wrapT],flipY:texture.flipY});
    }
    const nodes=[];for(const [key,value] of Object.entries(material))if(value?.isNode){
      const types=[];value.traverse(node=>types.push([node.type,node.nodeType??null,node.name]));nodes.push([key,types]);}
    values.push({name,type:material.type,physical:material.isMeshPhysicalNodeMaterial===true,nodes,images});
  }
  return {materials:values,errors:result.errors,warnings:result.warnings};
}
globalThis.__f3dMaterialXRun=async(runtimeText)=>{
  const first=await new MaterialXLoader().loadAsync('materials/surface.mtlx');
  const second=await new MaterialXLoader().loadAsync('materials/surface.mtlx');
  const sequence=[],loader=new MaterialXLoader().setPath('materials/');let complete,reject;
  const pending=new Promise((resolve,failed)=>{complete=resolve;reject=failed});
  loader.load('surface.mtlx',result=>{sequence.push('loaded');complete(result)},undefined,reject);
  loader.setPath('later/');sequence.push('returned');const late=await pending;loader.dispose();
  const vector=await new MaterialXLoader().loadAsync('materials/svg.mtlx',null,{path:'materials/',uvSpace:'top-left'});
  const parsed=new MaterialXLoader().parseBuffer(runtimeText,'runtime/surface.mtlx',{path:'materials/'});
  let error;try{await new MaterialXLoader().loadAsync('materials/surface.mtlx',{uvSpace:'invalid'})}catch(cause){error=cause.message}
  const left=Object.values(first.materials)[0],right=Object.values(second.materials)[0];
  return {first:await summarize(first),second:await summarize(second),late:await summarize(late),vector:await summarize(vector),
    parsed:await summarize(parsed),sequence,error,independent:left!==right&&textures(left)[0]!==textures(right)[0]};
};`;
}
const loaderPath = 'examples/jsm/loaders/MaterialXLoader.js';
fs.writeFileSync(path.join(source,'index.html'),'<script type="module" src="app.mjs"></script>',{flag:'wx'});
fs.writeFileSync(path.join(source,'app.mjs'),application(pathToFileURL(path.join(upstream,loaderPath)).href),{flag:'wx'});
await buildApplication(path.join(source,'index.html'), output, {prepareStandaloneLoaders:true});
for (const name of Object.keys(files)) assert.deepEqual(fs.readFileSync(path.join(output,name)),fs.readFileSync(path.join(source,name)),name);
packHtml(path.join(output,'index.html'), packed);

const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
let relocated = output;
const server = http.createServer((request,response)=>{
  try {
    const pathname=decodeURIComponent(new URL(request.url,'http://localhost').pathname);
    if(pathname==='/') {response.setHeader('Content-Type','text/html');response.end('<script type="importmap">{"imports":{"three":"/upstream/build/three.module.js","three/webgpu":"/upstream/build/three.webgpu.js","three/tsl":"/upstream/build/three.tsl.js"}}</script><script type="module" src="/app.mjs"></script>');return;}
    if(pathname==='/app.mjs') {response.setHeader('Content-Type','text/javascript');response.end(application('/upstream/'+loaderPath));return;}
    if(pathname==='/favicon.ico'){response.writeHead(204).end();return;}
    const prefix=pathname.startsWith('/upstream/')?'/upstream/':pathname.startsWith('/built/')?'/built/':'/';
    const base=prefix==='/upstream/'?upstream:prefix==='/built/'?relocated:source;
    const filename=path.resolve(base,pathname.slice(prefix.length));
    if(!filename.startsWith(path.resolve(base)+path.sep)){response.writeHead(403).end();return;}
    const mime={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.svg':'image/svg+xml','.png':'image/png'};
    response.setHeader('Content-Type',mime[path.extname(filename)]??'application/octet-stream');response.end(fs.readFileSync(filename));
  }catch{response.writeHead(404).end('missing');}
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));let serverOpen=true;
async function capture(url,offline) {
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,
    args:['--no-sandbox','--disable-gpu','--no-zygote','--single-process','--disable-dev-shm-usage']});
  try {
    const context=await browser.newContext({offline,userAgent:'OpenAI File Downloader, XaiImageApiFetch/1.0'}),page=await context.newPage();
    const errors=[],external=[];
    page.on('pageerror',error=>errors.push(String(error)));
    page.on('console',message=>{if(message.type()==='error')errors.push(message.text())});
    page.on('request',request=>{if(offline&&/^https?:/.test(request.url()))external.push(request.url())});
    await page.goto(url);await page.waitForFunction(()=>typeof globalThis.__f3dMaterialXRun==='function');
    const result=await page.evaluate(text=>globalThis.__f3dMaterialXRun(text),xml.replace('mat_image_transform','runtime_material'));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);return {result,browser:browser.version()};
  }finally{await browser.close();}
}
try {
  const base=`http://127.0.0.1:${server.address().port}`,reference=await capture(base+'/',false);
  fs.renameSync(source,path.join(root,'source-unavailable'));relocated=path.join(root,'relocated');fs.renameSync(output,relocated);
  const built=await capture(base+'/built/index.html',false);assert.deepEqual(built.result,reference.result);
  await new Promise(resolve=>server.close(resolve));serverOpen=false;
  fs.renameSync(relocated,path.join(root,'build-unavailable'));
  const standalone=await capture(pathToFileURL(packed).href,true);assert.deepEqual(standalone.result,reference.result);
  const result=standalone.result;
  assert.equal(result.independent,true);assert.deepEqual(result.sequence,['returned','loaded']);
  assert.deepEqual(result.first,result.second);assert.deepEqual(result.first,result.late);
  assert.equal(result.first.materials[0].physical,true);assert.equal(result.first.materials[0].images[0].bitmap,true);
  assert.equal(result.vector.materials[0].images[0].bitmap,false);
  assert.deepEqual(result.vector.materials[0].images[0].firstPixel,[35,184,111,255]);
  assert.equal(result.parsed.materials[0].name,'runtime_material');assert.match(result.error,/Unsupported MaterialX uvSpace/);
  console.log(JSON.stringify({status:'pass',browser:standalone.browser,packed,profiles:['source','relocated','standalone-offline'],
    retainedMaterialCompilation:true,bitmapAndSvgTextures:true,livePendingPaths:true,runtimeParsing:true,
    sourceErrorPreserved:true,independentMaterialInstances:true,exactComparisons:true,offlineExternalRequests:0,browserErrors:0}));
}finally{if(serverOpen)await new Promise(resolve=>server.close(resolve));}
