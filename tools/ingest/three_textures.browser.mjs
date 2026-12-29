/** Actual source-scene texture pixels. Invoke with a real GPUDevice and the pinned
 * r186 module. Missing GPU support is failure, never a passing skip. */
import {createGpuThreeScene} from './three_scene.mjs';
import {createGpuThreeTextures} from './three_textures.mjs';
import {createGpuRenderTarget} from './gpu_render_target.mjs';
export async function runThreeTextureSceneChecks(device,T){
  if(!device?.queue||T?.REVISION!=='186')throw Error('Real WebGPU and pinned Three r186 are required');
  const resources=[],results=[],errors=[];let bridge;
  const own=x=>(resources.push(x),x),onError=e=>errors.push(e.error?.message??String(e));
  device.addEventListener('uncapturederror',onError);
  try{
    const output=own(device.createTexture({size:[64,64],format:'rgba8unorm',usage:17}));
    const depth=own(device.createTexture({size:[64,64],format:'depth32float',usage:16}));
    const readback=own(device.createBuffer({size:64*256,usage:9}));
    const frame={colorView:output.createView(),depthView:depth.createView()};
    const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.1,10);camera.position.z=3;
    const material=new T.MeshBasicMaterial(),mesh=new T.Mesh(new T.PlaneGeometry(2,2),material);scene.add(mesh);
    function texture(bytes,w=1,h=1){const t=new T.DataTexture(new Uint8Array(bytes),w,h);t.needsUpdate=true;return t;}
    async function image(){
      const encoder=device.createCommandEncoder();encoder.copyTextureToBuffer({texture:output},{buffer:readback,bytesPerRow:256},[64,64]);
      device.queue.submit([encoder.finish()]);await readback.mapAsync(1);
      try{return new Uint8Array(readback.getMappedRange()).slice();}finally{readback.unmap();}
    }
    function pixel(bytes,x,y,expected,name){
      const actual=[...bytes.slice((y*64+x)*4,(y*64+x)*4+4)];
      if(actual.some((v,i)=>Math.abs(v-expected[i])>3))throw Error(`${name}: ${actual} != ${expected}`);
      results.push({name,actual});
    }
    // The odd height of the r186 clearcoat normal map exposes rounding in
    // interpolated UVs. Compare the first reduction on the same GPU and base.
    {
      const {default: Passes}=await import('../../upstream/three.js/src/renderers/webgpu/utils/WebGPUTexturePassUtils.js');
      const passes=new Passes(device),pool=createGpuThreeTextures(device,{three:T,nativeMedia:true});
      const data=new Uint8Array(1600*799*4);
      for(let i=0;i<data.length;i++)data[i]=(i*37^(i>>>8))&255;
      const t=texture(data,1600,799);t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
      const target=createGpuRenderTarget(device,{width:1600,height:799,format:'rgba8unorm',depthFormat:null,
        generateMipmaps:true,copyDestination:true});
      const bytesPerRow=Math.ceil(800*4/256)*256,size=bytesPerRow*399;
      const buffer=device.createBuffer({size:size*3,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      try{
        pool.prepare([t]);await pool.whenIdle();
        const gpu=pool.nativeTexture(t),encoder=device.createCommandEncoder();
        const copy=(texture,offset)=>encoder.copyTextureToBuffer({texture,mipLevel:1},{buffer,offset,bytesPerRow},[800,399]);
        copy(gpu,0);
        target.writePixels(data);
        target.withTexture(texture=>copy(texture,size));
        await target.whenIdle();
        passes.generateMipmaps(gpu,encoder);
        copy(gpu,size*2);
        device.queue.submit([encoder.finish()]);await buffer.mapAsync(GPUMapMode.READ);
        const pixels=new Uint8Array(buffer.getMappedRange());
        for(const [kind,offset] of [['texture',0],['target',size]]){
          for(let y=0;y<399;y++)for(let x=0;x<800*4;x++){
            const i=y*bytesPerRow+x,actual=pixels[offset+i],expected=pixels[size*2+i];
            if(actual!==expected)throw Error(`${kind} mip differs from r186 at row ${y} byte ${x}: ${actual} != ${expected}`);
          }
          results.push({name:`native non-power-of-two ${kind} mip matches r186`,pixels:800*399});
        }
      }finally{
        buffer.destroy();target.dispose();pool.dispose();t.dispose();passes.flipUniformBuffer.destroy();passes.noFlipUniformBuffer.destroy();
      }
    }
    for(const renderBundles of [false,true]){
      const map=texture([255,0,0,255]);material.map=map;
      bridge=await createGpuThreeScene(device,scene,{three:T,renderer:{depthFormat:'depth32float',renderBundles}});
      bridge.render(camera,frame);await bridge.whenIdle();pixel(await image(),32,32,[255,0,0,255],'initial byte map');
      map.image.data.set([0,255,0,255]);bridge.render(camera,frame);await bridge.whenIdle();pixel(await image(),32,32,[255,0,0,255],'CPU edit without upload');
      map.needsUpdate=true;bridge.render(camera,frame);await bridge.whenIdle();pixel(await image(),32,32,[0,255,0,255],'requested byte update');
      // Both render calls submit before either is awaited. A later source upload
      // must not retroactively change a previously queued consumer of the texture.
      map.image.data.set([255,0,0,255]);map.needsUpdate=true;bridge.render(camera,{...frame,viewport:[0,0,32,64,0,1]});
      map.image.data.set([0,0,255,255]);map.needsUpdate=true;bridge.render(camera,{...frame,viewport:[32,0,32,64,0,1],loadOp:'load',depthLoadOp:'load'});
      await bridge.whenIdle();let bytes=await image();pixel(bytes,16,32,[255,0,0,255],'queued old texture version');pixel(bytes,48,32,[0,0,255,255],'queued new texture version');
      const encoded=texture([128,128,128,255]);encoded.colorSpace=T.SRGBColorSpace;material.map=encoded;await bridge.prepare();bridge.render(camera,frame);
      await bridge.whenIdle();pixel(await image(),32,32,[55,55,55,255],'sRGB decode to linear output');
      const alpha=texture([255,24,71,127,45,76,21,120],2,1);alpha.premultiplyAlpha=true;
      material.map=alpha;await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
      bytes=await image();pixel(bytes,16,32,[127,11,35,255],'premultiplied byte map');
      alpha.image.data.fill(0);alpha.image.data.set([200,80,255,64],4);alpha.addUpdateRange(4,4);
      alpha.needsUpdate=true;bridge.render(camera,frame);await bridge.whenIdle();bytes=await image();
      pixel(bytes,16,32,[127,11,35,255],'premultiplied CPU-only edit');
      pixel(bytes,48,32,[50,20,64,255],'premultiplied partial upload');
      const rows=texture([255,0,0,255,0,255,0,255],1,2);material.map=rows;await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
      bytes=await image();pixel(bytes,32,16,[0,255,0,255],'unflipped upper UV row');pixel(bytes,32,48,[255,0,0,255],'unflipped lower UV row');
      rows.flipY=true;rows.needsUpdate=true;await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
      bytes=await image();pixel(bytes,32,16,[255,0,0,255],'flipped upper UV row');pixel(bytes,32,48,[0,255,0,255],'flipped lower UV row');
      rows.image.data.set([0,0,255,255,255,255,0,255]);rows.addUpdateRange(0,4);rows.needsUpdate=true;
      bridge.render(camera,frame);await bridge.whenIdle();bytes=await image();
      pixel(bytes,32,16,[255,0,0,255],'flipped row neighbor stays resident');
      pixel(bytes,32,48,[0,0,255,255],'single-row patch keeps its destination');
      const checker=[];for(let y=0;y<4;y++)for(let x=0;x<4;x++){const value=(x+y)%2?255:0;checker.push(value,value,value,255);}
      const mips=texture(checker,4,4);mips.colorSpace=T.SRGBColorSpace;mips.generateMipmaps=true;mips.minFilter=T.LinearMipmapLinearFilter;
      mips.wrapS=T.RepeatWrapping;mips.wrapT=T.RepeatWrapping;mips.repeat.set(128,128);material.map=mips;
      await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();pixel(await image(),32,32,[128,128,128,255],'sRGB mip filtering in linear light');
      const canvas=new OffscreenCanvas(2,2),context=canvas.getContext('2d',{colorSpace:'srgb'});context.fillStyle='#00ffff';context.fillRect(0,0,2,2);
      const canvasMap=new T.CanvasTexture(canvas);canvasMap.colorSpace=T.SRGBColorSpace;material.map=canvasMap;await bridge.prepare();bridge.render(camera,frame);
      await bridge.whenIdle();pixel(await image(),32,32,[0,255,255,255],'decoded canvas external copy');
      context.fillStyle='#ff00ff';context.fillRect(0,0,2,2);
      const pixels=context.getImageData(0,0,2,2).data;
      const fromCanvas=new T.DataTexture(pixels,2,2);fromCanvas.needsUpdate=true;material.map=fromCanvas;
      await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
      pixel(await image(),32,32,[255,0,255,255],'canvas bytes as a DataTexture');
      const bitmap=await createImageBitmap(new ImageData(Uint8ClampedArray.of(220,100,40,128,0,0,255,255),1,2),
        {premultiplyAlpha:'none',colorSpaceConversion:'none'});
      try{
        const decoded=new T.Texture(bitmap);decoded.premultiplyAlpha=true;decoded.needsUpdate=true;
        decoded.minFilter=decoded.magFilter=T.NearestFilter;decoded.generateMipmaps=false;
        material.map=decoded;await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
        bytes=await image();
        pixel(bytes,32,16,[0,0,255,255],'decoded bitmap orientation');
        pixel(bytes,32,48,[220,100,40,255],'decoded bitmap straight RGB');
      }finally{bitmap.close();}
      if(renderBundles&&bridge.diagnostics.bundles.reuses<1)throw Error('No native bundle reuse observed');
      bridge.dispose();bridge=null;
    }
    // With specular masked out, three orthogonal lights encode the positive
    // components of the shading normal directly into linear RGB.
    for(const bundled of [false,true]){
      const lit=new T.Scene(),geometry=new T.PlaneGeometry(2,2);
      if(bundled)geometry.computeTangents();
      const rg=new T.DataTexture(Uint8Array.of(179,204),1,1,T.RGFormat);rg.needsUpdate=true;
      const phong=new T.MeshPhongMaterial({normalMap:rg,specularMap:texture([0,0,0,255])});
      lit.add(new T.Mesh(geometry,phong));
      for(const [color,axis] of [[0xff0000,'x'],[0x00ff00,'y'],[0x0000ff,'z']]){
        const light=new T.DirectionalLight(color,Math.PI);
        light.position.set(0,0,0);light.position[axis]=1;lit.add(light);
      }
      bridge=await createGpuThreeScene(device,lit,{three:T,renderer:{depthFormat:'depth32float',renderBundles:bundled}});
      const checkNormal=async (x,y,z,label)=>{
        bridge.render(camera,frame);await bridge.whenIdle();
        const length=Math.hypot(x,y,z);
        if(!(length>0))throw Error('Expected a nonzero reference direction');
        pixel(await image(),32,32,[...[x,y,z].map(v=>Math.round(255*Math.max(0,v)/length)),255],
          label+(bundled?' authored tangent':' derivative frame'));
      };
      const x=103/255,y=153/255,z=Math.sqrt(1-x*x-y*y);
      await checkNormal(x,y,z,'RG positive Z');
      phong.normalScale.set(.5,-1);
      await checkNormal(.5*x,-y,z,'independent live Phong axes');
      phong.normalScale.set(2,.5);
      await checkNormal(2*x,.5*y,z,'unpack before scale');
      rg.image.data.fill(255);rg.needsUpdate=true;
      await checkNormal(2,.5,0,'over-length RG');
      phong.normalMap=texture([179,204,0,255]);await bridge.prepare();
      await checkNormal(2*x,.5*y,-1,'RGB keeps authored negative Z');
      // Each block stores two independent 8-byte components. Index zero
      // selects the first BC endpoint or EAC's first table modifier.
      for(const [family,format] of [['bc',T.RED_GREEN_RGTC2_Format],['etc2',T.RG11_EAC_Format]]){
        if(!device.features.has('texture-compression-'+family))continue;
        const data=new Uint8Array(16);data[0]=179;data[8]=204;
        const map=new T.CompressedTexture([{data,width:4,height:4}],4,4,format);
        map.minFilter=T.LinearFilter;map.needsUpdate=true;
        phong.normalMap=map;await bridge.prepare();
        const u=family==='bc'?x:2*(8*179+1)/2047-1,v=family==='bc'?y:2*(8*204+1)/2047-1;
        await checkNormal(2*u,.5*v,Math.sqrt(1-u*u-v*v),family+' two-channel');
      }
      bridge.dispose();bridge=null;
    }
    // At the last mip, ordinary filtering averages in the transparent green
    // texels. The Studio cutout filter weights RGB by the visible red texels.
    const cutout=texture([255,0,0,255,0,255,0,0,0,255,0,0,255,0,0,255],2,2);
    cutout.wrapS=cutout.wrapT=T.RepeatWrapping;cutout.repeat.set(128,128);
    cutout.generateMipmaps=true;cutout.minFilter=T.LinearMipmapLinearFilter;
    material.map=cutout;material.alphaTest=.5;
    for(const visualConditioning of [false,true]){
      bridge=await createGpuThreeScene(device,scene,{three:T,texture:{visualConditioning},renderer:{depthFormat:'depth32float'}});
      bridge.render(camera,frame);await bridge.whenIdle();
      pixel(await image(),32,32,visualConditioning?[255,0,0,255]:[128,128,0,255],
        visualConditioning?'conditioned cutout mip':'ordinary cutout mip');
      if(visualConditioning){
        const original=cutout.image.data.slice();cutout.image.data.fill(255);
        material.alphaTest=0;await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
        pixel(await image(),32,32,[128,128,0,255],'opaque mip restored from resident pixels');
        material.alphaTest=.5;
        await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
        pixel(await image(),32,32,[255,0,0,255],'reactivated cutout ignores unqueued white pixels');
        cutout.image.data.set(original);cutout.needsUpdate=true;
        await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
        pixel(await image(),32,32,[255,0,0,255],'cutout mip after a fresh upload');
        const other=new T.Mesh(mesh.geometry,new T.MeshMatcapMaterial({matcap:cutout}));
        other.position.x=1.5;scene.add(other);cutout.image.data.fill(255);
        await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
        pixel(await image(),32,32,[128,128,0,255],'shared matcap invalidates the cutout filter');
      }
      bridge.dispose();bridge=null;
    }
    // Exercise both image paths. Read the generated levels themselves so
    // tone mapping or lighting cannot obscure a packed-channel regression.
    const decoded=(fill,w=2,h=2)=>{
      const image=new ImageData(w,h);
      for(let i=0;i<w*h;i++)image.data.set(fill(i),4*i);
      const t=new T.Texture(image);t.needsUpdate=true;return t;
    };
    const small=decoded(i=>i===1?[0,255,0,0]:[255,0,0,140]);
    const large=decoded(i=>i%2?[0,255,0,0]:[255,0,0,255],256,128);
    small.colorSpace=large.colorSpace=T.SRGBColorSpace;
    const normal=decoded(i=>i%2?[95,127,250,255]:[160,128,250,255]);
    const rough=decoded(()=>[48,40,23,255]);
    // A distant hard mask should still cover the center pixel. An opaque
    // consumer of the same source must instead see ordinary mips.
    const leaves=new T.Scene();
    const leaf=new T.Mesh(mesh.geometry,new T.MeshBasicMaterial({map:small,alphaTest:.5}));
    small.wrapS=small.wrapT=T.RepeatWrapping;small.repeat.set(128,128);
    leaves.add(leaf);
    bridge=await createGpuThreeScene(device,leaves,{three:T,texture:{visualConditioning:true},renderer:{depthFormat:'depth32float'}});
    bridge.render(camera,frame);await bridge.whenIdle();
    pixel(await image(),32,32,[255,0,0,255],'minified decoded cutout');
    const alias=new T.Mesh(mesh.geometry,new T.MeshBasicMaterial({map:small.clone()}));
    alias.position.x=1.5;leaves.add(alias);
    await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
    pixel(await image(),32,32,[0,0,0,0],'opaque source alias disables cutout filtering');
    alias.material.map.offset.x=.25;
    alias.material.alphaTest=.5;
    await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
    pixel(await image(),32,32,[255,0,0,255],'compatible clone shares cutout coverage');
    alias.material.alphaTest=.3;
    await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
    pixel(await image(),32,32,[0,0,0,0],'conflicting clone cutoff restores ordinary pixels');
    leaves.remove(alias);
    await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
    pixel(await image(),32,32,[255,0,0,255],'removing the opaque alias restores mask coverage');
    bridge.dispose();bridge=null;
    // The first use may precede the material's alpha test. Only the
    // originally submitted pixels may contribute when it becomes active.
    for(const data of [true,false]){
      const t=data?texture(small.image.data,2,2):decoded(i=>small.image.data.subarray(4*i,4*i+4));
      t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
      t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(128,128);
      leaf.material.map=t;leaf.material.alphaTest=0;
      bridge=await createGpuThreeScene(device,leaves,{three:T,texture:{visualConditioning:true},renderer:{depthFormat:'depth32float'}});
      bridge.render(camera,frame);await bridge.whenIdle();
      t.image.data.fill(0);
      leaf.material.alphaTest=.5;
      await bridge.prepare();bridge.render(camera,frame);await bridge.whenIdle();
      pixel(await image(),32,32,[255,0,0,255],data?'late data cutout':'late ImageData cutout');
      bridge.dispose();bridge=null;
    }
    const hints=new Map([[small,{kind:'alpha-cutout',alphaTest:.5}],[large,{kind:'alpha-cutout',alphaTest:.5}],
      [rough,{kind:'toksvig-roughness',normalTexture:normal}],[normal,{kind:'normal'}]]);
    const batch=[small,large,rough,normal]; // roughness first, including on re-upload
    for(const visualConditioning of [false,true]){
      const pool=createGpuThreeTextures(device,{three:T,visualConditioning,conditioningHints:hints});
      async function check(t,mipLevel,expected,name){
        const encoder=device.createCommandEncoder();
        encoder.copyTextureToBuffer({texture:pool.nativeTexture(t),mipLevel},{buffer:readback,bytesPerRow:256},[1,1]);
        device.queue.submit([encoder.finish()]);await readback.mapAsync(1);
        try{pixel(new Uint8Array(readback.getMappedRange()),0,0,expected,name);}finally{readback.unmap();}
      }
      try{
        pool.prepare(batch);await pool.whenIdle();
        // Both normal and packed texture have one generated level. The large
        // mask has eight. Only the small enhanced mask writes CPU levels.
        if(pool.diagnostics.mipPasses!==(visualConditioning?10:11))throw Error('Duplicate or missing mip generation');
        await check(small,0,[255,0,0,140],'decoded source level');
        if(!visualConditioning){
          await check(small,1,[225,137,0,105],'ordinary sRGB mask');
          await check(rough,1,[48,40,23,255],'ordinary packed channels');
          continue;
        }
        await check(small,1,[255,0,0,158],'decoded coverage clears the cutoff');
        for(const data of [true,false]){
          const mask=data?texture(small.image.data,2,2):decoded(i=>small.image.data.subarray(4*i,4*i+4));
          mask.generateMipmaps=true;mask.minFilter=T.LinearMipmapLinearFilter;
          mask.wrapS=T.MirroredRepeatWrapping;mask.wrapT=T.RepeatWrapping;
          const cutoff={kind:'alpha-cutout',alphaTest:.5};
          hints.set(mask,cutoff);
          pool.prepare([mask]);
          await check(mask,1,[255,0,0,158],data?'mirrored typed cutout':'mirrored decoded cutout');
          const before=pool.diagnostics.conditionedUploads;
          mask.needsUpdate=true;pool.update([mask]);
          if(pool.diagnostics.conditionedUploads!==before)throw Error('rebuilt an identical cutout');
          mask.image.data.fill(0);
          cutoff.alphaTest=.3;pool.update([mask]);
          await check(mask,1,[255,0,0,105],'mirrored cutoff uses accepted pixels');
        }
        const leaves=texture(Uint8Array.from({length:256*256*4},(_,i)=>
          i%4===3?(i%16===7?0:140):i%4===0?255:0),256,256);
        leaves.generateMipmaps=true;leaves.minFilter=T.LinearMipmapLinearFilter;
        const leafHint={kind:'alpha-cutout',alphaTest:.5};
        hints.set(leaves,leafHint);
        pool.prepare([leaves]);
        await check(leaves,8,[255,0,0,159],'large typed mask at original cutoff');
        leaves.image.data.fill(0);
        leafHint.alphaTest=.3;pool.update([leaves]);
        await check(leaves,8,[255,0,0,105],'large typed mask during fade');
        leafHint.alphaTest=.5;pool.update([leaves]);
        await check(leaves,8,[255,0,0,159],'large typed mask after fade');
        leaves.needsUpdate=true;pool.update([leaves]);
        await check(leaves,8,[0,0,0,0],'fresh mask supersedes the entire saved chain');
        // The center sample alone loses this mask. Extra bytes between
        // rows or after the final texel must not change its coverage.
        for(const alignment of [4,8]){
          const row=[255,0,0,140,0,255,0,0,255,0,0,140];
          const padding=[0,0,255,255];
          const data=alignment===8?[...row,...padding,...row]:[...row,...row,...padding];
          const cutout=texture(data,3,2);
          cutout.generateMipmaps=true;cutout.minFilter=T.LinearMipmapLinearFilter;
          cutout.unpackAlignment=alignment;
          hints.set(cutout,{kind:'alpha-cutout',alphaTest:.5});
          pool.prepare([cutout]);await pool.whenIdle();
          await check(cutout,1,[255,0,0,140],'cutout coverage with alignment '+alignment);
        }
        await check(large,1,[255,0,0,128],'alpha-weighted GPU color');
        await check(large,8,[255,0,0,128],'alpha-weighted GPU 1D tail');
        await check(rough,1,[48,93,23,255],'only roughness changes');
        for(let i=0;i<4;i++)normal.image.data.set([128,128,255,255],4*i);
        normal.offset.x=.1;pool.update(batch);
        await check(rough,1,[48,40,23,255],'UV mismatch restores ordinary roughness');
        normal.offset.x=0;pool.update(batch);
        await check(rough,1,[48,93,23,255],'unrequested normal edits stay invisible');
        normal.needsUpdate=true;pool.update(batch);
        await check(rough,1,[48,40,23,255],'normal-only upload refreshes roughness');
        hints.set(small,null);pool.update(batch);
        await check(small,1,[225,137,0,105],'opaque use restores ordinary image');
        small.image.data.fill(255);
        hints.set(small,{kind:'alpha-cutout',alphaTest:.3});pool.update(batch);
        await check(small,1,[255,0,0,105],'new cutout weights resident pixels only');
        const passes=pool.diagnostics.mipPasses;
        hints.set(small,{kind:'alpha-cutout',alphaTest:.4});pool.update(batch);
        if(pool.diagnostics.mipPasses!==passes)throw Error('Cutoff-only change regenerated GPU color mips');
        hints.set(small,{kind:'alpha-cutout',alphaTest:.5});pool.update(batch);
        await check(small,1,[255,0,0,158],'coverage recovers without exposing pending image edits');
        pool.writeTexture(small,dst=>device.queue.writeTexture({texture:dst,mipLevel:1},
          Uint8Array.of(9,31,85,127),{bytesPerRow:4},[1,1]));
        hints.set(small,{kind:'alpha-cutout',alphaTest:.2});pool.update(batch);
        await check(small,1,[9,31,85,127],'explicit mask mip survives a cutoff change');
        pool.writeTexture(rough,dst=>device.queue.writeTexture({texture:dst,mipLevel:1},
          Uint8Array.of(9,31,85,127),{bytesPerRow:4},[1,1]));
        normal.needsUpdate=true;pool.update(batch);
        await check(rough,1,[9,31,85,127],'explicit GPU mip survives a later normal upload');
        const n=texture([160,128,250,255,95,127,250,255,160,128,250,255,95,127,250,255],2,2);
        const orm=texture(Array(4).fill([48,40,23,255]).flat(),2,2);
        for(const t of [n,orm]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
        hints.set(n,{kind:'normal'});
        hints.set(orm,{kind:'toksvig-roughness',normalTexture:n});
        const pair=[orm,n];
        pool.prepare(pair);
        await check(orm,1,[48,93,23,255],'data roughness before normal');
        orm.image.data.fill(0); // The packed values belong to the accepted upload.
        for(let i=0;i<4;i++)n.image.data.set([128,128,255,255],4*i);
        n.needsUpdate=true;pool.update(pair);
        await check(orm,1,[48,40,23,255],'data normal flattens without a new roughness upload');
        for(let i=0;i<4;i++)n.image.data.set(i%2?[95,127,250,255]:[160,128,250,255],4*i);
        n.needsUpdate=true;pool.update(pair);
        await check(orm,1,[48,93,23,255],'data normal detail returns');
        n.image.data.fill(0);
        for(let i=0;i<4;i++)orm.image.data.set([76,40,193,255],4*i);
        orm.needsUpdate=true;pool.update(pair);
        await check(orm,1,[76,93,193,255],'data roughness uses resident normal only');
        n.offset.x=.25;pool.update(pair);
        await check(orm,1,[76,40,193,255],'mismatched data UVs restore ordinary filtering');
        n.offset.x=0;pool.update(pair);
        await check(orm,1,[76,93,193,255],'restored data UVs resume filtering');
        pool.writeTexture(n,dst=>device.queue.writeTexture({texture:dst},
          new Uint8Array(16).fill(255),{bytesPerRow:8},[2,2]));
        pool.update(pair);
        await check(orm,1,[76,40,193,255],'native normal write invalidates derived roughness');
        // Opposing slopes of 0.6 leave mean normal length 0.8. Their
        // one-axis spread adds 2 * (1/0.8 - 1) * 0.25 to roughness^4.
        const xy=Uint8Array.of(204,128,51,127,204,128,51,127);
        const rg=new T.DataTexture(xy.slice(),2,2,T.RGFormat);
        rg.generateMipmaps=true;rg.minFilter=T.LinearMipmapLinearFilter;rg.needsUpdate=true;
        hints.set(rg,{kind:'normal'});
        hints.set(orm,{kind:'toksvig-roughness',normalTexture:rg});
        pool.prepare([orm,rg]);
        await check(orm,1,[76,152,193,255],'resident roughness with RG8 normals');
        rg.image.data.fill(128);rg.needsUpdate=true;pool.update([orm,rg]);
        await check(orm,1,[76,40,193,255],'RG8 normal-only refresh');
        rg.image.data.set(xy);rg.needsUpdate=true;orm.needsUpdate=true;
        pool.update([orm,rg]);
        await check(orm,1,[76,152,193,255],'RG8 Kaiser roughness');
        hints.set(orm,{kind:'toksvig-roughness',normalTexture:rg,separateVariance:true});
        rg.needsUpdate=true;orm.needsUpdate=true;
        pool.update([orm,rg]);
        const paired=pool.binding(orm);
        if(paired.roughnessMode!==2)throw Error('missing independent variance');
        await check(orm,0,[76,40,193,255],'untouched opaque base');
        await check(orm,1,[76,40,193,103],'independent Kaiser variance');
        rg.image.data.fill(128);rg.needsUpdate=true;pool.update([rg,orm]);
        await check(orm,1,[76,40,193,255],'normal-only variance reset');
        rg.image.data.set(xy);rg.needsUpdate=true;pool.update([rg,orm]);
        await check(orm,1,[76,40,193,103],'resident RG variance');
        // A non-mip normal has no level 1 for the second reduction pass.
        // Changing either half must not publish pending edits in the other.
        const baseOnly=new T.DataTexture(Uint8Array.from([...xy,...xy]),4,2,T.RGFormat);
        const finish=texture(Array(8).fill([76,40,193,255]).flat(),4,2);
        baseOnly.needsUpdate=true;
        finish.generateMipmaps=true;finish.minFilter=T.LinearMipmapLinearFilter;
        hints.set(baseOnly,{kind:'normal'});
        hints.set(finish,{kind:'toksvig-roughness',normalTexture:baseOnly,separateVariance:true});
        pool.prepare([finish,baseOnly]);
        await check(finish,2,[76,40,193,103],'base-only cold variance');
        baseOnly.image.data.fill(128);
        for(let i=1;i<32;i+=4)finish.image.data[i]=84;
        finish.needsUpdate=true;pool.update([finish,baseOnly]);await pool.whenIdle();
        await check(finish,2,[76,84,193,103],'base-only roughness refresh');
        finish.image.data.fill(0);
        baseOnly.needsUpdate=true;pool.update([baseOnly,finish]);await pool.whenIdle();
        await check(finish,2,[76,84,193,255],'base-only normal refresh');
        baseOnly.image.data.set([...xy,...xy]);
        baseOnly.needsUpdate=true;pool.update([finish,baseOnly]);await pool.whenIdle();
        await check(finish,2,[76,84,193,103],'base-only variance restored');
        baseOnly.wrapT=finish.wrapT=T.MirroredRepeatWrapping;
        finish.image.data.set(Array.from({length:8},()=>[76,84,193,255]).flat());
        baseOnly.needsUpdate=true;finish.needsUpdate=true;pool.prepare([baseOnly,finish]);
        await check(finish,2,[76,84,193,103],'mirrored pair retains independent variance');
        baseOnly.image.data.fill(128);baseOnly.needsUpdate=true;pool.update([finish,baseOnly]);
        await check(finish,2,[76,84,193,255],'mirrored resident normal refresh');
        // Only one quadrant contains grooves. A quarter of its variance
        // reaches the last mip, even though all four means point up.
        const band=texture(Array.from({length:16},(_,i)=>i<8&&i%4<2?
          (i%2?[95,127,250,255]:[160,128,250,255]):[128,128,255,255]).flat(),4,4);
        const uniform=texture(Array(16).fill([43,67,81,255]).flat(),4,4);
        for(const t of [band,uniform]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
        hints.set(band,{kind:'normal'});
        hints.set(uniform,{kind:'toksvig-roughness',normalTexture:band,separateVariance:true});
        pool.prepare([uniform,band]);
        await check(uniform,2,[43,67,81,190],'coarse Kaiser variance from one quadrant');
        uniform.image.data.fill(0); // Only the normal has an upload request.
        band.needsUpdate=true;pool.update([uniform,band]);
        await check(uniform,2,[43,67,81,190],'coarse resident variance from one quadrant');
        // The first output covers five original pixels, two grooved.
        // The first child carries 2/5 of this footprint, the second
        // another 2/5 and the middle child contributes its left half.
        const row=decoded(i=>i===0?[95,127,250,255]:i===1?[160,128,250,255]:[128,128,255,255],10,1);
        const stripe=decoded(()=>[43,67,81,255],10,1);
        hints.set(row,{kind:'normal'});
        hints.set(stripe,{kind:'toksvig-roughness',normalTexture:row,separateVariance:true});
        pool.prepare([row,stripe]);
        const grooveVariance=.5*(Math.hypot(65,1,245)/245-1);
        const widthAlpha=share=>Math.round(255*(1-(grooveVariance*share)**.25));
        await check(stripe,2,[43,67,81,widthAlpha(2/5)],'weighted variance along an odd 1D tail');
        await check(stripe,3,[43,67,81,widthAlpha(1/5)],'two grooved texels in ten');
        // One third of the directions point right and two thirds left.
        // Mean length sqrt(.8^2 + .2^2) gives a width of 146/255.
        // A center-only reduction would see a perfectly flat surface.
        for(const [w,h] of [[3,1],[1,3],[3,3],[6,6],[5,1],[1,5],[5,5],[5,2],[7,7]])for(const separateVariance of [false,true]){
          const span=Math.max(w,h);
          const xy=Array.from({length:w*h},(_,i)=>{
            const x=w===1?i:i%w;
            // For 5 -> 2 the center texel has half its area in each
            // destination. Neither bilinear sample would include it.
            return (span===5?x===2:x<span/3)?[204,128]:[51,127];
          });
          const slopes=new T.DataTexture(Uint8Array.from(xy.flat()),w,h,T.RGFormat);
          const packed=texture(Array(w*h).fill([76,40,193,255]).flat(),w,h);
          slopes.needsUpdate=true;packed.generateMipmaps=true;packed.minFilter=T.LinearMipmapLinearFilter;
          hints.set(slopes,{kind:'normal'});
          hints.set(packed,{kind:'toksvig-roughness',normalTexture:slopes,separateVariance});
          pool.prepare([slopes,packed]);
          const level=Math.floor(Math.log2(span));
          const width=span===5?131:span===7?151:146;
          const expected=separateVariance?[76,40,193,255-width]:[76,width,193,255];
          const name=w+'x'+h+(separateVariance?' independent':' folded');
          await check(packed,level,expected,name+' initial');
          if(span===5)await check(packed,1,expected,name+' shared center texel');
          slopes.needsUpdate=true;pool.update([packed,slopes]);
          await check(packed,level,expected,name+' resident');
          // An independently prepared replacement has no saved CPU pair.
          // Exercise the GPU reduction too, including its uneven tail.
          slopes.dispose();pool.prepare([slopes]);
          const before=pool.diagnostics.mipPasses;
          pool.update([packed,slopes]);
          if(pool.diagnostics.mipPasses!==before+level)throw Error(name+' missing GPU reduction');
          await check(packed,level,expected,name+' GPU');
        }
        for(const separateVariance of [false,true]){
          const xy=Array.from({length:64},(_,i)=>i<32?
            (i%2?[191,128]:[64,127]):(i%2?[128,191]:[127,64])).flat();
          const n=new T.DataTexture(Uint8Array.from(xy),8,8,T.RGFormat);
          const r=texture(Array(64).fill([76,40,193,255]).flat(),8,8);
          n.needsUpdate=true;r.generateMipmaps=true;r.minFilter=T.LinearMipmapLinearFilter;
          hints.set(n,{kind:'normal'});
          hints.set(r,{kind:'toksvig-roughness',normalTexture:n,separateVariance});
          pool.prepare([r,n]);
          const expected=separateVariance?[77,40,193,65]:[77,190,193,255];
          n.image.data.fill(128);
          for(let i=0;i<64;i++)r.image.data[i*4]=77;
          r.needsUpdate=true;pool.update([n,r]);
          await check(r,3,expected,'crossed directions survive a roughness update '+separateVariance);
          r.image.data.fill(0);
          if(!separateVariance){
            const hint=hints.get(r);
            hint.separateVariance=true;pool.update([r,n]);
            await check(r,3,[77,40,193,65],'late variance uses accepted opaque pixels');
            hint.separateVariance=false;pool.update([n,r]);
            await check(r,3,expected,'restored folded roughness ignores pending edits');
          }
          n.needsUpdate=true;pool.update([r,n]);
          await check(r,3,[77,40,193,255],'flat normal removes only the variance '+separateVariance);
          const paired=hints.get(r);
          hints.set(r,null);hints.set(n,null);
          n.image.data.set(xy);n.needsUpdate=true;
          n.onUpdate=()=>n.image.data.fill(128);
          pool.update([n,r]);
          await check(r,3,[77,40,193,255],'paused pair stays ordinary '+separateVariance);
          hints.set(n,{kind:'normal'});hints.set(r,paired);
          pool.update([r,n]);
          await check(r,3,expected,'paused normal edit precedes callback pixels '+separateVariance);
        }
        // Above 128² the resident approximation can turn a one-column
        // ridge into a solid final mip. Re-uploading the same bytes must
        // not change that footprint or expose an unrequested edit.
        const side=255,bytes=new Uint8Array(side*side*4);
        for(let i=0;i<side*side;i++)bytes.set([76,i%side===127?255:0,193,255],4*i);
        const line=texture(bytes,side,side);
        const smooth=new T.DataTexture(new Uint8Array(side*side*2).fill(128),side,side,T.RGFormat);
        smooth.needsUpdate=true;line.generateMipmaps=true;line.minFilter=T.LinearMipmapLinearFilter;
        hints.set(smooth,{kind:'normal'});
        hints.set(line,{kind:'toksvig-roughness',normalTexture:smooth});
        pool.prepare([line,smooth]);
        await check(line,7,[76,1,193,255],'thin ridge at 255 square');
        line.needsUpdate=true;pool.update([smooth,line]);
        await check(line,7,[76,1,193,255],'same large roughness upload');
        line.image.data.fill(0);smooth.needsUpdate=true;pool.update([line,smooth]);
        await check(line,7,[76,1,193,255],'same large normal upload');
        line.image.data.set(bytes);
        for(let i=0;i<line.image.data.length;i+=4)line.image.data[i]=109;
        line.needsUpdate=true;pool.update([line,smooth]);
        await check(line,7,[109,1,193,255],'occlusion edit keeps the folded roughness ridge');
        smooth.offset.x=.25;pool.update([line,smooth]);
        for(let i=2;i<line.image.data.length;i+=4)line.image.data[i]=71;
        line.needsUpdate=true;pool.update([smooth,line]);
        line.image.data.fill(0); // No upload request for these pixels.
        for(const batch of [[line,smooth],[smooth,line]]){
          smooth.offset.x=.25;pool.update(batch);
          smooth.offset.x=0;pool.update(batch);
          await check(line,7,[109,1,71,255],'recover ridge and both accepted edits after UV mismatch');
        }
        // The same ridge has different footprints in the GPU-edited red
        // and original green. A callback observes complete ordinary levels
        // while the normal is pending, then both footprints must return.
        line.image.data.set(bytes);
        for(let i=0;i<bytes.length;i+=4)line.image.data[i]=bytes[i+1];
        line.needsUpdate=true;pool.update([line,smooth]);
        await check(line,7,[255,1,193,255],'edited red and original green use distinct footprints');
        line.onUpdate=()=>line.image.data.fill(0);
        line.needsUpdate=smooth.needsUpdate=true;pool.update([line,smooth]);
        line.onUpdate=null;
        await check(line,7,[255,1,193,255],'identical pair after callback restores both footprints');
        line.image.data.fill(255);
        line.needsUpdate=true;pool.update([smooth,line]);
        await check(line,7,[255,255,255,255],'changed large map replaces the old levels');
        const rgbaNormal=texture(new Uint8Array(bytes.length).fill(128),side,side);
        rgbaNormal.generateMipmaps=true;rgbaNormal.minFilter=T.LinearMipmapLinearFilter;
        hints.set(rgbaNormal,{kind:'normal'});
        hints.set(line,{kind:'toksvig-roughness',normalTexture:rgbaNormal,separateVariance:true});
        line.image.data.set(bytes);line.needsUpdate=true;pool.prepare([rgbaNormal,line]);
        for(let i=3;i<bytes.length;i+=4)rgbaNormal.image.data[i]=71;
        rgbaNormal.needsUpdate=true;pool.update([line,rgbaNormal]);
        await check(rgbaNormal,7,[128,128,128,71],'normal alpha edit reaches the final level');
        await check(line,7,[76,1,193,255],'normal alpha edit keeps packed roughness');
        for(let i=2;i<bytes.length;i+=4)line.image.data[i]=103;
        line.needsUpdate=true;pool.update([rgbaNormal,line]);
        await check(line,7,[76,1,103,255],'metalness edit keeps independent roughness');
        const flatBytes=new T.DataTexture(new Uint8Array(31*31*2).fill(128),31,31,T.RGFormat);
        const ridge=texture(Array.from({length:31*31},(_,i)=>[76,i%31===15?255:0,193,255]).flat(),31,31);
        flatBytes.needsUpdate=true;ridge.generateMipmaps=true;ridge.minFilter=T.LinearMipmapLinearFilter;
        hints.set(flatBytes,{kind:'normal'});
        hints.set(ridge,{kind:'toksvig-roughness',normalTexture:flatBytes});
        pool.prepare([flatBytes,ridge]);
        await check(ridge,4,[76,8,193,255],'one rough column in 31');
        ridge.image.data.fill(0);flatBytes.image.data.fill(129);
        flatBytes.needsUpdate=true;pool.update([ridge,flatBytes]);
        await check(ridge,4,[76,8,193,255],'a different flat normal keeps the authored column');
        // The first pair has grooves. All three child means point up,
        // so only the stored variance carries this detail to the last mip.
        const border=decoded(i=>i<2?(i?[95,127,250,255]:[160,128,250,255]):[128,128,255,255],6,1);
        const strip=decoded(()=>[76,40,193,255],6,1);
        hints.set(border,{kind:'normal'});
        hints.set(strip,{kind:'toksvig-roughness',normalTexture:border,separateVariance:true});
        pool.prepare([strip,border]);
        await check(strip,2,[76,40,193,widthAlpha(1/3)],'one third of the stored edge variance');
        // Widen the normal footprint only. Flat normals must not cause
        // the neighboring roughness values to replace the middle stripe.
        const flat=decoded(()=>[128,128,255,255],3,1);
        const center=decoded(i=>i===1?[51,40,72,255]:[251,223,242,255],3,1);
        hints.set(flat,{kind:'normal'});
        hints.set(center,{kind:'toksvig-roughness',normalTexture:flat});
        pool.prepare([flat,center]);
        await check(center,1,[51,40,72,255],'flat normal retains the authored roughness footprint');
        // A decoded image can contribute its resident base even when
        // the application requests no mip storage for the normal itself.
        const imageNormal=decoded(i=>i%2?[95,127,250,255]:[160,128,250,255],4,2);
        imageNormal.generateMipmaps=false;imageNormal.minFilter=T.LinearFilter;
        const imageRough=decoded(()=>[48,40,23,255],4,2);
        hints.set(imageNormal,{kind:'normal'});
        hints.set(imageRough,{kind:'toksvig-roughness',normalTexture:imageNormal});
        const beforePair=pool.diagnostics.mipPasses;
        pool.prepare([imageRough,imageNormal]);await pool.whenIdle();
        if(pool.diagnostics.mipPasses!==beforePair+2)throw Error('Expected two combined roughness and normal passes');
        if(pool.nativeTexture(imageNormal).mipLevelCount!==1)throw Error('unexpected normal mip allocation');
        await check(imageRough,2,[48,93,23,255],'decoded base normal reaches the last roughness level');
        for(let i=0;i<8;i++)imageNormal.image.data.set([128,128,255,255],4*i);
        imageRough.needsUpdate=true;pool.update([imageNormal,imageRough]);
        await check(imageRough,2,[48,93,23,255],'decoded base ignores pending CPU edits');
        imageNormal.needsUpdate=true;pool.update([imageRough,imageNormal]);
        await check(imageRough,2,[48,40,23,255],'decoded base refresh removes variance');
        hints.set(orm,null);pool.update([orm,rg]);
        if(paired.roughnessMode!==0)throw Error('stale independent variance');
        await check(orm,1,[76,40,193,255],'alias restores ordinary alpha');
        rg.flipY=true;rg.needsUpdate=true;
        const mixed=decoded(()=>[48,40,23,255]);
        hints.set(mixed,{kind:'toksvig-roughness',normalTexture:rg});
        pool.prepare([rg,mixed]);
        await check(mixed,1,[48,152,23,255],'decoded roughness with RG8 normals');
        const detail=decoded(i=>i%2?[95,127,250,255]:[160,128,250,255]);
        hints.set(detail,{kind:'normal'});
        hints.set(orm,{kind:'toksvig-roughness',normalTexture:detail});
        pool.prepare([orm,detail]);
        await check(orm,1,[76,40,193,255],'mixed maps with opposite upload orientations');
        orm.flipY=true;orm.needsUpdate=true;pool.prepare([orm,detail]);
        await check(orm,1,[76,93,193,255],'typed packed texture with decoded normal');
        const packed=decoded(()=>[16,40,145,255]);
        hints.set(packed,{kind:'toksvig-roughness',normalTexture:n});
        n.flipY=true;n.image.data.set(detail.image.data);n.needsUpdate=true;
        pool.prepare([packed,n]);
        await check(packed,1,[16,93,145,255],'decoded packed texture with typed normal');
        const striped=texture(Array.from({length:8},(_,i)=>i%4<2?[255,40,0,175]:[0,40,255,100]).flat(),4,2);
        const grooves=texture(Array.from({length:8},(_,i)=>i%2?[95,127,250,255]:[160,128,250,255]).flat(),4,2);
        for(const t of [striped,grooves]){t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;}
        hints.set(grooves,{kind:'normal'});
        hints.set(striped,{kind:'toksvig-roughness',normalTexture:grooves,separateVariance:true});
        pool.prepare([striped,grooves]);
        await check(striped,1,[240,93,15,171],'Kaiser packed edge with grooves');
        for(let i=0;i<8;i++)grooves.image.data.set([128,128,255,255],i*4);
        grooves.needsUpdate=true;pool.update([grooves,striped]);
        await check(striped,1,[240,40,15,171],'normal-only refresh leaves packed edges intact');
        for(let i=0;i<8;i++)striped.image.data.set([17,40,162,201],i*4);
        striped.needsUpdate=true;pool.update([striped,grooves]);
        await check(striped,1,[17,40,162,201],'new packed upload replaces every channel');
        await pool.whenIdle();
      }finally{pool.dispose();}
    }
    // Equivalent source factors must give the same minified highlight.
    // Reuse a live pair across factor edits without re-uploading the normals.
    for(const packed of [true,false]){
      const n=packed?new T.DataTexture(Uint8Array.of(204,128,51,127,204,128,51,127),2,2,T.RGFormat):
        texture([204,128,230,255,51,127,230,255,204,128,230,255,51,127,230,255],2,2);
      const orm=texture([0,64,0,255,0,64,0,255,0,64,0,255,0,64,0,255],2,2);
      for(const t of [n,orm]){
        t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
        t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(256,256);t.needsUpdate=true;
      }
      const lit=new T.Scene(),light=new T.DirectionalLight(0xffffff,6);
      light.position.z=1;light.position.y=0;
      const m=new T.MeshStandardMaterial({color:0x111111,normalMap:n,roughnessMap:orm,metalnessMap:packed?orm:null});
      const other=m.clone(),left=new T.Mesh(mesh.geometry,m),right=new T.Mesh(mesh.geometry,other);
      left.scale.x=right.scale.x=.5;
      left.position.x=-.5;right.position.x=.5;
      lit.add(light,left,right);
      bridge=await createGpuThreeScene(device,lit,{three:T,texture:{visualConditioning:true},
        renderer:{depthFormat:'depth32float',visualQuality:{forwardStudio:true,specularAA:'kaplanyan-hill'}}});
      const sample=async()=>{
        bridge.render(camera,frame);await bridge.whenIdle();
        const bytes=await image();
        return [16,48].map(x=>bytes[(32*64+x)*4]);
      };
      const [reference]=await sample();
      for(let i=1;i<16;i+=4)orm.image.data[i]=255;
      orm.needsUpdate=true;m.roughness=64/255;
      const [scaled,matte]=await sample();
      n.dispose();orm.dispose();
      await bridge.prepare();
      const [restored,restoredMatte]=await sample();
      if(restored!==scaled||restoredMatte!==matte)throw Error('recreated texture pair changed highlights');
      m.normalScale.set(0,0);
      const [flat]=await sample();
      m.normalScale.set(1,-1);
      const [resumed]=await sample();
      if(Math.abs(resumed-scaled)>1)throw Error('normal strength did not restore the paired filter');
      if(reference<=matte || flat<=reference || Math.abs(reference-scaled)>1)
        throw Error('material variance '+JSON.stringify({packed,reference,scaled,matte,flat}));
      const enabled=[];
      const accepted=orm.image.data.slice();
      for(const start of ['disabled','missing','mixed','alias']){
        m.normalScale.set(0,0);other.normalScale.setScalar(start==='mixed'?1:0);
        if(start==='missing')m.normalMap=other.normalMap=null;
        if(start==='alias'){
          other.roughnessMap=orm.clone();
          if(packed)other.metalnessMap=other.roughnessMap;
        }
        n.dispose();orm.dispose();
        orm.image.data.set(accepted);orm.needsUpdate=true;
        await bridge.prepare();
        const [inactive]=await sample();
        if(inactive<=scaled)throw Error('inactive pair changed the source roughness');
        orm.image.data.fill(0); // Later material changes must use the queued bytes.
        m.normalScale.set(1,1);other.normalScale.set(1,1);
        if(start==='missing'){
          m.normalMap=other.normalMap=n;
          await bridge.prepare();
        }
        if(start==='alias'){
          other.roughnessMap=orm;
          if(packed)other.metalnessMap=orm;
          await bridge.prepare();
        }
        const [gloss,dull]=await sample();
        if(Math.abs(gloss-scaled)>1||Math.abs(dull-matte)>1)
          throw Error('late normal activation '+JSON.stringify({start,packed,scaled,gloss,dull,matte}));
        enabled.push(gloss);
      }
      results.push({name:packed?'RG shared variance':'RGB shared variance',reference,scaled,matte,flat,resumed,enabled});
      bridge.dispose();bridge=null;
    }
    // The two halves have perpendicular grooves. A final mip based on
    // filtered directions alone loses their combined spread.
    {
      const side=256,n=new T.DataTexture(new Uint8Array(side*side*2),side,side,T.RGFormat);
      const orm=texture(new Uint8Array(side*side*4),side,side);
      const alongX=[191,128,64,127],alongY=[128,191,127,64],pair=[0,40,0,255,0,40,0,255];
      for(let i=0;i<side*side;i+=2){
        n.image.data.set(i<side*side/2?alongX:alongY,i*2);
        orm.image.data.set(pair,i*4);
      }
      for(const t of [n,orm]){
        t.generateMipmaps=true;t.minFilter=T.LinearMipmapLinearFilter;
        t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(side,side);t.needsUpdate=true;
      }
      const lit=new T.Scene(),light=new T.DirectionalLight(0xffffff,6);
      light.position.set(0,0,1);
      const m=new T.MeshStandardMaterial({color:0x111111,normalMap:n,roughnessMap:orm});
      lit.add(light,new T.Mesh(mesh.geometry,m));
      bridge=await createGpuThreeScene(device,lit,{three:T,texture:{visualConditioning:true},
        renderer:{depthFormat:'depth32float',visualQuality:{forwardStudio:true,specularAA:'kaplanyan-hill'}}});
      const sample=async()=>{
        bridge.render(camera,frame);await bridge.whenIdle();
        return (await image())[(32*64+32)*4];
      };
      const reference=await sample();
      m.normalScale.setScalar(.5);
      const reduced=await sample();
      m.normalScale.setScalar(1);
      const restored=await sample();
      m.normalScale.setScalar(0);
      n.needsUpdate=orm.needsUpdate=true;
      const flat=await sample();
      m.normalScale.setScalar(1);
      n.image.data.fill(128); // This edit becomes visible only on the last frame.
      const resumed=await sample();
      // Red is unused here. Updating it must not replace the exact
      // directional spread in alpha with a coarser normal estimate.
      for(let i=0;i<orm.image.data.length;i+=4)orm.image.data[i]=76;
      orm.needsUpdate=true;
      const redEdit=await sample();
      m.normalScale.setScalar(.5);
      const paused=await sample();
      m.normalScale.setScalar(1);
      const recovered=await sample();
      n.needsUpdate=true;
      const edited=await sample();
      const samples={reference,reduced,restored,flat,resumed,redEdit,paused,recovered,edited};
      if(restored!==reference||resumed!==reference||redEdit!==reference||recovered!==reference||
          Math.min(reduced,flat,paused,edited)<=reference)
        throw Error('large normal activation '+JSON.stringify(samples));
      results.push({name:'large typed pair across normal strength edits',...samples});
      bridge.dispose();bridge=null;
    }
    if(errors.length)throw Error(errors.join('\n'));
    return {status:'passed',execution:'actual WebGPU source texture pixels',results,performanceClaim:false};
  }finally{bridge?.dispose();for(const r of resources)r.destroy();device.removeEventListener('uncapturederror',onError);}
}
