/** r186 WebGLOutput composition over the new backend's ordinary public draws.
 *
 * Keep the source floating-point scene image, half-float effect boundaries and
 * final RawShaderMaterial. No effect is fused and no source renderer is used.
 * Private target resizing retains generations already accepted by the FIFO.
 */
export function createThreeWebGLOutput(T, {type, width, height, antialias, depth, stencil, resize,
  resizeEffects = (_effects, run) => run()}) {
  const toneMappingMap = new Map([
    [T.LinearToneMapping, 'LINEAR_TONE_MAPPING'], [T.ReinhardToneMapping, 'REINHARD_TONE_MAPPING'],
    [T.CineonToneMapping, 'CINEON_TONE_MAPPING'], [T.ACESFilmicToneMapping, 'ACES_FILMIC_TONE_MAPPING'],
    [T.AgXToneMapping, 'AGX_TONE_MAPPING'], [T.NeutralToneMapping, 'NEUTRAL_TONE_MAPPING'],
    [T.CustomToneMapping, 'CUSTOM_TONE_MAPPING'],
  ]);
  const targetScene = new T.WebGLRenderTarget(width, height, {type, depthBuffer: depth, stencilBuffer: stencil,
    samples: antialias ? 4 : 0, storeMultisampledDepthBuffer: false, storeMultisampledStencilBuffer: false,
    resolveDepthBuffer: false, resolveStencilBuffer: false});
  let targetA = null, targetB = null;
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 3, 0, -1, -1, 0, 3, -1, 0], 3));
  geometry.setAttribute('uv', new T.Float32BufferAttribute([0, 2, 0, 0, 2, 0], 2));
  // These are the pinned WebGLOutput shaders. The source program compiler owns
  // chunk expansion, exposure uniforms and ESSL-to-WGSL translation as usual.
  const material = new T.RawShaderMaterial({uniforms: {tDiffuse: {value: null}},
    vertexShader: `
      precision highp float;
      uniform mat4 modelViewMatrix;
      uniform mat4 projectionMatrix;
      attribute vec3 position;
      attribute vec2 uv;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
      }`,
    fragmentShader: `
      precision highp float;
      uniform sampler2D tDiffuse;
      varying vec2 vUv;
      #include <tonemapping_pars_fragment>
      #include <colorspace_pars_fragment>
      void main() {
        gl_FragColor = texture2D( tDiffuse, vUv );
        #ifdef LINEAR_TONE_MAPPING
          gl_FragColor.rgb = LinearToneMapping( gl_FragColor.rgb );
        #elif defined( REINHARD_TONE_MAPPING )
          gl_FragColor.rgb = ReinhardToneMapping( gl_FragColor.rgb );
        #elif defined( CINEON_TONE_MAPPING )
          gl_FragColor.rgb = CineonToneMapping( gl_FragColor.rgb );
        #elif defined( ACES_FILMIC_TONE_MAPPING )
          gl_FragColor.rgb = ACESFilmicToneMapping( gl_FragColor.rgb );
        #elif defined( AGX_TONE_MAPPING )
          gl_FragColor.rgb = AgXToneMapping( gl_FragColor.rgb );
        #elif defined( NEUTRAL_TONE_MAPPING )
          gl_FragColor.rgb = NeutralToneMapping( gl_FragColor.rgb );
        #elif defined( CUSTOM_TONE_MAPPING )
          gl_FragColor.rgb = CustomToneMapping( gl_FragColor.rgb );
        #endif
        #ifdef SRGB_TRANSFER
          gl_FragColor = sRGBTransferOETF( gl_FragColor );
        #endif
      }`,
    depthTest: false, depthWrite: false});
  const mesh = new T.Mesh(geometry, material), camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  let outputColorSpace = null, outputToneMapping = null, compositing = false;
  let savedToneMapping, savedRenderTarget = null, effects = [], hasRenderPass = false;
  return {
    setSize(w, h) {
      resize(targetScene, w, h);
      if (targetA !== null) resize(targetA, w, h);
      if (targetB !== null) resize(targetB, w, h);
      resizeEffects(effects, () => {
        for (let i = 0; i < effects.length; i++) {
          const effect = effects[i];
          if (effect.setSize) effect.setSize(w, h);
        }
      });
    },
    setEffects(value) {
      effects = value;
      hasRenderPass = effects.length > 0 && effects[0].isRenderPass === true;
      const width = targetScene.width, height = targetScene.height;
      if (effects.length > 0 && targetA === null) {
        targetA = new T.WebGLRenderTarget(width, height, {type: T.HalfFloatType, depthBuffer: false, stencilBuffer: false});
        targetB = new T.WebGLRenderTarget(width, height, {type: T.HalfFloatType, depthBuffer: false, stencilBuffer: false});
      }
      resizeEffects(effects, () => {
        for (let i = 0; i < effects.length; i++) {
          const effect = effects[i];
          if (effect.setSize) effect.setSize(width, height);
        }
      });
    },
    hasRenderPass: () => hasRenderPass,
    isCompositing: () => compositing,
    enabled: renderer => !compositing && (renderer.toneMapping !== T.NoToneMapping || effects.length > 0),
    begin(renderer, renderTarget) {
      if (compositing || renderer.toneMapping === T.NoToneMapping && effects.length === 0) return false;
      savedRenderTarget = renderTarget;
      if (renderTarget !== null && (targetScene.width !== renderTarget.width || targetScene.height !== renderTarget.height))
        this.setSize(renderTarget.width, renderTarget.height);
      if (!hasRenderPass) renderer.setRenderTarget(targetScene);
      savedToneMapping = renderer.toneMapping;
      renderer.toneMapping = T.NoToneMapping;
      return true;
    },
    end(renderer, deltaTime) {
      renderer.toneMapping = savedToneMapping;
      compositing = true;
      let readBuffer = targetScene, writeBuffer = targetA;
      for (let i = 0; i < effects.length; i++) {
        const effect = effects[i];
        if (effect.enabled === false) continue;
        effect.render(renderer, writeBuffer, readBuffer, deltaTime);
        if (effect.needsSwap !== false) {
          readBuffer = writeBuffer;
          writeBuffer = writeBuffer === targetA ? targetB : targetA;
        }
      }
      if (outputColorSpace !== renderer.outputColorSpace || outputToneMapping !== renderer.toneMapping) {
        outputColorSpace = renderer.outputColorSpace; outputToneMapping = renderer.toneMapping;
        material.defines = {};
        if (T.ColorManagement.getTransfer(outputColorSpace) === T.SRGBTransfer) material.defines.SRGB_TRANSFER = '';
        const toneMapping = toneMappingMap.get(outputToneMapping);
        if (toneMapping) material.defines[toneMapping] = '';
        material.needsUpdate = true;
      }
      material.uniforms.tDiffuse.value = readBuffer.texture;
      renderer.setRenderTarget(savedRenderTarget);
      renderer.render(mesh, camera);
      savedRenderTarget = null; compositing = false;
    },
    dispose() {
      targetScene.dispose(); targetA?.dispose(); targetB?.dispose();
      geometry.dispose(); material.dispose();
    },
  };
}
