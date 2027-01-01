/** Captured source WebGL shadow inputs for camera-mutating postprocessing.
 * The existing program shadow owner still allocates maps and emits every draw.
 * These private views retain only admitted source values while preparation waits;
 * they never install a queued pose on an application-owned object. */
import {captureThreeCamera, threePassPerspective} from './three_pass_snapshot.mjs';

export function createThreePassShadows(T) {
  let views = new WeakMap(), lights = new WeakMap();
  const fail = message => { throw Object.assign(new Error(`F3D_RENDERER_UNSUPPORTED: ${message}`), {code: 'F3D_RENDERER_UNSUPPORTED'}); };
  const data = (object, key) => {
    for (let current = object; current; current = Object.getPrototypeOf(current)) {
      const descriptor = Object.getOwnPropertyDescriptor(current, key);
      if (descriptor) return Object.hasOwn(descriptor, 'value') ? descriptor.value : undefined;
    }
  };
  const plain = object => object && Object.values(Object.getOwnPropertyDescriptors(object)).every(d => Object.hasOwn(d, 'value'));
  const lightTypes = [T.AmbientLight, T.HemisphereLight, T.DirectionalLight, T.SpotLight, T.PointLight, T.RectAreaLight, T.LightProbe];
  const pointLookTarget = new T.Vector3(), pointProjection = new T.Matrix4();
  const cameraFields = ['near', 'far', 'zoom', 'left', 'right', 'top', 'bottom', 'fov', 'aspect', 'focus', 'filmGauge', 'filmOffset',
    'coordinateSystem', '_reversedDepth'];
  const lightFields = ['intensity', 'distance', 'angle', 'penumbra', 'decay', 'width', 'height', 'castShadow'];
  const shadowFields = ['bias', 'normalBias', 'radius', 'blurSamples', 'intensity', 'focus', 'aspect', 'mapType'];
  const textureFields = ['map', 'alphaMap', 'displacementMap'];
  const own = (view, fields) => Object.defineProperties(view, Object.fromEntries(Object.entries(fields)
    .map(([key, value]) => [key, {value, writable: true, configurable: true, enumerable: true}])));
  function lightView(source) {
    let owners = lights.get(source);
    if (!owners) lights.set(source, owners = new WeakMap());
    const hasShadow = source.isDirectionalLight || source.isSpotLight || source.isPointLight || source.isSunLight;
    const owner = hasShadow ? source.shadow : source;
    let view = owners.get(owner);
    if (!view) {
      view = own(Object.create(source), {matrixWorld: new T.Matrix4(), color: new T.Color(),
        groundColor: new T.Color(), layers: new T.Layers(), target: {matrixWorld: new T.Matrix4()}, children: [],
        traverse: T.Object3D.prototype.traverse});
      if (source.isLightProbe) own(view, {sh: new T.SphericalHarmonics3()});
      if (hasShadow) {
        // Retain the accepted shadow methods without constructing another
        // public light, target and camera (each consumes IDs and randomness).
        const shadow = source.isSunLight ? own(Object.create(owner), {matrix: new T.Matrix4(), mapSize: new T.Vector2()})
          : own(Object.create(owner), {matrix: new T.Matrix4(), mapSize: new T.Vector2(),
            _frustum: new T.Frustum(), _frameExtents: new T.Vector2(1, 1), _viewportCount: 1,
            _viewports: [new T.Vector4(0, 0, 1, 1)]});
        // The source's public map remains the resource/disposal identity. Unlike
        // value inputs it is output state, so a later queued packet must not
        // reset a map allocated by its predecessor back to the accepted null.
        for (const key of ['map', 'mapPass'])
          Object.defineProperty(shadow, key, {get: () => owner[key], set: value => { owner[key] = value; }, configurable: true});
        own(view, {shadow});
      }
      owners.set(owner, view);
    }
    return view;
  }
  function objectView(source) {
    let view = views.get(source);
    if (!view) {
      view = own(Object.create(source), {children: [], layers: new T.Layers(), matrixWorld: new T.Matrix4(),
        modelViewMatrix: new T.Matrix4(), normalMatrix: new T.Matrix3(),
        traverse: T.Object3D.prototype.traverse,
        onBeforeShadow: T.Object3D.prototype.onBeforeShadow, onAfterShadow: T.Object3D.prototype.onAfterShadow,
        customDepthMaterial: undefined, customDistanceMaterial: undefined});
      views.set(source, view);
    }
    return view;
  }
  let unverifiedPoints = false;
  function checkPointHistory() {
    if (unverifiedPoints) fail('A previous point draw has no one-pixel size proof for captured shadows');
  }
  function unitPointMaterials(frame, camera, pixelRatio) {
    for (const [object, selected] of frame.objects) {
      if (!object.isPoints) continue;
      for (const source of Array.isArray(selected) ? selected : [selected]) {
        const material = frame.overrideMaterial && source?.allowOverride ? frame.overrideMaterial : source;
        const size = data(material, 'size');
        if (!material || Object.getPrototypeOf(material) !== T.PointsMaterial.prototype ||
            typeof size !== 'number' || typeof pixelRatio !== 'number' || size * pixelRatio !== 1 ||
            data(material, 'sizeAttenuation') !== false && data(camera, 'isOrthographicCamera') !== true)
          return false;
      }
    }
    return true;
  }
  function inspect(root, frame, settings, {maxValues = 1048576, clipping = false, maxTextureSize = 8192, reversedDepth = false,
    camera: colorCamera, pixelRatio = 1, projection = null, sharedWebGLMaps = false, programFrame = null} = {}) {
    if (!settings.enabled) return null;
    if (![T.BasicShadowMap, T.PCFShadowMap, T.VSMShadowMap].includes(settings.type) || clipping && !projection)
      fail('Captured pass shadows require Basic/PCF/VSM maps and WebGL projection for clipping');
    const acceptedControls = {enabled: true, type: settings.type, autoUpdate: settings.autoUpdate, needsUpdate: settings.needsUpdate};
    const controls = {...acceptedControls, projectedShadows: projection !== null};
    const rendersShadows = !(controls.autoUpdate === false && controls.needsUpdate === false);
    const nodes = [], lightSources = [], casters = new Set(), stack = [root], shadowMaterials = new Map(), materialTextures = new Set();
    let hasPoints = false, pointShadows = false, depthVariants;
    while (stack.length) {
      const source = stack.pop(); nodes.push(source);
      if (!plain(source) || data(source, 'traverse') !== T.Object3D.prototype.traverse)
        fail('Captured pass shadows require ordinary object data and traversal');
      if (source.isLOD && !frame.lods?.has(source)) fail('Captured pass shadows require an admitted LOD selection');
      for (let i = source.children.length - 1; i >= 0; i--) stack.push(source.children[i]);
      if (source.isLight) {
        if (projection && source.isSunLight && source.castShadow) {
          const shadow = source.shadow;
          if (!(source instanceof T.Light) || !(shadow instanceof T.LightShadow) || !shadow.isSunLightShadow ||
              !plain(shadow) || shadow._viewportCount !== 2 || shadow._frameExtents?.x !== 2 || shadow._frameExtents.y !== 1 ||
              ![shadow.mapSize.x, shadow.mapSize.y].every(v => Number.isSafeInteger(v) && v > 0) ||
              shadow._cameras?.length !== 2 || !shadow._cameras.every(c => c instanceof T.OrthographicCamera) ||
              ['updateMatrices', 'getCamera', 'getFrustum', 'getMatrix'].some(key => Object.hasOwn(shadow, key)) ||
              shadow.mapSize.x * 2 > maxTextureSize || shadow.mapSize.y > maxTextureSize)
            fail('SunLight capture requires the original two-cascade atlas');
          lightSources.push(source);
          continue;
        }
        if (!lightTypes.some(Type => Type && Object.getPrototypeOf(source) === Type.prototype) || source.map)
          fail('Captured pass shadows require ordinary lights without projected textures');
        lightSources.push(source);
        if (source.castShadow) {
          if (!source.isDirectionalLight && !source.isSpotLight && !source.isPointLight)
            fail('Captured pass shadows support directional, spot and point lights');
          const shadow = source.shadow;
          // The pinned public module does not export SpotLightShadow. Its
          // direct LightShadow subclass overrides only updateMatrices here.
          const prototype = T.LightShadow.prototype;
          const spot = source.isSpotLight && shadow && Object.getPrototypeOf(shadow);
          const camera = data(shadow, 'camera'), Camera = source.isDirectionalLight ? T.OrthographicCamera : T.PerspectiveCamera;
          if (!plain(shadow) || !(shadow instanceof T.LightShadow) ||
              (source.isSpotLight ? !shadow.isSpotLightShadow || Object.getPrototypeOf(spot) !== prototype ||
                !Object.hasOwn(spot, 'updateMatrices') || typeof data(spot, 'updateMatrices') !== 'function' || Object.hasOwn(shadow, 'updateMatrices')
                : !(source.isPointLight ? shadow.isPointLightShadow : shadow.isDirectionalLightShadow) || data(shadow, 'updateMatrices') !== prototype.updateMatrices) ||
              ['_updateMatrix', 'getCamera', 'getFrustum', 'getViewport', 'getViewportCount', 'getFrameExtents'].some(key => data(shadow, key) !== data(prototype, key)) ||
              !(camera instanceof Camera) || !plain(camera) || camera.parent !== null || camera.children.length ||
              camera.updateProjectionMatrix !== Camera.prototype.updateProjectionMatrix ||
              camera.updateMatrixWorld !== T.Camera.prototype.updateMatrixWorld || camera.lookAt !== T.Object3D.prototype.lookAt ||
              camera.updateWorldMatrix !== T.Camera.prototype.updateWorldMatrix || camera.updateMatrix !== T.Object3D.prototype.updateMatrix ||
              camera.matrixAutoUpdate !== true || camera.matrixWorldAutoUpdate !== true || camera.view !== null && !plain(camera.view) ||
              !plain(shadow.mapSize) || !plain(shadow._frameExtents) || !plain(shadow._viewports[0]) ||
              shadow._viewportCount !== 1 || shadow._frameExtents.x !== 1 || shadow._frameExtents.y !== 1 ||
              shadow._viewports.length !== 1 || ['x', 'y', 'z', 'w'].some((key, i) => data(shadow._viewports[0], key) !== [0, 0, 1, 1][i]) ||
              !source.isPointLight && (!(source.target instanceof T.Object3D) || !plain(source.target)))
            fail('Captured pass shadows require ordinary shadow cameras and viewports');
          if (![shadow.mapSize.x, shadow.mapSize.y].every(v => Number.isSafeInteger(v) && v > 0))
            fail('Captured pass shadow maps require positive integer dimensions');
          // r186's point-VSM skip depends on the owner's previous map type.
          // A pre-existing point map may instead be disposed or rendered again;
          // that history is outside this capture's cold unsupported-light case.
          if (source.isPointLight && settings.type === T.VSMShadowMap && shadow.map !== null)
            fail('Captured VSM point lights require an unallocated shadow map');
        }
      }
      // VSM records receivers as depth occluders too. Their geometry and
      // original material need the same capture as explicit shadow casters.
      // WebGLShadowMap ignores sprites and non-renderable hierarchy nodes even
      // if their public castShadow/receiveShadow flags are set.
      if (source.isPoints) hasPoints = true;
      if (!(source.isMesh || source.isLine || source.isPoints) ||
          !(source.castShadow || source.receiveShadow && settings.type === T.VSMShadowMap)) continue;
      if (!frame.objects.has(source) || source.isBatchedMesh ||
          source.isInstancedMesh && !frame.instances.has(source) ||
          !frame.allowDeformations && (source.isSkinnedMesh || source.morphTexture != null ||
            Object.values(source.geometry?.morphAttributes ?? {}).some(values => values.length)) ||
          source.customDepthMaterial !== undefined || source.customDistanceMaterial !== undefined ||
          source.onBeforeShadow !== T.Object3D.prototype.onBeforeShadow || source.onAfterShadow !== T.Object3D.prototype.onAfterShadow)
        fail('Captured pass shadows require admitted geometry and deformation without shadow hooks');
      casters.add(source);
      if (source.isPoints) pointShadows = true;
      const selected = frame.objects.get(source), materials = Array.isArray(selected) ? selected : [selected];
      for (const material of materials) if (material && !shadowMaterials.has(material)) {
        // Projection already admitted this exact material and its source
        // accessors. MeshPhysicalMaterial has an own reflectivity accessor
        // which the shadow depth/distance program never reads.
        if (!frame.materials.has(material) || !projection && material.clippingPlanes?.length ||
            data(material, 'addEventListener') !== T.EventDispatcher.prototype.addEventListener ||
            data(material, 'removeEventListener') !== T.EventDispatcher.prototype.removeEventListener)
          fail('Captured pass shadows require ordinary caster materials and WebGL projection for clipping');
        // Ordinary cutouts use the same versioned maps and UV transforms
        // in color and depth. Required postprocessing retains its own leases.
        if (projection) {
          const alpha = material.alphaTest > 0 || material.alphaToCoverage;
          if (material.displacementMap || !sharedWebGLMaps && (material.alphaMap || alpha && material.map))
            fail('Sampled shadow materials require shared WebGL uploads');
          if (material.alphaToCoverage || alpha && (material.alphaMap || material.map) ||
              clipping?.localClippingEnabled && material.clipShadows && material.clippingPlanes?.length)
            (depthVariants ??= new Set()).add(material);
        }
        for (const key of textureFields) {
          const texture = material[key];
          if (texture == null) continue;
          if (!(texture instanceof T.Texture) || !plain(texture) || texture.onUpdate !== null ||
              data(texture, 'updateMatrix') !== T.Texture.prototype.updateMatrix ||
              !['offset', 'repeat', 'center'].every(key => Object.getPrototypeOf(texture[key] ?? {}) === T.Vector2.prototype && plain(texture[key])) ||
              Object.getPrototypeOf(texture.matrix ?? {}) !== T.Matrix3.prototype || !plain(texture.matrix) || !plain(texture.matrix.elements) ||
              data(texture.matrix, 'setUvTransform') !== T.Matrix3.prototype.setUvTransform)
            fail('Captured shadow maps require ordinary texture data and UV transforms without upload callbacks');
          materialTextures.add(texture);
        }
        // The depth owner reads these controls from the ORIGINAL selected
        // material, even when a source pass temporarily installs an override.
        shadowMaterials.set(material, own(Object.create(material), {...Object.fromEntries(
          ['visible', 'wireframe', 'side', 'shadowSide', 'alphaMap', 'alphaTest', 'map', 'clipShadows',
            'clipIntersection', 'displacementMap', 'displacementScale', 'displacementBias',
            'wireframeLinewidth', 'linewidth', 'alphaToCoverage'].map(key => [key, material[key]])),
          clippingPlanes: frame.materials.get(material).clippingPlanes,
          // Depth variants keep the original material's disposal identity even
          // though their selected map/value inputs belong to this request.
          addEventListener: (type, listener) => T.EventDispatcher.prototype.addEventListener.call(material, type, listener),
          removeEventListener: (type, listener) => T.EventDispatcher.prototype.removeEventListener.call(material, type, listener)}));
      }
    }
    // Use the checked traversal above, including lights mounted on a
    // moving group. An enabled renderer need not have a casting light.
    let webglClipping;
    if (projection) {
      const casting = lightSources.filter(light => {
        if (!light.castShadow || !light.layers.test(colorCamera.layers)) return false;
        for (let node = light; node; node = node.parent) {
          if (!node.visible) return false;
          if (node === root) break;
        }
        return true;
      });
      if (!casting.length) return null;
      if (casting.length === 1 && !casting[0].isPointLight && !casting[0].isSunLight && settings.type !== T.VSMShadowMap) {
        // The fixed renderer owns ordinary single maps and Studio contact
        // shadows. A ShaderLib-only lit draw, however, would already force
        // the program shadow route in the color scan. Select it up front.
        const light = casting[0], {shadow} = light;
        if (!sharedWebGLMaps || projection.fixedPublications.has(shadow)) return null;
        if (shadow.map) {
          if (!projection.binding(shadow.map.depthTexture) &&
              projection.pendingTargets.get(lightView(light).shadow)?.map !== shadow.map) return null;
        } else {
          if (!rendersShadows || shadow.autoUpdate === false && shadow.needsUpdate === false) return null;
          const fog = root.fog && programFrame?.outputColorSpace === T.SRGBColorSpace;
          const program = programFrame && (programFrame.reversedDepthBuffer || programFrame.logarithmicDepthBuffer ||
            programFrame.toneMapping !== T.NoToneMapping);
          if (!program && ![...frame.materials.values()].some(m => m.isShadowMaterial ||
              (m.isMeshStandardMaterial || m.isMeshPhongMaterial || m.isMeshLambertMaterial) &&
              (fog && m.fog || m.bumpMap || m.lightMap || m.envMap))) return null;
        }
      }
      // Replacing a live target can invoke disposal listeners. Leave those
      // effects and the point-VSM warning on the live path.
      if (casting.some(light => settings.type === T.VSMShadowMap && light.isPointLight ||
          light.shadow.map && projection.publicType !== settings.type)) return null;
      if (rendersShadows && projection.publicType !== settings.type) {
        // r186 invalidates every material in traversal order before allocating
        // maps. A custom setter can change that traversal or the next light.
        for (const material of frame.materials.keys()) {
          const version = Object.getOwnPropertyDescriptor(material, 'version');
          if (!version?.writable || typeof version.value !== 'number') return null;
          for (let p = material; p !== T.Material.prototype; p = Object.getPrototypeOf(p))
            if (!p || Object.hasOwn(p, 'needsUpdate')) return null;
        }
        for (const selected of frame.objects.values())
          if (Array.isArray(selected) && selected.some(m => !m)) return null;
      }
      if (settings.type === T.VSMShadowMap && casting.some(({shadow: s}) => s.mapPass &&
          (s.mapPass.width !== s.map?.width || s.mapPass.height !== s.map?.height))) return null;
      // Use the material's existing local plane copies. Only the renderer's
      // global list needs a second owner. Both lists must be ordinary data.
      const planes = [];
      const checkPlanes = (list, copy = false) => {
        if (!Array.isArray(list) || Object.getPrototypeOf(list) !== Array.prototype || list.length > maxValues / 4)
          fail('Captured WebGL shadows require a bounded list of planes');
        for (let i = 0; i < list.length; i++) {
          const p = data(list, i);
          if (!p || Object.getPrototypeOf(p) !== T.Plane.prototype || !plain(p) ||
              !p.normal || Object.getPrototypeOf(p.normal) !== T.Vector3.prototype || !plain(p.normal))
            fail('Captured WebGL shadows require ordinary clipping planes');
          if (copy) planes.push(new T.Plane().copy(p));
        }
      };
      if (typeof clipping?.localClippingEnabled !== 'boolean') fail('Expected a WebGL clipping flag');
      checkPlanes(clipping.planes, true);
      for (const [source, view] of frame.materials) if (view.clippingPlanes != null) {
        if (source === view) fail('Local clipping requires captured material values');
        checkPlanes(view.clippingPlanes);
      }
      webglClipping = {planes, localClippingEnabled: clipping.localClippingEnabled};
    }
    const textureSources = new Map();
    for (const texture of materialTextures) {
      const previous = textureSources.get(texture.source);
      if (previous && previous !== texture) fail('Captured shadow Source aliases require per-draw ordered texture histories');
      textureSources.set(texture.source, texture);
    }
    // The stock depth and distance shaders omit gl_PointSize. Chrome on
    // Metal reads one pixel, but SwiftShader can carry the previous color
    // draw's size into the next sample. Check non-casters in the scene too.
    const unitPoints = hasPoints && unitPointMaterials(frame, colorCamera, pixelRatio);
    if (pointShadows) {
      checkPointHistory();
      if (!unitPoints) fail('Captured point shadows require one-pixel point materials throughout the pass');
    }
    // A sibling color sampler can advance the same Source with a different
    // Texture.version gate. This bounded snapshot cannot reorder those gates.
    for (const material of frame.materials.keys()) for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(material))) {
      const texture = descriptor.value;
      if (texture instanceof T.Texture && textureSources.has(texture.source) && textureSources.get(texture.source) !== texture)
        fail('Captured shadow Source aliases require per-draw ordered texture histories');
    }
    const values = nodes.length * 28 + lightSources.length * 240 + shadowMaterials.size * 18 + materialTextures.size * 32 +
      (webglClipping?.planes.length ?? 0) * 4;
    if (values > maxValues) fail('Pending pass shadow snapshot capacity exceeded');
    let projectedLights;
    return {values, casters,
      selectCasters(visibility, layers, camera) {
        // Frozen maps do not read off-camera caster geometry. Use the same
        // accepted visibility/LOD and light layers as the color projection.
        const updates = source => visibility.get(source) &&
          (layers.get(source) & camera.layers.mask) !== 0 && source.castShadow &&
          !(source.isPointLight && controls.type === T.VSMShadowMap) &&
          !(source.shadow.autoUpdate === false && source.shadow.needsUpdate === false);
        if (!rendersShadows) return null;
        if (!projection) return lightSources.some(updates) ? casters : null;
        projectedLights = lightSources.filter(updates);
        return projectedLights.length ? casters : null;
      },
      reserveTargets() {
        // The first map precedes caster palettes. Later maps follow the
        // first light's material clones and must wait until that projection.
        const first = projectedLights?.[0];
        if (first) projection.reserveTarget(first, lightView(first).shadow, controls.type);
      },
      capture(instanceFrame, camera, {captureTexture = null} = {}) {
      const objects = new Map(), lightPackets = [], nodePackets = [], visibility = new Map();
      for (const source of nodes) {
        const view = source.isLight ? lightView(source) : objectView(source);
        objects.set(source, view);
        const visible = instanceFrame?.visibility.get(source) ??
          ((visibility.get(source.parent) ?? true) && !frame.excludedObjects?.has(source) && source.visible);
        visibility.set(source, visible);
        nodePackets.push({source, view, visible, mask: source.layers.mask, children: source.children.slice(),
          mesh: source.isMesh === true, line: source.isLine === true, points: source.isPoints === true,
          lineLoop: source.isLineLoop === true, lineSegments: source.isLineSegments === true,
          instanced: source.isInstancedMesh === true, skinned: source.isSkinnedMesh === true,
          matrixWorld: new T.Matrix4().copy(source.matrixWorld), castShadow: source.castShadow, receiveShadow: source.receiveShadow,
          frustumCulled: source.frustumCulled,
          material: Array.isArray(frame.objects.get(source)) ? frame.objects.get(source).map(m => shadowMaterials.get(m) ?? m)
            : shadowMaterials.get(frame.objects.get(source)) ?? frame.objects.get(source)});
      }
      for (const source of lightSources) {
        const packet = {source, view: objects.get(source), color: new T.Color().copy(source.color),
          sh: source.isLightProbe && new T.SphericalHarmonics3().copy(source.sh),
          groundColor: source.groundColor && new T.Color().copy(source.groundColor),
          fields: Object.fromEntries(lightFields.map(key => [key, source[key]])),
          target: source.target && new T.Matrix4().copy(source.target.matrixWorld)};
        if (source.castShadow) {
          const shadow = source.shadow, sourceCamera = shadow.camera;
          // Cube faces call lookAt during submission. Use the mutable
          // private perspective camera without allocating application IDs.
          const camera = source.isPointLight ? threePassPerspective(T) : projection ? captureThreeCamera(T, sourceCamera) :
            source.isDirectionalLight ? new T.OrthographicCamera() : new T.PerspectiveCamera();
          if (!projection || source.isPointLight) {
            for (const key of cameraFields) if (sourceCamera[key] !== undefined) camera[key] = sourceCamera[key];
            camera.view = sourceCamera.view && {...sourceCamera.view};
            if (sourceCamera.pivot) camera.pivot = new T.Vector3().copy(sourceCamera.pivot);
            camera.up.copy(sourceCamera.up); camera.scale.copy(sourceCamera.scale);
            camera.position.copy(sourceCamera.position); camera.quaternion.copy(sourceCamera.quaternion);
            camera.matrix.copy(sourceCamera.matrix); camera.matrixWorld.copy(sourceCamera.matrixWorld);
            camera.matrixWorldInverse.copy(sourceCamera.matrixWorldInverse);
            camera.projectionMatrix.copy(sourceCamera.projectionMatrix);
            camera.projectionMatrixInverse.copy(sourceCamera.projectionMatrixInverse);
          }
          const update = rendersShadows && !(shadow.autoUpdate === false && shadow.needsUpdate === false);
          packet.shadow = {camera, update, autoUpdate: shadow.autoUpdate, needsUpdate: shadow.needsUpdate,
            matrix: new T.Matrix4().copy(shadow.matrix),
            mapSize: update ? new T.Vector2(Math.min(maxTextureSize, shadow.mapSize.x), Math.min(maxTextureSize, shadow.mapSize.y))
              : new T.Vector2().copy(shadow.mapSize),
            updateMatrices: shadow.updateMatrices,
            fields: Object.fromEntries(shadowFields.map(key => [key, shadow[key]]))};
        }
        lightPackets.push(packet);
      }
      const selectedLights = lightPackets.filter(packet => visibility.get(packet.source) && (packet.source.layers.mask & camera.layers.mask) !== 0);
      // A color-culled caster can still sample a cutout. Preflight its
      // image, then select only the variants seen by a real shadow face.
      let cutoutMaps;
      if (depthVariants && instanceFrame?.primitives && projectedLights?.length) {
        cutoutMaps = new Set();
        for (const source of depthVariants) {
          const view = shadowMaterials.get(source);
          if (!view.visible) continue;
          view.visible = false;
          if (view.map) cutoutMaps.add(view.map);
          if (view.alphaMap) cutoutMaps.add(view.alphaMap);
        }
      }
      const sampled = new Set(), inputs = new Map();
      // Match the program owner's caster scan, including off-camera casters
      // and VSM receivers. Hidden/unselected materials must not establish an
      // upload version merely because their maps appear in the scene graph.
      if (!projection && selectedLights.some(packet => packet.shadow?.update && !(packet.source.isPointLight && controls.type === T.VSMShadowMap)))
        for (const packet of nodePackets) if (casters.has(packet.source) && packet.visible && (packet.mask & camera.layers.mask) !== 0) {
          const geometry = instanceFrame?.geometries.get(packet.source) ?? packet.source.geometry;
          const materials = Array.isArray(packet.material) ? geometry.groups.map(group => packet.material[group.materialIndex]) : [packet.material];
          for (const material of materials) if (material?.visible)
            for (const key of textureFields) if (material[key]) sampled.add(material[key]);
        }
      if (sampled.size && typeof captureTexture !== 'function') fail('Captured shadow maps require the shared sampled-texture owner');
      try {
        for (const texture of sampled) {
          const input = captureTexture(texture); inputs.set(texture, input);
          // The sampled owner freezes pixels, sampler state and version gates;
          // texture transforms are shader values, captured independently here.
          const captured = input.texture;
          for (const key of ['offset', 'repeat', 'center']) own(captured, {[key]: new T.Vector2().copy(texture[key])});
          own(captured, {matrix: new T.Matrix3().copy(texture.matrix), channel: texture.channel,
            rotation: texture.rotation, matrixAutoUpdate: texture.matrixAutoUpdate});
          if (captured.matrixAutoUpdate) T.Texture.prototype.updateMatrix.call(captured);
        }
        for (const material of shadowMaterials.values()) for (const key of textureFields)
          if (inputs.has(material[key])) material[key] = inputs.get(material[key]).texture;
      } catch (error) { for (const input of inputs.values()) input.release(); throw error; }
      let published = false, released = false;
      return {root: objects.get(root), objects, values, settings: controls, camera, unitPoints, cutoutMaps, webglClipping,
        checkPointHistory: pointShadows ? checkPointHistory : null,
        lights: () => selectedLights.map(packet => packet.view),
        preparation() {
          const pending = [...inputs.values()].map(input => input.owner.preparation([input.lease])).filter(Boolean);
          if (!pending.length) return null;
          const ready = Promise.all(pending).then(() => {});
          // The synchronous submit check only asks whether preparation is
          // needed; the FIFO awaits and reports this same decode failure.
          ready.catch(() => {}); return ready;
        },
        release() { if (!released) { released = true; for (const input of inputs.values()) input.release(); } },
        install() {
          if (released) fail('Captured pass shadows were released before submission');
          // A preparation retry must replay the accepted request even if an
          // earlier submit attempt consumed the private one-shot flag.
          Object.assign(controls, acceptedControls);
          for (const packet of nodePackets) {
            const view = packet.view, geometry = instanceFrame?.objects.get(packet.source);
            view.visible = packet.visible; view.layers.mask = packet.mask; view.children = packet.children.map(child => objects.get(child));
            view.matrixWorld.copy(packet.matrixWorld); view.castShadow = packet.castShadow; view.receiveShadow = packet.receiveShadow;
            view.frustumCulled = packet.frustumCulled; view.isMesh = packet.mesh;
            view.isLine = packet.line; view.isPoints = packet.points;
            view.isLineLoop = packet.lineLoop; view.isLineSegments = packet.lineSegments;
            if (packet.mesh || packet.line || packet.points) {
              view.geometry = geometry?.geometry ?? packet.source.geometry; view.material = packet.material;
              // The geometry view deliberately shares upload identity. Its
              // source bounding sphere can still change while queued; use the
              // object's separately captured sphere for shadow-frustum tests.
              view.boundingSphere = geometry?.boundingSphere;
              view.isInstancedMesh = packet.instanced; view.isSkinnedMesh = packet.skinned;
              view.morphTargetInfluences = geometry?.morphTargetInfluences;
              if (packet.instanced) {
                // The color packet installs first. Share its private attribute
                // identities and accepted upload generations with the depth
                // program; rereading the public instance streams here would
                // render a newer pose in an earlier queued shadow pass.
                view.count = geometry.count;
                view.instanceMatrix = geometry.instanceMatrix;
                view.instanceColor = geometry.instanceColor;
                view.morphTexture = geometry.morphTexture;
              }
              if (packet.skinned) {
                // Share the color view's private skeleton identity so the
                // ordinary source owner updates its accepted palette once per
                // frame, including a caster absent from the color frustum.
                view.skeleton = geometry.skeleton; view.bindMode = geometry.bindMode;
                view.bindMatrix = geometry.bindMatrix; view.bindMatrixInverse = geometry.bindMatrixInverse;
              }
            }
          }
          for (const packet of lightPackets) {
            Object.assign(packet.view, packet.fields); packet.view.color.copy(packet.color);
            if (packet.sh) packet.view.sh.copy(packet.sh);
            if (packet.groundColor) packet.view.groundColor.copy(packet.groundColor);
            if (packet.target) packet.view.target.matrixWorld.copy(packet.target);
            if (packet.shadow) {
              Object.assign(packet.view.shadow, packet.shadow.fields, {camera: packet.shadow.camera,
                autoUpdate: packet.shadow.autoUpdate, needsUpdate: packet.shadow.needsUpdate});
              packet.view.shadow.matrix.copy(packet.shadow.matrix);
              packet.view.shadow.mapSize.copy(packet.shadow.mapSize);
              if (packet.shadow.frustum) packet.view.shadow._frustum.copy(packet.shadow.frustum);
              if (packet.shadow.cascades) Object.assign(packet.view.shadow, packet.shadow.cascades);
            }
          }
        },
        publish(projectTarget, projectGeometry) {
          if (published) return;
          for (const [source, input] of inputs) if (input.texture.matrixAutoUpdate)
            T.Matrix3.prototype.copy.call(source.matrix, input.texture.matrix);
          // Publish the source's camera/matrix and update-flag effects only
          // after the request is accepted. Execution uses private cameras and
          // never overwrites a subsequent application's light/camera edit.
          if (projection && rendersShadows && selectedLights.some(packet => packet.shadow))
            projection.publishType(root, controls.type, frame.materials);
          for (const packet of selectedLights) if (packet.shadow?.update) {
            const shadow = packet.source.shadow;
            shadow.mapSize.copy(packet.shadow.mapSize);
            shadow.camera._reversedDepth = reversedDepth;
            // The pinned owner warns and skips a point light with no VSM map.
            // It does not advance its camera, matrix or needsUpdate flag.
            if (packet.source.isPointLight && controls.type === T.VSMShadowMap && shadow.map === null) continue;
            if (shadow.map === null) shadow.camera.updateProjectionMatrix();
            if (projection) {
              if (packet.source !== projectedLights[0]) projection.reserveTarget(packet.source, packet.view.shadow, controls.type);
              projection.publishTarget(packet.source, packet.view.shadow, reversedDepth);
              if (shadow.map) projectTarget?.(shadow.map);
            }
            const selectVariant = cutoutMaps && (material => {
              if (!depthVariants.has(material)) return;
              const view = shadowMaterials.get(material);
              view.visible = true;
              cutoutMaps.delete(view.alphaMap);
              cutoutMaps.delete(view.map);
              projection.depthVariant(material, packet.source.isPointLight, view);
            });
            if (projection && packet.source.isPointLight) {
              for (let face = 0; face < 6; face++) {
                projection.projectPointFace(packet.source, face);
                instanceFrame.countShadow(shadow._frustum, selectVariant);
              }
            } else if (packet.source.isPointLight) {
              // r186 WebGLShadowMap updates point cameras itself for six cube
              // faces; LightShadow.updateMatrices expects a directional target.
              // With ordinary data/cameras and no hooks, only the final (-Z)
              // face's public state is observable when the source render ends.
              const camera = shadow.camera, far = packet.source.distance || camera.far;
              if (far !== camera.far) { camera.far = far; camera.updateProjectionMatrix(); }
              camera.position.setFromMatrixPosition(packet.source.matrixWorld);
              pointLookTarget.copy(camera.position); pointLookTarget.z -= 1;
              camera.up.set(0, -1, 0); camera.lookAt(pointLookTarget); camera.updateMatrixWorld();
              shadow.matrix.makeTranslation(-camera.position.x, -camera.position.y, -camera.position.z);
              pointProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
              shadow._frustum.setFromProjectionMatrix(pointProjection, camera.coordinateSystem, camera.reversedDepth);
            } else {
              packet.shadow.updateMatrices.call(shadow, packet.source, camera);
              if (projection && !packet.source.isSunLight) {
                // The public target can move again before submission. Keep
                // exactly the camera that classified this frame's casters.
                packet.shadow.camera = captureThreeCamera(T, shadow.camera);
                packet.shadow.matrix.copy(shadow.matrix);
                packet.shadow.frustum = shadow.getFrustum().clone();
                instanceFrame.countShadow(packet.shadow.frustum, selectVariant);
              } else if (projection) {
                for (const frustum of shadow._frustums) instanceFrame.countShadow(frustum, selectVariant);
              }
            }
            if (projection && controls.type === T.VSMShadowMap) {
              // WebGLShadowMap binds its two moment filters immediately
              // after this light's depth draw, before the next light's map.
              projectGeometry(projection.fullScreenMesh.geometry);
              const pass = projection.vsmPassTarget(shadow);
              projectTarget?.(pass);
              instanceFrame.shadowPrimitives.calls += 2;
              instanceFrame.shadowPrimitives.triangles += 2;
            }
            shadow.needsUpdate = false;
          }
          // SunLight fits both cascades to this view. Keep the exact camera
          // and frustum results across later changes to the public light.
          if (projection) for (const packet of selectedLights) if (packet.shadow && packet.source.isSunLight) {
            const shadow = packet.source.shadow;
            packet.shadow.cascades = {_cameras: shadow._cameras.map(c => captureThreeCamera(T, c)),
              _matrices: shadow._matrices.map(m => m.clone()), _frustums: shadow._frustums.map(f => f.clone()),
              _cascadeData: shadow._cascadeData.map(d => d.clone()), _viewports: shadow._viewports.map(v => v.clone())};
          }
          if (rendersShadows && selectedLights.some(packet => packet.shadow)) settings.needsUpdate = false;
          published = true;
        },
      };
    }};
  }
  return {inspect, noteUnverifiedPoints() { unverifiedPoints = true; },
    dispose() { views = new WeakMap(); lights = new WeakMap(); }};
}
