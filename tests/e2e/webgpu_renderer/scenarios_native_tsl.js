// Native TSL graphs are authored once and executed unchanged by both renderers.
function camera(T, orthographic = false) {
  const result = orthographic
    ? new T.OrthographicCamera(-2.2, 2.2, 1.65, -1.65, .1, 30)
    : new T.PerspectiveCamera(48, 320 / 240, .1, 30);
  result.position.set(.4, .25, 4.4); result.lookAt(0, 0, 0); return result;
}
function scene(T) {
  const result = new T.Scene(); result.background = new T.Color(0x162335); return result;
}
function sampledTexture(T, variant = 0, colorSpace = T.SRGBColorSpace, alpha = false) {
  const size = 16, pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const color = variant === 0 ? [30 + x * 12, 35 + y * 11, 210 - x * 8]
      : variant === 1 ? [210 - y * 10, 40 + x * 10, 40 + y * 10]
        : [40 + y * 10, 220 - x * 11, 50 + x * 9];
    pixels.set([...color, alpha ? 100 + ((x + y) % 4) * 45 : 255], (y * size + x) * 4);
  }
  const result = new T.DataTexture(pixels, size, size);
  result.minFilter = result.magFilter = T.LinearFilter;
  result.wrapS = result.wrapT = T.RepeatWrapping;
  result.colorSpace = colorSpace; result.generateMipmaps = false; result.needsUpdate = true; return result;
}
function litScene(T, materials = [new T.MeshToonNodeMaterial(), new T.MeshLambertNodeMaterial(), new T.MeshPhongNodeMaterial()]) {
  const result = {scene: scene(T), camera: camera(T)};
  const tints = [0xe29c54, 0x58bd9b, 0x709be2].map(color => T.TSL.uniform(new T.Color(color)));
  const geometry = new T.SphereGeometry(.59, 40, 24);
  for (const [i, material] of materials.entries()) {
    material.colorNode = tints[i]; material.emissive.setRGB(.015, .008, .02);
    const mesh = new T.Mesh(geometry, material);
    mesh.position.set((i - 1) * 1.26, (i % 2) * .16 - .08, 0);
    mesh.rotation.set(.12 * i, .35 * i, -.08 * i); result.scene.add(mesh);
  }
  if (materials[2].isMeshPhongNodeMaterial) {
    materials[2].specular.setRGB(.4, .55, .7); materials[2].shininess = 38;
  }
  const ambient = new T.AmbientLight(0xdde8ff, .18);
  const hemisphere = new T.HemisphereLight(0xa8caff, 0x69452c, .55);
  const directional = new T.DirectionalLight(0xffd1a6, 1.3); directional.position.set(-2.5, 3, 3);
  const point = new T.PointLight(0x72bcff, 12, 8, 2); point.position.set(1.5, .5, 2.3);
  const spot = new T.SpotLight(0xf2a9cc, 16, 10, .65, .3, 2); spot.position.set(-1.8, -2, 3);
  spot.target.position.set(.3, 0, 0);
  result.scene.add(ambient, hemisphere, directional, directional.target, point, spot, spot.target);
  return {...result, materials, tints, lights: {ambient, hemisphere, directional, point, spot}};
}
function pbrScene(T) {
  return litScene(T, [new T.MeshStandardNodeMaterial(), new T.MeshStandardNodeMaterial(), new T.MeshPhysicalNodeMaterial()]);
}
function sampledNormal(T) {
  const size = 16, pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const nx = Math.sin(x / size * Math.PI * 4) * .45, ny = Math.cos(y / size * Math.PI * 4) * .35;
    const nz = Math.sqrt(1 - nx * nx - ny * ny);
    pixels.set([Math.round((nx + 1) * 127.5), Math.round((ny + 1) * 127.5), Math.round((nz + 1) * 127.5), 255], (y * size + x) * 4);
  }
  const result = new T.DataTexture(pixels, size, size);
  result.minFilter = result.magFilter = T.LinearFilter;
  result.wrapS = result.wrapT = T.RepeatWrapping;
  result.colorSpace = T.NoColorSpace; result.generateMipmaps = false; result.needsUpdate = true; return result;
}
function environmentTexture(T, variant) {
  const data = new Uint16Array(64 * 32 * 4);
  for (let y = 0; y < 32; y++) for (let x = 0; x < 64; x++) {
    const u = (x + .5) / 64, v = (y + .5) / 32;
    const du = u - (.18 + .17 * variant), dv = v - (.25 + .12 * variant);
    const spot = Math.exp(-(du * du * 80 + dv * dv * 30));
    const color = [.08 + u * .5 + spot * (2.5 - .4 * variant),
      .1 + v * .35 + spot * (.8 + .35 * variant), .12 + (1 - u) * .45 + spot * (.25 + .5 * variant), 1];
    for (let channel = 0; channel < 4; channel++) data[(y * 64 + x) * 4 + channel] = T.DataUtils.toHalfFloat(color[channel]);
  }
  const texture = new T.DataTexture(data, 64, 32, T.RGBAFormat, T.HalfFloatType);
  texture.mapping = T.EquirectangularReflectionMapping; texture.colorSpace = T.LinearSRGBColorSpace;
  texture.minFilter = texture.magFilter = T.LinearFilter; texture.generateMipmaps = false; texture.needsUpdate = true;
  return texture;
}
export const nativeTSLScenarios = {
  native_tsl_double_side_transparency(T) {
    const result = {scene: scene(T), camera: camera(T)}, N = T.TSL;
    const geometry = new T.SphereGeometry(.8, 40, 24);
    const colors = [0xeb8a45, 0x52c3ad, 0x779fe8];
    for (const [index, opacity] of [.25, .5, .7].entries()) {
      const material = new T.MeshBasicNodeMaterial({
        transparent: true, side: T.DoubleSide, depthWrite: false,
      });
      // Shared geometry and overlap expose interleaved draw ordering.
      material.colorNode = N.color(colors[index]);
      material.opacityNode = N.uniform(opacity);
      const mesh = new T.Mesh(geometry, material);
      mesh.position.set((index - 1) * .62, index === 1 ? .18 : -.12, (index - 1) * .28);
      mesh.rotation.set(.17 * index, -.3 * index, .12);
      if (index === 1) mesh.scale.x = -1;
      result.scene.add(mesh);
    }
    return result;
  },
  native_tsl_double_side_normals(T) {
    const result = nativeTSLScenarios.native_tsl_double_side_transparency(T), N = T.TSL;
    for (const mesh of result.scene.children)
      mesh.material.colorNode = N.normalView.mul(.25).add(.35).mul(mesh.material.colorNode);
    // Cold rendering builds under each temporary side. The companion case
    // compiles first, after source has restored DoubleSide for both pass caches.
    return {...result, precompile: false};
  },
  native_tsl_double_side_normals_precompiled(T) {
    return {...nativeTSLScenarios.native_tsl_double_side_normals(T), precompile: true};
  },
  native_tsl_cube_textures(T, renderer) {
    const N = T.TSL, size = 16;
    const palettes = [
      [.9, .15, .08], [.08, .75, .22], [.12, .25, .95],
      [.75, .12, .65], [.08, .7, .8], [.9, .6, .08],
    ];
    const faces = palettes.map(base => {
      const data = new Uint16Array(size * size * 4);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const u = (x + .5) / size, v = (y + .5) / size;
        // An off-center L and unequal gradients expose face swaps and flips.
        const marker = (x >= 2 && x <= 3 && y >= 3 && y <= 12) ||
          (y >= 3 && y <= 4 && x >= 2 && x <= 10);
        const color = [
          .025 + base[0] * (.5 + .45 * u) + .08 * v + (marker ? 1.15 : 0),
          .025 + base[1] * (.45 + .5 * v) + .06 * u + (marker ? .6 : 0),
          .025 + base[2] * (.55 + .3 * u + .1 * v) + (marker ? .2 : 0), 1,
        ];
        for (let channel = 0; channel < 4; channel++)
          data[(y * size + x) * 4 + channel] = T.DataUtils.toHalfFloat(color[channel]);
      }
      const face = new T.DataTexture(data, size, size, T.RGBAFormat, T.HalfFloatType);
      face.colorSpace = T.LinearSRGBColorSpace;
      face.minFilter = face.magFilter = T.LinearFilter;
      face.generateMipmaps = false; face.needsUpdate = true; return face;
    });
    const cube = new T.CubeTexture(faces);
    cube.type = T.HalfFloatType; cube.format = T.RGBAFormat;
    cube.colorSpace = T.LinearSRGBColorSpace;
    cube.minFilter = cube.magFilter = T.LinearFilter;
    cube.generateMipmaps = false; cube.needsUpdate = true;

    const generator = new T.PMREMGenerator(renderer);
    const atlas = generator.fromCubemap(cube);
    generator.dispose();

    const result = {scene: scene(T), camera: camera(T, true)};
    result.camera.position.set(0, 0, 4); result.camera.lookAt(0, 0, 0);
    result.scene.environment = atlas.texture;
    result.scene.environmentIntensity = .85;
    result.scene.environmentRotation.set(.08, .4, -.1);

    const q = N.uv().mul(1.8).sub(.9);
    const directions = [
      N.vec3(1, q.y, q.x.negate()), N.vec3(-1, q.y, q.x),
      N.vec3(q.x, 1, q.y.negate()), N.vec3(q.x, -1, q.y),
      N.vec3(q.x, q.y, 1), N.vec3(q.x.negate(), q.y, -1),
    ];
    const panelGeometry = new T.PlaneGeometry(.72, .72), panels = [];
    for (const [index, direction] of directions.entries()) {
      const material = new T.NodeMaterial(); material.lights = false;
      material.fragmentNode = N.cubeTexture(cube, direction);
      const panel = new T.Mesh(panelGeometry, material);
      panel.position.set(-1.7 + (index % 3) * .8, index < 3 ? .6 : -.6, 0);
      result.scene.add(panel); panels.push(panel);
    }
    const materials = [
      new T.MeshStandardNodeMaterial({metalness: .9, roughness: .16}),
      new T.MeshPhysicalNodeMaterial({
        metalness: .15, roughness: .58, clearcoat: .65, clearcoatRoughness: .18,
      }),
    ];
    const sphereGeometry = new T.SphereGeometry(.62, 32, 20);
    for (const [index, material] of materials.entries()) {
      material.colorNode = N.color(index ? 0xadcce5 : 0xe3c79b);
      const sphere = new T.Mesh(sphereGeometry, material);
      sphere.position.set(1.3, index ? -.73 : .73, 0);
      sphere.rotation.set(.1, .3, 0); result.scene.add(sphere);
    }
    return {...result, cube, faces, atlas, panels, materials};
  },
  native_tsl_scene_environment(T, renderer) {
    const room = new T.Scene(); room.background = new T.Color(.035, .055, .09);
    const walls = new T.Mesh(new T.BoxGeometry(7, 5, 7),
      new T.MeshBasicMaterial({color: new T.Color(.12, .14, .18), side: T.BackSide}));
    room.add(walls);
    const geometry = new T.BoxGeometry(1, 1, 1);
    for (const [position, scale, color] of [
      [[-2.7, .6, -.6], [.2, 2.8, 2], [3, .35, .08]],
      [[1.6, 1.8, -.8], [1.7, .2, 1.3], [.1, 1.3, 3]],
      [[.4, -.9, -2.5], [2, 1.1, .2], [.3, 2, .5]],
    ]) {
      const panel = new T.Mesh(geometry, new T.MeshBasicMaterial({
        color: new T.Color(...color), toneMapped: false,
      }));
      panel.position.set(...position); panel.scale.set(...scale); room.add(panel);
    }
    const generator = new T.PMREMGenerator(renderer);
    const atlas = generator.fromScene(room, .04, .1, 30, {size: 32, position: new T.Vector3(.15, .35, -.2)});
    generator.dispose();
    // Restored public background changes must not clear the queued cube faces.
    room.background.setRGB(1, 0, 1);
    const result = {scene: new T.Scene(), camera: camera(T)};
    result.scene.environment = result.scene.background = atlas.texture;
    result.scene.backgroundBlurriness = .35; result.scene.backgroundIntensity = .55;
    result.scene.environmentRotation.set(.08, -.4, .1);
    result.scene.backgroundRotation.copy(result.scene.environmentRotation);
    const materials = [
      new T.MeshStandardMaterial({color: 0xdba05c, metalness: .65, roughness: .2}),
      new T.MeshPhysicalMaterial({color: 0x83b5d5, metalness: .15, roughness: .24, clearcoat: .7}),
    ];
    for (const [index, material] of materials.entries()) {
      material.positionNode = T.TSL.positionLocal;
      material.roughnessNode = T.TSL.uniform(material.roughness).setName('sceneEnvironmentRoughness');
      const mesh = new T.Mesh(new T.SphereGeometry(.7, 32, 20), material);
      mesh.position.x = index ? .84 : -.84; result.scene.add(mesh);
    }
    return {...result, room, atlas, materials};
  },
  native_tsl_source_materials(T, renderer) {
    const {positionLocal, normalLocal, transformNormalToView, vec3, uniform} = T.TSL;
    const result = {scene: scene(T), camera: camera(T)};
    const phase = uniform(.1), maps = [sampledTexture(T), sampledTexture(T, 1)];
    const scalarMap = sampledTexture(T, 2, T.NoColorSpace), normal = sampledNormal(T);
    const classes = [T.MeshBasicMaterial, T.MeshToonMaterial, T.MeshLambertMaterial,
      T.MeshPhongMaterial, T.MeshStandardMaterial, T.MeshPhysicalMaterial];
    const materials = classes.map((Material, index) => {
      const material = new Material({map: maps[index % 2], side: T.DoubleSide});
      material.positionNode = positionLocal.add(vec3(0, positionLocal.x.mul(4).add(phase).sin().mul(.05), 0));
      if (index > 0) material.normalMap = normal;
      if (index === 3) { material.specularMap = scalarMap; material.shininess = 30; }
      if (index >= 4) {
        material.metalness = .5; material.roughness = .65;
        material.metalnessMap = material.roughnessMap = scalarMap;
      }
      if (index === 5) {
        material.specularColorMap = maps[1]; material.ior = 1.45;
        // Like H7, an authored transformed normal overrides the source normal map.
        material.normalNode = transformNormalToView(normalLocal).toVarying();
      }
      const mesh = new T.Mesh(new T.SphereGeometry(.49, 32, 20), material);
      mesh.position.set((index % 3 - 1) * 1.3, index < 3 ? .66 : -.66, 0);
      result.scene.add(mesh); return material;
    });
    const sun = new T.DirectionalLight(0xffe0c0, 2); sun.position.set(-2, 3, 4);
    result.scene.add(sun, new T.HemisphereLight(0xc4dfff, 0x47302a, .7));
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (args[0] === result.scene && ++frame === 8) {
        phase.value = 1.2; materials[4].map = maps[1];
        materials[5].map = maps[1]; materials[5].specularColorMap = maps[0];
      }
      return render(...args);
    };
    return {...result, materials, phase};
  },
  native_tsl_cpu_instanced_mesh(T, renderer) {
    const {uniform, instanceIndex, positionLocal, vec3} = T.TSL;
    const largeCapacity = Math.floor(renderer.backend.capabilities.getUniformBufferLimit() / 64) + 1;
    const geometry = new T.BoxGeometry(.58, .48, .36), material = new T.MeshLambertNodeMaterial({side: T.DoubleSide});
    const tint = uniform(new T.Color()).onObjectUpdate(frame => frame.object.userData.tint), gain = uniform(.9);
    material.colorNode = tint.mul(gain);
    material.positionNode = positionLocal.add(vec3(0, instanceIndex.toFloat().mul(.7).sin().mul(.035), 0));
    const small = new T.InstancedMesh(geometry, material, 6), large = new T.InstancedMesh(geometry, material, largeCapacity);
    const meshes = [small, large], matrix = new T.Matrix4(), rotation = new T.Euler(), scale = new T.Vector3(), color = new T.Color();
    function writeMatrices(mesh, phase) {
      const count = mesh === small ? 6 : 3;
      for (let i = 0; i < count; i++) {
        rotation.set(.18 + i * .08, .3 + i * .12, phase + i * .18);
        // One mirrored axis and unequal scales exercise inverse-transpose
        // instance normals. DoubleSide keeps both windings visible.
        scale.set(i === 1 ? -.85 : .75 + i * .04, .7 + (i % 2) * .3, .65 + i * .06);
        matrix.makeRotationFromEuler(rotation).scale(scale);
        matrix.setPosition((i % 3 - 1) * .92, mesh === small ? (Math.floor(i / 3) - .5) * .82 : 0, 0);
        mesh.setMatrixAt(i, matrix);
      }
    }
    function writeColors(mesh, updated) {
      const count = mesh === small ? 6 : 3;
      for (let i = 0; i < count; i++) {
        color.setRGB(updated ? .7 - i * .07 : .18 + i * .1, .3 + (i % 3) * .15, updated ? .22 + i * .1 : .8 - i * .08);
        mesh.setColorAt(i, color);
      }
      mesh.instanceColor.needsUpdate = true;
    }
    const writers = meshes.map(mesh => {
      mesh.frustumCulled = false; mesh.userData.tint = new T.Color(.95, .85, .75);
      writeMatrices(mesh, .2); writeColors(mesh, false);
      const writer = scene(T), light = new T.DirectionalLight(0xd5e7ff, 1.7); light.position.set(-2, 3, 4);
      writer.add(mesh, new T.AmbientLight(0xffdab5, .35), light, light.target); return writer;
    });
    large.count = 3; large.instanceMatrix.needsUpdate = true;
    const writeCamera = new T.OrthographicCamera(-1.6, 1.6, 1.2, -1.2, .1, 10); writeCamera.position.z = 4;
    const targets = Array.from({length: 4}, () => new T.RenderTarget(128, 96,
      {generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.9, 1.425), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.set(i % 2 ? 1 : -1, i < 2 ? .76 : -.76, 0); result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const [i, target] of targets.entries()) {
          renderer.setRenderTarget(target); await compile(writers[i < 2 ? 0 : 1], writeCamera);
        }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      if (args[0] !== result.scene) return render(...args);
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) {
          // Source-generated RGB and large matrix attributes synchronize their
          // versions through OnBeforeFrameUpdate on this new animation frame.
          for (const mesh of meshes) writeColors(mesh, true);
          writeMatrices(large, 1.05); large.instanceMatrix.needsUpdate = true;
        }
        const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
        try {
          for (const [i, target] of targets.entries()) {
            const mesh = meshes[i < 2 ? 0 : 1];
            if (mesh === small) writeMatrices(mesh, (frame === 8 ? .8 : .2) + i * .6);
            // Small matrix UBOs consume each draw's current bytes with no
            // needsUpdate; large attribute data stays fixed within this frame.
            mesh.count = (frame === 8 ? [5, 3, 3, 2] : [6, 4, 3, 1])[i];
            mesh.rotation.z = i === 3 ? -.12 : .06;
            mesh.userData.tint.setRGB(.95 - i * .1, .8 + i * .05, frame === 8 ? .9 : .7);
            gain.value = .95 - i * .12;
            renderer.setRenderTarget(target); render(writers[i < 2 ? 0 : 1], writeCamera);
          }
        } finally { renderer.setRenderTarget(previous, 0, previousMip); }
        // Pending submissions retain matrices, RGB data, counts and uniforms;
        // public CPU arrays are allowed to change after the logical draws.
        for (const mesh of meshes) {
          mesh.instanceMatrix.array.fill(0); mesh.instanceColor.array.fill(0); mesh.count = 1;
        }
        gain.value = .01;
      }
      return render(...args);
    };
    return {...result, meshes, writers, writeCamera, targets, largeCapacity};
  },
  native_tsl_background_nodes(T, renderer) {
    const {uniform, screenUV, color} = T.TSL;
    const writer = new T.Scene(), writeCamera = camera(T);
    writer.background = new T.Color(0xff00ff);
    const lower = uniform(new T.Color(0x8f989c));
    writer.backgroundNode = screenUV.y.mix(lower, color(0xe7eaeb));
    const marker = new T.Mesh(new T.PlaneGeometry(.7, .6), new T.MeshBasicMaterial({color: 0x1465b8}));
    marker.rotation.z = -.2; marker.renderOrder = -10; writer.add(marker);
    const targets = [0, 1].map(() => new T.RenderTarget(96, 72, {
      depthBuffer: true, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter,
    }));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [index, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.8, 1.35), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = (index - .5) * 2; result.scene.add(panel);
    }
    const render = renderer.render.bind(renderer); let submitted = false;
    renderer.render = (...args) => {
      if (args[0] !== result.scene) return render(...args);
      if (!submitted) {
        submitted = true;
        const previous = renderer.getRenderTarget(), mip = renderer.getActiveMipmapLevel();
        try {
          renderer.setRenderTarget(targets[0]); render(writer, writeCamera);
          lower.value.set(0x8f245a); writer.backgroundIntensity = .65;
          renderer.setRenderTarget(targets[1]); render(writer, writeCamera);
        } finally { renderer.setRenderTarget(previous, 0, mip); }
        // Both accepted skies must retain their graph and uniform values.
        lower.value.set(0x000000); writer.backgroundIntensity = .01;
        writer.backgroundNode = color(0x00ff00);
      }
      return render(...args);
    };
    return {...result, writer, writeCamera, targets};
  },
  native_tsl_buffer_arrays(T, renderer) {
    const {buffer, uniform, uint, vec3, vec4, uv, positionLocal} = T.TSL;
    const transforms = buffer(new Float32Array(32), 'mat4', 2);
    const palette = buffer(new Float32Array(12), 'vec4', 3), weights = buffer(new Float32Array(8), 'vec4', 2);
    const arrays = [transforms, palette, weights], gain = uniform(.8);
    const objectIndex = uniform(0, 'uint').onObjectUpdate(frame => frame.object.userData.bufferIndex);
    const material = new T.MeshBasicNodeMaterial();
    // Three explicit arrays and the ordinary object uniforms occupy distinct
    // UBO slots; the palette node has separate vertex and fragment bindings.
    material.positionNode = transforms.element(objectIndex).mul(vec4(positionLocal, 1)).xyz
      .add(vec3(0, palette.element(objectIndex).g.mul(.12), 0));
    const band = uint(uv().x.mul(3).min(2)).add(objectIndex).mod(3);
    material.colorNode = palette.element(band).rgb.mul(weights.element(objectIndex).rgb).mul(gain);
    const writer = scene(T), geometry = new T.PlaneGeometry(.82, 1.2, 12, 8), meshes = [];
    for (let i = 0; i < 2; i++) {
      const mesh = new T.Mesh(geometry, material); mesh.userData.bufferIndex = i;
      mesh.frustumCulled = false; writer.add(mesh); meshes.push(mesh);
    }
    const writeCamera = new T.OrthographicCamera(-1.5, 1.5, 1.125, -1.125, .1, 10); writeCamera.position.z = 3;
    const targets = Array.from({length: 3}, () => new T.RenderTarget(128, 96,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.25, .9375), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = (i - 1) * 1.4; result.scene.add(panel);
    }
    const matrix = new T.Matrix4(), scale = new T.Vector3();
    function updateArrays(state, updated) {
      for (let i = 0; i < 2; i++) {
        const angle = (i ? -1 : 1) * (.12 + state * .18 + (updated ? .15 : 0));
        matrix.makeRotationZ(angle).scale(scale.set(.95 - state * .08, .8 + i * .15, 1));
        matrix.setPosition(i ? .62 : -.62, (i ? -1 : 1) * (updated ? .12 : -.08), 0);
        matrix.toArray(transforms.value, i * 16);
        weights.value.set([.7 + i * .2, .85 - state * .08, .75 + state * .08, 1], i * 4);
      }
      const colors = updated ? [[.16, .72, .28], [.75, .18, .48], [.18, .35, .85]]
        : [[.8, .18, .08], [.12, .65, .32], [.15, .3, .8]];
      for (let i = 0; i < 3; i++) palette.value.set([...colors[(i + state) % 3], 1], i * 4);
    }
    updateArrays(0, false);
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      if (args[0] !== result.scene) return render(...args);
      frame++;
      if (frame === 1 || frame === 8) {
        const retired = [], previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
        try {
          for (const [i, target] of targets.entries()) {
            if (i === 2) for (const node of arrays) {
              // Same source node and layout, new array identity. The first two
              // targets must retain the bytes from the arrays being replaced.
              retired.push(node.value); node.value = new Float32Array(node.value.length);
            }
            // No needsUpdate flag or version bump: BufferNode uploads current
            // bytes on every draw, including these in-place target A/B edits.
            updateArrays(i, frame === 8); gain.value = (frame === 8 ? .95 : .75) - i * .16;
            renderer.setRenderTarget(target); render(writer, writeCamera);
          }
        } finally { renderer.setRenderTarget(previous, 0, previousMip); }
        // Poison both retired and live arrays after acceptance; a queued draw
        // must use its captured bytes for every UBO binding and shared object.
        for (const array of [...retired, ...arrays.map(node => node.value)]) array.fill(0);
        gain.value = .01;
      }
      return render(...args);
    };
    return {...result, writer, meshes, targets, transforms, palette, weights};
  },
  native_tsl_background_blur(T, renderer) {
    const panorama = environmentTexture(T, 0);
    const writer = new T.Scene(), writeCamera = camera(T);
    writer.background = panorama;
    const material = new T.MeshBasicNodeMaterial();
    material.colorNode = T.TSL.vec3(.04, .16, .8);
    const marker = new T.Mesh(new T.PlaneGeometry(.65, .55), material);
    marker.rotation.z = .2; marker.renderOrder = -10; writer.add(marker);
    const states = [
      {blur: .08, intensity: .95, rotation: [.05, .2, .1]},
      {blur: .72, intensity: .95, rotation: [.05, .2, .1]},
      {blur: .32, intensity: .42, rotation: [.1, -.85, .25]},
    ];
    const targets = states.map(() => new T.RenderTarget(96, 72, {
      depthBuffer: true, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter,
    }));
    const result = {scene: scene(T), camera: camera(T, true)};
    const panelGeometry = new T.PlaneGeometry(1.25, .9375);
    for (const [index, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(panelGeometry, new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = (index - 1) * 1.4; result.scene.add(panel);
    }
    const render = renderer.render.bind(renderer); let submitted = false;
    renderer.render = (...args) => {
      // Source PMREM filtering also calls render() for its internal meshes.
      if (args[0] !== result.scene) return render(...args);
      if (!submitted) {
        submitted = true;
        const previous = renderer.getRenderTarget(), mip = renderer.getActiveMipmapLevel();
        try {
          for (const [index, state] of states.entries()) {
            writer.backgroundBlurriness = state.blur; writer.backgroundIntensity = state.intensity;
            writer.backgroundRotation.set(...state.rotation);
            renderer.setRenderTarget(targets[index]); render(writer, writeCamera);
          }
        } finally { renderer.setRenderTarget(previous, 0, mip); }
        // These later edits must not replace any accepted target render's state.
        // Targets are written only once, so later frames cannot hide a queue bug.
        writer.backgroundBlurriness = .97; writer.backgroundIntensity = .01;
        writer.backgroundRotation.set(1.7, 2.1, -.8);
      }
      return render(...args);
    };
    return {...result, writer, writeCamera, panorama, targets};
  },
  native_tsl_environment(T, renderer) {
    const {uniform, vec3} = T.TSL;
    const standard = new T.MeshStandardNodeMaterial(), physical = new T.MeshPhysicalNodeMaterial();
    standard.colorNode = vec3(.75, .42, .16); standard.roughnessNode = uniform(.28); standard.metalnessNode = uniform(.65);
    physical.colorNode = vec3(.13, .48, .7); physical.roughnessNode = uniform(.36); physical.metalnessNode = uniform(.08);
    physical.clearcoatNode = uniform(.75); physical.clearcoatRoughnessNode = uniform(.12);
    physical.sheenNode = vec3(.3, .09, .22); physical.sheenRoughnessNode = uniform(.45); physical.retroreflectivityNode = uniform(.3);
    const environments = [environmentTexture(T, 0), environmentTexture(T, 1)];
    const result = {scene: new T.Scene(), camera: camera(T), materials: [standard, physical], environments};
    result.scene.environment = environments[0];
    // Keep background null so this compares lighting independently of the
    // separately owned panorama/background pass.
    const geometry = new T.SphereGeometry(.68, 32, 20);
    for (const [index, material] of result.materials.entries()) {
      const mesh = new T.Mesh(geometry, material); mesh.position.x = index === 0 ? -.82 : .82; result.scene.add(mesh);
    }
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      // PMREM filtering calls render() for its own internal meshes.
      if (args[0] !== result.scene) return render(...args);
      frame++;
      if (frame === 8) { result.scene.environmentIntensity = .45; result.scene.environmentRotation.set(.1, .8, .25); }
      if (frame === 13) {
        result.scene.environment = environments[1]; result.scene.environmentIntensity = .9;
        result.scene.environmentRotation.set(0, -.55, .1);
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_storage_structs(T, renderer) {
    const {struct, instancedArray, Fn, instanceIndex, positionLocal, vec3, mat3, uniform} = T.TSL;
    // Exact H8 particle layout: position at byte 0, velocity at 16, and
    // three padded mat3 columns at 32/48/64, for an 80-byte array stride.
    const Particle = struct({position: 'vec3', velocity: 'vec3', C: 'mat3'});
    const particles = instancedArray(new Float32Array(5 * 20), Particle), phase = uniform(.2);
    const initialize = Fn(() => {
      const index = instanceIndex.toFloat(), particle = particles.element(instanceIndex);
      particle.get('position').assign(vec3(index.sub(2).mul(.68), index.mul(1.3).add(phase).sin().mul(.22), 0));
      particle.get('velocity').assign(vec3(index.mul(.12).add(.15), phase.mul(.08).add(.38), index.mul(-.08).add(.85)));
      particle.get('C').assign(mat3(vec3(.8, phase.mul(.08), 0), vec3(-.12, .8, 0), vec3(0, 0, 1)));
    })().compute(5);
    const material = new T.MeshBasicNodeMaterial(), particle = particles.element(instanceIndex);
    // Share the source readWrite node with compute. Native graphics lowers its
    // vertex and fragment bindings to read-only storage, as the source does.
    material.positionNode = particle.get('C').mul(positionLocal).add(particle.get('position'));
    material.colorNode = particle.get('velocity');
    const mesh = new T.Mesh(new T.PlaneGeometry(.55, .7), material); mesh.count = 5; mesh.frustumCulled = false;
    const result = {scene: scene(T), camera: camera(T)}; result.scene.add(mesh);
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      await renderer.computeAsync(initialize);
      // No needsUpdate: these deliberately stale CPU bytes must never overwrite
      // the authoritative GPU-written struct when graphics begins reading it.
      particles.value.array.fill(73);
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 8) { phase.value = 1.7; renderer.compute(initialize); }
      if (frame === 10) mesh.count = 3;
      if (frame === 12) mesh.count = 0;
      if (frame === 13) mesh.count = 5;
      if (particles.value.array.some(value => value !== 73)) throw new Error('Compute changed source CPU struct storage');
      return render(...args);
    };
    return {...result, mesh, particles, initialize, phase};
  },
  native_tsl_storage_instances(T, renderer) {
    const {storage, Fn, instanceIndex, positionLocal, vec4} = T.TSL;
    const positions = new T.StorageBufferAttribute(9, 4), output = storage(positions, 'vec4', 9);
    const initialize = Fn(() => {
      const index = instanceIndex.toFloat();
      output.element(instanceIndex).assign(vec4(index.mod(3).sub(1).mul(.85), index.div(3).floor().sub(1).mul(.75), 0, 1));
    })().compute(9);
    const material = new T.MeshBasicNodeMaterial(); material.color.setRGB(.15, .55, .8);
    material.positionNode = positionLocal.add(storage(positions, 'vec4', 9).toReadOnly().element(instanceIndex).xyz);
    const mesh = new T.Mesh(new T.PlaneGeometry(.6, .6), material); mesh.count = 9; mesh.frustumCulled = false;
    const result = {scene: scene(T), camera: camera(T)}; result.scene.add(mesh);
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => { await renderer.computeAsync(initialize); return compile(...args); };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 8) mesh.count = 4;
      if (frame === 12) mesh.count = 0;
      if (frame === 13) mesh.count = 6;
      return render(...args);
    };
    return result;
  },
  native_tsl_storage(T) {
    const {storage, vertexIndex, uv, positionLocal} = T.TSL;
    const geometry = new T.PlaneGeometry(1.45, 1.4, 12, 12);
    const offsets = new T.StorageBufferAttribute(geometry.attributes.position.count, 4);
    for (let i = 0; i < offsets.count; i++) {
      const p = geometry.attributes.position;
      offsets.setXYZW(i, .04 * Math.cos(p.getY(i) * 7), .12 * Math.sin(p.getX(i) * 6), 0, 0);
    }
    const colors = new T.StorageBufferAttribute(new Float32Array([.8, .15, .08, 1, .08, .5, .85, 1]), 4);
    const material = new T.MeshBasicNodeMaterial();
    material.positionNode = positionLocal.add(storage(offsets, 'vec4', offsets.count).toReadOnly().element(vertexIndex).xyz);
    material.colorNode = storage(colors, 'vec4', colors.count).toReadOnly().element(uv().x.greaterThan(.5).select(1, 0).toUint()).rgb;
    const result = {scene: scene(T), camera: camera(T)};
    const mesh = new T.Mesh(geometry, material); mesh.rotation.set(.12, -.2, .1); result.scene.add(mesh);
    return result;
  },
  native_tsl_storage_compute(T, renderer) {
    const {storage, Fn, instanceIndex, vertexIndex, positionLocal, vec4, uniform} = T.TSL;
    const geometry = new T.PlaneGeometry(1.6, 1.45, 12, 12);
    const offsets = new T.StorageBufferAttribute(geometry.attributes.position.count, 4);
    const colors = new T.StorageBufferAttribute(1, 4), phase = uniform(.2);
    const outputOffsets = storage(offsets, 'vec4', offsets.count), outputColor = storage(colors, 'vec4', 1);
    const deform = Fn(() => {
      outputOffsets.element(instanceIndex).assign(vec4(0, instanceIndex.toFloat().mul(.35).add(phase).sin().mul(.12), 0, 0));
    })().compute(offsets.count);
    const recolor = Fn(() => { outputColor.element(0).assign(vec4(phase.mul(.25), .45, .8, 1)); })().compute(1);
    const material = new T.MeshBasicNodeMaterial();
    material.positionNode = positionLocal.add(storage(offsets, 'vec4', offsets.count).toReadOnly().element(vertexIndex).xyz);
    material.colorNode = storage(colors, 'vec4', 1).toReadOnly().element(0).rgb;
    const result = {scene: scene(T), camera: camera(T)};
    result.scene.add(new T.Mesh(geometry, material));
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      await renderer.computeAsync([deform, recolor]);
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) { phase.value = 2.5; renderer.compute([deform, recolor]); }
      // CPU arrays remain their initial zeroes; rendering must consume GPU data.
      if (offsets.array.some(value => value !== 0) || colors.array.some(value => value !== 0))
        throw new Error('Compute unexpectedly changed source CPU storage');
      return render(...args);
    };
    return result;
  },
  native_tsl_storage_targets(T, renderer) {
    const {storage} = T.TSL;
    const colors = new T.StorageBufferAttribute(new Float32Array([.8, .2, .1, 1]), 4);
    const material = new T.MeshBasicNodeMaterial(); material.colorNode = storage(colors, 'vec4', 1).toReadOnly().element(0).rgb;
    const writer = scene(T); writer.add(new T.Mesh(new T.PlaneGeometry(1.8, 1.3), material));
    const writeCamera = new T.OrthographicCamera(-1.2, 1.2, .9, -.9, .1, 10); writeCamera.position.z = 3;
    const targets = Array.from({length: 2}, () => new T.RenderTarget(96, 72,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.85, 1.4), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = i ? 1 : -1; result.scene.add(panel);
    }
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 1 || frame === 8) {
        for (const [i, target] of targets.entries()) {
          colors.array.set(frame === 1 ? (i ? [.1, .3, .85, 1] : [.85, .2, .1, 1])
            : (i ? [.6, .15, .8, 1] : [.1, .75, .3, 1]));
          colors.needsUpdate = true;
          renderer.setRenderTarget(target); render(writer, writeCamera);
        }
        renderer.setRenderTarget(null);
        colors.array.fill(0); // No upload request: neither submitted target may change.
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_storage_fifo(T, renderer) {
    const {Fn, If, storage, instanceIndex, vertexIndex, uniform, float, int, uint, vec3, vec4, uv} = T.TSL;
    const geometry = new T.PlaneGeometry(1.7, 1.25, 16, 10), count = geometry.attributes.position.count;
    const initial = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) initial.set([
      geometry.attributes.position.getX(i), geometry.attributes.position.getY(i), 0, 1,
    ], i * 4);
    const baseData = new T.StorageBufferAttribute(initial, 4);
    const positionData = new T.StorageBufferAttribute(new Float32Array(count * 4), 4);
    const colorData = new T.StorageBufferAttribute(new Float32Array(12), 4);
    const lookupData = new T.StorageBufferAttribute(new Uint32Array(3), 1);
    const signedData = new T.StorageBufferAttribute(new Int32Array(3), 1);
    const base = storage(baseData, 'vec4', count).toReadOnly();
    const positions = storage(positionData, 'vec4', count), colors = storage(colorData, 'vec4', 3);
    const lookup = storage(lookupData, 'uint', 3), signed = storage(signedData, 'int', 3);
    const shift = uniform(0), phase = uniform(0), gain = uniform(.8), rotation = uniform(0, 'uint');
    const kernel = Fn(() => {
      const p = base.element(instanceIndex);
      positions.element(instanceIndex).assign(vec4(p.xyz.add(vec3(shift, p.x.mul(4).add(phase).sin().mul(.13), 0)), 1));
      If(instanceIndex.lessThan(3), () => {
        const i = float(instanceIndex);
        colors.element(instanceIndex).assign(vec4(vec3(i.mul(.21).add(.15), i.mul(-.12).add(.65), i.mul(.18).add(.25)).mul(gain), 1));
        lookup.element(instanceIndex).assign(instanceIndex.add(rotation).mod(3));
        signed.element(instanceIndex).assign(int(instanceIndex).sub(1));
      });
    })().compute(count, [64]);
    // Separate source nodes express graphics read access to the exact compute attributes.
    const positionRead = storage(positionData, 'vec4', count).toReadOnly();
    const colorRead = storage(colorData, 'vec4', 3).toReadOnly(), lookupRead = storage(lookupData, 'uint', 3).toReadOnly();
    const signedRead = storage(signedData, 'int', 3).toReadOnly();
    const material = new T.MeshBasicNodeMaterial();
    material.positionNode = positionRead.element(vertexIndex).xyz.add(vec3(0, colorRead.element(0).g.mul(.2), 0));
    const band = uint(uv().x.mul(3).min(2));
    material.colorNode = colorRead.element(lookupRead.element(band)).rgb.add(float(signedRead.element(band)).mul(.045));
    const writer = scene(T), mesh = new T.Mesh(geometry, material);
    mesh.frustumCulled = false; writer.add(mesh);
    const writeCamera = new T.OrthographicCamera(-1.35, 1.35, 1, -1, .1, 10); writeCamera.position.z = 3;
    const targets = Array.from({length: 2}, () => new T.RenderTarget(96, 72,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.85, 1.4), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = i ? 1 : -1; result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      // Compute owns storage allocation; graphics borrows those resident buffers.
      await renderer.compileComputeAsync(kernel);
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) {
          for (let i = 0; i < count; i++) baseData.array[i * 4 + 1] *= .8;
          baseData.needsUpdate = true;
          // Reset the source versions before a queued compute overwrites their zeros.
          // Graphics must resolve that pending version without uploading CPU zeros again.
          positionData.needsUpdate = colorData.needsUpdate = lookupData.needsUpdate = signedData.needsUpdate = true;
        }
        for (const [i, target] of targets.entries()) {
          shift.value = i ? .22 : -.24; phase.value = (frame === 8 ? 1.2 : .2) + i * 1.4;
          gain.value = frame === 8 ? (i ? .45 : .9) : (i ? .8 : .55);
          rotation.value = frame === 8 ? 2 - i : i;
          renderer.compute(kernel);
          renderer.setRenderTarget(target); render(writer, writeCamera);
        }
        renderer.setRenderTarget(null);
        // Later application values must not replace either accepted dispatch's uniforms.
        shift.value = 4; phase.value = 8; gain.value = .05; rotation.value = 0;
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_storage_instanced_mesh(T, renderer) {
    const {Fn, storage, instanceIndex, positionLocal, uniform, vec3, vec4, mat4} = T.TSL;
    const count = 6, matrices = new T.StorageInstancedBufferAttribute(count, 16);
    // The source uploader pads these three-word colors to vec3's four-word stride.
    const colors = new T.StorageInstancedBufferAttribute(count, 3);
    const offsets = new T.StorageBufferAttribute(count, 4), weights = new T.StorageBufferAttribute(count, 4);
    const matrixWrite = storage(matrices, 'mat4', count), colorWrite = storage(colors, 'vec3', count);
    const offsetWrite = storage(offsets, 'vec4', count), weightWrite = storage(weights, 'vec4', count);
    const phase = uniform(.2), tint = uniform(new T.Color(.95, .82, .72));
    const initialize = Fn(() => {
      const index = instanceIndex.toFloat(), angle = phase.add(index.mul(.27)), tilt = index.mul(.18).add(.25);
      const cz = angle.cos(), sz = angle.sin(), cy = tilt.cos(), sy = tilt.sin();
      const sx = index.mul(.06).add(.7), scaleY = index.mod(2).mul(.2).add(.9), scaleZ = phase.mul(.05).add(.65);
      // Column-major Rz * Ry * scale plus translation: nonuniform scale also
      // requires the source instance normal transform for the lit faces.
      matrixWrite.element(instanceIndex).assign(mat4(
        vec4(cz.mul(cy).mul(sx), sz.mul(cy).mul(sx), sy.negate().mul(sx), 0),
        vec4(sz.negate().mul(scaleY), cz.mul(scaleY), 0, 0),
        vec4(cz.mul(sy).mul(scaleZ), sz.mul(sy).mul(scaleZ), cy.mul(scaleZ), 0),
        vec4(index.mod(3).sub(1).mul(.95), index.div(3).floor().sub(.5).mul(.9), index.mul(.025), 1),
      ));
      colorWrite.element(instanceIndex).assign(vec3(index.mul(.1).add(.25), phase.mul(.08).add(.3), index.mul(-.08).add(.8)));
      offsetWrite.element(instanceIndex).assign(vec4(angle.sin().mul(.07), angle.cos().mul(.04), 0, 0));
      weightWrite.element(instanceIndex).assign(vec4(index.mul(.04).add(.65), phase.mul(-.025).add(.8), .9, 1));
    })().compute(count, [64]);
    const material = new T.MeshPhongNodeMaterial(); material.shininess = 24; material.specular.setRGB(.25, .3, .4);
    // Authored nodes compose with the built-in instance transform/color, and
    // independently address storage by instanceIndex in both shader stages.
    material.positionNode = positionLocal.add(storage(offsets, 'vec4', count).toReadOnly().element(instanceIndex).xyz);
    material.colorNode = tint.mul(storage(weights, 'vec4', count).toReadOnly().element(instanceIndex).rgb);
    const mesh = new T.InstancedMesh(new T.BoxGeometry(.62, .5, .42), material, count);
    mesh.instanceMatrix = matrices; mesh.instanceColor = colors; mesh.frustumCulled = false;
    const writer = scene(T), light = new T.DirectionalLight(0xe5edff, 1.65); light.position.set(-2, 3, 4);
    writer.add(mesh, new T.AmbientLight(0xffd5b0, .35), light, light.target);
    const writeCamera = new T.OrthographicCamera(-1.6, 1.6, 1.2, -1.2, .1, 10); writeCamera.position.z = 4;
    const targets = Array.from({length: 4}, () => new T.RenderTarget(128, 96,
      {generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.9, 1.425), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.set(i % 2 ? 1 : -1, i < 2 ? .76 : -.76, 0); result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      await renderer.compileComputeAsync(initialize);
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) {
          // A fresh source version is uploaded once before compute replaces it;
          // instance setup must not upload these zeros over the GPU result.
          for (const attribute of [matrices, colors, offsets, weights]) {
            attribute.array.fill(0); attribute.needsUpdate = true;
          }
        }
        for (const [i, target] of targets.entries()) {
          phase.value = (frame === 8 ? 1.1 : .2) + i * .45;
          tint.value.setRGB(.95 - i * .1, .75 + i * .06, frame === 8 ? .9 : .65);
          renderer.compute(initialize);
          mesh.count = (frame === 8 ? [6, 3, 0, 5] : [6, 4, 0, 2])[i];
          renderer.setRenderTarget(target); render(writer, writeCamera);
        }
        renderer.setRenderTarget(null);
        // Each accepted target retains its count, uniforms, and GPU writes.
        mesh.count = 1; phase.value = 20; tint.value.setRGB(0, 0, 0);
        for (const attribute of [matrices, colors, offsets, weights]) attribute.array.fill(73);
      }
      for (const attribute of [matrices, colors, offsets, weights])
        if (attribute.array.some(value => value !== 73)) throw new Error('Compute changed source CPU instance storage');
      return render(...args);
    };
    return {...result, mesh, initialize, matrices, colors, offsets, weights};
  },
  native_tsl_pbr_materials(T) {
    const {uniform, vec2, vec3} = T.TSL;
    const result = pbrScene(T), [rough, metal, physical] = result.materials;
    rough.roughness = .72; rough.metalness = .05;
    metal.roughnessNode = uniform(.23); metal.metalnessNode = uniform(.88);
    physical.roughnessNode = uniform(.3); physical.metalnessNode = uniform(.32);
    physical.clearcoatNode = uniform(.8); physical.clearcoatRoughnessNode = uniform(.13);
    physical.sheenNode = vec3(.12, .38, .55); physical.sheenRoughnessNode = uniform(.45);
    physical.iridescenceNode = uniform(.65); physical.iridescenceIORNode = uniform(1.4);
    physical.iridescenceThicknessNode = uniform(330); physical.anisotropyNode = vec2(.45, .2);
    physical.retroreflectivityNode = uniform(.3); physical.iorNode = uniform(1.65);
    physical.specularColorNode = vec3(.8, .95, 1); physical.specularIntensityNode = uniform(.8);
    return result;
  },
  native_tsl_pbr_updates(T, renderer) {
    const {uniform} = T.TSL;
    const result = pbrScene(T), [defaults, authored, physical] = result.materials;
    const roughness = uniform(.22), metalness = uniform(.65), emission = uniform(new T.Color(.01, .02, .03));
    defaults.roughness = .8; defaults.metalness = .05;
    authored.roughnessNode = roughness; authored.metalnessNode = metalness; authored.emissiveNode = emission;
    physical.roughness = .55; physical.metalness = .05;
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) {
        defaults.roughness = .18; defaults.metalness = .9;
        roughness.value = .68; metalness.value = .15; emission.value.setRGB(.035, .01, .07);
        result.tints[0].value.setRGB(.8, .42, .12); result.tints[1].value.setRGB(.12, .4, .65);
        physical.roughness = .24; physical.metalness = .35;
        physical.clearcoat = .85; physical.clearcoatRoughness = .12;
        physical.sheen = .8; physical.sheenColor.setRGB(.65, .18, .4); physical.sheenRoughness = .4;
        physical.iridescence = .7; physical.iridescenceIOR = 1.35; physical.iridescenceThicknessRange = [180, 380];
        physical.anisotropy = .55; physical.anisotropyRotation = .6; physical.retroreflectivity = .35;
        physical.ior = 1.7; physical.specularColor.setRGB(.9, .7, .5); physical.specularIntensity = .75;
        // Enabling source physical lobes changes the program as well as its uniforms.
        physical.needsUpdate = true;
        result.lights.point.position.set(-.8, .9, 2.1); result.lights.point.intensity = 16;
        result.lights.directional.position.set(1.8, 2.5, 2.8);
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_pbr_textures(T) {
    const {texture, normalMap, uv, vec2} = T.TSL;
    const result = pbrScene(T), normal = sampledNormal(T), coatNormal = sampledNormal(T);
    normal.repeat.set(1.3, 1.1); coatNormal.repeat.set(.8, 1.7); coatNormal.rotation = .4;
    const properties = sampledTexture(T, 2, T.NoColorSpace), glow = sampledTexture(T, 1);
    for (const [i, material] of result.materials.entries()) {
      const color = sampledTexture(T, i); color.offset.set(.12 * i, .05); color.repeat.set(1.5, .9);
      material.colorNode = texture(color).rgb;
      material.normalNode = normalMap(texture(normal), vec2(.65, .8));
      material.roughnessNode = texture(properties).g.mul(.65).add(.15);
      material.metalnessNode = texture(properties).r.mul(.8);
      material.emissiveNode = texture(glow, uv().yx).rgb.mul(.05);
    }
    const physical = result.materials[2];
    physical.clearcoatNode = texture(properties).b;
    physical.clearcoatRoughnessNode = texture(properties).r.mul(.35).add(.08);
    physical.clearcoatNormalNode = normalMap(texture(coatNormal), vec2(.6, .7));
    physical.sheenNode = texture(glow).rgb.mul(.45); physical.sheenRoughnessNode = texture(properties).g;
    physical.iridescenceNode = texture(properties).r; physical.iridescenceIORNode = texture(properties).g.mul(.3).add(1.2);
    physical.iridescenceThicknessNode = texture(properties).b.mul(220).add(160);
    physical.anisotropyNode = texture(properties).rg.sub(.5).mul(.8);
    physical.retroreflectivityNode = texture(properties).g.mul(.3);
    physical.iorNode = texture(properties).r.mul(.5).add(1.3);
    physical.specularColorNode = texture(glow).rgb; physical.specularIntensityNode = texture(properties).b;
    return result;
  },
  native_tsl_lit_materials(T) {
    return litScene(T);
  },
  native_tsl_lit_updates(T, renderer) {
    const result = litScene(T), {ambient, hemisphere, directional, point, spot} = result.lights;
    const alternate = new T.PointLight(0xe89a51, 10, 9, 2); alternate.position.set(-1, -.5, 2.2);
    alternate.layers.set(1); alternate.visible = false; result.scene.add(alternate);
    result.scene.traverse(object => { if (object !== point && object !== alternate) object.layers.enable(1); });
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) {
        result.camera.layers.set(1); alternate.visible = true;
        ambient.color.set(0xffc9b7); ambient.intensity = .3;
        hemisphere.color.set(0xb1e6bf); hemisphere.groundColor.set(0x493867); hemisphere.intensity = .7;
        directional.position.set(2.2, 1.1, 2.8); directional.target.position.set(-.6, -.3, 0);
        directional.color.set(0xc3d9ff); directional.intensity = .9;
        // The old point is now outside the camera layer; its large intensity must not leak.
        point.intensity = 200;
        alternate.color.set(0xfbc26c); alternate.intensity = 18; alternate.distance = 7; alternate.decay = 1.8;
        spot.position.set(.7, 2.7, 2.4); spot.target.position.set(-.4, -.5, 0);
        spot.color.set(0x9dcfff); spot.intensity = 13; spot.distance = 8; spot.decay = 1.7;
        spot.angle = .52; spot.penumbra = .55;
        for (const [i, tint] of result.tints.entries()) tint.value.setRGB(.2 + i * .2, .55 - i * .12, .35 + i * .2);
        result.materials[1].emissive.setRGB(.04, .01, .025);
        result.materials[2].specular.setRGB(.75, .3, .2); result.materials[2].shininess = 12;
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_lit_textures(T) {
    const {texture, normalMap, uv, vec2} = T.TSL;
    const result = litScene(T), normals = sampledNormal(T);
    normals.repeat.set(1.4, 1.1); normals.offset.set(.1, -.05);
    const emission = sampledTexture(T, 1), gloss = sampledTexture(T, 2, T.NoColorSpace);
    for (const [i, material] of result.materials.entries()) {
      const color = sampledTexture(T, i); color.repeat.set(1.2 + .2 * i, .8); color.offset.set(.08 * i, .1);
      material.colorNode = texture(color).rgb;
      material.normalNode = normalMap(texture(normals), vec2(.7, .85));
      material.emissiveNode = texture(emission, uv().yx).rgb.mul(.08);
    }
    result.materials[2].specularNode = texture(gloss).rgb.mul(.55).add(.08);
    result.materials[2].shininessNode = texture(gloss).g.mul(60).add(8);
    return result;
  },
  native_tsl_integer_loads(T, renderer) {
    const N = T.TSL, result = {scene: scene(T), camera: camera(T, true)};
    const maps = [], geometry = new T.PlaneGeometry(1.15, 2.4);
    for (const i of [0, 1, 2]) {
      const signed = i === 1, word = signed ? -16777217 : 0xffffffff;
      const data = new (signed ? Int32Array : Uint32Array)(i ? 8 : 4);
      data[data.length - 3] = word;
      const map = i === 0 ? new T.DataTexture(data, 2, 2) : i === 1
        ? new T.DataArrayTexture(data, 2, 2, 2) : new T.Data3DTexture(data, 2, 2, 2);
      Object.assign(map, {type: signed ? T.IntType : T.UnsignedIntType, format: T.RedIntegerFormat,
        wrapS: T.RepeatWrapping, wrapT: T.MirroredRepeatWrapping,
        minFilter: T.LinearMipmapLinearFilter, magFilter: T.LinearFilter, anisotropy: 4, needsUpdate: true});
      maps.push(map);
      const uv = N.ivec2(N.uv().mul(2));
      const load = i === 2 ? N.texture3DLoad(map, N.ivec3(uv, 1)) : N.textureLoad(map, uv);
      const value = i === 1 ? load.depth(N.int(1)) : load;
      const coords = N.uv().mul(2).sub(.25);
      const sample = i === 2 ? N.texture3D(map, N.vec3(coords, .75)) : N.texture(map, coords);
      const wrapped = i === 1 ? sample.depth(N.int(1)) : sample;
      const expected = signed ? N.int(word) : N.uint(word);
      const material = new T.MeshBasicNodeMaterial();
      material.colorNode = N.vec3(value.r.equal(expected).select(.9, .05), wrapped.r.equal(expected).select(.9, .05), .2);
      const mesh = new T.Mesh(geometry, material);
      mesh.position.x = (i - 1) * 1.3; result.scene.add(mesh);
    }
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) for (const map of maps) {
        const data = map.image.data;
        data[data.length - 2] = data[data.length - 3]; map.needsUpdate = true;
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_float_masks(T, renderer) {
    const { texture, texture3D, uniform, uv, vec3 } = T.TSL;
    const result = {scene: scene(T), camera: camera(T, true)};
    const cutoff = uniform(.25), geometry = new T.PlaneGeometry(1.8, 2.4);
    // Use the same source graph on both devices. r186 chooses loads or
    // filtered samples from the device's float32-filterable capability.
    for (const volume of [false, true]) {
      const pixels = new Float32Array([
        1, .125, 0, 1, 0, .25, 1, 1, 0, .75, .25, 1, 1, .75, 0, 1,
        .25, 0, 1, 1, 1, .25, .5, 1, 0, .75, 1, 1, .75, .25, .125, 1,
      ]);
      const map = volume ? new T.Data3DTexture(pixels, 2, 2, 2) : new T.DataTexture(pixels.subarray(0, 16), 2, 2);
      map.type = T.FloatType; map.format = T.RGBAFormat;
      map.minFilter = map.magFilter = T.LinearFilter; map.needsUpdate = true;
      const material = new T.MeshBasicNodeMaterial();
      material.colorNode = volume ? texture3D(map, vec3(uv(), .625)) : texture(map, uv());
      material.maskNode = (volume ? uv().y : uv().x).lessThan(cutoff);
      const mesh = new T.Mesh(geometry, material);
      mesh.position.x = volume ? 1 : -1; result.scene.add(mesh);
    }
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) cutoff.value = .75;
      return render(...args);
    };
    return result;
  },
  native_tsl_uniforms(T, renderer) {
    const {uniform, vec3, positionLocal} = T.TSL;
    const phase = uniform(.2), tint = uniform(new T.Color(0xd97c42));
    const material = new T.MeshBasicNodeMaterial();
    material.colorNode = tint;
    material.positionNode = positionLocal.add(vec3(0, positionLocal.x.mul(5).add(phase).sin().mul(.16), 0));
    const result = {scene: scene(T), camera: camera(T)};
    const geometry = new T.PlaneGeometry(1.2, 1.35, 16, 12);
    for (let i = 0; i < 2; i++) {
      const mesh = new T.Mesh(geometry, material);
      mesh.position.set(i ? .8 : -.8, i ? -.15 : .15, i ? -.15 : 0);
      mesh.rotation.set(i ? .2 : -.12, i ? -.3 : .18, i ? -.15 : .1);
      mesh.scale.set(i ? .9 : 1, i ? 1.1 : .9, 1); result.scene.add(mesh);
    }
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) { phase.value = 1.4; tint.value.setRGB(.18, .65, .9); }
      return render(...args);
    };
    return result;
  },
  native_tsl_fragment(T) {
    const {attribute, float, uv, vec4} = T.TSL;
    const geometry = new T.PlaneGeometry(1.55, 1.55, 6, 6);
    const heat = new Float32Array(geometry.attributes.position.count);
    for (let i = 0; i < heat.length; i++) heat[i] = (i % 7) / 6;
    geometry.setAttribute('heat', new T.BufferAttribute(heat, 1));
    const material = new T.MeshBasicNodeMaterial({transparent: true, depthWrite: false});
    material.fragmentNode = vec4(uv().x.mul(.7).add(.1), uv().y.mul(.6).add(.12),
      attribute('heat', 'float').mul(.7).add(.1), float(.6));
    const result = {scene: scene(T), camera: camera(T)};
    for (let i = 0; i < 2; i++) {
      const mesh = new T.Mesh(geometry, material);
      mesh.position.set(i ? .5 : -.5, i ? .2 : -.15, i ? -.2 : .15);
      mesh.rotation.set(i ? .12 : -.16, i ? -.2 : .15, i ? .25 : -.2);
      mesh.scale.set(i ? .85 : 1.05, i ? 1.1 : .85, 1); result.scene.add(mesh);
    }
    return result;
  },
  native_tsl_object_targets(T, renderer) {
    const {uniform, vec3, positionLocal} = T.TSL;
    const gain = uniform(.35);
    const tint = uniform(new T.Color()).onObjectUpdate(frame => frame.object.userData.tint);
    const shift = uniform(0).onObjectUpdate(frame => frame.object.userData.shift);
    const material = new T.MeshBasicNodeMaterial();
    material.colorNode = tint.mul(gain);
    material.positionNode = positionLocal.add(vec3(0, shift, 0));
    const writer = scene(T), meshes = [];
    for (let i = 0; i < 2; i++) {
      const mesh = new T.Mesh(new T.PlaneGeometry(.9, 1.05, 2, 2), material);
      mesh.position.x = i ? .58 : -.58; mesh.rotation.z = i ? -.1 : .1;
      mesh.userData.tint = new T.Color(i ? 0x65b6ed : 0xeaa259);
      mesh.userData.shift = i ? -.17 : .17; writer.add(mesh); meshes.push(mesh);
    }
    const writeCamera = new T.OrthographicCamera(-1.2, 1.2, .9, -.9, .1, 10);
    writeCamera.position.z = 3;
    const targets = Array.from({length: 2}, () => new T.RenderTarget(96, 72,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.85, 1.4), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = i ? 1 : -1; result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) for (const [i, mesh] of meshes.entries()) {
          mesh.userData.tint.setRGB(i ? .7 : .15, i ? .25 : .8, i ? .6 : .35);
          mesh.userData.shift *= -1;
        }
        for (const [i, target] of targets.entries()) {
          gain.value = frame === 1 ? (i ? .85 : .35) : (i ? .25 : .7);
          renderer.setRenderTarget(target); render(writer, writeCamera);
        }
        renderer.setRenderTarget(null);
        // Queued draws must retain their own values after this later mutation.
        gain.value = .95;
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_textures(T) {
    const {texture, uv, vec2, vec3, positionLocal} = T.TSL;
    const geometry = new T.PlaneGeometry(1.2, 1.1, 12, 10);
    const secondary = geometry.attributes.uv.clone();
    for (let i = 0; i < secondary.count; i++) secondary.setXY(i, secondary.getY(i), .15 + secondary.getX(i) * .7);
    geometry.setAttribute('uv1', secondary);
    const transformed = sampledTexture(T); transformed.channel = 1;
    transformed.repeat.set(1.6, .8); transformed.offset.set(.1, .05);
    transformed.center.set(.5, .5); transformed.rotation = .25;
    const generated = sampledTexture(T, 1); generated.channel = 3;
    generated.repeat.set(3, .4); generated.offset.set(.25, .3); generated.rotation = .9;
    const nearest = sampledTexture(T, 2, T.NoColorSpace);
    nearest.minFilter = nearest.magFilter = T.NearestFilter;
    const srgb = sampledTexture(T, 1), alpha = sampledTexture(T, 0, T.SRGBColorSpace, true);
    const materials = Array.from({length: 4}, () => new T.MeshBasicNodeMaterial());
    materials[0].colorNode = texture(transformed).rgb;
    // Explicit generated UVs bypass the channel and default texture matrix.
    materials[1].colorNode = texture(generated, positionLocal.xy.mul(.7).add(.5)).rgb;
    materials[2].colorNode = texture(nearest, uv()).rgb.mul(.45).add(texture(srgb, uv().yx).rgb.mul(.55));
    materials[2].positionNode = positionLocal.add(vec3(0, texture(nearest, uv()).r.sub(.5).mul(.15), 0));
    materials[3].transparent = true; materials[3].depthWrite = false;
    materials[3].fragmentNode = texture(alpha, uv().mul(vec2(1.2, .7)).add(vec2(.05, .1))).level(0);
    const result = {scene: scene(T), camera: camera(T)};
    for (const [i, material] of materials.entries()) {
      const mesh = new T.Mesh(geometry, material);
      mesh.position.set(i % 2 ? .72 : -.72, i < 2 ? .65 : -.65, 0);
      mesh.rotation.z = (i - 1.5) * .04; result.scene.add(mesh);
    }
    return result;
  },
  native_tsl_texture_updates(T, renderer) {
    const {texture, uniform} = T.TSL;
    const maps = [sampledTexture(T), sampledTexture(T, 1), sampledTexture(T, 2)];
    maps[0].repeat.set(1.4, .9); maps[1].offset.set(.25, .1);
    const sampled = texture(maps[0]), gain = uniform(.7);
    const material = new T.MeshBasicNodeMaterial(); material.colorNode = sampled.rgb.mul(gain);
    const writer = scene(T);
    writer.add(new T.Mesh(new T.PlaneGeometry(1.9, 1.35), material));
    const writeCamera = new T.OrthographicCamera(-1.2, 1.2, .9, -.9, .1, 10); writeCamera.position.z = 3;
    const targets = Array.from({length: 2}, () => new T.RenderTarget(96, 72,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [i, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.85, 1.4), new T.MeshBasicMaterial({map: target.texture}));
      panel.position.x = i ? 1 : -1; result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      } finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) {
          for (const map of maps.slice(0, 2)) {
            for (let i = 0; i < map.image.data.length; i += 4) map.image.data[i] = 255 - map.image.data[i];
            map.needsUpdate = true;
          }
          maps[0].matrixAutoUpdate = false;
          maps[0].matrix.setUvTransform(.1, -.15, .8, 1.2, .35, .5, .5);
          maps[1].offset.set(-.1, .3); maps[1].rotation = -.25;
        }
        for (const [i, target] of targets.entries()) {
          sampled.value = maps[frame === 1 ? i : 1 - i];
          gain.value = frame === 1 ? (i ? .4 : .8) : (i ? .9 : .45);
          renderer.setRenderTarget(target); render(writer, writeCamera);
        }
        renderer.setRenderTarget(null);
        // Both queued texture identities and uniforms precede this later state.
        sampled.value = maps[2]; gain.value = .15;
        for (let i = 2; i < maps[0].image.data.length; i += 4) maps[0].image.data[i] = 255 - maps[0].image.data[i];
        maps[0].needsUpdate = true;
      }
      return render(...args);
    };
    return result;
  },
  native_tsl_texture_loading(T, renderer) {
    const N = T.TSL, initial = new T.Texture();
    initial.minFilter = initial.magFilter = T.NearestFilter; initial.generateMipmaps = false;
    const staged = new T.DataTexture(new Uint8Array(64).fill(47), 4, 4);
    staged.needsUpdate = true; staged.source.dataReady = false;
    const retained = new T.DataTexture(new Uint8Array(64).fill(83), 4, 4); retained.needsUpdate = true;
    const integer = new T.DataTexture(null, 8, 8, T.RedIntegerFormat, T.IntType);
    const inputs = [initial, staged, retained, integer], callbacks = inputs.map(() => 0);
    for (const [index, map] of inputs.entries()) map.onUpdate = texture => {
      if (texture !== map) throw Error('Loading callback lost texture identity'); callbacks[index]++;
    };
    for (const map of inputs) renderer.initTexture(map);
    if (String(callbacks) !== '0,1,1,0') throw Error('Source loading callback boundary changed');
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [index, map] of inputs.entries()) {
      const sample = N.textureLoad(map, N.ivec2(0)), material = new T.MeshBasicNodeMaterial();
      material.colorNode = N.vec3(N.float(sample.r).div(index === 3 ? 16 : 1),
        N.float(sample.a), N.float(N.textureSize(sample).x).div(16));
      const mesh = new T.Mesh(new T.PlaneGeometry(1.65, 1.2), material);
      mesh.position.set(index % 2 ? .95 : -.95, index < 2 ? .72 : -.72, 0); result.scene.add(mesh);
    }
    let frame = 0; const render = renderer.render.bind(renderer);
    renderer.render = (...args) => {
      frame++;
      if (frame === 7) {
        initial.image = new ImageData(new Uint8ClampedArray(64).fill(113), 4, 4);
        staged.source.dataReady = true; // Readiness alone does not request an upload.
        retained.image.data.fill(179); retained.source.dataReady = false; retained.needsUpdate = true;
      } else if (frame === 8) {
        initial.needsUpdate = staged.needsUpdate = true;
        integer.image = {width: 4, height: 4, data: new Int32Array(16).fill(7)}; integer.needsUpdate = true;
      } else if (frame === 10) retained.source.dataReady = true;
      else if (frame === 12) retained.needsUpdate = true;
      else if (frame === 13) {retained.dispose(); retained.source.dataReady = false;}
      else if (frame === 20) {retained.source.dataReady = true; retained.needsUpdate = true;}
      for (const map of inputs) renderer.initTexture(map);
      return render(...args);
    };
    const dispose = renderer.dispose.bind(renderer);
    renderer.dispose = () => {for (const map of inputs) map.dispose(); return dispose();};
    return result;
  },
  native_tsl_texture_preload(T, renderer) {
    const map = sampledTexture(T, 0, T.NoColorSpace);
    let callbacks = 0;
    map.onUpdate = function (texture) {
      if (this !== map || texture !== map) throw Error('Texture preload lost callback identity');
      callbacks++;
    };
    const preload = changed => {
      const before = callbacks, result = renderer.initTexture(map);
      if (result !== undefined || callbacks !== before + Number(changed))
        throw Error('Texture preload must finish its upload callback synchronously and once');
    };
    preload(true);
    // The first render must retain the already uploaded image, not this edit.
    for (let i = 0; i < map.image.data.length; i += 4) map.image.data[i] = 255 - map.image.data[i];
    preload(false);
    const material = new T.MeshBasicNodeMaterial(); material.colorNode = T.TSL.texture(map).rgb;
    const writer = scene(T), writeCamera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 10);
    writeCamera.position.z = 3; writer.add(new T.Mesh(new T.PlaneGeometry(2, 2), material));
    const targets = Array.from({length: 2}, () => new T.RenderTarget(64, 64,
      {depthBuffer: false, generateMipmaps: false, minFilter: T.NearestFilter, magFilter: T.NearestFilter}));
    const result = {scene: scene(T), camera: camera(T, true)};
    for (const [index, target] of targets.entries()) {
      renderer.initRenderTarget(target);
      const panel = new T.Mesh(new T.PlaneGeometry(1.8, 1.8), new T.MeshBasicNodeMaterial({map: target.texture}));
      panel.position.x = index ? 1 : -1; result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), face = renderer.getActiveCubeFace(), mip = renderer.getActiveMipmapLevel();
      try {
        for (const target of targets) {renderer.setRenderTarget(target); await compile(writer, writeCamera);}
      } finally {renderer.setRenderTarget(previous, face, mip);}
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 8 || frame === 10) {
        for (let i = 1; i < map.image.data.length; i += 4) map.image.data[i] = 255 - map.image.data[i];
        if (frame === 10) map.dispose(); else map.needsUpdate = true;
        preload(true);
      } else preload(false);
      const previous = renderer.getRenderTarget(), face = renderer.getActiveCubeFace(), mip = renderer.getActiveMipmapLevel();
      try {
        for (const [index, target] of targets.entries()) {
          renderer.setRenderTarget(target); render(writer, writeCamera);
          if (index === 0 && (frame === 1 || frame === 13)) {
            for (let i = 2; i < map.image.data.length; i += 4) map.image.data[i] = 255 - map.image.data[i];
            map.needsUpdate = true; preload(true);
          }
        }
      } finally {renderer.setRenderTarget(previous, face, mip);}
      // Queued calls retain their versions even after an unmarked host edit.
      for (let i = 0; i < map.image.data.length; i += 4) map.image.data[i] = (map.image.data[i] + 7) % 256;
      return render(...args);
    };
    const dispose = renderer.dispose.bind(renderer);
    renderer.dispose = () => {map.dispose(); for (const target of targets) target.dispose(); return dispose();};
    return result;
  },
  native_tsl_target_texture(T, renderer) {
    const {texture, uv, vec3} = T.TSL;
    const target = new T.RenderTarget(96, 72, {generateMipmaps: false, minFilter: T.LinearFilter, magFilter: T.LinearFilter});
    renderer.initRenderTarget(target);
    const writer = scene(T); writer.background = new T.Color(0x29445a);
    const front = new T.Mesh(new T.PlaneGeometry(.9, .45), new T.MeshBasicMaterial({color: 0xe9c848}));
    front.position.set(-.3, .3, .2);
    const back = new T.Mesh(new T.PlaneGeometry(1.3, .7), new T.MeshBasicMaterial({color: 0x4489d6}));
    back.position.set(.15, -.2, 0); writer.add(front, back);
    const writeCamera = new T.OrthographicCamera(-1.2, 1.2, .9, -.9, .1, 10); writeCamera.position.z = 3;
    const result = {scene: scene(T), camera: camera(T, true)};
    for (let i = 0; i < 2; i++) {
      const material = new T.MeshBasicNodeMaterial();
      material.colorNode = i ? texture(target.texture, uv().yx).level(0).rgb.mul(vec3(.75, 1, .85)) : texture(target.texture).rgb;
      const panel = new T.Mesh(new T.PlaneGeometry(1.85, 1.4), material);
      panel.position.x = i ? 1 : -1; result.scene.add(panel);
    }
    const compile = renderer.compileAsync.bind(renderer), render = renderer.render.bind(renderer);
    renderer.compileAsync = async (...args) => {
      const previous = renderer.getRenderTarget(), previousMip = renderer.getActiveMipmapLevel();
      try { renderer.setRenderTarget(target); await compile(writer, writeCamera); }
      finally { renderer.setRenderTarget(previous, 0, previousMip); }
      return compile(...args);
    };
    let frame = 0;
    renderer.render = (...args) => {
      frame++;
      if (frame === 1 || frame === 8) {
        if (frame === 8) {
          front.material.color.set(0xd64a92); front.position.y = -.35;
          back.material.color.set(0x5bce83); back.position.y = .25;
          target.texture.offset.set(.08, .12); target.texture.repeat.set(.85, .8);
        }
        renderer.setRenderTarget(target); render(writer, writeCamera); renderer.setRenderTarget(null);
      }
      return render(...args);
    };
    return result;
  },
};
