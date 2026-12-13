// Deterministic source scenes shared by the routed WebGPURenderer build and the
// pinned upstream WebGLRenderer reference. Each receives the page's own THREE
// namespace; nothing here depends on which renderer executes it.
import { RoomEnvironment } from '../../../upstream/three.js/examples/jsm/environments/RoomEnvironment.js';
import { pbrMapScenarios } from './scenarios_pbr_maps.js';
import { spriteScenarios } from './scenarios_sprites.js';
import { renderMipScenarios } from './scenarios_render_mips.js';
import { matcapScenarios } from './scenarios_matcap.js';
import { nativeTSLScenarios } from './scenarios_native_tsl.js';
import { nativeShadowScenarios } from './scenarios_native_shadows.js';
import { nativeSkinningScenarios } from './scenarios_native_skinning.js';
import { nativePipelineScenarios } from './scenarios_native_pipeline.js';
import { nativeMorphScenarios } from './scenarios_native_morph.js';
import { nativeFogScenarios } from './scenarios_native_fog.js';
import { nativeMRTScenarios } from './scenarios_native_mrt.js';
import { nativeClippingScenarios } from './scenarios_native_clipping.js';
import { nativeHistoryScenarios } from './scenarios_native_history.js';
import { nativeInstancedGeometryScenarios } from './scenarios_native_instanced_geometry.js';
import { nativeBatchScenarios } from './scenarios_native_batches.js';
import { nativeWireframeScenarios } from './scenarios_native_wireframe.js';
export const scenarios = {
  ...nativeTSLScenarios,
  ...nativeShadowScenarios,
  ...nativeSkinningScenarios,
  ...nativePipelineScenarios,
  ...nativeMorphScenarios,
  ...nativeFogScenarios,
  ...nativeMRTScenarios,
  ...nativeClippingScenarios,
  ...nativeHistoryScenarios,
  ...nativeInstancedGeometryScenarios,
  ...nativeBatchScenarios,
  ...nativeWireframeScenarios,
  ...matcapScenarios,
  ...renderMipScenarios,
  ...spriteScenarios,
  ...pbrMapScenarios,
  native_material_lobes(THREE) {
    const result = scenarios.physical_specular_factors(THREE);
    const objects = result.scene.children.filter(object => object.isMesh);
    for (const [index, object] of objects.entries()) {
      const material = object.material;
      material[['sheen', 'iridescence', 'anisotropy', 'retroreflectivity', 'sheen', 'iridescence'][index]] = .8;
      material.sheenColor.setRGB(.7, .15, .4); material.sheenRoughness = .4;
      material.iridescenceThicknessRange = [150, 380]; material.anisotropyRotation = .6;
    }
    return result;
  },
  native_material_lobe_updates(THREE, renderer) {
    const result = scenarios.native_material_lobes(THREE);
    const objects = result.scene.children.filter(object => object.isMesh);
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) for (const object of objects) {
        object.material.sheen = .4; object.material.iridescence = .65;
        object.material.anisotropy = .3; object.material.retroreflectivity = .2;
        object.material.sheenColor.setRGB(.15, .6, .8); object.material.needsUpdate = true;
      }
      return render(...args);
    };
    return result;
  },
  native_material_relief_maps(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x14191f);
    const data = new Uint8Array(16 * 16 * 4);
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
      const value = Math.round(128 + 110 * Math.sin(x * .8) * Math.cos(y * .6));
      data.set([value, value, value, 255], (y * 16 + x) * 4);
    }
    const map = new THREE.DataTexture(data, 16, 16);
    map.minFilter = map.magFilter = THREE.LinearFilter; map.generateMipmaps = false; map.needsUpdate = true;
    const materials = [new THREE.MeshPhongMaterial({color: 0x4c86c4, bumpMap: map, bumpScale: .15}),
      new THREE.MeshStandardMaterial({color: 0xc88648, roughness: .45, displacementMap: map,
        displacementScale: .3, displacementBias: -.15})];
    for (const [index, material] of materials.entries()) {
      const object = new THREE.Mesh(new THREE.SphereGeometry(.7, 48, 32), material);
      object.position.x = index ? .8 : -.8; scene.add(object);
    }
    const sun = new THREE.DirectionalLight(0xffedda, 2); sun.position.set(-1, 2, 3);
    scene.add(sun, new THREE.HemisphereLight(0x667799, 0x332211, .5));
    return {scene, camera: camera(THREE, [0, 0, 3.5])};
  },
  physical_specular_factors(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x14191f);
    const geometry = new THREE.SphereGeometry(.47, 48, 32);
    for (let i = 0; i < 6; i++) {
      const material = new THREE.MeshPhysicalMaterial({color: i < 3 ? 0x985b2e : 0x275d8d,
        roughness: i < 3 ? .28 : .65, metalness: i < 3 ? 0 : .55,
        ior: [1, 1.2, 2.33][i % 3], specularIntensity: [0, .25, .85][i % 3],
        specularColor: new THREE.Color(.25, 8, 1.5)});
      const object = new THREE.Mesh(geometry, material); object.position.set((i % 3 - 1) * 1.05, i < 3 ? .55 : -.55, 0);
      scene.add(object);
    }
    const sun = new THREE.DirectionalLight(0xffedda, 2.1); sun.position.set(-1.5, 2, 3);
    const point = new THREE.PointLight(0x87baff, 8, 0, 2); point.position.set(2, -.4, 2);
    scene.add(sun, point, new THREE.HemisphereLight(0x667799, 0x332211, 1.2));
    return {scene, camera: camera(THREE, [0, 0, 4])};
  },
  physical_specular_maps(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x121820);
    const texture = (pixels, channel, colorSpace = THREE.NoColorSpace) => {
      const result = new THREE.DataTexture(new Uint8Array(pixels), 2, 2);
      result.channel = channel; result.colorSpace = colorSpace;
      result.wrapS = result.wrapT = THREE.RepeatWrapping; result.needsUpdate = true; return result;
    };
    // Intensity reads alpha; contradictory RGB catches accidental color/scalar reuse.
    const intensity = texture([255, 0, 0, 32, 0, 255, 255, 255, 255, 255, 255, 90, 0, 0, 0, 180], 1);
    const color = texture([220, 80, 30, 255, 40, 210, 110, 20, 90, 60, 250, 80, 245, 210, 40, 140], 2, THREE.SRGBColorSpace);
    const normal = texture([155, 105, 250, 255, 95, 160, 240, 255, 130, 165, 245, 255, 115, 100, 250, 255], 3);
    intensity.repeat.set(2, 1); intensity.offset.set(.125, .25);
    color.repeat.set(1, 2); color.rotation = .35; normal.offset.set(.2, .35);
    const geometry = new THREE.SphereGeometry(.72, 56, 32);
    for (const name of ['uv1', 'uv2', 'uv3']) geometry.setAttribute(name, geometry.attributes.uv.clone());
    for (let i = 0; i < 2; i++) {
      const material = new THREE.MeshPhysicalMaterial({color: 0x86663a, roughness: .38, metalness: i ? .45 : 0,
        ior: 2.1, specularIntensity: .9, specularColor: new THREE.Color(1.8, .7, 1.2),
        specularIntensityMap: intensity, specularColorMap: color, normalMap: normal,
        normalScale: new THREE.Vector2(.4, .7), clearcoat: i ? .65 : 0, clearcoatRoughness: .22});
      const object = new THREE.Mesh(geometry, material); object.position.x = i ? .8 : -.8; scene.add(object);
    }
    const sun = new THREE.DirectionalLight(0xffffff, 2.5); sun.position.set(-1, 2, 3);
    const point = new THREE.PointLight(0x7799ff, 6, 0, 2); point.position.set(2, -1, 2);
    scene.add(sun, point, new THREE.AmbientLight(0x999999, .8));
    return {scene, camera: camera(THREE, [0, 0, 3.5])};
  },
  physical_specular_updates(THREE, renderer) {
    const result = scenarios.physical_specular_maps(THREE), objects = result.scene.children.filter(o => o.isMesh);
    const render = renderer.render.bind(renderer); let frame = 0;
    renderer.render = (...args) => {
      if (++frame === 8) {
        for (const [i, object] of objects.entries()) {
          object.material.ior = i ? 1.1 : 2.33; object.material.specularIntensity = i ? .25 : 1;
          object.material.specularColor.setRGB(i ? 3 : .2, .8, i ? .1 : 4);
        }
        const color = objects[0].material.specularColorMap, intensity = objects[0].material.specularIntensityMap;
        color.rotation = -.55; color.offset.set(.25, .5); intensity.repeat.set(1, 3);
        intensity.image.data.set([0, 0, 0, 250, 255, 255, 255, 20, 0, 255, 0, 150, 255, 0, 255, 70]);
        intensity.needsUpdate = true;
      }
      return render(...args);
    };
    return result;
  },
  physical_clearcoat_lights(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x14191f);
    const geometry = new THREE.SphereGeometry(.47, 48, 32);
    for (let i = 0; i < 6; i++) {
      const material = new THREE.MeshPhysicalMaterial({color: i < 3 ? 0x963f18 : 0x235e9d,
        roughness: i < 3 ? .65 : .25, metalness: i < 3 ? 0 : .7,
        clearcoat: [0, .5, 1][i % 3], clearcoatRoughness: i < 3 ? .15 : .5});
      const object = new THREE.Mesh(geometry, material); object.position.set((i % 3 - 1) * 1.05, i < 3 ? .55 : -.55, 0);
      scene.add(object);
    }
    const sun = new THREE.DirectionalLight(0xffedda, 2.5); sun.position.set(-1.5, 2, 3);
    const point = new THREE.PointLight(0x87baff, 12, 0, 2); point.position.set(2, -.4, 2);
    scene.add(sun, point, new THREE.HemisphereLight(0x667799, 0x332211, .7));
    return {scene, camera: camera(THREE, [0, 0, 4])};
  },
  physical_clearcoat_maps(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x101010);
    const texture = (pixels, channel) => {
      const result = new THREE.DataTexture(new Uint8Array(pixels), 2, 2);
      result.channel = channel; result.wrapS = result.wrapT = THREE.RepeatWrapping; result.needsUpdate = true; return result;
    };
    const coat = texture([255, 0, 0, 255, 80, 255, 255, 255, 160, 0, 0, 255, 255, 255, 255, 255], 1);
    // Native r186 reads R. Deliberately different G values catch GL/glTF channel substitution.
    const roughness = texture([40, 230, 0, 255, 210, 30, 0, 255, 110, 250, 0, 255, 180, 50, 0, 255], 2);
    const normal = texture([160, 110, 250, 255, 90, 165, 240, 255, 140, 175, 245, 255, 105, 95, 250, 255], 3);
    coat.offset.set(.125, .25); coat.repeat.set(2, 1); roughness.rotation = .3; roughness.repeat.set(1, 2);
    normal.offset.set(.2, .35); normal.repeat.set(2, 2);
    const geometry = new THREE.SphereGeometry(.95, 64, 40);
    for (const name of ['uv1', 'uv2', 'uv3']) geometry.setAttribute(name, geometry.attributes.uv.clone());
    const material = new THREE.MeshPhysicalMaterial({color: 0x4b2410, roughness: .7, clearcoat: .9, clearcoatRoughness: .8,
      clearcoatMap: coat, clearcoatRoughnessMap: roughness, clearcoatNormalMap: normal,
      clearcoatNormalScale: new THREE.Vector2(.6, 1.1)});
    const object = new THREE.Mesh(geometry, material); scene.add(object);
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(-1, 2, 3);
    const point = new THREE.PointLight(0x7799ff, 7, 0, 2); point.position.set(2, -1, 2);
    scene.add(sun, point, new THREE.AmbientLight(0x333333, .5));
    return {scene, camera: camera(THREE, [0, 0, 3.2])};
  },
  physical_clearcoat_emission(THREE) {
    const scene = new THREE.Scene(); scene.background = new THREE.Color(0x080808);
    const geometry = new THREE.SphereGeometry(.7, 40, 24);
    for (let i = 0; i < 2; i++) {
      const material = new THREE.MeshPhysicalMaterial({color: 0x000000, emissive: 0xb52a61,
        emissiveIntensity: .8, clearcoat: i, clearcoatRoughness: .3});
      const object = new THREE.Mesh(geometry, material); object.position.x = i ? .8 : -.8; scene.add(object);
    }
    return {scene, camera: camera(THREE, [0, 0, 3.4])};
  },
  array_camera_views(THREE, renderer) {
    return arrayCameraScene(THREE, renderer, 1);
  },
  array_camera_dpr(THREE, renderer) {
    return arrayCameraScene(THREE, renderer, 2);
  },
  array_camera_background(THREE, renderer) {
    const result = arrayCameraScene(THREE, renderer, 1);
    const pixels = new Uint8Array(4 * 4 * 4);
    for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
      const i = (y * 4 + x) * 4;
      pixels.set([40 + x * 60, 30 + y * 60, (x + y) % 2 ? 230 : 60, 255], i);
    }
    const texture = new THREE.DataTexture(pixels, 4, 4);
    texture.colorSpace = THREE.SRGBColorSpace; texture.needsUpdate = true;
    result.scene.background = texture;
    for (const child of result.camera.cameras) child.layers.enable(0);
    renderer.setScissor(12, 18, 290, 184); renderer.setScissorTest(true);
    return result;
  },
  array_camera_overlap(THREE, renderer) {
    const {scene} = scenarios.transparency_and_sides(THREE);
    const left = camera(THREE, [-0.4, 0.2, 3.2]);
    const right = camera(THREE, [0.45, -0.1, 3.2]);
    left.viewport = new THREE.Vector4(12, 10, 235, 210);
    right.viewport = new THREE.Vector4(72, 26, 235, 210);
    left.updateMatrixWorld(); right.updateMatrixWorld();
    const array = new THREE.ArrayCamera([left, right]);
    array.position.z = 3.2; array.updateMatrixWorld();
    return {scene, camera: array};
  },
  standard_lights(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x202830);
    const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.8, 48, 24), new THREE.MeshStandardMaterial({ color: 0xcc6633, roughness: 0.4, metalness: 0.2 }));
    sphere.position.x = -0.9;
    const box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x3399cc, roughness: 0.8 }));
    box.position.x = 1; box.rotation.set(0.5, 0.7, 0.1);
    const sun = new THREE.DirectionalLight(0xffffff, 2.5); sun.position.set(3, 4, 5);
    const point = new THREE.PointLight(0xffaa66, 8, 0, 2); point.position.set(-1, 1.5, 2);
    scene.add(sphere, box, sun, point, new THREE.AmbientLight(0x404050, 1));
    return { scene, camera: camera(THREE) };
  },
  phong_lambert_basic(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const geo = new THREE.TorusKnotGeometry(0.35, 0.12, 96, 12);
    const mats = [new THREE.MeshPhongMaterial({ color: 0x44aa88, shininess: 60, specular: 0x444444 }),
      new THREE.MeshLambertMaterial({ color: 0xaa4488 }), new THREE.MeshBasicMaterial({ color: 0x8888ff })];
    mats.forEach((m, i) => { const mesh = new THREE.Mesh(geo, m); mesh.position.x = (i - 1) * 1.1; scene.add(mesh); });
    const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(1, 2, 3);
    scene.add(sun, new THREE.HemisphereLight(0x8899ff, 0x443322, 1));
    return { scene, camera: camera(THREE) };
  },
  spot_and_toon(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0xffffff }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.8;
    const toon = new THREE.Mesh(new THREE.SphereGeometry(0.6, 32, 16), new THREE.MeshToonMaterial({ color: 0x33cc66 }));
    const spot = new THREE.SpotLight(0xffffff, 30, 0, Math.PI / 6, 0.3, 2); spot.position.set(0, 3, 1);
    scene.add(floor, toon, spot, spot.target, new THREE.AmbientLight(0xffffff, 0.2));
    return { scene, camera: camera(THREE, [0, 1.2, 3.5]) };
  },
  transparency_and_sides(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x335577);
    const back = new THREE.Mesh(new THREE.PlaneGeometry(3, 2), new THREE.MeshBasicMaterial({ color: 0xffcc00 }));
    back.position.z = -0.5;
    const glass = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ color: 0xff3333, transparent: true, opacity: 0.5, side: THREE.DoubleSide }));
    glass.rotation.set(0.4, 0.6, 0);
    const inside = new THREE.Mesh(new THREE.SphereGeometry(0.6, 32, 16), new THREE.MeshBasicMaterial({ color: 0x00ff88, side: THREE.BackSide }));
    inside.position.x = 1.3;
    scene.add(back, glass, inside, new THREE.AmbientLight(0xffffff, 3));
    return { scene, camera: camera(THREE) };
  },
  fog_and_instancing(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x99aabb);
    scene.fog = new THREE.Fog(0x99aabb, 3, 9);
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.4, 0.4, 0.4), new THREE.MeshLambertMaterial({ color: 0xffffff }), 25);
    const m = new THREE.Matrix4(), c = new THREE.Color();
    for (let i = 0; i < 25; i++) {
      m.makeTranslation((i % 5) - 2, -0.5, -Math.floor(i / 5) * 1.5);
      mesh.setMatrixAt(i, m); mesh.setColorAt(i, c.setHSL(i / 25, 0.7, 0.5));
    }
    const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(1, 3, 2);
    scene.add(mesh, sun, new THREE.AmbientLight(0xffffff, 0.5));
    return { scene, camera: camera(THREE, [0, 1, 3]) };
  },
  textured(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x222222);
    const size = 8, data = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) { const on = ((i % size) + Math.floor(i / size)) % 2; data.set(on ? [255, 220, 40, 255] : [30, 60, 200, 255], i * 4); }
    const tex = new THREE.DataTexture(data, size, size);
    tex.colorSpace = THREE.SRGBColorSpace; tex.needsUpdate = true;
    tex.magFilter = THREE.NearestFilter;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 2.4), new THREE.MeshBasicMaterial({ map: tex }));
    plane.rotation.z = 0.3;
    scene.add(plane);
    return { scene, camera: camera(THREE) };
  },
  shadows(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111122);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0xdddddd }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.7; floor.receiveShadow = true;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.8, 0.8), new THREE.MeshStandardMaterial({ color: 0xff8844 }));
    box.castShadow = true; box.rotation.y = 0.6;
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(2, 4, 1); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    scene.add(floor, box, sun, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE, [0, 1.5, 3.5]) };
  },
  soft_shadows(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x222233);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshPhongMaterial({ color: 0xbbbbbb }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.7; floor.receiveShadow = true;
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.4, 0.13, 96, 12), new THREE.MeshStandardMaterial({ color: 0x44aaff, roughness: 0.5 }));
    knot.castShadow = true; knot.receiveShadow = true;
    const spot = new THREE.SpotLight(0xffffff, 40, 0, Math.PI / 5, 0.3, 2);
    spot.position.set(1.5, 3, 1); spot.castShadow = true; spot.shadow.radius = 4; spot.shadow.mapSize.set(512, 512);
    scene.add(floor, knot, spot, spot.target, new THREE.AmbientLight(0xffffff, 0.25));
    return { scene, camera: camera(THREE, [0, 1.6, 3.4]) };
  },
  helpers_lines_points(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    scene.add(new THREE.GridHelper(4, 8, 0xff0000, 0x00ff00), new THREE.AxesHelper(1.5));
    const pts = new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([0, 1, 0, 0.5, 1, 0, -0.5, 1, 0], 3)), new THREE.PointsMaterial({ color: 0xffffff, size: 6, sizeAttenuation: false }));
    scene.add(pts);
    return { scene, camera: camera(THREE, [2, 2, 3]) };
  },
  line_strips_and_loops(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101820);
    const pts = [];
    for (let i = 0; i <= 64; i++) pts.push(new THREE.Vector3(Math.cos(i / 8) * 1.2, (i / 64) * 2 - 1, Math.sin(i / 8) * 0.5));
    const spiral = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xffcc00 }));
    const indexed = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1.5, -0.8, 0), new THREE.Vector3(-0.5, 0.9, 0), new THREE.Vector3(0.5, -0.9, 0), new THREE.Vector3(1.5, 0.8, 0)]);
    indexed.setIndex([0, 1, 2, 3, 1]);
    const zigzag = new THREE.Line(indexed, new THREE.LineBasicMaterial({ color: 0x33ddff, transparent: true, opacity: 0.6 }));
    const loop = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1, -1, 0.5), new THREE.Vector3(1, -1, 0.5), new THREE.Vector3(0, 1, 0.5)]), new THREE.LineBasicMaterial({ color: 0xff0000 }));
    scene.add(spiral, zigzag, loop);
    return { scene, camera: camera(THREE) };
  },
  blending_modes(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x406080);
    const geo = new THREE.PlaneGeometry(0.9, 0.9);
    const quad = (x, y, color, options) => {
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, ...options }));
      m.position.set(x, y, 0); scene.add(m); return m;
    };
    quad(-1.2, 0.5, 0xff8800, { blending: THREE.AdditiveBlending, transparent: true, opacity: 0.7, depthWrite: false });
    quad(-0.6, 0.5, 0x0088ff, { blending: THREE.AdditiveBlending, opacity: 0.5 }); // additive without transparent
    quad(0.0, 0.5, 0x88ff00, { blending: THREE.SubtractiveBlending, premultipliedAlpha: true, transparent: true, opacity: 0.8 });
    quad(0.6, 0.5, 0xff00ff, { blending: THREE.MultiplyBlending, premultipliedAlpha: true, transparent: true, opacity: 0.9 });
    quad(1.2, 0.5, 0xffffff, { blending: THREE.NormalBlending, premultipliedAlpha: true, transparent: true, opacity: 0.4 });
    // Upstream WebGPU passes non-one factors with min/max, which WebGPU rejects
    // (the object is not drawn); F3D keeps the GL meaning. Use valid factors here.
    quad(-1.2, -0.5, 0x00ffcc, { blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true });
    quad(-0.6, -0.5, 0xffff00, { blending: THREE.CustomBlending, blendSrc: THREE.ConstantColorFactor, blendDst: THREE.OneMinusConstantColorFactor,
      blendColor: new THREE.Color(0.25, 0.5, 0.75), transparent: true });
    quad(0.0, -0.5, 0xff0000, { blending: THREE.NoBlending, transparent: true, opacity: 0.3 });
    // Coplanar decal resolved by polygon offset.
    const base = quad(0.9, -0.5, 0x222222, {});
    base.scale.set(1.6, 1, 1);
    quad(0.9, -0.5, 0xffffff, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 }).scale.set(0.5, 0.5, 1);
    return { scene, camera: camera(THREE) };
  },
  room_environment(THREE, renderer) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x303030);
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    const metal = new THREE.Mesh(new THREE.SphereGeometry(0.6, 48, 24), new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.3 }));
    metal.position.x = -0.75;
    const plastic = new THREE.Mesh(new THREE.TorusKnotGeometry(0.35, 0.12, 96, 16), new THREE.MeshStandardMaterial({ color: 0xcc4422, roughness: 0.6 }));
    plastic.position.x = 0.8;
    scene.add(metal, plastic);
    return { scene, camera: camera(THREE) };
  },
  normal_material(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.45, 0.15, 96, 16), new THREE.MeshNormalMaterial());
    knot.position.x = -0.8; knot.rotation.set(0.3, 0.5, 0);
    const flat = new THREE.Mesh(new THREE.IcosahedronGeometry(0.6, 0), new THREE.MeshNormalMaterial({ flatShading: true }));
    flat.position.x = 0.9; flat.rotation.y = 0.4;
    scene.add(knot, flat);
    return { scene, camera: camera(THREE, [0.3, 0.4, 3.2]) };
  },
  physical_neutral(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x202020);
    const a = new THREE.Mesh(new THREE.SphereGeometry(0.7, 48, 24), new THREE.MeshPhysicalMaterial({ color: 0xcc3355, roughness: 0.35, metalness: 0.1 }));
    a.position.x = -0.8;
    const b = new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.18, 24, 48), new THREE.MeshPhysicalMaterial({ color: 0xaaaaaa, roughness: 0.2, metalness: 0.9 }));
    b.position.x = 0.9;
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(2, 3, 4);
    const fill = new THREE.PointLight(0x88aaff, 6, 0, 2); fill.position.set(-2, -1, 2);
    scene.add(a, b, sun, fill, new THREE.HemisphereLight(0xffffff, 0x334455, 0.6));
    return { scene, camera: camera(THREE) };
  },
  wireframes(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const lit = new THREE.Mesh(new THREE.SphereGeometry(0.7, 16, 12), new THREE.MeshStandardMaterial({ color: 0x66ccff, wireframe: true }));
    lit.position.x = -0.9;
    const basic = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1).toNonIndexed(), new THREE.MeshBasicMaterial({ color: 0xffaa00, wireframe: true }));
    basic.position.x = 0.9; basic.rotation.set(0.4, 0.6, 0);
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(1, 2, 3);
    scene.add(lit, basic, sun, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE) };
  },
  // WebGPU-build node-material classes with no assigned nodes (H1 uses MeshToonNodeMaterial).
  node_materials(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xc1c1c1);
    const kinds = ['MeshToonNodeMaterial', 'MeshStandardNodeMaterial', 'MeshPhongNodeMaterial', 'MeshLambertNodeMaterial', 'MeshBasicNodeMaterial'];
    kinds.forEach((kind, i) => {
      const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.4, 1), new THREE[kind]({ color: new THREE.Color().setHSL(i / 5, 0.6, 0.5) }));
      mesh.position.x = (i - 2) * 0.85;
      scene.add(mesh);
    });
    const light = new THREE.DirectionalLight(0xffffff, 3.4); light.position.set(1, 1, 1);
    const group = new THREE.BundleGroup();
    const lines = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(3.6, 0.2, 0.2)), new THREE.LineBasicNodeMaterial({ color: 0x000000 }));
    lines.position.y = -0.8; group.add(lines);
    scene.add(light, group);
    return { scene, camera: camera(THREE) };
  },
  // r186 SunLight (examples/jsm/lights): two cascades refit from the camera, with
  // the near/far fade band, over a long ground plane receding from the viewer.
  sun_cascades(THREE, renderer) {
    if (renderer.library && THREE.SunLightNode) renderer.library.addLight(THREE.SunLightNode, THREE.SunLight);
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x8899aa);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({ color: 0xdddddd }));
    ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true;
    scene.add(ground);
    for (let i = 0; i < 8; i++) {
      const box = new THREE.Mesh(new THREE.BoxGeometry(0.6, 1.5, 0.6), new THREE.MeshStandardMaterial({ color: new THREE.Color().setHSL(i / 8, 0.5, 0.5) }));
      box.position.set((i % 2 ? 1 : -1) * 1.2, 0.75, 1 - i * 3.5); box.castShadow = true; box.receiveShadow = true;
      scene.add(box);
    }
    const sun = new THREE.SunLight(0xffffff, 3);
    sun.position.set(-3, 6, 2); sun.castShadow = true; sun.shadow.mapSize.set(512, 512);
    scene.add(sun, new THREE.HemisphereLight(0xffffff, 0x444444, 0.5));
    const cam = new THREE.PerspectiveCamera(55, 320 / 240, 0.1, 60);
    cam.position.set(0, 3, 4); cam.lookAt(0, 0, -6);
    return { scene, camera: cam };
  },
  // ShaderMaterial / RawShaderMaterial (WebGLRenderer feature): uniforms of several
  // types, a texture, a custom attribute, varyings, gl_FragCoord, discard,
  // additive blending, and an ESSL 1.00 raw program.
  shader_material(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101820);
    const size = 8, data = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) data.set([(i * 37) % 256, (i * 91) % 256, ((i >> 3) * 60) % 256, 255], i * 4);
    const tex = new THREE.DataTexture(data, size, size); tex.needsUpdate = true;
    const geometry = new THREE.TorusKnotGeometry(0.45, 0.16, 96, 12);
    const wobble = new Float32Array(geometry.attributes.position.count);
    for (let i = 0; i < wobble.length; i++) wobble[i] = Math.sin(i * 0.7) * 0.5 + 0.5;
    geometry.setAttribute('wobble', new THREE.BufferAttribute(wobble, 1));
    const knot = new THREE.Mesh(geometry, new THREE.ShaderMaterial({
      uniforms: { tint: { value: new THREE.Color(0.9, 0.5, 0.2) }, amount: { value: 0.08 }, map: { value: tex }, scales: { value: [1, 0.5, 0.25] }, flip: { value: true } },
      vertexShader: `attribute float wobble; uniform float amount; varying vec2 vUv; varying float vW; varying vec3 vN;
        void main() { vUv = uv; vW = wobble; vN = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position + normal * wobble * amount, 1.0); }`,
      fragmentShader: `uniform vec3 tint; uniform sampler2D map; uniform float scales[3]; uniform bool flip; varying vec2 vUv; varying float vW; varying vec3 vN;
        void main() { vec4 t = texture2D(map, vUv * 4.0); float l = 0.4 + 0.6 * max(dot(vN, normalize(vec3(0.3, 0.6, 1.0))), 0.0);
          vec3 c = mix(tint, t.rgb, scales[1]) * l * (flip ? 1.0 : 0.2);
          if (mod(floor(gl_FragCoord.x / 4.0) + floor(gl_FragCoord.y / 4.0), 2.0) < 1.0 && vW > 0.9) discard;
          gl_FragColor = vec4(c, 1.0); }`,
    }));
    knot.position.x = -0.6; knot.rotation.set(0.4, 0.3, 0);
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1), new THREE.RawShaderMaterial({
      uniforms: { glow: { value: new THREE.Vector4(0.2, 0.8, 0.4, 0.6) } },
      vertexShader: `precision highp float; uniform mat4 modelViewMatrix; uniform mat4 projectionMatrix; attribute vec3 position; attribute vec2 uv; varying vec2 vUv;
        void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `precision mediump float; uniform vec4 glow; varying vec2 vUv;
        void main() { float d = length(vUv - 0.5); gl_FragColor = vec4(glow.rgb * (1.0 - 2.0 * d), glow.a * smoothstep(0.5, 0.1, d)); }`,
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    quad.position.set(0.55, 0.1, 0.3);
    scene.add(knot, quad);
    return { scene, camera: camera(THREE) };
  },
  // Integer attributes (gpuType IntType -> vertexAttribIPointer): signed Int16
  // `in int` and Uint8 `in uvec2` select per-face colors through flat varyings
  // whose values differ per vertex (GL's last-vertex provoking convention).
  shader_integer_attributes(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101418);
    const box = new THREE.BoxGeometry(0.9, 0.9, 0.9), geometries = [box.toNonIndexed(), box];
    const palette = [0xff4444, 0x44ff44, 0x4488ff, 0xffff44, 0xff44ff, 0x44ffff].map(c => new THREE.Color(c));
    geometries.forEach((geometry, k) => {
      const n = geometry.attributes.position.count, faces = new Int16Array(n), pairs = new Uint8Array(n * 2);
      for (let i = 0; i < n; i++) { faces[i] = Math.floor(i / (k ? 4 : 6)) - 3; pairs.set([i % 3, 250 + (i % 5)], i * 2); }
      geometry.setAttribute('face', new THREE.Int16BufferAttribute(faces, 1)); geometry.attributes.face.gpuType = THREE.IntType;
      geometry.setAttribute('pair', new THREE.Uint8BufferAttribute(pairs, 2)); geometry.attributes.pair.gpuType = THREE.IntType;
      const mesh = new THREE.Mesh(geometry, new THREE.ShaderMaterial({
        uniforms: { palette: { value: palette } },
        glslVersion: THREE.GLSL3,
        vertexShader: `in int face; in uvec2 pair; flat out int vFace; flat out uint vPair;
          void main() { vFace = face; vPair = pair.x + (pair.y - 250u) * 3u; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: `uniform vec3 palette[6]; flat in int vFace; flat in uint vPair; out vec4 outColor;
          void main() { outColor = vec4(palette[vFace + 3] * (0.4 + 0.6 * float(vPair % 5u) / 4.0), 1.0); }`,
      }));
      mesh.position.x = k ? 0.6 : -0.6; mesh.rotation.set(0.5, 0.7, 0);
      scene.add(mesh);
    });
    return { scene, camera: camera(THREE) };
  },
  // r186 UniformsGroup UBOs: an unnamed block (camera matrices), an instanced
  // block with vec3/mat3/vec4[]/float members, std140 packing, and the
  // once-per-frame upload (the second draw's onBeforeRender edit stays invisible).
  shader_uniform_blocks(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111111);
    const cam = camera(THREE);
    const view = new THREE.UniformsGroup(); view.setName('ViewData');
    view.add(new THREE.Uniform(cam.projectionMatrix)); view.add(new THREE.Uniform(cam.matrixWorldInverse));
    const look = new THREE.UniformsGroup(); look.setName('Look');
    const tint = new THREE.Uniform(new THREE.Color(0.9, 0.3, 0.2));
    look.add(tint); look.add(new THREE.Uniform(new THREE.Matrix3().set(0, 1, 0, 1, 0, 0, 0, 0, 1)));
    look.add([new THREE.Uniform(new THREE.Vector4(0.2, 0.9, 0.3, 1)), new THREE.Uniform(new THREE.Vector4(0.2, 0.4, 1, 1))]);
    look.add(new THREE.Uniform(0.75));
    const material = new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, uniformsGroups: [view, look],
      uniforms: { modelMatrix: { value: new THREE.Matrix4() } },
      vertexShader: `precision highp float; uniform ViewData { mat4 projectionMatrix; mat4 viewMatrix; };
        uniform mat4 modelMatrix; in vec3 position; in vec3 normal; out vec3 vN;
        void main() { vN = normal; gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0); }`,
      fragmentShader: `precision highp float; uniform Look { vec3 tint; mat3 swizzle; vec4 accents[2]; float strength; } L;
        in vec3 vN; out vec4 outColor;
        void main() { vec3 n = L.swizzle * normalize(vN); float k = 0.4 + 0.6 * max(n.z, 0.0);
          outColor = vec4(mix(L.tint, n.x > 0.0 ? L.accents[0].rgb : L.accents[1].rgb, 0.5) * k * L.strength + 0.1, 1.0); }`,
    });
    [-0.6, 0.6].forEach((x, i) => {
      const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.45, 2), material);
      mesh.position.set(x, 0, i * 0.3);
      mesh.onBeforeRender = () => { material.uniforms.modelMatrix.value.copy(mesh.matrixWorld); tint.value.setRGB(i ? 0.1 : 0.9, i ? 0.2 : 0.3, i ? 0.9 : 0.2); };
      scene.add(mesh);
    });
    return { scene, camera: cam };
  },
  // Program-route wireframes (r186 getWireframeAttribute edge index as gl.LINES)
  // on a ShaderMaterial and an InstancedMesh, plus alphaHash, under in-shader
  // tone mapping (every draw on the program route).
  shaderlib_wireframe_alphahash(THREE, renderer) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const wireShader = new THREE.Mesh(new THREE.TorusKnotGeometry(0.35, 0.12, 48, 8), new THREE.ShaderMaterial({ wireframe: true,
      vertexShader: 'varying vec3 vN; void main() { vN = normal; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying vec3 vN; void main() { gl_FragColor = vec4(normalize(vN) * 0.5 + 0.5, 1.0); }' }));
    wireShader.position.set(-0.8, 0.35, 0);
    const instanced = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.2, 1), new THREE.MeshPhongMaterial({ color: 0x66ccff, wireframe: true }), 3);
    for (let i = 0; i < 3; i++) instanced.setMatrixAt(i, new THREE.Matrix4().makeTranslation(0.5 + i * 0.45, 0.5 - i * 0.2, 0));
    const hashed = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 0.8), new THREE.MeshStandardMaterial({ color: 0xffaa33, alphaHash: true, opacity: 0.5, roughness: 0.6 }));
    hashed.position.set(0, -0.45, 0.2);
    const behind = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5), new THREE.MeshLambertMaterial({ color: 0x3355ff }));
    behind.position.set(0, -0.45, -0.4);
    const key = new THREE.DirectionalLight(0xffffff, 2.5); key.position.set(1, 2, 3);
    scene.add(wireShader, instanced, hashed, behind, key, new THREE.AmbientLight(0xffffff, 0.4));
    return { scene, camera: camera(THREE) };
  },
  // InstancedMesh.setMorphAt: per-instance morph influences from morphTexture
  // (USE_INSTANCING_MORPH), with instance colors, casting program shadows.
  shaderlib_instanced_morph(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x151515);
    const geometry = new THREE.BoxGeometry(0.35, 0.35, 0.35, 4, 4, 4);
    const p = geometry.attributes.position, spike = new Float32Array(p.count * 3), twist = new Float32Array(p.count * 3);
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i), l = Math.hypot(x, y, z) || 1;
      spike.set([x / l * 0.3, y / l * 0.3, z / l * 0.3], i * 3);
      twist.set([Math.cos(y * 6) * x - Math.sin(y * 6) * z - x, 0, Math.sin(y * 6) * x + Math.cos(y * 6) * z - z], i * 3);
    }
    geometry.morphAttributes.position = [new THREE.BufferAttribute(spike, 3), new THREE.BufferAttribute(twist, 3)];
    geometry.morphTargetsRelative = true;
    const mesh = new THREE.InstancedMesh(geometry, new THREE.MeshStandardMaterial({ roughness: 0.5 }), 4);
    const dummy = new THREE.Mesh(geometry);
    for (let i = 0; i < 4; i++) {
      mesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation((i - 1.5) * 0.65, 0.15, 0));
      mesh.setColorAt(i, new THREE.Color().setHSL(i / 4, 0.7, 0.55));
      dummy.morphTargetInfluences[0] = i / 3; dummy.morphTargetInfluences[1] = 1 - i / 3;
      mesh.setMorphAt(i, dummy);
    }
    mesh.castShadow = true;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(4, 3), new THREE.MeshStandardMaterial({ color: 0x777777 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.35; floor.receiveShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 2.5); sun.position.set(1, 3, 2); sun.castShadow = true; sun.shadow.mapSize.set(512, 512);
    scene.add(mesh, floor, sun, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE, [0, 1, 2.6]) };
  },
  // BatchedMesh through r186's no-multi-draw path: per-draw _gl_DrawID, the
  // batching matrix/indirect-id/color textures, per-object culling and sorting
  // in onBeforeRender, a hidden instance.
  shaderlib_batched_mesh(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x141820);
    const box = new THREE.BoxGeometry(0.3, 0.3, 0.3), ball = new THREE.SphereGeometry(0.2, 16, 8);
    const mesh = new THREE.BatchedMesh(8, 2048, 4096, new THREE.MeshStandardMaterial({ roughness: 0.5 }));
    const ids = [mesh.addGeometry(box), mesh.addGeometry(ball)];
    for (let i = 0; i < 7; i++) {
      const id = mesh.addInstance(ids[i % 2]);
      mesh.setMatrixAt(id, new THREE.Matrix4().compose(new THREE.Vector3((i % 4) * 0.55 - 0.8, i < 4 ? 0.3 : -0.35, (i % 3) * -0.2),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(i * 0.4, i * 0.7, 0)), new THREE.Vector3(1, 1, 1)));
      mesh.setColorAt(id, new THREE.Color().setHSL(i / 7, 0.7, 0.55));
      if (i === 5) mesh.setVisibleAt(id, false);
    }
    const key = new THREE.DirectionalLight(0xffffff, 2.5); key.position.set(1, 2, 3);
    scene.add(mesh, key, new THREE.AmbientLight(0xffffff, 0.4));
    return { scene, camera: camera(THREE) };
  },
  // Authored canvas mipmaps (r186 uploads each level, then turns generation off):
  // a receding plane shows the per-level colors.
  manual_mipmaps(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    const level = (size, color) => { const c = document.createElement('canvas'); c.width = c.height = size; const g = c.getContext('2d');
      g.fillStyle = color; g.fillRect(0, 0, size, size); g.fillStyle = '#fff'; g.fillRect(0, 0, size / 2, size / 2); return c; };
    const colors = ['#f00', '#0f0', '#00f', '#ff0', '#f0f', '#0ff', '#888'];
    const tex = new THREE.CanvasTexture(level(64, colors[0]));
    tex.mipmaps = colors.map((c, i) => level(64 >> i, c));
    tex.repeat.set(8, 8); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.colorSpace = THREE.SRGBColorSpace;
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshBasicMaterial({ map: tex }));
    plane.rotation.x = -Math.PI / 2.3; plane.position.y = -0.6;
    scene.add(plane);
    return { scene, camera: camera(THREE) };
  },
  // InstancedBufferGeometry with ShaderLib materials: renderInstances over
  // instanceCount with an onBeforeCompile instanced offset, and an InstancedMesh
  // over interleaved InstancedBufferGeometry streams.
  shaderlib_instanced_buffer_geometry(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101418);
    const base = new THREE.IcosahedronGeometry(0.18, 1), geometry = new THREE.InstancedBufferGeometry();
    geometry.index = base.index; geometry.attributes.position = base.attributes.position; geometry.attributes.normal = base.attributes.normal;
    geometry.setAttribute('offset', new THREE.InstancedBufferAttribute(new Float32Array([-0.9, 0.4, 0, -0.45, 0.4, 0, 0, 0.4, 0, 0.45, 0.4, 0]), 3));
    geometry.instanceCount = 3;
    const lambert = new THREE.MeshLambertMaterial({ color: 0xff8844 });
    lambert.onBeforeCompile = shader => { shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nattribute vec3 offset;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed += offset;'); };
    const interleaved = new THREE.InterleavedBuffer(new Float32Array([-0.2, -0.2, 0, 0, 0, 1, 0.2, -0.2, 0, 0, 0, 1, 0, 0.25, 0, 0, 0, 1]), 6);
    const tri = new THREE.InstancedBufferGeometry();
    tri.setAttribute('position', new THREE.InterleavedBufferAttribute(interleaved, 3, 0)); tri.setAttribute('normal', new THREE.InterleavedBufferAttribute(interleaved, 3, 3));
    const mesh = new THREE.InstancedMesh(tri, new THREE.MeshBasicMaterial({ color: 0x44ccff, side: THREE.DoubleSide }), 4);
    for (let i = 0; i < 4; i++) mesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation(-0.9 + i * 0.6, -0.4, 0));
    const key = new THREE.DirectionalLight(0xffffff, 2); key.position.set(1, 2, 3);
    scene.add(new THREE.Mesh(geometry, lambert), mesh, key, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE) };
  },
  // ShaderMaterial points: gl_PointSize squares, gl_PointCoord (GL upper-left
  // origin) with discard, per-point size attribute, and a clipped-center point.
  shader_points(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0a14);
    const n = 40, pos = new Float32Array(n * 3), size = new Float32Array(n), col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const a = i / n * Math.PI * 2;
      pos.set([Math.cos(a) * (0.4 + 0.03 * i), Math.sin(a) * 0.8, (i % 5) * 0.1], i * 3);
      size[i] = 4 + (i % 7) * 5; col.set([(i % 3) / 2, ((i + 1) % 4) / 3, 1 - i / n], i * 3);
    }
    pos.set([1.9, 0, 0], 0); // center outside the frustum edge: GL drops the whole point
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(pos, 3))
      .setAttribute('size', new THREE.BufferAttribute(size, 1)).setAttribute('customColor', new THREE.BufferAttribute(col, 3));
    const points = new THREE.Points(g, new THREE.ShaderMaterial({
      vertexShader: `attribute float size; attribute vec3 customColor; varying vec3 vColor;
        void main() { vColor = customColor; gl_PointSize = size; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec3 vColor;
        void main() { vec2 d = gl_PointCoord - vec2(0.5); if (dot(d, d) > 0.25) discard; gl_FragColor = vec4(vColor * (0.6 + gl_PointCoord.y * 0.4), 1.0); }`,
    }));
    scene.add(points);
    return { scene, camera: camera(THREE) };
  },
  // Built-in materials the WebGL surface draws with ShaderLib programs: cube
  // envMap reflection/refraction with each combine op, lightMap, bumpMap.
  shaderlib_maps(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x202020);
    const face = (r, g, b) => {
      const n = 8, d = new Uint8Array(n * n * 4);
      for (let i = 0; i < n * n; i++) { const k = ((i % n) + (i >> 3)) % 2 ? 1 : 0.55; d.set([r * k, g * k, b * k, 255], i * 4); }
      const t = new THREE.DataTexture(d, n, n); t.needsUpdate = true; return t;
    };
    const cube = new THREE.CubeTexture([face(255, 60, 60), face(60, 255, 60), face(60, 60, 255), face(255, 255, 60), face(60, 255, 255), face(255, 60, 255)]);
    cube.needsUpdate = true;
    const refract = cube.clone(); refract.mapping = THREE.CubeRefractionMapping; refract.needsUpdate = true;
    const lightTex = face(255, 200, 120); lightTex.channel = 0;
    const bump = new THREE.DataTexture(Uint8Array.from({ length: 16 * 16 * 4 }, (_, i) => (i % 4 === 3 ? 255 : ((i >> 2) % 16 < 8 ? 40 : 220))), 16, 16); bump.needsUpdate = true;
    const mats = [
      new THREE.MeshBasicMaterial({ color: 0xffffff, envMap: cube }),
      new THREE.MeshLambertMaterial({ color: 0xdddddd, envMap: cube, combine: THREE.MixOperation, reflectivity: 0.6 }),
      new THREE.MeshPhongMaterial({ color: 0xffffff, envMap: refract, refractionRatio: 0.85, combine: THREE.AddOperation, reflectivity: 0.4, shininess: 40 }),
      new THREE.MeshLambertMaterial({ color: 0xffffff, lightMap: lightTex, lightMapIntensity: 1.5 }),
      new THREE.MeshPhongMaterial({ color: 0x88aaff, bumpMap: bump, bumpScale: 4 }),
    ];
    mats.forEach((m, i) => {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.42, 32, 16), m);
      mesh.position.set((i % 3 - 1) * 1.0, i < 3 ? 0.45 : -0.5, 0); mesh.rotation.y = 0.5 + i;
      scene.add(mesh);
    });
    const light = new THREE.DirectionalLight(0xffffff, 2); light.position.set(1, 2, 3);
    scene.add(light, new THREE.AmbientLight(0x404040, 1), new THREE.PointLight(0xff8844, 4, 0, 2));
    return { scene, camera: camera(THREE, [0, 0, 3.4]) };
  },
  // r186 PMREM (PMREMGenerator cube-UV, GGX mips) for MeshStandard/Physical
  // envMaps through ShaderLib programs: a cube source and an equirect source.
  shaderlib_pmrem(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const face = (r, g, b) => {
      const n = 64, d = new Uint8Array(n * n * 4);
      for (let i = 0; i < n * n; i++) {
        const x = i % n, y = i >> 6, k = ((x >> 3) + (y >> 3)) % 2 ? 1 : 0.35, h = 0.5 + 0.5 * (y / n);
        d.set([r * k * h, g * k * h, b * k * h, 255], i * 4);
      }
      const t = new THREE.DataTexture(d, n, n); t.needsUpdate = true; return t;
    };
    const cube = new THREE.CubeTexture([face(255, 80, 80), face(80, 255, 80), face(80, 80, 255), face(255, 255, 80), face(80, 255, 255), face(255, 80, 255)]);
    cube.needsUpdate = true;
    const w = 128, h = 64, pano = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) { const x = i % w, y = (i / w) | 0; pano.set([(x * 2) & 255, y * 4, ((x >> 4) + (y >> 4)) % 2 ? 230 : 40, 255], i * 4); }
    const equirect = new THREE.DataTexture(pano, w, h); equirect.mapping = THREE.EquirectangularReflectionMapping; equirect.needsUpdate = true;
    const mats = [
      new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.05, envMap: cube }),
      new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.45, envMap: cube }),
      new THREE.MeshStandardMaterial({ color: 0xcc8844, metalness: 0.3, roughness: 0.8, envMap: cube, envMapIntensity: 1.5 }),
      new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 1, roughness: 0.2, envMap: equirect, clearcoat: 1 }),
    ];
    mats.forEach((m, i) => {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.42, 48, 24), m);
      mesh.position.set((i % 2) - 0.5, i < 2 ? 0.48 : -0.48, 0);
      scene.add(mesh);
    });
    const light = new THREE.DirectionalLight(0xffffff, 1); light.position.set(1, 2, 3);
    scene.add(light);
    return { scene, camera: camera(THREE, [0, 0, 3.2]) };
  },
  // r186 WebGLShadowMap on the program route: three shadow-casting lights
  // (directional, spot, point cube map), Basic-type-free PCF receivers.
  shaderlib_shadows(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101018);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshPhongMaterial({ color: 0xcccccc }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.7; floor.receiveShadow = true;
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(8, 4), new THREE.MeshStandardMaterial({ color: 0x8899aa, roughness: 0.9 }));
    wall.position.set(0, 1.3, -1.6); wall.receiveShadow = true;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), new THREE.MeshLambertMaterial({ color: 0xff8844 }));
    box.position.set(-0.7, -0.2, 0); box.rotation.y = 0.5; box.castShadow = true; box.receiveShadow = true;
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.3, 0.1, 80, 10), new THREE.MeshStandardMaterial({ color: 0x44aaff, roughness: 0.4 }));
    knot.position.set(0.7, 0.1, 0.2); knot.castShadow = true; knot.receiveShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(2, 4, 2); sun.castShadow = true; sun.shadow.mapSize.set(512, 512);
    const spot = new THREE.SpotLight(0xffeedd, 25, 0, Math.PI / 5, 0.3, 2); spot.position.set(-2, 3, 1.5); spot.castShadow = true; spot.shadow.mapSize.set(512, 512);
    const point = new THREE.PointLight(0x88ff88, 6, 0, 2); point.position.set(0.2, 0.9, 1.0); point.castShadow = true; point.shadow.mapSize.set(256, 256);
    scene.add(floor, wall, box, knot, sun, spot, spot.target, point, new THREE.AmbientLight(0xffffff, 0.15));
    return { scene, camera: camera(THREE, [0, 1.4, 3.6]) };
  },
  // r186 VSM: depth casters, the vsm ShaderMaterial blur pair into
  // shadow.mapPass/shadow.map (RG16F), receivers' Chebyshev lookup; a point
  // light is skipped with r186's warning.
  shaderlib_vsm_shadows(THREE, renderer) {
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.VSMShadowMap;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101018);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshPhongMaterial({ color: 0xcccccc }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.7; floor.receiveShadow = true;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), new THREE.MeshLambertMaterial({ color: 0xff8844 }));
    box.position.set(-0.7, -0.2, 0); box.rotation.y = 0.5; box.castShadow = true; box.receiveShadow = true;
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.3, 0.1, 80, 10), new THREE.MeshStandardMaterial({ color: 0x44aaff, roughness: 0.4 }));
    knot.position.set(0.7, 0.1, 0.2); knot.castShadow = true; knot.receiveShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(2, 4, 2); sun.castShadow = true;
    sun.shadow.mapSize.set(512, 512); sun.shadow.radius = 6; sun.shadow.blurSamples = 12; sun.shadow.bias = -0.0005;
    const spot = new THREE.SpotLight(0xffeedd, 25, 0, Math.PI / 5, 0.3, 2); spot.position.set(-2, 3, 1.5); spot.castShadow = true;
    spot.shadow.mapSize.set(256, 256); spot.shadow.radius = 3;
    const point = new THREE.PointLight(0x88ff88, 4, 0, 2); point.position.set(0.2, 0.9, 1.0); point.castShadow = true;
    scene.add(floor, box, knot, sun, spot, spot.target, point, new THREE.AmbientLight(0xffffff, 0.15));
    return { scene, camera: camera(THREE, [0, 1.4, 3.6]) };
  },
  // Line shadow casters (r186 draws gl.LINES / LINE_STRIP / the loop with the
  // depth material) into directional and spot maps over a lit floor.
  shaderlib_line_shadows(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101018);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0xbbbbbb }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.6; floor.receiveShadow = true;
    const grid = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.8, 0.8, 0.8, 3, 3, 3)), new THREE.LineBasicMaterial({ color: 0xffaa33 }));
    grid.position.set(-0.6, 0.1, 0); grid.castShadow = true;
    const pts = []; for (let i = 0; i <= 40; i++) pts.push(new THREE.Vector3(Math.cos(i * 0.5) * 0.4, i / 40 - 0.4, Math.sin(i * 0.5) * 0.4));
    const helix = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x33ccff }));
    helix.position.set(0.6, 0.1, 0); helix.castShadow = true;
    const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 24 }, (_, i) => new THREE.Vector3(Math.cos(i / 24 * 6.283) * 0.5, 0.6, Math.sin(i / 24 * 6.283) * 0.5))),
      new THREE.LineBasicMaterial({ color: 0x88ff88 }));
    ring.castShadow = true;
    const hatchPoints = []; for (let i = 0; i < 16; i++) hatchPoints.push(new THREE.Vector3(-1 + i * 0.125, 0.25, -1.2), new THREE.Vector3(-1 + i * 0.125, 0.25, 0.9));
    const hatch = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(hatchPoints), new THREE.LineBasicMaterial({ color: 0x444444 }));
    hatch.castShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(1, 4, 1); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024);
    const spot = new THREE.SpotLight(0xffeedd, 20, 0, Math.PI / 4, 0.2, 2); spot.position.set(-1.5, 3, 1); spot.castShadow = true;
    scene.add(floor, grid, helix, ring, hatch, sun, spot, new THREE.AmbientLight(0xffffff, 0.2));
    return { scene, camera: camera(THREE, [0, 1.6, 3.2]) };
  },
  // r186 WebGLClipping on programs: a global plane, local union/intersection
  // planes, clipShadows into two program shadow maps.
  shaderlib_clipping(THREE, renderer) {
    renderer.shadowMap.enabled = true;
    renderer.localClippingEnabled = true;
    renderer.clippingPlanes = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1.4)];
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101018);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshPhongMaterial({ color: 0xcccccc }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.7; floor.receiveShadow = true;
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.35, 0.12, 96, 12), new THREE.MeshStandardMaterial({ color: 0xffaa44, roughness: 0.4, side: THREE.DoubleSide,
      clippingPlanes: [new THREE.Plane(new THREE.Vector3(0, -1, 0), 0.15)], clipShadows: true }));
    knot.position.set(-0.6, 0.1, 0); knot.castShadow = true; knot.receiveShadow = true;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.45, 48, 24), new THREE.MeshPhongMaterial({ color: 0x44aaff, side: THREE.DoubleSide, clipIntersection: true,
      clippingPlanes: [new THREE.Plane(new THREE.Vector3(1, 0, 0), -0.7), new THREE.Plane(new THREE.Vector3(0, 1, 0), 0)] }));
    ball.position.set(0.7, 0, 0.1); ball.castShadow = true; ball.receiveShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(2, 4, 2); sun.castShadow = true; sun.shadow.mapSize.set(512, 512);
    const spot = new THREE.SpotLight(0xffeedd, 20, 0, Math.PI / 5, 0.3, 2); spot.position.set(-2, 3, 1.5); spot.castShadow = true; spot.shadow.mapSize.set(512, 512);
    scene.add(floor, knot, ball, sun, spot, spot.target, new THREE.AmbientLight(0xffffff, 0.2));
    return { scene, camera: camera(THREE, [0, 1.2, 3.4]) };
  },
  // r186 WebGLBackground meshes on the program route: a cube background with
  // rotation/intensity behind an envMapped sphere, and (second scenario) a 2D
  // texture background with a uv transform.
  shaderlib_background_cube(THREE) {
    const scene = new THREE.Scene();
    const face = (r, g, b) => {
      const n = 32, d = new Uint8Array(n * n * 4);
      for (let i = 0; i < n * n; i++) { const k = ((i % n >> 2) + (i >> 7)) % 2 ? 1 : 0.4; d.set([r * k, g * k, b * k, 255], i * 4); }
      const t = new THREE.DataTexture(d, n, n); t.needsUpdate = true; return t;
    };
    const cube = new THREE.CubeTexture([face(255, 90, 90), face(90, 255, 90), face(90, 90, 255), face(255, 255, 90), face(90, 255, 255), face(255, 90, 255)]);
    cube.colorSpace = THREE.SRGBColorSpace; cube.needsUpdate = true;
    scene.background = cube; scene.backgroundIntensity = 0.8; scene.backgroundRotation.set(0.2, 0.6, 0);
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(0.7, 48, 24), new THREE.MeshBasicMaterial({ envMap: cube })));
    return { scene, camera: camera(THREE, [0.6, 0.4, 3]) };
  },
  shaderlib_background_texture(THREE) {
    const scene = new THREE.Scene();
    const n = 64, d = new Uint8Array(n * n * 4);
    for (let i = 0; i < n * n; i++) { const x = i % n, y = i >> 6; d.set([x * 4, y * 4, ((x >> 3) + (y >> 3)) % 2 ? 220 : 40, 255], i * 4); }
    const t = new THREE.DataTexture(d, n, n); t.colorSpace = THREE.SRGBColorSpace; t.repeat.set(2, 1); t.wrapS = THREE.RepeatWrapping; t.needsUpdate = true;
    scene.background = t;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.8, 0.8), new THREE.MeshNormalMaterial()); box.rotation.set(0.4, 0.6, 0);
    scene.add(box);
    return { scene, camera: camera(THREE, [0, 0, 3]) };
  },
  // WebGLRenderer in-shader tone mapping (per material, before blending and
  // sRGB encoding): ACES with a transparent blend and a toneMapped:false draw.
  shaderlib_tone_mapping(THREE, renderer) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.4;
    renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x203040);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0xbbbbbb, roughness: 0.8 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.6; floor.receiveShadow = true;
    const hot = new THREE.Mesh(new THREE.SphereGeometry(0.4, 40, 20), new THREE.MeshStandardMaterial({ color: 0xff8844, emissive: 0xff4400, emissiveIntensity: 2, roughness: 0.3 }));
    hot.position.set(-0.7, 0, 0); hot.castShadow = true;
    const glass = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.7, 0.7), new THREE.MeshPhongMaterial({ color: 0x66aaff, transparent: true, opacity: 0.5, shininess: 80 }));
    glass.position.set(0.5, 0, 0.3); glass.rotation.set(0.3, 0.5, 0); glass.castShadow = true;
    const flat = new THREE.Mesh(new THREE.PlaneGeometry(0.6, 0.6), new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false }));
    flat.position.set(0.9, 0.7, -0.6);
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(1, 3, 2); sun.castShadow = true; sun.shadow.mapSize.set(512, 512);
    scene.add(floor, hot, glass, flat, sun, new THREE.HemisphereLight(0x8899ff, 0x332211, 1.2));
    return { scene, camera: camera(THREE, [0, 1, 3.2]) };
  },
  // r186 WebGLCubeRenderTarget.fromEquirectangularTexture (CubeCamera faces,
  // generated mips) for an equirect background and a Phong equirect envMap.
  shaderlib_equirect_cube(THREE) {
    const scene = new THREE.Scene();
    const w = 128, h = 64, d = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) { const x = i % w, y = (i / w) | 0; d.set([(x * 2) & 255, 255 - y * 4, ((x >> 3) + (y >> 3)) % 2 ? 220 : 50, 255], i * 4); }
    const pano = new THREE.DataTexture(d, w, h); pano.mapping = THREE.EquirectangularReflectionMapping; pano.colorSpace = THREE.SRGBColorSpace;
    pano.magFilter = THREE.LinearFilter; pano.minFilter = THREE.LinearMipmapLinearFilter; pano.generateMipmaps = true; pano.needsUpdate = true;
    scene.background = pano;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.6, 48, 24), new THREE.MeshPhongMaterial({ color: 0xffffff, envMap: pano, reflectivity: 0.8, shininess: 60 }));
    scene.add(ball, new THREE.DirectionalLight(0xffffff, 1.5), new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE, [0.8, 0.3, 2.6]) };
  },
  // Skinning on the program route (bone texture texelFetch, bindMatrix) under
  // in-shader tone mapping, casting into a program shadow map.
  shaderlib_skinning(THREE, renderer) {
    renderer.toneMapping = THREE.AgXToneMapping; renderer.shadowMap.enabled = true;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x202028);
    const height = 1.6, segments = 8, geometry = new THREE.CylinderGeometry(0.15, 0.15, height, 16, segments * 2, false);
    const position = geometry.attributes.position, skinIndex = [], skinWeight = [], v = new THREE.Vector3();
    for (let i = 0; i < position.count; i++) {
      v.fromBufferAttribute(position, i);
      const y = v.y + height / 2, w = Math.min(1, Math.max(0, y / height));
      skinIndex.push(0, 1, 0, 0); skinWeight.push(1 - w, w, 0, 0);
    }
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndex, 4));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeight, 4));
    const root = new THREE.Bone(), tip = new THREE.Bone();
    root.position.y = -height / 2; tip.position.y = height; root.add(tip);
    const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshStandardMaterial({ color: 0xff9955, roughness: 0.5 }));
    mesh.add(root); mesh.bind(new THREE.Skeleton([root, tip]));
    tip.rotation.z = 0.9; root.rotation.x = 0.3; mesh.castShadow = true;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(5, 5), new THREE.MeshStandardMaterial({ color: 0xaaaaaa }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.9; floor.receiveShadow = true;
    const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(1.5, 3, 1); sun.castShadow = true;
    scene.add(mesh, floor, sun, new THREE.AmbientLight(0xffffff, 0.4));
    return { scene, camera: camera(THREE, [0, 0.6, 3.2]) };
  },
  // WebGLMorphtargets on the program route: position/normal morph texture,
  // influences, relative and absolute targets, under in-shader tone mapping.
  shaderlib_morph(THREE, renderer) {
    renderer.toneMapping = THREE.NeutralToneMapping;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x182030);
    const geometry = new THREE.BoxGeometry(0.8, 0.8, 0.8, 8, 8, 8), p = geometry.attributes.position;
    const sphere = [], twist = [], v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const s = v.clone().normalize().multiplyScalar(0.55); sphere.push(s.x, s.y, s.z);
      const a = v.y * 2; twist.push(v.x * Math.cos(a) - v.z * Math.sin(a), v.y * 1.3, v.x * Math.sin(a) + v.z * Math.cos(a));
    }
    geometry.morphAttributes.position = [new THREE.Float32BufferAttribute(sphere, 3), new THREE.Float32BufferAttribute(twist, 3)];
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x66ccff, roughness: 0.35 }));
    mesh.morphTargetInfluences = [0.55, 0.3]; mesh.rotation.set(0.4, 0.6, 0); mesh.position.x = -0.55;
    const rel = new THREE.BufferGeometry().copy(geometry); rel.morphTargetsRelative = true;
    rel.morphAttributes.position = [new THREE.Float32BufferAttribute(sphere.map(x => x * 0.4), 3)];
    const mesh2 = new THREE.Mesh(rel, new THREE.MeshLambertMaterial({ color: 0xffaa66 }));
    mesh2.morphTargetInfluences = [0.8]; mesh2.position.x = 0.6; mesh2.rotation.set(0.2, -0.5, 0);
    const sun = new THREE.DirectionalLight(0xffffff, 2.5); sun.position.set(1, 2, 3);
    scene.add(mesh, mesh2, sun, new THREE.AmbientLight(0xffffff, 0.4));
    return { scene, camera: camera(THREE, [0, 0.4, 3]) };
  },
  many_lights(THREE) { return manyLights(THREE, 9); },
  many_lights_64(THREE) { return manyLights(THREE, 64); },
  // RectAreaLight (LTC tables) and a projected spot-light map: lights only the
  // r186 programs shade, so lit materials take the program route.
  shaderlib_area_lights(THREE) {
    THREE.RectAreaLightUniformsLib.init();
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050508);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0x808080, roughness: 0.2, metalness: 0 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.6;
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(0.3, 0.1, 96, 12), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3, metalness: 0.1 }));
    const red = new THREE.RectAreaLight(0xff3333, 6, 0.6, 1.4); red.position.set(-0.9, 0.1, -0.6); red.lookAt(0, 0, 0);
    const blue = new THREE.RectAreaLight(0x3355ff, 6, 0.6, 1.4); blue.position.set(0.9, 0.1, -0.6); blue.lookAt(0, 0, 0);
    const n = 16, d = new Uint8Array(n * n * 4);
    for (let i = 0; i < n * n; i++) d.set(((i % n) >> 2) % 2 ^ ((i >> 6) % 2) ? [255, 230, 120, 255] : [40, 60, 255, 255], i * 4);
    const map = new THREE.DataTexture(d, n, n); map.colorSpace = THREE.SRGBColorSpace; map.needsUpdate = true;
    const spot = new THREE.SpotLight(0xffffff, 30, 0, Math.PI / 6, 0.2, 2); spot.position.set(0.5, 2.5, 1.2); spot.map = map;
    scene.add(floor, knot, red, blue, spot, spot.target);
    return { scene, camera: camera(THREE, [0, 0.9, 2.8]) };
  },
  // material.onBeforeCompile on the program route: a chunk rewrite plus an added
  // uniform, run once per program on the uniforms that are later packed.
  shaderlib_before_compile(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101820);
    const material = new THREE.MeshStandardMaterial({ color: 0x88ddff, roughness: 0.4 });
    material.onBeforeCompile = (shader) => {
      shader.uniforms.twist = { value: 1.7 };
      shader.vertexShader = 'uniform float twist;\n' + shader.vertexShader.replace('#include <begin_vertex>',
        '#include <begin_vertex>\nfloat a = position.y * twist; transformed.xz = mat2(cos(a), -sin(a), sin(a), cos(a)) * transformed.xz;');
    };
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.6, 1.4, 0.6, 4, 24, 4), material);
    mesh.rotation.x = 0.3;
    const sun = new THREE.DirectionalLight(0xffffff, 2.5); sun.position.set(1, 2, 3);
    scene.add(mesh, sun, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE, [0, 0.3, 2.8]) };
  },
  // Sprites through their SpriteMaterial program: map, rotation, center,
  // screen-space size (sizeAttenuation false), and a LineLoop (gl.LINE_LOOP).
  shaderlib_sprites(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x203040);
    const n = 16, d = new Uint8Array(n * n * 4);
    for (let i = 0; i < n * n; i++) { const x = i % n - 7.5, y = (i >> 4) - 7.5, r = Math.hypot(x, y); d.set([255, 200 - r * 10, 80, r < 7 ? 255 : 0], i * 4); }
    const map = new THREE.DataTexture(d, n, n); map.colorSpace = THREE.SRGBColorSpace; map.needsUpdate = true;
    const a = new THREE.Sprite(new THREE.SpriteMaterial({ map, rotation: 0.6 })); a.position.set(-0.6, 0.2, 0); a.scale.set(0.8, 0.5, 1);
    const b = new THREE.Sprite(new THREE.SpriteMaterial({ color: 0x66ff99, sizeAttenuation: false })); b.position.set(0.6, -0.1, 0.5); b.scale.set(0.15, 0.15, 1); b.center.set(0, 1);
    const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 12 }, (_, i) => new THREE.Vector3(Math.cos(i / 2) * 0.9, Math.sin(i / 2) * 0.6, -0.3))), new THREE.LineBasicMaterial({ color: 0xffffff }));
    scene.add(a, b, ring);
    return { scene, camera: camera(THREE, [0, 0, 2.5]) };
  },
  // sampler3D (Data3DTexture, linear) and sampler2DArray (DataArrayTexture,
  // nearest) read by GLSL3 ShaderMaterials; texels with alpha < 1 check the
  // r186 alpha:true canvas compositing.
  shader_volume_textures(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const n = 8, vol = new Uint8Array(n * n * n);
    for (let i = 0; i < vol.length; i++) { const x = i % n, y = (i >> 3) % n, z = i >> 6; vol[i] = ((x ^ y ^ z) & 1) * 200 + z * 7; }
    const tex3d = new THREE.Data3DTexture(vol, n, n, n); tex3d.format = THREE.RedFormat; tex3d.minFilter = tex3d.magFilter = THREE.LinearFilter; tex3d.needsUpdate = true;
    const layers = new Uint8Array(4 * 4 * 3 * 4);
    for (let l = 0; l < 3; l++) for (let i = 0; i < 16; i++) layers.set([l === 0 ? 255 : 30, l === 1 ? 255 : 30, l === 2 ? 255 : 30, 255].map(c => i % 2 ? c : Math.round(c / 3)), (l * 16 + i) * 4);
    const array = new THREE.DataArrayTexture(layers, 4, 4, 3); array.needsUpdate = true;
    const vs = 'out vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }';
    const a = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1), new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { vol: { value: tex3d } }, vertexShader: vs,
      fragmentShader: 'precision highp sampler3D; uniform sampler3D vol; in vec2 vUv; out vec4 color; void main() { float v = texture(vol, vec3(vUv, 0.6)).r; color = vec4(v, v * 0.6, 1.0 - v, 1.0); }' }));
    a.position.x = -0.62;
    const b = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1), new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { layers: { value: array } }, vertexShader: vs,
      fragmentShader: 'precision highp sampler2DArray; uniform sampler2DArray layers; in vec2 vUv; out vec4 color; void main() { color = texture(layers, vec3(vUv, floor(vUv.x * 3.0))); }' }));
    b.position.x = 0.62;
    scene.add(a, b);
    return { scene, camera: camera(THREE, [0, 0, 2]) };
  },
  // Indexed GL points (one point per index, draw range) with morph targets.
  shaderlib_indexed_points(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const geometry = new THREE.SphereGeometry(0.7, 16, 10), p = geometry.attributes.position, morph = [];
    for (let i = 0; i < p.count; i++) morph.push(p.getX(i) * 0.6, p.getY(i) * 0.2, p.getZ(i) * 0.6);
    geometry.morphAttributes.position = [new THREE.Float32BufferAttribute(morph, 3)];
    geometry.setDrawRange(30, 400);
    const points = new THREE.Points(geometry, new THREE.PointsMaterial({ color: 0xffcc66, size: 5, sizeAttenuation: false }));
    points.morphTargetInfluences = [0.7]; points.rotation.set(0.5, 0.3, 0);
    scene.add(points);
    return { scene, camera: camera(THREE, [0, 0, 2.2]) };
  },
  // MeshPhysicalMaterial extensions via ShaderLib programs (WebGL surface), and a
  // nearest-sampled float32 DataTexture read by a ShaderMaterial.
  // r186 renderTransmissionPass: opaque objects and a background color into the
  // mipmapped HDR transmission target, a DoubleSide transmissive back-face pass,
  // then rough/smooth/thick transmissive spheres sampling it.
  shaderlib_transmission(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x203040);
    const stripes = new Uint8Array(16 * 16 * 4);
    for (let i = 0; i < 256; i++) stripes.set(((i >> 1) & 1) ^ ((i >> 5) & 1) ? [255, 200, 60, 255] : [40, 90, 200, 255], i * 4);
    const tex = new THREE.DataTexture(stripes, 16, 16); tex.colorSpace = THREE.SRGBColorSpace; tex.needsUpdate = true;
    const back = new THREE.Mesh(new THREE.PlaneGeometry(4, 2.4), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8 }));
    back.position.z = -1.2;
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.5), new THREE.MeshLambertMaterial({ color: 0xff3355 }));
    box.position.set(0, -0.2, -0.6); box.rotation.set(0.4, 0.6, 0);
    const glass = [
      new THREE.MeshPhysicalMaterial({ color: 0xffffff, transmission: 1, roughness: 0.05, ior: 1.5, thickness: 0.6 }),
      new THREE.MeshPhysicalMaterial({ color: 0xccffcc, transmission: 1, roughness: 0.45, ior: 1.3, thickness: 0.3, side: THREE.DoubleSide }),
      new THREE.MeshPhysicalMaterial({ color: 0xffffff, transmission: 0.9, roughness: 0.15, thickness: 1.2, attenuationColor: new THREE.Color(0xff8844), attenuationDistance: 0.8 }),
    ];
    glass.forEach((m, i) => {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.42, 40, 20), m);
      mesh.position.set((i - 1) * 1.0, 0.1, 0.2);
      scene.add(mesh);
    });
    const key = new THREE.DirectionalLight(0xffffff, 2); key.position.set(1, 2, 3);
    scene.add(back, box, key, new THREE.AmbientLight(0xffffff, 0.6));
    return { scene, camera: camera(THREE, [0, 0, 3.2]) };
  },
  // PMREMGenerator.fromScene with a bare Mesh root (r186 renders any Object3D),
  // as webgl_animation_keyframes does with its Sky: a BackSide gradient shell.
  shaderlib_pmrem_mesh_root(THREE, renderer) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101010);
    const shell = new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false,
      vertexShader: 'varying vec3 vDir; void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'varying vec3 vDir; void main() { float h = vDir.y * 0.5 + 0.5; gl_FragColor = vec4(mix(vec3(0.6, 0.3, 0.1), vec3(0.3, 0.6, 1.2), h) + step(0.9, vDir.x) * 2.0, 1.0); }' }));
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(shell).texture;
    [[0.05, -0.5], [0.5, 0.5]].forEach(([roughness, x]) => {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.45, 48, 24), new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness }));
      mesh.position.x = x; scene.add(mesh);
    });
    return { scene, camera: camera(THREE, [0, 0, 3]) };
  },
  shaderlib_physical(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x181818);
    const mats = [
      new THREE.MeshPhysicalMaterial({ color: 0xaa2222, roughness: 0.6, clearcoat: 1, clearcoatRoughness: 0.1 }),
      new THREE.MeshPhysicalMaterial({ color: 0x223355, roughness: 0.8, sheen: 1, sheenColor: new THREE.Color(0xffaa55), sheenRoughness: 0.4 }),
      new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 0.2, roughness: 0.3, iridescence: 1, iridescenceIOR: 1.4, iridescenceThicknessRange: [200, 600] }),
      new THREE.MeshPhysicalMaterial({ color: 0x88cc88, roughness: 0.35, ior: 1.8, specularIntensity: 0.7, specularColor: new THREE.Color(0xff8888) }),
    ];
    mats.forEach((m, i) => {
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.4, 40, 20), m);
      mesh.position.set((i % 2) * 1.0 - 0.5 - (i < 2 ? 0.45 : -0.45), i < 2 ? 0.45 : -0.45, 0);
      scene.add(mesh);
    });
    const data = new Float32Array(4 * 4 * 4);
    for (let i = 0; i < 16; i++) data.set([i / 15, 1 - i / 15, (i % 3) / 2, 1], i * 4);
    const ft = new THREE.DataTexture(data, 4, 4, THREE.RGBAFormat, THREE.FloatType); ft.needsUpdate = true;
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(0.5, 0.5), new THREE.ShaderMaterial({ uniforms: { t: { value: ft } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main() { gl_FragColor = texture2D(t, vUv); }' }));
    quad.position.set(1.3, 0.9, 0);
    const key = new THREE.DirectionalLight(0xffffff, 2.5); key.position.set(2, 3, 4);
    scene.add(quad, key, new THREE.HemisphereLight(0x8899aa, 0x332211, 0.8), new THREE.PointLight(0x66aaff, 5, 0, 2));
    return { scene, camera: camera(THREE, [0, 0, 3.4]) };
  },
  // Per-axis normalScale on the derivative tangent frame (GLTFLoader sets y=-1 when
  // geometry has no tangents) and a flat-shaded lit mesh with no normal attribute.
  normal_scale_and_flat(THREE) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x202028);
    const size = 32, data = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const nx = 0.6 * Math.sin((2 * Math.PI * x) / 8), ny = 0.6 * Math.sin((2 * Math.PI * y) / 16);
      const nz = Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny)), i = (y * size + x) * 4;
      data.set([(nx * 0.5 + 0.5) * 255, (ny * 0.5 + 0.5) * 255, (nz * 0.5 + 0.5) * 255, 255], i);
    }
    const normalMap = new THREE.DataTexture(data, size, size);
    normalMap.needsUpdate = true;
    [[1, 1], [1, -1], [0.5, 2]].forEach(([sx, sy], i) => {
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshStandardMaterial({ color: 0xbbbbbb, roughness: 0.5, normalMap, normalScale: new THREE.Vector2(sx, sy) }));
      plane.position.set((i - 1) * 1.0, 0.45, 0); plane.rotation.x = -0.3;
      scene.add(plane);
    });
    const geometry = new THREE.IcosahedronGeometry(0.4, 0);
    geometry.deleteAttribute('normal');
    const flat = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: 0x55aa77, flatShading: true }));
    flat.position.set(0, -0.6, 0); flat.rotation.set(0.4, 0.6, 0);
    const light = new THREE.DirectionalLight(0xffffff, 3); light.position.set(-1, 2, 2);
    scene.add(flat, light, new THREE.AmbientLight(0xffffff, 0.3));
    return { scene, camera: camera(THREE) };
  },
};
// Child frustums see objects outside the parent's view. Asymmetric top-left
// viewports and different layers make a wrong origin, DPR, camera or clear
// visible in the unchanged upstream/candidate pixel comparison.
function arrayCameraScene(THREE, renderer, pixelRatio) {
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(320 / pixelRatio, 240 / pixelRatio, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x172331);
  const geometry = new THREE.BoxGeometry(0.8, 1.2, 0.6);
  for (const [x, layer, color] of [[-4, 1, 0xff7733], [4, 2, 0x33aaff]]) {
    const mesh = new THREE.Mesh(geometry, new THREE.MeshPhongMaterial({color, shininess: 35}));
    mesh.position.set(x, 0.1, 0); mesh.rotation.set(0.25, 0.6, 0.1);
    mesh.layers.set(layer); scene.add(mesh);
    const marker = new THREE.Mesh(new THREE.SphereGeometry(0.25, 24, 12),
      new THREE.MeshBasicMaterial({color: 0xffdd55}));
    marker.position.set(x + 0.7, -0.45, 0.25); marker.layers.set(layer); scene.add(marker);
  }
  const light = new THREE.DirectionalLight(0xffffff, 2);
  light.position.set(2, 3, 5); light.layers.enableAll();
  const ambient = new THREE.AmbientLight(0xffffff, 0.5); ambient.layers.enableAll();
  scene.add(light, ambient);
  const left = new THREE.PerspectiveCamera(45, 150 / 180, 0.1, 30);
  left.position.set(-3.4, 0.8, 3.4); left.lookAt(-4, 0, 0); left.layers.set(1);
  left.viewport = new THREE.Vector4(8, 12, 150, 180).multiplyScalar(1 / pixelRatio);
  left.updateMatrixWorld();
  const right = new THREE.OrthographicCamera(-1.4, 1.4, 1.05, -1.05, 0.1, 30);
  right.position.set(3.4, -0.3, 3.4); right.lookAt(4, 0, 0); right.layers.set(2);
  right.viewport = new THREE.Vector4(170, 90, 140, 105).multiplyScalar(1 / pixelRatio);
  right.updateMatrixWorld();
  const array = new THREE.ArrayCamera([left, right]);
  array.layers.enableAll(); array.position.z = 3; array.updateMatrixWorld();
  return {scene, camera: array};
}
function manyLights(THREE, count) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x102030);
  scene.add(new THREE.Mesh(new THREE.SphereGeometry(.85, 48, 32),
    new THREE.MeshStandardMaterial({color: 0xe8e8e8, roughness: .65})));
  // Only the last lamp contributes blue. Dropping the tail is visible.
  for (let i = 0; i < count; i++) {
    const last = i === count - 1;
    const lamp = new THREE.PointLight(last ? 0x0044ff : 0xff4400, last ? 6 : 3.6 / (count - 1), 5);
    lamp.position.set(1.4 * Math.cos(i), 1.4 * Math.sin(i), 1.6);
    scene.add(lamp);
  }
  return { scene, camera: camera(THREE, [0, 0, 3]) };
}

function camera(THREE, position = [0, 0, 3.2]) {
  const c = new THREE.PerspectiveCamera(50, 320 / 240, 0.1, 50);
  c.position.set(...position); c.lookAt(0, 0, 0);
  return c;
}
