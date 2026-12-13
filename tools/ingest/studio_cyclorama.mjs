/**
 * EXPLICIT OPT-IN (`--visual-staging ground`, `isParity: false`) Shadow- &
 * Reflection-Receiving Studio Void Cyclorama (`F3D-VQ2.25`).
 *
 * Strictly dormant by default and strictly inactive under `--visual-preset parity`.
 * NEVER inserts a mesh into `scene.children`, raycast BVH, or glTF exports; renders a
 * single renderer-private radially faded studio sweep quad tangent to `worldBounds.min.y`
 * only when explicitly requested AND bounds heuristics confirm no supporting floor mesh
 * already exists below the hero geometry.
 *
 * Honesty & Parity Contract:
 * Records explicit status in `renderer.info.f3d.visualPreset.staging.ground` with
 * `isParity: false, allowParityBenchmarkClaim: false`.
 */

export const STUDIO_CYCLORAMA_POLICY = Object.freeze({
  optInOnly: true,
  defaultEnabled: false,
  isParity: false,
  allowParityBenchmarkClaim: false,
  mutatesSceneChildren: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

/**
 * Inspects scene mesh bounding boxes (read-only!) to determine whether an authored
 * supporting floor already exists and, if not, computes the renderer-private studio
 * cyclorama quad geometry transform tangent to `minY`.
 *
 * @param {{
 *   visualPreset?: string,
 *   stagingGround?: boolean,
 *   meshBounds?: Array<{ min: [number, number, number], max: [number, number, number], isFloorCandidate?: boolean }>,
 *   backgroundRgb?: [number, number, number],
 *   groundRgb?: [number, number, number],
 *   roughness?: number,
 * }} options
 */
export function evaluateStudioGroundStaging({
  visualPreset = 'parity',
  stagingGround = false,
  meshBounds = [],
  backgroundRgb = [0.06, 0.08, 0.11],
  groundRgb = [0.22, 0.24, 0.28],
  roughness = 0.62,
} = {}) {
  const lower = String(visualPreset ?? 'parity').toLowerCase();
  const isParity = lower === 'parity';
  const inactive = (reason, existingFloorDetected = false) => ({
    active: false,
    requested: Boolean(stagingGround),
    isParity,
    allowParityBenchmarkClaim: isParity,
    mutatesSceneChildren: false,
    existingFloorDetected,
    reason,
    plane: null,
    telemetry: {
      enabled: false,
      requested: Boolean(stagingGround),
      existingFloorDetected,
      reason,
      isParity,
      allowParityBenchmarkClaim: isParity,
    },
  });

  if (isParity) return inactive('strictly inactive under parity preset');
  if (lower !== 'studio' && lower !== 'cinematic') {
    return inactive(`unrecognized visual preset '${visualPreset}'`);
  }
  if (!stagingGround) {
    return inactive('dormant by default: pass --visual-staging ground to enable');
  }

  // Filter finite non-empty mesh bounds without mutating any caller object.
  const valid = [];
  for (const b of meshBounds) {
    if (!b || !b.min || !b.max) continue;
    const [minX, minY, minZ] = b.min;
    const [maxX, maxY, maxZ] = b.max;
    if (
      !Number.isFinite(minX) || !Number.isFinite(minY) || !Number.isFinite(minZ) ||
      !Number.isFinite(maxX) || !Number.isFinite(maxY) || !Number.isFinite(maxZ) ||
      maxX < minX || maxY < minY || maxZ < minZ
    ) continue;
    valid.push({ minX, minY, minZ, maxX, maxY, maxZ });
  }
  if (valid.length === 0) {
    return inactive('no finite mesh bounds available to ground');
  }

  let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
  let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;
  for (const b of valid) {
    if (b.minX < sMinX) sMinX = b.minX;
    if (b.minY < sMinY) sMinY = b.minY;
    if (b.minZ < sMinZ) sMinZ = b.minZ;
    if (b.maxX > sMaxX) sMaxX = b.maxX;
    if (b.maxY > sMaxY) sMaxY = b.maxY;
    if (b.maxZ > sMaxZ) sMaxZ = b.maxZ;
  }

  const sceneSpanX = Math.max(sMaxX - sMinX, 1e-4);
  const sceneSpanY = Math.max(sMaxY - sMinY, 1e-4);
  const sceneSpanZ = Math.max(sMaxZ - sMinZ, 1e-4);
  const sceneDiag = Math.hypot(sceneSpanX, sceneSpanY, sceneSpanZ);

  // Floor-absence heuristic: a mesh is an authored supporting floor if it sits at the bottom
  // of the scene (minY within 5% of scene height from sMinY), is thin vertically (dy < 8% of
  // its horizontal extent), and spans at least 2.25x the horizontal area of the remaining objects
  // (or >= 75% of the entire scene XZ footprint when there are >= 2 meshes).
  let existingFloorDetected = false;
  if (valid.length >= 2) {
    const totalArea = sceneSpanX * sceneSpanZ;
    for (let i = 0; i < valid.length; i++) {
      const b = valid[i];
      const dx = Math.max(b.maxX - b.minX, 0);
      const dy = Math.max(b.maxY - b.minY, 0);
      const dz = Math.max(b.maxZ - b.minZ, 0);
      const horizMax = Math.max(dx, dz, 1e-4);
      const nearBottom = (b.minY - sMinY) <= Math.max(0.05 * sceneSpanY, 0.05);
      const isFlatSlab = dy <= 0.08 * horizMax;
      const area = dx * dz;
      // Compute horizontal area of all other meshes
      let oMinX = Infinity, oMaxX = -Infinity, oMinZ = Infinity, oMaxZ = -Infinity;
      for (let j = 0; j < valid.length; j++) {
        if (j === i) continue;
        if (valid[j].minX < oMinX) oMinX = valid[j].minX;
        if (valid[j].maxX > oMaxX) oMaxX = valid[j].maxX;
        if (valid[j].minZ < oMinZ) oMinZ = valid[j].minZ;
        if (valid[j].maxZ > oMaxZ) oMaxZ = valid[j].maxZ;
      }
      const otherArea = Math.max(oMaxX - oMinX, 1e-3) * Math.max(oMaxZ - oMinZ, 1e-3);
      if (nearBottom && isFlatSlab && (area >= 2.25 * otherArea || area >= 0.75 * totalArea)) {
        existingFloorDetected = true;
        break;
      }
    }
  } else {
    // Single mesh that is itself a wide flat ground plane (dy < 2% of horizontal span)
    const b = valid[0];
    const dx = b.maxX - b.minX, dy = b.maxY - b.minY, dz = b.maxZ - b.minZ;
    if (dy <= 0.02 * Math.max(dx, dz, 1e-4) && dx > 1e-3 && dz > 1e-3) {
      existingFloorDetected = true;
    }
  }

  if (existingFloorDetected) {
    return inactive('authored supporting floor detected below hero bounds: skipping cyclorama', true);
  }

  const centerX = 0.5 * (sMinX + sMaxX);
  const centerZ = 0.5 * (sMinZ + sMaxZ);
  const planeY = sMinY - Math.max(1e-4, sceneDiag * 1e-4);
  const fadeRadius = Math.max(3.5 * sceneDiag, 4.0);
  const halfExtent = fadeRadius * 1.15;

  const plane = {
    center: [centerX, planeY, centerZ],
    halfExtent,
    fadeInnerRadius: fadeRadius * 0.28,
    fadeOuterRadius: fadeRadius,
    backgroundRgb: [backgroundRgb[0], backgroundRgb[1], backgroundRgb[2]],
    groundRgb: [groundRgb[0], groundRgb[1], groundRgb[2]],
    roughness: Math.max(0.08, Math.min(1.0, roughness)),
  };

  return {
    active: true,
    requested: true,
    isParity: false,
    allowParityBenchmarkClaim: false,
    mutatesSceneChildren: false,
    existingFloorDetected: false,
    reason: 'active: renderer-private studio cyclorama tangent to worldBounds.min.y',
    plane,
    telemetry: {
      enabled: true,
      requested: true,
      existingFloorDetected: false,
      planeY,
      fadeRadius,
      mutatesSceneChildren: false,
      isParity: false,
      allowParityBenchmarkClaim: false,
    },
  };
}

/**
 * Generates vertex positions for the 2-triangle renderer-private studio cyclorama quad (never added to scene.children).
 */
export function buildCycloramaQuadVertices(plane) {
  const [cx, y, cz] = plane.center;
  const h = plane.halfExtent;
  // Two CCW triangles facing +Y
  return new Float32Array([
    cx - h, y, cz + h,
    cx + h, y, cz + h,
    cx + h, y, cz - h,
    cx - h, y, cz + h,
    cx + h, y, cz - h,
    cx - h, y, cz - h,
  ]);
}

/**
 * WGSL shader for the renderer-private radially faded studio void cyclorama catching
 * shadow-map occlusion, subtle grazing reflection, and smooth blend to background.
 */
export const STUDIO_CYCLORAMA_WGSL = /* wgsl */ `
struct CycloramaUniforms {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
  center_radius: vec4<f32>,   // (cx, y, cz, fade_outer_radius)
  cam_inner: vec4<f32>,       // (cam.xyz, fade_inner_radius)
  ground_rough: vec4<f32>,    // (ground_rgb, roughness)
  bg_shadow: vec4<f32>,       // (bg_rgb, shadow_strength)
  light_dir: vec4<f32>,       // (to_light.xyz, light_intensity)
}
@group(0) @binding(0) var<uniform> cyc: CycloramaUniforms;
@group(0) @binding(1) var shadow_depth: texture_depth_2d;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_p: vec3<f32>,
}

@vertex fn vs_cyc(@location(0) p: vec3<f32>) -> VOut {
  var o: VOut;
  o.pos = cyc.view_proj * vec4<f32>(p, 1.0);
  o.world_p = p;
  return o;
}

@fragment fn fs_cyc(inp: VOut) -> @location(0) vec4<f32> {
  let dx = inp.world_p.x - cyc.center_radius.x;
  let dz = inp.world_p.z - cyc.center_radius.z;
  let dist = sqrt(dx * dx + dz * dz);
  let r_in = max(cyc.cam_inner.w, 0.01);
  let r_out = max(cyc.center_radius.w, r_in + 0.05);
  let radial_fade = 1.0 - smoothstep(r_in, r_out, dist);

  // 5-tap PCF soft shadow lookup from scene shadow depth
  let lclip = cyc.light_vp * vec4<f32>(inp.world_p + vec3<f32>(0.0, 0.015, 0.0), 1.0);
  var shadow_vis = 1.0;
  if (lclip.w > 1e-5) {
    let lndc = lclip.xyz / lclip.w;
    let luv = vec2<f32>(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
    if (all(luv >= vec2<f32>(0.0)) && all(luv <= vec2<f32>(1.0)) && lndc.z >= 0.0 && lndc.z <= 1.0) {
      let dims = vec2<f32>(textureDimensions(shadow_depth));
      let max_c = vec2<i32>(dims) - vec2<i32>(1);
      let base_tc = vec2<i32>(luv * dims);
      var vis_sum = 0.0;
      let offsets = array<vec2<i32>, 5>(
        vec2<i32>(0, 0), vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2)
      );
      for (var i = 0; i < 5; i++) {
        let tc = clamp(base_tc + offsets[i], vec2<i32>(0), max_c);
        let d = textureLoad(shadow_depth, tc, 0);
        vis_sum += select(0.0, 1.0, lndc.z - 0.004 <= d);
      }
      shadow_vis = mix(1.0, vis_sum * 0.2, clamp(cyc.bg_shadow.w, 0.0, 1.0));
    }
  }

  let n = vec3<f32>(0.0, 1.0, 0.0);
  let v = normalize(cyc.cam_inner.xyz - inp.world_p);
  let l = normalize(cyc.light_dir.xyz);
  let h = normalize(l + v);
  let nl = max(dot(n, l), 0.0);
  let nh = max(dot(n, h), 0.0);
  let nv = max(dot(n, v), 0.0);
  let rough = clamp(cyc.ground_rough.w, 0.08, 1.0);
  let spec_pow = mix(96.0, 4.0, rough);
  let fres = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
  let spec = fres * pow(nh, spec_pow) * (1.0 - rough * 0.75) * 0.35;

  let lit_ground = cyc.ground_rough.rgb * (0.22 + 0.78 * nl * shadow_vis * cyc.light_dir.w) + vec3<f32>(spec * shadow_vis);
  let final_rgb = mix(cyc.bg_shadow.rgb, lit_ground, radial_fade);
  return vec4<f32>(clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

/**
 * Alpha-blended linear HDR cyclorama shader for live `WebGPURenderer` `--visual-staging ground`
 * rendering inside the scene HDR pass (unclamped HDR speculars, smooth radial alpha-fade over
 * any background/sky, soft analytical contact shadow under hero footprint + optional depth test).
 */
export const STUDIO_CYCLORAMA_HDR_WGSL = /* wgsl */ `
struct CycloramaHdrUniforms {
  view_proj: mat4x4<f32>,
  center_radius: vec4<f32>,   // (cx, y, cz, fade_outer_radius)
  cam_inner: vec4<f32>,       // (cam.xyz, fade_inner_radius)
  ground_rough: vec4<f32>,    // (ground_rgb, roughness)
  hero_shadow: vec4<f32>,     // (hero_cx, hero_cz, hero_rx, hero_rz)
  light_dir: vec4<f32>,       // (to_light.xyz, light_intensity)
}
@group(0) @binding(0) var<uniform> cyc: CycloramaHdrUniforms;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_p: vec3<f32>,
}

@vertex fn vs_cyc_hdr(@location(0) p: vec3<f32>) -> VOut {
  var o: VOut;
  o.pos = cyc.view_proj * vec4<f32>(p, 1.0);
  o.world_p = p;
  return o;
}

@fragment fn fs_cyc_hdr(inp: VOut) -> @location(0) vec4<f32> {
  let dx = inp.world_p.x - cyc.center_radius.x;
  let dz = inp.world_p.z - cyc.center_radius.z;
  let dist = sqrt(dx * dx + dz * dz);
  let r_in = max(cyc.cam_inner.w, 0.01);
  let r_out = max(cyc.center_radius.w, r_in + 0.05);
  let radial_fade = 1.0 - smoothstep(r_in, r_out, dist);
  if (radial_fade <= 1e-4) { discard; }

  // Soft elliptical contact/grounding shadow projected slightly away from key light
  let l = normalize(cyc.light_dir.xyz);
  let shift_x = -l.x * 0.25 * max(cyc.hero_shadow.z, 0.1);
  let shift_z = -l.z * 0.25 * max(cyc.hero_shadow.w, 0.1);
  let sx = (inp.world_p.x - (cyc.hero_shadow.x + shift_x)) / max(cyc.hero_shadow.z, 0.05);
  let sz = (inp.world_p.z - (cyc.hero_shadow.y + shift_z)) / max(cyc.hero_shadow.w, 0.05);
  let shadow_r = sqrt(sx * sx + sz * sz);
  let contact_vis = mix(0.32, 1.0, smoothstep(0.25, 1.45, shadow_r));

  let n = vec3<f32>(0.0, 1.0, 0.0);
  let v = normalize(cyc.cam_inner.xyz - inp.world_p);
  let h = normalize(l + v);
  let nl = max(dot(n, l), 0.0);
  let nh = max(dot(n, h), 0.0);
  let nv = max(dot(n, v), 0.0);
  let rough = clamp(cyc.ground_rough.w, 0.08, 1.0);
  let spec_pow = mix(96.0, 4.0, rough);
  let fres = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
  let spec = fres * pow(nh, spec_pow) * (1.0 - rough * 0.75) * 0.35;

  let lit_ground = cyc.ground_rough.rgb * (0.24 + 0.76 * nl * contact_vis * cyc.light_dir.w) + vec3<f32>(spec * contact_vis);
  return vec4<f32>(max(lit_ground, vec3<f32>(0.0)), radial_fade);
}
`;

/**
 * Creates a reusable renderer-private GPU pass for the opt-in Studio Void Cyclorama.
 * Never mutates `scene.children` and encodes directly into the active HDR scene pass encoder.
 */
export function createGpuStudioCyclorama(device, {
  colorFormat = 'rgba16float',
  depthFormat = 'depth24plus',
  sampleCount = 1,
  reversedDepthBuffer = false,
} = {}) {
  const BUF_VERTEX = globalThis.GPUBufferUsage?.VERTEX ?? 32;
  const BUF_UNIFORM = globalThis.GPUBufferUsage?.UNIFORM ?? 64;
  const BUF_COPY_DST = globalThis.GPUBufferUsage?.COPY_DST ?? 8;
  const STAGE_VF = (globalThis.GPUShaderStage?.VERTEX ?? 1) | (globalThis.GPUShaderStage?.FRAGMENT ?? 2);

  const mod = device.createShaderModule({ label: 'f3d.studio_cyclorama_hdr', code: STUDIO_CYCLORAMA_HDR_WGSL });
  const bgl = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: STAGE_VF, buffer: { type: 'uniform' } }],
  });
  const pipeline = device.createRenderPipeline({
    label: 'f3d.studio_cyclorama_hdr_pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: {
      module: mod,
      entryPoint: 'vs_cyc_hdr',
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
    },
    fragment: {
      module: mod,
      entryPoint: 'fs_cyc_hdr',
      targets: [{
        format: colorFormat,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    ...(depthFormat ? {
      depthStencil: {
        format: depthFormat,
        depthWriteEnabled: false,
        depthCompare: reversedDepthBuffer ? 'greater-equal' : 'less-equal',
      },
    } : {}),
    ...(sampleCount > 1 ? { multisample: { count: sampleCount } } : {}),
  });

  const UNIFORM_STRIDE = 256;
  const VERTEX_STRIDE = 72; // 6 vertices * 3 floats * 4 bytes
  const UNIFORM_SLOTS = 4;
  const uniformBuf = device.createBuffer({
    label: 'f3d.studio_cyclorama_uniforms',
    size: UNIFORM_STRIDE * UNIFORM_SLOTS,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const vertexBuf = device.createBuffer({
    label: 'f3d.studio_cyclorama_quad',
    size: VERTEX_STRIDE * UNIFORM_SLOTS,
    usage: BUF_VERTEX | BUF_COPY_DST,
  });
  const bindGroups = Array.from({ length: UNIFORM_SLOTS }, (_, slot) => device.createBindGroup({
    layout: bgl,
    entries: [{ binding: 0, resource: { buffer: uniformBuf, offset: slot * UNIFORM_STRIDE, size: 144 } }],
  }));
  let ringSlot = 0;

  return {
    encode(encoder, {
      colorView, resolveTarget = null, depthView = null, viewport = null, scissor = null, plane, viewProjMatrix, cameraPos,
      lightDir = [0.5, 0.85, 0.4], lightIntensity = 1.25, heroRadiusXZ = [1.0, 1.0],
    }) {
      const slot = ringSlot++ % UNIFORM_SLOTS;
      const verts = buildCycloramaQuadVertices(plane);
      device.queue.writeBuffer(vertexBuf, slot * VERTEX_STRIDE, verts);
      const u = new Float32Array(36);
      u.set(viewProjMatrix, 0);
      u[16] = plane.center[0]; u[17] = plane.center[1]; u[18] = plane.center[2]; u[19] = plane.fadeOuterRadius;
      u[20] = cameraPos[0]; u[21] = cameraPos[1]; u[22] = cameraPos[2]; u[23] = plane.fadeInnerRadius;
      u[24] = plane.groundRgb[0]; u[25] = plane.groundRgb[1]; u[26] = plane.groundRgb[2]; u[27] = plane.roughness;
      u[28] = plane.center[0]; u[29] = plane.center[2]; u[30] = heroRadiusXZ[0]; u[31] = heroRadiusXZ[1];
      u[32] = lightDir[0]; u[33] = lightDir[1]; u[34] = lightDir[2]; u[35] = lightIntensity;

      device.queue.writeBuffer(uniformBuf, slot * UNIFORM_STRIDE, u);

      const pass = encoder.beginRenderPass({
        label: 'f3d.studio_cyclorama_pass',
        colorAttachments: [{ view: colorView, ...(resolveTarget ? { resolveTarget } : {}), loadOp: 'load', storeOp: 'store' }],
        ...(depthView ? {
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: 'load',
            depthStoreOp: 'store',
            ...(depthFormat?.endsWith?.('stencil8') ? { stencilLoadOp: 'load', stencilStoreOp: 'store' } : {}),
          },
        } : {}),
      });
      if (viewport) pass.setViewport(...viewport);
      if (scissor) pass.setScissorRect(...scissor);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroups[slot]);
      pass.setVertexBuffer(0, vertexBuf, slot * VERTEX_STRIDE, VERTEX_STRIDE);
      pass.draw(6, 1, 0, 0);
      pass.end();
    },
    dispose() {
      uniformBuf.destroy?.();
      vertexBuf.destroy?.();
    },
  };
}
