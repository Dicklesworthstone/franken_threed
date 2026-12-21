//! 3-Cascade `texture_depth_2d_array` Auto-CSM3 + Orthographic World-Space
//! Temporal IGN PCSS wire layout and WGSL emission (`F3D-VQ2.6`).
//!
//! Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.
//!
//! Layout contract (verified against Naga in `tests/layout_naga_validation.rs`):
//! - Total span: `320` bytes (`3 * 64 + 8 * 16`), 16-byte aligned.
//! - Zero implicit padding: every member is `mat4x4<f32>` (64 B, align 16) or
//!   `vec4<f32>` (16 B, align 16).

use alloc::format;
use alloc::string::String;

/// Exact byte size of `struct Csm3Shadow` in WGSL uniform address space (320 bytes).
pub const CSM3_SHADOW_UNIFORM_BYTES: usize = 320;

/// Uniform alignment of `struct Csm3Shadow` (16 bytes).
pub const CSM3_SHADOW_UNIFORM_ALIGNMENT: usize = 16;

/// Number of fixed depth-array layers in Auto-CSM3.
pub const CSM3_CASCADE_COUNT: usize = 3;

/// Exact `(field_name, byte_offset, byte_size)` table for `struct Csm3Shadow`.
pub const CSM3_LAYOUT_FIELDS: [(&str, usize, usize); 11] = [
    ("clip_0", 0, 64),
    ("clip_1", 64, 64),
    ("clip_2", 128, 64),
    ("meta_0", 192, 16),
    ("meta_1", 208, 16),
    ("meta_2", 224, 16),
    ("cascade_0", 240, 16),
    ("cascade_1", 256, 16),
    ("cascade_2", 272, 16),
    ("options", 288, 16),
    ("texel", 304, 16),
];

/// Host-shareable 320-byte uniform payload mirrored identically by WGSL `struct Csm3Shadow`.
///
/// Field semantics:
/// - `clip_0..2`: column-major WebGPU `[0, 1]` depth orthographic light clip matrices.
/// - `meta_0..2`: `(zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)` per cascade.
/// - `cascade_0..2`: `(zNear, zFarEff, fadeStart, radius)` in positive camera view-space depth.
/// - `options`: `(bias, baseNormalBias, strength, lightSize)`.
/// - `texel`: `(1.0 / layerW, 1.0 / layerH, frameIndex, lightIndex)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Csm3ShadowUniforms {
    /// Cascade 0 orthographic clip-from-world matrix (column-major).
    pub clip_0: [f32; 16],
    /// Cascade 1 orthographic clip-from-world matrix (column-major).
    pub clip_1: [f32; 16],
    /// Cascade 2 orthographic clip-from-world matrix (column-major).
    pub clip_2: [f32; 16],
    /// Cascade 0 orthographic scale metadata: `(zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)`.
    pub meta_0: [f32; 4],
    /// Cascade 1 orthographic scale metadata: `(zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)`.
    pub meta_1: [f32; 4],
    /// Cascade 2 orthographic scale metadata: `(zDepth, texelWorldSize, normalBiasWorld, depthBiasExtra)`.
    pub meta_2: [f32; 4],
    /// Cascade 0 depth slice: `(zNear, zFarEff, fadeStart, radius)`.
    pub cascade_0: [f32; 4],
    /// Cascade 1 depth slice: `(zNear, zFarEff, fadeStart, radius)`.
    pub cascade_1: [f32; 4],
    /// Cascade 2 depth slice: `(zNear, zFarEff, fadeStart, radius)`.
    pub cascade_2: [f32; 4],
    /// Shadow parameters: `(bias, baseNormalBias, strength, lightSize)`.
    pub options: [f32; 4],
    /// Layer resolution & temporal IGN parameters: `(1/layerW, 1/layerH, frameIndex, lightIndex)`.
    pub texel: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<Csm3ShadowUniforms>() == CSM3_SHADOW_UNIFORM_BYTES);
const _: () = assert!(core::mem::align_of::<Csm3ShadowUniforms>() <= CSM3_SHADOW_UNIFORM_ALIGNMENT);

impl Default for Csm3ShadowUniforms {
    fn default() -> Self {
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        Self {
            clip_0: identity,
            clip_1: identity,
            clip_2: identity,
            meta_0: [100.0, 0.01, 0.015, 0.00025],
            meta_1: [150.0, 0.04, 0.05, 0.00025],
            meta_2: [250.0, 0.12, 0.15, 0.00025],
            cascade_0: [0.1, 11.0, 10.0, 6.0],
            cascade_1: [10.0, 38.0, 35.0, 20.0],
            cascade_2: [35.0, 120.0, 111.5, 65.0],
            options: [0.0005, 0.0, 1.0, 2.0],
            texel: [1.0 / 1024.0, 1.0 / 1024.0, 0.0, 0.0],
        }
    }
}

impl Csm3ShadowUniforms {
    /// Serializes the 320-byte uniform block in little-endian wire order without `unsafe`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; CSM3_SHADOW_UNIFORM_BYTES] {
        let mut out = [0u8; CSM3_SHADOW_UNIFORM_BYTES];
        let mut offset = 0usize;
        let mut push_slice = |vals: &[f32]| {
            for &v in vals {
                out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
                offset += 4;
            }
        };
        push_slice(&self.clip_0);
        push_slice(&self.clip_1);
        push_slice(&self.clip_2);
        push_slice(&self.meta_0);
        push_slice(&self.meta_1);
        push_slice(&self.meta_2);
        push_slice(&self.cascade_0);
        push_slice(&self.cascade_1);
        push_slice(&self.cascade_2);
        push_slice(&self.options);
        push_slice(&self.texel);
        debug_assert_eq!(offset, CSM3_SHADOW_UNIFORM_BYTES);
        out
    }

    /// Writes the 320-byte uniform block into `dst`, returning `false` if `dst` is too small.
    pub fn write_to_slice(&self, dst: &mut [u8]) -> bool {
        if dst.len() < CSM3_SHADOW_UNIFORM_BYTES {
            return false;
        }
        dst[..CSM3_SHADOW_UNIFORM_BYTES].copy_from_slice(&self.to_bytes());
        true
    }
}

/// Canonical WGSL `struct Csm3Shadow` declaration matching [`Csm3ShadowUniforms`] byte-for-byte.
pub const WGSL_CSM3_SHADOW_STRUCT: &str = r#"struct Csm3Shadow {
  clip_0: mat4x4<f32>,
  clip_1: mat4x4<f32>,
  clip_2: mat4x4<f32>,
  meta_0: vec4<f32>,
  meta_1: vec4<f32>,
  meta_2: vec4<f32>,
  cascade_0: vec4<f32>,
  cascade_1: vec4<f32>,
  cascade_2: vec4<f32>,
  options: vec4<f32>,
  texel: vec4<f32>,
}"#;

/// Emits the complete 3-layer `texture_depth_2d_array` orthographic world-space
/// Temporal IGN PCSS WGSL snippet bound at `@group(group)` bindings 1, 2, 3.
#[must_use]
pub fn emit_csm3_pcss_wgsl(group: u32) -> String {
    format!(
        r#"{WGSL_CSM3_SHADOW_STRUCT}
var<private> f3d_frag_coord: vec2<f32>;
var<private> f3d_last_shadow_thickness: f32 = 0.0;
@group({group}) @binding(1) var<uniform> csm3_info: Csm3Shadow;
@group({group}) @binding(2) var csm3_depth: texture_depth_2d_array;
@group({group}) @binding(3) var csm3_sampler: sampler_comparison;

fn csm3_temporal_ign(frag_xy: vec2<f32>, frame_f: f32) -> f32 {{
  let j = (frame_f % 64.0) * 5.588238;
  return fract(52.9829189 * fract(dot(frag_xy + vec2<f32>(j, j * 0.713), vec2<f32>(0.06711056, 0.00583715))));
}}

// Returns vec2(visibility, world_space_thickness_meters) directly from PCSS blocker search (zero extra fetches).
fn csm3_sample_cascade_pcss_ex(
  layer: i32,
  clip_from_world: mat4x4<f32>,
  c_meta: vec4<f32>,
  position: vec3<f32>,
  normal: vec3<f32>,
  frag_xy: vec2<f32>
) -> vec2<f32> {{
  let shifted = position + normal * c_meta.z;
  let clip = clip_from_world * vec4<f32>(shifted, 1.0);
  if (clip.w <= 1e-5) {{ return vec2<f32>(1.0, 0.0); }}
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) {{
    return vec2<f32>(1.0, 0.0);
  }}
  let reference = ndc.z - (csm3_info.options.x + c_meta.w);
  let phi = csm3_temporal_ign(frag_xy, csm3_info.texel.z) * 6.28318530718;
  let dims = vec2<f32>(textureDimensions(csm3_depth));
  let max_c = vec2<i32>(dims) - vec2<i32>(1);
  let z_depth = max(c_meta.x, 1e-4);
  let texel_world = max(c_meta.y, 1e-5);
  let light_size = max(csm3_info.options.w, 0.25);

  let search_world = max(0.08 * light_size, texel_world * 2.5);
  let search_texels = clamp(search_world / texel_world, 2.5, 18.0);
  let search_r = search_texels * csm3_info.texel.xy;

  var blocker_sum = 0.0;
  var blocker_cnt = 0.0;
  for (var i = 0; i < 6; i++) {{
    let r = sqrt((f32(i) + 0.5) / 6.0);
    let th = f32(i) * 2.399963229728653 + phi;
    let tap_uv = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * search_r, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc = clamp(vec2<i32>(tap_uv * dims), vec2<i32>(0), max_c);
    let d = textureLoad(csm3_depth, tc, layer, 0);
    if (d < reference) {{
      blocker_sum += d;
      blocker_cnt += 1.0;
    }}
  }}
  if (blocker_cnt == 0.0) {{ return vec2<f32>(1.0, 0.0); }}
  let avg_blocker = blocker_sum / blocker_cnt;
  let recv_world_dist = max(reference - avg_blocker, 0.0) * z_depth;
  let penumbra_world = recv_world_dist * (0.018 * light_size);
  let penumbra_texels = clamp(penumbra_world / texel_world, 0.75, 16.0);
  let filter_r = penumbra_texels * csm3_info.texel.xy;

  var vis = 0.0;
  for (var j = 0; j < 8; j++) {{
    let r = sqrt((f32(j) + 0.5) / 8.0);
    let th = f32(j) * 2.399963229728653 + phi + 0.5;
    let tap = clamp(uv + vec2<f32>(cos(th), sin(th)) * r * filter_r, vec2<f32>(0.0), vec2<f32>(1.0));
    vis += textureSampleCompareLevel(csm3_depth, csm3_sampler, tap, layer, reference);
  }}
  return vec2<f32>(vis / 8.0, recv_world_dist);
}}

fn csm3_sample_cascade_pcss(
  layer: i32,
  clip_from_world: mat4x4<f32>,
  c_meta: vec4<f32>,
  position: vec3<f32>,
  normal: vec3<f32>,
  frag_xy: vec2<f32>
) -> f32 {{
  return csm3_sample_cascade_pcss_ex(layer, clip_from_world, c_meta, position, normal, frag_xy).x;
}}

fn csm3_projected_shadow(position: vec3<f32>, normal: vec3<f32>, view_depth: f32, frag_xy: vec2<f32>) -> f32 {{
  f3d_last_shadow_thickness = 0.0;
  if (view_depth < csm3_info.cascade_0.x || view_depth >= csm3_info.cascade_2.y) {{
    return 1.0;
  }}
  var res = vec2<f32>(1.0, 0.0);
  if (view_depth < csm3_info.cascade_0.y) {{
    res = csm3_sample_cascade_pcss_ex(0i, csm3_info.clip_0, csm3_info.meta_0, position, normal, frag_xy);
    if (view_depth > csm3_info.cascade_0.z) {{
      let r1 = csm3_sample_cascade_pcss_ex(1i, csm3_info.clip_1, csm3_info.meta_1, position, normal, frag_xy);
      let w = smoothstep(csm3_info.cascade_0.z, max(csm3_info.cascade_0.y, csm3_info.cascade_0.z + 1e-4), view_depth);
      res = mix(res, r1, w);
    }}
  }} else if (view_depth < csm3_info.cascade_1.y) {{
    res = csm3_sample_cascade_pcss_ex(1i, csm3_info.clip_1, csm3_info.meta_1, position, normal, frag_xy);
    if (view_depth > csm3_info.cascade_1.z) {{
      let r2 = csm3_sample_cascade_pcss_ex(2i, csm3_info.clip_2, csm3_info.meta_2, position, normal, frag_xy);
      let w = smoothstep(csm3_info.cascade_1.z, max(csm3_info.cascade_1.y, csm3_info.cascade_1.z + 1e-4), view_depth);
      res = mix(res, r2, w);
    }}
  }} else {{
    let r2 = csm3_sample_cascade_pcss_ex(2i, csm3_info.clip_2, csm3_info.meta_2, position, normal, frag_xy);
    let w = smoothstep(csm3_info.cascade_2.z, max(csm3_info.cascade_2.y, csm3_info.cascade_2.z + 1e-4), view_depth);
    res = mix(r2, vec2<f32>(1.0, 0.0), w);
  }}
  f3d_last_shadow_thickness = res.y;
  return mix(1.0, res.x, csm3_info.options.z);
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm3_uniforms_size_and_wire_encoding() {
        assert_eq!(core::mem::size_of::<Csm3ShadowUniforms>(), 320);
        let u = Csm3ShadowUniforms::default();
        let bytes = u.to_bytes();
        assert_eq!(bytes.len(), CSM3_SHADOW_UNIFORM_BYTES);
        // Verify meta_0.x (offset 192) = 100.0
        assert_eq!(
            f32::from_le_bytes(bytes[192..196].try_into().unwrap()),
            100.0
        );
        // Verify options.w (lightSize at offset 300) = 2.0
        assert_eq!(f32::from_le_bytes(bytes[300..304].try_into().unwrap()), 2.0);
        // Verify texel.x (1/1024 at offset 304)
        assert_eq!(
            f32::from_le_bytes(bytes[304..308].try_into().unwrap()),
            1.0 / 1024.0
        );
        let mut small = [0u8; 288];
        assert!(!u.write_to_slice(&mut small));
        let mut exact = [0u8; 320];
        assert!(u.write_to_slice(&mut exact));
        assert_eq!(exact, bytes);
    }
}
