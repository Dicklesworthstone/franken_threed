//! Comprehensive Rust + Naga `=31.0.1` integration test suite for:
//! - `f3d-15a-early-shader-spike-7k8.4`: coordinate-system & interface treatment
//! - `f3d-15a-early-shader-spike-7k8.3`: H1 `MeshToonNodeMaterial` TSL lowering
//! - `f3d-15a-early-shader-spike-7k8.2`: H2 4 legacy `ToonShader.js` `ShaderMaterial`s
//!   + all H2 `ShaderLib` material branches
//!
//! Run with `F3D_PRINT_15A=1` to emit `F3D_15A_JSON_BEGIN ... F3D_15A_JSON_END`
//! containing all validated WGSL modules, `std140` layouts, transform audit logs,
//! and H1 node translator coverage records for dual-browser WebGPU E2E parity.

#![cfg(feature = "naga-glsl")]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use f3d_core::capability::DeviceLimits;
use f3d_shader::{
    ChunkTable, CoordinateConventionOptions, FragCoordYPolicy, GlslVersion, NodeLowerStatus,
    PointSpriteQuadOptions, ProgramAssemblyOptions, SAMPLER_FUNCTION_TABLE,
    STD140_WGSL_LAYOUT_TABLE, ShaderStage, SourceCoordinateSystem, SourceOrigin,
    TextureFlipYPolicy, ToonGraphSpec, ToonNodeKind, UniformVar,
    VERTEX_ATTRIBUTE_NORMALIZATION_TABLE, WideLineRoute, classify_line_route,
    compile_essl_program_with_conventions, compile_essl_stage_with_conventions,
    compute_std140_layout, emit_point_sprite_quad_wgsl, extract_js_glsl_template,
    lookup_std140_rule, lower_mesh_toon_node_graph, validate_wgsl_module,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn load_r186_shader_chunks(root: &Path) -> ChunkTable {
    let dir = root.join("upstream/three.js/src/renderers/shaders/ShaderChunk");
    let mut table = ChunkTable::new();
    for entry in fs::read_dir(&dir).expect("ShaderChunk directory missing") {
        let path = entry.expect("dir entry").path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(chunk_name) = fname.strip_suffix(".glsl.js") else {
            continue;
        };
        let raw = fs::read_to_string(&path).expect("read ShaderChunk");
        let glsl = extract_js_glsl_template(&raw, None)
            .unwrap_or_else(|| panic!("extract GLSL from {fname}"));
        table.insert(chunk_name.to_string(), glsl);
    }
    assert!(table.len() >= 100);
    table
}

fn load_shaderlib_pair(root: &Path, name: &str) -> (String, String) {
    let path = root.join(format!(
        "upstream/three.js/src/renderers/shaders/ShaderLib/{name}.glsl.js"
    ));
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    let vert = extract_js_glsl_template(&raw, Some("vertex"))
        .unwrap_or_else(|| panic!("extract vertex from {name}"));
    let frag = extract_js_glsl_template(&raw, Some("fragment"))
        .unwrap_or_else(|| panic!("extract fragment from {name}"));
    (vert, frag)
}

fn extract_js_prop_template(slice: &str, prop: &str) -> String {
    let key = format!("{prop}:");
    let pos = slice
        .find(&key)
        .unwrap_or_else(|| panic!("missing `{key}` in ToonShader.js"));
    let after = &slice[pos + key.len()..];
    let open = after
        .find('`')
        .unwrap_or_else(|| panic!("missing opening backtick after `{key}`"));
    let body = &after[open + 1..];
    let close = body
        .find('`')
        .unwrap_or_else(|| panic!("missing closing backtick after `{key}`"));
    body[..close].to_string()
}

fn extract_toon_shader_pair(toon_js: &str, const_name: &str) -> (String, String) {
    let marker = format!("const {const_name} = {{");
    let start = toon_js
        .find(&marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in ToonShader.js"));
    let slice = &toon_js[start..];
    let vert = extract_js_prop_template(slice, "vertexShader");
    let frag = extract_js_prop_template(slice, "fragmentShader");
    (vert, frag)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn serialize_interface_json(iface: &f3d_shader::StageInterface) -> String {
    let inputs: Vec<String> = iface
        .inputs
        .iter()
        .map(|v| {
            format!(
                "{{\"name\":\"{}\",\"type\":\"{}\",\"location\":{},\"interp\":[{}]}}",
                json_escape(&v.name),
                json_escape(&v.ty),
                v.assigned_location,
                v.interpolation
                    .iter()
                    .map(|q| format!("\"{}\"", json_escape(q)))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    let outputs: Vec<String> = iface
        .outputs
        .iter()
        .map(|v| {
            format!(
                "{{\"name\":\"{}\",\"type\":\"{}\",\"location\":{},\"synthesized\":{}}}",
                json_escape(&v.name),
                json_escape(&v.ty),
                v.assigned_location,
                v.synthesized
            )
        })
        .collect();
    let fields: Vec<String> = iface
        .uniform_layout
        .fields
        .iter()
        .map(|f| {
            format!(
                "{{\"name\":\"{}\",\"type\":\"{}\",\"offset\":{},\"size\":{},\"align\":{},\"array_len\":{},\"array_stride\":{}}}",
                json_escape(&f.name),
                json_escape(&f.std140_type),
                f.offset,
                f.size,
                f.align,
                f.array_len,
                f.array_stride
            )
        })
        .collect();
    let samplers: Vec<String> = iface
        .samplers
        .iter()
        .map(|s| {
            format!(
                "{{\"name\":\"{}\",\"type\":\"{}\",\"group\":{},\"tex_binding\":{},\"smp_binding\":{},\"shadow\":{},\"integer\":{}}}",
                json_escape(&s.name),
                json_escape(&s.sampler_type),
                s.group,
                s.texture_binding,
                s.sampler_binding,
                s.is_shadow,
                s.is_integer
            )
        })
        .collect();
    format!(
        "{{\"group\":{},\"ubo_binding\":{},\"ubo_bytes\":{},\"ubo_exact\":{},\"inputs\":[{}],\"outputs\":[{}],\"uniforms\":[{}],\"samplers\":[{}]}}",
        iface.bind_group,
        iface
            .uniform_buffer_binding
            .map_or_else(|| String::from("null"), |b| b.to_string()),
        iface.uniform_layout.total_bytes,
        iface.uniform_layout.exact_primitives_only,
        inputs.join(","),
        outputs.join(","),
        fields.join(","),
        samplers.join(","),
    )
}

fn serialize_transforms_json(events: &[f3d_shader::TransformEvent]) -> String {
    let rows: Vec<String> = events
        .iter()
        .map(|e| {
            format!(
                "{{\"kind\":\"{}\",\"applied\":{},\"sites\":{},\"detail\":\"{}\"}}",
                json_escape(e.kind),
                e.applied,
                e.sites,
                json_escape(&e.detail)
            )
        })
        .collect();
    format!("[{}]", rows.join(","))
}

#[test]
fn f3d_15a_4_clip_depth_single_conversion_and_builtin_transforms() {
    let limits = DeviceLimits::default_webgpu_limits();
    let raw_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        ..ProgramAssemblyOptions::default()
    };

    // 1. Clip-depth conversion: WebGL source converts ONCE (incl. early return!);
    //    projection_already_adjusted skips; WebGPU source skips.
    let v_early = r#"
attribute vec3 position;
uniform float flag;
void main() {
    gl_Position = vec4(position, 1.0);
    if (flag > 0.5) return;
    gl_Position = vec4(position * 0.5, 1.0);
}
"#;
    let f_solid = "void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }";

    let c_webgl = compile_essl_program_with_conventions(
        "depth_webgl",
        v_early,
        f_solid,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("webgl depth");
    let z_ev = c_webgl
        .vertex
        .normalized
        .applied_transforms
        .iter()
        .find(|e| e.kind == "clip-depth-z-remap")
        .expect("z event");
    assert!(z_ev.applied && z_ev.sites == 2, "{z_ev:?}");
    assert!(
        c_webgl
            .vertex
            .normalized
            .glsl450
            .contains("gl_Position.z=gl_Position.z*0.5+gl_Position.w*0.5;")
    );

    let mut webgl_pre_adj = CoordinateConventionOptions::webgl_source();
    webgl_pre_adj.projection_already_adjusted = true;
    let c_adj = compile_essl_program_with_conventions(
        "depth_webgl_pre_adj",
        v_early,
        f_solid,
        &ChunkTable::new(),
        &raw_opts,
        &webgl_pre_adj,
        &limits,
    )
    .expect("webgl pre-adjusted");
    let z_adj = c_adj
        .vertex
        .normalized
        .applied_transforms
        .iter()
        .find(|e| e.kind == "clip-depth-z-remap")
        .unwrap();
    assert!(!z_adj.applied && z_adj.sites == 0, "{z_adj:?}");
    assert!(
        !c_adj
            .vertex
            .normalized
            .glsl450
            .contains("*0.5+gl_Position.w*0.5")
    );

    let c_wgpu = compile_essl_program_with_conventions(
        "depth_wgpu",
        v_early,
        f_solid,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgpu_source(),
        &limits,
    )
    .expect("webgpu depth");
    let z_wgpu = c_wgpu
        .vertex
        .normalized
        .applied_transforms
        .iter()
        .find(|e| e.kind == "clip-depth-z-remap")
        .unwrap();
    assert!(!z_wgpu.applied && z_wgpu.sites == 0, "{z_wgpu:?}");

    // 2. gl_FragCoord.y flip, dFdy negation, invert_front_facing, flip_clip_y.
    let mut flip_conv = CoordinateConventionOptions::webgl_source();
    flip_conv.flip_clip_y = true;
    flip_conv.invert_front_facing = true;
    let f_conv = r#"
varying vec2 vUv;
void main() {
    float y = gl_FragCoord.y;
    float dy = dFdy(vUv.y);
    float ff = gl_FrontFacing ? 1.0 : 0.0;
    gl_FragColor = vec4(y * 0.01, dy, ff, 1.0);
}
"#;
    let v_uv = "attribute vec3 position; attribute vec2 uv; varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position, 1.0); }";
    let c_flip = compile_essl_program_with_conventions(
        "conv_flip",
        v_uv,
        f_conv,
        &ChunkTable::new(),
        &raw_opts,
        &flip_conv,
        &limits,
    )
    .expect("conv_flip");
    assert!(
        c_flip
            .vertex
            .normalized
            .glsl450
            .contains("gl_Position.y=-gl_Position.y;")
    );
    assert!(
        c_flip
            .fragment
            .normalized
            .interface
            .uniforms
            .iter()
            .any(|u| u.name == "f3d_viewport_height")
    );
    assert!(
        c_flip
            .fragment
            .normalized
            .glsl450
            .contains("f3d_u.f3d_viewport_height-gl_FragCoord.y")
    );
    assert!(c_flip.fragment.normalized.glsl450.contains("(-dFdy("));
    assert!(
        c_flip
            .fragment
            .normalized
            .glsl450
            .contains("(!gl_FrontFacing)")
    );

    // 3. TextureFlipYPolicy::FlipSampleV targeted to `tFlip` only.
    let mut tv_conv = CoordinateConventionOptions::neutral();
    tv_conv.texture_flip_y = TextureFlipYPolicy::FlipSampleV;
    tv_conv.flip_v_samplers = BTreeSet::from([String::from("tFlip")]);
    let f_tv = r#"
uniform sampler2D tFlip;
uniform sampler2D tKeep;
varying vec2 vUv;
void main() {
    vec4 a = texture2D(tFlip, vUv);
    vec4 b = texture2D(tKeep, vUv);
    gl_FragColor = a + b;
}
"#;
    let c_tv = compile_essl_program_with_conventions(
        "flip_v_test",
        v_uv,
        f_tv,
        &ChunkTable::new(),
        &raw_opts,
        &tv_conv,
        &limits,
    )
    .expect("flip_v");
    let glsl_tv = &c_tv.fragment.normalized.glsl450;
    assert_eq!(
        glsl_tv.matches("f3d_flip_v(").count(),
        2,
        "1 def + 1 call only:\n{glsl_tv}"
    );

    // 4. Non-constant gl_FragData[idx] cleanly rejected; constant MRT gl_FragData[0..2] preserved.
    let f_mrt_bad = "uniform int idx; void main() { gl_FragData[idx] = vec4(1.0); }";
    let err = compile_essl_stage_with_conventions(
        "mrt_bad",
        "mrt_bad_frag",
        f_mrt_bad,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("dynamic gl_FragData must fail cleanly");
    assert!(err.message.contains("constant integer literal"), "{err}");

    let f_mrt_ok = r#"
void main() {
    gl_FragData[0] = vec4(1.0, 0.0, 0.0, 1.0);
    gl_FragData[2] = vec4(0.0, 0.0, 1.0, 1.0);
    gl_FragData[1] = vec4(0.0, 1.0, 0.0, 1.0);
}
"#;
    let c_mrt = compile_essl_stage_with_conventions(
        "mrt_ok",
        "mrt_ok_frag",
        f_mrt_ok,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("mrt ok");
    let locs: Vec<u32> = c_mrt
        .normalized
        .interface
        .outputs
        .iter()
        .map(|o| o.assigned_location)
        .collect();
    assert_eq!(locs, vec![0, 1, 2]);
    let mrt_wgsl = c_mrt.wgsl.as_deref().unwrap();
    assert!(
        mrt_wgsl.contains("@location(0)")
            && mrt_wgsl.contains("@location(1)")
            && mrt_wgsl.contains("@location(2)")
    );

    // 5. GLSL3 explicit layout(location = N) out preserved.
    let glsl3_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        glsl_version: GlslVersion::Glsl3,
        ..ProgramAssemblyOptions::default()
    };
    let f_mrt3 = r#"
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;
void main() {
    outColor = vec4(1.0, 0.5, 0.0, 1.0);
    outNormal = vec4(0.5, 0.5, 1.0, 1.0);
}
"#;
    let c_mrt3 = compile_essl_stage_with_conventions(
        "mrt3",
        "mrt3_frag",
        f_mrt3,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &glsl3_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("glsl3 mrt");
    assert_eq!(c_mrt3.normalized.interface.outputs.len(), 2);
    assert_eq!(c_mrt3.normalized.interface.outputs[0].assigned_location, 0);
    assert_eq!(c_mrt3.normalized.interface.outputs[1].assigned_location, 1);

    // 6. Auto-flat integer varyings + integer vertex attribute + gl_VertexID + gl_InstanceID (base_instance).
    let v_int = r#"
layout(location = 0) in vec3 position;
layout(location = 1) in ivec2 aCell;
out ivec2 vCell;
out uint vIds;
void main() {
    vCell = aCell;
    vIds = uint(gl_VertexID) + uint(gl_InstanceID) * 16u;
    gl_Position = vec4(position, 1.0);
}
"#;
    let f_int = r#"
in ivec2 vCell;
in uint vIds;
layout(location = 0) out vec4 fragColor;
void main() {
    fragColor = vec4(float(vCell.x) / 255.0, float(vCell.y) / 255.0, float(vIds) / 255.0, 1.0);
}
"#;
    let c_int = compile_essl_program_with_conventions(
        "int_flat_inst",
        v_int,
        f_int,
        &ChunkTable::new(),
        &glsl3_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("auto-flat integer varyings + base_instance");
    assert!(
        c_int
            .vertex
            .normalized
            .interface
            .uniforms
            .iter()
            .any(|u| u.name == "f3d_base_instance")
    );
    let v_int_wgsl = c_int.vertex.wgsl.as_deref().unwrap();
    let f_int_wgsl = c_int.fragment.wgsl.as_deref().unwrap();
    assert!(v_int_wgsl.contains("@interpolate(flat)"), "{v_int_wgsl}");
    assert!(f_int_wgsl.contains("@interpolate(flat)"), "{f_int_wgsl}");
    assert!(
        v_int_wgsl.contains("@builtin(vertex_index)")
            && v_int_wgsl.contains("@builtin(instance_index)")
    );
    assert!(v_int_wgsl.contains("f3d_base_instance"));
}

#[test]
fn f3d_15a_4_sampler_table_std140_layout_attributes_points_and_lines() {
    let limits = DeviceLimits::default_webgpu_limits();

    // Verify every required entry is documented in SAMPLER_FUNCTION_TABLE.
    let table_keys: String = SAMPLER_FUNCTION_TABLE
        .iter()
        .map(|e| e.glsl)
        .collect::<Vec<_>>()
        .join(" | ");
    for req in [
        "sampler2D",
        "sampler2DArray",
        "sampler3D",
        "samplerCube",
        "isampler2D",
        "usampler2D",
        "sampler2DShadow",
        "samplerCubeShadow",
        "texelFetch",
        "textureSize",
        "textureLod",
        "textureGrad",
        "textureProj",
    ] {
        assert!(
            table_keys.contains(req),
            "missing sampler table entry: {req}"
        );
    }

    // Compile real GLSL exercising ALL sampler types & texture functions through Naga 31!
    let glsl3_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        glsl_version: GlslVersion::Glsl3,
        ..ProgramAssemblyOptions::default()
    };
    let frag_samplers = r#"
uniform sampler2D uTex2D;
uniform sampler2DArray uTex2DArr;
uniform sampler3D uTex3D;
uniform samplerCube uTexCube;
uniform isampler2D uITex2D;
uniform usampler2D uUTex2D;
uniform sampler2DShadow uShadow2D;
uniform samplerCubeShadow uShadowCube;
in vec3 vCoord;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 s2d = texture(uTex2D, vCoord.xy);
    vec4 sarr = texture(uTex2DArr, vCoord);
    vec4 s3d = texture(uTex3D, vCoord);
    vec4 scube = texture(uTexCube, vCoord);
    vec4 slod = textureLod(uTex2D, vCoord.xy, 1.0);
    vec4 sgrad = textureGrad(uTex2D, vCoord.xy, vec2(0.01, 0.0), vec2(0.0, 0.01));
    vec4 sproj = textureProj(uTex2D, vec3(vCoord.xy, 1.0));
    ivec4 itx = texelFetch(uITex2D, ivec2(0, 0), 0);
    uvec4 utx = texelFetch(uUTex2D, ivec2(0, 0), 0);
    ivec2 sz = textureSize(uTex2D, 0);
    float sh2 = texture(uShadow2D, vec3(vCoord.xy, 0.5));
    float shc = texture(uShadowCube, vec4(normalize(vCoord + vec3(0.0, 0.0, 1.0)), 0.5));
    outColor = s2d + sarr + s3d + scube + slod + sgrad + sproj
        + vec4(float(itx.r), float(utx.r), float(sz.x), sh2 + shc) * 0.01;
}
"#;
    let c_smp = compile_essl_stage_with_conventions(
        "all_samplers",
        "all_samplers_frag",
        frag_samplers,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &glsl3_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("all sampler & texture functions must Naga-validate");
    let wgsl = c_smp.wgsl.as_deref().unwrap();
    for expected in [
        "texture_2d<f32>",
        "texture_2d_array<f32>",
        "texture_3d<f32>",
        "texture_cube<f32>",
        "texture_2d<i32>",
        "texture_2d<u32>",
        "texture_depth_2d",
        "texture_depth_cube",
        "sampler_comparison",
        "textureSample(",
        "textureSampleLevel(",
        "textureSampleGrad(",
        "textureLoad(",
        "textureDimensions(",
        "textureSampleCompareLevel(",
        "f3d_textureProj",
    ] {
        assert!(
            wgsl.contains(expected),
            "missing `{expected}` in WGSL:\n{wgsl}"
        );
    }
    assert!(
        c_smp
            .normalized
            .interface
            .samplers
            .iter()
            .any(|s| s.name == "uITex2D" && s.is_integer)
    );
    assert!(
        c_smp
            .normalized
            .interface
            .samplers
            .iter()
            .any(|s| s.name == "uShadow2D" && s.is_shadow)
    );

    // Verify std140 vs WGSL layout table & byte offsets (vec3 + trailing float, mat3 48B, mat2 32B, arrays 16B).
    assert!(STD140_WGSL_LAYOUT_TABLE.len() >= 15);
    let mat2_rule = lookup_std140_rule("mat2").unwrap();
    assert_eq!((mat2_rule.std140_size, mat2_rule.wgsl_size), (32, 16));
    let mat3_rule = lookup_std140_rule("mat3").unwrap();
    assert_eq!(mat3_rule.std140_size, 48);

    let mk_u = |name: &str, ty: &str, arr: Option<&str>| UniformVar {
        name: name.to_string(),
        glsl_type: ty.to_string(),
        std140_type: if ty == "bool" {
            "uint".to_string()
        } else {
            ty.to_string()
        },
        array_suffix: arr.map(str::to_string),
        lowered_from_bool: ty == "bool",
        origin: SourceOrigin::new("test", 1),
    };
    let layout = compute_std140_layout(&[
        mk_u("mvp", "mat4", None),             // 0..64
        mk_u("normalMat", "mat3", None),       // 64..112 (48B)
        mk_u("color", "vec3", None),           // 112..124 (12B)
        mk_u("opacity", "float", None),        // 124..128 (packs right after vec3!)
        mk_u("enabled", "bool", None),         // 128..132 (uint 4B)
        mk_u("weights", "float", Some("[3]")), // 144..192 (16B align, 3*16=48B)
    ]);
    assert!(layout.exact_primitives_only);
    assert_eq!(layout.fields[0].offset, 0);
    assert_eq!(layout.fields[1].offset, 64);
    assert_eq!(layout.fields[1].size, 48);
    assert_eq!(layout.fields[2].offset, 112);
    assert_eq!(layout.fields[3].offset, 124);
    assert_eq!(layout.fields[4].offset, 128);
    assert_eq!(layout.fields[5].offset, 144);
    assert_eq!(layout.fields[5].array_stride, 16);
    assert_eq!(layout.total_bytes, 192);

    // Verify attribute normalization table (incl. 3-component Uint8 normalized repack!).
    assert!(
        VERTEX_ATTRIBUTE_NORMALIZATION_TABLE
            .iter()
            .any(|e| e.typed_array == "Uint8Array"
                && e.item_size == 3
                && e.normalized
                && e.gpu_vertex_format == "unorm8x4"
                && e.requires_cpu_repack)
    );

    // Verify point-sprite quad expansion WGSL validates cleanly for both WebGL & WebGPU.
    let ps_gl = emit_point_sprite_quad_wgsl(&PointSpriteQuadOptions {
        source_system: SourceCoordinateSystem::WebGL,
        size_attenuation: true,
        ..PointSpriteQuadOptions::default()
    });
    assert!(ps_gl.contains("clip.z = clip.z * 0.5 + clip.w * 0.5;"));
    assert!(ps_gl.contains("point_coord"));
    validate_wgsl_module(&ps_gl, &limits).expect("point-sprite WebGL WGSL valid");

    let ps_gpu = emit_point_sprite_quad_wgsl(&PointSpriteQuadOptions {
        source_system: SourceCoordinateSystem::WebGPU,
        ..PointSpriteQuadOptions::default()
    });
    assert!(!ps_gpu.contains("clip.z = clip.z * 0.5"));
    validate_wgsl_module(&ps_gpu, &limits).expect("point-sprite WebGPU WGSL valid");

    // Verify wide-line route classification.
    assert_eq!(
        classify_line_route("LineBasicMaterial", 5.0).0,
        WideLineRoute::NativeOnePixelLine
    );
    assert_eq!(
        classify_line_route("LineMaterial", 5.0).0,
        WideLineRoute::ScreenSpaceQuadExpansion
    );

    // Verify dead-function call-graph pruning removes unused normal/uv from meshbasic!
    let root = repo_root();
    let chunks = load_r186_shader_chunks(&root);
    let (bv, bf) = load_shaderlib_pair(&root, "meshbasic");
    let bopts = ProgramAssemblyOptions {
        include_colorspace_helpers: true,
        opaque: true,
        ..ProgramAssemblyOptions::default()
    };
    let mb = compile_essl_program_with_conventions(
        "meshbasic_pruned",
        &bv,
        &bf,
        &chunks,
        &bopts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("meshbasic pruned");
    let v_inputs: Vec<&str> = mb
        .vertex
        .normalized
        .interface
        .inputs
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert_eq!(
        v_inputs,
        vec!["position"],
        "meshbasic should keep only `position` after call-graph pruning"
    );
}

#[test]
fn f3d_15a_2_and_3_and_4_full_corpus_translate_and_export() {
    let root = repo_root();
    let chunks = load_r186_shader_chunks(&root);
    let limits = DeviceLimits::default_webgpu_limits();
    let webgl_conv = CoordinateConventionOptions::webgl_source();
    let wgpu_conv = CoordinateConventionOptions::webgpu_source();
    let raw_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        ..ProgramAssemblyOptions::default()
    };
    let glsl3_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        glsl_version: GlslVersion::Glsl3,
        ..ProgramAssemblyOptions::default()
    };

    // === 1. 7k8.4 E2E convention shader scenes ===
    let mut conv_modules = Vec::new();
    let mut push_conv = |name: &str, prog: &f3d_shader::CompiledProgram| {
        conv_modules.push(format!(
            "{{\"name\":\"{name}\",\"vert\":\"{}\",\"frag\":\"{}\",\"vert_iface\":{},\"frag_iface\":{},\"vert_transforms\":{},\"frag_transforms\":{}}}",
            json_escape(prog.vertex.wgsl.as_deref().unwrap()),
            json_escape(prog.fragment.wgsl.as_deref().unwrap()),
            serialize_interface_json(&prog.vertex.normalized.interface),
            serialize_interface_json(&prog.fragment.normalized.interface),
            serialize_transforms_json(&prog.vertex.normalized.applied_transforms),
            serialize_transforms_json(&prog.fragment.normalized.applied_transforms),
        ));
    };

    let c_front = compile_essl_program_with_conventions(
        "front_facing",
        "attribute vec3 position; void main(){ gl_Position = vec4(position, 1.0); }",
        "void main(){ gl_FragColor = gl_FrontFacing ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }",
        &ChunkTable::new(),
        &raw_opts,
        &webgl_conv,
        &limits,
    ).expect("front_facing");
    push_conv("front_facing", &c_front);

    let c_flat_inst = compile_essl_program_with_conventions(
        "flat_int_instance",
        "layout(location=0) in vec3 position; layout(location=1) in ivec2 aTag; out ivec2 vTag; out int vInst; void main(){ vTag = aTag; vInst = gl_InstanceID; gl_Position = vec4(position, 1.0); }",
        "in ivec2 vTag; in int vInst; layout(location=0) out vec4 outColor; void main(){ outColor = vec4(float(vTag.x)/255.0, float(vTag.y)/255.0, float(vInst == 0 ? 255 : vInst * 40)/255.0, 1.0); }",
        &ChunkTable::new(),
        &glsl3_opts,
        &webgl_conv,
        &limits,
    ).expect("flat_int_instance");
    push_conv("flat_int_instance", &c_flat_inst);

    let c_frag_depth = compile_essl_program_with_conventions(
        "frag_depth",
        "attribute vec3 position; void main(){ gl_Position = vec4(position, 1.0); }",
        "uniform vec4 uColor; uniform float uDepth; void main(){ gl_FragDepth = uDepth; gl_FragColor = uColor; }",
        &ChunkTable::new(),
        &raw_opts,
        &webgl_conv,
        &limits,
    ).expect("frag_depth");
    push_conv("frag_depth", &c_frag_depth);

    let c_mrt = compile_essl_program_with_conventions(
        "mrt_frag_data",
        "attribute vec3 position; void main(){ gl_Position = vec4(position, 1.0); }",
        "void main(){ gl_FragData[0] = vec4(1.0, 0.0, 0.0, 1.0); gl_FragData[1] = vec4(0.0, 0.0, 1.0, 1.0); }",
        &ChunkTable::new(),
        &raw_opts,
        &webgl_conv,
        &limits,
    ).expect("mrt_frag_data");
    push_conv("mrt_frag_data", &c_mrt);

    let c_depth_gl = compile_essl_program_with_conventions(
        "clip_depth_webgl",
        "attribute vec3 position; uniform float uZ; void main(){ gl_Position = vec4(position.xy, uZ, 1.0); }",
        "uniform vec4 uColor; void main(){ gl_FragColor = uColor; }",
        &ChunkTable::new(),
        &raw_opts,
        &webgl_conv,
        &limits,
    ).expect("clip_depth_webgl");
    push_conv("clip_depth_webgl", &c_depth_gl);

    let c_depth_gpu = compile_essl_program_with_conventions(
        "clip_depth_webgpu",
        "attribute vec3 position; uniform float uZ; void main(){ gl_Position = vec4(position.xy, uZ, 1.0); }",
        "uniform vec4 uColor; void main(){ gl_FragColor = uColor; }",
        &ChunkTable::new(),
        &raw_opts,
        &wgpu_conv,
        &limits,
    ).expect("clip_depth_webgpu");
    push_conv("clip_depth_webgpu", &c_depth_gpu);

    let c_fcy = compile_essl_program_with_conventions(
        "frag_coord_y_flip",
        "attribute vec3 position; void main(){ gl_Position = vec4(position, 1.0); }",
        "void main(){ float bottom = gl_FragCoord.y < 16.0 ? 1.0 : 0.0; gl_FragColor = vec4(bottom, 1.0 - bottom, 0.0, 1.0); }",
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions {
            frag_coord_y: FragCoordYPolicy::BottomLeftFlip,
            ..CoordinateConventionOptions::webgl_source()
        },
        &limits,
    ).expect("frag_coord_y_flip");
    push_conv("frag_coord_y_flip", &c_fcy);

    let point_sprite_wgsl = emit_point_sprite_quad_wgsl(&PointSpriteQuadOptions {
        source_system: SourceCoordinateSystem::WebGL,
        size_attenuation: false,
        ..PointSpriteQuadOptions::default()
    });

    // === 2. 7k8.3 H1 MeshToonNodeMaterial TSL lowering ===
    let mut h1_variants = Vec::new();
    for spec in [
        ToonGraphSpec::h1_regular(),
        ToonGraphSpec::h1_instanced(false),
        ToonGraphSpec::h1_instanced(true),
        ToonGraphSpec::h1_with_gradient_map(),
    ] {
        let lowered = lower_mesh_toon_node_graph(&spec, &limits).expect("lower H1 toon");
        assert!(lowered.fully_translated && lowered.fallback_count == 0);
        let cov_json: Vec<String> = lowered
            .coverage
            .iter()
            .map(|c| {
                format!(
                    "{{\"node\":\"{}\",\"status\":\"{}\",\"detail\":\"{}\"}}",
                    json_escape(&c.node),
                    c.status.as_str(),
                    json_escape(&c.detail)
                )
            })
            .collect();
        h1_variants.push(format!(
            "{{\"label\":\"{}\",\"fully_translated\":true,\"translated_count\":{},\"fallback_count\":{},\"ir_op_count\":{},\"wgsl\":\"{}\",\"coverage\":[{}]}}",
            json_escape(&lowered.label),
            lowered.translated_count,
            lowered.fallback_count,
            lowered.ir_ops.len(),
            json_escape(lowered.wgsl.as_deref().unwrap()),
            cov_json.join(",")
        ));
    }
    // Disclosed fallback variant (verifies `{node, status: "retained-builder-fallback"}`).
    let mut fb_spec = ToonGraphSpec::h1_regular();
    fb_spec.label = String::from("h1_toon_custom_fallback_probe");
    fb_spec.nodes.push(ToonNodeKind::CustomOrUnsupported {
        node_class: String::from("CustomProceduralNode"),
        reason: String::from("probe verifying explicit retained upstream WGSLNodeBuilder fallback"),
    });
    let fb_lowered = lower_mesh_toon_node_graph(&fb_spec, &limits).expect("fallback probe");
    assert!(!fb_lowered.fully_translated && fb_lowered.fallback_count == 1);
    assert!(
        fb_lowered
            .coverage
            .iter()
            .any(|c| c.status == NodeLowerStatus::RetainedBuilderFallback)
    );

    // === 3. 7k8.2 H2 finite shader corpus (4 ToonShader.js + all 9 built-in ShaderLib branches + flat_shaded) ===
    let toon_path = root.join("upstream/three.js/examples/jsm/shaders/ToonShader.js");
    let toon_js = fs::read_to_string(&toon_path).expect("read pinned ToonShader.js");
    assert!(toon_js.len() > 5000);

    let h2_base_opts = || {
        let mut o = ProgramAssemblyOptions {
            is_raw_shader: false,
            include_colorspace_helpers: true,
            output_srgb: true,
            opaque: true,
            ..ProgramAssemblyOptions::default()
        };
        o.light_nums.num_dir_lights = 1;
        o.light_nums.num_point_lights = 1;
        o
    };

    let mut h2_cases: Vec<(&str, &str, String, String, ProgramAssemblyOptions)> = Vec::new();
    for (branch, const_name) in [
        ("toon1", "ToonShader1"),
        ("toon2", "ToonShader2"),
        ("hatching", "ToonShaderHatching"),
        ("dotted", "ToonShaderDotted"),
    ] {
        let (v, f) = extract_toon_shader_pair(&toon_js, const_name);
        h2_cases.push((branch, const_name, v, f, h2_base_opts()));
    }

    // 1. shiny: MeshStandardMaterial (meshphysical + STANDARD + PMREM CUBE_UV envMap, h=256)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphysical");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("STANDARD"), String::new());
        o.defines.insert(String::from("USE_ENVMAP"), String::new());
        o.defines
            .insert(String::from("ENVMAP_TYPE_CUBE_UV"), String::new());
        o.defines
            .insert(String::from("ENVMAP_MODE_REFLECTION"), String::new());
        o.defines
            .insert(String::from("ENVMAP_BLENDING_NONE"), String::new());
        // Exact generateCubeUVSize(256) from pinned WebGLProgram.js:398-410
        o.defines.insert(
            String::from("CUBEUV_TEXEL_WIDTH"),
            String::from("0.002976190476190476"),
        );
        o.defines.insert(
            String::from("CUBEUV_TEXEL_HEIGHT"),
            String::from("0.00390625"),
        );
        o.defines
            .insert(String::from("CUBEUV_MAX_MIP"), String::from("6.0"));
        h2_cases.push(("shiny", "meshphysical(STANDARD+CUBE_UV)", v, f, o));
    }
    // 1b. shiny_direct: MeshStandardMaterial without envMap (direct light differential test)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphysical");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("STANDARD"), String::new());
        h2_cases.push(("shiny_direct", "meshphysical(STANDARD)", v, f, o));
    }
    // 2. chrome: MeshLambertMaterial + CubeReflectionMapping
    {
        let (v, f) = load_shaderlib_pair(&root, "meshlambert");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("USE_ENVMAP"), String::new());
        o.defines
            .insert(String::from("ENVMAP_TYPE_CUBE"), String::new());
        o.defines
            .insert(String::from("ENVMAP_MODE_REFLECTION"), String::new());
        o.defines
            .insert(String::from("ENVMAP_BLENDING_MULTIPLY"), String::new());
        h2_cases.push(("chrome", "meshlambert(CUBE_REFLECTION)", v, f, o));
    }
    // 3. liquid: MeshLambertMaterial + CubeRefractionMapping
    {
        let (v, f) = load_shaderlib_pair(&root, "meshlambert");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("USE_ENVMAP"), String::new());
        o.defines
            .insert(String::from("ENVMAP_TYPE_CUBE"), String::new());
        o.defines
            .insert(String::from("ENVMAP_MODE_REFRACTION"), String::new());
        o.defines
            .insert(String::from("ENVMAP_BLENDING_MULTIPLY"), String::new());
        h2_cases.push(("liquid", "meshlambert(CUBE_REFRACTION)", v, f, o));
    }
    // 4. matte: MeshPhongMaterial (shininess: 1)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphong");
        h2_cases.push(("matte", "meshphong", v, f, h2_base_opts()));
    }
    // 5. flat: MeshLambertMaterial (exact webgl_marchingcubes.html line 181 branch)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshlambert");
        h2_cases.push(("flat", "meshlambert", v, f, h2_base_opts()));
    }
    // 5b. flat_shaded: MeshLambertMaterial + FLAT_SHADED (tests dFdy sign flip!)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshlambert");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("FLAT_SHADED"), String::new());
        h2_cases.push(("flat_shaded", "meshlambert(FLAT_SHADED)", v, f, o));
    }
    // 6. textured: MeshPhongMaterial + USE_MAP + USE_UV
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphong");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("USE_MAP"), String::new());
        o.defines.insert(String::from("USE_UV"), String::new());
        o.defines
            .insert(String::from("MAP_UV"), String::from("vUv"));
        o.extra_prefix_lines
            .push(String::from("uniform mat3 mapTransform;"));
        h2_cases.push(("textured", "meshphong(USE_MAP)", v, f, o));
    }
    // 7. colors: MeshPhongMaterial + USE_COLOR
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphong");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("USE_COLOR"), String::new());
        h2_cases.push(("colors", "meshphong(USE_COLOR)", v, f, o));
    }
    // 8. multiColors: MeshPhongMaterial + USE_COLOR (same ShaderLib program, distinct H2 branch)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphong");
        let mut o = h2_base_opts();
        o.defines.insert(String::from("USE_COLOR"), String::new());
        h2_cases.push(("multiColors", "meshphong(USE_COLOR)", v, f, o));
    }
    // 9. plastic: MeshPhongMaterial (shininess: 250)
    {
        let (v, f) = load_shaderlib_pair(&root, "meshphong");
        h2_cases.push(("plastic", "meshphong", v, f, h2_base_opts()));
    }

    let mut h2_json = Vec::new();
    let mut failures = Vec::new();
    for (branch, kind, vert, frag, opts) in h2_cases {
        let t0 = Instant::now();
        let compiled = match compile_essl_program_with_conventions(
            branch,
            &vert,
            &frag,
            &chunks,
            &opts,
            &webgl_conv,
            &limits,
        ) {
            Ok(c) => c,
            Err(err) => {
                failures.push(format!("{branch} [{kind}]: {err}"));
                continue;
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vw = compiled.vertex.wgsl.as_deref().unwrap();
        let fw = compiled.fragment.wgsl.as_deref().unwrap();
        assert!(
            vw.contains("@vertex") && fw.contains("@fragment"),
            "{branch}"
        );

        // Verify hatching & dotted actually apply bottom-left gl_FragCoord.y flip + floor mod!
        if matches!(branch, "hatching" | "dotted") {
            assert!(
                compiled
                    .fragment
                    .normalized
                    .interface
                    .uniforms
                    .iter()
                    .any(|u| u.name == "f3d_viewport_height"),
                "{branch} missing f3d_viewport_height"
            );
            assert!(
                fw.contains("floor("),
                "{branch} must use GLSL floor mod, not truncating %"
            );
        }
        // Verify flat_shaded actually negates dFdy!
        if branch == "flat_shaded" {
            assert!(
                compiled
                    .fragment
                    .normalized
                    .applied_transforms
                    .iter()
                    .any(|e| e.kind == "dfdy-sign-flip" && e.applied),
                "flat_shaded must apply dfdy-sign-flip"
            );
        }
        // Every WebGL H2 program must apply clip-depth Z remap once.
        assert!(
            compiled
                .vertex
                .normalized
                .applied_transforms
                .iter()
                .any(|e| e.kind == "clip-depth-z-remap" && e.applied && e.sites >= 1),
            "{branch} missing clip-depth-z-remap"
        );

        let v_chunks: Vec<String> = compiled
            .vertex
            .preprocessed
            .included_chunks
            .iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();
        let f_chunks: Vec<String> = compiled
            .fragment
            .preprocessed
            .included_chunks
            .iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();

        h2_json.push(format!(
            "{{\"branch\":\"{branch}\",\"kind\":\"{}\",\"ms\":{ms:.3},\"precompiled\":true,\"vert_wgsl_bytes\":{},\"frag_wgsl_bytes\":{},\"vert_chunks\":[{}],\"frag_chunks\":[{}],\"vert_iface\":{},\"frag_iface\":{},\"vert_transforms\":{},\"frag_transforms\":{},\"vert\":\"{}\",\"frag\":\"{}\"}}",
            json_escape(kind),
            vw.len(),
            fw.len(),
            v_chunks.join(","),
            f_chunks.join(","),
            serialize_interface_json(&compiled.vertex.normalized.interface),
            serialize_interface_json(&compiled.fragment.normalized.interface),
            serialize_transforms_json(&compiled.vertex.normalized.applied_transforms),
            serialize_transforms_json(&compiled.fragment.normalized.applied_transforms),
            json_escape(vw),
            json_escape(fw),
        ));
    }

    assert!(
        failures.is_empty(),
        "H2 shader corpus translation failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );

    if std::env::var("F3D_PRINT_15A").is_ok_and(|v| v == "1") {
        println!(
            "F3D_15A_JSON_BEGIN\n{{\"toon_shader_bytes\":{},\"toon_shader_git_blob_sha1\":\"59daae98f2616852b03e92021a59755bfe5fc428\",\"conventions_modules\":[{}],\"point_sprite_wgsl\":\"{}\",\"h1_toon_variants\":[{}],\"h2_programs\":[{}]}}\nF3D_15A_JSON_END",
            toon_js.len(),
            conv_modules.join(","),
            json_escape(&point_sprite_wgsl),
            h1_variants.join(","),
            h2_json.join(","),
        );
    }
}

#[test]
fn round1_fresh_eyes_normalizer_conventions_and_toon_regressions() {
    let limits = DeviceLimits::default_webgpu_limits();
    let raw_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        ..ProgramAssemblyOptions::default()
    };

    // 1. Trailing unbraced `if (cond) return;` must STILL remap clip Z on fallthrough exit,
    //    whereas an unconditional trailing `return;` must not emit a duplicate epilogue.
    let v_unbraced = r#"
attribute vec3 position;
uniform float flag;
void main() {
    gl_Position = vec4(position, 1.0);
    if (flag > 0.5) return;
}
"#;
    let unbraced = compile_essl_stage_with_conventions(
        "reg_unbraced_ret",
        "reg_unbraced_ret.vert",
        v_unbraced,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("trailing unbraced if return must compile");
    let remap_count = unbraced
        .normalized
        .glsl450
        .matches("gl_Position.z=gl_Position.z*0.5+gl_Position.w*0.5;")
        .count();
    assert_eq!(
        remap_count, 2,
        "expected remap inside early return AND on fallthrough exit:\n{}",
        unbraced.normalized.glsl450
    );

    let v_top_ret = r#"
attribute vec3 position;
void main() {
    gl_Position = vec4(position, 1.0);
    return;
}
"#;
    let top_ret = compile_essl_stage_with_conventions(
        "reg_top_ret",
        "reg_top_ret.vert",
        v_top_ret,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("unconditional trailing return must compile");
    assert_eq!(
        top_ret
            .normalized
            .glsl450
            .matches("gl_Position.z=gl_Position.z*0.5+gl_Position.w*0.5;")
            .count(),
        1,
        "unconditional trailing return must not duplicate epilogue:\n{}",
        top_ret.normalized.glsl450
    );

    // 2. FlipSampleV targeting ONLY a helper function's sampler parameter name emits `f3d_flip_v`,
    //    and `textureProj` with FlipSampleV emits `f3d_textureProj_flipv` + `f3d_flip_v`.
    let mut flip_param_conv = CoordinateConventionOptions::webgl_source();
    flip_param_conv.texture_flip_y = TextureFlipYPolicy::FlipSampleV;
    flip_param_conv
        .flip_v_samplers
        .insert(String::from("sParam"));
    let f_flip_param = r#"
precision highp float;
uniform sampler2D uTex;
varying vec2 vUv;
vec4 readIt(sampler2D, vec2);
vec4 readIt(const in highp sampler2D sParam, vec2 uv) {
    return texture2D(sParam, uv) + texture2DProj(sParam, vec3(uv, 1.0));
}
vec4 readOther(in const mediump sampler2D sOther, vec2 uv) {
    return mix(texture2D(sOther, uv), texture2D(sOther, uv * 0.5), 0.5);
}
void main() {
    gl_FragColor = readIt(uTex, vUv) + readOther(uTex, vUv);
}
"#;
    let flip_param = compile_essl_stage_with_conventions(
        "reg_flip_param_and_proto",
        "reg_flip_param_and_proto.frag",
        f_flip_param,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &flip_param_conv,
        &limits,
    )
    .expect(
        "param sampler flipV, textureProj flipV, unnamed proto, and qualifier combos must compile",
    );
    assert!(
        flip_param
            .normalized
            .glsl450
            .contains("vec2 f3d_flip_v(vec2 uv)")
    );
    assert!(
        flip_param
            .normalized
            .glsl450
            .contains("f3d_textureProj_flipv(")
    );
    assert!(
        flip_param
            .normalized
            .glsl450
            .contains("vec4 readIt(texture2D, sampler, vec2);"),
        "{}",
        flip_param.normalized.glsl450
    );
    assert!(
        !flip_param.normalized.glsl450.contains("in texture2D"),
        "must strip `in` before split sampler parameter:\n{}",
        flip_param.normalized.glsl450
    );
    assert!(
        flip_param
            .wgsl
            .as_deref()
            .is_some_and(|w| w.contains("@fragment"))
    );

    // 3. Function prototype parameter names must NOT pull dead vertex attributes into interface.
    let v_proto = r#"
attribute vec3 position;
attribute vec3 normal;
vec3 keepAlive(vec3 normal);
vec3 keepAlive(vec3 p) { return p * 2.0; }
void main() {
    gl_Position = vec4(keepAlive(position), 1.0);
}
"#;
    let proto = compile_essl_stage_with_conventions(
        "reg_proto_ident_leak",
        "reg_proto_ident_leak.vert",
        v_proto,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("prototype with shadowed attr name must compile");
    let input_names: Vec<&str> = proto
        .normalized
        .interface
        .inputs
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert_eq!(input_names, vec!["position"]);

    // 4. Local variable initializer self-shadowing (`float opacity = opacity * 0.5;`)
    //    and multi-declarator scoping read uniforms on RHS BEFORE entering local scope.
    let f_shadow = r#"
precision highp float;
uniform float opacity;
uniform float scale;
void main() {
    float opacity = opacity * 0.5;
    float a = opacity, scale = scale + a;
    gl_FragColor = vec4(scale, a, opacity, opacity);
}
"#;
    let shadow = compile_essl_stage_with_conventions(
        "reg_local_init_shadow",
        "reg_local_init_shadow.frag",
        f_shadow,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("local initializer self-shadowing must compile");
    let glsl = &shadow.normalized.glsl450;
    assert!(glsl.contains("float opacity=f3d_u.opacity*0.5;"), "{glsl}");
    assert!(
        glsl.contains("float a=opacity, scale=f3d_u.scale+a;"),
        "{glsl}"
    );
    assert!(
        glsl.contains("pc_fragColor=vec4(scale, a, opacity, opacity);"),
        "{glsl}"
    );

    // 5. BuiltinUsage.normalized_as matches emitted `int(...)` expressions.
    let v_ids = r#"
#version 300 es
in vec3 position;
flat out int vId;
void main() {
    vId = gl_VertexID + gl_InstanceID;
    gl_Position = vec4(position, 1.0);
}
"#;
    let ids = compile_essl_stage_with_conventions(
        "reg_builtin_labels",
        "reg_builtin_labels.vert",
        v_ids,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &ProgramAssemblyOptions {
            is_raw_shader: true,
            glsl_version: GlslVersion::Glsl3,
            ..ProgramAssemblyOptions::default()
        },
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("vertex/instance ID labels must compile");
    let vid_label = ids
        .normalized
        .interface
        .builtins
        .iter()
        .find(|b| b.name == "gl_VertexID")
        .map(|b| b.normalized_as.as_str());
    let iid_label = ids
        .normalized
        .interface
        .builtins
        .iter()
        .find(|b| b.name == "gl_InstanceID")
        .map(|b| b.normalized_as.as_str());
    assert_eq!(vid_label, Some("int(gl_VertexIndex)"));
    assert_eq!(
        iid_label,
        Some("int(uint(gl_InstanceIndex) - f3d_u.f3d_base_instance)")
    );

    // 6. Nested unresolved legacy texture2D fallback + texture2DProjGradEXT upgrade.
    let pre_grad = f3d_shader::preprocess_essl(
        "reg_proj_grad",
        "precision highp float; varying vec4 vP; void main(){ gl_FragColor = mix(texture2DProjGradEXT(arr[0], vP, vec2(0.0), vec2(0.0)), texture2D(arr[1], vP.xy), 0.5); }",
        &ChunkTable::new(),
        &std::collections::BTreeMap::new(),
    )
    .expect("preprocess");
    let norm_grad = f3d_shader::normalize_essl_stage(
        &pre_grad,
        ShaderStage::Fragment,
        1,
        &std::collections::BTreeMap::new(),
        &BTreeSet::new(),
    )
    .expect("normalize");
    assert!(
        norm_grad.glsl450.contains("textureProjGrad("),
        "{}",
        norm_grad.glsl450
    );
    assert!(
        norm_grad.glsl450.contains(", texture(arr[1]"),
        "{}",
        norm_grad.glsl450
    );

    // 7. Conventions: Int16Array(3, norm) repack entry, point-sprite comment honesty, round_up safety.
    assert!(VERTEX_ATTRIBUTE_NORMALIZATION_TABLE.iter().any(|e| {
        e.typed_array == "Int16Array"
            && e.item_size == 3
            && e.normalized
            && e.gpu_vertex_format == "snorm16x4"
            && e.requires_cpu_repack
    }));
    let ps = emit_point_sprite_quad_wgsl(&PointSpriteQuadOptions::default());
    assert!(!ps.contains("when alpha < 0"));
    let huge = compute_std140_layout(&[UniformVar {
        name: String::from("big"),
        glsl_type: String::from("float"),
        std140_type: String::from("float"),
        array_suffix: Some(String::from("[300000000]")),
        lowered_from_bool: false,
        origin: SourceOrigin::new("t", 1),
    }]);
    assert_eq!(huge.total_bytes, u32::MAX);

    // 8. ToonNode zero directional lights emits 1-slot placeholder array clamped to 0u iterations.
    let mut zero_light = ToonGraphSpec::h1_regular();
    zero_light.num_dir_lights = 0;
    let lowered_zero = lower_mesh_toon_node_graph(&zero_light, &limits).expect("lower 0 lights");
    let wgsl_zero = lowered_zero.wgsl.as_deref().expect("wgsl");
    assert!(wgsl_zero.contains("array<DirLight, 1>"));
    assert!(wgsl_zero.contains("min(frame.dir_light_count, 0u)"));
}

#[test]
fn round2_fresh_eyes_preprocess_link_bvec_and_sampler_array_regressions() {
    let limits = DeviceLimits::default_webgpu_limits();
    let raw_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        ..ProgramAssemblyOptions::default()
    };

    // 1. `#if` short-circuit evaluation must not fail with div-by-zero in untaken branches.
    let sc_src = "\
#if 0 && (1 / 0)
float bad_and = 1.0;
#endif
#if 1 || (1 / 0)
float ok_or = 1.0;
#endif
#if defined(NO_SUCH_MACRO) && (8 / NO_SUCH_MACRO > 1)
float bad_def = 1.0;
#endif
#if 0 ? (1 / 0) : (10 % 3 == 1)
float ok_tern = 1.0;
#endif
";
    let pre_sc = f3d_shader::preprocess_essl(
        "sc_test",
        sc_src,
        &ChunkTable::new(),
        &std::collections::BTreeMap::new(),
    )
    .expect("short-circuit #if must not divide by zero");
    assert!(!pre_sc.source.contains("bad_and"));
    assert!(!pre_sc.source.contains("bad_def"));
    assert!(pre_sc.source.contains("ok_or"));
    assert!(pre_sc.source.contains("ok_tern"));

    // 2. Active division-by-zero in `#if` still fails cleanly.
    let div0 = f3d_shader::preprocess_essl(
        "div0",
        "#if 1 && (1 / 0)\n#endif\n",
        &ChunkTable::new(),
        &std::collections::BTreeMap::new(),
    )
    .expect_err("active div-by-zero must fail");
    assert!(div0.message.contains("division by zero"), "{div0}");

    // 3. `extract_js_glsl_template` preserves UTF-8 and enforces whole-identifier export matching.
    let js_src = "\
export const vertexShader = /* glsl */`// wrong prefix\n`;
export const vertex = /* glsl */`// note — π² ok\nvoid main() {}\n`;
";
    let extracted = extract_js_glsl_template(js_src, Some("vertex")).expect("extract vertex");
    assert!(extracted.contains("— π²"), "UTF-8 corrupted: {extracted}");
    assert!(!extracted.contains("wrong prefix"));

    // 4. `apply_token_paste` preserves non-ASCII UTF-8 comments/text.
    let pre_utf8 = f3d_shader::preprocess_essl(
        "utf8_paste",
        "#define JOIN(a, b) a ## _ ## b\nfloat JOIN(foo, bar) = 1.0; // π\n",
        &ChunkTable::new(),
        &std::collections::BTreeMap::new(),
    )
    .expect("utf8 paste");
    assert!(pre_utf8.source.contains("foo_bar"));

    // 5. `#pragma unroll_loop` handles no spaces around `=`, `<=`, `+=1`, and tabs.
    let unroll_src = "\
float acc = 0.0;
#pragma unroll_loop_start
for(int i=0; i<=2; i\t+= 1) {
    acc += vals[i] + float(UNROLLED_LOOP_INDEX);
}
#pragma unroll_loop_end
";
    let pre_unroll = f3d_shader::preprocess_essl(
        "unroll_compact",
        unroll_src,
        &ChunkTable::new(),
        &std::collections::BTreeMap::new(),
    )
    .expect("compact unroll_loop");
    assert!(pre_unroll.source.contains("vals[ 0 ] + float(0)"));
    assert!(pre_unroll.source.contains("vals[ 2 ] + float(2)"));

    // 6. Array varying `@location` slot sizing prevents collision (`vec4[2]` takes 0..=1, next gets 2).
    let v_arr = "\
attribute vec3 position;
varying vec4 vShadow[2];
varying vec3 vNorm;
void main() {
    vShadow[0] = vec4(position, 1.0);
    vShadow[1] = vec4(position * 2.0, 1.0);
    vNorm = position;
    gl_Position = vec4(position, 1.0);
}
";
    let f_arr = "\
precision highp float;
varying vec4 vShadow[2];
varying vec3 vNorm;
void main() {
    gl_FragColor = vShadow[0] + vShadow[1] + vec4(vNorm, 1.0);
}
";
    let compiled_arr = compile_essl_program_with_conventions(
        "reg_array_varying_loc",
        v_arr,
        f_arr,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("array varying + following varying must not collide on @location");
    let sh_loc = compiled_arr
        .link
        .location_map
        .get("vShadow")
        .copied()
        .unwrap();
    let nm_loc = compiled_arr
        .link
        .location_map
        .get("vNorm")
        .copied()
        .unwrap();
    assert!(
        nm_loc >= sh_loc + 2 || sh_loc >= nm_loc + 1,
        "overlapping locations: vShadow={sh_loc}, vNorm={nm_loc}"
    );

    // 7. `cross_stage_link` rejects array-length mismatch and conflicting explicit locations.
    let f_arr_bad =
        "precision highp float; varying vec4 vShadow[3]; void main(){ gl_FragColor = vShadow[0]; }";
    let err_arr = compile_essl_program_with_conventions(
        "reg_arr_mis",
        v_arr,
        f_arr_bad,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("array length mismatch must fail link");
    assert_eq!(err_arr.phase, "link");

    let glsl3_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        glsl_version: GlslVersion::Glsl3,
        ..ProgramAssemblyOptions::default()
    };
    let v_loc_mis = "#version 300 es\nlayout(location = 0) out vec2 vA;\nvoid main(){ vA = vec2(0.0); gl_Position = vec4(0.0); }";
    let f_loc_mis = "#version 300 es\nprecision highp float;\nlayout(location = 2) in vec2 vA;\nout vec4 outC;\nvoid main(){ outC = vec4(vA, 0.0, 1.0); }";
    let err_loc = compile_essl_program_with_conventions(
        "reg_loc_mis",
        v_loc_mis,
        f_loc_mis,
        &ChunkTable::new(),
        &glsl3_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("conflicting explicit locations must fail link");
    assert_eq!(err_loc.phase, "link");
    assert!(
        err_loc.message.contains("explicit location mismatch"),
        "{err_loc}"
    );

    // 8. `uniform bvec3` & `uniform bool arr[2]` lower to `uvec3` / `uint[2]` and compile through Naga.
    let f_bvec = "\
precision highp float;
uniform bvec3 mask;
uniform bool switches[2];
void main() {
    float r = mask.x ? 1.0 : 0.0;
    float g = switches[1] ? 1.0 : 0.0;
    gl_FragColor = vec4(r, g, mask.z ? 1.0 : 0.0, 1.0);
}
";
    let bvec = compile_essl_stage_with_conventions(
        "reg_bvec",
        "reg_bvec.frag",
        f_bvec,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("bvec3 and bool[2] uniform lowering must compile through Naga");
    assert!(
        bvec.normalized.glsl450.contains("uvec3 mask;"),
        "{}",
        bvec.normalized.glsl450
    );
    assert!(
        bvec.normalized.glsl450.contains("uvec4 switches[2];"),
        "{}",
        bvec.normalized.glsl450
    );
    assert!(
        bvec.normalized
            .glsl450
            .contains("notEqual(f3d_u.mask, uvec3(0u))"),
        "{}",
        bvec.normalized.glsl450
    );
    assert!(
        bvec.normalized
            .glsl450
            .contains("(f3d_u.switches[1].x!=0u)"),
        "{}",
        bvec.normalized.glsl450
    );

    // 9. Constant-indexed sampler array scalarization (incl. helper fn arg + FlipSampleV base name)
    //    and honest rejection of dynamic / out-of-bounds indices.
    let mut flip_arr_conv = CoordinateConventionOptions::webgl_source();
    flip_arr_conv.texture_flip_y = TextureFlipYPolicy::FlipSampleV;
    flip_arr_conv.flip_v_samplers.insert(String::from("uMaps"));
    let f_sarr = "\
precision highp float;
uniform sampler2D uMaps[2];
varying vec2 vUv;
vec4 fetchHelper(sampler2D s, vec2 uv) { return texture2D(s, uv); }
void main() {
    gl_FragColor = fetchHelper(uMaps[0], vUv) + texture2D(uMaps[1], vUv);
}
";
    let sarr = compile_essl_stage_with_conventions(
        "reg_sampler_arr",
        "reg_sampler_arr.frag",
        f_sarr,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &flip_arr_conv,
        &limits,
    )
    .expect("constant-indexed sampler array must scalarize and compile through Naga");
    assert_eq!(sarr.normalized.interface.samplers.len(), 2);
    assert!(sarr.normalized.glsl450.contains("f3d_tex_uMaps_0"));
    assert!(sarr.normalized.glsl450.contains("f3d_tex_uMaps_1"));
    assert!(sarr.normalized.glsl450.contains("f3d_flip_v("));

    let f_sarr_dyn = "precision highp float; uniform sampler2D uMaps[2]; uniform int idx; void main(){ gl_FragColor = texture2D(uMaps[idx], vec2(0.5)); }";
    let err_dyn = compile_essl_stage_with_conventions(
        "reg_sarr_dyn",
        "reg_sarr_dyn.frag",
        f_sarr_dyn,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("dynamic sampler array index must fail cleanly");
    assert!(
        err_dyn.message.contains("constant integer literal index"),
        "{err_dyn}"
    );

    let f_sarr_oob = "precision highp float; uniform sampler2D uMaps[2]; void main(){ gl_FragColor = texture2D(uMaps[3], vec2(0.5)); }";
    let err_oob = compile_essl_stage_with_conventions(
        "reg_sarr_oob",
        "reg_sarr_oob.frag",
        f_sarr_oob,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("out-of-bounds sampler array index must fail cleanly");
    assert!(err_oob.message.contains("out of bounds"), "{err_oob}");

    // 10. `invariant layout(location = 0)` ordering and WGSL reversed `@binding(0) @group(0)`.
    let v_inv = "#version 300 es\nin vec3 position;\ninvariant layout(location = 1) out vec3 vP;\nvoid main(){ vP = position; gl_Position = vec4(position, 1.0); }";
    let inv = compile_essl_stage_with_conventions(
        "reg_inv_layout",
        "reg_inv_layout.vert",
        v_inv,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &glsl3_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("invariant before layout(location=1) must parse");
    assert_eq!(inv.normalized.interface.outputs[0].assigned_location, 1);

    let dup_rev = "@binding(0) @group(0) var<uniform> a: vec4<f32>;\n@group(0) @binding(0) var<uniform> b: vec4<f32>;\n@compute @workgroup_size(1) fn main() {}";
    assert!(matches!(
        validate_wgsl_module(dup_rev, &limits),
        Err(f3d_shader::ShaderError::DuplicateBinding {
            group: 0,
            binding: 0
        })
    ));

    // 11. `map_naga_error_to_diagnostic` prefers `Span { start: N }` over earlier `start: `.
    let mut lm = f3d_shader::LineMap::default();
    lm.push(SourceOrigin::new("chunk_a", 10), Vec::new());
    lm.push(SourceOrigin::new("chunk_b", 20), Vec::new());
    let diag = f3d_shader::essl::map_naga_error_to_diagnostic(
        "parse",
        "field start: 0 error at Span { start: 8, end: 10 }",
        "line001\nline002\n",
        &lm,
    );
    assert_eq!(diag.origin, Some(SourceOrigin::new("chunk_b", 20)));

    // 12. Matrix vertex inputs (`mat3`/`mat4`) split into consecutive vecN @location columns
    //     without rewriting shadowed function parameters.
    let v_mat = "\
attribute mat3 instBasis;
attribute vec3 position;
vec3 apply(mat3 instBasis, vec3 p) { return instBasis * p; }
void main() {
    gl_Position = vec4(apply(instBasis, position), 1.0);
}
";
    let mat_stage = compile_essl_stage_with_conventions(
        "reg_mat3_attr",
        "reg_mat3_attr.vert",
        v_mat,
        ShaderStage::Vertex,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::webgl_source(),
        &limits,
    )
    .expect("mat3 vertex attribute column splitting must compile through Naga");
    assert!(
        mat_stage
            .normalized
            .glsl450
            .contains("layout(location = 0) in vec3 f3d_col_instBasis_0;")
    );
    assert!(
        mat_stage
            .normalized
            .glsl450
            .contains("layout(location = 2) in vec3 f3d_col_instBasis_2;")
    );
    assert!(
        mat_stage
            .normalized
            .glsl450
            .contains("layout(location = 3) in vec3 position;")
    );
    assert!(mat_stage.normalized.glsl450.contains("return instBasis*p;"));
    assert!(mat_stage.normalized.glsl450.contains(
        "apply(mat3(f3d_col_instBasis_0, f3d_col_instBasis_1, f3d_col_instBasis_2), position)"
    ));
}

#[test]
fn round3_fresh_eyes_bool_subscripts_sampler_shadows_link_and_extract_regressions() {
    let limits = DeviceLimits::default_webgpu_limits();
    let raw_opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        glsl_version: GlslVersion::Glsl3,
        ..ProgramAssemblyOptions::default()
    };

    // 1. Non-array `bvec4[i]` component indexing -> scalar `(f3d_u.mask[i] != 0u)`, NOT
    //    `notEqual(f3d_u.mask[i], uvec4(0u))`; multi-dim `bool[2][2]` consumes both indices;
    //    `bvec2[2]` array element vs component index both compile cleanly through Naga.
    let f_bools = "\
uniform bvec4 mask;
uniform bvec2 pairArr[2];
uniform bool grid[2][2];
in vec2 vUv;
out vec4 outColor;
void main() {
    int c = vUv.x > 0.5 ? 2 : 0;
    bool bit = mask[c];
    bvec2 pair = pairArr[1];
    bool pairBit = pairArr[0][1];
    bool cell = grid[1][0];
    int len = grid.length();
    float v = (bit && pair.x && pairBit && cell && len == 2) ? 1.0 : 0.2;
    outColor = vec4(v, 0.0, 0.0, 1.0);
}
";
    let compiled_bools = compile_essl_stage_with_conventions(
        "reg_bool_subscripts",
        "reg_bool_subscripts.frag",
        f_bools,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("bvec component indexing, multi-dim bool array, and .length() must Naga-validate");
    let g = &compiled_bools.normalized.glsl450;
    assert!(
        g.contains("(f3d_u.mask[c]!=0u)"),
        "expected scalar component test:\n{g}"
    );
    assert!(
        g.contains("notEqual(f3d_u.pairArr[1].xy, uvec2(0u))"),
        "expected 16B-padded vec2 test:\n{g}"
    );
    assert!(
        g.contains("(f3d_u.pairArr[0][1]!=0u)"),
        "expected bvec array component test:\n{g}"
    );
    assert!(
        g.contains("(f3d_u.grid[1][0].x!=0u)"),
        "expected 16B-padded 2D bool array test:\n{g}"
    );
    assert!(
        g.contains("f3d_u.grid.length()"),
        "expected bare unindexed array for .length():\n{g}"
    );
    assert!(
        compiled_bools
            .normalized
            .applied_transforms
            .iter()
            .any(|t| t.kind == "pad-uniform-array-stride-16")
    );

    // 1b. Sub-16B scalar (`float[4]`) and `vec2[2]` uniform arrays pack into 16B `vec4` slots
    //     for WGSL 1.0 Safari parity (matching GLSL `std140` 16B element stride) without altering
    //     `.length()`, `.y` swizzles, or dynamic `[i][c]` component reads.
    let f_pad_arr = "\
uniform float weights[4];
uniform vec2 offsets[2];
in vec2 vUv;
out vec4 outColor;
void main() {
    int c = vUv.x > 0.5 ? 1 : 0;
    float w = weights[2] + float(weights.length());
    vec2 o = offsets[1];
    float oc = offsets[0][c] + offsets[0].y;
    outColor = vec4(w, o.x, o.y, oc);
}
";
    let pad_ok = compile_essl_stage_with_conventions(
        "reg_pad_arr16",
        "reg_pad_arr16.frag",
        f_pad_arr,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("padded float/vec2 uniform arrays must compile cleanly");
    let pw = pad_ok.wgsl.as_deref().unwrap();
    assert!(pw.contains("weights: array<vec4<f32>, 4>"), "{pw}");
    assert!(pw.contains("offsets: array<vec4<f32>, 2>"), "{pw}");
    assert_eq!(
        pad_ok.normalized.interface.uniform_layout.total_bytes,
        (4 + 2) * 16
    );

    // 1c. GLSL octal integer literals (`010` == 8, not decimal 10) in sampler array indices.
    let f_octal = "\
uniform sampler2D bank[9];
in vec2 vUv;
out vec4 outColor;
void main() { outColor = texture(bank[010], vUv); }
";
    let oct_ok = compile_essl_stage_with_conventions(
        "reg_octal_idx",
        "reg_octal_idx.frag",
        f_octal,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("octal literal bank[010] == bank[8] must be in bounds for len 9");
    assert_eq!(oct_ok.normalized.interface.samplers[0].name, "bank[8]");

    // 1d. WGSL-unsupported `isinf` / `isnan` (scalar + vector) lower via IEEE-754 `bitcast<u32>`.
    let f_infnan = "\
uniform float dist;
uniform vec3 dir;
out vec4 outColor;
void main() {
    bool infS = isinf(dist);
    bvec3 nanV = isnan(dir);
    outColor = vec4(infS ? 1.0 : 0.0, any(nanV) ? 1.0 : 0.0, 0.0, 1.0);
}
";
    let inf_ok = compile_essl_stage_with_conventions(
        "reg_isinf_isnan",
        "reg_isinf_isnan.frag",
        f_infnan,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("isinf/isnan polyfills must compile through Naga to WGSL");
    let iw = inf_ok.wgsl.as_deref().unwrap();
    assert!(
        iw.contains("bitcast<u32>") && iw.contains("bitcast<vec3<u32>>"),
        "{iw}"
    );
    assert!(
        inf_ok
            .normalized
            .applied_transforms
            .iter()
            .any(|t| t.kind == "polyfill-isinf-isnan")
    );

    // 2. Local variable shadowing (built-in & user struct types) of a sampler array, hex literal
    //    index `maps[0x1]`, and initializer reading outer `maps[0]` before shadow takes effect.
    let f_shadow_smp = "\
struct Box { float v; };
uniform sampler2D maps[2];
in vec2 vUv;
out vec4 outColor;
void main() {
    vec4 a = texture(maps[0x1], vUv);
    {
        float maps = texture(maps[0], vUv).r;
        a.r += maps;
    }
    {
        Box maps = Box(0.25);
        a.g += maps.v;
    }
    outColor = a;
}
";
    let smp_ok = compile_essl_stage_with_conventions(
        "reg_smp_shadow",
        "reg_smp_shadow.frag",
        f_shadow_smp,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("shadowed sampler array locals and hex literal index must compile");
    assert_eq!(smp_ok.normalized.interface.samplers.len(), 2);

    // 3. Multi-dimensional sampler array fails closed with a clear diagnostic.
    let f_2d_smp = "\
uniform sampler2D maps[2][2];
in vec2 vUv;
out vec4 outColor;
void main() { outColor = texture(maps[0][0], vUv); }
";
    let err_2d = compile_essl_stage_with_conventions(
        "reg_smp_2d",
        "reg_smp_2d.frag",
        f_2d_smp,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect_err("2D sampler array must be rejected");
    assert!(
        err_2d.message.contains("multi-dimensional sampler array"),
        "{err_2d}"
    );

    // 4. Scalarized `foo[0]` never collides with standalone `foo_0`.
    let f_col_smp = "\
uniform sampler2D foo_0;
uniform sampler2D foo[1];
in vec2 vUv;
out vec4 outColor;
void main() { outColor = texture(foo_0, vUv) + texture(foo[0], vUv); }
";
    let col_ok = compile_essl_stage_with_conventions(
        "reg_smp_ident_collision",
        "reg_smp_ident_collision.frag",
        f_col_smp,
        ShaderStage::Fragment,
        &ChunkTable::new(),
        &raw_opts,
        &CoordinateConventionOptions::neutral(),
        &limits,
    )
    .expect("foo_0 and foo[0] must disambiguate texture/sampler idents");
    assert_ne!(
        col_ok.normalized.interface.samplers[0].texture_ident,
        col_ok.normalized.interface.samplers[1].texture_ident
    );

    // 5. `cross_stage_link` reserves fragment-only explicit @location before auto-allocating,
    //    and rejects overlapping explicit locations across distinct varyings.
    let v_frag_loc = "\
in vec3 position;
out vec2 vAuto;
out vec3 vPinned;
void main() {
    vAuto = position.xy;
    vPinned = position;
    gl_Position = vec4(position, 1.0);
}
";
    let f_frag_loc = "\
in vec2 vAuto;
layout(location = 0) in vec3 vPinned;
out vec4 outColor;
void main() { outColor = vec4(vPinned + vec3(vAuto, 0.0), 1.0); }
";
    let linked = f3d_shader::compile_essl_program(
        "reg_frag_explicit_loc",
        v_frag_loc,
        f_frag_loc,
        &ChunkTable::new(),
        &raw_opts,
        &limits,
    )
    .expect("fragment-only explicit location 0 must not collide with earlier auto varying");
    assert_eq!(linked.link.location_map.get("vPinned"), Some(&0));
    assert_ne!(linked.link.location_map.get("vAuto"), Some(&0));

    let v_overlap = "\
in vec3 position;
layout(location = 0) out vec4 vArr[2];
layout(location = 1) out vec3 vBad;
void main() {
    vArr[0] = vec4(position, 1.0);
    vArr[1] = vec4(1.0);
    vBad = position;
    gl_Position = vec4(position, 1.0);
}
";
    let f_overlap = "\
in vec4 vArr[2];
in vec3 vBad;
out vec4 outColor;
void main() { outColor = vArr[0] + vArr[1] + vec4(vBad, 1.0); }
";
    let err_ov = f3d_shader::compile_essl_program(
        "reg_explicit_overlap",
        v_overlap,
        f_overlap,
        &ChunkTable::new(),
        &raw_opts,
        &limits,
    )
    .expect_err("overlapping explicit varying location slots must fail link");
    assert_eq!(err_ov.phase, "link");
    assert!(err_ov.message.contains("collision"), "{err_ov}");

    // 6. `extract_js_glsl_template` ignores comments/strings and never crosses into next export.
    let js_tricky = "\
// export const vertex = `wrong_comment`;
const s = \"export const vertex = `wrong_string`;\";
export const vertex = 'not_a_template';
export  var   fragment = /* glsl */`void main() {}`;
";
    assert_eq!(extract_js_glsl_template(js_tricky, Some("vertex")), None);
    assert_eq!(
        extract_js_glsl_template(js_tricky, Some("fragment")).as_deref(),
        Some("void main() {}")
    );

    // 7. `STD140_WGSL_LAYOUT_TABLE` includes `bvec2..4`, and `compute_std140_layout` handles 2D arrays.
    assert_eq!(
        lookup_std140_rule("bvec2").map(|r| (r.std140_align, r.std140_size)),
        Some((8, 8))
    );
    assert_eq!(
        lookup_std140_rule("bvec3").map(|r| (r.std140_align, r.std140_size)),
        Some((16, 12))
    );
    assert_eq!(
        lookup_std140_rule("bvec4").map(|r| (r.std140_align, r.std140_size)),
        Some((16, 16))
    );
    let layout_2d = compute_std140_layout(&[UniformVar {
        name: String::from("grid"),
        glsl_type: String::from("vec4"),
        std140_type: String::from("vec4"),
        array_suffix: Some(String::from("[2][3]")),
        lowered_from_bool: false,
        origin: SourceOrigin::new("t", 1),
    }]);
    assert!(layout_2d.exact_primitives_only);
    assert_eq!(layout_2d.fields[0].array_len, 6);
    assert_eq!(layout_2d.total_bytes, 96);
}
