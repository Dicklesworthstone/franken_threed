//! Integration test translating REAL pinned Three.js r186 `ShaderLib/*.glsl.js`
//! programs using all 110 `ShaderChunk/*.glsl.js` chunks through `f3d-shader::essl`
//! and validating through Naga `=31.0.1` into WebGPU WGSL (Bead `7k8.1`).
//!
//! When `F3D_DUMP_ESSL_CORPUS=/path/to/dir` is set, also writes emitted `.vert.wgsl`,
//! `.frag.wgsl`, and `corpus_events.json` for browser WebGPU pipeline compilation E2E.

#![cfg(feature = "naga-glsl")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use f3d_core::capability::DeviceLimits;
use f3d_shader::{
    ChunkTable, ProgramAssemblyOptions, ShaderStage, compile_essl_program, compile_essl_stage,
    extract_js_glsl_template,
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
    let entries = fs::read_dir(&dir).expect("ShaderChunk directory missing (pinned r186 oracle)");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(chunk_name) = fname.strip_suffix(".glsl.js") else {
            continue;
        };
        let raw = fs::read_to_string(&path).expect("read ShaderChunk");
        let glsl = extract_js_glsl_template(&raw, None)
            .unwrap_or_else(|| panic!("failed to extract GLSL template from {fname}"));
        table.insert(chunk_name.to_string(), glsl);
    }
    assert!(
        table.len() >= 100,
        "expected full pinned r186 ShaderChunk table (>=100), got {}",
        table.len()
    );
    table
}

fn load_shaderlib_pair(root: &Path, name: &str) -> (String, String) {
    let path = root.join(format!(
        "upstream/three.js/src/renderers/shaders/ShaderLib/{name}.glsl.js"
    ));
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}.glsl.js: {e}"));
    let vert = extract_js_glsl_template(&raw, Some("vertex"))
        .unwrap_or_else(|| panic!("extract vertex from {name}.glsl.js"));
    let frag = extract_js_glsl_template(&raw, Some("fragment"))
        .unwrap_or_else(|| panic!("extract fragment from {name}.glsl.js"));
    (vert, frag)
}

#[test]
fn translates_and_naga_validates_pinned_r186_shaderlib_corpus() {
    let root = repo_root();
    let chunks = load_r186_shader_chunks(&root);
    let limits = DeviceLimits::default_webgpu_limits();

    let base_opts = || ProgramAssemblyOptions {
        is_raw_shader: false,
        include_colorspace_helpers: true,
        opaque: true,
        ..ProgramAssemblyOptions::default()
    };

    let mut depth_opts = base_opts();
    depth_opts.depth_packing = Some(3200);

    let mut basic_map_opts = base_opts();
    basic_map_opts
        .defines
        .insert(String::from("USE_MAP"), String::new());
    basic_map_opts
        .defines
        .insert(String::from("USE_UV"), String::new());
    basic_map_opts
        .defines
        .insert(String::from("MAP_UV"), String::from("vUv"));
    basic_map_opts
        .extra_prefix_lines
        .push(String::from("uniform mat3 mapTransform;"));

    let mut lambert_dir_opts = base_opts();
    lambert_dir_opts.light_nums.num_dir_lights = 1;

    let mut phong_dir_opts = base_opts();
    phong_dir_opts.light_nums.num_dir_lights = 1;

    let mut toon_dir_opts = base_opts();
    toon_dir_opts.light_nums.num_dir_lights = 1;

    let mut bg_cube_opts = base_opts();
    bg_cube_opts
        .defines
        .insert(String::from("ENVMAP_TYPE_CUBE"), String::new());

    let mut physical_opts = base_opts();
    physical_opts
        .defines
        .insert(String::from("STANDARD"), String::new());
    physical_opts.light_nums.num_dir_lights = 1;

    let mut physical_clearcoat_opts = physical_opts.clone();
    physical_clearcoat_opts
        .defines
        .insert(String::from("USE_CLEARCOAT"), String::new());

    let mut phong_shadow_opts = base_opts();
    phong_shadow_opts.light_nums.num_dir_lights = 1;
    phong_shadow_opts.light_nums.num_dir_light_shadows = 1;
    phong_shadow_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());
    phong_shadow_opts
        .defines
        .insert(String::from("SHADOWMAP_TYPE_PCF"), String::new());

    let mut shadow_mat_opts = base_opts();
    shadow_mat_opts.light_nums.num_dir_lights = 1;
    shadow_mat_opts.light_nums.num_dir_light_shadows = 1;
    shadow_mat_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());

    // Three.js r186 default shadow map mode (`PCFShadowMap`).
    let mut shadow_pcf_opts = shadow_mat_opts.clone();
    shadow_pcf_opts
        .defines
        .insert(String::from("SHADOWMAP_TYPE_PCF"), String::new());

    let mut phong_fog_opts = base_opts();
    phong_fog_opts.light_nums.num_dir_lights = 1;
    phong_fog_opts
        .defines
        .insert(String::from("USE_FOG"), String::new());
    phong_fog_opts
        .defines
        .insert(String::from("FOG_EXP2"), String::new());

    let mut basic_instanced_opts = base_opts();
    basic_instanced_opts
        .defines
        .insert(String::from("USE_INSTANCING"), String::new());
    basic_instanced_opts
        .defines
        .insert(String::from("USE_INSTANCING_COLOR"), String::new());

    let mut lambert_clip_opts = base_opts();
    lambert_clip_opts.light_nums.num_dir_lights = 1;
    lambert_clip_opts.clipping_nums.num_clipping_planes = 2;
    lambert_clip_opts.clipping_nums.union_clipping_planes = 2;

    let mut vsm_opts = base_opts();
    vsm_opts
        .defines
        .insert(String::from("VSM_SAMPLES"), String::from("8"));
    vsm_opts
        .defines
        .insert(String::from("HORIZONTAL_PASS"), String::from("1"));

    let mut phong_inst_shadow_opts = phong_shadow_opts.clone();
    phong_inst_shadow_opts
        .defines
        .insert(String::from("USE_INSTANCING"), String::new());
    phong_inst_shadow_opts
        .defines
        .insert(String::from("USE_INSTANCING_COLOR"), String::new());

    // Basic (RGBA-packed sampler2D) and VSM shadow maps exercise fragment derivative hoisting.
    let mut phong_shadow_basic_opts = base_opts();
    phong_shadow_basic_opts.light_nums.num_dir_lights = 1;
    phong_shadow_basic_opts.light_nums.num_dir_light_shadows = 1;
    phong_shadow_basic_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());

    let mut phong_shadow_vsm_opts = phong_shadow_basic_opts.clone();
    phong_shadow_vsm_opts
        .defines
        .insert(String::from("SHADOWMAP_TYPE_VSM"), String::new());

    // Combined dir + spot + point + hemi lights with all 3 shadow struct arrays (PCF).
    let mut phong_multilight_shadow_opts = base_opts();
    phong_multilight_shadow_opts.light_nums.num_dir_lights = 1;
    phong_multilight_shadow_opts
        .light_nums
        .num_dir_light_shadows = 1;
    phong_multilight_shadow_opts.light_nums.num_spot_lights = 1;
    phong_multilight_shadow_opts
        .light_nums
        .num_spot_light_shadows = 1;
    phong_multilight_shadow_opts
        .light_nums
        .num_spot_light_coords = 1;
    phong_multilight_shadow_opts.light_nums.num_point_lights = 1;
    phong_multilight_shadow_opts
        .light_nums
        .num_point_light_shadows = 1;
    phong_multilight_shadow_opts.light_nums.num_hemi_lights = 1;
    phong_multilight_shadow_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());
    phong_multilight_shadow_opts
        .defines
        .insert(String::from("SHADOWMAP_TYPE_PCF"), String::new());

    // Skeletal skinning (`boneTexture` vertex-stage textureSize + texelFetch).
    let mut lambert_skinned_opts = lambert_dir_opts.clone();
    lambert_skinned_opts
        .defines
        .insert(String::from("USE_SKINNING"), String::new());

    // PBR `MeshPhysicalMaterial` with sheen + iridescence lobes.
    let mut physical_sheen_irid_opts = physical_opts.clone();
    physical_sheen_irid_opts
        .defines
        .insert(String::from("USE_SHEEN"), String::new());
    physical_sheen_irid_opts
        .defines
        .insert(String::from("USE_IRIDESCENCE"), String::new());

    // PBR `MeshStandardMaterial` with tangent-space normal map + albedo + roughness + metalness maps.
    let mut physical_pbr_maps_opts = physical_opts.clone();
    physical_pbr_maps_opts
        .defines
        .insert(String::from("USE_UV"), String::new());
    for (flag, uv_macro, uniform_decl) in [
        ("USE_MAP", "MAP_UV", "uniform mat3 mapTransform;"),
        (
            "USE_NORMALMAP",
            "NORMALMAP_UV",
            "uniform mat3 normalMapTransform;",
        ),
        (
            "USE_ROUGHNESSMAP",
            "ROUGHNESSMAP_UV",
            "uniform mat3 roughnessMapTransform;",
        ),
        (
            "USE_METALNESSMAP",
            "METALNESSMAP_UV",
            "uniform mat3 metalnessMapTransform;",
        ),
    ] {
        physical_pbr_maps_opts
            .defines
            .insert(String::from(flag), String::new());
        physical_pbr_maps_opts
            .defines
            .insert(String::from(uv_macro), String::from("vUv"));
        physical_pbr_maps_opts
            .extra_prefix_lines
            .push(String::from(uniform_decl));
    }
    physical_pbr_maps_opts
        .defines
        .insert(String::from("USE_NORMALMAP_TANGENTSPACE"), String::new());

    // PMREM cube-UV environment map on PBR `MeshStandardMaterial` (`ENVMAP_TYPE_CUBE_UV`).
    let mut physical_pmrem_opts = physical_opts.clone();
    physical_pmrem_opts
        .defines
        .insert(String::from("USE_ENVMAP"), String::new());
    physical_pmrem_opts
        .defines
        .insert(String::from("ENVMAP_TYPE_CUBE_UV"), String::new());
    physical_pmrem_opts
        .defines
        .insert(String::from("ENVMAP_MODE_REFLECTION"), String::new());
    physical_pmrem_opts.defines.insert(
        String::from("CUBEUV_TEXEL_WIDTH"),
        String::from("0.0013020833"),
    );
    physical_pmrem_opts.defines.insert(
        String::from("CUBEUV_TEXEL_HEIGHT"),
        String::from("0.0009765625"),
    );
    physical_pmrem_opts
        .defines
        .insert(String::from("CUBEUV_MAX_MIP"), String::from("8.0"));

    // PBR `MeshPhysicalMaterial` with glass transmission + chromatic dispersion.
    let mut physical_transmission_opts = physical_opts.clone();
    physical_transmission_opts
        .defines
        .insert(String::from("IOR"), String::new());
    physical_transmission_opts
        .defines
        .insert(String::from("USE_TRANSMISSION"), String::new());
    physical_transmission_opts
        .defines
        .insert(String::from("USE_DISPERSION"), String::new());

    // glTF morph targets (`uniform float morphTargetInfluences[4]` -> 16B `vec4` WGSL stride +
    // `sampler2DArray morphTargetsTexture` vertex `texelFetch`).
    let mut lambert_morph_opts = lambert_dir_opts.clone();
    lambert_morph_opts
        .defines
        .insert(String::from("USE_MORPHTARGETS"), String::new());
    lambert_morph_opts
        .defines
        .insert(String::from("USE_MORPHNORMALS"), String::new());
    lambert_morph_opts
        .defines
        .insert(String::from("MORPHTARGETS_COUNT"), String::from("4"));
    lambert_morph_opts.defines.insert(
        String::from("MORPHTARGETS_TEXTURE_STRIDE"),
        String::from("2"),
    );

    // `BatchedMesh` (`usampler2D batchingIdTexture`, `_gl_DrawID`, `USE_BATCHING_COLOR`).
    let mut lambert_batched_opts = lambert_dir_opts.clone();
    lambert_batched_opts
        .defines
        .insert(String::from("USE_BATCHING"), String::new());
    lambert_batched_opts
        .defines
        .insert(String::from("USE_BATCHING_COLOR"), String::new());

    // Vertex-stage `displacementMap` (`texture2D` in vertex) + fragment `bumpMap` (`dFdx`/`dFdy`).
    let mut phong_disp_bump_opts = phong_dir_opts.clone();
    phong_disp_bump_opts
        .defines
        .insert(String::from("USE_UV"), String::new());
    for (flag, uv_macro, uniform_decl) in [
        (
            "USE_DISPLACEMENTMAP",
            "DISPLACEMENTMAP_UV",
            "uniform mat3 displacementMapTransform;",
        ),
        (
            "USE_BUMPMAP",
            "BUMPMAP_UV",
            "uniform mat3 bumpMapTransform;",
        ),
    ] {
        phong_disp_bump_opts
            .defines
            .insert(String::from(flag), String::new());
        phong_disp_bump_opts
            .defines
            .insert(String::from(uv_macro), String::from("vUv"));
        phong_disp_bump_opts
            .extra_prefix_lines
            .push(String::from(uniform_decl));
    }

    // `RectAreaLight` + Three.js r186 cascaded `SunLight` PCF shadows.
    let mut physical_rectarea_sun_opts = base_opts();
    physical_rectarea_sun_opts
        .defines
        .insert(String::from("STANDARD"), String::new());
    physical_rectarea_sun_opts.light_nums.num_rect_area_lights = 1;
    physical_rectarea_sun_opts.light_nums.num_sun_lights = 1;
    physical_rectarea_sun_opts.light_nums.num_sun_light_shadows = 1;
    physical_rectarea_sun_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());
    physical_rectarea_sun_opts
        .defines
        .insert(String::from("SHADOWMAP_TYPE_PCF"), String::new());

    // Basic (non-depth RGBA `sampler2D` + `samplerCube`) spot + point shadows.
    let mut phong_point_spot_basic_opts = base_opts();
    phong_point_spot_basic_opts.light_nums.num_spot_lights = 1;
    phong_point_spot_basic_opts
        .light_nums
        .num_spot_light_shadows = 1;
    phong_point_spot_basic_opts.light_nums.num_spot_light_coords = 1;
    phong_point_spot_basic_opts.light_nums.num_point_lights = 1;
    phong_point_spot_basic_opts
        .light_nums
        .num_point_light_shadows = 1;
    phong_point_spot_basic_opts
        .defines
        .insert(String::from("USE_SHADOWMAP"), String::new());

    // Logarithmic depth buffer (`gl_FragDepth` + `vIsPerspective`).
    let mut basic_logdepth_opts = base_opts();
    basic_logdepth_opts
        .defines
        .insert(String::from("USE_LOGARITHMIC_DEPTH_BUFFER"), String::new());

    // Covers ALL 18/18 pinned Three.js r186 `ShaderLib/*.glsl.js` programs plus key feature defines.
    let cases: Vec<(&str, &str, ProgramAssemblyOptions)> = vec![
        ("background", "background", base_opts()),
        ("background_cube", "backgroundCube", bg_cube_opts),
        ("cube", "cube", base_opts()),
        ("depth_basic", "depth", depth_opts),
        ("distance", "distance", base_opts()),
        ("equirect", "equirect", base_opts()),
        ("linedashed", "linedashed", base_opts()),
        ("meshbasic", "meshbasic", base_opts()),
        ("meshbasic_map", "meshbasic", basic_map_opts),
        ("meshbasic_instanced", "meshbasic", basic_instanced_opts),
        ("meshbasic_logdepthbuf", "meshbasic", basic_logdepth_opts),
        ("meshlambert_dir1", "meshlambert", lambert_dir_opts),
        ("meshlambert_clip2", "meshlambert", lambert_clip_opts),
        ("meshlambert_skinned", "meshlambert", lambert_skinned_opts),
        (
            "meshlambert_morphtargets",
            "meshlambert",
            lambert_morph_opts,
        ),
        ("meshlambert_batched", "meshlambert", lambert_batched_opts),
        ("meshmatcap", "meshmatcap", base_opts()),
        ("meshnormal", "meshnormal", base_opts()),
        ("meshphong_dir1", "meshphong", phong_dir_opts),
        ("meshphong_fog_exp2", "meshphong", phong_fog_opts),
        (
            "meshphong_displacement_bump",
            "meshphong",
            phong_disp_bump_opts,
        ),
        ("meshphong_shadow_dir1", "meshphong", phong_shadow_opts),
        (
            "meshphong_shadow_basic_dir1",
            "meshphong",
            phong_shadow_basic_opts,
        ),
        (
            "meshphong_shadow_vsm_dir1",
            "meshphong",
            phong_shadow_vsm_opts,
        ),
        (
            "meshphong_point_spot_basic_shadow",
            "meshphong",
            phong_point_spot_basic_opts,
        ),
        (
            "meshphong_multilight_shadows",
            "meshphong",
            phong_multilight_shadow_opts,
        ),
        (
            "meshphong_instanced_shadow",
            "meshphong",
            phong_inst_shadow_opts,
        ),
        ("meshphysical_standard_dir1", "meshphysical", physical_opts),
        (
            "meshphysical_clearcoat",
            "meshphysical",
            physical_clearcoat_opts,
        ),
        (
            "meshphysical_sheen_iridescence",
            "meshphysical",
            physical_sheen_irid_opts,
        ),
        (
            "meshphysical_pbr_maps",
            "meshphysical",
            physical_pbr_maps_opts,
        ),
        (
            "meshphysical_pmrem_envmap",
            "meshphysical",
            physical_pmrem_opts,
        ),
        (
            "meshphysical_transmission",
            "meshphysical",
            physical_transmission_opts,
        ),
        (
            "meshphysical_rectarea_sun",
            "meshphysical",
            physical_rectarea_sun_opts,
        ),
        ("meshtoon_dir1", "meshtoon", toon_dir_opts),
        ("points", "points", base_opts()),
        ("shadow_dir1", "shadow", shadow_mat_opts),
        ("shadow_pcf_dir1", "shadow", shadow_pcf_opts),
        ("sprite", "sprite", base_opts()),
        ("vsm_horiz", "vsm", vsm_opts),
    ];

    let dump_dir = std::env::var("F3D_DUMP_ESSL_CORPUS")
        .ok()
        .map(PathBuf::from);
    let print_corpus = std::env::var("F3D_PRINT_ESSL_CORPUS").is_ok_and(|v| v == "1");
    if let Some(ref d) = dump_dir {
        fs::create_dir_all(d).expect("create F3D_DUMP_ESSL_CORPUS dir");
    }

    let mut events_json = Vec::new();
    let mut modules_json = Vec::new();
    let json_escape = |s: &str| -> String {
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
    };
    let mut failures = Vec::new();
    for (case_name, lib_name, opts) in cases {
        let (vert, frag) = load_shaderlib_pair(&root, lib_name);
        let t0 = Instant::now();
        let compiled = match compile_essl_program(case_name, &vert, &frag, &chunks, &opts, &limits)
        {
            Ok(c) => c,
            Err(err) => {
                failures.push(format!("{case_name} ({lib_name}): {err}"));
                continue;
            }
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let v_wgsl = compiled.vertex.wgsl.as_deref().expect("vertex WGSL");
        let f_wgsl = compiled.fragment.wgsl.as_deref().expect("fragment WGSL");
        assert!(v_wgsl.contains("@vertex"), "{case_name} missing @vertex");
        assert!(
            f_wgsl.contains("@fragment"),
            "{case_name} missing @fragment"
        );

        if let Some(ref d) = dump_dir {
            fs::write(d.join(format!("{case_name}.vert.wgsl")), v_wgsl).unwrap();
            fs::write(d.join(format!("{case_name}.frag.wgsl")), f_wgsl).unwrap();
        }
        if print_corpus {
            modules_json.push(format!(
                "{{\"program\":\"{case_name}\",\"vert\":\"{}\",\"frag\":\"{}\"}}",
                json_escape(v_wgsl),
                json_escape(f_wgsl),
            ));
        }
        events_json.push(format!(
            "{{\"program\":\"{case_name}\",\"shaderlib\":\"{lib_name}\",\"ms\":{elapsed_ms:.3},\"naga_path\":\"{}\",\"vert_wgsl_bytes\":{},\"frag_wgsl_bytes\":{},\"vert_chunks\":{},\"frag_chunks\":{},\"matched_varyings\":{},\"pruned_frag_inputs\":{},\"warnings\":{}}}",
            compiled.vertex.event.naga_path.as_str(),
            v_wgsl.len(),
            f_wgsl.len(),
            compiled.vertex.event.included_chunk_count,
            compiled.fragment.event.included_chunk_count,
            compiled.link.matched_varyings.len(),
            compiled.link.pruned_unused_fragment_inputs.len(),
            compiled.vertex.event.warnings.len() + compiled.fragment.event.warnings.len(),
        ));
    }

    // Also include a custom feature-rich ESSL spike shader exercising macros, #include <common>,
    // #pragma unroll_loop, sampler2D, dFdx/dFdy, gl_FragDepth, discard, loops, matrices, mod/atan/inversesqrt.
    let custom_vert = r#"
#include <common>
varying vec2 vUv;
varying vec3 vNormalView;
void main() {
    vUv = uv;
    vNormalView = normalize( normalMatrix * normal );
    gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
}
"#;
    let custom_frag = r#"
#include <common>
#define GAIN(x) ((x) * 0.5 + 0.5)
uniform sampler2D uTex;
uniform float uTime;
varying vec2 vUv;
varying vec3 vNormalView;
void main() {
    vec4 tex = texture2D( uTex, vUv );
    float accum = 0.0;
    #pragma unroll_loop_start
    for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
        accum += float( UNROLLED_LOOP_INDEX ) * 0.1;
    }
    #pragma unroll_loop_end
    for ( int k = 0; k < 2; k ++ ) {
        accum += 0.05 * float( k );
    }
    vec2 dd = vec2( dFdx( vUv.x ), dFdy( vUv.y ) );
    float m = mod( uTime + dd.x, 1.0 );
    float a = atan( dd.y, dd.x + 1.0 );
    float inv = inversesqrt( abs( a ) + 1.0 );
    if ( tex.a < 0.0 ) discard;
    gl_FragDepth = clamp( 0.5 + m * 0.01, 0.0, 1.0 );
    gl_FragColor = vec4( GAIN( vNormalView ) * inv + vec3( accum * 0.0 ) + tex.rgb * 0.0, 1.0 );
}
"#;
    let mut custom_opts = base_opts();
    custom_opts.light_nums.num_dir_lights = 3;
    let t0 = Instant::now();
    let custom = compile_essl_program(
        "spike_features",
        custom_vert,
        custom_frag,
        &chunks,
        &custom_opts,
        &limits,
    )
    .expect("spike_features must compile & Naga-validate");
    let custom_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cf = custom.fragment.wgsl.as_deref().unwrap();
    assert!(
        cf.contains("dpdx")
            && cf.contains("dpdy")
            && cf.contains("frag_depth")
            && cf.contains("discard")
    );
    if let Some(ref d) = dump_dir {
        fs::write(
            d.join("spike_features.vert.wgsl"),
            custom.vertex.wgsl.as_deref().unwrap(),
        )
        .unwrap();
        fs::write(d.join("spike_features.frag.wgsl"), cf).unwrap();
    }
    if print_corpus {
        modules_json.push(format!(
            "{{\"program\":\"spike_features\",\"vert\":\"{}\",\"frag\":\"{}\"}}",
            json_escape(custom.vertex.wgsl.as_deref().unwrap()),
            json_escape(cf),
        ));
    }
    events_json.push(format!(
        "{{\"program\":\"spike_features\",\"shaderlib\":\"custom\",\"ms\":{custom_ms:.3},\"naga_path\":\"glsl-in\",\"vert_wgsl_bytes\":{},\"frag_wgsl_bytes\":{},\"vert_chunks\":{},\"frag_chunks\":{},\"matched_varyings\":{},\"pruned_frag_inputs\":{},\"warnings\":{}}}",
        custom.vertex.wgsl.as_ref().unwrap().len(),
        cf.len(),
        custom.vertex.event.included_chunk_count,
        custom.fragment.event.included_chunk_count,
        custom.link.matched_varyings.len(),
        custom.link.pruned_unused_fragment_inputs.len(),
        custom.vertex.event.warnings.len() + custom.fragment.event.warnings.len(),
    ));

    assert!(
        failures.is_empty(),
        "ShaderLib corpus failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
    if let Some(ref d) = dump_dir {
        fs::write(
            d.join("corpus_events.json"),
            format!("[\n  {}\n]\n", events_json.join(",\n  ")),
        )
        .unwrap();
    }
    if print_corpus {
        println!(
            "F3D_CORPUS_JSON_BEGIN\n{{\"events\":[{}],\"modules\":[{}]}}\nF3D_CORPUS_JSON_END",
            events_json.join(","),
            modules_json.join(","),
        );
    }
}

#[test]
fn deliberately_broken_shader_chunk_maps_naga_diagnostic_back_to_chunk_and_line() {
    let mut chunks = ChunkTable::new();
    chunks.insert(
        String::from("broken_lighting_chunk"),
        String::from(
            "vec3 okColor = vec3( 1.0 );\n\
             float fine = 0.5;\n\
             vec4 badCall = unknown_r186_fn( fine );\n",
        ),
    );
    chunks.insert(
        String::from("broken_type_chunk"),
        String::from(
            "vec3 okColor = vec3( 1.0 );\n\
             float fine = 0.5;\n\
             vec4 badType = vec2( 1.0, 2.0 );\n",
        ),
    );
    let opts = ProgramAssemblyOptions {
        is_raw_shader: true,
        defines: BTreeMap::new(),
        ..ProgramAssemblyOptions::default()
    };
    for (chunk_name, expected_phase) in [
        ("broken_lighting_chunk", "parse"),
        ("broken_type_chunk", "validate"),
    ] {
        let frag = format!(
            "uniform float opacity;\nvoid main() {{\n    #include <{chunk_name}>\n    gl_FragColor = vec4( okColor, opacity );\n}}\n"
        );
        let err = compile_essl_stage(
            "broken_test",
            "broken_frag",
            &frag,
            ShaderStage::Fragment,
            &chunks,
            &opts,
            &DeviceLimits::default_webgpu_limits(),
        )
        .expect_err("deliberately broken chunk must fail Naga parse/validate");
        assert_eq!(err.phase, expected_phase, "{err}");
        let origin = err
            .origin
            .as_ref()
            .unwrap_or_else(|| panic!("expected mapped SourceOrigin on Naga error: {err}"));
        assert_eq!(origin.chunk, chunk_name, "{err}");
        assert_eq!(origin.line, 3, "{err}");
        assert!(
            err.include_stack
                .iter()
                .any(|f| f.chunk == "broken_frag" && f.line == 3),
            "expected include stack pointing at broken_frag:3, got {err}"
        );
    }
}
