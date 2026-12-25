//! Differential bit-exactness and contract tests for `f3d_scene::MarchingCubesKernel`
//! against pinned Three.js r186 (`148ef33ecb6d2502ff796d4554abd1549c95d519`)
//! `examples/jsm/objects/MarchingCubes.js` (`F3D-09.1` / `fb3.1`).

use f3d_math::{Sphere, Vector3};
use f3d_scene::{AttributeDirtyFlags, DrawRange, MarchingCubesKernel};
use serde::Deserialize;

#[derive(Deserialize)]
struct SampleBit {
    index: usize,
    bits_hex: String,
}

#[derive(Deserialize)]
struct OracleScenario {
    label: String,
    resolution: usize,
    enable_uvs: bool,
    enable_colors: bool,
    flat_shading: bool,
    isolation: f64,
    max_poly_count: usize,
    count: usize,
    draw_range_start: usize,
    draw_range_count: usize,
    field_fnv1a64: String,
    palette_fnv1a64: String,
    position_fnv1a64: String,
    normal_fnv1a64: String,
    uv_fnv1a64: Option<String>,
    color_fnv1a64: Option<String>,
    position_samples: Vec<SampleBit>,
    normal_samples: Vec<SampleBit>,
    uv_samples: Vec<SampleBit>,
    color_samples: Vec<SampleBit>,
    cell_before_blur_bits: Option<String>,
    cell_after_blur_bits: Option<String>,
}

#[derive(Deserialize)]
struct OracleFile {
    upstream_release: String,
    upstream_commit: String,
    scenarios: Vec<OracleScenario>,
}

fn fnv1a64_f32(slice: &[f32]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in slice {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

fn assert_samples_exact(kind: &str, label: &str, data: &[f32], samples: &[SampleBit]) {
    for s in samples {
        let got_hex = format!("{:08x}", data[s.index].to_bits());
        assert_eq!(
            got_hex, s.bits_hex,
            "[{label}] {kind}[{}] bit mismatch (got {} = {}, expected 0x{})",
            s.index, got_hex, data[s.index], s.bits_hex
        );
    }
}

fn assert_matches_oracle(mc: &MarchingCubesKernel, oracle: &OracleScenario) {
    assert_eq!(mc.resolution, oracle.resolution, "[{}]", oracle.label);
    assert_eq!(mc.count(), oracle.count, "[{}] count", oracle.label);
    assert_eq!(
        mc.draw_range(),
        DrawRange {
            start: oracle.draw_range_start,
            count: oracle.draw_range_count,
        },
        "[{}] draw_range",
        oracle.label
    );
    assert_eq!(
        mc.dirty_flags(),
        AttributeDirtyFlags {
            position: true,
            normal: true,
            uv: oracle.enable_uvs,
            color: oracle.enable_colors,
        },
        "[{}] dirty_flags",
        oracle.label
    );
    assert_eq!(
        mc.bounding_sphere(),
        Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0)
    );

    assert_eq!(
        fnv1a64_f32(mc.field()),
        oracle.field_fnv1a64,
        "[{}] field FNV-1a64 mismatch",
        oracle.label
    );
    assert_eq!(
        fnv1a64_f32(mc.palette()),
        oracle.palette_fnv1a64,
        "[{}] palette FNV-1a64 mismatch",
        oracle.label
    );
    assert_samples_exact(
        "position",
        &oracle.label,
        mc.active_positions(),
        &oracle.position_samples,
    );
    assert_samples_exact(
        "normal",
        &oracle.label,
        mc.active_normals(),
        &oracle.normal_samples,
    );
    assert_eq!(
        fnv1a64_f32(mc.active_positions()),
        oracle.position_fnv1a64,
        "[{}] positionArray FNV-1a64 mismatch",
        oracle.label
    );
    assert_eq!(
        fnv1a64_f32(mc.active_normals()),
        oracle.normal_fnv1a64,
        "[{}] normalArray FNV-1a64 mismatch",
        oracle.label
    );

    if let Some(ref exp_uv) = oracle.uv_fnv1a64 {
        assert_samples_exact("uv", &oracle.label, mc.active_uvs(), &oracle.uv_samples);
        assert_eq!(
            fnv1a64_f32(mc.active_uvs()),
            *exp_uv,
            "[{}] uvArray FNV-1a64 mismatch",
            oracle.label
        );
    } else {
        assert!(mc.uv_array().is_empty());
    }

    if let Some(ref exp_col) = oracle.color_fnv1a64 {
        assert_samples_exact(
            "color",
            &oracle.label,
            mc.active_colors(),
            &oracle.color_samples,
        );
        assert_eq!(
            fnv1a64_f32(mc.active_colors()),
            *exp_col,
            "[{}] colorArray FNV-1a64 mismatch",
            oracle.label
        );
    } else {
        assert!(mc.color_array().is_empty());
    }
}

fn load_oracle() -> OracleFile {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/marching_cubes_r186_oracle.json"
    );
    let raw = std::fs::read_to_string(path).expect("oracle json must exist");
    let parsed: OracleFile = serde_json::from_str(&raw).expect("valid oracle json");
    assert_eq!(parsed.upstream_release, "r186");
    assert_eq!(
        parsed.upstream_commit,
        "148ef33ecb6d2502ff796d4554abd1549c95d519"
    );
    parsed
}

#[test]
fn owned_surface_preserves_order_at_word_edges_and_final_partial_rows() {
    use f3d_scene::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};
    let mut scratch = vec![0.0; 108];
    scratch.extend(EDGE_TABLE.map(|v| v as f32));
    scratch.extend(TRI_TABLE.map(f32::from));
    for n in [4, 5, 15, 16, 17, 34, 35, 65, 66] {
        let mut mc = MarchingCubesKernel::new(n, false, false, 100);
        for x in [1, 31, 32, 33, 62, 63, n - 2] {
            if x <= n - 2 {
                mc.set_cell(x, n - 2, 2, 100.0 + x as f64);
            }
        }
        // Revisit the same row across adjacent planes and after ring wrap.
        for z in [1, 2, n / 2, n - 3, n - 2] {
            mc.set_cell(2, 2, z, 150.0 + z as f64);
        }
        let offset = n.pow(3) * 3;
        // The source reset leaves Y and Z alone. This Y sentinel is outside
        // the field's gradient range, including when all three gradients vanish.
        let mut cache = vec![0.0; offset];
        for triple in cache.as_chunks_mut::<3>().0 {
            triple[1] = -12_345.0;
        }
        let result = MarchingCubesKernel::update_owned(
            mc.field().to_vec(),
            cache,
            Vec::new(),
            &scratch,
            n,
            mc.isolation,
            false,
            false,
            false,
            100,
        )
        .expect("sparse surface fits");
        let compact = MarchingCubesKernel::update_owned(
            mc.field().to_vec(),
            None,
            Vec::new(),
            &scratch,
            n,
            mc.isolation,
            false,
            false,
            false,
            100,
        )
        .expect("reset surface fits");
        let (touches, edges_and_vertices) = compact.split_at(6 + n.pow(3).div_ceil(16));
        for (word, triples) in touches[6..].iter().zip(result[..offset].chunks(48)) {
            let mut expected = 0u16;
            for (bit, triple) in triples.as_chunks::<3>().0.iter().enumerate() {
                if triple[1] != -12_345.0 {
                    expected |= 1 << bit;
                }
            }
            assert_eq!(*word, f32::from(expected));
        }
        assert!(
            edges_and_vertices
                .iter()
                .map(|v| v.to_bits())
                .eq(result[offset..].iter().map(|v| v.to_bits()))
        );
        mc.update(false);
        assert!(mc.count() > 0);
        let (p, normals) = result[offset + 108..].split_at(mc.count() * 3);
        assert_eq!(p, mc.active_positions());
        assert_eq!(normals, mc.active_normals());
    }
}

#[test]
fn owned_surface_sizes_all_cube_cases_at_the_exact_limit() {
    use f3d_scene::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};
    let mut scratch = vec![0.0; 108];
    scratch.extend(EDGE_TABLE.map(|v| v as f32));
    scratch.extend(TRI_TABLE.map(f32::from));
    // A four-sample grid has just one interior cube. Vary every occupancy
    // bit independently, with unequal gradients so corner swaps are visible.
    for mask in 0..256 {
        let mut mc = MarchingCubesKernel::new(4, true, true, 5);
        for i in 0..8 {
            let sample = if mask & (1 << i) == 0 { 80.0 } else { 11.0 };
            mc.set_cell(1 + i % 2, 1 + i / 2 % 2, 1 + i / 4, sample + i as f64);
        }
        mc.update(false);
        let triangles = mc.count() / 3;
        let run = |limit, vertices: Option<&mut Vec<f32>>| {
            MarchingCubesKernel::update_owned_streams(
                mc.field().to_vec(),
                None,
                mc.palette().to_vec(),
                &scratch,
                4,
                mc.isolation,
                false,
                true,
                true,
                limit,
                vertices,
            )
        };
        let reply = run(triangles, None).expect("exact capacity");
        let mut vertices = vec![-1.0];
        let prefix = run(triangles, Some(&mut vertices)).expect("separate active streams");
        assert_eq!(prefix, reply[..6 + 4 + 108]);
        assert_eq!(vertices, reply[6 + 4 + 108..]);
        let mut data = &reply[6 + 4 + 108..];
        for expected in [
            mc.active_positions(),
            mc.active_normals(),
            mc.active_uvs(),
            mc.active_colors(),
        ] {
            let (actual, rest) = data.split_at(expected.len());
            assert_eq!(fnv1a64_f32(actual), fnv1a64_f32(expected), "case {mask}");
            data = rest;
        }
        assert!(data.is_empty());
        assert_eq!(mc.position_array().len(), 45);
        if triangles != 0 {
            assert!(run(triangles - 1, None).is_none());
            assert!(run(triangles - 1, Some(&mut vertices)).is_none());
            assert_eq!(vertices, reply[6 + 4 + 108..]);
        }
    }
}

#[test]
fn separate_vertices_are_published_only_after_table_and_nan_checks() {
    use f3d_scene::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};
    let mut scratch = vec![0.0; 108];
    scratch.extend(EDGE_TABLE.map(|v| v as f32));
    scratch.extend(TRI_TABLE.map(f32::from));
    let mut vertices = vec![23.0];
    let empty = |scratch: &[f32], vertices: &mut Vec<f32>| {
        MarchingCubesKernel::update_owned_streams(
            vec![0.0; 8],
            None,
            Vec::new(),
            scratch,
            2,
            80.0,
            false,
            false,
            false,
            0,
            Some(vertices),
        )
    };
    assert!(empty(&scratch[1..], &mut vertices).is_none());
    scratch[0] = f32::NAN;
    assert!(empty(&scratch, &mut vertices).is_none());
    assert_eq!(vertices, [23.0]);
    scratch[0] = 0.0;
    let prefix = empty(&scratch, &mut vertices).expect("empty grid smaller than the prefix");
    assert_eq!(prefix.len(), 6 + 1 + 108);
    assert!(vertices.is_empty());
}

#[test]
fn owned_surface_reuses_consumed_storage_without_exposing_stale_grid_values() {
    use f3d_scene::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};
    let mut scratch = vec![0.0; 108];
    scratch.extend(EDGE_TABLE.map(|v| v as f32));
    scratch.extend(TRI_TABLE.map(f32::from));
    let n = 24usize;
    let points = n.pow(3);
    for colors in [false, true] {
        let mut mc = MarchingCubesKernel::new(n, true, colors, 100);
        mc.set_cell(10, 11, 12, 160.0);
        mc.update(false);
        assert_eq!(mc.count(), 24);
        for dense in [false, true] {
            let field = mc.field().to_vec();
            let palette = if colors {
                mc.palette().to_vec()
            } else {
                Vec::new()
            };
            let cache = dense.then(|| {
                let mut cache = Vec::with_capacity(3 * points + 1024);
                cache.resize(3 * points, 0.0);
                cache
            });
            let bank = cache
                .as_ref()
                .unwrap_or(if colors { &palette } else { &field })
                .as_ptr();
            let result = MarchingCubesKernel::update_owned(
                field,
                cache,
                palette,
                &scratch,
                n,
                mc.isolation,
                false,
                true,
                colors,
                100,
            )
            .expect("small surface fits");
            assert_eq!(result.as_ptr(), bank);
            let prefix = if dense {
                3 * points
            } else {
                6 + points.div_ceil(16)
            };
            let mut active = &result[prefix + 108..];
            for expected in [
                mc.active_positions(),
                mc.active_normals(),
                mc.active_uvs(),
                mc.active_colors(),
            ] {
                let (actual, tail) = active.split_at(expected.len());
                assert_eq!(fnv1a64_f32(actual), fnv1a64_f32(expected));
                active = tail;
            }
            assert!(active.is_empty());
        }
    }
}

#[test]
fn bit_exact_differential_scenario_1_h2_res28_uv_color_walls() {
    let oracle_file = load_oracle();
    let oracle = &oracle_file.scenarios[0];
    assert_eq!(oracle.label, "h2_res28_uv_color_walls");

    let mut mc = MarchingCubesKernel::new(
        oracle.resolution,
        oracle.enable_uvs,
        oracle.enable_colors,
        oracle.max_poly_count,
    );
    mc.isolation = oracle.isolation;
    mc.reset();

    // Inputs from tests/e2e/h2/marching_cubes_wasm.html at time=1.25.
    // The application evaluates Math.sin/cos in JavaScript. Host libm can
    // differ by one ulp, enough to change palette bytes before polygonization.
    let centers = [
        [0.6804252321023743, 0.6825931091826632, 0.7676768930491545],
        [0.4329768395347702, 0.21364373187787353, 0.6068808410186625],
        [0.2483773515106658, 0.3836206198798565, 0.3519023606392536],
        [0.26928133639243734, 0.7463562334744435, 0.23026335918726865],
        [0.46357812562319145, 0.6546177860904118, 0.3269601355089341],
        [0.6802361864500516, 0.1583669355007605, 0.5586759470447742],
        [0.769988822738394, 0.44236434292921245, 0.7467316729760499],
        [0.6786997533390968, 0.7638972207806534, 0.7298458865250019],
        [0.46991844103103253, 0.5769087520547678, 0.5007361371344031],
        [
            0.28032345089823696,
            0.017768608053234318,
            0.26528924330847514,
        ],
    ];
    let subtract = 12.0_f64;
    let strength = 1.2 / (((centers.len() as f64).sqrt() - 1.0) / 4.0 + 1.0);
    let rainbow: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [1.0, 0.5, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 1.0],
    ];

    for (i, [ballx, bally, ballz]) in centers.into_iter().enumerate() {
        let color = if i % 3 == 0 {
            None
        } else {
            Some(rainbow[i % rainbow.len()])
        };
        mc.add_ball(ballx, bally, ballz, strength, subtract, color);
    }
    mc.add_plane_y(2.0, 12.0);
    mc.add_plane_x(2.0, 12.0);
    mc.add_plane_z(2.0, 12.0);

    let report = mc.update(oracle.flat_shading);
    assert!(!report.buffer_overflowed);
    assert_matches_oracle(&mc, oracle);

    // Feed the same live field through the application boundary, including
    // the caller's current cache and the source's editable lookup tables.
    use f3d_scene::marching_cubes_tables::{EDGE_TABLE, TRI_TABLE};
    let mut scratch = vec![0.0; 108];
    scratch.extend(EDGE_TABLE.map(|v| v as f32));
    scratch.extend(TRI_TABLE.map(f32::from));
    let points = mc.field().len();
    let update = |tables: &[f32], limit| {
        MarchingCubesKernel::update_owned(
            mc.field().to_vec(),
            vec![0.0; points * 3],
            mc.palette().to_vec(),
            tables,
            oracle.resolution,
            mc.isolation,
            oracle.flat_shading,
            mc.enable_uvs,
            mc.enable_colors,
            limit,
        )
    };
    let triangles = mc.count() / 3;
    let output = update(&scratch, triangles).expect("fits exactly");
    let mut active = &output[points * 3 + 108..];
    for expected in [
        mc.active_positions(),
        mc.active_normals(),
        mc.active_uvs(),
        mc.active_colors(),
    ] {
        assert_eq!(
            fnv1a64_f32(&active[..expected.len()]),
            fnv1a64_f32(expected)
        );
        active = &active[expected.len()..];
    }
    assert!(active.is_empty());
    assert!(update(&scratch, triangles - 1).is_none());
    scratch[108 + 256 + 16] = 1.0;
    assert!(update(&scratch, triangles).is_none());
}

#[test]
fn bit_exact_differential_scenario_2_res40_flat_blur_negball_setcell() {
    let oracle_file = load_oracle();
    let oracle = &oracle_file.scenarios[1];
    assert_eq!(oracle.label, "res40_flat_blur_negball_setcell");

    let mut mc = MarchingCubesKernel::new(
        oracle.resolution,
        oracle.enable_uvs,
        oracle.enable_colors,
        oracle.max_poly_count,
    );
    mc.isolation = oracle.isolation;
    mc.reset();

    mc.add_ball(0.45, 0.5, 0.5, 0.9, 12.0, Some([0.2, 0.8, 0.4]));
    mc.add_ball(0.58, 0.52, 0.48, -0.35, 10.0, Some([0.9, 0.1, 0.2]));
    mc.add_ball(0.5, 0.35, 0.55, 0.7, 11.0, None);
    mc.set_cell(20, 20, 20, 150.25);

    let cell_before = mc.get_cell(20, 20, 20).expect("in-bounds cell");
    assert_eq!(
        format!("{:08x}", cell_before.to_bits()),
        oracle.cell_before_blur_bits.as_deref().unwrap()
    );

    mc.blur(1.0);
    let cell_after = mc.get_cell(20, 20, 20).expect("in-bounds cell");
    assert_eq!(
        format!("{:08x}", cell_after.to_bits()),
        oracle.cell_after_blur_bits.as_deref().unwrap()
    );

    let report = mc.update(oracle.flat_shading);
    assert!(!report.buffer_overflowed);
    assert_matches_oracle(&mc, oracle);
}

#[test]
fn bit_exact_differential_scenario_3_res56_uv_reset_second_frame() {
    let oracle_file = load_oracle();
    let oracle = &oracle_file.scenarios[2];
    assert_eq!(oracle.label, "res56_uv_reset_second_frame");

    let mut mc = MarchingCubesKernel::new(
        oracle.resolution,
        oracle.enable_uvs,
        oracle.enable_colors,
        oracle.max_poly_count,
    );
    mc.isolation = oracle.isolation;
    mc.reset();
    mc.add_ball(0.5, 0.5, 0.5, 1.1, 12.0, None);
    mc.update(oracle.flat_shading);

    // Frame 2 after reset()
    mc.reset();
    mc.add_ball(0.38, 0.48, 0.52, 0.85, 12.0, None);
    mc.add_ball(0.62, 0.52, 0.46, 0.85, 12.0, None);
    mc.add_plane_y(1.8, 12.0);
    let report = mc.update(oracle.flat_shading);
    assert!(!report.buffer_overflowed);
    assert_matches_oracle(&mc, oracle);
}

#[test]
fn copy_outputs_preserves_host_buffer_identity_and_handles_overflow_safely() {
    let mut mc = MarchingCubesKernel::new(20, true, true, 16);
    mc.reset();
    mc.add_ball(0.5, 0.5, 0.5, 1.0, 12.0, Some([0.3, 0.6, 0.9]));
    let report = mc.update(false);

    // 20^3 blob emits far more than 16 triangles -> overflow flag set, zero panic.
    assert!(report.buffer_overflowed);
    assert!(report.vertex_count > 16 * 3);
    assert_eq!(mc.active_positions().len(), 16 * 9);
    assert_eq!(mc.active_uvs().len(), 16 * 6);

    // Copy into fixed caller-owned host slices (preserving host TypedArray identity).
    let mut host_pos = vec![0.0_f32; 16 * 9];
    let mut host_norm = vec![0.0_f32; 16 * 9];
    let mut host_uv = vec![0.0_f32; 16 * 6];
    let mut host_col = vec![0.0_f32; 16 * 9];
    let pos_ptr = host_pos.as_ptr();

    let copied_verts = mc.copy_outputs_to_host(
        &mut host_pos,
        &mut host_norm,
        Some(&mut host_uv),
        Some(&mut host_col),
    );
    assert_eq!(copied_verts, 16 * 3);
    assert_eq!(host_pos.as_ptr(), pos_ptr);
    assert_eq!(host_pos.as_slice(), mc.active_positions());
    assert_eq!(host_norm.as_slice(), mc.active_normals());
    assert_eq!(host_uv.as_slice(), mc.active_uvs());
    assert_eq!(host_col.as_slice(), mc.active_colors());

    // Out-of-bounds set_cell / get_cell do not panic.
    mc.set_cell(999, 999, 999, 42.0);
    assert_eq!(mc.get_cell(999, 999, 999), None);
}
