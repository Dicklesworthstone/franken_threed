//! Differential property & contract tests for `f3d_scene::bvh` (`F3D-06.5` / `roa.5`):
//! - 200-scene randomized ray & frustum queries match brute-force linear traversal 100%
//!   (including coincident boxes, `frustum_culled=false`, `CustomRaycastOverride`,
//!   `PointsOrLine`, `SpriteOrLod`, `DeformedOrUnbounded`, layers, visibility)
//! - 100-ray randomized `TriangleBvh` queries match brute-force linear triangle scan 100%
//!   (exact distances, points, canonical `faceIndex`, and coincident-hit tie-breaking)
//! - Refit vs SAH cost-degradation rebuild heuristic

use f3d_math::{Box3, CoordinateSystem, Frustum, Matrix4, Ray, Vector3};
use f3d_scene::{
    BvhObjectEntry, BvhObjectKind, BvhRebuildReason, DEFAULT_REBUILD_SAH_RATIO, RaycastHit,
    SceneBvh, TriangleBvh, TrianglePrim, sort_raycast_hits_r186,
};

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        lo + u * (hi - lo)
    }
}

fn brute_force_ray_candidates(
    entries: &[BvhObjectEntry],
    ray: &Ray,
    layers_mask: u32,
    near: f64,
    far: f64,
) -> Vec<u32> {
    let mut out = Vec::new();
    for e in entries {
        if (e.layers_mask & layers_mask) == 0 {
            continue;
        }
        let prefilter = e.kind == BvhObjectKind::RecognizedMesh && !e.world_bounds.is_empty();
        if !prefilter {
            out.push((e.source_order, e.object_id));
            continue;
        }
        if let Some(pt) = ray.intersect_box(&e.world_bounds) {
            let d = ray.origin.distance_to(&pt);
            // Note: ray starting inside box returns exit point `tmax`; check interval conservatively.
            if d >= near && d <= far {
                out.push((e.source_order, e.object_id));
            } else if ray.origin.x >= e.world_bounds.min.x
                && ray.origin.x <= e.world_bounds.max.x
                && ray.origin.y >= e.world_bounds.min.y
                && ray.origin.y <= e.world_bounds.max.y
                && ray.origin.z >= e.world_bounds.min.z
                && ray.origin.z <= e.world_bounds.max.z
                && d >= near
            {
                out.push((e.source_order, e.object_id));
            }
        }
    }
    out.sort_unstable();
    out.into_iter().map(|(_, id)| id).collect()
}

fn brute_force_frustum_visible(
    entries: &[BvhObjectEntry],
    frustum: &Frustum,
    layers_mask: u32,
) -> Vec<u32> {
    let mut out = Vec::new();
    for e in entries {
        if !e.visible || (e.layers_mask & layers_mask) == 0 {
            continue;
        }
        let prefilter = e.kind == BvhObjectKind::RecognizedMesh && !e.world_bounds.is_empty();
        if !prefilter || !e.frustum_culled || frustum.intersects_box(&e.world_bounds) {
            out.push((e.source_order, e.object_id));
        }
    }
    out.sort_unstable();
    out.into_iter().map(|(_, id)| id).collect()
}

#[test]
fn scene_bvh_ray_and_frustum_queries_match_brute_force_across_200_random_scenes() {
    let mut rng = XorShift64(0xF3D0_0605_1234_5678);
    let kinds = [
        BvhObjectKind::RecognizedMesh,
        BvhObjectKind::RecognizedMesh,
        BvhObjectKind::RecognizedMesh,
        BvhObjectKind::RecognizedMesh,
        BvhObjectKind::PointsOrLine,
        BvhObjectKind::SpriteOrLod,
        BvhObjectKind::CustomRaycastOverride,
        BvhObjectKind::DeformedOrUnbounded,
    ];

    let mut proj = Matrix4::identity();
    proj.make_perspective(
        -1.0,
        1.0,
        1.0,
        -1.0,
        0.5,
        50.0,
        CoordinateSystem::WebGL,
        false,
    );
    let frustum = Frustum::from_projection_matrix(&proj, CoordinateSystem::WebGL, false);

    for scene_idx in 0..200usize {
        let obj_count = 12 + (scene_idx % 48);
        let mut entries = Vec::with_capacity(obj_count);
        for i in 0..obj_count {
            let kind = kinds[(rng.next_u64() as usize) % kinds.len()];
            let cx = rng.f64_range(-20.0, 20.0);
            let cy = rng.f64_range(-20.0, 20.0);
            let cz = rng.f64_range(-60.0, 10.0);
            let half = rng.f64_range(0.25, 3.0);
            let bounds = if i % 19 == 0 {
                // Coincident boxes at origin to stress identical centroids / splits
                Box3::new(Vector3::new(-1.0, -1.0, -5.0), Vector3::new(1.0, 1.0, -3.0))
            } else {
                Box3::new(
                    Vector3::new(cx - half, cy - half, cz - half),
                    Vector3::new(cx + half, cy + half, cz + half),
                )
            };
            entries.push(BvhObjectEntry {
                object_id: (i as u32) + 100,
                source_order: i as u32,
                kind,
                layers_mask: 1u32 << ((rng.next_u64() as u32) % 3),
                frustum_culled: (rng.next_u64() % 5) != 0,
                visible: (rng.next_u64() % 7) != 0,
                world_bounds: bounds,
            });
        }

        let bvh = SceneBvh::build(&entries);
        let query_layers = 0b111u32 & ((rng.next_u64() as u32) | 1);

        // Frustum parity: ZERO false culls and exact canonical source_order!
        let bvh_vis = bvh.query_frustum_visible(&frustum, query_layers);
        let bf_vis = brute_force_frustum_visible(&entries, &frustum, query_layers);
        assert_eq!(
            bvh_vis, bf_vis,
            "scene {scene_idx} frustum visibility diverged"
        );

        // Ray candidate parity across full [0, inf) range:
        let ox = rng.f64_range(-10.0, 10.0);
        let oy = rng.f64_range(-10.0, 10.0);
        let oz = 15.0;
        let mut dir = Vector3::new(rng.f64_range(-0.5, 0.5), rng.f64_range(-0.5, 0.5), -1.0);
        dir.normalize();
        let ray = Ray::new(Vector3::new(ox, oy, oz), dir);

        let bvh_ray = bvh.query_ray_candidates(&ray, query_layers, 0.0, f64::INFINITY);
        let bf_ray = brute_force_ray_candidates(&entries, &ray, query_layers, 0.0, f64::INFINITY);
        // BVH candidate set must be a superset (actually exact for [0, inf) finite boxes) preserving source_order!
        assert_eq!(
            bvh_ray, bf_ray,
            "scene {scene_idx} ray candidate list diverged"
        );
    }
}

#[test]
fn triangle_bvh_matches_linear_scan_with_coincident_tie_breaking_and_canonical_face_ids() {
    let mut rng = XorShift64(0xCAFE_BABE_0605_9999);
    let mut prims = Vec::new();

    // 4 coincident overlapping triangles at z = -5.0 with non-sequential canonical face IDs
    for &fid in &[42u32, 7, 19, 3] {
        prims.push(TrianglePrim {
            canonical_face_index: fid,
            a: Vector3::new(-2.0, -2.0, -5.0),
            b: Vector3::new(2.0, -2.0, -5.0),
            c: Vector3::new(0.0, 2.0, -5.0),
        });
    }
    // 180 random triangles scattered across volume
    for i in 0..180u32 {
        let cx = rng.f64_range(-8.0, 8.0);
        let cy = rng.f64_range(-8.0, 8.0);
        let cz = rng.f64_range(-18.0, -1.0);
        prims.push(TrianglePrim {
            canonical_face_index: 100 + i,
            a: Vector3::new(cx - 0.8, cy - 0.5, cz),
            b: Vector3::new(cx + 0.9, cy - 0.4, cz + 0.2),
            c: Vector3::new(cx + 0.1, cy + 0.9, cz - 0.2),
        });
    }

    let bvh = TriangleBvh::build(prims.clone());
    assert!(bvh.node_count() > 1);
    assert!(bvh.max_depth() >= 2);

    // Shoot 100 rays (including ray #0 straight through the 4 coincident triangles at z = -5.0)
    for r in 0..100usize {
        let ray = if r == 0 {
            Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, -1.0))
        } else {
            let mut dir = Vector3::new(rng.f64_range(-0.6, 0.6), rng.f64_range(-0.6, 0.6), -1.0);
            dir.normalize();
            Ray::new(
                Vector3::new(rng.f64_range(-4.0, 4.0), rng.f64_range(-4.0, 4.0), 2.0),
                dir,
            )
        };

        for backface_culling in [false, true] {
            let got = bvh.intersect_ray(&ray, 0.1, 100.0, backface_culling);
            let mut expected = Vec::new();
            for tri in &prims {
                if let Some(pt) = ray.intersect_triangle(&tri.a, &tri.b, &tri.c, backface_culling) {
                    let d = ray.origin.distance_to(&pt);
                    if (0.1..=100.0).contains(&d) {
                        expected.push((d, tri.canonical_face_index, pt));
                    }
                }
            }
            expected.sort_by(|a, b| a.0.total_cmp(&b.0));

            assert_eq!(got.len(), expected.len(), "ray {r} hit count mismatch");
            for (g, e) in got.iter().zip(expected.iter()) {
                assert_eq!(g.canonical_face_index, e.1);
                assert_eq!(g.distance.to_bits(), e.0.to_bits());
                assert_eq!(g.point, e.2);
            }
            if r == 0 && !backface_culling {
                // r186 Mesh visits groups in source order, even with descending face indices.
                let coincident: Vec<u32> = got
                    .iter()
                    .filter(|h| (h.distance - 5.0).abs() < 1e-12)
                    .map(|h| h.canonical_face_index)
                    .collect();
                assert_eq!(coincident, vec![42, 7, 19, 3]);
            }
        }
    }
}

#[test]
fn refit_updates_bounds_and_triggers_sah_degradation_rebuild_heuristic() {
    let mut entries = Vec::new();
    for i in 0..32u32 {
        let x = f64::from(i) * 4.0;
        entries.push(BvhObjectEntry {
            object_id: i,
            source_order: i,
            kind: BvhObjectKind::RecognizedMesh,
            layers_mask: 1,
            frustum_culled: true,
            visible: true,
            world_bounds: Box3::new(Vector3::new(x, 0.0, 0.0), Vector3::new(x + 1.0, 1.0, 1.0)),
        });
    }

    let mut bvh = SceneBvh::build(&entries);
    let m0 = bvh.metrics(DEFAULT_REBUILD_SAH_RATIO);
    assert!(!m0.rebuild_recommended);
    assert_eq!(m0.rebuild_reason, BvhRebuildReason::None);

    // Small local jitter: refit stays well within SAH degradation threshold.
    let m_small = bvh.refit(
        |id| {
            let x = f64::from(id) * 4.0 + 0.1;
            Some(Box3::new(
                Vector3::new(x, 0.0, 0.0),
                Vector3::new(x + 1.0, 1.0, 1.0),
            ))
        },
        DEFAULT_REBUILD_SAH_RATIO,
    );
    assert!(!m_small.rebuild_recommended);

    // Scramble opposite halves across the scene -> massive AABB overlap degrades SAH and triggers rebuild!
    let m_scrambled = bvh.refit(
        |id| {
            let swapped = if id % 2 == 0 { 31 - id } else { id };
            let x = f64::from(swapped) * 4.0;
            Some(Box3::new(
                Vector3::new(x, 0.0, 0.0),
                Vector3::new(x + 1.0, 1.0, 1.0),
            ))
        },
        DEFAULT_REBUILD_SAH_RATIO,
    );
    assert!(
        m_scrambled.rebuild_recommended,
        "scrambled refit must recommend rebuild (sah={} vs initial={})",
        m_scrambled.sah_cost, m_scrambled.initial_sah_cost
    );
    assert_eq!(
        m_scrambled.rebuild_reason,
        BvhRebuildReason::SahDegradationExceeded
    );
}

#[test]
fn raycaster_restores_source_order_but_keeps_equal_distance_emissions_within_an_object() {
    let mut hits = vec![
        RaycastHit {
            distance: 5.0,
            point: Vector3::new(0.0, 0.0, -5.0),
            object_id: 2,
            source_order: 2,
            face_index: Some(10),
            instance_id: Some(1),
        },
        RaycastHit {
            distance: 5.0,
            point: Vector3::new(0.0, 0.0, -5.0),
            object_id: 1,
            source_order: 1,
            face_index: Some(4),
            instance_id: Some(0),
        },
        RaycastHit {
            distance: 2.5,
            point: Vector3::new(0.0, 0.0, -2.5),
            object_id: 3,
            source_order: 3,
            face_index: None,
            instance_id: None,
        },
    ];
    hits.push(RaycastHit {
        instance_id: Some(0),
        face_index: Some(3),
        ..hits[0]
    });
    hits.push(RaycastHit {
        face_index: Some(1),
        ..hits[1]
    });
    sort_raycast_hits_r186(&mut hits);
    assert_eq!(
        hits.iter()
            .map(|h| (h.object_id, h.face_index))
            .collect::<Vec<_>>(),
        vec![
            (3, None),
            (1, Some(4)),
            (1, Some(1)),
            (2, Some(10)),
            (2, Some(3))
        ]
    );
}

#[test]
fn hidden_meshes_and_overrides_remain_pickable_on_matching_layers_only() {
    let mesh = BvhObjectEntry {
        object_id: 2,
        source_order: 1,
        kind: BvhObjectKind::RecognizedMesh,
        layers_mask: 1,
        frustum_culled: true,
        visible: false,
        world_bounds: Box3::new(Vector3::new(-0.5, -0.5, -0.5), Vector3::new(0.5, 0.5, 0.5)),
    };
    let bvh = SceneBvh::build(&[
        mesh,
        BvhObjectEntry {
            object_id: 7,
            source_order: 0,
            kind: BvhObjectKind::CustomRaycastOverride,
            layers_mask: 2,
            ..mesh
        },
    ]);
    let ray = Ray::new(Vector3::new(0.0, 0.0, 2.0), Vector3::new(0.0, 0.0, -1.0));
    let frustum =
        Frustum::from_projection_matrix(&Matrix4::identity(), CoordinateSystem::WebGL, false);
    assert!(bvh.query_frustum_visible(&frustum, 3).is_empty());
    assert_eq!(bvh.query_ray_candidates(&ray, 3, 0.0, 4.0), [7, 2]);
    assert_eq!(bvh.query_ray_candidates(&ray, 1, 0.0, 4.0), [2]);
    assert_eq!(bvh.query_ray_candidates(&ray, 2, 0.0, 4.0), [7]);
}

#[test]
fn non_unit_ray_interval_and_invalid_refit_or_nan_triangle_bounds_stay_sound() {
    // Box sits at z in [-6, -4], Euclidean distance from origin (0,0,0) is [4, 6].
    // With non-unit ray direction (0, 0, -2.5), parametric t is [1.6, 2.4] while Euclidean is [4.0, 6.0].
    let entries = vec![BvhObjectEntry {
        object_id: 77,
        source_order: 0,
        kind: BvhObjectKind::RecognizedMesh,
        layers_mask: 1,
        frustum_culled: true,
        visible: true,
        world_bounds: Box3::new(Vector3::new(-1.0, -1.0, -6.0), Vector3::new(1.0, 1.0, -4.0)),
    }];
    let mut scene_bvh = SceneBvh::build(&entries);
    let non_unit_ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, -2.5));
    assert_eq!(
        scene_bvh.query_ray_candidates(&non_unit_ray, 1, 3.5, 6.5),
        vec![77]
    );
    assert!(
        scene_bvh
            .query_ray_candidates(&non_unit_ray, 1, 0.1, 3.0)
            .is_empty()
    );

    // Zero-length ray must not panic or match indexed boxes:
    let zero_ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, 0.0));
    assert!(
        scene_bvh
            .query_ray_candidates(&zero_ray, 1, 0.0, 100.0)
            .is_empty()
    );

    // TriangleBvh with non-unit ray + a NaN-vertex degenerate triangle mixed in:
    let tri_bvh = TriangleBvh::build(vec![
        TrianglePrim {
            canonical_face_index: 99,
            a: Vector3::new(f64::NAN, 0.0, -5.0),
            b: Vector3::new(1.0, 0.0, -5.0),
            c: Vector3::new(0.0, 1.0, -5.0),
        },
        TrianglePrim {
            canonical_face_index: 12,
            a: Vector3::new(-2.0, -2.0, -5.0),
            b: Vector3::new(2.0, -2.0, -5.0),
            c: Vector3::new(0.0, 2.0, -5.0),
        },
    ]);
    let tri_hits = tri_bvh.intersect_ray(&non_unit_ray, 4.5, 5.5, false);
    assert_eq!(tri_hits.len(), 1);
    assert_eq!(tri_hits[0].canonical_face_index, 12);
    assert!((tri_hits[0].distance - 5.0).abs() < 1e-12);

    // Invalid (NaN/empty) refit bounds must NEVER poison ancestor AABBs and must recommend InvalidRefitBounds:
    let bad_refit = scene_bvh.refit(
        |_| {
            Some(Box3::new(
                Vector3::new(f64::NAN, 0.0, 0.0),
                Vector3::new(1.0, 1.0, 1.0),
            ))
        },
        DEFAULT_REBUILD_SAH_RATIO,
    );
    assert!(bad_refit.rebuild_recommended);
    assert_eq!(
        bad_refit.rebuild_reason,
        BvhRebuildReason::InvalidRefitBounds
    );
    // Neither a stale leaf nor a stale ancestor may prune this object while its bounds are unknown.
    let frustum =
        Frustum::from_projection_matrix(&Matrix4::identity(), CoordinateSystem::WebGL, false);
    scene_bvh.refit(|_| None, DEFAULT_REBUILD_SAH_RATIO);
    assert_eq!(scene_bvh.query_frustum_visible(&frustum, 1), [77]);
    assert_eq!(
        scene_bvh.query_ray_candidates(&non_unit_ray, 1, 0.0, 1.0),
        [77]
    );
    assert!(
        scene_bvh
            .query_ray_candidates(&non_unit_ray, 2, 0.0, 1.0)
            .is_empty()
    );
    assert_eq!(
        scene_bvh.query_ray_candidates(&non_unit_ray, 1, 3.5, 6.5),
        [77]
    );
    let recovered = scene_bvh.refit(|_| Some(entries[0].world_bounds), DEFAULT_REBUILD_SAH_RATIO);
    assert!(!recovered.rebuild_recommended);
    assert!(scene_bvh.query_frustum_visible(&frustum, 1).is_empty());
    assert!(
        scene_bvh
            .query_ray_candidates(&non_unit_ray, 1, 0.0, 1.0)
            .is_empty()
    );
    assert_eq!(
        scene_bvh.query_ray_candidates(&non_unit_ray, 1, 3.5, 6.5),
        vec![77]
    );
}

#[test]
fn diagonal_ray_hits_at_inclusive_distance_limits_survive_box_pruning() {
    let tri = TrianglePrim {
        canonical_face_index: 17,
        a: Vector3::new(-10.0, -10.0, -1.0),
        b: Vector3::new(10.0, -10.0, -1.0),
        c: Vector3::new(0.0, 10.0, -1.0),
    };
    let scene = SceneBvh::build(&[BvhObjectEntry {
        object_id: 3,
        source_order: 0,
        kind: BvhObjectKind::RecognizedMesh,
        layers_mask: 1,
        frustum_culled: true,
        visible: true,
        world_bounds: tri.bounds(),
    }]);
    let mesh = TriangleBvh::build(vec![tri]);
    let mut unit = Vector3::new(1.0, 0.0, -1.0);
    unit.normalize();
    for direction in [unit, Vector3::new(1.0, 0.0, -3.0)] {
        let ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), direction);
        let point = ray
            .intersect_triangle(&tri.a, &tri.b, &tri.c, false)
            .unwrap();
        let distance = ray.origin.distance_to(&point);
        assert_eq!(scene.query_ray_candidates(&ray, 1, distance, distance), [3]);
        assert!(mesh.any_hit(&ray, distance, distance, false));
        let hits = mesh.intersect_ray(&ray, distance, distance, false);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].point, point);
        assert!(!mesh.any_hit(&ray, 0.0, distance.next_down(), false));
        assert!(
            mesh.intersect_ray(&ray, distance.next_up(), 10.0, false)
                .is_empty()
        );
    }
}

#[test]
fn shared_edge_survives_independent_slab_rounding() {
    let tri = TrianglePrim {
        canonical_face_index: 7,
        a: Vector3::new(1.0, -1.0, -3.0),
        b: Vector3::new(1.0, 1.0, -3.0),
        c: Vector3::new(0.0, 0.0, -3.0),
    };
    let mut direction = Vector3::new(1.0, 0.0, -3.0);
    direction.normalize();
    let ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), direction);
    let point = Vector3::new(1.0, 0.0, -3.0);
    assert_eq!(
        ray.intersect_triangle(&tri.a, &tri.b, &tri.c, false),
        Some(point)
    );
    let mesh = TriangleBvh::build(vec![tri]);
    assert!(mesh.any_hit(&ray, 0.0, f64::INFINITY, false));
    assert_eq!(
        mesh.intersect_ray(&ray, 0.0, f64::INFINITY, false)[0].point,
        point
    );

    // The first component has an infinite reciprocal, but x / direction.x = 1.
    let x = 1.0e-310;
    let ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(x, 0.0, -1.0));
    let mesh = TriangleBvh::build(vec![TrianglePrim {
        canonical_face_index: 8,
        a: Vector3::new(x, -1.0, -1.0),
        b: Vector3::new(x, 1.0, -1.0),
        c: Vector3::new(1.0, 0.0, -1.0),
    }]);
    assert!(mesh.any_hit(&ray, 1.0, 1.0, false));
}

#[test]
fn triangle_bvh_any_hit_matches_intersect_ray_across_100_random_rays() {
    let mut rng = XorShift64(0xF3D0_1800_ABCD_EF01);
    let mut prims = Vec::with_capacity(64);
    for i in 0..64u32 {
        let cx = rng.f64_range(-8.0, 8.0);
        let cy = rng.f64_range(-8.0, 8.0);
        let cz = rng.f64_range(-8.0, 8.0);
        prims.push(TrianglePrim {
            canonical_face_index: i,
            a: Vector3::new(cx, cy, cz),
            b: Vector3::new(
                cx + rng.f64_range(-1.5, 1.5),
                cy + rng.f64_range(-1.5, 1.5),
                cz + 0.4,
            ),
            c: Vector3::new(
                cx + rng.f64_range(-1.5, 1.5),
                cy - 0.5,
                cz + rng.f64_range(-1.5, 1.5),
            ),
        });
    }
    let bvh = TriangleBvh::build(prims);
    assert!(!bvh.bounds().is_empty());

    for r in 0..100usize {
        let origin = Vector3::new(
            rng.f64_range(-12.0, 12.0),
            rng.f64_range(-12.0, 12.0),
            rng.f64_range(-12.0, 12.0),
        );
        let dir = Vector3::new(
            rng.f64_range(-1.0, 1.0),
            rng.f64_range(-1.0, 1.0),
            rng.f64_range(-1.0, 1.0),
        );
        let ray = Ray::new(origin, dir);
        let near = rng.f64_range(0.0, 2.0);
        let far = near + rng.f64_range(1.0, 25.0);
        let cull = (r & 1) == 0;
        let expected = !bvh.intersect_ray(&ray, near, far, cull).is_empty();
        let actual = bvh.any_hit(&ray, near, far, cull);
        assert_eq!(
            actual, expected,
            "any_hit mismatch on ray {r} (cull={cull})"
        );
    }
}
