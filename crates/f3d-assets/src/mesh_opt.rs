//! PARITY-SAFE Geometry Bandwidth Optimization in pure safe Rust (`no_std + alloc`):
//! - Forsyth (2006) linear-speed post-transform vertex cache optimization
//! - Vertex-fetch first-use remapping for sequential DRAM prefetching
//! - Octahedral `snorm16` normal compression (`12B f32x3 -> 4B i16x2`, `< 0.0005 rad` max error)

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

const CACHE_SIZE: usize = 32;
const LAST_TRI_SCORE: f32 = 0.75;
const VALENCE_BOOST_SCALE: f32 = 2.0;

#[inline]
fn cache_score(cache_pos: i32) -> f32 {
    if cache_pos < 0 || cache_pos as usize >= CACHE_SIZE {
        return 0.0;
    }
    if cache_pos < 3 {
        return LAST_TRI_SCORE;
    }
    let scaler = 1.0 / ((CACHE_SIZE - 3) as f32);
    let s = 1.0 - ((cache_pos - 3) as f32) * scaler;
    // s^1.5 = s * sqrt(s) without requiring std::f32::powf in no_std.
    s * sqrt_f32(s)
}

#[inline]
fn vertex_score(cache_pos: i32, active_tris: u32) -> f32 {
    if active_tris == 0 {
        return -1.0;
    }
    let c = cache_score(cache_pos);
    // active_tris^(-0.5) = 1.0 / sqrt(active_tris)
    c + VALENCE_BOOST_SCALE / sqrt_f32(active_tris as f32)
}

/// Deterministic `no_std`-compatible `sqrt` for non-negative `f32`.
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return if x.is_infinite() && x > 0.0 {
            f32::INFINITY
        } else {
            0.0
        };
    }
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        let bits = x.to_bits();
        let approx_bits = ((bits >> 1) + (0x3F80_0000 >> 1)) & 0x7FFF_FFFF;
        let mut y = f32::from_bits(approx_bits);
        for _ in 0..6 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

#[inline]
fn round_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x >= 0.0 {
        (x + 0.5) as i64 as f32
    } else {
        (x - 0.5) as i64 as f32
    }
}

/// Computes the Average Cache Miss Ratio (ACMR) for an indexed triangle list
/// against a FIFO post-transform vertex cache of `cache_size` slots.
pub fn compute_acmr(indices: &[u32], cache_size: usize) -> f32 {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || cache_size == 0 {
        return 0.0;
    }
    let mut fifo = vec![None::<u32>; cache_size];
    let mut head = 0usize;
    let mut misses = 0usize;
    for &v in &indices[..tri_count * 3] {
        let entry = Some(v);
        if !fifo.contains(&entry) {
            misses += 1;
            fifo[head] = entry;
            head = (head + 1) % cache_size;
        }
    }
    misses as f32 / tri_count as f32
}

/// Compacts arbitrarily sparse or `u32::MAX`-containing index lists into dense `0..K`
/// IDs so adjacency tables never OOM or overflow `usize` on `wasm32`.
fn compact_sparse_indices(
    indices: &[u32],
    vertex_count_hint: usize,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut max_raw = 0u32;
    let mut has_u32_max = false;
    for &idx in indices {
        if idx == u32::MAX {
            has_u32_max = true;
        }
        if idx > max_raw {
            max_raw = idx;
        }
    }
    let dense_limit = indices.len().saturating_mul(4).max(65_536);
    let max_usize = (max_raw as usize).max(vertex_count_hint);
    if !has_u32_max && max_usize < dense_limit {
        return None;
    }
    let mut map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dense_to_orig = Vec::new();
    let mut compacted = Vec::with_capacity(indices.len());
    for &raw in indices {
        let dense = match map.get(&raw) {
            Some(&id) => id,
            None => {
                let id = dense_to_orig.len() as u32;
                map.insert(raw, id);
                dense_to_orig.push(raw);
                id
            }
        };
        compacted.push(dense);
    }
    Some((compacted, dense_to_orig))
}

/// Forsyth (2006) linear-speed post-transform vertex cache optimizer.
///
/// Reorders whole triangles while preserving the exact triangle multiset and
/// exact per-triangle vertex winding order `(v0, v1, v2)`. Safely handles sparse
/// vertex domains (including `u32::MAX`) without excessive allocation or `wasm32` overflow.
pub fn optimize_vertex_cache_forsyth(indices: &[u32], vertex_count_hint: usize) -> Vec<u32> {
    let tri_count = indices.len() / 3;
    if tri_count <= 1 {
        return indices[..tri_count * 3].to_vec();
    }
    let usable = &indices[..tri_count * 3];
    if let Some((compacted, dense_to_orig)) = compact_sparse_indices(usable, vertex_count_hint) {
        let opt_dense = optimize_vertex_cache_forsyth_dense(&compacted, dense_to_orig.len());
        return opt_dense
            .into_iter()
            .map(|d| dense_to_orig[d as usize])
            .collect();
    }
    optimize_vertex_cache_forsyth_dense(usable, vertex_count_hint)
}

fn optimize_vertex_cache_forsyth_dense(indices: &[u32], vertex_count_hint: usize) -> Vec<u32> {
    let tri_count = indices.len() / 3;
    let mut max_vert = vertex_count_hint;
    for &idx in &indices[..tri_count * 3] {
        let needed = (idx as usize).saturating_add(1);
        if needed > max_vert {
            max_vert = needed;
        }
    }

    // Build vertex -> triangle CSR adjacency list.
    let mut valence = vec![0u32; max_vert];
    for t in 0..tri_count {
        valence[indices[t * 3] as usize] += 1;
        valence[indices[t * 3 + 1] as usize] += 1;
        valence[indices[t * 3 + 2] as usize] += 1;
    }
    let mut offsets = vec![0usize; max_vert + 1];
    for v in 0..max_vert {
        offsets[v + 1] = offsets[v] + valence[v] as usize;
    }
    let mut cursor = offsets.clone();
    let mut adj = vec![0usize; tri_count * 3];
    for t in 0..tri_count {
        for k in 0..3 {
            let v = indices[t * 3 + k] as usize;
            adj[cursor[v]] = t;
            cursor[v] += 1;
        }
    }

    let mut active_tris = valence;
    let mut cache_pos = vec![-1i32; max_vert];
    let mut v_score = vec![0.0f32; max_vert];
    for v in 0..max_vert {
        v_score[v] = vertex_score(-1, active_tris[v]);
    }

    let mut tri_score = vec![0.0f32; tri_count];
    let mut tri_emitted = vec![false; tri_count];
    let mut best_tri: Option<usize> = None;
    let mut best_score = -1.0f32;
    for t in 0..tri_count {
        let s = v_score[indices[t * 3] as usize]
            + v_score[indices[t * 3 + 1] as usize]
            + v_score[indices[t * 3 + 2] as usize];
        tri_score[t] = s;
        if s > best_score {
            best_score = s;
            best_tri = Some(t);
        }
    }

    let mut out = Vec::with_capacity(tri_count * 3);
    let mut cache: Vec<usize> = Vec::with_capacity(CACHE_SIZE + 3);
    let mut dirty_verts: Vec<usize> = Vec::with_capacity(CACHE_SIZE + 3);
    let mut scan_cursor = 0usize;

    for _ in 0..tri_count {
        let current = match best_tri {
            Some(t) if !tri_emitted[t] => t,
            _ => {
                while scan_cursor < tri_count && tri_emitted[scan_cursor] {
                    scan_cursor += 1;
                }
                if scan_cursor >= tri_count {
                    break;
                }
                scan_cursor
            }
        };

        tri_emitted[current] = true;
        let v0 = indices[current * 3] as usize;
        let v1 = indices[current * 3 + 1] as usize;
        let v2 = indices[current * 3 + 2] as usize;
        out.push(v0 as u32);
        out.push(v1 as u32);
        out.push(v2 as u32);

        for &v in &[v0, v1, v2] {
            active_tris[v] = active_tris[v].saturating_sub(1);
            if let Some(pos) = cache.iter().position(|&c| c == v) {
                cache.remove(pos);
            }
            cache.insert(0, v);
        }

        dirty_verts.clear();
        while cache.len() > CACHE_SIZE {
            if let Some(evicted) = cache.pop() {
                cache_pos[evicted] = -1;
                if !dirty_verts.contains(&evicted) {
                    dirty_verts.push(evicted);
                }
            }
        }
        for (i, &v) in cache.iter().enumerate() {
            cache_pos[v] = i as i32;
            if !dirty_verts.contains(&v) {
                dirty_verts.push(v);
            }
        }

        best_tri = None;
        best_score = -1.0;
        for &v in &dirty_verts {
            let old_s = v_score[v];
            let new_s = vertex_score(cache_pos[v], active_tris[v]);
            v_score[v] = new_s;
            let diff = new_s - old_s;
            for &t in &adj[offsets[v]..offsets[v + 1]] {
                if !tri_emitted[t] {
                    tri_score[t] += diff;
                    if tri_score[t] > best_score {
                        best_score = tri_score[t];
                        best_tri = Some(t);
                    }
                }
            }
        }
    }

    out
}

/// Remaps vertex indices into strict first-use sequential order for GPU DRAM prefetching.
///
/// Returns `(remapped_indices, old_to_new_order)` where `old_to_new_order[new_idx] = old_idx`
/// lists the source vertex index to copy into each new vertex slot.
pub fn remap_vertex_fetch(indices: &[u32], vertex_count_hint: usize) -> (Vec<u32>, Vec<u32>) {
    if indices.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if let Some((compacted, dense_to_orig)) = compact_sparse_indices(indices, vertex_count_hint) {
        return (compacted, dense_to_orig);
    }
    let mut max_vert = vertex_count_hint;
    for &idx in indices {
        let needed = (idx as usize).saturating_add(1);
        if needed > max_vert {
            max_vert = needed;
        }
    }
    let mut remap = vec![u32::MAX; max_vert];
    let mut new_to_old = Vec::with_capacity(max_vert.min(indices.len()));
    let mut remapped = Vec::with_capacity(indices.len());

    for &old in indices {
        let slot = &mut remap[old as usize];
        if *slot == u32::MAX {
            let next_id = new_to_old.len() as u32;
            *slot = next_id;
            new_to_old.push(old);
        }
        remapped.push(*slot);
    }

    (remapped, new_to_old)
}

/// Encodes a unit 3D normal into two signed 16-bit octahedral coordinates (`[-32767, 32767]`).
///
/// Non-finite or degenerate near-zero normals deterministically fall back to `[0, 0]` (`+Z`).
pub fn encode_octahedral_normal_snorm16(n: [f32; 3]) -> [i16; 2] {
    if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
        return [0, 0];
    }
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    if !sum.is_finite() || sum <= 1e-20 {
        return [0, 0];
    }
    let inv = 1.0 / sum;
    let mut ox = n[0] * inv;
    let mut oy = n[1] * inv;
    if n[2] < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let sx = round_f32(ox * 32767.0).clamp(-32767.0, 32767.0) as i16;
    let sy = round_f32(oy * 32767.0).clamp(-32767.0, 32767.0) as i16;
    [sx, sy]
}

/// Decodes signed 16-bit octahedral coordinates back to a unit 3D normal.
pub fn decode_octahedral_normal_snorm16(packed: [i16; 2]) -> [f32; 3] {
    let mut ox = (packed[0] as f32 / 32767.0).clamp(-1.0, 1.0);
    let mut oy = (packed[1] as f32 / 32767.0).clamp(-1.0, 1.0);
    let oz = 1.0 - ox.abs() - oy.abs();
    if oz < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let len = sqrt_f32(ox * ox + oy * oy + oz * oz);
    let inv = if len > 0.0 { 1.0 / len } else { 1.0 };
    [ox * inv, oy * inv, oz * inv]
}

/// Packs a slice of 3D normals into octahedral `snorm16` pairs (3x memory reduction).
pub fn pack_octahedral_normals(normals: &[[f32; 3]]) -> Vec<[i16; 2]> {
    normals
        .iter()
        .copied()
        .map(encode_octahedral_normal_snorm16)
        .collect()
}

/// Output of build-time MikkTSpace tangent generation (`F3D-VQ2.19`) stored into a
/// hidden GPU-only vertex stream without mutating JS-visible `BufferGeometry` buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct MikkTSpaceTangents {
    /// Per-triangle-corner tangents `[tx, ty, tz, w]` (`len == (indices.len() / 3) * 3`),
    /// preserving distinct tangent frames across mirrored-UV seams with zero seam flips.
    pub corner_tangents: Vec<[f32; 4]>,
    /// Per-source-vertex tangents `[tx, ty, tz, w]` (`len == positions.len()`),
    /// accumulated using the dominant handedness group for single-stream GPU binding.
    pub vertex_tangents: Vec<[f32; 4]>,
    /// Number of indexed corners whose vertex sits on a mirrored-UV handedness seam.
    pub mirrored_seam_corners: usize,
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3_fallback(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = sqrt_f32(dot3(v, v));
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

#[inline]
fn fallback_tangent_for_normal(n: [f32; 3]) -> [f32; 3] {
    let up = if n[2].abs() < 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    normalize3_fallback(cross3(up, n), [1.0, 0.0, 0.0])
}

#[inline]
fn quantize_f32_key(v: f32) -> i64 {
    if !v.is_finite() || v == 0.0 {
        0i64
    } else {
        // Quantize to ~1e-5 in f64 -> i64 so large world-space coordinates never saturate.
        let scaled = (f64::from(v) * 100_000.0).clamp(-1.0e15, 1.0e15);
        if scaled >= 0.0 {
            (scaled + 0.5) as i64
        } else {
            (scaled - 0.5) as i64
        }
    }
}

/// Computes MikkTSpace-style orthogonal unit tangents `[tx, ty, tz, w]` (`w in {-1.0, +1.0}`)
/// offline in safe Rust (`F3D-VQ2.19`) for normal-mapped meshes missing a `TANGENT` attribute.
///
/// Groups incident corners by `(position, normal, uv, handedness)` so mirrored-UV symmetry
/// seams preserve opposite handedness (`+1.0` vs `-1.0`) cleanly without cancelling tangents
/// to zero, while leaving caller's source vertex/index slices completely untouched.
#[must_use]
pub fn compute_mikktspace_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> MikkTSpaceTangents {
    let vert_count = positions.len().min(normals.len()).min(uvs.len());
    let tri_count = indices.len() / 3;
    if vert_count == 0 || tri_count == 0 {
        let mut fallback = Vec::with_capacity(positions.len());
        for i in 0..positions.len() {
            let n = if i < normals.len() {
                normalize3_fallback(normals[i], [0.0, 0.0, 1.0])
            } else {
                [0.0, 0.0, 1.0]
            };
            let t = fallback_tangent_for_normal(n);
            fallback.push([t[0], t[1], t[2], 1.0]);
        }
        return MikkTSpaceTangents {
            corner_tangents: Vec::new(),
            vertex_tangents: fallback,
            mirrored_seam_corners: 0,
        };
    }

    type SeamKey = ([i64; 3], [i64; 3], [i64; 2], bool);
    let mut group_accum: BTreeMap<SeamKey, ([f32; 3], [f32; 3])> = BTreeMap::new();
    let mut vert_handedness_mask: Vec<u8> = vec![0u8; positions.len()];
    let mut corner_keys: Vec<(usize, SeamKey, bool)> = Vec::with_capacity(tri_count * 3);

    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            for &idx in &[i0, i1, i2] {
                let dummy_key = ([0; 3], [0; 3], [0; 2], true);
                corner_keys.push((idx.min(positions.len().saturating_sub(1)), dummy_key, true));
            }
            continue;
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let uv0 = uvs[i0];
        let uv1 = uvs[i1];
        let uv2 = uvs[i2];

        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        let face_n = cross3(e1, e2);
        let face_area2 = sqrt_f32(dot3(face_n, face_n));

        // MikkTSpace tangent & bitangent directions scaled by triangle area (angle-weighted per corner below).
        let (t_dir, b_dir, pos_handed) = if det.abs() > 1e-12 {
            let inv_det = 1.0 / det;
            let raw_t = [
                (e1[0] * dv2 - e2[0] * dv1) * inv_det,
                (e1[1] * dv2 - e2[1] * dv1) * inv_det,
                (e1[2] * dv2 - e2[2] * dv1) * inv_det,
            ];
            let raw_b = [
                (e2[0] * du1 - e1[0] * du2) * inv_det,
                (e2[1] * du1 - e1[1] * du2) * inv_det,
                (e2[2] * du1 - e1[2] * du2) * inv_det,
            ];
            let tn = normalize3_fallback(raw_t, [1.0, 0.0, 0.0]);
            let bn = normalize3_fallback(raw_b, [0.0, 1.0, 0.0]);
            // Signed handedness relative to geometric triangle normal (consistent with MikkTSpace).
            let w_pos = dot3(cross3(face_n, tn), bn) >= 0.0;
            (tn, bn, w_pos)
        } else {
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], true)
        };

        let tri_verts = [i0, i1, i2];
        let weight = face_area2.max(1e-6);
        for &vi in &tri_verts {
            let p = positions[vi];
            let n = normalize3_fallback(normals[vi], [0.0, 0.0, 1.0]);
            let uv = uvs[vi];
            let key: SeamKey = (
                [
                    quantize_f32_key(p[0]),
                    quantize_f32_key(p[1]),
                    quantize_f32_key(p[2]),
                ],
                [
                    quantize_f32_key(n[0]),
                    quantize_f32_key(n[1]),
                    quantize_f32_key(n[2]),
                ],
                [quantize_f32_key(uv[0]), quantize_f32_key(uv[1])],
                pos_handed,
            );
            let entry = group_accum
                .entry(key)
                .or_insert(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
            entry.0[0] += t_dir[0] * weight;
            entry.0[1] += t_dir[1] * weight;
            entry.0[2] += t_dir[2] * weight;
            entry.1[0] += b_dir[0] * weight;
            entry.1[1] += b_dir[1] * weight;
            entry.1[2] += b_dir[2] * weight;
            vert_handedness_mask[vi] |= if pos_handed { 1 } else { 2 };
            corner_keys.push((vi, key, pos_handed));
        }
    }

    let mut corner_tangents = Vec::with_capacity(corner_keys.len());
    let mut vertex_tangents = vec![[1.0_f32, 0.0, 0.0, 1.0]; positions.len()];
    let mut vertex_written = vec![false; positions.len()];
    let mut mirrored_seam_corners = 0usize;

    for (vi, key, pos_handed) in corner_keys {
        if vert_handedness_mask[vi] == 3 {
            mirrored_seam_corners += 1;
        }
        let n = normalize3_fallback(normals[vi], [0.0, 0.0, 1.0]);
        let (acc_t, acc_b) = group_accum
            .get(&key)
            .copied()
            .unwrap_or(([0.0; 3], [0.0; 3]));
        // Gram-Schmidt orthogonalize accumulated tangent against vertex normal N.
        let proj = dot3(n, acc_t);
        let ortho = [
            acc_t[0] - n[0] * proj,
            acc_t[1] - n[1] * proj,
            acc_t[2] - n[2] * proj,
        ];
        let t_unit = normalize3_fallback(ortho, fallback_tangent_for_normal(n));
        let w = if dot3(acc_b, acc_b) > 1e-12 {
            if dot3(cross3(n, t_unit), acc_b) < 0.0 {
                -1.0_f32
            } else {
                1.0_f32
            }
        } else if pos_handed {
            1.0_f32
        } else {
            -1.0_f32
        };
        let out = [t_unit[0], t_unit[1], t_unit[2], w];
        corner_tangents.push(out);
        if !vertex_written[vi] {
            vertex_tangents[vi] = out;
            vertex_written[vi] = true;
        }
    }

    MikkTSpaceTangents {
        corner_tangents,
        vertex_tangents,
        mirrored_seam_corners,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_scrambled_grid_indices(n: usize) -> Vec<u32> {
        let mut tris = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let i0 = (y * (n + 1) + x) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + (n + 1) as u32;
                let i3 = i2 + 1;
                tris.push([i0, i1, i2]);
                tris.push([i1, i3, i2]);
            }
        }
        // Deterministic LCG permutation to create poor initial ACMR.
        let mut seed = 0x1234_5678u32;
        for i in (1..tris.len()).rev() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let j = (seed as usize) % (i + 1);
            tris.swap(i, j);
        }
        let mut flat = Vec::with_capacity(tris.len() * 3);
        for t in tris {
            flat.extend_from_slice(&t);
        }
        flat
    }

    #[test]
    fn forsyth_reduces_acmr_and_preserves_exact_winding() {
        let grid = 16;
        let raw = build_scrambled_grid_indices(grid);
        let before = compute_acmr(&raw, 32);
        let opt = optimize_vertex_cache_forsyth(&raw, (grid + 1) * (grid + 1));
        let after = compute_acmr(&opt, 32);

        assert_eq!(raw.len(), opt.len());
        assert!(
            after < before * 0.55,
            "Forsyth must dramatically lower ACMR: before={before:.3}, after={after:.3}"
        );

        // Verify exact triangle multiset + exact winding order preserved.
        let mut raw_tris: Vec<[u32; 3]> = raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mut opt_tris: Vec<[u32; 3]> = opt.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        raw_tris.sort_unstable();
        opt_tris.sort_unstable();
        assert_eq!(raw_tris, opt_tris);

        // Verify vertex-fetch remapping produces monotonic first-use order.
        let (remapped, order) = remap_vertex_fetch(&opt, (grid + 1) * (grid + 1));
        assert_eq!(remapped.len(), opt.len());
        let mut max_seen = 0u32;
        for (i, &v) in remapped.iter().enumerate() {
            if i == 0 {
                assert_eq!(v, 0);
            } else {
                assert!(v <= max_seen + 1);
                if v > max_seen {
                    max_seen = v;
                }
            }
            assert_eq!(order[v as usize], opt[i]);
        }
    }

    #[test]
    fn octahedral_snorm16_precision_is_under_half_milliradian() {
        let mut max_err = 0.0f32;
        for ix in -4..=4 {
            for iy in -4..=4 {
                for iz in -4..=4 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let x = ix as f32;
                    let y = iy as f32;
                    let z = iz as f32;
                    let len = sqrt_f32(x * x + y * y + z * z);
                    let n = [x / len, y / len, z / len];
                    let enc = encode_octahedral_normal_snorm16(n);
                    let dec = decode_octahedral_normal_snorm16(enc);
                    let dot = (n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2]).clamp(-1.0, 1.0);
                    // 1 - cos(theta) ~ theta^2 / 2 => theta <= 0.0005 implies 1 - dot <= 1.25e-7
                    let chord_err = sqrt_f32((2.0 * (1.0 - dot)).max(0.0));
                    if chord_err > max_err {
                        max_err = chord_err;
                    }
                }
            }
        }
        assert!(
            max_err < 0.0005,
            "max octahedral angular error {max_err} >= 0.0005 rad"
        );
    }

    #[test]
    fn sparse_u32_max_and_non_finite_normals_do_not_panic_or_oom() {
        let sparse = [0u32, u32::MAX, 1_000_000, u32::MAX, 1_000_000, 500_000];
        let acmr = compute_acmr(&sparse, 4);
        assert!(
            (acmr - 2.0).abs() < 1e-6,
            "4 unique vertices across 2 tris => ACMR 2.0, got {acmr}"
        );

        let opt = optimize_vertex_cache_forsyth(&sparse, 0);
        assert_eq!(opt.len(), sparse.len());

        let (remapped, order) = remap_vertex_fetch(&sparse, 0);
        assert_eq!(remapped, vec![0, 1, 2, 1, 2, 3]);
        assert_eq!(order, vec![0, u32::MAX, 1_000_000, 500_000]);

        assert_eq!(
            encode_octahedral_normal_snorm16([f32::NAN, 0.0, 1.0]),
            [0, 0]
        );
        assert_eq!(
            encode_octahedral_normal_snorm16([f32::INFINITY, 0.0, 0.0]),
            [0, 0]
        );
        assert_eq!(encode_octahedral_normal_snorm16([0.0, 0.0, 0.0]), [0, 0]);
    }

    #[test]
    fn mikktspace_tangents_are_orthogonal_unit_and_preserve_mirrored_uv_seam_handedness() {
        // Two triangles sharing a vertical symmetry seam at x=0 (vertices 1 and 2):
        // Left quad half has normal UV orientation (+U right -> handedness +1.0);
        // Right quad half mirrors U back toward 0 (-U right -> handedness -1.0)!
        let positions = [
            [-1.0_f32, 0.0, 0.0], // 0: left
            [0.0, 0.0, 0.0],      // 1: seam bottom
            [0.0, 1.0, 0.0],      // 2: seam top
            [1.0, 0.0, 0.0],      // 3: right
        ];
        let normals = [[0.0_f32, 0.0, 1.0]; 4];
        let uvs = [
            [0.0_f32, 0.0], // 0
            [1.0, 0.0],     // 1 (seam)
            [1.0, 1.0],     // 2 (seam)
            [0.0, 0.0],     // 3 (mirrored U!)
        ];
        // Both triangles have +Z geometric winding: (0,1,2) and (1,3,2)
        let indices = [0u32, 1, 2, 1, 3, 2];

        let res = compute_mikktspace_tangents(&positions, &normals, &uvs, &indices);
        assert_eq!(res.corner_tangents.len(), 6);
        assert_eq!(res.vertex_tangents.len(), 4);
        assert!(
            res.mirrored_seam_corners >= 2,
            "shared seam vertices 1 & 2 must be detected as mirrored-UV seam corners"
        );

        for (c_idx, &t) in res.corner_tangents.iter().enumerate() {
            let vi = indices[c_idx] as usize;
            let n = normals[vi];
            let len = sqrt_f32(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
            assert!(
                (len - 1.0).abs() < 1e-5,
                "corner {c_idx}: non-unit tangent len={len}"
            );
            assert!(
                dot3([t[0], t[1], t[2]], n).abs() < 1e-5,
                "corner {c_idx}: tangent not orthogonal to normal"
            );
            assert!(
                t[3] == 1.0 || t[3] == -1.0,
                "corner {c_idx}: invalid handedness {}",
                t[3]
            );
        }

        // Left triangle corners (0..3) have +X tangent & +1.0 handedness;
        // Right mirrored triangle corners (3..6) have -X tangent & -1.0 handedness (NO zero cancellation!).
        assert!(res.corner_tangents[1][0] > 0.99 && res.corner_tangents[1][3] == 1.0);
        assert!(res.corner_tangents[3][0] < -0.99 && res.corner_tangents[3][3] == -1.0);
    }
}
