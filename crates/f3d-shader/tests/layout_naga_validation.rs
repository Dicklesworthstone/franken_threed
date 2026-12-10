//! Cross-crate Naga validation of `f3d-core`'s generated WGSL wire-layout declarations (Bead `vqa.2`).
//!
//! Proves that:
//! 1. `f3d_core::layout::generate_wgsl_declarations()` compiles cleanly under Naga's WGSL parser
//!    and validator with every host-shareable struct bound in real uniform/storage buffers and
//!    every vertex input struct consumed by a `@vertex` entry point.
//! 2. Every struct's total byte size (`span`) and every non-padding member's byte `offset`
//!    computed by Naga equals `f3d_core::layout::LAYOUT_TABLE` byte-for-byte.
//! 3. WGSL native `mat4x3<f32>` has Naga-computed `span == 64` (`WGSL_MAT4X3_BYTES`), proving
//!    48-byte `AffineRows` cannot be written into `mat4x3<f32>`.

use std::collections::BTreeMap;

use f3d_core::layout::{
    AFFINE_ROWS_BYTES, LAYOUT_TABLE, LayoutRow, WGSL_MAT4X3_BYTES, generate_wgsl_declarations,
};
use naga::valid::{Capabilities, ValidationFlags, Validator};

const VERTEX_ONLY_RECORDS: &[&str] = &["VertexPosUv", "VertexPosNormalUv", "VertexPosColor"];

#[test]
fn generated_wgsl_layouts_validate_in_naga_and_match_schema_offsets_and_spans() {
    let decls = generate_wgsl_declarations();
    let module_src = format!(
        r#"{decls}

@group(0) @binding(0) var<uniform> u_affine: AffineRows;
@group(0) @binding(1) var<uniform> u_proj: ProjectiveMat4;
@group(0) @binding(2) var<storage, read> s_instances: array<InstanceRecord>;
@group(0) @binding(3) var<storage, read> s_draw_indirect: array<DrawIndirectArgs>;
@group(0) @binding(4) var<storage, read> s_draw_indexed_indirect: array<DrawIndexedIndirectArgs>;
@group(0) @binding(5) var<uniform> u_color: ColorUniform;
@group(0) @binding(6) var<uniform> u_material: MaterialParams;
@group(0) @binding(7) var<uniform> u_mesh: MeshUniforms;
@group(0) @binding(8) var<uniform> u_toon: ToonMeshUniforms;

@vertex
fn vs_pos_uv(v: VertexPosUv) -> @builtin(position) vec4<f32> {{
    let p = transform_affine_point(u_affine, v.position);
    let m = affine_to_mat4x4(s_instances[0].transform);
    let _c = u_color.rgba + u_material.color + u_mesh.color + u_toon.color;
    let _a = s_draw_indirect[0].vertex_count + s_draw_indexed_indirect[0].index_count;
    return u_proj.elements * m * vec4<f32>(p + vec3<f32>(v.uv, f32(_a) * 0.0), 1.0);
}}

@vertex
fn vs_pos_normal_uv(v: VertexPosNormalUv) -> @builtin(position) vec4<f32> {{
    let n = transform_affine_vector(u_affine, v.normal);
    return vec4<f32>(v.position + n * 0.0 + vec3<f32>(v.uv, 0.0), 1.0);
}}

@vertex
fn vs_pos_color(v: VertexPosColor) -> @builtin(position) vec4<f32> {{
    return vec4<f32>(v.position, 1.0) + v.color * 0.0;
}}
"#
    );

    let module = naga::front::wgsl::parse_str(&module_src).unwrap_or_else(|err| {
        panic!("Naga WGSL parse failed for generated f3d-core layouts:\n{}", err.emit_to_string(&module_src));
    });

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    validator.validate(&module).unwrap_or_else(|err| {
        panic!("Naga WGSL validation failed for generated f3d-core layouts:\n{}", err.emit_to_string(&module_src));
    });

    // Group LAYOUT_TABLE rows by record name.
    let mut by_record: BTreeMap<&str, Vec<&LayoutRow>> = BTreeMap::new();
    for row in &LAYOUT_TABLE {
        by_record.entry(row.record).or_default().push(row);
    }

    // Index Naga struct definitions by name.
    let mut naga_structs: BTreeMap<&str, (u32, BTreeMap<&str, u32>)> = BTreeMap::new();
    for (_, ty) in module.types.iter() {
        if let (Some(name), naga::TypeInner::Struct { members, span }) = (&ty.name, &ty.inner) {
            let mut offsets = BTreeMap::new();
            for m in members {
                if let Some(m_name) = &m.name {
                    offsets.insert(m_name.as_str(), m.offset);
                }
            }
            naga_structs.insert(name.as_str(), (*span, offsets));
        }
    }

    let mut checked_host_structs = 0usize;
    for (record, rows) in &by_record {
        if VERTEX_ONLY_RECORDS.contains(record) {
            assert!(
                naga_structs.contains_key(record),
                "vertex input struct {record} must exist in Naga module"
            );
            continue;
        }

        let (naga_span, naga_offsets) = naga_structs
            .get(record)
            .unwrap_or_else(|| panic!("host-shareable struct '{record}' missing from Naga module"));

        let expected_span = rows
            .iter()
            .map(|r| r.offset + r.size)
            .max()
            .expect("non-empty struct rows");

        assert_eq!(
            *naga_span as usize, expected_span,
            "Naga span mismatch for {record}: naga={naga_span}, f3d-core schema={expected_span}"
        );

        let non_padding_rows: Vec<&&LayoutRow> =
            rows.iter().filter(|r| r.wgsl_type != "padding").collect();
        assert_eq!(
            naga_offsets.len(),
            non_padding_rows.len(),
            "field count mismatch for {record}"
        );

        for row in non_padding_rows {
            let naga_offset = naga_offsets
                .get(row.field)
                .unwrap_or_else(|| panic!("field '{record}.{}' missing in Naga struct", row.field));
            assert_eq!(
                *naga_offset as usize, row.offset,
                "Naga offset mismatch for {record}.{}: naga={}, schema={}",
                row.field, naga_offset, row.offset
            );
        }
        checked_host_structs += 1;
    }

    assert_eq!(
        checked_host_structs, 9,
        "all 9 host-shareable structs in LAYOUT_TABLE must be validated against Naga"
    );
}

#[test]
fn naga_confirms_wgsl_mat4x3_is_64_bytes_not_48_byte_affine_rows() {
    let wgsl = r#"
struct Mat4x3Box {
    m: mat4x3<f32>,
};
@group(0) @binding(0) var<uniform> u_m: Mat4x3Box;
@vertex fn vs() -> @builtin(position) vec4<f32> {
    return vec4<f32>(u_m.m * vec4<f32>(1.0, 0.0, 0.0, 1.0), 1.0);
}
"#;
    let module = naga::front::wgsl::parse_str(wgsl).expect("parse Mat4x3Box");
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    validator.validate(&module).expect("validate Mat4x3Box");

    let span = module
        .types
        .iter()
        .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
            (Some(name), naga::TypeInner::Struct { span, .. }) if name == "Mat4x3Box" => {
                Some(*span as usize)
            }
            _ => None,
        })
        .expect("Mat4x3Box struct present");

    assert_eq!(span, WGSL_MAT4X3_BYTES);
    assert_eq!(span, 64);
    assert_ne!(span, AFFINE_ROWS_BYTES);
}
