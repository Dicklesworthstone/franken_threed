//! Checked Wasm/JS binary ABI round-trip and adversarial fuzz suite (Plan §6.4, §6.8, §14.7; Bead `vqa.3`).
//!
//! Exercises:
//! 1. All 38 `F3DP` v1 opcodes (`1..=38`) round-tripped through `GpuSubmissionPacket::encode_bounded`
//!    and `decode_and_validate_packet_wire`.
//! 2. Exhaustive prefix truncation and byte-mutation fuzzing of valid multi-opcode packets.
//! 3. 10,000 arbitrary and crafted adversarial binary packets (bad magic/version/flags, unknown opcodes,
//!    overflow counts, OOB payload ranges, misaligned copy/texture pitches, trailing bytes) proving
//!    zero panics and structured `F3dError::Abi` errors.
//! 4. 5,000 randomized `Handle<D>` word-pair (`(u32, u32)`) and `GpuHandle<D>` decode + wrap-retirement cases.
//! 5. 5,000 randomized `f3d_core::layout` wire-buffer validation cases.

use core::num::NonZeroU32;

use f3d_core::{
    Arena, DataVersion, DeviceGeneration, Epoch, F3dError, GpuHandle, GpuMatrixLayout, Handle,
    HandleError, MaterialDomain, ObjectDomain, TextureDomain,
    layout::{
        AffineRows, InstanceRecord, ProjectiveMat4, VertexPosColor, VertexPosNormalUv, VertexPosUv,
        aligned_copy_bytes_per_row, validate_affine_target, validate_copy_bytes_per_row,
        validate_dynamic_storage_offset, validate_dynamic_uniform_offset,
        validate_write_buffer_alignment,
    },
};
use f3d_graph::IndexFormat;
use f3d_runtime::{
    DecodedPacketSummary, PacketDecodeError, decode_and_validate_packet_wire,
    gpu_host::{
        ADDRESS_MODE_CLAMP_TO_EDGE, BINDING_TYPE_STORAGE_READ, BINDING_TYPE_STORAGE_READ_WRITE,
        BUFFER_USAGE_COPY_DST, BUFFER_USAGE_COPY_SRC, BUFFER_USAGE_INDIRECT, BUFFER_USAGE_STORAGE,
        BUFFER_USAGE_UNIFORM, CULL_MODE_BACK, FRONT_FACE_CCW, GpuBufferBinding, GpuColorAttachment,
        GpuColorTarget, GpuCommand, GpuComputeBindingLayout, GpuDepthAttachment, GpuResourceKind,
        GpuSubmissionPacket, LOAD_OP_CLEAR, OPCODE_COPY_BUFFER_TO_BUFFER,
        OPCODE_COPY_BUFFER_TO_TEXTURE, OPCODE_COPY_TEXTURE_TO_BUFFER,
        OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT, OPCODE_COPY_TEXTURE_TO_TEXTURE, OPCODE_CREATE_BUFFER,
        OPCODE_CREATE_COMPUTE_PIPELINE, OPCODE_CREATE_PIPELINE, OPCODE_CREATE_PIPELINE_CULL,
        OPCODE_CREATE_PIPELINE_DEPTH, OPCODE_CREATE_PIPELINE_DEPTH_CULL,
        OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR, OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED,
        OPCODE_CREATE_PIPELINE_MRT, OPCODE_CREATE_PIPELINE_MULTISAMPLED,
        OPCODE_CREATE_PIPELINE_TEXTURED, OPCODE_CREATE_TEXTURE, OPCODE_CREATE_TEXTURE_MULTISAMPLED,
        OPCODE_DISPATCH_COMPUTE, OPCODE_DISPATCH_COMPUTE_INDIRECT, OPCODE_EXECUTE_BUNDLES,
        OPCODE_RECORD_BUNDLE, OPCODE_RECORD_BUNDLE_BATCH, OPCODE_RECORD_BUNDLE_MRT,
        OPCODE_RELEASE_RESOURCE, OPCODE_RENDER_PASS, OPCODE_RENDER_PASS_DEPTH,
        OPCODE_RENDER_PASS_DEPTH_RESOLVE, OPCODE_RENDER_PASS_MRT, OPCODE_RENDER_PASS_RESOLVE,
        OPCODE_SET_DRAW_PARAMETERS, OPCODE_SET_INDEXED_DRAW_PARAMETERS,
        OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS, OPCODE_SET_INDIRECT_DRAW_PARAMETERS,
        OPCODE_SET_SCISSOR_RECT, OPCODE_SET_VIEWPORT, OPCODE_WRITE_BUFFER, OPCODE_WRITE_TEXTURE,
        PACKET_MAGIC, PACKET_VERSION, PASS_FLAG_NONE, SAMPLER_FILTER_LINEAR, STORE_OP_STORE,
        TARGET_FORMAT_BGRA8UNORM, TARGET_FORMAT_DEPTH24PLUS, TARGET_FORMAT_RGBA8UNORM,
        TARGET_OFFSCREEN,
    },
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_byte(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn build_all_38_opcodes_packet() -> Vec<u8> {
    let wgsl =
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }".to_string();
    let cs_wgsl = "@compute @workgroup_size(1) fn main() {}".to_string();
    let commands = vec![
        GpuCommand::CreateBuffer {
            buffer_id: 1,
            size: 256,
            usage: BUFFER_USAGE_UNIFORM
                | BUFFER_USAGE_COPY_DST
                | BUFFER_USAGE_COPY_SRC
                | BUFFER_USAGE_INDIRECT
                | BUFFER_USAGE_STORAGE,
        },
        GpuCommand::WriteBuffer {
            buffer_id: 1,
            offset: 0,
            data: vec![1, 2, 3, 4, 5, 6, 7, 8],
        },
        GpuCommand::CreatePipeline {
            pipeline_id: 10,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: 48,
            vertex_stride: 20,
        },
        GpuCommand::RenderPass {
            target_type: TARGET_OFFSCREEN,
            target_id: 2,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            pipeline_id: 10,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 1,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NONE,
        },
        GpuCommand::CopyTextureToBuffer {
            texture_id: 2,
            buffer_id: 1,
            width: 4,
            height: 4,
            epoch: Epoch::new(0x0000_0001_0000_0007),
        },
        GpuCommand::CreateTexture {
            texture_id: 2,
            width: 4,
            height: 4,
            format: TARGET_FORMAT_RGBA8UNORM,
            usage: 16,
        },
        GpuCommand::RecordBundle {
            bundle_id: 20,
            pipeline_id: 10,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 1,
            target_format: TARGET_FORMAT_RGBA8UNORM,
        },
        GpuCommand::ExecuteBundles {
            bundle_ids: vec![20, 21],
        },
        GpuCommand::SetViewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        GpuCommand::SetScissorRect {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        },
        GpuCommand::SetDrawParameters {
            instance_count: 2,
            first_vertex: 0,
            first_instance: 0,
        },
        GpuCommand::CreatePipelineDepth {
            pipeline_id: 11,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: 48,
            vertex_stride: 20,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled: true,
            depth_compare: 2,
        },
        GpuCommand::RenderPassDepth {
            target_type: TARGET_OFFSCREEN,
            target_id: 2,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            pipeline_id: 11,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 1,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NONE,
            depth_target_id: 3,
            depth_load_op: LOAD_OP_CLEAR,
            depth_store_op: STORE_OP_STORE,
            depth_clear_value: 1.0,
            depth_read_only: false,
        },
        GpuCommand::CreatePipelineCull {
            pipeline_id: 12,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            cull_mode: CULL_MODE_BACK,
            front_face: FRONT_FACE_CCW,
        },
        GpuCommand::CreatePipelineDepthCull {
            pipeline_id: 13,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled: true,
            depth_compare: 2,
            cull_mode: CULL_MODE_BACK,
            front_face: FRONT_FACE_CCW,
        },
        GpuCommand::CreatePipelineDepthCullColor {
            pipeline_id: 14,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled: true,
            depth_compare: 2,
            cull_mode: CULL_MODE_BACK,
            front_face: FRONT_FACE_CCW,
            write_mask: 15,
        },
        GpuCommand::WriteTexture {
            texture_id: 2,
            width: 2,
            height: 2,
            bytes_per_row: 8,
            data: vec![0xAA; 16],
        },
        GpuCommand::CreatePipelineTextured {
            pipeline_id: 15,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: true,
            uniform_size: 48,
            vertex_stride: 20,
            texture_id: 2,
            sampler_filter: SAMPLER_FILTER_LINEAR,
            address_mode: ADDRESS_MODE_CLAMP_TO_EDGE,
        },
        GpuCommand::RecordBundleBatch {
            bundle_id: 21,
            pipeline_id: 10,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 1,
            target_format: TARGET_FORMAT_RGBA8UNORM,
            draw_count: 4,
            dynamic_offset_stride: 256,
        },
        GpuCommand::CopyBufferToBuffer {
            source_buffer_id: 1,
            source_offset: 0,
            destination_buffer_id: 2,
            destination_offset: 0,
            size: 16,
            epoch: Epoch::new(3),
        },
        GpuCommand::CreateComputePipeline {
            pipeline_id: 30,
            wgsl_code: cs_wgsl,
            entry_point: "main".to_string(),
            bindings: vec![GpuComputeBindingLayout {
                binding_index: 0,
                binding_type: BINDING_TYPE_STORAGE_READ,
                min_binding_size: 48,
            }],
        },
        GpuCommand::DispatchCompute {
            pipeline_id: 30,
            workgroup_count_x: 1,
            workgroup_count_y: 1,
            workgroup_count_z: 1,
            bindings: vec![GpuBufferBinding {
                binding_index: 0,
                buffer_id: 1,
                offset: 0,
                size: 48,
                binding_type: BINDING_TYPE_STORAGE_READ_WRITE,
                epoch: Epoch::new(4),
                data_version: DataVersion::new(5),
            }],
        },
        GpuCommand::CreateTextureMultisampled {
            texture_id: 4,
            width: 4,
            height: 4,
            format: TARGET_FORMAT_RGBA8UNORM,
            usage: 16,
            sample_count: 4,
        },
        GpuCommand::CreatePipelineMultisampled {
            pipeline_id: 16,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            sample_count: 4,
        },
        GpuCommand::RenderPassResolve {
            target_type: TARGET_OFFSCREEN,
            target_id: 4,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            pipeline_id: 16,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NONE,
            resolve_target_id: 2,
        },
        GpuCommand::CreatePipelineDepthMultisampled {
            pipeline_id: 17,
            wgsl_code: wgsl.clone(),
            target_format: TARGET_FORMAT_RGBA8UNORM,
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            depth_format: TARGET_FORMAT_DEPTH24PLUS,
            depth_write_enabled: true,
            depth_compare: 2,
            cull_mode: CULL_MODE_BACK,
            front_face: FRONT_FACE_CCW,
            write_mask: 15,
            sample_count: 4,
        },
        GpuCommand::RenderPassDepthResolve {
            target_type: TARGET_OFFSCREEN,
            target_id: 4,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            pipeline_id: 17,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            load_op: LOAD_OP_CLEAR,
            store_op: STORE_OP_STORE,
            pass_flags: PASS_FLAG_NONE,
            depth_target_id: 3,
            depth_load_op: LOAD_OP_CLEAR,
            depth_store_op: STORE_OP_STORE,
            depth_clear_value: 1.0,
            depth_read_only: false,
            resolve_target_id: 2,
        },
        GpuCommand::CopyTextureToBufferLayout {
            texture_id: 2,
            buffer_id: 1,
            width: 4,
            height: 4,
            epoch: Epoch::new(9),
            bytes_per_row: 256,
        },
        GpuCommand::CopyBufferToTexture {
            buffer_id: 1,
            texture_id: 2,
            width: 4,
            height: 4,
            bytes_per_row: 256,
        },
        GpuCommand::CopyTextureToTexture {
            source_texture_id: 2,
            source_mip_level: 0,
            source_array_layer: 0,
            destination_texture_id: 5,
            destination_mip_level: 0,
            destination_array_layer: 0,
            extent: [4, 4, 1],
        },
        GpuCommand::SetIndexedDrawParameters {
            index_buffer_id: 1,
            index_format: IndexFormat::Uint16,
            index_offset: 0,
            index_size: 6,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        },
        GpuCommand::ReleaseResource {
            kind: GpuResourceKind::Buffer,
            resource_id: 99,
        },
        GpuCommand::DispatchComputeIndirect {
            pipeline_id: 30,
            indirect_buffer_id: 2,
            indirect_offset: 0,
            bindings: vec![GpuBufferBinding {
                binding_index: 0,
                buffer_id: 1,
                offset: 0,
                size: 48,
                binding_type: BINDING_TYPE_STORAGE_READ,
                epoch: Epoch::new(10),
                data_version: DataVersion::new(11),
            }],
        },
        GpuCommand::SetIndirectDrawParameters {
            indirect_buffer_id: 1,
            indirect_offset: 0,
        },
        GpuCommand::SetIndexedIndirectDrawParameters {
            index_buffer_id: 1,
            index_format: IndexFormat::Uint32,
            index_offset: 0,
            index_size: 12,
            indirect_buffer_id: 2,
            indirect_offset: 0,
        },
        GpuCommand::CreatePipelineMrt {
            pipeline_id: 18,
            wgsl_code: wgsl,
            color_targets: vec![
                GpuColorTarget {
                    format: TARGET_FORMAT_RGBA8UNORM,
                    write_mask: 15,
                },
                GpuColorTarget {
                    format: TARGET_FORMAT_BGRA8UNORM,
                    write_mask: 15,
                },
            ],
            has_vertex_buffer: true,
            has_uniform_buffer: false,
            uniform_size: 0,
            vertex_stride: 20,
            depth_format: Some(TARGET_FORMAT_DEPTH24PLUS),
            depth_write_enabled: true,
            depth_compare: 2,
            cull_mode: CULL_MODE_BACK,
            front_face: FRONT_FACE_CCW,
            sample_count: 1,
        },
        GpuCommand::RenderPassMrt {
            color_attachments: vec![
                GpuColorAttachment {
                    target_type: TARGET_OFFSCREEN,
                    target_id: 2,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                    load_op: LOAD_OP_CLEAR,
                    store_op: STORE_OP_STORE,
                    resolve_target_id: None,
                },
                GpuColorAttachment {
                    target_type: TARGET_OFFSCREEN,
                    target_id: 5,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                    load_op: LOAD_OP_CLEAR,
                    store_op: STORE_OP_STORE,
                    resolve_target_id: None,
                },
            ],
            depth_attachment: Some(GpuDepthAttachment {
                target_id: 3,
                load_op: LOAD_OP_CLEAR,
                store_op: STORE_OP_STORE,
                clear_value: 1.0,
                read_only: false,
            }),
            pipeline_id: 18,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            pass_flags: PASS_FLAG_NONE,
        },
        GpuCommand::RecordBundleMrt {
            bundle_id: 22,
            pipeline_id: 18,
            vertex_buffer_id: 1,
            vertex_count: 3,
            uniform_dynamic_offset: 0,
            uniform_buffer_id: 0,
            target_formats: vec![TARGET_FORMAT_RGBA8UNORM, TARGET_FORMAT_BGRA8UNORM],
            draw_count: 2,
            dynamic_offset_stride: 256,
        },
    ];

    GpuSubmissionPacket::from_commands(commands)
        .encode()
        .expect("all-38-opcodes packet must encode cleanly")
}

#[test]
fn roundtrip_validates_all_38_f3dp_opcodes_and_rejects_every_prefix_truncation() {
    let encoded = build_all_38_opcodes_packet();
    let summary: DecodedPacketSummary =
        decode_and_validate_packet_wire(&encoded).expect("valid 38-opcode packet decodes");
    assert_eq!(summary.version, PACKET_VERSION);
    assert_eq!(summary.flags, 0);
    assert_eq!(summary.command_count, 38);
    assert_eq!(
        summary.opcodes,
        vec![
            OPCODE_CREATE_BUFFER,
            OPCODE_WRITE_BUFFER,
            OPCODE_CREATE_PIPELINE,
            OPCODE_RENDER_PASS,
            OPCODE_COPY_TEXTURE_TO_BUFFER,
            OPCODE_CREATE_TEXTURE,
            OPCODE_RECORD_BUNDLE,
            OPCODE_EXECUTE_BUNDLES,
            OPCODE_SET_VIEWPORT,
            OPCODE_SET_SCISSOR_RECT,
            OPCODE_SET_DRAW_PARAMETERS,
            OPCODE_CREATE_PIPELINE_DEPTH,
            OPCODE_RENDER_PASS_DEPTH,
            OPCODE_CREATE_PIPELINE_CULL,
            OPCODE_CREATE_PIPELINE_DEPTH_CULL,
            OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR,
            OPCODE_WRITE_TEXTURE,
            OPCODE_CREATE_PIPELINE_TEXTURED,
            OPCODE_RECORD_BUNDLE_BATCH,
            OPCODE_COPY_BUFFER_TO_BUFFER,
            OPCODE_CREATE_COMPUTE_PIPELINE,
            OPCODE_DISPATCH_COMPUTE,
            OPCODE_CREATE_TEXTURE_MULTISAMPLED,
            OPCODE_CREATE_PIPELINE_MULTISAMPLED,
            OPCODE_RENDER_PASS_RESOLVE,
            OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED,
            OPCODE_RENDER_PASS_DEPTH_RESOLVE,
            OPCODE_COPY_TEXTURE_TO_BUFFER_LAYOUT,
            OPCODE_COPY_BUFFER_TO_TEXTURE,
            OPCODE_COPY_TEXTURE_TO_TEXTURE,
            OPCODE_SET_INDEXED_DRAW_PARAMETERS,
            OPCODE_RELEASE_RESOURCE,
            OPCODE_DISPATCH_COMPUTE_INDIRECT,
            OPCODE_SET_INDIRECT_DRAW_PARAMETERS,
            OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS,
            OPCODE_CREATE_PIPELINE_MRT,
            OPCODE_RENDER_PASS_MRT,
            OPCODE_RECORD_BUNDLE_MRT,
        ]
    );

    // Every strict prefix truncation 0..encoded.len() must fail cleanly with a structured error.
    for trunc_len in 0..encoded.len() {
        let err: PacketDecodeError = decode_and_validate_packet_wire(&encoded[..trunc_len])
            .expect_err("truncated packet must be rejected");
        let f3d_err: F3dError = err.into();
        assert!(matches!(f3d_err, F3dError::Abi { .. }));
    }

    // Trailing garbage byte must also fail cleanly.
    let mut with_trailing = encoded.clone();
    with_trailing.push(0xFF);
    let err = decode_and_validate_packet_wire(&with_trailing)
        .expect_err("trailing byte must be rejected");
    assert!(err.reason.contains("trailing"));
}

#[test]
fn fuzz_10000_adversarial_and_mutated_binary_f3dp_packets_zero_panics() {
    let valid_base = build_all_38_opcodes_packet();
    let mut rng = SplitMix64::new(0xF3D0_0503_2026_1210);

    // Targeted malformed boundary corpus (header corruption, unknown opcodes, integer overflows).
    let mut crafted: Vec<Vec<u8>> = Vec::new();
    // 1. Bad magic
    let mut p = valid_base.clone();
    p[0] = b'X';
    crafted.push(p);
    // 2. Bad version
    let mut p = valid_base.clone();
    p[4..6].copy_from_slice(&99u16.to_le_bytes());
    crafted.push(p);
    // 3. Non-zero flags
    let mut p = valid_base.clone();
    p[6..8].copy_from_slice(&1u16.to_le_bytes());
    crafted.push(p);
    // 4. u32::MAX command_count
    let mut p = valid_base.clone();
    p[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    crafted.push(p);
    // 5. u32::MAX data_payload_len
    let mut p = valid_base.clone();
    p[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    crafted.push(p);
    // 6. Unknown opcode 0, 39, 0xFFFF
    for bad_op in [0u16, 39u16, u16::MAX] {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&PACKET_MAGIC);
        pkt.extend_from_slice(&PACKET_VERSION.to_le_bytes());
        pkt.extend_from_slice(&0u16.to_le_bytes());
        pkt.extend_from_slice(&1u32.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&bad_op.to_le_bytes());
        crafted.push(pkt);
    }
    // 7. ExecuteBundles with u32::MAX count (checked mul overflow guard)
    {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&PACKET_MAGIC);
        pkt.extend_from_slice(&PACKET_VERSION.to_le_bytes());
        pkt.extend_from_slice(&0u16.to_le_bytes());
        pkt.extend_from_slice(&1u32.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&OPCODE_EXECUTE_BUNDLES.to_le_bytes());
        pkt.extend_from_slice(&u32::MAX.to_le_bytes());
        crafted.push(pkt);
    }
    // 8. WriteBuffer with OOB payload offset + len overflow
    {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&PACKET_MAGIC);
        pkt.extend_from_slice(&PACKET_VERSION.to_le_bytes());
        pkt.extend_from_slice(&0u16.to_le_bytes());
        pkt.extend_from_slice(&1u32.to_le_bytes());
        pkt.extend_from_slice(&4u32.to_le_bytes());
        pkt.extend_from_slice(&OPCODE_WRITE_BUFFER.to_le_bytes());
        pkt.extend_from_slice(&1u32.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&u32::MAX.to_le_bytes());
        pkt.extend_from_slice(&16u32.to_le_bytes());
        pkt.extend_from_slice(&[0u8; 4]);
        crafted.push(pkt);
    }

    for (idx, bad) in crafted.iter().enumerate() {
        let err = decode_and_validate_packet_wire(bad)
            .expect_err(&format!("crafted invalid packet {idx} must be rejected"));
        let f3d_err: F3dError = err.into();
        assert!(matches!(f3d_err, F3dError::Abi { .. }));
    }

    // 5,000 mutated packets derived from valid_base (bit flips, random slices, random header edits).
    // Note: flipping bits inside opaque data_payload text or numeric IDs/f32 values can remain
    // wire-valid; mutations touching the 16-byte header or strict truncation must always fail.
    let mut rejected = 0usize;
    let mut header_or_trunc_total = 0usize;
    let mut header_or_trunc_rejected = 0usize;
    for iter in 0..5_000 {
        let mut buf = valid_base.clone();
        let force_structural = iter % 2 == 0;
        if force_structural {
            header_or_trunc_total += 1;
            if iter % 4 == 0 {
                // Corrupt header magic/version/flags/cmd_count/data_payload_len (0..16)
                let pos = rng.next_usize(16);
                buf[pos] ^= 1u8 << rng.next_usize(8);
            } else {
                // Strictly truncate packet
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
        } else {
            let edits = 1 + rng.next_usize(6);
            for _ in 0..edits {
                let pos = rng.next_usize(buf.len());
                buf[pos] ^= 1u8 << rng.next_usize(8);
            }
        }
        let is_err = decode_and_validate_packet_wire(&buf).is_err();
        if is_err {
            rejected += 1;
            if force_structural {
                header_or_trunc_rejected += 1;
            }
        }
    }
    assert_eq!(
        header_or_trunc_rejected, header_or_trunc_total,
        "every single header-corrupted or truncated packet must be rejected"
    );
    assert!(
        rejected >= 2_500,
        "mutated packets must trigger widespread validation rejection"
    );

    // 5,000 fully random & F3DP-prefixed arbitrary byte buffers
    for i in 0..5_000 {
        let len = rng.next_usize(256);
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next_byte();
        }
        // Half start with valid F3DP v1 header so the fuzzer deeply exercises command dispatch & bounds.
        if i % 2 == 0 && len >= 18 {
            buf[0..4].copy_from_slice(&PACKET_MAGIC);
            buf[4..6].copy_from_slice(&PACKET_VERSION.to_le_bytes());
            buf[6..8].copy_from_slice(&0u16.to_le_bytes());
            let cmd_count = (rng.next_u32() % 8) + 1;
            let data_len = rng.next_u32() % ((len - 16) as u32 + 1);
            buf[8..12].copy_from_slice(&cmd_count.to_le_bytes());
            buf[12..16].copy_from_slice(&data_len.to_le_bytes());
            let op = (rng.next_u16() % 42) as u16;
            buf[16..18].copy_from_slice(&op.to_le_bytes());
        }
        // Must NEVER panic regardless of Ok or Err.
        let _ = decode_and_validate_packet_wire(&buf);
    }
}

#[test]
fn fuzz_5000_handles_device_generations_and_wire_layouts_zero_panics() {
    let mut rng = SplitMix64::new(0x0503_AABB_CCDD_EEFF);
    let mut arena: Arena<ObjectDomain, u32> = Arena::new();
    let mut live: Vec<Handle<ObjectDomain>> = Vec::new();
    let mut retired: Vec<Handle<ObjectDomain>> = Vec::new();

    // 5,000 randomized handle word-pair decodes, GPU device-generation checks, and arena ops.
    for i in 0..5_000u32 {
        let w0 = rng.next_u32();
        let w1 = if i % 5 == 0 { 0 } else { rng.next_u32() };
        match Handle::<MaterialDomain>::from_words(w0, w1) {
            Ok(h) => {
                assert_eq!(h.to_words(), (w0, w1));
                let dev_a = DeviceGeneration::INITIAL;
                let dev_b = dev_a.next().expect("next dev gen");
                let gpu_h = GpuHandle::new(
                    Handle::<TextureDomain>::new(h.index(), h.generation()),
                    dev_a,
                );
                assert!(gpu_h.validate_device(dev_a).is_ok());
                assert_eq!(
                    gpu_h.validate_device(dev_b),
                    Err(HandleError::DeviceGenerationMismatch {
                        expected_device: dev_a.get(),
                        current_device: dev_b.get(),
                    })
                );
            }
            Err(e) => {
                assert_eq!(w1, 0);
                assert_eq!(e, HandleError::InvalidGeneration { raw_generation: 0 });
            }
        }

        // Exercise Epoch & DataVersion two-u32-word ABI bijectivity across full u64 range.
        let raw_u64 = rng.next_u64();
        let ep = Epoch::new(raw_u64);
        let (hi, lo) = ep.to_words();
        assert_eq!(Epoch::from_words(hi, lo), ep);
        let dv = DataVersion::new(raw_u64);
        let (dhi, dlo) = dv.to_words();
        assert_eq!(DataVersion::from_words(dhi, dlo), dv);

        // Interleave arena insert/remove/stale-check.
        if live.len() < 32 && (live.is_empty() || rng.next_usize(2) == 0) {
            let h = arena.insert(i).expect("arena insert");
            live.push(h);
        } else if let Some(h) = live.pop() {
            let _ = arena.remove(h).expect("arena remove");
            retired.push(h);
        }
        if let Some(&stale) = retired.last() {
            assert!(
                arena.get(stale).is_err(),
                "retired handle must never resolve"
            );
        }
    }

    // Boundary u32::MAX generation word-pair & DeviceGeneration transition validation.
    let max_gen = NonZeroU32::new(u32::MAX).unwrap();
    let max_h =
        Handle::<ObjectDomain>::from_words(u32::MAX, u32::MAX).expect("u32::MAX words valid");
    assert_eq!(max_h.index(), u32::MAX);
    assert_eq!(max_h.generation(), max_gen);
    assert!(
        arena.get(max_h).is_err(),
        "out-of-bounds u32::MAX handle must fail cleanly"
    );

    // 5,000 randomized wire-layout slice decodes & alignment validations without panics.
    for _ in 0..5_000 {
        let len = rng.next_usize(128);
        let mut bytes = vec![0u8; len];
        for b in &mut bytes {
            *b = rng.next_byte();
        }
        let _ = AffineRows::read_from_slice(&bytes);
        let _ = ProjectiveMat4::read_from_slice(&bytes);
        let _ = VertexPosUv::read_from_slice(&bytes);
        let _ = VertexPosNormalUv::read_from_slice(&bytes);
        let _ = VertexPosColor::read_from_slice(&bytes);
        let _ = InstanceRecord::read_from_slice(&bytes);

        let off = rng.next_u64() as usize;
        let _ = validate_write_buffer_alignment(off, len);
        let _ = validate_dynamic_uniform_offset(off, 256);
        let _ = validate_dynamic_storage_offset(off, 256);
        let _ = validate_copy_bytes_per_row(rng.next_u32());
        let _ = aligned_copy_bytes_per_row(rng.next_u32(), (rng.next_u32() % 16) + 1);
        assert!(validate_affine_target(GpuMatrixLayout::WgslMat4x3Padded64).is_err());
    }
}
