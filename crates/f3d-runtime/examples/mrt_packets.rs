// Emit real Rust packets consumed by tests/e2e/bridge/mrt.mjs.
// cargo run -p f3d-runtime --example mrt_packets -- /path/to/packets
use f3d_core::ownership::Epoch;
use f3d_runtime::gpu_host::*;
use std::{error::Error, path::PathBuf};

const SHADER: &str = r#"
struct Settings { color: vec4f, region: vec4f };
@group(0) @binding(0) var<uniform> settings: Settings;
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], settings.region.z, 1);
}
struct Outputs { @location(0) first: vec4f, @location(1) second: vec4f };
@fragment fn fs_main(@builtin(position) p: vec4f) -> Outputs {
  if (p.x < settings.region.x || p.x >= settings.region.y || (u32(p.y) / 2u) % 2u == 1u) { discard; }
  return Outputs(settings.color, vec4f(settings.color.g, settings.color.b, 1.0 - settings.color.r, 1.0));
}
"#;

fn packet(samples: u32, with_depth: bool) -> Result<Vec<u8>, PacketEncodeError> {
    let mut packet = GpuSubmissionPacket::new();
    for (texture_id, format) in [
        (10, TARGET_FORMAT_RGBA8UNORM),
        (20, TARGET_FORMAT_BGRA8UNORM),
    ] {
        packet.push(GpuCommand::CreateTextureMultisampled {
            texture_id,
            width: 32,
            height: 16,
            format,
            sample_count: samples,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT
                | if samples == 1 {
                    TEXTURE_USAGE_COPY_SRC
                } else {
                    0
                },
        });
        if samples == 4 {
            packet.push(GpuCommand::CreateTexture {
                texture_id: texture_id + 1,
                width: 32,
                height: 16,
                format,
                usage: TEXTURE_USAGE_RENDER_ATTACHMENT | TEXTURE_USAGE_COPY_SRC,
            });
        }
    }
    if with_depth {
        packet.push(GpuCommand::CreateTextureMultisampled {
            texture_id: 99,
            width: 32,
            height: 16,
            format: TARGET_FORMAT_DEPTH32FLOAT,
            usage: TEXTURE_USAGE_RENDER_ATTACHMENT,
            sample_count: samples,
        });
    }
    packet.push(GpuCommand::CreateBuffer {
        buffer_id: 1,
        size: 1024,
        usage: BUFFER_USAGE_UNIFORM | BUFFER_USAGE_COPY_DST,
    });
    let mut uniforms = vec![0u8; 1024];
    for (index, values) in [
        [1.0f32, 0.0, 0.0, 1.0, 0.0, 16.0, 0.75, 0.0],
        [0.0, 1.0, 0.0, 1.0, 16.0, 32.0, 0.5, 0.0],
        [0.0, 0.0, 1.0, 1.0, 8.0, 24.0, 0.25, 0.0],
        [1.0, 1.0, 0.0, 1.0, 0.0, 32.0, 0.9, 0.0],
    ]
    .into_iter()
    .enumerate()
    {
        for (word, value) in values.into_iter().enumerate() {
            let offset = index * 256 + word * 4;
            uniforms[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    packet.push(GpuCommand::WriteBuffer {
        buffer_id: 1,
        offset: 0,
        data: uniforms,
    });
    for buffer_id in 50..54 {
        packet.push(GpuCommand::CreateBuffer {
            buffer_id,
            size: 4096,
            usage: BUFFER_USAGE_MAP_READ | BUFFER_USAGE_COPY_DST,
        });
    }
    packet.push(GpuCommand::CreatePipelineMrt {
        pipeline_id: 100,
        wgsl_code: SHADER.to_string(),
        color_targets: vec![
            GpuColorTarget {
                format: 2,
                write_mask: 15,
            },
            GpuColorTarget {
                format: 1,
                write_mask: 9,
            },
        ],
        has_vertex_buffer: false,
        has_uniform_buffer: true,
        uniform_size: 32,
        vertex_stride: 0,
        depth_format: with_depth.then_some(TARGET_FORMAT_DEPTH32FLOAT),
        depth_write_enabled: with_depth,
        depth_compare: if with_depth { DEPTH_COMPARE_LESS } else { 0 },
        cull_mode: CULL_MODE_NONE,
        front_face: FRONT_FACE_CCW,
        sample_count: samples,
    });
    packet.push(GpuCommand::RecordBundleMrt {
        bundle_id: 42,
        pipeline_id: 100,
        vertex_buffer_id: 0,
        vertex_count: 3,
        uniform_dynamic_offset: 256,
        uniform_buffer_id: 1,
        target_formats: vec![2, 1],
        draw_count: 1,
        dynamic_offset_stride: 0,
    });
    let render = |stage: u32, vertices, offset, flags| GpuCommand::RenderPassMrt {
        color_attachments: vec![
            GpuColorAttachment {
                target_type: TARGET_OFFSCREEN,
                target_id: 10,
                clear_color: [0.125, 0.25, 0.5, 1.0],
                load_op: if stage == 0 {
                    LOAD_OP_CLEAR
                } else {
                    LOAD_OP_LOAD
                },
                store_op: STORE_OP_STORE,
                resolve_target_id: (samples == 4).then_some(11),
            },
            GpuColorAttachment {
                target_type: TARGET_OFFSCREEN,
                target_id: 20,
                clear_color: [0.5, 0.25, 0.125, 1.0],
                load_op: LOAD_OP_CLEAR,
                store_op: if stage == 1 && samples == 4 {
                    STORE_OP_DISCARD
                } else {
                    STORE_OP_STORE
                },
                resolve_target_id: (samples == 4).then_some(21),
            },
        ],
        depth_attachment: with_depth.then_some(GpuDepthAttachment {
            target_id: 99,
            load_op: if stage == 0 {
                LOAD_OP_CLEAR
            } else {
                LOAD_OP_LOAD
            },
            store_op: STORE_OP_STORE,
            clear_value: 1.0,
            read_only: false,
        }),
        pipeline_id: 100,
        vertex_buffer_id: 0,
        vertex_count: vertices,
        uniform_dynamic_offset: offset,
        uniform_buffer_id: 1,
        pass_flags: flags,
    };
    let readback = |stage: u32, packet: &mut GpuSubmissionPacket| {
        for (index, source) in [10, 20].into_iter().enumerate() {
            packet.push(GpuCommand::CopyTextureToBuffer {
                texture_id: source + u32::from(samples == 4),
                buffer_id: 50 + stage * 2 + index as u32,
                width: 32,
                height: 16,
                epoch: Epoch::ZERO,
            });
        }
    };
    packet.push(render(0, 0, 0, PASS_FLAG_NEW_PASS));
    packet.push(GpuCommand::SetScissorRect {
        x: 0,
        y: 0,
        width: 32,
        height: 8,
    });
    packet.push(render(0, 3, 0, PASS_FLAG_NONE));
    packet.push(GpuCommand::SetScissorRect {
        x: 0,
        y: 0,
        width: 32,
        height: 16,
    });
    packet.push(GpuCommand::ExecuteBundles {
        bundle_ids: vec![42],
    });
    packet.push(render(0, 3, 0, PASS_FLAG_NONE));
    readback(0, &mut packet);
    packet.push(render(1, 0, 0, PASS_FLAG_NEW_PASS));
    packet.push(GpuCommand::SetScissorRect {
        x: 8,
        y: 4,
        width: 16,
        height: 8,
    });
    packet.push(render(1, 3, 512, PASS_FLAG_NONE));
    packet.push(render(1, 3, 768, PASS_FLAG_NONE));
    readback(1, &mut packet);
    packet.encode()
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("Expected output directory")?,
    );
    std::fs::create_dir_all(&directory)?;
    for samples in [1, 4] {
        for with_depth in [false, true] {
            let name = format!(
                "mrt-{samples}-{}.bin",
                if with_depth { "depth" } else { "color" }
            );
            let bytes = packet(samples, with_depth)
                .map_err(|error| std::io::Error::other(error.to_string()))?;
            std::fs::write(directory.join(name), bytes)?;
        }
    }
    Ok(())
}
