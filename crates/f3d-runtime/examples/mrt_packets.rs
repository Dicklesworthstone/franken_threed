// Compile real pass graphs into Rust packets consumed by tests/e2e/bridge/mrt.mjs.
// cargo run -p f3d-runtime --example mrt_packets -- /path/to/packets
use f3d_core::ownership::DataVersion;
use f3d_graph::{
    ColorAttachment, CopyCommand, DepthStencilAttachment, Draw, LoadOp, Pass, PassGraph, PassId,
    ResourceId, ResourceUse, StoreOp,
};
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
    let uniform = |offset| {
        vec![ResourceUse::buffer_uniform(
            ResourceId::new(1),
            DataVersion::INITIAL,
            Some(offset),
            Some(32),
        )]
    };
    let mut graph = PassGraph::new();
    let graph_error =
        |error: f3d_graph::GraphError| PacketEncodeError::InvalidDimensions(error.to_string());
    for stage in 0..2 {
        let pass_id = PassId::new(stage * 2 + 1);
        let mut first = ColorAttachment::new_clear(ResourceId::new(10), [0.125, 0.25, 0.5, 1.0]);
        first.load_op = if stage == 0 {
            LoadOp::Clear
        } else {
            LoadOp::Load
        };
        first.resolve_target = (samples == 4).then_some(ResourceId::new(11));
        let mut second = ColorAttachment::new_clear(ResourceId::new(20), [0.5, 0.25, 0.125, 1.0]);
        second.resolve_target = (samples == 4).then_some(ResourceId::new(21));
        second.store_op = if stage == 1 && samples == 4 {
            StoreOp::Discard
        } else {
            StoreOp::Store
        };
        let mut pass = Pass::new_render(pass_id, format!("mrt-{stage}"))
            .with_color_attachment(first)
            .with_color_attachment(second);
        if stage == 1 {
            pass.dependencies.push(PassId::new(2));
        }
        if with_depth {
            let mut depth = DepthStencilAttachment::new_depth_clear(ResourceId::new(99), 1.0);
            depth.depth_load_op = Some(if stage == 0 {
                LoadOp::Clear
            } else {
                LoadOp::Load
            });
            pass.depth_stencil_attachment = Some(depth);
        }
        if stage == 0 {
            pass.draws
                .push(Draw::new(0, 100, 3, 0, uniform(0)).with_scissor_rect([0, 0, 32, 8]));
            pass.draws
                .push(Draw::new_bundle(1, 42, 100, uniform(256)).with_scissor_rect([0, 0, 32, 16]));
            pass.draws.push(Draw::new(2, 100, 3, 0, uniform(0)));
        } else {
            pass.draws
                .push(Draw::new(0, 100, 3, 512, uniform(512)).with_scissor_rect([8, 4, 16, 8]));
            pass.draws.push(Draw::new(1, 100, 3, 768, uniform(768)));
        }
        graph.add_pass(pass).map_err(graph_error)?;
        let mut copy = Pass::new_copy(PassId::new(stage * 2 + 2), format!("readback-{stage}"))
            .with_dependency(pass_id);
        for (index, source) in [10, 20].into_iter().enumerate() {
            copy.copies.push(CopyCommand::TextureToBuffer {
                texture_id: ResourceId::new(source + u32::from(samples == 4)),
                buffer_id: ResourceId::new(50 + stage * 2 + index as u32),
                width: 32,
                height: 16,
                bytes_per_row: 256,
            });
        }
        graph.add_pass(copy).map_err(graph_error)?;
    }
    let plan = graph.compile(None).map_err(graph_error)?;
    for command in lower_plan(&plan)
        .map_err(|error| PacketEncodeError::InvalidDimensions(error.to_string()))?
    {
        packet.push(command);
    }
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
