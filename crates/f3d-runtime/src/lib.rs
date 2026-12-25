//! Browser execution through the upstream Asupersync runtime.
//!
//! The `browser` feature exposes device preparation and foundation probes on wasm32.
//! The runtime, task ownership, polling, and wakeup scheduling belong to Asupersync.
#![forbid(unsafe_code)]

pub use asupersync::runtime::{BrowserHostServices, RuntimeBuilder};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
std::thread_local! {
    static BROWSER_RUNTIME: std::cell::OnceCell<asupersync::runtime::Runtime> = const { std::cell::OnceCell::new() };
}

// All renderers in one application instance share the nonreentrant host pump.
// Never hold a mutable slot borrow across host callbacks or task admission.
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
fn browser_handle() -> Result<asupersync::runtime::RuntimeHandle, wasm_bindgen::JsValue> {
    // A missing queueMicrotask would strand the first wake, including abort.
    if !js_sys::Reflect::get(&js_sys::global(), &"queueMicrotask".into())?.is_function() {
        return Err(
            js_sys::Error::new("unsupported-host: missing capability queueMicrotask").into(),
        );
    }
    BROWSER_RUNTIME.with(|slot| {
        if let Some(runtime) = slot.get() {
            return Ok(runtime.handle());
        }
        let host = std::sync::Arc::new(BrowserHostServices::with_burst_limit(4));
        let runtime = RuntimeBuilder::new()
            .worker_threads(1)
            .browser_host_services(host)
            .build()
            .map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))?;
        Ok(slot.get_or_init(|| runtime).handle())
    })
}

pub mod burst;
pub mod deformation;
pub mod deformation_batch;
pub mod frame;
pub mod gpu_host;
pub mod hierarchy;
pub mod marching_cubes;
pub mod mesh;
pub mod publication;
pub mod regions;
pub mod scene_bridge;
pub mod simd_compose;
pub mod skeleton;
pub mod transform_batch;
pub mod uniform_bridge;

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
pub use marching_cubes::f3d_marching_cubes_field;
pub use marching_cubes::{MarchingCubesError, marching_cubes_field};
pub use transform_batch::{
    TransformBatchError, update_transform_batch, update_transform_batch_owned,
};
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
pub use transform_batch::{f3d_update_automatic_transforms, f3d_update_transform_batch};
pub use uniform_bridge::UniformPageBridge;
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
pub use uniform_bridge::WasmUniformPageAllocator;

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use regions::f3d_run_region_starvation_probe;
pub use regions::{
    AssetPrepRegion, BoundedTurnScheduler, PolicyViolation, PriorityLevel, PriorityPolicy,
    PublicationToken, RegionError, RegionKind, SceneRegion, SessionRegion, ShaderPrepRegion,
    StarvationProbeSummary, TurnMetric, WorkChunk, WorkerJobRegion, run_starvation_stress,
};
pub use scene_bridge::SceneCoreBridge;
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
pub use scene_bridge::WasmSceneCoreBridge;

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use deformation_batch::f3d_deform_position_batch;
pub use deformation_batch::{DeformationBatch, deform_position_batch};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use hierarchy::WasmTransformHierarchy;
pub use hierarchy::{HierarchyError, HierarchySolveStats, TransformHierarchy};
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use marching_cubes::WasmMarchingCubes;
pub use marching_cubes::{
    AttributeDirtyFlags, DEFAULT_ISOLATION, DEFAULT_MAX_POLY_COUNT, DrawRange, MarchingCubesKernel,
    MarchingCubesUpdateReport, MarchingCubesUploadFrame, MarchingCubesUploadPlanner,
    MarchingCubesUploadPolicy,
};
pub use skeleton::{
    HierarchyGeometry, HierarchySkinning, SkeletonError, batch_skeleton_palette_f32,
    build_hierarchy_mesh_submission, deform_hierarchy_geometry, skeleton_palette_from_hierarchy,
};
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
pub use skeleton::{f3d_batch_skeleton_palette, f3d_batch_skeleton_palette_into};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
mod probe;
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use gpu_host::{
    f3d_advance_resource_generation, f3d_borrow_enter, f3d_borrow_exit,
    f3d_borrow_growth_generation, f3d_bridge_callback_storage_upload_frame,
    f3d_bridge_chatty_draw_loop, f3d_build_affine_rows_transform_packet,
    f3d_build_bundle_direct_draw_packet, f3d_build_draw_parameters_packet,
    f3d_build_first_frame_packet, f3d_build_nested_canvas_pass_packet,
    f3d_build_nested_pass_packet, f3d_build_nested_viewport_scissor_packet,
    f3d_build_overlapping_depth_packet, f3d_build_red_a_blue_b_packet,
    f3d_build_textured_affine_triangle_packet, f3d_check_resource_handle, f3d_try_grow_memory,
    f3d_try_publish_readback, f3d_validate_affine_rows, gpu_bridge_advance_resource_generation,
    gpu_bridge_borrow_enter, gpu_bridge_borrow_exit, gpu_bridge_borrow_growth_generation,
    gpu_bridge_build_affine_rows_transform_packet, gpu_bridge_build_bundle_direct_draw_packet,
    gpu_bridge_build_draw_parameters_packet, gpu_bridge_build_nested_canvas_pass_packet,
    gpu_bridge_build_nested_pass_packet, gpu_bridge_build_nested_viewport_scissor_packet,
    gpu_bridge_build_overlapping_depth_packet, gpu_bridge_build_red_blue_packet,
    gpu_bridge_build_textured_affine_triangle_packet, gpu_bridge_build_triangle_packet,
    gpu_bridge_check_resource_handle, gpu_bridge_try_grow_memory, gpu_bridge_try_publish_readback,
    gpu_bridge_validate_affine_rows,
};
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use probe::{burst_max_polls_per_turn, burst_polls, pump_turns, reenter_probe, start_probes};
pub use simd_compose::{
    ComposeMode, SimdComposeError, batch_compose_f64_scalar, batch_compose_f64_simd,
    f3d_batch_compose_scalar, f3d_batch_compose_simd,
};

pub use gpu_host::{
    AFFINE_ROWS_STORAGE_BUFFER_ID, AFFINE_ROWS_STORAGE_DST_SLOT_0, AFFINE_ROWS_STORAGE_DST_SLOT_1,
    AFFINE_ROWS_STORAGE_SRC_BUFFER_ID, BINDING_TYPE_STORAGE_READ, BINDING_TYPE_STORAGE_READ_WRITE,
    BINDING_TYPE_UNIFORM, BUFFER_USAGE_INDIRECT, BUFFER_USAGE_STORAGE, COMPUTE_AFFINE_BUFFER_ID,
    COMPUTE_INPUT_POINTS_BUFFER_ID, COMPUTE_OUTPUT_POINTS_BUFFER_ID, COMPUTE_PIPELINE_ID,
    COMPUTE_READBACK_BUFFER_ID, CULL_MODE_BACK, CULL_MODE_FRONT, CULL_MODE_NONE,
    DecodedPacketSummary, FRONT_FACE_CCW, FRONT_FACE_CW, GpuBufferBinding, GpuComputeBindingLayout,
    OPCODE_COPY_BUFFER_TO_BUFFER, OPCODE_CREATE_COMPUTE_PIPELINE, OPCODE_CREATE_PIPELINE_CULL,
    OPCODE_CREATE_PIPELINE_DEPTH_CULL, OPCODE_CREATE_PIPELINE_DEPTH_CULL_COLOR,
    OPCODE_CREATE_PIPELINE_DEPTH_MULTISAMPLED, OPCODE_CREATE_PIPELINE_MULTISAMPLED,
    OPCODE_CREATE_TEXTURE_MULTISAMPLED, OPCODE_DISPATCH_COMPUTE, OPCODE_DISPATCH_COMPUTE_INDIRECT,
    OPCODE_RENDER_PASS_DEPTH_RESOLVE, OPCODE_RENDER_PASS_RESOLVE,
    OPCODE_SET_INDEXED_INDIRECT_DRAW_PARAMETERS, OPCODE_SET_INDIRECT_DRAW_PARAMETERS,
    PacketDecodeError, StorageUploadCallbackOp, borrow_scope_bytes_view, borrowed_frame_packet_len,
    borrowed_frame_packet_ptr, build_affine_rows_batch_frame_packet_borrowed,
    build_affine_rows_batch_frame_submission, build_affine_rows_batch_submission,
    build_affine_rows_compute_submission, build_affine_rows_layout_counterexample_submission,
    build_affine_rows_storage_upload_callback_ops,
    build_affine_rows_storage_upload_frame_submission,
    build_affine_rows_storage_upload_init_submission, build_buffer_copy_submission,
    build_bundle_then_direct_warm_cache_submission, build_multisample_submission,
    build_render_then_copy_submission, build_two_dispatch_affine_compute_submission,
    clear_borrowed_frame_packet, decode_and_validate_packet_wire, f3d_borrowed_frame_packet_len,
    f3d_borrowed_frame_packet_ptr, f3d_build_affine_rows_batch_frame_packet,
    f3d_build_affine_rows_batch_frame_packet_borrowed, f3d_build_affine_rows_batch_init_packet,
    f3d_build_affine_rows_batch_packet, f3d_build_affine_rows_bundle_packet,
    f3d_build_affine_rows_compute_packet, f3d_build_affine_rows_layout_counterexample_packet,
    f3d_build_affine_rows_storage_upload_frame_packet,
    f3d_build_affine_rows_storage_upload_init_packet, f3d_build_buffer_copy_packet,
    f3d_build_bundle_direct_warm_cache_packet, f3d_build_multisample_packet,
    f3d_build_render_then_copy_packet, f3d_build_two_dispatch_affine_compute_packet,
    f3d_pack_affine_rows_bytes, f3d_pack_affine_rows_storage_bytes,
    map_storage_upload_submission_to_callback_ops, pack_affine_rows_storage_bytes,
    pack_affine_rows_uniform_bytes, with_global_borrowed_frame_packet_ref,
};

pub use mesh::{
    DynamicMeshInput, MESH_CANVAS_PIPELINE_ID, MESH_CANVAS_TARGET_ID, MESH_CLEAR_COLOR,
    MESH_DEPTH_TEXTURE_ID, MESH_PIPELINE_ID, MESH_READBACK_BUFFER_ID, MESH_TARGET_TEXTURE_ID,
    MESH_UNIFORM_BUFFER_ID, MESH_VERTEX_BUFFER_ID, MeshDepthOptions, MeshPacketError,
    build_mesh_batch_cull_depth_color_packet_impl, build_mesh_batch_cull_depth_packet_impl,
    build_mesh_batch_vertex_color_clear_packet_impl, build_mesh_batch_vertex_color_packet_impl,
    build_mesh_canvas_depth_submission, build_mesh_canvas_submission, build_mesh_depth_submission,
    build_mesh_submission, build_multi_mesh_canvas_depth_submission,
    build_multi_mesh_canvas_submission, build_multi_mesh_depth_submission,
    build_multi_mesh_submission, build_scene_clear_packet_impl, build_scene_clear_submission,
    f3d_build_canvas_mesh_depth_packet, f3d_build_canvas_mesh_packet,
    f3d_build_mesh_batch_cull_depth_color_packet, f3d_build_mesh_batch_cull_depth_packet,
    f3d_build_mesh_batch_cull_packet, f3d_build_mesh_batch_packet,
    f3d_build_mesh_batch_vertex_color_clear_packet, f3d_build_mesh_batch_vertex_color_packet,
    f3d_build_mesh_depth_packet, f3d_build_mesh_packet, f3d_build_scene_clear_packet,
    generate_mesh_wgsl, gpu_bridge_build_canvas_mesh_depth_packet,
    gpu_bridge_build_canvas_mesh_packet, gpu_bridge_build_mesh_depth_packet,
    gpu_bridge_build_mesh_packet,
};

pub use deformation::f3d_build_deformed_mesh_packet;
pub use deformation::{
    DeformedGeometry, DeformedMeshError, GeometryDeformation, MorphTargets,
    build_deformed_mesh_packet, build_deformed_mesh_submission, deform_geometry,
};

/// Optional runtime GLSL -> validated WGSL entry point (Bead `7k8.5`, OFF by default).
#[cfg(all(
    feature = "browser-app",
    feature = "runtime-shader-naga",
    target_arch = "wasm32"
))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn f3d_translate_glsl_to_wgsl(
    source: &str,
    stage: &str,
) -> Result<String, wasm_bindgen::JsValue> {
    let parsed_stage = match stage {
        "vertex" => f3d_shader::ShaderStage::Vertex,
        "fragment" => f3d_shader::ShaderStage::Fragment,
        "compute" => f3d_shader::ShaderStage::Compute,
        other => {
            return Err(wasm_bindgen::JsValue::from_str(&format!(
                "invalid shader stage '{other}' (expected vertex|fragment|compute)"
            )));
        }
    };
    f3d_shader::translate_glsl_to_wgsl(source, parsed_stage)
        .map(|out| out.wgsl)
        .map_err(|err| wasm_bindgen::JsValue::from_str(&err.to_string()))
}
