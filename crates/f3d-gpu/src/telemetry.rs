//! Explicit cost-accounting telemetry in a dedicated F3D diagnostic namespace
//! (`F3D-07.7` / `2v8.7`, Plan §8.8, §5.7, §16.8; `AGENTS.md` Honesty Rules #4 & #8).
//!
//! ## Core Honesty & Performance Invariants
//! - **Separate namespace:** Actual new-backend GPU counters live strictly under
//!   [`F3D_TELEMETRY_NAMESPACE`] (`"f3d.telemetry.v1"`, exposed to host tools as
//!   `window.__f3d.telemetry`), NEVER conflated with Three.js's upstream
//!   `renderer.info` logical counters ([`SourceLogicalInfo`]).
//! - **Zero per-draw heap allocation:** All per-frame counters and the fixed-size
//!   [`TelemetryRing`] use inline `Copy` structs with no dynamic allocation, no
//!   per-draw JSON construction, and no per-draw statistical controller.
//! - **Honest GPU timestamp availability:** When WebGPU `timestamp-query` is
//!   absent, GPU timing stays explicitly [`GpuTimingSample::Unavailable`]; when
//!   available, quantization resolution (e.g., Chrome's 100 µs floor without
//!   developer flags) is recorded on every sample.
//! - **Removable / bounded in production:** Compile-time `telemetry` feature
//!   (enabled by default; omitted under `--no-default-features`) and runtime
//!   [`TelemetrySamplingMode`] allow compiling out or bounding overhead.
//! - Strictly `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use f3d_core::manifest::FeatureRoute;

/// Canonical diagnostic namespace separating F3D backend counters from Three.js `renderer.info`.
pub const F3D_TELEMETRY_NAMESPACE: &str = "f3d.telemetry.v1";

/// Host JS global diagnostic path used by debug/perf builds (`window.__f3d.telemetry`).
pub const F3D_HOST_TELEMETRY_GLOBAL: &str = "window.__f3d.telemetry";

/// Reason why WebGPU pass timestamp queries are unavailable on the active device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GpuTimestampUnavailableReason {
    /// Adapter/device does not expose the optional `timestamp-query` feature.
    FeatureNotEnabled,
    /// Pass was skipped or contained zero timestamp write points.
    NoPassExecuted,
    /// Instrumentation was compiled out or skipped by sampling cadence.
    NotSampled,
}

/// Device capability metadata for WebGPU timestamp queries (Plan §16.4, `07.7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpuTimestampCapability {
    /// True iff `timestamp-query` was negotiated on the active `GPUDevice`.
    pub timestamp_query_enabled: bool,
    /// Quantization step in microseconds (e.g., `Some(100)` on standard Chrome,
    /// `Some(1)` when `--disable-dawn-features=timestamp_quantization` is active,
    /// `None` when unsupported).
    pub quantization_us: Option<u32>,
    /// True only when an explicit developer flag disabled browser timestamp quantization.
    pub developer_unquantized_flag: bool,
}

impl GpuTimestampCapability {
    /// Capability preset for a device without `timestamp-query`.
    #[must_use]
    pub const fn unsupported() -> Self {
        Self {
            timestamp_query_enabled: false,
            quantization_us: None,
            developer_unquantized_flag: false,
        }
    }

    /// Capability preset for standard Chrome with 100 µs quantized timestamps.
    #[must_use]
    pub const fn chrome_quantized_100us() -> Self {
        Self {
            timestamp_query_enabled: true,
            quantization_us: Some(100),
            developer_unquantized_flag: false,
        }
    }
}

/// Measured GPU timing sample attached to a frame (or explicit unavailability).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GpuTimingSample {
    /// Measured GPU pass duration accumulated across passes in nanoseconds alongside quantization metadata.
    Measured {
        /// Cumulative GPU pass time in nanoseconds from `timestampWrites` in this frame.
        pass_duration_ns: u64,
        /// Number of passes contributing measured timestamps to this frame.
        measured_passes: u32,
        /// Quantization granularity in microseconds reported by the device capability record.
        quantization_us: Option<u32>,
    },
    /// GPU timing was not available and is NOT fabricated as `0`.
    Unavailable {
        /// Explicit reason timing is unavailable.
        reason: GpuTimestampUnavailableReason,
    },
}

/// Distinguishes runtime-measured frame counters from compile-time structural cost estimates
/// (`AGENTS.md` Honesty Rule #8, Plan §3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TelemetryMeasurementKind {
    /// Runtime counters measured on a real or synthetic executed frame.
    MeasuredRuntime,
    /// Static/structural cost estimate computed at compile/plan time (never a measured timing).
    StructuralEstimate,
}

/// Untouched upstream Three.js `renderer.info` logical surface.
///
/// Kept strictly distinct from [`F3dActualGpuCounters`] so logical application draw
/// counts are never misrepresented as actual new-backend GPU draw/dispatch work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SourceLogicalInfo {
    /// Logical draw calls reported to `renderer.info.render.calls`.
    pub logical_calls: u32,
    /// Logical triangles reported to `renderer.info.render.triangles`.
    pub logical_triangles: u64,
    /// Logical lines reported to `renderer.info.render.lines`.
    pub logical_lines: u64,
    /// Logical points reported to `renderer.info.render.points`.
    pub logical_points: u64,
    /// Resident logical geometries (`renderer.info.memory.geometries`).
    pub memory_geometries: u32,
    /// Resident logical textures (`renderer.info.memory.textures`).
    pub memory_textures: u32,
}

/// Fixed-size, zero-allocation per-frame cost counters for the F3D WebGPU backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct F3dActualGpuCounters {
    /// CPU scene/visibility/graph preparation time in nanoseconds.
    pub cpu_prep_ns: u64,
    /// JS/Wasm bridge encoding time in nanoseconds.
    pub bridge_encode_ns: u64,
    /// Number of `queue.writeBuffer` / `queue.writeTexture` upload calls.
    pub upload_calls: u32,
    /// Total bytes uploaded across all buffer/texture writes in this frame.
    pub upload_bytes: u64,
    /// Number of pipeline or bind-group binding state transitions encoded.
    pub binding_changes: u32,
    /// Number of render-bundle cache misses that triggered bundle re-recording.
    pub bundle_rebuilds: u32,
    /// Number of `executeBundles` calls issued.
    pub bundle_executions: u32,
    /// Actual GPU draw commands (`draw`, `drawIndexed`, `drawIndirect`, `drawIndexedIndirect`).
    pub actual_draw_calls: u32,
    /// Actual GPU compute dispatches (`dispatchWorkgroups`, `dispatchWorkgroupsIndirect`).
    pub actual_compute_dispatches: u32,
    /// Number of new `GPURenderPipeline` / `GPUComputePipeline` creations during this frame.
    pub pipeline_creations: u32,
    /// Peak staging ring bytes reserved during this frame.
    pub staging_bytes_peak: u64,
    /// Optional WebGPU timestamp-query measurement (stays `Unavailable` if unsupported).
    pub gpu_timing: GpuTimingSample,
}

impl Default for F3dActualGpuCounters {
    fn default() -> Self {
        Self {
            cpu_prep_ns: 0,
            bridge_encode_ns: 0,
            upload_calls: 0,
            upload_bytes: 0,
            binding_changes: 0,
            bundle_rebuilds: 0,
            bundle_executions: 0,
            actual_draw_calls: 0,
            actual_compute_dispatches: 0,
            pipeline_creations: 0,
            staging_bytes_peak: 0,
            gpu_timing: GpuTimingSample::Unavailable {
                reason: GpuTimestampUnavailableReason::NoPassExecuted,
            },
        }
    }
}

/// One complete logical-frame telemetry record stored in [`TelemetryRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FrameTelemetryEntry {
    /// Diagnostic namespace (`"f3d.telemetry.v1"`).
    pub namespace: &'static str,
    /// Monotonic logical frame index.
    pub frame_index: u64,
    /// Execution route taken for this frame.
    pub route: FeatureRoute,
    /// Runtime measurement vs static structural estimate marker.
    pub measurement_kind: TelemetryMeasurementKind,
    /// Untouched upstream `renderer.info` logical counts (never merged with `actual_gpu`).
    pub source_logical: SourceLogicalInfo,
    /// Actual new-backend WebGPU work counters.
    pub actual_gpu: F3dActualGpuCounters,
}

/// Runtime instrumentation sampling mode (allows bounded production diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TelemetrySamplingMode {
    /// Completely inactive at runtime (zero recording overhead).
    Disabled,
    /// Record every logical frame (debug/perf builds).
    EveryFrame,
    /// Record 1 out of every `stride` frames (`stride >= 1`, bounded production diagnostics).
    EveryNFrames(u64),
}

impl TelemetrySamplingMode {
    /// Returns true if `frame_index` should be recorded under this mode.
    #[inline]
    #[must_use]
    pub const fn should_record(self, frame_index: u64) -> bool {
        match self {
            Self::Disabled => false,
            Self::EveryFrame => true,
            Self::EveryNFrames(0) => false,
            Self::EveryNFrames(stride) => frame_index.is_multiple_of(stride),
        }
    }
}

/// Fixed-capacity inline ring buffer of the most recent `N` frame telemetry entries.
///
/// Performs **zero heap allocation** after construction.
#[derive(Clone, Debug)]
pub struct TelemetryRing<const N: usize> {
    mode: TelemetrySamplingMode,
    gpu_timestamp_cap: GpuTimestampCapability,
    entries: [Option<FrameTelemetryEntry>; N],
    write_cursor: usize,
    total_recorded: u64,
    active_frame: Option<FrameTelemetryEntry>,
}

impl<const N: usize> TelemetryRing<N> {
    /// Creates an empty fixed-capacity telemetry ring with zero heap allocation.
    #[must_use]
    pub const fn new(
        mode: TelemetrySamplingMode,
        gpu_timestamp_cap: GpuTimestampCapability,
    ) -> Self {
        Self {
            mode,
            gpu_timestamp_cap,
            entries: [None; N],
            write_cursor: 0,
            total_recorded: 0,
            active_frame: None,
        }
    }

    /// Returns whether telemetry collection is compiled into this build.
    #[must_use]
    pub const fn is_compiled_in() -> bool {
        cfg!(feature = "telemetry")
    }

    /// Active runtime sampling mode.
    #[must_use]
    pub const fn mode(&self) -> TelemetrySamplingMode {
        self.mode
    }

    /// Device GPU timestamp capability record.
    #[must_use]
    pub const fn gpu_timestamp_capability(&self) -> GpuTimestampCapability {
        self.gpu_timestamp_cap
    }

    /// Starts collecting counters for logical `frame_index`.
    ///
    /// When the `telemetry` feature is disabled at compile time or `mode` skips this frame,
    /// this becomes a branchless no-op.
    #[inline]
    pub fn begin_frame(&mut self, frame_index: u64, route: FeatureRoute) {
        #[cfg(feature = "telemetry")]
        {
            if !self.mode.should_record(frame_index) || N == 0 {
                self.active_frame = None;
                return;
            }
            let initial_gpu_timing = if self.gpu_timestamp_cap.timestamp_query_enabled {
                GpuTimingSample::Unavailable {
                    reason: GpuTimestampUnavailableReason::NoPassExecuted,
                }
            } else {
                GpuTimingSample::Unavailable {
                    reason: GpuTimestampUnavailableReason::FeatureNotEnabled,
                }
            };
            self.active_frame = Some(FrameTelemetryEntry {
                namespace: F3D_TELEMETRY_NAMESPACE,
                frame_index,
                route,
                measurement_kind: TelemetryMeasurementKind::MeasuredRuntime,
                source_logical: SourceLogicalInfo::default(),
                actual_gpu: F3dActualGpuCounters {
                    gpu_timing: initial_gpu_timing,
                    ..F3dActualGpuCounters::default()
                },
            });
        }
        #[cfg(not(feature = "telemetry"))]
        {
            let _ = (frame_index, route);
            self.active_frame = None;
        }
    }

    /// Records an upstream logical `renderer.info` draw event (kept strictly separate from actual GPU draws).
    #[inline]
    pub fn record_source_logical_draw(&mut self, triangles: u64) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.source_logical.logical_calls = f.source_logical.logical_calls.saturating_add(1);
            f.source_logical.logical_triangles =
                f.source_logical.logical_triangles.saturating_add(triangles);
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = triangles;
    }

    /// Records resident logical geometry and texture counts for upstream `renderer.info.memory`.
    #[inline]
    pub fn record_source_logical_memory(&mut self, geometries: u32, textures: u32) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.source_logical.memory_geometries = geometries;
            f.source_logical.memory_textures = textures;
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = (geometries, textures);
    }

    /// Records CPU preparation and JS/Wasm bridge encoding durations in nanoseconds.
    #[inline]
    pub fn record_cpu_timings(&mut self, cpu_prep_ns: u64, bridge_encode_ns: u64) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.cpu_prep_ns = f.actual_gpu.cpu_prep_ns.saturating_add(cpu_prep_ns);
            f.actual_gpu.bridge_encode_ns = f
                .actual_gpu
                .bridge_encode_ns
                .saturating_add(bridge_encode_ns);
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = (cpu_prep_ns, bridge_encode_ns);
    }

    /// Records one GPU buffer/texture upload call and its byte count.
    #[inline]
    pub fn record_upload(&mut self, bytes: u64) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.upload_calls = f.actual_gpu.upload_calls.saturating_add(1);
            f.actual_gpu.upload_bytes = f.actual_gpu.upload_bytes.saturating_add(bytes);
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = bytes;
    }

    /// Records one actual WebGPU draw command (`draw*` / `drawIndexed*` / `draw*Indirect`).
    #[inline]
    pub fn record_actual_draw(&mut self) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.actual_draw_calls = f.actual_gpu.actual_draw_calls.saturating_add(1);
        }
    }

    /// Records one actual WebGPU compute dispatch command.
    #[inline]
    pub fn record_compute_dispatch(&mut self) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.actual_compute_dispatches =
                f.actual_gpu.actual_compute_dispatches.saturating_add(1);
        }
    }

    /// Records pipeline/bind-group state transitions.
    #[inline]
    pub fn record_binding_change(&mut self, count: u32) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.binding_changes = f.actual_gpu.binding_changes.saturating_add(count);
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = count;
    }

    /// Records a render-bundle rebuild or execution.
    #[inline]
    pub fn record_bundle_activity(&mut self, rebuilt: bool, executed: bool) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            if rebuilt {
                f.actual_gpu.bundle_rebuilds = f.actual_gpu.bundle_rebuilds.saturating_add(1);
            }
            if executed {
                f.actual_gpu.bundle_executions = f.actual_gpu.bundle_executions.saturating_add(1);
            }
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = (rebuilt, executed);
    }

    /// Records a pipeline creation event.
    #[inline]
    pub fn record_pipeline_creation(&mut self) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            f.actual_gpu.pipeline_creations = f.actual_gpu.pipeline_creations.saturating_add(1);
        }
    }

    /// Updates peak staging bytes reserved during the active frame.
    #[inline]
    pub fn observe_staging_bytes(&mut self, bytes: u64) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame
            && bytes > f.actual_gpu.staging_bytes_peak
        {
            f.actual_gpu.staging_bytes_peak = bytes;
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = bytes;
    }

    /// Accumulates a measured WebGPU timestamp-query pass duration when supported.
    ///
    /// Multiple passes within one frame accumulate via `saturating_add` and increment
    /// `measured_passes`. If `timestamp_query_enabled` is false on the device capability
    /// record, the duration is refused and timing stays `Unavailable { FeatureNotEnabled }`.
    #[inline]
    pub fn record_gpu_timestamp_ns(&mut self, pass_duration_ns: u64) {
        #[cfg(feature = "telemetry")]
        if let Some(ref mut f) = self.active_frame {
            if self.gpu_timestamp_cap.timestamp_query_enabled {
                f.actual_gpu.gpu_timing = match f.actual_gpu.gpu_timing {
                    GpuTimingSample::Measured {
                        pass_duration_ns: prev_ns,
                        measured_passes,
                        quantization_us,
                    } => GpuTimingSample::Measured {
                        pass_duration_ns: prev_ns.saturating_add(pass_duration_ns),
                        measured_passes: measured_passes.saturating_add(1),
                        quantization_us,
                    },
                    GpuTimingSample::Unavailable { .. } => GpuTimingSample::Measured {
                        pass_duration_ns,
                        measured_passes: 1,
                        quantization_us: self.gpu_timestamp_cap.quantization_us,
                    },
                };
            } else {
                f.actual_gpu.gpu_timing = GpuTimingSample::Unavailable {
                    reason: GpuTimestampUnavailableReason::FeatureNotEnabled,
                };
            }
        }
        #[cfg(not(feature = "telemetry"))]
        let _ = pass_duration_ns;
    }

    /// Finalizes the active frame and stores it into the inline ring buffer (zero allocation).
    #[inline]
    pub fn finish_frame(&mut self) -> Option<FrameTelemetryEntry> {
        #[cfg(feature = "telemetry")]
        {
            let entry = self.active_frame.take()?;
            if N > 0 {
                self.entries[self.write_cursor] = Some(entry);
                self.write_cursor = (self.write_cursor + 1) % N;
                self.total_recorded = self.total_recorded.saturating_add(1);
            }
            Some(entry)
        }
        #[cfg(not(feature = "telemetry"))]
        {
            None
        }
    }

    /// Total frames committed to this ring (including overwritten oldest entries).
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the most recently completed frame telemetry entry, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&FrameTelemetryEntry> {
        if N == 0 || self.total_recorded == 0 {
            return None;
        }
        let idx = if self.write_cursor == 0 {
            N - 1
        } else {
            self.write_cursor - 1
        };
        self.entries[idx].as_ref()
    }

    /// Iterates over retained entries from oldest to newest without heap allocation.
    pub fn iter_oldest_to_newest(&self) -> impl Iterator<Item = &FrameTelemetryEntry> {
        let len = (self.total_recorded as usize).min(N);
        let start = if (self.total_recorded as usize) >= N {
            self.write_cursor
        } else {
            0
        };
        (0..len).filter_map(move |offset| self.entries[(start + offset) % N].as_ref())
    }
}
