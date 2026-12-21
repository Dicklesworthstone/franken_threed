//! Three.js r186 attribute history authority separating public CPU mutations,
//! source upload requests (`needsUpdate` / `updateRanges`), and per-replica
//! GPU-visible shadows (Plan §5.8; AGENTS.md Core Invariant #3; Bead `F3D-06.6`).
//!
//! Core guarantees:
//! 1. Mutating CPU bytes bumps `cpu_version` without triggering a GPU upload
//!    until `request_upload()` (`needsUpdate = true`) is explicitly requested.
//! 2. Coalescing nearby upload ranges across a gap NEVER exposes unrequested CPU
//!    edits: gap bytes are filled from the replica's `gpu_visible_shadow`, or the
//!    writes are kept split (`UploadFillSource::SplitToPreserveStale`).
//! 3. WebGPU's 4-byte `writeBuffer` alignment for sub-word (`Uint8`/`Int8`/`Uint16`/
//!    `Int16`) attributes automatically retains `gpu_visible_shadow` and fills
//!    leading/trailing alignment padding bytes strictly from the shadow.
//! 4. Each renderer/device replica maintains its own independent GPU history and
//!    `onUpload` callback counter.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use f3d_core::layout::WRITE_BUFFER_ALIGNMENT;

/// Byte range requested for upload (`BufferAttribute.addUpdateRange` in bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ByteRange {
    /// Start byte offset.
    pub offset: usize,
    /// Byte length (`usize::MAX` or `0` clamps cleanly to buffer bounds).
    pub size: usize,
}

impl ByteRange {
    /// Constructs a byte range `[offset, offset + size)`.
    pub const fn new(offset: usize, size: usize) -> Self {
        Self { offset, size }
    }
}

/// Provenance of bytes in a planned GPU upload slice (`evidence/06.6/` logging contract).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UploadFillSource {
    /// Pure requested CPU range bytes (no shadow gap fill needed).
    RequestBytes,
    /// Coalesced across a gap or 4-byte padded using the replica's last GPU-visible shadow.
    ShadowGapFill,
    /// Kept as a separate write because no shadow was retained to prove gap equality.
    SplitToPreserveStale,
}

/// One 4-byte-aligned upload command ready for `queue.writeBuffer`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlannedUploadSlice {
    /// 4-byte aligned GPU buffer byte offset.
    pub byte_offset: usize,
    /// Exact payload bytes (length is a multiple of 4 when possible, never exposing stale CPU edits).
    pub bytes: Vec<u8>,
    /// Source provenance of any gap/padding bytes.
    pub fill_source: UploadFillSource,
}

/// Result of planning and committing an upload for one renderer/device replica.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReplicaUploadResult {
    /// Planned 4-byte-aligned GPU upload slices (empty when no upload was requested).
    pub slices: Vec<PlannedUploadSlice>,
    /// True iff `onUpload` callback fires after these writes complete.
    pub fire_on_upload: bool,
    /// Total bytes uploaded across `slices`.
    pub total_uploaded_bytes: usize,
    /// Bytes of retained GPU-visible shadow memory accounted for this replica.
    pub shadow_retained_bytes: usize,
}

/// Independent GPU-visible state tracked per renderer/device replica.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReplicaGpuHistory {
    /// Renderer or device replica identifier (e.g. exact-GL replica vs new-WebGPU replica).
    pub replica_id: u32,
    /// Backing array identity last uploaded to this replica (`0` if never uploaded).
    pub uploaded_array_identity: u64,
    /// Last `upload_request_version` uploaded to this replica.
    pub last_uploaded_request_version: u64,
    /// Optional exact mirror of the bytes currently visible on this replica's GPU buffer.
    pub gpu_visible_shadow: Option<Vec<u8>>,
    /// Number of times `onUpload` fired for this replica.
    pub on_upload_count: u64,
}

/// Single authoritative attribute history separating CPU state, upload requests, and
/// per-replica GPU-visible content (`F3D-06.6`).
#[derive(Clone, Debug)]
pub struct AttributeHistory {
    cpu_bytes: Vec<u8>,
    cpu_version: u64,
    array_identity: u64,
    element_bytes: usize,
    upload_request_version: u64,
    update_ranges: Vec<ByteRange>,
    retain_shadow: bool,
    replicas: BTreeMap<u32, ReplicaGpuHistory>,
}

impl AttributeHistory {
    /// Creates a new attribute history from initial backing bytes.
    ///
    /// Sub-word attributes (`element_bytes < 4`, e.g. `Uint8`/`Int8`/`Uint16`/`Int16`)
    /// unconditionally retain a per-replica `gpu_visible_shadow` so 4-byte `writeBuffer`
    /// padding can never leak unrequested neighboring CPU mutations.
    pub fn new(
        initial_bytes: Vec<u8>,
        array_identity: u64,
        element_bytes: usize,
        retain_shadow: bool,
    ) -> Self {
        let elem = element_bytes.max(1);
        let force_shadow = elem < (WRITE_BUFFER_ALIGNMENT as usize);
        Self {
            cpu_bytes: initial_bytes,
            cpu_version: 0,
            array_identity: array_identity.max(1),
            element_bytes: elem,
            upload_request_version: 0,
            update_ranges: Vec::new(),
            retain_shadow: retain_shadow || force_shadow,
            replicas: BTreeMap::new(),
        }
    }

    /// Current public CPU content version.
    pub const fn cpu_version(&self) -> u64 {
        self.cpu_version
    }

    /// Current source upload-request version (`needsUpdate` counter).
    pub const fn upload_request_version(&self) -> u64 {
        self.upload_request_version
    }

    /// Current CPU backing bytes.
    pub fn cpu_bytes(&self) -> &[u8] {
        &self.cpu_bytes
    }

    /// Element byte width (1, 2, or 4).
    pub const fn element_bytes(&self) -> usize {
        self.element_bytes
    }

    /// True if per-replica GPU-visible shadow retention is active.
    pub const fn retains_shadow(&self) -> bool {
        self.retain_shadow
    }

    /// Mutates CPU bytes in place and bumps `cpu_version` ONLY — does NOT request a GPU upload!
    pub fn mutate_cpu_bytes(&mut self, offset: usize, data: &[u8]) {
        if offset >= self.cpu_bytes.len() || data.is_empty() {
            return;
        }
        let end = offset.saturating_add(data.len()).min(self.cpu_bytes.len());
        let len = end - offset;
        self.cpu_bytes[offset..end].copy_from_slice(&data[..len]);
        self.cpu_version = self.cpu_version.saturating_add(1);
    }

    /// Mirrors Three.js r186 `BufferAttribute.addUpdateRange(start, count)` (in bytes).
    pub fn add_update_range(&mut self, byte_offset: usize, byte_size: usize) {
        if byte_size > 0 {
            self.update_ranges
                .push(ByteRange::new(byte_offset, byte_size));
        }
    }

    /// Mirrors Three.js r186 `BufferAttribute.clearUpdateRanges()`.
    pub fn clear_update_ranges(&mut self) {
        self.update_ranges.clear();
    }

    /// Mirrors Three.js r186 `attribute.needsUpdate = true` (increments upload request version).
    pub fn request_upload(&mut self) {
        self.upload_request_version = self.upload_request_version.saturating_add(1);
    }

    /// Replaces the backing CPU array with a new array identity (e.g. geometry resize).
    pub fn replace_backing_array(&mut self, new_bytes: Vec<u8>, new_array_identity: u64) {
        self.cpu_bytes = new_bytes;
        self.array_identity = new_array_identity.max(1);
        self.cpu_version = self.cpu_version.saturating_add(1);
        self.update_ranges.clear();
        self.upload_request_version = self.upload_request_version.saturating_add(1);
    }

    /// Returns the last recorded GPU-visible shadow bytes for `replica_id`, if retained.
    pub fn replica_gpu_shadow(&self, replica_id: u32) -> Option<&[u8]> {
        self.replicas
            .get(&replica_id)
            .and_then(|r| r.gpu_visible_shadow.as_deref())
    }

    /// Returns the `onUpload` callback fire count for `replica_id`.
    pub fn replica_on_upload_count(&self, replica_id: u32) -> u64 {
        self.replicas
            .get(&replica_id)
            .map_or(0, |r| r.on_upload_count)
    }

    /// Plans and commits GPU uploads for `replica_id`, enforcing:
    /// - Zero upload when `upload_request_version` has not advanced (even if `cpu_version` changed!).
    /// - Full initial upload on first sight or new `array_identity`.
    /// - Exact r186 range sorting/merging + gap-safe coalescing (filling gaps & 4-byte sub-word
    ///   padding strictly from `gpu_visible_shadow`, or splitting writes if no shadow is retained).
    pub fn plan_and_commit_replica_upload(
        &mut self,
        replica_id: u32,
        merge_gap_threshold_bytes: usize,
    ) -> ReplicaUploadResult {
        let buf_len = self.cpu_bytes.len();
        let retain_shadow = self.retain_shadow;
        let cur_array_id = self.array_identity;
        let cur_req_ver = self.upload_request_version;

        let replica = self
            .replicas
            .entry(replica_id)
            .or_insert_with(|| ReplicaGpuHistory {
                replica_id,
                uploaded_array_identity: 0,
                last_uploaded_request_version: 0,
                gpu_visible_shadow: None,
                on_upload_count: 0,
            });

        // Case 1: Initial upload or backing array identity changed -> full upload.
        if replica.uploaded_array_identity != cur_array_id {
            let mut full = self.cpu_bytes.clone();
            let padded_len = align_up_4(full.len());
            if full.len() < padded_len {
                full.resize(padded_len, 0);
            }
            if retain_shadow {
                replica.gpu_visible_shadow = Some(self.cpu_bytes.clone());
            } else {
                replica.gpu_visible_shadow = None;
            }
            replica.uploaded_array_identity = cur_array_id;
            replica.last_uploaded_request_version = cur_req_ver;
            replica.on_upload_count = replica.on_upload_count.saturating_add(1);
            let total_uploaded_bytes = full.len();
            let shadow_retained_bytes = replica.gpu_visible_shadow.as_ref().map_or(0, Vec::len);
            return ReplicaUploadResult {
                slices: vec![PlannedUploadSlice {
                    byte_offset: 0,
                    bytes: full,
                    fill_source: UploadFillSource::RequestBytes,
                }],
                fire_on_upload: true,
                total_uploaded_bytes,
                shadow_retained_bytes,
            };
        }

        // Case 2: No new upload request -> MUST NOT upload even if CPU bytes changed!
        if replica.last_uploaded_request_version == cur_req_ver {
            let shadow_retained_bytes = replica.gpu_visible_shadow.as_ref().map_or(0, Vec::len);
            return ReplicaUploadResult {
                slices: Vec::new(),
                fire_on_upload: false,
                total_uploaded_bytes: 0,
                shadow_retained_bytes,
            };
        }

        // Case 3: Upload requested! Compute r186 normalized requested byte intervals.
        let requested_intervals: Vec<(usize, usize)> = if self.update_ranges.is_empty() {
            if buf_len == 0 {
                Vec::new()
            } else {
                vec![(0, buf_len)]
            }
        } else {
            let mut raw: Vec<(usize, usize)> = self
                .update_ranges
                .iter()
                .filter_map(|r| {
                    if r.offset >= buf_len || r.size == 0 {
                        return None;
                    }
                    let end = r.offset.saturating_add(r.size).min(buf_len);
                    (end > r.offset).then_some((r.offset, end))
                })
                .collect();
            raw.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw.len());
            for (s, e) in raw {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 {
                        last.1 = last.1.max(e);
                        continue;
                    }
                }
                merged.push((s, e));
            }
            merged
        };

        if requested_intervals.is_empty() {
            replica.last_uploaded_request_version = cur_req_ver;
            let shadow_retained_bytes = replica.gpu_visible_shadow.as_ref().map_or(0, Vec::len);
            return ReplicaUploadResult {
                slices: Vec::new(),
                fire_on_upload: false,
                total_uploaded_bytes: 0,
                shadow_retained_bytes,
            };
        }

        // Group intervals into 4-byte-aligned upload slices using shadow gap-fill or split.
        let has_shadow = replica.gpu_visible_shadow.is_some();
        let mut groups: Vec<(usize, usize, Vec<(usize, usize)>, UploadFillSource)> = Vec::new();
        for (req_s, req_e) in requested_intervals {
            let aligned_s = req_s & !3usize;
            let aligned_e = align_up_4(req_e);
            let needs_pad = aligned_s < req_s || aligned_e > req_e;

            if let Some(prev) = groups.last_mut() {
                let gap = aligned_s.saturating_sub(prev.1);
                if aligned_s <= prev.1 {
                    // Overlapping or touching 4-byte windows: merge cleanly.
                    prev.1 = prev.1.max(aligned_e);
                    prev.2.push((req_s, req_e));
                    if needs_pad {
                        prev.3 = UploadFillSource::ShadowGapFill;
                    }
                    continue;
                } else if gap <= merge_gap_threshold_bytes && has_shadow {
                    // Coalesce across gap using shadow bytes for every non-requested byte!
                    prev.1 = aligned_e;
                    prev.2.push((req_s, req_e));
                    prev.3 = UploadFillSource::ShadowGapFill;
                    continue;
                } else if gap <= merge_gap_threshold_bytes && !has_shadow {
                    // Gap exists without shadow -> MUST keep separate smaller writes!
                    let src = if needs_pad {
                        UploadFillSource::ShadowGapFill
                    } else {
                        UploadFillSource::SplitToPreserveStale
                    };
                    groups.push((aligned_s, aligned_e, vec![(req_s, req_e)], src));
                    continue;
                }
            }

            let src = if needs_pad {
                UploadFillSource::ShadowGapFill
            } else {
                UploadFillSource::RequestBytes
            };
            groups.push((aligned_s, aligned_e, vec![(req_s, req_e)], src));
        }

        // Materialize exact upload bytes:
        // - For bytes inside any requested `(req_s, req_e)`, copy from `cpu_bytes` (and update shadow!).
        // - For EVERY gap or 4-byte alignment padding byte outside requested intervals, copy
        //   strictly from `gpu_visible_shadow` (never exposing stale CPU edits!).
        let mut slices = Vec::with_capacity(groups.len());
        let mut total_uploaded_bytes = 0usize;

        for (aligned_s, aligned_e, reqs, fill_source) in groups {
            let slice_len = aligned_e - aligned_s;
            let mut payload = vec![0u8; slice_len];

            // Pre-fill from shadow (if present) so every gap & padding byte equals GPU-visible state.
            if let Some(ref shadow) = replica.gpu_visible_shadow {
                let copy_end = aligned_e.min(shadow.len());
                if copy_end > aligned_s {
                    let n = copy_end - aligned_s;
                    payload[..n].copy_from_slice(&shadow[aligned_s..copy_end]);
                }
            }

            // Overlay ONLY the explicitly requested CPU byte intervals!
            for (req_s, req_e) in reqs {
                let dst_s = req_s - aligned_s;
                let dst_e = req_e - aligned_s;
                payload[dst_s..dst_e].copy_from_slice(&self.cpu_bytes[req_s..req_e]);
                if let Some(ref mut shadow) = replica.gpu_visible_shadow {
                    if req_e <= shadow.len() {
                        shadow[req_s..req_e].copy_from_slice(&self.cpu_bytes[req_s..req_e]);
                    }
                }
            }

            total_uploaded_bytes = total_uploaded_bytes.saturating_add(payload.len());
            slices.push(PlannedUploadSlice {
                byte_offset: aligned_s,
                bytes: payload,
                fill_source,
            });
        }

        replica.last_uploaded_request_version = cur_req_ver;
        replica.on_upload_count = replica.on_upload_count.saturating_add(1);
        let shadow_retained_bytes = replica.gpu_visible_shadow.as_ref().map_or(0, Vec::len);

        ReplicaUploadResult {
            slices,
            fire_on_upload: true,
            total_uploaded_bytes,
            shadow_retained_bytes,
        }
    }
}

const fn align_up_4(n: usize) -> usize {
    (n + 3) & !3usize
}
