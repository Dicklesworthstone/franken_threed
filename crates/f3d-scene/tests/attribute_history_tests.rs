//! Tests for `F3D-06.6` (`roa.6`): CPU mutation vs upload request vs GPU-visible shadow
//! histories, sub-word `Uint8`/`Uint16` 4-byte alignment padding, gap-safe range coalescing,
//! multi-replica independence, and 150-sequence randomized oracle parity.

use f3d_scene::{AttributeHistory, UploadFillSource};

#[test]
fn t06_6_cpu_mutation_without_needs_update_never_uploads_and_subword_padding_uses_shadow() {
    // 16-byte Uint8 color attribute (sub-word: element_bytes=1 -> auto-retains shadow!).
    let init = vec![10u8; 16];
    let mut attr = AttributeHistory::new(init.clone(), 1, 1, false);
    assert!(
        attr.retains_shadow(),
        "Uint8 sub-word attribute must auto-retain shadow"
    );

    // Initial upload on replica 1 syncs full buffer & fires onUpload once.
    let first = attr.plan_and_commit_replica_upload(1, 16);
    assert_eq!(first.slices.len(), 1);
    assert_eq!(first.slices[0].bytes, init);
    assert!(first.fire_on_upload);
    assert_eq!(attr.replica_on_upload_count(1), 1);

    // Mutate bytes 0, 1, 2, 3 in CPU WITHOUT calling request_upload().
    attr.mutate_cpu_bytes(0, &[99, 88, 77, 66]);
    assert_eq!(attr.cpu_version(), 1);
    let noop = attr.plan_and_commit_replica_upload(1, 16);
    assert!(
        noop.slices.is_empty(),
        "CPU mutation without needsUpdate must NEVER upload"
    );
    assert!(!noop.fire_on_upload);

    // Now request upload ONLY for odd byte offset 1 (1 byte: value 88)!
    // Bytes 0, 2, 3 have stale CPU edits (99, 77, 66) that were NOT requested!
    // WebGPU requires 4-byte writeBuffer alignment [0..4): bytes 0, 2, 3 MUST come from shadow (10)!
    attr.add_update_range(1, 1);
    attr.request_upload();
    let subword = attr.plan_and_commit_replica_upload(1, 16);
    assert_eq!(subword.slices.len(), 1);
    assert_eq!(subword.slices[0].byte_offset, 0);
    assert_eq!(
        subword.slices[0].fill_source,
        UploadFillSource::ShadowGapFill
    );
    assert_eq!(
        subword.slices[0].bytes,
        vec![10, 88, 10, 10],
        "4-byte padding around odd Uint8 write MUST NOT expose neighboring stale CPU edits"
    );
    assert_eq!(attr.replica_gpu_shadow(1).unwrap()[0..4], [10, 88, 10, 10]);
}

#[test]
fn t06_6_gap_coalescing_fills_from_shadow_or_splits_without_leaking_stale_cpu_edits() {
    // Case A: Shadow retained -> gap [16..32) filled from shadow, coalescing [0..16) + [32..48) into 1 write!
    let mut with_shadow = AttributeHistory::new(vec![1u8; 48], 1, 4, true);
    let _ = with_shadow.plan_and_commit_replica_upload(1, 32);

    with_shadow.mutate_cpu_bytes(0, &[2u8; 16]);
    with_shadow.mutate_cpu_bytes(16, &[99u8; 16]); // Unrequested stale CPU edit in the gap!
    with_shadow.mutate_cpu_bytes(32, &[3u8; 16]);
    with_shadow.add_update_range(0, 16);
    with_shadow.add_update_range(32, 16);
    with_shadow.request_upload();

    let coalesced = with_shadow.plan_and_commit_replica_upload(1, 32);
    assert_eq!(coalesced.slices.len(), 1);
    assert_eq!(coalesced.slices[0].byte_offset, 0);
    assert_eq!(
        coalesced.slices[0].fill_source,
        UploadFillSource::ShadowGapFill
    );
    assert_eq!(&coalesced.slices[0].bytes[0..16], &[2u8; 16]);
    assert_eq!(
        &coalesced.slices[0].bytes[16..32],
        &[1u8; 16],
        "gap must be filled from GPU shadow (1), NEVER leaked CPU edit (99)"
    );
    assert_eq!(&coalesced.slices[0].bytes[32..48], &[3u8; 16]);

    // Case B: No shadow retained on Float32 attribute -> MUST split writes rather than leak gap!
    let mut no_shadow = AttributeHistory::new(vec![1u8; 48], 1, 4, false);
    let _ = no_shadow.plan_and_commit_replica_upload(1, 32);
    no_shadow.mutate_cpu_bytes(0, &[2u8; 16]);
    no_shadow.mutate_cpu_bytes(16, &[99u8; 16]); // Unrequested!
    no_shadow.mutate_cpu_bytes(32, &[3u8; 16]);
    no_shadow.add_update_range(0, 16);
    no_shadow.add_update_range(32, 16);
    no_shadow.request_upload();

    let split = no_shadow.plan_and_commit_replica_upload(1, 32);
    assert_eq!(
        split.slices.len(),
        2,
        "must split without shadow to preserve stale gap"
    );
    assert_eq!(split.slices[0].byte_offset, 0);
    assert_eq!(split.slices[0].bytes, vec![2u8; 16]);
    assert_eq!(split.slices[1].byte_offset, 32);
    assert_eq!(split.slices[1].bytes, vec![3u8; 16]);
    assert_eq!(
        split.slices[1].fill_source,
        UploadFillSource::SplitToPreserveStale
    );
}

#[test]
fn t06_6_per_replica_independence_resize_and_150_step_randomized_oracle() {
    // Per-replica independence (Exact GL replica 1 vs New WebGPU replica 2) + resize identity.
    let mut attr = AttributeHistory::new(vec![5u8; 32], 1, 2, true);
    let r1 = attr.plan_and_commit_replica_upload(1, 8);
    assert_eq!(r1.slices.len(), 1);
    attr.mutate_cpu_bytes(4, &[77, 78]);
    attr.add_update_range(4, 2);
    attr.request_upload();

    // Replica 1 gets partial aligned update; Replica 2 (first upload!) gets full current buffer.
    let r1_delta = attr.plan_and_commit_replica_upload(1, 8);
    assert_eq!(r1_delta.slices[0].byte_offset, 4);
    assert_eq!(r1_delta.slices[0].bytes, vec![77, 78, 5, 5]);
    let r2_full = attr.plan_and_commit_replica_upload(2, 8);
    assert_eq!(r2_full.slices[0].byte_offset, 0);
    assert_eq!(r2_full.slices[0].bytes.len(), 32);
    assert_eq!(r2_full.slices[0].bytes[4..6], [77, 78]);

    // Resize (new array identity 2) forces full re-upload on both replicas.
    attr.replace_backing_array(vec![42u8; 64], 2);
    let r1_resized = attr.plan_and_commit_replica_upload(1, 8);
    assert_eq!(r1_resized.total_uploaded_bytes, 64);
    assert_eq!(attr.replica_on_upload_count(1), 3);

    // 150-step randomized write/request/upload property test against byte-exact reference oracle.
    let mut state: u64 = 0xCAFE_BABE_1234_5678;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut oracle_cpu = vec![0u8; 64];
    let mut oracle_gpu = vec![0u8; 64];
    let mut cand_gpu = vec![0u8; 64];
    let mut prop_attr = AttributeHistory::new(oracle_cpu.clone(), 1, 1, true);
    let init_res = prop_attr.plan_and_commit_replica_upload(1, 12);
    for s in init_res.slices {
        cand_gpu[s.byte_offset..s.byte_offset + s.bytes.len()].copy_from_slice(&s.bytes);
    }

    for _step in 0..150 {
        // Perform 1..=3 random CPU mutations.
        let mut_count = 1 + (next() as usize % 3);
        for _ in 0..mut_count {
            let off = (next() as usize) % 60;
            let len = 1 + (next() as usize % 4);
            let val = (next() as u8) | 1;
            let bytes = vec![val; len];
            oracle_cpu[off..off + len].copy_from_slice(&bytes);
            prop_attr.mutate_cpu_bytes(off, &bytes);
        }

        // 50% of steps request partial ranges; 50% do NOT call needsUpdate (CPU stays stale on GPU!).
        if next() % 2 == 0 {
            prop_attr.clear_update_ranges();
            let ranges = 1 + (next() as usize % 3);
            for _ in 0..ranges {
                let off = (next() as usize) % 60;
                let len = 1 + (next() as usize % 4);
                prop_attr.add_update_range(off, len);
                oracle_gpu[off..off + len].copy_from_slice(&oracle_cpu[off..off + len]);
            }
            prop_attr.request_upload();
        }

        let res = prop_attr.plan_and_commit_replica_upload(1, 12);
        for s in res.slices {
            cand_gpu[s.byte_offset..s.byte_offset + s.bytes.len()].copy_from_slice(&s.bytes);
        }
        assert_eq!(
            cand_gpu, oracle_gpu,
            "candidate GPU bytes MUST match oracle GPU-visible bytes at every checkpoint"
        );
    }
}
