//! Owned, small-result host boundary for stable GPU uniform page allocation.
//!
//! This does not transfer scene state, shader bytes or GPU resources to Rust.
//! All allocator instances share the application's initialized runtime module;
//! returned vectors are copied out before host bindings or queue calls execute.

use f3d_gpu::UniformPageAllocator;

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
use wasm_bindgen::prelude::*;

/// Host-independent form of the uniform allocator's Wasm ABI.
pub struct UniformPageBridge {
    inner: UniformPageAllocator,
}

impl UniformPageBridge {
    /// Creates a page planner with device alignment and the host's byte budget.
    pub fn new(alignment: u64, max_bytes: u64) -> Result<Self, String> {
        Ok(Self {
            inner: UniformPageAllocator::new(alignment, max_bytes).map_err(|e| e.to_string())?,
        })
    }

    /// Publishes a complete successful host page-allocation batch atomically.
    pub fn add_pages(&mut self, capacities: &[u32]) -> Result<(), String> {
        self.inner.add_pages(capacities).map_err(|e| e.to_string())
    }

    /// Returns `[page_index, byte_offset]`, or an empty vector on exhaustion.
    pub fn allocate(&mut self, byte_length: u32) -> Result<Vec<u32>, String> {
        self.inner
            .allocate(byte_length)
            .map(|slice| match slice {
                Some(slice) => vec![slice.page_index, slice.byte_offset],
                None => Vec::new(),
            })
            .map_err(|e| e.to_string())
    }

    /// Returns `[page_index, byte_offset, byte_stride, count]` for a complete
    /// fixed-size run, or an empty vector when no page can hold the whole run.
    pub fn allocate_run(&mut self, byte_stride: u32, count: u32) -> Result<Vec<u32>, String> {
        self.inner
            .allocate_run(byte_stride, count)
            .map(|run| match run {
                Some(run) => vec![run.page_index, run.byte_offset, run.byte_stride, run.count],
                None => Vec::new(),
            })
            .map_err(|e| e.to_string())
    }

    /// Resets cursors after the previous commands were submitted or discarded.
    pub fn begin(&mut self) {
        self.inner.begin();
    }
}

/// Browser wrapper in the existing, single `f3d_runtime` Wasm instance.
#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen]
pub struct WasmUniformPageAllocator {
    inner: UniformPageBridge,
}

#[cfg(all(feature = "browser-app", target_arch = "wasm32"))]
#[wasm_bindgen]
impl WasmUniformPageAllocator {
    /// Accepts exact BigInt alignment and capacity from the checked host adapter.
    #[wasm_bindgen(constructor)]
    pub fn new(alignment: u64, max_bytes: u64) -> Result<WasmUniformPageAllocator, JsValue> {
        let inner =
            UniformPageBridge::new(alignment, max_bytes).map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { inner })
    }

    /// Appends validated page capacities without resetting live slices.
    pub fn add_pages(&mut self, capacities: &[u32]) -> Result<(), JsValue> {
        self.inner
            .add_pages(capacities)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Returns an owned copy-out page/offset pair, or an empty exhausted result.
    pub fn allocate(&mut self, byte_length: u32) -> Result<Vec<u32>, JsValue> {
        self.inner
            .allocate(byte_length)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Reserves a compact run plan once, without a host call per fixed draw.
    pub fn allocate_run(&mut self, byte_stride: u32, count: u32) -> Result<Vec<u32>, JsValue> {
        self.inner
            .allocate_run(byte_stride, count)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Begins the next queue-ordered submission window.
    pub fn begin(&mut self) {
        self.inner.begin();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_abi_preserves_growth_and_submission_window_identity() {
        let mut bridge = UniformPageBridge::new(256, 4096).unwrap();
        bridge.add_pages(&[512]).unwrap();
        assert_eq!(bridge.allocate(16).unwrap(), [0, 0]);
        bridge.add_pages(&[1024]).unwrap();
        assert_eq!(bridge.allocate(256).unwrap(), [0, 256]);
        assert_eq!(bridge.allocate(768).unwrap(), [1, 0]);
        assert!(bridge.allocate(1024).unwrap().is_empty());
        bridge.begin();
        assert_eq!(bridge.allocate(16).unwrap(), [0, 0]);
    }

    #[test]
    fn invalid_host_requests_leave_the_previous_state_live() {
        let mut bridge = UniformPageBridge::new(64, 256).unwrap();
        assert!(bridge.add_pages(&[128, 129]).is_err());
        bridge.add_pages(&[256]).unwrap();
        assert!(bridge.allocate(3).is_err());
        assert_eq!(bridge.allocate(4).unwrap(), [0, 0]);
    }

    #[test]
    fn fixed_run_abi_is_compact_and_exhaustion_keeps_the_plan_available() {
        let mut bridge = UniformPageBridge::new(256, 4096).unwrap();
        bridge.add_pages(&[4096]).unwrap();
        assert!(bridge.allocate_run(256, 17).unwrap().is_empty());
        assert!(bridge.allocate_run(20, 1).is_err());
        assert_eq!(bridge.allocate_run(256, 16).unwrap(), [0, 0, 256, 16]);
        assert!(bridge.allocate(4).unwrap().is_empty());
        bridge.begin();
        assert_eq!(bridge.allocate_run(256, 16).unwrap(), [0, 0, 256, 16]);
    }
}
