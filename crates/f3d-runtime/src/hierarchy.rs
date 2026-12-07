//! Thin runtime/Wasm facade over `f3d-scene::hierarchy`.
//!
//! Core incremental transform-forest evaluation lives in `crates/f3d-scene/src/hierarchy.rs`.
//! This module retains only public re-exports and the browser `wasm-bindgen` wrapper.
#![forbid(unsafe_code)]

pub use f3d_scene::hierarchy::{HierarchyError, HierarchySolveStats, TransformHierarchy};

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
mod browser {
    use super::{HierarchyError, TransformHierarchy};
    use wasm_bindgen::prelude::*;

    fn js_error(error: HierarchyError) -> JsValue {
        JsValue::from_str(&error.to_string())
    }

    /// Stateful Wasm boundary for packed transform snapshots; no JS math kernel.
    #[wasm_bindgen(js_name = F3dTransformHierarchy)]
    pub struct WasmTransformHierarchy {
        inner: TransformHierarchy,
    }

    #[wasm_bindgen(js_class = F3dTransformHierarchy)]
    impl WasmTransformHierarchy {
        /// Empty optional banks select identity worlds and enabled world-auto.
        #[wasm_bindgen(constructor)]
        pub fn new(
            parents: &[i32],
            locals: &[f64],
            worlds: &[f64],
            world_auto: &[u8],
        ) -> Result<WasmTransformHierarchy, JsValue> {
            let world = (!worlds.is_empty()).then_some(worlds);
            let flags = (!world_auto.is_empty()).then_some(world_auto);
            Ok(Self {
                inner: TransformHierarchy::new(parents, locals, world, flags).map_err(js_error)?,
            })
        }
        /// Mutation revision transported losslessly as a JavaScript BigInt.
        #[wasm_bindgen(getter)]
        pub fn revision(&self) -> u64 {
            self.inner.revision()
        }
        /// Bulk local-matrix edits with all-or-nothing input validation.
        #[wasm_bindgen(js_name = setLocalMatrices)]
        pub fn set_local_matrices(
            &mut self,
            nodes: &[u32],
            matrices: &[f64],
        ) -> Result<u64, JsValue> {
            self.inner
                .set_local_matrices(nodes, matrices)
                .map_err(js_error)
        }
        /// External world-matrix edits for nodes with world-auto disabled.
        #[wasm_bindgen(js_name = setWorldMatrices)]
        pub fn set_world_matrices(
            &mut self,
            nodes: &[u32],
            matrices: &[f64],
        ) -> Result<u64, JsValue> {
            self.inner
                .set_world_matrices(nodes, matrices)
                .map_err(js_error)
        }
        /// Explicit world-matrix ownership flags.
        #[wasm_bindgen(js_name = setWorldAuto)]
        pub fn set_world_auto(&mut self, nodes: &[u32], flags: &[u8]) -> Result<u64, JsValue> {
            self.inner.set_world_auto(nodes, flags).map_err(js_error)
        }
        /// Validated fixed-membership reparenting.
        pub fn reparent(&mut self, parents: &[i32]) -> Result<u64, JsValue> {
            self.inner.reparent(parents).map_err(js_error)
        }
        /// Synchronously solve, returning the publication revision.
        pub fn solve(&mut self) -> u64 {
            self.inner.solve().revision
        }
        /// Owned column-major f64 output in stable node-index order.
        #[wasm_bindgen(js_name = worldMatrices)]
        pub fn world_matrices(&self, revision: u64) -> Result<Vec<f64>, JsValue> {
            self.inner.copy_world_matrices(revision).map_err(js_error)
        }
        /// Changed stable node indices from the last solve.
        #[wasm_bindgen(js_name = changedIndices)]
        pub fn changed_indices(&self, revision: u64) -> Result<Vec<u32>, JsValue> {
            self.inner
                .changed_indices(revision)
                .map(<[u32]>::to_vec)
                .map_err(js_error)
        }
        /// `[visited, multiplied, copied roots, preserved worlds, changed]`.
        #[wasm_bindgen(js_name = solveStats)]
        pub fn solve_stats(&self) -> Vec<u32> {
            let s = self.inner.last_stats();
            vec![
                s.visited as u32,
                s.multiplied as u32,
                s.copied_roots as u32,
                s.preserved_worlds as u32,
                s.changed as u32,
            ]
        }
    }
}

#[cfg(all(feature = "browser", target_arch = "wasm32"))]
pub use browser::WasmTransformHierarchy;
