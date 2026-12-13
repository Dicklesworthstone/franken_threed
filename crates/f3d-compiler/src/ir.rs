//! Typed, arena-backed Semantic IR for `f3d-compiler` (Plan §6.1, §4.1; Bead `63y.1`).
//!
//! Records modules, functions, objects, properties, numeric values, restricted
//! statements/expressions, effects, observations, and renderer construction sites
//! as typed `u32` IDs into owned `Vec` arenas. Avoids heap-allocated trait-object
//! graphs in the hot path and preserves exact `SourceSpan` locations on every node.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use f3d_core::error::SourceSpan;
use f3d_core::ownership::OwnerMode;

macro_rules! define_ir_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $name(pub u32);

        impl $name {
            /// Raw zero-based arena index.
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }

        impl From<u32> for $name {
            fn from(raw: u32) -> Self {
                Self(raw)
            }
        }

        impl From<$name> for usize {
            fn from(id: $name) -> Self {
                id.0 as usize
            }
        }
    };
}

define_ir_id!(ModuleId, "Typed handle into `SemanticIr::modules`.");
define_ir_id!(FunctionId, "Typed handle into `SemanticIr::functions`.");
define_ir_id!(ObjectId, "Typed handle into `SemanticIr::objects`.");
define_ir_id!(PropertyId, "Typed handle into `SemanticIr::properties`.");
define_ir_id!(ValueId, "Typed handle into `SemanticIr::values`.");
define_ir_id!(StmtId, "Typed handle into `SemanticIr::stmts`.");
define_ir_id!(ExprId, "Typed handle into `SemanticIr::exprs`.");
define_ir_id!(EffectId, "Typed handle into `SemanticIr::effects`.");
define_ir_id!(ObservationId, "Typed handle into `SemanticIr::observations`.");
define_ir_id!(SiteId, "Typed handle into `SemanticIr::renderer_sites`.");

/// Owned dense array arena indexed by typed IR handle `Id`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrArena<Id, T> {
    items: Vec<T>,
    #[cfg_attr(feature = "serde", serde(skip))]
    _marker: PhantomData<Id>,
}

impl<Id, T> Default for IrArena<Id, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Id, T> IrArena<Id, T> {
    /// Creates an empty dense arena.
    pub const fn new() -> Self {
        Self {
            items: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Returns number of allocated entries.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Allocates an entry and returns its typed ID, or `None` if `u32::MAX` exceeded.
    pub fn push(&mut self, item: T) -> Option<Id>
    where
        Id: From<u32>,
    {
        let idx = u32::try_from(self.items.len()).ok()?;
        self.items.push(item);
        Some(Id::from(idx))
    }

    /// Checked immutable lookup by typed ID.
    pub fn get(&self, id: Id) -> Option<&T>
    where
        Id: Into<usize>,
    {
        self.items.get(id.into())
    }

    /// Checked mutable lookup by typed ID.
    pub fn get_mut(&mut self, id: Id) -> Option<&mut T>
    where
        Id: Into<usize>,
    {
        self.items.get_mut(id.into())
    }

    /// Iterates `(Id, &T)` in deterministic index order.
    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)>
    where
        Id: From<u32>,
    {
        self.items
            .iter()
            .enumerate()
            .map(|(i, item)| (Id::from(i as u32), item))
    }

    /// Returns the raw backing slice.
    pub fn as_slice(&self) -> &[T] {
        &self.items
    }
}

/// Recognized Three.js r186 light category for static/dynamic light & shadow-receiver analysis.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LightKind {
    /// `THREE.DirectionalLight`
    Directional,
    /// `THREE.PointLight`
    Point,
    /// `THREE.SpotLight`
    Spot,
    /// `THREE.HemisphereLight`
    Hemisphere,
    /// `THREE.AmbientLight`
    Ambient,
    /// `THREE.RectAreaLight`
    RectArea,
    /// Other/subclass `THREE.Light`
    Other,
}

impl LightKind {
    /// Canonical lowercase name for diagnostics and build reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Directional => "directional",
            Self::Point => "point",
            Self::Spot => "spot",
            Self::Hemisphere => "hemisphere",
            Self::Ambient => "ambient",
            Self::RectArea => "rect_area",
            Self::Other => "other",
        }
    }

    /// True when this light type can cast directional/projected shadow maps in Three.js r186.
    pub const fn supports_shadows(self) -> bool {
        matches!(self, Self::Directional | Self::Spot | Self::Point)
    }

    /// Classifies an imported Three.js symbol name into a [`LightKind`], if it is a light class.
    pub fn from_three_symbol(symbol: &str) -> Option<Self> {
        match symbol {
            "DirectionalLight" => Some(Self::Directional),
            "PointLight" => Some(Self::Point),
            "SpotLight" => Some(Self::Spot),
            "HemisphereLight" => Some(Self::Hemisphere),
            "AmbientLight" => Some(Self::Ambient),
            "RectAreaLight" => Some(Self::RectArea),
            "Light" => Some(Self::Other),
            _ => None,
        }
    }
}

/// Recognized Three.js r186 object shape or opaque JS object.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ObjectShape {
    /// `THREE.Object3D`
    Object3D,
    /// `THREE.Group`
    Group,
    /// `THREE.Scene`
    Scene,
    /// `THREE.Mesh`
    Mesh,
    /// `THREE.InstancedMesh`
    InstancedMesh,
    /// `THREE.Camera` / `PerspectiveCamera` / `OrthographicCamera`
    Camera,
    /// `THREE.Light` family (`DirectionalLight`, `PointLight`, `SpotLight`, `HemisphereLight`, etc.).
    Light {
        /// Recognized light category.
        kind: LightKind,
        /// True when static AST analysis observes `castShadow = true` (or explicit shadow-caster setup).
        casts_shadow: bool,
    },
    /// `THREE.Material` family
    Material,
    /// `THREE.BufferGeometry` / `THREE.BufferAttribute`
    BufferAttribute,
    /// `THREE.BufferGeometry`
    BufferGeometry,
    /// `THREE.Texture`
    Texture,
    /// `THREE.Source`
    Source,
    /// `THREE.Skeleton`
    Skeleton,
    /// Pinned `examples/jsm/objects/MarchingCubes.js` addon.
    MarchingCubes {
        /// True only when verified against the unmodified pinned r186 addon source/hash.
        pinned_unmodified: bool,
    },
    /// `THREE.WebGPURenderer`
    WebGPURenderer,
    /// `THREE.WebGLRenderer`
    WebGLRenderer,
    /// Retained UI/controls (`OrbitControls`, `GUI`, `Stats`, etc.)
    Controls,
    /// `Inspector` / devtools observer
    Inspector,
    /// Unrecognized subclass of a Three.js renderer or backend (`§5.6`: exact by default).
    UnknownRendererSubclass(String),
    /// Any unrecognized or dynamic JS object.
    Opaque,
}

impl ObjectShape {
    /// True if this Three.js class allocates a global monotonically increasing `.id` counter.
    pub const fn allocates_three_id(&self) -> bool {
        matches!(
            self,
            Self::Object3D
                | Self::Group
                | Self::Scene
                | Self::Mesh
                | Self::InstancedMesh
                | Self::Camera
                | Self::Light { .. }
                | Self::Material
                | Self::BufferGeometry
                | Self::Texture
                | Self::Source
                | Self::Skeleton
                | Self::MarchingCubes { .. }
        )
    }

    /// Canonical label for deterministic dumps and diagnostics.
    pub fn label(&self) -> &str {
        match self {
            Self::Object3D => "Object3D",
            Self::Group => "Group",
            Self::Scene => "Scene",
            Self::Mesh => "Mesh",
            Self::InstancedMesh => "InstancedMesh",
            Self::Camera => "Camera",
            Self::Light {
                kind: LightKind::Directional,
                ..
            } => "Light(Directional)",
            Self::Light {
                kind: LightKind::Point,
                ..
            } => "Light(Point)",
            Self::Light {
                kind: LightKind::Spot,
                ..
            } => "Light(Spot)",
            Self::Light {
                kind: LightKind::Hemisphere,
                ..
            } => "Light(Hemisphere)",
            Self::Light {
                kind: LightKind::Ambient,
                ..
            } => "Light(Ambient)",
            Self::Light {
                kind: LightKind::RectArea,
                ..
            } => "Light(RectArea)",
            Self::Light {
                kind: LightKind::Other,
                ..
            } => "Light(Other)",
            Self::Material => "Material",
            Self::BufferAttribute => "BufferAttribute",
            Self::BufferGeometry => "BufferGeometry",
            Self::Texture => "Texture",
            Self::Source => "Source",
            Self::Skeleton => "Skeleton",
            Self::MarchingCubes {
                pinned_unmodified: true,
            } => "MarchingCubes(pinned)",
            Self::MarchingCubes {
                pinned_unmodified: false,
            } => "MarchingCubes(modified)",
            Self::WebGPURenderer => "WebGPURenderer",
            Self::WebGLRenderer => "WebGLRenderer",
            Self::Controls => "Controls",
            Self::Inspector => "Inspector",
            Self::UnknownRendererSubclass(name) => name.as_str(),
            Self::Opaque => "Opaque",
        }
    }
}

/// Numeric type lattice for admitted IR values (Plan §5.4, §7.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NumericType {
    /// Standard JavaScript IEEE-754 `f64` number.
    JsNumber,
    /// Explicit `ToInt32` coerced integer (`| 0`, bitwise ops).
    Int32Coerced,
    /// Explicit `ToUint32` coerced integer (`>>> 0`).
    Uint32Coerced,
    /// Stored inside a `Float32Array` attribute/uniform boundary (`Math.fround` / `f32`).
    F32Stored,
    /// JavaScript boolean.
    Boolean,
    /// Dynamic or non-numeric type; forces JS ownership.
    Unknown,
}

/// Restricted numeric operator vocabulary for admitted islands.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NumericOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// JS `%` (requires `jsnum::js_rem`)
    Rem,
    /// JS `&` (`ToInt32`)
    BitAnd,
    /// JS `|` (`ToInt32`)
    BitOr,
    /// JS `^` (`ToInt32`)
    BitXor,
    /// JS `<<` (mask shift count `& 31`)
    Shl,
    /// JS `>>` (mask shift count `& 31`)
    Shr,
    /// JS `>>>` (`ToUint32`, mask `& 31`)
    UShr,
    /// `Math.min` (preserves NaN and `-0`)
    Min,
    /// `Math.max` (preserves NaN and `-0`)
    Max,
    /// `Math.sin`
    Sin,
    /// `Math.cos`
    Cos,
    /// `Math.tan`
    Tan,
    /// `Math.atan2`
    Atan2,
    /// `Math.pow`
    Pow,
    /// `Math.exp`
    Exp,
    /// `Math.log`
    Log,
    /// `Math.sqrt`
    Sqrt,
    /// `Math.floor`
    Floor,
    /// `Math.ceil`
    Ceil,
    /// `Math.round` (ties toward `+Infinity`)
    Round,
}

impl NumericOp {
    /// True if differential testing against browser `Math` is required (Plan §5.4).
    pub const fn is_transcendental(self) -> bool {
        matches!(
            self,
            Self::Sin
                | Self::Cos
                | Self::Tan
                | Self::Atan2
                | Self::Pow
                | Self::Exp
                | Self::Log
        )
    }

    /// True if this operator requires explicit `f3d-math::jsnum` lowering rather than raw Rust ops.
    pub const fn requires_jsnum_lowering(self) -> bool {
        matches!(
            self,
            Self::Rem
                | Self::BitAnd
                | Self::BitOr
                | Self::BitXor
                | Self::Shl
                | Self::Shr
                | Self::UShr
                | Self::Min
                | Self::Max
                | Self::Round
        )
    }
}

/// Unbound runtime state sources forbidden from offline constant folding (Plan §4.8; Bead `63y.7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum UnboundSource {
    /// Live DOM geometry, element layout, or document properties.
    Dom,
    /// Viewport dimensions (`window.innerWidth`, `innerHeight`, `devicePixelRatio`).
    Viewport,
    /// WebGPU/WebGL adapter, limits, features, or canvas format.
    Adapter,
    /// URL query string / hash (`location.search`, `URLSearchParams`).
    QueryString,
    /// User locale / timezone (`Intl`, `navigator.language`).
    Locale,
    /// Wall or monotonic clock (`Date.now`, `performance.now`, rAF timestamp).
    Clock,
    /// Nondeterministic randomness (`Math.random`, `crypto.getRandomValues`).
    Random,
    /// Network or external fetch/XHR response payload.
    NetworkResponse,
}

impl UnboundSource {
    /// Canonical diagnostic label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dom => "dom",
            Self::Viewport => "viewport",
            Self::Adapter => "adapter",
            Self::QueryString => "query_string",
            Self::Locale => "locale",
            Self::Clock => "clock",
            Self::Random => "random",
            Self::NetworkResponse => "network_response",
        }
    }
}

/// Restricted expression node in the Semantic IR.
///
/// Any unrecognized JavaScript construct lowers to [`ExprKind::Opaque`], which
/// conservatively forces JavaScript ownership and is never approximated.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExprKind {
    /// Pure IEEE-754 numeric literal.
    ConstNumber(f64),
    /// Pure boolean literal.
    ConstBool(bool),
    /// Pure string literal.
    ConstString(String),
    /// Reference to a typed local/parameter value.
    LocalRef(ValueId),
    /// Direct data-property read on a known IR object.
    PropertyRead {
        /// Receiver object handle.
        object: ObjectId,
        /// Property handle.
        property: PropertyId,
    },
    /// Unary numeric negation.
    UnaryNeg(ExprId),
    /// Binary numeric operation.
    Binary {
        /// Operator.
        op: NumericOp,
        /// Left operand.
        lhs: ExprId,
        /// Right operand.
        rhs: ExprId,
    },
    /// Unary `Math.*` operation.
    UnaryMath {
        /// Math operator.
        op: NumericOp,
        /// Argument expression.
        arg: ExprId,
    },
    /// Explicit read of an unbound runtime environment source (taints constant folding).
    UnboundRead {
        /// Unbound source category.
        source: UnboundSource,
        /// Source expression label (e.g. `"window.innerWidth"`, `"Math.random()"`).
        symbol: String,
    },
    /// Construction of a Three.js object (may advance `.id` counters).
    ConstructThree {
        /// Constructed class shape.
        shape: ObjectShape,
    },
    /// Call to a statically resolved known method/helper.
    CallKnown {
        /// Canonical target name.
        target: String,
        /// Evaluated arguments.
        args: Vec<ExprId>,
    },
    /// Opaque JavaScript expression outside the admitted subset.
    Opaque {
        /// Diagnostic description.
        description: String,
    },
}

/// Expression arena entry carrying type and source span.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrExpr {
    /// Expression kind.
    pub kind: ExprKind,
    /// Inferred numeric type.
    pub ty: NumericType,
    /// Exact source location.
    pub span: SourceSpan,
}

/// Restricted statement node in the Semantic IR.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StmtKind {
    /// Local binding assignment.
    AssignLocal {
        /// Destination local value.
        target: ValueId,
        /// Assigned expression.
        expr: ExprId,
    },
    /// Property write on an object (`obj.rotation.x = ...`).
    PropertyWrite {
        /// Target object.
        object: ObjectId,
        /// Written property.
        property: PropertyId,
        /// Assigned expression.
        expr: ExprId,
    },
    /// Bounded counted loop over `0..count_expr`.
    ForRangeLoop {
        /// Induction variable value.
        iter_var: ValueId,
        /// Upper bound expression.
        count_expr: ExprId,
        /// Ordered loop body statements.
        body: Vec<StmtId>,
    },
    /// Conditional branch (`if (cond) { then_body } else { else_body }`).
    Branch {
        /// Condition expression.
        condition: ExprId,
        /// Then-branch statements.
        then_body: Vec<StmtId>,
        /// Else-branch statements.
        else_body: Vec<StmtId>,
    },
    /// Statically resolved call statement (e.g. `renderer.render`, `effect.update`, `obj.updateMatrixWorld`).
    CallKnown {
        /// Canonical target symbol.
        target: String,
        /// Optional receiver object.
        receiver: Option<ObjectId>,
        /// Argument expressions.
        args: Vec<ExprId>,
    },
    /// Explicit observation boundary (forces materialization of covered writes).
    Observe {
        /// Observation record handle.
        observation: ObservationId,
    },
    /// Unrecognized or dynamic statement; forces JavaScript ownership.
    Opaque {
        /// Diagnostic description.
        description: String,
    },
}

/// Statement arena entry carrying source span.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrStmt {
    /// Statement kind.
    pub kind: StmtKind,
    /// Exact source location.
    pub span: SourceSpan,
}

/// Static import edge recorded on an IR module.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrImport {
    /// Raw import specifier (e.g. `"three"`, `"three/webgpu"`).
    pub specifier: String,
    /// Resolved target module identifier string, if present.
    pub resolved_id: String,
    /// Target `ModuleId` if resolved inside the module graph.
    pub target_module: Option<ModuleId>,
    /// Imported binding names (`local` <- `imported`).
    pub bindings: Vec<(String, String)>,
    /// Source span of the import declaration.
    pub span: SourceSpan,
}

/// Static module record ingested from `04.1`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrModule {
    /// Canonical module identifier/URL.
    pub id: String,
    /// Source file path.
    pub source_path: String,
    /// Content hash (`sha256:...`).
    pub content_hash: String,
    /// True if inline `<script type="module">` from HTML.
    pub is_inline: bool,
    /// True if module executes top-level side effects.
    pub has_top_level_side_effects: bool,
    /// True if module exports live mutable bindings.
    pub has_live_bindings: bool,
    /// Static imports declared by this module.
    pub imports: Vec<IrImport>,
    /// Unresolved/dynamic `import(...)` specifiers.
    pub dynamic_imports: Vec<String>,
    /// Prototype writes detected by ingestion (`Object.prototype.x = ...`).
    pub prototype_writes: Vec<String>,
    /// Declared classes (`(class_name, optional_super_class)`).
    pub classes: Vec<(String, Option<String>)>,
    /// Functions belonging to this module.
    pub functions: Vec<FunctionId>,
    /// Source span for module entry.
    pub span: SourceSpan,
}

/// Function record inside a module.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrFunction {
    /// Owning module.
    pub module: ModuleId,
    /// Function name (e.g. `"animate"`, `"updateCubes"`, `"init"`).
    pub name: String,
    /// True if originally `async` in source.
    pub is_async: bool,
    /// Parameters.
    pub params: Vec<ValueId>,
    /// Top-level ordered statements in the function body.
    pub body: Vec<StmtId>,
    /// Effects discovered in this function.
    pub effects: Vec<EffectId>,
    /// Observation boundaries reached by this function.
    pub observations: Vec<ObservationId>,
    /// Source span.
    pub span: SourceSpan,
}

/// Semantic object tracked by the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrObject {
    /// Human-readable label (variable or binding name).
    pub name: String,
    /// Owning module.
    pub module: ModuleId,
    /// Recognized Three.js shape or `Opaque`.
    pub shape: ObjectShape,
    /// Current ownership mode (defaults conservatively to `OwnerMode::Js`).
    pub owner_mode: OwnerMode,
    /// True if reference escapes to unknown external code/plugin.
    pub escaped: bool,
    /// True if a mutable sub-object alias (`const p = obj.position`) escaped.
    pub has_captured_alias: bool,
    /// True if a core method (`updateMatrixWorld`, `updateMatrix`, etc.) was replaced.
    pub has_replaced_method: bool,
    /// True if wrapped in a `Proxy` or getter/setter accessor trap.
    pub is_proxy_wrapped: bool,
    /// Source span of creation/binding.
    pub span: SourceSpan,
}

/// Property descriptor tracked for an IR object.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrProperty {
    /// Property path (e.g. `"rotation.x"`, `"position.y"`, `"instanceMatrix"`).
    pub path: String,
    /// Numeric type stored in this property.
    pub ty: NumericType,
    /// True if known to be an ordinary data property (not accessor/Proxy).
    pub is_ordinary_data_property: bool,
    /// True if writes flow into an `f32` GPU/attribute storage boundary.
    pub is_f32_boundary: bool,
    /// Source span.
    pub span: SourceSpan,
}

/// Typed value record (local variable or parameter).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrValue {
    /// Local name.
    pub name: String,
    /// Numeric type lattice element.
    pub ty: NumericType,
    /// Optional object alias if this value references an [`IrObject`].
    pub aliases_object: Option<ObjectId>,
    /// Source span.
    pub span: SourceSpan,
}

/// Effect classification entry (Plan §4.3).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EffectKind {
    /// Pure numeric computation with no observable side effect.
    PureNumeric,
    /// Property write covered by source-level write barriers/island contract.
    CoveredPropertyWrite {
        /// Written object.
        object: ObjectId,
        /// Written property.
        property: PropertyId,
    },
    /// Uncovered write through an escaped alias or unknown target.
    UncoveredEscapeWrite {
        /// Affected object.
        object: ObjectId,
        /// Rationale.
        reason: String,
    },
    /// User callback invocation imposing an ordered observation barrier.
    CallbackBarrier {
        /// Callback symbol or description.
        target: String,
    },
    /// Host/DOM/WebGPU/WebGL call.
    HostCall {
        /// Host target symbol.
        target: String,
    },
    /// Prototype mutation invalidating shape assumptions.
    PrototypeMutation {
        /// Mutated prototype target.
        target: String,
    },
    /// Dynamic code evaluation (`eval` / `new Function`).
    DynamicEval,
    /// Reflective access (`Reflect.*`, `with`, dynamic computed property).
    ReflectiveAccess {
        /// Access description.
        target: String,
    },
    /// Proxy-wrapped target where a guard could trigger observable traps.
    ProxyTrapRisk {
        /// Target object.
        object: ObjectId,
    },
}

/// Effect arena entry with owning function and source span.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrEffect {
    /// Owning function (if inside a function; `None` for module top-level).
    pub function: Option<FunctionId>,
    /// Effect classification.
    pub kind: EffectKind,
    /// Exact source span.
    pub span: SourceSpan,
}

/// Observation boundary classification (Plan §4.3, §5.10).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ObservationKind {
    /// `renderer.render(scene, camera)` or frame submission boundary.
    RenderBoundary,
    /// `onBeforeRender` / `onAfterRender` / user event callback.
    UserCallback,
    /// `Inspector` or `__THREE_DEVTOOLS__` inspection point.
    InspectorRead,
    /// Exported symbol or DOM readout boundary.
    DomOrExportRead,
    /// CPU-side geometry/attribute array observation (`position.array`, `toJSON`, raycast).
    CpuAttributeRead,
    /// `AudioListener.updateMatrixWorld()` observation.
    AudioListenerUpdate,
}

/// Observation arena entry.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrObservation {
    /// Observation boundary kind.
    pub kind: ObservationKind,
    /// Objects whose state is observed at this boundary.
    pub observed_objects: Vec<ObjectId>,
    /// Human-readable boundary label.
    pub label: String,
    /// Exact source span.
    pub span: SourceSpan,
}

/// Static resolution state of `forceWebGL` at a `WebGPURenderer` construction site.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ForceWebGlState {
    /// Statically proven `false` / absent.
    False,
    /// Statically proven `true` (must stay on exact backend).
    True,
    /// Dynamically computed (e.g. URL query parameter / Inspector toggle) — conservatively exact.
    Unresolved,
}

/// Renderer construction site extracted from the ingested module graph (Bead `63y.6`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RendererSite {
    /// Module containing this `new WebGPURenderer(...)` / `new WebGLRenderer(...)` site.
    pub module: ModuleId,
    /// Constructor identifier (`"WebGPURenderer"`, `"WebGLRenderer"`, or subclass name).
    pub constructor_name: String,
    /// Static resolution of `forceWebGL`.
    pub force_webgl: ForceWebGlState,
    /// True if an explicit canvas option was supplied.
    pub has_canvas_option: bool,
    /// Module-level opaque GL escape detected during ingestion.
    pub has_opaque_gl_escapes: bool,
    /// Direct native GL context access detected (`getContext()` / `gl.*`).
    pub has_native_context_access: bool,
    /// Unresolved native context access detected.
    pub has_unresolved_context_access: bool,
    /// True if the constructed renderer escapes to an unknown plugin or external consumer.
    pub escaped_to_unknown_plugin: bool,
    /// True if constructed via an unrecognized `Renderer`/`Backend` subclass.
    pub is_unknown_subclass: bool,
    /// Escape or native-contract evidence records `(label, span)` attached to this site's module.
    pub escape_spans: Vec<(String, SourceSpan)>,
    /// Exact source span of the construction expression.
    pub span: SourceSpan,
}

/// Complete typed, arena-backed Semantic IR for one ingested Three.js application.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SemanticIr {
    /// Bundle schema version verified at ingestion (`"1.0.0"`).
    pub schema_version: String,
    /// Application entry path.
    pub entry_path: String,
    /// Entry module IDs in deterministic order.
    pub root_modules: Vec<ModuleId>,
    /// Detected module-graph import cycles.
    pub cycles: Vec<Vec<String>>,
    /// Unbundled external module specifiers.
    pub external_modules: Vec<String>,
    /// Module arena.
    pub modules: IrArena<ModuleId, IrModule>,
    /// Function arena.
    pub functions: IrArena<FunctionId, IrFunction>,
    /// Object arena.
    pub objects: IrArena<ObjectId, IrObject>,
    /// Property arena.
    pub properties: IrArena<PropertyId, IrProperty>,
    /// Local/parameter value arena.
    pub values: IrArena<ValueId, IrValue>,
    /// Statement arena.
    pub stmts: IrArena<StmtId, IrStmt>,
    /// Expression arena.
    pub exprs: IrArena<ExprId, IrExpr>,
    /// Effect arena.
    pub effects: IrArena<EffectId, IrEffect>,
    /// Observation boundary arena.
    pub observations: IrArena<ObservationId, IrObservation>,
    /// Renderer construction site arena.
    pub renderer_sites: IrArena<SiteId, RendererSite>,
}

/// Deterministic summary snapshot of a [`SemanticIr`] (used for tests and `f3d inspect-graph`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IrSummary {
    /// Schema version.
    pub schema_version: String,
    /// Entry path.
    pub entry_path: String,
    /// Number of modules.
    pub module_count: usize,
    /// Number of static import edges.
    pub static_import_count: usize,
    /// Number of dynamic import edges.
    pub dynamic_import_count: usize,
    /// Number of import cycles.
    pub cycle_count: usize,
    /// Number of functions.
    pub function_count: usize,
    /// Number of semantic objects.
    pub object_count: usize,
    /// Number of properties.
    pub property_count: usize,
    /// Number of values.
    pub value_count: usize,
    /// Number of statements.
    pub stmt_count: usize,
    /// Number of expressions.
    pub expr_count: usize,
    /// Number of effects.
    pub effect_count: usize,
    /// Number of observation boundaries.
    pub observation_count: usize,
    /// Number of renderer construction sites.
    pub renderer_site_count: usize,
    /// Deterministic FNV-1a fingerprint of the normalized summary text.
    pub deterministic_hash: u64,
}

impl SemanticIr {
    /// Creates an empty Semantic IR for `entry_path`.
    pub fn new(entry_path: impl Into<String>) -> Self {
        Self {
            schema_version: String::from("1.0.0"),
            entry_path: entry_path.into(),
            root_modules: Vec::new(),
            cycles: Vec::new(),
            external_modules: Vec::new(),
            modules: IrArena::new(),
            functions: IrArena::new(),
            objects: IrArena::new(),
            properties: IrArena::new(),
            values: IrArena::new(),
            stmts: IrArena::new(),
            exprs: IrArena::new(),
            effects: IrArena::new(),
            observations: IrArena::new(),
            renderer_sites: IrArena::new(),
        }
    }

    /// Produces a deterministic human-readable IR summary dump (reproducible across runs).
    pub fn render_deterministic_dump(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "F3D SemanticIR v{} entry={}\n",
            self.schema_version, self.entry_path
        ));
        out.push_str(&format!(
            "counts: modules={} functions={} objects={} properties={} values={} stmts={} exprs={} effects={} observations={} renderer_sites={} cycles={}\n",
            self.modules.len(),
            self.functions.len(),
            self.objects.len(),
            self.properties.len(),
            self.values.len(),
            self.stmts.len(),
            self.exprs.len(),
            self.effects.len(),
            self.observations.len(),
            self.renderer_sites.len(),
            self.cycles.len(),
        ));
        for (mid, m) in self.modules.iter() {
            out.push_str(&format!(
                "  mod[{}]: id={} imports={} dyn_imports={} proto_writes={} classes={} hash={}\n",
                mid.0,
                m.id,
                m.imports.len(),
                m.dynamic_imports.len(),
                m.prototype_writes.len(),
                m.classes.len(),
                m.content_hash
            ));
        }
        for (oid, o) in self.objects.iter() {
            out.push_str(&format!(
                "  obj[{}]: name={} shape={} mode={:?} escaped={} alias={} replaced={} proxy={} span={}\n",
                oid.0,
                o.name,
                o.shape.label(),
                o.owner_mode,
                o.escaped,
                o.has_captured_alias,
                o.has_replaced_method,
                o.is_proxy_wrapped,
                o.span
            ));
        }
        for (sid, s) in self.renderer_sites.iter() {
            out.push_str(&format!(
                "  site[{}]: ctor={} force_webgl={:?} opaque_gl={} native_ctx={} unresolved_ctx={} plugin_escape={} unknown_sub={} span={}\n",
                sid.0,
                s.constructor_name,
                s.force_webgl,
                s.has_opaque_gl_escapes,
                s.has_native_context_access,
                s.has_unresolved_context_access,
                s.escaped_to_unknown_plugin,
                s.is_unknown_subclass,
                s.span
            ));
        }
        out
    }

    /// Computes a structured, deterministic [`IrSummary`] with FNV-1a 64-bit hash.
    pub fn summary(&self) -> IrSummary {
        let dump = self.render_deterministic_dump();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in dump.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let static_import_count: usize = self.modules.as_slice().iter().map(|m| m.imports.len()).sum();
        let dynamic_import_count: usize = self
            .modules
            .as_slice()
            .iter()
            .map(|m| m.dynamic_imports.len())
            .sum();
        IrSummary {
            schema_version: self.schema_version.clone(),
            entry_path: self.entry_path.clone(),
            module_count: self.modules.len(),
            static_import_count,
            dynamic_import_count,
            cycle_count: self.cycles.len(),
            function_count: self.functions.len(),
            object_count: self.objects.len(),
            property_count: self.properties.len(),
            value_count: self.values.len(),
            stmt_count: self.stmts.len(),
            expr_count: self.exprs.len(),
            effect_count: self.effects.len(),
            observation_count: self.observations.len(),
            renderer_site_count: self.renderer_sites.len(),
            deterministic_hash: h,
        }
    }
}

/// Helper to construct a zero-line fallback span for synthetic or file-level diagnostics.
pub fn file_span(file: impl Into<String>, line: u32, col: u32) -> SourceSpan {
    SourceSpan {
        file: file.into(),
        start_line: line,
        start_col: col,
        end_line: line,
        end_col: col,
    }
}

impl fmt::Display for IrSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SemanticIR v{} ({}) modules={} imports={} dyn={} cycles={} objects={} sites={} hash={:#018x}",
            self.schema_version,
            self.entry_path,
            self.module_count,
            self.static_import_count,
            self.dynamic_import_count,
            self.cycle_count,
            self.object_count,
            self.renderer_site_count,
            self.deterministic_hash
        )
    }
}
