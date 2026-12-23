//! Typed reader converting `04.1` module-graph ingestion JSON (`tools/ingest/cli.mjs`)
//! into [`SemanticIr`] with strict schema-version validation and deterministic ordering
//! (Plan §6.1, §4.1; Bead `63y.1`).

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use f3d_core::error::SourceSpan;
use f3d_core::ownership::OwnerMode;

use crate::ir::{
    EffectKind, ForceWebGlState, IrEffect, IrImport, IrModule, IrObject, LightKind, ModuleId,
    ObjectShape, RendererSite, SemanticIr, file_span,
};

/// Expected schema version emitted by `tools/ingest/cli.mjs` (`04.1`).
pub const INGEST_BUNDLE_SCHEMA_VERSION: &str = "1.0.0";

/// Structured error returned when ingesting a malformed or version-mismatched bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BundleReadError {
    /// Input was not valid JSON.
    InvalidJson {
        /// Parser diagnostic.
        message: String,
    },
    /// Root JSON value was not an object.
    NotAnObject,
    /// A required top-level field was missing or had the wrong JSON type.
    MissingField {
        /// Field name.
        field: String,
    },
    /// Bundle `schema_version` does not match [`INGEST_BUNDLE_SCHEMA_VERSION`].
    UnsupportedSchemaVersion {
        /// Expected version (`"1.0.0"`).
        expected: String,
        /// Observed version string in the bundle.
        found: String,
    },
    /// A module entry inside `"modules"` was malformed.
    MalformedModule {
        /// Key of the offending module.
        module_id: String,
        /// Concrete reason.
        reason: String,
    },
    /// Internal IR arena exceeded `u32::MAX` entries.
    ArenaCapacityExceeded,
}

impl fmt::Display for BundleReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson { message } => write!(f, "invalid bundle JSON: {message}"),
            Self::NotAnObject => write!(f, "ingested module bundle root must be a JSON object"),
            Self::MissingField { field } => {
                write!(f, "ingested module bundle missing required field '{field}'")
            }
            Self::UnsupportedSchemaVersion { expected, found } => write!(
                f,
                "unsupported bundle schema_version '{found}' (expected '{expected}')"
            ),
            Self::MalformedModule { module_id, reason } => {
                write!(f, "malformed module '{module_id}': {reason}")
            }
            Self::ArenaCapacityExceeded => write!(f, "SemanticIr arena capacity exceeded"),
        }
    }
}

impl core::error::Error for BundleReadError {}

#[cfg(feature = "serde")]
fn parse_span(file: &str, val: Option<&serde_json::Value>) -> SourceSpan {
    let Some(obj) = val.and_then(|v| v.as_object()) else {
        return file_span(file, 1, 1);
    };
    let read_u32 = |parent: Option<&serde_json::Map<String, serde_json::Value>>, key: &str| {
        parent
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(1)
    };
    let start = obj.get("start").and_then(|v| v.as_object());
    let end = obj.get("end").and_then(|v| v.as_object());
    SourceSpan {
        file: String::from(file),
        start_line: read_u32(start, "line"),
        start_col: read_u32(start, "column"),
        end_line: read_u32(end, "line"),
        end_col: read_u32(end, "column"),
    }
}

#[cfg(feature = "serde")]
fn parse_force_webgl(site_obj: &serde_json::Map<String, serde_json::Value>) -> ForceWebGlState {
    if site_obj
        .get("force_webgl_unresolved")
        .or_else(|| site_obj.get("forceWebGLUnresolved"))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return ForceWebGlState::Unresolved;
    }
    match site_obj
        .get("force_webgl")
        .or_else(|| site_obj.get("forceWebGL"))
    {
        Some(serde_json::Value::Bool(true)) => ForceWebGlState::True,
        Some(serde_json::Value::Bool(false)) | Some(serde_json::Value::Null) | None => {
            ForceWebGlState::False
        }
        Some(serde_json::Value::String(s)) if s == "true" => ForceWebGlState::True,
        Some(serde_json::Value::String(s)) if s == "false" => ForceWebGlState::False,
        _ => ForceWebGlState::Unresolved,
    }
}

#[cfg(feature = "serde")]
type ModuleMap = serde_json::Map<String, serde_json::Value>;

// Match tools/ingest/renderer_build_identity.mjs on the original ingestion graph.
// Keep URLs distinct even when two installations have identical bytes.
#[cfg(feature = "serde")]
fn pinned_build(id: &str, modules: &ModuleMap) -> bool {
    let path = id.split(['?', '#']).next().unwrap_or_default();
    let Some((root, name)) = path.rsplit_once("/build/") else {
        return false;
    };
    if !root.starts_with("file:") {
        return false;
    }
    let Some(module) = modules.get(id) else {
        return false;
    };
    let Some(hash) = module["content_hash"]
        .as_str()
        .and_then(|s| s.strip_prefix("sha256:"))
    else {
        return false;
    };
    let Some(imports) = module["static_imports"].as_array() else {
        return false;
    };
    if module["analysis_complete"] == false
        || !module["dynamic_imports"]
            .as_array()
            .is_some_and(Vec::is_empty)
        || !include_str!("../../../evidence/01.1/build_sha256.txt")
            .lines()
            .any(|line| line.split_once("  build/") == Some((hash, name)))
    {
        return false;
    }
    // Only these fixed edges can recurse, at most TSL -> WebGPU -> core.
    let (specifier, sibling) = match name {
        "three.core.js" => return imports.is_empty(),
        "three.module.js" | "three.webgpu.js" | "three.webgpu.nodes.js" => {
            ("./three.core.js", "three.core.js")
        }
        "three.tsl.js" => ("three/webgpu", "three.webgpu.js"),
        _ => return false,
    };
    let target = format!("{root}/build/{sibling}");
    !imports.is_empty()
        && imports.iter().all(|imp| {
            imp["specifier"] == specifier && imp["resolved_id"].as_str() == Some(target.as_str())
        })
        && pinned_build(&target, modules)
}

#[cfg(feature = "serde")]
fn pinned_marching_cubes(id: &str, modules: &ModuleMap) -> bool {
    // r186 examples/jsm/objects/MarchingCubes.js, git blob 29a405be3eae.
    const PIN: &str = "sha256:fe9c6ace2c079bf540befd164ce492de98c820d8b86a722b1060833d42ad9c80";
    let Some(module) = modules.get(id) else {
        return false;
    };
    let Some([dep]) = module["static_imports"].as_array().map(Vec::as_slice) else {
        return false;
    };
    module["content_hash"] == PIN
        && module["analysis_complete"] != false
        && module["dynamic_imports"]
            .as_array()
            .is_some_and(Vec::is_empty)
        && dep["specifier"] == "three"
        && dep["resolved_id"].as_str().is_some_and(|target| {
            !target
                .split(['?', '#'])
                .next()
                .unwrap_or_default()
                .ends_with("/three.tsl.js")
                && pinned_build(target, modules)
        })
}

#[cfg(feature = "serde")]
fn is_renderer_or_backend_super(super_name: &str) -> bool {
    matches!(
        super_name,
        "WebGLRenderer"
            | "WebGPURenderer"
            | "Renderer"
            | "Backend"
            | "WebGPUBackend"
            | "WebGLBackend"
            | "THREE.WebGLRenderer"
            | "THREE.WebGPURenderer"
            | "THREE.Renderer"
    )
}

/// Parses a `04.1` `tools/ingest/cli.mjs` module-graph JSON string into a deterministic [`SemanticIr`].
///
/// Rejects schema-version mismatches and malformed inputs with structured [`BundleReadError`]
/// without panicking. Module map entries are ingested in deterministic lexicographic order so
/// `ModuleId`s and IR summaries are reproducible across hosts and runs.
#[cfg(feature = "serde")]
pub fn read_ingested_bundle_json(raw_json: &str) -> Result<SemanticIr, BundleReadError> {
    let parsed: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|e| BundleReadError::InvalidJson {
            message: format!("{e}"),
        })?;
    read_ingested_bundle_value(&parsed)
}

/// Parses an already-deserialized `serde_json::Value` representing a `04.1` module-graph bundle.
#[cfg(feature = "serde")]
pub fn read_ingested_bundle_value(
    value: &serde_json::Value,
) -> Result<SemanticIr, BundleReadError> {
    let root = value.as_object().ok_or(BundleReadError::NotAnObject)?;

    let schema_version = root
        .get("schema_version")
        .and_then(|v| v.as_str())
        .ok_or_else(|| BundleReadError::MissingField {
            field: String::from("schema_version"),
        })?;
    if schema_version != INGEST_BUNDLE_SCHEMA_VERSION {
        return Err(BundleReadError::UnsupportedSchemaVersion {
            expected: String::from(INGEST_BUNDLE_SCHEMA_VERSION),
            found: String::from(schema_version),
        });
    }

    let entry_path = root
        .get("entry_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| BundleReadError::MissingField {
            field: String::from("entry_path"),
        })?;

    let modules_obj = root
        .get("modules")
        .and_then(|v| v.as_object())
        .ok_or_else(|| BundleReadError::MissingField {
            field: String::from("modules"),
        })?;

    let mut ir = SemanticIr::new(entry_path);
    ir.schema_version = String::from(schema_version);

    if let Some(ext) = root.get("external_modules").and_then(|v| v.as_array()) {
        for e in ext {
            if let Some(s) = e.as_str() {
                ir.external_modules.push(String::from(s));
            }
        }
    }

    if let Some(cycles) = root.get("cycles").and_then(|v| v.as_array()) {
        for cyc in cycles {
            if let Some(arr) = cyc.as_array() {
                let items: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                if !items.is_empty() {
                    ir.cycles.push(items);
                }
            }
        }
    }

    // Deterministic lexicographic ordering across module map keys.
    let mut sorted_keys: Vec<&String> = modules_obj.keys().collect();
    sorted_keys.sort();

    // Pass 1: allocate ModuleIds so static imports can resolve target ModuleIds cleanly.
    let mut id_by_key: BTreeMap<&str, ModuleId> = BTreeMap::new();
    for &key in &sorted_keys {
        let mod_val = &modules_obj[key];
        let mod_obj = mod_val
            .as_object()
            .ok_or_else(|| BundleReadError::MalformedModule {
                module_id: key.clone(),
                reason: String::from("module record must be a JSON object"),
            })?;
        let source_path = mod_obj
            .get("source_path")
            .and_then(|v| v.as_str())
            .unwrap_or(key.as_str());
        let content_hash = mod_obj
            .get("content_hash")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let is_inline = mod_obj
            .get("is_inline")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_top_level_side_effects = mod_obj
            .get("has_top_level_side_effects")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_live_bindings = mod_obj
            .get("has_live_bindings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let dynamic_imports: Vec<String> = mod_obj
            .get("dynamic_imports")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|d| {
                        d.as_str()
                            .or_else(|| d.get("specifier").and_then(|s| s.as_str()))
                            .or_else(|| d.get("raw").and_then(|s| s.as_str()))
                            .map(String::from)
                            // Finite selectors and open imports have no single
                            // specifier. Preserve one record per import site,
                            // including candidates and any runtime fallback.
                            .or_else(|| d.get("classification")?.as_str().map(|_| d.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut prototype_writes = Vec::new();
        let is_upstream_lib = pinned_build(key, modules_obj);
        if let Some(writes) = mod_obj.get("prototype_writes").and_then(|v| v.as_array()) {
            for write in writes {
                let target = if let (Some(cls), Some(prop)) = (
                    write
                        .get("class_name")
                        .or_else(|| write.get("className"))
                        .and_then(|v| v.as_str()),
                    write
                        .get("property_name")
                        .or_else(|| write.get("propertyName"))
                        .and_then(|v| v.as_str()),
                ) {
                    format!("{cls}.prototype.{prop}")
                } else if let Some(s) = write.as_str().or_else(|| {
                    write
                        .get("target")
                        .or_else(|| write.get("property"))
                        .and_then(|v| v.as_str())
                }) {
                    String::from(s)
                } else {
                    continue;
                };
                if !is_upstream_lib {
                    ir.effects
                        .push(IrEffect {
                            function: None,
                            kind: EffectKind::PrototypeMutation {
                                target: target.clone(),
                            },
                            span: parse_span(
                                source_path,
                                write.get("source_span").or_else(|| write.get("sourceSpan")),
                            ),
                        })
                        .ok_or(BundleReadError::ArenaCapacityExceeded)?;
                }
                prototype_writes.push(target);
            }
        }

        let classes: Vec<(String, Option<String>)> = mod_obj
            .get("classes")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|c| {
                        if let Some(s) = c.as_str() {
                            Some((String::from(s), None))
                        } else if let Some(obj) = c.as_object() {
                            let name =
                                obj.get("name").and_then(|n| n.as_str()).map(String::from)?;
                            let super_cls = obj
                                .get("super_class")
                                .or_else(|| obj.get("superClass"))
                                .and_then(|s| s.as_str())
                                .map(String::from);
                            Some((name, super_cls))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mid = ir
            .modules
            .push(IrModule {
                id: key.clone(),
                source_path: String::from(source_path),
                content_hash: String::from(content_hash),
                is_inline,
                has_top_level_side_effects,
                has_live_bindings,
                imports: Vec::new(),
                dynamic_imports,
                prototype_writes,
                classes,
                functions: Vec::new(),
                span: file_span(source_path, 1, 1),
            })
            .ok_or(BundleReadError::ArenaCapacityExceeded)?;
        id_by_key.insert(key.as_str(), mid);
    }

    // Record root entry ModuleIds.
    if let Some(roots) = root.get("root_entries").and_then(|v| v.as_array()) {
        for r in roots {
            if let Some(key) = r.as_str() {
                if let Some(&mid) = id_by_key.get(key) {
                    ir.root_modules.push(mid);
                }
            }
        }
    }

    // Pass 2: populate static imports, recognized objects, and renderer sites.
    for &key in &sorted_keys {
        let mid = id_by_key[key.as_str()];
        let mod_obj = modules_obj[key]
            .as_object()
            .expect("validated object in pass 1");
        let source_path = ir
            .modules
            .get(mid)
            .map(|m| m.source_path.clone())
            .unwrap_or_default();

        let is_upstream_lib = pinned_build(key, modules_obj);
        // Static imports
        let mut parsed_imports = Vec::new();
        if let Some(imps) = mod_obj.get("static_imports").and_then(|v| v.as_array()) {
            for imp in imps {
                let Some(imp_obj) = imp.as_object() else {
                    continue;
                };
                let specifier = imp_obj
                    .get("specifier")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let resolved_id = imp_obj
                    .get("resolved_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let target_module = id_by_key.get(resolved_id).copied();
                let span = parse_span(&source_path, imp_obj.get("source_span"));
                let bindings: Vec<(String, String)> = imp_obj
                    .get("imported_bindings")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|b| {
                                let bo = b.as_object()?;
                                let local = bo.get("local")?.as_str()?;
                                let imported = bo.get("imported")?.as_str()?;
                                Some((String::from(local), String::from(imported)))
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                // Recognize known Three.js addon / tool shapes directly from pinned imports.
                if specifier.ends_with("objects/MarchingCubes.js")
                    || resolved_id.ends_with("/examples/jsm/objects/MarchingCubes.js")
                {
                    let pinned_unmodified = pinned_marching_cubes(resolved_id, modules_obj);
                    let _ = ir.objects.push(IrObject {
                        name: String::from("MarchingCubes"),
                        module: mid,
                        shape: ObjectShape::MarchingCubes { pinned_unmodified },
                        owner_mode: OwnerMode::Js,
                        escaped: false,
                        has_captured_alias: false,
                        has_replaced_method: false,
                        is_proxy_wrapped: false,
                        span: span.clone(),
                    });
                } else if specifier.contains("Inspector") || resolved_id.contains("/inspector/") {
                    let _ = ir.objects.push(IrObject {
                        name: String::from("Inspector"),
                        module: mid,
                        shape: ObjectShape::Inspector,
                        owner_mode: OwnerMode::Js,
                        escaped: true,
                        has_captured_alias: false,
                        has_replaced_method: false,
                        is_proxy_wrapped: false,
                        span: span.clone(),
                    });
                } else if specifier.contains("/controls/") || specifier.contains("lil-gui") {
                    let _ = ir.objects.push(IrObject {
                        name: String::from(specifier),
                        module: mid,
                        shape: ObjectShape::Controls,
                        owner_mode: OwnerMode::Js,
                        escaped: false,
                        has_captured_alias: false,
                        has_replaced_method: false,
                        is_proxy_wrapped: false,
                        span: span.clone(),
                    });
                } else if !is_upstream_lib {
                    for (local, imported) in &bindings {
                        if let Some(kind) = LightKind::from_three_symbol(imported) {
                            let _ = ir.objects.push(IrObject {
                                name: local.clone(),
                                module: mid,
                                shape: ObjectShape::Light {
                                    kind,
                                    casts_shadow: false,
                                },
                                owner_mode: OwnerMode::Js,
                                escaped: false,
                                has_captured_alias: false,
                                has_replaced_method: false,
                                is_proxy_wrapped: false,
                                span: span.clone(),
                            });
                        }
                    }
                }

                parsed_imports.push(IrImport {
                    specifier: String::from(specifier),
                    resolved_id: String::from(resolved_id),
                    target_module,
                    bindings,
                    span,
                });
            }
        }
        if let Some(m) = ir.modules.get_mut(mid) {
            m.imports = parsed_imports;
        }

        let mut unknown_renderer_subclasses: Vec<String> = Vec::new();
        if !is_upstream_lib {
            let classes = ir.modules.get(mid).expect("valid mid").classes.clone();
            for (cls_name, super_opt) in classes {
                if let Some(sup) = super_opt {
                    if is_renderer_or_backend_super(&sup) {
                        unknown_renderer_subclasses.push(cls_name.clone());
                        let _ = ir.objects.push(IrObject {
                            name: cls_name.clone(),
                            module: mid,
                            shape: ObjectShape::UnknownRendererSubclass(cls_name),
                            owner_mode: OwnerMode::Js,
                            escaped: true,
                            has_captured_alias: false,
                            has_replaced_method: false,
                            is_proxy_wrapped: false,
                            span: file_span(&source_path, 1, 1),
                        });
                    }
                }
            }
        }

        // Routing facts & renderer construction sites
        let routing_facts = mod_obj
            .get("routing_facts")
            .or_else(|| mod_obj.get("routingFacts"))
            .and_then(|v| v.as_object());
        let has_opaque_gl_escapes = routing_facts
            .and_then(|rf| {
                rf.get("has_opaque_gl_escapes")
                    .or_else(|| rf.get("hasOpaqueGLEscapes"))
            })
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_native_context_access = routing_facts
            .and_then(|rf| {
                rf.get("has_native_context_access")
                    .or_else(|| rf.get("hasNativeContextAccess"))
            })
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let has_unresolved_context_access = routing_facts
            .and_then(|rf| {
                rf.get("has_unresolved_context_access")
                    .or_else(|| rf.get("hasUnresolvedContextAccess"))
            })
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let sites_arr = mod_obj
            .get("renderer_construction_sites")
            .or_else(|| mod_obj.get("rendererConstructionSites"))
            .or_else(|| {
                routing_facts.and_then(|rf| {
                    rf.get("renderer_construction_sites")
                        .or_else(|| rf.get("rendererConstructionSites"))
                })
            })
            .and_then(|v| v.as_array());

        let escape_spans: Vec<(String, SourceSpan)> = routing_facts
            .and_then(|rf| rf.get("escapes"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| {
                        let eo = e.as_object()?;
                        let kind = eo.get("type").and_then(|v| v.as_str()).unwrap_or("escape");
                        let detail = eo
                            .get("reason")
                            .or_else(|| eo.get("method"))
                            .or_else(|| eo.get("classification"))
                            .and_then(|v| v.as_str());
                        let label = match detail {
                            Some(d) => format!("{kind}:{d}"),
                            None => String::from(kind),
                        };
                        let span = parse_span(
                            &source_path,
                            eo.get("source_span").or_else(|| eo.get("sourceSpan")),
                        );
                        Some((label, span))
                    })
                    .collect()
            })
            .unwrap_or_default();

        if let Some(sites) = sites_arr {
            for site in sites {
                let Some(so) = site.as_object() else {
                    continue;
                };
                let constructor_name = so
                    .get("constructor_name")
                    .or_else(|| so.get("constructorName"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("UnknownRenderer");
                let force_webgl = parse_force_webgl(so);
                let has_canvas_option = so
                    .get("canvas_option")
                    .or_else(|| so.get("canvasOption"))
                    .is_some_and(|v| !v.is_null());
                let span = parse_span(
                    &source_path,
                    so.get("source_span").or_else(|| so.get("sourceSpan")),
                );
                let is_unknown_subclass = unknown_renderer_subclasses
                    .iter()
                    .any(|s| s == constructor_name)
                    || (!matches!(constructor_name, "WebGPURenderer" | "WebGLRenderer"));
                let escaped_to_unknown_plugin = so
                    .get("escaped_to_unknown_plugin")
                    .or_else(|| so.get("escapedToUnknownPlugin"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    || escape_spans
                        .iter()
                        .any(|(label, _)| label.contains("opaque-call-argument"));

                let _ = ir.renderer_sites.push(RendererSite {
                    module: mid,
                    constructor_name: String::from(constructor_name),
                    force_webgl,
                    has_canvas_option,
                    has_opaque_gl_escapes,
                    has_native_context_access,
                    has_unresolved_context_access,
                    escaped_to_unknown_plugin,
                    is_unknown_subclass,
                    escape_spans: escape_spans.clone(),
                    span,
                });
            }
        }
    }

    Ok(ir)
}
