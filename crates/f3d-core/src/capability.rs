//! Runtime device and browser capability record.
//!
//! Invariant: Capability records represent measured host parameters; unknown values
//! are represented explicitly as unknown and never fabricated or guessed.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

/// Complete measured host and WebGPU device capability snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CapabilityRecord {
    /// Host browser and OS identification (e.g. "Safari 20 / macOS 25").
    pub host_environment: String,
    /// Whether WebGPU is supported on this host.
    pub webgpu_supported: bool,
    /// GPU adapter information.
    pub adapter: AdapterInfo,
    /// Enforced WebGPU device limits, if probed and available.
    pub limits: Option<DeviceLimits>,
    /// Supported WGSL language feature set.
    pub wgsl_features: Vec<String>,
    /// Preferred canvas presentation format.
    pub preferred_canvas_format: String,
    /// Canvas color space (e.g. "srgb", "display-p3", or "unknown").
    pub color_space: String,
}

/// Schema version for exported [`CapabilityRecord`] JSON Schema documents.
pub const CAPABILITY_RECORD_SCHEMA_VERSION: &str = "1.0.0";

/// Exported JSON Schema (Draft 2020-12) for [`CapabilityRecord`].
///
/// `f3d-core` owns this schema so capability probes (03.7) and host records conform to one definition.
pub const CAPABILITY_RECORD_JSON_SCHEMA: &str = r#"{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://frankenthreed.dev/schemas/capability-record-1.0.0.json",
  "title": "CapabilityRecord",
  "description": "Measured host and WebGPU device capability snapshot. Unknown values stay explicitly unknown and are never fabricated.",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "host_environment",
    "webgpu_supported",
    "adapter",
    "limits",
    "wgsl_features",
    "preferred_canvas_format",
    "color_space"
  ],
  "properties": {
    "host_environment": { "type": "string", "minLength": 1 },
    "webgpu_supported": { "type": "boolean" },
    "adapter": {
      "type": "object",
      "additionalProperties": false,
      "required": ["vendor", "architecture", "device", "description", "is_fallback_adapter"],
      "properties": {
        "vendor": { "type": "string" },
        "architecture": { "type": "string" },
        "device": { "type": "string" },
        "description": { "type": "string" },
        "is_fallback_adapter": { "type": "boolean" }
      }
    },
    "limits": {
      "oneOf": [
        { "type": "null" },
        {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "max_texture_dimension_2d",
            "max_buffer_size",
            "max_bind_groups",
            "min_uniform_buffer_offset_alignment",
            "min_storage_buffer_offset_alignment",
            "max_compute_workgroup_storage_size"
          ],
          "properties": {
            "max_texture_dimension_2d": { "type": "integer", "minimum": 0 },
            "max_buffer_size": { "type": "integer", "minimum": 0 },
            "max_bind_groups": { "type": "integer", "minimum": 0 },
            "min_uniform_buffer_offset_alignment": { "type": "integer", "minimum": 1 },
            "min_storage_buffer_offset_alignment": { "type": "integer", "minimum": 1 },
            "max_compute_workgroup_storage_size": { "type": "integer", "minimum": 0 }
          }
        }
      ]
    },
    "wgsl_features": {
      "type": "array",
      "items": { "type": "string" }
    },
    "preferred_canvas_format": { "type": "string" },
    "color_space": { "type": "string" }
  }
}"#;

/// Returns the canonical JSON Schema document for [`CapabilityRecord`].
pub const fn capability_record_json_schema() -> &'static str {
    CAPABILITY_RECORD_JSON_SCHEMA
}

impl CapabilityRecord {
    /// Return an unknown / unprobed baseline capability record.
    pub fn unknown() -> Self {
        Self {
            host_environment: String::from("unknown"),
            webgpu_supported: false,
            adapter: AdapterInfo::unknown(),
            limits: None,
            wgsl_features: Vec::new(),
            preferred_canvas_format: String::from("unknown"),
            color_space: String::from("unknown"),
        }
    }

    /// Construct a [`CapabilityRecord`] from a host capability probe JSON object (e.g. `evidence/03.7/*_capabilities.json`).
    ///
    /// Preserves omitted/privacy-hidden fields explicitly as `"unknown"` and never invents WebGPU limits.
    #[cfg(feature = "serde")]
    pub fn from_probe_json(value: &serde_json::Value) -> Result<Self, crate::error::F3dError> {
        let obj = value
            .as_object()
            .ok_or_else(|| crate::error::F3dError::ManifestValidation {
                message: String::from("capability probe JSON must be an object"),
            })?;

        let browser_product = obj
            .get("browser")
            .and_then(|b| b.get("product"))
            .and_then(|v| v.as_str());
        let os_platform = obj
            .get("os")
            .and_then(|o| o.get("platform"))
            .and_then(|v| v.as_str());
        let os_version = obj
            .get("os")
            .and_then(|o| o.get("product_version"))
            .and_then(|v| v.as_str());

        let host_environment = match (browser_product, os_platform, os_version) {
            (Some(b), Some(p), Some(v)) => alloc::format!("{b} / {p} {v}"),
            (Some(b), Some(p), None) => alloc::format!("{b} / {p}"),
            (Some(b), None, _) => String::from(b),
            _ => String::from("unknown"),
        };

        let webgpu = obj.get("webgpu").and_then(|w| w.as_object());
        let webgpu_supported = webgpu
            .and_then(|w| w.get("available"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let str_or_unknown = |v: Option<&serde_json::Value>| -> String {
            v.and_then(|x| x.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| String::from("unknown"))
        };

        let adapter_obj = webgpu
            .and_then(|w| w.get("adapter_info"))
            .and_then(|a| a.as_object());
        let adapter = AdapterInfo {
            vendor: str_or_unknown(adapter_obj.and_then(|a| a.get("vendor"))),
            architecture: str_or_unknown(adapter_obj.and_then(|a| a.get("architecture"))),
            device: str_or_unknown(adapter_obj.and_then(|a| a.get("device"))),
            description: str_or_unknown(adapter_obj.and_then(|a| a.get("description"))),
            is_fallback_adapter: webgpu
                .and_then(|w| w.get("is_fallback_adapter"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };

        let limits = match (
            webgpu_supported,
            webgpu
                .and_then(|w| w.get("limits"))
                .and_then(|l| l.as_object()),
        ) {
            (true, Some(l)) => {
                let req_u32 = |key: &str| -> Result<u32, crate::error::F3dError> {
                    let raw = l.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
                        crate::error::F3dError::ManifestValidation {
                            message: alloc::format!("missing or invalid WebGPU limit '{key}'"),
                        }
                    })?;
                    u32::try_from(raw).map_err(|_| crate::error::F3dError::ManifestValidation {
                        message: alloc::format!("WebGPU limit '{key}' exceeds u32 range: {raw}"),
                    })
                };
                let req_u64 = |key: &str| -> Result<u64, crate::error::F3dError> {
                    l.get(key).and_then(|v| v.as_u64()).ok_or_else(|| {
                        crate::error::F3dError::ManifestValidation {
                            message: alloc::format!("missing or invalid WebGPU limit '{key}'"),
                        }
                    })
                };
                Some(DeviceLimits {
                    max_texture_dimension_2d: req_u32("maxTextureDimension2D")?,
                    max_buffer_size: req_u64("maxBufferSize")?,
                    max_bind_groups: req_u32("maxBindGroups")?,
                    min_uniform_buffer_offset_alignment: req_u32(
                        "minUniformBufferOffsetAlignment",
                    )?,
                    min_storage_buffer_offset_alignment: req_u32(
                        "minStorageBufferOffsetAlignment",
                    )?,
                    max_compute_workgroup_storage_size: req_u32("maxComputeWorkgroupStorageSize")?,
                })
            }
            _ => None,
        };

        let wgsl_features = webgpu
            .and_then(|w| w.get("wgsl_language_features"))
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let preferred_canvas_format =
            str_or_unknown(webgpu.and_then(|w| w.get("preferred_canvas_format")));
        let color_space = str_or_unknown(webgpu.and_then(|w| w.get("color_space")));

        Ok(Self {
            host_environment,
            webgpu_supported,
            adapter,
            limits,
            wgsl_features,
            preferred_canvas_format,
            color_space,
        })
    }
}

/// WebGPU adapter identification metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdapterInfo {
    /// Vendor name or ID string.
    pub vendor: String,
    /// Architecture name.
    pub architecture: String,
    /// Device name or ID.
    pub device: String,
    /// Human-readable driver/adapter description.
    pub description: String,
    /// True if the adapter is a CPU software rasterizer.
    pub is_fallback_adapter: bool,
}

impl AdapterInfo {
    /// Create an unknown adapter record.
    pub fn unknown() -> Self {
        Self {
            vendor: String::from("unknown"),
            architecture: String::from("unknown"),
            device: String::from("unknown"),
            description: String::from("unknown"),
            is_fallback_adapter: false,
        }
    }
}

/// Standard WebGPU resource and alignment limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeviceLimits {
    /// Maximum 2D texture width/height in pixels.
    pub max_texture_dimension_2d: u32,
    /// Maximum allocated buffer size in bytes.
    pub max_buffer_size: u64,
    /// Maximum bind groups bound at once.
    pub max_bind_groups: u32,
    /// Required byte alignment for dynamic uniform buffer offsets (usually 256).
    pub min_uniform_buffer_offset_alignment: u32,
    /// Required byte alignment for dynamic storage buffer offsets (usually 256).
    pub min_storage_buffer_offset_alignment: u32,
    /// Maximum compute workgroup storage size in bytes.
    pub max_compute_workgroup_storage_size: u32,
}

impl DeviceLimits {
    /// Default standard WebGPU limits per spec baseline.
    pub const fn default_webgpu_limits() -> Self {
        Self {
            max_texture_dimension_2d: 8192,
            max_buffer_size: 268435456, // 256 MiB
            max_bind_groups: 4,
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            max_compute_workgroup_storage_size: 16384,
        }
    }
}
