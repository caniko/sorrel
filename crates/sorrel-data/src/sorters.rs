//! Sorter capabilities and parameter defaults shared by bounded rerun frontends.

use std::{fmt, str::FromStr};

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Map, Value};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SorterId {
    #[default]
    Lupin,
    Kilosort4,
    Dartsort,
    VanillaSort,
    RtSort,
    SpykingCircus2,
    Tridesclous2,
    MountainSort5,
    Simple,
}

impl SorterId {
    pub const ALL: [Self; 9] = [
        Self::Lupin,
        Self::Kilosort4,
        Self::Dartsort,
        Self::VanillaSort,
        Self::RtSort,
        Self::SpykingCircus2,
        Self::Tridesclous2,
        Self::MountainSort5,
        Self::Simple,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lupin => "lupin",
            Self::Kilosort4 => "kilosort4",
            Self::Dartsort => "dartsort",
            Self::VanillaSort => "vanillasort",
            Self::RtSort => "rtsort",
            Self::SpykingCircus2 => "spykingcircus2",
            Self::Tridesclous2 => "tridesclous2",
            Self::MountainSort5 => "mountainsort5",
            Self::Simple => "simple",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Lupin => "Lupin",
            Self::Kilosort4 => "Kilosort4",
            Self::Dartsort => "DARTsort",
            Self::VanillaSort => "VanillaSort",
            Self::RtSort => "RT-Sort",
            Self::SpykingCircus2 => "Spyking Circus 2",
            Self::Tridesclous2 => "Tridesclous 2",
            Self::MountainSort5 => "MountainSort5",
            Self::Simple => "Simple",
        }
    }

    pub const fn spec(self) -> SorterSpec {
        use GpuSupport::{CpuOnly, OptionalGpu, RequiredGpu};
        let base = SorterSpec {
            id: self,
            gpu_support: CpuOnly,
            supports_cuda: false,
            supports_rocm: false,
            supports_mps: false,
            requires_locations: false,
            min_contacts_per_shank: 1,
            min_sample_rate_hz: None,
            nix_env_hint: None,
        };
        let torch_cuda = SorterSpec {
            gpu_support: OptionalGpu,
            supports_cuda: true,
            ..base
        };
        match self {
            Self::Lupin => SorterSpec {
                supports_rocm: true,
                supports_mps: true,
                nix_env_hint: Some("lupin-cuda / lupin-rocm / lupin-mps / lupin-cpu"),
                ..torch_cuda
            },
            Self::Kilosort4 => SorterSpec {
                supports_rocm: true,
                requires_locations: true,
                ..torch_cuda
            },
            Self::Dartsort => SorterSpec {
                supports_rocm: true,
                ..torch_cuda
            },
            Self::VanillaSort => SorterSpec {
                requires_locations: true,
                min_contacts_per_shank: 4,
                min_sample_rate_hz: Some(12_000.0),
                ..torch_cuda
            },
            Self::RtSort => SorterSpec {
                gpu_support: RequiredGpu,
                ..torch_cuda
            },
            Self::MountainSort5 | Self::SpykingCircus2 | Self::Tridesclous2 | Self::Simple => base,
        }
    }
}

impl fmt::Display for SorterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SorterId {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|id| id.as_str() == name)
            .ok_or_else(|| {
                format!(
                    "unsupported sorter {name:?}; MATLAB and pre-Kilosort-4 sorters are excluded"
                )
            })
    }
}

/// Requested or resolved backend. `Auto` is only a request, never a resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ComputeDevice {
    #[default]
    Auto,
    Cpu,
    Cuda(Option<u32>),
    Rocm(Option<u32>),
    Mps,
}

impl ComputeDevice {
    pub fn torch_device_str(&self) -> Option<String> {
        Some(match self {
            Self::Auto => return None,
            Self::Rocm(index) => Self::Cuda(*index).to_string(),
            _ => self.to_string(),
        })
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(None) => f.write_str("cuda"),
            Self::Cuda(Some(index)) => write!(f, "cuda:{index}"),
            Self::Rocm(None) => f.write_str("rocm"),
            Self::Rocm(Some(index)) => write!(f, "rocm:{index}"),
            Self::Mps => f.write_str("mps"),
        }
    }
}

impl FromStr for ComputeDevice {
    type Err = String;

    fn from_str(device: &str) -> Result<Self, Self::Err> {
        let error = || {
            format!(
                "invalid compute device {device:?}; expected auto, cpu, cuda[:index], rocm[:index], or mps"
            )
        };
        Ok(match device {
            "auto" => Self::Auto,
            "cpu" => Self::Cpu,
            "cuda" => Self::Cuda(None),
            "rocm" => Self::Rocm(None),
            "mps" => Self::Mps,
            _ => {
                let (backend, index) = device.split_once(':').ok_or_else(error)?;
                if !index.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(error());
                }
                let index = index.parse().map_err(|_| error())?;
                match backend {
                    "cuda" => Self::Cuda(Some(index)),
                    "rocm" => Self::Rocm(Some(index)),
                    _ => return Err(error()),
                }
            }
        })
    }
}

impl Serialize for ComputeDevice {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ComputeDevice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DeviceVisitor;
        impl de::Visitor<'_> for DeviceVisitor {
            type Value = ComputeDevice;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a compute device string")
            }

            fn visit_str<E: de::Error>(self, device: &str) -> Result<Self::Value, E> {
                device.parse().map_err(E::custom)
            }
        }
        deserializer.deserialize_str(DeviceVisitor)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreprocessingOwner {
    /// Pass the raw crop through, marking the recording if it is already high-passed.
    #[default]
    Sorter,
    /// High-pass at 300 Hz and apply global median referencing in the Sorrel sidecar.
    Sorrel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSupport {
    CpuOnly,
    OptionalGpu,
    RequiredGpu,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SorterSpec {
    pub id: SorterId,
    pub gpu_support: GpuSupport,
    pub supports_cuda: bool,
    pub supports_rocm: bool,
    pub supports_mps: bool,
    pub requires_locations: bool,
    pub min_contacts_per_shank: usize,
    /// When present, the recording's sample rate must strictly exceed this value.
    pub min_sample_rate_hz: Option<f64>,
    pub nix_env_hint: Option<&'static str>,
}

impl SorterSpec {
    pub fn validate_device(self, device: ComputeDevice) -> Result<(), String> {
        let supported = match device {
            ComputeDevice::Auto => true,
            ComputeDevice::Cpu => self.gpu_support != GpuSupport::RequiredGpu,
            ComputeDevice::Cuda(_) => self.supports_cuda,
            ComputeDevice::Rocm(_) => self.supports_rocm,
            ComputeDevice::Mps => self.supports_mps,
        };
        if supported {
            Ok(())
        } else {
            Err(format!(
                "{} does not support compute device {device}",
                self.id
            ))
        }
    }

    /// Compute crop-specific defaults, then recursively merge user overrides.
    /// Rebuild with the concrete device after resolving an `Auto` request.
    pub fn build_effective_params(
        self,
        device: ComputeDevice,
        owner: PreprocessingOwner,
        already_highpassed: bool,
        n_channels: usize,
        duration_sec: f64,
        user_overrides: &Value,
    ) -> Result<Value, String> {
        self.validate_device(device)?;
        let overrides = user_overrides
            .as_object()
            .ok_or("sorter parameters must be a JSON object")?;
        let check = |key, expected: &Value| check_owned_param(overrides.get(key), key, expected);
        let preprocess = owner == PreprocessingOwner::Sorter && !already_highpassed;
        if self.id == SorterId::VanillaSort && !preprocess {
            return Err("VanillaSort cannot disable its internal filter; use raw, unfiltered traces with --preprocessing sorter".into());
        }
        let short = duration_sec < 60.0;
        let mut params = Map::new();
        match self.id {
            SorterId::Lupin => {
                let matching_engine = overrides.get("template_matching_engine");
                if matching_engine.is_some_and(|engine| engine == "sorrel-wobble") {
                    return Err("Lupin template_matching_engine sorrel-wobble is reserved".into());
                }
                let job_overrides = object_override(overrides, "job_kwargs")?;
                check("apply_preprocessing", &json!(preprocess))?;
                params.insert("apply_preprocessing".into(), json!(preprocess));
                if short {
                    params.insert("apply_motion_correction".into(), json!(false));
                }
                let matching_overrides = object_override(overrides, "template_matching_kwargs")?;
                if let Some(torch) = device.torch_device_str() {
                    let torch = json!(torch);
                    check_owned_param(
                        matching_overrides.and_then(|m| m.get("torch_device")),
                        "torch_device",
                        &torch,
                    )?;
                    let mut matching = json!({"torch_device": torch});
                    if device != ComputeDevice::Cpu {
                        if matching_engine.is_some_and(|engine| engine != "wobble") {
                            return Err(
                                "Lupin GPU execution requires the Wobble matching engine".into()
                            );
                        }
                        check_owned_param(
                            matching_overrides.and_then(|m| m.get("engine")),
                            "engine",
                            &json!("torch"),
                        )?;
                        check_owned_param(
                            job_overrides.and_then(|j| j.get("n_jobs")),
                            "n_jobs",
                            &json!(1),
                        )?;
                        matching["engine"] = json!("torch");
                        params.insert("job_kwargs".into(), json!({"n_jobs": 1}));
                    }
                    params.insert("template_matching_kwargs".into(), matching);
                }
            }
            SorterId::Kilosort4 => {
                let torch = json!(device.torch_device_str().unwrap_or_else(|| "auto".into()));
                if device != ComputeDevice::Auto {
                    check("torch_device", &torch)?;
                }
                params.insert("torch_device".into(), torch);
                if short || n_channels < 16 {
                    params.insert("do_correction".into(), json!(false));
                }
                check("skip_kilosort_preprocessing", &json!(!preprocess))?;
                params.insert("skip_kilosort_preprocessing".into(), json!(!preprocess));
                if !preprocess {
                    check("do_CAR", &json!(false))?;
                    params.insert("do_CAR".into(), json!(false));
                }
            }
            SorterId::Dartsort => {
                if let Some(torch) = device.torch_device_str() {
                    let torch = json!(torch);
                    check("device", &torch)?;
                    params.insert("device".into(), torch);
                }
                // High-pass and referencing do not standardize the recording.
                // Keep DARTsort's standardization, but skip its filter and CMR.
                check("already_preprocessed", &json!("no"))?;
                params.insert("already_preprocessed".into(), json!("no"));
                if !preprocess {
                    check("preprocessing", &json!("standardize"))?;
                    params.insert("preprocessing".into(), json!("standardize"));
                }
            }
            SorterId::VanillaSort | SorterId::RtSort => {
                let torch = device.torch_device_str().unwrap_or_else(|| {
                    // RT-Sort only supports CUDA; runtime still has to verify it.
                    if self.id == SorterId::RtSort {
                        "cuda"
                    } else {
                        "auto"
                    }
                    .into()
                });
                let torch = json!(torch);
                if device != ComputeDevice::Auto {
                    check("device", &torch)?;
                }
                params.insert("device".into(), torch);
            }
            SorterId::SpykingCircus2 | SorterId::Tridesclous2 | SorterId::Simple => {
                check("apply_preprocessing", &json!(preprocess))?;
                params.insert("apply_preprocessing".into(), json!(preprocess));
                if self.id == SorterId::SpykingCircus2 {
                    params.insert("apply_whitening".into(), json!(true));
                }
            }
            SorterId::MountainSort5 => {
                check("filter", &json!(preprocess))?;
                params.insert("filter".into(), json!(preprocess));
                params.insert("whiten".into(), json!(true));
            }
        }
        merge_params(&mut params, overrides);
        Ok(Value::Object(params))
    }
}

fn object_override<'a>(
    overrides: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a Map<String, Value>>, String> {
    overrides
        .get(key)
        .map(|value| {
            value
                .as_object()
                .ok_or_else(|| format!("{key} must be an object"))
        })
        .transpose()
}

fn check_owned_param(value: Option<&Value>, key: &str, expected: &Value) -> Result<(), String> {
    if value.is_some_and(|value| value != expected) {
        return Err(format!(
            "sorter parameter {key} conflicts with the requested device or preprocessing owner"
        ));
    }
    Ok(())
}

fn merge_params(params: &mut Map<String, Value>, overrides: &Map<String, Value>) {
    for (key, value) in overrides {
        if let Some(slot) = params.get_mut(key) {
            match (slot, value) {
                (Value::Object(dst), Value::Object(src)) => merge_params(dst, src),
                (slot, value) => slot.clone_from(value),
            }
        } else {
            params.insert(key.clone(), value.clone());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRuntimeInfo {
    pub backend: String,
    pub available: bool,
    pub device_count: usize,
    pub devices: Vec<String>,
    pub torch_version: Option<String>,
    pub cuda_version: Option<String>,
    pub hip_version: Option<String>,
    pub mps_available: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SorterAvailability {
    pub sorter: SorterId,
    pub available: bool,
    pub version: Option<String>,
    pub supported_devices: Vec<ComputeDevice>,
    pub resolved_auto_device: Option<ComputeDevice>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_executable: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spikeinterface_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuRuntimeInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SorterProbeReport {
    pub python_executable: Option<String>,
    pub python_version: Option<String>,
    pub spikeinterface_version: Option<String>,
    #[serde(default)]
    pub gpu: Option<GpuRuntimeInfo>,
    pub sorters: Vec<SorterAvailability>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectable_sorters_have_distinct_display_names() {
        let mut names = std::collections::BTreeSet::new();
        for sorter in SorterId::ALL {
            let name = sorter.display_name();
            assert!(!name.trim().is_empty());
            assert!(names.insert(name), "duplicate sorter display name: {name}");
        }
    }

    #[test]
    fn sorter_wire_ids_are_exact_and_exclude_legacy_sorters() {
        let names = [
            "lupin",
            "kilosort4",
            "dartsort",
            "vanillasort",
            "rtsort",
            "spykingcircus2",
            "tridesclous2",
            "mountainsort5",
            "simple",
        ];
        for (sorter, name) in SorterId::ALL.into_iter().zip(names) {
            assert_eq!(name.parse::<SorterId>().unwrap(), sorter);
            assert_eq!(sorter.to_string(), name);
            assert_eq!(serde_json::to_value(sorter).unwrap(), json!(name));
            assert_eq!(
                serde_json::from_value::<SorterId>(json!(name)).unwrap(),
                sorter
            );
        }
        for name in [
            "kilosort",
            "kilosort2",
            "kilosort2_5",
            "kilosort3",
            "pykilosort",
            "waveclus",
            "ironclust",
            "hdsort",
            "klusta",
            "mountainsort4",
            "spykingcircus",
            "tridesclous",
            "yass",
        ] {
            let error = name.parse::<SorterId>().unwrap_err();
            assert!(error.contains("MATLAB") && error.contains("pre-Kilosort-4"));
            assert!(serde_json::from_value::<SorterId>(json!(name)).is_err());
        }
    }

    #[test]
    fn device_wire_keeps_rocm_distinct_from_the_torch_device() {
        use ComputeDevice::*;
        for (device, wire, torch) in [
            (Auto, "auto", None),
            (Cpu, "cpu", Some("cpu")),
            (Cuda(None), "cuda", Some("cuda")),
            (Cuda(Some(7)), "cuda:7", Some("cuda:7")),
            (Rocm(None), "rocm", Some("cuda")),
            (Rocm(Some(1)), "rocm:1", Some("cuda:1")),
            (Mps, "mps", Some("mps")),
        ] {
            assert_eq!(wire.parse::<ComputeDevice>().unwrap(), device);
            assert_eq!(serde_json::to_value(device).unwrap(), json!(wire));
            assert_eq!(
                serde_json::from_value::<ComputeDevice>(json!(wire)).unwrap(),
                device
            );
            assert_eq!(device.torch_device_str().as_deref(), torch);
        }
        for invalid in [
            "cuda:",
            "cuda:-1",
            "cuda:+1",
            "cuda:4294967296",
            "mps:0",
            "gpu",
        ] {
            assert!(serde_json::from_value::<ComputeDevice>(json!(invalid)).is_err());
        }
    }

    #[test]
    fn gpu_capabilities_are_sorter_specific() {
        use ComputeDevice::*;
        for sorter in [
            SorterId::SpykingCircus2,
            SorterId::Tridesclous2,
            SorterId::MountainSort5,
            SorterId::Simple,
        ] {
            let spec = sorter.spec();
            for gpu in [Cuda(None), Rocm(None), Mps] {
                assert!(spec.validate_device(gpu).is_err());
            }
            assert!(spec.validate_device(Cpu).is_ok());
        }
        for sorter in SorterId::ALL {
            let spec = sorter.spec();
            assert!(spec.validate_device(Auto).is_ok());
            assert_eq!(spec.validate_device(Mps).is_ok(), sorter == SorterId::Lupin);
        }
        assert!(SorterId::RtSort.spec().validate_device(Cpu).is_err());
        assert!(SorterId::VanillaSort
            .spec()
            .validate_device(Rocm(None))
            .is_err());
        for gpu in [Cuda(Some(2)), Rocm(Some(2)), Mps] {
            assert!(SorterId::Lupin.spec().validate_device(gpu).is_ok());
        }
    }

    #[test]
    fn lupin_gpu_defaults_survive_nested_overrides_and_short_crop_motion_is_optional() {
        let spec = SorterId::Lupin.spec();
        for (device, torch) in [
            (ComputeDevice::Cuda(None), "cuda"),
            (ComputeDevice::Rocm(Some(2)), "cuda:2"),
            (ComputeDevice::Mps, "mps"),
        ] {
            let params = spec.build_effective_params(device, PreprocessingOwner::Sorter, false, 16, 59.9, &json!({
                "template_matching_kwargs": {"torch_batch_size": 16}, "job_kwargs": {"chunk_duration": "1s"}
            })).unwrap();
            assert_eq!(
                params,
                json!({
                    "apply_preprocessing": true, "apply_motion_correction": false,
                    "template_matching_kwargs": {"engine": "torch", "torch_device": torch, "torch_batch_size": 16},
                    "job_kwargs": {"n_jobs": 1, "chunk_duration": "1s"}
                })
            );
        }
        let params = spec
            .build_effective_params(
                ComputeDevice::Cpu,
                PreprocessingOwner::Sorrel,
                false,
                16,
                30.0,
                &json!({"apply_motion_correction": true}),
            )
            .unwrap();
        assert_eq!(
            params,
            json!({"apply_preprocessing": false, "apply_motion_correction": true, "template_matching_kwargs": {"torch_device": "cpu"}})
        );
        assert!(spec
            .build_effective_params(
                ComputeDevice::Auto,
                PreprocessingOwner::Sorter,
                false,
                16,
                60.0,
                &json!([])
            )
            .is_err());
    }

    #[test]
    fn lupin_rejects_reserved_adapter_and_non_object_job_overrides() {
        let spec = SorterId::Lupin.spec();
        for device in [
            ComputeDevice::Auto,
            ComputeDevice::Cpu,
            ComputeDevice::Cuda(None),
        ] {
            let params = |overrides| {
                spec.build_effective_params(
                    device,
                    PreprocessingOwner::Sorter,
                    false,
                    16,
                    30.0,
                    &overrides,
                )
            };
            let error = params(json!({"template_matching_engine": "sorrel-wobble"})).unwrap_err();
            assert!(error.contains("sorrel-wobble is reserved"));
            assert_eq!(
                params(json!({"job_kwargs": null})).unwrap_err(),
                "job_kwargs must be an object"
            );
            assert!(params(json!({})).is_ok());
            assert_eq!(
                params(json!({"job_kwargs": {"n_jobs": 1}})).unwrap()["job_kwargs"],
                json!({"n_jobs": 1})
            );
        }
    }

    #[test]
    fn sorter_preprocessing_is_independent_from_whitening_and_preserves_crop_limits() {
        use ComputeDevice::{Auto, Rocm};
        use PreprocessingOwner::{Sorrel, Sorter};
        let params = |sorter: SorterId, device, owner, highpassed, channels, duration| {
            sorter
                .spec()
                .build_effective_params(device, owner, highpassed, channels, duration, &json!({}))
                .unwrap()
        };
        for (owner, highpassed, bypass) in [
            (Sorter, false, false),
            (Sorter, true, true),
            (Sorrel, false, true),
        ] {
            let ks4 = params(
                SorterId::Kilosort4,
                Rocm(Some(0)),
                owner,
                highpassed,
                15,
                60.0,
            );
            assert_eq!(ks4["torch_device"], "cuda:0");
            assert_eq!(ks4["do_correction"], false);
            assert_eq!(ks4["skip_kilosort_preprocessing"], bypass);
            assert_eq!(ks4.get("do_CAR"), bypass.then_some(&json!(false)));
            let dart = params(SorterId::Dartsort, Rocm(None), owner, highpassed, 16, 30.0);
            assert_eq!(dart["already_preprocessed"], "no");
            assert_eq!(
                dart.get("preprocessing"),
                bypass.then_some(&json!("standardize"))
            );
            assert_eq!(dart["device"], "cuda");
            let circus = params(SorterId::SpykingCircus2, Auto, owner, highpassed, 16, 30.0);
            assert_eq!(
                circus,
                json!({"apply_preprocessing": !bypass, "apply_whitening": true})
            );
            let ms5 = params(SorterId::MountainSort5, Auto, owner, highpassed, 16, 30.0);
            assert_eq!(ms5, json!({"filter": !bypass, "whiten": true}));
        }
        assert_eq!(
            params(SorterId::Kilosort4, Auto, Sorter, false, 16, 60.0),
            json!({"torch_device": "auto", "skip_kilosort_preprocessing": false})
        );
        assert_eq!(
            params(SorterId::Kilosort4, Auto, Sorter, false, 16, 59.9)["do_correction"],
            false
        );
        assert_eq!(
            params(SorterId::RtSort, Auto, Sorter, false, 16, 60.0),
            json!({"device": "cuda"})
        );
        assert_eq!(
            params(SorterId::VanillaSort, Auto, Sorter, false, 16, 60.0),
            json!({"device": "auto"})
        );
    }

    #[test]
    fn vanilla_rejects_bypassing_its_internal_filter() {
        for (owner, highpassed) in [
            (PreprocessingOwner::Sorrel, false),
            (PreprocessingOwner::Sorter, true),
        ] {
            let error = SorterId::VanillaSort
                .spec()
                .build_effective_params(ComputeDevice::Cpu, owner, highpassed, 4, 30.0, &json!({}))
                .unwrap_err();
            assert!(error.contains("VanillaSort cannot disable its internal filter"));
        }
    }

    #[test]
    fn overrides_cannot_contradict_owned_settings() {
        for (sorter, overrides, key) in [
            (
                SorterId::Kilosort4,
                json!({"torch_device": "cpu"}),
                "torch_device",
            ),
            (
                SorterId::Kilosort4,
                json!({"skip_kilosort_preprocessing": true}),
                "skip_kilosort_preprocessing",
            ),
            (
                SorterId::Lupin,
                json!({"apply_preprocessing": false}),
                "apply_preprocessing",
            ),
            (
                SorterId::Lupin,
                json!({"template_matching_kwargs": {"torch_device": "cpu"}}),
                "torch_device",
            ),
            (
                SorterId::Lupin,
                json!({"template_matching_kwargs": {"engine": "numpy"}}),
                "engine",
            ),
            (
                SorterId::Lupin,
                json!({"template_matching_kwargs": null}),
                "template_matching_kwargs",
            ),
            (
                SorterId::Lupin,
                json!({"job_kwargs": {"n_jobs": 2}}),
                "n_jobs",
            ),
        ] {
            let error = sorter
                .spec()
                .build_effective_params(
                    ComputeDevice::Cuda(Some(0)),
                    PreprocessingOwner::Sorter,
                    false,
                    4,
                    30.0,
                    &overrides,
                )
                .unwrap_err();
            assert!(error.contains(key), "{error}");
        }
    }
}
