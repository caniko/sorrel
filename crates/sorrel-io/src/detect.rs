//! Backend detection shared by the binary and the Python bindings.

use anyhow::{bail, Result};
use std::path::Path;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Backend {
    /// phy / Kilosort directory (`spike_times.npy` + `spike_clusters.npy`).
    Kilosort,
    /// SpikeInterface `SortingAnalyzer` saved as `binary_folder`.
    SortingAnalyzer,
    /// `*.nwb` file or NWB-Zarr directory (needs `hdf5` or `zarr`, respectively).
    Nwb,
    /// Legacy MATLAB v7.3 `rez.mat` / `rez2.mat` (requires `hdf5` to open).
    /// The variant name is retained for compatibility; Kilosort 4 uses [`Self::Kilosort`].
    Ks4Rez,
    /// Neuralynx `.ntt` file containing stored tetrode spikes.
    Neuralynx,
    /// Janus generative sorting bundle (`janus-bundle/v1`).
    Janus,
}

pub fn is_ntt_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ntt"))
}

/// Detect which backend a path looks like. Phy markers take precedence
/// because they're the most specific; HDF5 backends are leaf-file based
/// (`.nwb` / `rez.mat`) so they trigger only when the path is a file.
pub fn detect_backend(root: &Path) -> Result<Backend> {
    if root.is_file() {
        if is_ntt_path(root) {
            return Ok(Backend::Neuralynx);
        }
        let name = root.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let ext = root
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "nwb" {
            return Ok(Backend::Nwb);
        }
        if name == "rez.mat" || name == "rez2.mat" {
            return Ok(Backend::Ks4Rez);
        }
        bail!("unrecognised file {}; expected a directory", root.display());
    }
    if root.join("spike_times.npy").exists() && root.join("spike_clusters.npy").exists() {
        return Ok(Backend::Kilosort);
    }
    if crate::nwb::is_zarr_path(root) {
        return Ok(Backend::Nwb);
    }
    // A zarr SortingAnalyzer has no recording.json to read: zarr v2 marks the
    // store with `.zgroup`, zarr v3 with `zarr.json`.
    if root.join(".zgroup").exists() || root.join("zarr.json").exists() {
        bail!(
            "{} is a zarr SortingAnalyzer: convert it with \
             analyzer.save_as(format=\"binary_folder\", folder=...)",
            root.display()
        );
    }
    if (root.join("recording.json").exists() || root.join("binary.json").exists())
        && root.join("sorting").is_dir()
    {
        return Ok(Backend::SortingAnalyzer);
    }
    if let Some(path) = root.read_dir().ok().and_then(|entries| {
        entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| is_ntt_path(path) && path.is_file())
            .min()
    }) {
        bail!(
            "open one tetrode file at a time, e.g. `sorrel run \"{}\"`",
            path.display()
        );
    }
    if std::fs::read(root.join("manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|manifest| manifest["schema"] == crate::janus::SCHEMA)
    {
        return Ok(Backend::Janus);
    }
    bail!(
        "could not detect a supported backend in {} \
         (looked for kilosort outputs, a SortingAnalyzer folder and a Janus bundle)",
        root.display()
    );
}

/// Lowercase sorter name for `root`, if one is recorded. Verified in SI 0.105.0:
/// `sorters/basesorter.py` writes `sorter_name` to `spikeinterface_log.json`, and
/// `core/core_tools.py` saves the same log as `__sorting_info__` in `sorting/annotations.json`.
pub fn detect_sorter(root: &Path, backend: Backend) -> Option<String> {
    let log_name = || {
        [Some(root), root.parent()]
            .into_iter()
            .flatten()
            .find_map(|dir| {
                let log = std::fs::read(dir.join("spikeinterface_log.json")).ok()?;
                let v: serde_json::Value = serde_json::from_slice(&log).ok()?;
                Some(v.get("sorter_name")?.as_str()?.to_ascii_lowercase())
            })
    };
    match backend {
        Backend::Kilosort => log_name().or_else(|| {
            if root.join("ops.npy").exists() {
                Some("kilosort4".into())
            } else if root.join("rez.mat").exists() || root.join("cluster_KSLabel.tsv").exists() {
                Some("kilosort".into())
            } else {
                None
            }
        }),
        Backend::SortingAnalyzer => log_name().or_else(|| {
            let name = std::fs::read(root.join("sorting/annotations.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|v| {
                    v["__sorting_info__"]["log"]["sorter_name"]
                        .as_str()
                        .map(str::to_ascii_lowercase)
                });
            Some(name.unwrap_or_else(|| "spikeinterface".into()))
        }),
        Backend::Ks4Rez => log_name().or_else(|| Some("kilosort".into())),
        Backend::Nwb => log_name().or_else(|| Some("nwb".into())),
        Backend::Neuralynx => None,
        Backend::Janus => Some("janus".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn janus_requires_schema_and_yields_to_classical_markers() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let manifest = root.join("manifest.json");
        std::fs::write(&manifest, br#"{"schema":"other"}"#).unwrap();
        assert!(detect_backend(root).is_err());
        std::fs::write(&manifest, br#"{"schema":"janus-bundle/v1","extra":1}"#).unwrap();
        assert_eq!(detect_backend(root).unwrap(), Backend::Janus);
        assert_eq!(
            detect_sorter(root, Backend::Janus).as_deref(),
            Some("janus")
        );
        std::fs::write(root.join("binary.json"), b"{}").unwrap();
        std::fs::create_dir(root.join("sorting")).unwrap();
        assert_eq!(detect_backend(root).unwrap(), Backend::SortingAnalyzer);
        std::fs::write(root.join("spike_times.npy"), b"").unwrap();
        std::fs::write(root.join("spike_clusters.npy"), b"").unwrap();
        assert_eq!(detect_backend(root).unwrap(), Backend::Kilosort);
    }

    #[test]
    fn neuralynx_files_are_leaves() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("TT5.ntt");
        std::fs::write(&path, b"").unwrap();
        assert_eq!(detect_backend(&path).unwrap(), Backend::Neuralynx);
        let err = detect_backend(dir.path()).unwrap_err().to_string();
        assert!(err.contains("open one tetrode file at a time"), "{err}");
        assert!(err.contains("TT5.ntt"), "{err}");

        let path = dir.path().join("TT2.NTT");
        std::fs::write(&path, b"").unwrap();
        assert_eq!(detect_backend(&path).unwrap(), Backend::Neuralynx);
        let err = detect_backend(dir.path()).unwrap_err().to_string();
        assert!(err.contains("TT2.NTT"), "{err}");
    }

    #[test]
    fn detects_by_marker_files_and_extensions() {
        let dir = tempfile::tempdir().unwrap();
        assert!(detect_backend(dir.path()).is_err());
        std::fs::write(dir.path().join("spike_times.npy"), b"").unwrap();
        std::fs::write(dir.path().join("spike_clusters.npy"), b"").unwrap();
        assert_eq!(detect_backend(dir.path()).unwrap(), Backend::Kilosort);

        let sa = tempfile::tempdir().unwrap();
        std::fs::write(sa.path().join("recording.json"), b"{}").unwrap();
        std::fs::create_dir(sa.path().join("sorting")).unwrap();
        assert_eq!(detect_backend(sa.path()).unwrap(), Backend::SortingAnalyzer);

        let nwb = dir.path().join("x.NWB");
        std::fs::write(&nwb, b"").unwrap();
        assert_eq!(detect_backend(&nwb).unwrap(), Backend::Nwb);
        let rez = dir.path().join("rez.mat");
        std::fs::write(&rez, b"").unwrap();
        assert_eq!(detect_backend(&rez).unwrap(), Backend::Ks4Rez);
    }

    #[test]
    fn zarr_sorting_analyzer_points_at_the_binary_conversion() {
        for marker in [".zgroup", "zarr.json"] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join(marker), b"{}").unwrap();
            std::fs::create_dir(dir.path().join("sorting")).unwrap();
            let err = detect_backend(dir.path()).unwrap_err().to_string();
            assert!(err.contains("zarr SortingAnalyzer"), "got: {err}");
            assert!(
                err.contains("save_as(format=\"binary_folder\""),
                "got: {err}"
            );
        }
    }

    #[test]
    fn detects_sorter_name() {
        let top = tempfile::tempdir().unwrap();
        let run = top.path().join("run");
        std::fs::create_dir(&run).unwrap();
        std::fs::write(run.join("ops.npy"), b"").unwrap();
        let log = top.path().join("spikeinterface_log.json");
        std::fs::write(&log, br#"{"sorter_name": "MountainSort5"}"#).unwrap();
        assert_eq!(
            detect_sorter(&run, Backend::Kilosort).as_deref(),
            Some("mountainsort5")
        );
        std::fs::remove_file(&log).unwrap();
        assert_eq!(
            detect_sorter(&run, Backend::Kilosort).as_deref(),
            Some("kilosort4")
        );

        let empty = tempfile::tempdir().unwrap();
        assert_eq!(detect_sorter(empty.path(), Backend::Kilosort), None);
        std::fs::write(empty.path().join("cluster_KSLabel.tsv"), b"").unwrap();
        assert_eq!(
            detect_sorter(empty.path(), Backend::Kilosort).as_deref(),
            Some("kilosort")
        );

        let rez = top.path().join("rez.mat");
        std::fs::write(&rez, b"").unwrap();
        assert_eq!(
            detect_sorter(&rez, Backend::Ks4Rez).as_deref(),
            Some("kilosort")
        );

        let sa = tempfile::tempdir().unwrap();
        std::fs::create_dir(sa.path().join("sorting")).unwrap();
        assert_eq!(
            detect_sorter(sa.path(), Backend::SortingAnalyzer).as_deref(),
            Some("spikeinterface")
        );
        std::fs::write(
            sa.path().join("sorting/annotations.json"),
            br#"{"__sorting_info__": {"log": {"sorter_name": "Kilosort2"}}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_sorter(sa.path(), Backend::SortingAnalyzer).as_deref(),
            Some("kilosort2")
        );
    }
}
