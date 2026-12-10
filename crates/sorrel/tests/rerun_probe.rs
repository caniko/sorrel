#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use sorrel_data::sorters::{SorterId, SorterProbeReport};

#[test]
fn list_sorters_uses_per_sorter_python_and_probes_the_default_once() {
    let dir = tempfile::tempdir().unwrap();
    let script = r#"#!/usr/bin/env python3
import os, runpy, sys
from pathlib import Path
from types import SimpleNamespace as NS
runtime = Path(sys.argv[0]).name
with open(os.environ['PROBE_LOG'], 'a') as log:
    print(runtime, file=log)
name = 'lupin' if runtime == 'lupin-python' else 'spykingcircus2'
sys.modules['torch'] = None
sys.modules['spikeinterface'] = NS(__version__=runtime, sorters=NS(
    sorter_dict={name: NS(is_installed=lambda: True, get_sorter_version=lambda: runtime)},
    get_default_sorter_params=lambda name: {}))
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"#;
    let default = dir.path().join("default-python");
    let lupin = dir.path().join("lupin-python");
    for launcher in [&default, &lupin] {
        fs::write(launcher, script).unwrap();
        fs::set_permissions(launcher, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let log = dir.path().join("probe-log");
    let mut command = Command::new(env!("CARGO_BIN_EXE_sorrel"));
    for id in SorterId::ALL {
        command.env_remove(format!(
            "SORREL_SORTER_PYTHON_{}",
            id.as_str().to_ascii_uppercase()
        ));
    }
    let output = command
        .args(["rerun", "--list-sorters", "--json"])
        .env_remove("SORREL_PYTHON")
        .env("SORREL_SORTER_PYTHON", default)
        .env("SORREL_SORTER_PYTHON_LUPIN", lupin)
        .env("PROBE_LOG", &log)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: SorterProbeReport = serde_json::from_slice(&output.stdout).unwrap();
    assert!(report
        .sorters
        .iter()
        .map(|entry| entry.sorter)
        .eq(SorterId::ALL));
    let available: Vec<_> = report
        .sorters
        .iter()
        .filter(|entry| entry.available)
        .map(|entry| (entry.sorter, entry.version.as_deref()))
        .collect();
    assert_eq!(
        available,
        [
            (SorterId::Lupin, Some("lupin-python")),
            (SorterId::SpykingCircus2, Some("default-python")),
        ]
    );
    assert_eq!(
        fs::read_to_string(log).unwrap(),
        "lupin-python\ndefault-python\n"
    );
}
