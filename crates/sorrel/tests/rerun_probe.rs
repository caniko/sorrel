#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sorrel_data::sorters::{SorterAvailability, SorterId, SorterProbeReport};

const INTERPRETER_BODY: &str = r#"import os, runpy, sys
from pathlib import Path
from types import SimpleNamespace as NS
runtime = Path(sys.argv[0]).name
with open(os.environ['PROBE_LOG'], 'a') as log:
    print(runtime, file=log)
name = 'lupin' if runtime == 'lupin-python' else 'spykingcircus2'
if runtime == 'lupin-python' and os.environ.get('LUPIN_CUDA'):
    sys.modules['torch'] = NS(__version__='test-torch', version=NS(cuda='12.8', hip=None),
        backends=NS(), cuda=NS(is_available=lambda: True, device_count=lambda: 1,
                             get_device_name=lambda i: 'Test GPU'))
else:
    sys.modules['torch'] = None
sys.modules['spikeinterface'] = NS(__version__=runtime, sorters=NS(
    sorter_dict={name: NS(is_installed=lambda: True, get_sorter_version=lambda: runtime)},
    get_default_sorter_params=lambda name: {}))
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"#;

fn find_python3() -> PathBuf {
    std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|entry| entry.join("python3"))
        .find(|path| path.is_file())
        .expect("python3 on PATH for test")
}

fn interpreter_script() -> String {
    format!("#!{}\n{INTERPRETER_BODY}", find_python3().display())
}

fn write_launcher(path: &Path, script: &str) {
    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn list_sorters(dir: &Path, lupin: &str) -> Command {
    let default = dir.join("default-python");
    let lupin_python = dir.join("lupin-python");
    let default_script = interpreter_script();
    write_launcher(&default, &default_script);
    write_launcher(&lupin_python, lupin);
    let mut command = Command::new(env!("CARGO_BIN_EXE_sorrel"));
    command
        .args(["rerun", "--list-sorters"])
        .env_remove("SORREL_PYTHON")
        .env_remove("LUPIN_CUDA")
        .env("SORREL_SORTER_PYTHON", default)
        .env("PROBE_LOG", dir.join("probe-log"));
    for id in SorterId::ALL {
        command.env_remove(format!(
            "SORREL_SORTER_PYTHON_{}",
            id.as_str().to_ascii_uppercase()
        ));
    }
    command.env("SORREL_SORTER_PYTHON_LUPIN", lupin_python);
    command
}

fn successful_stdout(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn json_report(command: &mut Command) -> SorterProbeReport {
    let stdout = successful_stdout(command.arg("--json").output().unwrap());
    serde_json::from_str(&stdout).unwrap()
}

fn entry(report: &SorterProbeReport, sorter: SorterId) -> &SorterAvailability {
    report.sorters.iter().find(|e| e.sorter == sorter).unwrap()
}

#[test]
fn list_sorters_prefers_per_sorter_then_sorter_python_over_general_python() {
    let dir = tempfile::tempdir().unwrap();
    let general = dir.path().join("general-python");
    let interp = interpreter_script();
    write_launcher(&general, &interp);
    let mut command = list_sorters(dir.path(), &interp);
    command.env("SORREL_PYTHON", general);
    let report = json_report(&mut command);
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
        fs::read_to_string(dir.path().join("probe-log")).unwrap(),
        "lupin-python\ndefault-python\n"
    );
}

const FAILING_INTERPRETER: &str = "#!/bin/sh\necho 'Lupin interpreter failed' >&2\nexit 3\n";

#[test]
fn list_sorters_keeps_healthy_results_when_the_first_runtime_fails() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = list_sorters(dir.path(), FAILING_INTERPRETER);
    let report = json_report(&mut command);
    assert!(report.sorters.iter().map(|e| e.sorter).eq(SorterId::ALL));
    let failed = entry(&report, SorterId::Lupin);
    assert!(!failed.available);
    assert!(failed
        .error
        .as_deref()
        .unwrap()
        .contains("Lupin interpreter failed"));
    assert!(failed.gpu.is_none());
    assert!(failed.python_executable.is_none());
    assert!(failed.python_version.is_none());
    assert!(failed.spikeinterface_version.is_none());
    let healthy = entry(&report, SorterId::SpykingCircus2);
    assert!(healthy.available);
    assert_eq!(healthy.gpu.as_ref().unwrap().backend, "none");
    assert!(healthy.python_executable.is_some());
    assert!(healthy.python_version.is_some());
    assert_eq!(
        healthy.spikeinterface_version.as_deref(),
        Some("default-python")
    );
    assert!(report.gpu.is_none());
    assert!(report.python_executable.is_none());
    assert!(report.python_version.is_none());
    assert!(report.spikeinterface_version.is_none());
}

#[test]
fn list_sorters_keeps_distinct_gpus_in_json_and_text() {
    let dir = tempfile::tempdir().unwrap();
    let interp = interpreter_script();
    let mut command = list_sorters(dir.path(), &interp);
    command.env("LUPIN_CUDA", "1");
    let text = successful_stdout(command.output().unwrap());
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("Multiple sorter runtimes probed:"));
    assert!(lines.any(|line| {
        line == "lupin lupin-python: available (auto: cuda; GPU: cuda (1 devices); SI lupin-python)"
    }));
    assert!(text.contains(
        "spykingcircus2 default-python: available (auto: cpu; GPU: none (0 devices); SI default-python)"
    ));

    let report = json_report(&mut command);
    let lupin = entry(&report, SorterId::Lupin);
    let circus = entry(&report, SorterId::SpykingCircus2);
    assert_eq!(lupin.gpu.as_ref().unwrap().backend, "cuda");
    assert_eq!(circus.gpu.as_ref().unwrap().backend, "none");
    assert_eq!(
        lupin.spikeinterface_version.as_deref(),
        Some("lupin-python")
    );
    assert_eq!(
        circus.spikeinterface_version.as_deref(),
        Some("default-python")
    );
    assert!(report.gpu.is_none());
    assert!(report.spikeinterface_version.is_none());
    assert!(report.python_executable.is_some());
    assert_eq!(report.python_executable, lupin.python_executable);
    assert!(report.python_version.is_some());
    assert_eq!(report.python_version, circus.python_version);
}

#[test]
fn list_sorters_returns_the_first_error_when_every_runtime_fails() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = list_sorters(dir.path(), FAILING_INTERPRETER);
    write_launcher(
        &dir.path().join("default-python"),
        "#!/bin/sh\necho default >> \"$PROBE_LOG\"\nexit 4\n",
    );
    let output = command.arg("--json").output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Lupin interpreter failed"));
    assert!(output.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(dir.path().join("probe-log")).unwrap(),
        "default\n"
    );
}

#[test]
fn probe_runs_in_private_job_dir_and_resolves_relative_and_path_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let rel_dir = dir.path().join("rel");
    let bin_dir = dir.path().join("bin");
    fs::create_dir(&rel_dir).unwrap();
    fs::create_dir(&bin_dir).unwrap();
    let cwd_log = dir.path().join("cwd.txt");
    let real_python3 = find_python3();
    let script = format!(
        "#!{}\nimport os, pathlib, sys\n\
         pathlib.Path({:?}).write_text(f'{{os.path.realpath(os.getcwd())}}\\n{{os.path.realpath(pathlib.Path(sys.argv[1]).parent)}}\\n')\n\
         {INTERPRETER_BODY}",
        real_python3.display(),
        cwd_log.to_str().unwrap(),
    );
    write_launcher(&rel_dir.join("lupin-python"), &script);
    // Test a purely relative PATH (no inherited entries): the wrapper resolves
    // `helper-py` through PATH after Sorrel switches cwd to the private job dir.
    write_launcher(
        &bin_dir.join("lupin-python"),
        "#!/bin/sh\nexec helper-py \"$@\"\n",
    );
    // Keep `runtime == "lupin-python"` when helper-py runs.
    let helper_script = script.replace(
        "runtime = Path(sys.argv[0]).name",
        "runtime = 'lupin-python'",
    );
    write_launcher(&bin_dir.join("helper-py"), &helper_script);

    let dataset_cwd = fs::canonicalize(dir.path()).unwrap();

    for python_arg in ["./rel/lupin-python", "lupin-python"] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sorrel"));
        command
            .current_dir(dir.path())
            .args([
                "rerun",
                "--probe-only",
                "--sorter",
                "lupin",
                "--python",
                python_arg,
            ])
            .env("PATH", "./bin")
            .env_remove("SORREL_USER_DIR")
            .env("PROBE_LOG", dir.path().join("probe-log"));
        let report = json_report(&mut command);
        assert!(entry(&report, SorterId::Lupin).available);
        let lines: Vec<_> = fs::read_to_string(&cwd_log)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], lines[1]);
        assert_ne!(Path::new(&lines[0]), dataset_cwd.as_path());
        assert_eq!(
            Path::new(&lines[0])
                .parent()
                .and_then(|parent| parent.file_name())
                .and_then(|name| name.to_str()),
            Some("rerun")
        );
        assert!(Path::new(&lines[0])
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("sorrel-rerun-")));
    }

    // Explicitly pointing SORREL_USER_DIR at a world-writable ancestor must be rejected.
    let untrusted_user = dir.path().join("untrusted-user");
    fs::create_dir(&untrusted_user).unwrap();
    fs::set_permissions(&untrusted_user, fs::Permissions::from_mode(0o1777)).unwrap();
    let mut untrusted = Command::new(env!("CARGO_BIN_EXE_sorrel"));
    untrusted
        .current_dir(dir.path())
        .args([
            "rerun",
            "--probe-only",
            "--sorter",
            "lupin",
            "--python",
            "./rel/lupin-python",
            "--json",
        ])
        .env("SORREL_USER_DIR", &untrusted_user)
        .env("PROBE_LOG", dir.path().join("probe-log"));
    let output = untrusted.output().unwrap();
    fs::set_permissions(&untrusted_user, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("rerun job"));
}
