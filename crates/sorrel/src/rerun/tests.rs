use clap::{error::ErrorKind, Parser};

use super::*;
use crate::{Cli, Cmd};

fn parse(flags: &[&str]) -> Result<Cli, clap::Error> {
    Cli::try_parse_from(
        ["sorrel", "rerun", "data", "--cluster", "0"]
            .into_iter()
            .chain(flags.iter().copied()),
    )
}

fn args(flags: &[&str]) -> (OpenArgs, RerunArgs) {
    let Some(Cmd::Rerun { open, args }) = parse(flags).unwrap().cmd else {
        panic!("expected rerun");
    };
    (open, args)
}

#[test]
fn parses_preflight_ordered_columns_and_explicit_apply() {
    let (open, preflight) = args(&[
        "--preflight-only",
        "--channels",
        "3,1,2,0",
        "--raw-channels",
        "9",
        "--source-sorter",
        "kilosort3",
        "--core-start",
        "6000",
        "--core-end",
        "19000",
        "--pad-sec",
        "5",
    ]);
    assert!(preflight.preflight_only && preflight.read_only());
    assert_eq!(open.n_channels, Some(9));
    assert_eq!(open.sorter.as_deref(), Some("kilosort3"));
    let config = preflight.plan_config();
    assert_eq!(config.explicit_channels, Some(vec![3, 1, 2, 0]));
    assert_eq!(config.window_core, Some((6000, 19000)));
    assert_eq!(config.pad_sec, 5.0);
    assert_eq!(config.sorter, SorterId::Lupin);

    let (_, apply) = args(&[
        "--apply-candidate",
        "1",
        "--rerun-unit",
        "8",
        "--from-output",
        "review.json",
        "--save",
    ]);
    assert!(!apply.read_only());
    assert_eq!(apply.apply_candidate, Some(ClusterId(1)));
    assert_eq!(apply.rerun_unit, Some(8));
    assert!(apply.save);
}

#[test]
fn cli_and_gui_default_to_the_same_timeout() {
    let (_, cli) = args(&[]);
    assert_eq!(DEFAULT_RERUN_TIMEOUT_SECS, 600);
    assert_eq!(
        RerunExecConfig::default().timeout_secs,
        DEFAULT_RERUN_TIMEOUT_SECS
    );
    assert_eq!(cli.exec_config().timeout_secs, DEFAULT_RERUN_TIMEOUT_SECS);
}

#[test]
fn probe_modes_are_dataset_free_but_execution_requires_root_and_cluster() {
    for (flags, list) in [
        (&["--list-sorters", "--json"][..], true),
        (&["--probe-only", "--sorter", "lupin", "--json"], false),
    ] {
        let cli = Cli::try_parse_from(["sorrel", "rerun"].into_iter().chain(flags.iter().copied()))
            .unwrap();
        let Some(Cmd::Rerun { open, args }) = cli.cmd else {
            panic!("expected rerun");
        };
        assert!(open.root.is_none() && args.cluster.is_none());
        assert!(args.json && args.read_only());
        assert_eq!((args.list_sorters, args.probe_only), (list, !list));
        assert_eq!(args.rerun_sorter, SorterId::Lupin);
    }
    for command in [
        &["sorrel", "rerun", "data"][..],
        &["sorrel", "rerun", "--cluster", "0"],
        &["sorrel", "rerun", "--preflight-only"],
    ] {
        assert_eq!(
            Cli::try_parse_from(command).unwrap_err().kind(),
            ErrorKind::MissingRequiredArgument
        );
    }
}

#[test]
fn parses_typed_sorter_device_and_preprocessing() {
    for sorter in ["kilosort3", "waveclus"] {
        assert!(parse(&["--sorter", sorter]).is_err());
    }
    for (wire, expected) in [
        ("rocm:0", ComputeDevice::Rocm(Some(0))),
        ("mps", ComputeDevice::Mps),
    ] {
        let (_, args) = args(&[
            "--sorter",
            "lupin",
            "--device",
            wire,
            "--preprocessing",
            "sorrel",
            "--python",
            "/existing environment/python",
        ]);
        let config = args.plan_config();
        assert_eq!(config.device, expected);
        assert_eq!(config.preprocessing_owner, PreprocessingOwner::Sorrel);
        assert_eq!(
            args.exec_config().python_override.as_deref(),
            Some(Path::new("/existing environment/python"))
        );
    }
}

#[test]
fn rejects_incomplete_apply_and_core_options_and_conflicting_modes() {
    for flags in [
        &["--save"][..],
        &["--rerun-unit", "1"],
        &["--apply-candidate", "1"],
        &["--apply-candidate", "1", "--save"],
        &["--apply-digest", "abc"],
        &["--core-start", "1"],
        &["--core-end", "1"],
    ] {
        assert_eq!(
            parse(flags).unwrap_err().kind(),
            ErrorKind::MissingRequiredArgument
        );
    }
    for flags in [
        &["--preflight-only", "--probe-only"][..],
        &[
            "--preflight-only",
            "--apply-candidate",
            "1",
            "--rerun-unit",
            "8",
        ],
        &[
            "--probe-only",
            "--apply-candidate",
            "1",
            "--rerun-unit",
            "8",
        ],
    ] {
        assert_eq!(
            parse(flags).unwrap_err().kind(),
            ErrorKind::ArgumentConflict
        );
    }
    for mode in ["--probe-only", "--list-sorters", "--preflight-only"] {
        for flag in ["--from-output", "--write-output"] {
            assert_eq!(
                parse(&[mode, flag, "review.json"]).unwrap_err().kind(),
                ErrorKind::ArgumentConflict
            );
        }
    }
    assert_eq!(
        parse(&["--from-output", "review.json", "--write-output", "out.json"])
            .unwrap_err()
            .kind(),
        ErrorKind::ArgumentConflict
    );
    assert!(parse(&["--channels", "4,foo"]).is_err());
    assert!(parse(&["--timeout-sec", "0"]).is_err());
}

#[test]
fn uv_fallback_supplies_only_paired_options_before_the_script() {
    // Isolate PATH and interpreter overrides from the parallel test harness.
    const CHILD: &str = "SORREL_TEST_UV_FALLBACK";
    if let Some(uv) = std::env::var_os(CHILD) {
        let shared = python_sidecar_command(None, &[]).unwrap();
        assert_eq!(shared.get_program(), uv.as_os_str());
        assert_eq!(
            shared
                .get_args()
                .map(|arg| arg.to_str().unwrap())
                .collect::<Vec<_>>(),
            ["run", "--script"]
        );

        let expected_root = if cfg!(windows) {
            PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap()).join("sorrel/rerun")
        } else if cfg!(target_os = "macos") {
            PathBuf::from(std::env::var_os("HOME").unwrap()).join("Library/Caches/sorrel/rerun")
        } else {
            PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/sorrel/rerun")
        };
        let exec = RerunExecConfig::default();
        for sorter in SorterId::ALL {
            let command = resolve_sorter_command(sorter, &exec).unwrap();
            assert_eq!(command.get_program(), uv.as_os_str());
            let envs: Vec<_> = command.get_envs().collect();
            for key in ["UV_CONFIG_FILE", "UV_WORKING_DIR", "UV_WORKING_DIRECTORY"] {
                assert!(
                    envs.contains(&(std::ffi::OsStr::new(key), None)),
                    "{sorter}: missing env_remove({key})"
                );
            }
            let (job, command) = JobDir::prepare(&exec, command).unwrap();
            assert_eq!(command.get_current_dir(), Some(job.path.as_path()));
            assert_eq!(job.path.parent(), Some(expected_root.as_path()));
            let args: Vec<_> = command
                .get_args()
                .map(|arg| arg.to_str().unwrap())
                .collect();
            let (script, args) = args.split_last().unwrap();
            assert_eq!(Path::new(*script), job.path.join("sorrel_rerun.py"));
            assert_eq!(
                &args[..4],
                ["run", "--script", "--no-config", "--no-project"]
            );
            let (options, remainder) = args[4..].as_chunks::<2>();
            assert!(remainder.is_empty(), "{sorter}: {args:?}");
            for [flag, value] in options {
                assert!(
                    matches!(*flag, "--with" | "--python"),
                    "{sorter}: [{flag:?}, {value:?}]"
                );
                assert!(
                    !value.is_empty() && !value.starts_with('-'),
                    "{sorter}: [{flag:?}, {value:?}]"
                );
            }
            if sorter == SorterId::Dartsort {
                assert_eq!(
                    &args[4..],
                    [
                        "--python",
                        "3.12",
                        "--with",
                        "spikeinterface[preprocessing]>=0.105,<0.107",
                        "--with",
                        "dartsort",
                    ]
                );
            }
        }
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let trusted_parent = JobDir::root().unwrap();
    let home_dir = tempfile::tempdir_in(&trusted_parent).unwrap();
    let home = home_dir.path().to_path_buf();
    let uv = dir.path().join(if cfg!(windows) { "uv.exe" } else { "uv" });
    File::create(&uv).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&uv, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "rerun::tests::uv_fallback_supplies_only_paired_options_before_the_script",
        ])
        .env(CHILD, &uv)
        .env("PATH", dir.path())
        .env("HOME", &home)
        .env("LOCALAPPDATA", &home)
        .env_remove("SORREL_USER_DIR")
        .env_remove("SORREL_PYTHON")
        .env_remove("SORREL_SORTER_PYTHON");
    for sorter in SorterId::ALL {
        command.env_remove(format!(
            "SORREL_SORTER_PYTHON_{}",
            sorter.as_str().to_ascii_uppercase()
        ));
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}"
    );
}

#[cfg(unix)]
#[test]
fn job_root_rejects_symlinks_permissive_roots_and_untrusted_ancestors() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();

    let world_writable = base.path().join("shared-tmp");
    fs::create_dir(&world_writable).unwrap();
    fs::set_permissions(&world_writable, fs::Permissions::from_mode(0o1777)).unwrap();
    let nested = world_writable.join("nested").join("rerun");
    let err = JobDir::prepare_trusted_root(&nested).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    assert!(!world_writable.join("nested").exists());
    fs::set_permissions(&world_writable, fs::Permissions::from_mode(0o700)).unwrap();

    let symlink_root = base.path().join("symlink-rerun");
    let target = base.path().join("real-target");
    fs::create_dir(&target).unwrap();
    fs::set_permissions(&target, fs::Permissions::from_mode(0o700)).unwrap();
    symlink(&target, &symlink_root).unwrap();
    assert_eq!(
        JobDir::prepare_trusted_root(&symlink_root)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    // An allowed ancestor symlink to an untrusted target must fail without creating children,
    // while one to a trusted target continues from its canonical prefix.
    let euid = unsafe { libc::geteuid() };
    let bad_target = base.path().join("bad-symlink-target");
    fs::create_dir(&bad_target).unwrap();
    fs::set_permissions(&bad_target, fs::Permissions::from_mode(0o1777)).unwrap();
    let bad_link = base.path().join("bad-ancestor-link");
    symlink(&bad_target, &bad_link).unwrap();
    assert_eq!(
        JobDir::prepare_trusted_root_for(&bad_link.join("nested").join("rerun"), euid, euid)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert!(!bad_target.join("nested").exists());
    fs::set_permissions(&bad_target, fs::Permissions::from_mode(0o700)).unwrap();

    let canonical_via_link =
        JobDir::prepare_trusted_root_for(&symlink_root.join("nested").join("rerun"), euid, euid)
            .unwrap();
    assert_eq!(
        canonical_via_link,
        fs::canonicalize(&target)
            .unwrap()
            .join("nested")
            .join("rerun")
    );
    if euid != 0 {
        assert_eq!(
            JobDir::prepare_trusted_root(&symlink_root.join("nonroot").join("rerun"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(!target.join("nonroot").exists());
    }

    let loose_root = base.path().join("loose-rerun");
    fs::create_dir(&loose_root).unwrap();
    fs::set_permissions(&loose_root, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        JobDir::prepare_trusted_root(&loose_root)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );

    let writable_ancestor = base.path().join("group-writable");
    fs::create_dir(&writable_ancestor).unwrap();
    fs::set_permissions(&writable_ancestor, fs::Permissions::from_mode(0o775)).unwrap();
    assert_eq!(
        JobDir::prepare_trusted_root(&writable_ancestor.join("rerun"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    fs::set_permissions(&writable_ancestor, fs::Permissions::from_mode(0o700)).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn linux_uid_map_distinguishes_init_nobody_from_unmapped_userns_overflow() {
    assert_eq!(
        JobDir::uid_is_mapped_in_uid_map(65534, "         0          0 4294967295\n"),
        Some(true)
    );
    assert_eq!(
        JobDir::uid_is_mapped_in_uid_map(65534, "      1000      30001          1\n"),
        Some(false)
    );
    assert_eq!(
        JobDir::uid_is_mapped_in_uid_map(1000, "      1000      30001          1\n"),
        Some(true)
    );
    assert_eq!(JobDir::uid_is_mapped_in_uid_map(65534, ""), None);
    assert_eq!(
        JobDir::uid_is_mapped_in_uid_map(65534, "not a valid map\n"),
        None
    );
}

#[cfg(unix)]
#[test]
fn job_dir_falls_back_to_xdg_runtime_when_home_cache_is_read_only() {
    use std::os::unix::fs::PermissionsExt;

    const CHILD: &str = "SORREL_TEST_RO_CACHE_FALLBACK";
    if let Some(expected_runtime) = std::env::var_os(CHILD) {
        let job = JobDir::new(false).unwrap();
        let expected_root = fs::canonicalize(PathBuf::from(expected_runtime))
            .unwrap()
            .join("sorrel")
            .join("rerun");
        assert_eq!(job.path.parent(), Some(expected_root.as_path()));
        return;
    }

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();
    let home = base.path().join("home");
    let ro_root = if cfg!(target_os = "macos") {
        home.join("Library/Caches/sorrel/rerun")
    } else {
        home.join(".cache/sorrel/rerun")
    };
    fs::create_dir_all(&ro_root).unwrap();
    fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o500)).unwrap();
    let runtime = base.path().join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::set_permissions(&runtime, fs::Permissions::from_mode(0o700)).unwrap();

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "rerun::tests::job_dir_falls_back_to_xdg_runtime_when_home_cache_is_read_only",
        ])
        .env(CHILD, &runtime)
        .env("HOME", &home)
        .env("XDG_RUNTIME_DIR", &runtime)
        .env_remove("SORREL_USER_DIR")
        .output()
        .unwrap();
    fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o700)).unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[test]
fn job_dir_falls_back_to_xdg_runtime_when_home_cache_allocation_fails() {
    use std::os::unix::fs::PermissionsExt;

    const CHILD: &str = "SORREL_TEST_ALLOC_FAIL_FALLBACK";
    const NONCE: u128 = 42;
    if let Some(expected_runtime) = std::env::var_os(CHILD) {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let first_root = if cfg!(target_os = "macos") {
            home.join("Library/Caches/sorrel/rerun")
        } else {
            home.join(".cache/sorrel/rerun")
        };
        // Prove the first root passes full trust validation before failing allocation.
        let prepared = JobDir::prepare_trusted_root(&first_root).unwrap();
        let pid = std::process::id();
        for attempt in 0..128 {
            fs::create_dir(prepared.join(format!("sorrel-rerun-{pid}-{NONCE}-{attempt}"))).unwrap();
        }
        let job = JobDir::new_with_nonce(NONCE, false).unwrap();
        let expected_root = fs::canonicalize(PathBuf::from(expected_runtime))
            .unwrap()
            .join("sorrel")
            .join("rerun");
        assert_eq!(job.path.parent(), Some(expected_root.as_path()));
        return;
    }

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();
    let home = base.path().join("home");
    let cache_root = if cfg!(target_os = "macos") {
        home.join("Library/Caches/sorrel/rerun")
    } else {
        home.join(".cache/sorrel/rerun")
    };
    fs::create_dir_all(&cache_root).unwrap();
    let mut dir = Some(cache_root.as_path());
    while let Some(current) = dir {
        fs::set_permissions(current, fs::Permissions::from_mode(0o700)).unwrap();
        if current == home.as_path() {
            break;
        }
        dir = current.parent();
    }
    let runtime = base.path().join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::set_permissions(&runtime, fs::Permissions::from_mode(0o700)).unwrap();

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "rerun::tests::job_dir_falls_back_to_xdg_runtime_when_home_cache_allocation_fails",
        ])
        .env(CHILD, &runtime)
        .env("HOME", &home)
        .env("XDG_RUNTIME_DIR", &runtime)
        .env_remove("SORREL_USER_DIR")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn macos_job_root_rejects_extended_acl_grants_and_allows_deny_delete() {
    use std::os::unix::fs::PermissionsExt;

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();

    // Standard macOS `~/Library` carries `group:everyone deny delete`, which
    // restricts rather than grants access and must remain accepted.
    let deny_root = base.path().join("deny-delete");
    fs::create_dir(&deny_root).unwrap();
    fs::set_permissions(&deny_root, fs::Permissions::from_mode(0o700)).unwrap();
    let status = Command::new("/bin/chmod")
        .args(["+a", "everyone deny delete"])
        .arg(&deny_root)
        .status()
        .unwrap();
    assert!(status.success(), "chmod +a deny failed: {status}");
    let prepared = JobDir::prepare_trusted_root(&deny_root).unwrap();
    assert_eq!(prepared, fs::canonicalize(&deny_root).unwrap());
    let _ = Command::new("/bin/chmod")
        .arg("-N")
        .arg(&deny_root)
        .status();

    // A 0700 directory with an extended ALLOW ACL (including inheritable flags)
    // must be rejected both as the leaf root and as an ancestor before creation.
    let allow_root = base.path().join("allow-acl");
    fs::create_dir(&allow_root).unwrap();
    fs::set_permissions(&allow_root, fs::Permissions::from_mode(0o700)).unwrap();
    let status = Command::new("/bin/chmod")
        .args([
            "+a",
            "everyone allow list,search,read,add_file,directory_inherit,file_inherit",
        ])
        .arg(&allow_root)
        .status()
        .unwrap();
    assert!(status.success(), "chmod +a allow failed: {status}");
    assert_eq!(
        JobDir::prepare_trusted_root(&allow_root)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert_eq!(
        JobDir::prepare_trusted_root(&allow_root.join("nested").join("rerun"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert!(!allow_root.join("nested").exists());
    let _ = Command::new("/bin/chmod")
        .arg("-N")
        .arg(&allow_root)
        .status();
}

#[cfg(windows)]
#[test]
fn windows_job_root_accepts_private_and_rejects_everyone_writable_dacl() {
    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();

    let private_root = base.path().join("private").join("rerun");
    let prepared = JobDir::prepare_trusted_root(&private_root).unwrap();
    assert_eq!(prepared, std::path::absolute(&private_root).unwrap());

    let shared_root = base.path().join("everyone-writable");
    windows_job::create_dir_with_sddl_for_test(&shared_root, "D:P(A;OICI;FA;;;WD)").unwrap();
    assert_eq!(
        JobDir::prepare_trusted_root(&shared_root)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert_eq!(
        JobDir::prepare_trusted_root(&shared_root.join("nested").join("rerun"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    assert!(!shared_root.join("nested").exists());
}

#[cfg(unix)]
#[test]
fn path_executable_skips_inaccessible_entries_and_empty_path() {
    use std::os::unix::fs::PermissionsExt;

    const CHILD: &str = "SORREL_TEST_EMPTY_PATH_SPAWN";
    if std::env::var_os(CHILD).is_some() {
        let mut cmd = python_sidecar_command(None, &[]).unwrap();
        match cmd.arg("--version").output() {
            Ok(out) => assert!(out.status.success(), "{out:?}"),
            Err(err) => assert_eq!(err.kind(), io::ErrorKind::NotFound, "{err}"),
        }
        return;
    }

    assert!(crate::path_executable(std::ffi::OsStr::new(""), "Cargo.toml").is_none());
    assert!(crate::path_executable(std::ffi::OsStr::new(":/nonexistent"), "Cargo.toml").is_none());
    assert!(crate::path_executable(std::ffi::OsStr::new(".:/nonexistent"), "Cargo.toml").is_none());

    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first");
    let second = dir.path().join("second");
    fs::create_dir(&first).unwrap();
    fs::create_dir(&second).unwrap();
    let blocked = first.join("sorrel-test-py");
    let usable = second.join("sorrel-test-py");
    File::create(&blocked).unwrap();
    File::create(&usable).unwrap();
    // Mode 0001 sets an execute bit without granting execute permission to the owner.
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o001)).unwrap();
    fs::set_permissions(&usable, fs::Permissions::from_mode(0o700)).unwrap();

    let search = std::env::join_paths([&first, &second]).unwrap();
    if unsafe { libc::geteuid() } != 0 {
        assert_eq!(
            crate::path_executable(&search, "sorrel-test-py"),
            Some(std::path::absolute(&usable).unwrap())
        );
    }

    // Broken shebang in an earlier PATH directory must not block a working
    // interpreter in a later PATH directory for bare overrides.
    let broken_shebang = first.join("broken-wrapper");
    let working_wrapper = second.join("broken-wrapper");
    fs::write(&broken_shebang, "#!/nonexistent/sorrel-missing-interp\n").unwrap();
    fs::write(&working_wrapper, "#!/bin/sh\necho ok\n").unwrap();
    fs::set_permissions(&broken_shebang, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&working_wrapper, fs::Permissions::from_mode(0o700)).unwrap();
    let mut bare = python_sidecar_command(Some(Path::new("broken-wrapper")), &[]).unwrap();
    bare.env("PATH", &search);
    let bare_out = bare.output().unwrap();
    assert!(
        bare_out.status.success() && String::from_utf8_lossy(&bare_out.stdout).trim() == "ok",
        "{bare_out:?}"
    );

    // With empty, empty-segment, or relative PATH, automatic sidecar discovery
    // must never execute ./uv or ./python3 from CWD.
    let marker = dir.path().join("cwd-sidecar-ran");
    for name in ["uv", "python3"] {
        let local = dir.path().join(name);
        // Use shell redirection (builtin) so the canary creates the marker even with PATH="".
        fs::write(&local, "#!/bin/sh\n: > \"$SORREL_TEST_MARKER\"\n").unwrap();
        fs::set_permissions(&local, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let canary = Command::new(dir.path().join("python3"))
        .env("PATH", "")
        .env("SORREL_TEST_MARKER", &marker)
        .status()
        .unwrap();
    assert!(canary.success() && marker.exists());
    fs::remove_file(&marker).unwrap();

    for path_value in ["", ":/nonexistent", "/nonexistent:", ".:/nonexistent"] {
        let output = Command::new(std::env::current_exe().unwrap())
            .current_dir(dir.path())
            .args([
                "--exact",
                "rerun::tests::path_executable_skips_inaccessible_entries_and_empty_path",
            ])
            .env(CHILD, "1")
            .env("PATH", path_value)
            .env("SORREL_TEST_MARKER", &marker)
            .env_remove("SORREL_PYTHON")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "PATH={path_value:?}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            !marker.exists(),
            "PATH={path_value:?} executed local ./uv or ./python3 from CWD"
        );
    }
}

#[cfg(unix)]
#[test]
fn mixed_explicit_and_automatic_commands_do_not_share_probe_group() {
    use std::os::unix::fs::PermissionsExt;

    const MODE: &str = "SORREL_TEST_MIXED_PROBE_MODE";
    if let Some(mode) = std::env::var_os(MODE) {
        let exec = RerunExecConfig::default();
        if mode == "python3" {
            let explicit = resolve_sorter_command(SorterId::Lupin, &exec).unwrap();
            let automatic = resolve_sorter_command(SorterId::Simple, &exec).unwrap();
            assert_eq!(explicit.get_program(), automatic.get_program());
            assert!(explicit.get_args().eq(automatic.get_args()));
            assert!(!same_command(&explicit, &automatic));
        } else if mode == "uv" {
            let expected_dir = PathBuf::from(std::env::var_os("SORREL_TEST_UV_DIR").unwrap());
            let shared_uv = python_sidecar_command(None, &[]).unwrap();
            assert_eq!(shared_uv.get_program(), expected_dir.join("uv").as_os_str());
            let envs: Vec<_> = shared_uv.get_envs().collect();
            assert!(
                envs.contains(&(std::ffi::OsStr::new("PATH"), Some(expected_dir.as_os_str()))),
                "shared uv launch did not filter relative PATH entries: {envs:?}"
            );
        }
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let empty_abs = dir.path().join("empty-abs");
    fs::create_dir(&empty_abs).unwrap();
    let mixed_path = std::env::join_paths([Path::new("./rel"), &empty_abs]).unwrap();
    let run_child = |mode: &str, path: &std::ffi::OsStr, uv_dir: Option<&Path>| {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.current_dir(dir.path())
            .args([
                "--exact",
                "rerun::tests::mixed_explicit_and_automatic_commands_do_not_share_probe_group",
            ])
            .env(MODE, mode)
            .env("PATH", path)
            .env("SORREL_SORTER_PYTHON_LUPIN", "python3")
            .env_remove("SORREL_SORTER_PYTHON")
            .env_remove("SORREL_PYTHON");
        for sorter in SorterId::ALL {
            if sorter != SorterId::Lupin {
                cmd.env_remove(format!(
                    "SORREL_SORTER_PYTHON_{}",
                    sorter.as_str().to_ascii_uppercase()
                ));
            }
        }
        if let Some(uv_dir) = uv_dir {
            cmd.env("SORREL_TEST_UV_DIR", uv_dir);
        }
        let output = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "mode={mode}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };

    run_child("python3", &mixed_path, None);

    let uv_dir = dir.path().join("uv-bin");
    fs::create_dir(&uv_dir).unwrap();
    let uv = uv_dir.join("uv");
    File::create(&uv).unwrap();
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o700)).unwrap();
    let uv_path = std::env::join_paths([Path::new("./rel"), &uv_dir]).unwrap();
    run_child("uv", &uv_path, Some(&uv_dir));
}

#[test]
fn cancelled_probe_all_returns_cancellation_not_a_runtime_report() {
    const CHILD: &str = "SORREL_TEST_CANCELLED_PROBE_EMPTY_PATH";
    if std::env::var_os(CHILD).is_some() {
        let result = probe_all_sorters(&RerunExecConfig::default(), &AtomicBool::new(true));
        assert_eq!(result.unwrap_err(), "rerun cancelled");
        return;
    }

    let result = probe_all_sorters(&RerunExecConfig::default(), &AtomicBool::new(true));
    assert_eq!(result.unwrap_err(), "rerun cancelled");

    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "rerun::tests::cancelled_probe_all_returns_cancellation_not_a_runtime_report",
        ])
        .env(CHILD, "1")
        .env("PATH", "")
        .env_remove("SORREL_PYTHON")
        .env_remove("SORREL_SORTER_PYTHON");
    for id in SorterId::ALL {
        command.env_remove(format!(
            "SORREL_SORTER_PYTHON_{}",
            id.as_str().to_ascii_uppercase()
        ));
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(windows)]
#[test]
fn windows_list_sorters_keeps_healthy_override_when_automatic_discovery_fails() {
    use sorrel_data::sorters::GpuRuntimeInfo;

    const CHILD: &str = "SORREL_TEST_WIN_LIST_SORTERS_MISSING_AUTO";
    if std::env::var_os(CHILD).is_some() {
        let report = probe_all_sorters(&RerunExecConfig::default(), &AtomicBool::new(false))
            .expect("healthy per-sorter override should survive automatic discovery failure");
        assert!(report.sorters.iter().map(|e| e.sorter).eq(SorterId::ALL));
        let lupin = report
            .sorters
            .iter()
            .find(|e| e.sorter == SorterId::Lupin)
            .unwrap();
        assert!(lupin.available);
        assert_eq!(lupin.version.as_deref(), Some("win-mock"));
        for other in report
            .sorters
            .iter()
            .filter(|e| e.sorter != SorterId::Lupin)
        {
            assert!(!other.available);
            assert!(other.error.is_some());
        }
        assert!(report.python_executable.is_none());
        assert!(report.gpu.is_none());
        return;
    }

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();
    let response_path = base.path().join("lupin-response.json");
    let mock_report = SorterProbeReport {
        python_executable: Some("mock-python.exe".into()),
        python_version: Some("3.12.0".into()),
        spikeinterface_version: Some("0.105.0".into()),
        gpu: Some(GpuRuntimeInfo {
            backend: "none".into(),
            available: false,
            device_count: 0,
            devices: Vec::new(),
            torch_version: None,
            cuda_version: None,
            hip_version: None,
            mps_available: false,
        }),
        sorters: vec![SorterAvailability {
            sorter: SorterId::Lupin,
            available: true,
            version: Some("win-mock".into()),
            supported_devices: vec![ComputeDevice::Cpu],
            resolved_auto_device: Some(ComputeDevice::Cpu),
            error: None,
            python_executable: None,
            python_version: None,
            spikeinterface_version: None,
            gpu: None,
        }],
    };
    fs::write(&response_path, serde_json::to_string(&mock_report).unwrap()).unwrap();
    let wrapper = base.path().join("lupin-mock.cmd");
    fs::write(
        &wrapper,
        "@echo off\r\ncopy /y \"%SORREL_TEST_MOCK_RESPONSE%\" \"%~6\" >nul\r\n",
    )
    .unwrap();

    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "rerun::tests::windows_list_sorters_keeps_healthy_override_when_automatic_discovery_fails",
        ])
        .env(CHILD, "1")
        .env("SORREL_TEST_MOCK_RESPONSE", &response_path)
        .env("PATH", "")
        .env_remove("SORREL_PYTHON")
        .env_remove("SORREL_SORTER_PYTHON");
    for id in SorterId::ALL {
        command.env_remove(format!(
            "SORREL_SORTER_PYTHON_{}",
            id.as_str().to_ascii_uppercase()
        ));
    }
    command.env("SORREL_SORTER_PYTHON_LUPIN", &wrapper);
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(windows)]
#[test]
fn windows_relative_path_entry_preserves_trailing_space_and_long_job_dir_allocation() {
    use std::os::windows::ffi::OsStrExt;

    let space_dir = Path::new(r".\trail ");
    let resolved_space = windows_job::resolve_relative_path_entry(space_dir).unwrap();
    assert_eq!(
        resolved_space.file_name(),
        Some(std::ffi::OsStr::new("trail "))
    );
    assert_eq!(
        std::path::absolute(resolved_space.join("python.exe")).unwrap(),
        std::path::absolute(space_dir.join("python.exe")).unwrap()
    );
    let dot_dir = Path::new(r".\trail.");
    let resolved_dot = windows_job::resolve_relative_path_entry(dot_dir).unwrap();
    assert_eq!(
        std::path::absolute(resolved_dot.join("python.exe")).unwrap(),
        std::path::absolute(dot_dir.join("python.exe")).unwrap()
    );

    let trusted_parent = JobDir::root().unwrap();
    let base = tempfile::tempdir_in(&trusted_parent).unwrap();
    let mut deep_root = base.path().to_path_buf();
    while deep_root.as_os_str().encode_wide().count() < 230 {
        deep_root.push("long_segment_0123456789");
    }
    let prepared = JobDir::prepare_trusted_root(&deep_root).unwrap();
    let job = JobDir::allocate_in(&prepared, 99, false).unwrap();
    let utf16_len = job.path.as_os_str().encode_wide().count();
    assert!(
        utf16_len > 248,
        "expected >248 UTF-16 code units, got {utf16_len} ({})",
        job.path.display()
    );
    assert!(job.path.is_dir());
}

#[cfg(unix)]
mod subprocess {
    use std::net::{SocketAddr, TcpStream};
    use std::os::unix::fs::PermissionsExt;

    use sorrel_data::PhyLabelOp;
    use sorrel_io::{ChannelId, RawFile, SampleIndex, TraceDtype, TraceSamples, TraceSlice};

    use super::*;

    const DONOR: ClusterId = ClusterId(0);
    const DEST: ClusterId = ClusterId(1);
    const FRAMES: usize = 10_000;
    const CHANNELS: usize = 4;

    struct Fixture {
        dir: tempfile::TempDir,
        recording: PathBuf,
        trace: Vec<f32>,
        spikes: [Vec<SampleIndex>; 2],
    }

    impl Fixture {
        fn new() -> Self {
            Self::with_spike_offset(0, FRAMES)
        }

        fn with_spike_offset(offset: u64, frames: usize) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let recording = dir.path().join("recording.dat");
            let spikes = [
                [1000, 1999, 2000, 3000, 3500, 4000, 6000, 8000].as_slice(),
                [2200, 3200, 3502, 4200].as_slice(),
            ]
            .map(|times| {
                times
                    .iter()
                    .map(|time| SampleIndex(time + offset))
                    .collect::<Vec<_>>()
            });
            let mut trace = vec![0.0_f32; frames * CHANNELS];
            for time in spikes.iter().flatten() {
                trace[time.0 as usize * CHANNELS] = -10.0;
            }
            fs::write(
                &recording,
                trace
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            Self {
                dir,
                recording,
                trace,
                spikes,
            }
        }

        fn stub(&self, script: &str) -> RerunExecConfig {
            let python3 = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
                .map(|entry| entry.join("python3"))
                .find(|path| path.is_file())
                .expect("python3 on PATH for test");
            let path = self.dir.path().join("mock interpreter");
            fs::write(&path, format!("#!{}\n{script}", python3.display())).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            RerunExecConfig {
                timeout_secs: 5,
                keep_artifacts: false,
                python_override: Some(path),
            }
        }
    }

    impl DataProvider for Fixture {
        type Label = PhyLabel;

        fn sample_rate(&self) -> f32 {
            1000.0
        }
        fn n_channels(&self) -> u32 {
            CHANNELS as u32
        }
        fn n_samples(&self) -> SampleIndex {
            SampleIndex((self.trace.len() / CHANNELS) as u64)
        }
        fn n_clusters(&self) -> u32 {
            self.spikes.len() as u32
        }
        fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
            &self.spikes[cluster.idx()]
        }
        fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
            let offset = start.0 as usize * CHANNELS;
            TraceSlice {
                start,
                n_channels: self.n_channels(),
                samples: TraceSamples::F32(&self.trace[offset..offset + len as usize * CHANNELS]),
            }
        }
        fn initial_labels(&self) -> Vec<Self::Label> {
            vec![PhyLabel::Unsorted; self.spikes.len()]
        }
        fn has_trace(&self) -> bool {
            true
        }
        fn raw_file(&self) -> Option<RawFile> {
            Some(RawFile {
                path: self.recording.clone(),
                dtype: TraceDtype::F32,
                offset: 0,
                hp_filtered: true,
            })
        }
        fn phy_dir(&self) -> Option<&Path> {
            Some(self.dir.path())
        }
    }

    impl HasGeometry for Fixture {
        fn channel_positions(&self) -> &[[f32; 2]] {
            &[[0., 0.], [0., 20.], [0., 40.], [0., 60.]]
        }
        fn channel_shanks(&self) -> &[u32] {
            &[9, 9, 9, 9]
        }
        fn channel_map(&self) -> &[ChannelId] {
            &[ChannelId(0), ChannelId(2), ChannelId(1), ChannelId(3)]
        }
    }

    impl ApplyPhyLabel for Fixture {
        fn label_from_op(op: PhyLabelOp) -> PhyLabel {
            sorrel_io::KilosortProvider::label_from_op(op)
        }
    }

    fn plan(host: &SessionHost<Fixture>, device: ComputeDevice) -> RerunPlan {
        plan_for_sorter(host, SorterId::Lupin, device)
    }

    fn plan_for_sorter(
        host: &SessionHost<Fixture>,
        sorter: SorterId,
        device: ComputeDevice,
    ) -> RerunPlan {
        plan_bounded_rerun(
            &host.read(),
            DONOR,
            &RerunPlanConfig {
                window_core: Some((2000, 6000)),
                pad_sec: 1.0,
                min_effective_pad_sec: 0.5,
                min_core_sec: 1.0,
                max_core_sec: 7.0,
                sorter,
                device,
                ..RerunPlanConfig::default()
            },
        )
        .unwrap()
    }

    fn listener_command(ready: &Path) -> Command {
        let mut command = Command::new("python3");
        command
            .args([
                "-c",
                r#"
import os, socket, sys, time
from pathlib import Path
if os.fork() == 0:
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    ready = Path(sys.argv[1])
    tmp = ready.with_suffix('.tmp')
    tmp.write_text(f'127.0.0.1:{sock.getsockname()[1]}')
    tmp.replace(ready)
time.sleep(30)
"#,
            ])
            .arg(ready);
        command
    }

    fn listener_address(ready: &Path) -> SocketAddr {
        fs::read_to_string(ready)
            .expect("descendant never opened its listener")
            .parse()
            .unwrap()
    }

    fn assert_listener_closed(addr: SocketAddr) {
        // SIGKILL delivery and descriptor closure may trail the leader's wait.
        let start = Instant::now();
        while TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok() {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "descendant survived group termination"
            );
            std::thread::sleep(POLL_INTERVAL);
        }
    }

    #[test]
    fn cancel_kills_the_process_group_and_reaps_the_leader() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let job = scope.spawn(|| run_sidecar(listener_command(&ready), 5, &cancel));
            let start = Instant::now();
            while !ready.exists() && start.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(POLL_INTERVAL);
            }
            let addr = listener_address(&ready);
            TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
            let cancelled_at = Instant::now();
            cancel.store(true, Ordering::Relaxed);
            let error = job.join().unwrap().err().expect("job should be cancelled");
            assert!(error.to_string().contains("cancelled"));
            assert!(cancelled_at.elapsed() < Duration::from_secs(2));
            assert_listener_closed(addr);
        });
    }

    #[test]
    fn cancellation_during_probe_all_is_not_a_runtime_failure() {
        let fixture = Fixture::new();
        let ready = fixture.dir.path().join("probe-ready");
        let exec = fixture.stub(
            "from pathlib import Path\nimport time\nPath(__file__).with_name('probe-ready').touch()\ntime.sleep(10)",
        );
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let job = scope.spawn(|| probe_all_sorters(&exec, &cancel));
            let started = Instant::now();
            while !ready.exists() && started.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(POLL_INTERVAL);
            }
            assert!(ready.exists(), "sorter probe did not start");
            cancel.store(true, Ordering::Relaxed);
            assert_eq!(job.join().unwrap().unwrap_err(), "rerun cancelled");
        });
    }

    #[test]
    fn timeout_kills_the_process_group_and_reaps_the_leader() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        let start = Instant::now();
        let error = run_sidecar(listener_command(&ready), 1, &AtomicBool::new(false))
            .err()
            .expect("job should time out");
        assert!(error.to_string().contains("timed out after 1s"));
        assert!(start.elapsed() < Duration::from_secs(3));
        assert_listener_closed(listener_address(&ready));
    }

    #[test]
    fn probe_kills_worker_when_sidecar_leader_exits() {
        let fixture = Fixture::new();
        for status in [0, 1] {
            let ready = fixture.dir.path().join("worker-listener");
            let exec = fixture.stub(
                &r#"
import os, runpy, socket, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
ready = Path(__file__).with_name('worker-listener')
if os.fork() == 0:
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    tmp = ready.with_suffix('.tmp')
    tmp.write_text(f'127.0.0.1:{sock.getsockname()[1]}')
    tmp.replace(ready)
    time.sleep(5)
    os._exit(0)
while not ready.exists():
    time.sleep(0.01)
if TEST_STATUS == 0:
    sys.modules['torch'] = None
    sys.modules['spikeinterface'] = NS(__version__='0.106', sorters=NS(sorter_dict={}))
    try:
        runpy.run_path(sys.argv.pop(1), run_name='__main__')
    except SystemExit as exc:
        os._exit(exc.code)
os._exit(TEST_STATUS)
"#
                .replace("TEST_STATUS", &status.to_string()),
            );
            let result = probe_sorter(SorterId::Lupin, &exec, &AtomicBool::new(false));
            assert_listener_closed(listener_address(&ready));
            fs::remove_file(ready).unwrap();
            if status == 0 {
                assert_eq!(result.unwrap().sorters[0].sorter, SorterId::Lupin);
            } else {
                assert!(result.unwrap_err().contains("sorter probe failed"));
            }
        }
    }

    #[test]
    fn overflowing_stdout_and_stderr_keep_only_their_tails() {
        let mut command = Command::new("python3");
        command.args(["-c", "import sys; print('x' * 2000000 + 'stdout end'); print('y' * 2000000 + 'stderr end', file=sys.stderr)"]);
        let exit = run_sidecar(command, 5, &AtomicBool::new(false)).unwrap();
        assert!(exit.status.success());
        assert_eq!(exit.stdout.len(), LOG_LIMIT);
        assert_eq!(exit.stderr.len(), LOG_LIMIT);
        assert!(exit.stdout.ends_with("stdout end\n"));
        assert!(exit.stderr.ends_with("stderr end\n"));
    }

    #[test]
    fn probe_unavailable_preserves_structured_failure() {
        let fixture = Fixture::new();
        let exec = fixture.stub(r#"
import runpy, sys, types
sys.modules['torch'] = None
sys.modules['spikeinterface'] = types.SimpleNamespace(__version__='0.106', sorters=types.SimpleNamespace(sorter_dict={}))
script = sys.argv.pop(1)
runpy.run_path(script, run_name='__main__')
"#);
        let report = probe_sorter(SorterId::Lupin, &exec, &AtomicBool::new(false)).unwrap();
        assert!(!report.sorters[0].available);
        assert_eq!(
            report.sorters[0].error.as_deref(),
            Some("lupin is not registered in this SpikeInterface")
        );
    }

    #[test]
    fn probe_all_preserves_structured_runtime_and_filters_to_the_registry() {
        let fixture = Fixture::new();
        let stub = r#"
import runpy, sys
from types import SimpleNamespace as NS
backend = 'TEST_BACKEND'
gpu = backend in ('cuda', 'rocm')
sys.modules['torch'] = NS(__version__='test-torch', version=NS(
    cuda='12.8' if backend == 'cuda' else None, hip='7.0' if backend == 'rocm' else None),
    backends=NS(mps=NS(is_available=lambda: backend == 'mps')),
    cuda=NS(is_available=lambda: gpu, device_count=lambda: 2, get_device_name=lambda i: f'gpu-{i}'))
sorter = NS(is_installed=lambda: True, get_sorter_version=lambda: '1')
def installed(version):
    # No package installs influence these fixture results.
    return NS(is_installed=lambda: True, get_sorter_version=lambda: version)
sys.modules['packaging.version'] = NS(Version=lambda s: tuple(map(int, s.split('.'))))
sys.version_info = (3, 11)
sys.modules['hdbscan'] = None
sorters = NS(sorter_dict=dict(lupin=sorter, rtsort=sorter, simple=sorter, spykingcircus2=sorter, kilosort3=sorter,
                              kilosort4=installed('4.1.0'), vanillasort=installed('0.2.1'),
                              dartsort=sorter),
             get_default_sorter_params=lambda name: {})
sys.modules['spikeinterface'] = NS(__version__='0.106', sorters=sorters)
print('x' * 100000)
script = sys.argv.pop(1)
runpy.run_path(script, run_name='__main__')
"#;
        for (backend, device, count) in [
            ("cuda", ComputeDevice::Cuda(None), 2),
            ("rocm", ComputeDevice::Rocm(None), 2),
            ("mps", ComputeDevice::Mps, 1),
            ("none", ComputeDevice::Cpu, 0),
        ] {
            let exec = fixture.stub(&stub.replace("TEST_BACKEND", backend));
            let report = probe_all_sorters(&exec, &AtomicBool::new(false)).unwrap();
            let gpu = report.gpu.as_ref().unwrap();
            assert_eq!(gpu.backend, backend);
            assert_eq!(gpu.available, count > 0);
            assert_eq!(gpu.device_count, count);
            assert_eq!(gpu.devices.len(), count);
            assert_eq!(
                gpu.hip_version.as_deref(),
                (backend == "rocm").then_some("7.0")
            );
            assert_eq!(
                gpu.cuda_version.as_deref(),
                (backend == "cuda").then_some("12.8")
            );
            assert_eq!(gpu.mps_available, backend == "mps");
            let lookup = |id| {
                report
                    .sorters
                    .iter()
                    .find(|entry| entry.sorter == id)
                    .unwrap()
            };
            assert_eq!(lookup(SorterId::Lupin).resolved_auto_device, Some(device));
            assert_eq!(lookup(SorterId::Lupin).gpu.as_ref(), Some(gpu));
            assert_eq!(lookup(SorterId::RtSort).available, backend == "cuda");
            assert_eq!(
                lookup(SorterId::SpykingCircus2).resolved_auto_device,
                Some(ComputeDevice::Cpu)
            );
            assert!(!lookup(SorterId::Simple).available);
            assert!(lookup(SorterId::Simple)
                .error
                .as_deref()
                .unwrap()
                .contains("hdbscan"));
            for (id, minimum) in [
                (SorterId::Kilosort4, "4.1.1"),
                (SorterId::VanillaSort, "0.2.2"),
                (SorterId::Dartsort, "Python >= 3.12"),
            ] {
                let entry = lookup(id);
                assert!(!entry.available);
                assert!(entry.error.as_deref().unwrap().contains(minimum));
            }
            for entry in &report.sorters {
                let expected = [
                    ComputeDevice::Cpu,
                    ComputeDevice::Cuda(None),
                    ComputeDevice::Rocm(None),
                    ComputeDevice::Mps,
                ]
                .into_iter()
                .filter(|device| entry.sorter.spec().validate_device(*device).is_ok());
                assert!(entry.supported_devices.iter().copied().eq(expected));
            }
        }
    }

    const EMBEDDED_SIDECAR_STUB: &str = r#"
import runpy, sys, types
from pathlib import Path
from types import SimpleNamespace as NS

class Recording:
    def __init__(self, chain=()):
        self.chain = chain
    def frame_slice(self, *, start_frame, end_frame):
        assert (start_frame, end_frame) == (1000, 7000)
        return self
    def select_channels(self, cols):
        assert cols == [0, 2, 1, 3]
        return self
    def set_probe(self, probe, *, group_mode):
        assert group_mode == 'by_shank'
        return self
    def annotate(self, *, is_filtered):
        assert is_filtered is True
        self.chain += ('annotated',)

def highpass(recording, **kwargs):
    assert kwargs == dict(freq_min=300, dtype='float32')
    return Recording(recording.chain + ('highpass',))

def cmr(recording, **kwargs):
    assert kwargs == dict(reference='global', operator='median', dtype='float32')
    return Recording(recording.chain + ('cmr',))

class Wobble:
    def __init__(self, recording, templates, *, engine):
        assert engine == 'torch'
        self.torch_device = 'cpu'

matching_methods = {'wobble': Wobble}

def run_sorter(name, recording, **kwargs):
    assert name == p['sorter']
    assert recording.chain == expected_sorter_chain, recording.chain
    if 'template_matching_kwargs' in kwargs:
        assert kwargs['template_matching_kwargs']['torch_device'] == expected_torch_device
    elif expected_torch_device != 'cpu':
        matcher = matching_methods[kwargs['template_matching_engine']](recording, None)
        assert matcher.torch_device == expected_torch_device
    return NS(get_unit_ids=lambda: [7], get_unit_spike_train=lambda *args, **kwargs: [1234])

sys.modules.update({
    'numpy': NS(arange=range, dtype=lambda value: NS(itemsize=4), sort=lambda frames: NS(
        dtype=int, tolist=lambda: frames), issubdtype=issubclass, integer=int),
    'probeinterface': NS(Probe=lambda **kw: NS(set_contacts=lambda *a, **kw: None,
                                               set_device_channel_indices=lambda *a: None)),
    'spikeinterface.core': NS(BinaryRecordingExtractor=lambda **kw: Recording()),
    'spikeinterface.preprocessing': NS(highpass_filter=highpass, common_reference=cmr),
    'spikeinterface.sortingcomponents.matching.method_list': NS(matching_methods=matching_methods),
    'spikeinterface': NS(sorters=NS(
        sorter_dict={name: NS(is_installed=lambda: True, get_sorter_version=lambda: '1')
                     for name in ('lupin', 'spykingcircus2', 'tridesclous2', 'mountainsort5', 'simple')},
        get_default_sorter_params=lambda name: {} if use_legacy_lupin else {'template_matching_kwargs': {}},
        run_sorter=run_sorter)),
    'torch': NS(__version__='test', version=NS(hip='7.0'), backends=NS(),
                cuda=NS(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda i: 'AMD')),
})
sidecar = runpy.run_path(sys.argv[1])
run = sidecar['run']
def peak(recording, cols, frames):
    assert recording.chain == expected_peak_chain, recording.chain
    return 2
run.__globals__['peak_raw_col'] = peak
import json
flags = dict(zip(sys.argv[2::2], sys.argv[3::2]))
plan_path, out, work = map(Path, (flags['--plan'], flags['--out'], flags['--work-dir']))
plan = json.loads(plan_path.read_text())
p = plan['provenance']
if p['sorter'] != 'lupin':
    expected_sorter_chain = ('annotated',)
    expected_peak_chain = ('annotated', 'cmr')
    expected_torch_device = 'cpu'
    use_legacy_lupin = True
    def unexpected_gpu_probe():
        raise AssertionError('CPU-only sorter probed the GPU runtime')
    run.__globals__.update(find_spec=lambda _: True, gpu_runtime=unexpected_gpu_probe)
    run(plan_path, out, work)
    sys.exit(0)
outcome = []
for owner, highpassed, device, use_legacy_lupin, expected_sorter_chain, expected_peak_chain, expected_torch_device in (
    ('sorter', False, 'auto', False, (), ('highpass', 'cmr'), 'cuda'),
    ('sorrel', False, 'rocm:0', True, ('highpass', 'cmr'), ('highpass', 'cmr'), 'cuda:0'),
    ('sorter', True, 'cpu', True, ('annotated',), ('annotated', 'cmr'), 'cpu'),
    ('sorrel', True, 'cpu', False, ('annotated', 'cmr'), ('annotated', 'cmr'), 'cpu'),
):
    p.update(preprocessing_owner=owner, already_highpassed=highpassed, requested_device=device)
    plan_path.write_text(json.dumps(plan))
    run(plan_path, out, work)
    payload = json.loads(out.read_text())
    assert payload['units'][0]['peak_raw_col'] == 2
    assert payload['provenance']['resolved_device'] == ('rocm' if device == 'auto' else device)
    assert payload['provenance']['effective_params_json']['apply_preprocessing'] == (
        owner == 'sorter' and not highpassed)
    outcome.append(payload)
for device, diagnostic in [('cuda', 'unavailable'), ('rocm:1', 'out of range'), ('mps', 'unavailable')]:
    p['requested_device'] = device
    plan_path.write_text(json.dumps(plan))
    try:
        run(plan_path, out, work)
    except ValueError as exc:
        assert diagnostic in str(exc), exc
    else:
        raise AssertionError(f'{device} silently fell back')
out.write_text(json.dumps(outcome[0]))
"#;

    #[test]
    fn real_sidecar_preserves_preprocessing_ownership_and_rejects_unavailable_devices() {
        let fixture = Fixture::new();
        let exec = fixture.stub(EMBEDDED_SIDECAR_STUB);
        let host = SessionHost::new(Session::in_memory(fixture));
        let plan = plan(&host, ComputeDevice::Auto);
        let payload = execute_bounded_rerun(&plan, &exec, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            payload.provenance.resolved_device,
            ComputeDevice::Rocm(None)
        );
        assert_eq!(payload.units[0].peak_raw_col, Some(2));
    }

    #[test]
    fn real_sidecar_accepts_explicit_cpu_for_every_cpu_only_sorter() {
        let fixture = Fixture::new();
        let exec = fixture.stub(EMBEDDED_SIDECAR_STUB);
        let host = SessionHost::new(Session::in_memory(fixture));
        for sorter in [
            SorterId::SpykingCircus2,
            SorterId::Tridesclous2,
            SorterId::MountainSort5,
            SorterId::Simple,
        ] {
            let plan = plan_for_sorter(&host, sorter, ComputeDevice::Cpu);
            let payload = execute_bounded_rerun(&plan, &exec, &AtomicBool::new(false))
                .unwrap_or_else(|error| panic!("{sorter}: {error}"));
            assert_eq!(payload.provenance.resolved_device, ComputeDevice::Cpu);
            assert_eq!(payload.units[0].crop_frames, [1234]);
        }
    }

    const OUTPUT_STUB: &str = r#"
import argparse, json, os, sys
from pathlib import Path
parser = argparse.ArgumentParser()
for arg in ('--plan', '--out', '--work-dir'):
    parser.add_argument(arg, type=Path, required=True)
a = parser.parse_args(sys.argv[2:])
assert Path(sys.argv[1]).is_file() and a.plan.parent == a.out.parent == a.work_dir.parent
plan = json.loads(a.plan.read_text())
p = plan['provenance']
cols = [c['raw_col'] for c in p.pop('channels')]
assert cols == [0, 2, 1, 3]
offset = p['core_start'] - 2000
fields = ('dataset_identity', 'raw_path', 'sample_rate_hz', 'pad_start', 'pad_end', 'segment_index',
          'sorter', 'requested_device', 'preprocessing_owner')
provenance = {key: p[key] for key in fields}
provenance.update(plan_id=plan['plan_id'], channel_raw_cols=cols, sorter_version='stub-1',
                  resolved_device='cpu', effective_params_json={
                      **p['effective_sorter_params_json'], 'template_matching_kwargs': {'torch_device': 'cpu'}})
counter = Path(__file__).with_name('runs')
runs = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(runs + 1))
trains = [
    (7, [1000, 1999, 2000, 2200, 3501, 4000, 4200, 5000, 6000]),
    (8, [3000, 3200]),
    (9, [5100]),
]
units = [dict(unit_id=15-uid if offset and runs and uid in (7, 8) else uid,
              crop_frames=[t+offset-p['pad_start'] for t in train if not offset or t != 6000],
              peak_raw_col=0)
         for uid, train in trains]
a.work_dir.mkdir()
tmp = a.out.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(provenance=provenance, units=units)))
os.replace(tmp, a.out)
"#;

    #[test]
    fn mock_sidecar_scores_bipartite_evidence_and_only_applies_core_matches() {
        let fixture = Fixture::new();
        let exec = fixture.stub(OUTPUT_STUB);
        let host = SessionHost::new(Session::in_memory(fixture));
        let explicit = plan(&host, ComputeDevice::Rocm(Some(0)));
        assert!(
            execute_bounded_rerun(&explicit, &exec, &AtomicBool::new(false))
                .unwrap_err()
                .contains("resolved_device cpu does not match explicit request rocm:0")
        );
        let plan = plan(&host, ComputeDevice::Auto);
        let mut payload = execute_bounded_rerun(&plan, &exec, &AtomicBool::new(false)).unwrap();
        let config = RerunMatchConfig {
            tolerance_samples: 1,
            min_shift_samples: 50,
            ..RerunMatchConfig::default()
        };
        let report = evaluate_rerun_output(&plan, &payload, &config).unwrap();
        assert_eq!(
            report
                .matrix
                .cells
                .iter()
                .map(|c| (c.rerun_unit, c.curated_cluster, c.matched_count))
                .collect::<Vec<_>>(),
            [(7, 0, 2), (7, 1, 2), (8, 0, 1), (8, 1, 1)]
        );
        let unit = &report.matrix.rerun_units[0];
        assert_eq!(
            (
                unit.total_core_detections,
                unit.matched_detections,
                unit.contested_detections,
                unit.unmatched_detections
            ),
            (6, 4, 1, 1)
        );
        assert!(report.matrix.chance_shift_trials > 0);
        let mut text = Vec::new();
        write_evidence(&mut text, &Output::new(&plan, &report)).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("9\t1\t0\t0.0000\t0.0000\tN/A\tN/A"));
        assert!(text.contains("Rerun unit 7: 1 contested, 1 unmatched (advisory only)"));
        assert_eq!(host.read().spike_times(DONOR).len(), 8);

        payload.provenance.channel_raw_cols.reverse();
        assert!(evaluate_rerun_output(&plan, &payload, &config)
            .unwrap_err()
            .contains("provenance mismatch: channel_raw_cols"));
        let commit = report
            .commit_plan_for_candidate(&plan, &host.read(), DEST, 7, Method::Algo("rerun".into()))
            .unwrap();
        let outcome = apply_rehome(&host, Actor::Human, &commit).unwrap();
        assert_eq!(outcome.moved_count, 2);
        let session = host.read();
        assert_eq!(
            session.spike_times(DONOR),
            [1000, 1999, 3000, 3500, 6000, 8000].map(SampleIndex)
        );
        assert_eq!(
            session.spike_times(DEST),
            [2000, 2200, 3200, 3502, 4000, 4200].map(SampleIndex)
        );
    }

    #[test]
    fn apply_refuses_permuted_unit_ids_and_replays_reviewed_output_without_rerunning() {
        let fixture = Fixture::with_spike_offset(4000, 22_000);
        let exec = fixture.stub(OUTPUT_STUB);
        let dir = fixture.dir.path().to_owned();
        let ctx = OpenCtx {
            save_dir: dir.clone(),
            remote: false,
            reseal_on_save: false,
            positions: Vec::new(),
            shanks: Vec::new(),
            metrics: Default::default(),
            nwb_start_time: 0.0,
            depth_source: None,
        };
        let host = SessionHost::new(Session::in_memory(fixture));
        let path = dir.join("review.json");
        let counter = dir.join("runs");
        let common = [
            "--core-start",
            "6000",
            "--core-end",
            "16000",
            "--pad-sec",
            "5",
            "--python",
            exec.python_override.as_ref().unwrap().to_str().unwrap(),
            "--timeout-sec",
            "5",
        ];
        let apply = ["--apply-candidate", "1", "--rerun-unit", "7"];
        assert_eq!(
            parse(&[&common[..], &apply].concat()).unwrap_err().kind(),
            ErrorKind::MissingRequiredArgument
        );
        assert!(!counter.exists());

        let (_, review) =
            args(&[&common[..], &["--write-output", path.to_str().unwrap()]].concat());
        let mut text = Vec::new();
        review.run(&host, &ctx, &mut text).unwrap();
        let digest = String::from_utf8(text).unwrap();
        let digest = digest
            .lines()
            .find_map(|line| {
                line.strip_prefix(
                    "Suggestion: rerun_unit=7 candidate=1 matched_count=2 apply_digest=",
                )
            })
            .expect("review did not report the unit and digest");
        assert_eq!(fs::read_to_string(&counter).unwrap(), "1");

        let assert_unchanged = || {
            let session = host.read();
            assert_eq!(session.spike_times(DONOR), session.provider.spikes[0]);
            assert_eq!(session.spike_times(DEST), session.provider.spikes[1]);
            assert_eq!(session.history_len(), 0);
            assert_eq!(session.journal().n_records(), 0);
        };
        let (_, fresh_apply) = args(&[&common[..], &apply, &["--apply-digest", digest]].concat());
        let err = fresh_apply.run(&host, &ctx, io::sink()).unwrap_err();
        assert_eq!(
            err.to_string(),
            "rerun apply digest mismatch: rerun unit or matched rows changed since review"
        );
        assert_eq!(fs::read_to_string(&counter).unwrap(), "2");
        assert_unchanged();

        let (_, replay) = args(
            &[
                &common[..],
                &apply,
                &["--from-output", path.to_str().unwrap()],
            ]
            .concat(),
        );
        replay.run(&host, &ctx, io::sink()).unwrap();
        assert_eq!(fs::read_to_string(&counter).unwrap(), "2");
        let session = host.read();
        assert_eq!(
            session.spike_times(DONOR),
            [5000, 5999, 7000, 7500, 10000, 12000].map(SampleIndex)
        );
        assert_eq!(
            session.spike_times(DEST),
            [6000, 6200, 7200, 7502, 8000, 8200].map(SampleIndex)
        );
        assert_eq!(session.history_len(), 1);
        assert_eq!(session.journal().n_records(), 1);
    }
}

#[cfg(windows)]
mod windows_subprocess {
    use std::net::{SocketAddr, TcpListener, TcpStream};

    use super::*;

    const ROLE: &str = "SORREL_TEST_JOB_ROLE";
    const READY: &str = "SORREL_TEST_JOB_READY";

    fn helper(role: &str, ready: &Path) -> Command {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "rerun::tests::windows_subprocess::job_tree_helper",
            ])
            .env(ROLE, role)
            .env(READY, ready);
        command
    }

    #[test]
    fn job_tree_helper() {
        let Ok(role) = std::env::var(ROLE) else {
            return;
        };
        let ready = PathBuf::from(std::env::var_os(READY).unwrap());
        match role.as_str() {
            "leader" => {
                let status = helper("child", &ready).status().unwrap();
                assert!(status.success());
            }
            "child" => {
                let status = helper("grandchild", &ready).status().unwrap();
                assert!(status.success());
            }
            "grandchild" => {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let tmp = ready.with_extension("tmp");
                fs::write(&tmp, listener.local_addr().unwrap().to_string()).unwrap();
                fs::rename(tmp, ready).unwrap();
                std::thread::sleep(Duration::from_secs(30));
                drop(listener);
            }
            _ => panic!("unexpected worker role"),
        }
    }

    fn wait_for_listener(ready: &Path) -> SocketAddr {
        let start = Instant::now();
        while !ready.exists() && start.elapsed() < Duration::from_secs(4) {
            std::thread::sleep(POLL_INTERVAL);
        }
        let addr = fs::read_to_string(ready)
            .expect("grandchild never opened its listener")
            .parse()
            .unwrap();
        TcpStream::connect_timeout(&addr, Duration::from_millis(100)).unwrap();
        addr
    }

    fn assert_listener_closed(addr: SocketAddr) {
        let start = Instant::now();
        while TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok() {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "grandchild survived job termination"
            );
            std::thread::sleep(POLL_INTERVAL);
        }
    }

    #[test]
    fn cancel_terminates_windows_job_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| run_sidecar(helper("leader", &ready), 6, &cancel));
            let addr = wait_for_listener(&ready);
            cancel.store(true, Ordering::Relaxed);
            let error = worker.join().unwrap().err().expect("expected cancellation");
            assert!(error.to_string().contains("cancelled"));
            assert_listener_closed(addr);
        });
    }

    #[test]
    fn timeout_terminates_windows_job_grandchild() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        std::thread::scope(|scope| {
            let worker =
                scope.spawn(|| run_sidecar(helper("leader", &ready), 5, &AtomicBool::new(false)));
            let addr = wait_for_listener(&ready);
            let error = worker.join().unwrap().err().expect("expected timeout");
            assert!(error.to_string().contains("timed out after 5s"));
            assert_listener_closed(addr);
        });
    }
}
