use std::collections::VecDeque;
#[cfg(not(windows))]
use std::fs::DirBuilder;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
#[cfg(not(windows))]
use std::process::Child;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use clap::{builder::TypedValueParser, Args};
use serde::Serialize;
use sorrel_compute::rerun::RerunMatchConfig;
use sorrel_data::rehome::{apply_rehome, RehomeCommitOutcome};
#[cfg(all(test, unix))]
use sorrel_data::rerun::{evaluate_rerun_output, plan_bounded_rerun};
use sorrel_data::rerun::{
    evaluate_rerun_output_cancellable, plan_bounded_rerun_cancellable, RerunEvidenceReport,
    RerunOutputPayload, RerunPlan, RerunPlanConfig,
};
use sorrel_data::sorters::{
    ComputeDevice, PreprocessingOwner, SorterAvailability, SorterId, SorterProbeReport,
};
use sorrel_data::{Actor, Method, Session, SessionHost};
use sorrel_io::kilosort::PhyLabel;
use sorrel_io::{ClusterId, DataProvider, HasGeometry};

use super::{
    phy_label_str, python_sidecar_command, save_dir_session, seeded, ApplyPhyLabel, OpenArgs,
    OpenCtx, Seed, SessionVisitor,
};

#[cfg(windows)]
mod windows_job;

const SCRIPT: &str = include_str!("sorrel_rerun.py");
const LOG_LIMIT: usize = 64 * 1024;
const POLL_INTERVAL: Duration = Duration::from_millis(20);
static CLI_CANCEL: AtomicBool = AtomicBool::new(false);

pub const DEFAULT_RERUN_TIMEOUT_SECS: u64 = 600;

pub struct RerunExecConfig {
    pub timeout_secs: u64,
    pub keep_artifacts: bool,
    pub python_override: Option<PathBuf>,
}

impl Default for RerunExecConfig {
    fn default() -> Self {
        Self {
            timeout_secs: DEFAULT_RERUN_TIMEOUT_SECS,
            keep_artifacts: false,
            python_override: None,
        }
    }
}

fn resolve_sorter_command(sorter: SorterId, exec: &RerunExecConfig) -> Result<Command> {
    let python = exec
        .python_override
        .as_ref()
        .map(|path| path.as_os_str().to_os_string())
        .or_else(|| {
            std::env::var_os(format!(
                "SORREL_SORTER_PYTHON_{}",
                sorter.as_str().to_ascii_uppercase()
            ))
        })
        .or_else(|| std::env::var_os("SORREL_SORTER_PYTHON"))
        .or_else(|| std::env::var_os("SORREL_PYTHON"));
    const SI_PREPROCESSING: &str = "spikeinterface[preprocessing]>=0.105,<0.107";
    let sorter_uv_args: &[&str] = match sorter {
        SorterId::Lupin => &["--with", "spikeinterface[sorters_internal,lupin]>=0.105,<0.107"],
        SorterId::Kilosort4 => &["--with", SI_PREPROCESSING, "--with", "kilosort>=4.1.1"],
        SorterId::Dartsort => &[
            "--python",
            "3.12",
            "--with",
            SI_PREPROCESSING,
            "--with",
            "dartsort",
        ],
        SorterId::VanillaSort => &[
            "--with",
            "spikeinterface[preprocessing]>=0.106,<0.107",
            "--with",
            "vanillasort>=0.2.2",
        ],
        SorterId::RtSort => &[
            "--with",
            SI_PREPROCESSING,
            "--with",
            "braindance[rt-sort] @ git+https://github.com/braingeneers/braindance@b0b20dca21e409fd341ff369e9d384d4e149cdc5",
            "--with",
            "torch",
            "--with",
            "torch-tensorrt; sys_platform == 'linux'",
        ],
        SorterId::SpykingCircus2 => &["--with", "spikeinterface[spykingcircus2]>=0.105,<0.107"],
        SorterId::Tridesclous2 => &[
            "--with",
            "spikeinterface[sorters_internal,tridesclous2]>=0.105,<0.107",
        ],
        SorterId::MountainSort5 => &["--with", SI_PREPROCESSING, "--with", "mountainsort5"],
        SorterId::Simple => &["--with", "spikeinterface[sorters_internal]>=0.105,<0.107"],
    };
    let mut uv_args = Vec::with_capacity(2 + sorter_uv_args.len());
    uv_args.extend(["--no-config", "--no-project"]);
    uv_args.extend_from_slice(sorter_uv_args);
    let explicit_python = python.is_some();
    let mut command = python_sidecar_command(python.as_deref().map(Path::new), &uv_args)
        .context("locate rerun sidecar (install uv or set SORREL_PYTHON)")?;
    if explicit_python {
        command = pin_explicit_path(command)?;
    } else if command.get_args().next().is_some_and(|arg| arg == "run") {
        command
            .env_remove("UV_CONFIG_FILE")
            .env_remove("UV_WORKING_DIR")
            .env_remove("UV_WORKING_DIRECTORY");
    }
    Ok(command)
}

/// Pin non-empty relative `PATH` entries for explicit interpreter overrides
/// before `JobDir::prepare` switches `current_dir`, leaving `PATH` inherited
/// when every entry is already non-empty and absolute.
fn pin_explicit_path(mut command: Command) -> Result<Command> {
    let Some(path) = std::env::var_os("PATH") else {
        return Ok(command);
    };
    let mut changed = path.is_empty();
    let mut entries = Vec::new();
    for dir in std::env::split_paths(&path) {
        if dir.as_os_str().is_empty() {
            changed = true;
        } else if dir.is_absolute() {
            entries.push(dir);
        } else {
            changed = true;
            #[cfg(windows)]
            let resolved = windows_job::resolve_relative_path_entry(&dir)
                .with_context(|| format!("resolve relative PATH entry {}", dir.display()))?;
            #[cfg(not(windows))]
            let resolved = std::path::absolute(&dir)
                .with_context(|| format!("resolve relative PATH entry {}", dir.display()))?;
            entries.push(resolved);
        }
    }
    if !changed {
        return Ok(command);
    }
    // On Windows, setting child `PATH` shifts bare-name lookup from application/
    // system-first to PATH-first. Preserve Rust's inherited-PATH selection before
    // rewriting child `PATH`.
    #[cfg(windows)]
    {
        let program = Path::new(command.get_program());
        if let windows_job::BareExePin::Pin(resolved) =
            windows_job::plan_bare_executable_pin(program, &entries)?
        {
            let mut rebuilt = Command::new(resolved);
            rebuilt.args(command.get_args());
            for (key, value) in command.get_envs() {
                if let Some(value) = value {
                    rebuilt.env(key, value);
                } else {
                    rebuilt.env_remove(key);
                }
            }
            command = rebuilt;
        }
    }
    if entries.is_empty() {
        command.env_remove("PATH");
    } else {
        let joined = std::env::join_paths(entries)
            .context("cannot pin relative PATH entries for rerun sidecar")?;
        command.env("PATH", joined);
    }
    Ok(command)
}

fn same_command(a: &Command, b: &Command) -> bool {
    a.get_program() == b.get_program()
        && a.get_args().eq(b.get_args())
        && a.get_envs().eq(b.get_envs())
}

struct JobDir {
    path: PathBuf,
    keep: bool,
}

impl JobDir {
    #[cfg(target_os = "macos")]
    fn verify_macos_acl(path: &Path) -> io::Result<()> {
        use std::ffi::{c_char, c_int, c_uint, c_void, CString};
        use std::os::unix::ffi::OsStrExt;
        use std::ptr;

        const ACL_TYPE_EXTENDED: c_int = 0x0000_0100;
        const ACL_FIRST_ENTRY: c_int = 0;
        const ACL_NEXT_ENTRY: c_int = -1;
        const ACL_EXTENDED_DENY: c_uint = 2;

        extern "C" {
            fn acl_get_link_np(path_p: *const c_char, acl_type: c_int) -> *mut c_void;
            fn acl_get_entry(acl: *mut c_void, entry_id: c_int, entry_p: *mut *mut c_void)
                -> c_int;
            fn acl_get_tag_type(entry_d: *mut c_void, tag_type_p: *mut c_uint) -> c_int;
            fn acl_free(obj_p: *mut c_void) -> c_int;
        }

        struct AclGuard(*mut c_void);
        impl Drop for AclGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` was returned by `acl_get_link_np`.
                    unsafe { acl_free(self.0) };
                }
            }
        }

        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "NUL byte in rerun job root path",
            )
        })?;
        // SAFETY: `c_path` is NUL-terminated; `acl_get_link_np` does not follow symlinks.
        let acl = unsafe { acl_get_link_np(c_path.as_ptr(), ACL_TYPE_EXTENDED) };
        if acl.is_null() {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                let meta = fs::symlink_metadata(path)?;
                if meta.file_type().is_dir() && !meta.file_type().is_symlink() {
                    return Ok(());
                }
            }
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "cannot verify macOS extended ACL on rerun job path {}: {err}",
                    path.display()
                ),
            ));
        }
        let _guard = AclGuard(acl);
        let mut entry: *mut c_void = ptr::null_mut();
        let mut entry_id = ACL_FIRST_ENTRY;
        loop {
            // SAFETY: `acl` is live and `entry` receives the next entry pointer.
            let rc = unsafe { acl_get_entry(acl, entry_id, &mut entry) };
            if rc == -1 {
                break;
            }
            if rc != 0 || entry.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "failed to inspect macOS extended ACL on rerun job path {}",
                        path.display()
                    ),
                ));
            }
            let mut tag: c_uint = 0;
            // SAFETY: `entry` is a valid entry returned by `acl_get_entry`.
            if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "failed to read macOS ACL tag on rerun job path {}",
                        path.display()
                    ),
                ));
            }
            // Only DENY ACEs (e.g. macOS's default `group:everyone deny delete` on
            // `~/Library`) cannot grant access to other principals or inherit grants.
            if tag != ACL_EXTENDED_DENY {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "unsafe extended ACL grant on rerun job path {}",
                        path.display()
                    ),
                ));
            }
            entry_id = ACL_NEXT_ENTRY;
        }
        Ok(())
    }

    #[cfg(unix)]
    fn check_private_leaf(path: &Path, meta: &fs::Metadata, euid: u32) -> io::Result<()> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::MetadataExt;

        if meta.file_type().is_symlink()
            || !meta.file_type().is_dir()
            || meta.uid() != euid
            || meta.mode() & 0o777 != 0o700
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "rerun job root {} must be a writable 0700 directory",
                    path.display()
                ),
            ));
        }
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "NUL byte in rerun job root path",
            )
        })?;
        // SAFETY: `c_path` is a valid NUL-terminated path for this call.
        if unsafe { libc::access(c_path.as_ptr(), libc::R_OK | libc::W_OK | libc::X_OK) } != 0 {
            return Err(io::Error::last_os_error());
        }
        #[cfg(target_os = "macos")]
        Self::verify_macos_acl(path)?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn uid_is_mapped_in_uid_map(uid: u32, uid_map: &str) -> Option<bool> {
        let mut saw_entry = false;
        for line in uid_map.lines() {
            let mut fields = line.split_whitespace();
            let inside: u64 = fields.next()?.parse().ok()?;
            let _outside: u64 = fields.next()?.parse().ok()?;
            let count: u64 = fields.next()?.parse().ok()?;
            if fields.next().is_some() {
                return None;
            }
            saw_entry = true;
            let end = inside.checked_add(count)?;
            if (inside..end).contains(&u64::from(uid)) {
                return Some(true);
            }
        }
        saw_entry.then_some(false)
    }

    /// Inside a Linux unprivileged user namespace (such as Nix sandboxes or
    /// rootless containers), host-root ancestors like `/` project to
    /// `overflowuid` (typically `65534`), which is unmapped in `/proc/self/uid_map`
    /// and cannot be assumed by any process inside the namespace.
    #[cfg(target_os = "linux")]
    fn is_unmapped_userns_overflow_uid(uid: u32) -> bool {
        let overflow_uid = fs::read_to_string("/proc/sys/kernel/overflowuid")
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
            .unwrap_or(65534);
        if uid != overflow_uid {
            return false;
        }
        let Ok(uid_map) = fs::read_to_string("/proc/self/uid_map") else {
            return false;
        };
        matches!(Self::uid_is_mapped_in_uid_map(uid, &uid_map), Some(false))
    }

    #[cfg(unix)]
    fn is_trusted_ancestor_owner(uid: u32, euid: u32) -> bool {
        if uid == 0 || uid == euid {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            Self::is_unmapped_userns_overflow_uid(uid)
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    #[cfg(unix)]
    fn verify_trusted_canonical(
        canonical: &Path,
        euid: u32,
        require_private_leaf: bool,
    ) -> io::Result<()> {
        use std::os::unix::fs::MetadataExt;

        for ancestor in canonical.ancestors() {
            let meta = fs::symlink_metadata(ancestor)?;
            if require_private_leaf && ancestor == canonical {
                Self::check_private_leaf(ancestor, &meta, euid)?;
                continue;
            }
            if meta.file_type().is_symlink()
                || !meta.file_type().is_dir()
                || !Self::is_trusted_ancestor_owner(meta.uid(), euid)
                || meta.mode() & 0o022 != 0
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "untrusted ancestor {} for rerun job root {}",
                        ancestor.display(),
                        canonical.display()
                    ),
                ));
            }
            #[cfg(target_os = "macos")]
            Self::verify_macos_acl(ancestor)?;
        }
        Ok(())
    }

    #[cfg(unix)]
    fn prepare_trusted_root(root: &Path) -> io::Result<PathBuf> {
        // SAFETY: geteuid has no preconditions and returns the effective UID.
        let euid = unsafe { libc::geteuid() };
        Self::prepare_trusted_root_for(root, euid, 0)
    }

    #[cfg(unix)]
    fn prepare_trusted_root_for(
        root: &Path,
        euid: u32,
        allowed_symlink_uid: u32,
    ) -> io::Result<PathBuf> {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt};
        use std::path::Component;

        let root = std::path::absolute(root)?;
        let components: Vec<Component<'_>> = root.components().collect();
        let mut resolved = PathBuf::new();
        let mut missing_from = None;

        for (index, component) in components.iter().enumerate() {
            let is_leaf = index + 1 == components.len();
            match component {
                Component::CurDir => continue,
                Component::ParentDir => {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("parent traversal in rerun job path {}", root.display()),
                    ));
                }
                Component::RootDir | Component::Prefix(_) | Component::Normal(_) => {}
            }
            let candidate = resolved.join(component.as_os_str());
            let meta = match fs::symlink_metadata(&candidate) {
                Ok(meta) => meta,
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    missing_from = Some(index);
                    break;
                }
                Err(err) => return Err(err),
            };
            if !Self::is_trusted_ancestor_owner(meta.uid(), euid) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("untrusted owner on rerun job path {}", candidate.display()),
                ));
            }
            if meta.file_type().is_symlink() {
                if is_leaf || meta.uid() != allowed_symlink_uid {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("refusing symlink in rerun job path {}", candidate.display()),
                    ));
                }
                let target = fs::canonicalize(&candidate)?;
                Self::verify_trusted_canonical(&target, euid, false)?;
                resolved = target;
                continue;
            }
            if !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    format!("non-directory in rerun job path {}", candidate.display()),
                ));
            }
            if is_leaf {
                Self::check_private_leaf(&candidate, &meta, euid)?;
            } else {
                if meta.mode() & 0o022 != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "overly permissive rerun job path {} (mode {:o})",
                            candidate.display(),
                            meta.mode() & 0o7777
                        ),
                    ));
                }
                #[cfg(target_os = "macos")]
                Self::verify_macos_acl(&candidate)?;
            }
            resolved = candidate;
        }

        if let Some(start) = missing_from {
            for component in &components[start..] {
                match component {
                    Component::CurDir => continue,
                    Component::Normal(part) => resolved.push(part),
                    Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!("invalid component in rerun job path {}", root.display()),
                        ));
                    }
                }
            }
            let mut builder = DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(&resolved)?;
        }

        let root_meta = fs::symlink_metadata(&resolved)?;
        Self::check_private_leaf(&resolved, &root_meta, euid)?;

        let canonical = fs::canonicalize(&resolved)?;
        Self::verify_trusted_canonical(&canonical, euid, true)?;
        Ok(canonical)
    }

    #[cfg(windows)]
    fn prepare_trusted_root(root: &Path) -> io::Result<PathBuf> {
        windows_job::prepare_trusted_root(root)
    }

    #[cfg(not(any(unix, windows)))]
    fn prepare_trusted_root(root: &Path) -> io::Result<PathBuf> {
        let root = std::path::absolute(root)?;
        let mut builder = DirBuilder::new();
        builder.recursive(true);
        builder.create(&root)?;
        Ok(root)
    }

    fn candidate_roots() -> io::Result<Vec<PathBuf>> {
        let var = |key| {
            std::env::var_os(key)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        if let Some(dir) = var("SORREL_USER_DIR") {
            return Ok(vec![dir.join("rerun")]);
        }
        if cfg!(windows) {
            let dir = var("LOCALAPPDATA")
                .ok_or_else(|| io::Error::other("LOCALAPPDATA is not set"))?
                .join("sorrel")
                .join("rerun");
            return Ok(vec![dir]);
        }
        let mut candidates = Vec::new();
        if let Some(home) = var("HOME").filter(|path| path.is_absolute()) {
            candidates.push(if cfg!(target_os = "macos") {
                home.join("Library/Caches/sorrel/rerun")
            } else {
                home.join(".cache/sorrel/rerun")
            });
        }
        if let Some(runtime) = var("XDG_RUNTIME_DIR").filter(|path| path.is_absolute()) {
            candidates.push(runtime.join("sorrel/rerun"));
        }
        if candidates.is_empty() {
            return Err(io::Error::other("HOME is not set"));
        }
        Ok(candidates)
    }

    #[cfg(test)]
    fn root() -> io::Result<PathBuf> {
        let mut last_error = None;
        for candidate in Self::candidate_roots()? {
            match Self::prepare_trusted_root(&candidate) {
                Ok(root) => return Ok(root),
                Err(err) => last_error = Some(err),
            }
        }
        Err(last_error.unwrap_or_else(|| io::Error::other("HOME is not set")))
    }

    fn allocate_in(root: &Path, nonce: u128, keep: bool) -> io::Result<Self> {
        #[cfg(not(windows))]
        let builder = {
            let builder = DirBuilder::new();
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = builder;
                builder.mode(0o700);
                builder
            };
            builder
        };
        for attempt in 0..128 {
            let path = root.join(format!(
                "sorrel-rerun-{}-{nonce}-{attempt}",
                std::process::id()
            ));
            #[cfg(windows)]
            let created = windows_job::create_private_dir(&path);
            #[cfg(not(windows))]
            let created = builder.create(&path);
            match created {
                Ok(()) => {
                    #[cfg(target_os = "macos")]
                    if let Err(err) = Self::verify_macos_acl(&path) {
                        let _ = fs::remove_dir(&path);
                        return Err(err);
                    }
                    if keep {
                        eprintln!("Rerun artifacts: {}", path.display());
                    }
                    return Ok(Self { path, keep });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not reserve a rerun job directory",
        ))
    }

    // Use atomic directory creation inside a user-private root so concurrent
    // processes never share files and uv never searches shared temp ancestors.
    fn new(keep: bool) -> io::Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        Self::new_with_nonce(nonce, keep)
    }

    fn new_with_nonce(nonce: u128, keep: bool) -> io::Result<Self> {
        let mut last_error = None;
        for candidate in Self::candidate_roots()? {
            match Self::prepare_trusted_root(&candidate)
                .and_then(|root| Self::allocate_in(&root, nonce, keep))
            {
                Ok(job) => return Ok(job),
                Err(err) => last_error = Some(err),
            }
        }
        Err(last_error.unwrap_or_else(|| io::Error::other("HOME is not set")))
    }

    fn prepare(exec: &RerunExecConfig, mut command: Command) -> Result<(Self, Command)> {
        let job = Self::new(exec.keep_artifacts).context("create rerun job directory")?;
        let script = job.path.join("sorrel_rerun.py");
        fs::write(&script, SCRIPT).context("write sorrel_rerun.py")?;
        command.current_dir(&job.path);
        command.arg(script);
        Ok((job, command))
    }
}

impl Drop for JobDir {
    fn drop(&mut self) {
        if self.keep {
            return;
        }
        if let Err(err) = fs::remove_dir_all(&self.path) {
            log::warn!("remove rerun job directory {}: {err}", self.path.display());
        }
    }
}

struct SidecarExit {
    status: ExitStatus,
    stdout: String,
    stderr: String,
}

impl SidecarExit {
    fn diagnostic(&self) -> String {
        format!(
            "{}\nstdout (tail): {}\nstderr (tail): {}",
            self.status,
            self.stdout.trim(),
            self.stderr.trim()
        )
    }
}

fn capture_tail(mut pipe: impl Read + Send + 'static) -> Receiver<String> {
    let (send, receive) = mpsc::sync_channel(1);
    // Drain both streams independently of polling. A process that escaped the
    // job and still holds a pipe cannot block the runner waiting for EOF.
    std::thread::spawn(move || {
        let mut tail = VecDeque::new();
        let mut chunk = [0; 8192];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let discard = (tail.len() + n).saturating_sub(LOG_LIMIT);
                    tail.drain(..discard);
                    tail.extend(&chunk[..n]);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = send.send(String::from_utf8_lossy(tail.make_contiguous()).into_owned());
    });
    receive
}

#[cfg(unix)]
fn child_has_exited(child: &Child) -> io::Result<bool> {
    // SAFETY: An all-zero siginfo_t is valid and means no event was reported.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `info` is writable and the child PID is valid until reaped.
        // WNOWAIT keeps it reserved until the group has been signaled.
        let result = unsafe {
            libc::waitid(
                libc::P_PID,
                child.id() as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if result == 0 {
            return Ok(info.si_signo != 0);
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(unix)]
fn kill_group(child: &mut Child) {
    // SAFETY: process_group(0) creates a group with this positive PID, and the
    // unreaped leader still reserves it. kill takes only scalar values.
    if unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) } != 0 {
        let _ = child.kill();
    }
}

fn run_sidecar(
    mut command: Command,
    timeout_secs: u64,
    cancel: &AtomicBool,
) -> Result<SidecarExit> {
    anyhow::ensure!(!cancel.load(Ordering::Relaxed), "rerun cancelled");
    anyhow::ensure!(timeout_secs > 0, "rerun timeout must be positive");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let started = Instant::now();
    let timeout = Duration::from_secs(timeout_secs);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    let (mut child, job) = windows_job::Job::spawn(&mut command)?;
    #[cfg(not(windows))]
    let mut child = command
        .spawn()
        .context("spawn rerun sidecar (install uv or set SORREL_PYTHON)")?;
    let stdout = child.stdout.take().map(capture_tail);
    let stderr = child.stderr.take().map(capture_tail);
    let outcome = loop {
        if cancel.load(Ordering::Relaxed) {
            break Err(anyhow::anyhow!("rerun cancelled"));
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            break Err(anyhow::anyhow!("rerun timed out after {timeout_secs}s"));
        }
        #[cfg(unix)]
        let exited = child_has_exited(&child);
        #[cfg(not(unix))]
        let exited = child.try_wait().map(|status| status.is_some());
        match exited {
            Ok(true) => break Ok(()),
            Ok(false) => std::thread::sleep(POLL_INTERVAL.min(remaining)),
            Err(err) => break Err(anyhow::Error::new(err).context("poll rerun sidecar")),
        }
    };
    #[cfg(unix)]
    kill_group(&mut child);
    #[cfg(not(any(unix, windows)))]
    if outcome.is_err() {
        let _ = child.kill();
    }
    #[cfg(windows)]
    drop(job);
    let status = child.wait().with_context(|| match &outcome {
        Ok(()) => "reap rerun sidecar".to_owned(),
        Err(err) => format!("{err}: reap rerun sidecar"),
    })?;
    outcome?;
    let read = |tail: Option<Receiver<String>>| {
        tail.and_then(|tail| tail.recv_timeout(Duration::from_millis(250)).ok())
            .unwrap_or_default()
    };
    Ok(SidecarExit {
        status,
        stdout: read(stdout),
        stderr: read(stderr),
    })
}

pub fn probe_all_sorters(
    exec: &RerunExecConfig,
    cancel: &AtomicBool,
) -> Result<SorterProbeReport, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("rerun cancelled".into());
    }
    let mut groups: Vec<(Command, Vec<SorterId>)> = Vec::new();
    let mut first_error = None;
    let mut failed = Vec::new();
    for sorter in SorterId::ALL {
        if cancel.load(Ordering::Relaxed) {
            return Err("rerun cancelled".into());
        }
        let command = match resolve_sorter_command(sorter, exec) {
            Ok(command) => command,
            Err(err) => {
                let error = format!("{err:#}");
                failed.push(SorterAvailability {
                    sorter,
                    available: false,
                    version: None,
                    supported_devices: Vec::new(),
                    resolved_auto_device: None,
                    error: Some(error.clone()),
                    python_executable: None,
                    python_version: None,
                    spikeinterface_version: None,
                    gpu: None,
                });
                first_error.get_or_insert(error);
                continue;
            }
        };
        if let Some((_, sorters)) = groups
            .iter_mut()
            .find(|(other, _)| same_command(other, &command))
        {
            sorters.push(sorter);
        } else {
            groups.push((command, vec![sorter]));
        }
    }
    let mut report: Option<SorterProbeReport> = None;
    for (command, sorters) in groups {
        if cancel.load(Ordering::Relaxed) {
            return Err("rerun cancelled".into());
        }
        let result = probe(command, &sorters, exec, cancel);
        if cancel.load(Ordering::Relaxed) {
            return Err("rerun cancelled".into());
        }
        match result {
            Ok(mut runtime) => {
                if let Some(report) = &mut report {
                    if report.python_executable != runtime.python_executable {
                        report.python_executable = None;
                    }
                    if report.python_version != runtime.python_version {
                        report.python_version = None;
                    }
                    if report.spikeinterface_version != runtime.spikeinterface_version {
                        report.spikeinterface_version = None;
                    }
                    if report.gpu != runtime.gpu {
                        report.gpu = None;
                    }
                    report.sorters.append(&mut runtime.sorters);
                } else {
                    report = Some(runtime);
                }
            }
            Err(error) => {
                failed.extend(sorters.into_iter().map(|sorter| SorterAvailability {
                    sorter,
                    available: false,
                    version: None,
                    supported_devices: Vec::new(),
                    resolved_auto_device: None,
                    error: Some(error.clone()),
                    python_executable: None,
                    python_version: None,
                    spikeinterface_version: None,
                    gpu: None,
                }));
                first_error.get_or_insert(error);
            }
        }
    }
    let Some(mut report) = report else {
        return Err(first_error.expect("nonempty sorter registry"));
    };
    if !failed.is_empty() {
        report.python_executable = None;
        report.python_version = None;
        report.spikeinterface_version = None;
        report.gpu = None;
        report.sorters.extend(failed);
    }
    report.sorters.sort_unstable_by_key(|entry| {
        SorterId::ALL
            .iter()
            .position(|id| *id == entry.sorter)
            .expect("validated sorter probe response")
    });
    Ok(report)
}

pub fn probe_sorter(
    sorter: SorterId,
    exec: &RerunExecConfig,
    cancel: &AtomicBool,
) -> Result<SorterProbeReport, String> {
    let command = resolve_sorter_command(sorter, exec).map_err(|err| format!("{err:#}"))?;
    probe(command, &[sorter], exec, cancel)
}

fn probe(
    command: Command,
    sorters: &[SorterId],
    exec: &RerunExecConfig,
    cancel: &AtomicBool,
) -> Result<SorterProbeReport, String> {
    (|| -> Result<_> {
        let (job, mut command) = JobDir::prepare(exec, command)?;
        let output = job.path.join("probe.json");
        if let [sorter] = sorters {
            command.args(["--probe", "--sorter", sorter.as_str()]);
        } else {
            let names = sorters
                .iter()
                .copied()
                .map(SorterId::as_str)
                .collect::<Vec<_>>();
            command.args(["--probe-all", "--sorters", &names.join(",")]);
        }
        command.arg("--out").arg(&output);
        let exit = run_sidecar(command, exec.timeout_secs, cancel)?;
        anyhow::ensure!(
            exit.status.success(),
            "sorter probe failed: {}",
            exit.diagnostic()
        );
        let output = File::open(output)
            .with_context(|| format!("open sorter probe JSON: {}", exit.diagnostic()))?;
        let mut report: SorterProbeReport =
            serde_json::from_reader(BufReader::new(output)).context("decode sorter probe JSON")?;
        anyhow::ensure!(
            report
                .sorters
                .iter()
                .map(|entry| entry.sorter)
                .eq(sorters.iter().copied()),
            "sorter probe response disagrees with invocation"
        );
        for entry in &mut report.sorters {
            entry
                .python_executable
                .clone_from(&report.python_executable);
            entry.python_version.clone_from(&report.python_version);
            entry
                .spikeinterface_version
                .clone_from(&report.spikeinterface_version);
            entry.gpu.clone_from(&report.gpu);
        }
        Ok(report)
    })()
    .map_err(|err| format!("{err:#}"))
}

pub fn execute_bounded_rerun(
    plan: &RerunPlan,
    exec: &RerunExecConfig,
    cancel: &AtomicBool,
) -> Result<RerunOutputPayload, String> {
    (|| -> Result<_> {
        let command = resolve_sorter_command(plan.provenance.sorter, exec)?;
        let (job, mut command) = JobDir::prepare(exec, command)?;
        let plan_path = job.path.join("plan.json");
        let output = job.path.join("output.json");
        let mut writer =
            BufWriter::new(File::create(&plan_path).context("create rerun plan.json")?);
        serde_json::to_writer(&mut writer, plan).context("serialize rerun plan")?;
        writer.flush().context("write rerun plan.json")?;
        command
            .arg("--plan")
            .arg(plan_path)
            .arg("--out")
            .arg(&output)
            .arg("--work-dir")
            .arg(job.path.join("sorter"));
        let exit = run_sidecar(command, exec.timeout_secs, cancel)?;
        anyhow::ensure!(
            exit.status.success(),
            "rerun sidecar failed: {}",
            exit.diagnostic()
        );
        let output = File::open(output)
            .with_context(|| format!("open rerun output.json: {}", exit.diagnostic()))?;
        let payload: RerunOutputPayload =
            serde_json::from_reader(BufReader::new(output)).context("decode rerun output.json")?;
        let requested = plan.provenance.requested_device;
        anyhow::ensure!(
            requested == ComputeDevice::Auto || payload.provenance.resolved_device == requested,
            "rerun output resolved_device {} does not match explicit request {requested}",
            payload.provenance.resolved_device
        );
        Ok(payload)
    })()
    .map_err(|err| format!("{err:#}"))
}

fn parse_preprocessing_owner(value: &str) -> Result<PreprocessingOwner, String> {
    match value {
        "sorter" => Ok(PreprocessingOwner::Sorter),
        "sorrel" => Ok(PreprocessingOwner::Sorrel),
        _ => Err("expected sorter or sorrel".into()),
    }
}

#[derive(Args, Debug)]
#[command(group(clap::ArgGroup::new("rerun_apply_binding").args(["from_output", "apply_digest"]).multiple(true)))]
pub(super) struct RerunArgs {
    /// Donor cluster ID
    #[arg(long, value_name = "ID", value_parser = clap::value_parser!(u32).map(ClusterId), required_unless_present_any = ["list_sorters", "probe_only"])]
    cluster: Option<ClusterId>,
    /// Local SpikeInterface sorter to run
    #[arg(long = "sorter", default_value_t = SorterId::default())]
    rerun_sorter: SorterId,
    /// Compute backend: auto, cpu, cuda[:index], rocm[:index], or mps
    #[arg(long, default_value_t = ComputeDevice::default())]
    device: ComputeDevice,
    /// Which component filters the crop: sorter or sorrel
    #[arg(long = "preprocessing", value_name = "OWNER", default_value = "sorter", value_parser = parse_preprocessing_owner)]
    preprocessing_owner: PreprocessingOwner,
    /// Interpreter in an existing sorter environment
    #[arg(long, value_name = "PATH")]
    python: Option<PathBuf>,
    /// Check the sorter installation without opening the dataset
    #[arg(long, conflicts_with = "preflight_only")]
    probe_only: bool,
    /// List modern sorters and their availability without opening a dataset
    #[arg(long, conflicts_with_all = ["probe_only", "preflight_only"])]
    list_sorters: bool,
    /// Plan the crop and check its anchors without running the sorter
    #[arg(long)]
    preflight_only: bool,
    /// First frame of the scored core, inclusive
    #[arg(long, requires = "core_end", conflicts_with_all = ["probe_only", "list_sorters"])]
    core_start: Option<u64>,
    /// Last frame of the scored core, exclusive
    #[arg(long, requires = "core_start", conflicts_with_all = ["probe_only", "list_sorters"])]
    core_end: Option<u64>,
    /// Requested padding in seconds on each side of the scored core
    #[arg(long, conflicts_with_all = ["probe_only", "list_sorters"])]
    pad_sec: Option<f64>,
    /// Ordered, comma-separated raw-file columns (zero-based)
    #[arg(
        long,
        value_name = "COLS",
        value_delimiter = ',',
        conflicts_with_all = ["probe_only", "list_sorters"]
    )]
    channels: Vec<usize>,
    /// Deadline in seconds for the sidecar (including environment startup)
    #[arg(long, default_value_t = DEFAULT_RERUN_TIMEOUT_SECS, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_sec: u64,
    /// Keep the sidecar's job directory, including on failure
    #[arg(long)]
    keep_artifacts: bool,
    /// Emit one JSON document instead of a text report
    #[arg(long)]
    json: bool,
    /// Save validated sorter output JSON to a new file for later review or apply
    #[arg(long, value_name = "PATH", conflicts_with_all = ["probe_only", "list_sorters", "preflight_only", "from_output"])]
    write_output: Option<PathBuf>,
    /// Evaluate previously saved sorter output JSON without running a sorter
    #[arg(long, value_name = "PATH", conflicts_with_all = ["probe_only", "list_sorters", "preflight_only"])]
    from_output: Option<PathBuf>,
    /// Move only matched core donor spikes to this shortlisted cluster
    #[arg(long, value_name = "DEST", value_parser = clap::value_parser!(u32).map(ClusterId), requires_all = ["rerun_unit", "rerun_apply_binding"], conflicts_with_all = ["probe_only", "list_sorters", "preflight_only"])]
    apply_candidate: Option<ClusterId>,
    /// Sorter unit with both donor and destination evidence
    #[arg(long, value_name = "UNIT", requires = "apply_candidate")]
    rerun_unit: Option<u32>,
    /// Require the selected unit and matched donor rows to match this review digest
    #[arg(long, value_name = "HEX", requires = "apply_candidate")]
    apply_digest: Option<String>,
    /// With --apply-candidate, also write the phy artifacts
    #[arg(long, requires = "apply_candidate")]
    save: bool,
}

impl RerunArgs {
    fn exec_config(&self) -> RerunExecConfig {
        RerunExecConfig {
            timeout_secs: self.timeout_sec,
            keep_artifacts: self.keep_artifacts,
            python_override: self.python.clone(),
        }
    }

    fn plan_config(&self) -> RerunPlanConfig {
        let defaults = RerunPlanConfig::default();
        RerunPlanConfig {
            window_core: self.core_start.zip(self.core_end),
            pad_sec: self.pad_sec.unwrap_or(defaults.pad_sec),
            explicit_channels: (!self.channels.is_empty()).then(|| self.channels.clone()),
            sorter: self.rerun_sorter,
            device: self.device,
            preprocessing_owner: self.preprocessing_owner,
            ..defaults
        }
    }

    pub(super) fn dispatch(self, open: &OpenArgs) -> Result<()> {
        let probe = self.probe_only || self.list_sorters;
        if !probe {
            anyhow::ensure!(open.root.is_some(), "rerun requires DATA_DIR");
            anyhow::ensure!(self.cluster.is_some(), "rerun requires --cluster");
        }
        if !self.preflight_only {
            // CLI-only watcher: it stays registered for the life of this process.
            std::thread::Builder::new()
                .name("rerun-ctrl-c".into())
                .spawn(|| {
                    sorrel_remote::wait_for_ctrl_c();
                    CLI_CANCEL.store(true, Ordering::Relaxed);
                })
                .context("start rerun cancellation watcher")?;
        }
        if !probe {
            return super::with_session(open, self);
        }
        let exec = self.exec_config();
        let report = if self.list_sorters {
            probe_all_sorters(&exec, &CLI_CANCEL)
        } else {
            probe_sorter(self.rerun_sorter, &exec, &CLI_CANCEL)
        }
        .map_err(anyhow::Error::msg)?;
        let mut out = io::stdout().lock();
        if self.json {
            json_line(&mut out, &report)?;
        } else {
            write_probe(&mut out, &report)?;
            out.flush()?;
        }
        if self.probe_only {
            anyhow::ensure!(
                report.sorters.iter().any(|entry| entry.available),
                "sorter {} is unavailable",
                self.rerun_sorter
            );
        }
        Ok(())
    }

    fn run<P>(self, host: &SessionHost<P>, ctx: &OpenCtx<P>, mut out: impl Write) -> Result<()>
    where
        P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry,
    {
        let cluster = self.cluster.context("rerun requires --cluster")?;
        let Some(plan) = plan_bounded_rerun_cancellable(
            &SessionHost::read(host),
            cluster,
            &self.plan_config(),
            &CLI_CANCEL,
        )?
        else {
            anyhow::bail!("rerun cancelled");
        };
        if self.preflight_only {
            if self.json {
                return json_line(&mut out, &plan);
            }
            return Ok(write_preflight(&mut out, &plan)?);
        }
        let payload = if let Some(path) = &self.from_output {
            let file = File::open(path)
                .with_context(|| format!("open rerun output {}", path.display()))?;
            serde_json::from_reader(BufReader::new(file))
                .with_context(|| format!("decode rerun output {}", path.display()))?
        } else {
            execute_bounded_rerun(&plan, &self.exec_config(), &CLI_CANCEL)
                .map_err(anyhow::Error::msg)?
        };
        let config = RerunMatchConfig::for_sample_rate(plan.provenance.sample_rate_hz);
        let Some(report) = evaluate_rerun_output_cancellable(&plan, &payload, &config, &CLI_CANCEL)
            .map_err(anyhow::Error::msg)?
        else {
            anyhow::bail!("rerun cancelled");
        };
        let mut output = Output::new(&plan, &report);
        let result = (|| -> Result<()> {
            let selection = self.apply_candidate.zip(self.rerun_unit);
            if let (Some((dest, unit)), Some(expected)) = (selection, self.apply_digest.as_deref())
            {
                anyhow::ensure!(
                    report.apply_digest_for(dest, unit) == Some(expected),
                    "rerun apply digest mismatch: rerun unit or matched rows changed since review"
                );
            }
            if let Some(path) = &self.write_output {
                write_output_payload(path, &payload)
                    .with_context(|| format!("write rerun output {}", path.display()))?;
            }
            if let Some((dest, unit)) = selection {
                anyhow::ensure!(!CLI_CANCEL.load(Ordering::Relaxed), "rerun cancelled");
                let commit = report
                    .commit_plan_for_candidate(
                        &plan,
                        &SessionHost::read(host),
                        dest,
                        unit,
                        Method::Algo("rerun".into()),
                    )
                    .map_err(anyhow::Error::msg)?;
                output.commit = Some(
                    apply_rehome(host, Actor::Human, &commit).context("rerun re-home refused")?,
                );
                if self.save {
                    save_dir_session(
                        &mut SessionHost::write(host),
                        &ctx.save_dir,
                        ctx.reseal_on_save,
                        phy_label_str,
                    )
                    .with_context(|| {
                        format!(
                            "rerun applied, but could not save to {}",
                            ctx.save_dir.display()
                        )
                    })?;
                    output.saved_to = Some(&ctx.save_dir);
                }
            }
            Ok(())
        })();
        let error = result.as_ref().err().map(|err| format!("{err:#}"));
        output.error = error.as_deref();
        if self.json {
            json_line(&mut out, &output)?;
        } else {
            write_preflight(&mut out, &plan)?;
            write_evidence(&mut out, &output)?;
        }
        out.flush()?;
        result
    }
}

impl SessionVisitor for RerunArgs {
    fn read_only(&self) -> bool {
        self.apply_candidate.is_none()
    }

    fn visit<P>(self, session: Session<P>, seed: Seed<P>, ctx: OpenCtx<P>) -> Result<()>
    where
        P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry,
    {
        let session = seeded(session, seed)?;
        self.run(
            &SessionHost::new(session),
            &ctx,
            BufWriter::new(io::stdout().lock()),
        )
    }
}

#[derive(Serialize)]
struct Output<'a> {
    plan: &'a RerunPlan,
    report: &'a RerunEvidenceReport,
    unmatched_detections_advisory_only: bool,
    commit: Option<RehomeCommitOutcome>,
    saved_to: Option<&'a Path>,
    error: Option<&'a str>,
}

impl<'a> Output<'a> {
    fn new(plan: &'a RerunPlan, report: &'a RerunEvidenceReport) -> Self {
        Self {
            plan,
            report,
            unmatched_detections_advisory_only: true,
            commit: None,
            saved_to: None,
            error: None,
        }
    }
}

fn write_output_payload(path: &Path, payload: &RerunOutputPayload) -> Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let result = {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, payload)
            .context("serialize rerun output")
            .and_then(|()| writer.flush().context("flush rerun output"))
    };
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn json_line(out: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer_pretty(&mut *out, value)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn write_probe(out: &mut impl Write, report: &SorterProbeReport) -> io::Result<()> {
    let uniform_si = report.spikeinterface_version.is_some()
        || report
            .sorters
            .iter()
            .all(|entry| entry.spikeinterface_version.is_none());
    let uniform = report.gpu.is_some() && uniform_si;
    if uniform {
        let gpu = report.gpu.as_ref().expect("uniform runtime has GPU info");
        writeln!(
            out,
            "SpikeInterface {}; GPU: {} ({} devices)",
            report
                .spikeinterface_version
                .as_deref()
                .unwrap_or("unavailable"),
            gpu.backend,
            gpu.device_count
        )?;
    } else {
        writeln!(out, "Multiple sorter runtimes probed:")?;
    }
    for entry in &report.sorters {
        if let Some(device) = entry.resolved_auto_device.filter(|_| entry.available) {
            write!(
                out,
                "{} {}: available (auto: {device}",
                entry.sorter,
                entry.version.as_deref().unwrap_or("unknown")
            )?;
        } else {
            write!(
                out,
                "{}: unavailable ({}",
                entry.sorter,
                entry.error.as_deref().unwrap_or("no diagnostic")
            )?;
        }
        if !uniform {
            if let Some(gpu) = &entry.gpu {
                write!(out, "; GPU: {} ({} devices)", gpu.backend, gpu.device_count)?;
            }
            if let Some(si) = &entry.spikeinterface_version {
                write!(out, "; SI {si}")?;
            }
        }
        writeln!(out, ")")?;
    }
    Ok(())
}

fn write_preflight(out: &mut impl Write, plan: &RerunPlan) -> io::Result<()> {
    let p = &plan.provenance;
    writeln!(
        out,
        "Rerun {}: donor {}, sorter {} (requested {}, preprocessing: {})",
        plan.plan_id(),
        plan.donor,
        p.sorter,
        p.requested_device,
        match p.preprocessing_owner {
            PreprocessingOwner::Sorter => "sorter",
            PreprocessingOwner::Sorrel => "sorrel",
        }
    )?;
    writeln!(
        out,
        "Core [{}, {}), padded [{}, {}) at {} Hz (padding: {} left, {} right frames)",
        p.core_start,
        p.core_end,
        p.pad_start,
        p.pad_end,
        p.sample_rate_hz,
        plan.actual_pad_left_samples,
        plan.actual_pad_right_samples
    )?;
    if plan.boundary_trimmed {
        writeln!(
            out,
            "Core trimmed at recording boundary to preserve minimum padding."
        )?;
    }
    write!(out, "Raw columns (in sorter order):")?;
    for channel in &p.channels {
        write!(out, " {}", channel.raw_col)?;
    }
    writeln!(out, "\nDonor core spikes: {}", plan.donor_core_anchor_count)?;
    for candidate in &plan.candidate_anchors {
        write!(
            out,
            "Candidate {}: {:?} ({} core anchors)",
            candidate.cluster, candidate.status, candidate.core_anchor_count
        )?;
        if let Some((start, end)) = candidate.suggested_anchor_window {
            write!(out, "; suggested core [{start}, {end})")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn write_evidence(out: &mut impl Write, output: &Output<'_>) -> io::Result<()> {
    let matrix = &output.report.matrix;
    writeln!(
        out,
        "Core correspondence (sorter version {}, device {}, {} chance trials)",
        output.report.provenance.sorter_version,
        output.report.provenance.resolved_device,
        matrix.chance_shift_trials
    )?;
    writeln!(out, "rerun_unit\tcurated_unit\tmatched\trerun_fraction\tcurated_fraction\tchance_expected\tchance_p95")?;
    let mut cells = matrix.cells.iter().peekable();
    for unit in &matrix.rerun_units {
        for curated in &matrix.curated_units {
            let key = (unit.rerun_unit, curated.curated_cluster);
            write!(out, "{}\t{}\t", key.0, key.1)?;
            if let Some(cell) = cells.next_if(|cell| (cell.rerun_unit, cell.curated_cluster) == key)
            {
                write!(
                    out,
                    "{}\t{:.4}\t{:.4}",
                    cell.matched_count, cell.rerun_fraction, cell.curated_fraction
                )?;
                if matrix.chance_shift_trials > 0 {
                    writeln!(
                        out,
                        "\t{:.3}\t{:.3}",
                        cell.expected_chance_matches, cell.chance_p95_matches
                    )?;
                } else {
                    writeln!(out, "\tN/A\tN/A")?;
                }
            } else {
                writeln!(out, "0\t0.0000\t0.0000\tN/A\tN/A")?;
            }
        }
    }
    writeln!(
        out,
        "Contested detections (excluded from matches): {}",
        matrix.contested.len()
    )?;
    for unit in &matrix.rerun_units {
        writeln!(
            out,
            "Rerun unit {}: {} contested, {} unmatched (advisory only)",
            unit.rerun_unit, unit.contested_detections, unit.unmatched_detections
        )?;
    }
    for candidate in &output.report.candidates {
        for unit in &candidate.rerun_units {
            if output.report.exceeds_chance(unit) {
                writeln!(
                    out,
                    "Suggestion: rerun_unit={} candidate={} matched_count={} apply_digest={}",
                    unit.rerun_unit, candidate.cluster, unit.donor.matched_count, unit.apply_digest
                )?;
            }
        }
    }
    if let Some(commit) = output.commit {
        writeln!(
            out,
            "Applied: moved {} core donor spikes to {}; {} donor spikes remain.",
            commit.moved_count, commit.destination, commit.remainder_count
        )?;
    } else {
        writeln!(out, "No curation changes applied.")?;
    }
    if let Some(path) = output.saved_to {
        writeln!(out, "Saved to {}", path.display())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
