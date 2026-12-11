//! Own the entire sidecar process tree, including workers spawned during startup.

use std::ffi::{c_void, OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io;
use std::mem::size_of;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::os::windows::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command};
use std::ptr;

use anyhow::{Context, Result};

// Keep the workspace's locked dependency graph unchanged. These are the
// Win32 ABI types and entry points used by the job and thread snapshot.
#[repr(C)]
#[derive(Default)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    min_working_set: usize,
    max_working_set: usize,
    active_process_limit: u32,
    affinity: usize,
    priority: u32,
    scheduling_class: u32,
}

#[repr(C)]
#[derive(Default)]
struct ExtendedLimits {
    basic: BasicLimits,
    io_counters: [u64; 6],
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory: usize,
    peak_job_memory: usize,
}

#[repr(C)]
#[derive(Default)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    id: u32,
    owner: u32,
    base_priority: i32,
    delta_priority: i32,
    flags: u32,
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> RawHandle;
    fn SetInformationJobObject(job: RawHandle, class: i32, info: *const c_void, len: u32) -> i32;
    fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> i32;
    fn TerminateJobObject(job: RawHandle, exit_code: u32) -> i32;
    fn CreateToolhelp32Snapshot(flags: u32, process_id: u32) -> RawHandle;
    fn Thread32First(snapshot: RawHandle, entry: *mut ThreadEntry) -> i32;
    fn Thread32Next(snapshot: RawHandle, entry: *mut ThreadEntry) -> i32;
    fn OpenThread(access: u32, inherit_handle: i32, thread_id: u32) -> RawHandle;
    fn ResumeThread(thread: RawHandle) -> u32;
    fn GetCurrentProcess() -> RawHandle;
    fn CreateDirectoryW(path: *const u16, attributes: *const SecurityAttributes) -> i32;
    fn GetFinalPathNameByHandleW(file: RawHandle, path: *mut u16, len: u32, flags: u32) -> u32;
    fn GetFileAttributesW(file_name: *const u16) -> u32;
    fn GetFullPathNameW(
        file_name: *const u16,
        buffer_length: u32,
        buffer: *mut u16,
        file_part: *mut *mut u16,
    ) -> u32;
    fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    fn GetWindowsDirectoryW(buffer: *mut u16, size: u32) -> u32;
    fn LocalFree(ptr: *mut c_void) -> *mut c_void;
}

#[link(name = "advapi32")]
extern "system" {
    fn OpenProcessToken(process: RawHandle, access: u32, token: *mut RawHandle) -> i32;
    fn GetTokenInformation(
        token: RawHandle,
        class: u32,
        info: *mut c_void,
        len: u32,
        return_len: *mut u32,
    ) -> i32;
    fn ConvertSidToStringSidW(sid: *const c_void, string_sid: *mut *mut u16) -> i32;
    fn ConvertStringSidToSidW(string_sid: *const u16, sid: *mut *mut c_void) -> i32;
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl: *const u16,
        revision: u32,
        sd: *mut *mut c_void,
        sd_size: *mut u32,
    ) -> i32;
    fn GetSecurityInfo(
        handle: RawHandle,
        object_type: u32,
        security_info: u32,
        owner: *mut *mut c_void,
        group: *mut *mut c_void,
        dacl: *mut *mut c_void,
        sacl: *mut *mut c_void,
        sd: *mut *mut c_void,
    ) -> u32;
    fn GetAclInformation(acl: *const c_void, info: *mut c_void, len: u32, class: u32) -> i32;
    fn GetAce(acl: *const c_void, index: u32, ace: *mut *mut c_void) -> i32;
    fn IsValidSid(sid: *const c_void) -> i32;
    fn GetLengthSid(sid: *const c_void) -> u32;
    fn EqualSid(sid1: *const c_void, sid2: *const c_void) -> i32;
}

#[repr(C)]
struct SecurityAttributes {
    n_length: u32,
    security_descriptor: *mut c_void,
    inherit_handle: i32,
}

#[repr(C)]
#[derive(Default)]
struct AclSizeInformation {
    ace_count: u32,
    acl_bytes_in_use: u32,
    acl_bytes_free: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct AceHeader {
    ace_type: u8,
    ace_flags: u8,
    ace_size: u16,
}

const CREATE_SUSPENDED: u32 = 0x4;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
const TH32CS_SNAPTHREAD: u32 = 0x4;
const THREAD_SUSPEND_RESUME: u32 = 0x2;
const FILE_SHARE_ALL: u32 = 0x7;
const READ_CONTROL: u32 = 0x0002_0000;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0010;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
const VOLUME_NAME_DOS: u32 = 0x0;
const VOLUME_NAME_GUID: u32 = 0x1;
const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_USER: u32 = 1;
const SDDL_REVISION_1: u32 = 1;
const SE_FILE_OBJECT: u32 = 1;
const OWNER_SECURITY_INFORMATION: u32 = 0x1;
const DACL_SECURITY_INFORMATION: u32 = 0x4;
const ACL_SIZE_INFORMATION_CLASS: u32 = 2;
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;
const ACCESS_DENIED_ACE_TYPE: u8 = 1;
const ACCESS_DENIED_OBJECT_ACE_TYPE: u8 = 6;
const INHERIT_ONLY_ACE: u8 = 0x08;
const FILE_APPEND_DATA: u32 = 0x0004;
const UNTRUSTED_WRITE_MASK: u32 = 0x500D_0156;
// Volume root allows Windows' default Authenticated Users FILE_ADD_SUBDIRECTORY
// (FILE_APPEND_DATA), while still rejecting deletion, child replacement, write,
// and permission/ownership modification rights.
const VOLUME_ROOT_REPLACE_MASK: u32 = UNTRUSTED_WRITE_MASK & !FILE_APPEND_DATA;

pub(super) struct Job(OwnedHandle);

impl Job {
    fn new() -> io::Result<Self> {
        // SAFETY: Null attributes and name create a private noninheritable job.
        let raw = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: CreateJobObjectW returned a new, non-null owned handle.
        let job = Self(unsafe { OwnedHandle::from_raw_handle(raw) });
        let limits = ExtendedLimits {
            basic: BasicLimits {
                flags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                ..BasicLimits::default()
            },
            ..ExtendedLimits::default()
        };
        // SAFETY: The class, buffer type and size match JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
        if unsafe {
            SetInformationJobObject(
                raw,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ptr::from_ref(&limits).cast(),
                size_of::<ExtendedLimits>() as u32,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }

    pub(super) fn spawn(command: &mut Command) -> Result<(Child, Self)> {
        let job = Self::new().context("create rerun job object")?;
        let mut child = command
            .creation_flags(CREATE_SUSPENDED)
            .spawn()
            .context("spawn rerun sidecar (install uv or set SORREL_PYTHON)")?;
        // SAFETY: Both handles are live, and the child cannot run before assignment.
        let assigned =
            unsafe { AssignProcessToJobObject(job.0.as_raw_handle(), child.as_raw_handle()) };
        let setup = if assigned == 0 {
            Err(io::Error::last_os_error()).context("assign suspended rerun sidecar to job")
        } else {
            resume_primary_thread(child.id()).context("resume rerun sidecar")
        };
        if let Err(error) = setup {
            // Assignment failure leaves the child outside the job. Always kill
            // it explicitly before reaping; never resume it uncontained.
            let _ = child.kill();
            drop(job);
            child
                .wait()
                .with_context(|| format!("{error:#}: reap suspended rerun sidecar"))?;
            return Err(error);
        }
        Ok((child, job))
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: The handle stays valid until OwnedHandle closes it just after
        // this call. Closing also enforces KILL_ON_JOB_CLOSE.
        unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) };
    }
}

fn resume_primary_thread(pid: u32) -> io::Result<()> {
    // std::process::Command closes its primary thread handle. A snapshot can
    // recover it without a race: a CREATE_SUSPENDED child has exactly one
    // thread and cannot spawn workers until we resume that thread.
    // SAFETY: TH32CS_SNAPTHREAD takes no process filter; handles checked below.
    let raw = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if raw == -1_isize as RawHandle {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: The successful snapshot call returned a new owned handle.
    let snapshot = unsafe { OwnedHandle::from_raw_handle(raw) };
    let size = size_of::<ThreadEntry>() as u32;
    let mut entry = ThreadEntry {
        size,
        ..ThreadEntry::default()
    };
    // SAFETY: The snapshot and initialized output buffer are live.
    let mut found = unsafe { Thread32First(snapshot.as_raw_handle(), &mut entry) };
    while found != 0 {
        if entry.owner == pid {
            // SAFETY: The suspended process still owns this thread ID.
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.id) };
            if thread.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: OpenThread returned a new owned handle with resume access.
            let thread = unsafe { OwnedHandle::from_raw_handle(thread) };
            if unsafe { ResumeThread(thread.as_raw_handle()) } == u32::MAX {
                return Err(io::Error::last_os_error());
            }
            return Ok(());
        }
        entry.size = size;
        // SAFETY: As above, the live buffer is sized for Thread32Next.
        found = unsafe { Thread32Next(snapshot.as_raw_handle(), &mut entry) };
    }
    Err(io::Error::last_os_error())
}

struct LocalPtr(*mut c_void);

impl Drop for LocalPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Pointer was allocated by a Win32 LocalAlloc-family API.
            unsafe { LocalFree(self.0) };
        }
    }
}

fn wide_checked(path: &Path) -> io::Result<Vec<u16>> {
    let mut wide_path: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide_path.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains interior NUL",
        ));
    }
    wide_path.push(0);
    Ok(wide_path)
}

fn wide_str(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn token_sid_buffer(token: RawHandle, class: u32) -> io::Result<Vec<*const c_void>> {
    let mut needed = 0u32;
    // SAFETY: Sizing query with null buffer and zero length is standard Win32 usage.
    unsafe { GetTokenInformation(token, class, ptr::null_mut(), 0, &mut needed) };
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    let min_bytes = size_of::<*const c_void>();
    let words = (needed as usize).max(min_bytes).div_ceil(min_bytes);
    let mut buf = vec![ptr::null::<c_void>(); words];
    let buf_bytes = u32::try_from(words * min_bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "token information buffer overflow",
        )
    })?;
    // SAFETY: `buf` is pointer-aligned with byte capacity `buf_bytes >= needed`.
    if unsafe {
        GetTokenInformation(
            token,
            class,
            buf.as_mut_ptr().cast(),
            buf_bytes,
            &mut needed,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if (needed as usize) < min_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated TOKEN_USER buffer",
        ));
    }
    Ok(buf)
}

fn sid_from_string(s: &str) -> io::Result<LocalPtr> {
    let mut sid = ptr::null_mut();
    let w = wide_str(s);
    // SAFETY: `w` is NUL-terminated; output pointer is freed via LocalPtr.
    if unsafe { ConvertStringSidToSidW(w.as_ptr(), &mut sid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(LocalPtr(sid))
}

struct TrustedSids {
    _user_buf: Vec<*const c_void>,
    user_sid: *const c_void,
    system_sid: LocalPtr,
    admins_sid: LocalPtr,
    trusted_installer_sid: LocalPtr,
    user_sid_string: String,
}

impl TrustedSids {
    fn current() -> io::Result<Self> {
        let mut raw_token = ptr::null_mut();
        // SAFETY: GetCurrentProcess returns a valid pseudo-handle.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: OpenProcessToken succeeded and returned an owned handle.
        let token = unsafe { OwnedHandle::from_raw_handle(raw_token) };
        let user_buf = token_sid_buffer(token.as_raw_handle(), TOKEN_USER)?;
        // TOKEN_USER begins with a pointer-aligned PSID into `user_buf`.
        let user_sid = user_buf[0];
        // SAFETY: `user_sid` came from TOKEN_USER in `user_buf`.
        if user_sid.is_null() || unsafe { IsValidSid(user_sid) } == 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "invalid current user SID from TOKEN_USER",
            ));
        }

        let mut wide_sid: *mut u16 = ptr::null_mut();
        // SAFETY: `user_sid` points inside `user_buf`; output is freed via LocalPtr.
        if unsafe { ConvertSidToStringSidW(user_sid, &mut wide_sid) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let _guard = LocalPtr(wide_sid.cast());
        let mut len = 0usize;
        // SAFETY: ConvertSidToStringSidW returns a NUL-terminated UTF-16 string.
        while unsafe { *wide_sid.add(len) } != 0 {
            len += 1;
        }
        // SAFETY: Slice covers the UTF-16 code units before the NUL terminator.
        let user_sid_string =
            String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(wide_sid, len) });

        Ok(Self {
            _user_buf: user_buf,
            user_sid,
            system_sid: sid_from_string("S-1-5-18")?,
            admins_sid: sid_from_string("S-1-5-32-544")?,
            trusted_installer_sid: sid_from_string(
                "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
            )?,
            user_sid_string,
        })
    }

    fn is_trusted(&self, sid: *const c_void, allow_trusted_installer: bool) -> bool {
        if sid.is_null() {
            return false;
        }
        let mut candidates = [
            self.user_sid,
            self.system_sid.0.cast_const(),
            self.admins_sid.0.cast_const(),
            ptr::null(),
        ];
        if allow_trusted_installer {
            candidates[3] = self.trusted_installer_sid.0.cast_const();
        }
        candidates
            .into_iter()
            .filter(|p| !p.is_null())
            .any(|trusted| {
                // SAFETY: Both pointers are validated Windows SIDs.
                unsafe { EqualSid(sid, trusted) != 0 }
            })
    }

    fn private_sddl(&self) -> String {
        format!(
            "D:P(A;OICI;FA;;;{})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
            self.user_sid_string
        )
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum DirRole {
    VolumeRoot,
    Ancestor,
    Leaf,
}

fn open_non_reparse_dir(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .access_mode(READ_CONTROL)
        .share_mode(FILE_SHARE_ALL)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let attrs = file.metadata()?.file_attributes();
    if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing reparse point in rerun job path {}",
                path.display()
            ),
        ));
    }
    if attrs & FILE_ATTRIBUTE_DIRECTORY == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("non-directory in rerun job path {}", path.display()),
        ));
    }
    Ok(file)
}

fn final_path_name_wide(handle: RawHandle, flags: u32) -> io::Result<Vec<u16>> {
    let mut buf = vec![0u16; 260];
    loop {
        // SAFETY: `handle` is live and `buf` has capacity `buf.len()`.
        let len =
            unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, flags) };
        if len == 0 {
            return Err(io::Error::last_os_error());
        }
        let len = len as usize;
        if len < buf.len() {
            buf.truncate(len);
            return Ok(buf);
        }
        buf.resize(len + 1, 0);
    }
}

fn query_windows_dir(fetch: unsafe extern "system" fn(*mut u16, u32) -> u32) -> Option<PathBuf> {
    let mut buf = vec![0u16; 260];
    loop {
        // SAFETY: `buf` has capacity `buf.len()`.
        let len = unsafe { fetch(buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len == 0 {
            return None;
        }
        if len < buf.len() {
            return Some(PathBuf::from(OsString::from_wide(&buf[..len])));
        }
        buf.resize(len + 1, 0);
    }
}

/// Mirror Rust std's `sys::path::windows::get_long_path(path, false)` for
/// NUL-terminated UTF-16 paths so `GetFileAttributesW` probes match `Command`.
fn get_long_path_wide(mut path: Vec<u16>) -> io::Result<Vec<u16>> {
    const LEGACY_MAX_PATH: usize = 248;
    const SEP: u16 = b'\\' as u16;
    const ALT_SEP: u16 = b'/' as u16;
    const QUERY: u16 = b'?' as u16;
    const COLON: u16 = b':' as u16;
    const DOT: u16 = b'.' as u16;
    const U: u16 = b'U' as u16;
    const N: u16 = b'N' as u16;
    const C: u16 = b'C' as u16;
    const VERBATIM_PREFIX: &[u16] = &[SEP, SEP, QUERY, SEP];
    const NT_PREFIX: &[u16] = &[SEP, QUERY, QUERY, SEP];
    const UNC_PREFIX: &[u16] = &[SEP, SEP, QUERY, SEP, U, N, C, SEP];

    if path.starts_with(VERBATIM_PREFIX) || path.starts_with(NT_PREFIX) || path == [0] {
        return Ok(path);
    } else if path.len() < LEGACY_MAX_PATH {
        match path.as_slice() {
            [drive, COLON, 0] | [drive, COLON, SEP | ALT_SEP, ..]
                if *drive != SEP && *drive != ALT_SEP =>
            {
                return Ok(path);
            }
            [SEP | ALT_SEP, SEP | ALT_SEP, ..] => return Ok(path),
            _ => {}
        }
    }

    let full = full_path_name_wide(&path)?;
    let mut absolute = full.as_slice();
    path.clear();
    if absolute.len() + 1 >= LEGACY_MAX_PATH {
        let prefix = match absolute {
            [_, COLON, SEP, ..] => VERBATIM_PREFIX,
            [SEP, SEP, DOT, SEP, ..] => {
                absolute = &absolute[4..];
                VERBATIM_PREFIX
            }
            [SEP, SEP, QUERY, SEP, ..] | [SEP, QUERY, QUERY, SEP, ..] => &[],
            [SEP, SEP, ..] => {
                absolute = &absolute[2..];
                UNC_PREFIX
            }
            _ => &[],
        };
        path.reserve_exact(prefix.len() + absolute.len() + 1);
        path.extend_from_slice(prefix);
    } else {
        path.reserve_exact(absolute.len() + 1);
    }
    path.extend_from_slice(absolute);
    path.push(0);
    Ok(path)
}

/// Mirror Rust std's `sys::args::windows::to_user_path` for NUL-terminated
/// UTF-16 paths.
fn to_user_path_wide(path: &Path) -> io::Result<Vec<u16>> {
    const LEGACY_MAX_PATH: usize = 260;
    const SEP: u16 = b'\\' as u16;
    const QUERY: u16 = b'?' as u16;
    const COLON: u16 = b':' as u16;
    const U: u16 = b'U' as u16;
    const N: u16 = b'N' as u16;
    const C: u16 = b'C' as u16;

    let mut wide_path = wide_checked(path)?;
    if wide_path.len() > LEGACY_MAX_PATH {
        return Ok(wide_path);
    }
    match wide_path.as_slice() {
        [SEP, SEP, QUERY, SEP, _, COLON, SEP, ..] => {
            let full = full_path_name_wide(&wide_path[4..])?;
            if full == wide_path[4..wide_path.len() - 1] {
                let mut stripped = full;
                stripped.push(0);
                Ok(stripped)
            } else {
                Ok(wide_path)
            }
        }
        [SEP, SEP, QUERY, SEP, U, N, C, SEP, ..] => {
            wide_path[6] = SEP;
            let full = full_path_name_wide(&wide_path[6..])?;
            if full == wide_path[6..wide_path.len() - 1] {
                let mut stripped = full;
                stripped.push(0);
                Ok(stripped)
            } else {
                wide_path[6] = C;
                Ok(wide_path)
            }
        }
        _ => get_long_path_wide(wide_path),
    }
}

fn program_exists(path: &Path) -> Option<Vec<u16>> {
    let user_path = to_user_path_wide(path).ok()?;
    // SAFETY: `user_path` is NUL-terminated. Matches Rust std's `program_exists`
    // (`args::to_user_path` + `GetFileAttributesW` without opening or following links).
    if unsafe { GetFileAttributesW(user_path.as_ptr()) } == INVALID_FILE_ATTRIBUTES {
        None
    } else {
        Some(user_path)
    }
}

fn has_exe_suffix(path: &Path) -> bool {
    const EXE: [u8; 4] = *b".exe";
    let units: Vec<u16> = path.as_os_str().encode_wide().collect();
    units.len() >= EXE.len()
        && units[units.len() - EXE.len()..]
            .iter()
            .zip(EXE)
            .all(|(&unit, expected)| {
                u8::try_from(unit).is_ok_and(|b| b.eq_ignore_ascii_case(&expected))
            })
}

pub(super) enum BareExePin {
    /// Leave the bare program name intact: Rust's `child_paths`-first search
    /// with the rewritten `PATH` selects the exact same executable (preserving
    /// dotted non-`.exe` names such as `python3.12` even beside `python3.12.exe`).
    KeepBare,
    /// Pin the program to this exact application/system-dir executable so the
    /// rewritten child `PATH` cannot shadow it.
    Pin(PathBuf),
}

/// Resolve a relative Windows `PATH` entry with the same normalization as
/// Rust's `dir.push(exe)` + `GetFullPathNameW` (preserving terminal spaces on
/// the directory component rather than stripping them as bare `absolute(dir)`
/// would).
pub(super) fn resolve_relative_path_entry(dir: &Path) -> io::Result<PathBuf> {
    const SENTINEL: &str = "sorrel_path_probe";
    let with_sentinel = std::path::absolute(dir.join(SENTINEL))?;
    if with_sentinel.file_name() != Some(OsStr::new(SENTINEL)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("cannot resolve relative PATH entry {}", dir.display()),
        ));
    }
    with_sentinel
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cannot resolve relative PATH entry {}", dir.display()),
            )
        })
}

/// Decide how to preserve Rust's inherited-PATH bare-executable selection
/// (application dir, System32, Windows, then parent `PATH`) when rewriting
/// child `PATH` to `path_entries`.
pub(super) fn plan_bare_executable_pin(
    name: &Path,
    path_entries: &[PathBuf],
) -> Result<BareExePin> {
    if path_entries.is_empty()
        || name.as_os_str().is_empty()
        || name
            .as_os_str()
            .encode_wide()
            .any(|u| u == u16::from(b'\\') || u == u16::from(b'/') || u == u16::from(b':'))
    {
        return Ok(BareExePin::KeepBare);
    }
    let has_dot = name.as_os_str().encode_wide().any(|u| u == u16::from(b'.'));
    let candidate = if !has_dot {
        let mut with_exe = name.as_os_str().to_os_string();
        with_exe.push(".exe");
        with_exe
    } else {
        name.as_os_str().to_os_string()
    };
    let mut system_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            system_dirs.push(parent.to_path_buf());
        }
    }
    if let Some(sys) = query_windows_dir(GetSystemDirectoryW) {
        system_dirs.push(sys);
    }
    if let Some(win) = query_windows_dir(GetWindowsDirectoryW) {
        system_dirs.push(win);
    }
    let Some((sys_match, sys_wide)) = system_dirs.into_iter().find_map(|dir| {
        let file = dir.join(&candidate);
        program_exists(&file).map(|wide_hit| (file, wide_hit))
    }) else {
        return Ok(BareExePin::KeepBare);
    };
    let Some(first_path_wide) = path_entries
        .iter()
        .find_map(|dir| program_exists(&dir.join(&candidate)))
    else {
        return Ok(BareExePin::KeepBare);
    };
    if first_path_wide == sys_wide {
        return Ok(BareExePin::KeepBare);
    }
    if has_exe_suffix(&sys_match) {
        return Ok(BareExePin::Pin(sys_match));
    }
    let mut with_exe = sys_match.as_os_str().to_os_string();
    with_exe.push(".exe");
    if program_exists(Path::new(&with_exe)).is_some() {
        anyhow::bail!(
            "explicit bare launcher '{}' resolves to '{}', which is shadowed by both '{}' and PATH; pass the full executable path",
            name.display(),
            sys_match.display(),
            Path::new(&with_exe).display()
        );
    }
    Ok(BareExePin::Pin(sys_match))
}

fn verify_dir_security(
    handle: RawHandle,
    path: &Path,
    role: DirRole,
    trusted: &TrustedSids,
) -> io::Result<()> {
    let mut owner: *mut c_void = ptr::null_mut();
    let mut dacl: *mut c_void = ptr::null_mut();
    let mut sd: *mut c_void = ptr::null_mut();
    // SAFETY: Handle has READ_CONTROL; `sd` is freed via LocalPtr.
    let status = unsafe {
        GetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            ptr::null_mut(),
            &mut dacl,
            ptr::null_mut(),
            &mut sd,
        )
    };
    if status != 0 {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    let _sd_guard = LocalPtr(sd);
    let allow_ti = role != DirRole::Leaf;
    // SAFETY: `owner` points into the live security descriptor `sd`.
    if owner.is_null()
        || unsafe { IsValidSid(owner.cast_const()) } == 0
        || !trusted.is_trusted(owner.cast_const(), allow_ti)
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("untrusted owner on rerun job path {}", path.display()),
        ));
    }
    if dacl.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("null DACL on rerun job path {}", path.display()),
        ));
    }
    let mut acl_info = AclSizeInformation::default();
    // SAFETY: `dacl` points inside the live security descriptor `sd`.
    if unsafe {
        GetAclInformation(
            dacl.cast_const(),
            ptr::from_mut(&mut acl_info).cast(),
            size_of::<AclSizeInformation>() as u32,
            ACL_SIZE_INFORMATION_CLASS,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let sid_offset = size_of::<AceHeader>() + size_of::<u32>();
    for i in 0..acl_info.ace_count {
        let mut ace_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `i < acl_info.ace_count` for this live DACL.
        if unsafe { GetAce(dacl.cast_const(), i, &mut ace_ptr) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: Every Win32 ACE starts with an ACE_HEADER.
        let header = unsafe { *ace_ptr.cast::<AceHeader>() };
        if matches!(
            header.ace_type,
            ACCESS_DENIED_ACE_TYPE | ACCESS_DENIED_OBJECT_ACE_TYPE
        ) {
            continue;
        }
        if header.ace_type != ACCESS_ALLOWED_ACE_TYPE {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "unsupported allow ACE type on rerun job path {}",
                    path.display()
                ),
            ));
        }
        let ace_size = usize::from(header.ace_size);
        // An ACCESS_ALLOWED_ACE has 4-byte header + 4-byte mask + at least 8-byte SID header.
        if ace_size < sid_offset + 8 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("truncated ACE on rerun job path {}", path.display()),
            ));
        }
        let ace_bytes = ace_ptr.cast::<u8>();
        // SAFETY: `ace_size >= sid_offset + 8`, so mask and SID header bytes are in bounds.
        let mask =
            unsafe { ptr::read_unaligned(ace_bytes.add(size_of::<AceHeader>()).cast::<u32>()) };
        let sub_auth_count = unsafe { usize::from(*ace_bytes.add(sid_offset + 1)) };
        let Some(min_sid_bytes) = sub_auth_count.checked_mul(4).and_then(|n| n.checked_add(8))
        else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "invalid ACE SID length on rerun job path {}",
                    path.display()
                ),
            ));
        };
        if sid_offset.saturating_add(min_sid_bytes) > ace_size {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("truncated ACE SID on rerun job path {}", path.display()),
            ));
        }
        // Derive the SID pointer directly from `ace_ptr` with full ACE provenance.
        // SAFETY: `sid_offset + min_sid_bytes <= ace_size`.
        let sid = unsafe { ace_bytes.add(sid_offset).cast::<c_void>() };
        // SAFETY: Checked that the SID header and sub-authorities fit inside `ace_size`.
        if unsafe { IsValidSid(sid) } == 0
            || sid_offset.saturating_add(unsafe { GetLengthSid(sid) } as usize) > ace_size
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("invalid SID in ACE on rerun job path {}", path.display()),
            ));
        }
        if trusted.is_trusted(sid, allow_ti) {
            continue;
        }
        match role {
            DirRole::Leaf => {
                if mask != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "overly permissive DACL on rerun job root {}",
                            path.display()
                        ),
                    ));
                }
            }
            DirRole::Ancestor => {
                if header.ace_flags & INHERIT_ONLY_ACE == 0 && mask & UNTRUSTED_WRITE_MASK != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "writable ancestor DACL on rerun job path {}",
                            path.display()
                        ),
                    ));
                }
            }
            DirRole::VolumeRoot => {
                if header.ace_flags & INHERIT_ONLY_ACE == 0 && mask & VOLUME_ROOT_REPLACE_MASK != 0
                {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "replaceable volume root DACL on rerun job path {}",
                            path.display()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn create_private_dir(path: &Path) -> io::Result<()> {
    let trusted = TrustedSids::current()?;
    create_private_dir_with_sddl(path, &trusted.private_sddl())
}

#[cfg(test)]
pub(super) fn create_dir_with_sddl_for_test(path: &Path, sddl: &str) -> io::Result<()> {
    create_private_dir_with_sddl(path, sddl)
}

fn create_private_dir_with_sddl(path: &Path, sddl: &str) -> io::Result<()> {
    let mut sd = ptr::null_mut();
    let sddl_w = wide_str(sddl);
    // SAFETY: `sddl_w` is NUL-terminated; `sd` is freed via LocalPtr.
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl_w.as_ptr(),
            SDDL_REVISION_1,
            &mut sd,
            ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let _sd_guard = LocalPtr(sd);
    let attrs = SecurityAttributes {
        n_length: size_of::<SecurityAttributes>() as u32,
        security_descriptor: sd,
        inherit_handle: 0,
    };
    let path_w = get_long_path_wide(wide_checked(path)?)?;
    // SAFETY: `path_w` is NUL-terminated and `attrs` references live `sd`.
    if unsafe { CreateDirectoryW(path_w.as_ptr(), &attrs) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn wide_units(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn has_local_verbatim_drive_prefix(wide: &[u16]) -> bool {
    let extended_prefix = wide_units(r"\\?\");
    wide.starts_with(&extended_prefix)
        && wide.len() >= extended_prefix.len() + 3
        && u8::try_from(wide[extended_prefix.len()]).is_ok_and(|b| b.is_ascii_alphabetic())
        && wide[extended_prefix.len() + 1] == u16::from(b':')
        && wide[extended_prefix.len() + 2] == u16::from(b'\\')
}

fn is_reserved_dos_device_name(units: &[u16]) -> bool {
    let mut stem = units.split(|u| *u == u16::from(b'.')).next().unwrap_or(&[]);
    while stem.last() == Some(&u16::from(b' ')) {
        stem = &stem[..stem.len() - 1];
    }
    if stem.len() < 3 || stem.len() > 4 {
        return false;
    }
    let mut head = [0u8; 3];
    for (dst, &unit) in head.iter_mut().zip(&stem[..3]) {
        let Ok(byte) = u8::try_from(unit) else {
            return false;
        };
        *dst = byte.to_ascii_uppercase();
    }
    match stem.len() {
        3 => matches!(&head, b"CON" | b"PRN" | b"AUX" | b"NUL"),
        4 => {
            matches!(&head, b"COM" | b"LPT")
                && (u8::try_from(stem[3]).is_ok_and(|b| b.is_ascii_digit())
                    || matches!(stem[3], 0x00B2 | 0x00B3 | 0x00B9))
        }
        _ => false,
    }
}

fn full_path_name_wide(path_w: &[u16]) -> io::Result<Vec<u16>> {
    let mut buf = vec![0u16; path_w.len().max(260)];
    loop {
        // SAFETY: `path_w` is NUL-terminated and `buf` has capacity `buf.len()`.
        let len = unsafe {
            GetFullPathNameW(
                path_w.as_ptr(),
                buf.len() as u32,
                buf.as_mut_ptr(),
                ptr::null_mut(),
            )
        } as usize;
        if len == 0 {
            return Err(io::Error::last_os_error());
        }
        if len < buf.len() {
            buf.truncate(len);
            return Ok(buf);
        }
        buf.resize(len + 1, 0);
    }
}

/// Verify via Win32 `GetFullPathNameW` that stripping `\\?\` leaves both the
/// full path and every ancestor prefix unchanged (matching Rust std's
/// `from_wide_to_user_path` normalization check).
fn verify_non_verbatim_roundtrip(stripped: &[u16], display_root: &Path) -> io::Result<()> {
    let check_prefix = |prefix: &[u16]| -> io::Result<()> {
        let mut with_nul = Vec::with_capacity(prefix.len() + 1);
        with_nul.extend_from_slice(prefix);
        with_nul.push(0);
        let full = full_path_name_wide(&with_nul)?;
        if full != prefix {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "rerun job path {} changes under Win32 normalization",
                    display_root.display()
                ),
            ));
        }
        Ok(())
    };
    for (idx, &unit) in stripped.iter().enumerate() {
        if idx > 2 && unit == u16::from(b'\\') {
            check_prefix(&stripped[..idx])?;
        }
    }
    check_prefix(stripped)
}

/// Reject components whose verbatim (`\\?\`) and Win32-normalized forms can
/// diverge (colons, separators, trailing spaces/dots, or DOS device names).
fn validate_safe_win32_component(part: &OsStr, display_root: &Path) -> io::Result<()> {
    let units: Vec<u16> = part.encode_wide().collect();
    if units.is_empty()
        || units
            .iter()
            .any(|u| *u == u16::from(b':') || *u == u16::from(b'/') || *u == u16::from(b'\\'))
        || units
            .last()
            .is_some_and(|u| *u == u16::from(b' ') || *u == u16::from(b'.'))
        || is_reserved_dos_device_name(&units)
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "unsafe rerun job path component in {}",
                display_root.display()
            ),
        ));
    }
    Ok(())
}

fn expand_substituted_drive(root: &Path) -> io::Result<PathBuf> {
    let mut components = root.components();
    let prefix = match components.next() {
        Some(Component::Prefix(p)) => p,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "rerun job path {} must have a local drive prefix",
                    root.display()
                ),
            ));
        }
    };
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("rerun job path {} must be rooted", root.display()),
        ));
    }
    let mut drive_root = PathBuf::from(prefix.as_os_str());
    drive_root.push(std::path::MAIN_SEPARATOR_STR);
    let handle = open_non_reparse_dir(&drive_root)?;
    let guid_wide = final_path_name_wide(handle.as_raw_handle(), VOLUME_NAME_GUID)?;
    if !guid_wide.starts_with(&wide_units(r"\\?\Volume{")) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("rerun job path {} is not on a local volume", root.display()),
        ));
    }
    let dos_wide = final_path_name_wide(handle.as_raw_handle(), VOLUME_NAME_DOS)?;
    if !has_local_verbatim_drive_prefix(&dos_wide) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "rerun job path {} has an unverifiable backing path",
                root.display()
            ),
        ));
    }
    // Keep the `\\?\` verbatim prefix throughout the security walk and creation
    // so Win32 path normalization cannot divert any ancestor or leaf lookup.
    let mut expanded = PathBuf::from(OsString::from_wide(&dos_wide));
    for rest in components {
        match rest {
            Component::CurDir => continue,
            Component::Normal(part) => {
                validate_safe_win32_component(part, root)?;
                expanded.push(part);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("invalid component in rerun job path {}", root.display()),
                ));
            }
        }
    }
    Ok(expanded)
}

pub(super) fn prepare_trusted_root(root: &Path) -> io::Result<PathBuf> {
    let root = expand_substituted_drive(&std::path::absolute(root)?)?;
    let trusted = TrustedSids::current()?;
    let components: Vec<Component<'_>> = root.components().collect();
    let mut resolved = PathBuf::new();
    let mut missing_from = None;
    let mut checked_volume_root = false;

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
            Component::Prefix(prefix) => {
                resolved.push(prefix.as_os_str());
                continue;
            }
            Component::RootDir => {
                resolved.push(component.as_os_str());
                let handle = open_non_reparse_dir(&resolved)?;
                verify_dir_security(
                    handle.as_raw_handle(),
                    &resolved,
                    DirRole::VolumeRoot,
                    &trusted,
                )?;
                checked_volume_root = true;
                continue;
            }
            Component::Normal(part) => {
                if !checked_volume_root {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "unrooted rerun job path {} skipped volume root check",
                            root.display()
                        ),
                    ));
                }
                validate_safe_win32_component(part, &root)?;
            }
        }
        let candidate = resolved.join(component.as_os_str());
        let handle = match open_non_reparse_dir(&candidate) {
            Ok(handle) => handle,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                missing_from = Some(index);
                break;
            }
            Err(err) => return Err(err),
        };
        let role = if is_leaf {
            DirRole::Leaf
        } else {
            DirRole::Ancestor
        };
        verify_dir_security(handle.as_raw_handle(), &candidate, role, &trusted)?;
        resolved = candidate;
    }

    if let Some(start) = missing_from {
        let sddl = trusted.private_sddl();
        for (offset, component) in components[start..].iter().enumerate() {
            let is_leaf = start + offset + 1 == components.len();
            match component {
                Component::CurDir => continue,
                Component::Normal(part) => {
                    validate_safe_win32_component(part, &root)?;
                    resolved.push(part);
                    match create_private_dir_with_sddl(&resolved, &sddl) {
                        Ok(()) => {}
                        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                        Err(err) => return Err(err),
                    }
                    // Verify every newly created or concurrently existing component
                    // before descending into it.
                    let handle = open_non_reparse_dir(&resolved)?;
                    let role = if is_leaf {
                        DirRole::Leaf
                    } else {
                        DirRole::Ancestor
                    };
                    verify_dir_security(handle.as_raw_handle(), &resolved, role, &trusted)?;
                }
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("invalid component in rerun job path {}", root.display()),
                    ));
                }
            }
        }
    }

    let handle = open_non_reparse_dir(&resolved)?;
    verify_dir_security(handle.as_raw_handle(), &resolved, DirRole::Leaf, &trusted)?;
    let final_wide = final_path_name_wide(handle.as_raw_handle(), VOLUME_NAME_DOS)?;
    if !has_local_verbatim_drive_prefix(&final_wide) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "rerun job path {} has an unverifiable final path",
                root.display()
            ),
        ));
    }
    let extended_prefix = wide_units(r"\\?\");
    let stripped = &final_wide[extended_prefix.len()..];
    // Strip `\\?\` only for the returned normal path (CreateProcessW / uv / Python
    // compatibility), after verifying via Win32 GetFullPathNameW that stripping
    // the verbatim prefix preserves every prefix and the full path unchanged.
    verify_non_verbatim_roundtrip(stripped, &root)?;
    let returned = PathBuf::from(OsString::from_wide(stripped));
    for component in returned.components() {
        if let Component::Normal(part) = component {
            validate_safe_win32_component(part, &returned)?;
        }
    }
    Ok(returned)
}
