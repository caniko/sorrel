//! Own the entire sidecar process tree, including workers spawned during startup.

use std::ffi::c_void;
use std::io;
use std::mem::size_of;
use std::os::windows::ffi::OsStrExt;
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
    fn CreateFileW(
        path: *const u16,
        access: u32,
        share: u32,
        attributes: *const c_void,
        disposition: u32,
        flags: u32,
        template: RawHandle,
    ) -> RawHandle;
    fn GetFileInformationByHandle(handle: RawHandle, info: *mut ByHandleFileInfo) -> i32;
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
struct ByHandleFileInfo {
    file_attributes: u32,
    creation_time: [u32; 2],
    last_access_time: [u32; 2],
    last_write_time: [u32; 2],
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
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

#[repr(C)]
struct AccessAllowedAce {
    header: AceHeader,
    mask: u32,
    sid_start: u32,
}

const CREATE_SUSPENDED: u32 = 0x4;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
const TH32CS_SNAPTHREAD: u32 = 0x4;
const THREAD_SUSPEND_RESUME: u32 = 0x2;
const FILE_SHARE_ALL: u32 = 0x7;
const OPEN_EXISTING: u32 = 3;
const READ_CONTROL: u32 = 0x0002_0000;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0010;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_USER: u32 = 1;
const TOKEN_OWNER: u32 = 4;
const SDDL_REVISION_1: u32 = 1;
const SE_FILE_OBJECT: u32 = 1;
const OWNER_SECURITY_INFORMATION: u32 = 0x1;
const DACL_SECURITY_INFORMATION: u32 = 0x4;
const ACL_SIZE_INFORMATION_CLASS: u32 = 2;
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;
const ACCESS_DENIED_ACE_TYPE: u8 = 1;
const ACCESS_DENIED_OBJECT_ACE_TYPE: u8 = 6;
const INHERIT_ONLY_ACE: u8 = 0x08;
const UNTRUSTED_WRITE_MASK: u32 = 0x500D_0156;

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

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn wide_str(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn token_sid_buffer(token: RawHandle, class: u32) -> io::Result<Vec<u8>> {
    let mut needed = 0u32;
    // SAFETY: Sizing query with null buffer and zero length is standard Win32 usage.
    unsafe { GetTokenInformation(token, class, ptr::null_mut(), 0, &mut needed) };
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut buf = vec![0u8; needed as usize];
    // SAFETY: Buffer has the exact byte capacity reported by GetTokenInformation.
    if unsafe { GetTokenInformation(token, class, buf.as_mut_ptr().cast(), needed, &mut needed) }
        == 0
    {
        return Err(io::Error::last_os_error());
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
    _user_buf: Vec<u8>,
    _owner_buf: Vec<u8>,
    user_sid: *const c_void,
    owner_sid: *const c_void,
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
        let owner_buf = token_sid_buffer(token.as_raw_handle(), TOKEN_OWNER)?;
        // SAFETY: Both TOKEN_USER and TOKEN_OWNER begin with a PSID pointer.
        let user_sid = unsafe { *user_buf.as_ptr().cast::<*const c_void>() };
        let owner_sid = unsafe { *owner_buf.as_ptr().cast::<*const c_void>() };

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
            _owner_buf: owner_buf,
            user_sid,
            owner_sid,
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
            self.owner_sid,
            self.system_sid.0.cast_const(),
            self.admins_sid.0.cast_const(),
            ptr::null(),
        ];
        if allow_trusted_installer {
            candidates[4] = self.trusted_installer_sid.0.cast_const();
        }
        candidates
            .into_iter()
            .filter(|p| !p.is_null())
            .any(|trusted| {
                // SAFETY: Both pointers are valid Windows SIDs.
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

fn open_non_reparse_dir(path: &Path) -> io::Result<OwnedHandle> {
    let w = wide(path);
    // SAFETY: `w` is NUL-terminated; flags open directories without following reparse points.
    let raw = unsafe {
        CreateFileW(
            w.as_ptr(),
            READ_CONTROL,
            FILE_SHARE_ALL,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            ptr::null_mut(),
        )
    };
    if raw == -1_isize as RawHandle {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: CreateFileW succeeded and returned a valid handle.
    let handle = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut info = ByHandleFileInfo::default();
    // SAFETY: Handle and output struct are valid.
    if unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if info.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing reparse point in rerun job path {}",
                path.display()
            ),
        ));
    }
    if info.file_attributes & FILE_ATTRIBUTE_DIRECTORY == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            format!("non-directory in rerun job path {}", path.display()),
        ));
    }
    Ok(handle)
}

fn verify_dir_security(
    handle: RawHandle,
    path: &Path,
    is_leaf: bool,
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
    if !trusted.is_trusted(owner.cast_const(), !is_leaf) {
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
        // SAFETY: ACCESS_ALLOWED_ACE_TYPE has AccessAllowedAce layout.
        let ace = unsafe { &*ace_ptr.cast::<AccessAllowedAce>() };
        let sid = ptr::addr_of!(ace.sid_start).cast::<c_void>();
        if trusted.is_trusted(sid, !is_leaf) {
            continue;
        }
        if is_leaf {
            if ace.mask != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "overly permissive DACL on rerun job root {}",
                        path.display()
                    ),
                ));
            }
        } else if header.ace_flags & INHERIT_ONLY_ACE == 0 && ace.mask & UNTRUSTED_WRITE_MASK != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "writable ancestor DACL on rerun job path {}",
                    path.display()
                ),
            ));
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
    let path_w = wide(path);
    // SAFETY: `path_w` is NUL-terminated and `attrs` references live `sd`.
    if unsafe { CreateDirectoryW(path_w.as_ptr(), &attrs) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn prepare_trusted_root(root: &Path) -> io::Result<PathBuf> {
    let root = std::path::absolute(root)?;
    let trusted = TrustedSids::current()?;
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
            Component::Prefix(prefix) => {
                resolved.push(prefix.as_os_str());
                continue;
            }
            Component::RootDir => {
                resolved.push(component.as_os_str());
                // Check volume root is a real directory and not a reparse point.
                let _ = open_non_reparse_dir(&resolved)?;
                continue;
            }
            Component::Normal(_) => {}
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
        verify_dir_security(handle.as_raw_handle(), &candidate, is_leaf, &trusted)?;
        resolved = candidate;
    }

    if let Some(start) = missing_from {
        let sddl = trusted.private_sddl();
        for component in &components[start..] {
            match component {
                Component::CurDir => continue,
                Component::Normal(part) => {
                    resolved.push(part);
                    match create_private_dir_with_sddl(&resolved, &sddl) {
                        Ok(()) => {}
                        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                        Err(err) => return Err(err),
                    }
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
    verify_dir_security(handle.as_raw_handle(), &resolved, true, &trusted)?;
    Ok(resolved)
}
