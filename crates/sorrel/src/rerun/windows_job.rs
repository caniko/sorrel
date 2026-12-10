//! Own the entire sidecar process tree, including workers spawned during startup.

use std::ffi::c_void;
use std::io;
use std::mem::size_of;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::os::windows::process::CommandExt;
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
}

const CREATE_SUSPENDED: u32 = 0x4;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
const TH32CS_SNAPTHREAD: u32 = 0x4;
const THREAD_SUSPEND_RESUME: u32 = 0x2;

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
