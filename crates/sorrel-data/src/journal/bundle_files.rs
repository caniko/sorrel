//! Publish the two JSONL sidecars without ever opening a producer file for writing.

use std::fs::{self, File, Metadata, Permissions};
use std::io::{self, Error, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) const JOURNAL: &str = "curation_journal.jsonl";
pub(super) const NOTES: &str = "notes.jsonl";

fn open_directory(root: &Path) -> io::Result<File> {
    if !root.metadata()?.is_dir() {
        return Err(Error::other(format!(
            "not a bundle directory: {}",
            root.display()
        )));
    }
    let mut options = File::options();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0200_0000); // FILE_FLAG_BACKUP_SEMANTICS permits directories.
    }
    options.read(true).open(root)
}

#[cfg(unix)]
fn directory_id(dir: &File) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = dir.metadata()?;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn directory_id(dir: &File) -> io::Result<(u64, [u8; 16])> {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    #[repr(C)]
    struct FileIdInfo {
        volume: u64,
        id: [u8; 16],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            info: *mut FileIdInfo,
            size: u32,
        ) -> i32;
    }
    let mut info = FileIdInfo {
        volume: 0,
        id: [0; 16],
    };
    // SAFETY: the live directory handle and writable FILE_ID_INFO buffer
    // are valid for the duration of this synchronous FileIdInfo (18) query.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            dir.as_raw_handle(),
            18,
            &mut info,
            size_of::<FileIdInfo>() as u32,
        )
    };
    if ok == 0 {
        return Err(Error::last_os_error());
    }
    Ok((info.volume, info.id))
}

#[cfg(not(any(unix, windows)))]
fn directory_id(dir: &File) -> io::Result<std::time::SystemTime> {
    dir.metadata()?.created()
}

#[derive(Debug, PartialEq, Eq)]
struct Fit {
    manifest: Option<blake3::Hash>,
    versions: Option<blake3::Hash>,
    segments: Option<blake3::Hash>,
    components: Option<(u64, std::time::SystemTime)>,
    index: Option<(u64, std::time::SystemTime)>,
}

impl Fit {
    fn read(root: &Path) -> io::Result<Self> {
        // The manifest includes the event and template digests verified by
        // the provider. Never rescan those arrays or the voltage recordings.
        let document = |name| -> io::Result<Option<blake3::Hash>> {
            let path = root.join(name);
            if inspect(&path)?.is_none() {
                return Ok(None); // Standalone journals need not have a fit.
            }
            let mut hash = blake3::Hasher::new();
            hash.update_reader(File::open(path)?)?;
            Ok(Some(hash.finalize()))
        };
        // Component evidence is indexed and potentially large, not a header.
        let stamp = |name| -> io::Result<_> {
            inspect(&root.join(name))?
                .map(|m| Ok((m.len(), m.modified()?)))
                .transpose()
        };
        Ok(Self {
            manifest: document("manifest.json")?,
            versions: document("template_versions.json")?,
            segments: document("segments.json")?,
            components: stamp("components.jsonl")?,
            index: stamp("components.idx.npy")?,
        })
    }
}

/// Keep the directory open so its file ID cannot be recycled after removal.
/// The session and its seeded log must stay bound to the same snapshot.
#[derive(Debug)]
pub(crate) struct BundleSource {
    root: PathBuf,
    directory: File,
    fit: Fit,
}

impl BundleSource {
    pub(crate) fn open(root: &Path) -> io::Result<Arc<Self>> {
        let root = root.canonicalize()?;
        let directory = open_directory(&root)?;
        let fit = Fit::read(&root)?;
        Ok(Arc::new(Self {
            root,
            directory,
            fit,
        }))
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    fn verify_directory(&self) -> io::Result<()> {
        if self.root.canonicalize()? != self.root
            || directory_id(&self.directory)? != directory_id(&open_directory(&self.root)?)?
        {
            return Err(Error::other(
                "Janus bundle directory changed; reopen the bundle",
            ));
        }
        Ok(())
    }

    pub(crate) fn verify(&self) -> io::Result<()> {
        self.verify_directory()?;
        if Fit::read(&self.root)? != self.fit {
            return Err(Error::other(
                "Janus fit changed outside this session; reopen the bundle",
            ));
        }
        Ok(())
    }
}

fn inspect(path: &Path) -> io::Result<Option<Metadata>> {
    let meta = match path.symlink_metadata() {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !meta.is_file() {
        return Err(Error::other(format!(
            "not a regular file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() != 1 {
            return Err(Error::other(format!(
                "refusing linked file {}",
                path.display()
            )));
        }
    }
    Ok(Some(meta))
}

/// Bytes before the append remain the exact rollback image. An absent sidecar
/// is distinct from an empty one.
pub(super) struct Sidecar {
    pub bytes: Vec<u8>,
    original: Option<(usize, Permissions)>,
}

impl Sidecar {
    pub fn read(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        let original = if let Some(meta) = inspect(path)? {
            bytes = fs::read(path)?;
            Some((bytes.len(), meta.permissions()))
        } else {
            None
        };
        Ok(Self { bytes, original })
    }

    pub fn prefix(&self) -> Option<&[u8]> {
        self.original.as_ref().map(|(len, _)| &self.bytes[..*len])
    }

    pub fn appended(&self) -> bool {
        self.bytes.len() > self.prefix().unwrap_or_default().len()
    }

    // Recheck under the save lock after staging, including concurrent edits
    // of the same length. Don't allocate another copy of a large patch log.
    fn verify(&self, path: &Path) -> io::Result<()> {
        let changed = || Error::other(format!("{} changed during save", path.display()));
        let meta = inspect(path)?;
        let Some((len, permissions)) = &self.original else {
            return if meta.is_none() {
                Ok(())
            } else {
                Err(changed())
            };
        };
        let meta = meta.ok_or_else(changed)?;
        if meta.len() != *len as u64 || meta.permissions() != *permissions {
            return Err(changed());
        }
        let mut file = File::open(path)?;
        let mut buf = [0; 8192];
        for chunk in self.bytes[..*len].chunks(buf.len()) {
            file.read_exact(&mut buf[..chunk.len()])?;
            if &buf[..chunk.len()] != chunk {
                return Err(changed());
            }
        }
        Ok(())
    }
}

/// Same-directory staging; create_new never truncates an existing path, even
/// a dangling symlink. The journal's staging file also excludes other savers.
struct Stage<'a> {
    source: &'a BundleSource,
    path: PathBuf,
    cleanup: bool,
}

impl<'a> Stage<'a> {
    fn write(
        source: &'a BundleSource,
        name: &str,
        data: &Sidecar,
        bytes: &[u8],
    ) -> io::Result<Self> {
        source.verify_directory()?;
        let path = source.root.join(name);
        let file = File::create_new(&path)?;
        let stage = Self {
            source,
            path,
            cleanup: true,
        };
        let mut file = file;
        if let Some((_, permissions)) = &data.original {
            if permissions.readonly() {
                return Err(Error::new(
                    ErrorKind::PermissionDenied,
                    "read-only Janus sidecar",
                ));
            }
            file.set_permissions(permissions.clone())?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(stage)
    }

    fn commit(&mut self, path: &Path) -> io::Result<()> {
        self.source.verify_directory()?;
        fs::rename(&self.path, path)?;
        self.cleanup = false;
        Ok(())
    }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        // A replacement may have a different writer's lock at this path.
        if self.cleanup && self.source.verify_directory().is_ok() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(super) fn publish(source: &BundleSource, journal: &Sidecar, notes: &Sidecar) -> io::Result<()> {
    let root = source.root();
    let mut stage = Stage::write(
        source,
        ".curation_journal.jsonl.tmp",
        journal,
        &journal.bytes,
    )?;
    let mut previous = None;
    let mut new_notes = None;
    if notes.appended() {
        new_notes = Some(Stage::write(
            source,
            ".notes.jsonl.tmp",
            notes,
            &notes.bytes,
        )?);
        if let Some(prefix) = notes.prefix() {
            previous = Some(Stage::write(
                source,
                ".notes.jsonl.previous",
                notes,
                prefix,
            )?);
        }
    }

    let log = root.join(JOURNAL);
    let mirror = root.join(NOTES);
    journal.verify(&log)?;
    notes.verify(&mirror)?;
    source.verify()?;
    if let Some(new_notes) = &mut new_notes {
        new_notes.commit(&mirror)?;
    }
    if let Err(e) = stage.commit(&log) {
        if new_notes.is_some() {
            let restore = if let Some(backup) = &mut previous {
                backup.commit(&mirror)
            } else {
                source
                    .verify_directory()
                    .and_then(|_| fs::remove_file(mirror))
            };
            if let Err(rollback) = restore {
                // Leave the rollback image and writer lock for manual recovery.
                stage.cleanup = false;
                if let Some(backup) = &mut previous {
                    backup.cleanup = false;
                }
                return Err(Error::other(format!(
                    "publish {JOURNAL}: {e}; rollback {NOTES}: {rollback}; retained {}",
                    stage.path.display()
                )));
            }
        }
        return Err(e);
    }
    #[cfg(unix)]
    let _ = source.directory.sync_all();
    Ok(())
}
