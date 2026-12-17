//! Append-only curation history, stored in memory or in a versioned file.

use crate::command::{Actor, CurationCommand};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

#[cfg(feature = "native")]
mod disk;
#[cfg(feature = "native")]
pub(crate) use disk::lock_journal;
#[cfg(feature = "native")]
pub use disk::{artifact_names, artifacts_hash, fold_legacy, JournalBusy};

/// Magic header. Bumping the trailing byte invalidates older files.
pub const MAGIC: &[u8; 8] = b"SORREL\x00\x03";
/// On-disk format version.
pub const FORMAT_VERSION: u32 = 3;
/// Size of the v3 journal header, in bytes.
pub const HEADER_SIZE: u64 = 32;

/// Hash a provider identity or the original `spike_clusters` bytes.
pub fn baseline_hash(bytes: &[u8]) -> u64 {
    xxh3_64(bytes)
}

/// One journal record. Changing the encoding requires a new format version.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Record {
    /// An edit, child of `parent` (`None` = the root).
    Node {
        id: u64,
        parent: Option<u64>,
        actor: Actor,
        /// Unix milliseconds on native targets; a logical timestamp on wasm.
        /// Zero for nodes upgraded from a v2 journal.
        ts_ms: u64,
        cmd: CurationCommand,
    },
    /// The checked-out node moved (`None` = the root).
    Head { node: Option<u64> },
    /// A save of the state at `node`, with a hash of the saved artifacts.
    Seal { node: Option<u64>, artifacts: u64 },
}

/// Hash of one encoded record, chained into the node keys that
/// [`Session::version`](crate::Session::version) reports.
pub(crate) fn record_hash(parent_key: u64, rec: &impl Serialize) -> u64 {
    let mut h = Xxh3::new();
    h.update(&parent_key.to_le_bytes());
    h.update(&rmp_serde::to_vec(rec).unwrap_or_default());
    h.digest()
}

fn header(baseline: u64, n_clusters: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER_SIZE as usize);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes()); // flags
    h.extend_from_slice(&baseline.to_le_bytes());
    h.extend_from_slice(&n_clusters.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes()); // reserved
    h
}

fn encode_record(rec: &Record) -> Result<([u8; 4], Vec<u8>)> {
    let payload = rmp_serde::to_vec(rec)?;
    let len = u32::try_from(payload.len()).context("journal record exceeds u32::MAX bytes")?;
    Ok((len.to_le_bytes(), payload))
}

/// Storage for an append-only curation history. The session owns the action
/// tree and interprets edits, head moves and seals identically for either backend.
pub trait JournalBackend: Send + Sync {
    fn baseline(&self) -> u64;
    fn n_clusters_at_baseline(&self) -> u32;
    fn n_records(&self) -> u64;
    fn append(&mut self, rec: &Record) -> Result<()>;
    fn replay(&self) -> Result<Vec<Record>>;
    /// XXH3-64 of the v3 journal bytes, as lower-case hex.
    fn digest(&self) -> Result<String>;
}

/// An append-only journal that never accesses the filesystem.
#[derive(Debug)]
pub struct InMemoryJournal {
    baseline: u64,
    n_clusters: u32,
    records: Vec<([u8; 4], Vec<u8>)>,
}

impl InMemoryJournal {
    pub fn new(dataset_hash: u64, n_clusters: u32) -> Self {
        Self {
            baseline: dataset_hash,
            n_clusters,
            records: Vec::new(),
        }
    }
}

impl JournalBackend for InMemoryJournal {
    fn baseline(&self) -> u64 {
        self.baseline
    }

    fn n_clusters_at_baseline(&self) -> u32 {
        self.n_clusters
    }

    fn n_records(&self) -> u64 {
        self.records.len() as u64
    }

    fn append(&mut self, rec: &Record) -> Result<()> {
        self.records.push(encode_record(rec)?);
        Ok(())
    }

    fn replay(&self) -> Result<Vec<Record>> {
        self.records
            .iter()
            .map(|(_, payload)| Ok(rmp_serde::from_slice(payload)?))
            .collect()
    }

    fn digest(&self) -> Result<String> {
        let mut h = Xxh3::new();
        h.update(&header(self.baseline, self.n_clusters));
        for (len, payload) in &self.records {
            h.update(len);
            h.update(payload);
        }
        Ok(format!("{:016x}", h.digest()))
    }
}

#[derive(Debug)]
enum Storage {
    Memory(InMemoryJournal),
    /// Bundle history is local to the session. Only an explicit v1 save writes to disk.
    #[cfg(feature = "native")]
    Bundle(InMemoryJournal, std::sync::Arc<crate::bundle::BundleSource>),
    #[cfg(feature = "native")]
    Disk(disk::DiskJournal),
}

/// A single-owner curation journal. Disk constructors require `native`.
#[derive(Debug)]
pub struct Journal(Storage);

impl From<InMemoryJournal> for Journal {
    fn from(journal: InMemoryJournal) -> Self {
        Self(Storage::Memory(journal))
    }
}

impl Journal {
    pub fn in_memory(dataset_hash: u64, n_clusters: u32) -> Self {
        InMemoryJournal::new(dataset_hash, n_clusters).into()
    }

    #[cfg(feature = "native")]
    pub(crate) fn bundle(root: &Path, baseline: u64, n_clusters: u32) -> Result<Self> {
        Ok(Self(Storage::Bundle(
            InMemoryJournal::new(baseline, n_clusters),
            crate::bundle::BundleSource::open(root)?,
        )))
    }

    #[cfg(feature = "native")]
    pub(crate) fn bundle_root(&self) -> Option<&Path> {
        match &self.0 {
            Storage::Bundle(_, source) => Some(source.root()),
            _ => None,
        }
    }

    #[cfg(feature = "native")]
    pub(crate) fn open_bundle_log(&self) -> Result<crate::bundle::BundleJournal> {
        let Storage::Bundle(_, source) = &self.0 else {
            anyhow::bail!("use open_janus to seed a bundle");
        };
        source.verify()?;
        crate::bundle::BundleJournal::load(source.clone())
    }

    fn backend(&self) -> &dyn JournalBackend {
        match &self.0 {
            Storage::Memory(journal) => journal,
            #[cfg(feature = "native")]
            Storage::Bundle(journal, _) => journal,
            #[cfg(feature = "native")]
            Storage::Disk(journal) => journal,
        }
    }

    pub fn baseline(&self) -> u64 {
        self.backend().baseline()
    }

    pub fn n_clusters_at_baseline(&self) -> u32 {
        self.backend().n_clusters_at_baseline()
    }

    pub fn n_records(&self) -> u64 {
        self.backend().n_records()
    }

    pub fn append(&mut self, rec: &Record) -> Result<()> {
        match &mut self.0 {
            Storage::Memory(journal) => journal.append(rec),
            #[cfg(feature = "native")]
            Storage::Bundle(journal, _) => journal.append(rec),
            #[cfg(feature = "native")]
            Storage::Disk(journal) => journal.append(rec),
        }
    }

    /// Validate both encodings before publishing either half of a live refit.
    #[cfg(feature = "native")]
    pub(crate) fn append_bundle_pair(&mut self, request: &Record, patch: &Record) -> Result<()> {
        let Storage::Bundle(journal, _) = &mut self.0 else {
            anyhow::bail!("not a Janus bundle");
        };
        journal
            .records
            .extend([encode_record(request)?, encode_record(patch)?]);
        Ok(())
    }

    pub fn replay(&self) -> Result<Vec<Record>> {
        self.backend().replay()
    }

    pub fn digest(&self) -> Result<String> {
        self.backend().digest()
    }

    pub fn seals(&self) -> Result<Vec<(Option<u64>, u64)>> {
        Ok(self
            .replay()?
            .into_iter()
            .filter_map(|r| match r {
                Record::Seal { node, artifacts } => Some((node, artifacts)),
                _ => None,
            })
            .collect())
    }

    /// The journal file, if this journal is disk-backed.
    pub fn disk_path(&self) -> Option<&Path> {
        match &self.0 {
            Storage::Memory(_) => None,
            #[cfg(feature = "native")]
            Storage::Bundle(..) => None,
            #[cfg(feature = "native")]
            Storage::Disk(journal) => Some(journal.path()),
        }
    }

    /// The journal file, or an empty path for an in-memory journal.
    /// Use [`Self::disk_path`] when handling both backends.
    pub fn path(&self) -> &Path {
        self.disk_path().unwrap_or_else(|| Path::new(""))
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn inject_write_failure(&mut self, after: usize) {
        let Storage::Disk(journal) = &mut self.0 else {
            panic!("failure injection requires a disk journal");
        };
        journal.fail_after = Some(after);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{synthetic::build_ground_truth, PhyLabelOp, Session};
    use sorrel_io::{ClusterId, PhyLabel};

    #[test]
    fn memory_journal_replays_both_branches_and_preserves_chain_keys() -> Result<()> {
        let mut s = Session::in_memory(build_ground_truth());
        let baseline = s.version();
        let relabel = |op| CurationCommand::Relabel {
            cluster: ClusterId(0),
            op,
        };
        s.dispatch(relabel(PhyLabelOp::SetGood))?;
        let base_branch = s.version();
        s.dispatch(relabel(PhyLabelOp::SetMua))?;
        let left = s.version();
        s.dispatch(CurationCommand::Undo)?;
        assert_eq!(s.version(), base_branch);
        s.dispatch(CurationCommand::Redo)?;
        assert_eq!(s.version(), left);
        s.dispatch(CurationCommand::Undo)?;
        s.dispatch(relabel(PhyLabelOp::SetNoise))?;
        let right = s.version();
        assert_ne!(right, left);
        s.seal(42)?;
        s.checkout(Some(1))?;
        assert_eq!(s.version(), left);
        assert_eq!(s.label(ClusterId(0)), Some(PhyLabel::Mua));

        let records = s.journal().replay()?;
        let key = |parent: u64, rec| -> Result<u64> {
            let bytes = [parent.to_le_bytes().to_vec(), rmp_serde::to_vec(rec)?].concat();
            Ok(xxh3_64(&bytes))
        };
        assert_eq!(base_branch, key(baseline, &records[0])?);
        assert_eq!(left, key(base_branch, &records[1])?);
        assert_eq!(right, key(base_branch, &records[5])?);
        assert_eq!(s.journal().seals()?, [(Some(2), 42)]);
        let mut journal = Journal::in_memory(baseline, s.journal().n_clusters_at_baseline());
        for rec in &records {
            journal.append(rec)?;
        }
        assert_eq!(journal.digest()?, s.journal().digest()?);
        assert_eq!(journal.n_records(), records.len() as u64);
        assert!(journal.disk_path().is_none());
        let mut replayed = Session::new(build_ground_truth(), journal);
        replayed.replay_journal()?;
        assert_eq!(replayed.n_nodes(), 3);
        assert_eq!(replayed.version(), left);
        replayed.checkout(Some(2))?;
        assert_eq!(replayed.version(), right);
        assert_eq!(replayed.label(ClusterId(0)), Some(PhyLabel::Noise));
        Ok(())
    }

    #[cfg(feature = "native")]
    #[test]
    fn memory_digest_matches_disk_byte_for_byte() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("journal");
        let mut disk = Journal::open_or_create(&path, 123, 4)?;
        let mut memory = Journal::in_memory(123, 4);
        assert_eq!(disk.digest()?, memory.digest()?);
        for rec in [
            Record::Node {
                id: 0,
                parent: None,
                actor: Actor::Human,
                ts_ms: 5,
                cmd: CurationCommand::Relabel {
                    cluster: ClusterId(0),
                    op: PhyLabelOp::SetGood,
                },
            },
            Record::Head { node: None },
            Record::Seal {
                node: None,
                artifacts: 12,
            },
        ] {
            disk.append(&rec)?;
            memory.append(&rec)?;
            let expected = format!("{:016x}", xxh3_64(&std::fs::read(&path)?));
            assert_eq!(disk.digest()?, expected);
            assert_eq!(memory.digest()?, expected);
        }
        Ok(())
    }
}
