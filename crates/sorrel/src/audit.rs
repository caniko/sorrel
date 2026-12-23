use super::{
    detect_backend, file_journal_stem, is_remote, journal_path, seeded, with_session,
    ApplyPhyLabel, Backend, DataProvider, HasGeometry, OpenArgs, OpenCtx, PhyLabel, Seed, Session,
    SessionVisitor,
};
use anyhow::{ensure, Context, Result};
use sorrel_data::telemetry::{AuditTrail, CurationAuditCard};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(super) enum Format {
    Text,
    Json,
    Markdown,
    Latex,
}

struct Audit {
    journal: Option<PathBuf>,
    idle_cap_ms: u64,
    format: Option<Format>,
    out: Option<PathBuf>,
}

pub(super) fn run(
    path: PathBuf,
    seconds: u64,
    format: Option<Format>,
    out: Option<PathBuf>,
) -> Result<()> {
    let idle_cap_ms = seconds
        .checked_mul(1000)
        .context("idle cap exceeds the millisecond range")?;
    let mut open = OpenArgs::default();
    let root = if matches!(
        path.extension().and_then(|s| s.to_str()),
        Some("journal" | "sqlite")
    ) && !path.is_dir()
    {
        ensure!(path.is_file(), "journal not found: {}", path.display());
        let stem = path.with_extension("");
        let root = if stem.extension().is_some_and(|s| s == "sorrel") {
            stem.with_extension("")
        } else {
            path.parent()
                .filter(|dir| !dir.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
                .to_owned()
        };
        open.journal = Some(path);
        root
    } else {
        path
    };
    let backend = detect_backend(&root)?;
    let journal = if backend == Backend::Janus || is_remote(&root) {
        None
    } else if matches!(backend, Backend::Kilosort | Backend::SortingAnalyzer) {
        Some(journal_path(&open, &root, "sorrel"))
    } else {
        let kind = sorrel_io::detect_backend(&root)?;
        let fallback = match kind {
            sorrel_io::Backend::Neuralynx => "ntt",
            sorrel_io::Backend::Ks4Rez => "rez",
            _ => "nwb",
        };
        Some(journal_path(
            &open,
            root.parent().unwrap_or(Path::new(".")),
            file_journal_stem(&root, fallback, kind),
        ))
    };
    open.root = Some(root);
    open.backend = Some(backend);
    with_session(
        &open,
        Audit {
            journal,
            idle_cap_ms,
            format,
            out,
        },
    )
}

impl SessionVisitor for Audit {
    fn read_only(&self) -> bool {
        true
    }

    fn visit<P>(self, session: Session<P>, seed: Seed<P>, ctx: OpenCtx<P>) -> Result<()>
    where
        P: DataProvider<Label = PhyLabel> + ApplyPhyLabel + HasGeometry,
    {
        let janus = session.provider.generative().is_some();
        let trail = if janus {
            None // The seed imports the v1 envelopes into the session tree.
        } else {
            Some(AuditTrail::read(
                session.journal(),
                self.journal.as_deref(),
            )?)
        };
        let session = seeded(session, seed)?;
        let trail = match trail {
            Some(trail) => trail,
            None => AuditTrail::read(session.journal(), None)?,
        };
        let mut card =
            CurationAuditCard::from_trail(&session, trail, self.idle_cap_ms, Some(&ctx.save_dir))?;
        card.validate()?;
        if cfg!(feature = "web-review") {
            card.software.feature_flags.push("web-review");
        }
        if cfg!(feature = "dandi") {
            card.software.feature_flags.push("dandi");
        }
        let mut text = match self.format {
            None => card.pretty_json()?,
            Some(Format::Json) => serde_json::to_string_pretty(&card.telemetry)?,
            Some(Format::Text) => card.text(),
            Some(Format::Markdown) => card.markdown(),
            Some(Format::Latex) => card.latex(),
        };
        if !text.ends_with('\n') {
            text.push('\n');
        }
        if let Some(path) = self.out {
            session.ensure_export_path(&path)?;
            std::fs::File::create_new(&path)
                .and_then(|mut file| file.write_all(text.as_bytes()))
                .with_context(|| format!("write new audit output {}", path.display()))?;
        } else {
            std::io::stdout().lock().write_all(text.as_bytes())?;
        }
        Ok(())
    }
}
