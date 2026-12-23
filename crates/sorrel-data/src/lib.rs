//! sorrel-data: the monomorphised core. `Session<P>` is generic over a
//! `DataProvider`, so the entire state machine specialises per backend.

#[cfg(feature = "native")]
pub mod auto_review;
#[cfg(feature = "native")]
pub mod axis_split;
pub mod blind;
#[cfg(feature = "native")]
pub mod brief;
#[cfg(feature = "native")]
#[path = "journal/bundle.rs"]
pub mod bundle;
#[cfg(feature = "native")]
pub mod cache;
pub mod cluster_index;
pub mod command;
pub mod curation_json;
#[cfg(feature = "native")]
pub mod density_tree;
#[cfg(feature = "dev")]
pub mod devdb;
#[cfg(feature = "native")]
pub mod diff;
#[cfg(feature = "native")]
pub mod evaluate;
#[cfg(feature = "dev")]
pub mod feature_oracle;
pub mod feature_subspace;
#[cfg(feature = "native")]
pub mod generative;
#[cfg(feature = "native")]
pub mod host;
#[cfg(feature = "native")]
pub mod instance;
pub mod journal;
#[cfg(feature = "native")]
pub mod learn;
pub mod nwb_export;
#[cfg(feature = "native")]
pub mod open;
#[cfg(feature = "phy-export")]
pub mod phy_export;
pub mod preview;
pub mod probe;
#[cfg(feature = "native")]
pub mod proposals;
#[cfg(feature = "native")]
pub mod proposers;
pub mod qc_export;
pub mod quality_ext;
pub mod raw_waveform;
pub mod recluster;
mod refractory;
#[cfg(feature = "native")]
pub mod rehome;
#[cfg(feature = "native")]
pub mod report;
#[cfg(feature = "native")]
pub mod rerun;
pub mod rescue_calibration;
#[cfg(feature = "native")]
pub mod robust_cleanup;
#[cfg(feature = "native")]
pub mod rules;
#[cfg(feature = "native")]
pub mod save;
#[cfg(feature = "native")]
pub mod serve;
pub mod session;
pub mod sorters;
pub mod spike_depth;
#[cfg(feature = "native")]
pub mod suggest;
pub mod synthetic;
#[cfg(feature = "native")]
pub mod telemetry;

pub use blind::{provenance, Provenance};
#[cfg(feature = "native")]
pub use blind::{write_blind_input, write_phy_curated_pair};
#[cfg(feature = "native")]
pub use brief::{quantise, render_brief, BriefOpts, Flag, FLAGS};
#[cfg(feature = "native")]
pub use cache::correlograms::{acg_or_compute, ccg_or_compute};
pub use cluster_index::{ClusterIndex, MergeRecord, SplitRecord};
pub use command::{describe_command, Actor, CurationCommand, Method, PhyLabelOp, UnitOrigin};
#[cfg(feature = "native")]
pub use command::{CommandClass, DuplicateMode, GenerativeEvent, NoteTarget};
#[cfg(feature = "native")]
pub use curation_json::write_curation_json;
#[cfg(feature = "dev")]
pub use devdb::DevDb;
#[cfg(feature = "native")]
pub use diff::{diff_labels, LabelDiff};
#[cfg(feature = "native")]
pub use evaluate::{eval_merge, eval_split, Handles, MergeEval, Relation, SplitEval};
pub use feature_subspace::{
    collect_pairwise_physical_subspace, collect_pc_subspace, pairwise_cluster_separation,
    PairwisePhysicalSubspace, PcSubspace, DEFAULT_CHANNEL_IDX, DEFAULT_D, DEFAULT_MAX_BACKGROUND,
};
#[cfg(feature = "native")]
pub use host::{AgentPolicy, AgentSeat, HostEvent, SessionHost};
#[cfg(feature = "native")]
pub use instance::{send_instance, serve_instance, InstanceHandle, InstanceRequest, Pending};
#[cfg(feature = "native")]
pub use journal::artifacts_hash;
pub use journal::{baseline_hash, InMemoryJournal, Journal, JournalBackend, Record};
#[cfg(feature = "native")]
pub use open::{
    journal_path, open_identity_sealed, open_janus, open_journal, open_phy, open_sorting_analyzer,
    retire_snapshot, seed_janus, seed_phy, JournalOpts,
};
#[cfg(feature = "phy-export")]
pub use phy_export::export_phy;
pub use preview::{preview_merge, preview_split, MergeDelta, MergePreview, SplitPreview};
#[cfg(feature = "native")]
pub use proposers::{
    attention_all, attention_with, kmeans_split, kmeans_split_proposal, outlier_proposal,
    outlier_split, KmeansSplit,
};
pub use qc_export::{collect_qc_rows, collect_qc_rows_with, QcRow};
#[cfg(feature = "native")]
pub use qc_export::{export_qc, write_qc_json, write_qc_tsv};
pub use quality_ext::{cluster_quality, compute_isolation};
#[cfg(feature = "native")]
pub use report::{render_cluster_svgs, render_report, write_report, ClusterSvgs, ReportFilter};
pub use rescue_calibration::{
    CalibrationMode, DirectPcBasisOwned, PcPrediction, RescuePcCalibrator,
};
#[cfg(feature = "native")]
pub use rules::{apply_rules, Rule, RuleSet};
#[cfg(feature = "native")]
pub use save::{save_and_seal, save_session, save_to_phy};
#[cfg(feature = "native")]
pub use serve::{
    actor_name, attach, call_once, effective_prompts, handle_line, list_hosts, prompt_rev,
    read_mcp_json, review_prompt, serve, spawn_listener, tool_list, user_dir, Env, HostRecord,
    ListenerHandle, SharedSelection, Ui, PROTOCOL_VERSION, RUBRIC,
};
pub use session::Session;
pub use spike_depth::{pc_weighted_depth, spike_depths, DepthSource, SpikeDepths};
#[cfg(feature = "native")]
pub use suggest::{
    amplitude_iqr_overlap, rank_merge_candidates, rank_split_candidates, MergeCandidate,
    SplitCandidate, SuggestConfig,
};
