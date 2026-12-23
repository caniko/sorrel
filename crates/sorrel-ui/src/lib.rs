//! sorrel-ui: egui widgets bound to a generic `Session<P>`.

// wgpu's `Device: Send` proof nests deeper than the default 128 on current
// nightlies (future-compat lint `recursion_depth_exceeding_limit`).
#![recursion_limit = "256"]

pub mod amplitude_view;
pub mod app;
pub mod brush;
pub mod cluster_scatter;
pub mod cluster_view;
pub mod correlogram_view;
pub mod feature_view;
pub mod feature_view3d;
pub mod history_view;
pub mod intent;
pub mod isi_view;
pub mod jobs;
pub mod lasso;
pub mod layout;
pub mod panzoom;
pub mod prefs;
pub mod profile;
pub mod rehome_view;
mod rerun_ui;
pub mod selection;
pub mod settings;
pub mod shell;
pub mod shortcuts;
pub mod similarity_view;
pub mod snippets;
mod sort_view;
pub mod spike_attr_view;
pub mod template_feature_view;
pub mod template_grid;
pub mod theme;
pub mod trace_image;
pub mod views;
pub mod waveform_view;
pub mod wgpu_raster;
pub mod wgpu_scatter;
pub mod wgpu_scene3d;
pub mod wgpu_trace;
pub mod widgets;

pub use app::SorrelApp;
pub use feature_view::{ChannelEdit, FeatureLink, FeatureViewState};
pub use intent::Intent;
pub use jobs::{Job, JobCtx, Memo};
pub use layout::Pane;
pub use prefs::UiPrefs;
pub use rerun_ui::{RerunExecutor, SorterProbeExecutor};
pub use selection::SelectionSet;
pub use shell::{CloseState, OpenRequest, Opened, Opener, Shell, Tab};
pub use theme::{cluster_colour, selection_colour, Theme};
pub use views::{RasterCache, WaveformCache};
pub use wgpu_raster::RasterPipeline;
pub use wgpu_scatter::ScatterPipeline;
pub use wgpu_trace::{TraceCallback, TracePipeline};
