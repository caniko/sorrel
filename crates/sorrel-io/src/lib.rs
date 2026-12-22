//! sorrel-io: backend-specific data providers exposed as concrete structs.
//!
//! The [`DataProvider`] trait is a *generic bound*, never a `dyn` object: the
//! `sorrel-data` core takes a `P: DataProvider` so the compiler emits a
//! bespoke, fully-inlined session for each backend.

#[cfg(feature = "native-io")]
pub mod cbin;
pub mod curation_json;
#[cfg(feature = "native-io")]
pub mod detect;
pub mod events;
pub mod extras;
#[cfg(feature = "native-io")]
pub mod fsutil;
#[cfg(feature = "native-io")]
pub mod janus;
pub mod kilosort;
#[cfg(feature = "native-io")]
pub mod ks4_rez;
#[cfg(feature = "native-io")]
pub mod mda;
#[cfg(feature = "native-io")]
pub mod neuralynx;
#[cfg(feature = "native-io")]
pub mod npy;
#[cfg(feature = "native-io")]
pub mod nwb;
pub mod nwb_units;
#[cfg(feature = "hdf5")]
pub mod nwb_write;
#[cfg(feature = "native-io")]
pub mod open_ephys;
#[cfg(feature = "native-io")]
pub mod params;
pub mod probeinterface;
pub mod provider;
#[cfg(feature = "native-io")]
pub mod sorting_analyzer;
#[cfg(feature = "native-io")]
pub mod spikeglx;

#[cfg(feature = "native-io")]
pub use cbin::CbinReader;
pub use curation_json::CurationImport;
#[cfg(feature = "native-io")]
pub use curation_json::{read_curation, read_curation_labels};
#[cfg(feature = "native-io")]
pub use detect::{detect_backend, detect_sorter, Backend};
pub use events::Events;
pub use extras::{
    HasAmplitudes, HasGeometry, HasPcFeatures, HasQualityMetrics, HasSpikeTemplates,
    HasTemplateWaveforms, QualityMetrics,
};
#[cfg(feature = "native-io")]
pub use janus::{
    GenerativeEvent, GenerativeProvider, JanusBundleProvider, PinnedEvent, RefitClient,
    RefitConfig, RefitHealth, RefitPatch, RefitWindowRequest, RescueHint,
};
pub use kilosort::PhyLabel;
#[cfg(feature = "native-io")]
pub use kilosort::{KilosortProvider, RootView};
#[cfg(feature = "native-io")]
pub use mda::MdaHeader;
#[cfg(feature = "native-io")]
pub use neuralynx::NttProvider;
#[cfg(feature = "native-io")]
pub use open_ephys::{OebinMeta, OebinStream};
#[cfg(feature = "native-io")]
pub use params::PhyParams;
pub use probeinterface::ProbeGeometry;
pub use provider::{
    ChannelId, ClusterId, DataProvider, OptionalRow, RawFile, SampleIndex, SessionSpan, SpanSource,
    TraceDtype, TraceSamples, TraceSlice, UnitAnnotation,
};
#[cfg(feature = "native-io")]
pub use sorting_analyzer::SortingAnalyzerProvider;
#[cfg(feature = "native-io")]
pub use spikeglx::SpikeGlxMeta;

#[cfg(feature = "hdf5")]
pub use ks4_rez::{Ks4RezOpenParams, Ks4RezProvider};
#[cfg(any(feature = "hdf5", feature = "zarr"))]
pub use nwb::{NwbOpenParams, NwbProvider};
#[cfg(feature = "dandi")]
pub mod dandi;
#[cfg(feature = "dandi")]
mod http_range;
