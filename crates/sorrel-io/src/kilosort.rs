//! Kilosort/phy label schema and, with `native-io`, the file-backed provider.

#[cfg(feature = "native-io")]
mod native;
#[cfg(feature = "native-io")]
pub use native::*;

/// V1 phy2 schema, packed to one byte per cluster.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum PhyLabel {
    #[default]
    Unsorted = 0,
    Good = 1,
    Mua = 2,
    Noise = 3,
}

impl PhyLabel {
    pub fn parse_tsv_value(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "good" => Self::Good,
            "mua" => Self::Mua,
            "noise" => Self::Noise,
            _ => Self::Unsorted,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsorted => "unsorted",
            Self::Good => "good",
            Self::Mua => "mua",
            Self::Noise => "noise",
        }
    }
}

/// Names reserved for phy labels, sidecars, or built-in table columns.
pub const RESERVED_COLUMNS: &[&str] = &[
    "group",
    "groups",
    "KSLabel",
    "purity",
    "info",
    "sorrel_tags",
    "sorrel_annotations",
    "sorrel_origin",
    "sorrel_parents",
    "sorrel_note",
    "id",
    "n_spikes",
];

/// A tag must survive the comma-joined TSV column and curation.json.
pub fn valid_tag(tag: &str) -> bool {
    !tag.is_empty() && !tag.contains([',', '\t', '\n', '\r'])
}
