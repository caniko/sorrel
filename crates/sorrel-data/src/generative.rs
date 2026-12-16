//! Recording-wide evidence from the fitted baseline, independent of cluster filters.

use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sorrel_io::{DataProvider, GenerativeProvider};

#[derive(Debug, Serialize)]
pub struct ResidualWindow {
    pub component_id: i64,
    pub segment_id: u32,
    /// Half-open sample bounds in this segment, not the concatenated trace.
    pub t_start: u64,
    pub t_stop: u64,
    pub unexplained_residual_energy: f64,
}

#[derive(Debug, Serialize)]
pub struct GenerativeSummary {
    pub n_components: usize,
    pub ambiguity_rate: Option<f64>,
    pub abstention_rate: Option<f64>,
    pub truncated_components: usize,
    pub top_residual_windows: Vec<ResidualWindow>,
}

impl GenerativeSummary {
    pub(crate) fn for_provider(provider: &impl DataProvider) -> Result<Option<Self>> {
        provider
            .generative()
            .map(|g| Self::collect(g, 10))
            .transpose()
    }

    /// Rates are fractions of all indexed components, including cross-group
    /// duplicates, and undefined for an empty index. Count the producer's
    /// decisions, not events, flags, non-null margins or replayable alternatives.
    pub fn collect(model: &dyn GenerativeProvider, top_n: usize) -> Result<Self> {
        let n_components = model.n_components();
        let mut ambiguous = 0usize;
        let mut abstained = 0usize;
        let mut truncated_components = 0usize;
        let mut windows: Vec<ResidualWindow> = Vec::with_capacity(top_n.min(n_components));
        for id in 0..n_components {
            let c = model
                .component(id as i64)
                .with_context(|| format!("reading Janus component {id}"))?;
            match c.status.as_str() {
                "ambiguous" => ambiguous += 1,
                "abstained" => abstained += 1,
                "truncated" => truncated_components += 1,
                _ => {}
            }
            let energy = c.unexplained_residual_energy;
            ensure!(
                energy.is_finite() && energy >= 0.0,
                "invalid unexplained_residual_energy for Janus component {id}"
            );
            // IDs are visited in ascending order: insert after equal energies.
            // Retain only the top N windows and one component's evidence at a time.
            let at = windows.partition_point(|w| w.unexplained_residual_energy >= energy);
            if at < top_n {
                if windows.len() == top_n {
                    windows.pop();
                }
                windows.insert(
                    at,
                    ResidualWindow {
                        component_id: c.component_id,
                        segment_id: c.segment_id,
                        t_start: c.t_start,
                        t_stop: c.t_stop,
                        unexplained_residual_energy: energy,
                    },
                );
            }
        }
        let rate = |n: usize| (n_components != 0).then(|| n as f64 / n_components as f64);
        Ok(Self {
            n_components,
            ambiguity_rate: rate(ambiguous),
            abstention_rate: rate(abstained),
            truncated_components,
            top_residual_windows: windows,
        })
    }
}
