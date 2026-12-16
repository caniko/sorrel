//! Janus bundles with an in-memory curation overlay. The continuous trace concatenates
//! segments. Model windows and component bounds are segment-local and half-open.

mod mapped;
mod model;
mod overlay;
mod provider;
mod refit;
mod wire;

use crate::{ClusterId, DataProvider};
use anyhow::{ensure, Context, Result};
use mapped::{Array, Columns, Components};
use memmap2::Mmap;
use model::Spline;
use std::ops::Range;

pub use refit::{
    GenerativeEvent, PinnedEvent, RefitClient, RefitHealth, RefitPatch, RefitWindowRequest,
    RescueHint,
};
pub use wire::{
    Alternative, Cmr, Component, Event, Invariants, Manifest, Note, Producer, RefitConfig,
    Rejection, Segment, SpikeBand, TemplateVersion, TemplateWindow, Views,
};

pub const SCHEMA: &str = "janus-bundle/v1";

impl Component {
    /// Half-open local span of the original evidence and all alternative centers.
    /// Neighboring components can overlap it; filter active rows by component ID.
    pub fn event_bounds(&self) -> Range<u64> {
        let mut bounds = self.t_start..self.t_stop;
        for event in self.alternatives.iter().flat_map(|alt| &alt.events) {
            bounds.start = bounds.start.min(event.sample_index);
            bounds.end = bounds.end.max(event.sample_index + 1);
        }
        bounds
    }
}

/// One clipped event contribution. `cluster` is the current assignment for a spike
/// or the preview event's unit. `samples` borrows a time-major f64 µV buffer.
#[derive(Debug)]
pub struct Footprint<'a> {
    /// Current global spike row, absent for preview events.
    pub spike_row: Option<usize>,
    pub cluster: ClusterId,
    pub event: Event,
    pub t_start: u64,
    pub samples: &'a [f64],
}

/// Active model returned by [`DataProvider::generative`]. Model outputs are time-major
/// `[samples, channels]` in µV. `None` includes all current units; `Some(&[])` includes
/// none. Curation never changes the mapped baseline or its provenance.
pub trait GenerativeProvider: Send + Sync {
    fn manifest(&self) -> &Manifest;
    fn segments(&self) -> &[Segment];
    /// Segment containing a global display tick, excluding the segment's end.
    fn segment_at(&self, sample: crate::SampleIndex) -> Option<&Segment> {
        let segments = self.segments();
        let i = segments.partition_point(|s| s.start_sample + s.n_samples <= sample.0);
        segments.get(i).filter(|s| s.start_sample <= sample.0)
    }
    fn template_versions(&self) -> &[TemplateVersion];
    fn template_window(&self) -> TemplateWindow {
        self.manifest().template_window
    }
    fn invariants(&self) -> &Invariants {
        &self.manifest().invariants
    }
    fn notes(&self) -> &[Note];
    fn n_events(&self) -> usize;
    /// Active row in wire (segment, sample, event_id) order.
    fn event(&self, wire_row: usize) -> Option<Event>;
    /// Current global spike row in (time, fitted unit, event_id) order.
    fn event_for_spike(&self, spike_row: usize) -> Option<Event>;
    /// Rows with centers in the window, without the render halo. Valid in both orders.
    fn event_rows(&self, segment_id: u32, t_start: u64, t_stop: u64) -> Result<Range<usize>>;
    fn n_components(&self) -> usize;
    /// Reads the indexed JSONL record with current alternatives and selection.
    fn component(&self, component_id: i64) -> Result<Component>;
    /// Session-only refit alternatives can be previewed but not journaled by index.
    fn has_refit_alternatives(&self, component_id: i64) -> bool;
    /// Render K nodal samples at zero shift and unit amplitude, not the spline knots.
    fn render_template(&self, template_version_idx: u32) -> Result<Vec<f64>>;
    fn reconstruct_window(
        &self,
        segment_id: u32,
        t_start: u64,
        t_stop: u64,
        visible_units: Option<&[u32]>,
    ) -> Result<Vec<f64>>;
    /// Substitute the given alternative for its component alone, retaining neighbors.
    fn preview_window(
        &self,
        segment_id: u32,
        t_start: u64,
        t_stop: u64,
        visible_units: Option<&[u32]>,
        alternative: &Alternative,
    ) -> Result<Vec<f64>>;
    /// Render intersecting events using `ClusterIndex::spike_clusters()` for current
    /// assignments. Preview events replace only their component and use their own units.
    fn visit_footprints(
        &self,
        segment_id: u32,
        ticks: Range<u64>,
        spike_clusters: &[ClusterId],
        visible_clusters: Option<&[ClusterId]>,
        preview: Option<&Alternative>,
        visit: &mut dyn FnMut(Footprint<'_>),
    ) -> Result<()>;
    /// Compute active ‖V − M‖₂. Only the baseline is covered by the manifest invariants.
    /// Explicit, bounded-memory pass over one recording; never run by `open`.
    fn residual_l2(&self, segment_id: u32) -> Result<f64>;
}

#[derive(Debug)]
pub struct JanusBundleProvider {
    manifest: Manifest,
    segments: Vec<Segment>,
    voltage: Vec<Mmap>,
    versions: Vec<TemplateVersion>,
    coefficients: Array<f32>,
    columns: Columns,
    /// Empty for the identity permutation.
    wire_by_spike: Vec<u32>,
    overlay: overlay::Overlay,
    components: Components,
    notes: Vec<Note>,
    units: Vec<provider::Unit>,
    positions: Vec<[f32; 2]>,
    shanks: Vec<u32>,
    identity: blake3::Hash,
}

impl JanusBundleProvider {
    fn segment(&self, id: u32) -> Result<&Segment> {
        self.segments
            .get(id as usize)
            .with_context(|| format!("no Janus segment {id}"))
    }

    fn window(&self, id: u32, start: u64, stop: u64) -> Result<&Segment> {
        let segment = self.segment(id)?;
        ensure!(
            start <= stop && stop <= segment.n_samples,
            "window {start}..{stop} outside segment {id}"
        );
        Ok(segment)
    }

    fn spline(&self) -> Spline {
        let w = self.template_window();
        Spline {
            pre: w.pre_samples,
            post: w.post_samples,
            channels: self.n_channels() as usize,
        }
    }

    fn knots(&self, version: u32) -> &[f32] {
        let stride = self.template_window().n_samples * self.n_channels() as usize;
        let start = version as usize * stride;
        &self.coefficients[start..start + stride]
    }

    /// Borrow the version's time-major `[knots, channels]` coefficients, not voltage samples.
    pub fn template_coefficients(&self, template_version_idx: u32) -> Result<&[f32]> {
        ensure!(
            (template_version_idx as usize) < self.versions.len(),
            "no template version {template_version_idx}"
        );
        Ok(self.knots(template_version_idx))
    }

    fn add_event(&self, out: &mut [f64], start: u64, event: Event) {
        self.spline().add(
            out,
            start,
            self.knots(event.template_version_idx),
            event.sample_index,
            event.fractional_offset,
            event.amplitude_rel,
        );
    }

    // Time cuts never split a tie. Use wire order for model accumulation and
    // spike order for curated assignments, with identical halo and substitution.
    fn visit_events(
        &self,
        segment: u32,
        ticks: &Range<u64>,
        preview: Option<&Alternative>,
        event_at: impl Fn(usize) -> Event,
        mut visit: impl FnMut(Option<usize>, Event),
    ) {
        if ticks.is_empty() {
            return;
        }
        let centers = self.spline().centers(ticks.start, ticks.end);
        let rows = self.active_rows(segment, centers.clone());
        for row in rows {
            let event = event_at(row);
            if preview.is_none_or(|alt| alt.component_id != event.component_id) {
                visit(Some(row), event);
            }
        }
        if let Some(alt) = preview {
            for &event in &alt.events {
                if centers.contains(&event.sample_index) {
                    visit(None, event);
                }
            }
        }
    }

    fn add_model(
        &self,
        out: &mut [f64],
        segment: u32,
        ticks: Range<u64>,
        units: Option<&[u32]>,
        preview: Option<&Alternative>,
    ) {
        self.visit_events(
            segment,
            &ticks,
            preview,
            |row| self.wire_event(row),
            |_, event| {
                if units.is_none_or(|ids| ids.contains(&event.unit_idx)) {
                    self.add_event(out, ticks.start, event);
                }
            },
        );
    }

    fn validate_window(
        &self,
        segment: u32,
        start: u64,
        stop: u64,
        preview: Option<&Alternative>,
    ) -> Result<()> {
        let seg = self.window(segment, start, stop)?;
        if let Some(alt) = preview {
            ensure!(
                alt.replayable,
                "component {} alternative {} is not replayable",
                alt.component_id,
                alt.alt_idx
            );
            ensure!(
                alt.segment_id == segment
                    && (0..self.n_components() as i64).contains(&alt.component_id),
                "alternative outside segment {segment}"
            );
            for event in &alt.events {
                event.validate_active(seg, &self.versions)?;
                ensure!(event.component_id == alt.component_id, "wrong component");
            }
        }
        Ok(())
    }

    fn model(
        &self,
        segment: u32,
        start: u64,
        stop: u64,
        units: Option<&[u32]>,
        preview: Option<&Alternative>,
    ) -> Result<Vec<f64>> {
        self.validate_window(segment, start, stop, preview)?;
        let mut out = vec![0.; (stop - start) as usize * self.n_channels() as usize];
        self.add_model(&mut out, segment, start..stop, units, preview);
        Ok(out)
    }
}

impl GenerativeProvider for JanusBundleProvider {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn segments(&self) -> &[Segment] {
        &self.segments
    }

    fn template_versions(&self) -> &[TemplateVersion] {
        &self.versions
    }

    fn notes(&self) -> &[Note] {
        &self.notes
    }

    fn n_events(&self) -> usize {
        self.overlay.len(self.columns.len())
    }

    fn event(&self, wire_row: usize) -> Option<Event> {
        (wire_row < self.n_events()).then(|| self.wire_event(wire_row))
    }

    fn event_for_spike(&self, spike_row: usize) -> Option<Event> {
        (spike_row < self.n_events()).then(|| self.spike_event(spike_row))
    }

    fn event_rows(&self, segment_id: u32, t_start: u64, t_stop: u64) -> Result<Range<usize>> {
        self.window(segment_id, t_start, t_stop)?;
        Ok(self.active_rows(segment_id, t_start..t_stop))
    }

    fn n_components(&self) -> usize {
        self.components.len()
    }

    fn component(&self, component_id: i64) -> Result<Component> {
        let mut c = self.components.read(component_id)?;
        let seg = self.window(c.segment_id, c.t_start, c.t_stop)?;
        if let Some(alternatives) = self.refit_alternatives(component_id) {
            for event in alternatives.iter().flat_map(|alt| &alt.events) {
                event.validate_active(seg, &self.versions)?;
            }
            alternatives.clone_into(&mut c.alternatives);
        } else {
            for event in c.alternatives.iter().flat_map(|alt| &alt.events) {
                event.validate(seg, &self.versions)?;
            }
        }
        if let Some(&selected) = self.overlay.selected.get(&component_id) {
            c.selected_alternative_idx = selected;
        }
        Ok(c)
    }

    fn has_refit_alternatives(&self, component_id: i64) -> bool {
        self.refit_alternatives(component_id).is_some()
    }

    fn render_template(&self, template_version_idx: u32) -> Result<Vec<f64>> {
        let knots = self.template_coefficients(template_version_idx)?;
        let spline = self.spline();
        let mut out = vec![0.; knots.len()];
        spline.add(&mut out, 0, knots, spline.pre as u64, 0.0, 1.0);
        Ok(out)
    }

    fn reconstruct_window(
        &self,
        segment_id: u32,
        t_start: u64,
        t_stop: u64,
        visible_units: Option<&[u32]>,
    ) -> Result<Vec<f64>> {
        self.model(segment_id, t_start, t_stop, visible_units, None)
    }

    fn preview_window(
        &self,
        segment_id: u32,
        t_start: u64,
        t_stop: u64,
        visible_units: Option<&[u32]>,
        alternative: &Alternative,
    ) -> Result<Vec<f64>> {
        self.model(
            segment_id,
            t_start,
            t_stop,
            visible_units,
            Some(alternative),
        )
    }

    fn visit_footprints(
        &self,
        segment_id: u32,
        ticks: Range<u64>,
        spike_clusters: &[ClusterId],
        visible_clusters: Option<&[ClusterId]>,
        preview: Option<&Alternative>,
        visit: &mut dyn FnMut(Footprint<'_>),
    ) -> Result<()> {
        self.validate_window(segment_id, ticks.start, ticks.end, preview)?;
        ensure!(
            spike_clusters.len() >= self.n_events(),
            "missing spike rows"
        );
        let spline = self.spline();
        let mut scratch = Vec::new();
        let render = |spike_row: Option<usize>, event: Event| {
            let cluster = spike_row.map_or(ClusterId(event.unit_idx), |row| spike_clusters[row]);
            if visible_clusters.is_some_and(|ids| !ids.contains(&cluster)) {
                return;
            }
            let support = spline.support(event.sample_index);
            let start = ticks.start.max(support.start);
            let stop = ticks.end.min(support.end);
            scratch.clear();
            scratch.resize((stop - start) as usize * spline.channels, 0.);
            self.add_event(&mut scratch, start, event);
            visit(Footprint {
                spike_row,
                cluster,
                event,
                t_start: start,
                samples: &scratch,
            });
        };
        self.visit_events(
            segment_id,
            &ticks,
            preview,
            |row| self.spike_event(row),
            render,
        );
        Ok(())
    }

    fn residual_l2(&self, segment_id: u32) -> Result<f64> {
        self.segment(segment_id)?;
        let voltage = self.voltage_samples(segment_id);
        let channels = self.n_channels() as usize;
        // Bound the model scratch to 1 MiB, or a single frame on wider probes.
        let chunk = (131_072 / channels).max(1) * channels;
        let mut model = vec![0.; chunk.min(voltage.len())];
        let mut energy = 0.0_f64;
        let mut start = 0;
        for samples in voltage.chunks(chunk) {
            let stop = start + (samples.len() / channels) as u64;
            let out = &mut model[..samples.len()];
            out.fill(0.);
            self.add_model(out, segment_id, start..stop, None, None);
            for (&v, &m) in samples.iter().zip(out.iter()) {
                energy += (f64::from(v) - m).powi(2);
            }
            start = stop;
        }
        Ok(energy.sqrt())
    }
}
