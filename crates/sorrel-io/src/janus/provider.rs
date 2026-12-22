use super::mapped::{self, Columns, Components};
use super::wire::{read_notes, Manifest, Segment, TemplateVersion};
use super::{GenerativeProvider, JanusBundleProvider};
use crate::{
    ClusterId, DataProvider, HasAmplitudes, HasGeometry, HasSpikeTemplates, PhyLabel, SampleIndex,
    TraceDtype, TraceSamples, TraceSlice,
};
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use serde::de::DeserializeOwned;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Default)]
pub(super) struct Unit {
    first_version: Option<usize>,
    times: Vec<SampleIndex>,
    amplitudes: Vec<f32>,
    templates: Vec<u32>,
}

fn read_json<T: DeserializeOwned>(path: &Path, identity: Option<&mut blake3::Hasher>) -> Result<T> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if let Some(hash) = identity {
        hash.update(blake3::hash(&bytes).as_bytes());
    }
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn recording(
    root: &Path,
    segments: &[Segment],
    channels: u32,
    identity: &mut blake3::Hasher,
) -> Result<Vec<Mmap>> {
    let mut maps = Vec::with_capacity(segments.len());
    let mut start = 0u64;
    for (i, segment) in segments.iter().enumerate() {
        ensure!(
            segment.segment_id as usize == i && segment.start_sample == start,
            "non-contiguous segment {i}"
        );
        start = start
            .checked_add(segment.n_samples)
            .context("Janus sample count overflow")?;
        let map = mapped::map(&root.join(&segment.path))?;
        ensure!(
            segment.n_samples.checked_mul(4 * u64::from(channels)) == Some(map.len() as u64),
            "segment {i}: incorrect float32 voltage length"
        );
        // Paths, including absolute references to external recordings, are not identity.
        // The manifest covers residual norms; sample both ends without paging in a trace.
        identity.update(&segment.n_samples.to_le_bytes());
        let edge = map.len().min(4096);
        identity.update(&map[..edge]);
        identity.update(&map[edge.max(map.len() - edge)..]);
        maps.push(map);
    }
    Ok(maps)
}

fn index_units(
    versions: &[TemplateVersion],
    segments: &[Segment],
    columns: &Columns,
    n_components: usize,
) -> Result<Vec<Unit>> {
    let mut units: Vec<Unit> = Vec::new();
    let mut names = HashSet::new();
    for (i, v) in versions.iter().enumerate() {
        let unit = v.unit_idx as usize;
        ensure!(
            v.template_version_idx as usize == i && unit < versions.len(),
            "invalid template or unit index at version {i}"
        );
        if unit >= units.len() {
            units.resize_with(unit + 1, Unit::default);
        }
        if let Some(first) = units[unit].first_version {
            ensure!(versions[first].unit_id == v.unit_id, "unit_id changed");
        } else {
            ensure!(names.insert(&v.unit_id), "duplicate Janus unit_id");
            units[unit].first_version = Some(i);
        }
    }
    ensure!(names.len() == units.len(), "non-dense Janus unit_idx");

    let mut previous = None;
    for row in 0..columns.len() {
        let e = columns.event(row);
        let segment = segments
            .get(e.segment_id as usize)
            .with_context(|| format!("invalid segment at event row {row}"))?;
        e.validate(segment, versions)?;
        ensure!(
            (-1..n_components as i64).contains(&e.component_id),
            "invalid component_id at event row {row}"
        );
        let key = (e.segment_id, e.sample_index, e.event_id);
        ensure!(previous < Some(key), "unsorted Janus events at row {row}");
        previous = Some(key);
        let unit = &mut units[e.unit_idx as usize];
        unit.times
            .push(SampleIndex(segment.start_sample + e.sample_index));
        unit.amplitudes.push(e.amplitude_rel as f32);
        unit.templates.push(e.template_version_idx);
    }
    Ok(units)
}

impl JanusBundleProvider {
    /// Open an immutable v1 bundle and verify the event and template file digests.
    /// As with the other mmap providers, do not modify mapped files while in use.
    pub fn open(root: &Path) -> Result<Self> {
        ensure!(cfg!(target_endian = "little"), "Janus requires a LE host");
        let mut identity = blake3::Hasher::new();
        identity.update(b"sorrel-provider-identity-v1/janus");
        let manifest: Manifest = read_json(&root.join("manifest.json"), Some(&mut identity))?;
        let segments: Vec<Segment> = read_json(&root.join("segments.json"), None)?;
        manifest.validate(segments.len())?;
        let versions: Vec<TemplateVersion> =
            read_json(&root.join("template_versions.json"), Some(&mut identity))?;
        let voltage = recording(root, &segments, manifest.n_channels, &mut identity)?;
        let shape = [
            versions.len(),
            manifest.template_window.n_samples,
            manifest.n_channels as usize,
        ];
        let coefficients = mapped::templates(root, shape, &manifest.invariants.templates_sha256)?;
        let columns = Columns::open(root, &manifest.invariants.events_sha256)?;
        let components = Components::open(root)?;
        let units = index_units(&versions, &segments, &columns, components.len())?;
        let wire_by_spike = columns.spike_order();
        let positions = manifest
            .channel_positions_um
            .iter()
            .map(|&[x, y, _]| [x as f32, y as f32])
            .collect();
        let mut groups = HashMap::new();
        let shanks = manifest
            .channel_groups
            .iter()
            .map(|name| {
                let next = groups.len() as u32;
                *groups.entry(name).or_insert(next)
            })
            .collect();
        Ok(Self {
            manifest,
            segments,
            voltage,
            versions,
            coefficients,
            columns,
            wire_by_spike,
            overlay: Default::default(),
            components,
            notes: read_notes(root)?,
            units,
            positions,
            shanks,
            identity: identity.finalize(),
        })
    }

    pub(super) fn voltage_samples(&self, segment: u32) -> &[f32] {
        bytemuck::cast_slice(&self.voltage[segment as usize])
    }

    fn samples(&self, start: u64, len: u32) -> TraceSamples<'_> {
        let stop = start.saturating_add(u64::from(len)).min(self.n_samples().0);
        if start >= stop {
            return TraceSamples::F32(&[]);
        }
        let first = self
            .segments
            .partition_point(|s| s.start_sample + s.n_samples <= start);
        let channels = self.n_channels() as usize;
        let part = |s: &Segment| {
            let lo = start.saturating_sub(s.start_sample) as usize;
            let hi = (stop - s.start_sample).min(s.n_samples) as usize;
            &self.voltage_samples(s.segment_id)[lo * channels..hi * channels]
        };
        let segment = &self.segments[first];
        if stop <= segment.start_sample + segment.n_samples {
            return TraceSamples::F32(part(segment));
        }
        let mut data = Vec::with_capacity((stop - start) as usize * channels);
        for s in &self.segments[first..] {
            if s.start_sample >= stop {
                break;
            }
            data.extend_from_slice(part(s));
        }
        TraceSamples::OwnedF32(data)
    }
}

impl DataProvider for JanusBundleProvider {
    type Label = PhyLabel;

    fn generative(&self) -> Option<&dyn GenerativeProvider> {
        Some(self)
    }

    fn janus_mut(&mut self) -> Option<&mut JanusBundleProvider> {
        Some(self)
    }

    fn sample_rate(&self) -> f32 {
        self.manifest.sampling_rate_hz as f32
    }

    fn exact_sample_rate(&self) -> Result<f64> {
        Ok(self.manifest.sampling_rate_hz)
    }

    fn n_channels(&self) -> u32 {
        self.manifest.n_channels
    }

    fn n_samples(&self) -> SampleIndex {
        let last = self.segments.last();
        SampleIndex(last.map_or(0, |s| s.start_sample + s.n_samples))
    }

    fn n_clusters(&self) -> u32 {
        self.units.len() as u32
    }

    fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.units.get(cluster.idx()).map_or(&[], |u| &u.times)
    }

    fn trace(&self, start: SampleIndex, len: u32) -> TraceSlice<'_> {
        TraceSlice {
            start,
            n_channels: self.n_channels(),
            samples: self.samples(start.0, len),
        }
    }

    fn initial_labels(&self) -> Vec<Self::Label> {
        vec![PhyLabel::Unsorted; self.units.len()]
    }

    fn sorter(&self) -> Option<String> {
        Some("janus".into())
    }

    fn unit_id_json(&self, cluster: ClusterId) -> serde_json::Value {
        match self.units.get(cluster.idx()).and_then(|u| u.first_version) {
            Some(i) => self.versions[i].unit_id.as_str().into(),
            None => self.unit_id(cluster).into(),
        }
    }

    fn identity_bytes(&self) -> Vec<u8> {
        self.identity.as_bytes().to_vec()
    }

    fn amplitude_full_scale(&self) -> f32 {
        TraceDtype::F32.nominal_full_scale()
    }
}

impl HasGeometry for JanusBundleProvider {
    fn channel_positions(&self) -> &[[f32; 2]] {
        &self.positions
    }

    fn channel_shanks(&self) -> &[u32] {
        &self.shanks
    }
}

impl HasAmplitudes for JanusBundleProvider {
    fn spike_amplitudes(&self, cluster: ClusterId) -> &[f32] {
        self.units.get(cluster.idx()).map_or(&[], |u| &u.amplitudes)
    }
}

impl HasSpikeTemplates for JanusBundleProvider {
    fn spike_templates(&self, cluster: ClusterId) -> &[u32] {
        self.units.get(cluster.idx()).map_or(&[], |u| &u.templates)
    }
}
