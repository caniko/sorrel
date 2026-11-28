//! Deterministic, units-only datasets for curation examples and tests.

use crate::session::ApplyPhyLabel;
use crate::PhyLabelOp;
use sorrel_io::provider::appended_unit_id;
use sorrel_io::{
    ClusterId, DataProvider, HasAmplitudes, HasGeometry, HasSpikeTemplates, HasTemplateWaveforms,
    PhyLabel, SampleIndex, SessionSpan, SpanSource, TraceSamples, TraceSlice,
};

const SAMPLE_RATE: u64 = 30_000;

/// A synthetic sort with no raw recording or backing files.
#[derive(Clone, Debug)]
pub struct InMemoryProvider {
    spikes: Vec<Vec<SampleIndex>>,
    amplitudes: Vec<Vec<f32>>,
    end: SampleIndex,
    unit_ids: Vec<u32>,
    positions: Vec<[f32; 2]>,
    spike_templates: Vec<Vec<u32>>,
    waveforms: Vec<f32>,
    waveform_samples: usize,
}

impl InMemoryProvider {
    fn units_only(end: u64, spikes: Vec<Vec<SampleIndex>>, amplitudes: Vec<Vec<f32>>) -> Self {
        Self {
            unit_ids: (0..spikes.len() as u32).collect(),
            spikes,
            amplitudes,
            end: SampleIndex(end),
            positions: vec![[0.0, 0.0]],
            spike_templates: Vec::new(),
            waveforms: Vec::new(),
            waveform_samples: 0,
        }
    }

    /// The sorter's original unit IDs, in dense [`ClusterId`] order.
    pub fn unit_ids(&self) -> &[u32] {
        &self.unit_ids
    }
}

impl DataProvider for InMemoryProvider {
    type Label = PhyLabel;

    fn sample_rate(&self) -> f32 {
        SAMPLE_RATE as f32
    }

    fn n_channels(&self) -> u32 {
        self.positions.len() as u32
    }

    fn n_samples(&self) -> SampleIndex {
        SampleIndex(0)
    }

    fn session_span(&self) -> SessionSpan {
        SessionSpan::contiguous(SampleIndex(0), self.end, SpanSource::Declared("synthetic"))
    }

    fn n_clusters(&self) -> u32 {
        self.spikes.len() as u32
    }

    fn spike_times(&self, cluster: ClusterId) -> &[SampleIndex] {
        self.spikes.get(cluster.idx()).map_or(&[], Vec::as_slice)
    }

    fn trace(&self, start: SampleIndex, _: u32) -> TraceSlice<'_> {
        TraceSlice {
            start,
            n_channels: self.n_channels(),
            samples: TraceSamples::I16(&[]),
        }
    }

    fn initial_labels(&self) -> Vec<PhyLabel> {
        vec![PhyLabel::Unsorted; self.spikes.len()]
    }

    fn unit_id(&self, cluster: ClusterId) -> u32 {
        self.unit_ids
            .get(cluster.idx())
            .copied()
            .unwrap_or_else(|| appended_unit_id(&self.unit_ids, cluster))
    }

    fn sorter(&self) -> Option<String> {
        Some("synthetic".into())
    }
}

impl ApplyPhyLabel for InMemoryProvider {
    fn label_from_op(op: PhyLabelOp) -> PhyLabel {
        match op {
            PhyLabelOp::SetUnsorted => PhyLabel::Unsorted,
            PhyLabelOp::SetGood => PhyLabel::Good,
            PhyLabelOp::SetMua => PhyLabel::Mua,
            PhyLabelOp::SetNoise => PhyLabel::Noise,
        }
    }
}

impl HasGeometry for InMemoryProvider {
    fn channel_positions(&self) -> &[[f32; 2]] {
        &self.positions
    }
}

impl HasAmplitudes for InMemoryProvider {
    fn spike_amplitudes(&self, cluster: ClusterId) -> &[f32] {
        self.amplitudes
            .get(cluster.idx())
            .map_or(&[], Vec::as_slice)
    }
}

impl HasSpikeTemplates for InMemoryProvider {
    fn spike_templates(&self, cluster: ClusterId) -> &[u32] {
        self.spike_templates
            .get(cluster.idx())
            .map_or(&[], Vec::as_slice)
    }
}

impl HasTemplateWaveforms for InMemoryProvider {
    fn template_waveforms(&self) -> &[f32] {
        &self.waveforms
    }

    fn template_shape(&self) -> (usize, usize, usize) {
        if self.waveform_samples == 0 {
            (0, 0, 0)
        } else {
            let nc = self.positions.len();
            (
                self.waveforms.len() / (self.waveform_samples * nc),
                self.waveform_samples,
                nc,
            )
        }
    }

    fn similar_templates(&self) -> &[f32] {
        &[]
    }
}

fn uniform(seed: &mut u32) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    f64::from(*seed) / f64::from(u32::MAX)
}

fn gaussian(seed: &mut u32) -> f32 {
    let u1 = uniform(seed).clamp(1e-9, 1.0);
    let u2 = uniform(seed).clamp(1e-9, 1.0);
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Classic 30-second ground truth: an over-split neuron (0, 1), an
/// amplitude-bimodal overmerge (2), and an isolated control (3).
pub fn build_ground_truth() -> InMemoryProvider {
    let end = SAMPLE_RATE * 30;
    let mut seed = 0xCAFE_BABE;
    let mut spikes = vec![Vec::new(); 4];
    let mut amplitudes = vec![Vec::new(); 4];

    // Alternate the emitted spikes of one ~30 Hz neuron with a 2 ms refractory period.
    let mut t = 0u64;
    let mut last = 0;
    let mut fragment = 0;
    loop {
        let dt = (-uniform(&mut seed).clamp(1e-9, 1.0).ln() / 0.001) as u64;
        t += dt.max(1);
        if t >= end {
            break;
        }
        if t >= last + 60 {
            last = t;
            spikes[fragment].push(SampleIndex(t));
            amplitudes[fragment].push(5.0 + 0.3 * gaussian(&mut seed));
            fragment ^= 1;
        }
    }

    // Alternating amplitude populations and a well-behaved isolated unit.
    for (i, t) in (50..end).step_by(300).enumerate() {
        spikes[2].push(SampleIndex(t));
        amplitudes[2].push([3.0, 8.0][i % 2] + 0.4 * gaussian(&mut seed));
    }
    for t in (200..end).step_by(1000) {
        spikes[3].push(SampleIndex(t));
        amplitudes[3].push(6.0 + 0.3 * gaussian(&mut seed));
    }
    InMemoryProvider::units_only(end, spikes, amplitudes)
}

/// The classic ground truth plus a bursting cell (4) whose amplitude falls
/// with the preceding ISI, producing a false-positive bimodality signal.
pub fn build_ground_truth_with_burst() -> InMemoryProvider {
    let mut provider = build_ground_truth();
    let mut seed = 0x0BAD_F00D;
    let (mut times, mut amplitudes) = (Vec::new(), Vec::new());
    let mut t = 0u64;
    let mut last = None;
    while t < 850_000 {
        t += 3_000 + (uniform(&mut seed) * 3_000.0) as u64;
        for k in 0..4 {
            if k > 0 {
                t += 75 + (uniform(&mut seed) * 45.0) as u64;
            }
            let amplitude = last.map_or(8.0, |prev| {
                let isi_ms = (t - prev) as f64 / 30.0;
                (2.9 + isi_ms.ln() + 0.15 * f64::from(gaussian(&mut seed))) as f32
            });
            times.push(SampleIndex(t));
            amplitudes.push(amplitude);
            last = Some(t);
        }
    }
    provider.unit_ids.push(4);
    provider.spikes.push(times);
    provider.amplitudes.push(amplitudes);
    provider
}

fn renewal_train(seed: &mut u32, hz: f64, end: u64) -> impl Iterator<Item = SampleIndex> + '_ {
    let mut t = 0;
    std::iter::from_fn(move || {
        let dt = -uniform(seed).max(1e-9).ln() * SAMPLE_RATE as f64 / hz;
        t += 60 + dt as u64;
        (t < end).then_some(SampleIndex(t))
    })
}

/// A 60-second, eight-channel curation demo. Unit IDs 14 and 19 are
/// fragments of one neuron, 27 is an independent decoy, and 31 is
/// an amplitude-bimodal overmerge.
pub fn build_demo_sandbox() -> InMemoryProvider {
    let end = SAMPLE_RATE * 60;
    let mut spikes = vec![Vec::new(); 4];
    for (i, t) in renewal_train(&mut 0xCC14_1914, 40.0, end).enumerate() {
        spikes[i % 2].push(t);
    }
    spikes[2] = renewal_train(&mut 0xCC27_2727, 80.0, end).collect();
    spikes[3] = renewal_train(&mut 0xCC31_3131, 34.0, end).collect();
    let mut seed = 0xA14A_1931;
    let amplitudes = spikes
        .iter()
        .enumerate()
        .map(|(c, times)| {
            (0..times.len())
                .map(|i| {
                    let mean = [6.0, 5.8, 7.0, [3.2, 8.4][i % 2]][c];
                    mean + 0.35 * gaussian(&mut seed)
                })
                .collect()
        })
        .collect();
    let mut p = InMemoryProvider::units_only(end, spikes, amplitudes);
    p.unit_ids = vec![14, 19, 27, 31];
    p.positions = (0..8)
        .map(|i| [16.0 * (i % 2) as f32, 20.0 * i as f32])
        .collect();
    p.spike_templates = p
        .spikes
        .iter()
        .enumerate()
        .map(|(c, times)| vec![c as u32; times.len()])
        .collect();
    p.waveform_samples = 60;
    let bell = |x: f32| (-0.5 * x * x).exp();
    // Biphasic pulses with channel-dependent energy and propagation delays.
    for (peak, trough, width, rebound, gain) in [
        (1.0, 22.0, 2.8, 8.0, 1.0),
        (1.1, 22.4, 2.9, 8.2, 0.96),
        (6.0, 28.0, 4.2, 11.0, 1.12),
        (3.7, 24.0, 3.4, 7.0, 0.82),
    ] {
        for s in 0..p.waveform_samples {
            for c in 0..p.positions.len() {
                let d = (c as f32 - peak).abs();
                let t = s as f32 - trough - 0.55 * d;
                let temporal = -bell(t / width) + 0.42 * bell((t - rebound) / (1.3 * width));
                p.waveforms.push(gain * bell(d / 1.15) * temporal);
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{preview_merge, probe::compare_templates, Session};
    use sorrel_compute::cross_correlogram;

    #[test]
    fn sandbox_has_one_good_merge_and_one_distinct_decoy() {
        let mut s = Session::in_memory(build_demo_sandbox());
        s.seed_amplitudes();
        s.seed_templates();
        s.seed_template_waveforms();
        let [a, b, decoy] = [ClusterId(0), ClusterId(1), ClusterId(2)];
        assert_eq!(s.provider.unit_ids(), [14, 19, 27, 31]);
        let compare = |other| {
            let (_, ns, nc) = s.template_shape();
            compare_templates(
                s.template_waveform(s.primary_template(a).unwrap()).unwrap(),
                s.template_waveform(s.primary_template(other).unwrap())
                    .unwrap(),
                ns,
                nc,
                Some(s.provider.channel_positions()),
                s.provider.sample_rate(),
            )
            .unwrap()
        };
        assert!(compare(b).cosine >= 0.90);
        let distinct = compare(decoy);
        assert!(distinct.cosine < 0.55);
        assert!(distinct.dist_um.unwrap() > 60.0);
        let ranks = s.similar_clusters(a, &[]);
        assert_eq!(ranks[0].0, b);
        assert!(ranks.iter().any(|&(c, score)| c == decoy && score < 0.55));

        let ccg = |other| cross_correlogram(s.spike_times(a), s.spike_times(other), 750, 100);
        let same = ccg(b);
        let unrelated = ccg(decoy);
        let center = |h: &[u32]| h[47..53].iter().sum::<u32>();
        let flank = |h: &[u32]| h[20..80].iter().sum::<u32>() - center(h);
        assert_eq!(center(&same), 0);
        assert!(flank(&same) > 0);
        assert!(center(&unrelated) * 90 >= flank(&unrelated) * 7);

        let fraction = |source| {
            let post = preview_merge(&s, &[source], a).post;
            post.raw_isi_violations as f32 / post.n_spikes as f32
        };
        assert!(fraction(b) < 0.005);
        assert!(fraction(decoy) > 0.03);
    }
}
