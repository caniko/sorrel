//! Recording-wide evidence from the generative model, independent of cluster filters.

use anyhow::{ensure, Context, Result};
use serde::Serialize;
use sorrel_io::janus::{Event, Segment};
use sorrel_io::{DataProvider, GenerativeProvider, SampleIndex, TraceSamples};
use std::collections::{BTreeMap, HashMap, VecDeque};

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

/// One review target, not a proposed edit. Times and half-open windows are
/// local to `segment_id`. The wire format is `{kind, score, segment_id, evidence}`.
#[derive(Debug, Serialize)]
pub struct GenerativeSuggestion {
    pub score: f64,
    pub segment_id: u32,
    #[serde(flatten)]
    pub evidence: GenerativeEvidence,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", content = "evidence", rename_all = "snake_case")]
pub enum GenerativeEvidence {
    TruncatedComponent {
        component_id: i64,
        t_start: u64,
        t_stop: u64,
        unexplained_residual_energy: f64,
    },
    AmbiguousComponent {
        component_id: i64,
        t_start: u64,
        t_stop: u64,
        ambiguity_margin: f64,
    },
    /// Two active units within ±0.3 ms on distinct peak-channel groups.
    /// Variances are in µV². `additional_variance_reduction` is (one − two)
    /// / (neither − one): at most 5% more gain than the best singleton.
    /// Arrays are in wire order, not ranked by fit.
    CrossGroupDuplicate {
        event_ids: [i64; 2],
        unit_indices: [u32; 2],
        template_version_indices: [u32; 2],
        peak_channels: [usize; 2],
        channel_groups: [String; 2],
        separation_ms: f64,
        max_separation_ms: f64,
        t_start: u64,
        t_stop: u64,
        best_single_event_id: i64,
        neither_variance: f64,
        one_unit_variance: f64,
        two_unit_variance: f64,
        additional_variance_reduction: f64,
        max_additional_variance_reduction: f64,
    },
    /// Two active versions of one unit in this segment. Require aligned
    /// cosine ≥0.90, no cross-pairs inside the fixed refractory period and
    /// at least one pair in the adjoining four refractory widths.
    SubTemplateSplit {
        unit_idx: u32,
        template_version_indices: [u32; 2],
        cosine: f64,
        min_cosine: f64,
        lag_samples: isize,
        refractory_ms: f64,
        shoulder_stop_ms: f64,
        refractory_pairs: u64,
        shoulder_pairs: u64,
    },
}

const COINCIDENCE_MS: f64 = 0.3;
const MAX_ADDITIONAL_REDUCTION: f64 = 0.05;
const MIN_COSINE: f64 = 0.90;
const SHOULDER_WIDTHS: f64 = 4.0;

fn component_suggestions(model: &dyn GenerativeProvider) -> Result<Vec<GenerativeSuggestion>> {
    let mut out = Vec::new();
    for id in 0..model.n_components() {
        let c = model
            .component(id as i64)
            .with_context(|| format!("reading Janus component {id}"))?;
        let (score, evidence) = match c.status.as_str() {
            "truncated" => {
                let energy = c.unexplained_residual_energy;
                ensure!(
                    energy.is_finite() && energy >= 0.0,
                    "invalid unexplained_residual_energy for Janus component {id}"
                );
                if energy == 0.0 {
                    continue;
                }
                (
                    energy / (1.0 + energy),
                    GenerativeEvidence::TruncatedComponent {
                        component_id: c.component_id,
                        t_start: c.t_start,
                        t_stop: c.t_stop,
                        unexplained_residual_energy: energy,
                    },
                )
            }
            "ambiguous" => {
                let Some(margin) = c.ambiguity_margin else {
                    continue;
                };
                ensure!(
                    margin.is_finite() && margin >= 0.0,
                    "invalid ambiguity_margin for Janus component {id}"
                );
                (
                    1.0 / (1.0 + margin),
                    GenerativeEvidence::AmbiguousComponent {
                        component_id: c.component_id,
                        t_start: c.t_start,
                        t_stop: c.t_stop,
                        ambiguity_margin: margin,
                    },
                )
            }
            _ => continue,
        };
        out.push(GenerativeSuggestion {
            score,
            segment_id: c.segment_id,
            evidence,
        });
    }
    Ok(out)
}

/// Rank active Janus evidence on [0, 1]; other providers have no such targets.
/// Producer statuses gate component review. Use soft priorities E/(1+E) for
/// positive truncated energy and 1/(1+margin) for measured ambiguity, not a
/// recording-independent cutoff on the producer's loss scale. A null margin
/// is not a tie. Pair scores measure explained variance or CCG-supported cosine.
///
/// Equal scores keep discovery order: component ID, then segments in wire
/// order, within each segment coincidences by later then earlier wire row,
/// then splits by unit and version IDs.
pub fn suggest<P: DataProvider>(session: &crate::Session<P>) -> Result<Vec<GenerativeSuggestion>> {
    let Some(model) = session.provider.generative() else {
        return Ok(Vec::new());
    };
    let mut out = component_suggestions(model)?;
    if model.template_versions().len() >= 2 {
        event_suggestions(session, model, &mut out)?;
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(out)
}

fn event_suggestions<P: DataProvider>(
    session: &crate::Session<P>,
    model: &dyn GenerativeProvider,
    out: &mut Vec<GenerativeSuggestion>,
) -> Result<()> {
    let groups = &model.manifest().channel_groups;
    let multi_group = groups.windows(2).any(|pair| pair[0] != pair[1]);
    let ticks_per_ms = model.manifest().sampling_rate_hz / 1000.0;
    let refractory_ms = f64::from(session.refractory().fixed_ms);
    let shoulder_stop_ms = refractory_ms * (1.0 + SHOULDER_WIDTHS);
    // Wire order uses integer ticks, not the fractional offsets. Keep an
    // extra tick on each side, then compare the actual fitted separation.
    let horizon =
        ((shoulder_stop_ms.max(COINCIDENCE_MS) * ticks_per_ms).ceil() as u64).saturating_add(2);
    let mut peaks = HashMap::new();
    let mut scratch = Vec::new();
    for segment in model.segments() {
        let mut recent = VecDeque::<Event>::new();
        let mut ccgs = BTreeMap::<(u32, [u32; 2]), Ccg>::new();
        for row in model.event_rows(segment.segment_id, 0, segment.n_samples)? {
            let b = model.event(row).context("missing Janus event")?;
            while recent
                .front()
                .is_some_and(|a| b.sample_index - a.sample_index > horizon)
            {
                recent.pop_front();
            }
            for &a in &recent {
                if a.template_version_idx == b.template_version_idx {
                    continue;
                }
                let dt = (b.sample_index - a.sample_index) as f64
                    + (b.fractional_offset - a.fractional_offset);
                let separation_ms = dt.abs() / ticks_per_ms;
                if a.unit_idx == b.unit_idx {
                    if separation_ms <= shoulder_stop_ms {
                        let mut versions = [a.template_version_idx, b.template_version_idx];
                        versions.sort_unstable();
                        let ccg = ccgs.entry((a.unit_idx, versions)).or_default();
                        if separation_ms < refractory_ms {
                            ccg.center += 1;
                        } else {
                            ccg.shoulder += 1;
                        }
                    }
                } else if multi_group && separation_ms <= COINCIDENCE_MS {
                    let Some(pa) = peak(model, a.template_version_idx, &mut peaks)? else {
                        continue;
                    };
                    let Some(pb) = peak(model, b.template_version_idx, &mut peaks)? else {
                        continue;
                    };
                    if groups[pa] == groups[pb] {
                        continue;
                    }
                    if let Some(candidate) = duplicate(
                        session,
                        model,
                        segment,
                        [a, b],
                        [pa, pb],
                        separation_ms,
                        &mut scratch,
                    )? {
                        out.push(candidate);
                    }
                }
            }
            recent.push_back(b);
        }

        for ((unit_idx, versions), ccg) in ccgs {
            // A completely empty CCG cannot establish a refractory dip.
            if ccg.center != 0 || ccg.shoulder == 0 {
                continue;
            }
            if let Some((cosine, lag_samples)) = aligned_match(
                &model.render_template(versions[0])?,
                &model.render_template(versions[1])?,
                model.manifest().n_channels as usize,
            ) {
                // Shrink the cosine when the shoulder predicts few central
                // pairs under a flat CCG: expected / (1 + expected).
                let support = ccg.shoulder as f64 / SHOULDER_WIDTHS;
                out.push(GenerativeSuggestion {
                    score: cosine * support / (1.0 + support),
                    segment_id: segment.segment_id,
                    evidence: GenerativeEvidence::SubTemplateSplit {
                        unit_idx,
                        template_version_indices: versions,
                        cosine,
                        min_cosine: MIN_COSINE,
                        lag_samples,
                        refractory_ms,
                        shoulder_stop_ms,
                        refractory_pairs: ccg.center,
                        shoulder_pairs: ccg.shoulder,
                    },
                });
            }
        }
    }
    Ok(())
}

/// Folded cross-correlogram: |Δt| below the fixed refractory period vs
/// the next four equal widths. Each unordered event pair votes exactly once.
#[derive(Default)]
struct Ccg {
    center: u64,
    shoulder: u64,
}

/// Shift whole frames, not individual channels. Zero padding keeps the full
/// norms at every lag: a one-sample overlap cannot fake a perfect cosine.
/// Positive lag means the second version peaks later. Prefer small lags on ties.
fn aligned_match(a: &[f64], b: &[f64], channels: usize) -> Option<(f64, isize)> {
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let norm = dot(a, a).sqrt() * dot(b, b).sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let mut best = (dot(a, b), 0);
    for lag in 1..a.len() / channels {
        let offset = lag * channels;
        let later = dot(a, &b[offset..]);
        let earlier = dot(&a[offset..], b);
        if later > best.0 {
            best = (later, lag as isize);
        }
        if earlier > best.0 {
            best = (earlier, -(lag as isize));
        }
    }
    let cosine = (best.0 / norm).clamp(-1.0, 1.0);
    (cosine >= MIN_COSINE).then_some((cosine, best.1))
}

/// Largest peak-to-peak channel of this version, lowest index on ties.
/// Do not use the unit's primary template: its versions can span groups.
fn peak(
    model: &dyn GenerativeProvider,
    version: u32,
    cache: &mut HashMap<u32, Option<usize>>,
) -> Result<Option<usize>> {
    if let Some(&cached) = cache.get(&version) {
        return Ok(cached);
    }
    let waveform = model.render_template(version)?;
    let channels = model.manifest().n_channels as usize;
    let mut peak = None;
    let mut largest = 0.0;
    for channel in 0..channels {
        let (lo, hi) = waveform[channel..]
            .iter()
            .step_by(channels)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        if hi - lo > largest {
            largest = hi - lo;
            peak = Some(channel);
        }
    }
    cache.insert(version, peak);
    Ok(peak)
}

/// Hold every other fitted contribution fixed, even other spikes of these
/// two units. Compare neither, each singleton and both at fitted amplitudes
/// over the same clipped union of cubic spline supports (two extra knots).
fn duplicate<P: DataProvider>(
    session: &crate::Session<P>,
    model: &dyn GenerativeProvider,
    segment: &Segment,
    [a, b]: [Event; 2],
    peaks: [usize; 2],
    separation_ms: f64,
    scratch: &mut Vec<[f64; 3]>,
) -> Result<Option<GenerativeSuggestion>> {
    let window = model.template_window();
    let t_start = a.sample_index.saturating_sub(window.pre_samples as u64 + 2);
    let t_stop = (b.sample_index + window.post_samples as u64 + 2).min(segment.n_samples);
    let start = SampleIndex(segment.start_sample + t_start);
    let len = u32::try_from(t_stop - t_start)?;
    let trace = session.provider.read_trace(start, len)?;
    let TraceSamples::F32(voltage) = trace.samples.borrow() else {
        anyhow::bail!("expected Janus float32 spike-band voltage");
    };
    let channels = model.manifest().n_channels as usize;
    ensure!(
        trace.start == start && voltage.len() == len as usize * channels,
        "incomplete Janus spike-band window"
    );
    scratch.clear();
    scratch.extend(voltage.iter().map(|&v| [f64::from(v), 0.0, 0.0]));
    let mut present = [false; 2];
    model.visit_footprints(
        segment.segment_id,
        t_start..t_stop,
        session.spike_clusters_global(),
        None,
        None,
        &mut |fp| {
            let slot = if fp.event.event_id == a.event_id {
                1
            } else if fp.event.event_id == b.event_id {
                2
            } else {
                0
            };
            if slot != 0 {
                present[slot - 1] = fp.samples.iter().any(|&v| v != 0.0);
            }
            let offset = (fp.t_start - t_start) as usize * channels;
            for (row, value) in scratch[offset..].iter_mut().zip(fp.samples) {
                row[slot] -= value;
            }
        },
    )?;
    if !present[0] || !present[1] {
        return Ok(None);
    }
    let [neither, only_a, only_b, both] = variances(scratch);
    let (one, best_single_event_id) = if only_a <= only_b {
        (only_a, a.event_id)
    } else {
        (only_b, b.event_id)
    };
    // A single event must actually explain signal. Allow the second to
    // improve variance by at most 5% of the best single's gain, not 5% of
    // total probe noise. Negative means the second event worsens the fit.
    let gain = neither - one;
    if gain <= 0.0 || !gain.is_finite() {
        return Ok(None);
    }
    let additional = (one - both) / gain;
    if !additional.is_finite() || additional > MAX_ADDITIONAL_REDUCTION {
        return Ok(None);
    }
    let groups = &model.manifest().channel_groups;
    Ok(Some(GenerativeSuggestion {
        score: (gain / neither) * (1.0 - additional.max(0.0)),
        segment_id: segment.segment_id,
        evidence: GenerativeEvidence::CrossGroupDuplicate {
            event_ids: [a.event_id, b.event_id],
            unit_indices: [a.unit_idx, b.unit_idx],
            template_version_indices: [a.template_version_idx, b.template_version_idx],
            peak_channels: peaks,
            channel_groups: peaks.map(|p| groups[p].clone()),
            separation_ms,
            max_separation_ms: COINCIDENCE_MS,
            t_start,
            t_stop,
            best_single_event_id,
            neither_variance: neither,
            one_unit_variance: one,
            two_unit_variance: both,
            additional_variance_reduction: additional,
            max_additional_variance_reduction: MAX_ADDITIONAL_REDUCTION,
        },
    }))
}

/// Population variances in µV², centered separately for each hypothesis.
fn variances(samples: &[[f64; 3]]) -> [f64; 4] {
    let mut mean = [0.0; 4];
    let mut m2 = [0.0; 4];
    for (i, &[v, a, b]) in samples.iter().enumerate() {
        let weight = 1.0 / (i + 1) as f64;
        for (j, x) in [v, v + a, v + b, v + a + b].into_iter().enumerate() {
            let delta = x - mean[j];
            mean[j] += weight * delta;
            m2[j] += delta * (x - mean[j]);
        }
    }
    m2.map(|sum| sum / samples.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_waveform::janus_session;
    use serde_json::{json, Value};
    use std::fs;

    type Session = crate::Session<sorrel_io::JanusBundleProvider>;

    fn ranked(session: &Session) -> Vec<Value> {
        let rows = suggest(session).unwrap();
        assert!(rows.iter().all(|r| r.score.is_finite()));
        assert!(rows.windows(2).all(|p| p[0].score >= p[1].score));
        rows.into_iter().map(|r| json!(r)).collect()
    }

    #[test]
    fn ranks_real_components_not_flags_or_all_residual_windows() {
        let (_dir, session) = janus_session();
        let rows = ranked(&session);
        // The largest residual belongs to an abstention. Both fitted events
        // improve the variance at 1024, despite the cross-group flag on 101.
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["kind"], "ambiguous_component");
        assert_eq!(rows[0]["evidence"]["component_id"], 0);
        assert_eq!(rows[0]["evidence"]["ambiguity_margin"], 0.125);
        assert_eq!(rows[1]["kind"], "truncated_component");
        assert_eq!(rows[1]["segment_id"], 1);
        assert_eq!(rows[1]["evidence"]["component_id"], 2);
        assert_eq!(rows[2]["evidence"]["component_id"], 1);
        assert!(rows[1]["score"].as_f64() > rows[2]["score"].as_f64());
    }

    #[test]
    fn low_margins_first_then_component_id_and_null_is_unavailable() {
        let (dir, _) = janus_session();
        // Same byte lengths preserve the producer's JSONL offsets.
        let path = dir.path().join("components.jsonl");
        let text = fs::read_to_string(&path)
            .unwrap()
            .replacen(
                r#""truncated","ambiguity_margin":null"#,
                r#""ambiguous","ambiguity_margin":0.25"#,
                1,
            )
            .replace("truncated", "ambiguous")
            .replace(
                r#""abstained","ambiguity_margin":null"#,
                r#""ambiguous","ambiguity_margin":0.25"#,
            );
        fs::write(path, text).unwrap();
        let mut session = crate::open_janus(dir.path()).unwrap();
        crate::seed_janus(&mut session).unwrap();
        let rows = ranked(&session);
        let ids: Vec<_> = rows
            .iter()
            .map(|r| r["evidence"]["component_id"].as_i64().unwrap())
            .collect();
        assert_eq!(ids, [0, 1, 3]);
        assert!(rows[0]["score"].as_f64() > rows[1]["score"].as_f64());
        assert_eq!(rows[1]["score"], rows[2]["score"]);
    }

    #[test]
    fn duplicates_keep_same_unit_neighbors_and_use_fractional_times() {
        let (_dir, mut session) = janus_session();
        let p = &mut session.provider;
        let mut neighbor = p.event(0).unwrap();
        neighbor.unit_idx = 77;
        let mut a = p.event(1).unwrap();
        a.unit_idx = 43;
        let b = Event {
            event_id: -9_007_199_254_740_993,
            sample_index: 1030,
            fractional_offset: -0.25,
            amplitude_rel: 0.25,
            flags: 0,
            ..neighbor
        };
        // Keep the active event count fixed for the session's spike index.
        let keep = p.event(3).unwrap();
        p.replace_component(1, &[keep], None).unwrap();
        p.replace_component(0, &[neighbor, a, b], None).unwrap();
        let rows = ranked(&session);
        assert_eq!(rows[0]["kind"], "cross_group_duplicate");
        let e = &rows[0]["evidence"];
        assert_eq!(e["event_ids"], json!([102, b.event_id]));
        assert_eq!(e["unit_indices"], json!([43, 77]));
        assert_eq!(e["channel_groups"], json!(["left", "right"]));
        assert_eq!(e["best_single_event_id"], 102);
        assert_eq!(e["separation_ms"], 0.3);
        assert_eq!(e["t_start"], 1020);
        assert_eq!(e["t_stop"], 1035);
        // Independent population variances of the 45 voltage residuals,
        // including both tails and event 101 of the purported duplicate unit.
        assert!((e["one_unit_variance"].as_f64().unwrap() - 0.0916386055652).abs() < 1e-10);
        assert!((e["two_unit_variance"].as_f64().unwrap() - 7.446985285253).abs() < 1e-10);

        for excluded in [
            Event {
                fractional_offset: -0.125,
                ..b
            }, // 6.125 ticks
            Event {
                template_version_idx: 2,
                ..b
            }, // same channel group as a
            Event {
                amplitude_rel: 0.0,
                ..b
            },
        ] {
            session
                .provider
                .replace_component(0, &[neighbor, a, excluded], None)
                .unwrap();
            assert!(ranked(&session)
                .iter()
                .all(|r| r["kind"] != "cross_group_duplicate"));
        }
    }

    #[test]
    fn second_event_must_add_at_most_five_percent_of_single_gain() {
        let (_dir, mut session) = janus_session();
        let mut b = session.provider.event(0).unwrap();
        let a = session.provider.event(1).unwrap();
        // Same two groups and same timing; varying only the active fit
        // crosses the incremental variance gate from ~6.2% to ~3.8%.
        b.amplitude_rel = 1.46;
        session
            .provider
            .replace_component(0, &[a, b], None)
            .unwrap();
        assert!(ranked(&session)
            .iter()
            .all(|r| r["kind"] != "cross_group_duplicate"));
        b.amplitude_rel = 1.48;
        session
            .provider
            .replace_component(0, &[a, b], None)
            .unwrap();
        let rows = ranked(&session);
        let dup = rows
            .iter()
            .find(|r| r["kind"] == "cross_group_duplicate")
            .unwrap();
        let extra = dup["evidence"]["additional_variance_reduction"]
            .as_f64()
            .unwrap();
        assert!((0.037..0.039).contains(&extra));
    }

    #[test]
    fn duplicate_at_second_segment_start_uses_local_halo_and_global_voltage() {
        let (_dir, mut session) = janus_session();
        let p = &mut session.provider;
        let first = p.event(5).unwrap();
        let extra = Event {
            event_id: -7,
            template_version_idx: 1,
            unit_idx: 35,
            fractional_offset: 0.25,
            amplitude_rel: 0.25,
            ..first
        };
        let keep = p.event(4).unwrap();
        p.replace_component(1, &[keep], None).unwrap();
        p.replace_component(2, &[first, extra], None).unwrap();
        let rows = ranked(&session);
        assert_eq!(rows[0]["segment_id"], 1);
        let e = &rows[0]["evidence"];
        assert_eq!(e["event_ids"], json!([-7, 501]));
        assert_eq!(e["t_start"], 0);
        assert_eq!(e["t_stop"], 5);
        assert!((e["one_unit_variance"].as_f64().unwrap() - 0.10918101840549).abs() < 1e-10);
    }

    #[test]
    fn split_requires_a_real_segment_local_dip_and_aligned_versions() {
        let (dir, _) = janus_session();
        // Shift version 0 right one frame and attenuate by 2^16 to form
        // version 2. Keep the fixture's NPY header and update its wire digest.
        let path = dir.path().join("templates.npy");
        let mut bytes = fs::read(&path).unwrap();
        let data = bytes.len() - 45 * 4;
        for i in 0..15 {
            let value = if i < 3 {
                0.0
            } else {
                let src = data + (i - 3) * 4;
                f32::from_le_bytes(bytes[src..src + 4].try_into().unwrap()) / 65536.0
            };
            let dst = data + (30 + i) * 4;
            bytes[dst..dst + 4].copy_from_slice(&value.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
        let path = dir.path().join("manifest.json");
        let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest["invariants"]["templates_sha256"] =
            json!("43a758fc1f3551ccb9e3fd4d51c0c7dd311a7027e4dbedb6e1018e48ae4a5daf");
        fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let mut session = crate::open_janus(dir.path()).unwrap();
        crate::seed_janus(&mut session).unwrap();
        // Versions 0 and 2 at tick 4096 of distinct segments never pair.
        let no_split = |s: &Session| ranked(s).iter().all(|r| r["kind"] != "sub_template_split");
        assert!(no_split(&session));
        session
            .set_refractory(sorrel_compute::RefractoryParams {
                fixed_ms: 0.25,
                ..Default::default()
            })
            .unwrap();
        let p = &mut session.provider;
        let a = Event {
            unit_idx: 37,
            template_version_idx: 2,
            sample_index: 8183,
            fractional_offset: 0.0,
            ..p.event(3).unwrap()
        };
        let b = Event {
            unit_idx: 37,
            template_version_idx: 0,
            fractional_offset: 0.0,
            ..p.event(4).unwrap()
        };
        // The next segment's first event would violate the refractory
        // period if the display clock were used as a single spike train.
        let edge = Event {
            unit_idx: 37,
            ..p.event(5).unwrap()
        };
        p.replace_component(1, &[a, b], None).unwrap();
        p.replace_component(2, &[edge], None).unwrap();
        let rows = ranked(&session);
        let split = rows
            .iter()
            .find(|r| r["kind"] == "sub_template_split")
            .unwrap();
        assert_eq!(split["segment_id"], 0);
        let e = &split["evidence"];
        assert_eq!(e["unit_idx"], 37);
        assert_eq!(e["template_version_indices"], json!([0, 2]));
        assert_eq!(e["lag_samples"], 1);
        assert!((e["cosine"].as_f64().unwrap() - 0.97961239442918).abs() < 1e-10);
        assert_eq!(e["refractory_pairs"], 0);
        assert_eq!(e["shoulder_pairs"], 1);
        // Keep the shoulder, but add an actual same-segment violation.
        let violation = Event {
            event_id: -3,
            sample_index: 8190,
            ..a
        };
        session.provider.replace_component(2, &[], None).unwrap();
        session
            .provider
            .replace_component(1, &[a, b, violation], None)
            .unwrap();
        assert!(no_split(&session));
    }

    #[test]
    fn cosine_gate_includes_point_nine_and_does_not_fit_a_cropped_overlap() {
        let a = [1., 0., 0., 0.];
        assert_eq!(aligned_match(&a, &[9., 3., 3., 1.], 2), Some((0.9, 0)));
        assert_eq!(aligned_match(&a, &[9., 3., 3., 1.01], 2), None);
        assert_eq!(aligned_match(&a, &[1., 0., 1., 0.], 2), None);
        assert_eq!(aligned_match(&a, &[0.; 4], 2), None);
    }
}
