//! `probe`: a closed grammar of read-only computations for hypotheses the
//! precomputed brief did not anticipate (the `probe` MCP tool). No arbitrary
//! code: [`parse`] turns one query line into a [`Query`], `run` answers it
//! in one or a few compact, quantised lines. `split` registers a new split
//! handle (`s<C>.<k>`) so `split {candidate}`, `decide` and `eval` act on it
//! like on a ranker handle.

#[cfg(feature = "native")]
#[path = "probe_plot.rs"]
mod probe_plot;
#[cfg(feature = "native")]
pub(crate) use probe_plot::{render_plot, Cut, PlotConfig};

#[cfg(feature = "native")]
use crate::brief::ACG_EDGES;
#[cfg(feature = "native")]
use crate::cache::correlograms::{ccg_or_compute, cluster_acg};
#[cfg(feature = "native")]
use crate::evaluate::{
    ccg_z, eval_merge, merge_edges, qm, qn, render_merge, unit_stats_with, Handles, UnitStats,
};
#[cfg(feature = "native")]
use crate::proposers::{cluster_feature_space, cluster_globals, core_split, kmeans_split};
#[cfg(feature = "native")]
use crate::quality_ext::segment_breaks;
#[cfg(feature = "native")]
use crate::refractory::RefractoryWindows;
#[cfg(feature = "native")]
use crate::session::Session;
#[cfg(feature = "native")]
use crate::suggest::MergeCandidate;
#[cfg(feature = "native")]
use sorrel_compute::epochs::stable_epochs;
#[cfg(feature = "native")]
use sorrel_compute::refractory::SpikeSegments;
#[cfg(feature = "native")]
use sorrel_compute::{
    burst_index, gmm_split_proposal, log_bins, mean_amplitude, sax, RefractoryExposure,
    RefractoryParams,
};
use sorrel_compute::{peak_channel, waveform_landmarks};
#[cfg(feature = "native")]
use sorrel_io::{ClusterId, DataProvider, SampleIndex, SessionSpan, SpanSource};

pub const GRAMMAR: &str = "probe grammar (ms for acg/ccg, seconds for window/epochs/split; [..] optional):
  acg C [win=50] [bin=1]
  ccg A B [win=50] [bin=1]
  compare A B
  waveform C   (current-membership raw snippets, bounded; DC subtraction only)
  window C T0 T1
  epochs C
  plot C | plot-split s<C>.<k> | plot-merge A B   (one query, image-enabled servers only)
  split C by=amp|time|pc|kmeans|core|robust|axis [at=X]   (axis lists up to 30 alternative PC/amplitude mixture handles; no at=; other methods give one handle)
  eval merge A B ..   |   eval s<C>.<k>   |   eval m<k>";

/// Most queries in one `probe` call.
pub const MAX_QUERIES: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum By {
    Amp,
    Time,
    Pc,
    Kmeans,
    Core,
    Robust,
    Axis,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Plot {
    Unit(u32),
    Split(String),
    Merge(u32, u32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Query {
    Acg { c: u32, win: f32, bin: f32 },
    Ccg { a: u32, b: u32, win: f32, bin: f32 },
    Compare { a: u32, b: u32 },
    Waveform { c: u32 },
    Plot(Plot),
    Window { c: u32, t0: f32, t1: f32 },
    Epochs { c: u32 },
    Split { c: u32, by: By, at: Option<f64> },
    Merge(Vec<u32>),
    Handle(String),
}

/// One query line. Errors say what is wrong; the caller adds [`GRAMMAR`].
pub fn parse(q: &str) -> Result<Query, String> {
    let mut words = q.split_whitespace();
    let op = words.next().ok_or("empty query")?;
    let (mut pos, mut kv) = (Vec::new(), Vec::new());
    for w in words {
        match w.split_once('=') {
            Some(p) => kv.push(p),
            None => pos.push(w),
        }
    }
    let num = |s: &str, what: &str| {
        (s.parse::<f32>().ok().filter(|v| v.is_finite()))
            .ok_or(format!("bad number {s:?} for {what}"))
    };
    let id = |s: &str| {
        s.parse::<u32>()
            .map_err(|_| format!("bad cluster id {s:?}"))
    };
    let want = |n: usize, keys: &[&str]| {
        if pos.len() != n {
            return Err(format!("{op} takes {n} arguments, got {}", pos.len()));
        }
        match kv.iter().find(|(k, _)| !keys.contains(k)) {
            Some((k, _)) => Err(format!("unknown option {k:?} for {op}")),
            None => Ok(()),
        }
    };
    let value = |key: &str| kv.iter().rev().find(|(k, _)| *k == key).map(|&(_, v)| v);
    let opt = |key: &str| value(key).map(|v| num(v, key)).transpose();
    let span = || -> Result<(f32, f32), String> {
        let (win, bin) = (opt("win")?.unwrap_or(50.0), opt("bin")?.unwrap_or(1.0));
        match win > 0.0 && bin > 0.0 && bin <= win && win <= 10_000.0 && win / bin <= 4096.0 {
            true => Ok((win, bin)),
            false => Err("need 0 < bin <= win <= 10000 ms and win/bin <= 4096".into()),
        }
    };
    match op {
        "plot" => {
            want(1, &[])?;
            Ok(Query::Plot(Plot::Unit(id(pos[0])?)))
        }
        "plot-merge" => {
            want(2, &[])?;
            let (a, b) = (id(pos[0])?, id(pos[1])?);
            if a == b {
                return Err("plot-merge requires two distinct units".into());
            }
            Ok(Query::Plot(Plot::Merge(a, b)))
        }
        "plot-split" => {
            want(1, &[])?;
            let valid = pos[0]
                .strip_prefix('s')
                .and_then(|h| h.split_once('.'))
                .is_some_and(|(c, k)| id(c).is_ok() && k.parse::<u32>().is_ok_and(|n| n > 0));
            if !valid {
                return Err("plot-split needs a split handle, e.g. s12.1".into());
            }
            Ok(Query::Plot(Plot::Split(pos[0].into())))
        }
        "acg" => {
            want(1, &["win", "bin"])?;
            let (win, bin) = span()?;
            Ok(Query::Acg {
                c: id(pos[0])?,
                win,
                bin,
            })
        }
        "ccg" => {
            want(2, &["win", "bin"])?;
            let (win, bin) = span()?;
            let (a, b) = (id(pos[0])?, id(pos[1])?);
            if a == b {
                return Err("ccg of a unit with itself is its acg; use acg".into());
            }
            Ok(Query::Ccg { a, b, win, bin })
        }
        "compare" => {
            want(2, &[])?;
            Ok(Query::Compare {
                a: id(pos[0])?,
                b: id(pos[1])?,
            })
        }
        "window" => {
            want(3, &[])?;
            let (t0, t1) = (num(pos[1], "T0")?, num(pos[2], "T1")?);
            match t1 > t0 && t0 >= 0.0 {
                true => Ok(Query::Window {
                    c: id(pos[0])?,
                    t0,
                    t1,
                }),
                false => Err("need 0 <= T0 < T1".into()),
            }
        }
        "waveform" => {
            want(1, &[])?;
            Ok(Query::Waveform { c: id(pos[0])? })
        }
        "epochs" => {
            want(1, &[])?;
            Ok(Query::Epochs { c: id(pos[0])? })
        }
        "split" => {
            want(1, &["by", "at"])?;
            let by = match kv.iter().find(|(k, _)| *k == "by").map(|p| p.1) {
                Some("amp") => By::Amp,
                Some("time") => By::Time,
                Some("pc") => By::Pc,
                Some("kmeans") => By::Kmeans,
                Some("core") => By::Core,
                Some("robust") => By::Robust,
                Some("axis") => By::Axis,
                Some(o) => return Err(format!("unknown by={o}")),
                None => return Err("split needs by=amp|time|pc|kmeans|core|robust|axis".into()),
            };
            if matches!(by, By::Robust | By::Axis) && value("at").is_some() {
                return Err("by=robust/axis takes no at=".into());
            }
            let at = if by == By::Time {
                value("at")
                    .map(|s| {
                        s.parse::<f64>()
                            .ok()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| format!("bad number {s:?} for at"))
                    })
                    .transpose()?
            } else {
                opt("at")?.map(f64::from)
            };
            Ok(Query::Split {
                c: id(pos[0])?,
                by,
                at,
            })
        }
        "eval" if pos.first() == Some(&"merge") => {
            want(pos.len(), &[])?;
            let ids = pos[1..]
                .iter()
                .map(|s| id(s))
                .collect::<Result<Vec<_>, _>>()?;
            match ids.len() >= 2 {
                true => Ok(Query::Merge(ids)),
                false => Err("eval merge needs at least two clusters".into()),
            }
        }
        "eval" => {
            want(1, &[])?;
            let h = pos[0];
            let ok = h.starts_with(['s', 'm']) && h.len() > 1;
            ok.then(|| Query::Handle(h.into()))
                .ok_or(format!("bad handle {h:?}"))
        }
        _ => Err(format!("unknown op {op:?}")),
    }
}

#[cfg(feature = "native")]
fn cl<P: DataProvider>(s: &Session<P>, c: u32) -> Result<ClusterId, String> {
    match c < s.n_clusters() && !s.spike_times(ClusterId(c)).is_empty() {
        true => Ok(ClusterId(c)),
        false => Err(format!("cluster {c} does not exist or has no spikes")),
    }
}

/// The `eval` of a merge of `ids` (the `eval {merge}` tool line).
#[cfg(feature = "native")]
pub fn merge_line<P: DataProvider>(
    session: &Session<P>,
    merges: &[MergeCandidate],
    ids: &[u32],
    extra: &[(String, f32)],
) -> Result<String, String> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    ids.dedup();
    if ids.len() < 2 {
        return Err("merge needs at least two clusters".into());
    }
    let ids = ids
        .into_iter()
        .map(|c| cl(session, c))
        .collect::<Result<Vec<_>, _>>()?;
    let ev = eval_merge(session, &ids);
    Ok(render_merge(
        "merge",
        &ev,
        &merge_edges(merges, &ids),
        extra,
    ))
}

/// Answer `q`. `split` adds a handle to `handles`.
#[cfg(feature = "native")]
pub fn run<P: DataProvider>(
    session: &Session<P>,
    handles: &mut Handles,
    merges: &[MergeCandidate],
    positions: Option<&[[f32; 2]]>,
    q: &Query,
) -> Result<String, String> {
    run_tracked(session, handles, merges, positions, q, |_, _| {})
}

/// Keep unrounded cut coordinates alongside the handle, never parse a rendered
/// (and intentionally quantised) answer to recreate a decision boundary.
#[cfg(feature = "native")]
pub(crate) fn run_tracked<P: DataProvider>(
    session: &Session<P>,
    handles: &mut Handles,
    merges: &[MergeCandidate],
    positions: Option<&[[f32; 2]]>,
    q: &Query,
    mut issued: impl FnMut(&str, Cut),
) -> Result<String, String> {
    let sr = session.provider.sample_rate().max(1.0);
    let times = |c| session.spike_times(c);
    let samples = |ms: f32| (ms * sr / 1000.0).round() as u32;
    match q {
        Query::Plot(_) => Err("plots require an image-enabled MCP connection".into()),
        Query::Acg { c, win, bin } => {
            let c = cl(session, *c)?;
            let times = times(c);
            let span = session.unit_span(c);
            let breaks = segment_breaks(&session.provider, times);
            let segments = SpikeSegments(&breaks);
            let exposure = if breaks.is_empty() && span.source == SpanSource::Trace {
                RefractoryExposure::from(span.duration_samples().max(1))
            } else {
                segments.exposure(&span)
            };
            let (b, w) = (samples(*bin).max(1), samples(*win));
            let h = cluster_acg(session, c, b, w, true, segments);
            Ok(acg_text(
                c.0,
                &span.metric_spikes(times),
                sr,
                exposure,
                &h,
                b as f32 * 1000.0 / sr,
                *win,
                &handles.extra,
                session.refractory(),
            ))
        }
        Query::Ccg { a, b, win, bin } => {
            let (a, b) = (cl(session, *a)?, cl(session, *b)?);
            let (bs, w) = (samples(*bin).max(1), samples(*win));
            let h = ccg_or_compute(session, a, b, bs, w);
            Ok(ccg_text(
                (a.0, b.0),
                (times(a), times(b)),
                sr,
                &h,
                *win,
                RefractoryWindows::Session(session.refractory()).ccg_dip_bins(),
            ))
        }
        Query::Compare { a, b } => {
            let (a, b) = (cl(session, *a)?, cl(session, *b)?);
            let tpl = |c| {
                session
                    .primary_template(c)
                    .and_then(|t| session.template_waveform(t))
            };
            let (_, ns, nc) = session.template_shape();
            let (wa, wb) = tpl(a)
                .zip(tpl(b))
                .ok_or("no template waveforms for these clusters")?;
            let r = compare_templates(wa, wb, ns, nc, positions, sr)
                .ok_or("flat or mis-sized template")?;
            Ok(format!("compare {} {}: {}", a.0, b.0, r.line()))
        }
        Query::Window { c, t0, t1 } => {
            let c = cl(session, *c)?;
            window_text(
                c.0,
                times(c),
                session.spike_amplitudes(c),
                sr,
                session.unit_span(c),
                (*t0, *t1),
                session.refractory(),
            )
        }
        Query::Waveform { c } => {
            let c = cl(session, *c)?;
            let w = crate::raw_waveform::measure(session, c)?;
            let nan = f32::NAN;
            Ok(format!("waveform {} raw dc_only hp_input {}: windows {}/{} channels {} peak_ch {} snr {} early_late_cos {} ttp_ms {} hw_ms {} extrema {}",
                c.0, w.input_high_passed.map_or("unknown", |hp| if hp { "true" } else { "false" }),
                w.used, w.sampled, w.channels, w.peak_channel, qn(w.snr), qn(w.early_late_cos),
                qn(w.shape.map_or(nan, |s| s.trough_to_peak_ms)),
                qn(w.shape.map_or(nan, |s| s.half_width_ms)),
                w.shape.map_or_else(|| "-".into(), |s| s.n_extrema.to_string())))
        }
        Query::Epochs { c } => {
            let c = cl(session, *c)?;
            let epochs = stable_epochs(
                times(c),
                session.spike_amplitudes(c),
                session.unit_span(c),
                session.provider.sample_rate(),
            );
            if epochs.is_empty() {
                return Ok(
                    "epochs unavailable (need at least 10 spikes, at least 20 s of recording, and valid timing)"
                        .into(),
                );
            }
            let mut lines = epochs
                .iter()
                .map(|e| {
                    format!(
                        "{}-{} s n={} rate={}Hz amp={} fit={}",
                        e.start_s,
                        e.end_s,
                        e.n,
                        qn(e.rate_hz),
                        qn(e.amp_mean),
                        if e.amp_fitted { "rate+amp" } else { "rate" }
                    )
                })
                .collect::<Vec<_>>();
            // A time split only separates spikes if some boundary has spikes
            // on both sides, not one that just cuts off leading silence.
            let total: u32 = epochs.iter().map(|e| e.n).sum();
            let splittable = epochs
                .iter()
                .scan(0, |before, e| {
                    *before += e.n;
                    Some(*before)
                })
                .take(epochs.len() - 1)
                .any(|before| before > 0 && before < total);
            if splittable {
                lines.push(format!("Review a boundary with `split {} by=time at=T`; applying the handle is journaled and undoable.", c.0));
            }
            Ok(lines.join("\n"))
        }
        Query::Split { c, by, at } => {
            let c = cl(session, *c)?;
            if *by == By::Axis {
                return axis_handles(session, c, handles, issued);
            }
            let (minor, method, bic, used) = split_minor(session, c, *by, *at)?;
            let n = times(c).len();
            if minor.is_empty() || minor.len() >= n {
                return Err(format!(
                    "split leaves an empty part ({} of {n} spikes would move)",
                    minor.len()
                ));
            }
            let id = handles.add_split(session, c, minor, method, f32::NAN, bic);
            let line = handles.line(session, &id, &[])?;
            let cut = match (*by, at, used) {
                (By::Time, _, Some(t)) => Cut::Time(t),
                (By::Amp, Some(a), _) => Cut::Amplitude(*a),
                (By::Pc, _, Some(x)) => Cut::Pc(None, x),
                _ => Cut::Membership,
            };
            issued(&id, cut);
            Ok(match used {
                Some(x) if *by == By::Time => format!("{line} [at {x}]"),
                Some(x) => format!("{line} [at {}]", qn(x as f32)),
                None => line,
            })
        }
        Query::Merge(ids) => merge_line(session, merges, ids, &handles.extra),
        Query::Handle(h) => handles.line(session, h, merges),
    }
}

#[cfg(feature = "native")]
fn rates(counts: &[u32], n: usize, bin_ms: f32) -> String {
    let k = n as f32 * bin_ms / 1000.0;
    counts
        .iter()
        .map(|&c| qn(c as f32 / k))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(feature = "native")]
fn axis_handles<P: DataProvider>(
    session: &Session<P>,
    c: ClusterId,
    handles: &mut Handles,
    mut issued: impl FnMut(&str, Cut),
) -> Result<String, String> {
    let globals = cluster_globals(session, c);
    let nodes = crate::axis_split::axis_candidates(session, c, &globals);
    let mut lines = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for pair in nodes.as_chunks::<2>().0 {
        if !pair.iter().any(|p| p.supported) {
            continue;
        }
        let (minor, remaining) = if pair[0].members.len() <= pair[1].members.len() {
            (&pair[0], &pair[1])
        } else {
            (&pair[1], &pair[0])
        };
        if !seen.insert(minor.members.clone()) {
            continue;
        }
        let id = handles.add_split(
            session,
            c,
            minor.members.clone(),
            "axis",
            f32::NAN,
            minor.bic_gain as f32,
        );
        let at = f64::from(minor.at);
        let cut = match minor.feature.strip_prefix("pc_whitened_") {
            Some(j) => Cut::Pc(Some(j.parse().map_err(|_| "invalid PC coordinate")?), at),
            None => Cut::Amplitude(at),
        };
        issued(&id, cut);
        // Listing alternatives does not compute 30 CCGs/counterfactuals. The
        // reviewer can eval any handle it actually considers. No raw indices.
        lines.push(format!("{id} axis {} at {} moved_above {}: remaining/moved {}/{} rpc {}/{} bic {} (alternative, not a label)",
            minor.feature,qn(minor.at),minor.above,remaining.members.len(),minor.members.len(),
            qm(remaining.contamination,"rp_contamination",&handles.extra),qm(minor.contamination,"rp_contamination",&handles.extra),qn(minor.bic_gain as f32)));
        if lines.len() == 30 {
            break;
        }
    }
    if lines.is_empty() {
        Err("no supported PC/amplitude axis-mixture boundary (BIC, size and refractory vetoes apply)".into())
    } else {
        Ok(lines.join("\n"))
    }
}

/// ACG detail from the centred two-sided histogram `h`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "native")]
pub fn acg_text<'a>(
    c: u32,
    times: &[SampleIndex],
    sr: f32,
    exposure: impl Into<RefractoryExposure<'a>>,
    h: &[u32],
    bin_ms: f32,
    win_ms: f32,
    extra: &[(String, f32)],
    params: &RefractoryParams,
) -> String {
    let (cont, rp) = params.sweep(times, exposure, sr);
    let rp = match rp {
        0 => "-".into(),
        r => format!("{:.1}ms", r as f32 * 1000.0 / sr),
    };
    let edges: Vec<f32> = ACG_EDGES.iter().copied().filter(|&e| e <= win_ms).collect();
    let letters = match edges.len() >= 3 && !h.is_empty() {
        true => sax(&log_bins(h, bin_ms, &edges), 12, 5),
        false => "-".into(),
    };
    let first = &h[(h.len() / 2).min(h.len())..][..6.min(h.len() - h.len() / 2)];
    format!(
        "acg {c} n {} win {win_ms}ms bin {bin_ms:.2}ms: rp {rp} rpc {} burst {}\nsax(log lag 0-{}ms) {letters}\nrate Hz bins 0..{}: {}",
        times.len(),
        qm(
            if rp == "-" { f32::NAN } else { cont },
            "rp_contamination",
            extra
        ),
        qn(burst_index(h, bin_ms)),
        edges.last().copied().unwrap_or(0.0),
        first.len(),
        rates(first, times.len(), bin_ms)
    )
}

/// CCG z-scores (always on the standard 1 ms, +-50 ms CCG), the +/- lag
/// asymmetry and the SAX of the centred histogram `h`. Lag = t_b - t_a.
#[cfg(feature = "native")]
pub fn ccg_text(
    ids: (u32, u32),
    trains: (&[SampleIndex], &[SampleIndex]),
    sr: f32,
    h: &[u32],
    win_ms: f32,
    dip_bins: usize,
) -> String {
    let (dip, sync) = ccg_z(trains.0, trains.1, sr, dip_bins);
    let half = h.len() / 2;
    let (neg, pos) = (
        h[..half].iter().map(|&x| u64::from(x)).sum::<u64>(),
        h[half..].iter().map(|&x| u64::from(x)).sum::<u64>(),
    );
    let z = (pos as f32 - neg as f32) / ((pos + neg) as f32).sqrt();
    let letters = sax(&h.iter().map(|&x| x as f32).collect::<Vec<_>>(), 12, 5);
    format!(
        "ccg {} {} n {}/{} win {win_ms}ms: dip_z {} sync_z {} asym +{pos}/-{neg} z {}\nsax(+-{win_ms}ms) {letters}",
        ids.0, ids.1, trains.0.len(), trains.1.len(), qn(dip), qn(sync), qn(z)
    )
}

/// Slice `[t0, t1)` s of a train against the whole unit.
#[cfg(feature = "native")]
pub fn window_text(
    c: u32,
    times: &[SampleIndex],
    amps: &[f32],
    sr: f32,
    span: impl Into<SessionSpan>,
    (t0, t1): (f32, f32),
    params: &RefractoryParams,
) -> Result<String, String> {
    let span = span.into();
    let lo = SampleIndex((t0 * sr) as u64).max(span.start);
    let hi = SampleIndex((t1 * sr) as u64).min(span.end);
    let window = if span.source == SpanSource::Trace {
        SessionSpan::contiguous(lo, hi, SpanSource::Trace)
    } else {
        SessionSpan::from_intervals(
            span.intervals()
                .map(|(a, b)| (lo.max(a), hi.min(b)))
                .collect(),
            span.source,
        )
    };
    if window.duration_samples() == 0 {
        return Err(format!(
            "window is outside the recording ({:.1}s)",
            span.end.as_f32() / sr
        ));
    }
    let (a, b) = (
        times.partition_point(|&t| t < lo),
        times.partition_point(|&t| t < hi),
    );
    let has = amps.len() == times.len();
    let part_amps = if has { &amps[a..b] } else { &[] };
    let part_count = window.metric_spikes(&times[a..b]).len();
    let whole_count = span.metric_spikes(times).len();
    let part_rate = part_count as f32 / window.duration_seconds(sr);
    let whole_rate = whole_count as f32 / span.duration_seconds(sr);
    let windows = RefractoryWindows::Session(params);
    let (part, whole) = (
        unit_stats_with(&times[a..b], part_amps, sr, window, windows),
        unit_stats_with(times, if has { amps } else { &[] }, sr, span, windows),
    );
    let mean = |v: &[f32]| {
        if v.is_empty() {
            f32::NAN
        } else {
            mean_amplitude(v)
        }
    };
    let pair = |x: f32, y: f32| format!("{}/{}", qn(x), qn(y));
    let both = |f: fn(&UnitStats) -> f32| pair(f(&part), f(&whole));
    Ok(format!(
        "window {c} [{},{}]s (slice/whole): n {}/{} rate {} Hz rpc {} amp {} pres {}",
        qn(t0),
        qn(t1),
        part_count,
        whole_count,
        pair(part_rate, whole_rate),
        both(|s| s.rp_contamination),
        pair(mean(part_amps), mean(amps)),
        both(|s| s.presence_ratio),
    ))
}

pub struct Compare {
    pub cosine: f32,
    pub peak_ch: (usize, usize),
    pub dist_um: Option<f32>,
    pub ttp_ms: (f32, f32),
    pub half_width_ms: (f32, f32),
    pub amp_ratio: f32,
    pub shared_ch: usize,
}

#[cfg(feature = "native")]
impl Compare {
    fn line(&self) -> String {
        let d = |p: (f32, f32)| qn(p.1 - p.0);
        format!(
            "cos {} peak_ch {}/{} dist {}um dttp {}ms dhw {}ms amp x{} ch {}",
            qn(self.cosine),
            self.peak_ch.0,
            self.peak_ch.1,
            self.dist_um.map_or("-".into(), qn),
            d(self.ttp_ms),
            d(self.half_width_ms),
            qn(self.amp_ratio),
            self.shared_ch
        )
    }
}

/// Peak-to-peak per channel of a row-major `(ns, nc)` template.
fn ptp(w: &[f32], ns: usize, nc: usize) -> Vec<f32> {
    (0..nc)
        .map(|c| {
            let (lo, hi) = (0..ns)
                .map(|s| w[s * nc + c])
                .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
            hi - lo
        })
        .collect()
}

/// Shape similarity of two row-major templates: cosine over the union of
/// their active channels (ptp >= 20% of own max), peak-channel distance,
/// landmark deltas and amplitude ratio (b over a). `None` for flat or
/// mis-sized templates.
pub fn compare_templates(
    wa: &[f32],
    wb: &[f32],
    ns: usize,
    nc: usize,
    positions: Option<&[[f32; 2]]>,
    sr: f32,
) -> Option<Compare> {
    if ns == 0 || nc == 0 || wa.len() != ns * nc || wb.len() != ns * nc {
        return None;
    }
    let (pa, pb) = (ptp(wa, ns, nc), ptp(wb, ns, nc));
    let max = |p: &[f32]| p.iter().copied().fold(0.0, f32::max);
    let (ma, mb) = (max(&pa), max(&pb));
    let (ka, kb) = (peak_channel(wa, ns, nc)?, peak_channel(wb, ns, nc)?);
    let active: Vec<usize> = (0..nc)
        .filter(|&c| pa[c] >= 0.2 * ma || pb[c] >= 0.2 * mb)
        .collect();
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for s in 0..ns {
        for &c in &active {
            let (x, y) = (f64::from(wa[s * nc + c]), f64::from(wb[s * nc + c]));
            (dot, na, nb) = (dot + x * y, na + x * x, nb + y * y);
        }
    }
    let lm = |w: &[f32], k: usize| {
        let trace: Vec<f32> = (0..ns).map(|s| w[s * nc + k]).collect();
        waveform_landmarks(&trace, sr)
    };
    let nan = f32::NAN;
    let (la, lb) = (lm(wa, ka), lm(wb, kb));
    let get =
        |l: &Option<_>, f: fn(&sorrel_compute::WaveformLandmarks) -> f32| l.as_ref().map_or(nan, f);
    Some(Compare {
        cosine: (dot / (na.sqrt() * nb.sqrt())) as f32,
        peak_ch: (ka, kb),
        dist_um: positions.filter(|p| p.len() == nc).map(|p| {
            let (u, v) = (p[ka], p[kb]);
            (u[0] - v[0]).hypot(u[1] - v[1])
        }),
        ttp_ms: (
            get(&la, |l| l.trough_to_peak_ms),
            get(&lb, |l| l.trough_to_peak_ms),
        ),
        half_width_ms: (get(&la, |l| l.half_width_ms), get(&lb, |l| l.half_width_ms)),
        amp_ratio: mb / ma,
        shared_ch: active.len(),
    })
}

/// First principal axis of row-major whitened `feats` (`d` columns) by power
/// iteration (d <= 9, so 50 sweeps are exact enough).
#[cfg(feature = "native")]
fn pc1(feats: &[f32], d: usize) -> Vec<f32> {
    let mut cov = vec![0.0f32; d * d];
    for r in feats.chunks_exact(d) {
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += r[i] * r[j];
            }
        }
    }
    let mut v: Vec<f32> = (0..d).map(|i| 1.0 + 0.1 * i as f32).collect();
    for _ in 0..50 {
        let w: Vec<f32> = (0..d)
            .map(|i| (0..d).map(|j| cov[i * d + j] * v[j]).sum())
            .collect();
        let norm = w.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm < 1e-12 {
            break;
        }
        v = w.iter().map(|x| x / norm).collect();
    }
    v
}

/// Local indices of spikes with `key > at`, ascending.
#[cfg(feature = "native")]
fn above(keys: &[f32], at: f32) -> Vec<u32> {
    (0..keys.len() as u32)
        .filter(|&i| keys[i as usize] > at)
        .collect()
}

/// First spike at or after `at` seconds. Recognise sample-aligned times in
/// the same precision as `epochs`, even when multiplying back would land a
/// fraction of an ulp above the sample and naïve rounding up would skip it.
#[cfg(feature = "native")]
fn time_split_index(times: &[SampleIndex], at: f64, sr: f64) -> usize {
    let nearest = (at * sr).round() as u64;
    let cutoff = nearest.saturating_add(u64::from((nearest as f64 / sr) < at));
    times.partition_point(|t| t.0 < cutoff)
}

/// `(minor local spike positions, handle method, bic, threshold used)`.
/// ponytail: by=time without at= scans 20 coarse bin edges (each side >= 5% of
/// the spikes, at least 10) for the largest mean-amplitude jump; a change-point
/// test would be sharper.
#[allow(clippy::type_complexity)]
#[cfg(feature = "native")]
fn split_minor<P: DataProvider>(
    session: &Session<P>,
    c: ClusterId,
    by: By,
    at: Option<f64>,
) -> Result<(Vec<u32>, &'static str, f32, Option<f64>), String> {
    let (times, amps) = (session.spike_times(c), session.spike_amplitudes(c));
    let n = times.len();
    let need_amps = || {
        (amps.len() == n)
            .then_some(())
            .ok_or("cluster has no amplitudes")
    };
    match by {
        By::Axis => Err("axis alternatives must be registered as a bounded handle list".into()),
        By::Amp => {
            need_amps()?;
            match at {
                Some(x) => Ok((above(amps, x as f32), "amp", f32::NAN, None)),
                None => {
                    let p = gmm_split_proposal(amps)
                        .ok_or("no amplitude mixture found (unimodal); give at=")?;
                    Ok((p.minor_spike_idx, "gmm", p.bic_delta, None))
                }
            }
        }
        By::Time => {
            let sr = f64::from(session.provider.sample_rate());
            if !sr.is_finite() || sr <= 0.0 {
                return Err("invalid sample rate for time split".into());
            }
            let x = match at {
                Some(x) => x,
                None => {
                    need_amps()?;
                    let (first, last) = (times[0].0 as f64 / sr, times[n - 1].0 as f64 / sr);
                    let min = (n / 20).max(10);
                    let mut pre = vec![0.0f64];
                    pre.extend(amps.iter().scan(0.0f64, |s, &a| {
                        *s += f64::from(a);
                        Some(*s)
                    }));
                    (1..20)
                        .map(|b| first + (last - first) * f64::from(b) / 20.0)
                        .filter_map(|x| {
                            let k = time_split_index(times, x, sr);
                            if k < min || n - k < min {
                                return None;
                            }
                            let gap =
                                (pre[k] / k as f64 - (pre[n] - pre[k]) / (n - k) as f64).abs();
                            Some((x, gap))
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|p| p.0)
                        .ok_or("too few spikes for a time scan; give at=")?
                }
            };
            let k = time_split_index(times, x, sr);
            Ok(((k as u32..n as u32).collect(), "time", f32::NAN, Some(x)))
        }
        By::Pc | By::Kmeans | By::Core | By::Robust => {
            let globals = cluster_globals(session, c);
            if by == By::Robust {
                let proposal = crate::robust_cleanup::robust_cleanup(session,c,&globals)
                    .filter(|p|p.supported)
                    .ok_or("no supported robust cleanup (needs a BIC-supported broad tail, >=100 spikes per part, majority kept, rpc <= .1 and no refractory regression)")?;
                return Ok((
                    proposal.minor_idx,
                    "robust-cleanup",
                    proposal.bic_gain as f32,
                    None,
                ));
            }
            if by == By::Core {
                let core = core_split(session, c, &globals).ok_or(
                    "no core or cleanup (needs PC features, rpc > .1, and a separated component with rpc <= .1, or a minority whose removal leaves rpc <= .1)",
                )?;
                return Ok((core.minor_idx, core.method, f32::NAN, None));
            }
            if by == By::Kmeans {
                let km = kmeans_split(session, c, &globals)
                    .ok_or("no k-means split (needs PC features, silhouette >= .25, d' >= 2)")?;
                return Ok((km.minor_idx, "kmeans", f32::NAN, None));
            }
            let (feats, d) = cluster_feature_space(session, c, &globals).ok_or("no PC features")?;
            let axis = pc1(&feats, d);
            let mut proj: Vec<f32> = feats
                .chunks_exact(d)
                .map(|r| r.iter().zip(&axis).map(|(x, a)| x * a).sum())
                .collect();
            let x = at.unwrap_or(0.0);
            // the axis sign is arbitrary: without at= make the minor side the smaller one
            if at.is_none() && above(&proj, 0.0).len() * 2 > n {
                proj.iter_mut().for_each(|p| *p = -*p);
            }
            Ok((above(&proj, x as f32), "pc", f32::NAN, Some(x)))
        }
    }
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;

    #[test]
    fn raw_waveform_query_has_a_closed_bounded_grammar() {
        assert_eq!(parse("waveform 7").unwrap(), Query::Waveform { c: 7 });
        for query in [
            "waveform",
            "waveform 1 2",
            "waveform 1 n=1000000",
            "waveform ../recording",
        ] {
            assert!(parse(query).is_err(), "accepted {query}");
        }
    }
    use sorrel_compute::{auto_correlogram, cross_correlogram};

    const SR: f32 = 30_000.0;

    /// Poisson train (~19 Hz) with a 2 ms absolute refractory period.
    fn train(n: usize) -> Vec<SampleIndex> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut t = 0u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32).max(1e-6);
                t += 60 + (-u.ln() * 1500.0) as u64;
                SampleIndex(t)
            })
            .collect()
    }

    /// The number after `key ` in `text`; NaN for `-`.
    fn field(text: &str, key: &str) -> f32 {
        let rest = text.split(&format!("{key} ")).nth(1).unwrap();
        rest.split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap_or(f32::NAN)
    }

    #[test]
    fn parser_accepts_and_rejects() {
        use Query::*;
        assert_eq!(
            parse("acg 3"),
            Ok(Acg {
                c: 3,
                win: 50.0,
                bin: 1.0
            })
        );
        assert_eq!(
            parse("ccg 1 2 win=20 bin=0.5"),
            Ok(Ccg {
                a: 1,
                b: 2,
                win: 20.0,
                bin: 0.5
            })
        );
        assert_eq!(parse("compare 81 84"), Ok(Compare { a: 81, b: 84 }));
        assert_eq!(
            parse("window 5 0 100.5"),
            Ok(Window {
                c: 5,
                t0: 0.0,
                t1: 100.5
            })
        );
        assert_eq!(
            parse("split 7 by=time at=12"),
            Ok(Split {
                c: 7,
                by: By::Time,
                at: Some(12.0)
            })
        );
        assert_eq!(parse("eval merge 1 2 3"), Ok(Merge(vec![1, 2, 3])));
        assert_eq!(parse("eval s12.1"), Ok(Handle("s12.1".into())));
        for bad in [
            "",
            "frob 1",
            "acg",
            "acg x",
            "acg 1 2",
            "ccg 3 3",
            "acg 1 win=abc",
            "acg 1 foo=2",
            "acg 1 win=5 bin=9",
            "ccg 1",
            "window 1 5 2",
            "split 1",
            "split 1 by=magic",
            "eval merge 4",
            "eval 12",
        ] {
            assert!(parse(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn janus_acg_excludes_pairs_across_recordings() {
        let (_dir, session) = crate::raw_waveform::janus_session();
        let query = parse("acg 0 win=250 bin=50").unwrap();
        let text = run(&session, &mut Handles::default(), &[], None, &query).unwrap();
        assert_eq!(field(&text, "n"), 5.0, "{text}");
        assert_eq!(field(&text, "rpc"), 0.0, "{text}");
        // Exclude the 3-sample join but keep the 3072, 4093 and 4096 sample lags.
        assert!(text.ends_with("rate Hz bins 0..5: 0,0,0,4,8"), "{text}");
    }

    #[test]
    fn acg_of_a_refractory_train_has_no_contamination() {
        let t = train(5_000);
        let total = t.last().unwrap().0 + 1000;
        let h = auto_correlogram(&t, 1500, 100);
        let text = acg_text(
            3,
            &t,
            SR,
            total,
            &h,
            1.0,
            50.0,
            &[],
            &RefractoryParams::default(),
        );
        assert!(field(&text, "rpc") < 0.05, "{text}");
        assert!(
            text.contains("\nsax(log lag 0-50ms) ") && text.contains("\nrate Hz bins 0..6: "),
            "{text}"
        );
    }

    #[test]
    fn ccg_of_two_halves_of_one_train_shows_a_dip() {
        let t = train(11_000);
        let (a, b): (Vec<_>, Vec<_>) = (
            t.iter().step_by(2).copied().collect(),
            t.iter().skip(1).step_by(2).copied().collect(),
        );
        let h = cross_correlogram(&a, &b, 1500, 100);
        let text = ccg_text((1, 2), (&a, &b), SR, &h, 50.0, 2);
        assert!(field(&text, "dip_z") < 0.0, "{text}");
    }

    #[test]
    fn a_template_is_identical_to_itself() {
        let (ns, nc) = (20, 4);
        let w: Vec<f32> = (0..ns * nc)
            .map(|i| {
                let (s, c) = (i / nc, i % nc);
                -((s as f32 - 8.0) / 3.0).powi(2).exp().recip() * (4 - c) as f32
            })
            .collect();
        let pos = [[0.0, 0.0], [0.0, 20.0], [0.0, 40.0], [0.0, 60.0]];
        let r = compare_templates(&w, &w, ns, nc, Some(&pos), SR).unwrap();
        assert!(
            (r.cosine - 1.0).abs() < 1e-5 && r.dist_um == Some(0.0) && r.amp_ratio == 1.0,
            "{}",
            r.line()
        );
        assert!(compare_templates(&w, &w[1..], ns, nc, None, SR).is_none());
    }

    #[test]
    fn window_compares_slice_with_whole() {
        let t = train(2_000);
        let total = t.last().unwrap().0 + 1000;
        let amps = vec![2.0; t.len()];
        let params = RefractoryParams::default();
        let text = window_text(1, &t, &amps, SR, total, (0.0, 10.0), &params).unwrap();
        assert!(
            text.starts_with("window 1 [0,10]s (slice/whole): n "),
            "{text}"
        );
        assert!(window_text(1, &t, &amps, SR, total, (1e6, 2e6), &params).is_err());
    }

    #[test]
    fn time_split_index_roundtrips_non_dyadic_epoch_edges_and_parses_epochs() {
        let sr = 30_000.0_f64;
        let total = 100_003_u64;
        // Edge 1 (sample 1001) rounds slightly above 1001 after `at_s * sr`,
        // catching naïve `ceil(at * sr)` off-by-one splits.
        let edge = total.div_ceil(100);
        let times = [edge - 1, edge, edge + 1].map(SampleIndex);
        let at_s = edge as f64 / sr;
        assert!(at_s * sr > edge as f64);
        assert_eq!(time_split_index(&times, at_s, sr), 1);
        assert_eq!(time_split_index(&times, at_s.next_down(), sr), 1);
        assert_eq!(time_split_index(&times, at_s.next_up(), sr), 2);
        assert_eq!(time_split_index(&times, -1.0, sr), 0);

        assert!(matches!(parse("epochs 4"), Ok(Query::Epochs { c: 4 })));
        assert!(parse("epochs").is_err());
        assert!(parse("epochs 4 extra=1").is_err());
        let q = format!("split 4 by=time at={at_s}");
        assert!(matches!(
            parse(&q),
            Ok(Query::Split {
                c: 4,
                by: By::Time,
                at: Some(v)
            }) if v == at_s
        ));
    }
}
