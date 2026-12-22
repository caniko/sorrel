//! Native Janus trace tiles. The provider owns spline support, event selection
//! and preview substitution; only display coordinates span multiple segments.

use crate::{buffers::lttb_per_channel, GpuTracePreproc, TraceVertex};
use sorrel_compute::cmr::{trace_residual, GroupedCmr};
use sorrel_data::Session;
use sorrel_gpu::GpuCmr;
use sorrel_io::{janus::Alternative, ClusterId, DataProvider, SampleIndex, TraceSamples};
use std::borrow::Cow;

#[derive(Clone, Copy)]
pub struct JanusTraceRequest<'a> {
    /// Global tick in the concatenated recording.
    pub start: SampleIndex,
    pub len: u32,
    pub target_points: usize,
    pub cmr: bool,
    /// Full channel geometry. If omitted, use the bundle's channel groups.
    pub shanks: &'a [u32],
    pub gpu: Option<&'a GpuTracePreproc>,
    pub preview: Option<&'a Alternative>,
    pub model: bool,
    pub residual: bool,
    pub footprints: bool,
}

/// Each layer contains one contiguous strip per channel, in channel order.
/// Positions are `[tick relative to request.start, µV]`.
#[derive(Debug, Default)]
pub struct JanusTrace {
    pub signal: Vec<TraceVertex>,
    pub model: Vec<TraceVertex>,
    pub residual: Vec<TraceVertex>,
    /// One strip set per event, clipped to its support, segment and tile.
    pub footprints: Vec<(ClusterId, Vec<TraceVertex>)>,
    /// Full-resolution sum of squared view residuals (µV²), even if hidden.
    pub residual_energy: f64,
    /// Full-resolution input samples per channel, before LTTB.
    pub samples: u32,
    /// True only when the entire live grouped CMR chain succeeded on wgpu.
    pub gpu_cmr: bool,
}

fn reference(samples: &mut [f32], cmr: &mut GroupedCmr, gpu: &mut Option<&GpuCmr>) {
    if let Some(kernel) = gpu {
        match kernel.run_grouped(samples, cmr) {
            Ok(()) => return,
            Err(e) => {
                log::warn!("GPU CMR failed, using CPU for the rest of the Janus tile: {e}");
                *gpu = None;
            }
        }
    }
    cmr.subtract(samples);
}

/// Build a Janus spike-band or live CMR tile. The model always includes all
/// fitted units, regardless of which overlays the UI chooses to draw.
pub fn build_janus_trace<P: DataProvider>(
    session: &Session<P>,
    request: JanusTraceRequest<'_>,
) -> Result<JanusTrace, String> {
    let provider = &session.provider;
    let fit = provider.generative().ok_or("no Janus model")?;
    let trace = provider.trace(request.start, request.len);
    if trace.samples.is_empty() {
        return Ok(JanusTrace::default());
    }
    let nc = trace.n_channels as usize;
    let mut signal = match trace.samples {
        TraceSamples::F32(s) => Cow::Borrowed(s),
        TraceSamples::OwnedF32(s) => Cow::Owned(s),
        _ => return Err("Janus spike band must be float32 µV".into()),
    };
    let mut cmr = request.cmr.then(|| {
        if request.shanks.len() == nc {
            GroupedCmr::new(nc, request.shanks)
        } else {
            GroupedCmr::new(nc, &fit.manifest().channel_groups)
        }
    });
    let mut gpu = request.gpu.map(|g| &g.cmr);
    if let Some(cmr) = &mut cmr {
        reference(signal.to_mut(), cmr, &mut gpu);
    }

    let vertices = |samples: &[f32], tick: u64| {
        let target = request.target_points;
        let cap = target.min(samples.len() / nc) * nc;
        lttb_per_channel(samples, nc, target, tick as f32, 1.0, cap)
    };
    let mut tile = JanusTrace::default();
    let mut model = Vec::with_capacity(if request.model { signal.len() } else { 0 });
    let mut residual = request.residual.then(|| Vec::with_capacity(signal.len()));
    let mut event = Vec::new();
    let start = request.start.0;
    let stop = start + (signal.len() / nc) as u64;
    let segments = fit.segments();
    let first = segments.partition_point(|s| s.start_sample + s.n_samples <= start);
    for seg in &segments[first..] {
        if seg.start_sample >= stop {
            break;
        }
        let lo = start.saturating_sub(seg.start_sample);
        let hi = (stop - seg.start_sample).min(seg.n_samples);
        let id = seg.segment_id;
        let preview = request.preview.filter(|alt| alt.segment_id == id);
        let total = match preview {
            Some(alt) => fit.preview_window(id, lo, hi, None, alt),
            None => fit.reconstruct_window(id, lo, hi, None),
        }
        .map_err(|e| e.to_string())?;

        let offset = (seg.start_sample + lo - start) as usize * nc;
        let y = &signal[offset..offset + total.len()];
        tile.residual_energy += if let Some(cmr) = &mut cmr {
            // CMR is not additive. Reference the sum, never the difference or
            // the individual events in its place. CPU and GPU both use f32.
            let base = model.len();
            model.extend(total.into_iter().map(|x| x as f32));
            let view = &mut model[base..];
            reference(view, cmr, &mut gpu);
            let energy = trace_residual(y, view, residual.as_mut());
            if !request.model {
                model.clear();
            }
            energy
        } else {
            // Preserve the spline's f64 precision for spike-band energy.
            let energy = trace_residual(y, &total, residual.as_mut());
            if request.model {
                model.extend(total.into_iter().map(|x| x as f32));
            }
            energy
        };

        if request.footprints {
            fit.visit_footprints(
                id,
                lo..hi,
                session.spike_clusters_global(),
                None,
                preview,
                &mut |fp| {
                    event.clear();
                    event.extend(fp.samples.iter().map(|&x| x as f32));
                    if let Some(cmr) = &mut cmr {
                        // Illustrative only; avoid a GPU round trip per event.
                        cmr.subtract(&mut event);
                    }
                    let tick = seg.start_sample + fp.t_start - start;
                    let cluster = if fp.spike_row.is_none() {
                        session
                            .janus_cluster(fp.event.unit_idx as i32)
                            .unwrap_or(fp.cluster)
                    } else {
                        fp.cluster
                    };
                    tile.footprints.push((cluster, vertices(&event, tick)));
                },
            )
            .map_err(|e| e.to_string())?;
        }
    }
    tile.samples = (stop - start) as u32;
    tile.gpu_cmr = request.cmr && gpu.is_some();
    tile.signal = vertices(&signal, 0);
    if request.model {
        tile.model = vertices(&model, 0);
    }
    if let Some(residual) = residual {
        tile.residual = vertices(&residual, 0);
    }
    Ok(tile)
}
