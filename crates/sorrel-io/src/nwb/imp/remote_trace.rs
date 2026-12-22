//! Plan physical range reads, but leave all HDF5 filtering, conversion and
//! selection to HDF5. Never walk the chunk index during layout inspection.
use super::{Dataset, NwbProvider, NwbTrace, SampleIndex};
use crate::http_range::Object;
use anyhow::{Context, Result};
use serde_json::json;
use std::{ops::Range, sync::Arc};

pub(super) struct RemoteTrace {
    object: Arc<Object>,
    row_bytes: u64,
    chunk: Option<Vec<usize>>,
}

impl NwbProvider {
    pub(super) fn configure_remote_trace(
        &mut self,
        object: Arc<Object>,
        explicit: bool,
    ) -> Result<()> {
        let Some(trace) = &mut self.trace else {
            return Ok(());
        };
        let Dataset::Hdf5(ds) = &trace.data else {
            return Ok(());
        };
        let width = ds.dtype()?.size() as u64;
        let chunk = ds.dcpl()?.get_chunk()?;
        let channels = u64::from(self.n_channels);
        let row_bytes = channels * width;
        let frames = self.n_samples.0;
        let total = frames
            .checked_mul(row_bytes)
            .context("HDF5 trace byte size overflow")?;
        let window = frames.min(self.rate.ceil() as u64);
        let wanted = window * row_bytes;
        // Aligned first second, full edge chunks. These are decoded storage
        // bytes, not a prediction of compressed HTTP transfer size.
        let (chunks, bytes) = if let Some(shape) = &chunk {
            let rows = shape[0] as u64;
            let cols = shape.get(1).copied().unwrap_or(1) as u64;
            let chunks = window
                .div_ceil(rows)
                .checked_mul(channels.div_ceil(cols))
                .context("HDF5 trace chunk count overflow")?;
            let bytes = [rows, cols, width]
                .into_iter()
                .try_fold(chunks, u64::checked_mul)
                .context("HDF5 trace chunk byte size overflow")?;
            (chunks, bytes)
        } else {
            (0, wanted)
        };
        let amplification = bytes as f64 / wanted.max(1) as f64;
        let mut warnings = Vec::new();
        if chunk.is_none() && total >= 2 << 30 {
            warnings.push("large_contiguous");
        }
        if chunks >= 128 {
            warnings.push("chunk_fanout");
        }
        if bytes > 64 << 20 {
            warnings.push("large_window");
        }
        if amplification >= 16.0 && bytes >= 1 << 20 {
            warnings.push("byte_amplification");
        }
        let defer = !explicit && !warnings.is_empty();
        let path = ds.name();
        let series = path.strip_suffix("/data").unwrap_or(&path);
        let diagnostic = json!({
            "code": "remote_hdf5_layout", "dataset": path, "chunk_shape": chunk,
            "dataset_bytes": total, "frames_1s": window, "chunks_1s": chunks,
            "requested_bytes_1s": wanted, "estimated_decoded_bytes_1s": bytes,
            "byte_amplification_1s": amplification, "warnings": warnings, "trace_deferred": defer,
        });
        if !warnings.is_empty() {
            log::warn!("NWB: {diagnostic}");
        }
        self.source_diagnostics.push(diagnostic);
        if defer {
            let message = format!("Remote trace deferred; reopen with --nwb-series {series} to read it, or --nwb-series none to skip it");
            log::warn!("NWB: {message}");
            self.skipped_series =
                Some(json!({"series": series, "status": "deferred", "message": message}));
            // Preserve the verified clock, spike mapping, seal and session
            // exposure. Only the readable raw length changes.
            self.trace = None;
            self.n_samples = SampleIndex(0);
        } else {
            trace.remote = Some(RemoteTrace {
                object,
                row_bytes,
                chunk,
            });
        }
        Ok(())
    }
}

impl NwbTrace {
    pub(super) fn prefetch(&self, rows: Range<usize>) -> Result<()> {
        let (Some(remote), Dataset::Hdf5(ds)) = (&self.remote, &self.data) else {
            return Ok(());
        };
        let Some(shape) = &remote.chunk else {
            if let Some(offset) = ds.offset() {
                let addr = |i: usize| {
                    offset
                        .checked_add(i as u64 * remote.row_bytes)
                        .context("HDF5 trace address overflow")
                };
                let mut range = addr(rows.start)?..addr(rows.end)?;
                remote.object.prefetch(std::slice::from_mut(&mut range))?;
            }
            return Ok(());
        };
        let height = shape[0];
        let width = shape.get(1).copied().unwrap_or(1);
        let first = rows.start / height * height;
        let channel_chunks = self.gain.len().div_ceil(width);
        // HDF5 2.2's H5Dget_chunk_info_by_coord scans the index from the
        // beginning for *each* coordinate. Only visit a bounded index once
        // per batch. Large recordings use H5Dread's native point lookups
        // and the VFD's bounded forward read-ahead instead.
        let total = self
            .n_samples
            .div_ceil(height)
            .saturating_mul(channel_chunks);
        if total > 512 || (channel_chunks == 1 && rows.end - first <= height) {
            return Ok(());
        }
        let mut ranges = Vec::new();
        ds.chunks_visit(|chunk| {
            if (first as u64..rows.end as u64).contains(&chunk.offset[0]) && chunk.size != 0 {
                let Some(end) = chunk.addr.checked_add(chunk.size) else {
                    return -1;
                };
                ranges.push(chunk.addr..end);
            }
            0
        })
        .context("inspect remote HDF5 trace chunk ranges")?;
        remote.object.prefetch(&mut ranges)
    }
}
