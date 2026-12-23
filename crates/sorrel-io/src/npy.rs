//! Minimal `.npy` v1.0/v2.0 parser sufficient for Kilosort outputs.
//!
//! Supports the dtypes Kilosort emits: `<i64`, `<u32`, `<i32`, `<f32`, `<f64`.
//! Returns the byte offset to the raw data so the caller can mmap-and-cast.

use anyhow::{anyhow, bail, ensure, Context, Result};
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NpyHeader {
    pub dtype: String,
    pub fortran_order: bool,
    pub shape: Vec<usize>,
    pub data_offset: u64,
}

impl NpyHeader {
    pub fn elem_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// A vector in any of the shapes writers use for one: `(n,)`, or the
    /// column `(n, 1)` Kilosort 2 and SpikeInterface's `export_to_phy` write
    /// (or `(1, n)`). All three hold the same contiguous elements.
    pub fn is_vector(&self) -> bool {
        match self.shape.as_slice() {
            [_] => true,
            [r, c] => *r == 1 || *c == 1,
            _ => false,
        }
    }
}

/// Numpy dtype tags we accept for the arrays Kilosort and SpikeInterface
/// emit. Backends typically downcast to a single in-memory type (e.g. spike
/// times always land as `u64`), so the decoder takes both `<f4`/`<f8`
/// equivalents and lets the caller resolve the conversion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NpyDtype {
    F32,
    F64,
    /// Old SpikeInterface phy exports store `amplitudes.npy` as int16.
    I16,
    I32,
    U32,
    I64,
    U64,
}

impl NpyDtype {
    /// Parse a numpy `descr` string. Accepts both numpy-canonical forms
    /// (`'<f4'`, `'<i8'`) and the bare aliases that occasionally appear in
    /// Kilosort outputs (`'i4'`, `'<i32'`).
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim() {
            "<f4" | "f4" | "<float32" | "float32" => Self::F32,
            "<f8" | "f8" | "<float64" | "float64" => Self::F64,
            "<i2" | "i2" | "<i16" | "i16" => Self::I16,
            "<i4" | "i4" | "<i32" | "i32" => Self::I32,
            "<u4" | "u4" | "<u32" | "u32" => Self::U32,
            "<i8" | "i8" | "<i64" | "i64" => Self::I64,
            "<u8" | "u8" | "<u64" | "u64" => Self::U64,
            other => bail!("unsupported numpy dtype {other}"),
        })
    }

    pub const fn size_bytes(self) -> usize {
        match self {
            Self::I16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }
}

/// One `memcpy` when the on-disk element type already is `T` and the
/// payload is aligned (numpy pads headers to 64 bytes, so real files are;
/// hand-rolled fixtures may not be and fall through to the per-element
/// decoder). `None` means "not applicable", never an error.
pub(crate) fn cast_fast<T: bytemuck::Pod>(
    bytes: &[u8],
    n: usize,
    same_type: bool,
) -> Option<Vec<T>> {
    if !same_type || bytes.len() < n * std::mem::size_of::<T>() {
        return None;
    }
    bytemuck::try_cast_slice::<u8, T>(&bytes[..n * std::mem::size_of::<T>()])
        .ok()
        .map(<[T]>::to_vec)
}

/// Decode `n` elements of `dtype` from `bytes`, applying `f` to each chunk.
/// Returns `Err` if the buffer is short.
fn decode_chunks<T>(
    bytes: &[u8],
    n: usize,
    dtype: NpyDtype,
    f: impl FnMut(&[u8]) -> T,
) -> Result<Vec<T>> {
    let elem = dtype.size_bytes();
    let need = n * elem;
    if bytes.len() < need {
        bail!("array truncated: have {} bytes, need {need}", bytes.len());
    }
    Ok(bytes[..need].chunks_exact(elem).map(f).collect())
}

pub fn read_header(path: &Path) -> Result<NpyHeader> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0u8; 6];
    f.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY" {
        bail!("not a .npy file: {}", path.display());
    }
    let mut ver = [0u8; 2];
    f.read_exact(&mut ver)?;

    let header_len = match ver[0] {
        1 => {
            let mut buf = [0u8; 2];
            f.read_exact(&mut buf)?;
            u16::from_le_bytes(buf) as u64
        }
        2 | 3 => {
            let mut buf = [0u8; 4];
            f.read_exact(&mut buf)?;
            u32::from_le_bytes(buf) as u64
        }
        v => bail!("unsupported .npy version {v}"),
    };

    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header)?;
    let header = std::str::from_utf8(&header)?
        .trim()
        .trim_end_matches('\0')
        .trim();

    let dtype = extract(header, "'descr':")?;
    let fortran_order = extract(header, "'fortran_order':")?;
    let shape_str = extract(header, "'shape':")?;

    let dtype = dtype.trim().trim_matches('\'').to_string();
    let fortran_order = fortran_order.trim() == "True";
    let shape = parse_shape(&shape_str)?;

    let data_offset = f.stream_position()?;
    Ok(NpyHeader {
        dtype,
        fortran_order,
        shape,
        data_offset,
    })
}

fn extract(header: &str, key: &str) -> Result<String> {
    let i = header
        .find(key)
        .ok_or_else(|| anyhow!("missing key {key} in header"))?;
    let rest = &header[i + key.len()..];
    // Value ends at the next top-level comma.
    let mut depth = 0i32;
    let mut end = rest.len();
    for (idx, c) in rest.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                end = idx;
                break;
            }
            _ => {}
        }
    }
    Ok(rest[..end].trim().to_string())
}

fn parse_shape(s: &str) -> Result<Vec<usize>> {
    let s = s.trim().trim_start_matches('(').trim_end_matches(')');
    s.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<usize>().map_err(Into::into))
        .collect()
}

/// Open a `.npy` file, parse its header, and map the file. The returned
/// map starts at the file head; `header.data_offset` is where the payload
/// begins (see [`payload`]). Mapping instead of reading keeps peak memory
/// at one copy: the decoded `Vec` is the only allocation.
fn read_payload_raw(path: &Path) -> Result<(NpyHeader, memmap2::Mmap)> {
    let header = read_header(path)?;
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: the file is opened read-only and sorrel never writes an npy it
    // is reading; concurrent external modification is a documented hazard
    // of every mmap-backed reader in this crate.
    let map =
        unsafe { memmap2::Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))?;
    if (map.len() as u64) < header.data_offset {
        bail!("{}: shorter than its header", path.display());
    }
    Ok((header, map))
}

pub(crate) fn read_payload(path: &Path) -> Result<(NpyHeader, memmap2::Mmap)> {
    let (header, map) = read_payload_raw(path)?;
    if header.fortran_order {
        bail!(
            "fortran-order arrays unsupported (file: {})",
            path.display()
        );
    }
    Ok((header, map))
}

/// The bytes after the header.
fn payload<'a>(h: &NpyHeader, map: &'a memmap2::Mmap) -> &'a [u8] {
    &map[h.data_offset as usize..]
}

/// Read a 1-D array of `f32`. Accepts `<f4` and `<f8` (downcast).
pub fn read_1d_f32(path: &Path) -> Result<Vec<f32>> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    if !h.is_vector() {
        bail!("expected 1-D array, got shape {:?}", h.shape);
    }
    decode_f32(&h, bytes, h.elem_count())
}

/// Read a 1-D array as `f64`. Accepts `<f8` and `<f4` (upcast); event times
/// in seconds lose millisecond precision in `f32` past a few hours.
pub fn read_1d_f64(path: &Path) -> Result<Vec<f64>> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    if !h.is_vector() {
        bail!("expected 1-D array, got shape {:?}", h.shape);
    }
    let n = h.elem_count();
    let dtype = NpyDtype::parse(&h.dtype)?;
    if let Some(v) = cast_fast::<f64>(bytes, n, dtype == NpyDtype::F64) {
        return Ok(v);
    }
    match dtype {
        NpyDtype::F64 => decode_chunks(bytes, n, dtype, |c| {
            f64::from_le_bytes(c.try_into().unwrap())
        }),
        NpyDtype::F32 => decode_chunks(bytes, n, dtype, |c| {
            f32::from_le_bytes(c.try_into().unwrap()) as f64
        }),
        d => bail!("unsupported float dtype {d:?}"),
    }
}

/// Read an N-D array of `f32` as a flat row-major buffer plus the original
/// shape. Phy's `pc_features.npy` is `(n_spikes, n_pcs, n_channels)` so
/// the existing 1-D / 2-D readers don't fit; this returns the shape verbatim
/// and lets the caller decide how to index.
pub fn read_npy_f32_flat(path: &Path) -> Result<(Vec<f32>, Vec<usize>)> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    let n: usize = h.shape.iter().product();
    let v = decode_f32(&h, bytes, n)?;
    Ok((v, h.shape))
}

/// Read an N-D array of `f32` (accepts `<f4` and `<f8`) as a flat C row-major
/// buffer plus the original shape, transparently transposing Fortran-order
/// (column-major) payloads into C row-major order.
pub fn read_npy_f32_row_major(path: &Path) -> Result<(Vec<f32>, Vec<usize>)> {
    let (h, map) = read_payload_raw(path)?;
    let bytes = payload(&h, &map);
    let n: usize = h
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("shape overflow in {}", path.display()))?;
    let raw = decode_f32(&h, bytes, n)?;
    if !h.fortran_order || h.shape.len() <= 1 || n == 0 {
        return Ok((raw, h.shape));
    }
    let rank = h.shape.len();
    let mut f_strides = vec![1usize; rank];
    for axis in 1..rank {
        f_strides[axis] = f_strides[axis - 1] * h.shape[axis - 1];
    }
    let mut out = vec![0.0f32; n];
    for (c_idx, dst) in out.iter_mut().enumerate() {
        let mut rem = c_idx;
        let mut f_idx = 0usize;
        for axis in (0..rank).rev() {
            let dim = h.shape[axis];
            let coord = rem % dim;
            rem /= dim;
            f_idx += coord * f_strides[axis];
        }
        *dst = raw[f_idx];
    }
    Ok((out, h.shape))
}

/// Same idea for `u32`-shaped integer arrays of any rank.
pub fn read_npy_u32_flat(path: &Path) -> Result<(Vec<u32>, Vec<usize>)> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    let n: usize = h.shape.iter().product();
    let v = decode_u32(&h, bytes, n)?;
    Ok((v, h.shape))
}

/// Read a 2-D array of `f32` as a flat row-major buffer plus the (rows, cols)
/// shape. Accepts `<f4` and `<f8`.
pub fn read_2d_f32(path: &Path) -> Result<(Vec<f32>, (usize, usize))> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    if h.shape.len() != 2 {
        bail!("expected 2-D array, got shape {:?}", h.shape);
    }
    let rows = h.shape[0];
    let cols = h.shape[1];
    let v = decode_f32(&h, bytes, rows * cols)?;
    Ok((v, (rows, cols)))
}

/// Read a 1-D array of unsigned 32-bit ints. Accepts `<i4`/`<u4`/`<i8`/`<u8`
/// (downcast where the value fits).
pub fn read_1d_u32(path: &Path) -> Result<Vec<u32>> {
    let (h, map) = read_payload(path)?;
    let bytes = payload(&h, &map);
    if !h.is_vector() {
        bail!("expected 1-D array, got shape {:?}", h.shape);
    }
    decode_u32(&h, bytes, h.elem_count())
}

fn decode_f32(h: &NpyHeader, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let dtype = NpyDtype::parse(&h.dtype)?;
    if let Some(v) = cast_fast::<f32>(bytes, n, dtype == NpyDtype::F32) {
        return Ok(v);
    }
    match dtype {
        NpyDtype::F32 => decode_chunks(bytes, n, dtype, |c| {
            f32::from_le_bytes(c.try_into().unwrap())
        }),
        NpyDtype::F64 => decode_chunks(bytes, n, dtype, |c| {
            f64::from_le_bytes(c.try_into().unwrap()) as f32
        }),
        // Integer arrays where floats are expected (int16 amplitudes, int64
        // channel positions from older exporters) widen losslessly enough.
        NpyDtype::I16 => decode_chunks(bytes, n, dtype, |c| {
            i16::from_le_bytes(c.try_into().unwrap()) as f32
        }),
        NpyDtype::I32 => decode_chunks(bytes, n, dtype, |c| {
            i32::from_le_bytes(c.try_into().unwrap()) as f32
        }),
        NpyDtype::U32 => decode_chunks(bytes, n, dtype, |c| {
            u32::from_le_bytes(c.try_into().unwrap()) as f32
        }),
        NpyDtype::I64 => decode_chunks(bytes, n, dtype, |c| {
            i64::from_le_bytes(c.try_into().unwrap()) as f32
        }),
        NpyDtype::U64 => decode_chunks(bytes, n, dtype, |c| {
            u64::from_le_bytes(c.try_into().unwrap()) as f32
        }),
    }
}

/// Write a 1-D `u32` array as an NPY 1.0 file, with `descr='<u4'`. Atomic
/// when `path`'s directory allows rename: writes to `<path>.tmp` first and
/// renames on success.
pub fn write_1d_u32_atomic(path: &Path, data: &[u32]) -> Result<()> {
    write_atomic(path, "<u4", &[data.len()], |f| {
        data.iter().try_for_each(|v| f.write_all(&v.to_le_bytes()))
    })
}

/// Write a 1-D `i32` array as an NPY 1.0 file, with `descr='<i4'`.
pub fn write_1d_i32_atomic(path: &Path, data: &[i32]) -> Result<()> {
    write_atomic(path, "<i4", &[data.len()], |f| {
        data.iter().try_for_each(|v| f.write_all(&v.to_le_bytes()))
    })
}

/// Write a 1-D `u64` array as an NPY 1.0 file, with `descr='<u8'`.
pub fn write_1d_u64_atomic(path: &Path, data: &[u64]) -> Result<()> {
    write_atomic(path, "<u8", &[data.len()], |f| {
        data.iter().try_for_each(|v| f.write_all(&v.to_le_bytes()))
    })
}

/// Write a C-order `f32` array of any `shape` as an NPY 1.0 file, with
/// `descr='<f4'`. `data.len()` must equal the product of `shape`.
pub fn write_f32_atomic(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    if shape.iter().product::<usize>() != data.len() {
        bail!(
            "{}: shape {shape:?} does not match {} elements",
            path.display(),
            data.len()
        );
    }
    write_atomic(path, "<f4", shape, |f| {
        data.iter().try_for_each(|v| f.write_all(&v.to_le_bytes()))
    })
}

fn with_tmp_suffix(path: &Path) -> std::path::PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".tmp");
    p.into()
}

/// Shared driver for the writers above: header + payload into
/// `<path>.tmp`, fsync, then rename over `path`.
fn write_atomic<F: FnOnce(&mut std::io::BufWriter<File>) -> std::io::Result<()>>(
    path: &Path,
    descr: &str,
    shape: &[usize],
    write_payload: F,
) -> Result<()> {
    let tmp = write_tmp(path, descr, shape, write_payload)?;
    crate::fsutil::replace_file(&tmp, path)
}

/// A `.npy` opened for row access in any dtype: rows are raw byte slices of
/// `prod(shape[1..]) * itemsize`, so they can be permuted or interleaved with
/// new rows without decoding (see [`write_rows_tmp`]).
pub struct NpyRows {
    pub descr: String,
    pub tail: Vec<usize>,
    pub n_rows: usize,
    row_bytes: usize,
    start: usize,
    map: memmap2::Mmap,
}

/// Element size in bytes from a numpy `descr` (`'<f4'` -> 4).
fn itemsize(descr: &str) -> Result<usize> {
    descr
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .parse()
        .map_err(|_| anyhow!("unsupported numpy dtype {descr}"))
}

impl NpyRows {
    pub fn open(path: &Path) -> Result<Self> {
        let (h, map) = read_payload(path)?;
        let (n_rows, tail) = h
            .shape
            .split_first()
            .ok_or_else(|| anyhow!("{}: a scalar has no rows", path.display()))?;
        let row_bytes = tail.iter().product::<usize>() * itemsize(&h.dtype)?;
        if map.len() < h.data_offset as usize + n_rows * row_bytes {
            bail!("{}: shorter than its header says", path.display());
        }
        Ok(Self {
            n_rows: *n_rows,
            tail: tail.to_vec(),
            row_bytes,
            start: h.data_offset as usize,
            descr: h.dtype,
            map,
        })
    }

    pub fn row(&self, i: usize) -> &[u8] {
        let at = self.start + i * self.row_bytes;
        &self.map[at..at + self.row_bytes]
    }

    /// `vals` as one row in this file's dtype (every dtype [`NpyDtype`]
    /// reads). Integer dtypes round to nearest and error when a value is
    /// out of range or not finite, rather than wrapping.
    pub fn encode(&self, vals: &[f32]) -> Result<Vec<u8>> {
        let dt = NpyDtype::parse(&self.descr)?;
        let mut out = Vec::with_capacity(vals.len() * dt.size_bytes());
        for &v in vals {
            let x = f64::from(v).round();
            // Half-open [MIN, MAX + 1): exact for every width (2^63 and 2^64
            // are powers of two), so `as` below never saturates.
            macro_rules! int {
                ($t:ty) => {{
                    let range = <$t>::MIN as f64..<$t>::MAX as f64 + 1.0;
                    ensure!(range.contains(&x), "{v} does not fit {}", self.descr);
                    out.extend_from_slice(&(x as $t).to_le_bytes());
                }};
            }
            match dt {
                NpyDtype::F32 => out.extend_from_slice(&v.to_le_bytes()),
                NpyDtype::F64 => out.extend_from_slice(&f64::from(v).to_le_bytes()),
                NpyDtype::I16 => int!(i16),
                NpyDtype::I32 => int!(i32),
                NpyDtype::U32 => int!(u32),
                NpyDtype::I64 => int!(i64),
                NpyDtype::U64 => int!(u64),
            }
        }
        Ok(out)
    }
}

/// Write `<path>.tmp` (fsynced, not renamed) with `descr`, shape
/// `(rows.len(), tail..)` and the given rows, every one `prod(tail) *
/// itemsize` bytes. The caller renames it into place.
pub fn write_rows_tmp<R: AsRef<[u8]>>(
    path: &Path,
    descr: &str,
    tail: &[usize],
    rows: impl ExactSizeIterator<Item = R>,
) -> Result<std::path::PathBuf> {
    let row_bytes = tail.iter().product::<usize>() * itemsize(descr)?;
    let shape: Vec<usize> = std::iter::once(rows.len())
        .chain(tail.iter().copied())
        .collect();
    write_tmp(path, descr, &shape, |f| {
        for r in rows {
            let r = r.as_ref();
            if r.len() != row_bytes {
                return Err(std::io::Error::other(format!(
                    "row of {} bytes, expected {row_bytes}",
                    r.len()
                )));
            }
            f.write_all(r)?;
        }
        Ok(())
    })
}

/// Everything [`write_atomic`] does except the final rename; returns the
/// fsynced `<path>.tmp`.
fn write_tmp<F: FnOnce(&mut std::io::BufWriter<File>) -> std::io::Result<()>>(
    path: &Path,
    descr: &str,
    shape: &[usize],
    write_payload: F,
) -> Result<std::path::PathBuf> {
    let shape = match shape {
        [n] => format!("({n},)"),
        dims => format!(
            "({})",
            dims.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // NPY 1.0 prelude: \x93NUMPY (6) + version (2) + header_len (2) + dict + \n.
    // Pad the dict so the prelude is a multiple of 64 bytes, matching the
    // numpy convention (and what our reader's tests expect for parity).
    let prelude_len = 6 + 2 + 2 + dict.len() + 1;
    let pad = (64 - (prelude_len % 64)) % 64;
    let mut header = dict.into_bytes();
    header.resize(header.len() + pad, b' ');
    header.push(b'\n');
    let header_len =
        u16::try_from(header.len()).context("npy v1 header longer than u16::MAX — switch to v2")?;

    let tmp = with_tmp_suffix(path);
    let file = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    let mut f = std::io::BufWriter::new(file);
    f.write_all(b"\x93NUMPY")?;
    f.write_all(&[1u8, 0u8])?;
    f.write_all(&header_len.to_le_bytes())?;
    f.write_all(&header)?;
    write_payload(&mut f)?;
    f.into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()
        .with_context(|| format!("fsync {}", tmp.display()))?;
    Ok(tmp)
}

fn decode_u32(h: &NpyHeader, bytes: &[u8], n: usize) -> Result<Vec<u32>> {
    let dtype = NpyDtype::parse(&h.dtype)?;
    if let Some(v) = cast_fast::<u32>(bytes, n, matches!(dtype, NpyDtype::I32 | NpyDtype::U32)) {
        return Ok(v);
    }
    match dtype {
        NpyDtype::I32 | NpyDtype::U32 => decode_chunks(bytes, n, dtype, |c| {
            u32::from_le_bytes(c.try_into().unwrap())
        }),
        NpyDtype::I64 | NpyDtype::U64 => decode_chunks(bytes, n, dtype, |c| {
            u64::from_le_bytes(c.try_into().unwrap()) as u32
        }),
        // Kilosort 4 writes `channel_shanks.npy` as float32: accept floats
        // that hold whole non-negative numbers, refuse anything else.
        NpyDtype::F32 | NpyDtype::F64 => decode_chunks(bytes, n, dtype, |c| match c.len() {
            4 => f32::from_le_bytes(c.try_into().unwrap()) as f64,
            _ => f64::from_le_bytes(c.try_into().unwrap()),
        })?
        .into_iter()
        .map(|x| {
            ((0.0..=u32::MAX as f64).contains(&x) && x.fract() == 0.0)
                .then_some(x as u32)
                .with_context(|| format!("{x} in a {dtype:?} id array is not a whole number"))
        })
        .collect(),
        d => bail!("unsupported integer dtype {d:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Write a minimal NPY 1.0 file with the supplied header dict and raw data.
    fn write_npy_v1(path: &Path, descr: &str, shape: &[usize], data: &[u8]) {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let inner: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", inner.join(", "))
        };
        let dict =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        // Pad header so total prelude is a multiple of 64 (NPY convention,
        // not strictly required by our parser but matches real files).
        let prelude_len = 6 + 2 + 2 + dict.len() + 1;
        let pad = (64 - (prelude_len % 64)) % 64;
        let mut header = dict.into_bytes();
        header.resize(header.len() + pad, b' ');
        header.push(b'\n');
        let header_len = header.len() as u16;

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(b"\x93NUMPY").unwrap();
        f.write_all(&[1u8, 0u8]).unwrap();
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(data).unwrap();
    }

    #[test]
    fn parse_1d_i64_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.npy");
        let data: Vec<u8> = (0u64..5).flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<i64", &[5], &data);

        let h = read_header(&p).unwrap();
        assert_eq!(h.dtype, "<i64");
        assert!(!h.fortran_order);
        assert_eq!(h.shape, vec![5]);
        assert_eq!(h.elem_count(), 5);
    }

    #[test]
    fn whole_float_ids_read_as_u32_fractions_refused() {
        // Kilosort 4's channel_shanks.npy is float32.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("shanks.npy");
        let data: Vec<u8> = [0f32, 0.0, 1.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_npy_v1(&p, "<f4", &[4], &data);
        assert_eq!(read_1d_u32(&p).unwrap(), vec![0, 0, 1, 3]);
        let data: Vec<u8> = [0f64, 1.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<f8", &[2], &data);
        assert!(read_1d_u32(&p).is_err());
        let data: Vec<u8> = [-1f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<f4", &[1], &data);
        assert!(read_1d_u32(&p).is_err());
    }

    #[test]
    fn parse_2d_shape() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("b.npy");
        write_npy_v1(&p, "<u32", &[2, 3], &[0u8; 24]);
        let h = read_header(&p).unwrap();
        assert_eq!(h.shape, vec![2, 3]);
        assert_eq!(h.elem_count(), 6);
    }

    #[test]
    fn column_vectors_read_as_1d_and_matrices_do_not() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("col.npy");
        let data: Vec<u8> = [7u32, 8, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<u4", &[3, 1], &data);
        assert_eq!(read_1d_u32(&p).unwrap(), vec![7, 8, 9]);
        write_npy_v1(&p, "<u4", &[1, 3], &data);
        assert_eq!(read_1d_u32(&p).unwrap(), vec![7, 8, 9]);
        let data: Vec<u8> = [1u32, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        write_npy_v1(&p, "<u4", &[2, 2], &data);
        assert!(read_1d_u32(&p).is_err());

        // Old SpikeInterface phy exports: int16 amplitudes as a column.
        let data: Vec<u8> = [-5i16, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<i2", &[2, 1], &data);
        assert_eq!(read_1d_f32(&p).unwrap(), vec![-5.0, 7.0]);
        // ... and int64 channel positions.
        let data: Vec<u8> = [16i64, -40].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<i8", &[1, 2], &data);
        assert_eq!(read_2d_f32(&p).unwrap(), (vec![16.0, -40.0], (1, 2)));
    }

    #[test]
    fn rejects_non_npy_files() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c.npy");
        std::fs::write(&p, b"not a numpy file at all").unwrap();
        assert!(read_header(&p).is_err());
    }

    #[test]
    fn data_offset_points_past_header() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("d.npy");
        let data: Vec<u8> = (0u64..3).flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<i64", &[3], &data);

        let h = read_header(&p).unwrap();
        let raw = std::fs::read(&p).unwrap();
        let payload = &raw[h.data_offset as usize..];
        assert_eq!(payload, data.as_slice());
    }

    #[test]
    fn write_then_read_u32_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("u32.npy");
        let data: Vec<u32> = vec![0, 1, 2, 1_000_000, u32::MAX, 17];
        write_1d_u32_atomic(&p, &data).unwrap();

        let read_back = read_1d_u32(&p).unwrap();
        assert_eq!(read_back, data);
    }

    #[test]
    fn write_then_read_i32_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("i32.npy");
        let data: Vec<i32> = vec![-1_000_000, -1, 0, 1, i32::MIN, i32::MAX];
        let as_u32: Vec<u32> = data.iter().map(|&v| v as u32).collect();
        write_1d_i32_atomic(&p, &data).unwrap();

        // i32 round-trips through u32 read since both are 32-bit LE.
        let h = read_header(&p).unwrap();
        assert_eq!(h.dtype, "<i4");
        assert_eq!(h.shape, vec![data.len()]);
        let read_back = read_1d_u32(&p).unwrap();
        assert_eq!(read_back, as_u32);
    }

    #[test]
    fn writer_atomicity_no_tmp_after_success() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("atomic.npy");
        write_1d_u32_atomic(&p, &[1, 2, 3]).unwrap();
        let names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| Some(e.ok()?.file_name().to_string_lossy().into_owned()))
            .collect();
        assert!(names.iter().any(|n| n == "atomic.npy"));
        assert!(!names.iter().any(|n| n.ends_with(".tmp")));
    }

    #[test]
    fn writer_overwrites_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("over.npy");
        write_1d_u32_atomic(&p, &[1, 2, 3]).unwrap();
        write_1d_u32_atomic(&p, &[100, 200]).unwrap();
        let read_back = read_1d_u32(&p).unwrap();
        assert_eq!(read_back, vec![100, 200]);
    }

    #[test]
    fn rejects_truncated_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("trunc.npy");
        // Header claims 100 elements but only 3 bytes of data follow.
        write_npy_v1(&p, "<f4", &[100], &[0u8, 0, 0]);
        assert!(read_1d_f32(&p).is_err());
    }

    #[test]
    fn rejects_unsupported_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("c8.npy");
        write_npy_v1(&p, "<c8", &[1], &[0u8; 8]);
        assert!(read_1d_f32(&p).is_err());
    }

    #[test]
    fn rejects_wrong_rank_for_1d_reader() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("rank.npy");
        write_npy_v1(&p, "<f4", &[2, 3], &[0u8; 24]);
        assert!(read_1d_f32(&p).is_err());
    }

    #[test]
    fn read_2d_f32_returns_correct_shape_and_values() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a2d.npy");
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<f4", &[2, 3], &bytes);

        let (flat, (rows, cols)) = read_2d_f32(&p).unwrap();
        assert_eq!((rows, cols), (2, 3));
        assert_eq!(flat, values);
    }

    #[test]
    fn read_npy_f32_flat_handles_3d_array() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a3d.npy");
        let values: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<f4", &[2, 3, 4], &bytes);

        let (flat, shape) = read_npy_f32_flat(&p).unwrap();
        assert_eq!(shape, vec![2, 3, 4]);
        assert_eq!(flat, values);
    }

    #[test]
    fn f64_input_downcasts_to_f32_on_read() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f64.npy");
        let values_f64: Vec<f64> = vec![1.5, -2.25, 3.125];
        let bytes: Vec<u8> = values_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_v1(&p, "<f8", &[3], &bytes);

        let read_back = read_1d_f32(&p).unwrap();
        for (got, want) in read_back.iter().zip(values_f64.iter()) {
            assert!((got - *want as f32).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_unsupported_npy_version() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("v9.npy");
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(b"\x93NUMPY").unwrap();
        f.write_all(&[9u8, 9u8]).unwrap();
        f.write_all(&[0u8; 64]).unwrap();
        assert!(read_header(&p).is_err());
    }

    #[test]
    fn rejects_nonexistent_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("missing.npy");
        assert!(read_1d_f32(&p).is_err());
    }

    #[test]
    fn parses_header_with_extra_whitespace() {
        // Real-world numpy headers vary; ours should tolerate leading/
        // trailing whitespace inside the dict.
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ws.npy");
        // Hand-craft a dict with extra spaces.
        let dict = "{   'descr':   '<f4'  ,  'fortran_order':  False  ,  'shape':  (3,)  ,  }";
        let prelude_len = 6 + 2 + 2 + dict.len() + 1;
        let pad = (64 - (prelude_len % 64)) % 64;
        let mut header = dict.as_bytes().to_vec();
        header.resize(header.len() + pad, b' ');
        header.push(b'\n');
        let header_len = header.len() as u16;
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(b"\x93NUMPY").unwrap();
        f.write_all(&[1u8, 0u8]).unwrap();
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        let data: Vec<u8> = [1.0_f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        f.write_all(&data).unwrap();
        drop(f);

        let v = read_1d_f32(&p).unwrap();
        assert_eq!(v, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn rejects_fortran_order_array() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.npy");
        // Manually build a fortran-order header.
        let dict = "{'descr': '<f4', 'fortran_order': True, 'shape': (4,), }";
        let prelude_len = 6 + 2 + 2 + dict.len() + 1;
        let pad = (64 - (prelude_len % 64)) % 64;
        let mut header = dict.as_bytes().to_vec();
        header.resize(header.len() + pad, b' ');
        header.push(b'\n');
        let header_len = header.len() as u16;
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(b"\x93NUMPY").unwrap();
        f.write_all(&[1u8, 0u8]).unwrap();
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&[0u8; 16]).unwrap();
        drop(f);

        // The 1-D reader uses the payload helper which rejects fortran order.
        assert!(read_1d_f32(&p).is_err());
    }

    #[test]
    fn read_1d_f32_handles_zero_length_array() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("empty.npy");
        write_npy_v1(&p, "<f4", &[0], &[]);
        let v = read_1d_f32(&p).unwrap();
        assert!(v.is_empty());
    }

    #[test]
    fn write_then_read_zero_length_array() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("empty.npy");
        write_1d_u32_atomic(&p, &[]).unwrap();
        let v = read_1d_u32(&p).unwrap();
        assert!(v.is_empty());
    }

    #[test]
    fn writer_produces_file_we_can_re_parse_header_for() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.npy");
        write_1d_u32_atomic(&p, &[7, 8, 9]).unwrap();
        let h = read_header(&p).unwrap();
        assert_eq!(h.dtype, "<u4");
        assert_eq!(h.shape, vec![3]);
        assert!(!h.fortran_order);
    }

    /// The cast fast path needs an aligned payload; a header that is not
    /// 64-padded makes `data_offset` odd and must fall through to the
    /// per-element decoder with the same result.
    #[test]
    fn unaligned_payload_decodes_like_aligned() {
        let dir = tempfile::tempdir().unwrap();
        let vals: Vec<f32> = (0..7).map(|i| i as f32 * 1.5 - 2.0).collect();
        let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let aligned = dir.path().join("a.npy");
        write_npy_v1(&aligned, "<f4", &[7], &data);

        // Same dict, padded to an odd header length.
        let dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (7,), }";
        let mut header = dict.as_bytes().to_vec();
        header.push(b' ');
        header.push(b'\n');
        assert!((10 + header.len()) % 2 == 1, "fixture must be unaligned");
        let unaligned = dir.path().join("u.npy");
        let mut f = std::fs::File::create(&unaligned).unwrap();
        f.write_all(b"\x93NUMPY\x01\x00").unwrap();
        f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&data).unwrap();

        assert_eq!(read_header(&aligned).unwrap().data_offset % 64, 0);
        assert_eq!(read_header(&unaligned).unwrap().data_offset % 2, 1);
        assert_eq!(read_1d_f32(&aligned).unwrap(), vals);
        assert_eq!(read_1d_f32(&unaligned).unwrap(), vals);

        let ints: Vec<u8> = [7u32, 8, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = dir.path().join("i.npy");
        write_npy_v1(&p, "<u4", &[3], &ints);
        assert_eq!(read_1d_u32(&p).unwrap(), vec![7, 8, 9]);
    }

    #[test]
    fn encode_every_integer_dtype_with_range_checks() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("r.npy");
        let enc = |descr: &str, vals: &[f32]| {
            write_npy_v1(&p, descr, &[1], &[0u8; 8]);
            NpyRows::open(&p).unwrap().encode(vals)
        };
        assert_eq!(
            enc("<i2", &[-5.0, 7.0]).unwrap(),
            [-5i16, 7].map(i16::to_le_bytes).concat()
        );
        assert_eq!(enc("<i8", &[-40.0]).unwrap(), (-40i64).to_le_bytes());
        assert_eq!(enc("<u8", &[3.0]).unwrap(), 3u64.to_le_bytes());
        assert_eq!(enc("<i4", &[-1.0]).unwrap(), (-1i32).to_le_bytes());
        assert!(enc("<i2", &[40000.0]).is_err());
        assert!(enc("<u4", &[-1.0]).is_err());
        assert!(enc("<u8", &[f32::NAN]).is_err());
        assert!(enc("<i8", &[9.3e18]).is_err()); // above i64::MAX
    }

    #[test]
    fn read_npy_f32_row_major_reads_fortran_2d_and_3d_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let write_fortran = |path: &Path, shape_str: &str, vals: &[f32]| {
            let dict = format!("{{'descr': '<f4', 'fortran_order': True, 'shape': {shape_str}, }}");
            let mut header = dict.into_bytes();
            while (10 + header.len() + 1) % 64 != 0 {
                header.push(b' ');
            }
            header.push(b'\n');
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(b"\x93NUMPY\x01\x00").unwrap();
            f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
            f.write_all(&header).unwrap();
            for v in vals {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        };

        // 2x3 row-major [[1,2,3],[4,5,6]] stored column-major as [1,4,2,5,3,6].
        let p2 = dir.path().join("f2d.npy");
        write_fortran(&p2, "(2, 3)", &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(read_npy_f32_flat(&p2).is_err());
        let (v2, s2) = read_npy_f32_row_major(&p2).unwrap();
        assert_eq!(s2, vec![2, 3]);
        assert_eq!(v2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // 2x2x3 array: out[(i*2 + j)*3 + k] = i*100 + j*10 + k
        let mut f_vals = vec![0.0f32; 12];
        let mut expected = vec![0.0f32; 12];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..3 {
                    let val = (i * 100 + j * 10 + k) as f32;
                    expected[(i * 2 + j) * 3 + k] = val;
                    f_vals[(k * 2 + j) * 2 + i] = val;
                }
            }
        }
        let p3 = dir.path().join("f3d.npy");
        write_fortran(&p3, "(2, 2, 3)", &f_vals);
        let (v3, s3) = read_npy_f32_row_major(&p3).unwrap();
        assert_eq!(s3, vec![2, 2, 3]);
        assert_eq!(v3, expected);
    }
}
