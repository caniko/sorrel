//! Tiny indexed raster. No system fonts, device, timestamps or random sampling.
use super::{cl, pc1, Handles, Plot, Session};
use flate2::{write::ZlibEncoder, Compression, Crc};
use serde_json::{json, Value};
use sorrel_io::{ClusterId, DataProvider};
use std::io::Write;

#[derive(Clone, Copy)]
pub(crate) struct PlotConfig {
    /// No implicit conversion from ADC counts (or sorter scalings) to volts.
    pub gain_to_uv: Option<f64>,
    pub censor_ms: f64,
}

#[derive(Clone, Copy)]
pub(crate) enum Cut {
    Time(f64),
    Amplitude(f64),
    Pc(Option<usize>, f64),
    Membership,
}

const W: usize = 640;
const H: usize = 480;
const INK: u8 = 1;
const GRID: u8 = 2;
const GREY: u8 = 3;
const BLUE: u8 = 4;
const RED: u8 = 5;
const ZONE: u8 = 8;
const GREEN: u8 = 9;
const PALETTE: [[u8; 3]; 13] = [
    [255, 255, 255],
    [18, 33, 54],
    [220, 228, 236],
    [147, 161, 178],
    [0, 114, 178],
    [213, 94, 0],
    [175, 217, 240],
    [255, 210, 165],
    [255, 240, 198],
    [0, 128, 95],
    [160, 68, 128],
    [0, 60, 110],
    [143, 49, 0],
];

struct Canvas(Vec<u8>);

impl Canvas {
    fn dot(&mut self, x: i32, y: i32, color: u8) {
        if (x as usize) < W && (y as usize) < H {
            self.0[y as usize * (W + 1) + x as usize + 1] = color;
        }
    }

    fn line(&mut self, x: i32, y: i32, u: i32, v: i32, color: u8) {
        let n = (u - x).abs().max((v - y).abs()).max(1);
        for k in 0..=n {
            self.dot(x + (u - x) * k / n, y + (v - y) * k / n, color);
        }
    }

    fn text(&mut self, mut x: i32, y: i32, text: &str, scale: i32, color: u8) {
        for ch in text.chars() {
            // Five columns, least significant bit at the top.
            let glyph: [u8; 5] = match ch {
                '0' => [62, 81, 73, 69, 62],
                '1' => [0, 66, 127, 64, 0],
                '2' => [98, 81, 73, 73, 70],
                '3' => [34, 65, 73, 73, 54],
                '4' => [24, 20, 18, 127, 16],
                '5' => [39, 69, 69, 69, 57],
                '6' => [60, 74, 73, 73, 48],
                '7' => [1, 113, 9, 5, 3],
                '8' => [54, 73, 73, 73, 54],
                '9' => [6, 73, 73, 41, 30],
                'A' => [126, 9, 9, 9, 126],
                'B' => [127, 73, 73, 73, 54],
                'C' => [62, 65, 65, 65, 34],
                'D' => [127, 65, 65, 65, 62],
                'E' => [127, 73, 73, 73, 65],
                'F' => [127, 9, 9, 9, 1],
                'G' => [62, 65, 73, 73, 122],
                'H' => [127, 8, 8, 8, 127],
                'I' => [0, 65, 127, 65, 0],
                'K' => [127, 8, 20, 34, 65],
                'L' => [127, 64, 64, 64, 64],
                'M' => [127, 2, 12, 2, 127],
                'N' => [127, 4, 8, 16, 127],
                'O' => [62, 65, 65, 65, 62],
                'P' => [127, 9, 9, 9, 6],
                'R' => [127, 9, 25, 41, 70],
                'S' => [38, 73, 73, 73, 50],
                'T' => [1, 1, 127, 1, 1],
                'U' => [63, 64, 64, 64, 63],
                'V' => [31, 32, 64, 32, 31],
                'W' => [63, 64, 56, 64, 63],
                'Y' => [3, 4, 120, 4, 3],
                'Z' => [97, 81, 73, 69, 67],
                'm' => [124, 4, 24, 4, 120],
                's' => [72, 84, 84, 84, 32],
                'µ' => [124, 32, 32, 32, 60],
                'e' => [56, 84, 84, 84, 24],
                '.' => [0, 96, 96, 0, 0],
                '-' => [8; 5],
                '/' => [64, 32, 16, 8, 4],
                '±' => [72, 72, 126, 72, 72],
                ':' => [0, 54, 54, 0, 0],
                _ => [0; 5],
            };
            for i in 0..5 * scale {
                for j in 0..7 * scale {
                    if glyph[(i / scale) as usize] & (1 << (j / scale)) != 0 {
                        self.dot(x + i, y + j, color);
                    }
                }
            }
            x += 6 * scale;
        }
    }

    fn png(&self) -> std::io::Result<Vec<u8>> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8; 4], data: &[u8]| {
            let mut crc = Crc::new();
            crc.update(kind);
            crc.update(data);
            bytes.extend_from_slice(&(data.len() as u32).to_be_bytes());
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(data);
            bytes.extend_from_slice(&crc.sum().to_be_bytes());
        };
        let mut header = [0; 13];
        header[..4].copy_from_slice(&(W as u32).to_be_bytes());
        header[4..8].copy_from_slice(&(H as u32).to_be_bytes());
        header[8..10].copy_from_slice(&[8, 3]);
        chunk(b"IHDR", &header);
        chunk(b"PLTE", PALETTE.as_flattened());
        let mut stream = ZlibEncoder::new(Vec::new(), Compression::default());
        stream.write_all(&self.0)?;
        chunk(b"IDAT", &stream.finish()?);
        chunk(b"IEND", &[]);
        Ok(bytes)
    }
}

#[derive(Clone, Copy)]
struct Scale(f64, f64);
impl Scale {
    fn fit(values: impl Iterator<Item = f64>) -> Self {
        let (lo, hi) = values
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        if lo > hi {
            return Self(0., 1.);
        }
        let pad = if hi == lo {
            lo.abs().max(1.) * 0.1
        } else {
            (hi - lo) * 0.05
        };
        Self(lo - pad, hi + pad)
    }
    fn map(self, value: f64, start: i32, len: i32) -> i32 {
        start
            + (((value - self.0) / (self.1 - self.0)).clamp(0., 1.) * f64::from(len)).round() as i32
    }
}

fn number(x: f64) -> String {
    if x == 0. {
        "0".into()
    } else if !(0.01..10000.).contains(&x.abs()) {
        format!("{x:.1e}")
    } else if x.abs() >= 100. {
        format!("{x:.0}")
    } else {
        format!("{x:.2}")
    }
}

const DX: i32 = 248;
const DY: i32 = 160;
struct Panel {
    x: i32,
    y: i32,
    xs: Scale,
    ys: Scale,
}
impl Panel {
    fn point(&self, x: f64, y: f64) -> (i32, i32) {
        (self.xs.map(x, self.x, DX), self.ys.map(y, self.y, -DY))
    }
    fn axes(&self, img: &mut Canvas, title: &str, log: bool) {
        let (x, y) = (self.x, self.y);
        img.text(x - 38, y - DY - 27, title, 2, INK);
        for i in 0..=4 {
            let t = f64::from(i) / 4.;
            let (u, v) = (x + i * DX / 4, y - i * DY / 4);
            img.line(u, y - DY, u, y + 3, if i == 0 { INK } else { GRID });
            img.line(x - 3, v, x + DX, v, if i == 0 { INK } else { GRID });
            let xv = self.xs.0 + t * (self.xs.1 - self.xs.0);
            let label = if log {
                number(10f64.powf(xv))
            } else {
                number(xv)
            };
            img.text(u - 3 * label.len() as i32, y + 8, &label, 1, INK);
            let label = number(self.ys.0 + t * (self.ys.1 - self.ys.0));
            img.text(x - 6 * label.len() as i32 - 6, v - 3, &label, 1, INK);
        }
    }
    fn vertical(&self, img: &mut Canvas, at: f64, color: u8) {
        let u = self.xs.map(at, self.x, DX);
        for v in (self.y - DY..self.y).step_by(5) {
            img.line(u, v, u, v + 2, color);
        }
    }
}

const BINS: usize = 40;
struct Group {
    id: ClusterId,
    n: usize,
    hist: [usize; BINS],
    sampled: Vec<(usize, f64)>,
    waves: Vec<[f64; 2]>, // sum and sum of squares in sample-major order
}

fn log_lag(ms: f64) -> f64 {
    ms.clamp(0.1, 1000.).log10()
}

/// Strata span the *part*, not the whole donor: a small proposed tail gets
/// the same opportunity for waveform inspection as the majority.
fn group<P: DataProvider>(
    s: &Session<P>,
    c: ClusterId,
    part: Option<(&[u32], bool)>,
    sr: f64,
    pre: usize,
    len: usize,
) -> Group {
    let times = s.spike_times(c);
    let n = part.map_or(times.len(), |(idx, moved)| {
        if moved {
            idx.len()
        } else {
            times.len() - idx.len()
        }
    });
    let mut g = Group {
        id: c,
        n,
        hist: [0; BINS],
        sampled: Vec::new(),
        waves: Vec::new(),
    };
    let p = &s.provider;
    let nc = p.n_channels() as usize;
    let raw = p.has_trace()
        && p.stored_snippet_window().is_none()
        && (1..=4096).contains(&nc)
        && nc * len <= 500_000;
    let count = if raw {
        n.min(192).min(12_000_000 / (nc * len))
    } else {
        0
    };
    let request = crate::raw_waveform::snippet_requests(p, pre, len as u32);
    let mut windows = Vec::with_capacity(count);
    let mut cursor = 0;
    let mut j = 0;
    let mut k = 0;
    let mut last = None::<u64>;
    let span = s.unit_span(c);
    let mut intervals = span.intervals().peekable();
    for (i, &time) in times.iter().enumerate() {
        if let Some((idx, moved)) = part {
            let hit = idx.get(cursor) == Some(&(i as u32));
            cursor += usize::from(hit);
            if hit != moved {
                continue;
            }
        }
        if k < count && j == ((2 * k + 1) * n) / (2 * count) {
            if let Some(w) = request(time) {
                windows.push((i, w));
            }
            k += 1;
        }
        j += 1;
        while intervals.peek().is_some_and(|&(_, end)| time >= end) {
            intervals.next();
            last = None;
        }
        if !intervals.peek().is_some_and(|&(start, _)| time >= start) {
            continue;
        }
        if let Some(prev) = last {
            let lag = (time.0 - prev) as f64 * 1000. / sr;
            if lag <= 1000. {
                g.hist[(((log_lag(lag) + 1.) * 10.) as usize).min(BINS - 1)] += 1;
            }
        }
        last = Some(time.0);
    }
    p.prefetch(&windows.iter().map(|&(_, w)| w).collect::<Vec<_>>());
    for (i, (start, _)) in windows {
        let Ok(t) = p.read_trace(start, len as u32) else {
            continue;
        };
        if t.start != start || t.n_channels as usize != nc || t.samples.len() != len * nc {
            continue;
        }
        let v = t.samples.to_f32_centred();
        if !v.iter().all(|x| x.is_finite()) {
            continue;
        }
        if g.waves.is_empty() {
            g.waves.resize(v.len(), [0.; 2]);
        }
        let mut peak = 0f64;
        for ch in 0..nc {
            let baseline = (pre / 2).max(1);
            let dc = (0..baseline)
                .map(|t| f64::from(v[t * nc + ch]))
                .sum::<f64>()
                / baseline as f64;
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for t in 0..len {
                let a = f64::from(v[t * nc + ch]) - dc;
                let sums = &mut g.waves[t * nc + ch];
                sums[0] += a;
                sums[1] += a * a;
                lo = lo.min(a);
                hi = hi.max(a);
            }
            peak = peak.max(hi - lo);
        }
        g.sampled.push((i, peak));
    }
    g
}

fn waveforms(
    img: &mut Canvas,
    groups: &[Group],
    nc: usize,
    len: usize,
    pre: usize,
    sr: f64,
    cfg: PlotConfig,
) -> Vec<usize> {
    let gain = cfg.gain_to_uv.unwrap_or(1.);
    let unit = if cfg.gain_to_uv.is_some() {
        "µV"
    } else {
        "ADC"
    };
    img.text(12, 34, &format!("A MEAN ± SD  {unit} / ms"), 2, INK);
    if groups.iter().all(|g| g.waves.is_empty()) {
        img.text(50, 130, "NO COMPLETE RAW WINDOWS", 1, GREY);
        return vec![];
    }
    let mut peaks: Vec<_> = (0..nc)
        .map(|ch| {
            let ptp = groups
                .iter()
                .filter(|g| !g.waves.is_empty())
                .map(|g| {
                    let (lo, hi) = g
                        .waves
                        .chunks_exact(nc)
                        .map(|r| r[ch][0])
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), a| {
                            (lo.min(a), hi.max(a))
                        });
                    (hi - lo) / g.sampled.len() as f64
                })
                .fold(0., f64::max);
            (ch, ptp)
        })
        .collect();
    peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let channels: Vec<_> = peaks.iter().take(4).map(|a| a.0).collect();
    let moments = |g: &Group, ch: usize, i: usize| {
        let [sum, sq] = g.waves[i * nc + ch];
        let n = g.sampled.len() as f64;
        let m = sum / n;
        (gain * m, gain * (sq / n - m * m).max(0.).sqrt())
    };
    let mut max = 0f64;
    for g in groups.iter().filter(|g| !g.waves.is_empty()) {
        for &ch in &channels {
            for i in 0..len {
                let (m, sd) = moments(g, ch, i);
                max = max.max(m.abs() + sd);
            }
        }
    }
    max = max.max(f64::EPSILON);
    let x = |i: usize| 54 + (i * 244 / (len - 1)) as i32;
    for (j, &ch) in channels.iter().enumerate() {
        let y = 77 + 42 * j as i32;
        img.line(54, y, 298, y, GRID);
        img.line(x(pre), y - 20, x(pre), y + 20, GRID);
        img.text(4, y - 4, &format!("CH{ch}"), 1, INK);
        for bands in [true, false] {
            for (k, g) in groups
                .iter()
                .enumerate()
                .filter(|(_, g)| !g.waves.is_empty())
            {
                let v = |a: f64| y - (a / max * 19.).round() as i32;
                let (mut last, mut spread) = moments(g, ch, 0);
                for i in 1..len {
                    let (m, sd) = moments(g, ch, i);
                    let (u, w) = (x(i - 1), x(i));
                    if bands {
                        // Interpolate the envelope, including at low sample rates.
                        for col in u..=w {
                            let t = f64::from(col - u) / f64::from((w - u).max(1));
                            let mean = last + (m - last) * t;
                            let half = spread + (sd - spread) * t;
                            img.line(col, v(mean - half), col, v(mean + half), BLUE + 2 + k as u8);
                        }
                    } else {
                        img.line(u, v(last), w, v(m), BLUE + k as u8);
                    }
                    (last, spread) = (m, sd);
                }
            }
        }
    }
    img.line(49, 58, 49, 77, INK);
    img.text(4, 54, &number(max), 1, INK);
    for i in [0, pre, len - 1] {
        img.text(
            x(i) - 10,
            229,
            &number((i as f64 - pre as f64) * 1000. / sr),
            1,
            INK,
        );
    }
    channels
}

fn histogram(img: &mut Canvas, groups: &[Group], rp: f64, censor: f64) {
    let max = groups.iter().flat_map(|g| g.hist).max().unwrap_or(0).max(1) as f64;
    let b = Panel {
        x: 369,
        y: 221,
        xs: Scale(-1., 3.),
        ys: Scale(0., max),
    };
    for x in b.x..=b.point(log_lag(rp), 0.).0 {
        img.line(x, b.y - DY, x, b.y, ZONE);
    }
    b.axes(img, "B ISI  N / LOG ms", true);
    for (k, g) in groups.iter().enumerate() {
        for (i, &n) in g.hist.iter().enumerate().filter(|(_, n)| **n != 0) {
            let (u, v) = b.point(-1. + i as f64 / 10., n as f64);
            let start = u + 1 + k as i32 * 3;
            for x in start..start + if groups.len() == 1 { 4 } else { 2 } {
                img.line(x, b.y - 1, x, v, BLUE + k as u8);
            }
        }
    }
    b.vertical(img, log_lag(censor), GREEN);
    b.vertical(img, log_lag(rp), INK);
    img.text(359, 244, &format!("TC {} ms", number(censor)), 1, GREEN);
    img.text(495, 244, &format!("TR {} ms", number(rp)), 1, INK);
}

/// Apply the same column selection and donor z-scores as `proposers::whiten`
/// to context units too. Independently whitened clusters have incomparable PCs.
fn projection<P: DataProvider>(
    s: &Session<P>,
    c: ClusterId,
    axis: Option<usize>,
) -> Result<impl Fn(u32) -> f64 + '_, String> {
    let rows = s.cluster_index().global_indices(c);
    let (features, d) =
        super::cluster_feature_space(s, c, rows).ok_or("PC features unavailable")?;
    let weights = if let Some(j) = axis {
        if j >= d {
            return Err("stale PC coordinate".into());
        }
        let mut w = vec![0.; d];
        w[j] = 1.;
        w
    } else {
        pc1(&features, d)
    };
    let mut cols = Vec::new();
    for ch in s.best_channels(&[c]).into_iter().take(3) {
        for pc in 0..s.pc_shape().0.min(3) {
            let values = || {
                rows.iter()
                    .filter_map(|&r| s.pc_feature(r, ch, pc))
                    .filter(|x| x.is_finite())
                    .map(f64::from)
            };
            let n = values().count();
            if n < 2 || n * 2 < rows.len() {
                continue;
            }
            let mean = values().sum::<f64>() / n as f64;
            let var = values().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            if var > 1e-12 {
                cols.push((ch, pc, mean, var.sqrt()));
            }
        }
    }
    if cols.len() != d {
        return Err("PC feature layout changed".into());
    }
    Ok(move |r| {
        let mut sum = 0f32;
        let mut observed = false;
        for (&(ch, pc, mean, sd), w) in cols.iter().zip(&weights) {
            if let Some(x) = s.pc_feature(r, ch, pc).filter(|x| x.is_finite()) {
                observed = true;
                sum += ((f64::from(x) - mean) / sd) as f32 * w;
            }
        }
        if observed {
            f64::from(sum)
        } else {
            f64::NAN
        }
    })
}

fn scatter(img: &mut Canvas, panel: &Panel, sets: &[Vec<(f64, f64)>]) {
    for (k, points) in sets.iter().enumerate() {
        let color = [GREY, BLUE, RED][k];
        for &(x, y) in points {
            if !(panel.xs.0..=panel.xs.1).contains(&x) || !(panel.ys.0..=panel.ys.1).contains(&y) {
                continue;
            }
            let (u, v) = panel.point(x, y);
            let old = img.0[v as usize * (W + 1) + u as usize + 1];
            let c = match (old, color) {
                (BLUE | 11, BLUE) => 11,
                (RED | 12, RED) => 12,
                (BLUE | 11 | 10, RED) => 10,
                _ => color,
            };
            img.dot(u, v, c);
            if k > 0 {
                img.dot(u + 1, v, c);
                img.dot(u, v + 1, c);
            }
        }
    }
}

pub(crate) fn render_plot<P: DataProvider>(
    s: &Session<P>,
    handles: &Handles,
    plot: &Plot,
    cut: Cut,
    cfg: PlotConfig,
) -> Result<(Value, Vec<u8>), String> {
    let sr = f64::from(s.provider.sample_rate());
    if cfg
        .gain_to_uv
        .is_some_and(|gain| !gain.is_finite() || gain <= 0. || gain > 1e12)
        || !(0.1..=1000.).contains(&cfg.censor_ms)
    {
        return Err(
            "invalid server plot calibration: positive gain and 0.1..1000 ms censor required"
                .into(),
        );
    }
    if !(1000.0..=1_000_000.).contains(&sr) {
        return Err("plot needs a sample rate in 1 kHz..1 MHz".into());
    }
    let pre = (0.001 * sr).round() as usize;
    let len = pre + (0.002 * sr).round() as usize + 1;
    let mut moved = Vec::new();
    let (ids, handle) = match plot {
        Plot::Unit(c) => (vec![cl(s, *c)?], None),
        Plot::Merge(a, b) => (vec![cl(s, *a)?, cl(s, *b)?], None),
        Plot::Split(h) => {
            let (c, idx, _) = handles.resolve_split(s, h)?;
            moved = idx;
            moved.sort_unstable();
            (vec![c, c], Some(h))
        }
    };
    let groups: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(k, &c)| {
            group(
                s,
                c,
                handle.map(|_| (moved.as_slice(), k == 1)),
                sr,
                pre,
                len,
            )
        })
        .collect();
    let mut img = Canvas(vec![0; (W + 1) * H]);
    for (k, g) in groups.iter().enumerate() {
        let label = if handle.is_some() {
            ["KEEP", "MOVE"][k]
        } else {
            "UNIT"
        };
        img.text(
            12 + 320 * k as i32,
            6,
            &format!("{label} {} N {}", g.id.0, g.n),
            2,
            BLUE + k as u8,
        );
    }
    let channels = waveforms(
        &mut img,
        &groups,
        s.provider.n_channels() as usize,
        len,
        pre,
        sr,
        cfg,
    );
    let rp = f64::from(s.refractory().fixed_ms);
    histogram(&mut img, &groups, rp, cfg.censor_ms);
    let pc = match cut {
        Cut::Pc(axis, _) => Some(projection(s, ids[0], axis)?),
        _ => None,
    };
    let best = s.best_channels(&ids);
    let mut neighbors: Vec<_> = (0..s.n_clusters())
        .map(ClusterId)
        .filter(|c| !ids.contains(c) && !s.spike_times(*c).is_empty())
        .collect();
    neighbors.sort_by_cached_key(|&c| {
        (
            std::cmp::Reverse(
                s.best_channels(&[c])
                    .iter()
                    .take(4)
                    .filter(|ch| best.iter().take(4).any(|x| x == *ch))
                    .count(),
            ),
            c.0,
        )
    });
    neighbors.truncate(4);
    let has_amp = ids
        .iter()
        .all(|&c| s.spike_amplitudes(c).len() == s.spike_times(c).len());
    let shared = if s.pc_shape().0 < 2 {
        None
    } else if let Plot::Merge(_, b) = plot {
        let other = s.best_channels(&[ClusterId(*b)]);
        best.iter().copied().find(|ch| other.contains(ch))
    } else {
        best.first().copied()
    };
    let (axis, boundary) = match cut {
        Cut::Time(t) => ("TIME s", Some(t)),
        Cut::Amplitude(a) => ("AMP", Some(a)),
        Cut::Pc(_, x) => ("PC", Some(x)),
        Cut::Membership if shared.is_some() => ("PC1", None),
        Cut::Membership if has_amp => ("AMP", None),
        Cut::Membership => ("TIME s", None),
    };
    let y_axis = if shared.is_some() {
        "PC2"
    } else if axis != "AMP" && has_amp {
        "AMP"
    } else if axis == "AMP" && matches!(plot, Plot::Merge(..)) {
        "TIME s"
    } else {
        "LOG ISI ms"
    };
    let mut sets = vec![Vec::new(); groups.len() + 1];
    let mut centers = [(0., 0., 0usize); 2];
    let merge = matches!(plot, Plot::Merge(..));
    let mut drift = vec![Vec::new(); groups.len() + 1];
    let raw = groups.iter().all(|g| !g.sampled.is_empty());
    for (k, g) in groups.iter().enumerate() {
        if raw {
            drift[k + 1].extend(g.sampled.iter().map(|&(i, a)| {
                (
                    s.spike_times(g.id)[i].0 as f64 / sr,
                    a * cfg.gain_to_uv.unwrap_or(1.),
                )
            }));
        }
    }
    for (&c, base) in neighbors.iter().map(|c| (c, 0)).chain(
        ids.iter()
            .take(if handle.is_some() { 1 } else { ids.len() })
            .enumerate()
            .map(|(k, c)| (c, k + 1)),
    ) {
        let times = s.spike_times(c);
        let amps = s.spike_amplitudes(c);
        let rows = s.cluster_index().global_indices(c);
        // Stratify each half separately: a periodic stride over the combined
        // train can erase an entire alternating subcluster.
        let mut seen = [0usize; 3];
        let mut cursor = 0;
        for i in 0..times.len() {
            let hit = base != 0 && moved.get(cursor) == Some(&(i as u32));
            cursor += usize::from(hit);
            let part = base + usize::from(hit);
            let step = if part == 0 {
                times.len().div_ceil(128)
            } else {
                groups[part - 1].n.div_ceil(4096)
            };
            seen[part] += 1;
            let sampled = (seen[part] - 1).is_multiple_of(step);
            if !sampled && (part == 0 || !merge) {
                continue;
            }
            let sec = times[i].0 as f64 / sr;
            let amp = amps.get(i).copied().map(f64::from).unwrap_or(f64::NAN);
            let feature = |j| {
                shared
                    .and_then(|ch| s.pc_feature(rows[i], ch, j))
                    .map(f64::from)
                    .unwrap_or(f64::NAN)
            };
            let x = match axis {
                "TIME s" => sec,
                "AMP" => amp,
                "PC1" => feature(0),
                _ => pc.as_ref().map_or(f64::NAN, |f| f(rows[i])),
            };
            let y = match y_axis {
                "PC2" => feature(1),
                "AMP" => amp,
                "TIME s" => sec,
                _ if i != 0 => log_lag((times[i].0 - times[i - 1].0) as f64 * 1000. / sr),
                _ => f64::NAN,
            };
            if x.is_finite() && y.is_finite() {
                if sampled {
                    sets[part].push((x, y));
                }
                if merge && part != 0 {
                    let (sx, sy, n) = &mut centers[part - 1];
                    *sx += x;
                    *sy += y;
                    *n += 1;
                }
            }
            if sampled && !raw && base != 0 && amp.is_finite() {
                drift[part].push((sec, amp));
            }
        }
    }
    let centroids = centers.map(|(x, y, n)| (n > 0).then(|| (x / n as f64, y / n as f64)));
    let c = Panel {
        x: 50,
        y: 451,
        xs: Scale::fit(
            sets[1..]
                .iter()
                .flatten()
                .map(|p| p.0)
                .chain(boundary)
                .chain(centroids.iter().flatten().map(|p| p.0)),
        ),
        ys: Scale::fit(
            sets[1..]
                .iter()
                .flatten()
                .map(|p| p.1)
                .chain(centroids.iter().flatten().map(|p| p.1)),
        ),
    };
    c.axes(&mut img, &format!("C {y_axis} / {axis}"), false);
    scatter(&mut img, &c, &sets);
    for (k, point) in centroids.iter().enumerate() {
        let Some(&(x, y)) = point.as_ref() else {
            continue;
        };
        let (u, v) = c.point(x, y);
        for off in [-1, 1, 0] {
            let color = if off == 0 { 11 + k as u8 } else { 0 };
            img.line(u - 6, v + off, u + 6, v + off, color);
            img.line(u + off, v - 6, u + off, v + 6, color);
        }
    }
    if let Some(x) = boundary {
        c.vertical(&mut img, x, INK);
    }
    let span = s.combined_unit_span(ids.iter().copied());
    let d = Panel {
        x: 369,
        y: 451,
        xs: Scale(
            span.start.0 as f64 / sr,
            span.end.0.max(span.start.0.saturating_add(1)) as f64 / sr,
        ),
        ys: Scale::fit(drift.iter().flatten().map(|p| p.1).chain([0.])),
    };
    let unit = if !raw {
        "SORTER"
    } else if cfg.gain_to_uv.is_some() {
        "µV"
    } else {
        "ADC"
    };
    d.axes(&mut img, &format!("D AMP {unit} / TIME s"), false);
    scatter(&mut img, &d, &drift);
    if drift.iter().all(Vec::is_empty) {
        img.text(390, 375, "NO AMPLITUDES", 2, INK);
    }
    let png = img.png().map_err(|e| e.to_string())?;
    let caption = json!({"units":ids,"split_handle":handle,"head":s.head(),"version":format!("{:016x}",s.version()),
        "colors":if handle.is_some(){"blue kept, vermilion moved"}else{"blue first, vermilion second"},
        "A":{"raw_dc_only_channels":channels,"windows":groups.iter().map(|g|g.sampled.len()).collect::<Vec<_>>(),"gain_to_uv":cfg.gain_to_uv},
        "B":{"isi_ms":"0..1000; <=0.1 pooled","refractory_ms":rp,"censor_ms":cfg.censor_ms},
        "C":{"x":axis,"y":y_axis,"cut":boundary,"grey_neighbors":neighbors,"centroids":merge.then_some(centroids),"marks":match plot {Plot::Merge(..)=>"+ centroids",Plot::Split(_) if boundary.is_none()=>"membership colors; no assumed linear cut",_=>"density"}},
        "D":{"amplitude":if raw {"sampled raw peak-to-peak"} else {"stored scalings"},"unit":unit},"png_bytes":png.len()});
    Ok((caption, png))
}
