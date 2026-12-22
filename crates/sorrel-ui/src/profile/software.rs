//! Offscreen fallback for headless egui (no wgpu callback executor). Keep
//! memory proportional to pixels, not one egui shape per population spike.
use crate::wgpu_scene3d::Scene3d;
use crate::wgpu_trace::TraceCallback;
use egui::{Color32, ColorImage, Painter, Pos2, Rect};

fn ink(packed: u32) -> Color32 {
    let [r, g, b, a] = packed.to_le_bytes();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

fn target(painter: &Painter, rect: Rect) -> (ColorImage, f32) {
    let max = painter.ctx().input(|i| i.max_texture_side) as f32;
    let ppp = painter
        .pixels_per_point()
        .min(max / rect.width().max(rect.height()));
    let size = [rect.width(), rect.height()].map(|v| (v * ppp).round().max(1.0) as usize);
    (ColorImage::filled(size, Color32::TRANSPARENT), ppp)
}

fn disc(
    image: &mut ColorImage,
    center: Pos2,
    radius: i32,
    color: Color32,
    mut visible: impl FnMut(usize) -> bool,
) {
    let [w, h] = image.size;
    let (x, y) = (center.x.floor() as i32, center.y.floor() as i32);
    for j in (y - radius).max(0)..=(y + radius).min(h as i32 - 1) {
        for i in (x - radius).max(0)..=(x + radius).min(w as i32 - 1) {
            let idx = j as usize * w + i as usize;
            if (i - x).pow(2) + (j - y).pow(2) <= radius * radius && visible(idx) {
                image.pixels[idx] = image.pixels[idx].blend(color);
            }
        }
    }
}

fn line(
    image: &mut ColorImage,
    a: Pos2,
    b: Pos2,
    color: Color32,
    mut visible: impl FnMut(usize, f32) -> bool,
) {
    let d = b - a;
    let steps = d.x.abs().max(d.y.abs()).ceil().max(1.0);
    let [w, h] = image.size;
    for i in 0..=steps as usize {
        let t = i as f32 / steps;
        let p = a + t * d;
        if p.x >= 0.0 && p.y >= 0.0 && p.x < w as f32 && p.y < h as f32 {
            let idx = p.y as usize * w + p.x as usize;
            if visible(idx, t) {
                image.pixels[idx] = image.pixels[idx].blend(color);
            }
        }
    }
}

pub(crate) fn dots(
    painter: &Painter,
    rect: Rect,
    radius: f32,
    points: impl Iterator<Item = (Pos2, u32)>,
) {
    let (mut image, ppp) = target(painter, rect);
    let radius = (radius * ppp).round() as i32;
    // Clip the disc, not its center, just like the expanded wgpu quads.
    let bounds = rect.expand(radius as f32 / ppp);
    for (pos, packed) in points {
        if !bounds.contains(pos) {
            continue;
        }
        disc(
            &mut image,
            ((pos - rect.min) * ppp).to_pos2(),
            radius,
            ink(packed),
            |_| true,
        );
    }
    paint(painter, rect, image);
}

pub(crate) fn trace_image(painter: &Painter, rect: Rect, trace: &TraceCallback) {
    let (mut image, _) = target(painter, rect);
    let [w, h] = image.size.map(|s| s as f32);
    let color = Color32::from_gray((trace.color[0] * 255.0).round() as u8);
    for strip in trace
        .vertices
        .chunks_exact(trace.points_per_channel as usize)
    {
        let row = (strip[0].channel as f32 + 0.5) / trace.n_channels as f32;
        let mid = if trace.flip { 1.0 - row } else { row };
        let mut points = strip.iter().map(|v| {
            egui::pos2(
                (v.pos[0] - trace.t0) / trace.t_span * w,
                (mid + 0.5 * trace.amp_scale * v.pos[1]) * h,
            )
        });
        let mut a = points.next().unwrap();
        for b in points {
            line(&mut image, a, b, color, |_, _| true);
            a = b;
        }
    }
    paint(painter, rect, image);
}

/// Match the offscreen pass order: opaque depth for points, then lines and
/// translucent convex hulls tested against that depth. No GPU readback.
pub(crate) fn orbit_image(
    painter: &Painter,
    rect: Rect,
    scene: &Scene3d,
    m: [[f32; 4]; 4],
    radius: f32,
) {
    if scene.points.is_empty() && scene.lines.is_empty() && scene.tris.is_empty() {
        return;
    }
    let (mut image, ppp) = target(painter, rect);
    let [w, h] = image.size;
    let mut depth = vec![1.0; w * h];
    let project = |p: [f32; 3]| {
        let c = |r: usize| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
        let inv = c(3).recip();
        let z = c(2) * inv;
        (inv > 0.0 && (0.0..=1.0).contains(&z)).then(|| {
            (
                egui::pos2(
                    (0.5 + 0.5 * c(0) * inv) * w as f32,
                    (0.5 - 0.5 * c(1) * inv) * h as f32,
                ),
                z,
            )
        })
    };
    let radius = (radius * ppp).round() as i32;
    for point in scene.points.iter() {
        if let Some((pos, z)) = project(point.pos) {
            disc(&mut image, pos, radius, ink(point.color), |i| {
                if depth[i] < z {
                    return false;
                }
                depth[i] = z;
                true
            });
        }
    }
    for [a, b] in scene.lines.as_chunks::<2>().0 {
        if let (Some((p, z)), Some((q, end))) = (project(a.pos), project(b.pos)) {
            line(&mut image, p, q, ink(a.color), |i, t| {
                z + t * (end - z) <= depth[i]
            });
        }
    }
    for triangle in scene.tris.as_chunks::<3>().0 {
        let [Some((a, za)), Some((b, zb)), Some((c, zc))] = triangle.map(|v| project(v.pos)) else {
            continue;
        };
        let color = ink(triangle[0].color);
        let min = a.min(b).min(c);
        let max = a.max(b).max(c);
        let area = (b - a).rot90().dot(c - a);
        if area == 0.0 {
            continue;
        }
        for y in min.y as usize..(max.y.ceil() as usize).min(h) {
            for x in min.x as usize..(max.x.ceil() as usize).min(w) {
                let d = egui::pos2(x as f32 + 0.5, y as f32 + 0.5) - a;
                let u = d.rot90().dot(c - a) / area;
                let v = (b - a).rot90().dot(d) / area;
                let i = y * w + x;
                if u >= 0.0
                    && v >= 0.0
                    && u + v <= 1.0
                    && za + u * (zb - za) + v * (zc - za) <= depth[i]
                {
                    image.pixels[i] = image.pixels[i].blend(color);
                }
            }
        }
    }
    paint(painter, rect, image);
}

fn paint(painter: &Painter, rect: Rect, image: ColorImage) {
    let texture = painter
        .ctx()
        .load_texture("software plot", image, egui::TextureOptions::NEAREST);
    painter.image(
        texture.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}
