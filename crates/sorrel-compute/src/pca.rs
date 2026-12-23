//! Local principal component analysis of row-major features.

use crate::linalg::Sym;

/// One pass of covariance statistics, in memory quadratic in the row width.
/// Rows must be finite and have the width given to [`Self::new`].
pub struct PcaMoments {
    n: usize,
    origin: Vec<f32>,
    delta: Vec<f64>,
    sums: Vec<f64>,
    products: Sym,
}

impl PcaMoments {
    pub fn new(width: usize) -> Self {
        Self {
            n: 0,
            origin: Vec::new(),
            delta: vec![0.0; width],
            sums: vec![0.0; width],
            products: Sym::zeros(width),
        }
    }

    pub fn add(&mut self, row: &[f32]) {
        let width = self.sums.len();
        assert_eq!(row.len(), width);
        if self.n == 0 {
            self.origin.extend_from_slice(row);
        }
        self.n += 1;
        // Center on the first row before accumulating products to avoid
        // subtracting large DC offsets when forming the covariance.
        for ((delta, &x), &origin) in self.delta.iter_mut().zip(row).zip(&self.origin) {
            *delta = f64::from(x) - f64::from(origin);
        }
        for (i, (&x, sum)) in self.delta.iter().zip(&mut self.sums).enumerate() {
            *sum += x;
            let lower = &mut self.products.data[i * width..i * width + i + 1];
            for (product, &y) in lower.iter_mut().zip(&self.delta) {
                *product += x * y;
            }
        }
    }

    pub fn finish(mut self, n_components: usize) -> Option<PcaBasis> {
        let width = self.sums.len();
        let d_out = n_components.min(width);
        if self.n == 0 || d_out == 0 {
            return None;
        }
        let n = self.n as f64;
        let mean: Vec<_> = self.sums.into_iter().map(|x| x / n).collect();
        for (i, &mu) in mean.iter().enumerate() {
            for (j, &other) in mean[..=i].iter().enumerate() {
                let value = self.products.get(i, j) / n - mu * other;
                self.products.set(i, j, value);
                self.products.set(j, i, value);
            }
        }
        let trace: f64 = (0..width).map(|i| self.products.get(i, i)).sum();
        let vectors = if trace > 0.0 {
            // Make Jacobi's absolute convergence tolerance scale-independent.
            self.products.data.iter_mut().for_each(|x| *x /= trace);
            self.products.top_eigenvectors(d_out)
        } else {
            vec![vec![0.0; width]; d_out]
        };
        Some(PcaBasis {
            origin: self.origin,
            mean,
            vectors,
        })
    }
}

/// A fitted mean and leading eigenvectors, reusable for a second pass.
pub struct PcaBasis {
    origin: Vec<f32>,
    mean: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

impl PcaBasis {
    /// Append scores for one row to a row-major feature buffer.
    pub fn project(&self, row: &[f32], scores: &mut Vec<f32>) {
        assert_eq!(row.len(), self.mean.len());
        scores.extend(self.vectors.iter().map(|vector| {
            row.iter()
                .zip(&self.origin)
                .zip(&self.mean)
                .zip(vector)
                .map(|(((&x, &origin), &mean), &weight)| {
                    (f64::from(x) - f64::from(origin) - mean) * weight
                })
                .sum::<f64>() as f32
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_order_variance_and_reconstruct_a_rotated_cloud() {
        let data = [13.0, -4.0, 7.0, -10.0, 11.0, -8.0, 9.0, -6.0];
        let mut moments = PcaMoments::new(2);
        for row in data.as_chunks::<2>().0 {
            moments.add(row);
        }
        let basis = moments.finish(2).unwrap();
        let mut projected = Vec::new();
        for row in data.as_chunks::<2>().0 {
            basis.project(row, &mut projected);
        }
        let (scores, _) = projected.as_chunks::<2>();
        assert!((scores[0][0].abs() - 3.0 * std::f32::consts::SQRT_2).abs() < 1e-6);
        let dot: f32 = scores.iter().map(|z| z[0] * z[1]).sum();
        assert!(dot.abs() < 1e-6);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        // Use the known eigenvectors, choosing their signs from the scores.
        let sign1 = projected[0].signum();
        let sign2 = projected[5].signum();
        for (x, z) in data.as_chunks::<2>().0.iter().zip(scores) {
            assert!((10.0 + s * (sign1 * z[0] + sign2 * z[1]) - x[0]).abs() < 1e-6);
            assert!((-7.0 + s * (sign1 * z[0] - sign2 * z[1]) - x[1]).abs() < 1e-6);
        }
    }
}
