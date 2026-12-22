//! Tiny linear-algebra helpers for feature analysis and clustering.
//!
//! We deliberately avoid pulling in `nalgebra` or `ndarray` here: the
//! feature subspaces we operate on are small (typically d=3–6 PCs on the
//! peak channel), so closed-form / Gauss-Jordan is faster than a generic
//! matrix library and lets the rest of the workspace stay dependency-free.

/// Symmetric `d × d` matrix stored row-major as a flat `Vec<f64>`. We keep
/// it as `f64` internally (covariance accumulators benefit from the extra
/// precision) and convert at the boundary.
#[derive(Clone, Debug)]
pub struct Sym {
    pub d: usize,
    pub data: Vec<f64>,
}

impl Sym {
    pub fn zeros(d: usize) -> Self {
        Self {
            d,
            data: vec![0.0; d * d],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.d + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.d + c] = v;
    }

    /// Add `lambda` to the diagonal — Tikhonov regularisation, used to make
    /// rank-deficient covariance invertible.
    pub fn ridge(&mut self, lambda: f64) {
        for i in 0..self.d {
            let v = self.get(i, i);
            self.set(i, i, v + lambda);
        }
    }

    /// The `k` unit eigenvectors with the largest eigenvalues, largest
    /// first (cyclic Jacobi). Sign is fixed so each vector's largest-|v|
    /// entry is negative, matching the trough-first convention of spike
    /// snippets. Cost is O(d³) per sweep; fine for snippet lengths (~90).
    pub fn top_eigenvectors(&self, k: usize) -> Vec<Vec<f64>> {
        let d = self.d;
        let mut a = self.data.clone();
        let mut v = vec![0.0_f64; d * d];
        for i in 0..d {
            v[i * d + i] = 1.0;
        }
        for _sweep in 0..64 {
            let off: f64 = (0..d)
                .flat_map(|p| ((p + 1)..d).map(move |q| (p, q)))
                .map(|(p, q)| a[p * d + q] * a[p * d + q])
                .sum();
            if off < 1e-22 {
                break;
            }
            for p in 0..d {
                for q in (p + 1)..d {
                    let apq = a[p * d + q];
                    if apq.abs() < 1e-300 {
                        continue;
                    }
                    let theta = (a[q * d + q] - a[p * d + p]) / (2.0 * apq);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for r in 0..d {
                        let (arp, arq) = (a[r * d + p], a[r * d + q]);
                        a[r * d + p] = c * arp - s * arq;
                        a[r * d + q] = s * arp + c * arq;
                    }
                    for r in 0..d {
                        let (apr, aqr) = (a[p * d + r], a[q * d + r]);
                        a[p * d + r] = c * apr - s * aqr;
                        a[q * d + r] = s * apr + c * aqr;
                    }
                    for r in 0..d {
                        let (vrp, vrq) = (v[r * d + p], v[r * d + q]);
                        v[r * d + p] = c * vrp - s * vrq;
                        v[r * d + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| a[j * d + j].total_cmp(&a[i * d + i]));
        order
            .into_iter()
            .take(k)
            .map(|col| {
                let mut e: Vec<f64> = (0..d).map(|r| v[r * d + col]).collect();
                let peak = e
                    .iter()
                    .copied()
                    .fold(0.0_f64, |m, x| if x.abs() > m.abs() { x } else { m });
                if peak > 0.0 {
                    e.iter_mut().for_each(|x| *x = -*x);
                }
                e
            })
            .collect()
    }
}

/// Sample mean of `n` rows of length `d`, supplied row-major in `data`.
pub fn row_mean(data: &[f64], n: usize, d: usize) -> Vec<f64> {
    if n == 0 || d == 0 {
        return vec![0.0; d];
    }
    let mut out = vec![0.0_f64; d];
    for i in 0..n {
        for j in 0..d {
            out[j] += data[i * d + j];
        }
    }
    // Multiplying by the rounded reciprocal can invent a nonzero
    // covariance for a constant PC (e.g. 49 identical rows).
    for v in out.iter_mut() {
        *v /= n as f64;
    }
    out
}

/// Sample covariance (Bessel-corrected) of `n` rows of length `d`. `data`
/// is row-major. Returns a symmetric `d × d` matrix.
pub fn covariance(data: &[f64], n: usize, d: usize) -> Sym {
    if n < 2 || d == 0 {
        return Sym::zeros(d);
    }
    let mean = row_mean(data, n, d);
    covariance_with_mean(data, n, &mean)
}

pub(crate) fn covariance_with_mean(data: &[f64], n: usize, mean: &[f64]) -> Sym {
    let d = mean.len();
    let mut s = Sym::zeros(d);
    if n < 2 || d == 0 {
        return s;
    }
    let mut centered = vec![0.0; d];
    let inv = 1.0 / (n - 1) as f64;
    for row in data[..n * d].chunks_exact(d) {
        for ((delta, x), mu) in centered.iter_mut().zip(row).zip(mean) {
            *delta = x - mu;
        }
        for r in 0..d {
            let dr = centered[r];
            for (sum, &dc) in s.data[r * d + r..(r + 1) * d]
                .iter_mut()
                .zip(&centered[r..])
            {
                *sum += dr * dc;
            }
        }
    }
    // Symmetrise + scale.
    for r in 0..d {
        for c in r..d {
            let v = s.get(r, c) * inv;
            s.set(r, c, v);
            s.set(c, r, v);
        }
    }
    s
}

/// Natural log of the determinant from the diagonal of a Cholesky factor.
/// Returns `None` for non-finite entries or non-positive Cholesky pivots.
pub fn log_det(m: &Sym) -> Option<f64> {
    Cholesky::factor(m).map(|factor| factor.log_det)
}

pub(crate) struct Cholesky {
    lower: Sym,
    pub(crate) log_det: f64,
}

impl Cholesky {
    pub(crate) fn factor(m: &Sym) -> Option<Self> {
        let lower = cholesky(m, 0.0)?;
        let log_det = 2.0 * (0..m.d).map(|i| lower.get(i, i).ln()).sum::<f64>();
        Some(Self { lower, log_det })
    }

    /// Solve `L x = b` in place. The squared norm of `x` is `bᵀ Σ⁻¹ b`.
    pub(crate) fn whiten(&self, b: &mut [f64]) {
        self.lower.forward(b);
    }

    pub(crate) fn solve(&self, b: &mut [f64]) {
        self.whiten(b);
        self.lower.solve_transpose(b);
    }
}

/// Lower triangular factor. `floor` is a minimum acceptable squared pivot.
pub(crate) fn cholesky(m: &Sym, floor: f64) -> Option<Sym> {
    let d = m.d;
    if m.data.len() != d.checked_mul(d)? || m.data.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut l = Sym::zeros(d);
    for i in 0..d {
        for j in 0..=i {
            let dot = (0..j).map(|k| l.get(i, k) * l.get(j, k)).sum::<f64>();
            let v = m.get(i, j) - dot;
            if i == j {
                if v <= floor || !v.is_finite() {
                    return None;
                }
                l.set(i, i, v.sqrt());
            } else {
                l.set(i, j, v / l.get(j, j));
            }
        }
    }
    Some(l)
}

impl Sym {
    /// Solve L y = x in place on a lower Cholesky factor.
    pub(crate) fn forward(&self, x: &mut [f64]) {
        for i in 0..self.d {
            let dot = self.data[i * self.d..i * self.d + i]
                .iter()
                .zip(&x[..i])
                .map(|(l, x)| l * x)
                .sum::<f64>();
            x[i] = (x[i] - dot) / self.get(i, i);
        }
    }

    pub(crate) fn solve_transpose(&self, x: &mut [f64]) {
        for i in (0..self.d).rev() {
            let dot = (i + 1..self.d).map(|j| self.get(j, i) * x[j]).sum::<f64>();
            x[i] = (x[i] - dot) / self.get(i, i);
        }
    }
}

/// In-place Gauss-Jordan inverse of a symmetric matrix. Returns `None` if
/// the matrix is singular (within `tol`). Operates on `m.data` directly;
/// only the upper triangle is meaningful afterward — we resymmetrise.
pub fn invert(m: &mut Sym, tol: f64) -> Option<()> {
    let d = m.d;
    if d == 0 {
        return Some(());
    }
    // Augment with identity in a separate buffer; we keep the augmented
    // representation as a single 2d×d matrix laid out as [m | I].
    let mut a = vec![0.0_f64; d * 2 * d];
    for r in 0..d {
        for c in 0..d {
            a[r * 2 * d + c] = m.get(r, c);
        }
        a[r * 2 * d + d + r] = 1.0;
    }
    // Forward elimination with partial pivoting.
    for c in 0..d {
        // Find pivot.
        let mut pivot = c;
        let mut best = a[c * 2 * d + c].abs();
        for r in (c + 1)..d {
            let v = a[r * 2 * d + c].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < tol {
            return None;
        }
        if pivot != c {
            // Swap rows c and pivot.
            for k in 0..2 * d {
                a.swap(c * 2 * d + k, pivot * 2 * d + k);
            }
        }
        // Normalise pivot row.
        let p = a[c * 2 * d + c];
        let inv_p = 1.0 / p;
        for k in 0..2 * d {
            a[c * 2 * d + k] *= inv_p;
        }
        // Eliminate other rows.
        for r in 0..d {
            if r == c {
                continue;
            }
            let f = a[r * 2 * d + c];
            if f == 0.0 {
                continue;
            }
            for k in 0..2 * d {
                a[r * 2 * d + k] -= f * a[c * 2 * d + k];
            }
        }
    }
    // Copy the inverse (right block) back into m.
    for r in 0..d {
        for c in 0..d {
            m.set(r, c, a[r * 2 * d + d + c]);
        }
    }
    // Resymmetrise to absorb floating-point asymmetry.
    for r in 0..d {
        for c in (r + 1)..d {
            let v = 0.5 * (m.get(r, c) + m.get(c, r));
            m.set(r, c, v);
            m.set(c, r, v);
        }
    }
    Some(())
}

/// Mahalanobis squared distance: `(x - mu)^T Σ⁻¹ (x - mu)`.
/// `inv` is the already-inverted covariance.
pub fn mahalanobis_sq(x: &[f64], mu: &[f64], inv: &Sym) -> f64 {
    let d = inv.d;
    let mut diff = vec![0.0_f64; d];
    for (i, slot) in diff.iter_mut().enumerate().take(d) {
        *slot = x[i] - mu[i];
    }
    // diff^T inv diff
    let mut acc = 0.0_f64;
    for r in 0..d {
        let mut row = 0.0_f64;
        for (c, value) in diff.iter().enumerate().take(d) {
            row += inv.get(r, c) * value;
        }
        acc += diff[r] * row;
    }
    acc.max(0.0)
}

/// Chi-squared upper-tail survival function `P(X² > x)` for `df` degrees of
/// freedom. Used in the L-ratio metric. Implemented via the regularised
/// upper incomplete gamma `Q(df/2, x/2)`. Series and continued-fraction
/// branches taken straight from Numerical Recipes §6.2.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x <= 0.0 || df <= 0.0 {
        return 1.0;
    }
    gamma_q(df * 0.5, x * 0.5)
}

fn gamma_q(a: f64, x: f64) -> f64 {
    if x < 0.0 || a <= 0.0 {
        return 1.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        1.0 - gamma_p_series(a, x)
    } else {
        gamma_q_cf(a, x)
    }
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    let max_iter = 200;
    let eps = 1e-12;
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut term = sum;
    for _ in 0..max_iter {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() < sum.abs() * eps {
            break;
        }
    }
    let log_g = ln_gamma(a);
    sum * (-x + a * x.ln() - log_g).exp()
}

fn gamma_q_cf(a: f64, x: f64) -> f64 {
    let max_iter = 200;
    let eps = 1e-12;
    let fpmin = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / fpmin;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=max_iter {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = b + an / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < eps {
            break;
        }
    }
    let log_g = ln_gamma(a);
    h * (-x + a * x.ln() - log_g).exp()
}

/// `ln(Γ(z))` — Lanczos approximation. Plenty accurate (≈1e-12) for our
/// degrees-of-freedom range (small integers up to a few hundred).
pub(crate) fn ln_gamma(z: f64) -> f64 {
    let g = 7.0;
    const COEFF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        // Reflection formula
        return (std::f64::consts::PI / (std::f64::consts::PI * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut a = COEFF[0];
    for (i, &c) in COEFF.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    let t = z + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_det_matches_analytic_determinants() {
        assert_eq!(log_det(&Sym::zeros(0)), Some(0.0));
        for (d, data, det) in [
            (2, vec![1.0, 0.0, 0.0, 1.0], 1.0_f64),
            (2, vec![2.0, 0.0, 0.0, 8.0], 16.0),
            (2, vec![2.0, 1.0, 1.0, 3.0], 5.0),
            (3, vec![4.0, 2.0, 2.0, 2.0, 5.0, 1.0, 2.0, 1.0, 3.0], 32.0),
        ] {
            assert!((log_det(&Sym { d, data }).unwrap() - det.ln()).abs() < 1e-12);
        }
    }

    #[test]
    fn log_det_rejects_non_positive_definite_and_nonfinite_matrices() {
        for data in [
            vec![1.0, 2.0, 2.0, 4.0], // Singular.
            vec![1.0, 2.0, 2.0, 1.0], // Indefinite.
            vec![1.0, 0.0, 0.0, f64::INFINITY],
            vec![1.0, f64::NAN, 0.0, 1.0], // Non-finite in the unused triangle.
        ] {
            assert_eq!(log_det(&Sym { d: 2, data }), None);
        }
    }

    #[test]
    fn top_eigenvectors_recover_known_basis() {
        let basis =
            [[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [2.0, -2.0, 1.0]].map(|v| v.map(|x: f64| x / 3.0));
        let mut m = Sym::zeros(3);
        for (lambda, b) in [5.0, 2.0, 1.0].iter().zip(&basis) {
            for r in 0..3 {
                for c in 0..3 {
                    m.set(r, c, m.get(r, c) + lambda * b[r] * b[c]);
                }
            }
        }
        let top = m.top_eigenvectors(2);
        assert_eq!(top.len(), 2);
        for (e, b) in top.iter().zip(&basis) {
            let dot: f64 = e.iter().zip(b).map(|(x, y)| x * y).sum();
            assert!((dot.abs() - 1.0).abs() < 1e-9, "dot {dot}");
        }
    }

    #[test]
    fn invert_identity_returns_identity() {
        let mut m = Sym::zeros(3);
        for i in 0..3 {
            m.set(i, i, 1.0);
        }
        invert(&mut m, 1e-12).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                let expect = if r == c { 1.0 } else { 0.0 };
                assert!((m.get(r, c) - expect).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn invert_known_2x2() {
        // [[2, 1], [1, 3]]^-1 = (1/5) [[3, -1], [-1, 2]]
        let mut m = Sym::zeros(2);
        m.set(0, 0, 2.0);
        m.set(0, 1, 1.0);
        m.set(1, 0, 1.0);
        m.set(1, 1, 3.0);
        invert(&mut m, 1e-12).unwrap();
        assert!((m.get(0, 0) - 0.6).abs() < 1e-9);
        assert!((m.get(0, 1) + 0.2).abs() < 1e-9);
        assert!((m.get(1, 1) - 0.4).abs() < 1e-9);
    }

    #[test]
    fn invert_singular_matrix_returns_none() {
        let mut m = Sym::zeros(2);
        // Rank-1: rows are linearly dependent.
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 2.0);
        m.set(1, 1, 4.0);
        assert!(invert(&mut m, 1e-9).is_none());
    }

    #[test]
    fn covariance_of_identity_cloud_is_identity() {
        // Two-d cloud: 4 points at (±1, ±1) — sample covariance should be
        // diagonal with entries 4/3.
        let data = [1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0];
        let cov = covariance(&data, 4, 2);
        assert!((cov.get(0, 0) - 4.0 / 3.0).abs() < 1e-9);
        assert!((cov.get(1, 1) - 4.0 / 3.0).abs() < 1e-9);
        assert!(cov.get(0, 1).abs() < 1e-9);
    }

    #[test]
    fn mahalanobis_zero_at_centroid() {
        let mut inv = Sym::zeros(2);
        inv.set(0, 0, 1.0);
        inv.set(1, 1, 1.0);
        let mu = [0.0_f64, 0.0];
        assert_eq!(mahalanobis_sq(&[0.0, 0.0], &mu, &inv), 0.0);
    }

    #[test]
    fn mahalanobis_equals_euclidean_under_identity_inv() {
        let mut inv = Sym::zeros(2);
        inv.set(0, 0, 1.0);
        inv.set(1, 1, 1.0);
        let mu = [0.0_f64, 0.0];
        let d2 = mahalanobis_sq(&[3.0, 4.0], &mu, &inv);
        assert!((d2 - 25.0).abs() < 1e-9);
    }

    #[test]
    fn chi2_sf_is_one_at_zero_and_decreases() {
        assert!((chi2_sf(0.0, 3.0) - 1.0).abs() < 1e-9);
        let a = chi2_sf(1.0, 3.0);
        let b = chi2_sf(5.0, 3.0);
        let c = chi2_sf(20.0, 3.0);
        assert!(a > b && b > c);
        assert!(c < 0.001);
    }

    #[test]
    fn chi2_sf_matches_known_values() {
        // Known: P(X² > 3.84, df=1) ≈ 0.05.
        let p = chi2_sf(3.841, 1.0);
        assert!((p - 0.05).abs() < 0.005, "got {p}");
        // P(X² > 7.815, df=3) ≈ 0.05.
        let p = chi2_sf(7.815, 3.0);
        assert!((p - 0.05).abs() < 0.005, "got {p}");
    }

    #[test]
    fn ridge_makes_singular_matrix_invertible() {
        let mut m = Sym::zeros(2);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 2.0);
        m.set(1, 1, 4.0);
        m.ridge(0.01);
        assert!(invert(&mut m, 1e-12).is_some());
    }
}
