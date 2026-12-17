# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "spikeinterface==0.106.1", "bombcell==0.94", "diptest==0.12.0",
#   "numpy==2.5.5", "scipy==1.18.1", "scikit-learn==1.10.0",
# ]
# ///
"""Run `uv run scripts/parity/generate_si_golden.py` from any checkout.

SI 0.106 moved qualitymetrics into metrics.quality. Export the exact inputs
at the metric boundary (PC rows, main-channel template and estimated noise,
not the raw recording). All cumulative times are samples on the acquisition
clock; independent segments need not share an origin in the SI analyzer.
"""

import json
import os
from importlib.metadata import version
from pathlib import Path

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[var] = '1'

import diptest
import numpy as np
import spikeinterface as si
from bombcell import quality_metrics as bc
from scipy import stats
from scipy.integrate import cumulative_trapezoid
from spikeinterface.metrics.quality import misc_metrics as qm, pca_metrics as pc

OUT = Path(__file__).resolve().parents[2] / 'crates/sorrel-compute/tests/fixtures/si_golden'
SR = 20_000
DURATION = 20 * SR
TR, TC = 30, 2
SEED = 117340
CASES = ('clean_sua', 'contaminated_mua', 'drifting', 'bursty', 'discontinuous',
         'duplicates', 'twins', 'tiny')


def trains(case, rng):
    # Independent jitter on a regular grid gives a hard lower bound on ISIs.
    def regular(n, end=DURATION):
        step = end // n
        return np.arange(n) * step + rng.integers(step // 4, 3 * step // 4, n)

    starts = np.array([0])
    times = regular(640)
    if case == 'contaminated_mua':
        times = np.sort(np.r_[times, times[::11] + 13, times[::17] + 21])
    elif case == 'drifting':
        times = regular(320, DURATION * 3 // 4)
    elif case == 'bursty':
        times = np.array([11000, 185000, 310000])[:, None] + np.arange(20) * 67
        times = times.ravel()
    elif case == 'discontinuous':
        starts = np.array([0, 27 * SR])
        times = np.r_[regular(180, 10 * SR), 10 * SR - 1, 10 * SR, 10 * SR + regular(80, 10 * SR)]
        # A non-saturating quadratic Hill root, plus the false neighbour
        # at the segment boundary if the gap is incorrectly collapsed.
        times = np.sort(np.r_[times, times[15] + 13])
    elif case == 'duplicates':
        times = np.sort(np.r_[times, times[::16], times[::37] + 1])
    elif case == 'tiny':
        times = regular(11)
    return starts, times, regular(len(times))


def analyzer(case, trains, amplitudes, rng, seed):
    traces = []
    wave = np.array([0., -0.3, -1., -0.4, 0.3, 0.1, 0.], dtype='float32')
    cursor = 0
    for units in trains:
        trace = rng.standard_normal((DURATION // len(trains), 2), dtype='float32')
        for unit, st in units.items():
            channel = 0 if case == 'twins' else unit
            for i, t in enumerate(st):
                if 2 <= t < len(trace) - 5:
                    amp = 10. if unit else amplitudes[cursor + i]
                    trace[t-2:t+5, channel] += amp * wave
        cursor += len(units[0])
        traces.append(trace)
    rec = si.NumpyRecording(traces, SR)
    rec.set_dummy_probe_from_locations(np.array([[0, 0], [0, 20]]))
    sorting = si.NumpySorting.from_unit_dict(trains, SR)
    a = si.create_sorting_analyzer(sorting, rec, sparse=False, seed=seed, return_in_uV=False,
                                   main_channel_indices=np.array([0, int(case != 'twins')]))
    a.compute('random_spikes', method='all')
    a.compute('templates', ms_before=0.25, ms_after=0.5, progress_bar=False)
    a.compute('noise_levels', random_slices_kwargs={'seed': seed}, progress_bar=False)
    return a


def posterior(n, violations, binomial):
    # Independent quadrature on the entire domain, not Sorrel's adaptive
    # support. Index 95% intervals by their lower-tail probability.
    grid = np.linspace(0., 1., 200001)
    lam = bc._sliding_rp_expected_violations(n, DURATION - 2*n*TC, TR, TC, grid)
    trials = n * (n-1) // 2
    logp = (stats.binom.logpmf(violations, trials, lam / trials) if binomial
            else stats.poisson.logpmf(violations, lam))
    w = np.exp(logp - logp.max())
    cdf = cumulative_trapezoid(w, grid, initial=0.)
    cdf /= cdf[-1]
    tail = np.linspace(0., 0.05, 10001)
    lo = np.interp(tail, cdf, grid)
    hi = np.interp(tail + 0.95, cdf, grid)
    i = np.argmin(hi - lo)
    return [np.trapezoid(grid*w, grid) / np.trapezoid(w, grid), lo[i], hi[i]]


def compute(case, seed):
    rng = np.random.default_rng(seed)
    starts, target, other = trains(case, rng)
    size = DURATION // len(starts)
    def split(t, i):
        return t[(t >= i*size) & (t < (i+1)*size)] - i*size
    units = [{0: split(target, i), 1: split(other, i)} for i in range(len(starts))]
    absolute = np.concatenate([u[0] + start for u, start in zip(units, starts)])
    n = len(target)
    amps = rng.normal(10., 1.5, n)
    if case == 'drifting':
        amps += np.linspace(5., -5., n)
    if case == 'contaminated_mua':
        amps = 9. + np.abs(amps - 10.)
    amps = amps.astype('float32').astype(float)
    a = analyzer(case, units, amps, rng, seed)
    noise = a.get_extension('noise_levels').get_data()[0]
    template = a.get_extension('templates').get_data()[0, :, 0]
    isi = qm.compute_isi_violations(a, isi_threshold_ms=TR*1000/SR, min_isi_ms=TC*1000/SR)
    count = isi.isi_violations_count[0]
    assert count == sum(np.count_nonzero(np.diff(u[0]) < TR) for u in units)
    fixed = qm.compute_refrac_period_violations(
        a, refractory_period_ms=TR*1000/SR, censored_period_ms=TC*1000/SR)
    si_rp = qm.slidingRP_violations(a.sorting.select_units([0]), DURATION/SR)
    # Bombcell's low-level routines are homogeneous in time units. Use
    # integer sample coordinates to avoid floating-point boundary drift.
    # The gap is wider than every RP, so no pairs can bridge it.
    edges = np.arange(15, 201, 5)
    bc_rp, best = bc._compute_sliding_rp_ibl(absolute, DURATION, edges, tauC=TC, tauR_reject=10)
    pairs = bc._count_pair_violations(absolute, TC, TR, include_tauR=False)
    g1, g2 = stats.skew(amps, bias=False), stats.kurtosis(amps, bias=False)
    cv = []
    for unit in units:
        dt = np.diff(unit[0])
        den = dt[:-1] + dt[1:]
        cv.extend(2 * np.abs(np.diff(dt))[den > 0] / den[den > 0])
    # Target rows followed by the other unit, no subsampling, exactly
    # balanced. Round inputs to binary32 before *any* reference arithmetic.
    features = rng.normal(size=(2*n, 3))
    features[:, 1] += 0.4 * features[:, 0]
    features[n:, 0] += 0.12 if case == 'twins' else 3.5
    if case == 'drifting':
        features[:n, 0] += np.linspace(-2., 2., n)
    features = features.astype('float32').astype(float)
    labels = np.repeat([0, 1], n)
    distance, ratio = pc.mahalanobis_metrics(features, labels, 0)
    hit, miss = pc.nearest_neighbors_metrics(features, labels, 0, max_spikes=2*n, n_neighbors=5)
    m = dict(isi_count=count, hill_ratio=isi.isi_violations_ratio[0],
             hill_quadratic=bc._compute_contamination_hill(count, n, DURATION, TR, TC),
             si_pairs=fixed.rp_violations[0], si_llobet=fixed.rp_contamination[0],
             bombcell_pairs=bc._count_pair_violations(absolute, TC, TR),
             bombcell_llobet=bc._compute_contamination_llobet(absolute, DURATION, TR, TC),
             si_sliding=si_rp, bombcell_sliding=bc_rp, bombcell_edge=best,
             pairs=pairs, presence=qm.compute_presence_ratios(a, bin_duration_s=1.)[0],
             firing_range=qm.compute_firing_ranges(a, bin_size_s=1.)[0], cv2=np.mean(cv),
             snr=qm.compute_snrs(a)[0], peak_to_peak=qm.compute_snrs(a, method='peak_to_peak')[0],
             cutoff=qm.amplitude_cutoff(amps, num_histogram_bins=20), dip=diptest.dipstat(amps),
             bimodality=(1+g1**2)/(g2+3*(n-1)**2/((n-2)*(n-3))),
             isolation_distance=distance, l_ratio=ratio, d_prime=pc.d_prime_metric(features, labels, 0),
             nn_hit_rate=hit, nn_miss_rate=miss)
    if n > 500:
        chosen = np.r_[rng.choice(n, 500, replace=False), n+rng.choice(n, 500, replace=False)]
        m['distance_500'] = pc.mahalanobis_metrics(features[chosen], labels[chosen], 0)[0]
    inputs = dict(seed=seed, sr=SR, segment_starts=starts.tolist(), segment_size=size,
                  times=absolute.tolist(),
                  background_times=np.concatenate([u[1]+s for u,s in zip(units, starts)]).tolist(),
                  amps=amps.tolist(), template=template.tolist(), noise=float(noise),
                  pcs=features.ravel().tolist(), t_r=TR, t_c=TC, bins=20, k=5,
                  poisson=posterior(n, pairs, False), binomial=posterior(n, pairs, True),
                  rtol=1e-5, interval_atol=5e-4)
    return inputs, {k: float(v) if np.isfinite(v) else None for k, v in m.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'versions': {p: version(p) for p in ('spikeinterface', 'bombcell', 'diptest', 'numpy', 'scipy', 'scikit-learn')},
              'references': {'hill_quadratic, bombcell_*, pairs': 'Bombcell (sample units)',
                             'dip': 'diptest.dipstat', 'bimodality': 'SAS via scipy.stats bias=False',
                             'cv2': 'Holt adjacent ISIs per segment', 'poisson, binomial': 'SciPy quadrature, uniform prior',
                             'other': 'SpikeInterface metrics.quality; distance_500 is a seeded contrast'},
              'rtol': 1e-5, 'interval_atol': 5e-4, 'cases': {}}
    for i, case in enumerate(CASES):
        inputs, metrics = compute(case, SEED+i)
        # Single numeric scalar or flat array per line. Rust reads this
        # restricted layout directly without a new lockfile dependency.
        fields = [f'  "{key}": {json.dumps(value, allow_nan=False, separators=(",", ":"))}'
                  for key, value in (inputs | metrics).items()]
        (OUT / f'{case}.json').write_text('{\n' + ',\n'.join(fields) + '\n}\n')
        report['cases'][case] = dict(seed=SEED+i, spikes=len(inputs['times']), **metrics)
    (OUT / 'parity_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
