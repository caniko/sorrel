use sorrel_compute::{
    rescue::{ridge_fit, ridge_predict},
    rescue_features::{
        diagnose_rescue_nulls, project_rescued_waveforms_to_pc_basis as project, ChannelPcBasis,
        NullScores,
    },
};

const A: [f32; 4] = [0.5, 0.5, -0.5, -0.5];
const B: [f32; 4] = [0.5, -0.5, 0.5, -0.5];
const BASIS: ChannelPcBasis<'static> = ChannelPcBasis {
    channels: 2,
    samples: 4,
    components: 2,
    pcs: &[
        0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5,
    ],
    whitening: &[1., -0.5, 0., 2.],
    template: &[1., 1., -1., -1., 0., 0., 0., 0.],
};

#[test]
fn aligned_whitened_projection_recovers_held_out_modes_lost_by_ridge() {
    let mut raw = Vec::new();
    let mut starts = Vec::new();
    let mut target = Vec::new();
    let mut summary = Vec::new();
    // Balanced factorial design: a scale and a global PC cannot predict
    // independent local shape modes, even with noiseless training labels.
    for scale in [1., 3., 2., 4.] {
        for b in [-4., 4.] {
            for c in [-3., 3.] {
                for d in [-2., 2.] {
                    target.extend([scale, b, c, d]);
                    summary.extend([scale / 2., d]);
                    let start = starts.len() % 3;
                    starts.push(start);
                    // Inverse whiten, inject per-channel DC and alignment margins.
                    let mut spike = [99.; 12];
                    for j in 0..4 {
                        let second = (c * B[j] + d * A[j]) / 2.;
                        spike[start + j] = 8. + scale * A[j] + b * B[j] + second / 2.;
                        spike[6 + start + j] = -7. + second;
                    }
                    raw.extend(spike);
                }
            }
        }
    }
    let result = project(&raw, 6, &starts, BASIS).unwrap();
    assert!(result.residual_fraction.iter().all(|&r| r < 1e-12));
    for (i, &a) in result.amplitude.iter().enumerate() {
        assert_eq!(a, f64::from(summary[i * 2]));
        assert_eq!(result.template_dot[i], 4. * a);
    }
    let model = ridge_fit(&summary[..32], &target[..64], 16, 2, 4, 1e-4).unwrap();
    let fallback = ridge_predict(&model, &summary[32..]);
    // Orthonormal synthesis preserves squared errors (Parseval).
    let r2 = |scores: &[f64]| {
        let mut residual = 0.;
        let mut total = 0.;
        for j in 0..4 {
            let truth = target[64 + j..].iter().step_by(4).map(|&x| f64::from(x));
            let mean = truth.clone().sum::<f64>() / 16.;
            for (x, y) in truth.zip(scores[j..].iter().step_by(4)) {
                residual += (x - y).powi(2);
                total += (x - mean).powi(2);
            }
        }
        1. - residual / total
    };
    assert!(r2(&result.coordinates[64..]) > 0.98);
    assert!(r2(&fallback.into_iter().map(f64::from).collect::<Vec<_>>()) < 0.3);
}

#[test]
fn rejects_malformed_inputs_and_measures_orthogonal_artifacts() {
    let mut raw = [0.; 16];
    raw[..4].copy_from_slice(&[1., 0., -1., 0.]); // A + orthogonal third mode
    let projection = project(&raw, 4, &[], BASIS).unwrap();
    assert_eq!(projection.residual_fraction, [0.5, 1.]);
    assert_eq!(projection.coordinates[..4], [1., 0., 0., 0.]);
    assert!(project(&[], 4, &[], BASIS).unwrap().coordinates.is_empty());
    assert!(project(&raw, 4, &[0, 1], BASIS).is_none());
    assert!(project(&raw[..7], 4, &[], BASIS).is_none());
    assert!(project(
        &raw,
        4,
        &[],
        ChannelPcBasis {
            pcs: &[0.; 16],
            ..BASIS
        }
    )
    .is_none());
    assert!(project(
        &raw,
        4,
        &[],
        ChannelPcBasis {
            template: &[0.; 8],
            ..BASIS
        }
    )
    .is_none());
    raw[0] = f32::NAN;
    assert!(project(&raw, 4, &[], BASIS).is_none());
}

#[test]
fn shifted_null_can_hide_correlated_background() {
    let real = [3., 5., 5., 6., 7.];
    let shifted = NullScores {
        scores: &[1., 2., 3., 4.],
        replicates: 1,
    };
    let reversed = NullScores {
        scores: &[1., 2., 3., 4., 1., 2., 3., 4.],
        replicates: 2,
    };
    let flipped = NullScores {
        scores: &[1., 5., 5., 6.],
        replicates: 2,
    };
    let test = diagnose_rescue_nulls(&real, shifted, reversed, flipped, 0.1).unwrap();
    assert_eq!(test.threshold, 5.);
    assert_eq!(test.fdr, [0., 0., 0.375]);
    assert_eq!(test.ks, [0., 0.75]);
    assert!(test.calibration_failed);
    assert!(
        !diagnose_rescue_nulls(&real, shifted, reversed, shifted, 0.1)
            .unwrap()
            .calibration_failed
    );
    assert!(diagnose_rescue_nulls(
        &real,
        shifted,
        NullScores {
            replicates: 0,
            ..reversed
        },
        flipped,
        0.1
    )
    .is_none());
}
