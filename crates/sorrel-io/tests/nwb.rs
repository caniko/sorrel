//! NWB reader invariants against files written by real PyNWB
//! (`release/fixtures/nwb/generate.py`).
#![cfg(any(feature = "hdf5", feature = "zarr"))]

use sorrel_io::kilosort::PhyLabel;
use sorrel_io::{
    ChannelId, ClusterId, DataProvider, HasGeometry, HasQualityMetrics, NwbOpenParams, NwbProvider,
    SampleIndex, SessionSpan, SpanSource,
};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../release/fixtures/nwb")
        .join(name)
}

#[derive(Clone, Copy)]
enum Format {
    #[cfg(feature = "hdf5")]
    Hdf5,
    #[cfg(feature = "zarr")]
    Zarr,
}

const FORMATS: &[Format] = &[
    #[cfg(feature = "hdf5")]
    Format::Hdf5,
    #[cfg(feature = "zarr")]
    Format::Zarr,
];

impl Format {
    fn fixture(self, name: &str) -> PathBuf {
        match self {
            #[cfg(feature = "hdf5")]
            Self::Hdf5 => fixture(name),
            #[cfg(feature = "zarr")]
            Self::Zarr => fixture(&format!("{name}.zarr")),
        }
    }

    fn open(self, name: &str) -> anyhow::Result<NwbProvider> {
        NwbProvider::open(self.fixture(name))
    }

    fn open_err(self, name: &str) -> String {
        match self.open(name) {
            Ok(_) => panic!("{name} must be rejected"),
            Err(e) => format!("{e:#}"),
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn opt_in_units_only_records_gaps_and_backward_steps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gapped.nwb");
    let series = "/acquisition/ElectricalSeriesRaw";
    let n = 100_001;
    let next = 73_259;
    std::fs::copy(fixture("timestamps.nwb"), &path).unwrap();
    for (offset, check, reason) in [
        (25.0, "timestamp grid", "they jump by 25.001000 s"),
        (-0.029, "timestamp order", "they step back by 0.028000 s"),
    ] {
        let times: Vec<_> = (0..n)
            .map(|i| i as f64 / 1000.0 + if i >= next { offset } else { 0.0 })
            .collect();
        {
            let f = hdf5_metno::File::open_rw(&path).unwrap();
            let g = f.group(series).unwrap();
            g.unlink("data").unwrap();
            g.new_dataset::<i16>().shape((n, 4)).create("data").unwrap();
            g.unlink("timestamps").unwrap();
            g.new_dataset_builder()
                .with_data(&times)
                .create("timestamps")
                .unwrap();
            let spikes = f.dataset("/units/spike_times").unwrap();
            if spikes
                .attr_names()
                .unwrap()
                .iter()
                .any(|name| name == "resolution")
            {
                spikes.delete_attr("resolution").unwrap();
            }
            spikes
                .new_attr::<f64>()
                .create("resolution")
                .unwrap()
                .write_scalar(&0.001)
                .unwrap();
        }
        let err = format!(
            "{:#}",
            NwbProvider::open(&path).err().expect("default must refuse")
        );
        assert!(
            err.contains("invalid time base") && err.contains(reason),
            "{err}"
        );
        assert!(err.contains("between samples 73258 and 73259"), "{err}");
        assert!(
            err.contains("--nwb-series none") && err.contains("--sample-rate HZ"),
            "{err}"
        );
        let p = NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some("none"),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.exact_sample_rate().unwrap(), 1000.0);
        assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(600));
        assert_eq!(p.n_samples(), SampleIndex(0));
        assert!(p.read_trace(SampleIndex(0), 10).unwrap().samples.is_empty());
        assert_ne!(p.session_span().source, SpanSource::Trace);
        assert!(p.session_span().duration_samples() > 0);
        let provenance = p.trace_provenance();
        let skipped = &provenance["skipped_series"];
        assert_eq!(skipped["series"], series);
        assert_eq!(skipped["status"], "refused");
        assert_eq!(skipped["check"], check);
        assert_eq!(skipped["sample"], next - 1);
        assert_eq!(skipped["next_sample"], next);
        assert!((skipped["jump_s"].as_f64().unwrap() - (offset + 0.001)).abs() < 1e-12);
        assert_eq!(skipped["t_s"], serde_json::json!(times[next - 1..=next]));
        let explicit = NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some(series),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert!(!format!("{explicit:#}").contains("--nwb-series none"));
        assert_eq!(skipped["message"], format!("{explicit:#}"));
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn opt_in_units_only_does_not_scan_timestamps_or_load_trace() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sorting.nwb");
    std::fs::copy(fixture("timestamps.nwb"), &path).unwrap();
    let series = "/acquisition/ElectricalSeriesRaw";
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        let g = f.group(series).unwrap();
        let timestamps = g.dataset("timestamps").unwrap();
        let mut times: Vec<_> = (0..timestamps.size()).map(|i| i as f64 / 1000.0).collect();
        // 197 is between the probe's five-sample strides.
        times[197] += 0.0005;
        timestamps.write(&times).unwrap();
        g.dataset("electrodes")
            .unwrap()
            .write(&[0_i64, 1, 2, 99])
            .unwrap();
        let data = g.dataset("data").unwrap();
        data.delete_attr("conversion").unwrap();
        data.new_attr::<i64>()
            .shape(2)
            .create("conversion")
            .unwrap();
    }
    let err = format!("{:#}", NwbProvider::open(&path).err().unwrap());
    assert!(
        err.contains("invalid time base") && err.contains("max deviation") && err.contains("197"),
        "{err}"
    );
    assert!(
        err.contains("--nwb-series none") && err.contains("--sample-rate HZ"),
        "{err}"
    );
    let p = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            series: Some("none"),
            sample_rate: Some(1000.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(p.n_samples(), SampleIndex(0));
    assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(600));
    let provenance = p.trace_provenance();
    assert_eq!(provenance["skipped_series"]["series"], series);
    assert_eq!(provenance["skipped_series"]["status"], "regular (probe)");
    assert!(provenance["skipped_series"]["message"]
        .as_str()
        .unwrap()
        .contains("full scan was skipped"));
}

#[cfg(feature = "hdf5")]
fn object_ref_attr(dataset: &hdf5_metno::Dataset, name: &std::ffi::CStr, target: &std::ffi::CStr) {
    use hdf5_metno_sys::{
        h5a::{H5Aclose, H5Acreate2, H5Awrite},
        h5p::H5P_DEFAULT,
        h5r::{hobj_ref_t, H5R_type_t::H5R_OBJECT1, H5Rcreate},
        h5s::{H5S_class_t::H5S_SCALAR, H5Sclose, H5Screate},
        h5t::H5T_STD_REF_OBJ,
    };
    hdf5_metno::sync::sync(|| {
        // SAFETY: live dataset ID, NUL-terminated names and one scalar reference.
        unsafe {
            let mut reference: hobj_ref_t = 0;
            let reference = (&mut reference as *mut hobj_ref_t).cast();
            assert!(H5Rcreate(reference, dataset.id(), target.as_ptr(), H5R_OBJECT1, -1) >= 0);
            let space = H5Screate(H5S_SCALAR);
            assert!(space >= 0);
            let attr = H5Acreate2(
                dataset.id(),
                name.as_ptr(),
                *H5T_STD_REF_OBJ,
                space,
                H5P_DEFAULT,
                H5P_DEFAULT,
            );
            assert!(attr >= 0);
            assert!(H5Awrite(attr, *H5T_STD_REF_OBJ, reference) >= 0);
            assert!(H5Aclose(attr) >= 0);
            assert!(H5Sclose(space) >= 0);
        }
    });
}

#[cfg(feature = "hdf5")]
#[test]
fn auto_series_requires_units_electrode_coverage_in_the_same_table() {
    let table_ref = |region: &hdf5_metno::Dataset, table: &std::ffi::CStr| {
        object_ref_attr(region, c"table", table);
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sorting.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    let series = "/acquisition/ElectricalSeriesEEG";
    let table = c"/general/extracellular_ephys/electrodes";
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        f.relink("/acquisition/ElectricalSeriesRaw", series)
            .unwrap();
        let g = f.group(series).unwrap();
        g.unlink("data").unwrap();
        g.new_dataset::<i16>()
            .shape((300, 2))
            .create("data")
            .unwrap();
        g.unlink("channel_conversion").unwrap();
        g.unlink("electrodes").unwrap();
        let region = g
            .new_dataset_builder()
            .with_data(&[0_i64, 1])
            .create("electrodes")
            .unwrap();
        table_ref(&region, table);
        let units = f.group("/units").unwrap();
        let ids = units.dataset("id").unwrap();
        let ends: Vec<_> = (1..=ids.size()).map(|i| i.min(2) as i64).collect();
        units
            .new_dataset_builder()
            .with_data(&ends)
            .create("electrodes_index")
            .unwrap();
        let region = units
            .new_dataset_builder()
            .with_data(&[0_i64, 1])
            .create("electrodes")
            .unwrap();
        table_ref(&region, table);
        let spikes = units.dataset("spike_times").unwrap();
        spikes
            .new_attr::<f64>()
            .create("resolution")
            .unwrap()
            .write_scalar(&0.001)
            .unwrap();
    }
    let forced = || {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some(series),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let covered = NwbProvider::open(&path).unwrap();
    assert_eq!(covered.n_samples(), SampleIndex(300));
    assert_eq!(covered.identity_bytes(), forced().identity_bytes());
    drop(covered);
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        f.dataset("/units/electrodes")
            .unwrap()
            .write(&[2_i64, 3])
            .unwrap();
    }
    let p = NwbProvider::open(&path).unwrap();
    assert_eq!(p.n_samples(), SampleIndex(0));
    assert_eq!(p.exact_sample_rate().unwrap(), 1000.0);
    assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(600));
    drop(p);
    assert_eq!(forced().n_samples(), SampleIndex(300));
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        f.dataset("/units/spike_times")
            .unwrap()
            .delete_attr("resolution")
            .unwrap();
    }
    let err = NwbProvider::open(&path).err().unwrap().to_string();
    for expected in [
        series,
        "does not record the Units' electrodes",
        "--sample-rate HZ",
        "--nwb-series PATH",
    ] {
        assert!(err.contains(expected), "{err}");
    }
    let p = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            sample_rate: Some(2000.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(p.n_samples(), SampleIndex(0));
    assert_eq!(p.exact_sample_rate().unwrap(), 2000.0);
    drop(p);
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        let other = f.create_group("/other_electrodes").unwrap();
        other.new_dataset::<i64>().shape(6).create("id").unwrap();
        let region = f.dataset("/units/electrodes").unwrap();
        region.delete_attr("table").unwrap();
        table_ref(&region, c"/other_electrodes");
    }
    assert_eq!(
        NwbProvider::open(&path).unwrap().n_samples(),
        SampleIndex(300)
    );
}

#[test]
fn opt_in_units_only_preserves_identity_when_no_series_and_changes_it_when_skipping() {
    let skip = NwbOpenParams {
        series: Some("none"),
        ..Default::default()
    };
    for format in FORMATS {
        for (file, equal) in [("units_only.nwb", true), ("multiple_series.nwb", false)] {
            let path = format.fixture(file);
            let normal = NwbProvider::open(&path).unwrap();
            let units = NwbProvider::open_with(&path, skip).unwrap();
            assert_eq!(
                normal.identity_bytes() == units.identity_bytes(),
                equal,
                "{file}"
            );
            let skipped = &units.trace_provenance()["skipped_series"];
            if equal {
                assert_eq!(skipped["status"], "no acquisition series");
            } else {
                assert_eq!(skipped["series"], "/acquisition/A_first");
                assert_eq!(skipped["status"], "not fully checked");
            }
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn opt_in_units_only_keeps_a_series_named_none_selectable_by_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sorting.nwb");
    std::fs::copy(fixture("multiple_series.nwb"), &path).unwrap();
    hdf5_metno::File::open_rw(&path)
        .unwrap()
        .relink("/acquisition/A_first", "/acquisition/none")
        .unwrap();
    let open = |series| {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some(series),
                ..Default::default()
            },
        )
    };
    assert_eq!(open("none").unwrap().n_samples(), SampleIndex(0));
    assert_eq!(
        open("/acquisition/none").unwrap().n_samples(),
        SampleIndex(300)
    );
    let err = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            series: Some("none"),
            raw_path: Some(&path),
            ..Default::default()
        },
    )
    .err()
    .unwrap();
    assert!(
        err.to_string().contains("cannot be combined with --dat"),
        "{err}"
    );
}

/// The first frame of the trace, as f32.
fn frame(p: &NwbProvider, t: u64) -> Vec<f32> {
    p.trace(SampleIndex(t), 1).samples.to_f32_centred()
}

#[test]
fn unit_ids_and_spike_times_come_from_the_units_table() {
    for format in FORMATS {
        let p = format.open("good.nwb").unwrap();
        assert_eq!(p.n_clusters(), 3);
        let ids: Vec<u32> = (0..3).map(|c| p.unit_id(ClusterId(c))).collect();
        assert_eq!(ids, [5, 7, 9]);
        assert_eq!(
            p.unit_id(ClusterId(3)),
            10,
            "split-created clusters append after the largest id"
        );
        // Seconds on the session clock, relative to the series' starting_time
        // (0.5 s) at 1 kHz.
        let s = |c| -> Vec<u64> { p.spike_times(ClusterId(c)).iter().map(|s| s.0).collect() };
        assert_eq!(s(0), [100, 200, 250]);
        assert!(s(1).is_empty(), "unit 7 has no spikes");
        assert_eq!(s(2), [50, 290]);
    }
}

#[test]
fn traces_are_microvolts_after_conversion_offset_and_channel_conversion() {
    for format in FORMATS {
        let p = format.open("good.nwb").unwrap();
        assert_eq!(p.sample_rate(), 1000.0);
        assert_eq!(p.n_channels(), 4);
        assert_eq!(p.n_samples(), SampleIndex(300));
        let channel_conversion = [1.0, 2.0, 1.0, 0.5];
        let got = frame(&p, 7);
        for (c, cc) in channel_conversion.iter().enumerate() {
            let raw = (7 * (c as i32 + 1) - 100) as f64;
            let uv = (raw * 0.195e-6 * cc - 2e-6) * 1e6;
            assert!(
                (got[c] as f64 - uv).abs() < 1e-3,
                "channel {c}: {} µV, want {uv}",
                got[c]
            );
        }
    }
}

#[test]
fn channels_follow_the_series_electrodes_region() {
    for format in FORMATS {
        let p = format.open("good.nwb").unwrap();
        // Region [3, 0, 5, 1] into an electrodes table with ids 10..=15.
        assert_eq!(
            p.channel_map(),
            [ChannelId(13), ChannelId(10), ChannelId(15), ChannelId(11)]
        );
        // Probe-relative rel_x/rel_y, not the x/y brain coordinates.
        assert_eq!(
            p.channel_positions(),
            [[16.0, 20.0], [0.0, 0.0], [32.0, 20.0], [0.0, 20.0]]
        );
    }
}

#[test]
fn uint16_samples_are_read_unsigned() {
    for format in FORMATS {
        let p = format.open("uint16.nwb").unwrap();
        // data[t, c] = 40000 + t + c, conversion 1e-6 V → the raw value in µV.
        assert_eq!(frame(&p, 3), [40003.0, 40004.0, 40005.0, 40006.0]);
    }
}

#[test]
fn samples_are_scaled_from_their_stored_dtype() {
    for format in FORMATS {
        for (dtype, value) in [
            ("int8", -120.0),
            ("uint8", 250.0),
            ("int32", -2e9),
            ("uint32", 4e9),
            ("int64", -(2.0f32).powi(48)),
            ("float32", 0.125),
            ("float64", 1.0),
        ] {
            let p = format.open(&format!("{dtype}.nwb")).unwrap();
            assert_eq!(frame(&p, 0), [value; 4], "{dtype}");
        }
    }
}

#[test]
fn electrical_series_subtypes_are_accepted() {
    for format in FORMATS {
        let p = format.open("subtype.nwb").unwrap();
        assert_eq!(p.n_channels(), 4);
        assert_eq!(frame(&p, 0), [-100.0, -100.0, -100.0, -100.0]);
    }
}

fn check_custom_extension_spec(ty: &str, spec: &str, check: impl Fn(anyhow::Result<NwbProvider>)) {
    const SERIES: &str = "acquisition/TestSeriesRaw";
    const CACHE: &str = "specifications/ndx-sorrel-test/0.1.0/ndx-sorrel-test.extensions";
    for format in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let src = format.fixture("subtype.nwb");
        let path = dir.path().join(src.file_name().unwrap());
        match format {
            #[cfg(feature = "hdf5")]
            Format::Hdf5 => {
                use hdf5_metno::types::VarLenUnicode;
                std::fs::copy(src, &path).unwrap();
                let f = hdf5_metno::File::open_rw(&path).unwrap();
                f.group(SERIES)
                    .unwrap()
                    .attr("neurodata_type")
                    .unwrap()
                    .write_scalar(&ty.parse::<VarLenUnicode>().unwrap())
                    .unwrap();
                f.dataset(CACHE)
                    .unwrap()
                    .write_scalar(&spec.parse::<VarLenUnicode>().unwrap())
                    .unwrap();
            }
            #[cfg(feature = "zarr")]
            Format::Zarr => {
                zarr_tests::copy_store(&src, &path);
                let attrs = path.join(SERIES).join(".zattrs");
                let mut tags: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&attrs).unwrap()).unwrap();
                tags["neurodata_type"] = ty.into();
                std::fs::write(attrs, tags.to_string()).unwrap();
                let chunk = serde_json::json!([spec, "|O", [1]]);
                std::fs::write(path.join(CACHE).join("0"), chunk.to_string()).unwrap();
            }
        }
        check(NwbProvider::open_with(
            &path,
            NwbOpenParams {
                sample_rate: Some(1000.0), // The units-only fallback would also succeed.
                ..Default::default()
            },
        ));
    }
}

#[test]
fn conflicting_cached_parents_refuse_to_choose_a_clock() {
    for (ty, spec, conflict) in [
        // A local LFP extends ElectricalSeries, but core's LFP does not.
        (
            "LFP",
            r#"{"groups":[{"neurodata_type_def":"LFP","neurodata_type_inc":"ElectricalSeries"}]}"#,
            "LFP is defined with conflicting parents ElectricalSeries, NWBDataInterface",
        ),
        // A conflicting parent can occur further up the walk.
        (
            "RawDerived",
            r#"{"groups":[{"neurodata_type_def":"RawDerived","neurodata_type_inc":"ElectricalSeries"},{"neurodata_type_def":"ElectricalSeries","neurodata_type_inc":"NWBDataInterface"}]}"#,
            "ElectricalSeries is defined with conflicting parents NWBDataInterface, TimeSeries",
        ),
        // Even the built-in series name itself must check for conflicts.
        (
            "ElectricalSeries",
            r#"{"groups":[{"neurodata_type_def":"ElectricalSeries","neurodata_type_inc":"NWBDataInterface"}]}"#,
            "ElectricalSeries is defined with conflicting parents NWBDataInterface, TimeSeries",
        ),
    ] {
        check_custom_extension_spec(ty, spec, |result| {
            let err = result.err().expect("ambiguous ancestry must be refused");
            assert_eq!(
                err.to_string(),
                format!("NWB type {conflict} in the cached specifications; Sorrel cannot tell which applies")
            );
        });
    }
}

#[test]
fn duplicate_parents_and_unused_conflicts_do_not_change_the_clock() {
    let spec = r#"{"groups":[
        {"neurodata_type_def":"ElectricalSeries","neurodata_type_inc":"TimeSeries"},
        {"neurodata_type_def":"RawDerived","neurodata_type_inc":"ElectricalSeries"},
        {"neurodata_type_def":"LFP","neurodata_type_inc":"ElectricalSeries"}
    ]}"#;
    check_custom_extension_spec("RawDerived", spec, |result| {
        assert_eq!(
            result.unwrap().spike_times(ClusterId(2))[0],
            SampleIndex(50)
        );
    });
}

#[test]
fn subtype_discovery_uses_local_cached_specs_or_refuses_to_choose_a_clock() {
    for format in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let src = format.fixture("subtype.nwb");
        let path = dir.path().join(src.file_name().unwrap());
        let open = || {
            NwbProvider::open_with(
                &path,
                NwbOpenParams {
                    sample_rate: Some(1000.0), // A units-only fallback could otherwise succeed.
                    ..Default::default()
                },
            )
        };
        let check_clock = || {
            let p = open().unwrap();
            assert_eq!(p.spike_times(ClusterId(2))[0], SampleIndex(50));
        };
        match format {
            #[cfg(feature = "hdf5")]
            Format::Hdf5 => {
                std::fs::copy(src, &path).unwrap();
                let f = hdf5_metno::File::open_rw(&path).unwrap();
                f.relink("/specifications", "/cache").unwrap();
                drop(f);
                check_clock(); // PyNWB's existing .specloc object reference still points here.
                let f = hdf5_metno::File::open_rw(&path).unwrap();
                f.delete_attr(".specloc").unwrap();
                f.link_soft("/cache", "/specifications").unwrap();
                drop(f);
                check_clock();
                let f = hdf5_metno::File::open_rw(&path).unwrap();
                f.unlink("/cache").unwrap();
            }
            #[cfg(feature = "zarr")]
            Format::Zarr => {
                zarr_tests::copy_store(&src, &path);
                std::fs::rename(path.join("specifications"), path.join("cache")).unwrap();
                std::fs::write(path.join(".zattrs"), r#"{".specloc":"cache"}"#).unwrap();
                check_clock();
                std::fs::write(path.join(".zattrs"), r#"{".specloc":"../cache"}"#).unwrap();
            }
        }
        let err = open().err().expect("unverifiable ancestry");
        assert!(
            format!("{err:#}").contains("cannot determine ElectricalSeries ancestry"),
            "{err:#}"
        );
    }
}

#[test]
fn refuses_clock_rates_outside_the_exact_integer_region() {
    const LIMIT: f64 = 9_007_199_254_740_992.0;
    for format in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let src = format.fixture("good.nwb");
        let path = dir.path().join(src.file_name().unwrap());
        let clock = "/acquisition/ElectricalSeriesRaw/starting_time";
        match format {
            #[cfg(feature = "hdf5")]
            Format::Hdf5 => {
                std::fs::copy(src, &path).unwrap();
                let f = hdf5_metno::File::open_rw(&path).unwrap();
                f.dataset(clock)
                    .unwrap()
                    .attr("rate")
                    .unwrap()
                    .write_scalar(&LIMIT)
                    .unwrap();
            }
            #[cfg(feature = "zarr")]
            Format::Zarr => {
                zarr_tests::copy_store(&src, &path);
                std::fs::remove_file(path.join(".zmetadata")).unwrap();
                let attrs = path.join(&clock[1..]).join(".zattrs");
                std::fs::write(
                    &attrs,
                    r#"{"rate":36893488147419103231,"zarr_dtype":"scalar"}"#,
                )
                .unwrap();
                let err = NwbProvider::open(&path)
                    .err()
                    .expect("overflowing JSON integer");
                assert!(format!("{err:#}").contains("JSON integer"), "{err:#}");
                std::fs::write(
                    attrs,
                    format!(r#"{{"rate":{LIMIT},"zarr_dtype":"scalar"}}"#),
                )
                .unwrap();
            }
        }
        let err = NwbProvider::open(&path)
            .err()
            .expect("oversized stored rate");
        assert!(
            format!("{err:#}").contains("invalid sample rate"),
            "{err:#}"
        );
    }
}

#[test]
fn rejects_what_it_cannot_read_faithfully() {
    for format in FORMATS {
        let e = format.open_err("not_electrical.nwb");
        assert!(e.contains("ElectricalSeries"), "{e}");
        let e = format.open_err("uint64.nwb");
        assert!(e.contains("uint64"), "{e}");
        let e = format.open_err("irregular_timestamps.nwb");
        assert!(
            e.contains("irregular timestamps") && e.contains("197"),
            "{e}"
        );
    }
}

#[test]
fn timestamps_supply_the_same_time_base_as_starting_time() {
    for format in FORMATS {
        let p = format.open("timestamps.nwb").unwrap();
        let good = format.open("good.nwb").unwrap();
        assert_eq!(p.sample_rate(), 1000.0);
        assert_eq!(p.spike_times(ClusterId(0)), good.spike_times(ClusterId(0)));
        assert_eq!(frame(&p, 7), frame(&good, 7));
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn timestamps_and_close_units_resolution_are_both_selectable_clocks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("timestamps.nwb");
    std::fs::copy(fixture("timestamps.nwb"), &path).unwrap();
    let stored = {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let timestamps = file
            .dataset("/acquisition/ElectricalSeriesRaw/timestamps")
            .unwrap()
            .read_raw::<f64>()
            .unwrap();
        file.dataset("/units/spike_times")
            .unwrap()
            .new_attr::<f64>()
            .create("resolution")
            .unwrap()
            .write_scalar(&0.0009999995_f64)
            .unwrap();
        ((timestamps[timestamps.len() - 1] - timestamps[0]) / (timestamps.len() - 1) as f64).recip()
    };
    let units = 0.0009999995_f64.recip();
    let open = |raw_path, sample_rate| {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                raw_path,
                sample_rate,
                ..Default::default()
            },
        )
    };
    for raw_path in [None, Some(path.as_path())] {
        let expected = open(raw_path, None).unwrap();
        for rate in [stored, units] {
            let p = open(raw_path, Some(rate)).unwrap();
            assert_eq!(
                p.spike_times(ClusterId(0)),
                expected.spike_times(ClusterId(0))
            );
            assert!(p
                .identity_bytes()
                .windows(8)
                .any(|bytes| bytes == rate.to_le_bytes()));
        }
        let near = 1000.00000001;
        let err = open(raw_path, Some(near)).err().unwrap();
        assert_eq!(err.to_string(), format!("--sample-rate {near} Hz is not a clock this NWB declares; pass one of: {stored} Hz (series /acquisition/ElectricalSeriesRaw timestamps), {units} Hz (/units/spike_times resolution)"));
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn refuses_spikes_that_disagree_with_recorded_timestamps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("midpoint.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    let origin = 1_700_000_000.0_f64;
    let ulp = origin.next_up() - origin;
    let period = 128.0 * ulp;
    // The grid assigns the spike to the first sample of a new read block.
    let assigned = 65_536;
    let last = assigned + 3;
    let mut times: Vec<_> = (0..=last).map(|i| origin + i as f64 * period).collect();
    let midpoint = times[assigned - 1] + period / 2.0;
    let spike = midpoint + ulp;
    let (timestamps, spikes) = {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let series = file.group("/acquisition/ElectricalSeriesRaw").unwrap();
        series.unlink("starting_time").unwrap();
        series.unlink("data").unwrap();
        series
            .new_dataset::<i16>()
            .shape((times.len(), 4))
            .create("data")
            .unwrap();
        let timestamps = series
            .new_dataset_builder()
            .with_data(&times)
            .create("timestamps")
            .unwrap();
        (timestamps, file.dataset("/units/spike_times").unwrap())
    };
    let write_spikes = |t| {
        spikes
            .write(&[times[0], t, times[last], times[0], times[last]])
            .unwrap()
    };
    for t in [midpoint, spike] {
        write_spikes(t);
        let p = NwbProvider::open(&path).unwrap();
        assert_eq!(
            p.spike_times(ClusterId(0)),
            [
                SampleIndex(0),
                SampleIndex(assigned as u64),
                SampleIndex(last as u64)
            ]
        );
    }
    // Still a valid inferred grid, but the closest recorded sample is before the block boundary.
    write_spikes(spike);
    times[assigned - 1] += 3.0 * ulp;
    timestamps.write(&times).unwrap();
    let err = NwbProvider::open(&path).err().expect("mismapped midpoint");
    let err = format!("{err:#}");
    for text in [
        format!("unit 5: spike at {spike} s"),
        format!("assigned sample {assigned}"),
        format!("nearest recorded sample is {}", assigned - 1),
    ] {
        assert!(err.contains(&text), "{err}");
    }

    for t in [origin - period, times[last] + period] {
        spikes.write(&[t, t, t, t, t]).unwrap();
        let err = NwbProvider::open(&path).err().expect("out-of-range spike");
        assert!(
            format!("{err:#}").contains("outside the sample index range"),
            "{err:#}"
        );
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn spike_mapping_accepts_same_file_soft_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    for component in [
        "/acquisition/ElectricalSeriesRaw/starting_time",
        "/acquisition",
    ] {
        let original = fixture("good.nwb");
        std::fs::copy(&original, &path).unwrap();
        {
            let file = hdf5_metno::File::open_rw(&path).unwrap();
            file.relink(component, "/local_target").unwrap();
            file.link_soft("/local_target", component).unwrap();
        }
        for paired in [false, true] {
            let open = |raw: &std::path::Path| {
                let units = if paired {
                    fixture("units_only.nwb")
                } else {
                    raw.to_owned()
                };
                NwbProvider::open_with(
                    units,
                    NwbOpenParams {
                        raw_path: paired.then_some(raw),
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|err| panic!("{component} (paired: {paired}): {err:#}"))
            };
            let (actual, expected) = (open(&path), open(&original));
            assert_eq!(actual.sample_rate(), expected.sample_rate());
            assert_eq!(actual.starting_time(), expected.starting_time());
            assert_eq!(
                actual.spike_times(ClusterId(0)),
                expected.spike_times(ClusterId(0))
            );
            assert_eq!(frame(&actual, 7), frame(&expected, 7));
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn spike_mapping_datasets_must_be_stored_in_the_opened_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    let clock = "/acquisition/ElectricalSeriesRaw/starting_time";
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let external = dir.path().join("clock.bin");
        file.unlink(clock).unwrap();
        let st = file
            .new_dataset::<f64>()
            .external(external.to_str().unwrap(), 0, 8)
            .shape(())
            .create(clock)
            .unwrap();
        assert_eq!(st.dcpl().unwrap().get_external().unwrap().len(), 1);
        st.write_scalar(&0.5).unwrap();
        st.new_attr::<f64>()
            .create("rate")
            .unwrap()
            .write_scalar(&1000.0)
            .unwrap();
    }
    for (units, raw_path) in [
        (path.clone(), None),
        (fixture("units_only.nwb"), Some(path.as_path())),
    ] {
        let err = NwbProvider::open_with(
            units,
            NwbOpenParams {
                raw_path,
                ..Default::default()
            },
        )
        .err()
        .expect("external raw storage");
        let err = format!("{err:#}");
        assert!(
            err.contains(clock) && err.contains("external raw storage") && err.contains("--dat"),
            "{err}"
        );
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn soft_links_refuse_external_hops_cycles_and_dangling_targets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    let source = fixture("good.nwb");
    let clock = "/acquisition/ElectricalSeriesRaw/starting_time";
    std::fs::copy(&source, &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.unlink(clock).unwrap();
        file.link_external(
            source.to_str().unwrap(),
            "/acquisition/ElectricalSeriesRaw",
            "/sidecar",
        )
        .unwrap();
        file.link_soft(clock, "/loop").unwrap();
    }
    for (target, expected) in [
        (
            "/sidecar/starting_time",
            "/sidecar is an HDF5 external link",
        ),
        (
            "/loop",
            "soft link cycle at /acquisition/ElectricalSeriesRaw/starting_time",
        ),
        (
            "/acquisition/missing",
            "dangling HDF5 soft link /acquisition/ElectricalSeriesRaw/starting_time",
        ),
    ] {
        {
            let file = hdf5_metno::File::open_rw(&path).unwrap();
            file.link_soft(target, clock).unwrap();
        }
        let err = NwbProvider::open(&path).err().expect(target);
        let err = format!("{err:#}");
        assert!(err.contains(clock) && err.contains(expected), "{err}");
        hdf5_metno::File::open_rw(&path)
            .unwrap()
            .unlink(clock)
            .unwrap();
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn discovery_ignores_soft_linked_datasets_and_does_not_walk_group_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.create_group("/processing/behavior/Source")
            .unwrap()
            .new_dataset_builder()
            .with_data(&[0.0, 1.0])
            .create("timestamps")
            .unwrap();
        file.create_group("/processing/behavior/Acceleration")
            .unwrap()
            .link_soft("/processing/behavior/Source/timestamps", "timestamps")
            .unwrap();
        file.link_soft("/acquisition", "/processing/alias").unwrap();
        file.link_soft("/acquisition/ElectricalSeriesRaw", "/processing/RawAlias")
            .unwrap();
    }
    assert_eq!(NwbProvider::open(&path).unwrap().n_channels(), 4);
    let selected = |series| {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some(series),
                ..Default::default()
            },
        )
    };
    let alias =
        selected("/processing/alias/ElectricalSeriesRaw").unwrap_or_else(|err| panic!("{err:#}"));
    assert_eq!(
        frame(&alias, 7),
        frame(&NwbProvider::open(&path).unwrap(), 7)
    );
    let err = selected("missing")
        .err()
        .expect("missing series")
        .to_string();
    assert!(
        err.ends_with("available series: /acquisition/ElectricalSeriesRaw, /processing/RawAlias"),
        "{err}"
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn discovery_walks_a_soft_linked_processing_root_but_not_nested_aliases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.create_group("/shared/ecephys").unwrap();
        file.relink("/acquisition/ElectricalSeriesRaw", "/shared/ecephys/Raw")
            .unwrap();
        file.unlink("/processing").unwrap();
        file.link_soft("/shared", "/processing").unwrap();
        file.link_soft("/shared/ecephys", "/shared/alias").unwrap();
    }
    let err = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            series: Some("missing"),
            ..Default::default()
        },
    )
    .err()
    .expect("missing series")
    .to_string();
    assert!(
        err.ends_with("available series: /processing/ecephys/Raw"),
        "{err}"
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn only_acquisition_series_can_be_a_soft_link_and_declares_its_clock() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.create_group("/shared").unwrap();
        file.relink("/acquisition/ElectricalSeriesRaw", "/shared/Raw")
            .unwrap();
        file.link_soft("/shared/Raw", "/acquisition/Raw").unwrap();
    }
    let p = NwbProvider::open(&path).unwrap();
    assert_eq!(p.sample_rate(), 1000.0);
    assert_eq!(p.n_samples(), SampleIndex(300));
    let err = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            sample_rate: Some(2000.0),
            ..Default::default()
        },
    )
    .err()
    .expect("the aliased series declares a clock")
    .to_string();
    assert!(err.contains("not a clock this NWB declares"), "{err}");
    assert!(
        err.contains("series /acquisition/Raw starting_time.rate"),
        "{err}"
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn electrodes_region_accepts_a_relative_soft_link() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let series = file.group("/acquisition/ElectricalSeriesRaw").unwrap();
        series.relink("electrodes", "region").unwrap();
        series.link_soft("./region", "electrodes").unwrap();
    }
    let p = NwbProvider::open(&path).unwrap_or_else(|err| panic!("{err:#}"));
    let original = NwbProvider::open(fixture("good.nwb")).unwrap();
    assert_eq!(p.channel_map(), original.channel_map());
    assert_eq!(p.channel_positions(), original.channel_positions());
}

#[test]
fn series_selection_prefers_acquisition_and_lists_available_paths() {
    for format in FORMATS {
        let path = format.fixture("multiple_series.nwb");
        let default = NwbProvider::open(&path).unwrap();
        assert_eq!(frame(&default, 0), [1.0; 4]);
        for (series, value) in [
            ("A_first", 1.0),
            ("Z_second", 2.0),
            ("/acquisition/Z_second", 2.0),
            ("/processing/ecephys/FilteredEphys/Processed", 3.0),
        ] {
            let p = NwbProvider::open_with(
                &path,
                NwbOpenParams {
                    series: Some(series),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(frame(&p, 0), [value; 4]);
            assert_eq!(p.identity_bytes() == default.identity_bytes(), value == 1.0);
        }
        let err = NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some("Processed"),
                ..Default::default()
            },
        )
        .err()
        .unwrap()
        .to_string();
        for path in [
            "/acquisition/A_first",
            "/acquisition/Z_second",
            "/processing/ecephys/FilteredEphys/Processed",
        ] {
            assert!(err.contains(path), "{err}");
        }
    }
}

#[test]
fn units_only_have_no_trace_and_use_resolution_or_sample_rate() {
    for format in FORMATS {
        let p = format.open("units_only.nwb").unwrap();
        assert_eq!(p.sample_rate(), 1000.0);
        assert_eq!(p.n_samples(), SampleIndex(0));
        assert_eq!(
            p.session_span(),
            SessionSpan::contiguous(
                SampleIndex(550),
                SampleIndex(791),
                SpanSource::SpikeExtent {
                    rejected: Some("/intervals/trials"),
                },
            )
        );
        assert_eq!(p.channel_map(), (10..16).map(ChannelId).collect::<Vec<_>>());
        assert_eq!(p.channel_positions()[3], [16.0, 20.0]);
        assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(600));
        let window = p.trace(SampleIndex(12), 10);
        assert_eq!(window.n_channels, 6);
        assert_eq!(window.start, SampleIndex(12));
        assert!(window.samples.is_empty());
        let err = format.open_err("not_electrical.nwb");
        assert!(err.contains("--sample-rate"), "{err}");
        let p = NwbProvider::open_with(
            format.fixture("not_electrical.nwb"),
            NwbOpenParams {
                sample_rate: Some(2000.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(1200));
        let with_resolution = |sample_rate| {
            NwbProvider::open_with(
                format.fixture("units_only.nwb"),
                NwbOpenParams {
                    sample_rate: Some(sample_rate),
                    ..Default::default()
                },
            )
        };
        let exact = with_resolution(1000.0).unwrap();
        assert_eq!(exact.spike_times(ClusterId(0))[0], SampleIndex(600));
        let err = with_resolution(1000.00000001).err().unwrap();
        assert_eq!(err.to_string(), "--sample-rate 1000.00000001 Hz is not a clock this NWB declares; pass one of: 1000 Hz (/units/spike_times resolution)");
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn units_only_span_prefers_observations_then_epochs_then_trials() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("units.nwb");
    std::fs::copy(fixture("units_only.nwb"), &path).unwrap();
    let span = || NwbProvider::open(&path).unwrap().session_span();
    let table = |file: &hdf5_metno::File, path: &str, starts: &[f64], stops: &[f64]| {
        let group = file.create_group(path).unwrap();
        group
            .new_dataset_builder()
            .with_data(starts)
            .create("start_time")
            .unwrap();
        group
            .new_dataset_builder()
            .with_data(stops)
            .create("stop_time")
            .unwrap();
    };
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.unlink("/intervals/trials").unwrap();
    }
    let estimate = SessionSpan::contiguous(
        SampleIndex(550),
        SampleIndex(791),
        SpanSource::SpikeExtent { rejected: None },
    );
    assert_eq!(span(), estimate);
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        table(&file, "/intervals/trials", &[0.35], &[1.3]);
    }
    assert_eq!(
        span(),
        SessionSpan::contiguous(
            SampleIndex(350),
            SampleIndex(1300),
            SpanSource::Declared("/intervals/trials"),
        )
    );
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let obs = file
            .new_dataset::<f64>()
            .shape((4, 2))
            .create("/units/obs_intervals")
            .unwrap();
        // The 0.75 s spike is before the stop, although both round to 750.
        obs.write_raw(&[2.0, 2.05, 0.5, 0.7504, 0.49, 0.52, 0.4, 1.1])
            .unwrap();
        file.new_dataset_builder()
            .with_data(&[3_u64, 3, 4])
            .create("/units/obs_intervals_index")
            .unwrap();
        table(
            &file,
            "/intervals/epochs",
            &[2.0, 0.45, 0.35, 3.0, 5.0],
            &[3.0, 1.0, 0.9, 4.0, 5.0],
        );
    }
    assert_eq!(
        span(),
        SessionSpan::from_intervals(
            vec![(400.into(), 1100.into()), (2000.into(), 2050.into())],
            SpanSource::Declared("/units/obs_intervals"),
        )
    );
    let p = NwbProvider::open(&path).unwrap();
    let unit = p.unit_span(ClusterId(0));
    assert_eq!(unit.source, SpanSource::Declared("/units/obs_intervals"));
    assert_eq!(
        unit.intervals().collect::<Vec<_>>(),
        [(490.into(), 751.into()), (2000.into(), 2050.into())],
    );
    assert_eq!(p.unit_span(ClusterId(1)).duration_samples(), 0);
    assert_eq!(p.unit_span(ClusterId(2)).duration_samples(), 700);
    drop(p);
    for (target, string, expected) in [
        (c"/units/spike_times", false, "/intervals/epochs"),
        (c"/units/obs_intervals", false, "/units/obs_intervals"),
        (c"/units/obs_alias", false, "/units/obs_intervals"),
        (c"obs_alias", true, "/units/obs_intervals"),
        (c"/units/missing", true, "/intervals/epochs"),
    ] {
        {
            let file = hdf5_metno::File::open_rw(&path).unwrap();
            file.link_hard("/units/obs_intervals", "/units/obs_alias")
                .unwrap();
            let index = file.dataset("/units/obs_intervals_index").unwrap();
            if string {
                use hdf5_metno::types::VarLenUnicode;
                let path: VarLenUnicode = target.to_str().unwrap().parse().unwrap();
                index
                    .new_attr::<VarLenUnicode>()
                    .create("target")
                    .unwrap()
                    .write_scalar(&path)
                    .unwrap();
            } else {
                object_ref_attr(&index, c"target", target);
            }
        }
        assert_eq!(span().source, SpanSource::Declared(expected));
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.unlink("/units/obs_alias").unwrap();
        file.unlink("/units/obs_intervals_index").unwrap();
        file.new_dataset_builder()
            .with_data(&[3_u64, 3, 4])
            .create("/units/obs_intervals_index")
            .unwrap();
    }
    {
        // A spike at the closed stop_time endpoint (0.75 s) is covered.
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.dataset("/units/obs_intervals")
            .unwrap()
            .write_raw(&[2.0, 2.05, 0.5, 0.75, 0.49, 0.52, 0.4, 1.1])
            .unwrap();
    }
    let p = NwbProvider::open(&path).unwrap();
    assert_eq!(
        p.session_span().source,
        SpanSource::Declared("/units/obs_intervals")
    );
    assert_eq!(
        p.unit_span(ClusterId(0)).intervals().collect::<Vec<_>>(),
        [(490.into(), 751.into()), (2000.into(), 2050.into())],
    );
    drop(p);
    {
        // A spike strictly past stop_time (0.75 s > 0.7499 s, even when both
        // round to sample 750) is outside the interval and falls back to epochs.
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.dataset("/units/obs_intervals")
            .unwrap()
            .write_raw(&[2.0, 2.05, 0.5, 0.7499, 0.49, 0.52, 0.4, 1.1])
            .unwrap();
    }
    assert_eq!(span().source, SpanSource::Declared("/intervals/epochs"));
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.dataset("/units/obs_intervals")
            .unwrap()
            .write_raw(&[2.0, 2.05, 0.5, 0.7504, 0.49, 0.52, 0.4, 1.1])
            .unwrap();
        // Unit 0 still has spikes in the session union, but not in its own
        // (now empty) observation row. Reject observations for all units.
        file.dataset("/units/obs_intervals_index")
            .unwrap()
            .write_raw(&[0_u64, 0, 4])
            .unwrap();
    }
    let epoch_span = span();
    assert_eq!(epoch_span.start, SampleIndex(350));
    assert_eq!(epoch_span.end, SampleIndex(4000));
    assert_eq!(epoch_span.source, SpanSource::Declared("/intervals/epochs"));
    assert_eq!(epoch_span.duration_samples(), 2650);
    assert_eq!(epoch_span.extent_samples(), 3650);
    assert_eq!(epoch_span.n_intervals(), 2);
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        // Now epochs have a gap around the spikes despite covering their extent.
        file.dataset("/intervals/epochs/stop_time")
            .unwrap()
            .write_raw(&[3.0, 0.49, 0.44, 4.0, 5.0])
            .unwrap();
    }
    assert_eq!(span().source, SpanSource::Declared("/intervals/trials"));
    let replace_index = |set_index: &dyn Fn(&hdf5_metno::File)| {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.unlink("/units/obs_intervals_index").unwrap();
        set_index(&file);
    };
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.unlink("/intervals/epochs").unwrap();
    }
    replace_index(&|file| {
        file.new_dataset_builder()
            .with_data(&[3_i64, 3, 4])
            .create("/units/obs_intervals_index")
            .unwrap();
    });
    assert_eq!(span().source, SpanSource::Declared("/units/obs_intervals"));
    hdf5_metno::File::open_rw(&path)
        .unwrap()
        .dataset("/units/obs_intervals_index")
        .unwrap()
        .write_raw(&[-1_i64, 0, 4])
        .unwrap();
    assert_eq!(span().source, SpanSource::Declared("/intervals/trials"));
    hdf5_metno::File::open_rw(&path)
        .unwrap()
        .unlink("/intervals/trials")
        .unwrap();
    assert_eq!(span(), estimate);
    replace_index(&|file| {
        file.new_dataset_builder()
            .with_data(&[0.0_f64, 0.0, 4.0])
            .create("/units/obs_intervals_index")
            .unwrap();
    });
    assert_eq!(span(), estimate);
}

#[cfg(feature = "hdf5")]
#[test]
fn series_selection_processing_only_needs_an_explicit_clock() {
    const LFP: &str = "/processing/ecephys/LFP/lfp";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lfp.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    {
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        file.create_group("/processing/ecephys/LFP").unwrap();
        file.relink("/acquisition/ElectricalSeriesRaw", LFP)
            .unwrap();
        file.dataset(&format!("{LFP}/starting_time"))
            .unwrap()
            .attr("rate")
            .unwrap()
            .write_scalar(&1250.0)
            .unwrap();
    }
    let err = NwbProvider::open(&path).err().unwrap().to_string();
    for text in [
        "no /acquisition ElectricalSeries",
        "no /units/spike_times resolution",
        LFP,
        "not a spike clock",
        "--sample-rate HZ",
        "--nwb-series",
    ] {
        assert!(err.contains(text), "{err}");
    }
    let open = |series, sample_rate| {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series,
                sample_rate,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let units = open(None, Some(20_000.0));
    assert_eq!(units.sample_rate(), 20_000.0);
    assert_eq!(units.spike_times(ClusterId(0))[0], SampleIndex(12_000));
    assert_eq!(units.n_samples(), SampleIndex(0));
    assert!(frame(&units, 0).is_empty());
    let lfp = open(Some(LFP), None);
    assert_eq!(lfp.sample_rate(), 1250.0);
    assert_eq!(lfp.spike_times(ClusterId(0))[0], SampleIndex(125));
    assert_eq!(lfp.n_samples(), SampleIndex(300));

    let err = NwbProvider::open_with(
        &path,
        NwbOpenParams {
            raw_path: Some(&path),
            ..Default::default()
        },
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("--nwb-series") && err.contains(LFP), "{err}");
}

#[cfg(feature = "hdf5")]
#[test]
fn series_selection_prefers_rank_one_acquisition_over_rank_two_processing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.nwb");
    std::fs::copy(fixture("one_channel.nwb"), &path).unwrap();
    {
        use hdf5_metno::types::VarLenUnicode;
        let file = hdf5_metno::File::open_rw(&path).unwrap();
        let lfp = file.create_group("/processing/ecephys/LFP/lfp").unwrap();
        lfp.new_attr::<VarLenUnicode>()
            .create("neurodata_type")
            .unwrap()
            .write_scalar(&"ElectricalSeries".parse::<VarLenUnicode>().unwrap())
            .unwrap();
        lfp.new_dataset::<i16>()
            .shape((300, 2))
            .create("data")
            .unwrap();
    }
    let p = NwbProvider::open(&path).unwrap();
    assert_eq!(p.sample_rate(), 1000.0);
    assert_eq!(frame(&p, 297), [297.0]);
    assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(100));
}

#[cfg(feature = "hdf5")]
#[test]
fn later_series_never_inherits_a_linked_earlier_series_legacy_seal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy-linked.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    const SELECTED: &str = "/acquisition/ElectricalSeriesRaw";
    let open = || {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some(SELECTED),
                ..Default::default()
            },
        )
        .unwrap()
    };
    assert_eq!(open().identity_bytes().len(), 32);

    let file = hdf5_metno::File::open_rw(&path).unwrap();
    let earlier = file.create_group("/acquisition/AClock").unwrap();
    let ty = file
        .group(SELECTED)
        .unwrap()
        .attr("neurodata_type")
        .unwrap()
        .read_scalar::<hdf5_metno::types::VarLenUnicode>()
        .unwrap();
    earlier
        .new_attr::<hdf5_metno::types::VarLenUnicode>()
        .create("neurodata_type")
        .unwrap()
        .write_scalar(&ty)
        .unwrap();
    let start = earlier
        .new_dataset::<f64>()
        .create("starting_time")
        .unwrap();
    start.write_scalar(&0.5).unwrap();
    start
        .new_attr::<f64>()
        .create("rate")
        .unwrap()
        .write_scalar(&2000.0)
        .unwrap();
    for target in ["/acquisition/ElectricalSeriesRaw/data", "/missing"] {
        earlier.link_soft(target, "data").unwrap();
        file.flush().unwrap();
        let p = open();
        assert_eq!(p.sample_rate(), 1000.0);
        let seal = p.identity_bytes();
        assert_eq!(seal.get(32..32 + SELECTED.len()), Some(SELECTED.as_bytes()));
        earlier.unlink("data").unwrap();
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn legacy_seal_is_declined_for_later_soft_linked_members_or_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recording.nwb");
    std::fs::copy(fixture("good.nwb"), &path).unwrap();
    const SELECTED: &str = "/acquisition/ElectricalSeriesRaw";
    let seal = || NwbProvider::open(&path).unwrap().identity_bytes();
    assert_eq!(seal().len(), 32);

    let file = hdf5_metno::File::open_rw(&path).unwrap();
    file.create_group("/shared/Other").unwrap();
    file.link_soft("/shared/Other", "/acquisition/ZOther")
        .unwrap();
    file.flush().unwrap();
    assert_eq!(
        seal().get(32..32 + SELECTED.len()),
        Some(SELECTED.as_bytes())
    );

    file.unlink("/acquisition/ZOther").unwrap();
    let later = file.create_group("/acquisition/ZOther").unwrap();
    later
        .link_soft("/acquisition/ElectricalSeriesRaw/data", "data")
        .unwrap();
    file.flush().unwrap();
    assert_eq!(
        seal().get(32..32 + SELECTED.len()),
        Some(SELECTED.as_bytes())
    );
}

#[test]
fn paired_raw_uses_its_series_channels_and_time_base() {
    for format in FORMATS {
        for raw_format in FORMATS {
            let raw = raw_format.fixture("raw_only.nwb");
            let p = NwbProvider::open_with(
                format.fixture("units_only.nwb"),
                NwbOpenParams {
                    raw_path: Some(&raw),
                    series: Some("ElectricalSeriesRaw"),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(p.sample_rate(), 1000.0);
            assert_eq!(p.n_samples(), SampleIndex(300));
            assert_eq!(
                p.channel_map(),
                [ChannelId(13), ChannelId(10), ChannelId(15), ChannelId(11)]
            );
            assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(100));
            assert_eq!(frame(&p, 0), [-100.0; 4]);
            assert!(format.open_err("raw_only.nwb").contains("/units"));

            let err = NwbProvider::open_with(
                format.fixture("not_electrical.nwb"),
                NwbOpenParams {
                    raw_path: Some(&raw),
                    sample_rate: Some(2000.0),
                    ..Default::default()
                },
            )
            .err()
            .unwrap()
            .to_string();
            assert_eq!(err, "--sample-rate 2000 Hz is not a clock this NWB declares; pass one of: 1000 Hz (series /acquisition/ElectricalSeriesRaw starting_time.rate)");
            let err = NwbProvider::open_with(
                format.fixture("units_only.nwb"),
                NwbOpenParams {
                    raw_path: Some(&format.fixture("not_electrical.nwb")),
                    ..Default::default()
                },
            )
            .err()
            .unwrap()
            .to_string();
            assert!(err.contains("available series: none"), "{err}");
        }
    }
}

#[test]
fn refuses_linked_optional_channel_conversion() {
    for &format in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let series = "/acquisition/ElectricalSeriesRaw";
        let name = format!("{series}/channel_conversion");
        let path = replace_member_with_link(format, dir.path(), series, "channel_conversion");
        let err = NwbProvider::open(path)
            .err()
            .expect("linked gain must fail");
        assert!(format!("{err:#}").contains(&name), "{err:#}");
    }
}

#[test]
fn unresolved_acquisition_link_prevents_clock_fallback() {
    for &format in FORMATS {
        let dir = tempfile::tempdir().unwrap();
        let path =
            replace_member_with_link(format, dir.path(), "/acquisition", "ElectricalSeriesRaw");
        for series in [None, Some("/acquisition/ElectricalSeriesRaw")] {
            let err = NwbProvider::open_with(
                &path,
                NwbOpenParams {
                    series,
                    sample_rate: Some(1000.0),
                    ..Default::default()
                },
            )
            .err()
            .expect("an unresolved series must not change the clock");
            let err = format!("{err:#}");
            assert!(
                err.contains("/acquisition/ElectricalSeriesRaw") && err.contains("link"),
                "{err}"
            );
        }
    }
}

fn replace_member_with_link(
    format: Format,
    dir: &std::path::Path,
    parent: &str,
    name: &str,
) -> PathBuf {
    let fixture = format.fixture("good.nwb");
    let path = dir.join(fixture.file_name().unwrap());
    let member = format!("{parent}/{name}");
    match format {
        #[cfg(feature = "hdf5")]
        Format::Hdf5 => {
            std::fs::copy(fixture, &path).unwrap();
            let file = hdf5_metno::File::open_rw(&path).unwrap();
            file.unlink(&member).unwrap();
            file.link_external("missing.nwb", &member, &member).unwrap();
        }
        #[cfg(feature = "zarr")]
        Format::Zarr => {
            use std::fs;
            zarr_tests::copy_store(&fixture, &path);
            // This test edits per-node metadata to exercise link handling.
            fs::remove_file(path.join(".zmetadata")).unwrap();
            fs::remove_dir_all(path.join(&member[1..])).unwrap();
            let attrs = path.join(&parent[1..]).join(".zattrs");
            let mut json = if attrs.exists() {
                serde_json::from_slice(&fs::read(&attrs).unwrap()).unwrap()
            } else {
                serde_json::json!({})
            };
            json["zarr_link"] = serde_json::json!([{ "name": name, "source": "../missing.nwb.zarr", "path": member }]);
            fs::write(attrs, serde_json::to_vec(&json).unwrap()).unwrap();
        }
    }
    path
}

#[cfg(feature = "zarr")]
#[path = "support/zarr_v2.rs"]
mod zarr_v2;

#[cfg(feature = "zarr")]
mod zarr_tests {
    use super::*;
    use std::{fs, path::Path, time::Duration};

    pub(super) fn copy_store(src: &Path, dst: &Path) {
        fs::create_dir(dst).unwrap();
        for entry in fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let target = dst.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_store(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    #[test]
    fn units_only_limits_gzip_timestamp_chunk_reads_even_when_localizing_a_jump() {
        use serde_json::{json, Value};
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("chunked.nwb.zarr");
        copy_store(&Format::Zarr.fixture("timestamps.nwb"), &store);
        let series = store.join("acquisition/ElectricalSeriesRaw");
        let times = series.join("timestamps");
        let array = series.join("data/.zarray");
        let mut data: Value = serde_json::from_slice(&fs::read(&array).unwrap()).unwrap();
        data["shape"][0] = json!(512);
        fs::write(array, data.to_string()).unwrap();
        fs::write(
            times.join(".zarray"),
            json!({
                "zarr_format": 2, "shape": [512], "chunks": [8], "dtype": "<f8",
                "compressor": {"id": "gzip", "level": 1}, "fill_value": 0.0,
                "filters": null, "order": "C",
            })
            .to_string(),
        )
        .unwrap();
        for (next, gap, sampled_jump) in [
            (0, 0.0, false),
            (35 * 8 + 4, 1.0, false),
            (36 * 8 + 4, 1.0, true),
        ] {
            for chunk in 0..64 {
                let key = times.join(chunk.to_string());
                // Unselected chunks must never be decoded, including during
                // binary search. A read of any of them would refuse the probe.
                if chunk % 9 != 0 {
                    fs::write(key, b"not a gzip chunk").unwrap();
                    continue;
                }
                let mut codec = flate2::write::GzEncoder::new(
                    fs::File::create(key).unwrap(),
                    flate2::Compression::fast(),
                );
                for i in chunk * 8..(chunk + 1) * 8 {
                    let time = i as f64 / 1000.0 + if i >= next { gap } else { 0.0 };
                    codec.write_all(&time.to_le_bytes()).unwrap();
                }
                codec.finish().unwrap();
            }
            let units = NwbProvider::open_with(
                &store,
                NwbOpenParams {
                    series: Some("none"),
                    sample_rate: Some(1000.0),
                    ..Default::default()
                },
            )
            .unwrap();
            let provenance = units.trace_provenance();
            let skipped = &provenance["skipped_series"];
            if !sampled_jump {
                assert_eq!(skipped["status"], "not fully checked", "{skipped}");
                assert!(skipped["message"].as_str().unwrap().contains("8-chunk"));
            } else {
                assert_eq!(skipped["check"], "timestamp grid", "{skipped}");
                assert_eq!(skipped["sample"], next - 1);
                assert_eq!(skipped["next_sample"], next);
            }
        }
    }

    #[test]
    fn zarr_clock_choice_is_exact_and_clock_arrays_require_little_endian_floats() {
        use serde_json::{json, Value};

        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("clocks.nwb.zarr");
        copy_store(&Format::Zarr.fixture("good.nwb"), &store);
        fs::remove_file(store.join(".zmetadata")).unwrap();
        let spikes = store.join("units/spike_times");
        let resolution = 1000.0005_f64.recip();
        let attrs = spikes.join(".zattrs");
        let mut json: Value = serde_json::from_slice(&fs::read(&attrs).unwrap()).unwrap();
        json["resolution"] = json!(resolution);
        fs::write(attrs, json.to_string()).unwrap();
        let array = spikes.join(".zarray");
        let mut meta: Value = serde_json::from_slice(&fs::read(&array).unwrap()).unwrap();
        meta["compressor"] = Value::Null;
        fs::write(&array, meta.to_string()).unwrap();
        fs::write(
            spikes.join("0"),
            [0.600499975_f64, 0.7, 0.75, 0.55, 0.79]
                .map(f64::to_le_bytes)
                .concat(),
        )
        .unwrap();
        let open = |sample_rate| {
            NwbProvider::open_with(
                &store,
                NwbOpenParams {
                    sample_rate,
                    ..Default::default()
                },
            )
        };
        let err = open(None).err().expect("ambiguous clocks");
        assert!(format!("{err:#}").contains("100 vs 101"), "{err:#}");
        let series = open(Some(1000.0)).unwrap();
        let units = open(Some(resolution.recip())).unwrap();
        assert_eq!(series.spike_times(ClusterId(0))[0], SampleIndex(100));
        assert_eq!(units.spike_times(ClusterId(0))[0], SampleIndex(101));
        assert_ne!(series.identity_bytes(), units.identity_bytes());
        let err = open(Some(1000.0_f64.next_up()))
            .err()
            .expect("undeclared rate");
        assert!(err.to_string().contains("is not a clock this NWB declares"));

        for dtype in [">f8", "<i8"] {
            meta["dtype"] = json!(dtype);
            meta["fill_value"] = json!(0);
            fs::write(&array, meta.to_string()).unwrap();
            let err = open(Some(1000.0)).err().expect(dtype);
            assert!(format!("{err:#}").contains("/units/spike_times must be stored as Zarr v2 little-endian IEEE float32 or float64"), "{err:#}");
        }
    }

    #[test]
    fn refuses_linked_clock_even_when_target_is_in_the_store() {
        let err = Format::Zarr.open_err("linked_clock.nwb");
        assert!(
            err.contains("timestamps must be stored in this file")
                && err.contains("external zarr_link"),
            "{err}"
        );

        let temp = tempfile::tempdir().unwrap();
        let store = temp.path().join("local.nwb.zarr");
        copy_store(&Format::Zarr.fixture("linked_clock.nwb"), &store);
        let src = Format::Zarr
            .fixture("timestamps.nwb")
            .join("acquisition/ElectricalSeriesRaw/timestamps");
        copy_store(&src, &store.join("clock"));
        let path = store.join("acquisition/ElectricalSeriesRaw/.zattrs");
        let mut attrs: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        attrs["zarr_link"][0]["source"] = ".".into();
        attrs["zarr_link"][0]["path"] = "/clock".into();
        fs::write(path, serde_json::to_vec(&attrs).unwrap()).unwrap();
        let err = NwbProvider::open(&store).err().expect("linked clock");
        let err = format!("{err:#}");
        assert!(
            err.contains("timestamps must be stored in this file") && err.contains("soft link"),
            "{err}"
        );
    }

    #[test]
    fn electrode_region_resolves_its_local_table_reference() {
        let temp = tempfile::tempdir().unwrap();
        let store = temp.path().join("region.nwb.zarr");
        copy_store(&Format::Zarr.fixture("good.nwb"), &store);
        fs::remove_file(store.join(".zmetadata")).unwrap();
        fs::rename(
            store.join("general/extracellular_ephys/electrodes"),
            store.join("alternate_table"),
        )
        .unwrap();
        let path = store.join("acquisition/ElectricalSeriesRaw/electrodes/.zattrs");
        let mut attrs: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        attrs["table"]["value"]["path"] = "/alternate_table".into();
        fs::write(&path, serde_json::to_vec(&attrs).unwrap()).unwrap();
        let p = NwbProvider::open(&store).unwrap();
        assert_eq!(
            p.channel_map(),
            [ChannelId(13), ChannelId(10), ChannelId(15), ChannelId(11)]
        );
        attrs["table"]["value"]["source"] = "../external.nwb.zarr".into();
        fs::write(path, serde_json::to_vec(&attrs).unwrap()).unwrap();
        let err = NwbProvider::open(&store).err().expect("external table");
        assert!(
            format!("{err:#}").contains("external Zarr object reference table"),
            "{err:#}"
        );
    }

    #[test]
    fn chunk_and_metadata_edits_invalidate_identity() {
        let temp = tempfile::tempdir().unwrap();
        let store = temp.path().join("units.nwb.zarr");
        copy_store(&Format::Zarr.fixture("units_only.nwb"), &store);
        let seal = || NwbProvider::open(&store).unwrap().identity_bytes();
        let original = seal();
        let array = store.join("units/spike_times");
        let chunk = array.join("0");
        let original_chunk = fs::read(&chunk).unwrap();
        let stamp = fs::metadata(&chunk).unwrap().modified().unwrap();
        // Sorrel's Blosc plugin only decodes; replace the chunk with a
        // numcodecs-encoded version containing different spike times.
        let edited_chunk = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../release/fixtures/zarr-blosc/edited-spikes.bin");
        fs::copy(edited_chunk, &chunk).unwrap();
        assert_ne!(original_chunk, fs::read(&chunk).unwrap());
        let file = fs::OpenOptions::new().write(true).open(&chunk).unwrap();
        file.set_modified(stamp - Duration::from_secs(2)).unwrap();
        let edited = seal();
        assert_ne!(original, edited);

        let attrs = array.join(".zattrs");
        let timestamp = fs::metadata(&attrs).unwrap().modified().unwrap();
        let text = fs::read_to_string(&attrs).unwrap().replacen('\n', "\t", 1);
        fs::write(&attrs, text).unwrap();
        fs::File::options()
            .write(true)
            .open(&attrs)
            .unwrap()
            .set_modified(timestamp)
            .unwrap();
        assert_ne!(edited, seal());
    }
}

#[test]
fn reads_python_export_metadata_by_unit_row() {
    for format in FORMATS {
        let p = format.open("curated_units.nwb").unwrap();
        assert_eq!(p.n_channels(), 0);
        assert_eq!(p.initial_labels(), [PhyLabel::Mua, PhyLabel::Good]);
        assert_eq!(
            p.initial_tags(),
            [
                vec![],
                vec!["split".to_string(), "review:waveform".to_string()]
            ]
        );
        assert_eq!(p.sorter().as_deref(), Some("kilosort4"));
        let annotations = p.initial_annotations();
        assert_eq!(annotations[0].origin, "Auto[kilosort4]");
        assert_eq!(annotations[1].origin, "Sorrel[Manual]");
        assert_eq!(
            annotations[1].parents,
            [ClusterId(0)],
            "parent 77 has no row"
        );
        assert_eq!(p.unit_id(ClusterId(1)), 5);
        assert_eq!(p.unit_id_json(ClusterId(0)), serde_json::json!("007"));
        assert_eq!(p.unit_id_json(ClusterId(1)), serde_json::json!("unit_a"));
        assert_eq!(p.unit_id_json(ClusterId(2)), serde_json::json!("10"));
        assert_eq!(p.metric_names(), ["l_ratio", "n_spikes"]);
        assert_eq!(p.metric_values("n_spikes").unwrap(), [2.0, 3.0]);
        let l_ratio = p.metric_values("l_ratio").unwrap();
        assert!(l_ratio[0].is_nan());
        assert_eq!(l_ratio[1], 0.25);
    }
}

#[test]
fn paired_series_supplies_rate_without_units_resolution() {
    for format in FORMATS {
        let raw = format.fixture("raw_only.nwb");
        let p = NwbProvider::open_with(
            format.fixture("not_electrical.nwb"),
            NwbOpenParams {
                raw_path: Some(&raw),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.spike_times(ClusterId(0))[0], SampleIndex(100));
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn single_file_float32_maps_long_recording_at_either_exact_clock() {
    let err = Format::Hdf5.open_err("precise_rate_long.nwb");
    for part in [
        "30000.123046875 Hz",
        "30000.123 Hz",
        "1 spike",
        "unit 0 spike 0",
        "330000001 vs 330000000",
        "--sample-rate <Hz>",
    ] {
        assert!(err.contains(part), "{err}");
    }
    for (rate, sample) in [(30000.123, 330_000_000), (30000.123046875, 330_000_001)] {
        let p = NwbProvider::open_with(
            fixture("precise_rate_long.nwb"),
            NwbOpenParams {
                sample_rate: Some(rate),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.n_samples(), SampleIndex(330_000_002));
        assert_eq!(p.spike_times(ClusterId(0)), [SampleIndex(sample)]);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn single_file_float32_rate_does_not_assume_resampled_units_use_acquisition_clock() {
    let path = fixture("resampled_units_clock.nwb");
    let open = |sample_rate| {
        NwbProvider::open_with(
            &path,
            NwbOpenParams {
                series: Some("ElectricalSeriesRaw"),
                sample_rate,
                ..Default::default()
            },
        )
    };
    let err = format!(
        "{:#}",
        open(None).err().expect("ambiguous clocks must be refused")
    );
    // Taking the reciprocal of the stored resolution can move the last bit.
    for part in ["30000 Hz", "29999.99909", "101 vs 100"] {
        assert!(err.contains(part), "{err}");
    }
    let p = open(Some(30000.0)).unwrap();
    assert_eq!(p.spike_times(ClusterId(0)), [SampleIndex(101)]);
}

#[cfg(feature = "hdf5")]
#[test]
fn single_file_float64_maps_long_recording_at_either_exact_clock() {
    let name = "close_f64_rate_long.nwb";
    let err = Format::Hdf5.open_err(name);
    assert!(err.contains("660000001 vs 660000000"), "{err}");
    assert!(err.contains("--sample-rate <Hz>"), "{err}");

    for (rate, sample) in [
        (30000.123, 660_000_000),
        (30_000.123_026_999_998, 660_000_001),
    ] {
        let p = NwbProvider::open_with(
            fixture(name),
            NwbOpenParams {
                sample_rate: Some(rate),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.spike_times(ClusterId(0)), [SampleIndex(sample)]);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn reviewer_short_files_require_exact_clock_values() {
    let dir = tempfile::tempdir().unwrap();
    // Keep the attribute types of the committed source files. All three
    // spikes are close enough to a half-sample to expose a changed clock.
    for (name, source, stored, resolution, spike, near, stored_sample) in [
        (
            "near-f64.nwb",
            "close_f64_rate_short.nwb",
            30000.0_f64,
            3.3333333305555553e-5_f64,
            0.503_349_999_997_487_5_f64,
            30000.00002,
            100,
        ),
        (
            "near-f32.nwb",
            "precise_rate_short.nwb",
            30000.0,
            3.333333332222222e-5,
            0.5033499999991067,
            30000.000006,
            100,
        ),
        (
            "approx-short.nwb",
            "close_f64_rate_short.nwb",
            30000.000029,
            3.333333322222222e-5,
            0.5033499999983333,
            30000.0,
            101,
        ),
    ] {
        let path = dir.path().join(name);
        std::fs::copy(fixture(source), &path).unwrap();
        {
            let f = hdf5_metno::File::open_rw(&path).unwrap();
            let start = f
                .dataset("/acquisition/ElectricalSeriesRaw/starting_time")
                .unwrap();
            start.write_scalar(&0.5_f64).unwrap();
            start.attr("rate").unwrap().write_scalar(&stored).unwrap();
            let spikes = f.dataset("/units/spike_times").unwrap();
            spikes
                .attr("resolution")
                .unwrap()
                .write_scalar(&resolution)
                .unwrap();
            spikes.write_raw(&[spike]).unwrap();
        }
        let open = |sample_rate| {
            NwbProvider::open_with(
                &path,
                NwbOpenParams {
                    sample_rate,
                    ..Default::default()
                },
            )
        };
        let units = resolution.recip();
        for (rate, sample) in [(stored, stored_sample), (units, 101)] {
            let p = open(Some(rate)).unwrap();
            assert_eq!(
                p.spike_times(ClusterId(0)),
                [SampleIndex(sample)],
                "{name} at {rate}"
            );
        }
        let err = open(Some(near)).err().expect(name);
        assert_eq!(err.to_string(), format!("--sample-rate {near} Hz is not a clock this NWB declares; pass one of: {stored} Hz (series /acquisition/ElectricalSeriesRaw starting_time.rate), {units} Hz (/units/spike_times resolution)"));
        if stored_sample == 101 {
            let default = open(None).unwrap();
            assert_eq!(default.spike_times(ClusterId(0)), [SampleIndex(101)]);
            assert_eq!(
                default.identity_bytes(),
                open(Some(units)).unwrap().identity_bytes()
            );
        } else {
            let err = open(None).err().expect(name);
            assert!(format!("{err:#}").contains("100 vs 101"), "{name}: {err:#}");
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn clock_values_must_be_stored_as_float32_or_float64() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("int-rate.nwb");
    std::fs::copy(fixture("close_f64_rate_short.nwb"), &path).unwrap();
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        let st = f
            .dataset("/acquisition/ElectricalSeriesRaw/starting_time")
            .unwrap();
        st.delete_attr("rate").unwrap();
        st.new_attr::<i32>()
            .create("rate")
            .unwrap()
            .write_scalar(&30000)
            .unwrap();
    }
    let err = format!("{:#}", NwbProvider::open(&path).err().expect("refused"));
    assert!(
        err.contains("starting_time rate must be stored as native IEEE float32 or float64"),
        "{err}"
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn single_file_refuses_a_resolution_it_cannot_read_exactly() {
    // A swallowed storage error would erase the competing Units clock.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("int-resolution.nwb");
    std::fs::copy(fixture("close_f64_rate_short.nwb"), &path).unwrap();
    {
        let f = hdf5_metno::File::open_rw(&path).unwrap();
        let spikes = f.dataset("/units/spike_times").unwrap();
        spikes.delete_attr("resolution").unwrap();
        spikes
            .new_attr::<i32>()
            .create("resolution")
            .unwrap()
            .write_scalar(&1)
            .unwrap();
    }
    let err = format!("{:#}", NwbProvider::open(&path).err().expect("refused"));
    assert!(
        err.contains("resolution must be stored as native IEEE"),
        "{err}"
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn coarse_units_resolution_is_ignored_only_in_a_single_file() {
    let dir = tempfile::tempdir().unwrap();
    let sorting = dir.path().join("coarse.nwb");
    let raw = fixture("close_f64_rate_short.nwb");
    std::fs::copy(&raw, &sorting).unwrap();
    hdf5_metno::File::open_rw(&sorting)
        .unwrap()
        .dataset("/units/spike_times")
        .unwrap()
        .attr("resolution")
        .unwrap()
        .write_scalar(&1e-4_f64)
        .unwrap();

    let p = NwbProvider::open(&sorting).unwrap();
    assert_eq!(p.sample_rate(), 30000.123_f32);
    assert_eq!(p.spike_times(ClusterId(0)), [SampleIndex(100)]);
    let err = NwbProvider::open_with(
        &sorting,
        NwbOpenParams {
            sample_rate: Some(10000.0),
            ..Default::default()
        },
    )
    .err()
    .unwrap();
    assert_eq!(err.to_string(), "--sample-rate 10000 Hz is not a clock this NWB declares; pass one of: 30000.123026999998 Hz (series /acquisition/ElectricalSeriesRaw starting_time.rate)");

    let err = NwbProvider::open_with(
        &sorting,
        NwbOpenParams {
            raw_path: Some(&raw),
            ..Default::default()
        },
    )
    .err()
    .expect("a paired sorting with an incompatible rate must be refused");
    assert!(err.to_string().contains("NWB rate mismatch"), "{err:#}");
}

#[cfg(feature = "hdf5")]
#[test]
fn paired_rate_within_one_ppm_requires_mapping_agreement() {
    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("raw.nwb");
    let sorting = fixture("close_f64_rate_long.nwb");
    std::fs::copy(&sorting, &raw).unwrap();
    hdf5_metno::File::open_rw(&raw)
        .unwrap()
        .dataset("/acquisition/ElectricalSeriesRaw/starting_time")
        .unwrap()
        .attr("rate")
        .unwrap()
        .write_scalar(&30000.125_f64) // ~0.067 ppm away, beyond f32 equality and the old f64 check.
        .unwrap();

    let open = |sample_rate| {
        NwbProvider::open_with(
            &sorting,
            NwbOpenParams {
                raw_path: Some(&raw),
                sample_rate,
                ..Default::default()
            },
        )
    };
    let err = open(None).err().expect("ambiguous clocks must be refused");
    assert!(format!("{err:#}").contains("--sample-rate <Hz>"), "{err:#}");
    let p = open(Some(30000.123)).unwrap();
    assert_eq!(p.spike_times(ClusterId(0)), [SampleIndex(660_000_000)]);
}

#[cfg(feature = "hdf5")]
#[test]
fn paired_float32_requires_and_seals_an_exact_clock_choice() {
    let raw = fixture("rounded_raw.nwb");
    let open = |sample_rate| {
        NwbProvider::open_with(
            fixture("precise_units.nwb"),
            NwbOpenParams {
                raw_path: Some(&raw),
                sample_rate,
                ..Default::default()
            },
        )
    };
    let err = format!(
        "{:#}",
        open(None).err().expect("ambiguous clocks must be refused")
    );
    assert!(
        err.contains("31 vs 30") && err.contains("--sample-rate <Hz>"),
        "{err}"
    );
    let precise = open(Some(30000.123)).unwrap();
    let rounded = open(Some(f64::from(30000.123_f32))).unwrap();
    assert_eq!(precise.sample_rate(), rounded.sample_rate());
    assert_eq!(precise.spike_times(ClusterId(0)), [SampleIndex(30)]);
    assert_eq!(rounded.spike_times(ClusterId(0)), [SampleIndex(31)]);
    assert_ne!(precise.identity_bytes(), rounded.identity_bytes());
    let err = open(Some(30000.12301)).err().unwrap();
    assert_eq!(err.to_string(), "--sample-rate 30000.12301 Hz is not a clock this NWB declares; pass one of: 30000.123046875 Hz (series /acquisition/ElectricalSeriesRaw starting_time.rate), 30000.123 Hz (/units/spike_times resolution)");
}

#[test]
fn paired_series_rejects_different_timestamp_epoch() {
    for format in FORMATS {
        let raw = format.fixture("shifted_raw.nwb");
        let err = NwbProvider::open_with(
            format.fixture("units_only.nwb"),
            NwbOpenParams {
                raw_path: Some(&raw),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert!(
            err.to_string().contains("timestamps_reference_time"),
            "{err:#}"
        );
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn paired_series_reads_fixed_and_variable_length_epochs() {
    use hdf5_metno::types::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};

    fn write_epoch<T: hdf5_metno::H5Type>(f: &hdf5_metno::File, epoch: &T) {
        f.unlink("timestamps_reference_time").unwrap();
        f.new_dataset::<T>()
            .shape(())
            .create("timestamps_reference_time")
            .unwrap()
            .write_scalar(epoch)
            .unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("raw.nwb");
    const EPOCH: &str = "2026-01-01T00:00:00+00:00";
    for write in [
        (|f| write_epoch(f, &FixedAscii::<25>::from_ascii(EPOCH).unwrap()))
            as fn(&hdf5_metno::File),
        |f| write_epoch(f, &EPOCH.parse::<FixedUnicode<64>>().unwrap()),
        |f| write_epoch(f, &VarLenAscii::from_ascii(EPOCH).unwrap()),
        |f| write_epoch(f, &EPOCH.parse::<VarLenUnicode>().unwrap()),
    ] {
        std::fs::copy(fixture("raw_only.nwb"), &raw).unwrap();
        write(&hdf5_metno::File::open_rw(&raw).unwrap());
        NwbProvider::open_with(
            fixture("units_only.nwb"),
            NwbOpenParams {
                raw_path: Some(&raw),
                ..Default::default()
            },
        )
        .unwrap();
    }
}

#[test]
fn rank_one_series_reads_scaled_single_channel_windows() {
    for format in FORMATS {
        let p = format.open("one_channel.nwb").unwrap();
        assert_eq!(p.n_channels(), 1);
        assert_eq!(p.channel_map(), [ChannelId(10)]);
        assert_eq!(
            p.trace(SampleIndex(297), 5).samples.to_f32_centred(),
            [297.0, 298.0, 299.0]
        );
    }
}

#[test]
fn accepts_recognized_foreign_labels_without_guessing_other_columns() {
    for format in FORMATS {
        let p = NwbProvider::open_with(
            format.fixture("foreign_quality.nwb"),
            NwbOpenParams {
                sample_rate: Some(1000.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p.initial_labels(),
            [PhyLabel::Good, PhyLabel::Noise, PhyLabel::Unsorted]
        );
        assert!(p.metric_names().is_empty());
        assert_eq!(p.unit_id_json(ClusterId(0)), serde_json::json!(5));
    }
}
