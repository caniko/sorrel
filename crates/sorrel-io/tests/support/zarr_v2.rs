use super::{fixture, zarr_tests::copy_store, ClusterId, DataProvider, NwbProvider, SampleIndex};
use anyhow::Result;
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path};

// Selected nodes, DANDI 000719@draft asset 143cf884-fe0c-4957-a45f-c3acff090f1f,
// https://dandiarchive.s3.amazonaws.com/zarr/18e75d22-f527-4051-a4c8-c7e0f1e7dad1/.zmetadata
const SNAPSHOT: &str = include_str!("../fixtures/000719.zmetadata");
const DATA: &str = "acquisition/ElectricalSeriesRaw/data";

fn error(root: &Path) -> String {
    format!(
        "{:#}",
        NwbProvider::open(root)
            .err()
            .expect("accepted invalid metadata")
    )
}

fn bare(value: &Value) -> String {
    value.to_string().replace("\"NaN\"", "NaN")
}

#[test]
fn dandi_snapshot_reaches_units_check_and_detects_stale_metadata() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut snapshot: Value = serde_json::from_str(&SNAPSHOT.replace("NaN", "\"NaN\""))?;
    for (key, node) in snapshot["metadata"].as_object().unwrap() {
        let path = root.join(key);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, bare(node))?;
    }
    fs::write(root.join(".zmetadata"), SNAPSHOT)?;
    let err = error(root);
    assert!(err.contains("/units/spike_times"), "{err}");
    snapshot["producer"] = json!({"extended":true});
    let auxiliary = "general/extracellular_ephys/electrodes/auxiliary/.zarray";
    let structured = json!({"shape":[3],"chunks":[3],"dtype":[["code","<i4"]],"compressor":null,
        "filters":[],"order":"C","zarr_format":2,"fill_value":"AAAAAA=="});
    fs::create_dir_all(root.join(auxiliary).parent().unwrap())?;
    fs::write(root.join(auxiliary), structured.to_string())?;
    snapshot["metadata"][auxiliary] = structured;
    fs::write(root.join(".zmetadata"), bare(&snapshot))?;
    assert!(error(root).contains("/units/spike_times"));
    let key = "acquisition/data_00000_AD0/data/.zattrs";
    fs::write(root.join(key), "{}")?;
    let err = error(root);
    assert!(err.contains(key) && err.contains("disagrees"), "{err}");
    Ok(())
}

fn store() -> Result<tempfile::TempDir> {
    let tmp = tempfile::tempdir()?;
    copy_store(&fixture("good.nwb.zarr"), &tmp.path().join("store"));
    fs::remove_file(tmp.path().join("store/.zmetadata"))?;
    Ok(tmp)
}

fn blosc_memcpy(payload: &[u8]) -> Vec<u8> {
    let n = payload.len() as u32;
    let mut frame = vec![2, 1, 2, 1];
    for field in [n, n, n + 16] {
        frame.extend(field.to_le_bytes());
    }
    frame.extend(payload);
    frame
}

#[test]
fn numcodecs_order_fill_values_separators_and_scaling() -> Result<()> {
    let tmp = store()?;
    let root = tmp.path().join("store");
    let data = root.join(DATA);
    let snapshot: Value = serde_json::from_str(&SNAPSHOT.replace("NaN", "\"NaN\""))?;
    let mut meta = snapshot["metadata"]["acquisition/data_00000_AD0/data/.zarray"].clone();
    meta["chunks"] = json!([32, 4]);
    meta["shape"] = json!([300, 4]);
    let mut attrs = snapshot["metadata"]["acquisition/data_00000_AD0/data/.zattrs"].clone();
    attrs["unit"] = json!("volts");
    attrs["conversion"] = json!(0.000002);
    attrs["offset"] = json!(-0.000001);
    fs::write(data.join(".zattrs"), bare(&attrs))?;
    let raw: Vec<u8> = (0..128)
        .flat_map(|x| (x as f32 - 2.0).to_le_bytes())
        .collect();
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    for lane in 0..4 {
        for value in raw.as_chunks::<4>().0 {
            zlib.write_all(&[value[lane]])?;
        }
    }
    let stacked = blosc_memcpy(&zlib.finish()?);
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gzip.write_all(&raw)?;
    let gzip = gzip.finish()?;
    let zstd = ruzstd::encoding::compress_to_vec(
        raw.as_slice(),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let blosc = blosc_memcpy(&raw);
    fs::create_dir(data.join("0"))?;
    for (i, (filters, compressor, encoded, fill)) in [
        (
            meta["filters"].clone(),
            meta["compressor"].clone(),
            &stacked,
            Value::Null,
        ),
        (
            Value::Null,
            json!({"id":"zstd","level":3}),
            &zstd,
            json!("NaN"),
        ),
        (
            json!([{"id":"zstd"}]),
            Value::Null,
            &zstd,
            json!("Infinity"),
        ),
        (
            json!([{"id":"gzip","level":2}]),
            Value::Null,
            &gzip,
            json!("-Infinity"),
        ),
        (json!([]), json!({"id":"gzip","level":1}), &gzip, json!(0)),
        (
            json!([meta["compressor"]]),
            Value::Null,
            &blosc,
            json!(0.25),
        ),
        (Value::Null, Value::Null, &raw, Value::Null),
    ]
    .into_iter()
    .enumerate()
    {
        meta["filters"] = filters;
        meta["compressor"] = compressor;
        meta["fill_value"] = fill;
        let sep = if i % 2 == 0 { "/" } else { "." };
        meta["dimension_separator"] = json!(sep);
        fs::write(data.join(".zarray"), meta.to_string())?;
        let key = data.join(format!("0{sep}0"));
        fs::write(&key, encoded)?;
        let p = NwbProvider::open(&root)?;
        assert_eq!(p.exact_sample_rate()?, 1000.0);
        assert_eq!(p.starting_time(), 0.5);
        assert_eq!(
            p.read_trace(SampleIndex(0), 1)?.samples.to_f32_centred(),
            [-5., -5., -1., 0.]
        );
        if meta["fill_value"].is_null() {
            fs::remove_file(key)?;
            let p = NwbProvider::open(&root)?;
            let err = p.read_trace(SampleIndex(0), 1).err().unwrap();
            assert!(format!("{err:#}").contains("undefined fill_value"));
        }
    }
    Ok(())
}

#[test]
fn object_columns_and_nonfinite_attributes_do_not_rewrite_clocks() -> Result<()> {
    let tmp = store()?;
    let root = tmp.path().join("store");
    let labels = root.join("units/quality");
    fs::create_dir(&labels)?;
    fs::write(
        labels.join(".zarray"),
        json!({"shape":[3],"chunks":[3],"dtype":"|O","compressor":null,
        "filters":[{"id":"vlen-utf8"}],"order":"C","zarr_format":2,"fill_value":"AAAAAA=="})
        .to_string(),
    )?;
    fs::write(
        labels.join("0"),
        b"\x03\0\0\0\x04\0\0\0good\x03\0\0\0mua\x05\0\0\0noise",
    )?;
    let clock = root.join("acquisition/ElectricalSeriesRaw/starting_time/.zattrs");
    let attrs = r#"{"rate":1000.0,"zarr_dtype":"scalar","note":"NaN \"Infinity\"", "other":[Infinity,-Infinity,NaN]}"#;
    fs::write(&clock, attrs)?;
    let p = NwbProvider::open(&root)?;
    assert_eq!(
        p.initial_labels(),
        [
            super::PhyLabel::Good,
            super::PhyLabel::Mua,
            super::PhyLabel::Noise
        ]
    );
    assert_eq!(
        p.spike_times(ClusterId(0)),
        NwbProvider::open(fixture("good.nwb.zarr"))?.spike_times(ClusterId(0))
    );
    for rate in [
        "NaN",
        "Infinity",
        "-Infinity",
        "36893488147419103231",
        "NaNx",
    ] {
        fs::write(&clock, attrs.replace("1000.0", rate))?;
        let err = error(&root);
        assert!(
            err.contains("rate") || err.contains("starting_time"),
            "{err}"
        );
    }
    Ok(())
}

#[test]
fn unsupported_nodes_are_identified_at_the_source() -> Result<()> {
    let tmp = store()?;
    let root = tmp.path().join("store");
    let array = root.join(DATA).join(".zarray");
    let original: Value = serde_json::from_slice(&fs::read(&array)?)?;
    for (key, value, reason) in [
        ("zarr_format", json!(3), "v3"),
        ("compressor", json!({"id":"unknown-x"}), "unknown-x"),
        ("filters", json!([{"id":"pickle"}]), "pickle"),
        ("filters", json!({}), "filters"),
        ("dtype", json!("<bad"), "<bad"),
        ("dimension_separator", json!(":"), "dimension_separator"),
    ] {
        let mut meta = original.clone();
        meta[key] = value;
        fs::write(&array, meta.to_string())?;
        let err = error(&root);
        assert!(err.contains(DATA) && err.contains(reason), "{err}");
    }
    fs::remove_file(array)?;
    fs::write(root.join(DATA).join("zarr.json"), r#"{"zarr_format":3}"#)?;
    let err = error(&root);
    assert!(err.contains(DATA) && err.contains("v3"), "{err}");
    fs::remove_file(root.join(".zgroup"))?;
    fs::write(root.join("zarr.json"), r#"{"zarr_format":3}"#)?;
    assert!(error(&root).contains("v3 node /"));
    Ok(())
}
