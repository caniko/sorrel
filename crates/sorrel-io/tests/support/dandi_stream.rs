use super::*;
use crate::http_range::{Cache, Object};
use std::sync::Mutex;

const BLOCK: usize = 256 * 1024;
const GAP: usize = 64 * 1024;

struct Ranges {
    server: Server,
    requests: Arc<Mutex<Vec<(usize, usize)>>>,
    size: usize,
}

impl Ranges {
    fn serve(data: Vec<u8>) -> Self {
        let size = data.len();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        let server = Server::new(move |_, headers, stream| {
            let (a, b) = headers["range"]
                .strip_prefix("bytes=")
                .unwrap()
                .split_once('-')
                .unwrap();
            // Hold the log until the reply is sent so checking totals cannot race it.
            let mut log = log.lock().unwrap();
            let n = serve_range(stream, headers, &data, Fault::None, "\"pin\"");
            let start: usize = a.parse().unwrap();
            assert_eq!(start + n, b.parse::<usize>().unwrap() + 1);
            log.push((start, n));
        });
        Self {
            server,
            requests,
            size,
        }
    }

    fn totals(&self) -> (usize, usize) {
        let log = self.requests.lock().unwrap();
        (log.len(), log.iter().map(|(_, n)| n).sum())
    }

    fn object(&self, cache: Cache) -> Object {
        Object::new(
            0,
            cache,
            Source {
                label: "test object".into(),
                agent: self.server.api(Duration::from_secs(2)).agent,
                url: Some((self.server.base.clone(), false)),
                refresh: None,
                identity: None,
            },
            self.size as u64,
            "\"pin\"".into(),
        )
    }

    #[cfg(feature = "hdf5")]
    fn open(&self, series: Option<&str>) -> Result<NwbProvider> {
        let api = self.server.api(Duration::from_secs(2));
        let pinned = api.resolve(self.server.base.join("/asset.nwb")?.as_str())?;
        NwbProvider::open_pinned(
            Path::new("remote"),
            NwbOpenParams {
                series,
                ..Default::default()
            },
            Some(pinned),
            None,
        )
    }
}

#[test]
fn zarr_partial_ranges_preserve_order_and_reuse_manifest_metadata() -> Result<()> {
    use zarrs::storage::{byte_range::ByteRange, ReadableStorageTraits, StoreKey};
    let group = b"{\n    \"zarr_format\": 2\n}";
    let digest = format!("{:x}", md5::compute(group));
    let size = BLOCK + 2;
    let manifest = format!(
        r#"{{"directories":[],"files":[{{"digest":"{digest}","name":".zgroup","size":{}}},{{"digest":"pin","name":"chunk","size":{size}}}]}}"#,
        group.len()
    );
    let checksum = format!("{:x}-2--{}", md5::compute(manifest), group.len() + size);
    let mut data = vec![1; size];
    data[BLOCK..].copy_from_slice(&[2, 3]);
    let sent = Arc::new(Mutex::new(Vec::new()));
    let log = sent.clone();
    let server = Server::new(move |url, headers, stream| match url.path() {
        "/api/zarr/z/" => json_reply(stream, json!({"checksum":checksum})),
        "/api/zarr/z/files/" if url.query_pairs().any(|(k, _)| k == "download") => {
            assert!(url
                .query_pairs()
                .any(|(k, v)| k == "prefix" && v == "chunk"));
            reply(
                stream,
                302,
                "Location: /storage\r\nContent-Length: 0\r\n",
                &[],
            );
        }
        "/api/zarr/z/files/" => json_reply(
            stream,
            json!({"next":null,"results":[
                {"Key":".zgroup","Size":group.len(),"ETag":digest},
                {"Key":"chunk","Size":size,"ETag":"pin"}
            ]}),
        ),
        "/storage" => {
            log.lock()
                .unwrap()
                .push(serve_range(stream, headers, &data, Fault::None, "\"pin\""))
        }
        other => panic!("unexpected URL {other}"),
    });
    let (store, _) = ZarrStore::open(&server.api(Duration::from_secs(2)), "asset", "z", None)?;
    let metadata = json!({".zgroup":{"zarr_format":2}});
    store.prime_metadata(metadata.as_object().unwrap())?;
    assert_eq!(
        store.get(&StoreKey::new(".zgroup")?)?.unwrap().as_ref(),
        group
    );
    for _ in 0..2 {
        let ranges = [
            ByteRange::Suffix(2),
            ByteRange::FromStart(BLOCK as u64 - 1, Some(2)),
            ByteRange::Suffix(0),
        ];
        let slices = store
            .get_partial_many(&StoreKey::new("chunk")?, Box::new(ranges.into_iter()))?
            .unwrap()
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(&slices[0][..], &[2, 3]);
        assert_eq!(&slices[1][..], &[1, 2]);
        assert!(slices[2].is_empty());
        assert_eq!(*sent.lock().unwrap(), [size]);
    }
    Ok(())
}

#[test]
fn inclusive_gap_threshold_and_cache_tail() -> Result<()> {
    for (gap, limit, gets) in [(0, 0, 1), (GAP, GAP, 1), (GAP + 1, GAP, 2), (GAP, 0, 2)] {
        let server = Ranges::serve(vec![42; BLOCK + 17]);
        let object = server.object(Cache::with_budget(limit as u64, BLOCK * 4));
        let end = (BLOCK - gap) as u64;
        object.prefetch(&mut [BLOCK as u64..object.size, end - 1..end, end..end])?;
        assert_eq!(server.totals(), (gets, BLOCK + 17));
        let mut window = [MaybeUninit::uninit(); 18];
        object.read_uninit(BLOCK as u64 - 1, &mut window, false)?;
        // Successful read initialized the whole slice, including the EOF tail.
        assert!(window.into_iter().all(|v| unsafe { v.assume_init() } == 42));
        assert_eq!(server.totals(), (gets, BLOCK + 17));
        assert!(object.read_uninit(u64::MAX, &mut window, false).is_err());
        assert!(object.read_uninit(object.size, &mut window, false).is_err());
        assert_eq!(server.totals(), (gets, BLOCK + 17));
    }
    Ok(())
}

#[test]
fn byte_budget_evicts_least_recently_used_not_oldest() -> Result<()> {
    let server = Ranges::serve(vec![0; BLOCK * 3]);
    let object = server.object(Cache::with_budget(0, BLOCK * 2));
    for i in [0, 1, 0, 2, 0, 1] {
        object.read_uninit((i * BLOCK) as u64, &mut [MaybeUninit::uninit()], false)?;
    }
    assert_eq!(server.totals(), (4, BLOCK * 4));
    assert_eq!(
        *server.requests.lock().unwrap(),
        [
            (0, BLOCK),
            (BLOCK, BLOCK),
            (2 * BLOCK, BLOCK),
            (BLOCK, BLOCK)
        ]
    );
    Ok(())
}

#[cfg(feature = "hdf5")]
fn recording(
    rows: usize,
    channels: usize,
    chunk: Option<(usize, usize)>,
    populate: bool,
) -> Result<Vec<u8>> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("stream.nwb");
    fs::copy(fixture("good.nwb"), &path)?;
    {
        let f = hdf5_metno::File::open_rw(&path)?;
        let series = f.group("/acquisition/ElectricalSeriesRaw")?;
        series.unlink("data")?;
        series.unlink("channel_conversion")?;
        series.unlink("electrodes")?;
        let ids: Vec<_> = (0..channels as i64).collect();
        series
            .new_dataset_builder()
            .with_data(&ids)
            .create("electrodes")?;
        let table = f.group("/general/extracellular_ephys/electrodes")?;
        for name in ["id", "rel_x", "rel_y"] {
            table.unlink(name)?;
        }
        table.new_dataset_builder().with_data(&ids).create("id")?;
        let data = series.new_dataset::<i16>().shape((rows, channels));
        let data = match chunk {
            Some(tile) => data.chunk(tile),
            None => data.no_chunk(),
        }
        .create("data")?;
        data.new_attr::<f64>()
            .create("conversion")?
            .write_scalar(&2e-6)?;
        if populate {
            series
                .dataset("starting_time")?
                .attr("rate")?
                .write_scalar(&32768.0)?;
            // Leave room between the metadata block and the first raw chunk.
            f.new_dataset_builder()
                .with_data(&vec![0u8; 8 * BLOCK])
                .create("padding")?;
            let samples: Vec<_> = (0..rows * channels).map(|i| (i % 97) as i16).collect();
            data.write_raw(&samples)?;
        }
    }
    Ok(fs::read(path)?)
}

#[test]
#[cfg(feature = "hdf5")]
fn costly_remote_layouts_keep_clock_and_units_without_trace_io() -> Result<()> {
    use crate::ClusterId;
    for (chunk, reason, touched, amp) in [
        (Some((1_000_000, 1)), "byte_amplification", 384, 1000.0),
        (Some((100, 1)), "chunk_fanout", 3840, 1.0),
        (None, "large_contiguous", 0, 1.0),
    ] {
        // Logical 38.4 GB. HDF5 allocates neither chunks nor contiguous storage
        // until written, so a metadata-only open takes one block + the probe.
        let server = Ranges::serve(recording(50_000_000, 384, chunk, false)?);
        assert!(server.size < BLOCK);
        let provider = server.open(None)?;
        let provenance = provider.trace_provenance();
        let layout = provenance["source_diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["code"] == "remote_hdf5_layout")
            .unwrap();
        assert_eq!(layout["dataset_bytes"], 38_400_000_000u64);
        assert_eq!(layout["chunks_1s"], touched);
        assert_eq!(layout["byte_amplification_1s"], amp);
        assert!(layout["warnings"]
            .as_array()
            .unwrap()
            .contains(&json!(reason)));
        assert_eq!(layout["trace_deferred"], true);
        assert_eq!(provenance["skipped_series"]["status"], "deferred");
        assert_eq!(provider.n_channels(), 384);
        assert_eq!(provider.exact_sample_rate()?, 1000.0);
        assert_eq!(provider.starting_time(), 0.5);
        assert_eq!(provider.session_span().extent_samples(), 50_000_000);
        assert!(!provider.has_trace());
        assert!(provider
            .read_trace(SampleIndex(0), 1000)?
            .samples
            .is_empty());
        assert_eq!(server.totals(), (2, server.size + 8));
        let forced = server.open(Some("/acquisition/ElectricalSeriesRaw"))?;
        assert!(forced.has_trace());
        assert_eq!(
            forced.spike_times(ClusterId(0)),
            provider.spike_times(ClusterId(0))
        );
        assert_eq!(forced.identity_bytes(), provider.identity_bytes());
        assert_eq!(server.totals(), (4, 2 * (server.size + 8)));
    }
    Ok(())
}

#[test]
#[cfg(feature = "hdf5")]
fn remote_hdf5_channel_chunks_share_one_get_and_scrub_from_cache() -> Result<()> {
    let server = Ranges::serve(recording(65536, 16, Some((32768, 1)), true)?);
    let provider = server.open(None)?;
    assert!(provider.has_trace(), "{}", provider.trace_provenance());
    let before = server.totals();
    let samples = provider
        .read_trace(SampleIndex(0), 32768)?
        .samples
        .to_f32_centred();
    assert_eq!(&samples[..4], &[0., 2., 4., 6.]);
    let first = server.totals();
    // 16 x 64 KiB channel chunks coalesced, plus block alignment at both ends.
    assert_eq!((first.0 - before.0, first.1 - before.1), (1, 5 * BLOCK));
    provider.read_trace(SampleIndex(32768), 32768)?;
    let second = server.totals();
    let repeat = provider
        .read_trace(SampleIndex(0), 32768)?
        .samples
        .to_f32_centred();
    assert_eq!(repeat, samples);
    assert_eq!(server.totals(), second);
    Ok(())
}

#[test]
#[cfg(feature = "hdf5")]
fn late_seek_does_not_stream_the_preceding_chunk_index() -> Result<()> {
    // 16,384 chunks across a multi-level index, with two chunks per time
    // tile. Explicit opt-in lets us exercise a high-fanout layout safely.
    let rows = 524288;
    let server = Ranges::serve(recording(rows, 2, Some((64, 1)), true)?);
    let provider = server.open(Some("ElectricalSeriesRaw"))?;
    let before = server.totals();
    let start = rows - 64;
    let samples = provider
        .read_trace(SampleIndex(start as u64), 64)?
        .samples
        .to_f32_centred();
    assert_eq!(samples[0], ((start * 2) % 97) as f32 * 2.);
    let after = server.totals();
    // Only the B-tree path and tail blocks, not all preceding leaves.
    assert!(
        after.0 - before.0 <= 5 && after.1 - before.1 <= 6 * BLOCK,
        "{before:?} -> {after:?}"
    );
    Ok(())
}
