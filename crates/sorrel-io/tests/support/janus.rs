//! Synthetic Janus v1 wire fixture, independent of the reader and reconstruction code.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

fn npy(root: &Path, name: &str, dtype: &str, shape: &str, data: impl Iterator<Item = u8>) {
    let dict = format!("{{'descr': '<{dtype}', 'fortran_order': False, 'shape': {shape}, }}");
    let start = (10 + dict.len() + 1).next_multiple_of(64);
    let mut bytes = Vec::with_capacity(start + data.size_hint().0);
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend(((start - 10) as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.resize(start - 1, b' ');
    bytes.push(b'\n');
    bytes.extend(data);
    fs::write(root.join(format!("{name}.npy")), bytes).unwrap();
}

fn arrays(root: &Path) {
    fs::create_dir(root.join("events")).unwrap();
    macro_rules! column {
        ($name:literal, $dtype:literal, $ty:ident, $values:expr) => {{
            let values = $values;
            npy(
                root,
                concat!("events/", $name),
                $dtype,
                &format!("({},)", values.len()),
                values.into_iter().flat_map($ty::to_le_bytes),
            );
        }};
    }
    // The tie is deliberately in neither unit nor fractional-time order. One ID exceeds 2^53.
    column!(
        "event_id",
        "i8",
        i64,
        [101, 102, 9_007_199_254_740_993, 301, 302, 501, 502, 503]
    );
    column!("segment_id", "u4", u32, [0, 0, 0, 0, 0, 1, 1, 1]);
    column!(
        "sample_index",
        "i8",
        i64,
        [1024, 1024, 4096, 8189, 8191, 0, 4096, 7168]
    );
    column!(
        "fractional_offset",
        "f4",
        f32,
        [0.25, -0.25, -0.375, -0.125, 0.25, 0.375, -0.375, 0.0]
    );
    column!(
        "amplitude_rel",
        "f4",
        f32,
        [0.75, 1.25, 1.0, 0.5, 1.0, 1.5, 1.0, 1.0]
    );
    column!("unit_idx", "i4", i32, [1, 0, 0, 0, 1, 0, 0, 1]);
    column!("template_version_idx", "i4", i32, [1, 0, 0, 0, 1, 2, 2, 1]);
    column!("component_id", "i8", i64, [0, 0, -1, 1, 1, 2, -1, -1]);
    column!("flags", "u2", u16, [5, 1, 8, 2, 2, 2, 0, 16]);

    #[rustfmt::skip]
    let coefficients = [
        [6., 0., 0.], [-18., -6., 0.], [-84., -30., 6.], [24., 6., 0.], [12., 6., 0.],
        [0., 6., -6.], [0., -6., -30.], [-6., -24., -90.], [0., 12., 36.], [0., 6., 12.],
        [-6., 0., 6.], [-12., -18., 0.], [-60., -66., 12.], [30., 24., -6.], [6., 12., 0.],
    ];
    npy(
        root,
        "templates",
        "f4",
        "(3, 5, 3)",
        coefficients
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes),
    );
}

// Fixed whole-µV pulses plus a repeating eighth-µV background, not synthesized by the reader.
fn voltage(root: &Path, segment: usize, n: usize, pulses: &[(usize, &[[i8; 3]])]) {
    let mut trace = vec![[0; 3]; n];
    for &(start, pulse) in pulses {
        trace[start..start + pulse.len()].copy_from_slice(pulse);
    }
    let path = root.join(format!("segments/seg_{segment:04}.f32"));
    let mut out = BufWriter::new(fs::File::create(path).unwrap());
    for (i, v) in trace.into_iter().flatten().enumerate() {
        let noise = (((i + segment) % 7) as f32 - 3.0) / 8.0;
        out.write_all(&(f32::from(v) + noise).to_le_bytes())
            .unwrap();
    }
    out.flush().unwrap();
}

fn components(root: &Path) {
    let records = [
        r#"{"component_id":0,"segment_id":0,"t_start":1016,"t_stop":1033,"status":"ambiguous",
          "ambiguity_margin":0.125,"unexplained_residual_energy":4.62408447265625,
          "n_primary_seeds":2,"selected_alternative_idx":0,"alternatives":[
            {"alt_idx":0,"score":8.0,"loss_delta":0.0,"seed_ids":[11,12],"events":[
              {"event_id":101,"unit_idx":1,"template_version_idx":1,"sample_index":1024,"fractional_offset":0.25,"amplitude_rel":0.75},
              {"event_id":102,"unit_idx":0,"template_version_idx":0,"sample_index":1024,"fractional_offset":-0.25,"amplitude_rel":1.25}]},
            {"alt_idx":1,"score":7.875,"loss_delta":0.125,"seed_ids":[12],"events":[
              {"event_id":1001,"unit_idx":0,"template_version_idx":0,"sample_index":1024,"fractional_offset":-0.25,"amplitude_rel":1.25}]}],
          "rejected":[]}"#,
        r#"{"component_id":1,"segment_id":0,"t_start":8183,"t_stop":8192,"status":"truncated",
          "ambiguity_margin":null,"unexplained_residual_energy":2.3210268020629883,
          "n_primary_seeds":2,"selected_alternative_idx":0,"alternatives":[
            {"alt_idx":0,"score":null,"loss_delta":null,"seed_ids":[21,22],"events":[
              {"event_id":301,"unit_idx":0,"template_version_idx":0,"sample_index":8189,"fractional_offset":-0.125,"amplitude_rel":0.5},
              {"event_id":302,"unit_idx":1,"template_version_idx":1,"sample_index":8191,"fractional_offset":0.25,"amplitude_rel":1.0}]}],
          "rejected":[]}"#,
        r#"{"component_id":2,"segment_id":1,"t_start":0,"t_stop":9,"status":"truncated",
          "ambiguity_margin":null,"unexplained_residual_energy":2.363286018371582,
          "n_primary_seeds":1,"selected_alternative_idx":0,"alternatives":[
            {"alt_idx":0,"score":null,"loss_delta":null,"seed_ids":[31],"events":[
              {"event_id":501,"unit_idx":0,"template_version_idx":2,"sample_index":0,"fractional_offset":0.375,"amplitude_rel":1.5}]}],
          "rejected":[]}"#,
        r#"{"component_id":3,"segment_id":1,"t_start":2040,"t_stop":2057,"status":"abstained",
          "ambiguity_margin":null,"unexplained_residual_energy":14.828125,
          "n_primary_seeds":1,"selected_alternative_idx":null,"alternatives":[],"rejected":[
            {"seed_id":41,"reason":"abstained","unit_idx":1,"template_version_idx":1,"sample_index":2048,
             "fractional_offset":0.125,"amplitude_rel":0.125,"singleton_loss_delta":0.25}]}"#,
    ];
    let mut lines = String::new();
    let mut index = Vec::with_capacity(2 * records.len());
    for record in records {
        let start = lines.len();
        lines.extend(record.lines().map(str::trim));
        lines.push('\n');
        index.extend([start as i64, (lines.len() - start) as i64]);
    }
    fs::write(root.join("components.jsonl"), lines).unwrap();
    npy(
        root,
        "components.idx",
        "i8",
        &format!("({}, 2)", records.len()),
        index.into_iter().flat_map(i64::to_le_bytes),
    );
}

/// Populate an existing empty directory. Reference: exact rational cubic via the fourth
/// finite difference of max(x+2,0)^3 / 6. Segment residual energies (before sqrt) are
/// [1615089141, 2028170597] / 2^20. At (segment 0, tick 1024, channel 2), (V, M, V-M)
/// is (-42.25, -41.921875, -0.328125); previewing alt 1 gives M=4.58984375.
pub fn write_bundle(root: &Path) {
    arrays(root);
    components(root);
    fs::create_dir(root.join("segments")).unwrap();
    #[rustfmt::skip]
    let first: &[(usize, &[[i8; 3]])] = &[
        (1021, &[[2,0,0], [-3,0,-4], [-47,-19,-18], [-59,-33,-42], [14,4,-4], [11,11,14], [1,2,3]]),
        (4093, &[[2,0,0], [-5,-3,0], [-43,-15,2], [-37,-14,3], [15,4,0], [8,4,0]]),
        (8186, &[[1,0,0], [0,-1,0], [-15,-5,0], [-26,-6,-4], [4,-2,-26], [2,-13,-62]]),
    ];
    #[rustfmt::skip]
    let second: &[(usize, &[[i8; 3]])] = &[
        (0, &[[-55,-64,10], [-11,-19,2], [22,23,-3], [4,7,0]]),
        (2048, &[[0,0,-3], [0,0,1]]),
        (4093, &[[-2,0,2], [-9,-8,3], [-30,-36,5], [-22,-28,4], [17,15,-3], [5,8,0]]),
        (7165, &[[0,1,-1], [0,3,-9], [-1,-7,-36], [-4,-15,-59], [-1,5,11], [0,6,14], [0,1,2]]),
    ];
    voltage(root, 0, 8192, first);
    voltage(root, 1, 10240, second);

    let write = |name: &str, text: &str| fs::write(root.join(name), text).unwrap();
    write(
        "segments.json",
        r#"[
  {"segment_id":0,"n_samples":8192,"start_sample":0,"path":"segments/seg_0000.f32"},
  {"segment_id":1,"n_samples":10240,"start_sample":8192,"path":"segments/seg_0001.f32"}
]"#,
    );
    write(
        "template_versions.json",
        r#"[
  {"template_version_idx":0,"unit_idx":0,"unit_id":"unit-A","template_version":"A.0","origin":"initial"},
  {"template_version_idx":1,"unit_idx":1,"unit_id":"unit-B","template_version":"B.0","origin":"initial"},
  {"template_version_idx":2,"unit_idx":0,"unit_id":"unit-A","template_version":"A.1","origin":"refit"}
]"#,
    );
    // Only seq 1 is mirrored. Seq 2 has identical text but is a separate note.
    write(
        "notes.jsonl",
        r#"{"target_kind":"component","target_id":0,"text":"  Check overlap.\nBoth groups.  ","metadata":{"scale":"µV"}}
{"seq":1,"target_kind":"unit","target_id":"unit-A","text":"Keep both versions."}
"#,
    );
    write(
        "curation_journal.jsonl",
        r#"{"seq":1,"timestamp_utc":"2026-01-02T03:04:05Z","author":"Ada","class":"topological","kind":"SetNote","payload":{"target_kind":"unit","target_id":"unit-A","text":"Keep both versions."}}
{"seq":2,"timestamp_utc":"2026-01-02T03:05:06Z","author":"Ben","class":"topological","kind":"SetNote","payload":{"target_kind":"unit","target_id":"unit-A","text":"Keep both versions."}}
"#,
    );
    // SHA-256 includes NPY headers; concatenate events/*.npy in filename order without separators.
    write(
        "manifest.json",
        r#"{
  "schema":"janus-bundle/v1","producer":{"name":"sorrel-test","version":"1","git_rev":"synthetic"},
  "sampling_rate_hz":20000,"n_channels":3,
  "channel_positions_um":[[0,0,0],[0,20,0],[40,10,5]],"channel_groups":["left","left","right"],
  "views":{"spike_band":{"dtype":"float32","scale_uv":1,"available":true},
           "cmr":{"dtype":"float32","derived_on_gpu":true,"available":true}},
  "template_window":{"pre_samples":2,"post_samples":3,"n_samples":5},
  "capabilities":{"multi_segment":true,"sub_sample_times":true,"multi_version_templates":true,
                  "refit_rpc_version":"janus-refit/v1"},
  "invariants":{
    "events_sha256":"0fd23b4bb4fad15a613960df0e331fbc67529cf9862913e07d8994327b38f7d8",
    "templates_sha256":"5bafa39fc6e22c913a686c0d71a0350bf3791c7967744b29992a68778508d6be",
    "residual_l2_by_segment":[39.24626138217923,43.97970222328968]
  }
}"#,
    );
}
