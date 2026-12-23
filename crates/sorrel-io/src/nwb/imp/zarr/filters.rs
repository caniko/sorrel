//! Numcodecs applies filters in order, then the compressor. zarrs places
//! v2 filters before the array-to-bytes step, so keep VLen there and move
//! byte filters and the compressor together to the byte side of that step.
use super::blosc;
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{borrow::Cow, io::Read, num::NonZeroUsize, sync::Arc};
use zarrs::array::{
    codec::{
        BytesToBytesCodecTraits, Codec, CodecError, CodecMetadataOptions, CodecOptions,
        CodecPlugin, CodecTraits, PartialDecoderCapability, PartialEncoderCapability,
    },
    BytesRepresentation, RawBytes, RecommendedConcurrency,
};
use zarrs::metadata::{v3::MetadataV3, Configuration};
use zarrs::plugin::PluginCreateError;

const ID: &str = "sorrel.numcodecs";

pub(super) fn prepare(meta: &mut Value) -> Result<()> {
    let filters = meta["filters"].as_array().map_or(&[][..], Vec::as_slice);
    let (objects, bytes) = if meta["dtype"] == "|O" {
        ensure!(
            matches!(
                filters.first().and_then(|f| f["id"].as_str()),
                Some("vlen-utf8" | "vlen-bytes")
            ),
            "unsupported Zarr object encoding; expected vlen-utf8 or vlen-bytes"
        );
        filters.split_at(1)
    } else {
        filters.split_at(0)
    };
    let compressor = &meta["compressor"];
    if bytes.is_empty() && compressor.is_null() {
        return Ok(());
    }
    let mut stages = Vec::new();
    for stage in bytes
        .iter()
        .chain((!compressor.is_null()).then_some(compressor))
    {
        match stage["id"].as_str() {
            Some("blosc") => {
                if let Some(name) = stage.get("cname") {
                    ensure!(
                        matches!(
                            name.as_str(),
                            Some("blosclz" | "lz4" | "lz4hc" | "zstd" | "zlib" | "snappy")
                        ),
                        "unsupported Blosc compressor {name}"
                    );
                }
            }
            Some("zstd" | "gzip" | "zlib" | "shuffle") => {}
            _ => bail!("unsupported Zarr compressor or filter {stage}"),
        }
        stages.push(stage);
    }
    let pipeline = json!({"id": ID, "stages": stages});
    meta["filters"] = json!(objects);
    meta["compressor"] = pipeline;
    Ok(())
}

inventory::submit! { CodecPlugin::new(ID, |name| name == ID, create) }

#[derive(Debug, Deserialize)]
#[serde(tag = "id", rename_all = "lowercase")]
enum Stage {
    Blosc,
    Zstd,
    Zlib,
    Gzip,
    Shuffle { elementsize: NonZeroUsize },
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let config = metadata
        .configuration()
        .ok_or("missing Numcodecs configuration")?;
    let stages = config.get("stages").ok_or("missing Numcodecs stages")?;
    let stages = Vec::<Stage>::deserialize(stages).map_err(|e| e.to_string())?;
    Ok(Codec::BytesToBytes(Arc::new(Pipeline {
        stages,
        config: config.clone(),
    })))
}

#[derive(Debug)]
struct Pipeline {
    stages: Vec<Stage>,
    config: Configuration,
}

impl CodecTraits for Pipeline {
    fn identifier(&self) -> &str {
        ID
    }
    fn configuration_opt(&self, _: &str, _: &CodecMetadataOptions) -> Option<Configuration> {
        Some(self.config.clone())
    }
    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }
    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

// Intermediate streams and variable-length strings have no fixed decoded size.
const MAX_STREAM: u64 = 256 << 20;

fn inflate(reader: impl Read, limit: u64) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    reader.take(limit.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > limit {
        return Err("oversized Zarr codec output".into());
    }
    Ok(out)
}

impl BytesToBytesCodecTraits for Pipeline {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn BytesToBytesCodecTraits> {
        self
    }
    fn recommended_concurrency(
        &self,
        _: &BytesRepresentation,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
    fn encode<'a>(&self, _: RawBytes<'a>, _: &CodecOptions) -> Result<RawBytes<'a>, CodecError> {
        Err("Sorrel's Numcodecs pipeline is decode-only".into())
    }
    fn encoded_representation(&self, _: &BytesRepresentation) -> BytesRepresentation {
        BytesRepresentation::UnboundedSize
    }
    fn decode<'a>(
        &self,
        mut data: RawBytes<'a>,
        decoded: &BytesRepresentation,
        _: &CodecOptions,
    ) -> Result<RawBytes<'a>, CodecError> {
        for (i, stage) in self.stages.iter().enumerate().rev() {
            let limit = if i == 0 {
                decoded.size().unwrap_or(MAX_STREAM)
            } else {
                MAX_STREAM
            };
            data = Cow::Owned(match stage {
                Stage::Blosc => {
                    blosc::decode_frame(&data, BytesRepresentation::BoundedSize(limit))?
                }
                Stage::Zstd => {
                    let mut stream = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(
                        &*data, MAX_STREAM,
                    )
                    .map_err(|e| CodecError::from(format!("invalid Zstd stream: {e}")))?;
                    let out = inflate(&mut stream, limit)?;
                    if !stream.get_ref().is_empty()
                        || stream
                            .decoder
                            .get_checksum_from_data()
                            .is_some_and(|expected| {
                                stream.decoder.get_calculated_checksum() != Some(expected)
                            })
                    {
                        return Err("invalid Zstd frame or checksum".into());
                    }
                    out
                }
                Stage::Zlib => inflate(flate2::read::ZlibDecoder::new(&*data), limit)?,
                Stage::Gzip => inflate(flate2::read::GzDecoder::new(&*data), limit)?,
                Stage::Shuffle { elementsize } => {
                    let mut out = vec![0; data.len()];
                    blosc::unshuffle(&data, &mut out, elementsize.get(), false);
                    out
                }
            });
        }
        if matches!(decoded, BytesRepresentation::FixedSize(n) if *n != data.len() as u64) {
            return Err("wrong decoded Zarr chunk length".into());
        }
        Ok(data)
    }
}
