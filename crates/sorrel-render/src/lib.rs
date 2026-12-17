//! sorrel-render: concrete vertex types and statically-compiled mapping
//! functions. These are the "tight, inlined loops" that turn backend data
//! into the flat arrays consumed by the GPU pipelines.

pub mod buffers;
mod janus;
pub mod pipelines;
pub mod vertex;

pub use buffers::{
    apply_preproc_cpu, build_scatter_vertices, build_trace_vertices, build_trace_vertices_cfg,
    build_trace_vertices_cfg_shanked, build_trace_vertices_gpu, build_trace_vertices_gpu_shanked,
    extract_snippet, extract_snippet_into, prefetch_snippets, snippet_in_bounds, snippet_window,
    spike_window, GpuTracePreproc, TracePreproc,
};
pub use janus::{build_janus_trace, JanusTrace, JanusTraceRequest};
pub use pipelines::{ScatterPipeline, TracePipeline};
pub use vertex::{ScatterVertex, TraceVertex};
