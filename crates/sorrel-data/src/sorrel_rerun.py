# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run a local sorter on the planned padded binary crop, without an analyzer."""

import argparse
import contextlib
from importlib.util import find_spec
import json
import math
import os
import sys
from copy import deepcopy
from numbers import Integral
from pathlib import Path

# Keep the standalone CLI closed to the same sorters and backends as SorterId::ALL.
SORTER_DEVICES = {
    "lupin": ("cpu", "cuda", "rocm", "mps"),
    "kilosort4": ("cpu", "cuda", "rocm"),
    "dartsort": ("cpu", "cuda", "rocm"),
    "vanillasort": ("cpu", "cuda"),
    "rtsort": ("cuda",),
    "spykingcircus2": ("cpu",),
    "tridesclous2": ("cpu",),
    "mountainsort5": ("cpu",),
    "simple": ("cpu",),
}
VERSION_FLOORS = {"kilosort4": "4.1.1", "vanillasort": "0.2.2"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sorter_metadata(sorters, name):
    require(name in SORTER_DEVICES, f"unsupported Sorrel sorter: {name}")
    if name == "dartsort":
        require(sys.version_info >= (3, 12), "dartsort requires Python >= 3.12")
    sorter = sorters.sorter_dict.get(name)
    require(sorter is not None, f"{name} is not registered in this SpikeInterface")
    require(sorter.is_installed(), f"{name} is not installed")
    if name == "simple":
        # Simple inherits an unconditional is_installed() from its base class.
        missing = [module for module in ("scipy", "numba", "sklearn", "hdbscan") if find_spec(module) is None]
        require(not missing, f"simple is missing dependencies: {', '.join(missing)}")
    version = sorter.get_sorter_version()
    require(version is not None and str(version).strip(), f"no version reported for {name}")
    return str(version)


def check_version(name, version):
    if floor := VERSION_FLOORS.get(name):
        from packaging.version import Version

        require(Version(version) >= Version(floor), f"{name} requires >= {floor}; found {version}")


def no_gpu():
    return dict(backend="none", available=False, device_count=0, devices=[], torch_version=None,
                cuda_version=None, hip_version=None, mps_available=False)


def gpu_runtime():
    info = no_gpu()
    try:
        import torch

        info.update(torch_version=str(torch.__version__), cuda_version=getattr(torch.version, "cuda", None),
                    hip_version=getattr(torch.version, "hip", None),
                    mps_available=bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()))
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            if count:
                # A driver may refuse a device name despite reporting a visible device.
                for i in range(count):
                    try:
                        info["devices"].append(torch.cuda.get_device_name(i))
                    except (OSError, RuntimeError) as error:
                        print(f"PyTorch device {i}: {error}", file=sys.stderr)
                        info["devices"].append(f"GPU {i}")
                info.update(backend="rocm" if info["hip_version"] is not None else "cuda",
                            available=True, device_count=count)
        if not info["available"] and info["mps_available"]:
            info.update(backend="mps", available=True, device_count=1, devices=["Apple Silicon MPS"])
    except Exception as error:
        print(f"PyTorch runtime: {error}", file=sys.stderr)
    return info


def resolve_device(name, requested, gpu):
    supported = SORTER_DEVICES[name]
    live = {"cpu"}
    if gpu.get("backend") in ("rocm", "cuda"):
        live.add(gpu["backend"])
    if gpu.get("mps_available"):
        live.add("mps")
    if requested == "auto":
        for backend in ("rocm", "cuda", "mps", "cpu"):
            if backend in supported and backend in live:
                return backend
        raise ValueError(f"{name} requires NVIDIA CUDA, but it is unavailable")
    backend, colon, index = requested.partition(":")
    require(backend in supported, f"{name} does not support device {requested}")
    require(not colon or (backend in ("cuda", "rocm") and index.isascii() and index.isdecimal()
                          and int(index) <= 0xFFFFFFFF), f"invalid device {requested}")
    if backend not in live:
        raise ValueError(f"requested device {requested} is unavailable (runtime: {gpu.get('backend', 'none')})")
    if colon and int(index) >= (count := gpu.get("device_count", 0)):
        raise ValueError(f"requested device {requested} is out of range ({count} visible devices)")
    return requested


def probe(names, out):
    with contextlib.redirect_stdout(sys.stderr):
        gpu = gpu_runtime()
        si_version, import_error = None, None
        try:
            import spikeinterface
            from spikeinterface import sorters

            si_version = str(spikeinterface.__version__)
        except Exception as error:
            import_error = error
        availability = []
        for name in names:
            result = dict(sorter=name, available=False, version=None, supported_devices=SORTER_DEVICES[name],
                          resolved_auto_device=None, error=None)
            try:
                if import_error is not None:
                    raise import_error
                result["version"] = sorter_metadata(sorters, name)
                check_version(name, result["version"])
                sorters.get_default_sorter_params(name)
                result.update(available=True, resolved_auto_device=resolve_device(name, "auto", gpu))
            except Exception as error:
                result["error"] = " ".join(str(error).split())[:500] or type(error).__name__
            availability.append(result)
    write_json(out, dict(python_executable=sys.executable, python_version=sys.version.split()[0],
                         spikeinterface_version=si_version, gpu=gpu, sorters=availability))


def open_raw_crop(p):
    import numpy as np
    from probeinterface import Probe
    from spikeinterface.core import BinaryRecordingExtractor

    def integer(key, minimum=0):
        value = p[key]
        require(type(value) is int and value >= minimum, f"invalid {key}: {value!r}")
        return value

    require(integer("segment_index") == 0, "only segment 0 is supported")
    raw_path = Path(p["raw_path"])
    dtypes = {"int16": "<i2", "uint16": "<u2", "int32": "<i4", "float32": "<f4"}
    require(p["raw_dtype"] in dtypes, f"unsupported binary dtype: {p['raw_dtype']!r}")
    dtype = np.dtype(dtypes[p["raw_dtype"]])
    offset = integer("raw_offset_bytes")
    n_channels = integer("n_raw_channels", 1)
    start, end = integer("pad_start"), integer("pad_end", 1)
    require(start < end, "empty or reversed padded window")
    rate = p["sample_rate_hz"]
    require(type(rate) in (float, int) and math.isfinite(rate) and 1000 <= rate <= 1_000_000,
            "invalid sample_rate_hz")
    require(raw_path.is_file(), f"not a raw binary file: {raw_path}")
    with raw_path.open("rb") as raw:
        require(os.fstat(raw.fileno()).st_size >= offset + end * n_channels * dtype.itemsize,
                "raw binary is too short for the padded window")

    channels = p["channels"]
    cols = [c["raw_col"] for c in channels]
    require(cols and all(type(c) is int and 0 <= c < n_channels for c in cols)
            and len(set(cols)) == len(cols), "invalid, empty, or duplicate channel columns")
    positions, shanks = [], []
    for i, channel in enumerate(channels):
        verified = channel["position_verified"]
        require(type(verified) is bool, "invalid position_verified")
        pos = channel["pos_um"] if verified else [0.0, 20.0 * i]
        require(len(pos) == 2 and all(math.isfinite(v) for v in pos), "invalid contact position")
        shank = channel["shank"]
        require(type(shank) is int and 0 <= shank <= 0xFFFFFFFF, "invalid shank ID")
        positions.append(pos)
        shanks.append(str(shank))
    probe = Probe(ndim=2, si_units="um")
    probe.set_contacts(positions, shapes="circle", shape_params={"radius": 5}, shank_ids=shanks)
    probe.set_device_channel_indices(np.arange(len(cols)))

    recording = BinaryRecordingExtractor(
        file_paths=[raw_path], sampling_frequency=rate, num_channels=n_channels,
        dtype=dtype, file_offset=offset,
    ).frame_slice(start_frame=start, end_frame=end).select_channels(cols)
    recording = recording.set_probe(probe, group_mode="by_shank")
    if p["already_highpassed"]:
        recording.annotate(is_filtered=True)
    return recording, cols


def apply_sorrel_preprocessing(recording, already_highpassed):
    from spikeinterface.preprocessing import common_reference, highpass_filter

    if not already_highpassed:
        recording = highpass_filter(recording, freq_min=300, dtype="float32")
    return common_reference(recording, reference="global", operator="median", dtype="float32")


def resolve_params(p, resolved):
    name = p["sorter"]
    params = p["effective_sorter_params_json"]
    overrides = p["sorter_params_json"]
    require(isinstance(params, dict) and isinstance(overrides, dict), "sorter parameters must be objects")
    torch_device = resolved.replace("rocm", "cuda", 1) if resolved.startswith("rocm") else resolved

    def set_param(params, overrides, key, value):
        require(
            key not in overrides
            or (type(overrides[key]) is type(value) and overrides[key] == value),
            f"sorter parameter {key} conflicts with the requested device or preprocessing owner",
        )
        params[key] = value

    def nested(key):
        params.setdefault(key, {})
        require(isinstance(params[key], dict), f"{key} must be an object")
        return params[key], overrides.get(key, {})

    if name == "lupin":
        set_param(*nested("template_matching_kwargs"), "torch_device", torch_device)
        if resolved != "cpu":
            require(params.get("template_matching_engine", "wobble") == "wobble",
                    "Lupin GPU execution requires the Wobble matching engine")
            set_param(*nested("template_matching_kwargs"), "engine", "torch")
            set_param(*nested("job_kwargs"), "n_jobs", 1)
    elif name == "kilosort4":
        set_param(params, overrides, "torch_device", torch_device)
    elif name in ("dartsort", "vanillasort", "rtsort"):
        set_param(params, overrides, "device", torch_device)

    preprocess = p["preprocessing_owner"] == "sorter" and not p["already_highpassed"]
    if name in ("lupin", "spykingcircus2", "tridesclous2", "simple"):
        set_param(params, overrides, "apply_preprocessing", preprocess)
    elif name == "mountainsort5":
        set_param(params, overrides, "filter", preprocess)
    elif name == "kilosort4":
        set_param(params, overrides, "skip_kilosort_preprocessing", not preprocess)
        if not preprocess:
            set_param(params, overrides, "do_CAR", False)
    elif name == "dartsort":
        set_param(params, overrides, "already_preprocessed", "no")
        if not preprocess:
            set_param(params, overrides, "preprocessing", "standardize")
    elif name == "vanillasort" and not preprocess:
        raise ValueError("VanillaSort cannot disable its internal filter; use raw, unfiltered traces with --preprocessing sorter")
    return params


@contextlib.contextmanager
def sorter_arguments(name, params, defaults):
    if name != "lupin" or "template_matching_kwargs" in defaults:
        yield params
        return
    # SpikeInterface 0.105/0.106 Lupin passes no method kwargs. Register a
    # configured Wobble method via its template matching extension point.
    matching = params["template_matching_kwargs"]
    args = params.copy()
    del args["template_matching_kwargs"]
    if matching == {"torch_device": "cpu"}:
        yield args
        return
    from spikeinterface.sortingcomponents.matching.method_list import matching_methods

    require(args.get("template_matching_engine", "wobble") == "wobble",
            "Lupin device and matching options require the Wobble matching engine")
    base = matching_methods["wobble"]
    options = matching.copy()
    device = options.pop("torch_device")

    class SorrelWobble(base):
        def __init__(self, recording, templates):
            super().__init__(recording, templates, **options)
            # Wobble's constructor only accepts unindexed CPU/CUDA strings;
            # tensors are moved later, on the first chunk.
            self.torch_device = device

    job_kwargs = args.get("job_kwargs")
    require(job_kwargs is None or isinstance(job_kwargs, dict), "job_kwargs must be an object")
    n_jobs = 1 if job_kwargs is None else job_kwargs.get("n_jobs", 1)
    require(type(n_jobs) is int and n_jobs == 1,
            "configured Lupin Wobble matching requires one worker")
    args["template_matching_engine"] = "sorrel-wobble"
    matching_methods["sorrel-wobble"] = SorrelWobble
    try:
        yield args
    finally:
        del matching_methods["sorrel-wobble"]


def peak_raw_col(recording, cols, frames):
    import numpy as np

    # Average at most 64 evenly spaced, complete snippets, ignoring filter edges.
    radius = max(1, round(0.001 * recording.get_sampling_frequency()))
    lo = int(np.searchsorted(frames, radius))
    hi = int(np.searchsorted(frames, recording.get_num_frames() - radius, side="right"))
    if lo >= hi:
        return None
    mean = np.zeros((2 * radius, len(cols)), dtype=np.float64)
    try:
        for i in np.linspace(lo, hi - 1, num=min(64, hi - lo), dtype=np.intp):
            frame = int(frames[i])
            mean += recording.get_traces(start_frame=frame - radius, end_frame=frame + radius)
    except (OSError, ValueError, RuntimeError):
        return None
    amplitudes = np.ptp(mean, axis=0)  # Sum and mean have the same ordering.
    if not np.all(np.isfinite(amplitudes)) or not np.any(amplitudes > 0):
        return None
    return cols[int(np.argmax(amplitudes))]


def run(plan_path, out, work_dir):
    import numpy as np
    from spikeinterface import sorters

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    p = plan["provenance"]
    name = p["sorter"]
    version = sorter_metadata(sorters, name)
    check_version(name, version)
    defaults = sorters.get_default_sorter_params(name)
    gpu = gpu_runtime() if SORTER_DEVICES[name] != ("cpu",) else no_gpu()
    resolved = resolve_device(name, p["requested_device"], gpu)
    params = resolve_params(p, resolved)
    raw, cols = open_raw_crop(p)
    owner = p["preprocessing_owner"]
    require(owner in ("sorrel", "sorter"), f"invalid preprocessing owner {owner!r}")
    highpassed = p["already_highpassed"]
    peak_recording = apply_sorrel_preprocessing(raw, highpassed)
    recording = peak_recording if owner == "sorrel" else raw
    with sorter_arguments(name, params, defaults) as args:
        sorting = sorters.run_sorter(name, recording, folder=work_dir, remove_existing_folder=True,
                                    verbose=False, **deepcopy(args))
        effective = args if args is params else {**args, "template_matching_kwargs": params["template_matching_kwargs"]}
    provenance = {key: p[key] for key in (
        "dataset_identity", "raw_path", "sample_rate_hz", "pad_start", "pad_end", "segment_index",
        "sorter", "requested_device", "preprocessing_owner",
    )}
    provenance.update(plan_id=plan["plan_id"], channel_raw_cols=cols, sorter_version=version,
                      resolved_device=resolved, effective_params_json=effective)
    ids = sorting.get_unit_ids()
    numeric = all(isinstance(uid, Integral) and 0 <= uid <= 0xFFFFFFFF for uid in ids)
    units = []
    for i, uid in enumerate(ids):
        frames = np.sort(sorting.get_unit_spike_train(uid, segment_index=0))
        require(np.issubdtype(frames.dtype, np.integer), "sorter returned non-integral spike frames")
        units.append(dict(unit_id=int(uid) if numeric else i, crop_frames=frames.tolist(),
                          peak_raw_col=peak_raw_col(peak_recording, cols, frames)))
    write_json(out, dict(provenance=provenance, units=units))


def write_json(out, value):
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        json.dump(value, file, allow_nan=False, separators=(",", ":"))
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--probe-all", action="store_true")
    parser.add_argument("--sorter", choices=SORTER_DEVICES)
    parser.add_argument("--sorters")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if args.probe or args.probe_all:
        if args.work_dir is not None:
            parser.error("--work-dir is only for --plan")
        if args.probe:
            if args.sorter is None or args.sorters is not None:
                parser.error("--probe requires --sorter")
            names = [args.sorter]
        else:
            if args.sorters is None or args.sorter is not None:
                parser.error("--probe-all requires --sorters")
            names = args.sorters.split(",")
            if len(set(names)) != len(names) or any(name not in SORTER_DEVICES for name in names):
                parser.error("--sorters must be a comma-separated list of distinct Sorrel sorters")
        probe(names, args.out)
    else:
        if args.sorter is not None or args.sorters is not None or args.work_dir is None:
            parser.error("--plan requires --work-dir; sorter comes from the plan")
        run(args.plan, args.out, args.work_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
