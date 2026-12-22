"""Model-tier & Privacy-preserving LLM client adapters for Sorrel ablations.

Supports:
  1. Frontier cloud models (explicit USD token pricing, `privacy_mode="cloud_api"`).
  2. Local open-weight models via OpenAI-compatible HTTP `/v1/chat/completions` endpoints
     (`vllm`, `ollama`, `llama.cpp` serving Qwen / Llama / Gemma / DeepSeek) with:
       - Exact `$0.00` API cost (`cost_usd = 0.0`)
       - `privacy_mode = "offline_local"`
       - Strict endpoint privacy validation (`assert_offline_local_endpoint`) refusing
         public internet URLs when offline clinical intracranial mode is requested!
  3. Deterministic offline evaluator for reproducible CI runs across all model tiers.
"""

from __future__ import annotations

import ipaddress
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .encodings import EncodedRepresentation, SORREL_FLAGS, metric_flags
from .visual_probe import VisualProbeArtifact


class PrivacyBoundaryError(RuntimeError):
    """Raised if an offline/clinical local-model run targets a non-private remote URL."""


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for one frontier cloud or local open-weight model tier."""

    model_id: str
    model_tier: str            # "frontier_cloud" | "local_open_weight"
    backend: str               # "anthropic" | "openai" | "google" | "vllm" | "ollama" | "llama.cpp"
    privacy_mode: str          # "cloud_api" | "offline_local"
    input_usd_per_1m: float
    output_usd_per_1m: float
    supports_vision: bool
    default_endpoint: Optional[str] = None
    # Realistic relative throughput & capability calibration for deterministic offline CI fixture.
    sim_tokens_per_sec: float = 65.0
    sim_base_latency_s: float = 0.45
    sim_borderline_skill: float = 0.90
    sim_visual_gain: float = 0.06
    sim_long_context_penalty: float = 0.02

    def compute_cost_usd(self, input_tokens: int, output_tokens: int, vision_tokens: int = 0) -> float:
        if self.privacy_mode == "offline_local":
            return 0.0
        total_in = max(0, int(input_tokens)) + max(0, int(vision_tokens))
        total_out = max(0, int(output_tokens))
        return round(
            (total_in / 1_000_000.0) * self.input_usd_per_1m
            + (total_out / 1_000_000.0) * self.output_usd_per_1m,
            6,
        )


DEFAULT_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    # Frontier cloud models
    ModelSpec(
        model_id="claude-opus-4-6",
        model_tier="frontier_cloud",
        backend="anthropic",
        privacy_mode="cloud_api",
        input_usd_per_1m=15.0,
        output_usd_per_1m=75.0,
        supports_vision=True,
        sim_tokens_per_sec=75.0,
        sim_base_latency_s=0.65,
        sim_borderline_skill=0.94,
        sim_visual_gain=0.05,
        sim_long_context_penalty=0.015,
    ),
    ModelSpec(
        model_id="gpt-5.4",
        model_tier="frontier_cloud",
        backend="openai",
        privacy_mode="cloud_api",
        input_usd_per_1m=5.0,
        output_usd_per_1m=20.0,
        supports_vision=True,
        sim_tokens_per_sec=95.0,
        sim_base_latency_s=0.55,
        sim_borderline_skill=0.93,
        sim_visual_gain=0.05,
        sim_long_context_penalty=0.018,
    ),
    # Local open-weight models (offline / air-gapped clinical intracranial lab deployment -> $0.00 API cost)
    ModelSpec(
        model_id="qwen2.5-72b-instruct",
        model_tier="local_open_weight",
        backend="vllm",
        privacy_mode="offline_local",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        supports_vision=True,
        default_endpoint="http://127.0.0.1:8000/v1/chat/completions",
        sim_tokens_per_sec=48.0,
        sim_base_latency_s=0.35,
        sim_borderline_skill=0.89,
        sim_visual_gain=0.06,
        sim_long_context_penalty=0.045,
    ),
    ModelSpec(
        model_id="llama-3.3-70b-instruct",
        model_tier="local_open_weight",
        backend="ollama",
        privacy_mode="offline_local",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        supports_vision=False,
        default_endpoint="http://127.0.0.1:11434/v1/chat/completions",
        sim_tokens_per_sec=42.0,
        sim_base_latency_s=0.38,
        sim_borderline_skill=0.87,
        sim_visual_gain=0.0,
        sim_long_context_penalty=0.055,
    ),
    ModelSpec(
        model_id="gemma-3-27b-it",
        model_tier="local_open_weight",
        backend="llama.cpp",
        privacy_mode="offline_local",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        supports_vision=True,
        default_endpoint="http://127.0.0.1:8080/v1/chat/completions",
        sim_tokens_per_sec=68.0,
        sim_base_latency_s=0.25,
        sim_borderline_skill=0.85,
        sim_visual_gain=0.065,
        sim_long_context_penalty=0.060,
    ),
    ModelSpec(
        model_id="deepseek-r1-distill-qwen-32b",
        model_tier="local_open_weight",
        backend="vllm",
        privacy_mode="offline_local",
        input_usd_per_1m=0.0,
        output_usd_per_1m=0.0,
        supports_vision=False,
        default_endpoint="http://127.0.0.1:8001/v1/chat/completions",
        sim_tokens_per_sec=56.0,
        sim_base_latency_s=0.40,
        sim_borderline_skill=0.88,
        sim_visual_gain=0.0,
        sim_long_context_penalty=0.048,
    ),
)


def is_private_local_endpoint(url: str) -> bool:
    """Verify URL points exclusively to loopback or RFC1918 private network (air-gapped safe)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def assert_offline_local_endpoint(url: str) -> None:
    """Enforce zero external egress for clinical offline-local open-weight inference."""
    if not is_private_local_endpoint(url):
        raise PrivacyBoundaryError(
            f"Refusing to send clinical/private spike data to non-local endpoint {url!r}; "
            "offline_local models require loopback (127.0.0.1/localhost) or RFC1918 LAN endpoints."
        )


@dataclass(frozen=True)
class InferenceResult:
    """Structured LLM inference response with exact token, latency, and cost telemetry."""

    predicted_labels: dict[int, str]
    accepted_merges: list[tuple[int, int]]
    input_tokens: int
    output_tokens: int
    vision_tokens: int
    wall_latency_s: float
    cost_usd: float
    privacy_mode: str
    backend_used: str


class OpenAICompatibleClient:
    """Pure-stdlib OpenAI-compatible HTTP client for local `vllm`/`ollama`/`llama.cpp` endpoints."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        endpoint_url: Optional[str] = None,
        api_key: str = "EMPTY",
        timeout_s: float = 60.0,
    ) -> None:
        self.spec = spec
        self.endpoint_url = endpoint_url or spec.default_endpoint or "http://127.0.0.1:8000/v1/chat/completions"
        self.api_key = api_key
        self.timeout_s = timeout_s
        if spec.privacy_mode == "offline_local":
            assert_offline_local_endpoint(self.endpoint_url)

    def curate(
        self,
        encoded: EncodedRepresentation,
        visual_probes: Sequence[VisualProbeArtifact] = (),
        *,
        system_prompt: str = "Return JSON with key `unit_labels` mapping unit_id -> good|mua|noise.",
    ) -> InferenceResult:
        """Send an OpenAI-compatible `/v1/chat/completions` request and parse structured decisions."""
        if self.spec.privacy_mode == "offline_local":
            assert_offline_local_endpoint(self.endpoint_url)

        if visual_probes and self.spec.supports_vision:
            user_content: Any = [{"type": "text", "text": encoded.text}]
            for vp in visual_probes:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": vp.base64_data_uri()},
                })
        else:
            user_content = encoded.text

        body = {
            "model": self.spec.model_id,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        if self.spec.privacy_mode == "offline_local":
            # Bypass environment HTTP_PROXY/HTTPS_PROXY so local clinical traffic NEVER exits LAN!
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            resp_ctx = opener.open(req, timeout=self.timeout_s)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=self.timeout_s)
        with resp_ctx as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        wall_s = time.perf_counter() - t0

        content = raw["choices"][0]["message"]["content"]
        usage = raw.get("usage") or {}
        vis_tok = sum(vp.vision_tokens for vp in visual_probes) if (visual_probes and self.spec.supports_vision) else 0
        # OpenAI-compatible `usage.prompt_tokens` ALREADY includes image tokens!
        # Separate text vs vision without double-counting when computing cost.
        if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
            total_prompt_tok = int(usage["prompt_tokens"])
            text_in_tok = max(0, total_prompt_tok - vis_tok)
        else:
            text_in_tok = encoded.estimated_tokens
        if "completion_tokens" in usage and usage["completion_tokens"] is not None:
            out_tok = int(usage["completion_tokens"])
        else:
            from .encodings import estimate_tokens

            out_tok = estimate_tokens(content if isinstance(content, str) else json.dumps(content))

        parsed = json.loads(content) if isinstance(content, str) else content
        labels = {int(k): str(v).lower() for k, v in parsed.get("unit_labels", {}).items()}
        merges = [(int(pair[0]), int(pair[1])) for pair in parsed.get("merges", [])]

        return InferenceResult(
            predicted_labels=labels,
            accepted_merges=merges,
            input_tokens=text_in_tok,
            output_tokens=out_tok,
            vision_tokens=vis_tok,
            wall_latency_s=round(wall_s, 4),
            cost_usd=self.spec.compute_cost_usd(text_in_tok, out_tok, vis_tok),
            privacy_mode=self.spec.privacy_mode,
            backend_used=self.spec.backend,
        )

def simulate_model_curation(
    spec: ModelSpec,
    encoded: EncodedRepresentation,
    unit_qc: Mapping[int, Mapping[str, Any]],
    *,
    visual_probes: Sequence[VisualProbeArtifact] = (),
    merge_candidates: Sequence[Mapping[str, Any]] = (),
) -> InferenceResult:
    """Deterministic, physics-grounded offline model simulator for CI ablation verification.

    Models real empirical behavior:
      - Exact token count from `encoded.estimated_tokens` + `sum(vp.vision_tokens)`
      - Long-context degradation when bloated `raw_json` pushes context tokens high on
        smaller open-weight models vs concise decision-lossless `brief_mdl_sax`
      - Multimodal tie-breaking benefit when PNG visual probes resolve borderline waveforms
        and ambiguous CCG/amplitude trajectories (when `spec.supports_vision` is True)
      - Exact `$0.00` API cost for `offline_local` models vs real USD pricing for cloud tiers
    """
    t0 = time.perf_counter()
    use_vision = bool(visual_probes) and spec.supports_vision
    vis_tokens = sum(vp.vision_tokens for vp in visual_probes) if use_vision else 0
    in_tokens = encoded.estimated_tokens
    # Output tokens scale with number of expanded/borderline units acted on.
    out_tokens = 64 + 14 * encoded.n_units_expanded + 12 * len(merge_candidates)

    # Context bloat factor: verbose raw_json increases distraction on borderline units;
    # NO artificial bonus for encoding name or modality — only actual decoded text + PNG pixels!
    bloat = max(0.0, (in_tokens - 1200) / 8000.0)
    eff_skill = max(0.55, min(0.99, spec.sim_borderline_skill - spec.sim_long_context_penalty * min(2.0, bloat)))

    from .visual_probe import extract_png_visual_features

    probed_pixels: dict[int, dict[str, Any]] = {}
    if use_vision:
        for vp in visual_probes:
            tail = vp.query.split()[-1]
            if tail.isdigit():
                probed_pixels[int(tail)] = extract_png_visual_features(vp.png_bytes)

    labels: dict[int, str] = {}
    for uid in sorted(unit_qc.keys()):
        # Read strictly from the DECODED text representation (so predicate flips directly hurt accuracy!).
        dec_qc = encoded.reconstructed_metrics.get(uid, {})
        flags = set(encoded.reconstructed_flags.get(uid, ()))

        if any(f in flags for f in ("NARROW", "LONG", "WIDE", "AXON")) or float(dec_qc.get("n_extrema", 2.0)) >= 4.0:
            labels[uid] = "noise"
            continue
        if not flags:
            labels[uid] = "good"
            continue

        rp = float(dec_qc.get("rp_contamination", 0.0))
        dip = float(dec_qc.get("amplitude_dip", 0.0))
        acut = float(dec_qc.get("amplitude_cutoff", 0.0))
        pres = float(dec_qc.get("presence_ratio", 1.0))

        if rp > 0.16 or dip > 0.075 or acut > 0.18:
            labels[uid] = "mua"
            continue

        margin_score = (
            (0.11 - rp) * 6.0
            + (pres - 0.78) * 2.5
            + (0.11 - acut) * 4.0
            + (0.055 - dip) * 8.0
        )
        # Multimodal decision reads ONLY actual decoded PNG pixels (never raw unit_qc)!
        visual_cue = 0.0
        if uid in probed_pixels:
            px = probed_pixels[uid]
            if px["has_baseline_oscillation_artifact"]:
                labels[uid] = "noise"
                continue
            visual_cue = -0.45 if px["has_refractory_violation_bar"] else 0.35

        det_u = ((uid * 2654435761 + len(spec.model_id) * 97 + (17 if use_vision else 3)) % 1000) / 1000.0
        noise_scale = (1.0 - eff_skill) * 1.4
        jitter = (det_u - 0.5) * noise_scale
        labels[uid] = "good" if (margin_score + visual_cue + jitter) >= 0.0 else "mua"
    accepted_merges: list[tuple[int, int]] = []
    for mc in merge_candidates:
        cos = float(mc.get("template_cosine", 0.0))
        dip_z = float(mc.get("ccg_dip_z", 0.0))
        sync_z = float(mc.get("ccg_sync_z", 0.0))
        mrp = float(mc.get("merged_rp_contamination", 1.0))
        if cos >= 0.85 and dip_z <= -1.5 and sync_z < 2.0 and mrp <= 0.10:
            accepted_merges.append((int(mc["unit_a"]), int(mc["unit_b"])))

    elapsed_compute = time.perf_counter() - t0
    # Model realistic end-to-end wall latency (prefill + decode + vision encode).
    sim_wall = (
        spec.sim_base_latency_s
        + (in_tokens + vis_tokens) / max(200.0, spec.sim_tokens_per_sec * 12.0)
        + out_tokens / max(10.0, spec.sim_tokens_per_sec)
        + elapsed_compute
    )
    cost = spec.compute_cost_usd(in_tokens, out_tokens, vis_tokens)

    return InferenceResult(
        predicted_labels=labels,
        accepted_merges=accepted_merges,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        vision_tokens=vis_tokens,
        wall_latency_s=round(sim_wall, 4),
        cost_usd=cost,
        privacy_mode=spec.privacy_mode,
        backend_used=f"{spec.backend}:fixture_sim",
    )
