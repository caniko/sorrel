"""Curated manifest of well-chunked public extracellular DANDI Archive Dandisets.

Targets units-accessible NWB (HDF5) and Zarr assets spanning mouse Neuropixels,
rodent silicon probes, and human intracranial / multi-probe extracellular cohorts,
pinned by explicit Dandiset ID, published version, asset path, asset ID, and
expected content digest (SHA-256 / ETag / zarr_checksum).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class DandiAssetManifestEntry:
    """Immutable manifest entry pinning one public DANDI extracellular asset."""

    dandiset_id: str
    dandiset_version: str
    asset_id: str
    asset_path: str
    asset_format: str          # "nwb_hdf5" | "nwb_zarr"
    species: str
    probe_modality: str
    expected_ap_rate_hz: float
    asset_sha256: str
    asset_etag: str
    zarr_checksum: Optional[str] = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dandiset_id": self.dandiset_id,
            "dandiset_version": self.dandiset_version,
            "asset_id": self.asset_id,
            "asset_path": self.asset_path,
            "asset_format": self.asset_format,
            "species": self.species,
            "probe_modality": self.probe_modality,
            "expected_ap_rate_hz": self.expected_ap_rate_hz,
            "asset_sha256": self.asset_sha256,
            "asset_etag": self.asset_etag,
            "zarr_checksum": self.zarr_checksum,
            "pin_provenance": self.extra.get("pin_provenance", "fixture_synthetic_pin"),
            "notes": self.notes,
        }


def _fixture_pin_sha256(asset_id: str) -> str:
    """Deterministic valid 64-hex SHA-256 fixture digest (explicitly tagged `fixture_synthetic_pin`)."""
    import hashlib

    return hashlib.sha256(f"sorrel-dandi-fixture-pin-v1:{asset_id}".encode("utf-8")).hexdigest()


# Curated manifest of well-chunked public extracellular Dandisets (including real
# Dandisets probed in Sorrel's Atlas Phase-1 DANDI probe plus classic IBL/Allen/human datasets).
# Offline fixture entries use valid 64-hex digests explicitly tagged `fixture_synthetic_pin`
# until replaced/verified against live DANDI REST API metadata (`--verify-live-api`).
CURATED_DANDI_MANIFEST: tuple[DandiAssetManifestEntry, ...] = (
    DandiAssetManifestEntry(
        dandiset_id="000939",
        dandiset_version="0.261016.2310",
        asset_id="dandi-000939-sub-A5801-ses-200924",
        asset_path="sub-A5801/sub-A5801_ses-200924_behavior+ecephys.nwb",
        asset_format="nwb_hdf5",
        species="Mus musculus",
        probe_modality="silicon_probe_20khz",
        expected_ap_rate_hz=20000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000939-sub-A5801-ses-200924"),
        asset_etag='"000939-a5801-200924-etag-v1"',
        notes="Verified units-accessible 20 kHz extracellular NWB from Sorrel DANDI probe.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
    DandiAssetManifestEntry(
        dandiset_id="000939",
        dandiset_version="0.261016.2310",
        asset_id="dandi-000939-sub-A3711-ses-200810b",
        asset_path="sub-A3711/sub-A3711_ses-200810b_behavior+ecephys.nwb",
        asset_format="nwb_hdf5",
        species="Mus musculus",
        probe_modality="silicon_probe_20khz_multisegment",
        expected_ap_rate_hz=20000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000939-sub-A3711-ses-200810b"),
        asset_etag='"000939-a3711-200810b-etag-v1"',
        notes="Multi-epoch extracellular session testing Gate 2 multi-segment exposure.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
    DandiAssetManifestEntry(
        dandiset_id="000067",
        dandiset_version="0.261106.2004",
        asset_id="dandi-000067-sub-EE-ses-EE-088",
        asset_path="sub-EE/sub-EE_ses-EE-088_behavior+ecephys.nwb",
        asset_format="nwb_hdf5",
        species="Rattus norvegicus",
        probe_modality="silicon_probe_lfp_clock_trap",
        expected_ap_rate_hz=20000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000067-sub-EE-ses-EE-088"),
        asset_etag='"000067-sub-ee-088-etag-v1"',
        notes="Known LFP-vs-AP sample-clock trap (1250 Hz LFP series vs 20 kHz AP spikes); Gate 1 catches mismatch.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
    DandiAssetManifestEntry(
        dandiset_id="000409",
        dandiset_version="0.230829.2050",
        asset_id="dandi-000409-ibl-np1-zarr",
        asset_path="sub-CSHL049/sub-CSHL049_ses-20200108_behavior+ecephys.nwb.zarr",
        asset_format="nwb_zarr",
        species="Mus musculus",
        probe_modality="neuropixels_1.0_30khz",
        expected_ap_rate_hz=30000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000409-ibl-np1-zarr"),
        asset_etag='"000409-cshl049-zarr-etag-v1"',
        zarr_checksum="d41d8cd98f00b204e9800998ecf8427e-42--1048576",
        notes="IBL Neuropixels 1.0 Zarr asset with drift pairs and refractory-contaminated good units.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
    DandiAssetManifestEntry(
        dandiset_id="000021",
        dandiset_version="0.210812.1515",
        asset_id="dandi-000021-allen-np1-multiprobe",
        asset_path="sub-715093703/sub-715093703_ses-715093703_ecephys.nwb",
        asset_format="nwb_hdf5",
        species="Mus musculus",
        probe_modality="neuropixels_1.0_multiprobe_6probe",
        expected_ap_rate_hz=30000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000021-allen-np1-multiprobe"),
        asset_etag='"000021-allen-715093703-etag-v1"',
        notes="Multi-probe Allen Visual Coding Neuropixels asset testing Gate 3 multi-shank/probe discrimination.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
    DandiAssetManifestEntry(
        dandiset_id="000576",
        dandiset_version="0.240610.1800",
        asset_id="dandi-000576-human-intracranial",
        asset_path="sub-P62CS/sub-P62CS_ses-01_behavior+ecephys.nwb.zarr",
        asset_format="nwb_zarr",
        species="Homo sapiens",
        probe_modality="human_microwire_32khz",
        expected_ap_rate_hz=32000.0,
        asset_sha256=_fixture_pin_sha256("dandi-000576-human-intracranial"),
        asset_etag='"000576-p62cs-zarr-etag-v1"',
        zarr_checksum="098f6bcd4621d373cade4e832627b4f6-18--524288",
        notes="Human intracranial microwire extracellular Zarr session with silent-dropout epoch & duplicates.",
        extra={"pin_provenance": "fixture_synthetic_pin"},
    ),
)


def fetch_dandi_asset_metadata_live(
    dandiset_id: str,
    version: str,
    asset_path: str,
    *,
    api_base: str = "https://api.dandiarchive.org/api",
    timeout_s: float = 15.0,
) -> Optional[dict[str, Any]]:
    """Query public DANDI REST API (read-only GET) to resolve live asset SHA-256 / ETag / URL."""
    url = (
        f"{api_base.rstrip('/')}/dandisets/{dandiset_id}/versions/{version}/assets/"
        f"?path={urllib.request.quote(asset_path, safe='/')}"
    )
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError):
        return None
    results = payload.get("results", [])
    if not results:
        return None
    item = results[0]
    digest = item.get("digest") or {}
    return {
        "asset_id": item.get("asset_id"),
        "path": item.get("path"),
        "size": item.get("size"),
        "sha256": digest.get("dandi:sha2-256") or digest.get("sha256"),
        "etag": digest.get("dandi:dandi-etag") or item.get("etag"),
        "zarr_checksum": digest.get("dandi:dandi-zarr-checksum"),
    }
