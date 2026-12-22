# Wet-Lab Co-Author Empirical Study Protocol

This protocol documents the offline toolkit in `bench/coauthor_study/` for collecting all quantitative, qualitative, biological, and blinded-adjudication datasets needed to evaluate manual `phy2`, manual Sorrel, Sorrel automation (`sorrel auto`, `sorrel auto --llm`, `sorrel mcp` in `ProposeOnly` mode), Bombcell, and UnitRefine.

All scripts run strictly offline on a lab workstation. Raw electrophysiology traces (`.dat`, `.bin`, `.nwb`) are never copied into bundles or transmitted. Every exported summary passes automated path/PII redaction and carries SHA-256 provenance digests.

## 1. Workstation Setup

The entire toolkit runs on bare Python 3.10+ (standard library only) for small-to-medium recordings, and accelerates transparently when `numpy`, `scipy`, and `msgpack` are installed. Optional SpikeInterface classifiers (`bombcell`, `unitrefine`) are skipped cleanly with an explicit `"status": "unavailable"` record if absent.

### Recommended Pinned Environment (`uv`)

```bash
uv venv .venv-coauthor --python 3.12
source .venv-coauthor/bin/activate

# Fast numerical I/O and Hungarian matching (recommended for >1M-spike recordings)
uv pip install numpy==2.2.3 scipy==1.15.2 msgpack==1.1.0 pytest==8.3.5

# Optional: external SpikeInterface classifiers (Bombcell + UnitRefine)
uv pip install "spikeinterface[full]==0.102.2" bombcell==1.4.0 huggingface-hub==0.27.1 scikit-learn==1.6.1
```

### Equivalent Conda Setup

```bash
conda create -n sorrel-study python=3.12 numpy=2.2.3 scipy=1.15.2 msgpack-python=1.1.0 pytest=8.3.5 -y
conda activate sorrel-study
# Optional external classifiers:
pip install "spikeinterface[full]==0.102.2" bombcell==1.4.0 huggingface-hub==0.27.1 scikit-learn==1.6.1
```

Verify the installation from the repository root:

```bash
pytest -v bench/coauthor_study/tests/
```

---

## 2. Retrospective Afternoon Checklist (< 1 Afternoon)

Use this workflow for recordings you have already curated in `phy2` and re-curated in Sorrel. All retrospective runs are tagged `"familiarity_regime": "retrospective_recurated"` so re-curation speed is never pooled with naive first-pass timing.

### Step 2.1 — Create `retrospective_manifest.json`

Map each session's pre-curation sort (or leave `pristine_dir` omitted if `<sorrel_dir>/sorrel_original/` exists), `phy2` directory, Sorrel directory, and any cached automated arm outputs:

```json
{
  "sessions": [
    {
      "session_id": "rec_01",
      "pristine_dir": "/path/to/rec_01_kilosort_raw",
      "phy2_dir": "/path/to/rec_01_phy2_curated",
      "sorrel_dir": "/path/to/rec_01_sorrel_curated",
      "familiarity_regime": "retrospective_recurated",
      "events_path": "/path/to/rec_01_events.tsv",
      "cached_arms": {
        "sorrel_auto": "/path/to/rec_01_sorrel_auto/curation.json",
        "sorrel_auto_llm": "/path/to/rec_01_sorrel_auto_llm/curation.json",
        "bombcell": "/path/to/rec_01_bombcell/curation.json",
        "unitrefine": "/path/to/rec_01_unitrefine/curation.json"
      }
    }
  ]
}
```

Notes:

- If `sorrel_dir/.sorrel/proposals.jsonl` exists from a `ProposeOnly` MCP session, `sorrel_mcp` is ingested automatically without adding it to `cached_arms`.
- If `cached_arms` omits `sorrel_auto` or `sorrel_auto_llm`, pass `--run-automated` to run the local `sorrel` CLI against an isolated copy (without copying `.dat` files).
- `events_path` (optional) accepts either a tab-separated `events.tsv` (`onset` in seconds + optional `condition` column) or a `trials.npy` array.

### Optional: Exporting Cached Bombcell & UnitRefine `curation.json`

When SpikeInterface is installed, generate cached arm labels against the pristine sort once and point `cached_arms` at the emitted JSON files:

```python
import json
import spikeinterface.extractors as se
import spikeinterface.curation as sc

sorting = se.read_phy("/path/to/rec_01_kilosort_raw", exclude_cluster_groups=[])
# Run your pinned SortingAnalyzer / quality metrics + Bombcell or UnitRefine classifier,
# then write {"merges": [], "splits": [], "labels": {str(u): lbl for u, lbl in labels.items()}}
```

### Step 2.2 — Run Retrospective Extraction & Cross-Tool Agreement

```bash
python3 bench/coauthor_study/extract_retrospective.py \
  --manifest retrospective_manifest.json \
  --out study_out/retrospective \
  --n-bootstrap 1000 \
  --seed 42
```

Add `--run-automated` if you want the script to invoke `sorrel auto` / `sorrel auto --llm` on uncached sessions.

What this computes (`study_out/retrospective/retrospective_summary.json`):

- **Active curation timing** parsed from `phy.log` and Sorrel's v3 binary MessagePack journal (`sorrel.journal` or `.sorrel/journal`) under idle-gap caps of **60 s**, **180 s**, and **300 s** (reporting both idle-excluded `active_seconds`, where gaps exceeding the cap are excluded, and `winsorized_seconds`, where gaps are capped at the threshold), plus actions per root unit, merge/split counts, and undo rates.
- **All-pairs spike-train agreement** using exact Hungarian matching over the SpikeInterface agreement matrix (`n_matches / (n_a + n_b - n_matches)`) at overlap thresholds `>= 0.5` and `>= 0.8`.
- **Label agreement** across `good` / `mua` / `noise`: unweighted Cohen's kappa and 3-class PABAK `(3 * p_o - 1) / 2`, with 1,000-resample unit-stratified bootstrap 95% CIs and two-stage hierarchical session cluster-bootstrap 95% CIs.
- **Merge F1 and Split F1** decomposed by pre-curation root type (`clean_sua`, `over_split_drift_pair`, `under_split_multi_neuron`, `duplicate_artifact`).

### Step 2.3 — Run Blinded A/B Discordance Adjudication

Treating `phy2_manual` as infallible ground truth penalizes Sorrel whenever Sorrel catches an ISI violation, duplicate spike, or drift merge missed in `phy2`. Adjudicate every discordant unit and merge/split pair blindly:

1. Generate the blinded packet and sealed key:

   ```bash
   python3 bench/coauthor_study/adjudicate_discordances.py \
     --manifest retrospective_manifest.json \
     --out study_out/adjudication
   ```

2. **Blinding hygiene:** Move `study_out/adjudication/adjudication_key.json` and `study_out/adjudication/adjudication_seal.secret` together out of the review folder before opening the packet. Do not inspect `adjudication_key.json` until scoring (`score_adjudication.py` automatically verifies the HMAC seal using the sibling `adjudication_seal.secret` or `--seal-secret`).
3. Open `study_out/adjudication/adjudication_packet.html` offline in any local browser. Each card randomizes `Option A` vs `Option B`, strips all tool names, filenames, and raw cluster IDs, and renders objective biophysical evidence:
   - Log-ISI histogram with `< 1.5 ms` refractory zone highlighted
   - IBL sliding-RP contamination and fixed-window Bayesian contamination posterior with 95% HPD credible interval
   - Hill (2011) contamination and `< 0.5 ms` duplicate-spike fraction
   - Multi-channel mean +/- SD waveform overlay
   - Firing-rate and amplitude trajectory across epochs + presence ratio
   - Cross-correlogram (CCG) with nearest spatial neighbors (and between split/merge components)
4. Select `Option A better`, `Option B better`, `Equally valid`, or `Both flawed` for every item and click **Export Judgments JSON** to save `adjudication_judgments.json`.
5. Unseal and compute post-adjudication true error rates and exact two-sided sign tests:

   ```bash
   python3 bench/coauthor_study/score_adjudication.py \
     --judgments adjudication_judgments.json \
     --key study_out/adjudication/adjudication_key.json \
     --out study_out/adjudication/adjudication_outcomes.json
   ```

### Step 2.4 — Run Downstream Neurobiological Impact Analysis

```bash
python3 bench/coauthor_study/bio_impact.py \
  --manifest retrospective_manifest.json \
  --out study_out/bio_impact.json
```

Quantifies, across `uncurated`, `phy2_manual`, `sorrel_manual`, and `sorrel_mcp`:

- Zero-lag (`< 0.5 ms`) cross-unit collision counts and colliding unit pairs
- Putative monosynaptic excitatory CCG peaks (`1.0–4.5 ms` latency, Poisson `p < 1e-3`) — tracking clean peak survival vs elimination of zero-lag-contaminated false positives
- Epoch firing-rate CV, half-session stationarity ratio, and presence ratio distributions
- Event-locked PSTH even/odd split-half Pearson `r`, Spearman-Brown reliability, and Miller-Madow bias-corrected trial mutual information (when `events_path` is provided)

---

## 3. Prospective Blinded Crossover Protocol (Scheduled Blocks)

To measure naive first-pass curation speed, workload, inter-rater kappa ceiling, and human oversight in `ProposeOnly` mode without re-curation familiarity bias, run 4–6 fresh recordings (or recordings with `>= 28` days washout since prior curation).

### Step 3.1 — Create `crossover_manifest.json`

Include a second lab curator in `curators` if available so overlapping identical-arm sessions establish the human inter-rater Cohen's kappa ceiling:

```json
{
  "curators": ["curator_1", "curator_2"],
  "sessions": [
    {
      "session_id": "fresh_01",
      "pristine_dir": "/path/to/fresh_01",
      "fresh_recording": true
    },
    {
      "session_id": "fresh_02",
      "pristine_dir": "/path/to/fresh_02",
      "fresh_recording": true
    },
    {
      "session_id": "fresh_03",
      "pristine_dir": "/path/to/fresh_03",
      "fresh_recording": true
    },
    {
      "session_id": "fresh_04",
      "pristine_dir": "/path/to/fresh_04",
      "fresh_recording": true
    },
    {
      "session_id": "wash_05",
      "pristine_dir": "/path/to/wash_05",
      "fresh_recording": false,
      "washout_days": 35
    },
    {
      "session_id": "wash_06",
      "pristine_dir": "/path/to/wash_06",
      "fresh_recording": false,
      "washout_days": 42
    }
  ]
}
```

### Step 3.2 — Generate Anonymized Workspaces & Canary Proposals

```bash
python3 bench/coauthor_study/prepare_crossover.py prepare \
  --manifest crossover_manifest.json \
  --out study_out/crossover \
  --seed 42 \
  --inject-canaries 3
```

What this creates:

- `study_out/crossover/workspaces/XOVER_01 .. XOVER_NN`: Anonymized copies with scrubbed `params.py` paths and all prior curation files removed.
- `study_out/crossover/curator_schedule.json`: Counterbalanced Latin-square schedule assigning each workspace to `phy2_manual`, `sorrel_manual`, or `sorrel_mcp_propose_only`.
- `study_out/crossover/crossover_key.json`: **Keep sealed away from curators.** Maps anonymized workspace codes back to source sessions and records the 2–3 subtle biophysically flawed "automation-bias canary" proposals injected into `.sorrel/proposals.jsonl` for `sorrel_mcp_propose_only` workspaces.

### Step 3.3 — Execute Scheduled Curation Blocks

Work through `curator_schedule.json` in block order:

- **`phy2_manual`**: Open the anonymized workspace in `phy2`, curate normally, and save (ensure `phy.log` is preserved in the workspace).
- **`sorrel_manual`**: Open the anonymized workspace in Sorrel without an MCP agent, curate normally, and save (`sorrel.journal` + exported `spike_clusters.npy` / `cluster_group.tsv`).
- **`sorrel_mcp_propose_only`**: Open the workspace in Sorrel with `ProposeOnly` agent policy active. Inspect every staged proposal using its biophysical evidence; accept sound proposals and reject flawed ones (which logs `outcome: "rejected"` in `.sorrel/proposals.jsonl` and writes `notmerge:<other>` / `notsplit` rejection tags to `sorrel.journal`).

### Step 3.4 — Score Completed Crossover Blocks

```bash
python3 bench/coauthor_study/prepare_crossover.py score \
  --key study_out/crossover/crossover_key.json \
  --out study_out/crossover/crossover_results.json
```

Outputs per-arm active timing under 60/180/300 s idle caps, canary rejection rate vs automation-bias acceptance rate (with Wilson 95% CI), and inter-rater kappa ceiling across overlapping dual-curator sessions.

---

## 4. UX & Cognitive Workload Survey

Complete the validated 10-item System Usability Scale (SUS, 0–100), 6-subscale NASA-TLX (0–100), task-specific friction inventory, and structured Methods quotes after finishing the curation arms.

Option A — Interactive terminal prompt:

```bash
python3 bench/coauthor_study/ux_survey.py \
  --interactive \
  --out study_out/ux_scores.json
```

Option B — Fill `bench/coauthor_study/ux_survey_template.json` in any text editor and score it:

```bash
python3 bench/coauthor_study/ux_survey.py \
  --score my_filled_ux_survey.json \
  --out study_out/ux_scores.json
```

To print a clean Markdown reference copy of the questionnaire alongside a fresh JSON template:

```bash
python3 bench/coauthor_study/ux_survey.py --emit-template study_out/ux_templates
```

---

## 5. Single-Command Privacy-Safe Packaging

Validate all schemas, strip raw paths/PII, verify SHA-256 provenance digests, and emit `coauthor_summary.json` plus a shareable `.tar.gz` bundle:

```bash
python3 bench/coauthor_study/package_publication_bundle.py \
  --out study_out/publication_bundle \
  --retrospective study_out/retrospective/retrospective_summary.json \
  --adjudication study_out/adjudication/adjudication_outcomes.json \
  --crossover study_out/crossover/crossover_results.json \
  --bio-impact study_out/bio_impact.json \
  --ux-scores study_out/ux_scores.json \
  --redact-token "LAB_ANIMAL_PREFIX" \
  --tarball
```

Only `study_out/publication_bundle/coauthor_publication_bundle.tar.gz` (typically < 1 MB of JSON + SHA-256 manifest, zero raw traces) needs to leave the lab workstation.

---

## 6. `coauthor_summary.json` Schema Reference (`coauthor_summary.v1`)

| Top-level field         | Type             | Contents                                                                                                                                                                                                                                                        |
| ----------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version`        | `string`         | Fixed literal `"coauthor_summary.v1"`.                                                                                                                                                                                                                          |
| `provenance`            | `object`         | `toolkit_version`, `packaged_utc`, `python_version`, `raw_traces_included` (`false`), and `artifact_sha256` mapping every source JSON to its SHA-256 digest.                                                                                                    |
| `sessions`              | `array<object>`  | Per-session pseudonymized summaries (`session_id`, `familiarity_regime`, `sample_rate_hz`, `duration_seconds`, `n_spikes`, `n_root_units`, `root_type_counts`, `arm_status`, `arm_unit_counts`, `timing`, `pairwise`).                                          |
| `timing_by_idle_cap`    | `object`         | Cross-session timing aggregates partitioned first by `familiarity_regime` (`retrospective_recurated` vs `naive_first_pass`), then by tool (`phy2_manual`, `sorrel_manual`), then by cap (`60s`, `180s`, `300s`) with `active_seconds` and `winsorized_seconds`. |
| `agreement_matrices`    | `object`         | Pooled pairwise agreement across all available arm pairs: mean spike F1 (`>=0.5`, `>=0.8`), unweighted Cohen's kappa + PABAK with unit-stratified and hierarchical session cluster-bootstrap 95% CIs, and pooled Merge/Split F1.                                |
| `adjudication_outcomes` | `object \| null` | Unsealed blinded A/B results (`adjudication_outcomes.v1`): `packet_sha256`, `arm_error_rates` (overall and by discordance kind, with Wilson 95% CIs), `pairwise_outcomes` (including exact two-sided sign test `p`), and pseudonymized `unsealed_items`.        |
| `crossover_results`     | `object \| null` | Prospective Latin-square results (`crossover_results.v1`): per-run timing, `timing_by_arm_and_idle_cap`, `canary_audit` (rejection rate + Wilson 95% CI + automation-bias acceptance rate), and `inter_rater_kappa_ceiling`.                                    |
| `bio_impact`            | `object \| null` | Downstream biological impact (`bio_impact.v1`): per-session `arm_metrics` (`population_ccg`, `stationarity_and_presence`, `event_psth_and_mi`) and `monosynaptic_survival`.                                                                                     |
| `ux_scores`             | `object \| null` | Scored UX instrument (`ux_scores.v1`): per-arm mean SUS (0–100 + adjective band), mean Raw/Weighted NASA-TLX, crash counts, `deltas_vs_phy2`, and manuscript-approved `qualitative_quotes`.                                                                     |
| `bundle_sha256`         | `string`         | Canonical SHA-256 digest of the sanitized bundle payload.                                                                                                                                                                                                       |
