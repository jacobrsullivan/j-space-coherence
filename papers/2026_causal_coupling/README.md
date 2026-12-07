# Paper 2: Input-Site Causal Recombination, Distributed Cross-Attention Bypass, and Probe Confounds in Multi-Hop Language Model Reasoning

**Release tag:** `v2.0.0-causal-coupling`  
**Author:** Jacob Sullivan (`jacobrsullivan@gmail.com`)  
**Manuscript PDF:** [`manuscript/main.pdf`](manuscript/main.pdf) (`manuscript/main.tex`)

## Overview

This directory contains the complete three-tier reproducible package for Paper 2, synthesizing 49 preregistered causal interchange, readout, exact HiGHS linear-programming (LP), and scaling studies across `Qwen/Qwen3.6-27B` and `Qwen/Qwen3.5-9B`.

## Three-Tier Reproduction

### Tier 1: Regenerate All Manuscript Tables & Headline Claims (`< 5 s` CPU)

Requires only the in-repo sanitized summaries (`data/summaries/causal_coupling/`):

```bash
uv run python papers/2026_causal_coupling/reproduce_tables.py
uv run python papers/2026_causal_coupling/reproduce_tables.py --check
```

Outputs in `papers/2026_causal_coupling/tables/`:
- `t1_input_recombination.csv` (Section 2 / Table 1)
- `t2_bypass_and_mediation.csv` (Section 3 / Table 2)
- `t3_binding_and_lp_confounds.csv` (Section 4 / Table 3)
- `t4_error_forecasts_and_repair.csv` (Section 5 / Table 4)
- `t5_policies_thinking_and_scaling.csv` (Section 6 / Table 5)
- `claims_summary.json` (machine-readable assertion ledger)

### Tier 2: Full Offline Bundle Checksum & Parquet Replay (`< 30 s` CPU + `~956 MB` archive)

Downloads (if needed) and verifies SHA-256 digests and exact byte sizes across all 42 off-repo run/derivative bundles, then cross-checks raw Parquet tables against `claims_summary.json`:

```bash
uv run python data/fetch_artifacts.py --paper coupling
uv run python papers/2026_causal_coupling/replay_archive.py
```

### Tier 3: Weight-Level GPU / Apple Silicon MPS Execution

Validates serialized catalogs (`data/catalogs/e0_dev_catalog.json.gz`, `data/catalogs/wave3_demos_2w.json`) and pinned Hugging Face model/lens revisions (`configs/*.yaml`):

```bash
uv run python papers/2026_causal_coupling/run_gpu.py --dry-run
uv run python papers/2026_causal_coupling/run_gpu.py --config native_composition_v1.yaml --device cuda
```

## Holdout Custody

All experiments in this package use development splits (`dev_fit` and `dev_eval`, 200 worlds) or independent seed-disjoint development panels. The 80 `test_locked` and 120 `test_ood` confirmatory worlds and the private master seed remain sealed outside this repository.
