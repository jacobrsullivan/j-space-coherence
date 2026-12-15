# Paper 3: Sparse Softmax-KV Bottlenecks, Query-Time Lexical Resolution, and BF16 Split-Cache Fidelity Boundaries in Hybrid Recurrent-Attention Multi-Hop Reasoning

**Release tag:** `v3.0.0-hybrid-cache`  
**Author:** Jacob Sullivan (`jacobrsullivan@gmail.com`)  
**Manuscript PDF:** [`manuscript/main.pdf`](manuscript/main.pdf) (`manuscript/main.tex`)

## Overview

This directory contains the complete three-tier reproducible package for Paper 3 (`150,656` unrestricted full-vocabulary BF16 next-token predictions on `Qwen/Qwen3.6-27B`, revision `1cda14dd71a3f47115850eb790f416f165da1cb5`), spanning four preparatory mechanistic localization studies (`20,736` predictions) and an `80`-world, `4`-domain (`Table`, `Prose`, `Code`, `Arithmetic`) three-split closeout (`129,920` predictions across `40` Development, `16` Locked ID, and `24` Out-of-Distribution worlds).

## Three-Tier Reproduction

### Tier 1: Regenerate All Manuscript Tables & Headline Claims (`< 2 s` CPU)

Requires only the in-repo sanitized summaries (`data/summaries/hybrid_cache/`):

```bash
uv run python papers/2026_hybrid_cache/reproduce_tables.py
uv run python papers/2026_hybrid_cache/reproduce_tables.py --check
```

Outputs in `papers/2026_hybrid_cache/tables/`:
- `t1_preparatory_studies.csv` (Section 2 / Table 1: Studies 1-4 mechanistic localization chain)
- `t2_fidelity_and_forensics.csv` (Section 3 / Table 2: 3-split BF16 split-cache parity & tie forensics)
- `t3_crossed_query_transplants.csv` (Section 4 / Table 3: 4-way word vs row vs bridge vs receiver transplants)
- `t4_kv_head_localization.csv` (Section 5 / Table 4: 16-mask GQA KV-head index ablation & OOD Hop-1 hybrid shift)
- `t5_cross_domain_transfer.csv` (Section 6 / Table 5: Code, Arithmetic, and Prose prefix cache mediation)
- `claims_summary.json` (machine-readable assertion ledger across all `150,656` endpoints)

### Tier 2: Full Offline Bundle Checksum & Parquet Replay (`< 15 s` CPU + `24.2 MiB` archive)

Downloads (if needed) and verifies SHA-256 digests and exact byte sizes across all `8` Paper 3 off-repo bundles (`10,489` files), recounts all `150,656` raw Parquet observation rows, and validates `hidden.safetensors` FP64 readout parity tensors:

```bash
uv run python data/fetch_artifacts.py --paper hybrid
uv run python papers/2026_hybrid_cache/replay_archive.py
```

### Tier 3: Weight-Level GPU / Apple Silicon Metal (MPS) Execution

Validates Paper 3 YAML configs, SHA-256 evidence manifests, and loads unquantized BF16 `Qwen/Qwen3.6-27B` hybrid caches via `jspace.hybrid_cache.load_offloaded_bf16_model`:

```bash
uv run python papers/2026_hybrid_cache/run_gpu.py --dry-run
uv run python papers/2026_hybrid_cache/run_gpu.py --config paper3_closeout_v2.yaml --device mps
```

## Holdout Custody

Paper 3's Locked ID (`16` worlds) and OOD (`24` worlds) panels were generated from a dedicated `256`-bit CSPRNG secret key stored strictly outside the repository, keeping both that private HMAC seed and the founding `E0` reservation (`80` `test_locked` + `120` `test_ood` worlds and private `E0` master seed) completely sealed.
