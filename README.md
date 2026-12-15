# j-space-coherence

Public codebase, serialized development catalogs, and three-tier reproduction packages for mechanistic interpretability, Jacobian workspace lenses (`J++`), exact linear-programming (LP) compatibility bounds, and hybrid recurrent-attention (`GatedDeltaNet` + `GQA` softmax `KV`) causal mediation in multi-hop language model reasoning.

**Author:** Jacob Sullivan — Independent Researcher (`jacobrsullivan@gmail.com`)

---

## Papers & Release Tags

| Paper | Directory | Release Tag | Manuscript | Scope |
|---|---|---|---|---|
| **Paper 1 (`E0` Qualification)** | [`papers/2026_e0_qualification/`](papers/2026_e0_qualification/) | `v1.0.0-e0-qualification` | [`main.pdf`](papers/2026_e0_qualification/manuscript/main.pdf) | *Qualifying J++ for role-bound readout and intervention in silent multi-hop reasoning* (`P0`–`P1.6`, `Qwen3.5-9B` & `Qwen3.6-27B`, Gate `G0`, `0/95` final-position causal boundary). |
| **Paper 2 (Causal Coupling & Confounds)** | [`papers/2026_causal_coupling/`](papers/2026_causal_coupling/) | `v2.0.0-causal-coupling` | [`main.pdf`](papers/2026_causal_coupling/manuscript/main.pdf) | *Input-Site Causal Recombination, Distributed Cross-Attention Bypass, and Probe Confounds in Multi-Hop Language Model Reasoning* (49 preregistered causal, readout, LP, `<think>`, and scaling assays). |
| **Paper 3 (Hybrid-Cache & Query Mediation)** | [`papers/2026_hybrid_cache/`](papers/2026_hybrid_cache/) | `v3.0.0-hybrid-cache` | [`main.pdf`](papers/2026_hybrid_cache/manuscript/main.pdf) | *Sparse Softmax-KV Bottlenecks, Query-Time Lexical Resolution, and BF16 Split-Cache Fidelity Boundaries in Hybrid Recurrent-Attention Multi-Hop Reasoning* (`150,656` BF16 predictions across Studies 1–4 and an `80`-world, `4`-domain 3-split closeout). |

---

## Quickstart & Three-Tier Reproduction

### 1. Environment Setup

```bash
git clone --recurse-submodules https://github.com/jacobrsullivan/j-space-coherence.git
cd j-space-coherence
uv sync --extra cpu --extra dev
```

### 2. Tier 1 — Regenerate All Manuscript Tables & CIs (`< 10 s` CPU, Zero Downloads)

All compact summary JSON/CSV artifacts and serialized development catalogs (`data/catalogs/e0_dev_catalog.json.gz`, `data/catalogs/wave3_demos_2w.json`) are included directly in this repository:

```bash
# Verify lint, unit tests, LP solvers, hybrid-cache primitives, and public release hygiene gates
uv run ruff check src tests papers data
uv run pytest -q -m "not integration"

# Regenerate & byte-verify Paper 1, Paper 2, and Paper 3 tables
uv run python papers/2026_e0_qualification/reproduce_tables.py --check
uv run python papers/2026_causal_coupling/reproduce_tables.py --check
uv run python papers/2026_hybrid_cache/reproduce_tables.py --check
```

### 3. Tier 2 — Full Offline Archive Replay (`~3 min` CPU + SHA-256 Verified Bundles)

Off-repo Parquet, NPZ, and Safetensors archives (`60` SHA-256 manifests across `data/manifests/`, `~1.43 GB` total) are downloaded and verified into `$JSPACE_DATA_DIR` (defaults to `./data`):

```bash
export JSPACE_DATA_DIR=/path/to/jspace-artifacts

# Paper 1 (10 bundles: 9 P0-P1.6 runs + CPU LP diagnostic replay)
uv run python data/fetch_artifacts.py --paper e0
uv run python papers/2026_e0_qualification/replay_archive.py

# Paper 2 (42 bundles)
uv run python data/fetch_artifacts.py --paper coupling
uv run python papers/2026_causal_coupling/replay_archive.py

# Paper 3 (8 bundles: Studies 1-4, parity hidden states, and 80-world 3-split closeout = 150,656 endpoints)
uv run python data/fetch_artifacts.py --paper hybrid
uv run python papers/2026_hybrid_cache/replay_archive.py
```

### 4. Tier 3 — Weight-Level GPU / Apple Silicon MPS Execution

```bash
# Validate catalogs, demo worlds, and pinned model/lens/evidence SHA-256 digests without loading weights
uv run python papers/2026_e0_qualification/run_gpu.py --dry-run
uv run python papers/2026_causal_coupling/run_gpu.py --dry-run
uv run python papers/2026_hybrid_cache/run_gpu.py --dry-run
```

---

## Repository Layout

- [`src/jspace/`](src/jspace/) — Core Python package (`tasks`, `readouts`, `interventions`, `hybrid_cache`, `s1_cache_panel`, `constraints` HiGHS LP solver, `evaluate`, `crossed_route`, `post_map_bridge`, `paths`, `e0_io`, `provenance`).
- [`vendor/jpp_lens/`](vendor/jpp_lens/) — Pinned upstream `J++` lens submodule (`d7efc0de372e20589e899188c0cfe8434acc63ec`).
- [`papers/2026_e0_qualification/`](papers/2026_e0_qualification/) — Paper 1 manuscript, configs, tables, traceability ledger, and Tier 1–3 entrypoints.
- [`papers/2026_causal_coupling/`](papers/2026_causal_coupling/) — Paper 2 manuscript, configs, tables, traceability ledger, and Tier 1–3 entrypoints.
- [`papers/2026_hybrid_cache/`](papers/2026_hybrid_cache/) — Paper 3 manuscript, configs, tables, traceability ledger, and Tier 1–3 entrypoints.
- [`data/`](data/) — Redacted development catalogs (`200` `dev_fit`/`dev_eval` worlds), compact Tier 1 summaries, `60` SHA-256 bundle manifests, and [`fetch_artifacts.py`](data/fetch_artifacts.py).
- [`tests/`](tests/) — Fast unit test suite (`< 10 s`) including [`test_public_release_hygiene.py`](tests/unit/test_public_release_hygiene.py) enforcing zero leaks of reserved confirmatory splits or private seeds.

---

## Holdout Custody & Licensing

To preserve strict confirmatory validity for ongoing workspace-lens research, the `80` `test_locked` and `120` `test_ood` `E0` worlds, the private `E0` catalog master seed, and the `256`-bit CSPRNG HMAC seed used for Paper 3's closed diagnostic panels are withheld from this public repository.

- **Source code:** Apache License 2.0 ([`LICENSE`](LICENSE))
- **Manuscripts, derived tables, and catalogs:** Creative Commons Attribution 4.0 International ([`LICENSE-DATA`](LICENSE-DATA))
- **Citation metadata:** [`CITATION.cff`](CITATION.cff)
