# j-space-coherence

Public codebase, serialized development catalogs, and three-tier reproduction packages for mechanistic interpretability, Jacobian workspace lenses (`J++`), exact linear-programming (LP) compatibility bounds, and causal interchange in multi-hop language model reasoning.

**Author:** Jacob Sullivan — Independent Researcher (`jacobrsullivan@gmail.com`)

---

## Papers & Release Tags

| Paper | Directory | Release Tag | Manuscript | Scope |
|---|---|---|---|---|
| **Paper 1 (`E0` Qualification)** | [`papers/2026_e0_qualification/`](papers/2026_e0_qualification/) | `v1.0.0-e0-qualification` | [`main.pdf`](papers/2026_e0_qualification/manuscript/main.pdf) | *Qualifying J++ for role-bound readout and intervention in silent multi-hop reasoning* (`P0`–`P1.6`, `Qwen3.5-9B` & `Qwen3.6-27B`, Gate `G0`, `0/95` final-position causal boundary). |
| **Paper 2 (Causal Coupling & Confounds)** | [`papers/2026_causal_coupling/`](papers/2026_causal_coupling/) | `v2.0.0-causal-coupling` | [`main.pdf`](papers/2026_causal_coupling/manuscript/main.pdf) | *Input-Site Causal Recombination, Distributed Cross-Attention Bypass, and Probe Confounds in Multi-Hop Language Model Reasoning* (49 preregistered causal, readout, LP, `<think>`, and scaling assays). |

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
# Verify lint, unit tests, LP solvers, and public release hygiene gates
uv run ruff check src tests papers data
uv run pytest -q -m "not integration"

# Regenerate & byte-verify Paper 1 and Paper 2 tables
uv run python papers/2026_e0_qualification/reproduce_tables.py --check
uv run python papers/2026_causal_coupling/reproduce_tables.py --check
```

### 3. Tier 2 — Full Offline Archive Replay (`~3 min` CPU + SHA-256 Verified Bundles)

Off-repo Parquet, NPZ, and derivative archives (`52` SHA-256 manifests across `data/manifests/`, `~1.41 GB` total) are downloaded and verified into `$JSPACE_DATA_DIR` (defaults to `./data`):

```bash
export JSPACE_DATA_DIR=/path/to/jspace-artifacts

# Paper 1 (10 bundles: 9 P0-P1.6 runs + CPU LP diagnostic replay)
uv run python data/fetch_artifacts.py --paper e0
uv run python papers/2026_e0_qualification/replay_archive.py

# Paper 2 (42 bundles)
uv run python data/fetch_artifacts.py --paper coupling
uv run python papers/2026_causal_coupling/replay_archive.py
```

### 4. Tier 3 — Weight-Level GPU / Apple Silicon MPS Execution

```bash
# Validate catalogs, demo worlds, and pinned model/lens SHA-256 digests without loading weights
uv run python papers/2026_e0_qualification/run_gpu.py --dry-run
uv run python papers/2026_causal_coupling/run_gpu.py --dry-run
```

---

## Repository Layout

- [`src/jspace/`](src/jspace/) — Core Python package (`tasks`, `readouts`, `interventions`, `constraints` HiGHS LP solver, `evaluate`, `crossed_route`, `post_map_bridge`, `paths`, `e0_io`, `provenance`).
- [`vendor/jpp_lens/`](vendor/jpp_lens/) — Pinned upstream `J++` lens submodule (`d7efc0de372e20589e899188c0cfe8434acc63ec`).
- [`papers/2026_e0_qualification/`](papers/2026_e0_qualification/) — Paper 1 manuscript, configs, tables, traceability ledger, and Tier 1–3 entrypoints.
- [`papers/2026_causal_coupling/`](papers/2026_causal_coupling/) — Paper 2 manuscript, configs, tables, traceability ledger, and Tier 1–3 entrypoints.
- [`data/`](data/) — Redacted development catalogs (`200` `dev_fit`/`dev_eval` worlds), compact Tier 1 summaries, `52` SHA-256 bundle manifests, and [`fetch_artifacts.py`](data/fetch_artifacts.py).
- [`tests/`](tests/) — Fast unit test suite (`< 10 s`) including [`test_public_release_hygiene.py`](tests/unit/test_public_release_hygiene.py) enforcing zero leaks of reserved confirmatory splits or private seeds.

---

## Holdout Custody & Licensing

To preserve strict confirmatory validity for ongoing Phase 2 research, the `80` `test_locked` and `120` `test_ood` `E0` worlds and the private catalog master seed are withheld from this public repository. All public analyses use the serialized `200`-world development splits (`dev_fit` and `dev_eval`) or seed-disjoint development panels.

- **Source code:** Apache License 2.0 ([`LICENSE`](LICENSE))
- **Manuscripts, derived tables, and catalogs:** Creative Commons Attribution 4.0 International ([`LICENSE-DATA`](LICENSE-DATA))
- **Citation metadata:** [`CITATION.cff`](CITATION.cff)
