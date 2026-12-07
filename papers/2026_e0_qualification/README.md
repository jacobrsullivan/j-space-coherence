# Paper 1: Qualifying J++ for Role-Bound Readout and Intervention in Silent Multi-Hop Reasoning

**Release tag:** `v1.0.0-e0-qualification`  
**Manuscript:** [`manuscript/main.pdf`](manuscript/main.pdf) ([LaTeX source](manuscript/main.tex))  
**Claim-to-artifact map:** [`TRACEABILITY.md`](TRACEABILITY.md)

## Three-Tier Reproduction

### Tier 1 — Regenerate All Manuscript Tables & Bootstrap CIs (`< 5 s` CPU, Zero Downloads)
```bash
uv run python papers/2026_e0_qualification/reproduce_tables.py --check
```

### Tier 2 — Full Offline Archive & `HiGHS` LP Gate Replay (`~3 min` CPU + `~435 MB` Archive)
```bash
uv run python data/fetch_artifacts.py --paper e0
uv run python papers/2026_e0_qualification/replay_archive.py
```

### Tier 3 — Weight-Level Forward & Hook Execution (`CUDA` or Apple `MPS`)
```bash
uv run python papers/2026_e0_qualification/run_gpu.py --dry-run
```
