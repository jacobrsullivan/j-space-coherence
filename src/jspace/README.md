# Core Library (`src/jspace/`)

Reusable Python package implementing synthetic multi-hop worlds, workspace lens readouts,
exact `HiGHS` linear-programming compatibility bounds, and matched causal interventions.

## Module Inventory

| Module | Responsibility |
|---|---|
| `paths.py` | Resolves `JSPACE_DATA_DIR` (defaults to `<repo>/data`) and `runs_root()`. |
| `schemas.py` | Typed dataclasses, PyArrow schemas, `PartitionAccessError`, and `RunManifest`. |
| `provenance.py` | Model/tokenizer/lens revision & SHA-256 verification, `sha256sums.txt`, and bundle contracts. |
| `model_adapter.py` | Pinned Hugging Face model & selective `lens.pt` loading (`bfloat16`, `sdpa`) and `PrefillOnlyInterventionHooks`. |
| `readouts.py` | Single-token BPE verification, batched lens/logit projection, and `4`-fold OOF `(T, tau)` calibration. |
| `interventions.py` | `CoordinateInterchange`, `NormMatchedRandomIntervention`, `UpstreamScaledClampSwap`, and `SubspaceProjectorIntervention`. |
| `evaluate.py` | `17`-class (`K+1`) world-grouped probe CV, whole-world bootstrap CIs, world-paired permutation tests, and `Gate G0` evaluation. |
| `abstention.py` | Unresolved probability mass slack intervals for partial-coverage marginals. |
| `constraints.py` | Premise satisfiability oracle, closed-form Fréchet equality bounds, and `HiGHS` pairwise/global Valid-Support LPs. |
| `agreement.py` | Closed-form sharp three-marginal closure bounds (`left`, `right`, `Yes`/`No`). |
| `support_coupling.py` | Sparse `HiGHS` transport bounds for two set-valued routes (`4` endpoints + `3`-status verdict). |
| `partial_support.py` | Sharp incompatibility bounds from observed first words and public candidate set sizes. |
| `path_coupling.py` | Sharp maximum mass on disjoint legal paths under partial marginal floors. |
| `s3_coupling.py` | Five-marginal `HiGHS` coupling intervals across two items, two zones, and binary agreement. |
| `tasks.py` | Deterministic `S1`/`S2`/`S3` world generators, serialized `dev`-only catalog I/O, and shortcut audits. |
| `p0_scoring.py` | Phase `P0` `C1`–`C6` reproduction and hardware telemetry scorers. |
| `p15_screen.py` | Behavioral `0`-shot / `2`-shot wrapper screening across `dev_fit`. |
| `bridge_controls.py` | Downstream-verified early intervention controls (`sham`, `targeted`, `matched_random`, `unrelated`) for `S1` and `S2`. |
| `crossed_route.py` | Crossed upstream lookup & three-map downstream disambiguation panels (`unchanged`, `donor_source`, `donor_bridge`, `copied_answer`). |
| `crossed_bridge.py` | Seven-endpoint × six-question pre-answer bridge readout and active-row masking panels. |
| `post_map_bridge.py` | `3×3×3` bijective and `2-to-1` collision counterfactual panels holding downstream answers fixed. |
| `redundant_route.py` | Four-arrangement (`diagonal`, `off_diagonal`, `one_diagonal`, `one_off_diagonal`) two-branch identification panels. |
