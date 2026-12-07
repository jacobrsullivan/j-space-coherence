"""Tier 2 offline archive replay for Paper 1: verifies 9 run bundles and reconstructs Gate G0 & LP bounds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from jspace.e0_io import (
    parse_lp_diagnostic_rows,
    parse_prompt_prediction_rows,
    parse_slot_rows,
    parse_swap_rows,
)
from jspace.evaluate import (
    build_e0_lp_diagnostic_records,
    evaluate_p1_gate_g0,
    reselect_all_dev_fit_winners_from_oof_records,
)
from jspace.paths import REPO_ROOT, data_root
from jspace.tasks import load_serialized_catalog

PAPER1_RUN_IDS = (
    "p0_20261129_a40_repro",
    "p0_20261129_a40_telemetry",
    "p0_20261129_l40s_repro_v2",
    "p0_20261129_l40s_telemetry_v2",
    "p1_20261201_e0_r2_a40",
    "p15_20261201_screen_9b_a40",
    "p15_20261201_screen_27b_a100",
    "p16_20261202_e0_27b_2shot_a100",
    "p16_20261202_e0_27b_2shot_a100_offline_completed",
)


def verify_bundle_checksums(runs_dir: Path, manifests_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for run_id in PAPER1_RUN_IDS:
        mf = json.loads((manifests_dir / f"{run_id}.json").read_bytes())
        for name, meta in mf["artifacts"].items():
            fp = runs_dir / run_id / name
            if not fp.is_file():
                raise FileNotFoundError(
                    f"Missing archive file {fp}. Run `python data/fetch_artifacts.py --paper e0` first."
                )
            with fp.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if fp.stat().st_size != meta["size_bytes"] or digest != meta["sha256"]:
                raise ValueError(f"Checksum or size mismatch for {fp}")
        counts[run_id] = len(mf["artifacts"])
    return counts


def replay_gate_g0(runs_dir: Path) -> dict[str, object]:
    here = Path(__file__).resolve().parent
    manifests_dir = REPO_ROOT / "data/manifests"
    counts = verify_bundle_checksums(runs_dir, manifests_dir)

    summary = json.loads(
        (REPO_ROOT / "data/summaries/p16_e0_27b_20261202/p1_e0_gate_g0_summary.json").read_bytes()
    )
    cfg = yaml.safe_load((here / "configs/p16_e0_qwen36_27b_2shot.yaml").read_bytes())
    prior = yaml.safe_load((here / "configs/p1_e0_qwen35_9b_v2.yaml").read_bytes())
    thresholds = cfg["gate_g0_thresholds"]
    assert len(thresholds) == 21 and thresholds == prior["gate_g0_thresholds"]

    cat_path = REPO_ROOT / cfg["catalog"]["catalog_file"]
    catalog = load_serialized_catalog(cat_path)

    cpu_dir = runs_dir / summary["completed_run_id"]
    fit_slots = parse_slot_rows(
        (cpu_dir / "e0_dev_fit_oof_readouts.parquet").read_bytes(),
        artifact_name="e0_dev_fit_oof_readouts.parquet",
    )
    eval_slots = parse_slot_rows(
        (cpu_dir / "e0_dev_eval_slot_readouts.parquet").read_bytes(),
        artifact_name="e0_dev_eval_slot_readouts.parquet",
    )
    winners = reselect_all_dev_fit_winners_from_oof_records(
        fit_slots, min_coverage=thresholds["min_marginal_coverage"]
    )
    eps = winners["tv_epsilons_by_decoder"]
    lp_rows = build_e0_lp_diagnostic_records(
        catalog, eval_slots, tv_epsilons_by_decoder_suite_slot=eps
    )
    archived_lp = parse_lp_diagnostic_rows(
        (cpu_dir / "e0_dev_eval_lp_diagnostics.parquet").read_bytes()
    )
    if len(lp_rows) != len(archived_lp):
        raise ValueError(f"LP row count mismatch: {len(lp_rows)} != {len(archived_lp)}")

    gate = evaluate_p1_gate_g0(
        sham_observations=json.loads((cpu_dir / "p1_g0_c1_sham_observations.json").read_bytes()),
        catalog=catalog,
        prompt_predictions=parse_prompt_prediction_rows(
            (cpu_dir / "e0_dev_eval_prompt_predictions.parquet").read_bytes()
        ),
        slot_records=eval_slots,
        swap_records=parse_swap_rows((cpu_dir / "e0_dev_eval_swap_trials.parquet").read_bytes()),
        lp_diagnostic_records=lp_rows,
        tv_epsilons_by_decoder_suite_slot=eps,
        thresholds=thresholds,
    )
    if json.dumps(gate, sort_keys=True) != json.dumps(summary["gate_g0_evaluation"], sort_keys=True):
        raise ValueError("Recomputed Gate G0 evaluation disagrees with archived summary")
    return {
        "verified_bundles": counts,
        "thresholds_checked": len(thresholds),
        "matched_precedence_row": gate["matched_precedence_row"],
        "suite_sets": gate["suite_sets"],
        "lp_rows_recomputed": len(lp_rows),
        "gate_g0_exact_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=None, help="Override <JSPACE_DATA_DIR>/runs")
    args = parser.parse_args()
    runs_dir = args.runs if args.runs is not None else (data_root() / "runs")
    result = replay_gate_g0(runs_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
