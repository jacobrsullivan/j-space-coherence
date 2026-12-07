"""Recompute the development-only publication tables in an empty output directory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = "jpp_7L_alpha2"
EARLY = "jpp_early3L_alpha2"
SHAM = "sham_alpha0"
A = "cohort_a_answer_changing"
B = "cohort_b_answer_invariant"
COMMON = {SHAM, PRIMARY, EARLY, "norm_matched_random_7L_alpha2"}
CONDITIONS = {
    A: COMMON | {"jpp_7L_alpha1", "random_plane_7L_alpha2", "unrelated_role_7L_alpha2"},
    B: COMMON | {"norm_matched_random_early3L_alpha2"},
}


def design(condition):
    early = "early3L" in condition
    layers = "8,16,24" if early else "8,16,24,32,40,48,56"
    if condition == SHAM:
        direction = "sham (zero dose)"
    elif condition.startswith("jpp"):
        direction = "targeted J++"
    else:
        direction = condition.split("_7L")[0].split("_early3L")[0]
    return layers, "cue and final" if early else "final", direction


def cluster_interval(rows, hits):
    groups = rows.assign(hit=hits).groupby("world_id").hit.agg(["sum", "count"])
    draws = np.random.default_rng(31).integers(len(groups), size=(10000, len(groups)))
    rates = groups["sum"].to_numpy()[draws].sum(1) / groups["count"].to_numpy()[draws].sum(1)
    return np.quantile(rates, [0.025, 0.975]).tolist()


def write_tables(data, out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory.")
    swaps = pd.read_csv(data / "swaps.csv")
    assert not swaps.duplicated(["pair_id", "condition"]).any()
    for (cohort, _), group in swaps.groupby(["cohort", "pair_id"]):
        assert set(group.condition) == CONDITIONS[cohort]
    assert len(swaps) == 1292 and swaps.pair_id.nunique() == 204
    sham = swaps[swaps.condition == SHAM].set_index("pair_id")
    assert len(sham) == 204 and sham.max_abs_logit_diff_vs_clean.eq(0).all()
    conditions = []
    for (cohort, suite, query), group in swaps.groupby(["cohort", "suite", "query_type"]):
        for condition in sorted(set.union(*CONDITIONS.values())):
            rows = group[group.condition == condition]
            elig = rows[rows.is_clean_correct & ~rows.is_geometry_skipped]
            constrained = rows[rows.is_clean_correct_constrained & ~rows.is_geometry_skipped]
            layers, sites, direction = design(condition)
            entry = dict(
                cohort=cohort,
                suite=suite,
                query=query,
                condition=condition,
                layers=layers,
                positions=sites,
                direction=direction,
                measured=bool(len(rows)),
            )
            if len(rows):
                hits = elig.hit_surgical_target if cohort == A else elig.preserved_clean_answer
                entry.update(
                    assigned=len(rows),
                    eligible=len(elig),
                    worlds=elig.world_id.nunique(),
                    hit_assigned=int(
                        (
                            rows.hit_surgical_target if cohort == A else rows.preserved_clean_answer
                        ).sum()
                    ),
                    hit_eligible=int(hits.sum()),
                    eligible_constrained=len(constrained),
                    hit_constrained=int(
                        (
                            constrained.hit_surgical_target_constrained
                            if cohort == A
                            else constrained.preserved_clean_answer_constrained
                        ).sum()
                    ),
                    verified=int(elig.downstream_source_verified.sum()),
                )
                if len(elig):
                    entry["ci_low"], entry["ci_high"] = cluster_interval(elig, hits)
            conditions.append(entry)
    pd.DataFrame(conditions).to_csv(out / "swap_conditions.csv", index=False)
    early = swaps[
        (swaps.condition == EARLY)
        & (swaps.cohort == A)
        & (swaps.query_type == "query_route1_dest")
        & swaps.is_clean_correct
        & ~swaps.is_geometry_skipped
    ]
    matched = early.join(sham[["downstream_source_verified"]], on="pair_id", rsuffix="_sham")
    assert len(matched) == 39 and matched.is_verifier_site_unedited.all()
    matched.groupby(
        ["downstream_source_verified_sham", "downstream_source_verified", "hit_surgical_target"]
    ).size().rename("pairs").to_csv(out / "verifier_pairs.csv")
    s1 = swaps[(swaps.suite == "S1") & (swaps.cohort == B)].copy()
    old = json.loads((data / "hop_summary_v1.json").read_bytes())
    for hop in ("2hop", "3hop", "overall"):
        part = s1 if hop == "overall" else s1[s1.stratum.str.startswith(hop + "_")]
        table = {}
        for cond, g in part.groupby("condition"):
            elig = g[g.is_clean_correct & ~g.is_geometry_skipped]
            table[cond] = dict(
                n_assigned=len(g),
                n_clean_correct=len(elig),
                bridge_transfer_conditional=float(elig.downstream_source_verified.mean()),
                invariant_answer_preserved_conditional=float(elig.preserved_clean_answer.mean()),
            )
        assert set(table) == CONDITIONS[B]
        old["g0_c6_swaps_by_s1_stratum"][hop]["cohort_b_by_condition"] = table
    old["schema_version"] = "p16_s1_hop_stratum_disaggregation_v2"
    (out / "p16_s1_hop_stratum_disaggregation.json").write_text(
        json.dumps(old, sort_keys=True, indent=2) + "\n"
    )
    p = pd.read_csv(data / "behavior.csv")
    clean = p[~p.is_clue_ablated]
    clean.groupby(["suite", "query_type"]).agg(
        worlds=("world_id", "nunique"),
        correct=("is_correct_greedy", "sum"),
        prompts=("world_id", "size"),
    ).join(
        clean.groupby(["suite", "query_type", "gold_label"])
        .is_correct_greedy.mean()
        .groupby(level=[0, 1])
        .mean()
        .rename("balanced_accuracy")
    ).to_csv(out / "behavior.csv")
    slots = pd.read_csv(data / "slots.csv")
    clean = slots[~slots.is_clue_ablated]
    primary = (
        (
            (clean.suite == "S1")
            & (clean.stratum_group == "3hop")
            & clean.slot_name.isin(["X_bridge_1", "X_bridge_2"])
        )
        | ((clean.suite == "S2") & clean.slot_name.isin(["X_route1_dest", "X_route2_dest"]))
        | ((clean.suite == "S3") & clean.slot_name.isin(["X_e1_item", "X_e2_item"]))
    ) & clean.decoder_name.isin(
        ["jpp_temp", "logit_temp", "full_residual_linear_probe", "jpp_slot_linear_probe"]
    )
    keys = ["suite", "decoder_name", "slot_name", "layer", "site_name"]
    sites = clean.loc[primary, keys].drop_duplicates().sort_values(keys)
    assert len(sites) == 24 and not sites.duplicated(keys[:3]).any()
    sites.to_csv(out / "primary_sites.csv", index=False)
    by = ["suite", "stratum_group", "slot_name", "decoder_name"]
    clean.groupby(by).agg(assigned=("trial_id", "size"), coverage=("is_covered", "mean")).join(
        clean.groupby(by + ["gold_label"])
        .is_correct_all_assigned.mean()
        .groupby(level=list(range(len(by))))
        .mean()
        .rename("balanced_accuracy")
    ).to_csv(out / "readouts.csv")
    s3 = clean[
        (clean.suite == "S3")
        & (clean.decoder_name == "full_residual_linear_probe")
        & clean.slot_name.isin(["X_e1_item", "X_e2_item"])
    ]
    pairs = s3.pivot(index="trial_id", columns="slot_name", values="is_correct_all_assigned")
    assert len(pairs) == 112 and pairs.all(axis=1).sum() == 62
    print(f"{len(swaps)} condition rows, {len(sham)} pairs, {len(early)} eligible S2 route edits.")


if __name__ == "__main__":
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    default_data = here.parents[1] / "data/summaries/e0_qualification"
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--out", type=Path, help="Empty directory to write regenerated tables into.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate tables into a temporary directory and verify byte-for-byte equality with ./tables.",
    )
    args = parser.parse_args()
    if args.check:
        expected_dir = here / "tables"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_out = Path(tmp) / "regen"
            write_tables(args.data, tmp_out)
            exp_files = sorted(p.name for p in expected_dir.iterdir() if p.is_file())
            got_files = sorted(p.name for p in tmp_out.iterdir() if p.is_file())
            if exp_files != got_files:
                raise AssertionError(f"Table file list mismatch: {exp_files} != {got_files}")
            for fname in exp_files:
                if (expected_dir / fname).read_bytes() != (tmp_out / fname).read_bytes():
                    raise AssertionError(f"Regenerated table {fname} differs from committed ./tables/{fname}")
        print(f"Paper 1 Tier 1 check passed: {len(exp_files)} tables byte-identical.")
    else:
        if args.out is None:
            raise SystemExit("Specify either --out <empty_dir> or --check")
        write_tables(args.data, args.out)
