"""Tier 1 table & claim reproduction for Paper 3 (hybrid-cache & query-output mediation)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from jspace.paths import REPO_ROOT

PAPER_DIR = Path(__file__).resolve().parent
TABLES_DIR = PAPER_DIR / "tables"
SUM_DIR = REPO_ROOT / "data" / "summaries" / "hybrid_cache"


def _read_csv(fp: Path) -> list[dict[str, str]]:
    with fp.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(fp: Path) -> dict:
    return json.loads(fp.read_text(encoding="utf-8"))


def _fmt_pct(val: float | str) -> str:
    return f"{100.0 * float(val):.1f}"


def _fmt_ci(low: float | str, high: float | str) -> str:
    return f"[{100.0 * float(low):.1f}, {100.0 * float(high):.1f}]"


def build_table1() -> list[dict[str, str]]:
    s1_arms = {
        (r["stratum"], r["donor_kind"], r["mode"]): r
        for r in _read_csv(SUM_DIR / "s1_hybrid_cache_mediation_20261208" / "arm_summary.csv")
    }
    s1_syn = _read_json(SUM_DIR / "s1_hybrid_cache_mediation_20261208" / "paired_recurrent_synergy.json")
    s2_arms = {
        (r["active"], r["donor"], r["mask"]): r
        for r in _read_csv(SUM_DIR / "s1_attention_bands_20261209" / "arms.csv")
    }
    s3_arms = {
        (r["stage"], r["donor"], r["mask"], r["window"], r["active"]): r
        for r in _read_csv(SUM_DIR / "s1_suffix_transfer_20261210" / "arms.csv")
    }
    s4_groups = {
        (r["active"], r["kind"], r["subset"]): r
        for r in _read_csv(SUM_DIR / "s1_crossed_query_maps_20261210" / "groups.csv")
    }

    return [
        {
            "study": "s1_hybrid_cache_mediation",
            "observations": "3456",
            "contrast": "16-KV attention_only vs 48-block linear_only",
            "hop1_result": f"{s1_arms['active', 'first', 'attention_only']['alternate_bridge']}/64 vs {s1_arms['active', 'first', 'linear_only']['alternate_bridge']}/64",
            "hop2_result": f"{s1_arms['active', 'middle', 'attention_only']['alternate_bridge']}/64 vs {s1_arms['active', 'middle', 'linear_only']['alternate_bridge']}/64",
            "clean_or_paired_detail": (
                f"Hop 1 whole={s1_arms['active', 'first', 'whole']['alternate_bridge']}/64 "
                f"(+8 paired rescues; {s1_syn['first']['linear_only_pairs_changed_vs_self']}/64 linear perturbations); "
                f"Hop 2 clean {s1_arms['active', 'middle', 'attention_only']['both_clean_alternate']}/{s1_arms['active', 'middle', 'attention_only']['both_clean_n']}"
            ),
        },
        {
            "study": "s1_attention_bands",
            "observations": "5120",
            "contrast": "Early 4 KV (3..15) vs Mid+Late 12 KV (19..63) vs All 16 KV",
            "hop1_result": f"E={s2_arms['True', 'first', 'E']['alternate']}/64; ML={s2_arms['True', 'first', 'ML']['alternate']}/64; EML={s2_arms['True', 'first', 'EML']['alternate']}/64",
            "hop2_result": f"E={s2_arms['True', 'middle', 'E']['alternate']}/64; ML={s2_arms['True', 'middle', 'ML']['alternate']}/64; EML={s2_arms['True', 'middle', 'EML']['alternate']}/64",
            "clean_or_paired_detail": (
                f"Single-band M={s2_arms['True', 'first', 'M']['alternate']}/64 (H1), {s2_arms['True', 'middle', 'M']['alternate']}/64 (H2); "
                f"L={s2_arms['True', 'first', 'L']['alternate']}/64 (H1), {s2_arms['True', 'middle', 'L']['alternate']}/64 (H2)"
            ),
        },
        {
            "study": "s1_suffix_transfer",
            "observations": "10432",
            "contrast": "12-block ML suffix o_proj: 18-tok query vs 48-tok table window",
            "hop1_result": f"query={s3_arms['output', 'first', 'ML', 'query', 'True']['alternate']}/64 vs table={s3_arms['output', 'first', 'ML', 'table', 'True']['alternate']}/64",
            "hop2_result": f"query={s3_arms['output', 'middle', 'ML', 'query', 'True']['alternate']}/64 vs table={s3_arms['output', 'middle', 'ML', 'table', 'True']['alternate']}/64",
            "clean_or_paired_detail": (
                f"Query clean: {s3_arms['output', 'first', 'ML', 'query', 'True']['clean_transfer']}/{s3_arms['output', 'first', 'ML', 'query', 'True']['both_clean']} (H1), "
                f"{s3_arms['output', 'middle', 'ML', 'query', 'True']['clean_transfer']}/{s3_arms['output', 'middle', 'ML', 'query', 'True']['both_clean']} (H2)"
            ),
        },
        {
            "study": "s1_crossed_query_maps",
            "observations": "1728",
            "contrast": "Crossed maps (56 distinct pairs): bridge reuse vs donor-map oracle",
            "hop1_result": f"reuse={s4_groups['True', 'first', 'distinct']['reuse']}/56 vs donor_map={s4_groups['True', 'first', 'distinct']['copy']}/56",
            "hop2_result": f"reuse={s4_groups['True', 'middle', 'distinct']['reuse']}/56 vs donor_map={s4_groups['True', 'middle', 'distinct']['copy']}/56",
            "clean_or_paired_detail": (
                f"Clean donor_map: {s4_groups['True', 'first', 'distinct_clean']['copy']}/{s4_groups['True', 'first', 'distinct_clean']['n']} (H1), "
                f"{s4_groups['True', 'middle', 'distinct_clean']['copy']}/{s4_groups['True', 'middle', 'distinct_clean']['n']} (H2); "
                f"actual donor copied: {s4_groups['True', 'first', 'distinct']['observed_copy']}/56 & {s4_groups['True', 'middle', 'distinct']['observed_copy']}/56"
            ),
        },
    ]


def build_table2() -> list[dict[str, str]]:
    rows = []
    tot_rows = tot_sp_m = tot_sp_t = tot_se_m = tot_se_t = tot_dr_m = tot_dr_t = 0
    tot_prompts = tot_failed = tot_worlds = tot_aff_worlds = 0

    split_meta = [
        ("development", 40, 3),
        ("locked", 16, 1),
        ("ood", 24, 3),
    ]
    for split, worlds, aff_worlds in split_meta:
        fid = _read_json(SUM_DIR / f"paper3_closeout_v2_{split}" / "fidelity.json")
        cen = _read_json(SUM_DIR / f"paper3_closeout_v2_{split}" / "fidelity_census.json")
        sp_m, sp_t = int(fid["split_match"]), int(fid["split_total"])
        se_m, se_t = int(fid["self_match"]), int(fid["self_total"])
        dr_m, dr_t = int(fid["donor_replay_match"]), int(fid["donor_replay_total"])
        discrepant_prompts = sp_t - sp_m
        failed_checks = (sp_t - sp_m) + (se_t - se_m) + (dr_t - dr_m)
        assert int(cen["affected_reference_prompts"]) == discrepant_prompts

        tot_rows += int(fid["rows"])
        tot_sp_m += sp_m
        tot_sp_t += sp_t
        tot_se_m += se_m
        tot_se_t += se_t
        tot_dr_m += dr_m
        tot_dr_t += dr_t
        tot_prompts += discrepant_prompts
        tot_failed += failed_checks
        tot_worlds += worlds
        tot_aff_worlds += aff_worlds

        rows.append(
            {
                "split": split,
                "worlds": str(worlds),
                "endpoints": str(fid["rows"]),
                "split_eq_full": f"{sp_m}/{sp_t} ({100.0 * sp_m / sp_t:.3f}%)",
                "self_eq_full": f"{se_m}/{se_t} ({100.0 * se_m / se_t:.3f}%)",
                "whole_eq_donor": f"{dr_m}/{dr_t} ({100.0 * dr_m / dr_t:.3f}%)",
                "discrepant_prompts": str(discrepant_prompts),
                "failed_checks": str(failed_checks),
                "affected_worlds": f"{aff_worlds}/{worlds}",
                "registered_gate": "unqualified (diagnostic + sensitivity bounds)",
            }
        )

    rows.append(
        {
            "split": "combined",
            "worlds": str(tot_worlds),
            "endpoints": str(tot_rows),
            "split_eq_full": f"{tot_sp_m}/{tot_sp_t} ({100.0 * tot_sp_m / tot_sp_t:.3f}%)",
            "self_eq_full": f"{tot_se_m}/{tot_se_t} ({100.0 * tot_se_m / tot_se_t:.3f}%)",
            "whole_eq_donor": f"{tot_dr_m}/{tot_dr_t} ({100.0 * tot_dr_m / tot_dr_t:.3f}%)",
            "discrepant_prompts": str(tot_prompts),
            "failed_checks": str(tot_failed),
            "affected_worlds": f"{tot_aff_worlds}/{tot_worlds}",
            "registered_gate": "9/6720 prompts (8 exact BF16 ties + 1 0.125-logit 1-ULP flip)",
        }
    )
    return rows


def _index_split_data() -> tuple[dict, dict, dict, dict]:
    ce = {
        (r["split"], r["claim"], r["domain"], r["hop"], r["population"]): r
        for r in _read_csv(SUM_DIR / "paper3_closeout_v2" / "claim_evidence.csv")
    }
    est = {}
    sens = {}
    err = {}
    for split in ("development", "locked", "ood"):
        for r in _read_csv(SUM_DIR / f"paper3_closeout_v2_{split}" / "estimates.csv"):
            est[split, r["domain"], r["hop"], r["name"], r["pop"]] = r
        for r in _read_csv(SUM_DIR / f"paper3_diagnostic_{split}" / "sensitivity.csv"):
            sens[split, r["domain"], r["hop"], r["contrast"]] = r
        for r in _read_csv(SUM_DIR / f"paper3_closeout_v2_{split}" / "donor_error_transfer.csv"):
            err[split, r["hop"], r["population"], r["direction"], r["donor_status"]] = r
    return ce, est, sens, err


def build_table3(ce: dict, est: dict, sens: dict, err: dict) -> list[dict[str, str]]:
    rows = []
    for split in ("development", "locked", "ood"):
        for hop in ("first", "middle"):
            w_all = ce[split, "query_word", "table", hop, "all"]
            w_cln = ce[split, "query_word", "table", hop, "clean"]
            r_all = ce[split, "query_row", "table", hop, "all"]
            b_all = ce[split, "query_bridge", "table", hop, "all"]
            v_all = ce[split, "query_receiver", "table", hop, "all"]
            rmw_est = est[split, "table", hop, "distinct_row_minus_word", "all"]
            rmw_cln = est[split, "table", hop, "distinct_row_minus_word", "clean"]
            rmw_sen = sens[split, "table", hop, "distinct_row_minus_word"]
            de = err[split, hop, "distinct", "both", "donor_error"]

            wmr_val = -float(rmw_est["estimate"])
            wmr_low = -float(rmw_est["high"])
            wmr_high = -float(rmw_est["low"])
            cln_val = -float(rmw_cln["estimate"])
            sen_low = -float(rmw_sen["sensitivity_high"])
            sen_high = -float(rmw_sen["sensitivity_low"])

            rows.append(
                {
                    "split": split,
                    "hop": hop,
                    "distinct_pairs": f"{w_all['pairs']} ({w_cln['pairs']})",
                    "donor_word_pct": _fmt_pct(w_all["estimate"]),
                    "physical_row_pct": _fmt_pct(r_all["estimate"]),
                    "bridge_reuse_pct": _fmt_pct(b_all["estimate"]),
                    "receiver_pct": _fmt_pct(v_all["estimate"]),
                    "word_minus_row_pp": f"{_fmt_pct(wmr_val)} {_fmt_ci(wmr_low, wmr_high)}",
                    "clean_word_minus_row_pp": _fmt_pct(cln_val),
                    "sensitivity_bounds_pp": _fmt_ci(sen_low, sen_high),
                    "donor_error_copy": f"{de['actual_donor_matches']}/{de['assigned_cells']}",
                }
            )
    return rows


def build_table4(ce: dict, est: dict, sens: dict) -> list[dict[str, str]]:
    rows = []
    for hop in ("middle", "first"):
        for split in ("development", "locked", "ood"):
            ame = ce[split, f"kv_{hop}_all_minus_empty", "table", hop, "all"]
            d0 = ce[split, f"kv_{hop}_drop_0", "table", hop, "all"]
            d1 = ce[split, f"kv_{hop}_drop_1", "table", hop, "all"]
            d2 = ce[split, f"kv_{hop}_drop_2", "table", hop, "all"]
            d2_cln = ce[split, f"kv_{hop}_drop_2", "table", hop, "clean"]
            d3 = ce[split, f"kv_{hop}_drop_3", "table", hop, "all"]
            d2_sen = sens[split, "table", hop, "drop_2"]

            attn16 = est[split, "table", hop, "attention_only", "all"]["estimate"]
            lin48 = est[split, "table", hop, "linear_only", "all"]["estimate"]
            whole = est[split, "table", hop, "whole", "all"]["estimate"]

            rows.append(
                {
                    "hop": hop,
                    "split": split,
                    "pairs": ame["pairs"],
                    "all4_minus_empty_pp": f"{_fmt_pct(ame['estimate'])} {_fmt_ci(ame['low'], ame['high'])}",
                    "drop_head0_pp": _fmt_pct(d0["estimate"]),
                    "drop_head1_pp": _fmt_pct(d1["estimate"]),
                    "drop_head2_pp": f"{_fmt_pct(d2['estimate'])} {_fmt_ci(d2['low'], d2['high'])}",
                    "drop_head3_pp": _fmt_pct(d3["estimate"]),
                    "clean_drop_head2_pp": _fmt_pct(d2_cln["estimate"]),
                    "drop_head2_bounds_pp": _fmt_ci(d2_sen["sensitivity_low"], d2_sen["sensitivity_high"]),
                    "prefix_attn16_lin48_whole_pct": f"{_fmt_pct(attn16)} / {_fmt_pct(lin48)} / {_fmt_pct(whole)}",
                }
            )
    return rows


def build_table5(ce: dict, est: dict, sens: dict) -> list[dict[str, str]]:
    rows = []
    for domain in ("code", "math", "prose"):
        for split in ("development", "locked", "ood"):
            amr = ce[split, f"domain_{domain}", domain, "both", "all"]
            amr_cln = ce[split, f"domain_{domain}", domain, "both", "clean"]
            amr_spec = est[split, domain, "both", "attention_minus_recurrent_specific", "all"]
            amr_sen = sens[split, domain, "both", "attention_minus_recurrent"]

            attn_f = float(est[split, domain, "first", "attention_only", "all"]["estimate"])
            attn_m = float(est[split, domain, "middle", "attention_only", "all"]["estimate"])
            lin_f = float(est[split, domain, "first", "linear_only", "all"]["estimate"])
            lin_m = float(est[split, domain, "middle", "linear_only", "all"]["estimate"])
            attn_both = 0.5 * (attn_f + attn_m)
            lin_both = 0.5 * (lin_f + lin_m)

            rows.append(
                {
                    "domain": domain,
                    "split": split,
                    "pairs_clean_worlds": f"{amr['pairs']} ({amr_cln['contributing_worlds']}/{amr_cln['assigned_worlds']}w)",
                    "attention_only_pct": _fmt_pct(attn_both),
                    "recurrent_only_pct": _fmt_pct(lin_both),
                    "attn_minus_rec_pp": f"{_fmt_pct(amr['estimate'])} {_fmt_ci(amr['low'], amr['high'])}",
                    "specificity_pp": _fmt_pct(amr_spec["estimate"]),
                    "clean_attn_minus_rec_pp": _fmt_pct(amr_cln["estimate"]),
                    "sensitivity_bounds_pp": _fmt_ci(amr_sen["sensitivity_low"], amr_sen["sensitivity_high"]),
                }
            )
    return rows


def _serialize_csv(rows: list[dict[str, str]]) -> str:
    from io import StringIO

    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def generate_all() -> dict[str, str]:
    ce, est, sens, err = _index_split_data()
    t1 = build_table1()
    t2 = build_table2()
    t3 = build_table3(ce, est, sens, err)
    t4 = build_table4(ce, est, sens)
    t5 = build_table5(ce, est, sens)

    claims_summary = {
        "bundle_observation_counts": {
            "paper3_closeout_v2_development": 64960,
            "paper3_closeout_v2_locked": 25984,
            "paper3_closeout_v2_ood": 38976,
            "s1_attention_bands_20261209": 5120,
            "s1_crossed_query_maps_20261210": 1728,
            "s1_hybrid_cache_mediation_20261208": 3456,
            "s1_suffix_transfer_20261210": 10432,
        },
        "closeout_observations": 129920,
        "closeout_prompts": 6720,
        "closeout_split_discrepant_prompts": 9,
        "closeout_worlds": {"development": 40, "locked": 16, "ood": 24, "total": 80},
        "headline_contrasts": {
            "code_attn_minus_rec_pp": {"development": 100.0, "locked": 100.0, "ood": 100.0},
            "kv_head2_middle_drop_pp": {"development": 95.0, "locked": 90.6, "ood": 60.4},
            "math_attn_minus_rec_pp": {"development": 100.0, "locked": 100.0, "ood": 100.0},
            "ood_hop1_hybrid_shift_pct": {"attention_only": 37.5, "linear_only": 16.7, "table_12block": 4.2, "whole": 72.9},
            "prose_attn_minus_rec_pp": {"development": 98.1, "locked": 98.4, "ood": 77.1},
            "query_word_minus_row_hop1_pp": {"development": 96.6, "locked": 91.9, "ood": 74.4},
            "query_word_minus_row_hop2_pp": {"development": 96.5, "locked": 91.9, "ood": 77.5},
        },
        "preparatory_observations": 20736,
        "registered_confirmatory_verdict": "unqualified_exact_bf16_split_parity",
        "total_campaign_observations": 150656,
    }

    return {
        "t1_preparatory_studies.csv": _serialize_csv(t1),
        "t2_fidelity_and_forensics.csv": _serialize_csv(t2),
        "t3_crossed_query_transplants.csv": _serialize_csv(t3),
        "t4_kv_head_localization.csv": _serialize_csv(t4),
        "t5_cross_domain_transfer.csv": _serialize_csv(t5),
        "claims_summary.json": json.dumps(claims_summary, indent=2, sort_keys=True) + "\n",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed tables match freshly generated outputs byte-for-byte.",
    )
    args = parser.parse_args()

    outputs = generate_all()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if args.check:
        mismatches = []
        for name, expected in sorted(outputs.items()):
            fp = TABLES_DIR / name
            if not fp.is_file() or fp.read_text(encoding="utf-8") != expected:
                mismatches.append(name)
        if mismatches:
            raise SystemExit(f"Table check failed for: {', '.join(mismatches)}")
        print(f"Verified {len(outputs)} Paper 3 tables byte-for-byte in {TABLES_DIR}")
        return

    for name, content in sorted(outputs.items()):
        (TABLES_DIR / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(outputs)} Paper 3 tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
