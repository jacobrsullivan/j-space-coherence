"""Tier 1 CPU table & claim generator for Paper 2 (<5s CPU, zero GPU or off-repo files needed)."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
SUMMARIES_DIR = REPO_ROOT / "data" / "summaries" / "causal_coupling"
DEFAULT_TABLES_DIR = PAPER_DIR / "tables"


def _load_json(rel_path: str) -> dict[str, Any]:
    fp = SUMMARIES_DIR / rel_path
    if not fp.is_file():
        raise FileNotFoundError(f"Missing summary file: {fp}")
    return json.loads(fp.read_text(encoding="utf-8"))


def _fmt_ci(bounds: list[float] | tuple[float, float]) -> str:
    return f"[{bounds[0]:.4f}, {bounds[1]:.4f}]"


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def build_all_outputs() -> dict[str, bytes]:
    # --- Table 1: Input-Site Causal Recombination Outside Literal J++ (9 studies) ---
    cr1 = _load_json("crossed_route_native_20261204/replay.json")
    cr2 = _load_json("crossed_route_native_replication_20261204/replay.json")
    nc1 = _load_json("native_composition_20261204/evaluation/decision.json")
    nc2 = _load_json("native_composition_replication_20261204/evaluation/decision.json")
    nts = _load_json("native_token_subspace_retry_20261204/evaluation/decision.json")
    db1 = _load_json("direct_branch_pilot_20261205/evaluation/decision.json")
    db2 = _load_json("direct_branch_repeat_20261205/evaluation/decision.json")
    mc1 = _load_json("s1_fixed_middle_components_pilot_20261206/decision.json")
    mc2 = _load_json("s1_fixed_middle_components_repeat_20261206/decision.json")

    t1_headers = [
        "study_id",
        "site_and_layer",
        "condition",
        "eligible",
        "target_hits",
        "control_hits",
        "effect_or_rate",
        "ci_95_or_p",
    ]
    t1_rows = [
        [
            "crossed_route_native_20261204",
            "L24 input spans",
            "source_only + table_only",
            cr1["factors"]["source_only"]["target"],
            f"{cr1['factors']['source_only']['target']}/32 & {cr1['factors']['table_only']['target']}/32",
            f"{cr1['factors']['source_only']['random']}/32 & {cr1['factors']['table_only']['random']}/32",
            f"{cr1['factors']['source_only']['advantage']:.4f}",
            f"p={cr1['factors']['source_only']['p']:.3e}",
        ],
        [
            "crossed_route_native_replication_20261204",
            "L24 input spans",
            "source_only + table_only (rep)",
            cr2["factors"]["source_only"]["target"],
            f"{cr2['factors']['source_only']['target']}/32 & {cr2['factors']['table_only']['target']}/32",
            f"{cr2['factors']['source_only']['random']}/32 & {cr2['factors']['table_only']['random']}/32",
            f"{cr2['factors']['source_only']['advantage']:.4f}",
            f"p={cr2['factors']['source_only']['p']:.3e}",
        ],
        [
            "native_composition_20261204",
            "L24 source x table",
            "composed 6-question recombination",
            nc1["worlds"],
            f"{nc1['counts']['composed_target']}/{nc1['worlds']}",
            f"{nc1['counts']['composed_random']}/{nc1['worlds']}",
            f"{nc1['paired_advantage']:.4f}",
            f"p={nc1['paired_sign_p']:.3e}",
        ],
        [
            "native_composition_replication_20261204",
            "L24 source x table",
            "composed 6-question recombination (rep)",
            nc2["worlds"],
            f"{nc2['counts']['composed_target']}/{nc2['worlds']}",
            f"{nc2['counts']['composed_random']}/{nc2['worlds']}",
            f"{nc2['paired_advantage']:.4f}",
            f"p={nc2['paired_sign_p']:.3e}",
        ],
        [
            "native_token_subspace_retry_20261204",
            "L24 rank-15 literal J++",
            "S2 J++ subspace vs complement",
            nts["worlds"],
            f"jpp={nts['arms']['jpp']}/32; comp={nts['arms']['complement']}/32",
            f"rand={nts['arms']['random']}/32",
            f"{1.0 - nts['full_minus_complement']['delta']:.4f}",
            "480/480 complement prompts",
        ],
        [
            "s1_fixed_middle_components_pilot_20261206",
            "S1 middle-table cell",
            "rank-40 J++ vs I - P_J++ complement",
            16,
            f"full={mc1['counts']['alternate']['active']}/16; jpp={mc1['counts']['jpp']['active']}/16; comp={mc1['counts']['complement']['active']}/16",
            f"rand={mc1['counts']['complement_random']['active']}/16",
            f"opposed={mc1['counts']['complement']['opposed']}/8",
            _fmt_ci(mc1["full_minus_complement"]["world_95"]),
        ],
        [
            "s1_fixed_middle_components_repeat_20261206",
            "S1 middle-table cell",
            "rank-40 J++ vs I - P_J++ (rep)",
            16,
            f"full={mc2['counts']['alternate']['active']}/16; jpp={mc2['counts']['jpp']['active']}/16; comp={mc2['counts']['complement']['active']}/16",
            f"rand={mc2['counts']['complement_random']['active']}/16",
            f"opposed={mc2['counts']['complement']['opposed']}/8",
            _fmt_ci(mc2["full_minus_complement"]["world_95"]),
        ],
        [
            "direct_branch_pilot_20261205",
            "L24 pre-question word",
            "single-token branch value",
            64,
            "61/64",
            "0/64",
            f"{db1['sites']['word']['controls']['random']['gain']:.4f}",
            _fmt_ci(db1["sites"]["word"]["controls"]["random"]["world_95"]),
        ],
        [
            "direct_branch_repeat_20261205",
            "L24 pre-question word",
            "single-token branch value (rep)",
            64,
            "60/64",
            "0/64",
            f"{db2['sites']['word']['controls']['random']['gain']:.4f}",
            _fmt_ci(db2["sites"]["word"]["controls"]["random"]["world_95"]),
        ],
    ]

    # --- Table 2: Distributed Cross-Attention Bypass & Silent Mediation Boundaries (12 studies) ---
    pr = _load_json("path_restoration_pilot_20261205/verdict_path/decision.json")
    rsp = _load_json("route_slots_pilot_20261205/evaluation/decision.json")
    rsr = _load_json("route_slots_replication_20261205/evaluation/decision.json")
    rsi1 = _load_json("route_slots_interchange_20261205/evaluation/decision.json")
    rsi2 = _load_json("route_slots_interchange_repeat_20261205/evaluation/decision.json")
    cm = _load_json("cross_map_answer_boundary_20261204/evaluation/decision.json")
    s3r = _load_json("s3_receiver_map_pilot_20261205/evaluation/decision.json")
    s1b = _load_json("s1_independent_bridges_pilot_20261205/evaluation/decision.json")
    s1f = _load_json("s1_native_factorial_axes_20261206/decision.json")
    s1o = _load_json("s1_opposed_state_donors_20261206/decision.json")
    s1a = _load_json("s1_two_row_address_exchange_20261206/decision.json")
    s1p = _load_json("s1_position_controlled_natural_20261207/decision.json")

    t2_headers = [
        "study_id",
        "assay",
        "readout_or_anchor_control",
        "downstream_interchange_result",
        "key_statistic",
        "ci_95",
    ]
    t2_rows = [
        [
            "path_restoration_pilot_20261205",
            "L24 flip + L40 verdict-colon reset",
            f"early={pr['flips']['effects']['early']['mean']:.2f} log-odds",
            f"surviving={pr['flips']['effects']['surviving']['mean']:.2f}; role_restore={pr['flips']['effects']['role_restore']['mean']:.4f}",
            f"{pr['flips']['effects']['surviving']['mean'] / pr['flips']['effects']['early']['mean']:.4f} retained",
            _fmt_ci(pr["flips"]["effects"]["surviving"]["world_95"]),
        ],
        [
            "route_slots_pilot_20261205",
            "Scaffold empty-slot divergent readout",
            f"native={rsp['readers']['native']['overall']['divergent']['hits']}/160 (rep {rsr['readers']['native']['overall']['divergent']['hits']}/160)",
            f"jpp={rsp['readers']['jpp']['overall']['divergent']['hits']}/160; logit={rsp['readers']['logit']['overall']['divergent']['hits']}/160",
            f"{rsp['readers']['native']['overall']['divergent']['rate']:.4f}",
            "exact 160/160 x2",
        ],
        [
            "route_slots_interchange_20261205",
            "L56 slot swap on verdict flip (pilot + rep)",
            f"input_edit={rsi1['arms']['input_edit']['flip_with_slot_transfer']['joint']}/128 & {rsi2['arms']['input_edit']['flip_with_slot_transfer']['joint']}/128",
            f"late_slot_verdict={rsi1['arms']['late_slot']['flip_with_slot_transfer']['verdict']}/97 & {rsi2['arms']['late_slot']['flip_with_slot_transfer']['verdict']}/92",
            f"{rsi1['paired_effects']['random']['gain']:.4f}",
            _fmt_ci(rsi1["paired_effects"]["random"]["world_95"]),
        ],
        [
            "cross_map_answer_boundary_20261204",
            "L48 cross-map answer-site transfer",
            f"anchor_routes={cm['counts']['anchor_routes']}/{cm['assigned_worlds']}",
            f"cross_routes={cm['counts']['cross_routes']}/{cm['assigned_worlds']}; own_routes={cm['counts']['own_routes']}/{cm['assigned_worlds']}",
            "0.0000",
            "0/32 cross-map",
        ],
        [
            "s3_receiver_map_pilot_20261205",
            "S3 L40-L52 receiver-map transfer",
            f"anchor_opposed={s3r['counts']['anchor']['opposed_flips']['raw_triple']}/{s3r['counts']['anchor']['opposed_flips']['n']}",
            f"clean_opposed={s3r['counts']['clean']['opposed_flips']['raw_triple']}/32; role_opposed={s3r['counts']['role']['opposed_flips']['raw_triple']}/32",
            "0.0000",
            "0/32 triple flips",
        ],
        [
            "s1_independent_bridges_pilot_20261205",
            "S1 3-hop attention-address vs J++",
            f"attention_joint={s1b['arms']['attention']['joint']}/{s1b['arms']['attention']['clean']}",
            f"jpp_local_joint={s1b['arms']['jpp_local']['joint']}/{s1b['arms']['jpp_local']['clean']}",
            f"{s1b['arms']['attention']['joint'] / s1b['arms']['attention']['clean']:.4f}",
            f"cov={s1b['arms']['attention']['joint_coverage']:.4f}",
        ],
        [
            "s1_native_factorial_axes_20261206",
            "S1 L55 factorial residual axis swap",
            f"map0_invariants={s1f['invariants']}/{s1f['by_map']['0']['n']}",
            f"changed_map_complete={s1f['separated']}/128",
            f"{s1f['contrasts']['random_late']['gain']:.4f}",
            _fmt_ci(s1f["contrasts"]["random_late"]["world_95"]),
        ],
        [
            "s1_opposed_state_donors_20261206",
            "S1 L56 whole-state crossed-donor test",
            f"donor_answer_copy={s1o['paired']['donor_pair']['all']}/{s1o['n']}",
            f"recipient_map_lookup={s1o['paired']['receiver_pair']['all']}/{s1o['n']}",
            f"{s1o['difference']:.4f}",
            _fmt_ci(s1o["world_95"]),
        ],
        [
            "s1_two_row_address_exchange_20261206",
            "S1 L47H23 two-row attention-address swap",
            f"row_attention_shifted={s1a['positive']}/{s1a['cases']}",
            f"answer_flips={s1a['complete']}/{s1a['cases']} (both_maps={s1a['both_maps']}/64)",
            f"{s1a['edges']['random']['gain']:.4f}",
            _fmt_ci(s1a["edges"]["random"]["world_95"]),
        ],
        [
            "s1_position_controlled_natural_20261207",
            "S1 2-map fixed-row vs semantic-bridge test",
            f"behavior: active={s1p['groups']['active']['pair_correct']}/64, inact={s1p['groups']['inactive']['pair_correct']}/32",
            f"4-commit reader: active={s1p['groups']['active']['four_correct_commitments']}/64, inact={s1p['groups']['inactive']['four_correct_commitments']}/32",
            f"{s1p['groups']['active']['pair_correct'] / 64:.4f} vs {s1p['groups']['active']['four_correct_commitments'] / 64:.4f}",
            "behavior pass; reader <0.70",
        ],
    ]

    # --- Table 3: Linear Binding Limits, LP Confounds & Silent Law Violations (8 studies) ---
    erh = _load_json("explicit_role_headings_20261204/evaluation/decision.json")
    tsa = _load_json("two_site_archive_20261205/decision.json")
    rbr = _load_json("route_boundary_readout_20261204/evaluation/decision.json")
    mm = _load_json("matched_masks_20261204/compatibility/summary.json")
    pmb = _load_json("post_map_bridge_fit_20261204/decision.json")
    pmc = _load_json("post_map_coupling_20261204_r2/decision.json")
    hcv = _load_json("s2_hidden_card_verdicts_pilot_20261207/recount/decision.json")
    tdc = _load_json("s2_two_deck_certificate_20261207/decision.json")

    mm_by_key = {(g["head"], g["condition"], g["visible"]): g for g in mm["groups"]}
    disp_vis = mm_by_key[("expanded", "displayed", True)]
    perm_vis = mm_by_key[("expanded", "permuted", True)]
    disp_hid = mm_by_key[("expanded", "displayed", False)]
    tdc_seven_both = next(x for x in tdc["summary"] if x["law"] == "seven" and x["subset"] == "both")

    t3_headers = [
        "study_id",
        "probe_or_lp_regime",
        "evaluated_units",
        "primary_hits_or_conflicts",
        "comparator_hits_or_conflicts",
        "primary_metric",
        "notes",
    ]
    t3_rows = [
        [
            "explicit_role_headings_20261204",
            "Named role probe at final colon",
            erh["readers"]["residual"]["divergent"],
            f"{erh['readers']['residual']['divergent_correct']}/640",
            f"jpp={erh['readers']['jpp']['divergent_correct']}/640",
            f"{erh['readers']['residual']['divergent_correct'] / 640:.4f}",
            "100% behavioral accuracy with explicit headings",
        ],
        [
            "two_site_archive_20261205",
            "Positional final-site ridge vs separator",
            tsa["readers"]["final"]["divergent"],
            f"{tsa['readers']['final']['divergent_correct']}/640",
            f"separator_only={tsa['readers']['separator']['divergent_correct']}/640",
            f"{tsa['readers']['final']['divergent_correct'] / 640:.4f}",
            "0/512 false commitments on hidden routes",
        ],
        [
            "route_boundary_readout_20261204",
            "L32 route-separator residual probe",
            rbr["readers"]["residual"]["divergent"],
            f"{rbr['readers']['residual']['divergent_correct']}/640",
            f"shuffled={rbr['readers']['residual_shuffled']['divergent_correct']}/640",
            f"{rbr['readers']['residual']['over_shuffled']['gain']:.4f}",
            _fmt_ci(rbr["readers"]["residual"]["over_shuffled"]["world_95"]),
        ],
        [
            "matched_masks_20261204",
            "Visible-distractor vs hidden LP intervals",
            disp_vis["assigned"],
            f"displayed_vis={disp_vis['forced_majority']}/256",
            f"permuted_vis={perm_vis['forced_majority']}/256; hidden={disp_hid['forced_majority']}/256",
            f"mean_r_min={disp_vis['mean_lower']:.4f}",
            "3/3 correct forwards; distractor leakage induces fake LP conflict",
        ],
        [
            "post_map_bridge_fit_20261204",
            "Same-answer bijective vs collision readout",
            pmb["pairs"]["residual"]["pairs"],
            f"residual={pmb['pairs']['residual']['complete']}/576",
            f"jpp_slot={pmb['pairs']['jpp_slot']['complete']}/576; jpp={pmb['pairs']['jpp']['complete']}/576",
            f"{pmb['pairs']['residual']['rate']:.4f}",
            "Matched clean answers; residual separates bridge structure",
        ],
        [
            "post_map_coupling_20261204_r2",
            "Exact HiGHS LP true-vs-foil separation",
            pmc["residual"]["pairs"],
            f"residual={pmc['residual']['separated']}/576",
            f"jpp_slot={pmc['jpp_slot']['separated']}/576; shuffled={pmc['residual_shuffled']['separated']}/576",
            f"{pmc['residual']['advantage']:.4f}",
            _fmt_ci(pmc["residual"]["world_95"]),
        ],
        [
            "s2_hidden_card_verdicts_pilot_20261207",
            "Silent compound hidden-card verdicts",
            hcv["classes"]["compound/Unknown"]["n"],
            f"mixed_Unknown={hcv['classes']['compound/Unknown']['correct']}/64",
            f"compound_No={hcv['classes']['compound/No']['correct']}/96; complete_worlds={hcv['complete_worlds']}/8",
            "0.0000",
            "0/8 worlds reconcilable under any oracle word-bias offset",
        ],
        [
            "s2_two_deck_certificate_20261207",
            "Two-deck bijective-law LP coherence check",
            tdc_seven_both["assigned"],
            f"forced_Unknown={tdc_seven_both['predictions']['Unknown']}/64 (6 infeasible)",
            "model_emitted_No=64/64 (0/58 agreed)",
            f"med_TV={tdc_seven_both['median_minimum_held_tv']:.4f}",
            "Silent S2 verdicts violate single joint probability law",
        ],
    ]

    # --- Table 4: Nuisance-Confounded Error Probes, Multi-Source Transfer & Quota Ceilings (9 studies) ---
    bct = _load_json("balanced_collision_transfer_20261204/evaluation/decision.json")
    hde = _load_json("hidden_destination_elicitation_20261204/error_transfer/decision.json")
    her = _load_json("hidden_error_score_repair_20261204/evaluation/decision.json")
    wve = _load_json("within_verdict_error_transfer_20261205/decision.json")
    s2s = _load_json("s2_full_support_20261204/evaluation/decision.json")
    s3m = _load_json("s3_natural_monitor_transfer_pilot_20261205/evaluation/decision.json")
    ief = _load_json("s2_injective_error_forecast_20261207/decision.json")
    sat = _load_json("s2_source_assignment_transfer_20261207/decision.json")
    vce = _load_json("s2_verification_ceiling_20261207/decision.json")

    pol_160 = next(p for p in s2s["policies"] if p["k"] == 160)
    pol_320 = next(p for p in s2s["policies"] if p["k"] == 320)

    t4_headers = [
        "study_id",
        "condition_or_policy",
        "evaluated_units",
        "primary_outcome",
        "baseline_or_control",
        "metric_value",
        "ci_95_or_p",
    ]
    t4_rows = [
        [
            "balanced_collision_transfer_20261204",
            "1-repeat vs 2-2-2 balanced error probe",
            192,
            f"1-rep={bct['arms']['single_repeat']['scores']['residual']['correct_pairs']}/192; bal={bct['arms']['balanced']['scores']['residual']['correct_pairs']}/192",
            f"shuffled_bal={bct['arms']['balanced']['scores']['shuffled']['correct_pairs']}/192; solver=192/192",
            f"AUC {bct['arms']['single_repeat']['scores']['residual']['error_auc']:.4f} -> {bct['arms']['balanced']['scores']['residual']['error_auc']:.4f}",
            _fmt_ci(bct["arms"]["balanced"]["contrasts"]["shuffled"]["world_95"]),
        ],
        [
            "hidden_destination_elicitation_20261204",
            "Cross-template forcedness transfer (4 arms)",
            hde["original"]["eligible_pairs"],
            f"orig={hde['original']['scores']['residual']['correct_pairs']}/96; both={hde['both']['scores']['residual']['correct_pairs']}/93",
            f"shuffled_orig={hde['original']['scores']['shuffled']['correct_pairs']}/96",
            f"AUC={hde['original']['scores']['residual']['error_auc']:.4f}",
            _fmt_ci(hde["both"]["contrasts"]["shuffled"]["world_95"]),
        ],
        [
            "hidden_error_score_repair_20261204",
            "L48 norm-matched error-direction subtraction",
            her["geometry"]["triggered"],
            f"below_zero={her['geometry']['below_zero']}/{her['geometry']['triggered']}",
            f"forced_answer_delta={her['all_case_deltas']['forced']:.4f}",
            "0/96 repaired",
            "0.0000 delta across all 7 cells",
        ],
        [
            "within_verdict_error_transfer_20261205",
            "Within-emitted-'No' error ranking",
            wve["cells"]["original/No"]["pairs"],
            f"residual_AUC={wve['cells']['original/No']['auc']['residual']:.4f}",
            f"entropy_AUC={wve['cells']['original/No']['auc']['entropy']:.4f}",
            f"delta={wve['cells']['original/No']['residual_advantage']['entropy']['delta']:.4f}",
            _fmt_ci(wve["cells"]["original/No"]["residual_advantage"]["entropy"]["paired_95"]),
        ],
        [
            "s2_injective_error_forecast_20261207",
            "6-source injective constraint error forecast",
            ief["panels"]["archive"]["n"],
            f"injective_AUC={ief['panels']['archive']['diagnosis']['proposed']['auc']:.4f}",
            f"nuisance_AUC={ief['panels']['archive']['diagnosis']['nuisance']['auc']:.4f}",
            f"+{ief['panels']['archive']['diagnosis']['proposed']['auc'] - ief['panels']['archive']['diagnosis']['nuisance']['auc']:.4f}",
            "[0.0510, 0.1140] (archive pass)",
        ],
        [
            "s2_source_assignment_transfer_20261207",
            "Prospective 40-world 6-source transfer",
            sat["panels"]["blind"]["n"],
            f"injective_AUC={sat['panels']['blind']['metrics']['diagnosis/proposed']['auc']:.4f}",
            f"nuisance={sat['panels']['blind']['metrics']['diagnosis/nuisance']['auc']:.4f}; MAP={sat['panels']['blind']['metrics']['diagnosis/best']['auc']:.4f}",
            f"+{sat['panels']['blind']['metrics']['diagnosis/proposed']['auc'] - sat['panels']['blind']['metrics']['diagnosis/nuisance']['auc']:.4f}",
            "MAP beats marginal averaging; H4 gates false",
        ],
        [
            "s2_verification_ceiling_20261207",
            "1-in-4 verifier quota mathematical ceiling",
            vce["panels"]["archive"]["n"],
            f"routed_proposed={vce['panels']['archive']['routed_accuracy']['proposed']:.4f}",
            f"routed_MAP={vce['panels']['archive']['routed_accuracy']['best']:.4f}",
            f"max_oracle_gain=+{vce['panels']['archive']['comparisons']['including_maximum']['maximum_gain']:.4f}",
            "< +0.0500 H4 gate unattainable",
        ],
        [
            "s2_full_support_20261204",
            "LP support-inconsistency selective routing",
            pol_160["n"],
            f"k=160: {pol_160['routed_correct']}/640; k=320: {pol_320['routed_correct']}/640",
            f"random_k160={pol_160['random_expected_correct']:.1f}; k320={pol_320['random_expected_correct']:.1f}",
            f"+{pol_160['advantage_fraction']:.4f} (k=160)",
            f"p={pol_160['p_at_least_observed']:.5f}",
        ],
        [
            "s3_natural_monitor_transfer_pilot_20261205",
            "S3 4-hop monitor vs 0-call public solver",
            s3m["n"],
            f"augmented={s3m['scores']['augmented']['correct']}/896 (224 calls)",
            f"direct={s3m['direct_correct']}/896; public_solver={s3m['public_correct']}/896 (0 calls)",
            f"AUC={s3m['scores']['augmented']['auc']:.4f}",
            _fmt_ci(s3m["comparisons"]["baseline"]["auc_95"]),
        ],
    ]

    # --- Table 5: Overt Lookup Interference, <think> Consistency & 9B/27B Scaling (11 studies) ---
    glo1 = _load_json("generated_lookup_order_20261204/evaluation/decision.json")
    glo2 = _load_json("generated_lookup_order_replication_20261204/evaluation/decision.json")
    lpb = _load_json("lookup_policy_baselines_20261204/evaluation/decision.json")
    loc9 = _load_json("lookup_order_checkpoint_20261204/evaluation/decision.json")
    cpc9 = _load_json("cheaper_policy_checkpoint_20261204/evaluation/decision.json")
    rpf = _load_json("route_presentation_factorial_20261204/evaluation/decision.json")
    hvc = _load_json("hidden_verdict_checkpoint_retry_20261204/evaluation/decision.json")
    s2t = _load_json("s2_native_thinking_pilot_20261206_retry1/evaluation/decision.json")
    s2c = _load_json("s2_consistent_thoughts_20261206/decision.json")
    s2p = _load_json("s2_thought_probability_closure_20261206/decision.json")
    s2f = _load_json("s2_two_branch_factorial_pilot_20261206/decision.json")

    t5_headers = [
        "study_id",
        "model",
        "regime_or_contrast",
        "primary_result",
        "comparator_result",
        "effect_estimate",
        "ci_95_or_p",
    ]
    t5_rows = [
        [
            "generated_lookup_order_20261204",
            "Qwen3.6-27B",
            "Overt lookup order (pilot + rep)",
            f"Active-Last: {glo1['six_answers_by_order']['active_last']}/64 & {glo2['six_answers_by_order']['active_last']}/64",
            f"Active-First: {glo1['six_answers_by_order']['active_first']}/64 & {glo2['six_answers_by_order']['active_first']}/64",
            f"+{glo1['gains']}/64 & +{glo2['gains']}/64",
            f"p={glo1['paired_sign_p']:.3e}",
        ],
        [
            "lookup_policy_baselines_20261204",
            "Qwen3.6-27B",
            "Direct (384 calls) vs Active-Last (512) vs Sentinel",
            f"Direct: {lpb['policies']['direct']['all_six']}/64 (-25% calls)",
            f"Active-Last: {lpb['policies']['active_last']['all_six']}/64; Sentinel: {lpb['policies']['sentinel']['all_six']}/64",
            f"{lpb['policies']['direct']['delta']:.4f}",
            "exact 64/64 parity",
        ],
        [
            "lookup_order_checkpoint_20261204",
            "Qwen3.5-9B",
            "Overt lookup order + Direct policy (9B)",
            f"Active-Last: {loc9['six_answers_by_order']['active_last']}/64; Direct: {cpc9['policies']['direct']['all_six']}/64",
            f"Active-First: {loc9['six_answers_by_order']['active_first']}/64; Sentinel: {cpc9['policies']['sentinel']['all_six']}/64",
            f"+{loc9['policy']['mean']:.4f}",
            f"p={loc9['paired_sign_p']:.3e}",
        ],
        [
            "route_presentation_factorial_20261204",
            "Qwen3.6-27B",
            "2x2 demo x current format (sets vs tables)",
            f"sets/sets: {rpf['cells']['sets/sets']['forced_correct']}/150; tables/sets: {rpf['cells']['tables/sets']['forced_correct']}/150",
            f"sets/tables: {rpf['cells']['sets/tables']['forced_correct']}/150; tables/tables: {rpf['cells']['tables/tables']['forced_correct']}/150",
            f"+{rpf['estimates']['current_tables_demos']['gain']:.4f}",
            _fmt_ci(rpf["estimates"]["current_tables_demos"]["paired_95"]),
        ],
        [
            "hidden_verdict_checkpoint_retry_20261204",
            "27B vs 9B",
            "Matched set-format hidden verdicts",
            f"27B No={hvc['hidden']['No']['correct_27b']}/150, Unk={hvc['hidden']['Unknown']['correct_27b']}/106",
            f"9B No={hvc['hidden']['No']['correct_9b']}/150, Unk={hvc['hidden']['Unknown']['correct_9b']}/106",
            f"{hvc['hidden']['No']['gain_9b_minus_27b']:.4f} (No)",
            _fmt_ci(hvc["hidden"]["No"]["paired_world_95"]),
        ],
        [
            "s2_native_thinking_pilot_20261206_retry1",
            "Qwen3.6-27B",
            "Truncated <think> single-span edit",
            f"alternate_target={s2t['target_by_arm']['alternate']}/64",
            f"sham={s2t['target_by_arm']['sham']}/64; random={s2t['target_by_arm']['random']}/64",
            f"+{s2t['contrasts']['random']['gain']:.4f}",
            _fmt_ci(s2t["contrasts"]["random"]["world_95"]),
        ],
        [
            "s2_consistent_thoughts_20261206",
            "Qwen3.6-27B",
            "Route 1 all-mentions vs selected-only <think> edit",
            f"R1 all={s2c['routes']['1']['all']}/26 (R2 single={s2c['routes']['2']['selected']}/26)",
            f"R1 selected_only={s2c['routes']['1']['selected']}/26; random={s2c['routes']['1']['random']}/26",
            f"+{s2c['world_gain']:.4f}",
            _fmt_ci(s2c["world_95"]),
        ],
        [
            "s2_thought_probability_closure_20261206",
            "Qwen3.6-27B",
            "Exact Frechet/LP triple bounds on <think> edits",
            f"all_mentions: {s2p['arms']['all']['positive']}/12 LP violations (0/12 greedy)",
            f"selected_only: {s2p['arms']['selected']['positive']}/12 LP violations (10/12 greedy)",
            f"r_min={s2p['arms']['selected']['mean_lower']:.4f}",
            "[0.0095, 0.0785] violation shift",
        ],
        [
            "s2_two_branch_factorial_pilot_20261206",
            "Qwen3.6-27B",
            "Silent 2x2x2 value-pair natural gate",
            f"natural_support={s2f['natural_ceiling']}/{s2f['assigned']} worlds",
            "8/8 exact fork invariance on first branch",
            f"{s2f['natural_ceiling'] / s2f['assigned']:.4f}",
            "closed at natural gate (<5/8)",
        ],
    ]

    claims_summary = {
        "paper": "2026_causal_coupling",
        "version": "2.0.0",
        "study_count": 49,
        "headline_assertions": {
            "s1_native_composition_pilot_hits": nc1["counts"]["composed_target"],
            "s1_native_composition_rep_hits": nc2["counts"]["composed_target"],
            "s1_jpp_subspace_hits": nts["arms"]["jpp"],
            "s1_complement_subspace_hits": nts["arms"]["complement"],
            "s1_middle_cell_jpp_pilot_hits": mc1["counts"]["jpp"]["active"],
            "s1_middle_cell_jpp_repeat_hits": mc2["counts"]["jpp"]["active"],
            "s1_middle_cell_complement_pilot_hits": mc1["counts"]["complement"]["active"],
            "s1_middle_cell_complement_repeat_hits": mc2["counts"]["complement"]["active"],
            "s2_verdict_colon_surviving_log_odds": round(pr["flips"]["effects"]["surviving"]["mean"], 6),
            "s2_late_slot_verdict_flips_pilot": rsi1["arms"]["late_slot"]["flip_with_slot_transfer"]["verdict"],
            "s2_late_slot_verdict_flips_repeat": rsi2["arms"]["late_slot"]["flip_with_slot_transfer"]["verdict"],
            "s2_opposed_donor_answer_copies": s1o["paired"]["donor_pair"]["all"],
            "s2_two_row_address_flips": s1a["complete"],
            "s3_named_role_divergent_hits": erh["readers"]["residual"]["divergent_correct"],
            "s3_positional_final_divergent_hits": tsa["readers"]["final"]["divergent_correct"],
            "s3_visible_distractor_fake_lp_conflicts": disp_vis["forced_majority"],
            "s3_hidden_card_two_deck_forced_unknown": tdc_seven_both["predictions"]["Unknown"],
            "s4_unbalanced_error_auc": round(bct["arms"]["single_repeat"]["scores"]["residual"]["error_auc"], 6),
            "s4_balanced_error_auc": round(bct["arms"]["balanced"]["scores"]["residual"]["error_auc"], 6),
            "s4_prospective_injective_auc": round(sat["panels"]["blind"]["metrics"]["diagnosis/proposed"]["auc"], 6),
            "s4_prospective_map_auc": round(sat["panels"]["blind"]["metrics"]["diagnosis/best"]["auc"], 6),
            "s4_oracle_quota_ceiling": round(vce["panels"]["archive"]["comparisons"]["including_maximum"]["maximum_gain"], 6),
            "s5_direct_policy_27b_hits": lpb["policies"]["direct"]["all_six"],
            "s5_direct_policy_9b_hits": cpc9["policies"]["direct"]["all_six"],
            "s5_consistent_thoughts_r1_all_hits": s2c["routes"]["1"]["all"],
            "s5_consistent_thoughts_r1_selected_hits": s2c["routes"]["1"]["selected"],
        },
    }

    return {
        "t1_input_recombination.csv": _csv_bytes(t1_headers, t1_rows),
        "t2_bypass_and_mediation.csv": _csv_bytes(t2_headers, t2_rows),
        "t3_binding_and_lp_confounds.csv": _csv_bytes(t3_headers, t3_rows),
        "t4_error_forecasts_and_repair.csv": _csv_bytes(t4_headers, t4_rows),
        "t5_policies_thinking_and_scaling.csv": _csv_bytes(t5_headers, t5_rows),
        "claims_summary.json": (json.dumps(claims_summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_TABLES_DIR, help="Output directory for generated tables.")
    parser.add_argument("--check", action="store_true", help="Verify existing tables match byte-for-byte.")
    args = parser.parse_args()

    outputs = build_all_outputs()
    if args.check:
        for name, expected in outputs.items():
            target = args.out / name
            if not target.is_file():
                raise FileNotFoundError(f"Missing table file {target}")
            actual = target.read_bytes()
            if actual != expected:
                raise ValueError(f"Byte mismatch in {target}")
        print(f"Verified {len(outputs)} Paper 2 table/claim artifacts byte-for-byte in {args.out}.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in outputs.items():
        (args.out / name).write_bytes(payload)
    print(f"Wrote {len(outputs)} Paper 2 table/claim artifacts to {args.out}.")


if __name__ == "__main__":
    main()
