"""Unit tests for Phase `P1` decoders (`BL-031`), OOF calibration & `PYTHONHASHSEED` invariance (`P5`),
greedy vs. constrained predictions & live per-hook `achieved_l2` norms (`P6`), and the exhaustive
7-row `Gate G0` precedence matrix (`5,832` admissible states + Probes `P2(a1)`–`P2(g)`)."""

from __future__ import annotations

import dataclasses
import itertools
import subprocess
import sys
from typing import Any

import jlens
import numpy as np
import pytest
import torch as t
from transformers import AutoConfig
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
from workspace_lens.tests.tiny_qwen import _tiny_hybrid_config_kwargs

from jspace.evaluate import (
    ALL_PRIMARY_DECODERS,
    AUX_LP_DECODERS,
    AUXILIARY_LP_ROLE_SPECS,
    COHORT_A_CONDITIONS,
    COHORT_B_CONDITIONS,
    PRIMARY_ROLE_PAIRS,
    build_e0_lp_diagnostic_records,
    build_world_shuffled_labels,
    classify_gate_g0_sets,
    compute_role_slot_metrics,
    compute_simultaneous_pair_metrics,
    evaluate_p1_gate_g0,
    expected_lp_diagnostic_keys,
    fit_kplus1_probe_cv,
    holm_bonferroni_adjust,
    make_derangement_indices,
    reselect_all_dev_fit_winners_from_oof_records,
    select_dev_fit_site_winner,
    select_shared_domain_pair_sites,
    summarize_e0_swaps,
)
from jspace.interventions import (
    CoordinateInterchange,
    NormMatchedRandomIntervention,
    measure_interchange_edit_norms,
)
from jspace.model_adapter import PrefillOnlyInterventionHooks
from jspace.readouts import (
    extract_batched_behavioral_predictions,
    fit_zero_param_lens_oof,
    forward_final_position_logits,
    select_youden_coverage_threshold,
)
from jspace.schemas import (
    CandidateDomainSpec,
    E0EvaluatedSlotRecord,
    E0LPDiagnosticRecord,
    E0PromptPredictionRecord,
    E0SwapTrialRecord,
)
from jspace.tasks import VERIFIED_POOLS, WorldCatalog


def _slot_rec(
    trial_id: str,
    world_id: str,
    suite: str,
    qtype: str,
    stratum: str,
    slot_name: str,
    decoder_name: str,
    is_null: bool,
    layer: int,
    site_name: str,
    gold: str,
    logits: tuple[float, ...],
    labels: tuple[str, ...],
    *,
    split: str = "dev_eval",
    variant: str = "clean",
    temp: float = 1.0,
    tau: float = 0.5,
    smass: float = 0.9,
    ablated: bool = False,
) -> E0EvaluatedSlotRecord:
    _sm_cache: dict[tuple[tuple[float, ...], float], tuple[tuple[float, ...], int]] = getattr(_slot_rec, "_sm_cache", {})
    _sm_key = (logits, float(temp))
    if _sm_key not in _sm_cache:
        arr = np.asarray(logits, dtype=np.float64) / float(temp)
        arr = np.exp(arr - np.max(arr))
        p_np = arr / np.sum(arr)
        _sm_cache[_sm_key] = (tuple(p_np.tolist()), int(np.argmax(p_np)))
        _slot_rec._sm_cache = _sm_cache  # type: ignore[attr-defined]
    probs, pred_i = _sm_cache[_sm_key]
    pred = labels[pred_i]
    cov = smass >= tau
    ok_raw = pred == gold
    return E0EvaluatedSlotRecord(
        trial_id=trial_id,
        world_id=world_id,
        suite=suite,
        split=split,
        stratum=stratum,
        query_type=qtype,
        variant=variant,
        is_clue_ablated=ablated,
        slot_name=slot_name,
        decoder_name=decoder_name,
        is_null_decoder=is_null,
        layer=layer,
        site_name=site_name,
        token_position=10,
        gold_label=gold,
        predicted_label=pred,
        is_correct_raw=ok_raw,
        is_covered=cov,
        is_correct_all_assigned=bool(cov and ok_raw),
        semantic_mass_score=smass,
        threshold_tau=tau,
        temperature=temp,
        candidate_labels=labels,
        candidate_logits=logits,
        candidate_probs=probs,
    )


def test_bl031_same_site_argmax_failure_joint_coverage_missing_class_and_kplus1_probe() -> None:
    """`BL-031`: Same-site shared-domain argmax yields `0%` divergent pair accuracy; distinct sites recover
    `100%`; missing covered gold classes get conservative `0.0` recall; `K+1` probe separates `NULL_UNRESOLVED`."""
    dom = VERIFIED_POOLS["landmarks_16"]
    r1_same = [_slot_rec(f"t{i}", f"w{i}", "S2", "query_agreement", "inconsistent", "X_route1_dest", "jpp_temp", False, 12, "pos_final_pre_answer", dom[0], tuple(5.0 if k == 0 else 0.0 for k in range(16)), dom) for i in range(4)]
    r2_same = [_slot_rec(f"t{i}", f"w{i}", "S2", "query_agreement", "inconsistent", "X_route2_dest", "jpp_temp", False, 12, "pos_final_pre_answer", dom[1], tuple(5.0 if k == 0 else 0.0 for k in range(16)), dom) for i in range(4)]
    pm_same = compute_simultaneous_pair_metrics(r1_same, r2_same)
    assert pm_same["n_divergent"] == 4
    assert pm_same["divergent_pair_unconditional_acc"] == 0.0

    r1_cue = [_slot_rec(f"t{i}", f"w{i}", "S2", "query_agreement", "inconsistent", "X_route1_dest", "jpp_temp", False, 12, "pos_route1_cue", dom[0], tuple(5.0 if k == 0 else 0.0 for k in range(16)), dom) for i in range(4)]
    r2_cue = [_slot_rec(f"t{i}", f"w{i}", "S2", "query_agreement", "inconsistent", "X_route2_dest", "jpp_temp", False, 12, "pos_route2_cue", dom[1], tuple(5.0 if k == 1 else 0.0 for k in range(16)), dom) for i in range(4)]
    sel = select_shared_domain_pair_sites(
        {(12, "pos_final_pre_answer"): r1_same, (12, "pos_route1_cue"): r1_cue},
        {(12, "pos_final_pre_answer"): r2_same, (12, "pos_route2_cue"): r2_cue},
        domain_labels=dom,
        site_order=("pos_route1_cue", "pos_route2_cue", "pos_final_pre_answer"),
        require_distinct_for_zero_param=True,
    )
    assert sel["winner_1"] != sel["winner_2"]
    assert sel["selected_pair_metrics"]["divergent_pair_unconditional_acc"] == 1.0

    recs_missing_cls = [
        _slot_rec("a1", "w1", "S1", "query_final", "3hop_bijective", "X_bridge_1", "jpp_temp", False, 8, "pos_final_pre_answer", dom[0], tuple(5.0 if k == 0 else 0.0 for k in range(16)), dom, smass=0.9, tau=0.5),
        _slot_rec("a2", "w2", "S1", "query_final", "3hop_bijective", "X_bridge_1", "jpp_temp", False, 8, "pos_final_pre_answer", dom[1], tuple(5.0 if k == 1 else 0.0 for k in range(16)), dom, smass=0.1, tau=0.5),
    ]
    m_miss = compute_role_slot_metrics(recs_missing_cls, domain_labels=dom)
    assert m_miss["missing_covered_classes_count"] == 1
    assert m_miss["conditional_bal_acc"] == pytest.approx(0.5)

    rng = np.random.default_rng(7)
    dom4 = ("A", "B", "C", "D")
    centers = rng.normal(0, 3.0, size=(5, 12)).astype(np.float32)
    xs, golds, abls, wids = [], [], [], []
    for w_i in range(8):
        for cls_i in range(4):
            xs.append(centers[cls_i] + 0.05 * rng.normal(size=12))
            golds.append(dom4[cls_i])
            abls.append(False)
            wids.append(f"w{w_i}")
        xs.append(centers[4] + 0.05 * rng.normal(size=12))
        golds.append(None)
        abls.append(True)
        wids.append(f"w{w_i}")

    x_arr = np.asarray(xs, dtype=np.float32)
    probe = fit_kplus1_probe_cv(x_arr, golds, abls, wids, dom4, c_grid=(0.1, 1.0), n_splits=4, seed=0)
    c_mask = ~np.asarray(abls)
    tau = select_youden_coverage_threshold(probe.oof_sem_mass_N[c_mask], probe.oof_sem_mass_N[~c_mask])
    assert float(np.mean(probe.oof_sem_mass_N[c_mask] >= tau)) >= 0.95
    assert float(np.mean(probe.oof_sem_mass_N[~c_mask] >= tau)) <= 0.05
    assert holm_bonferroni_adjust([0.04, 0.01, 0.20]) == pytest.approx([0.08, 0.03, 0.20])

    shuf = build_world_shuffled_labels(wids, golds, abls, dom4, seed=5)
    for g_orig, s_lbl, is_ab in zip(golds, shuf, abls, strict=True):
        if is_ab:
            assert s_lbl is None
        else:
            assert s_lbl != g_orig
    assert not any(p == i for i, p in enumerate(make_derangement_indices(16, seed=42)))


def test_p5_four_fold_oof_lens_covered_nll_tiebreak_hashseed_and_paired_balacc(session_v2_catalog: WorldCatalog) -> None:
    """Probe `P5` (`BL-031`, `BL-034`, `BL-035`):
    - `4`-fold `world_id` OOF `(T_fold, tau_fold)` calibration (`fit_zero_param_lens_oof`),
    - `covered_nll_clean` tie-break + Stage 3 winner re-selection from OOF rows alone,
    - `PYTHONHASHSEED=1` vs. `PYTHONHASHSEED=2` subprocess seed invariance,
    - True `withheld_slot_values` on clue-ablated prompts (`0` hash pseudo-labels)."""
    rng = np.random.default_rng(19)
    n_worlds = 8
    logits_list, mass_list, clean_list, gold_list, wid_list = [], [], [], [], []
    for w_i in range(n_worlds):
        for c_i in range(4):
            row = rng.normal(0.0, 0.4, size=16).astype(np.float32)
            row[c_i] += 4.5
            logits_list.append(row)
            mass_list.append(0.88)
            clean_list.append(True)
            gold_list.append(c_i)
            wid_list.append(f"w{w_i}")
        ab_row = rng.normal(0.0, 0.4, size=16).astype(np.float32)
        logits_list.append(ab_row)
        mass_list.append(0.12)
        clean_list.append(False)
        gold_list.append(-1)
        wid_list.append(f"w{w_i}")

    oof = fit_zero_param_lens_oof(
        np.asarray(logits_list),
        np.asarray(mass_list),
        np.asarray(clean_list),
        np.asarray(gold_list),
        wid_list,
        n_splits=4,
    )
    assert oof.oof_probs_NK.shape == (len(logits_list), 16)
    assert float(np.mean(oof.oof_is_covered_N[np.asarray(clean_list)])) == 1.0
    assert float(np.mean(oof.oof_is_covered_N[~np.asarray(clean_list)])) == 0.0
    assert 0.05 <= oof.full_temperature <= 20.0

    # `covered_nll_clean` tie-break: identical `unconditional_bal_acc` (1.0), site B has sharper covered gold prob
    dom = VERIFIED_POOLS["colors_16"]
    sharp_logits = tuple(8.0 if k == 0 else 0.0 for k in range(16))
    flat_logits = tuple(2.0 if k == 0 else 0.0 for k in range(16))
    cand_map = {
        (4, "pos_close_source"): [
            _slot_rec("t1", "w1", "S1", "query_final", "3hop_bijective", "X_bridge_1", "jpp_temp", False, 4, "pos_close_source", dom[0], flat_logits, dom, split="dev_fit")
        ],
        (8, "pos_final_pre_answer"): [
            _slot_rec("t1", "w1", "S1", "query_final", "3hop_bijective", "X_bridge_1", "jpp_temp", False, 8, "pos_final_pre_answer", dom[0], sharp_logits, dom, split="dev_fit")
        ],
    }
    win_ls, win_m = select_dev_fit_site_winner(
        cand_map, domain_labels=dom, site_order=("pos_close_source", "pos_final_pre_answer")
    )
    assert win_ls == (8, "pos_final_pre_answer")
    assert win_m["covered_nll_clean"] < compute_role_slot_metrics(cand_map[(4, "pos_close_source")], domain_labels=dom)["covered_nll_clean"]

    # Stage 3 `reselect_all_dev_fit_winners_from_oof_records` recovers exact winner from flat OOF rows
    flat_oof = [
        *cand_map[(4, "pos_close_source")],
        *cand_map[(8, "pos_final_pre_answer")],
        _slot_rec("t1", "w1", "S1", "query_final", "3hop_bijective", "X_bridge_2", "jpp_temp", False, 4, "pos_close_source", VERIFIED_POOLS["materials_16"][0], sharp_logits, VERIFIED_POOLS["materials_16"], split="dev_fit"),
    ]
    re_out = reselect_all_dev_fit_winners_from_oof_records(flat_oof)
    assert re_out["primary_winners"]["Pair_1_S1_3hop_bridges"]["jpp_temp"]["role_1"] == (8, "pos_final_pre_answer")
    assert re_out["primary_winners"]["Pair_1_S1_3hop_bridges"]["jpp_temp"]["role_2"] == (4, "pos_close_source")

    # `PYTHONHASHSEED=1` vs `PYTHONHASHSEED=2` subprocess invariance
    cmd = [
        sys.executable,
        "-c",
        "from jspace.evaluate import role_derangement_seed, make_derangement_indices; "
        "s = role_derangement_seed(101, 'S2', 'X_route1_dest'); "
        "print(s, make_derangement_indices(16, seed=s))",
    ]
    out_h1 = subprocess.check_output(cmd, env={"PYTHONHASHSEED": "1", "PYTHONPATH": "src"}, text=True).strip()
    out_h2 = subprocess.check_output(cmd, env={"PYTHONHASHSEED": "2", "PYTHONPATH": "src"}, text=True).strip()
    assert out_h1 == out_h2

    # True `withheld_slot_values` present on clue-ablated prompts across all 3 suites
    cat = session_v2_catalog
    ab_prompts = [p for p in cat.prompts if p.is_clue_ablated and p.split == "dev_eval"]
    assert len(ab_prompts) > 0
    for ap in ab_prompts:
        assert len(ap.withheld_slot_values) >= 2
        for k_slot, s_val in ap.slot_values.items():
            if s_val is None:
                assert k_slot in ap.withheld_slot_values
                assert ap.withheld_slot_values[k_slot] in VERIFIED_POOLS[ap.slot_pools[k_slot]]


def test_p6_greedy_out_of_domain_unedited_verifier_and_live_hook_norms() -> None:
    """Probe `P6` (`BL-033`):
    - Out-of-domain greedy top-1 token (`"Unknown"` > gold label) -> `is_correct_greedy == False`
      while `is_correct_constrained == True`,
    - Live per-hook `achieved_edit_l2_by_layer` inside `PrefillOnlyInterventionHooks` matches
      `NormMatchedRandomIntervention` within `< 1e-5` across multi-layer trajectories and `B=2` batches."""
    class _MiniTok:
        def decode(self, ids: list[int]) -> str:
            mp = {1: "North", 2: "South", 9: "Unknown"}
            return mp.get(int(ids[0]), f"tok{ids[0]}")

    dom = CandidateDomainSpec(
        slot_name="dest",
        labels=("North", "South"),
        label_token_ids={"North": (1,), "South": (2,)},
    )
    logits = t.full((1, 16), -5.0, dtype=t.float32)
    logits[0, 1] = 4.0   # Gold "North" beats "South" (-5.0) inside candidate domain
    logits[0, 9] = 9.0   # Out-of-domain "Unknown" beats "North" globally!
    beh = extract_batched_behavioral_predictions(logits, dom, _MiniTok())
    assert beh.is_greedy_in_domain_M == [False]
    assert beh.greedy_matched_labels_M == ["Unknown"]
    assert beh.constrained_pred_labels_M == ["North"]
    is_ok_greedy = beh.top1_sem_ids[0] in dom.label_token_ids["North"]
    is_ok_const = beh.constrained_pred_labels_M[0] == "North"
    assert is_ok_greedy is False and is_ok_const is True

    # Live per-hook multi-layer norm matching (`layers=[0, 2]`) + batched `B=2` agreement
    tiny_kwargs = {**_tiny_hybrid_config_kwargs(3), "vocab_size": 64, "max_position_embeddings": 64}
    q_cfg = AutoConfig.for_model("qwen3_5_text", **tiny_kwargs)
    t.manual_seed(0)
    hf_tiny = Qwen3_5ForCausalLM(q_cfg).eval()

    class _DummyTok:
        bos_token_id = None
        eos_token_id = 0
        pad_token_id = 0
        all_special_ids = [0]
        vocab_size = 64

    model = jlens.from_hf(hf_tiny, _DummyTok())
    gen = t.Generator().manual_seed(11)
    bases_batch = {}
    unit_dirs_batch = {}
    for lyr in (0, 2):
        b_mat = t.randn(2, 32, 2, generator=gen, dtype=t.float32)
        for bi in range(2):
            b_mat[bi, :, 0] /= b_mat[bi, :, 0].norm()
            b_mat[bi, :, 1] -= t.dot(b_mat[bi, :, 0], b_mat[bi, :, 1]) * b_mat[bi, :, 0]
            b_mat[bi, :, 1] /= b_mat[bi, :, 1].norm()
        bases_batch[lyr] = b_mat
        u = t.randn(2, 1, 32, generator=gen, dtype=t.float32)
        unit_dirs_batch[lyr] = [u[0] / u[0].norm(), u[1] / u[1].norm()]

    ids_2S = t.tensor([[5, 9, 12, 18, 21], [7, 11, 14, 19, 25]], dtype=t.long)
    iv_jpp = CoordinateInterchange(bases_batch, alpha=2.0, token_positions=[-1])
    with PrefillOnlyInterventionHooks(model, [iv_jpp]) as h_jpp:
        out_batch = forward_final_position_logits(model, ids_2S)

    # Verify B=2 batched CoordinateInterchange matches single-example passes
    iv_single_0 = CoordinateInterchange({lyr: bases_batch[lyr][0] for lyr in (0, 2)}, alpha=2.0, token_positions=[-1])
    with PrefillOnlyInterventionHooks(model, [iv_single_0]):
        out_s0 = forward_final_position_logits(model, ids_2S[0:1])
    assert float((out_batch[0] - out_s0[0]).abs().max().item()) < 1e-5

    live_norms = {lyr: [ten.clone() for ten in h_jpp.last_batch_pos_edit_l2_by_layer[lyr]] for lyr in (0, 2)}
    iv_nrand = NormMatchedRandomIntervention(unit_dirs_batch, live_norms, alpha=1.0, token_positions=[-1])
    with PrefillOnlyInterventionHooks(model, [iv_nrand]) as h_nr:
        _ = forward_final_position_logits(model, ids_2S)

    for lyr in (0, 2):
        for bi in range(2):
            assert h_jpp.achieved_edit_l2_by_layer[lyr][bi] > 0.0
            assert abs(h_jpp.achieved_edit_l2_by_layer[lyr][bi] - h_nr.achieved_edit_l2_by_layer[lyr][bi]) < 1e-5

    # Offline helper sanity check
    act_s = {4: t.randn(1, 6, 16, generator=gen)}
    b_s = t.eye(16)[:, :2]
    _, m_l2_s, _ = measure_interchange_edit_norms(CoordinateInterchange({4: b_s}, alpha=2.0, token_positions=[-1]), act_s)
    assert m_l2_s >= 0.0


def _build_complete_synthetic_dev_eval_fixture(
    dev_cat: WorldCatalog,
    *,
    comp_acc_by_suite: dict[str, float],
    jpp_pass_suites: set[str],
    probe_pass_suites: set[str],
    s1_eligible_worlds_limit: int = 14,
    s2_eligible_worlds_limit: int = 20,
    s1_c6_effect_ok: bool = True,
    s2_c6_effect_ok: bool = True,
    s1_step2_rmin: float = 0.0,
    s2_dest_rmin: float = 0.0,
    s3_item_rmin: float = 0.0,
    s3_zone_companion_rmin: float = 0.0,
) -> dict[str, Any]:
    """Construct a 100% population-complete synthetic `dev_eval` dataset on `dev_cat` for `P2` probes."""
    if not hasattr(_build_complete_synthetic_dev_eval_fixture, "_cache"):
        _build_complete_synthetic_dev_eval_fixture._cache = {}  # type: ignore[attr-defined]
    _cache: dict[Any, Any] = _build_complete_synthetic_dev_eval_fixture._cache  # type: ignore[attr-defined]
    eval_prompts = [p for p in dev_cat.prompts if p.split == "dev_eval"]
    dev_prompts = [p for p in dev_cat.prompts if p.split in ("dev_fit", "dev_eval")]
    sham_obs = {
        "pins_verified": True,
        "pin_verification_error": None,
        "max_abs_logit_diff": 0.0,
        "per_prompt": [
            {"trial_id": p.trial_id, "max_abs_logit_diff": 0.0} for p in dev_prompts[:10]
        ],
    }

    # 1. Prompt predictions (`competence_by_suite`)
    _pred_key = ("preds", tuple(sorted(comp_acc_by_suite.items())))
    preds: list[E0PromptPredictionRecord] = []
    seen_clean_idx: dict[str, int] = {"S1": 0, "S2": 0, "S3": 0}
    total_clean_by_s = {
        s: sum(1 for p in eval_prompts if not p.is_clue_ablated and p.suite == s)
        for s in ("S1", "S2", "S3")
    }
    for p in ([] if _pred_key in _cache else eval_prompts):
        dom = VERIFIED_POOLS[p.answer_pool_name]
        g_idx = dom.index(p.gold_answer)
        if not p.is_clue_ablated:
            k_cur = seen_clean_idx[p.suite]
            seen_clean_idx[p.suite] += 1
            hit = (k_cur / max(1, total_clean_by_s[p.suite])) < comp_acc_by_suite[p.suite]
        else:
            hit = False
        pred_idx = g_idx if hit else (g_idx + 1) % len(dom)
        pred_lbl = dom[pred_idx]
        preds.append(
            E0PromptPredictionRecord(
                trial_id=p.trial_id,
                world_id=p.world_id,
                suite=p.suite,
                split="dev_eval",
                stratum=p.stratum,
                query_type=p.query_type,
                variant=p.variant,
                wrapper_name="raw_completion",
                seq_len=120,
                gold_label=p.gold_answer,
                predicted_label=pred_lbl,
                is_correct=hit,
                top1_full_vocab_token_id=10 + pred_idx,
                top1_full_vocab_token_str=pred_lbl,
                top1_semantic_token_id=10 + pred_idx,
                top1_semantic_token_str=pred_lbl,
                is_greedy_in_domain=True,
                is_correct_greedy=hit,
                constrained_pred_label=pred_lbl,
                is_correct_constrained=hit,
                is_clue_ablated=p.is_clue_ablated,
                candidate_labels=dom,
                candidate_logits=tuple(5.0 if i == pred_idx else 0.0 for i in range(len(dom))),
                logsumexp_full_vocab=5.1,
                logsumexp_semantic_vocab=5.1,
                semantic_mass_score=0.95,
            )
        )

    if _pred_key in _cache:
        preds = list(_cache[_pred_key])
    else:
        _cache[_pred_key] = tuple(preds)

    # 2. Evaluated slot records (primary + auxiliary)
    _slot_key = ('slots', frozenset(jpp_pass_suites), frozenset(probe_pass_suites))
    slots: list[E0EvaluatedSlotRecord] = []
    for p in ([] if _slot_key in _cache else eval_prompts):
        for p_spec in PRIMARY_ROLE_PAIRS:
            if (
                p.suite == p_spec["suite"]
                and p.query_type == p_spec["query_type"]
                and (not p_spec["stratum_prefix"] or p.stratum.startswith(p_spec["stratum_prefix"]))
            ):
                for r_idx, r_name in enumerate((p_spec["role_1"], p_spec["role_2"])):
                    dom = VERIFIED_POOLS[p.slot_pools[r_name]]
                    gold_lbl = str(p.withheld_slot_values[r_name] if p.is_clue_ablated else p.slot_values[r_name])
                    g_i = dom.index(gold_lbl)
                    good_l = tuple(5.0 if k == g_i else 0.0 for k in range(len(dom)))
                    bad_l = tuple(0.0 for _ in range(len(dom)))
                    wrong_l = tuple(5.0 if k == (g_i + 1) % len(dom) else 0.0 for k in range(len(dom)))
                    site_n = p_spec["eligible_sites"][min(r_idx, len(p_spec["eligible_sites"]) - 1)]

                    for dec in ALL_PRIMARY_DECODERS:
                        is_null = dec in {
                            "random_subspace_temp",
                            "jpp_temp_permuted_labels",
                            "jpp_slot_shuffled_probe",
                            "full_residual_shuffled_probe",
                        }
                        if p.is_clue_ablated:
                            slots.append(
                                _slot_rec(
                                    p.trial_id, p.world_id, p.suite, p.query_type, p.stratum,
                                    r_name, dec, is_null, 12, site_n, gold_lbl, bad_l, dom,
                                    variant=p.variant, temp=0.8, smass=0.05, tau=0.5, ablated=True,
                                )
                            )
                        elif is_null:
                            slots.append(
                                _slot_rec(
                                    p.trial_id, p.world_id, p.suite, p.query_type, p.stratum,
                                    r_name, dec, True, 12, site_n, gold_lbl, wrong_l, dom,
                                    variant=p.variant, temp=1.0, smass=0.20, tau=0.5, ablated=False,
                                )
                            )
                        else:
                            dec_pass = (
                                (dec == "jpp_temp" and p.suite in jpp_pass_suites)
                                or (dec == "full_residual_linear_probe" and p.suite in probe_pass_suites)
                            )
                            slots.append(
                                _slot_rec(
                                    p.trial_id, p.world_id, p.suite, p.query_type, p.stratum,
                                    r_name, dec, False, 12, site_n, gold_lbl,
                                    good_l if dec_pass else wrong_l,
                                    dom, variant=p.variant, temp=0.8 if dec_pass else 1.0,
                                    smass=0.95 if dec_pass else 0.20, tau=0.5, ablated=False,
                                )
                            )

        for aux_spec in AUXILIARY_LP_ROLE_SPECS:
            if (
                p.suite == aux_spec["suite"]
                and p.query_type == aux_spec["query_type"]
                and (not aux_spec["stratum_prefix"] or p.stratum.startswith(aux_spec["stratum_prefix"]))
            ):
                for r_idx, r_name in enumerate(aux_spec["roles"]):
                    dom = VERIFIED_POOLS[p.slot_pools[r_name]]
                    gold_lbl = str(p.withheld_slot_values[r_name] if p.is_clue_ablated else p.slot_values[r_name])
                    unif_l = tuple(0.0 for _ in range(len(dom)))
                    site_n = aux_spec["eligible_sites"][min(r_idx, len(aux_spec["eligible_sites"]) - 1)]
                    for dec in AUX_LP_DECODERS:
                        slots.append(
                            _slot_rec(
                                p.trial_id, p.world_id, p.suite, p.query_type, p.stratum,
                                r_name, dec, False, 12, site_n, gold_lbl, unif_l, dom,
                                variant=p.variant, temp=1.0,
                                smass=0.05 if p.is_clue_ablated else 0.90,
                                tau=0.5, ablated=p.is_clue_ablated,
                            )
                        )

    if _slot_key in _cache:
        slots = list(_cache[_slot_key])
    else:
        _cache[_slot_key] = tuple(slots)

    # 3. Swap trial records with exact world-eligibility & effect controls
    eval_swaps = [s for s in dev_cat.swap_pairs if s.split == "dev_eval"]
    s1_16_worlds = sorted(
        {s.world_id for s in eval_swaps if s.cohort == "cohort_a_answer_changing" and s.suite == "S1" and s.query_type != "query_agreement"}
    )
    s2_16_worlds = sorted(
        {s.world_id for s in eval_swaps if s.cohort == "cohort_a_answer_changing" and s.suite == "S2" and s.query_type != "query_agreement"}
    )
    elig_s1_w = set(s1_16_worlds[:s1_eligible_worlds_limit])
    elig_s2_w = set(s2_16_worlds[:s2_eligible_worlds_limit])

    _swap_key = ("swaps", s1_eligible_worlds_limit, s2_eligible_worlds_limit, s1_c6_effect_ok, s2_c6_effect_ok)
    swaps: list[E0SwapTrialRecord] = []
    for sw in ([] if _swap_key in _cache else eval_swaps):
        conds = COHORT_A_CONDITIONS if sw.cohort == "cohort_a_answer_changing" else COHORT_B_CONDITIONS
        if sw.cohort == "cohort_a_answer_changing" and sw.query_type != "query_agreement":
            is_clean_ok = (sw.world_id in elig_s1_w) if sw.suite == "S1" else (sw.world_id in elig_s2_w)
            eff_ok = s1_c6_effect_ok if sw.suite == "S1" else s2_c6_effect_ok
        else:
            is_clean_ok = True
            eff_ok = True

        for cond in conds:
            hit_surg = bool(
                sw.cohort == "cohort_a_answer_changing"
                and is_clean_ok
                and eff_ok
                and cond in ("jpp_7L_alpha2", "jpp_7L_alpha1")
            )
            ed_ans = sw.surgical_target_answer if hit_surg else sw.clean_gold_answer
            clean_ans = sw.clean_gold_answer if is_clean_ok else sw.surgical_target_answer
            swaps.append(
                E0SwapTrialRecord(
                    swap_trial_id=f"{sw.pair_id}__{cond}",
                    pair_id=sw.pair_id,
                    cohort=sw.cohort,
                    world_id=sw.world_id,
                    suite=sw.suite,
                    stratum=sw.stratum,
                    query_type=sw.query_type,
                    swap_kind=sw.swap_kind,
                    condition=cond,
                    clean_role_value=sw.clean_role_value,
                    alt_role_value=sw.alt_role_value,
                    clean_swap_token_id=11,
                    alt_swap_token_id=12,
                    max_abs_basis_cosine=0.15,
                    is_geometry_skipped=False,
                    clean_gold_answer=sw.clean_gold_answer,
                    surgical_target_answer=sw.surgical_target_answer,
                    clean_pred_answer=clean_ans,
                    edited_pred_answer=ed_ans,
                    edited_constrained_pred_answer=ed_ans,
                    edited_top1_full_vocab_token_id=20,
                    edited_top1_full_vocab_token_str=ed_ans,
                    edited_top1_semantic_token_id=20,
                    edited_top1_semantic_token_str=ed_ans,
                    is_edited_greedy_in_domain=True,
                    is_clean_correct=is_clean_ok,
                    is_clean_correct_constrained=is_clean_ok,
                    hit_surgical_target=hit_surg,
                    hit_surgical_target_constrained=hit_surg,
                    preserved_clean_answer=(ed_ans == sw.clean_gold_answer),
                    preserved_clean_answer_constrained=(ed_ans == sw.clean_gold_answer),
                    clean_bridge_value=sw.clean_bridge_value,
                    target_bridge_value=sw.target_bridge_value,
                    verifier_layer=20,
                    verifier_site_name="pos_final_pre_answer",
                    is_verifier_site_unedited=("early3L" in cond or cond == "sham_alpha0"),
                    downstream_pred_bridge=sw.target_bridge_value if hit_surg else sw.clean_bridge_value,
                    downstream_source_verified=hit_surg,
                    nondescendant_slot_name=sw.nondescendant_slot_name,
                    nondescendant_tv_shift=0.0,
                    mean_edit_l2_norm=0.0 if cond == "sham_alpha0" else 1.0,
                    mean_relative_edit_norm=0.0 if cond == "sham_alpha0" else 0.1,
                    achieved_layer_edit_l2_json='{"4": 1.0}',
                    max_abs_logit_diff_vs_clean=0.0 if cond == "sham_alpha0" else 1.5,
                )
            )

    if _swap_key in _cache:
        swaps = list(_cache[_swap_key])
    else:
        _cache[_swap_key] = tuple(swaps)

    # 4. Complete `scope_id`-keyed LP diagnostic records
    p_by_id = {p.trial_id: p for p in eval_prompts}
    _lp_key = ("lp", s1_step2_rmin, s2_dest_rmin, s3_item_rmin, s3_zone_companion_rmin)
    lp_rows: list[E0LPDiagnosticRecord] = []
    for dec, tid, sc_id in ([] if _lp_key in _cache else sorted(expected_lp_diagnostic_keys(dev_cat))):
        p = p_by_id[tid]
        if sc_id.startswith("ablated_"):
            sc_type = "ablated_control"
            if sc_id == "ablated_s1_3hop_step2_edge":
                rv = s1_step2_rmin
            elif sc_id == "ablated_s2_dest_eq":
                rv = s2_dest_rmin
            elif sc_id == "ablated_s3_item_eq":
                rv = s3_item_rmin
            else:
                rv = s3_zone_companion_rmin
        elif sc_id == "pairwise_s2_clean_dest_eq":
            sc_type = "pairwise_eq"
            rv = 0.0
        else:
            sc_type = "world_global"
            rv = 0.0
        lp_rows.append(
            E0LPDiagnosticRecord(
                decoder_name=dec,
                trial_id=tid,
                world_id=p.world_id,
                suite=p.suite,
                stratum=p.stratum,
                query_type=p.query_type,
                variant=p.variant,
                is_clue_ablated=p.is_clue_ablated,
                scope_id=sc_id,
                lp_scope_type=sc_type,
                conditioning_factors=(),
                valid_support_size=8,
                observed_roles=("r1", "r2"),
                n_observed_roles=2,
                n_world_roles=2,
                all_roles_covered=True,
                status="ok",
                r_min_exact=rv,
                r_max_exact=1.0 if sc_type != "world_global" else None,
                r_min_tv_relaxed=0.0,
                factor_union_upper_bound=1.0,
            )
        )

    if _lp_key in _cache:
        lp_rows = list(_cache[_lp_key])
    else:
        _cache[_lp_key] = tuple(lp_rows)

    return {
        "sham_observations": sham_obs,
        "prompt_predictions": preds,
        "slot_records": slots,
        "swap_records": swaps,
        "lp_diagnostic_records": lp_rows,
    }


def test_p2_seven_row_5832_exhaustive_sweep_and_fault_probes_a1_through_g(session_v2_catalog: WorldCatalog) -> None:
    """Probes `P2(a1, a2, b1, c1, c2, d, e, f1, g)` + `5,832`-state exhaustive `Gate G0` sweep (`BL-032`, `BL-034`, `BL-035`)."""
    # 0. Verify all `5,832` admissible combinations of `(I_ok, K, J_zero, J_probe, P, C)`!
    suites_all = ("S1", "S2", "S3")
    causal_all = ("S1", "S2")

    def _powerset(items: tuple[str, ...]) -> list[set[str]]:
        out_s: list[set[str]] = []
        for r in range(len(items) + 1):
            for comb in itertools.combinations(items, r):
                out_s.append(set(comb))
        return out_s

    n_admissible = 0
    seen_rows: set[str] = set()
    for i_ok in (False, True):
        for k_set in _powerset(suites_all):
            k_list = tuple(sorted(k_set))
            for jz in _powerset(k_list):
                for jp in _powerset(k_list):
                    for p_set in _powerset(k_list):
                        for c_set in _powerset(causal_all):
                            n_admissible += 1
                            verdict, row_id, adv, _ = classify_gate_g0_sets(
                                i_ok=i_ok,
                                k_suites=k_set,
                                j_zero_suites=jz,
                                j_probe_suites=jp,
                                p_suites=p_set,
                                c_suites=c_set,
                                max_comp_point=0.90 if k_set else 0.60,
                            )
                            seen_rows.add(row_id)
                            j_union = jz | jp
                            if row_id == "Row_2":
                                assert i_ok and len(j_union & c_set) >= 1
                                assert verdict == "PASS_JPP" and adv == sorted(j_union & c_set)
                            elif i_ok and len(j_union & c_set) >= 1:
                                raise AssertionError("Intersecting J & C failed to hit Row_2!")
    assert n_admissible == 5_832
    assert seen_rows == {"Row_1", "Row_2", "Row_3a", "Row_3b", "Row_4", "Row_5", "Row_6"}

    full_cat = session_v2_catalog
    dev_cat = full_cat.filter_splits(["dev_fit", "dev_eval"], enforce_e0_guard=True)

    # P2(a1): Valid complete data with J = {"S1"}, C = {"S2"} -> DIAGNOSTIC_READOUT_ONLY (Row_3a)
    fx_a1 = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1"},
        probe_pass_suites=set(),
        s1_c6_effect_ok=False,
        s2_c6_effect_ok=True,
    )
    res_a1 = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_a1)
    assert res_a1["overall_gate_g0_verdict"] == "DIAGNOSTIC_READOUT_ONLY"
    assert res_a1["matched_precedence_row"] == "Row_3a"
    assert res_a1["suite_sets"]["J"] == ["S1"] and res_a1["suite_sets"]["C"] == ["S2"]

    # P2(a2): Relabel S1 swap rows as suite="S2" keeping pair_ids -> HALTED_INVALID (Row_1)
    relabeled_swaps = [
        dataclasses.replace(r, suite="S2") if r.suite == "S1" else r for r in fx_a1["swap_records"]
    ]
    res_a2 = evaluate_p1_gate_g0(
        catalog=dev_cat,
        n_boot=2,
        **{**fx_a1, "swap_records": relabeled_swaps},
    )
    assert res_a2["overall_gate_g0_verdict"] == "HALTED_INVALID"
    assert res_a2["matched_precedence_row"] == "Row_1"
    assert any("Swap catalog field mismatch" in e for e in res_a2["population_integrity_errors"])

    # P2(b1): All `14` S1 `3hop_*` ablated LP rows solved from `build_e0_lp_diagnostic_records`:
    # - 14/14 <= 0.10 passes completeness & S1 calibration_lp_ok == True;
    # - 13/14 (drop 1) triggers Row_1 HALTED_INVALID;
    # - 14/14 finite median 0.60 > 0.10 keeps I_ok == True & fails ONLY S1 calibration_lp_ok!
    fx_b1_base = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1", "S2"},
        probe_pass_suites=set(),
        s1_c6_effect_ok=True,
        s2_c6_effect_ok=True,
    )
    s1_ab_rows = [
        r for r in fx_b1_base["lp_diagnostic_records"]
        if r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s1_3hop_step2_edge"
    ]
    assert len(s1_ab_rows) == 14
    # Also verify `build_e0_lp_diagnostic_records` produces exact 14 `ablated_s1_3hop_step2_edge` rows per decoder!
    s1_only_cat = WorldCatalog(
        master_seed=dev_cat.master_seed,
        num_blocks=1,
        worlds=tuple(w for w in dev_cat.worlds if w.suite == "S1" and w.split == "dev_eval"),
        prompts=tuple(p for p in dev_cat.prompts if p.suite == "S1" and p.split == "dev_eval" and p.is_clue_ablated),
        swap_pairs=(),
    )
    built_s1_lp = build_e0_lp_diagnostic_records(s1_only_cat, fx_b1_base["slot_records"])
    assert sum(1 for r in built_s1_lp if r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s1_3hop_step2_edge") == 14

    res_b1_ok = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_b1_base)
    assert res_b1_ok["overall_gate_g0_verdict"] == "PASS_JPP"
    assert res_b1_ok["suite_sets"]["J"] == ["S1", "S2"]

    drop_one_s1 = [
        r for r in fx_b1_base["lp_diagnostic_records"]
        if not (r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s1_3hop_step2_edge" and r.trial_id == s1_ab_rows[0].trial_id)
    ]
    res_b1_13 = evaluate_p1_gate_g0(
        catalog=dev_cat, n_boot=2, **{**fx_b1_base, "lp_diagnostic_records": drop_one_s1}
    )
    assert res_b1_13["overall_gate_g0_verdict"] == "HALTED_INVALID" and res_b1_13["matched_precedence_row"] == "Row_1"

    high_s1_jpp_only = [
        dataclasses.replace(r, r_min_exact=0.60)
        if (r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s1_3hop_step2_edge")
        else r
        for r in fx_b1_base["lp_diagnostic_records"]
    ]
    res_b1_hi = evaluate_p1_gate_g0(
        catalog=dev_cat, n_boot=62, **{**fx_b1_base, "lp_diagnostic_records": high_s1_jpp_only}
    )
    assert res_b1_hi["suite_sets"]["I_ok"] is True
    assert res_b1_hi["suite_sets"]["J"] == ["S2"]  # S1 failed calibration_lp_ok, S2 unaffected!
    p_s1_jpp = res_b1_hi["pair_evaluations_by_decoder"]["jpp_temp"]["pairs"][0]
    assert p_s1_jpp["calibration_lp_ok"] is False and p_s1_jpp["observability_ok"] is True

    # P2(c1): S3 item median 0.0 + zone companion median 1.0 -> Pair_3 calibration_lp_ok == True
    # (companion flagged); whereas item median 1.0 -> Pair_3 calibration_lp_ok == False!
    fx_c1_zone_hi = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S3"},
        probe_pass_suites=set(),
        s3_item_rmin=0.0,
        s3_zone_companion_rmin=1.0,
    )
    res_c1_a = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_c1_zone_hi)
    p3_a = res_c1_a["pair_evaluations_by_decoder"]["jpp_temp"]["pairs"][2]
    assert res_c1_a["suite_sets"]["I_ok"] is True
    assert p3_a["calibration_lp_ok"] is True and p3_a["pair_qualified"] is True
    assert (
        res_c1_a["lp_diagnostics_by_decoder"]["jpp_temp"]["companion_diagnostics"][
            "ablated_s3_zone_eq_exceeded_0_10"
        ]
        is True
    )

    fx_c1_item_hi = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S3"},
        probe_pass_suites=set(),
        s3_item_rmin=1.0,
        s3_zone_companion_rmin=0.0,
    )
    res_c1_b = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=2, **fx_c1_item_hi)
    p3_b = res_c1_b["pair_evaluations_by_decoder"]["jpp_temp"]["pairs"][2]
    assert res_c1_b["suite_sets"]["I_ok"] is True and p3_b["calibration_lp_ok"] is False

    # P2(c2): Missing 1 `"ablated_s3_zone_eq_companion"` row while all 28 item rows remain -> Row_1 HALTED_INVALID!
    z_rows = [
        r for r in fx_c1_zone_hi["lp_diagnostic_records"]
        if r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s3_zone_eq_companion"
    ]
    assert len(z_rows) == 28
    drop_z1 = [
        r for r in fx_c1_zone_hi["lp_diagnostic_records"]
        if not (r.decoder_name == "jpp_temp" and r.scope_id == "ablated_s3_zone_eq_companion" and r.trial_id == z_rows[0].trial_id)
    ]
    res_c2 = evaluate_p1_gate_g0(
        catalog=dev_cat, n_boot=2, **{**fx_c1_zone_hi, "lp_diagnostic_records": drop_z1}
    )
    assert res_c2["overall_gate_g0_verdict"] == "HALTED_INVALID" and res_c2["matched_precedence_row"] == "Row_1"

    # P2(d): J == {"S3"} with non-empty P = {"S1"} -> DIAGNOSTIC_S3_READOUT_ONLY_NO_CAUSAL_COHORT (Row_3b)
    fx_d = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S3"},
        probe_pass_suites={"S1"},
    )
    res_d = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_d)
    assert res_d["overall_gate_g0_verdict"] == "DIAGNOSTIC_S3_READOUT_ONLY_NO_CAUSAL_COHORT"
    assert res_d["matched_precedence_row"] == "Row_3b"
    assert res_d["suite_sets"]["P"] == ["S1"] and res_d["s3_readout_note"] is not None

    # P2(e): All metrics pass (J = C = {"S1"}) except 1 sham violation -> HALTED_INVALID (Row_1)
    bad_sham = dict(fx_b1_base["sham_observations"])
    bad_sham["per_prompt"] = [
        {**fx_b1_base["sham_observations"]["per_prompt"][0], "max_abs_logit_diff": 1e-4},
        *fx_b1_base["sham_observations"]["per_prompt"][1:],
    ]
    res_e = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=2, **{**fx_b1_base, "sham_observations": bad_sham})
    assert res_e["overall_gate_g0_verdict"] == "HALTED_INVALID" and res_e["matched_precedence_row"] == "Row_1"

    # P2(f1): S1 at boundary 7 worlds (24 pairs) vs 6 worlds (24 pairs); S2 at 10 worlds (20 pairs) vs 9 worlds (20 pairs)
    # Note: on S1, each bijective world has 4 Cohort A 16-way pairs (`7 * 4 = 28` -> trim 4 pairs to exact `24` pairs across `7` worlds;
    # on `6` worlds `6 * 4 = 24` pairs!). On S2, each consistent world has 2 Cohort A 16-way pairs (`10 * 2 = 20` pairs;
    # on `9` worlds `9 * 2 = 18` -> or hold `20` pairs? Wait: each S2 consistent world has max 2 pairs (`9 * 2 = 18 >= 16`),
    # and we also test an explicit 20-pair 9-world swap list with `summarize_e0_swaps`!).
    fx_f_s1_7 = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1", "S3"},
        probe_pass_suites=set(),
        s1_eligible_worlds_limit=7,
        s2_c6_effect_ok=False,
    )
    # Set 4 pairs from the 7th world's... wait: 1 pair from each of 4 worlds ineligible -> exact 7 worlds, 24 pairs!
    s1_elig_pids = sorted(
        {
            r.pair_id
            for r in fx_f_s1_7["swap_records"]
            if r.suite == "S1" and r.cohort == "cohort_a_answer_changing" and r.is_clean_correct
        }
    )
    assert len(s1_elig_pids) == 28
    by_w_pids: dict[str, list[str]] = {}
    for r in fx_f_s1_7["swap_records"]:
        if r.pair_id in s1_elig_pids and r.condition == "jpp_7L_alpha2":
            by_w_pids.setdefault(r.world_id, []).append(r.pair_id)
    drop_4_pids = {pids[0] for pids in list(by_w_pids.values())[:4]}
    swaps_7w_24p = [
        dataclasses.replace(r, is_clean_correct=False, is_clean_correct_constrained=False, hit_surgical_target=False)
        if r.pair_id in drop_4_pids
        else r
        for r in fx_f_s1_7["swap_records"]
    ]
    res_f_7w = evaluate_p1_gate_g0(
        catalog=dev_cat, n_boot=62, **{**fx_f_s1_7, "swap_records": swaps_7w_24p}
    )
    assert res_f_7w["swap_summary"]["c6_by_suite"]["S1"]["n_eligible_worlds"] == 7
    assert res_f_7w["swap_summary"]["c6_by_suite"]["S1"]["n_eligible_pairs"] == 24
    assert res_f_7w["overall_gate_g0_verdict"] == "PASS_JPP"
    assert res_f_7w["advancing_suites"] == ["S1"]  # Advances exact J & C = ["S1"], NOT S3!

    fx_f_s1_6 = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1", "S3"},
        probe_pass_suites=set(),
        s1_eligible_worlds_limit=6,
        s2_c6_effect_ok=False,
    )
    res_f_6w = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_f_s1_6)
    assert res_f_6w["swap_summary"]["c6_by_suite"]["S1"]["n_eligible_worlds"] == 6
    assert res_f_6w["swap_summary"]["c6_by_suite"]["S1"]["n_eligible_pairs"] == 24
    assert res_f_6w["swap_summary"]["c6_suite_status"]["S1"] == "insufficient_eligible_support"
    assert res_f_6w["overall_gate_g0_verdict"] == "DIAGNOSTIC_READOUT_ONLY"
    assert res_f_6w["matched_precedence_row"] == "Row_3a"

    # S2 boundary: 10 worlds (20 pairs) -> PASS_JPP ["S2"], vs 9 worlds (>=16 pairs, plus explicit 20-pair 9-world check) -> Row_3a
    fx_f_s2_10 = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S2"},
        probe_pass_suites=set(),
        s1_c6_effect_ok=False,
        s2_eligible_worlds_limit=10,
    )
    res_f_s2_10 = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_f_s2_10)
    assert res_f_s2_10["swap_summary"]["c6_by_suite"]["S2"]["n_eligible_worlds"] == 10
    assert res_f_s2_10["swap_summary"]["c6_by_suite"]["S2"]["n_eligible_pairs"] == 20
    assert res_f_s2_10["overall_gate_g0_verdict"] == "PASS_JPP" and res_f_s2_10["advancing_suites"] == ["S2"]

    fx_f_s2_9 = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S2"},
        probe_pass_suites=set(),
        s1_c6_effect_ok=False,
        s2_eligible_worlds_limit=9,
    )
    res_f_s2_9 = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=62, **fx_f_s2_9)
    assert res_f_s2_9["swap_summary"]["c6_by_suite"]["S2"]["n_eligible_worlds"] == 9
    assert res_f_s2_9["swap_summary"]["c6_by_suite"]["S2"]["n_eligible_pairs"] == 18 >= 16
    assert res_f_s2_9["swap_summary"]["c6_suite_status"]["S2"] == "insufficient_eligible_support"
    assert res_f_s2_9["overall_gate_g0_verdict"] == "DIAGNOSTIC_READOUT_ONLY"

    # Also verify exact `9 worlds, 20 pairs` directly on `summarize_e0_swaps`!
    syn_s2_9w_20p: list[E0SwapTrialRecord] = []
    template_row = next(
        r for r in fx_f_s2_10["swap_records"]
        if r.suite == "S2" and r.cohort == "cohort_a_answer_changing" and r.query_type != "query_agreement"
    )
    for p_i in range(20):
        w_id = f"s2_w_{p_i % 9}"
        for cond, hit_f in (("jpp_7L_alpha2", True), ("norm_matched_random_7L_alpha2", False), ("random_plane_7L_alpha2", False)):
            syn_s2_9w_20p.append(
                dataclasses.replace(
                    template_row,
                    swap_trial_id=f"sp_{p_i}__{cond}",
                    pair_id=f"sp_{p_i}",
                    world_id=w_id,
                    condition=cond,
                    is_clean_correct=True,
                    hit_surgical_target=hit_f,
                )
            )
    sum_9w_20p = summarize_e0_swaps(syn_s2_9w_20p, n_boot=20)
    assert sum_9w_20p["c6_by_suite"]["S2"]["n_eligible_worlds"] == 9
    assert sum_9w_20p["c6_by_suite"]["S2"]["n_eligible_pairs"] == 20
    assert sum_9w_20p["c6_suite_status"]["S2"] == "insufficient_eligible_support"

    # P2(g): S1 passes C3-C5 & fails C2 (`0.50 < 0.80`) while S2, S3 pass C2 (`1.00`) & fail C3-C5 -> Row_6 FAIL_INSTRUMENT_BOUNDARY!
    fx_g = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 0.50, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1"},
        probe_pass_suites={"S1"},
        s1_c6_effect_ok=False,
        s2_c6_effect_ok=False,
    )
    res_g = evaluate_p1_gate_g0(catalog=dev_cat, n_boot=4, **fx_g)
    assert res_g["suite_sets"]["K"] == ["S2", "S3"]
    assert res_g["suite_sets"]["J"] == [] and res_g["suite_sets"]["P"] == []
    assert res_g["overall_gate_g0_verdict"] == "FAIL_INSTRUMENT_BOUNDARY"
    assert res_g["matched_precedence_row"] == "Row_6"



def test_bl038_non_ablated_lp_infeasible_row_fails_closed(session_v2_catalog: WorldCatalog) -> None:
    """Non-`ok` LP rows in non-ablated scopes (`pairwise_eq`, `world_global`) fail closed (`BL-038`)."""
    from jspace.evaluate import verify_e0_population_integrity

    dev_cat = session_v2_catalog.filter_splits(["dev_fit", "dev_eval"], enforce_e0_guard=True)
    fx = _build_complete_synthetic_dev_eval_fixture(
        dev_cat,
        comp_acc_by_suite={"S1": 1.0, "S2": 1.0, "S3": 1.0},
        jpp_pass_suites={"S1", "S2"},
        probe_pass_suites=set(),
    )
    clean_errs = verify_e0_population_integrity(
        catalog=dev_cat,
        sham_observations=fx["sham_observations"],
        prompt_predictions=fx["prompt_predictions"],
        slot_records=fx["slot_records"],
        swap_records=fx["swap_records"],
        lp_diagnostic_records=fx["lp_diagnostic_records"],
        expected_sham_prompts=len(fx["sham_observations"]["per_prompt"]),
    )
    assert clean_errs == []

    # Corrupt a single clean S2 pairwise equality row to status="infeasible_marginals"
    lp_mut_pairwise = list(fx["lp_diagnostic_records"])
    s2_idx = next(
        i
        for i, r in enumerate(lp_mut_pairwise)
        if r.scope_id == "pairwise_s2_clean_dest_eq" and not r.is_clue_ablated
    )
    lp_mut_pairwise[s2_idx] = dataclasses.replace(
        lp_mut_pairwise[s2_idx],
        status="infeasible_marginals",
        r_min_exact=None,
        r_max_exact=None,
    )
    errs_pw = verify_e0_population_integrity(
        catalog=dev_cat,
        sham_observations=fx["sham_observations"],
        prompt_predictions=fx["prompt_predictions"],
        slot_records=fx["slot_records"],
        swap_records=fx["swap_records"],
        lp_diagnostic_records=lp_mut_pairwise,
        expected_sham_prompts=len(fx["sham_observations"]["per_prompt"]),
    )
    assert any("pairwise_eq" in e and "infeasible_marginals" in e for e in errs_pw)
    res_halt = evaluate_p1_gate_g0(
        catalog=dev_cat,
        n_boot=4,
        custody_errors=errs_pw,
        **{**fx, "lp_diagnostic_records": lp_mut_pairwise},
    )
    assert res_halt["overall_gate_g0_verdict"] == "HALTED_INVALID"
    assert res_halt["matched_precedence_row"] == "Row_1"
