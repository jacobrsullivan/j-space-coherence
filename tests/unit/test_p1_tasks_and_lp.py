"""Unit tests for Phase `P1` synthetic worlds (`S1`–`S3`), full-content `dataset_sha256` (`P3(a)`),
leak-free two-tier anti-shortcut audit (`P4(a–d)`), equality LP fixtures, and unanchored vs.
prompt-conditioned global world LP separation (`P8(a–b)`) (`BL-030`, `BL-032`, `BL-035`)."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

import numpy as np
import pytest

from jspace.constraints import (
    FactorSpec,
    compute_independence_residual,
    compute_lp_compatibility_bounds,
    compute_valid_support_lp_bounds,
    enumerate_assignments,
)
from jspace.evaluate import build_e0_lp_diagnostic_records, score_world_global_lp_scope
from jspace.schemas import E0EvaluatedSlotRecord, PartitionAccessError
from jspace.tasks import (
    PROMPT_WRAPPERS,
    VERIFIED_POOLS,
    WorldCatalog,
    _run_grouped_shortcut_cv,
    audit_world_catalog,
    extract_tier1_prompt_representation,
    extract_tier2_prompt_representation,
    guard_e0_split_access,
    resolve_prompt_token_sites,
    score_global_world_coherence,
)


@dataclass
class _FastWordTokenizerOutput:
    input_ids: list[int]


class _FastSyntheticWordTokenizer:
    """Zero-disk deterministic whitespace/punctuation tokenizer for offline unit checks."""

    _TOK_RE = re.compile(
        r"<\|im_start\|>|<\|im_end\|>|</?think>| [A-Za-z0-9]+|[A-Za-z0-9_]+|[^\S ]+|[^\w\s]"
    )

    def __init__(self) -> None:
        self._tok_to_id: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    def _encode_text(self, text: str) -> list[int]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        tok_to_id = self._tok_to_id
        ids = [
            tok_to_id[tok] if tok in tok_to_id else tok_to_id.setdefault(tok, len(tok_to_id) + 10)
            for tok in self._TOK_RE.findall(text)
        ]
        self._cache[text] = ids
        return ids

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> _FastWordTokenizerOutput:
        _ = add_special_tokens
        return _FastWordTokenizerOutput(self._encode_text(text))


@pytest.fixture(scope="module")
def v2_catalog(session_v2_catalog: WorldCatalog) -> WorldCatalog:
    return session_v2_catalog


def test_bl032_eight_label_equality_fixtures_cartesian_cap_and_valid_support_projection() -> None:
    """`BL-032`: Lock the 3 deterministic `8`-label equality LP fixtures, `4,096` Cartesian guard,
    and exact agreement between `compute_valid_support_lp_bounds` and exhaustive `HiGHS`."""
    dom8 = tuple(f"L{i}" for i in range(8))
    vdoms = {"D1": dom8, "D2": dom8}
    eq_factor = FactorSpec("eq", ("D1", "D2"), "structural", lambda t: t[0] == t[1])

    unif = {k: 1.0 / 8.0 for k in dom8}
    r_ind = compute_independence_residual(eq_factor, {"D1": unif, "D2": unif}, vdoms)
    ev_unif = compute_lp_compatibility_bounds(vdoms, [eq_factor], {"D1": unif, "D2": unif})
    assert abs(r_ind - 0.875) < 1e-12
    assert ev_unif.status == "ok" and ev_unif.highs_invocations == 2
    assert ev_unif.r_min is not None and ev_unif.r_max is not None
    assert abs(ev_unif.r_min - 0.0) < 1e-9
    assert abs(ev_unif.r_max - 1.0) < 1e-9

    p1 = {k: (1.0 if k == "L0" else 0.0) for k in dom8}
    p2 = {k: (1.0 if k == "L1" else 0.0) for k in dom8}
    ev_dis = compute_lp_compatibility_bounds(vdoms, [eq_factor], {"D1": p1, "D2": p2})
    assert ev_dis.status == "ok" and ev_dis.highs_invocations == 2
    assert ev_dis.r_min == pytest.approx(1.0, abs=1e-9)
    assert ev_dis.r_max == pytest.approx(1.0, abs=1e-9)

    g1 = FactorSpec("g1", ("D1",), "grounding", lambda t: t[0] == "L0")
    g2 = FactorSpec("g2", ("D2",), "grounding", lambda t: t[0] == "L1")
    ev_unsat = compute_lp_compatibility_bounds(vdoms, [eq_factor, g1, g2], {"D1": p1, "D2": p2})
    assert ev_unsat.status == "unsatisfiable_premises"
    assert ev_unsat.r_min is None and ev_unsat.r_max is None
    assert ev_unsat.highs_invocations == 0

    dom16 = VERIFIED_POOLS["landmarks_16"]
    with pytest.raises(ValueError, match="exceeds max_assignments=4096"):
        enumerate_assignments({"A": dom16, "B": dom16, "C": dom16, "D": dom16})

    rng = np.random.default_rng(123)
    dom4 = ("a", "b", "c", "d")
    v4 = {"A": dom4, "B": dom4, "C": dom4, "D": dom4}
    f_ab = {"a": "b", "b": "c", "c": "d", "d": "a"}
    f_ac = {"a": "c", "b": "d", "c": "a", "d": "b"}
    f_bd = {"a": "a", "b": "a", "c": "c", "d": "c"}
    facs = [
        FactorSpec("ab", ("A", "B"), "structural", lambda t: t[1] == f_ab[t[0]]),
        FactorSpec("ac", ("A", "C"), "structural", lambda t: t[1] == f_ac[t[0]]),
        FactorSpec("bd", ("B", "D"), "structural", lambda t: t[1] == f_bd[t[0]]),
    ]
    valid_tuples = [{"A": a, "B": f_ab[a], "C": f_ac[a], "D": f_bd[f_ab[a]]} for a in dom4]
    raw_m = {}
    for var in ("A", "B", "C", "D"):
        w = rng.dirichlet(np.ones(4))
        raw_m[var] = {dom4[i]: float(w[i]) for i in range(4)}

    ex_exact = compute_lp_compatibility_bounds(v4, facs, raw_m)
    vs_exact = compute_valid_support_lp_bounds(v4, valid_tuples, raw_m)
    assert ex_exact.r_min == pytest.approx(vs_exact.r_min, abs=1e-8)

    eps4 = {"A": 0.05, "B": 0.08, "C": 0.03, "D": 0.10}
    ex_rel = compute_lp_compatibility_bounds(v4, facs, raw_m, tv_epsilons=eps4)
    vs_rel = compute_valid_support_lp_bounds(v4, valid_tuples, raw_m, tv_epsilons=eps4)
    assert ex_rel.r_min == pytest.approx(vs_rel.r_min, abs=1e-8)


def test_p3a_full_content_dataset_sha256_mutates_on_gold_or_swap_target_change(
    v2_catalog: WorldCatalog,
) -> None:
    """Probe `P3(a)` (`BL-035`): Mutating 1 prompt's `gold_answer` (or `withheld_slot_values`) or 1
    swap's `surgical_target_answer` changes `WorldCatalog.dataset_sha256()`."""
    orig_sha = v2_catalog.dataset_sha256()
    assert orig_sha == "3bcea4623c3fc8f8b99dd352fae22ce79d2c04ecb30ea9cdfa884ae4e00f2461"

    p0 = v2_catalog.prompts[0]
    alt_gold = "South" if p0.gold_answer != "South" else "North"
    mut_prompts = (dataclasses.replace(p0, gold_answer=alt_gold), *v2_catalog.prompts[1:])
    cat_mut_p = dataclasses.replace(v2_catalog, prompts=mut_prompts)
    assert cat_mut_p.dataset_sha256() != orig_sha

    s0 = v2_catalog.swap_pairs[0]
    alt_surg = "South" if s0.surgical_target_answer != "South" else "North"
    mut_swaps = (dataclasses.replace(s0, surgical_target_answer=alt_surg), *v2_catalog.swap_pairs[1:])
    cat_mut_s = dataclasses.replace(v2_catalog, swap_pairs=mut_swaps)
    assert cat_mut_s.dataset_sha256() != orig_sha


def test_p4_joint_s2_deal_360_twins_partition_lockdown_and_leak_free_shortcut_invariances(
    v2_catalog: WorldCatalog,
) -> None:
    """Probes `P4(a–d)` (`BL-030`, `BL-031`):
    - `P4(a)`: Joint `S2` destination deal (`5/5/4/6`), explicit `"final zones"`/`"final destinations"`
      predicates, `360` unique twin pairs (`120` zone + `240` agree), `two_hit_pairs == 0` &
      `raw_pair_top1_acc <= 0.5000`, and Two-Tier anti-shortcut cutoffs.
    - `P4(b)`: Bijective RHS `landmarks_16` rename leaves Tier 1 features identical across all 6 populations.
    - `P4(c)`: Mutating `PromptInstance.variant`, `stratum`, and `gold_answer` on identical rendered text
      leaves BOTH Tier 1 and Tier 2 representations & feature matrices identical.
    - `P4(d)`: `8`-bit `landmarks_16` RHS row-presence vector has exact `2` set bits per active zone on `S3`."""
    tok = _FastSyntheticWordTokenizer()
    summary = audit_world_catalog(v2_catalog, tokenizer=None, run_shallow_classifiers=True, max_metalevel_prompts=3)

    assert summary["total_worlds"] == 400
    assert summary["extension_400_to_800_invariant"] is True
    assert summary["s2_dev_eval_agreement_counts"] == {"Yes": 80, "No": 80}
    assert summary["s3_dev_eval_agreement_counts"] == {"Yes": 56, "No": 56}
    assert summary["s3_twin_census"] == {
        "unique_twin_pairs": 360,
        "entity_zone_twin_pairs": 120,
        "pair_agree_twin_pairs": 240,
        "twin_linked_prompts": 720,
    }

    sup = summary["s2_route_and_affected_supports"]
    for sp_name, exp_cnt in (("dev_fit", 5), ("dev_eval", 5), ("test_locked", 4), ("test_ood", 6)):
        for key in (
            f"{sp_name}:query_route1_dest",
            f"{sp_name}:query_route2_dest",
            f"{sp_name}:affected:X_route1_dest",
            f"{sp_name}:affected:X_route2_dest",
        ):
            assert set(sup[key].values()) == {exp_cnt} and len(sup[key]) == 16

    twin_audit = summary["shortcut_metrics"]["s3_unigram_twin_audit"]
    assert twin_audit["n_twin_pairs"] == 60
    assert twin_audit["two_hit_pairs"] == 0
    assert twin_audit["raw_pair_top1_acc"] <= 0.5000

    # Partition guard blocks test_locked / test_ood during E0
    for forbidden in ("test_locked", "test_ood"):
        with pytest.raises(PartitionAccessError):
            guard_e0_split_access(forbidden)
        with pytest.raises(PartitionAccessError):
            v2_catalog.filter_splits([forbidden], enforce_e0_guard=True)

    # Explicit predicate wording checks
    s2_ag_p = next(p for p in v2_catalog.prompts if p.suite == "S2" and p.query_type == "query_agreement" and p.split == "dev_eval")
    s3_ag_p = next(p for p in v2_catalog.prompts if p.suite == "S3" and p.query_type == "query_pair_agree" and p.split == "dev_eval")
    s3_zn_p = next(p for p in v2_catalog.prompts if p.suite == "S3" and p.query_type == "query_entity_zone" and p.split == "dev_eval")
    assert "Compare the final destinations of" in s2_ag_p.closing_clause
    assert "Compare the final zones of" in s3_ag_p.closing_clause
    assert "Compare the final zones of" in s3_zn_p.closing_clause and s3_zn_p.answer_prefix == "Zone:"

    # P4(b): Bijectively permute `landmarks_16` across rendered prompts in all 6 populations -> Tier 1 identical!
    lm = VERIFIED_POOLS["landmarks_16"]
    perm_lm = {lm[i]: lm[(i + 5) % 16] for i in range(16)}
    lm_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in lm) + r")\b")
    sample_specs = [
        ("S1", "query_final"),
        ("S2", "query_route1_dest"),
        ("S2", "query_route2_dest"),
        ("S2", "query_agreement"),
        ("S3", "query_entity_zone"),
        ("S3", "query_pair_agree"),
    ]
    for s_name, q_name in sample_specs:
        p_ex = next(
            p for p in v2_catalog.prompts
            if p.split == "dev_eval" and not p.is_clue_ablated and p.suite == s_name and p.query_type == q_name
        )
        raw_txt = p_ex.render("raw_completion")
        renamed_txt = lm_re.sub(lambda m: perm_lm[m.group(0)], raw_txt)
        assert renamed_txt != raw_txt
        assert extract_tier1_prompt_representation(raw_txt, s_name, q_name) == extract_tier1_prompt_representation(
            renamed_txt, s_name, q_name
        )

    # P4(c): Mutate `variant`, `stratum`, `gold_answer` on identical rendered text -> Tier 1 & Tier 2 identical!
    s2_inc_prompts = [
        p for p in v2_catalog.prompts
        if p.split in ("dev_fit", "dev_eval")
        and not p.is_clue_ablated
        and p.suite == "S2"
        and p.query_type == "query_agreement"
        and p.variant in ("inconsistent_affected_no", "inconsistent_unaffected_yes")
    ][:16]
    mutated_meta = [
        dataclasses.replace(
            p,
            variant=(
                "inconsistent_unaffected_yes"
                if p.variant == "inconsistent_affected_no"
                else "inconsistent_affected_no"
            ),
            stratum="mutated_stratum_sentinel",
        )
        for p in s2_inc_prompts
    ]
    for p_orig, p_mut in zip(s2_inc_prompts, mutated_meta, strict=True):
        p_mut3 = dataclasses.replace(
            p_mut, gold_answer="No" if p_orig.gold_answer == "Yes" else "Yes"
        )
        assert p_orig.render("raw_completion") == p_mut3.render("raw_completion")
        assert extract_tier1_prompt_representation(
            p_orig.render("raw_completion"), p_orig.suite, p_orig.query_type
        ) == extract_tier1_prompt_representation(
            p_mut3.render("raw_completion"), p_mut3.suite, p_mut3.query_type
        )
        u_orig, c_orig, b_orig = extract_tier2_prompt_representation(
            p_orig.render("raw_completion"), p_orig.suite, p_orig.query_type
        )
        u_mut, c_mut, b_mut = extract_tier2_prompt_representation(
            p_mut3.render("raw_completion"), p_mut3.suite, p_mut3.query_type
        )
        assert u_orig == u_mut and c_orig == c_mut and np.array_equal(b_orig, b_mut)
    acc1_orig, pr1_orig, _ = _run_grouped_shortcut_cv(s2_inc_prompts, tier=1, seed=0, n_splits=2)
    acc1_mut, pr1_mut, _ = _run_grouped_shortcut_cv(mutated_meta, tier=1, seed=0, n_splits=2)
    acc2_orig, pr2_orig, _ = _run_grouped_shortcut_cv(s2_inc_prompts, tier=2, seed=0, n_splits=2)
    acc2_mut, pr2_mut, _ = _run_grouped_shortcut_cv(mutated_meta, tier=2, seed=0, n_splits=2)
    assert acc1_orig == acc1_mut and np.array_equal(pr1_orig, pr1_mut)
    assert acc2_orig == acc2_mut and np.array_equal(pr2_orig, pr2_mut)

    # P4(d): `8`-bit `landmarks_16` RHS row-presence vector on `S3` `2`-to-`1` table has exact 2 set bits per active zone!
    s3_w = next(w for w in v2_catalog.worlds if w.suite == "S3" and w.split == "dev_eval")
    s3_p = next(
        p for p in v2_catalog.prompts
        if p.world_id == s3_w.world_id and p.query_type == "query_pair_agree" and not p.is_clue_ablated
    )
    _, _, bit_vec = extract_tier2_prompt_representation(
        s3_p.render("raw_completion"), "S3", "query_pair_agree"
    )
    assert len(bit_vec) == 128
    active_zones = set(s3_w.active_domains["X_e1_zone"])
    assert len(active_zones) == 4
    for idx_lbl, lbl in enumerate(lm):
        row_bits = bit_vec[idx_lbl * 8 : (idx_lbl + 1) * 8]
        assert sum(row_bits) == (2 if lbl in active_zones else 0)

    # Check causal precedence + twin token-ID multiset equality across both wrappers
    from collections import Counter
    p_by_tid = {p.trial_id: p for p in v2_catalog.prompts}
    sample_twins = [p for p in v2_catalog.prompts if p.pair_twin_trial_id and p.split == "dev_eval"][:12]
    assert len(sample_twins) == 12
    for tp in sample_twins:
        tp_b = p_by_tid[str(tp.pair_twin_trial_id)]
        for wrap in PROMPT_WRAPPERS:
            r1 = resolve_prompt_token_sites(tok, tp, wrap, max_seq_len=512)
            r2 = resolve_prompt_token_sites(tok, tp_b, wrap, max_seq_len=512)
            assert Counter(r1.input_ids) == Counter(r2.input_ids) and r1.input_ids != r2.input_ids
            for s_idx in r1.site_token_indices.values():
                assert r1.premise_end_token_idx < s_idx < r1.seq_len

    # Ground-truth point-mass global coherence check (`R_min == 0`)
    s1_w = next(w for w in v2_catalog.worlds if w.suite == "S1" and w.split == "dev_eval" and w.extra["is_3hop"])
    s1_p = next(p for p in v2_catalog.prompts if p.world_id == s1_w.world_id and not p.is_clue_ablated)
    gt_margs = {
        slot: {lbl: (1.0 if lbl == s1_p.slot_values[slot] else 0.0) for lbl in VERIFIED_POOLS[s1_w.role_pools[slot]]}
        for slot in ("X_source", "X_bridge_1", "X_bridge_2", "X_target")
    }
    ev_g = score_global_world_coherence(s1_w, gt_margs)
    assert ev_g.status == "ok" and ev_g.r_min == pytest.approx(0.0, abs=1e-9)


def test_p8_global_lp_unanchored_vs_prompt_conditioned_separation(
    v2_catalog: WorldCatalog,
) -> None:
    """Probe `P8(a–b)` (`BL-032`, `v5` §4.5):
    - `P8(a)`: Diagonal `S3` point-mass marginals (`c_1 == c_2`) yield `R_min == 0.0` (`64` tuples)
      under `"world_global_unanchored_tables"` and `R_min == 1.0 > 0.0` (`56` tuples) under
      `"world_global_prompt_conditioned"`.
    - `P8(b)`: Divergent inconsistent-`S2` point-mass marginals (`D_1 != D_2`) yield `R_min == 0.0`
      (`8` tuples) under `"world_global_unanchored_tables"` and `R_min == 1.0 > 0.0` (`4` tuples)
      under `"world_global_prompt_conditioned"`."""
    # P8(a): Diagonal S3 world assignment
    w_s3 = next(w for w in v2_catalog.worlds if w.suite == "S3" and w.split == "dev_eval")
    c_star = w_s3.active_domains["X_e1_color"][0]
    u_star = w_s3.tables["f_color_item"][c_star]
    z_star = w_s3.tables["g_item_zone"][u_star]
    diag_vals_s3 = {
        "X_e1_color": c_star,
        "X_e2_color": c_star,
        "X_e1_item": u_star,
        "X_e2_item": u_star,
        "X_e1_zone": z_star,
        "X_e2_zone": z_star,
    }
    margs_s3 = {
        r_n: {lbl: (1.0 if lbl == val else 0.0) for lbl in VERIFIED_POOLS[w_s3.role_pools[r_n]]}
        for r_n, val in diag_vals_s3.items()
    }
    ev_s3_un, _, cf_s3_un, sz_s3_un = score_world_global_lp_scope(
        w_s3, margs_s3, scope_id="world_global_unanchored_tables"
    )
    ev_s3_pc, _, cf_s3_pc, sz_s3_pc = score_world_global_lp_scope(
        w_s3, margs_s3, scope_id="world_global_prompt_conditioned"
    )
    assert cf_s3_un == () and sz_s3_un == 64 and ev_s3_un.r_min == pytest.approx(0.0, abs=1e-9)
    assert (
        cf_s3_pc == ("distinct_entity_colors",)
        and sz_s3_pc == 56
        and ev_s3_pc.r_min is not None
        and ev_s3_pc.r_min > 0.0
        and ev_s3_pc.r_min == pytest.approx(1.0, abs=1e-9)
    )

    # P8(b): Divergent inconsistent S2 world assignment
    w_s2 = next(
        w for w in v2_catalog.worlds
        if w.suite == "S2" and w.split == "dev_eval" and w.stratum.startswith("inconsistent_")
    )
    a_star = next(a for a in w_s2.active_domains["X_source"] if w_s2.tables["r_bd1"][w_s2.tables["f_ab"][a]] != w_s2.tables["s_cd2"][w_s2.tables["g_ac"][a]])
    b1_star = w_s2.tables["f_ab"][a_star]
    b2_star = w_s2.tables["g_ac"][a_star]
    d1_star = w_s2.tables["r_bd1"][b1_star]
    d2_star = w_s2.tables["s_cd2"][b2_star]
    assert d1_star != d2_star
    div_vals_s2 = {
        "X_source": a_star,
        "X_route1_bridge": b1_star,
        "X_route2_bridge": b2_star,
        "X_route1_dest": d1_star,
        "X_route2_dest": d2_star,
    }
    margs_s2 = {
        r_n: {lbl: (1.0 if lbl == val else 0.0) for lbl in VERIFIED_POOLS[w_s2.role_pools[r_n]]}
        for r_n, val in div_vals_s2.items()
    }
    ev_s2_un, _, cf_s2_un, sz_s2_un = score_world_global_lp_scope(
        w_s2, margs_s2, scope_id="world_global_unanchored_tables"
    )
    ev_s2_pc, _, cf_s2_pc, sz_s2_pc = score_world_global_lp_scope(
        w_s2, margs_s2, scope_id="world_global_prompt_conditioned"
    )
    assert cf_s2_un == () and sz_s2_un == 8 and ev_s2_un.r_min == pytest.approx(0.0, abs=1e-9)
    assert (
        cf_s2_pc == ("dest_equality",)
        and sz_s2_pc == 4
        and ev_s2_pc.r_min is not None
        and ev_s2_pc.r_min > 0.0
        and ev_s2_pc.r_min == pytest.approx(1.0, abs=1e-9)
    )

    # Also verify `build_e0_lp_diagnostic_records` emits separated `scope_id` rows identically
    p_s3 = next(
        p for p in v2_catalog.prompts
        if p.world_id == w_s3.world_id and p.query_type == "query_pair_agree" and not p.is_clue_ablated
    )
    p_s2 = next(
        p for p in v2_catalog.prompts
        if p.world_id == w_s2.world_id and p.query_type == "query_agreement" and p.variant == "inconsistent_affected_no"
    )
    sub_cat = WorldCatalog(
        master_seed=v2_catalog.master_seed,
        num_blocks=1,
        worlds=(w_s3, w_s2),
        prompts=(p_s3, p_s2),
        swap_pairs=(),
    )
    slot_rows: list[E0EvaluatedSlotRecord] = []
    for p_it, w_it, val_map in ((p_s3, w_s3, diag_vals_s3), (p_s2, w_s2, div_vals_s2)):
        for dec_n in ("jpp_temp", "logit_temp"):
            for r_n, chosen_lbl in val_map.items():
                dom = VERIFIED_POOLS[w_it.role_pools[r_n]]
                probs = tuple(1.0 if lbl_k == chosen_lbl else 0.0 for lbl_k in dom)
                logits = tuple(10.0 if lbl_k == chosen_lbl else -10.0 for lbl_k in dom)
                slot_rows.append(
                    E0EvaluatedSlotRecord(
                        trial_id=p_it.trial_id,
                        world_id=p_it.world_id,
                        suite=p_it.suite,
                        split="dev_eval",
                        stratum=p_it.stratum,
                        query_type=p_it.query_type,
                        variant=p_it.variant,
                        is_clue_ablated=False,
                        slot_name=r_n,
                        decoder_name=dec_n,
                        is_null_decoder=False,
                        layer=12,
                        site_name="pos_final_pre_answer",
                        token_position=10,
                        gold_label=str(p_it.slot_values[r_n]),
                        predicted_label=chosen_lbl,
                        is_correct_raw=(chosen_lbl == p_it.slot_values[r_n]),
                        is_covered=True,
                        is_correct_all_assigned=(chosen_lbl == p_it.slot_values[r_n]),
                        semantic_mass_score=0.95,
                        threshold_tau=0.5,
                        temperature=1.0,
                        candidate_labels=dom,
                        candidate_logits=logits,
                        candidate_probs=probs,
                    )
                )
    lp_recs = build_e0_lp_diagnostic_records(sub_cat, slot_rows)
    by_key = {(r.decoder_name, r.trial_id, r.scope_id): r for r in lp_recs}
    assert by_key[("jpp_temp", p_s3.trial_id, "world_global_unanchored_tables")].r_min_exact == pytest.approx(0.0)
    assert by_key[("jpp_temp", p_s3.trial_id, "world_global_prompt_conditioned")].r_min_exact == pytest.approx(1.0)
    assert by_key[("jpp_temp", p_s2.trial_id, "world_global_unanchored_tables")].r_min_exact == pytest.approx(0.0)
    assert by_key[("jpp_temp", p_s2.trial_id, "world_global_prompt_conditioned")].r_min_exact == pytest.approx(1.0)
