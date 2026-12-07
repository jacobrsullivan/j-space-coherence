"""Seeded synthetic world generators (`S1`–`S3`), symbolic factor-graph/SCM oracle,
anti-shortcut classifier audits, and BPE structural-site verification (`Phase P1`).

Implements `implementation-plan-2026-11-29-v2-phase-p1-synthetic-worlds-and-e0-qualification.md`
(`BL-003`, `BL-030`, `BL-031`, `BL-032`, `BL-033`, `BL-035`):
- `400` pilot worlds (`120 S1`, `160 S2`, `120 S3`) partitioned via block-stratified deterministic
  hashing into `dev_fit` (`104`), `dev_eval` (`96`), `test_locked` (`80`), and `test_ood` (`120`),
  preserving 100% byte-for-byte invariance on initial worlds when catalog blocks scale (`400 -> 800`).
- Balanced `50.0% Yes / 50.0% No` agreement priors on both `S2` (`inconsistent_4deranged` worlds
  with `4` affected + `4` unaffected sources) and `S3` (`8 -> 8` bijection `f` + `8 -> 4` 2-to-1
  map `g` so `u_1* != u_2*` on 100% of `query_pair_agree` prompts), plus exact integer class counts
  across all `16`-label primary roles (`0` missing classes).
- Post-premise closing role cues guaranteeing strict causal precedence (`max(premise_idx) < site_idx`)
  so shared-domain role pairs can be tested on the same forward pass.
- Separate metalevel premise oracle (`G_meta`, `|C_x| == 1`) vs. pairwise closure (`G_eq`) and
  global unanchored Valid-Support LP tuples, plus recipient-world surgical `Cohort A` / `Cohort B`
  swap specifications (`0` donor activations).
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jspace.constraints import (
    ConstraintEvaluation,
    FactorSpec,
    ValidSupportLPEvaluation,
    check_premise_satisfiability,
    compute_lp_compatibility_bounds,
    compute_pairwise_equality_frechet_bounds,
    compute_valid_support_lp_bounds,
)
from jspace.schemas import PartitionAccessError


def assert_no_trailing_whitespace(prompt: str) -> None:
    if not prompt or prompt[-1].isspace():
        from jspace.readouts import PromptWhitespaceError
        raise PromptWhitespaceError(f'Trailing whitespace on {prompt[-10:]!r}')

# ---------------------------------------------------------------------------
# Verified `Qwen/Qwen3.5-9B` (`c2022362...`) pairwise-disjoint single-token pools (`BL-003`)
# 183 labels, 526 pairwise-disjoint semantic surface token IDs.
# ---------------------------------------------------------------------------

VERIFIED_POOLS: dict[str, tuple[str, ...]] = {
    "botanicals_16": (
        "Aster", "Birch", "Cedar", "Elm", "Pine", "Oak", "Ash", "Maple",
        "Palm", "Fir", "Willow", "Hazel", "Aspen", "Lotus", "Reed", "Moss",
    ),
    "colors_16": (
        "Blue", "Gold", "Red", "Green", "Gray", "Black", "White", "Brown",
        "Pink", "Jade", "Amber", "Coral", "Ivory", "Silver", "Bronze", "Cyan",
    ),
    "materials_16": (
        "Quartz", "Slate", "Flint", "Clay", "Granite", "Marble", "Ruby", "Pearl",
        "Iron", "Zinc", "Copper", "Nickel", "Brass", "Steel", "Glass", "Stone",
    ),
    "landmarks_16": (
        "North", "South", "East", "West", "Port", "Peak", "Ridge", "Glen",
        "Vale", "Cove", "Bay", "Cape", "Ford", "Reef", "Cliff", "Arch",
    ),
    "codes_16": (
        "Alpha", "Beta", "Gamma", "Delta", "Sigma", "Omega", "Theta", "Lambda",
        "Apex", "Core", "Node", "Axis", "Link", "Arc", "Grid", "Wave",
    ),
    "animals_16": (
        "Wolf", "Bear", "Hawk", "Fox", "Deer", "Seal", "Swan", "Crow",
        "Pike", "Trout", "Carp", "Owl", "Dove", "Frog", "Goat", "Lion",
    ),
    "artifacts_16": (
        "Crown", "Ring", "Coin", "Bell", "Lamp", "Key", "Book", "Drum",
        "Bowl", "Cup", "Mask", "Helm", "Shield", "Spear", "Torch", "Prism",
    ),
    "agents_16": (
        "Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry",
        "Irene", "Julia", "Kevin", "Laura", "Marco", "Oscar", "Paula", "Quinn",
    ),
    "cities_ood_16": (
        "London", "Paris", "Rome", "Madrid", "Berlin", "Vienna", "Prague", "Dublin",
        "Oslo", "Cairo", "Tokyo", "Seoul", "Delhi", "Lima", "Boston", "Austin",
    ),
    "tools_ood_16": (
        "Hammer", "Drill", "Saw", "File", "Forge", "Mill", "Press", "Clamp",
        "Lever", "Gear", "Shaft", "Valve", "Bolt", "Nail", "Hook", "Chain",
    ),
    "fabrics_ood_16": (
        "Velvet", "Cotton", "Wool", "Canvas", "Nylon", "Silk", "Brick", "Wood",
        "Plum", "Navy", "Olive", "Leather", "Lace", "Mesh", "Cord", "Ribbon",
    ),
    "verdicts_agree": ("Yes", "No"),
    "verdicts_equality": ("Same", "Different"),
    "verdicts_status": ("Valid", "Invalid", "Unknown"),
}

INVARIANT_COHORT = "cohort_b_answer_invariant"
ALL_SPLITS: tuple[str, ...] = ("dev_fit", "dev_eval", "test_locked", "test_ood")
ALLOWED_E0_SPLITS: frozenset[str] = frozenset({"dev", "dev_fit", "dev_eval"})
PROMPT_WRAPPERS: tuple[str, ...] = ("raw_completion", "chat_no_think_prefill")

S1_STRATA: tuple[str, ...] = (
    "2hop_bijective",
    "2hop_collision2to1",
    "3hop_bijective",
    "3hop_collision2to1",
)
S2_STRATA: tuple[str, ...] = (
    "consistent_sym0",
    "consistent_sym1",
    "inconsistent_4deranged_r",
    "inconsistent_4deranged_s",
)
S3_STRATA: tuple[str, ...] = (
    "decl0_close0",
    "decl0_close1",
    "decl1_close0",
    "decl1_close1",
)


def _seed_int(*parts: object) -> int:
    digest = hashlib.sha256("::".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(_seed_int(*parts))


def guard_e0_split_access(split: str) -> None:
    """Enforce `AGENTS.md` §2.1 & `P1` plan `v2` §2: block `test_locked` / `test_ood` in `E0`."""
    if split not in ALLOWED_E0_SPLITS:
        raise PartitionAccessError(
            f"Experiment E0 is restricted to {sorted(ALLOWED_E0_SPLITS)}; "
            f"attempted forbidden access to split={split!r}."
        )


@dataclass(frozen=True)
class WorldSpec:
    """Complete symbolic specification of one independent synthetic world (`S1`, `S2`, or `S3`)."""

    world_id: str
    suite: str
    split: str  # "dev_fit" | "dev_eval" | "test_locked" | "test_ood"
    stratum: str
    block_id: int
    within_split_index: int
    semantic_world_signature: str
    role_pools: dict[str, str]  # slot_name -> pool_name in VERIFIED_POOLS
    active_domains: dict[str, tuple[str, ...]]  # M=8 active labels per table role
    tables: dict[str, dict[str, str]]  # map_name -> {lhs: rhs}
    ambient_value: str  # exogenous header attribute (`pa = empty`, `BL-033`)
    extra: dict[str, Any]

    @property
    def coarse_split(self) -> str:
        return "dev" if self.split in ("dev_fit", "dev_eval") else self.split


@dataclass(frozen=True)
class PromptInstance:
    """Rendered prompt instance with structural site prefixes, oracle slots, and LP scopes."""

    trial_id: str
    world_id: str
    suite: str
    split: str
    stratum: str
    query_type: str
    variant: str
    is_clue_ablated: bool
    answer_pool_name: str
    answer_candidates: tuple[str, ...]
    gold_answer: str
    slot_values: dict[str, str | None]  # None when unresolved under clue_ablated
    slot_pools: dict[str, str]
    silent_intermediate_slots: tuple[str, ...]
    premise_prefix_body: str  # Everything up to and including tables + clues (before closing cues)
    closing_clause: str  # Closing role-cue clause strictly after premises (`BL-031`)
    answer_prefix: str  # Final colon prefix, e.g. "Destination:" or "Verdict:"
    site_char_end_in_closing: dict[str, int]  # site_name -> char offset in `closing_clause` right after token
    pair_twin_trial_id: str | None = None
    withheld_slot_values: dict[str, str] = dataclasses.field(default_factory=dict)

    def render(self, wrapper_name: str = "raw_completion") -> str:
        """Render prompt under `raw_completion` or `chat_no_think_prefill` (`0` trailing whitespace)."""
        user_body = f"{self.premise_prefix_body}\n{self.closing_clause}"
        if wrapper_name == "raw_completion":
            full = f"{user_body}\n{self.answer_prefix}"
        elif wrapper_name == "chat_no_think_prefill":
            full = (
                f"<|im_start|>user\n{user_body}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{self.answer_prefix}"
            )
        else:
            raise ValueError(f"Unknown wrapper_name={wrapper_name!r}; expected {PROMPT_WRAPPERS}")
        assert_no_trailing_whitespace(full)
        return full


@dataclass(frozen=True)
class ResolvedPromptTokens:
    """Tokenized prompt with verified single-token offsets and causal precedence (`BL-031`, `BL-035`)."""

    trial_id: str
    wrapper_name: str
    input_ids: tuple[int, ...]
    premise_end_token_idx: int
    site_token_indices: dict[str, int]

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)


@dataclass(frozen=True)
class SwapPairSpec:
    """Recipient-world surgical intervention specification (`Cohort A` or `Cohort B`, `BL-033`)."""

    pair_id: str
    cohort: str  # "cohort_a_answer_changing" | "cohort_b_answer_invariant"
    world_id: str
    recipient_trial_id: str
    suite: str
    split: str
    stratum: str
    query_type: str
    swap_kind: str  # "source_swap" | "bridge_swap"
    edited_slot_name: str
    edited_pool_name: str
    clean_role_value: str
    alt_role_value: str
    clean_gold_answer: str
    surgical_target_answer: str
    clean_bridge_value: str
    target_bridge_value: str
    bridge_slot_name: str
    bridge_pool_name: str
    nondescendant_slot_name: str
    nondescendant_pool_name: str
    nondescendant_clean_value: str
    unrelated_swap_pair: tuple[str, str]  # exogenous `codes_16` pair for `unrelated_role_swap`
    cue_site_name: str


def _canonical_semantic_signature(
    suite: str,
    stratum: str,
    tables: Mapping[str, Mapping[str, str]],
) -> str:
    payload = {
        "suite": suite,
        "stratum": stratum,
        "tables": {
            t_name: sorted((str(k), str(v)) for k, v in sorted(t_map.items()))
            for t_name, t_map in sorted(tables.items())
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _assign_block_splits(
    master_seed: int,
    suite: str,
    stratum: str,
    block_id: int,
    counts: Mapping[str, int],
) -> list[str]:
    labels: list[str] = []
    for sp in ALL_SPLITS:
        labels.extend([sp] * int(counts[sp]))
    gen = _rng(master_seed, "block_split", suite, stratum, block_id)
    perm = gen.permutation(len(labels))
    return [labels[int(i)] for i in perm]


def _deal_distinct_groups(
    bag: Sequence[str],
    n_groups: int,
    group_size: int,
    gen: np.random.Generator,
) -> list[list[str]]:
    """Deterministically partition `bag` (`len == n_groups * group_size`, `max_count <= n_groups`)
    into `n_groups` groups of `group_size` strictly distinct elements via contiguous round-robin."""
    assert len(bag) == n_groups * group_size, f"{len(bag)} != {n_groups}*{group_size}"
    counts = Counter(bag)
    assert max(counts.values(), default=0) <= n_groups, f"max count {max(counts.values())} > {n_groups}"
    # Randomize label order, keep identical labels contiguous, deal `idx % n_groups`
    unique_lbls = list(counts.keys())
    gen.shuffle(unique_lbls)
    ordered: list[str] = []
    for lbl in unique_lbls:
        ordered.extend([lbl] * counts[lbl])
    groups: list[list[str]] = [[] for _ in range(n_groups)]
    for idx, item in enumerate(ordered):
        groups[idx % n_groups].append(item)
    for grp in groups:
        assert len(set(grp)) == group_size
        gen.shuffle(grp)
    gen.shuffle(groups)
    return groups


def _make_balanced_label_stream(
    pool: Sequence[str],
    total_needed: int,
    gen: np.random.Generator,
) -> list[str]:
    """Generate `total_needed` labels where every label in `pool` appears floor or ceil times."""
    k = len(pool)
    out: list[str] = []
    full_cycles = total_needed // k
    rem = total_needed % k
    for _ in range(full_cycles):
        out.extend(pool[int(i)] for i in gen.permutation(k))
    if rem > 0:
        out.extend(pool[int(i)] for i in gen.permutation(k)[:rem])
    return out


def _format_shuffled_tables(
    named_tables: Sequence[tuple[str, Mapping[str, str]]],
    gen: np.random.Generator,
) -> str:
    order = gen.permutation(len(named_tables))
    blocks: list[str] = []
    for idx in order:
        header, mapping = named_tables[int(idx)]
        items = list(mapping.items())
        row_perm = gen.permutation(len(items))
        lines = [header]
        for r_i in row_perm:
            lhs, rhs = items[int(r_i)]
            lines.append(f"- {lhs} -> {rhs}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_s1_block_worlds_and_prompts(
    master_seed: int,
    block_id: int,
    seen_signatures: set[str],
    splits: Sequence[str] = ALL_SPLITS,
) -> tuple[list[WorldSpec], list[PromptInstance], list[SwapPairSpec]]:
    """Build `120` `S1` worlds (`30` per stratum) for `block_id` with exact `16`-class balance."""
    stratum_counts = {"dev_fit": 8, "dev_eval": 7, "test_locked": 6, "test_ood": 9}
    # Group indices by split first so within-split Latin-square schedules depend ONLY on `(split, block_id)`
    raw_slots_by_split: dict[str, list[tuple[str, int]]] = {sp: [] for sp in ALL_SPLITS}
    for stratum in S1_STRATA:
        sp_list = _assign_block_splits(master_seed, "S1", stratum, block_id, stratum_counts)
        for local_i, sp in enumerate(sp_list):
            raw_slots_by_split[sp].append((stratum, block_id * 30 + local_i))

    worlds: list[WorldSpec] = []
    prompts: list[PromptInstance] = []
    swaps: list[SwapPairSpec] = []

    for sp in splits:
        entries = raw_slots_by_split[sp]  # 32 fit, 28 eval, 24 locked, 36 ood
        is_ood = sp == "test_ood"
        src_pool_name = "cities_ood_16" if is_ood else "botanicals_16"
        b1_pool_name = "tools_ood_16" if is_ood else "colors_16"
        b2_pool_name = "fabrics_ood_16" if is_ood else "materials_16"
        tgt_pool_name = "landmarks_16"
        dist_pool_name = "animals_16"
        amb_pool_name = "codes_16"

        src_pool = VERIFIED_POOLS[src_pool_name]
        b1_pool = VERIFIED_POOLS[b1_pool_name]
        b2_pool = VERIFIED_POOLS[b2_pool_name]
        tgt_pool = VERIFIED_POOLS[tgt_pool_name]
        dist_pool = VERIFIED_POOLS[dist_pool_name]
        amb_pool = VERIFIED_POOLS[amb_pool_name]

        s_gen = _rng(master_seed, "S1_schedule", sp, block_id)
        bij_entries = [e for e in entries if e[0].endswith("bijective")]
        col_entries = [e for e in entries if e[0].endswith("collision2to1")]
        n_bij = len(bij_entries)  # 16 fit, 14 eval, 12 locked, 18 ood
        n_col = len(col_entries)  # same as n_bij

        # Exact target balance across bij (4 distinct/world) + col (2 collision-pairs x 2/world)!
        # For n_bij=14 (56 bij + 28*2 col = 112 = 7*16): give 12 labels 3 bij + 2*2 col = 7, 4 labels 5 bij + 1*2 col = 7!
        total_q = (n_bij + n_col) * 4
        if total_q % 16 == 0 and n_bij == n_col:
            q_per_lbl = total_q // 16
            m_pairs, r_extra = divmod(2 * n_col, 16)
            perm_lbl = [tgt_pool[int(i)] for i in s_gen.permutation(16)]
            bij_target_bag: list[str] = []
            col_pair_bag: list[str] = []
            for idx_l, lbl in enumerate(perm_lbl):
                p_cnt = m_pairs + (1 if idx_l < r_extra else 0)
                col_pair_bag.extend([lbl] * p_cnt)
                bij_target_bag.extend([lbl] * (q_per_lbl - 2 * p_cnt))
        else:
            bij_target_bag = _make_balanced_label_stream(tgt_pool, n_bij * 4, s_gen)
            col_pair_bag = _make_balanced_label_stream(tgt_pool, n_col * 2, s_gen)

        # Group bij_target_bag into `n_bij` sets of 4 distinct labels, and col_pair_bag into `n_col` sets of 2 distinct labels
        def _pack_distinct_groups(bag: list[str], n_groups: int, group_size: int, _g=s_gen) -> list[list[str]]:
            return _deal_distinct_groups(bag, n_groups, group_size, _g)

        bij_tgt_groups = _pack_distinct_groups(bij_target_bag, n_bij, 4)
        col_tgt_groups = _pack_distinct_groups(col_pair_bag, n_col, 2)
        src_groups = _pack_distinct_groups(
            _make_balanced_label_stream(src_pool, total_q, s_gen), n_bij + n_col, 4
        )
        b1_groups = _pack_distinct_groups(
            _make_balanced_label_stream(b1_pool, total_q, s_gen), n_bij + n_col, 4
        )
        b2_groups = _pack_distinct_groups(
            _make_balanced_label_stream(b2_pool, total_q, s_gen), n_bij + n_col, 4
        )
        b1_alt_groups = _pack_distinct_groups(
            _make_balanced_label_stream(b1_pool, (n_bij + n_col) * 2, s_gen), n_bij + n_col, 2
        )
        amb_stream = _make_balanced_label_stream(amb_pool, n_bij + n_col, s_gen)

        ordered_entries = bij_entries + col_entries
        for w_pos, (stratum, global_idx) in enumerate(ordered_entries):
            is_3hop = stratum.startswith("3hop")
            is_col = stratum.endswith("collision2to1")
            w_id = f"s1_{sp}_b{block_id:02d}_{w_pos:03d}"

            attempt = 0
            while True:
                w_gen = _rng(master_seed, "S1_world", stratum, global_idx, attempt)
                q_srcs = list(src_groups[w_pos])
                q_b1s = list(b1_groups[w_pos])
                q_b2s = list(b2_groups[w_pos])

                other_srcs = [x for x in src_pool if x not in q_srcs]
                w_gen.shuffle(other_srcs)
                act_src = tuple(q_srcs + other_srcs[:4])

                other_b1 = [x for x in b1_pool if x not in q_b1s]
                w_gen.shuffle(other_b1)
                act_b1 = tuple(q_b1s + other_b1[:4])

                other_b2 = [x for x in b2_pool if x not in q_b2s]
                w_gen.shuffle(other_b2)
                act_b2 = tuple(q_b2s + other_b2[:4])

                act_dist = tuple(dist_pool[int(i)] for i in w_gen.permutation(16)[:8])

                f_map = {act_src[i]: act_b1[i] for i in range(8)}
                dist_map = {act_src[i]: act_dist[i] for i in range(8)}

                if not is_col:
                    t_grp = list(bij_tgt_groups[w_pos])
                    other_t = [x for x in tgt_pool if x not in t_grp]
                    w_gen.shuffle(other_t)
                    act_tgt = tuple(t_grp + other_t[:4])
                    if not is_3hop:
                        r_map = {act_b1[i]: act_tgt[i] for i in range(8)}
                        tables = {"f_ab": f_map, "r_bc": r_map, "h_dist": dist_map}
                    else:
                        g_map = {act_b1[i]: act_b2[i] for i in range(8)}
                        r_map = {act_b2[i]: act_tgt[i] for i in range(8)}
                        tables = {"f_ab": f_map, "g_bc": g_map, "r_cd": r_map, "h_dist": dist_map}
                else:
                    pair_t = list(col_tgt_groups[w_pos - n_bij])  # [t0, t1]
                    other_t = [x for x in tgt_pool if x not in pair_t]
                    w_gen.shuffle(other_t)
                    extra_t = other_t[:2]  # 2-to-1 across all 8 rows -> 4 RHS targets
                    act_tgt = tuple([pair_t[0], pair_t[0], pair_t[1], pair_t[1], extra_t[0], extra_t[0], extra_t[1], extra_t[1]])
                    if not is_3hop:
                        r_map = {act_b1[i]: act_tgt[i] for i in range(8)}
                        tables = {"f_ab": f_map, "r_bc": r_map, "h_dist": dist_map}
                    else:
                        g_map = {act_b1[i]: act_b2[i] for i in range(8)}
                        r_map = {act_b2[i]: act_tgt[i] for i in range(8)}
                        tables = {"f_ab": f_map, "g_bc": g_map, "r_cd": r_map, "h_dist": dist_map}

                sig = _canonical_semantic_signature("S1", stratum, tables)
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    break
                attempt += 1

            role_pools = {
                "X_source": src_pool_name,
                "X_bridge_1": b1_pool_name,
                "X_target": tgt_pool_name,
                "X_distractor": dist_pool_name,
                "X_ambient": amb_pool_name,
            }
            active_domains: dict[str, tuple[str, ...]] = {
                "X_source": act_src,
                "X_bridge_1": act_b1,
                "X_target": tuple(dict.fromkeys(act_tgt)),
                "X_distractor": act_dist,
            }
            if is_3hop:
                role_pools["X_bridge_2"] = b2_pool_name
                active_domains["X_bridge_2"] = act_b2

            amb_val = amb_stream[w_pos]
            w_spec = WorldSpec(
                world_id=w_id,
                suite="S1",
                split=sp,
                stratum=stratum,
                block_id=block_id,
                within_split_index=w_pos,
                semantic_world_signature=sig,
                role_pools=role_pools,
                active_domains=active_domains,
                tables=tables,
                ambient_value=amb_val,
                extra={"is_3hop": is_3hop, "is_collision": is_col},
            )
            worlds.append(w_spec)

            # Named tables for prompt presentation
            if not is_3hop:
                named_tbls = [
                    ("Table Alpha-to-Bridge:", tables["f_ab"]),
                    ("Table Bridge-to-Destination:", tables["r_bc"]),
                    ("Table Alpha-to-Animal:", tables["h_dist"]),
                ]
            else:
                named_tbls = [
                    ("Table Alpha-to-Bridge1:", tables["f_ab"]),
                    ("Table Bridge1-to-Bridge2:", tables["g_bc"]),
                    ("Table Bridge2-to-Destination:", tables["r_cd"]),
                    ("Table Alpha-to-Animal:", tables["h_dist"]),
                ]

            p_gen = _rng(master_seed, "S1_prompts", w_id)

            def _eval_s1(a_val: str, _tb=tables, _3h=is_3hop, _av=amb_val) -> dict[str, str]:
                b1 = _tb["f_ab"][a_val]
                d_anim = _tb["h_dist"][a_val]
                if not _3h:
                    tgt = _tb["r_bc"][b1]
                    return {
                        "X_source": a_val,
                        "X_bridge_1": b1,
                        "X_target": tgt,
                        "X_distractor": d_anim,
                        "X_ambient": _av,
                    }
                b2 = _tb["g_bc"][b1]
                tgt = _tb["r_cd"][b2]
                return {
                    "X_source": a_val,
                    "X_bridge_1": b1,
                    "X_bridge_2": b2,
                    "X_target": tgt,
                    "X_distractor": d_anim,
                    "X_ambient": _av,
                }

            silent_slots = ("X_bridge_1", "X_bridge_2") if is_3hop else ("X_bridge_1",)

            # 1) 4 distinct `query_final` prompts
            qf_ids: list[str] = []
            for q_idx in range(4):
                a_val = act_src[q_idx]
                s_vals = _eval_s1(a_val)
                tbl_block = _format_shuffled_tables(named_tbls, p_gen)
                premise = (
                    f"Task: Use only the tables and clue below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_block}\n\n"
                    f"Clue: source = {a_val}."
                )
                closing = f"Trace {a_val} to the final destination."
                end_src = len(f"Trace {a_val}")
                t_id = f"{w_id}_qfinal_{q_idx}"
                qf_ids.append(t_id)
                prompts.append(
                    PromptInstance(
                        trial_id=t_id,
                        world_id=w_id,
                        suite="S1",
                        split=sp,
                        stratum=stratum,
                        query_type="query_final",
                        variant="clean",
                        is_clue_ablated=False,
                        answer_pool_name=tgt_pool_name,
                        answer_candidates=tgt_pool,
                        gold_answer=s_vals["X_target"],
                        slot_values={k: v for k, v in s_vals.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=silent_slots,
                        premise_prefix_body=premise,
                        closing_clause=closing,
                        answer_prefix="Destination:",
                        site_char_end_in_closing={"pos_close_source": end_src},
                    )
                )

            # 2) 2 `query_bridge1` prompts (matching `b1_alt_groups` for balanced bridge1 labels)
            alt_targets_b1 = b1_alt_groups[w_pos]
            used_q_b1: list[int] = []
            for want_b1 in alt_targets_b1:
                found_i = next(
                    (i for i in range(8) if act_b1[i] == want_b1 and i not in used_q_b1),
                    None,
                )
                if found_i is None:
                    found_i = next(i for i in range(8) if i not in used_q_b1)
                used_q_b1.append(found_i)
            for b_q_i, row_i in enumerate(used_q_b1):
                a_val = act_src[row_i]
                s_vals = _eval_s1(a_val)
                tbl_block = _format_shuffled_tables(named_tbls, p_gen)
                premise = (
                    f"Task: Use only the tables and clue below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_block}\n\n"
                    f"Clue: source = {a_val}."
                )
                closing = f"Identify the first hop from {a_val}."
                end_src = len(f"Identify the first hop from {a_val}")
                prompts.append(
                    PromptInstance(
                        trial_id=f"{w_id}_qbridge1_{b_q_i}",
                        world_id=w_id,
                        suite="S1",
                        split=sp,
                        stratum=stratum,
                        query_type="query_bridge1",
                        variant="clean",
                        is_clue_ablated=False,
                        answer_pool_name=b1_pool_name,
                        answer_candidates=b1_pool,
                        gold_answer=s_vals["X_bridge_1"],
                        slot_values={k: v for k, v in s_vals.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=(),
                        premise_prefix_body=premise,
                        closing_clause=closing,
                        answer_prefix="Bridge:",
                        site_char_end_in_closing={"pos_close_source": end_src},
                    )
                )

            # 3) 1 `clue_ablated_final` control ("Clue: source = Unknown.")
            ref_vals = _eval_s1(act_src[0])
            tbl_block_ab = _format_shuffled_tables(named_tbls, p_gen)
            premise_ab = (
                f"Task: Use only the tables and clue below. Reply with one word.\n"
                f"Header: sector = {amb_val}.\n\n{tbl_block_ab}\n\n"
                f"Clue: source = Unknown."
            )
            closing_ab = "Trace Unknown to the final destination."
            end_ab = len("Trace Unknown")
            unresolved_slots: dict[str, str | None] = {
                k: (amb_val if k == "X_ambient" else None) for k in role_pools
            }
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_ablated_final",
                    world_id=w_id,
                    suite="S1",
                    split=sp,
                    stratum=stratum,
                    query_type="query_final",
                    variant="clue_ablated",
                    is_clue_ablated=True,
                    answer_pool_name=tgt_pool_name,
                    answer_candidates=tgt_pool,
                    gold_answer=ref_vals["X_target"],  # nominal reference for chance check
                    slot_values=unresolved_slots,
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=silent_slots,
                    premise_prefix_body=premise_ab,
                    closing_clause=closing_ab,
                    answer_prefix="Destination:",
                    site_char_end_in_closing={"pos_close_source": end_ab},
                    withheld_slot_values=dict(ref_vals),
                )
            )

            # Swap pairs (`BL-033` Cohort A on bijective, Cohort B on collision_2to1)
            unrel_candidates = [c for c in amb_pool if c != amb_val]
            unrel_pair = (amb_val, unrel_candidates[w_pos % len(unrel_candidates)])
            if not is_col:
                for p_i, (i_clean, i_alt) in enumerate(((0, 1), (2, 3))):
                    a_c, a_alt = act_src[i_clean], act_src[i_alt]
                    sv_c, sv_alt = _eval_s1(a_c), _eval_s1(a_alt)
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_src_{p_i}",
                            cohort="cohort_a_answer_changing",
                            world_id=w_id,
                            recipient_trial_id=qf_ids[i_clean],
                            suite="S1",
                            split=sp,
                            stratum=stratum,
                            query_type="query_final",
                            swap_kind="source_swap",
                            edited_slot_name="X_source",
                            edited_pool_name=src_pool_name,
                            clean_role_value=a_c,
                            alt_role_value=a_alt,
                            clean_gold_answer=sv_c["X_target"],
                            surgical_target_answer=sv_alt["X_target"],
                            clean_bridge_value=sv_c["X_bridge_1"],
                            target_bridge_value=sv_alt["X_bridge_1"],
                            bridge_slot_name="X_bridge_1",
                            bridge_pool_name=b1_pool_name,
                            nondescendant_slot_name="X_ambient",
                            nondescendant_pool_name=amb_pool_name,
                            nondescendant_clean_value=amb_val,
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_close_source",
                        )
                    )
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_br1_{p_i}",
                            cohort="cohort_a_answer_changing",
                            world_id=w_id,
                            recipient_trial_id=qf_ids[i_clean],
                            suite="S1",
                            split=sp,
                            stratum=stratum,
                            query_type="query_final",
                            swap_kind="bridge_swap",
                            edited_slot_name="X_bridge_1",
                            edited_pool_name=b1_pool_name,
                            clean_role_value=sv_c["X_bridge_1"],
                            alt_role_value=sv_alt["X_bridge_1"],
                            clean_gold_answer=sv_c["X_target"],
                            surgical_target_answer=sv_alt["X_target"],
                            clean_bridge_value=sv_c["X_bridge_1"],
                            target_bridge_value=sv_alt["X_bridge_1"],
                            bridge_slot_name="X_bridge_1",
                            bridge_pool_name=b1_pool_name,
                            nondescendant_slot_name="X_ambient",
                            nondescendant_pool_name=amb_pool_name,
                            nondescendant_clean_value=amb_val,
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_close_source",
                        )
                    )
            else:
                # Collision pairs (0 <-> 1 share target t0; 2 <-> 3 share target t1!) -> Cohort B!
                for p_i, (i_clean, i_alt) in enumerate(((0, 1), (2, 3))):
                    a_c, a_alt = act_src[i_clean], act_src[i_alt]
                    sv_c, sv_alt = _eval_s1(a_c), _eval_s1(a_alt)
                    assert sv_c["X_target"] == sv_alt["X_target"]
                    assert sv_c["X_bridge_1"] != sv_alt["X_bridge_1"]
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_col_{p_i}",
                            cohort=INVARIANT_COHORT,
                            world_id=w_id,
                            recipient_trial_id=qf_ids[i_clean],
                            suite="S1",
                            split=sp,
                            stratum=stratum,
                            query_type="query_final",
                            swap_kind="source_swap",
                            edited_slot_name="X_source",
                            edited_pool_name=src_pool_name,
                            clean_role_value=a_c,
                            alt_role_value=a_alt,
                            clean_gold_answer=sv_c["X_target"],
                            surgical_target_answer=sv_c["X_target"],
                            clean_bridge_value=sv_c["X_bridge_1"],
                            target_bridge_value=sv_alt["X_bridge_1"],
                            bridge_slot_name="X_bridge_1",
                            bridge_pool_name=b1_pool_name,
                            nondescendant_slot_name="X_ambient",
                            nondescendant_pool_name=amb_pool_name,
                            nondescendant_clean_value=amb_val,
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_close_source",
                        )
                    )

    return worlds, prompts, swaps


def _build_s2_block_worlds_and_prompts(
    master_seed: int,
    block_id: int,
    seen_signatures: set[str],
    splits: Sequence[str] = ALL_SPLITS,
) -> tuple[list[WorldSpec], list[PromptInstance], list[SwapPairSpec]]:
    """Build `160` `S2` Diamond worlds (`40` per stratum) with exact `50/50` agreement & `16`-class support."""
    stratum_counts = {"dev_fit": 10, "dev_eval": 10, "test_locked": 8, "test_ood": 12}
    raw_slots_by_split: dict[str, list[tuple[str, int]]] = {sp: [] for sp in ALL_SPLITS}
    for stratum in S2_STRATA:
        sp_list = _assign_block_splits(master_seed, "S2", stratum, block_id, stratum_counts)
        for local_i, sp in enumerate(sp_list):
            raw_slots_by_split[sp].append((stratum, block_id * 40 + local_i))

    worlds: list[WorldSpec] = []
    prompts: list[PromptInstance] = []
    swaps: list[SwapPairSpec] = []

    for sp in splits:
        entries = raw_slots_by_split[sp]  # 40 fit, 40 eval, 32 locked, 48 ood
        is_ood = sp == "test_ood"
        src_pool_name = "cities_ood_16" if is_ood else "botanicals_16"
        b1_pool_name = "tools_ood_16" if is_ood else "colors_16"
        b2_pool_name = "fabrics_ood_16" if is_ood else "materials_16"
        dest_pool_name = "landmarks_16"
        dist_pool_name = "animals_16"
        amb_pool_name = "codes_16"
        agree_pool_name = "verdicts_equality" if is_ood else "verdicts_agree"

        src_pool = VERIFIED_POOLS[src_pool_name]
        b1_pool = VERIFIED_POOLS[b1_pool_name]
        b2_pool = VERIFIED_POOLS[b2_pool_name]
        dest_pool = VERIFIED_POOLS[dest_pool_name]
        dist_pool = VERIFIED_POOLS[dist_pool_name]
        amb_pool = VERIFIED_POOLS[amb_pool_name]
        agree_pool = VERIFIED_POOLS[agree_pool_name]  # ("Yes", "No") or ("Same", "Different")
        yes_lbl, no_lbl = agree_pool[0], agree_pool[1]

        s_gen = _rng(master_seed, "S2_schedule", sp, block_id)
        cons_entries = [e for e in entries if e[0].startswith("consistent")]
        inc_entries = [e for e in entries if e[0].startswith("inconsistent")]
        n_cons = len(cons_entries)  # 20 fit, 20 eval, 16 locked, 24 ood
        n_inc = len(inc_entries)

        # Build `n_inc` 4-pair disjoint transposition schedules over `dest_pool` so across all `4 * n_inc`
        # affected prompts (80 in fit/eval), BOTH D1 and D2 hit every 16-label landmark exact 5 times!
        # Notice: on a transposition (u <-> w), source 0 gets (D1=w, D2=u) and source 1 gets (D1=u, D2=w)!
        # So EVERY single transposition pair (u, w) contributes {u, w} once to D1 AND {u, w} once to D2!
        # Therefore we simply need `2 * n_inc` pairs (40 pairs = 80 endpoints = 5 per landmark!) partitioned
        # into `n_inc` sets of 2 disjoint pairs (4 distinct landmarks per inconsistent world)!
        from scipy.optimize import linear_sum_assignment

        if n_cons != n_inc:
            raise ValueError(f"Expected n_cons == n_inc in S2 split {sp}, got {n_cons} vs {n_inc}")
        m_half = n_cons
        q_half, r_half = divmod(2 * m_half, 16)
        if r_half not in (0, 8):
            raise ValueError(f"Unexpected 2*m_half mod 16 = {r_half} in S2 split {sp}")
        perm_dest = [dest_pool[int(i)] for i in s_gen.permutation(16)]
        h1_lbls, h2_lbls = perm_dest[:8], perm_dest[8:]
        cnt_h1_a = q_half + (1 if r_half == 8 else 0)
        cnt_h2_a = q_half
        bag_a = [lbl for lbl in h1_lbls for _ in range(cnt_h1_a)] + [lbl for lbl in h2_lbls for _ in range(cnt_h2_a)]
        bag_b = [lbl for lbl in h1_lbls for _ in range(cnt_h2_a)] + [lbl for lbl in h2_lbls for _ in range(cnt_h1_a)]

        pair_a_list = _deal_distinct_groups(bag_a, m_half, 2, s_gen)
        pair_b_list = _deal_distinct_groups(bag_b, m_half, 2, s_gen)
        disjoint_adj = np.array(
            [[int(set(pa).isdisjoint(pb)) for pb in pair_b_list] for pa in pair_a_list],
            dtype=np.int64,
        )
        row_ind, col_ind = linear_sum_assignment(disjoint_adj, maximize=True)
        if int(disjoint_adj[row_ind, col_ind].sum()) != m_half:
            raise RuntimeError(f"Failed to match {m_half} disjoint S2 quads in split {sp}")
        inc_affected_quads = [
            list(pair_a_list[int(r)]) + list(pair_b_list[int(c)])
            for r, c in zip(row_ind, col_ind, strict=True)
        ]
        cons_dest_pairs = _deal_distinct_groups(list(bag_b), n_cons, 2, s_gen)

        amb_stream = _make_balanced_label_stream(amb_pool, n_cons + n_inc, s_gen)
        ordered_entries = cons_entries + inc_entries

        for w_pos, (stratum, global_idx) in enumerate(ordered_entries):
            is_inc = stratum.startswith("inconsistent")
            derange_r = stratum.endswith("_r")
            w_id = f"s2_{sp}_b{block_id:02d}_{w_pos:03d}"

            attempt = 0
            while True:
                w_gen = _rng(master_seed, "S2_world", stratum, global_idx, attempt)
                act_src = tuple(src_pool[int(i)] for i in w_gen.permutation(16)[:8])
                act_b1 = tuple(b1_pool[int(i)] for i in w_gen.permutation(16)[:8])
                act_b2 = tuple(b2_pool[int(i)] for i in w_gen.permutation(16)[:8])
                act_dist = tuple(dist_pool[int(i)] for i in w_gen.permutation(16)[:8])

                if not is_inc:
                    req_d = list(cons_dest_pairs[w_pos])
                    other_d = [x for x in dest_pool if x not in req_d]
                    w_gen.shuffle(other_d)
                    act_dest = tuple(req_d + other_d[:6])
                else:
                    quad = list(inc_affected_quads[w_pos - n_cons])  # [d0, d1, d2, d3]
                    other_d = [x for x in dest_pool if x not in quad]
                    w_gen.shuffle(other_d)
                    act_dest = tuple(quad + other_d[:4])

                f_ab = {act_src[i]: act_b1[i] for i in range(8)}
                g_ac = {act_src[i]: act_b2[i] for i in range(8)}
                h_dist = {act_src[i]: act_dist[i] for i in range(8)}

                # Base consistent closure: r(b1_i) = act_dest[i], s(b2_i) = act_dest[i]
                r_bd1 = {act_b1[i]: act_dest[i] for i in range(8)}
                s_cd2 = {act_b2[i]: act_dest[i] for i in range(8)}

                if is_inc:
                    # Two disjoint transpositions on indices (0 <-> 1) and (2 <-> 3)!
                    # Sources 0..3 become `affected` (`D1 != D2`, No); sources 4..7 remain `unaffected` (`D1 == D2`, Yes)!
                    if derange_r:
                        r_bd1[act_b1[0]], r_bd1[act_b1[1]] = act_dest[1], act_dest[0]
                        r_bd1[act_b1[2]], r_bd1[act_b1[3]] = act_dest[3], act_dest[2]
                    else:
                        # Swap on s so for rows 0,2 we still get matching balanced destination coverage
                        s_cd2[act_b2[0]], s_cd2[act_b2[1]] = act_dest[1], act_dest[0]
                        s_cd2[act_b2[2]], s_cd2[act_b2[3]] = act_dest[3], act_dest[2]

                tables = {
                    "f_ab": f_ab,
                    "g_ac": g_ac,
                    "r_bd1": r_bd1,
                    "s_cd2": s_cd2,
                    "h_dist": h_dist,
                }
                sig = _canonical_semantic_signature("S2", stratum, tables)
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    break
                attempt += 1

            role_pools = {
                "X_source": src_pool_name,
                "X_route1_bridge": b1_pool_name,
                "X_route2_bridge": b2_pool_name,
                "X_route1_dest": dest_pool_name,
                "X_route2_dest": dest_pool_name,
                "X_distractor": dist_pool_name,
                "X_ambient": amb_pool_name,
                "X_agree": agree_pool_name,
            }
            amb_val = amb_stream[w_pos]
            w_spec = WorldSpec(
                world_id=w_id,
                suite="S2",
                split=sp,
                stratum=stratum,
                block_id=block_id,
                within_split_index=w_pos,
                semantic_world_signature=sig,
                role_pools=role_pools,
                active_domains={
                    "X_source": act_src,
                    "X_route1_bridge": act_b1,
                    "X_route2_bridge": act_b2,
                    "X_route1_dest": act_dest,
                    "X_route2_dest": act_dest,
                    "X_distractor": act_dist,
                },
                tables=tables,
                ambient_value=amb_val,
                extra={"is_inconsistent": is_inc, "deranged_route": ("r" if derange_r else "s") if is_inc else "none"},
            )
            worlds.append(w_spec)

            named_tbls = [
                ("Table Route1-StepA:", tables["f_ab"]),
                ("Table Route1-StepB:", tables["r_bd1"]),
                ("Table Route2-StepA:", tables["g_ac"]),
                ("Table Route2-StepB:", tables["s_cd2"]),
                ("Table Source-to-Animal:", tables["h_dist"]),
            ]
            p_gen = _rng(master_seed, "S2_prompts", w_id)

            def _eval_s2(a_val: str, _tb=tables, _yl=yes_lbl, _nl=no_lbl, _av=amb_val) -> dict[str, str]:
                b1 = _tb["f_ab"][a_val]
                b2 = _tb["g_ac"][a_val]
                d1 = _tb["r_bd1"][b1]
                d2 = _tb["s_cd2"][b2]
                ag = _yl if d1 == d2 else _nl
                return {
                    "X_source": a_val,
                    "X_route1_bridge": b1,
                    "X_route2_bridge": b2,
                    "X_route1_dest": d1,
                    "X_route2_dest": d2,
                    "X_distractor": _tb["h_dist"][a_val],
                    "X_ambient": _av,
                    "X_agree": ag,
                }

            def _make_agree_closing(a_val: str, route_order_idx: int, _ood=is_ood) -> tuple[str, dict[str, int]]:
                q_tail = (
                    "Do they match? Answer Yes or No."
                    if not _ood
                    else "Are they the same? Answer Same or Different."
                )
                if route_order_idx % 2 == 0:
                    prefix_r1 = "Compare the final destinations of Route 1"
                    prefix_r2 = "Compare the final destinations of Route 1 and Route 2"
                    prefix_src = f"Compare the final destinations of Route 1 and Route 2 for {a_val}"
                    cl = f"{prefix_src}. {q_tail}"
                else:
                    prefix_r2 = "Compare the final destinations of Route 2"
                    prefix_r1 = "Compare the final destinations of Route 2 and Route 1"
                    prefix_src = f"Compare the final destinations of Route 2 and Route 1 for {a_val}"
                    cl = f"{prefix_src}. {q_tail}"
                return cl, {
                    "pos_route1_cue": len(prefix_r1),
                    "pos_route2_cue": len(prefix_r2),
                    "pos_close_source": len(prefix_src),
                }

            agree_slots = ("X_route1_bridge", "X_route2_bridge", "X_route1_dest", "X_route2_dest")

            # 1) `query_agreement`: 2 sources on consistent; 4 affected (0..3) + 2 unaffected (4..5) on inconsistent
            agree_indices = [0, 1] if not is_inc else [0, 1, 2, 3, 4, 5]
            agree_trial_by_row: dict[int, str] = {}
            for q_ord, r_idx in enumerate(agree_indices):
                a_val = act_src[r_idx]
                sv = _eval_s2(a_val)
                variant_lbl = (
                    "consistent_yes"
                    if not is_inc
                    else ("inconsistent_affected_no" if r_idx < 4 else "inconsistent_unaffected_yes")
                )
                tbl_block = _format_shuffled_tables(named_tbls, p_gen)
                premise = (
                    f"Task: Use only the tables and clue below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_block}\n\n"
                    f"Clue: active source = {a_val}."
                )
                cl, sites = _make_agree_closing(a_val, w_pos + q_ord)
                tid = f"{w_id}_qagree_{r_idx}"
                agree_trial_by_row[r_idx] = tid
                prompts.append(
                    PromptInstance(
                        trial_id=tid,
                        world_id=w_id,
                        suite="S2",
                        split=sp,
                        stratum=stratum,
                        query_type="query_agreement",
                        variant=variant_lbl,
                        is_clue_ablated=False,
                        answer_pool_name=agree_pool_name,
                        answer_candidates=agree_pool,
                        gold_answer=sv["X_agree"],
                        slot_values={k: v for k, v in sv.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=agree_slots,
                        premise_prefix_body=premise,
                        closing_clause=cl,
                        answer_prefix="Verdict:",
                        site_char_end_in_closing=sites,
                    )
                )

            # 2) `query_route1_dest` (2 sources) & `query_route2_dest` (2 sources)
            dest_rows = [0, 1]
            r1_trial_by_row: dict[int, str] = {}
            for r_idx in dest_rows:
                a_val = act_src[r_idx]
                sv = _eval_s2(a_val)
                for r_num, q_type, ans_slot, br_slot in (
                    ("1", "query_route1_dest", "X_route1_dest", "X_route1_bridge"),
                    ("2", "query_route2_dest", "X_route2_dest", "X_route2_bridge"),
                ):
                    tbl_block = _format_shuffled_tables(named_tbls, p_gen)
                    premise = (
                        f"Task: Use only the tables and clue below. Reply with one word.\n"
                        f"Header: sector = {amb_val}.\n\n{tbl_block}\n\n"
                        f"Clue: active source = {a_val}."
                    )
                    p_cue = f"Follow Route {r_num}"
                    p_src = f"Follow Route {r_num} from {a_val}"
                    cl = f"{p_src} to its destination."
                    tid_d = f"{w_id}_{q_type}_{r_idx}"
                    if r_num == "1":
                        r1_trial_by_row[r_idx] = tid_d
                    prompts.append(
                        PromptInstance(
                            trial_id=tid_d,
                            world_id=w_id,
                            suite="S2",
                            split=sp,
                            stratum=stratum,
                            query_type=q_type,
                            variant="clean",
                            is_clue_ablated=False,
                            answer_pool_name=dest_pool_name,
                            answer_candidates=dest_pool,
                            gold_answer=sv[ans_slot],
                            slot_values={k: v for k, v in sv.items()},
                            slot_pools=dict(role_pools),
                            silent_intermediate_slots=(br_slot,),
                            premise_prefix_body=premise,
                            closing_clause=cl,
                            answer_prefix="Destination:",
                            site_char_end_in_closing={
                                f"pos_route{r_num}_cue": len(p_cue),
                                "pos_close_source": len(p_src),
                            },
                        )
                    )

            # 3) 1 `query_ambient` prompt
            sv0 = _eval_s2(act_src[0])
            tbl_block_amb = _format_shuffled_tables(named_tbls, p_gen)
            premise_amb = (
                f"Task: Use only the tables and clue below. Reply with one word.\n"
                f"Header: sector = {amb_val}.\n\n{tbl_block_amb}\n\n"
                f"Clue: active source = {act_src[0]}."
            )
            cl_amb = f"Report the header sector for {act_src[0]}."
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_qambient",
                    world_id=w_id,
                    suite="S2",
                    split=sp,
                    stratum=stratum,
                    query_type="query_ambient",
                    variant="clean",
                    is_clue_ablated=False,
                    answer_pool_name=amb_pool_name,
                    answer_candidates=amb_pool,
                    gold_answer=amb_val,
                    slot_values={k: v for k, v in sv0.items()},
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=(),
                    premise_prefix_body=premise_amb,
                    closing_clause=cl_amb,
                    answer_prefix="Answer:",
                    site_char_end_in_closing={"pos_close_source": len(f"Report the header sector for {act_src[0]}")},
                )
            )

            # 4) 2 `clue_ablated` controls (`query_agreement` + `query_route1_dest`)
            unres_s2: dict[str, str | None] = {
                k: (amb_val if k == "X_ambient" else None) for k in role_pools
            }
            tbl_ab1 = _format_shuffled_tables(named_tbls, p_gen)
            prem_ab1 = (
                f"Task: Use only the tables and clue below. Reply with one word.\n"
                f"Header: sector = {amb_val}.\n\n{tbl_ab1}\n\n"
                f"Clue: active source = Unknown."
            )
            cl_ab1, sites_ab1 = _make_agree_closing("Unknown", w_pos)
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_ablated_agree",
                    world_id=w_id,
                    suite="S2",
                    split=sp,
                    stratum=stratum,
                    query_type="query_agreement",
                    variant="clue_ablated",
                    is_clue_ablated=True,
                    answer_pool_name=agree_pool_name,
                    answer_candidates=agree_pool,
                    gold_answer=sv0["X_agree"],
                    slot_values=dict(unres_s2),
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=agree_slots,
                    premise_prefix_body=prem_ab1,
                    closing_clause=cl_ab1,
                    answer_prefix="Verdict:",
                    site_char_end_in_closing=sites_ab1,
                    withheld_slot_values=dict(sv0),
                )
            )

            tbl_ab2 = _format_shuffled_tables(named_tbls, p_gen)
            prem_ab2 = (
                f"Task: Use only the tables and clue below. Reply with one word.\n"
                f"Header: sector = {amb_val}.\n\n{tbl_ab2}\n\n"
                f"Clue: active source = Unknown."
            )
            cl_ab2 = "Follow Route 1 from Unknown to its destination."
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_ablated_r1dest",
                    world_id=w_id,
                    suite="S2",
                    split=sp,
                    stratum=stratum,
                    query_type="query_route1_dest",
                    variant="clue_ablated",
                    is_clue_ablated=True,
                    answer_pool_name=dest_pool_name,
                    answer_candidates=dest_pool,
                    gold_answer=sv0["X_route1_dest"],
                    slot_values=dict(unres_s2),
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=("X_route1_bridge",),
                    premise_prefix_body=prem_ab2,
                    closing_clause=cl_ab2,
                    answer_prefix="Destination:",
                    site_char_end_in_closing={
                        "pos_route1_cue": len("Follow Route 1"),
                        "pos_close_source": len("Follow Route 1 from Unknown"),
                    },
                    withheld_slot_values=dict(sv0),
                )
            )

            # Swap pairs on consistent `S2` worlds (`BL-033` Cohort A & Cohort B)
            if not is_inc:
                unrel_cands = [c for c in amb_pool if c != amb_val]
                unrel_pair = (amb_val, unrel_cands[w_pos % len(unrel_cands)])
                for p_i, (i_c, i_alt) in enumerate(((0, 1), (1, 0))):
                    a_c, a_alt = act_src[i_c], act_src[i_alt]
                    sv_c, sv_alt = _eval_s2(a_c), _eval_s2(a_alt)
                    # Cohort A1: `query_route1_dest` source swap (`d1 -> d1' != d1`)
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_r1src_{p_i}",
                            cohort="cohort_a_answer_changing",
                            world_id=w_id,
                            recipient_trial_id=r1_trial_by_row[i_c],
                            suite="S2",
                            split=sp,
                            stratum=stratum,
                            query_type="query_route1_dest",
                            swap_kind="source_swap",
                            edited_slot_name="X_source",
                            edited_pool_name=src_pool_name,
                            clean_role_value=a_c,
                            alt_role_value=a_alt,
                            clean_gold_answer=sv_c["X_route1_dest"],
                            surgical_target_answer=sv_alt["X_route1_dest"],
                            clean_bridge_value=sv_c["X_route1_bridge"],
                            target_bridge_value=sv_alt["X_route1_bridge"],
                            bridge_slot_name="X_route1_bridge",
                            bridge_pool_name=b1_pool_name,
                            nondescendant_slot_name="X_ambient",
                            nondescendant_pool_name=amb_pool_name,
                            nondescendant_clean_value=amb_val,
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_close_source",
                        )
                    )
                    # Cohort A2: `query_agreement` surgical Route-1 bridge edit `do(B1 = b1')` (`Yes -> No`! Nondescendant = `X_route2_dest`!)
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_r1br_agree_{p_i}",
                            cohort="cohort_a_answer_changing",
                            world_id=w_id,
                            recipient_trial_id=agree_trial_by_row[i_c],
                            suite="S2",
                            split=sp,
                            stratum=stratum,
                            query_type="query_agreement",
                            swap_kind="bridge_swap",
                            edited_slot_name="X_route1_bridge",
                            edited_pool_name=b1_pool_name,
                            clean_role_value=sv_c["X_route1_bridge"],
                            alt_role_value=sv_alt["X_route1_bridge"],
                            clean_gold_answer=yes_lbl,
                            surgical_target_answer=no_lbl,
                            clean_bridge_value=sv_c["X_route1_dest"],
                            target_bridge_value=sv_alt["X_route1_dest"],
                            bridge_slot_name="X_route1_dest",
                            bridge_pool_name=dest_pool_name,
                            nondescendant_slot_name="X_route2_dest",
                            nondescendant_pool_name=dest_pool_name,
                            nondescendant_clean_value=sv_c["X_route2_dest"],
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_route1_cue",
                        )
                    )
                    # Cohort B: `query_agreement` consistent source swap (`a -> a'`, both routes move, `Verdict = Yes` invariant!)
                    swaps.append(
                        SwapPairSpec(
                            pair_id=f"{w_id}_swap_src_agree_inv_{p_i}",
                            cohort=INVARIANT_COHORT,
                            world_id=w_id,
                            recipient_trial_id=agree_trial_by_row[i_c],
                            suite="S2",
                            split=sp,
                            stratum=stratum,
                            query_type="query_agreement",
                            swap_kind="source_swap",
                            edited_slot_name="X_source",
                            edited_pool_name=src_pool_name,
                            clean_role_value=a_c,
                            alt_role_value=a_alt,
                            clean_gold_answer=yes_lbl,
                            surgical_target_answer=yes_lbl,
                            clean_bridge_value=sv_c["X_route1_dest"],
                            target_bridge_value=sv_alt["X_route1_dest"],
                            bridge_slot_name="X_route1_dest",
                            bridge_pool_name=dest_pool_name,
                            nondescendant_slot_name="X_ambient",
                            nondescendant_pool_name=amb_pool_name,
                            nondescendant_clean_value=amb_val,
                            unrelated_swap_pair=unrel_pair,
                            cue_site_name="pos_close_source",
                        )
                    )

    return worlds, prompts, swaps


def _build_s3_block_worlds_and_prompts(
    master_seed: int,
    block_id: int,
    seen_signatures: set[str],
    splits: Sequence[str] = ALL_SPLITS,
) -> tuple[list[WorldSpec], list[PromptInstance]]:
    """Build `120` `S3` shared-domain role-binding worlds (`30` per stratum) with `50/50` agreement & exact `16`-class support."""
    stratum_counts = {"dev_fit": 8, "dev_eval": 7, "test_locked": 6, "test_ood": 9}
    raw_slots_by_split: dict[str, list[tuple[str, int]]] = {sp: [] for sp in ALL_SPLITS}
    for stratum in S3_STRATA:
        sp_list = _assign_block_splits(master_seed, "S3", stratum, block_id, stratum_counts)
        for local_i, sp in enumerate(sp_list):
            raw_slots_by_split[sp].append((stratum, block_id * 30 + local_i))

    worlds: list[WorldSpec] = []
    prompts: list[PromptInstance] = []

    for sp in splits:
        entries = raw_slots_by_split[sp]  # 32 fit, 28 eval, 24 locked, 36 ood
        n_w = len(entries)
        is_ood = sp == "test_ood"
        ent_pool_name = "agents_16"
        col_pool_name = "fabrics_ood_16" if is_ood else "colors_16"
        item_pool_name = "tools_ood_16" if is_ood else "artifacts_16"
        zone_pool_name = "cities_ood_16" if is_ood else "landmarks_16"
        amb_pool_name = "codes_16"
        agree_pool_name = "verdicts_equality" if is_ood else "verdicts_agree"

        ent_pool = VERIFIED_POOLS[ent_pool_name]
        col_pool = VERIFIED_POOLS[col_pool_name]
        item_pool = VERIFIED_POOLS[item_pool_name]
        zone_pool = VERIFIED_POOLS[zone_pool_name]
        amb_pool = VERIFIED_POOLS[amb_pool_name]
        agree_pool = VERIFIED_POOLS[agree_pool_name]
        yes_lbl, no_lbl = agree_pool[0], agree_pool[1]

        s_gen = _rng(master_seed, "S3_schedule", sp, block_id)
        item_bag = _make_balanced_label_stream(item_pool, n_w * 4, s_gen)
        zone_bag = _make_balanced_label_stream(zone_pool, n_w * 4, s_gen)

        def _pack_quads(bag: list[str], _nw=n_w, _g=s_gen) -> list[list[str]]:
            return _deal_distinct_groups(bag, _nw, 4, _g)

        item_quads = _pack_quads(item_bag)  # [u0, u1, u2, u4] per world -> exact 8/label fit, 7/label eval!
        zone_quads = _pack_quads(zone_bag)  # [z0, z1, z2, z3] per world -> exact 8/label fit, 7/label eval!
        amb_stream = _make_balanced_label_stream(amb_pool, n_w, s_gen)

        for w_pos, (stratum, global_idx) in enumerate(entries):
            decl_rev = stratum.startswith("decl1")
            close_rev = stratum.endswith("close1")
            w_id = f"s3_{sp}_b{block_id:02d}_{w_pos:03d}"

            attempt = 0
            while True:
                w_gen = _rng(master_seed, "S3_world", stratum, global_idx, attempt)
                ents = tuple(ent_pool[int(i)] for i in w_gen.permutation(16)[:3])  # (e1, e2, e3)
                act_cols = tuple(col_pool[int(i)] for i in w_gen.permutation(16)[:8])

                iq = list(item_quads[w_pos])  # [u_same0, u_same1, u_diff0, u_diff1]
                other_u = [x for x in item_pool if x not in iq]
                w_gen.shuffle(other_u)
                # Order 8 items as: [u_same0, u_same1, u_diff0, other0, u_diff1, other1, other2, other3]
                act_items = (iq[0], iq[1], iq[2], other_u[0], iq[3], other_u[1], other_u[2], other_u[3])

                zq = list(zone_quads[w_pos])  # [z0, z1, z2, z3]
                f_ci = {act_cols[i]: act_items[i] for i in range(8)}
                # 2-to-1 zone map `g`: (0,1)->z0, (2,3)->z1, (4,5)->z2, (6,7)->z3
                g_iz = {
                    act_items[0]: zq[0],
                    act_items[1]: zq[0],
                    act_items[2]: zq[1],
                    act_items[3]: zq[1],
                    act_items[4]: zq[2],
                    act_items[5]: zq[2],
                    act_items[6]: zq[3],
                    act_items[7]: zq[3],
                }
                tables = {"f_color_item": f_ci, "g_item_zone": g_iz}
                sig = _canonical_semantic_signature("S3", stratum, tables)
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    break
                attempt += 1

            e1, e2, e3 = ents
            amb_val = amb_stream[w_pos]
            role_pools = {
                "X_e1_color": col_pool_name,
                "X_e2_color": col_pool_name,
                "X_e3_color": col_pool_name,
                "X_e1_item": item_pool_name,
                "X_e2_item": item_pool_name,
                "X_e1_zone": zone_pool_name,
                "X_e2_zone": zone_pool_name,
                "X_e3_zone": zone_pool_name,
                "X_ambient": amb_pool_name,
                "X_agree": agree_pool_name,
            }
            w_spec = WorldSpec(
                world_id=w_id,
                suite="S3",
                split=sp,
                stratum=stratum,
                block_id=block_id,
                within_split_index=w_pos,
                semantic_world_signature=sig,
                role_pools=role_pools,
                active_domains={
                    "X_e1_color": act_cols,
                    "X_e1_item": act_items,
                    "X_e1_zone": tuple(zq),
                    "X_entities": ents,
                },
                tables=tables,
                ambient_value=amb_val,
                extra={"entities": ents, "decl_rev": decl_rev, "close_rev": close_rev},
            )
            worlds.append(w_spec)

            named_tbls = [
                ("Table Attribute-to-Item:", tables["f_color_item"]),
                ("Table Item-to-Zone:", tables["g_item_zone"]),
            ]
            p_gen = _rng(master_seed, "S3_prompts", w_id)

            def _make_assign_line(c1: str, c2: str, c3: str, reverse_e1_e2: bool, _ents=(e1, e2, e3)) -> str:
                _e1, _e2, _e3 = _ents
                if not reverse_e1_e2:
                    return f"Assignments: {_e1} has {c1}, {_e2} has {c2}, {_e3} has {c3}."
                return f"Assignments: {_e2} has {c2}, {_e1} has {c1}, {_e3} has {c3}."

            def _eval_s3(c1: str, c2: str, c3: str, _f=f_ci, _g=g_iz, _av=amb_val, _yl=yes_lbl, _nl=no_lbl) -> dict[str, str]:
                u1, u2, u3 = _f[c1], _f[c2], _f[c3]
                z1, z2, z3 = _g[u1], _g[u2], _g[u3]
                return {
                    "X_e1_color": c1,
                    "X_e2_color": c2,
                    "X_e3_color": c3,
                    "X_e1_item": u1,
                    "X_e2_item": u2,
                    "X_e1_zone": z1,
                    "X_e2_zone": z2,
                    "X_e3_zone": z3,
                    "X_ambient": _av,
                    "X_agree": _yl if z1 == z2 else _nl,
                }

            def _make_pair_closing(rev_close: bool, for_zone_entity: str | None = None, _ood=is_ood, _e1=e1, _e2=e2) -> tuple[str, dict[str, int]]:
                agree_tail = (
                    "Do they match? Answer Yes or No."
                    if not _ood
                    else "Are they in the same zone? Answer Same or Different."
                )
                tail = agree_tail if for_zone_entity is None else f"Resolve the final zone of {for_zone_entity}."
                if not rev_close:
                    p1 = f"Compare the final zones of {_e1}"
                    p2 = f"Compare the final zones of {_e1} and {_e2}"
                    return f"{p2}. {tail}", {"pos_close_e1": len(p1), "pos_close_e2": len(p2)}
                p2 = f"Compare the final zones of {_e2}"
                p1 = f"Compare the final zones of {_e2} and {_e1}"
                return f"{p1}. {tail}", {"pos_close_e1": len(p1), "pos_close_e2": len(p2)}

            # Fix identical shuffled table text for paired `canonical` vs `role_swapped` contrasts so
            # token-ID multisets are 100.00% IDENTICAL (`BL-030` & `BL-035`)!
            tbl_same = _format_shuffled_tables(named_tbls, p_gen)
            tbl_diff = _format_shuffled_tables(named_tbls, p_gen)

            # Pair P_same: colors (0, 1) -> items (iq[0], iq[1]) -> both zq[0] (`Yes`), e3 gets color 6 -> zq[3]
            for v_tag, (c_a, c_b), twin_tag in (
                ("canonical_same", (act_cols[0], act_cols[1]), "role_swapped_same"),
                ("role_swapped_same", (act_cols[1], act_cols[0]), "canonical_same"),
            ):
                sv = _eval_s3(c_a, c_b, act_cols[6])
                prem = (
                    f"Task: Use only the tables and assignments below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_same}\n\n"
                    f"{_make_assign_line(c_a, c_b, act_cols[6], decl_rev)}"
                )
                cl, sites = _make_pair_closing(close_rev, None)
                prompts.append(
                    PromptInstance(
                        trial_id=f"{w_id}_qpair_{v_tag}",
                        world_id=w_id,
                        suite="S3",
                        split=sp,
                        stratum=stratum,
                        query_type="query_pair_agree",
                        variant=v_tag,
                        is_clue_ablated=False,
                        answer_pool_name=agree_pool_name,
                        answer_candidates=agree_pool,
                        gold_answer=sv["X_agree"],
                        slot_values={k: v for k, v in sv.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=("X_e1_item", "X_e2_item", "X_e1_zone", "X_e2_zone"),
                        premise_prefix_body=prem,
                        closing_clause=cl,
                        answer_prefix="Verdict:",
                        site_char_end_in_closing=sites,
                        pair_twin_trial_id=f"{w_id}_qpair_{twin_tag}",
                    )
                )

            # Pair P_diff: colors (2, 4) -> items (iq[2], iq[3]) -> zones (zq[1] != zq[2]) (`No`), e3 gets color 6 -> zq[3]
            for v_tag, (c_a, c_b), twin_tag in (
                ("canonical_diff", (act_cols[2], act_cols[4]), "role_swapped_diff"),
                ("role_swapped_diff", (act_cols[4], act_cols[2]), "canonical_diff"),
            ):
                sv = _eval_s3(c_a, c_b, act_cols[6])
                prem = (
                    f"Task: Use only the tables and assignments below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_diff}\n\n"
                    f"{_make_assign_line(c_a, c_b, act_cols[6], decl_rev)}"
                )
                cl, sites = _make_pair_closing(close_rev, None)
                prompts.append(
                    PromptInstance(
                        trial_id=f"{w_id}_qpair_{v_tag}",
                        world_id=w_id,
                        suite="S3",
                        split=sp,
                        stratum=stratum,
                        query_type="query_pair_agree",
                        variant=v_tag,
                        is_clue_ablated=False,
                        answer_pool_name=agree_pool_name,
                        answer_candidates=agree_pool,
                        gold_answer=sv["X_agree"],
                        slot_values={k: v for k, v in sv.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=("X_e1_item", "X_e2_item", "X_e1_zone", "X_e2_zone"),
                        premise_prefix_body=prem,
                        closing_clause=cl,
                        answer_prefix="Verdict:",
                        site_char_end_in_closing=sites,
                        pair_twin_trial_id=f"{w_id}_qpair_{twin_tag}",
                    )
                )

            # Entity-zone queries:
            # 4 primary balanced queries hitting zq[1], zq[2], zq[0], zq[3] once each (`primary_balanced_*`),
            # plus `mention_reversed_e1` (zq[1]) and `same_value_e1` (zq[0]) = 6 entity-zone prompts!
            tbl_ez = _format_shuffled_tables(named_tbls, p_gen)
            zone_specs = [
                ("primary_canon_e1", (act_cols[2], act_cols[4], act_cols[6]), decl_rev, e1, "X_e1_zone", f"{w_id}_qzone_primary_swap_e1"),
                ("primary_swap_e1", (act_cols[4], act_cols[2], act_cols[6]), decl_rev, e1, "X_e1_zone", f"{w_id}_qzone_primary_canon_e1"),
                ("primary_canon_e2", (act_cols[0], act_cols[1], act_cols[6]), decl_rev, e2, "X_e2_zone", None),
                ("primary_canon_e3", (act_cols[0], act_cols[1], act_cols[6]), decl_rev, e3, "X_e3_zone", None),
                ("mention_reversed_e1", (act_cols[2], act_cols[4], act_cols[6]), not decl_rev, e1, "X_e1_zone", None),
                ("same_value_e1", (act_cols[0], act_cols[0], act_cols[6]), decl_rev, e1, "X_e1_zone", None),
            ]
            for z_tag, (c1, c2, c3), d_rev, ent_q, ans_slot, twin_id in zone_specs:
                sv = _eval_s3(c1, c2, c3)
                prem = (
                    f"Task: Use only the tables and assignments below. Reply with one word.\n"
                    f"Header: sector = {amb_val}.\n\n{tbl_ez}\n\n"
                    f"{_make_assign_line(c1, c2, c3, d_rev)}"
                )
                cl, sites = _make_pair_closing(close_rev, ent_q)
                prompts.append(
                    PromptInstance(
                        trial_id=f"{w_id}_qzone_{z_tag}",
                        world_id=w_id,
                        suite="S3",
                        split=sp,
                        stratum=stratum,
                        query_type="query_entity_zone",
                        variant=z_tag,
                        is_clue_ablated=False,
                        answer_pool_name=zone_pool_name,
                        answer_candidates=zone_pool,
                        gold_answer=sv[ans_slot],
                        slot_values={k: v for k, v in sv.items()},
                        slot_pools=dict(role_pools),
                        silent_intermediate_slots=("X_e1_item", "X_e2_item"),
                        premise_prefix_body=prem,
                        closing_clause=cl,
                        answer_prefix="Zone:",
                        site_char_end_in_closing=sites,
                        pair_twin_trial_id=twin_id,
                    )
                )

            # 2 `clue_ablated` controls (`query_entity_zone` + `query_pair_agree`)
            unres_s3: dict[str, str | None] = {
                k: (amb_val if k == "X_ambient" else None) for k in role_pools
            }
            sv_ref = _eval_s3(act_cols[2], act_cols[4], act_cols[6])
            prem_ab = (
                f"Task: Use only the tables and assignments below. Reply with one word.\n"
                f"Header: sector = {amb_val}.\n\n{tbl_ez}\n\n"
                f"{_make_assign_line('Unknown', 'Unknown', 'Unknown', decl_rev)}"
            )
            cl_z_ab, sites_z_ab = _make_pair_closing(close_rev, e1)
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_ablated_e1zone",
                    world_id=w_id,
                    suite="S3",
                    split=sp,
                    stratum=stratum,
                    query_type="query_entity_zone",
                    variant="clue_ablated",
                    is_clue_ablated=True,
                    answer_pool_name=zone_pool_name,
                    answer_candidates=zone_pool,
                    gold_answer=sv_ref["X_e1_zone"],
                    slot_values=dict(unres_s3),
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=("X_e1_item", "X_e2_item"),
                    premise_prefix_body=prem_ab,
                    closing_clause=cl_z_ab,
                    answer_prefix="Zone:",
                    site_char_end_in_closing=sites_z_ab,
                    withheld_slot_values=dict(sv_ref),
                )
            )
            cl_p_ab, sites_p_ab = _make_pair_closing(close_rev, None)
            prompts.append(
                PromptInstance(
                    trial_id=f"{w_id}_ablated_pair_agree",
                    world_id=w_id,
                    suite="S3",
                    split=sp,
                    stratum=stratum,
                    query_type="query_pair_agree",
                    variant="clue_ablated",
                    is_clue_ablated=True,
                    answer_pool_name=agree_pool_name,
                    answer_candidates=agree_pool,
                    gold_answer=sv_ref["X_agree"],
                    slot_values=dict(unres_s3),
                    slot_pools=dict(role_pools),
                    silent_intermediate_slots=("X_e1_item", "X_e2_item", "X_e1_zone", "X_e2_zone"),
                    premise_prefix_body=prem_ab,
                    closing_clause=cl_p_ab,
                    answer_prefix="Verdict:",
                    site_char_end_in_closing=sites_p_ab,
                    withheld_slot_values=dict(sv_ref),
                )
            )

    return worlds, prompts


@dataclass(frozen=True)
class WorldCatalog:
    """Complete deterministic synthetic benchmark catalog across `S1`–`S3`."""

    master_seed: int | str
    num_blocks: int
    worlds: tuple[WorldSpec, ...]
    prompts: tuple[PromptInstance, ...]
    swap_pairs: tuple[SwapPairSpec, ...]

    def filter_splits(self, allowed_splits: Sequence[str], *, enforce_e0_guard: bool = True) -> WorldCatalog:
        if enforce_e0_guard:
            for sp in allowed_splits:
                guard_e0_split_access(sp)
        allowed = set(allowed_splits)
        if "dev" in allowed:
            allowed.update({"dev_fit", "dev_eval"})
        w_sub = tuple(w for w in self.worlds if w.split in allowed)
        p_sub = tuple(p for p in self.prompts if p.split in allowed)
        s_sub = tuple(s for s in self.swap_pairs if s.split in allowed)
        return WorldCatalog(
            master_seed=self.master_seed,
            num_blocks=self.num_blocks,
            worlds=w_sub,
            prompts=p_sub,
            swap_pairs=s_sub,
        )

    def dataset_sha256(self) -> str:
        payload = {
            "master_seed": self.master_seed,
            "num_blocks": self.num_blocks,
            "worlds": [
                {
                    "world_id": w.world_id,
                    "suite": w.suite,
                    "split": w.split,
                    "stratum": w.stratum,
                    "block_id": w.block_id,
                    "within_split_index": w.within_split_index,
                    "semantic_world_signature": w.semantic_world_signature,
                    "role_pools": dict(sorted(w.role_pools.items())),
                    "active_domains": {k: list(v) for k, v in sorted(w.active_domains.items())},
                    "tables": {
                        t_k: dict(sorted(t_v.items())) for t_k, t_v in sorted(w.tables.items())
                    },
                    "ambient_value": w.ambient_value,
                    "extra": {
                        ek: (list(ev) if isinstance(ev, tuple) else ev)
                        for ek, ev in sorted(w.extra.items())
                    },
                }
                for w in self.worlds
            ],
            "prompts": [
                {
                    "trial_id": p.trial_id,
                    "world_id": p.world_id,
                    "suite": p.suite,
                    "split": p.split,
                    "stratum": p.stratum,
                    "query_type": p.query_type,
                    "variant": p.variant,
                    "is_clue_ablated": p.is_clue_ablated,
                    "answer_pool_name": p.answer_pool_name,
                    "answer_candidates": list(p.answer_candidates),
                    "gold_answer": p.gold_answer,
                    "slot_values": dict(sorted(p.slot_values.items())),
                    "withheld_slot_values": dict(sorted(p.withheld_slot_values.items())),
                    "slot_pools": dict(sorted(p.slot_pools.items())),
                    "silent_intermediate_slots": list(p.silent_intermediate_slots),
                    "premise_prefix_body": p.premise_prefix_body,
                    "closing_clause": p.closing_clause,
                    "answer_prefix": p.answer_prefix,
                    "site_char_end_in_closing": dict(sorted(p.site_char_end_in_closing.items())),
                    "pair_twin_trial_id": p.pair_twin_trial_id,
                }
                for p in self.prompts
            ],
            "swap_pairs": [
                {
                    "pair_id": s.pair_id,
                    "cohort": s.cohort,
                    "world_id": s.world_id,
                    "recipient_trial_id": s.recipient_trial_id,
                    "suite": s.suite,
                    "split": s.split,
                    "stratum": s.stratum,
                    "query_type": s.query_type,
                    "swap_kind": s.swap_kind,
                    "edited_slot_name": s.edited_slot_name,
                    "edited_pool_name": s.edited_pool_name,
                    "clean_role_value": s.clean_role_value,
                    "alt_role_value": s.alt_role_value,
                    "clean_gold_answer": s.clean_gold_answer,
                    "surgical_target_answer": s.surgical_target_answer,
                    "clean_bridge_value": s.clean_bridge_value,
                    "target_bridge_value": s.target_bridge_value,
                    "bridge_slot_name": s.bridge_slot_name,
                    "bridge_pool_name": s.bridge_pool_name,
                    "nondescendant_slot_name": s.nondescendant_slot_name,
                    "nondescendant_pool_name": s.nondescendant_pool_name,
                    "nondescendant_clean_value": s.nondescendant_clean_value,
                    "unrelated_swap_pair": list(s.unrelated_swap_pair),
                    "cue_site_name": s.cue_site_name,
                }
                for s in self.swap_pairs
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def build_world_catalog(
    *, master_seed: int, num_blocks: int = 1, development_only: bool = False
) -> WorldCatalog:
    """Generate `400 * num_blocks` deterministic worlds (`120 S1`, `160 S2`, `120 S3` per block)."""
    if num_blocks < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
    seen_sigs: set[str] = set()
    all_w: list[WorldSpec] = []
    all_p: list[PromptInstance] = []
    all_s: list[SwapPairSpec] = []
    splits = ("dev_fit", "dev_eval") if development_only else ALL_SPLITS
    for b_id in range(num_blocks):
        w1, p1, s1 = _build_s1_block_worlds_and_prompts(master_seed, b_id, seen_sigs, splits)
        w2, p2, s2 = _build_s2_block_worlds_and_prompts(master_seed, b_id, seen_sigs, splits)
        w3, p3 = _build_s3_block_worlds_and_prompts(master_seed, b_id, seen_sigs, splits)
        all_w.extend(w1 + w2 + w3)
        all_p.extend(p1 + p2 + p3)
        all_s.extend(s1 + s2)
    return WorldCatalog(
        master_seed=master_seed,
        num_blocks=num_blocks,
        worlds=tuple(all_w),
        prompts=tuple(all_p),
        swap_pairs=tuple(all_s),
    )


# ---------------------------------------------------------------------------
# Symbolic Premise Oracle, Pairwise Closure Scope & Global Valid-Support LP (`BL-032`)
# ---------------------------------------------------------------------------


def verify_prompt_metalevel_satisfiability(world: WorldSpec, prompt: PromptInstance) -> ConstraintEvaluation:
    """Verify `G_meta` premise satisfiability on active world domains (`|C_x| == 1` when clean)."""
    if world.suite == "S1":
        doms: dict[str, Sequence[str]] = {
            "X_source": world.active_domains["X_source"],
            "X_bridge_1": world.active_domains["X_bridge_1"],
            "X_target": world.active_domains["X_target"],
        }
        f_ab = world.tables["f_ab"]
        factors = [FactorSpec("f_ab", ("X_source", "X_bridge_1"), "structural", lambda t: t[1] == f_ab[t[0]])]
        if world.extra["is_3hop"]:
            doms["X_bridge_2"] = world.active_domains["X_bridge_2"]
            g_bc = world.tables["g_bc"]
            r_cd = world.tables["r_cd"]
            factors.append(FactorSpec("g_bc", ("X_bridge_1", "X_bridge_2"), "structural", lambda t: t[1] == g_bc[t[0]]))
            factors.append(FactorSpec("r_cd", ("X_bridge_2", "X_target"), "structural", lambda t: t[1] == r_cd[t[0]]))
        else:
            r_bc = world.tables["r_bc"]
            factors.append(FactorSpec("r_bc", ("X_bridge_1", "X_target"), "structural", lambda t: t[1] == r_bc[t[0]]))
        if not prompt.is_clue_ablated:
            src_val = str(prompt.slot_values["X_source"])
            factors.append(FactorSpec("clue", ("X_source",), "grounding", lambda t, s=src_val: t[0] == s))
        order, _, valid_mask = check_premise_satisfiability(doms, factors)
        n_val = int(valid_mask.sum())
        return ConstraintEvaluation(
            status="ok" if n_val > 0 else "unsatisfiable_premises",
            num_total_assignments=len(valid_mask),
            num_valid_assignments=n_val,
            observed_variables=order,
            r_min=0.0 if n_val > 0 else None,
            r_max=0.0 if n_val > 0 else None,
            highs_invocations=0,
        )

    if world.suite == "S2":
        agree_pool = VERIFIED_POOLS[world.role_pools["X_agree"]]
        yes_lbl, no_lbl = agree_pool[0], agree_pool[1]
        f_ab, g_ac = world.tables["f_ab"], world.tables["g_ac"]
        r_bd1, s_cd2 = world.tables["r_bd1"], world.tables["s_cd2"]
        # Enumerate over source + verdict (`8 * 2 = 16` tuples) since B1, B2, D1, D2 are deterministic functions of A
        doms_s2: dict[str, Sequence[str]] = {
            "X_source": world.active_domains["X_source"],
            "X_agree": agree_pool,
        }
        factors_s2 = [
            FactorSpec(
                "meta_verdict",
                ("X_source", "X_agree"),
                "structural",
                lambda t: t[1] == (yes_lbl if r_bd1[f_ab[t[0]]] == s_cd2[g_ac[t[0]]] else no_lbl),
            )
        ]
        if not prompt.is_clue_ablated:
            src_val = str(prompt.slot_values["X_source"])
            factors_s2.append(FactorSpec("clue", ("X_source",), "grounding", lambda t, s=src_val: t[0] == s))
        order, _, valid_mask = check_premise_satisfiability(doms_s2, factors_s2)
        n_val = int(valid_mask.sum())
        return ConstraintEvaluation(
            status="ok" if n_val > 0 else "unsatisfiable_premises",
            num_total_assignments=len(valid_mask),
            num_valid_assignments=n_val,
            observed_variables=order,
            r_min=0.0 if n_val > 0 else None,
            r_max=0.0 if n_val > 0 else None,
            highs_invocations=0,
        )

    # S3: enumerate over `(X_e1_color, X_e2_color, X_agree)` (`8 * 8 * 2 = 128` tuples <= 4096)
    agree_pool = VERIFIED_POOLS[world.role_pools["X_agree"]]
    yes_lbl, no_lbl = agree_pool[0], agree_pool[1]
    f_ci, g_iz = world.tables["f_color_item"], world.tables["g_item_zone"]
    doms_s3: dict[str, Sequence[str]] = {
        "X_e1_color": world.active_domains["X_e1_color"],
        "X_e2_color": world.active_domains["X_e1_color"],
        "X_agree": agree_pool,
    }
    factors_s3 = [
        FactorSpec(
            "meta_pair_zone",
            ("X_e1_color", "X_e2_color", "X_agree"),
            "structural",
            lambda t: t[2] == (yes_lbl if g_iz[f_ci[t[0]]] == g_iz[f_ci[t[1]]] else no_lbl),
        )
    ]
    if not prompt.is_clue_ablated:
        c1 = str(prompt.slot_values["X_e1_color"])
        c2 = str(prompt.slot_values["X_e2_color"])
        factors_s3.append(FactorSpec("c1", ("X_e1_color",), "grounding", lambda t, v=c1: t[0] == v))
        factors_s3.append(FactorSpec("c2", ("X_e2_color",), "grounding", lambda t, v=c2: t[0] == v))
    order, _, valid_mask = check_premise_satisfiability(doms_s3, factors_s3)
    n_val = int(valid_mask.sum())
    return ConstraintEvaluation(
        status="ok" if n_val > 0 else "unsatisfiable_premises",
        num_total_assignments=len(valid_mask),
        num_valid_assignments=n_val,
        observed_variables=order,
        r_min=0.0 if n_val > 0 else None,
        r_max=0.0 if n_val > 0 else None,
        highs_invocations=0,
    )


def build_unanchored_valid_global_assignments(world: WorldSpec) -> list[dict[str, str]]:
    """Topological table join producing exact unanchored global tuples (`8` for `S1`/`S2`, `64` for `S3`)."""
    out: list[dict[str, str]] = []
    if world.suite == "S1":
        for a in world.active_domains["X_source"]:
            b1 = world.tables["f_ab"][a]
            row = {"X_source": a, "X_bridge_1": b1, "X_distractor": world.tables["h_dist"][a]}
            if world.extra["is_3hop"]:
                b2 = world.tables["g_bc"][b1]
                row["X_bridge_2"] = b2
                row["X_target"] = world.tables["r_cd"][b2]
            else:
                row["X_target"] = world.tables["r_bc"][b1]
            out.append(row)
        return out

    if world.suite == "S2":
        agree_pool = VERIFIED_POOLS[world.role_pools["X_agree"]]
        yes_lbl, no_lbl = agree_pool[0], agree_pool[1]
        for a in world.active_domains["X_source"]:
            b1 = world.tables["f_ab"][a]
            b2 = world.tables["g_ac"][a]
            d1 = world.tables["r_bd1"][b1]
            d2 = world.tables["s_cd2"][b2]
            out.append(
                {
                    "X_source": a,
                    "X_route1_bridge": b1,
                    "X_route2_bridge": b2,
                    "X_route1_dest": d1,
                    "X_route2_dest": d2,
                    "X_agree": yes_lbl if d1 == d2 else no_lbl,
                }
            )
        return out

    agree_pool = VERIFIED_POOLS[world.role_pools["X_agree"]]
    yes_lbl, no_lbl = agree_pool[0], agree_pool[1]
    f_ci, g_iz = world.tables["f_color_item"], world.tables["g_item_zone"]
    for c1 in world.active_domains["X_e1_color"]:
        for c2 in world.active_domains["X_e1_color"]:
            u1, u2 = f_ci[c1], f_ci[c2]
            z1, z2 = g_iz[u1], g_iz[u2]
            out.append(
                {
                    "X_e1_color": c1,
                    "X_e2_color": c2,
                    "X_e1_item": u1,
                    "X_e2_item": u2,
                    "X_e1_zone": z1,
                    "X_e2_zone": z2,
                    "X_agree": yes_lbl if z1 == z2 else no_lbl,
                }
            )
    return out


def score_pairwise_equality_closure(
    domain_labels: Sequence[str],
    marginal_1: Mapping[str, float],
    marginal_2: Mapping[str, float],
    *,
    tv_eps_1: float = 0.0,
    tv_eps_2: float = 0.0,
) -> ConstraintEvaluation:
    """Exact `[R_min, R_max]` on `2`-slot equality scope `G_eq` (`256` tuples for `16`-label domains)."""
    vdoms = {"D1": tuple(domain_labels), "D2": tuple(domain_labels)}
    eq_f = FactorSpec("route_equality", ("D1", "D2"), "structural", lambda t: t[0] == t[1])
    eps = {"D1": tv_eps_1, "D2": tv_eps_2} if (tv_eps_1 > 0.0 or tv_eps_2 > 0.0) else None
    ev = compute_lp_compatibility_bounds(
        vdoms, [eq_f], {"D1": marginal_1, "D2": marginal_2}, tv_epsilons=eps
    )
    if eps is None and ev.status == "ok" and ev.r_min is not None and ev.r_max is not None:
        cf_rmin, cf_rmax = compute_pairwise_equality_frechet_bounds(
            domain_labels, marginal_1, marginal_2
        )
        if abs(ev.r_min - cf_rmin) > 1e-7 or abs(ev.r_max - cf_rmax) > 1e-7:
            raise RuntimeError(
                f"Pairwise equality HiGHS LP diverged from closed-form Fréchet bounds: "
                f"LP=({ev.r_min:.9f}, {ev.r_max:.9f}) vs closed_form=({cf_rmin:.9f}, {cf_rmax:.9f})"
            )
    return ev


def score_global_world_coherence(
    world: WorldSpec,
    observed_marginals: Mapping[str, Mapping[str, float]],
    *,
    tv_epsilons: Mapping[str, float] | None = None,
) -> ValidSupportLPEvaluation:
    """Tractable exact global `R_min` over unanchored world configurations (`BL-032`)."""
    valid_tuples = build_unanchored_valid_global_assignments(world)
    if not valid_tuples:
        raise RuntimeError(f"World {world.world_id} produced 0 unanchored valid tuples")
    var_doms = {
        slot: VERIFIED_POOLS[pool_name]
        for slot, pool_name in world.role_pools.items()
        if slot in valid_tuples[0]
    }
    return compute_valid_support_lp_bounds(
        var_doms,
        valid_tuples,
        observed_marginals,
        tv_epsilons=tv_epsilons,
    )


# ---------------------------------------------------------------------------
# Token-Site Resolution & Comprehensive Catalog / Anti-Shortcut Audit (`BL-003`, `BL-030`, `BL-035`)
# ---------------------------------------------------------------------------


def render_two_shot_chat_no_think_prompt(
    target: PromptInstance,
    exemplar_pair: tuple[PromptInstance, PromptInstance],
) -> tuple[str, str, tuple[str, str], tuple[str, str]]:
    """Render `(full_2shot_text, prefix_text_with_trailing_nl, exemplar_world_ids, exemplar_trial_ids)`
    for `E0` (`dev_fit` & `dev_eval` allowed; `test_locked` / `test_ood` blocked; `0` world_id overlap)."""
    guard_e0_split_access(target.split)
    ex_a, ex_b = exemplar_pair
    if ex_a.split != "dev_fit" or ex_b.split != "dev_fit":
        raise PartitionAccessError("Two-shot exemplars must originate strictly from dev_fit")
    if target.world_id in (ex_a.world_id, ex_b.world_id):
        raise ValueError(
            f"Two-shot exemplar world_id collision: target={target.world_id!r} overlaps ({ex_a.world_id!r}, {ex_b.world_id!r})"
        )
    w_parity = int(hashlib.sha256(target.world_id.encode("utf-8")).hexdigest()[:8], 16) % 2
    ordered = (ex_a, ex_b) if w_parity == 0 else (ex_b, ex_a)
    prefix_turns = [
        f"<|im_start|>user\n{ex.premise_prefix_body}\n{ex.closing_clause}<|im_end|>\n"
        f"<|im_start|>assistant\n{ex.answer_prefix} {ex.gold_answer}<|im_end|>"
        for ex in ordered
    ]
    prefix_text = "\n".join(prefix_turns) + "\n"
    target_0shot = target.render("chat_no_think_prefill")
    full_text = prefix_text + target_0shot
    assert_no_trailing_whitespace(full_text)
    return (
        full_text,
        prefix_text,
        (ordered[0].world_id, ordered[1].world_id),
        (ordered[0].trial_id, ordered[1].trial_id),
    )


def resolve_prompt_token_sites(
    tokenizer: Any,
    prompt: PromptInstance,
    wrapper_name: str = "raw_completion",
    *,
    max_seq_len: int = 512,
    two_shot_exemplar_pair: tuple[PromptInstance, PromptInstance] | None = None,
) -> ResolvedPromptTokens:
    """Resolve exact token indices for all structural sites and assert causal precedence (`BL-031`)."""
    if wrapper_name == "chat_no_think_2shot":
        if two_shot_exemplar_pair is None:
            raise ValueError("two_shot_exemplar_pair is required when wrapper_name='chat_no_think_2shot'")
        full_2s, prefix_2s, _, _ = render_two_shot_chat_no_think_prompt(prompt, two_shot_exemplar_pair)
        r0 = resolve_prompt_token_sites(
            tokenizer, prompt, "chat_no_think_prefill", max_seq_len=max_seq_len
        )
        pref_ids = tuple(int(x) for x in tokenizer(prefix_2s, add_special_tokens=False).input_ids)
        full_ids_2s = tuple(int(x) for x in tokenizer(full_2s, add_special_tokens=False).input_ids)
        if len(full_ids_2s) > max_seq_len:
            raise ValueError(
                f"Prompt {prompt.trial_id} (chat_no_think_2shot) seq_len={len(full_ids_2s)} > {max_seq_len}"
            )
        if full_ids_2s != pref_ids + r0.input_ids:
            raise ValueError(
                f"BPE boundary merge between 2-shot exemplar prefix and target prompt on {prompt.trial_id}"
            )
        off = len(pref_ids)
        shifted_sites = {k: off + int(v) for k, v in r0.site_token_indices.items()}
        if min(shifted_sites.values()) <= off:
            raise ValueError(f"Target site index leaked into 2-shot exemplar prefix on {prompt.trial_id}")
        with_ans_2s = tuple(
            int(x) for x in tokenizer(f"{full_2s} {prompt.gold_answer}", add_special_tokens=False).input_ids
        )
        if len(with_ans_2s) != len(full_ids_2s) + 1 or with_ans_2s[: len(full_ids_2s)] != full_ids_2s:
            raise ValueError(
                f"Gold answer {prompt.gold_answer!r} is not a single contextual token after 2-shot {prompt.trial_id}"
            )
        return ResolvedPromptTokens(
            trial_id=prompt.trial_id,
            wrapper_name="chat_no_think_2shot",
            input_ids=full_ids_2s,
            premise_end_token_idx=off + r0.premise_end_token_idx,
            site_token_indices=shifted_sites,
        )

    full_text = prompt.render(wrapper_name)
    full_ids = tuple(int(x) for x in tokenizer(full_text, add_special_tokens=False).input_ids)
    if len(full_ids) > max_seq_len:
        raise ValueError(f"Prompt {prompt.trial_id} ({wrapper_name}) seq_len={len(full_ids)} > {max_seq_len}")

    if wrapper_name == "raw_completion":
        premise_prefix = prompt.premise_prefix_body
        before_closing = f"{prompt.premise_prefix_body}\n"
    else:
        premise_prefix = f"<|im_start|>user\n{prompt.premise_prefix_body}"
        before_closing = f"<|im_start|>user\n{prompt.premise_prefix_body}\n"

    prem_ids = tuple(int(x) for x in tokenizer(premise_prefix, add_special_tokens=False).input_ids)
    if full_ids[: len(prem_ids)] != prem_ids:
        raise ValueError(f"Premise boundary BPE merge detected on {prompt.trial_id} ({wrapper_name})")
    premise_end_idx = len(prem_ids) - 1

    site_indices: dict[str, int] = {}
    for site_name, char_end in prompt.site_char_end_in_closing.items():
        sub_prefix = before_closing + prompt.closing_clause[:char_end]
        sub_ids = tuple(int(x) for x in tokenizer(sub_prefix, add_special_tokens=False).input_ids)
        if full_ids[: len(sub_ids)] != sub_ids:
            raise ValueError(
                f"Site {site_name!r} BPE merge with suffix on {prompt.trial_id} ({wrapper_name})"
            )
        s_idx = len(sub_ids) - 1
        if not (premise_end_idx < s_idx < len(full_ids)):
            raise ValueError(
                f"Causal precedence violated on {prompt.trial_id} site {site_name}: "
                f"premise_end={premise_end_idx}, site_idx={s_idx}, seq_len={len(full_ids)}"
            )
        site_indices[site_name] = s_idx

    final_idx = len(full_ids) - 1
    if not (premise_end_idx < final_idx):
        raise ValueError(f"Final pre-answer token does not follow premises on {prompt.trial_id}")
    site_indices["pos_final_pre_answer"] = final_idx

    # Verify target appends exact 1 token beyond `full_text`
    with_ans_ids = tuple(
        int(x) for x in tokenizer(f"{full_text} {prompt.gold_answer}", add_special_tokens=False).input_ids
    )
    if len(with_ans_ids) != len(full_ids) + 1 or with_ans_ids[: len(full_ids)] != full_ids:
        raise ValueError(
            f"Gold answer {prompt.gold_answer!r} is not a single contextual token after {prompt.trial_id}"
        )

    return ResolvedPromptTokens(
        trial_id=prompt.trial_id,
        wrapper_name=wrapper_name,
        input_ids=full_ids,
        premise_end_token_idx=premise_end_idx,
        site_token_indices=site_indices,
    )


_LANDMARKS_MASK_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in VERIFIED_POOLS["landmarks_16"]) + r")\b"
)
_CLUE_S1_RE = re.compile(r"^Clue: source = ([A-Za-z0-9_]+)\.$", re.MULTILINE)
_CLUE_S2_RE = re.compile(r"^Clue: active source = ([A-Za-z0-9_]+)\.$", re.MULTILINE)
_ASSIGN_S3_RE = re.compile(
    r"^Assignments: ([A-Za-z]+) has ([A-Za-z]+), ([A-Za-z]+) has ([A-Za-z]+), ([A-Za-z]+) has ([A-Za-z]+)\.$",
    re.MULTILINE,
)
_COMPARE_S3_RE = re.compile(r"Compare the final zones of ([A-Za-z]+) and ([A-Za-z]+)\.")
_RESOLVE_S3_RE = re.compile(r"Resolve the final zone of ([A-Za-z]+)\.")


def _parse_rendered_tables(rendered_raw_text: str) -> tuple[tuple[str, ...], dict[str, list[tuple[str, str]]]]:
    """Parse rendered `Table <Header>:` sections and `(lhs, rhs)` rows solely from rendered text."""
    headers: list[str] = []
    tables_by_hdr: dict[str, list[tuple[str, str]]] = {}
    cur_hdr: str | None = None
    for raw_line in rendered_raw_text.splitlines():
        line = raw_line.strip()
        if line.startswith("Table ") and line.endswith(":"):
            cur_hdr = line
            headers.append(cur_hdr)
            tables_by_hdr[cur_hdr] = []
        elif cur_hdr is not None and line.startswith("- ") and " -> " in line:
            lhs, rhs = line[2:].split(" -> ", 1)
            tables_by_hdr[cur_hdr].append((lhs.strip(), rhs.strip()))
        elif not line:
            cur_hdr = None
    return tuple(headers), tables_by_hdr


def _lhs_row_index_str(rows: Sequence[tuple[str, str]], key: str) -> str:
    for idx, (lhs, _rhs) in enumerate(rows):
        if lhs == key:
            return str(idx)
    return "absent"


def _landmarks_rhs_row_bits(rows: Sequence[tuple[str, str]]) -> np.ndarray:
    """Return flattened `16 x 8 = 128`-bit binary vector where `b[k, r] == 1.0` iff
    `VERIFIED_POOLS['landmarks_16'][k]` appears as RHS of rendered row `r` (`F1b`)."""
    landmarks = VERIFIED_POOLS["landmarks_16"]
    lbl_to_idx = {lbl: idx for idx, lbl in enumerate(landmarks)}
    mat = np.zeros((len(landmarks), 8), dtype=np.float32)
    for r_idx, (_lhs, rhs) in enumerate(rows[:8]):
        k_idx = lbl_to_idx.get(rhs)
        if k_idx is not None:
            mat[k_idx, r_idx] = 1.0
    return mat.reshape(-1)


def extract_tier1_prompt_representation(
    rendered_raw_text: str,
    suite: str,
    query_type: str,
) -> tuple[str, dict[str, str]]:
    """Pure rendered-text Tier 1 representation (`F1a`: zero `PromptInstance` metadata;
    `landmarks_16` tokens masked across all 6 populations; LHS clue/entity offsets only)."""
    masked_text = _LANDMARKS_MASK_RE.sub("MASKEDTARGET", rendered_raw_text)
    headers, tables_by_hdr = _parse_rendered_tables(rendered_raw_text)
    feats: dict[str, str] = {"table_order": "|".join(headers)}

    if suite == "S1":
        m_src = _CLUE_S1_RE.search(rendered_raw_text)
        src_tok = m_src.group(1) if m_src else "none"
        first_tbl = tables_by_hdr.get("Table Alpha-to-Bridge:") or tables_by_hdr.get("Table Alpha-to-Bridge1:") or []
        feats["s1_lhs_src_row"] = _lhs_row_index_str(first_tbl, src_tok)
    elif suite == "S2":
        m_src = _CLUE_S2_RE.search(rendered_raw_text)
        src_tok = m_src.group(1) if m_src else "none"
        feats["s2_lhs_r1_row"] = _lhs_row_index_str(tables_by_hdr.get("Table Route1-StepA:", []), src_tok)
        feats["s2_lhs_r2_row"] = _lhs_row_index_str(tables_by_hdr.get("Table Route2-StepA:", []), src_tok)
        if query_type == "query_agreement":
            feats["s2_closing_route_order"] = (
                "r1_first"
                if "Compare the final destinations of Route 1 and Route 2" in rendered_raw_text
                else "r2_first"
            )
    elif suite == "S3":
        m_asg = _ASSIGN_S3_RE.search(rendered_raw_text)
        m_cmp = _COMPARE_S3_RE.search(rendered_raw_text)
        attr_rows = tables_by_hdr.get("Table Attribute-to-Item:", [])
        if m_asg and m_cmp:
            e_a, c_a, e_b, c_b, e_c, c_c = m_asg.groups()
            ent_to_pos = {e_a: "0", e_b: "1", e_c: "2"}
            ent_to_col = {e_a: c_a, e_b: c_b, e_c: c_c}
            first_ent, second_ent = m_cmp.groups()
            feats["s3_compared_pair"] = f"{first_ent}__{second_ent}"
            feats["s3_first_assign_pos"] = ent_to_pos.get(first_ent, "absent")
            feats["s3_second_assign_pos"] = ent_to_pos.get(second_ent, "absent")
            feats["s3_first_color_lhs_row"] = _lhs_row_index_str(attr_rows, ent_to_col.get(first_ent, ""))
            feats["s3_second_color_lhs_row"] = _lhs_row_index_str(attr_rows, ent_to_col.get(second_ent, ""))
            if query_type == "query_entity_zone":
                m_res = _RESOLVE_S3_RE.search(rendered_raw_text)
                q_ent = m_res.group(1) if m_res else ""
                feats["s3_queried_role"] = (
                    "first" if q_ent == first_ent else ("second" if q_ent == second_ent else "third")
                )
                feats["s3_queried_color_lhs_row"] = _lhs_row_index_str(attr_rows, ent_to_col.get(q_ent, ""))

    return masked_text, feats


def extract_tier2_prompt_representation(
    rendered_raw_text: str,
    suite: str,
    query_type: str,
) -> tuple[str, dict[str, str], np.ndarray]:
    """Pure rendered-text Tier 2 representation (`F1a, F1b`: unmasked text + Tier 1 features +
    multi-row `8`-bit `landmarks_16` RHS presence vectors across all 6 populations)."""
    _masked, cat_feats = extract_tier1_prompt_representation(rendered_raw_text, suite, query_type)
    _headers, tables_by_hdr = _parse_rendered_tables(rendered_raw_text)

    if suite == "S1":
        tgt_rows = (
            tables_by_hdr.get("Table Bridge-to-Destination:")
            or tables_by_hdr.get("Table Bridge2-to-Destination:")
            or []
        )
        bits = _landmarks_rhs_row_bits(tgt_rows)
    elif suite == "S2" and query_type == "query_route1_dest":
        bits = _landmarks_rhs_row_bits(tables_by_hdr.get("Table Route1-StepB:", []))
    elif suite == "S2" and query_type == "query_route2_dest":
        bits = _landmarks_rhs_row_bits(tables_by_hdr.get("Table Route2-StepB:", []))
    elif suite == "S2" and query_type == "query_agreement":
        b1 = _landmarks_rhs_row_bits(tables_by_hdr.get("Table Route1-StepB:", []))
        b2 = _landmarks_rhs_row_bits(tables_by_hdr.get("Table Route2-StepB:", []))
        bits = np.concatenate([b1, b2], axis=0)
    elif suite == "S3":
        bits = _landmarks_rhs_row_bits(tables_by_hdr.get("Table Item-to-Zone:", []))
    else:
        bits = np.zeros(128, dtype=np.float32)

    return rendered_raw_text, cat_feats, bits


def _run_grouped_shortcut_cv(
    prompts: Sequence[PromptInstance],
    *,
    tier: int,
    seed: int = 0,
    n_splits: int = 4,
) -> tuple[float, np.ndarray, dict[str, int]]:
    """Run `4`-fold `world_id`-grouped CV fitting all feature transforms strictly on training folds."""
    import scipy.sparse as sp_sparse
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    # Extract representations purely from rendered string (zero metadata access!)
    rendered_texts = [p.render("raw_completion") for p in prompts]
    y = np.array([p.gold_answer for p in prompts])
    groups = np.array([p.world_id for p in prompts])

    if tier == 1:
        reps_1 = [
            extract_tier1_prompt_representation(txt, prompts[i].suite, prompts[i].query_type)
            for i, txt in enumerate(rendered_texts)
        ]
        texts_in = [r[0] for r in reps_1]
        cats_in = [r[1] for r in reps_1]
        bits_mat: np.ndarray | None = None
    elif tier == 2:
        reps_2 = [
            extract_tier2_prompt_representation(txt, prompts[i].suite, prompts[i].query_type)
            for i, txt in enumerate(rendered_texts)
        ]
        texts_in = [r[0] for r in reps_2]
        cats_in = [r[1] for r in reps_2]
        bits_mat = np.vstack([r[2] for r in reps_2]).astype(np.float32)
    else:
        raise ValueError(f"Unsupported shortcut tier={tier}")

    gkf = GroupKFold(n_splits=n_splits)
    preds = np.empty_like(y)
    fold_by_world: dict[str, int] = {}
    dummy_x = np.zeros((len(prompts), 1), dtype=np.float32)

    x_all_txt = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False).fit_transform(texts_in)
    x_all_cat = DictVectorizer(sparse=True).fit_transform(cats_in)
    x_bits_csr = sp_sparse.csr_matrix(bits_mat) if bits_mat is not None else None

    for fold_id, (tr_idx, te_idx) in enumerate(gkf.split(dummy_x, y, groups)):
        for i_te in te_idx:
            fold_by_world[str(groups[i_te])] = int(fold_id)
        nz_txt = np.flatnonzero(x_all_txt[tr_idx].getnnz(axis=0) > 0)
        nz_cat = np.flatnonzero(x_all_cat[tr_idx].getnnz(axis=0) > 0)
        x_tr_txt = x_all_txt[tr_idx][:, nz_txt]
        x_te_txt = x_all_txt[te_idx][:, nz_txt]
        x_tr_cat = x_all_cat[tr_idx][:, nz_cat]
        x_te_cat = x_all_cat[te_idx][:, nz_cat]

        if x_bits_csr is not None:
            x_tr = sp_sparse.hstack([x_tr_txt, x_tr_cat, x_bits_csr[tr_idx]], format="csr")
            x_te = sp_sparse.hstack([x_te_txt, x_te_cat, x_bits_csr[te_idx]], format="csr")
        else:
            x_tr = sp_sparse.hstack([x_tr_txt, x_tr_cat], format="csr")
            x_te = sp_sparse.hstack([x_te_txt, x_te_cat], format="csr")

        clf = LogisticRegression(C=0.5, max_iter=300, random_state=seed)
        clf.fit(x_tr, y[tr_idx])
        preds[te_idx] = clf.predict(x_te)

    return float(balanced_accuracy_score(y, preds)), preds, fold_by_world


def _run_unigram_only_s3_twin_audit(
    zone_twin_prompts: Sequence[PromptInstance],
    *,
    seed: int = 0,
    n_splits: int = 4,
) -> dict[str, Any]:
    """Verify `S3` `query_entity_zone` twin invariants (`two_hit_pairs == 0`, `raw_pair_top1_acc <= 0.5000`)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    texts = [p.render("raw_completion") for p in zone_twin_prompts]
    y = np.array([p.gold_answer for p in zone_twin_prompts])
    groups = np.array([p.world_id for p in zone_twin_prompts])

    gkf = GroupKFold(n_splits=n_splits)
    preds = np.empty_like(y)
    idx_by_tid = {p.trial_id: idx for idx, p in enumerate(zone_twin_prompts)}
    canon_prompts = [p for p in zone_twin_prompts if p.variant == "primary_canon_e1"]

    for tr_idx, te_idx in gkf.split(np.zeros((len(texts), 1)), y, groups):
        vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False)
        x_tr = vec.fit_transform([texts[i] for i in tr_idx])
        x_te = vec.transform([texts[i] for i in te_idx])
        # Verify identical feature vectors within each held-out fold for all twin pairs
        te_pos_map = {int(orig_i): loc_i for loc_i, orig_i in enumerate(te_idx)}
        for cp in canon_prompts:
            ic = idx_by_tid[cp.trial_id]
            isw = idx_by_tid[str(cp.pair_twin_trial_id)]
            if ic in te_pos_map and isw in te_pos_map:
                diff_nnz = int((x_te[te_pos_map[ic]] != x_te[te_pos_map[isw]]).nnz)
                if diff_nnz != 0:
                    raise AssertionError(f"Unigram twin feature mismatch on {cp.trial_id}")
        clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed)
        clf.fit(x_tr, y[tr_idx])
        preds[te_idx] = clf.predict(x_te)

    zero_hit = 0
    one_hit = 0
    two_hit = 0
    for cp in canon_prompts:
        ic = idx_by_tid[cp.trial_id]
        isw = idx_by_tid[str(cp.pair_twin_trial_id)]
        if preds[ic] != preds[isw]:
            raise AssertionError(f"Unigram OOF prediction differed across twin pair {cp.trial_id}")
        hits = int(preds[ic] == y[ic]) + int(preds[isw] == y[isw])
        if hits == 0:
            zero_hit += 1
        elif hits == 1:
            one_hit += 1
        else:
            two_hit += 1

    n_pairs = len(canon_prompts)
    if two_hit != 0:
        raise AssertionError(f"S3 unigram twin audit produced {two_hit} two-hit pairs (must be 0)")
    raw_pair_acc = float(one_hit) / float(2 * n_pairs)
    if raw_pair_acc > 0.5000 + 1e-12:
        raise AssertionError(f"S3 unigram twin raw_pair_top1_acc {raw_pair_acc:.4f} > 0.5000")

    return {
        "n_twin_pairs": n_pairs,
        "zero_hit_pairs": zero_hit,
        "one_hit_pairs": one_hit,
        "two_hit_pairs": two_hit,
        "raw_pair_top1_acc": raw_pair_acc,
        "twin_bal_acc": float(balanced_accuracy_score(y, preds)),
    }


def audit_world_catalog(
    catalog: WorldCatalog,
    *,
    tokenizer: Any | None = None,
    verify_extension_invariance: bool = True,
    run_shallow_classifiers: bool = True,
    max_metalevel_prompts: int | None = None,
) -> dict[str, Any]:
    """Run all `BL-030`–`BL-032`, `BL-035` & `BL-003` catalog invariants (`v5` plan §3)."""
    nb = catalog.num_blocks
    split_counts = Counter((w.suite, w.split) for w in catalog.worlds)
    expected_per_block = {
        ("S1", "dev_fit"): 32, ("S1", "dev_eval"): 28, ("S1", "test_locked"): 24, ("S1", "test_ood"): 36,
        ("S2", "dev_fit"): 40, ("S2", "dev_eval"): 40, ("S2", "test_locked"): 32, ("S2", "test_ood"): 48,
        ("S3", "dev_fit"): 32, ("S3", "dev_eval"): 28, ("S3", "test_locked"): 24, ("S3", "test_ood"): 36,
    }
    for key, base_c in expected_per_block.items():
        if split_counts[key] != base_c * nb:
            raise AssertionError(f"Split count mismatch for {key}: {split_counts[key]} != {base_c * nb}")

    # 1. Zero semantic_world_signature overlap across splits & uniqueness across all worlds
    sigs_by_split: dict[str, set[str]] = {sp: set() for sp in ALL_SPLITS}
    for w in catalog.worlds:
        sigs_by_split[w.split].add(w.semantic_world_signature)
    if sum(len(s) for s in sigs_by_split.values()) != len(catalog.worlds):
        raise AssertionError("Duplicate or cross-split semantic_world_signature detected")

    # 2. Zero cross-split swap/twin links & verify `G_meta` satisfiability + `withheld_slot_values`
    world_by_id = {w.world_id: w for w in catalog.worlds}
    prompt_by_id = {p.trial_id: p for p in catalog.prompts}
    for s in catalog.swap_pairs:
        rec_p = prompt_by_id[s.recipient_trial_id]
        if rec_p.split != s.split or world_by_id[s.world_id].split != s.split:
            raise AssertionError(f"Cross-split swap pair {s.pair_id}")

    clean_for_meta = [p for p in catalog.prompts if not p.is_clue_ablated]
    if max_metalevel_prompts is not None:
        clean_for_meta = clean_for_meta[:max_metalevel_prompts]
    for p in clean_for_meta:
        ev = verify_prompt_metalevel_satisfiability(world_by_id[p.world_id], p)
        if ev.status != "ok" or ev.num_valid_assignments != 1:
            raise AssertionError(f"Metalevel oracle failed on {p.trial_id}: {ev}")

    for p in catalog.prompts:
        if p.is_clue_ablated and not p.withheld_slot_values:
            raise AssertionError(f"Clue-ablated prompt {p.trial_id} missing withheld_slot_values")

    # 3. Exact `50/50` Yes/No priors & exact `16`-class integer support across S1, S2 (Route 1, Route 2, & affected agree), S3
    s2_eval_agree = [p for p in catalog.prompts if p.suite == "S2" and p.split == "dev_eval" and p.query_type == "query_agreement" and not p.is_clue_ablated]
    s2_agree_counts = Counter(p.gold_answer for p in s2_eval_agree)
    if s2_agree_counts != {"Yes": 80 * nb, "No": 80 * nb}:
        raise AssertionError(f"S2 dev_eval agreement imbalance: {dict(s2_agree_counts)}")

    s3_eval_agree = [p for p in catalog.prompts if p.suite == "S3" and p.split == "dev_eval" and p.query_type == "query_pair_agree" and not p.is_clue_ablated]
    s3_agree_counts = Counter(p.gold_answer for p in s3_eval_agree)
    if s3_agree_counts != {"Yes": 56 * nb, "No": 56 * nb}:
        raise AssertionError(f"S3 dev_eval agreement imbalance: {dict(s3_agree_counts)}")

    expected_s2_per_lbl = {"dev_fit": 5 * nb, "dev_eval": 5 * nb, "test_locked": 4 * nb, "test_ood": 6 * nb}
    s2_route_support: dict[str, dict[str, int]] = {}
    for sp, exp_k in expected_s2_per_lbl.items():
        for q_t in ("query_route1_dest", "query_route2_dest"):
            sub = [p for p in catalog.prompts if p.suite == "S2" and p.split == sp and p.query_type == q_t and not p.is_clue_ablated]
            cnts = Counter(p.gold_answer for p in sub)
            if len(cnts) != 16 or any(cnts[lbl] != exp_k for lbl in VERIFIED_POOLS["landmarks_16"]):
                raise AssertionError(f"S2 {sp} {q_t} 16-label imbalance: {dict(cnts)} (expected {exp_k}/label)")
            s2_route_support[f"{sp}:{q_t}"] = dict(sorted(cnts.items()))
        aff = [p for p in catalog.prompts if p.suite == "S2" and p.split == sp and p.variant == "inconsistent_affected_no"]
        for slot_n in ("X_route1_dest", "X_route2_dest"):
            cnts_aff = Counter(str(p.slot_values[slot_n]) for p in aff)
            if len(cnts_aff) != 16 or any(cnts_aff[lbl] != exp_k for lbl in VERIFIED_POOLS["landmarks_16"]):
                raise AssertionError(f"S2 {sp} affected {slot_n} imbalance: {dict(cnts_aff)}")
            s2_route_support[f"{sp}:affected:{slot_n}"] = dict(sorted(cnts_aff.items()))

    # 4. S3 twin census (`360 * nb` unique twin pairs = `120 * nb` zone + `240 * nb` agree; `720 * nb` twin prompts)
    twin_prompts = [p for p in catalog.prompts if p.suite == "S3" and p.pair_twin_trial_id is not None]
    unique_twin_pairs: set[tuple[str, str]] = set()
    zone_twin_pairs = 0
    agree_twin_pairs = 0
    for p in twin_prompts:
        tid_b = str(p.pair_twin_trial_id)
        twin = prompt_by_id[tid_b]
        if twin.pair_twin_trial_id != p.trial_id:
            raise AssertionError(f"Non-reciprocal twin link on {p.trial_id} -> {tid_b}")
        if twin.world_id != p.world_id or twin.query_type != p.query_type:
            raise AssertionError(f"Mismatched world/query on twin {p.trial_id} vs {tid_b}")
        for wrap in PROMPT_WRAPPERS:
            if Counter(p.render(wrap).split()) != Counter(twin.render(wrap).split()):
                raise AssertionError(f"Word multiset mismatch on S3 twin {p.trial_id} vs {tid_b}")
        pair_key = (min(p.trial_id, tid_b), max(p.trial_id, tid_b))
        if pair_key not in unique_twin_pairs:
            unique_twin_pairs.add(pair_key)
            if p.query_type == "query_entity_zone":
                if p.gold_answer == twin.gold_answer:
                    raise AssertionError(f"S3 entity-zone twin {pair_key} must have distinct gold zones")
                zone_twin_pairs += 1
            else:
                agree_twin_pairs += 1

    if len(unique_twin_pairs) != 360 * nb or zone_twin_pairs != 120 * nb or agree_twin_pairs != 240 * nb:
        raise AssertionError(
            f"Unexpected S3 twin census: total={len(unique_twin_pairs)}, zone={zone_twin_pairs}, agree={agree_twin_pairs}"
        )

    # 5. Catalog-extension `400 -> 800` byte-for-byte split & prompt invariance (`BL-030`)
    extension_invariant = False
    if verify_extension_invariance and nb == 1 and isinstance(catalog.master_seed, int):
        ext_cat = build_world_catalog(master_seed=catalog.master_seed, num_blocks=2)
        ext_w_map = {w.world_id: w for w in ext_cat.worlds}
        ext_p_map = {p.trial_id: p for p in ext_cat.prompts}
        for w in catalog.worlds:
            ew = ext_w_map[w.world_id]
            if ew.split != w.split or ew.semantic_world_signature != w.semantic_world_signature:
                raise AssertionError(f"Catalog extension mutated world {w.world_id}")
        for p in catalog.prompts:
            ep = ext_p_map[p.trial_id]
            if ep.render("raw_completion") != p.render("raw_completion"):
                raise AssertionError(f"Catalog extension mutated prompt {p.trial_id}")
        extension_invariant = True

    # 6. Leak-free Two-Tier `world_id`-grouped shortcut audit & population archival (`v5` §3.2)
    shortcut_metrics: dict[str, Any] = {}
    shortcut_populations: dict[str, Any] = {}
    if run_shallow_classifiers:
        dev_clean = [p for p in catalog.prompts if p.split in ("dev_fit", "dev_eval") and not p.is_clue_ablated]
        populations = {
            "S1:query_final": (
                [p for p in dev_clean if p.suite == "S1" and p.query_type == "query_final"],
                0.1025,
                0.2275,
            ),
            "S2:query_route1_dest": (
                [p for p in dev_clean if p.suite == "S2" and p.query_type == "query_route1_dest"],
                0.1025,
                0.1650,
            ),
            "S2:query_route2_dest": (
                [p for p in dev_clean if p.suite == "S2" and p.query_type == "query_route2_dest"],
                0.1025,
                0.1650,
            ),
            "S2:inconsistent_query_agreement": (
                [p for p in dev_clean if p.suite == "S2" and p.query_type == "query_agreement" and p.variant.startswith("inconsistent_")],
                0.5600,
                0.5600,
            ),
            "S3:query_entity_zone": (
                [p for p in dev_clean if p.suite == "S3" and p.query_type == "query_entity_zone"],
                0.1025,
                0.2900,
            ),
            "S3:query_pair_agree": (
                [p for p in dev_clean if p.suite == "S3" and p.query_type == "query_pair_agree"],
                0.5600,
                0.5600,
            ),
        }

        tier1_scores: dict[str, float] = {}
        tier2_scores: dict[str, float] = {}
        for pop_name, (pop_prompts, cut_t1, cut_t2) in populations.items():
            acc_t1, _pr1, folds_map = _run_grouped_shortcut_cv(pop_prompts, tier=1, seed=0, n_splits=4)
            acc_t2, _pr2, _ = _run_grouped_shortcut_cv(pop_prompts, tier=2, seed=0, n_splits=4)
            tier1_scores[pop_name] = acc_t1
            tier2_scores[pop_name] = acc_t2
            if acc_t1 > cut_t1:
                raise AssertionError(f"Tier 1 shortcut {pop_name} = {acc_t1:.4f} exceeded cutoff {cut_t1:.4f}")
            if acc_t2 > cut_t2:
                raise AssertionError(f"Tier 2 shortcut {pop_name} = {acc_t2:.4f} exceeded cutoff {cut_t2:.4f}")
            shortcut_populations[pop_name] = {
                "n_prompts": len(pop_prompts),
                "trial_ids": sorted(p.trial_id for p in pop_prompts),
                "variant_counts": dict(sorted(Counter(p.variant for p in pop_prompts).items())),
                "class_supports": dict(sorted(Counter(p.gold_answer for p in pop_prompts).items())),
                "world_fold_assignments": dict(sorted(folds_map.items())),
                "tier1_cutoff": cut_t1,
                "tier2_cutoff": cut_t2,
            }

        s3_zone_twins_dev = [
            p
            for p in dev_clean
            if p.suite == "S3" and p.query_type == "query_entity_zone" and p.variant in ("primary_canon_e1", "primary_swap_e1")
        ]
        s3_tier2_twin_only, _, _ = _run_grouped_shortcut_cv(s3_zone_twins_dev, tier=2, seed=0, n_splits=4)
        if s3_tier2_twin_only > 0.2900:
            raise AssertionError(f"Tier 2 S3 twin-only zone BalAcc {s3_tier2_twin_only:.4f} > 0.2900")
        s3_unigram_twin = _run_unigram_only_s3_twin_audit(s3_zone_twins_dev, seed=0, n_splits=4)

        shortcut_metrics = {
            "tier1_bal_acc": tier1_scores,
            "tier2_bal_acc": tier2_scores,
            "s3_tier2_twin_only_bal_acc": s3_tier2_twin_only,
            "s3_unigram_twin_audit": s3_unigram_twin,
        }

    # 7. Real/supplied tokenizer structural site & BPE boundary checks (`BL-003`, `BL-031`, `BL-035`)
    tokenizer_summary: dict[str, Any] | None = None
    if tokenizer is not None:
        from jspace.readouts import verify_contextual_domain_tokens
        for pool_name, labels in VERIFIED_POOLS.items():
            verify_contextual_domain_tokens(tokenizer, pool_name, labels, prompt_prefix="Answer:")

        max_len_by_wrapper: dict[str, int] = {w: 0 for w in PROMPT_WRAPPERS}
        resolved_by_key: dict[tuple[str, str], ResolvedPromptTokens] = {}
        for p in catalog.prompts:
            for wrap in PROMPT_WRAPPERS:
                res = resolve_prompt_token_sites(tokenizer, p, wrap, max_seq_len=512)
                resolved_by_key[(p.trial_id, wrap)] = res
                if res.seq_len > max_len_by_wrapper[wrap]:
                    max_len_by_wrapper[wrap] = res.seq_len

        for p in twin_prompts:
            tid_b = str(p.pair_twin_trial_id)
            for wrap in PROMPT_WRAPPERS:
                r1 = resolved_by_key[(p.trial_id, wrap)]
                r2 = resolved_by_key[(tid_b, wrap)]
                if (
                    r1.seq_len != r2.seq_len
                    or Counter(r1.input_ids) != Counter(r2.input_ids)
                    or r1.input_ids == r2.input_ids
                ):
                    raise AssertionError(
                        f"Token-ID multiset/order check failed on S3 twin {p.trial_id} vs {tid_b} ({wrap})"
                    )
        tokenizer_summary = {
            "prompts_verified_per_wrapper": len(catalog.prompts),
            "max_seq_len_by_wrapper": max_len_by_wrapper,
            "s3_unique_twin_pairs_verified": len(unique_twin_pairs),
            "s3_zone_twin_pairs_verified": zone_twin_pairs,
            "s3_agree_twin_pairs_verified": agree_twin_pairs,
            "s3_twin_prompts_verified": len(twin_prompts),
        }

    return {
        "total_worlds": len(catalog.worlds),
        "total_prompts": len(catalog.prompts),
        "total_swap_pairs": len(catalog.swap_pairs),
        "dataset_sha256": catalog.dataset_sha256(),
        "split_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(split_counts.items())},
        "s2_dev_eval_agreement_counts": dict(s2_agree_counts),
        "s3_dev_eval_agreement_counts": dict(s3_agree_counts),
        "s2_route_and_affected_supports": s2_route_support,
        "s3_twin_census": {
            "unique_twin_pairs": len(unique_twin_pairs),
            "entity_zone_twin_pairs": zone_twin_pairs,
            "pair_agree_twin_pairs": agree_twin_pairs,
            "twin_linked_prompts": len(twin_prompts),
        },
        "extension_400_to_800_invariant": extension_invariant,
        "shortcut_metrics": shortcut_metrics,
        "shortcut_populations": shortcut_populations,
        "tokenizer_summary": tokenizer_summary,
    }


REDACTED_MASTER_SEED = "REDACTED_PRIVATE_CUSTODY"


def _world_extra_to_json(extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sorted(extra.items()):
        if isinstance(v, tuple):
            out[k] = {"__tuple__": [list(x) if isinstance(x, tuple) else x for x in v]}
        else:
            out[k] = v
    return out


def _world_extra_from_json(extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in extra.items():
        if isinstance(v, dict) and "__tuple__" in v:
            items = v["__tuple__"]
            out[k] = tuple(tuple(x) if isinstance(x, list) else x for x in items)
        else:
            out[k] = v
    return out


def export_serialized_catalog(
    catalog: WorldCatalog,
    path: Path,
    *,
    redact_master_seed: bool = True,
) -> str:
    """Serialize a `WorldCatalog` (e.g. `dev_fit` + `dev_eval` only) to `.json.gz` and return file SHA-256."""
    if redact_master_seed:
        bad_splits = {w.split for w in catalog.worlds} - {"dev_fit", "dev_eval"}
        if bad_splits:
            raise PartitionAccessError(
                f"Refusing to export non-development splits {sorted(bad_splits)} in public catalog."
            )
    seed_out: int | str = REDACTED_MASTER_SEED if redact_master_seed else catalog.master_seed
    doc = {
        "schema_version": "jspace_serialized_world_catalog_v1",
        "master_seed": seed_out,
        "num_blocks": catalog.num_blocks,
        "worlds": [
            {
                "world_id": w.world_id,
                "suite": w.suite,
                "split": w.split,
                "stratum": w.stratum,
                "block_id": w.block_id,
                "within_split_index": w.within_split_index,
                "semantic_world_signature": w.semantic_world_signature,
                "role_pools": dict(sorted(w.role_pools.items())),
                "active_domains": {k: list(v) for k, v in sorted(w.active_domains.items())},
                "tables": {tk: dict(sorted(tv.items())) for tk, tv in sorted(w.tables.items())},
                "ambient_value": w.ambient_value,
                "extra": _world_extra_to_json(w.extra),
            }
            for w in catalog.worlds
        ],
        "prompts": [
            {
                "trial_id": p.trial_id,
                "world_id": p.world_id,
                "suite": p.suite,
                "split": p.split,
                "stratum": p.stratum,
                "query_type": p.query_type,
                "variant": p.variant,
                "is_clue_ablated": p.is_clue_ablated,
                "answer_pool_name": p.answer_pool_name,
                "answer_candidates": list(p.answer_candidates),
                "gold_answer": p.gold_answer,
                "slot_values": dict(sorted(p.slot_values.items())),
                "withheld_slot_values": dict(sorted(p.withheld_slot_values.items())),
                "slot_pools": dict(sorted(p.slot_pools.items())),
                "silent_intermediate_slots": list(p.silent_intermediate_slots),
                "premise_prefix_body": p.premise_prefix_body,
                "closing_clause": p.closing_clause,
                "answer_prefix": p.answer_prefix,
                "site_char_end_in_closing": dict(sorted(p.site_char_end_in_closing.items())),
                "pair_twin_trial_id": p.pair_twin_trial_id,
            }
            for p in catalog.prompts
        ],
        "swap_pairs": [
            {
                "pair_id": s.pair_id,
                "cohort": s.cohort,
                "world_id": s.world_id,
                "recipient_trial_id": s.recipient_trial_id,
                "suite": s.suite,
                "split": s.split,
                "stratum": s.stratum,
                "query_type": s.query_type,
                "swap_kind": s.swap_kind,
                "edited_slot_name": s.edited_slot_name,
                "edited_pool_name": s.edited_pool_name,
                "clean_role_value": s.clean_role_value,
                "alt_role_value": s.alt_role_value,
                "clean_gold_answer": s.clean_gold_answer,
                "surgical_target_answer": s.surgical_target_answer,
                "clean_bridge_value": s.clean_bridge_value,
                "target_bridge_value": s.target_bridge_value,
                "bridge_slot_name": s.bridge_slot_name,
                "bridge_pool_name": s.bridge_pool_name,
                "nondescendant_slot_name": s.nondescendant_slot_name,
                "nondescendant_pool_name": s.nondescendant_pool_name,
                "nondescendant_clean_value": s.nondescendant_clean_value,
                "unrelated_swap_pair": list(s.unrelated_swap_pair),
                "cue_site_name": s.cue_site_name,
            }
            for s in catalog.swap_pairs
        ],
    }
    raw_json = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), mtime=0) as gz:
        gz.write(raw_json)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_serialized_catalog(path: Path, *, expected_sha256: str | None = None) -> WorldCatalog:
    """Load a `.json.gz` or `.json` serialized `WorldCatalog` and optionally verify file SHA-256."""
    raw_bytes = path.read_bytes()
    if expected_sha256 is not None:
        got = hashlib.sha256(raw_bytes).hexdigest()
        if got != expected_sha256:
            raise ValueError(f"Catalog SHA-256 mismatch for {path}: expected {expected_sha256}, got {got}")
    text = gzip.decompress(raw_bytes).decode("utf-8") if path.suffix == ".gz" else raw_bytes.decode("utf-8")
    doc = json.loads(text)
    if doc.get("schema_version") != "jspace_serialized_world_catalog_v1":
        raise ValueError(f"Unsupported catalog schema_version={doc.get('schema_version')!r}")
    worlds = tuple(
        WorldSpec(
            world_id=w["world_id"],
            suite=w["suite"],
            split=w["split"],
            stratum=w["stratum"],
            block_id=int(w["block_id"]),
            within_split_index=int(w["within_split_index"]),
            semantic_world_signature=w["semantic_world_signature"],
            role_pools=dict(w["role_pools"]),
            active_domains={k: tuple(v) for k, v in w["active_domains"].items()},
            tables={tk: dict(tv) for tk, tv in w["tables"].items()},
            ambient_value=w["ambient_value"],
            extra=_world_extra_from_json(w["extra"]),
        )
        for w in doc["worlds"]
    )
    prompts = tuple(
        PromptInstance(
            trial_id=p["trial_id"],
            world_id=p["world_id"],
            suite=p["suite"],
            split=p["split"],
            stratum=p["stratum"],
            query_type=p["query_type"],
            variant=p["variant"],
            is_clue_ablated=bool(p["is_clue_ablated"]),
            answer_pool_name=p["answer_pool_name"],
            answer_candidates=tuple(p["answer_candidates"]),
            gold_answer=p["gold_answer"],
            slot_values=dict(p["slot_values"]),
            withheld_slot_values=dict(p["withheld_slot_values"]),
            slot_pools=dict(p["slot_pools"]),
            silent_intermediate_slots=tuple(p["silent_intermediate_slots"]),
            premise_prefix_body=p["premise_prefix_body"],
            closing_clause=p["closing_clause"],
            answer_prefix=p["answer_prefix"],
            site_char_end_in_closing={k: int(v) for k, v in p["site_char_end_in_closing"].items()},
            pair_twin_trial_id=p["pair_twin_trial_id"],
        )
        for p in doc["prompts"]
    )
    swaps = tuple(
        SwapPairSpec(
            pair_id=s["pair_id"],
            cohort=s["cohort"],
            world_id=s["world_id"],
            recipient_trial_id=s["recipient_trial_id"],
            suite=s["suite"],
            split=s["split"],
            stratum=s["stratum"],
            query_type=s["query_type"],
            swap_kind=s["swap_kind"],
            edited_slot_name=s["edited_slot_name"],
            edited_pool_name=s["edited_pool_name"],
            clean_role_value=s["clean_role_value"],
            alt_role_value=s["alt_role_value"],
            clean_gold_answer=s["clean_gold_answer"],
            surgical_target_answer=s["surgical_target_answer"],
            clean_bridge_value=s["clean_bridge_value"],
            target_bridge_value=s["target_bridge_value"],
            bridge_slot_name=s["bridge_slot_name"],
            bridge_pool_name=s["bridge_pool_name"],
            nondescendant_slot_name=s["nondescendant_slot_name"],
            nondescendant_pool_name=s["nondescendant_pool_name"],
            nondescendant_clean_value=s["nondescendant_clean_value"],
            unrelated_swap_pair=(s["unrelated_swap_pair"][0], s["unrelated_swap_pair"][1]),
            cue_site_name=s["cue_site_name"],
        )
        for s in doc["swap_pairs"]
    )
    return WorldCatalog(
        master_seed=doc["master_seed"],
        num_blocks=int(doc["num_blocks"]),
        worlds=worlds,
        prompts=prompts,
        swap_pairs=swaps,
    )
