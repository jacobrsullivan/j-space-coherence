"""Matched early edits and downstream bridge features on assigned S1 and S2 chains."""

import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from jlens.hooks import ActivationRecorder

from jspace.interventions import CoordinateInterchange, NormMatchedRandomIntervention
from jspace.model_adapter import PrefillOnlyInterventionHooks
from jspace.readouts import (
    compute_batched_lens_logits,
    extract_batched_behavioral_predictions,
    extract_batched_candidate_stats,
    forward_final_position_logits,
)

CONDITIONS = ("sham", "targeted", "matched_random")
KEY = ["pair_id", "edit_site", "condition"]


def is_route_assay(cfg):
    assay = cfg.get("assay", "s1_two_hop")
    if assay not in ("s1_two_hop", "s2_route1"):
        raise ValueError(f"Unknown bridge assay {assay}")
    return assay == "s2_route1"


def bridge_conditions(cfg):
    return CONDITIONS + ("unrelated",) if is_route_assay(cfg) else CONDITIONS


def bridge_pairs(swaps, cfg):
    if is_route_assay(cfg):
        pairs = [
            s
            for s in swaps
            if s.suite == "S2"
            and s.query_type == "query_route1_dest"
            and s.swap_kind == "source_swap"
        ]
        by_world = {}
        for s in pairs:
            by_world.setdefault(s.world_id, []).append(s)
        for directions in by_world.values():
            if len(directions) != 2:
                raise ValueError("Expected reciprocal S2 source swaps")
            a, b = directions
            if a.recipient_trial_id == b.recipient_trial_id or any(
                (x.clean_role_value, x.clean_bridge_value, x.clean_gold_answer)
                != (y.alt_role_value, y.target_bridge_value, y.surgical_target_answer)
                for x, y in ((a, b), (b, a))
            ):
                raise ValueError("Mismatched S2 donor and recipient")
        if not pairs:
            raise ValueError("No S2 Route 1 pairs assigned")
        return pairs
    pairs = [s for s in swaps if s.suite == "S1" and s.stratum.startswith("2hop")]
    if {s.cohort for s in pairs} != {"cohort_a_answer_changing", "cohort_b_answer_invariant"}:
        raise ValueError("Prospective S1 bridge assay requires both cohorts")
    return pairs


def planned_sites(resolved, cue_name, cfg):
    cue = resolved.site_token_indices[cue_name]
    final = resolved.seq_len - 1
    sites = {"cue": [cue], "final": [final], "cue_and_final": sorted({cue, final})}
    requested = cfg["edit_sites"]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Expected distinct edit sites")
    return {s: sites[s] for s in requested}


def feature_hash(pair_id, edit_site, condition, labels, features):
    identity = json.dumps(
        [pair_id, edit_site, condition, list(labels)], separators=(",", ":")
    ).encode()
    return hashlib.sha256(identity + np.asarray(features, dtype="<f4").tobytes()).hexdigest()


def capture_bridge_controls(
    item, rt, ids, layers, domains, fmt_mask, cfg, near_parallel, answer_pool
):
    """Run every arm on the same recipient; record the actual hook deltas for each position."""
    sw = item["sw"]
    resolved = item["res_tok"]
    verifier_layer = cfg["verifier_layer"]
    if verifier_layer <= max(layers) or verifier_layer >= rt.model.n_layers:
        raise ValueError("Bridge verifier must be at a downstream unedited layer")
    verifier_site = cfg["verifier_site"]
    verifier_pos = resolved.site_token_indices[verifier_site]
    bridge = domains[sw.bridge_pool_name]
    bases = {layer: item["bases_7L"][layer] for layer in layers}
    rows = []
    for site, positions in planned_sites(resolved, sw.cue_site_name, cfg).items():
        directions = {
            layer: item["unit_rand_early"][layer][[item["early_pos"].index(p) for p in positions]]
            for layer in layers
        }
        target_norms = {}
        for condition in bridge_conditions(cfg):
            if condition == "matched_random":
                op = NormMatchedRandomIntervention(
                    directions, target_norms, per_example_positions=[positions]
                )
            else:
                op = CoordinateInterchange(
                    {layer: item["bases_unrel"][layer] for layer in layers}
                    if condition == "unrelated"
                    else bases,
                    alpha=0.0 if condition == "sham" else cfg["alpha"],
                    per_example_positions=[positions],
                    near_parallel_threshold=near_parallel,
                )
            with (
                PrefillOnlyInterventionHooks(rt.model, [op]) as hooks,
                ActivationRecorder(rt.model.layers, at=[verifier_layer]) as rec,
            ):
                final = forward_final_position_logits(rt.model, ids)
            actual = hooks.last_batch_pos_edit_l2_by_layer
            if condition == "targeted":
                target_norms = {layer: [v.clone() for v in actual[layer]] for layer in layers}
            applied_positions = sorted(op.resolve_edited_positions(0, ids.shape[1]))
            norms = [
                [layer, pos, float(v)]
                for layer in sorted(actual)
                for pos, v in zip(applied_positions, actual[layer][0], strict=True)
            ]
            residual = rec.activations[verifier_layer][:, verifier_pos, :].detach()
            logits = compute_batched_lens_logits(
                rt.model, residual, lens_mode="jpp", layer=verifier_layer, jpp_lens=rt.jpp_lens
            )
            candidates, _, _, mass = extract_batched_candidate_stats(
                logits, bridge, non_semantic_mask_Bool_V=fmt_mask
            )
            features = np.append(candidates[0], mass[0]).astype("float32")
            answer = extract_batched_behavioral_predictions(
                final, domains[answer_pool], rt.model.tokenizer, non_semantic_mask_Bool_V=fmt_mask
            )
            nd, _, _, _ = extract_batched_candidate_stats(
                logits, domains[sw.nondescendant_pool_name], non_semantic_mask_Bool_V=fmt_mask
            )
            rows.append(
                dict(
                    pair_id=sw.pair_id,
                    world_id=sw.world_id,
                    cohort=sw.cohort,
                    recipient=sw.recipient_trial_id,
                    edit_site=site,
                    condition=condition,
                    verifier_layer=verifier_layer,
                    verifier_site=verifier_site,
                    verifier_pos=verifier_pos,
                    measured_norms=json.dumps(norms),
                    domain=list(bridge.labels),
                    features=features.tolist(),
                    feature_hash=feature_hash(sw.pair_id, site, condition, bridge.labels, features),
                    clean_bridge=sw.clean_bridge_value,
                    target_bridge=sw.target_bridge_value,
                    geometry_skipped=item["geom_skip"],
                    answer=answer.greedy_matched_labels_M[0],
                    target_answer=sw.surgical_target_answer,
                    nondescendant=sw.nondescendant_slot_name,
                    nondescendant_logits=nd[0].tolist(),
                )
            )
            if is_route_assay(cfg):
                raw = residual[0].float().cpu().numpy()
                rows[-1]["residual"] = raw.tolist()
                rows[-1]["residual_hash"] = feature_hash(
                    sw.pair_id, site, condition, bridge.labels, raw
                )
    return rows


def score_bridge_controls(directory, assignments, layers, cfg, *, verifier=None):
    """Validate the two persisted tables against the assignment, then score every feature vector."""
    if not all(np.isfinite(cfg[k]) and cfg[k] >= 0 for k in ("norm_rtol", "norm_atol")):
        raise ValueError("Expected finite nonnegative norm tolerances")
    route = is_route_assay(cfg)
    if verifier is not None:
        spec = {
            "layer": cfg["verifier_layer"],
            "site": cfg["verifier_site"],
            "role": "X_route1_bridge" if route else "X_bridge_1",
        }
        if verifier["feature"] != spec or not 0 <= verifier["tau"] <= 1:
            raise ValueError("Verifier site, feature or threshold mismatch")
        head, tau = verifier["head"], verifier["tau"]
    obs = pd.read_parquet(directory / "bridge_conditions.parquet")
    feats = pd.read_parquet(directory / "bridge_features.parquet")
    expected = {
        (pid, site, cond)
        for pid, assignment in assignments.items()
        for site in assignment["sites"]
        for cond in bridge_conditions(cfg)
    }
    for table in (obs, feats):
        keys = list(table[KEY].itertuples(index=False, name=None))
        if not expected or len(keys) != len(expected) or set(keys) != expected:
            raise ValueError("Incomplete or duplicate bridge conditions/features")
    joined = obs.merge(feats, on=KEY, validate="one_to_one")
    scores = []
    for (pid, site), g in joined.groupby(["pair_id", "edit_site"]):
        assignment = assignments[pid]
        expected_pos = set(itertools.product(layers, assignment["sites"][site]))
        norms = {}
        for r in g.itertuples():
            if (r.recipient, r.cohort, r.verifier_pos, r.verifier_layer, r.verifier_site) != (
                assignment["recipient"],
                assignment["cohort"],
                assignment["verifier_pos"],
                cfg["verifier_layer"],
                cfg["verifier_site"],
            ):
                raise ValueError("Bridge recipient or verifier mismatch")
            triples = json.loads(r.measured_norms)
            current = {(layer, pos): v for layer, pos, v in triples}
            if len(triples) != len(expected_pos) or set(current) != expected_pos:
                raise ValueError("Bridge edit layer or position mismatch")
            norms[r.condition] = np.array([current[k] for k in sorted(expected_pos)])
            v = np.asarray(r.features, dtype=np.float32)
            if (
                tuple(r.domain) != tuple(assignment["domain"])
                or v.shape != (17,)
                or len(set(r.domain)) != 16
                or not np.isfinite(v).all()
                or not 0 <= v[-1] <= 1
                or feature_hash(pid, site, r.condition, r.domain, v) != r.feature_hash
            ):
                raise ValueError("Invalid or misattributed bridge features")
            if route:
                raw = np.asarray(r.residual, dtype=np.float32)
                if (
                    raw.shape != (assignment["residual_width"],)
                    or not np.isfinite(raw).all()
                    or feature_hash(pid, site, r.condition, r.domain, raw) != r.residual_hash
                ):
                    raise ValueError("Invalid or misattributed downstream residual")
            if verifier is None:
                label = r.domain[v[:-1].argmax()]
                covered = None
            else:
                if tuple(r.domain) != head.domain_labels:
                    raise ValueError("Unaligned verifier or missing abstention threshold")
                _, prob, mass = head.predict((raw if route else v)[None, :])
                label = r.domain[prob[0].argmax()]
                covered = bool(mass[0] >= tau)
            scores.append(
                dict(
                    pair_id=pid,
                    edit_site=site,
                    condition=r.condition,
                    predicted_bridge=label,
                    covered=covered,
                )
            )
        if (
            not np.isfinite(list(norms.values())).all()
            or np.any(np.asarray(list(norms.values())) < 0)
            or np.any(norms["sham"] != 0)
        ):
            raise ValueError("Invalid achieved edit norms or nonzero sham")
        if not np.allclose(
            norms["matched_random"], norms["targeted"], rtol=cfg["norm_rtol"], atol=cfg["norm_atol"]
        ):
            raise ValueError("Realized random edit norm mismatch")
    return pd.DataFrame(scores)


def write_bridge_controls(directory, rows, assignments, layers, cfg):
    frame = pd.DataFrame(rows)
    feature_columns = (
        ["domain", "features", "residual"] if is_route_assay(cfg) else ["domain", "features"]
    )
    frame.drop(columns=feature_columns).to_parquet(
        directory / "bridge_conditions.parquet", index=False
    )
    frame[KEY + feature_columns].to_parquet(directory / "bridge_features.parquet", index=False)
    scores = score_bridge_controls(directory, assignments, layers, cfg)
    scores.to_parquet(directory / "bridge_scores.parquet", index=False)
