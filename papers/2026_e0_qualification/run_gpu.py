"""Tier 3 GPU/MPS forward-pass verification entrypoint for Paper 1 (Experiment E0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from jspace.paths import REPO_ROOT
from jspace.tasks import load_serialized_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--config",
        type=Path,
        default=here / "configs/p16_e0_qwen36_27b_2shot.yaml",
        help="Sanitized Paper 1 E0 config YAML.",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "mps", "cpu"),
        default="cuda",
        help="Target torch device for forward-pass and hook execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify serialized development catalog, prompt rendering, and pinned model/lens metadata without loading weights.",
    )
    parser.add_argument("--limit-prompts", type=int, default=0, help="Optional cap for smoke testing.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_bytes())
    cat_path = REPO_ROOT / cfg["catalog"]["catalog_file"]
    catalog = load_serialized_catalog(cat_path)
    dev_eval_clean = [p for p in catalog.prompts if p.split == "dev_eval" and not p.is_clue_ablated]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "config": args.config.name,
                    "model_repo": cfg["pins"]["model_repo"],
                    "model_revision_sha": cfg["pins"]["model_revision_sha"],
                    "lens_repo": cfg["pins"]["lens_repo"],
                    "lens_revision_sha": cfg["pins"]["lens_revision_sha"],
                    "dev_worlds": len(catalog.worlds),
                    "dev_prompts": len(catalog.prompts),
                    "dev_eval_clean_prompts": len(dev_eval_clean),
                    "dev_swap_pairs": len(catalog.swap_pairs),
                },
                indent=2,
            )
        )
        return

    import torch

    from jspace.interventions import IdentityNoopIntervention
    from jspace.model_adapter import PrefillOnlyInterventionHooks, load_pinned_hf_lens_model
    from jspace.readouts import (
        extract_batched_behavioral_predictions,
        formatting_token_mask_Bool_V,
        forward_final_position_logits,
        verify_contextual_domain_tokens,
    )

    pins = cfg["pins"]
    rt = load_pinned_hf_lens_model(
        model_repo=pins["model_repo"],
        model_revision_sha=pins["model_revision_sha"],
        tokenizer_repo=pins["tokenizer_repo"],
        tokenizer_revision_sha=pins["tokenizer_revision_sha"],
        lens_repo=pins["lens_repo"],
        lens_revision_sha=pins["lens_revision_sha"],
        lens_filename=pins["lens_filename"],
        expected_lens_sha256=pins["lens_sha256"],
        device=args.device,
    )
    fmt_mask = formatting_token_mask_Bool_V(rt.model)
    sample = dev_eval_clean[: args.limit_prompts] if args.limit_prompts > 0 else dev_eval_clean
    correct = 0
    with torch.inference_mode():
        for p in sample:
            dom = verify_contextual_domain_tokens(
                rt.model.tokenizer,
                p.answer_pool_name,
                p.answer_candidates,
                prompt_prefix=p.answer_prefix,
            )
            ids = torch.tensor(
                [rt.model.tokenizer(p.render("chat_no_think_prefill"), add_special_tokens=False).input_ids],
                device=args.device,
            )
            with PrefillOnlyInterventionHooks(rt.model, [IdentityNoopIntervention(layers=[8])]) as _:
                logits = forward_final_position_logits(rt.model, ids)
            pred = extract_batched_behavioral_predictions(
                logits, dom, rt.model.tokenizer, non_semantic_mask_Bool_V=fmt_mask
            )
            correct += int(pred.greedy_matched_labels_M[0] == p.gold_answer)
    print(json.dumps({"evaluated": len(sample), "correct_greedy": correct}, indent=2))


if __name__ == "__main__":
    main()
