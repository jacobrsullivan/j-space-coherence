"""Frozen six-question crossed-route panels for pre-answer bridge readout."""

import hashlib

from jspace.crossed_route import natural_trials, prefix, suffix

QUESTIONS = ("map0", "map1", "map2", "active_source", "sentinel", "named_row")
READOUT_ENDPOINTS = (
    "recipient",
    "source_only",
    "table_only",
    "joint_donor",
    "bridge_twin",
    "binding_ablated",
    "missing_source",
)
ANSWER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def bridge_trials(worlds, demo_seed, *, engineering=False):
    """Keep the named row and all six question suffixes fixed across donors in each world."""
    heads = {
        r["world_id"]: r["prefix"].rsplit("<|im_start|>user\n", 1)[0] + "<|im_start|>user\n"
        for r in natural_trials(worlds, demo_seed)
        if r["endpoint"] == "recipient" and r["challenge"] == "0"
    }
    for w in worlds:
        active, other, sentinel, neutral = w["sources"][:4]
        rows, original_donor = w["upstream"]
        clean, donor = dict(rows), dict(original_donor)
        # Hide two values. Even when a later map exposes the entire color palette,
        # exchanging these two missing bindings leaves an indistinguishable input.
        ablated = {**clean, active: "Unknown", neutral: "Unknown"}
        conditions = [
            ("recipient", "recipient", clean),
            ("source_only", "source_only", clean),
            ("table_only", "recipient", donor),
            ("joint_donor", "source_only", donor),
            ("bridge_twin", "bridge_twin", clean),
            ("binding_ablated", "recipient", ablated),
            ("missing_source", "unknown", clean),
        ]
        if engineering:
            transposed = {**clean, active: clean[neutral], neutral: clean[active]}
            conditions.append(("row_transposition", "recipient", transposed))
        for endpoint, template, mapping in conditions:
            aligned = [[key, mapping[key]] for key, _ in rows]
            view = dict(w, upstream=[aligned, original_donor])
            pre = heads[w["world_id"]] + prefix(view, template)
            source = {
                "recipient": active,
                "source_only": other,
                "bridge_twin": sentinel,
                "unknown": "Unknown",
            }[template]
            bridge = mapping.get(source, "Unknown")
            tails = [
                (suffix(m), "Destination:", dict(m).get(bridge, "Unknown"), "destination")
                for m in w["challenges"]
            ]
            tails += [
                ("\nWhat is the active source?", "Source:", source, "source"),
                (
                    f"\nWhat color does the first table assign to {sentinel}?",
                    "Color:",
                    mapping[sentinel],
                    "color",
                ),
                (
                    f"\nWhat color does the first table assign to {active}?",
                    "Color:",
                    mapping[active],
                    "color",
                ),
            ]
            for q, (question, label, gold, domain) in zip(QUESTIONS, tails, strict=True):
                yield dict(
                    world_id=w["world_id"],
                    endpoint=endpoint,
                    challenge=q,
                    domain=domain,
                    prefix=pre,
                    prompt=pre + question + ANSWER + label,
                    gold=gold,
                    source=source,
                    bridge=bridge,
                )


def locate_name(prefix_text, tokenizer):
    start = prefix_text.rindex("\nActive source: ") + len("\nActive source: ")
    name, rest = prefix_text[start:].split(".\n", 1)
    if rest != "End of first table.":
        raise ValueError("Unexpected active-source field")
    enc = tokenizer(prefix_text, add_special_tokens=False, return_offsets_mapping=True)
    hits = [i for i, (a, b) in enumerate(enc.offset_mapping) if a < start + len(name) and b > start]
    if len(hits) != 1 or tokenizer.decode([enc.input_ids[hits[0]]]).strip() != name:
        raise ValueError(f"Active name must occupy exactly one token: {name}")
    return hits[0], enc.input_ids


def selective_success(answers, targets):
    """Compare a complete set of six in-domain answers. Use None for an abstention."""
    if set(answers) != set(QUESTIONS) or set(targets) != set(QUESTIONS):
        raise ValueError("Six uniquely named responses are required")
    return all(answers[q] is not None and answers[q] == targets[q] for q in QUESTIONS)


def bridge_target(world):
    active, other, sentinel = world["sources"][:3]
    clean, donor = map(dict, world["upstream"])
    color = donor[other]
    return dict(
        zip(
            QUESTIONS,
            [
                *(dict(m)[color] for m in world["challenges"]),
                active,
                clean[sentinel],
                clean[active],
            ],
            strict=True,
        )
    )
