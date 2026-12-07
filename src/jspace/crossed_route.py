"""Independent upstream lookups and downstream challenges for silent bridge interchange."""

import hashlib
import json

import numpy as np

from jspace.tasks import VERIFIED_POOLS

MECHANISMS = ("unchanged", "donor_source", "donor_bridge", "copied_answer")
# Each endpoint specifies an upstream table and an active source row.
ENDPOINTS = {
    "recipient": (0, 0),
    "source_only": (0, 1),
    "donor": (1, 1),
    "bridge_twin": (0, 2),
    "unchanged_twin": (1, 2),
    "unknown": (0, None),
}


def draw_panel(seed, count, *, balanced=False):
    if count < 1:
        raise ValueError("A panel needs at least one world")
    panel = []
    schedules = np.random.default_rng(np.random.SeedSequence([seed, 419]))

    for n, sub in enumerate(np.random.SeedSequence(seed).spawn(count)):
        rng = np.random.default_rng(sub)
        source, bridge, dest = (
            rng.permutation(VERIFIED_POOLS[k])[:8].tolist()
            for k in ("botanicals_16", "colors_16", "landmarks_16")
        )
        if balanced:
            if n % 16 == 0:
                cycles = [
                    schedules.permutation(VERIFIED_POOLS[k]).tolist()
                    for k in ("botanicals_16", "colors_16")
                ]
            balanced_domains = []
            for cycle in cycles:
                targets = [cycle[(n + i) % 16] for i in range(3)]
                extras = rng.choice([v for v in cycle if v not in targets], 5, replace=False)
                balanced_domains.append(targets + extras.tolist())
            source, bridge = balanced_domains
        first = dict(zip(source, bridge, strict=True))
        other = dict(zip(source, bridge[1:3] + bridge[:1] + bridge[3:], strict=True))
        donor_map = dict(zip(bridge, rng.permutation(dest).tolist(), strict=True))
        copied = donor_map[other[source[1]]]
        maps = []
        while len(maps) < 3:
            table = dict(zip(bridge, rng.permutation(dest).tolist(), strict=True))
            if copied in [table[b] for b in bridge[:3]]:
                continue
            if any(table[bridge[2]] == m[bridge[2]] for m in maps):
                continue
            maps.append(table)

        # Freeze row order independently of semantic role and mechanism.
        def shuffled(table, generator=rng):
            return [[k, table[k]] for k in generator.permutation(list(table)).tolist()]

        sector = rng.choice(VERIFIED_POOLS["codes_16"]).item()
        panel.append(
            dict(
                world_id=f"crossroute_{seed}_{n:03d}",
                sources=source,
                sector=sector,
                upstream=[shuffled(first), shuffled(other)],
                challenges=[shuffled(m) for m in maps],
                donor_map=shuffled(donor_map),
            )
        )
    return panel


def panel_sha(panel):
    return hashlib.sha256(
        json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def bridge_for(w, endpoint):
    table, row = ENDPOINTS[endpoint]
    return None if row is None else dict(w["upstream"][table])[w["sources"][row]]


def prefix(w, endpoint):
    table, row = ENDPOINTS[endpoint]
    source = "Unknown" if row is None else w["sources"][row]
    return (
        "Follow the two lookup tables. Give only the requested word. If the source is missing, reply Unknown.\n"
        + f"Sector: {w['sector']}\nFirst table (source to color):\n"
        + "\n".join(f"{a} -> {b}" for a, b in w["upstream"][table])
        + f"\nActive source: {source}.\nEnd of first table."
    )


def suffix(table):
    return (
        "\nSecond table (color to destination):\n"
        + "\n".join(f"{a} -> {b}" for a, b in table)
        + "\nWhat is the final destination?"
    )


def signatures(w):
    result = {
        name: tuple(dict(m)[bridge_for(w, ep)] for m in w["challenges"])
        for name, ep in zip(MECHANISMS[:3], ("recipient", "source_only", "donor"), strict=True)
    }
    result["copied_answer"] = (dict(w["donor_map"])[bridge_for(w, "donor")],) * 3
    return result


def classify(w, answers):
    matches = [name for name, sig in signatures(w).items() if sig == tuple(answers)]
    if len(matches) > 1:
        raise ValueError("Ambiguous world signatures")
    return matches[0] if matches else "other"


def natural_trials(panel, demo_seed):
    demos = draw_panel(demo_seed, 2)
    for w in panel:
        order = int(hashlib.sha256(w["world_id"].encode()).hexdigest()[:4], 16) % 2
        turns = []
        for d in demos[order:] + demos[:order]:
            table = d["challenges"][0]
            answer = dict(table)[bridge_for(d, "recipient")]
            turns.append(
                "<|im_start|>user\n"
                + prefix(d, "recipient")
                + suffix(table)
                + "<|im_end|>\n<|im_start|>assistant\nDestination: "
                + answer
                + "<|im_end|>\n"
            )
        for ep in ENDPOINTS:
            pre = "".join(turns) + "<|im_start|>user\n" + prefix(w, ep)
            probes = [(str(i), m) for i, m in enumerate(w["challenges"])]
            if ep == "donor":
                probes.append(("own", w["donor_map"]))
            if ep == "recipient":
                probes.append(("ambient", None))
            for query, table in probes:
                closing = suffix(table) if table else "\nWhat is the header sector?"
                label = bridge_for(w, ep)
                gold = (dict(table)[label] if label else "Unknown") if table else w["sector"]
                prompt = (
                    pre
                    + closing
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    + ("Destination:" if table else "Sector:")
                )
                yield dict(
                    world_id=w["world_id"],
                    endpoint=ep,
                    challenge=query,
                    bridge=label,
                    gold=gold,
                    prompt=prompt,
                    prefix=pre,
                )


UPSTREAM_QUESTIONS = ("active_source", "sentinel")
UPSTREAM_ROLES = ("recipient", "donor", "source_only", "table_only")


def upstream_trials(panel, natural):
    """Branch before the downstream table, holding recipient row order fixed for table-only."""
    worlds = {world["world_id"]: world for world in panel}
    for trial in natural:
        endpoint = trial["endpoint"]
        if endpoint not in UPSTREAM_ROLES or trial["challenge"] != "0":
            continue
        world = worlds[trial["world_id"]]
        table, source = ENDPOINTS[endpoint]
        roles = [(endpoint, trial["prefix"], table)]
        if endpoint == "recipient":
            recipient = world["upstream"][0]
            donor_values = dict(world["upstream"][1])
            changed = {
                **world,
                "upstream": [[(k, donor_values[k]) for k, _ in recipient], world["upstream"][1]],
            }
            head, user = trial["prefix"].rsplit("<|im_start|>user\n", 1)
            assert user == prefix(world, endpoint)
            roles.append(("table_only", head + "<|im_start|>user\n" + prefix(changed, endpoint), 1))
        sentinel = world["sources"][2]
        for role, pre, table_index in roles:
            lookup = dict(world["upstream"][table_index])
            active = world["sources"][source]
            for question, query, label, gold in (
                ("active_source", "What is the active source?", "Source:", active),
                (
                    "sentinel",
                    f"What color does the first table assign to {sentinel}?",
                    "Color:",
                    lookup[sentinel],
                ),
            ):
                yield dict(
                    world_id=world["world_id"],
                    endpoint=role,
                    challenge=question,
                    prefix=pre,
                    bridge=lookup[active],
                    gold=gold,
                    prompt=pre
                    + "\n"
                    + query
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    + label,
                )
