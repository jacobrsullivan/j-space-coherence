"""Counterfactual bridge/destination crossings with bijective and many-to-one downstream maps."""

from itertools import product

import numpy as np

from jspace.crossed_route import prefix, suffix
from jspace.tasks import VERIFIED_POOLS


def worlds(seed, schedules):
    if schedules < 1:
        raise ValueError("At least one complete schedule is required")
    for block, child in enumerate(np.random.SeedSequence(seed).spawn(schedules)):
        rng = np.random.default_rng(child)
        vocab = [
            rng.permutation(VERIFIED_POOLS[k]).tolist()
            for k in ("botanicals_16", "colors_16", "landmarks_16")
        ]
        for n in range(16):
            pools = []
            for cycle in vocab:
                leading = [cycle[(n + j) % 16] for j in range(3)]
                rest = rng.choice([v for v in cycle if v not in leading], 5, replace=False).tolist()
                pools.append(leading + rest)
            source, color, dest = pools
            so, co = rng.permutation(8), rng.permutation(8)
            upstream = []
            bijective = []
            collision = []
            for shift in range(3):
                upstream.append(
                    [[source[q], color[(q + shift) % 3] if q < 3 else color[q]] for q in so]
                )
                bijective.append(
                    [[color[q], dest[(q + shift) % 3] if q < 3 else dest[q]] for q in co]
                )
                downstream = dest.copy()
                downstream[shift] = downstream[(shift + 1) % 3] = dest[shift]
                downstream[(shift + 2) % 3] = dest[(shift + 1) % 3]
                collision.append([[color[q], downstream[q]] for q in co])
            yield dict(
                world_id=f"postmap_{seed}_{block:02d}_{n:02d}",
                schedule=block,
                sources=source,
                colors=color,
                destinations=dest,
                sector=rng.choice(VERIFIED_POOLS["codes_16"]).item(),
                first=upstream,
                bijective=bijective,
                collision=collision,
            )


def contexts(w):
    for kind, i, j, k in product(("bijective", "collision"), range(3), range(3), range(3)):
        src = w["sources"][i]
        first = w["first"][j]
        second = w[kind][k]
        view = dict(sector=w["sector"], sources=[src], upstream=[first])
        body = prefix(view, "recipient") + suffix(second)
        b = (i + j) % 3
        d = (b + k) % 3 if kind == "bijective" else (k + int(b == (k + 2) % 3)) % 3
        yield dict(
            world_id=w["world_id"],
            schedule=w["schedule"],
            kind=kind,
            source_index=i,
            table_index=j,
            map_index=k,
            source=src,
            bridge=w["colors"][b],
            destination=w["destinations"][d],
            text=body,
        )
