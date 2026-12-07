"""Four independent downstream comparisons that identify both branch changes."""

import numpy as np

from jspace.tasks import VERIFIED_POOLS


def _table(keys, values, rng):
    return [[keys[i], values[i]] for i in rng.permutation(len(keys))]


def _downstream(colors, destinations, keys, values, rng):
    missing_keys = [k for k in colors if k not in keys]
    missing_values = rng.permutation([d for d in destinations if d not in values]).tolist()
    return _table(keys + missing_keys, values + missing_values, rng)


def design(seed, schedules):
    if schedules < 1:
        raise ValueError("At least one complete schedule is required")
    worlds = []
    for schedule, child in enumerate(np.random.SeedSequence(seed).spawn(schedules)):
        rng = np.random.default_rng(child)
        source_order = rng.permutation(VERIFIED_POOLS["botanicals_16"]).tolist()
        color_order = rng.permutation(VERIFIED_POOLS["colors_16"]).tolist()
        singles = [rng.permutation([0, 1] * 8) for _ in range(2)]
        for n in range(16):
            source = [source_order[(n + i) % 16] for i in range(8)]
            color = [color_order[(n + i) % 16] for i in range(8)]
            dest = rng.permutation(VERIFIED_POOLS["landmarks_16"])[:8].tolist()
            first_a = _table(source, color[:2] + rng.permutation(color[2:]).tolist(), rng)
            first_b = _table(
                source, color[2:4] + rng.permutation(color[:2] + color[4:]).tolist(), rng
            )
            maps = []
            for arrangement in ("diagonal", "off_diagonal", "one_diagonal", "one_off_diagonal"):
                a, b, c = rng.choice(dest, 3, replace=False).tolist()
                if arrangement.startswith("one_"):
                    anti = int(arrangement == "one_off_diagonal")
                    i = int(singles[anti][n])
                    pair_b = [c, c]
                    pair_b[i ^ anti] = [a, b][i]
                else:
                    pair_b = [a, b] if arrangement == "diagonal" else [b, a]
                maps.append(
                    dict(
                        A=_downstream(color, dest, color[:2], [a, b], rng),
                        B=_downstream(color, dest, color[2:4], pair_b, rng),
                    )
                )
            worlds.append(
                dict(
                    world_id=f"two_route_{seed}_{schedule:02d}_{n:02d}",
                    schedule=schedule,
                    sources=source[:2],
                    colors=color[:4],
                    first=dict(A=first_a, B=first_b),
                    maps=[maps[i] for i in rng.permutation(4)],
                )
            )
    return worlds


def render(world, condition, map_index):
    if condition not in ("recipient", "source", "A", "B"):
        raise ValueError(condition)
    first, second = world["sources"]
    parts = [f"Active source: {second if condition == 'source' else first}."]
    for branch in ("A", "B"):
        table = dict(world["first"][branch])
        if condition == branch:
            table[first], table[second] = table[second], table[first]
        for name, rows in (
            ("source to color", table.items()),
            ("color to destination", world["maps"][map_index][branch]),
        ):
            parts.append(f"Route {branch}, {name}:\n" + "\n".join(f"{k} -> {v}" for k, v in rows))
    return "\n\n".join(parts)
