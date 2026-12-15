"""Self-contained panel parser, 8-bridge signature builder, and unused-row control generator."""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path
from typing import Any

from jspace.provenance import sha256_file

DESTINATION_VOCAB = (
    "Arch",
    "Bay",
    "Cliff",
    "Cove",
    "East",
    "Ford",
    "Glen",
    "North",
    "Peak",
    "Port",
    "Reef",
    "Ridge",
    "South",
    "Vale",
    "West",
    "Yard",
)


@dataclasses.dataclass(frozen=True)
class PrefixSpec:
    world: str
    source_index: int
    source_name: str
    is_active: bool
    first: int
    middle: int
    clue_start: int
    prefix_end: int
    prefix_ids: tuple[int, ...]
    suffix_a_ids: tuple[int, ...]
    suffix_b_ids: tuple[int, ...]
    case_a_sha: str
    case_b_sha: str
    early_bridge: str
    late_bridge: str
    expected_pair: tuple[str, str]
    bridge_by_pair: dict[tuple[str, str], str]
    pair_by_bridge: dict[str, tuple[str, str]]
    unused_control_prefix_ids: tuple[int, ...] | None


def parse_prompt_tables(text: str) -> dict[str, dict[str, str]]:
    """Parse `Table <Name>:` blocks from a decoded user turn."""
    user_turn = text.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
    tables: dict[str, dict[str, str]] = {}
    current_name: str | None = None
    for raw_line in user_turn.splitlines():
        line = raw_line.strip()
        if line.startswith("Table ") and line.endswith(":"):
            current_name = line[len("Table ") : -1]
            tables[current_name] = {}
        elif current_name is not None and line.startswith("- ") and " -> " in line:
            k, v = line[2:].split(" -> ", 1)
            tables[current_name][k.strip()] = v.strip()
        elif not line:
            current_name = None
    return tables


def build_unused_row_control_prefix(
    prefix_ids: list[int],
    clue_start: int,
    active_early_bridge: str,
    tok: Any,
) -> tuple[int, ...]:
    """Swap two unvisited destination tokens in `Table Bridge1-to-Bridge2` at exact prefix length."""
    prefix_text = tok.decode(prefix_ids, clean_up_tokenization_spaces=False)
    header = "Table Bridge1-to-Bridge2:\n"
    start_char = prefix_text.index(header) + len(header)
    block_text = prefix_text[start_char:].partition("\n\n")[0]
    lines = block_text.splitlines()
    unvisited_indices = [
        idx
        for idx, line in enumerate(lines)
        if not line.startswith(f"- {active_early_bridge} -> ")
    ]
    if len(unvisited_indices) < 2:
        raise RuntimeError("Fewer than 2 unvisited rows in Bridge1-to-Bridge2")

    for i_pos in range(len(unvisited_indices)):
        for j_pos in range(i_pos + 1, len(unvisited_indices)):
            i_idx, j_idx = unvisited_indices[i_pos], unvisited_indices[j_pos]
            ki, vi = lines[i_idx][2:].split(" -> ", 1)
            kj, vj = lines[j_idx][2:].split(" -> ", 1)
            if vi == vj:
                continue
            new_lines = list(lines)
            new_lines[i_idx] = f"- {ki} -> {vj}"
            new_lines[j_idx] = f"- {kj} -> {vi}"
            new_block = "\n".join(new_lines)
            new_prefix_text = (
                prefix_text[:start_char]
                + new_block
                + prefix_text[start_char + len(block_text) :]
            )
            new_ids = tok.encode(new_prefix_text, add_special_tokens=False)
            if (
                len(new_ids) == len(prefix_ids)
                and new_ids[clue_start:] == prefix_ids[clue_start:]
                and sum(x != y for x, y in zip(new_ids, prefix_ids, strict=True)) == 2
            ):
                ctrl_tables = parse_prompt_tables(new_prefix_text + "\n\n<|im_end|>")
                orig_tables = parse_prompt_tables(prefix_text + "\n\n<|im_end|>")
                if ctrl_tables["Bridge1-to-Bridge2"][active_early_bridge] == (
                    orig_tables["Bridge1-to-Bridge2"][active_early_bridge]
                ):
                    return tuple(new_ids)
    raise RuntimeError(f"Could not build 2-token unused-row control for early={active_early_bridge}")


def load_panel_specs(repo_root: Path, tok: Any) -> list[PrefixSpec]:
    """Load and cryptographically verify all 96 prefix specifications across the 8 dev_eval worlds."""
    sum_base = repo_root / "results/summaries"
    if not (sum_base / "s1_position_controlled_future_maps_20261207/panel.json.gz").is_file():
        sum_base = repo_root / "data/summaries/hybrid_cache"
    panel_gz = sum_base / "s1_position_controlled_future_maps_20261207/panel.json.gz"
    receipt_path = sum_base / "s1_position_controlled_future_maps_20261207/decision.json"
    bfm_path = sum_base / "s1_before_final_map_20261206/pilot.json"

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if sha256_file(panel_gz) != receipt["panel_sha256"]:
        raise ValueError("SHA-256 mismatch on s1_position_controlled_future_maps_20261207/panel.json.gz")

    bfm = json.loads(bfm_path.read_text(encoding="utf-8"))
    period_by_world = {g["world"]: int(g["cases"][0]["position"]) for g in bfm["selected"]}

    raw_panel = json.loads(gzip.decompress(panel_gz.read_bytes()))
    specs: list[PrefixSpec] = []

    for c in raw_panel["cases"]:
        world = c["world"]
        period_idx = period_by_world[world]
        prefix_end = period_idx + 1
        ids_a: list[int] = c["A"]
        ids_b: list[int] = c["B"]
        if ids_a[:prefix_end] != ids_b[:prefix_end]:
            raise ValueError(f"Prefix A/B mismatch before {prefix_end} in {world}")

        nl_positions = [i for i in range(period_idx - 15, period_idx) if ids_a[i] == 271]
        if not nl_positions:
            raise ValueError(f"Could not find paragraph separator before clue period in {world}")
        clue_start = nl_positions[-1] + 1

        text_a = tok.decode(ids_a, clean_up_tokenization_spaces=False)
        text_b = tok.decode(ids_b, clean_up_tokenization_spaces=False)
        tables_a = parse_prompt_tables(text_a)
        tables_b = parse_prompt_tables(text_b)

        source_name = c["source"]
        early_bridge = tables_a["Alpha-to-Bridge1"][source_name]
        late_bridge = tables_a["Bridge1-to-Bridge2"][early_bridge]
        if late_bridge != c["gold_bridge"]:
            raise ValueError(f"Oracle late_bridge {late_bridge} != panel gold_bridge {c['gold_bridge']}")

        map_a = tables_a["Bridge2-to-Destination"]
        map_b = tables_b["Bridge2-to-Destination"]
        pair_by_bridge = {b2: (map_a[b2], map_b[b2]) for b2 in sorted(map_a)}
        bridge_by_pair = {pair: b2 for b2, pair in pair_by_bridge.items()}
        if len(bridge_by_pair) != 8 or any(pa == pb for pa, pb in bridge_by_pair):
            raise ValueError(f"Bridge signatures not 8-way disjoint from row repeats in {world}")

        expected_pair = (c["correct"][0], c["correct"][1])
        if pair_by_bridge[late_bridge] != expected_pair:
            raise ValueError(f"Expected pair mismatch in {world}: {pair_by_bridge[late_bridge]} vs {expected_pair}")

        is_active = int(c["source_index"]) in (0, 1)
        ctrl_ids = (
            build_unused_row_control_prefix(ids_a[:prefix_end], clue_start, early_bridge, tok)
            if is_active
            else None
        )

        specs.append(
            PrefixSpec(
                world=world,
                source_index=int(c["source_index"]),
                source_name=source_name,
                is_active=is_active,
                first=int(c["first"]),
                middle=int(c["middle"]),
                clue_start=clue_start,
                prefix_end=prefix_end,
                prefix_ids=tuple(ids_a[:prefix_end]),
                suffix_a_ids=tuple(ids_a[prefix_end:]),
                suffix_b_ids=tuple(ids_b[prefix_end:]),
                case_a_sha=c["A_sha256"],
                case_b_sha=c["B_sha256"],
                early_bridge=early_bridge,
                late_bridge=late_bridge,
                expected_pair=expected_pair,
                bridge_by_pair=bridge_by_pair,
                pair_by_bridge=pair_by_bridge,
                unused_control_prefix_ids=ctrl_ids,
            )
        )

    return specs
