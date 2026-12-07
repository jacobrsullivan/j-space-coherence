"""Unit tests for compact candidate readouts, Full-Vocab Logit Trap guard, and BPE checks (`BL-004`)."""

from __future__ import annotations

import math

import pytest
import torch as t

from jspace.readouts import (
    PromptWhitespaceError,
    assert_no_trailing_whitespace,
    extract_slot_readout_from_logits,
    recover_full_vocab_candidate_probs,
    recover_semantic_vocab_candidate_probs,
    verify_contextual_domain_tokens,
)
from jspace.schemas import MAX_SERIALIZED_CANDIDATES, CandidateDomainSpec, SchemaValidationError


class _MockBPETokenizer:
    """Deterministic mock BPE tokenizer distinguishing bare vs. space-prefixed word tokens."""

    def __init__(self) -> None:
        self._vocab = {
            "Prompt:": [10],
            "Prompt: North": [10, 101],
            "Prompt: South": [10, 102],
            "North": [201],
            " North": [101],
            "South": [202],
            " South": [102],
            "north": [301],
            " north": [302],
            "south": [303],
            " south": [304],
            "MultiWord": [400, 401],
            " MultiWord": [402, 403],
        }

    def __call__(self, text: str, *, add_special_tokens: bool = False):
        del add_special_tokens
        ids = self._vocab.get(text, [900, 901])
        return type("Enc", (), {"input_ids": ids})()


def test_exact_probability_recovery_without_storing_full_vocab() -> None:
    vocab_size = 248_320
    gen = t.Generator().manual_seed(0)
    logits_V = t.randn(vocab_size, generator=gen, dtype=t.float32)
    non_sem_mask = t.zeros(vocab_size, dtype=t.bool)
    non_sem_mask[:500] = True  # mask first 500 IDs as non-semantic

    domain = CandidateDomainSpec(
        slot_name="route_1_dest",
        labels=("North", "South"),
        label_token_ids={"North": (1001, 1002), "South": (2001,)},
    )
    rec = extract_slot_readout_from_logits(
        logits_V,
        domain,
        trial_id="trial_001",
        lens_name="jpp",
        layer=16,
        token_position=42,
        non_semantic_mask_Bool_V=non_sem_mask,
        top_k=20,
    )

    full_probs_V = t.softmax(logits_V.double(), dim=0)
    recovered_full = recover_full_vocab_candidate_probs(rec)
    expected_north = float(full_probs_V[1001].item() + full_probs_V[1002].item())
    expected_south = float(full_probs_V[2001].item())
    assert math.isclose(recovered_full["North"], expected_north, rel_tol=1e-5, abs_tol=1e-7)
    assert math.isclose(recovered_full["South"], expected_south, rel_tol=1e-5, abs_tol=1e-7)

    sem_logits = logits_V.double().masked_fill(non_sem_mask, float("-inf"))
    sem_probs_V = t.softmax(sem_logits, dim=0)
    recovered_sem = recover_semantic_vocab_candidate_probs(rec)
    assert math.isclose(
        recovered_sem["North"],
        float(sem_probs_V[1001].item() + sem_probs_V[1002].item()),
        rel_tol=1e-5,
        abs_tol=1e-7,
    )


def test_full_vocab_logit_trap_guard_rejects_oversized_domains() -> None:
    too_many = tuple(f"tok_{i}" for i in range(MAX_SERIALIZED_CANDIDATES + 1))
    tok_map = {lbl: (i + 1,) for i, lbl in enumerate(too_many)}
    with pytest.raises(SchemaValidationError, match="MAX_SERIALIZED_CANDIDATES"):
        CandidateDomainSpec(slot_name="bad", labels=too_many, label_token_ids=tok_map)


def test_trailing_whitespace_and_contextual_bpe_checks() -> None:
    with pytest.raises(PromptWhitespaceError):
        assert_no_trailing_whitespace("Answer: ")

    tok = _MockBPETokenizer()
    dom = verify_contextual_domain_tokens(
        tok, "dest", ["North", "South"], prompt_prefix="Prompt:"
    )
    assert dom.labels == ("North", "South")
    assert 101 in dom.label_token_ids["North"]

    with pytest.raises(SchemaValidationError, match="no single-token BPE surface"):
        verify_contextual_domain_tokens(tok, "dest", ["North", "MultiWord"], prompt_prefix="Prompt:")
