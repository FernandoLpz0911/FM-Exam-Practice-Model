"""Tests for engine/generation/difficulty.py."""

from __future__ import annotations

import json
from pathlib import Path

from engine.generation.difficulty import ASK_DIFFICULTY, filter_asks, max_tier_for_reps

SEED_PATH = Path(__file__).parents[1] / "data" / "concept_graph.seed.json"


class TestMaxTierForReps:
    def test_below_tier2_threshold_returns_one(self):
        assert max_tier_for_reps(0, tier2_threshold=3, tier3_threshold=6) == 1
        assert max_tier_for_reps(2, tier2_threshold=3, tier3_threshold=6) == 1

    def test_at_tier2_threshold_returns_two(self):
        assert max_tier_for_reps(3, tier2_threshold=3, tier3_threshold=6) == 2
        assert max_tier_for_reps(5, tier2_threshold=3, tier3_threshold=6) == 2

    def test_at_tier3_threshold_returns_three(self):
        assert max_tier_for_reps(6, tier2_threshold=3, tier3_threshold=6) == 3
        assert max_tier_for_reps(100, tier2_threshold=3, tier3_threshold=6) == 3


class TestFilterAsks:
    def test_all_tier1_asks_available_at_max_one(self):
        asks = ["future_value", "present_value"]
        result = filter_asks("interest_tvm", asks, max_tier=1)
        assert "future_value" in result
        assert "present_value" in result

    def test_tier2_ask_excluded_at_max_one(self):
        asks = ["future_value", "present_value", "interest_rate_solve"]
        assert filter_asks("interest_tvm", asks, max_tier=1) == ["future_value", "present_value"]

    def test_fallback_to_full_list_when_none_qualify(self):
        asks = ["pv_geometric"]
        assert filter_asks("annuity_varying", asks, max_tier=1) == asks

    def test_unknown_kind_defaults_to_tier_two(self):
        asks = ["some_ask"]
        result = filter_asks("totally_unknown_kind", asks, max_tier=2)
        assert result == asks  # default tier=2 <= max_tier=2

    def test_unknown_kind_excluded_at_max_one(self):
        asks = ["some_ask"]
        result = filter_asks("totally_unknown_kind", asks, max_tier=1)
        assert result == asks

    def test_all_tiers_available_at_max_three(self):
        asks = ["pv_annuity_imm", "payment_from_pv", "n_from_pv_imm"]
        assert filter_asks("annuity_immediate", asks, max_tier=3) == asks

    def test_table_lists_exactly_the_shipped_questions(self):
        nodes = json.loads(SEED_PATH.read_text(encoding="utf-8"))["nodes"]
        shipped = {
            (node["generator"]["kind"], ask)
            for node in nodes
            for ask in node["generator"]["params"]["ask"]
        }
        assert set(ASK_DIFFICULTY) == shipped
