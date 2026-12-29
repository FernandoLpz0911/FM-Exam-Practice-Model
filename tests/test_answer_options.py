"""Every generated question must have four options and exactly one that is graded right."""

import json
from pathlib import Path

import numpy as np
import pytest

from engine.generation.base import answer_key, generate, make_mc_choices
from engine.main import _grade_answer

GRAPH = json.loads(
    (Path(__file__).parent.parent / "data" / "concept_graph.seed.json").read_text()
)
QUESTIONS = [
    (node["generator"], ask)
    for node in GRAPH["nodes"]
    if node.get("generator")
    for ask in node["generator"]["params"]["ask"]
]


@pytest.mark.parametrize(
    ("spec", "ask"), QUESTIONS, ids=[f"{spec['kind']}-{ask}" for spec, ask in QUESTIONS]
)
def test_exactly_one_option_is_right(spec, ask):
    for seed in range(40):
        problem = generate(spec["kind"], ask, spec["params"], seed)
        key = answer_key(problem)
        assert len(set(problem.choices)) == 4, seed
        assert [c for c in problem.choices if _grade_answer(c, key)] == [key], seed
        last_digit = 10.0 ** -len(key.partition(".")[2])
        assert abs(float(key) - problem.correct_answer) <= last_digit * 0.51, seed


def test_options_are_not_one_digit_apart():
    choices = make_mc_choices(0.0873, [0.0872, 0.0874, 0.0837], np.random.default_rng(1))
    assert {"0.0873", "0.0837"} <= set(choices)
    assert not {"0.0872", "0.0874"} & set(choices)


def test_whole_number_options_can_be_neighbors():
    choices = make_mc_choices(5, [4, 6, 7], np.random.default_rng(1), decimals=0)
    assert sorted(choices) == ["4", "5", "6", "7"]


def test_a_small_positive_answer_gets_no_negative_options():
    for seed in range(50):
        choices = make_mc_choices(0.0002, [], np.random.default_rng(seed))
        assert all(float(c) >= 0 for c in choices)
