"""The concept graph that ships must work: every question it can ask, answered and explained."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import engine.generation  # noqa: F401  (registers the generators)
from engine.feedback.solve import solve
from engine.generation.base import compounding_label, generate, ordinal

SEED_PATH = Path(__file__).parents[1] / "data" / "concept_graph.seed.json"
CONCEPTS = json.loads(SEED_PATH.read_text(encoding="utf-8"))["nodes"]
SHIPPED_ASKS = [
    pytest.param(c["generator"]["kind"], ask, c["generator"]["params"], id=f"{c['id']}-{ask}")
    for c in CONCEPTS
    for ask in c["generator"]["params"]["ask"]
]


def _params(kind: str) -> dict:
    return next(c["generator"]["params"] for c in CONCEPTS if c["generator"]["kind"] == kind)


@pytest.mark.parametrize("kind, ask, ranges", SHIPPED_ASKS)
def test_worked_solution_reaches_the_graded_answer(kind, ask, ranges):
    for seed in range(25):
        problem = generate(kind, ask, ranges, seed)
        solved = solve(kind, ask, problem.params)
        # Steps round intermediates, so allow a few parts in ten thousand.
        assert solved.answer == pytest.approx(problem.correct_answer, rel=5e-4, abs=0.02), seed
        assert len(set(problem.choices)) == 4


@pytest.mark.parametrize(
    "ask, amounts",
    [
        ("pv_arithmetic_inc", lambda base, n: [base * t for t in range(1, n + 1)]),
        ("pv_arithmetic_dec", lambda base, n: [base * t for t in range(n, 0, -1)]),
    ],
)
def test_varying_annuity_matches_discounting_each_payment(ask, amounts):
    for seed in range(25):
        problem = generate("annuity_varying", ask, _params("annuity_varying"), seed)
        rate, n_years, base = (problem.params[k] for k in ("i", "n", "base"))
        by_hand = sum(
            amount / (1 + rate) ** t for t, amount in enumerate(amounts(base, n_years), start=1)
        )
        assert problem.correct_answer == pytest.approx(by_hand, abs=0.01)


def test_put_prices_are_never_negative():
    for seed in range(300):
        problem = generate(
            "put_call_parity", "find_put_from_call", _params("put_call_parity"), seed
        )
        assert problem.correct_answer > 0


def test_mock_exam_starts_with_the_shipped_concepts(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    from unittest.mock import patch

    from engine.db import seed as seed_module
    from engine.main import app

    with patch("engine.db.seed.build_and_save"):
        seed_module.load(SEED_PATH)
    response = TestClient(app).post("/mock-exam/start?n=30")
    assert response.status_code == 200
    problems = response.json()["problems"]
    assert len(problems) == 30
    assert {"duration", "derivatives"} <= {p["category"] for p in problems}


def test_ordinal_and_compounding_labels():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
    ]
    assert compounding_label(4) == "quarterly"
    assert compounding_label(3) == "3 times a year"
