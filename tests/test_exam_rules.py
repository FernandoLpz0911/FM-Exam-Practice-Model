"""The mock exam follows the syllabus, and every answer is graded by the server once."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from engine.analytics.readiness import BAND_WEIGHT, questions_per_category
from engine.db import dao
from engine.db import seed as seed_module
from engine.scheduler import store

SEED_PATH = Path(__file__).resolve().parents[1] / "data" / "concept_graph.seed.json"

# Topic ranges from https://www.soa.org/globalassets/assets/files/edu/2027/spring/syllabi/
# 2027-02-exam-fm-syllabus.pdf
SYLLABUS = {
    "interest": (0.05, 0.15),
    "annuity": (0.20, 0.30),
    "loan": (0.15, 0.25),
    "bond": (0.15, 0.25),
    "duration": (0.20, 0.30),
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    from engine.main import app

    with patch("engine.db.seed.build_and_save"):
        seed_module.load(SEED_PATH)
    return TestClient(app)


def answer(client, item_id, **body):
    response = client.post("/answer", json={"item_id": item_id, **body})
    assert response.status_code == 200
    return response.json()


def test_weights_are_inside_the_syllabus_ranges():
    assert BAND_WEIGHT.keys() == SYLLABUS.keys()
    assert sum(BAND_WEIGHT.values()) == pytest.approx(1)
    for category, (low, high) in SYLLABUS.items():
        assert low <= BAND_WEIGHT[category] <= high, category


@pytest.mark.parametrize("n", [1, 10, 20, 30])
def test_the_split_always_adds_up(n):
    assert sum(questions_per_category(n).values()) == n


def test_a_full_mock_has_the_right_mix_and_hides_the_topic(client):
    problems = client.post("/mock-exam/start?n=30").json()["problems"]
    assert set(problems[0]) == {"item_id", "statement", "choices"}
    counts = dict.fromkeys(SYLLABUS, 0)
    for problem in problems:
        counts[dao.get_concept(dao.get_interaction_concept(problem["item_id"])).category] += 1
    assert sum(counts.values()) == 30
    for category, (low, high) in SYLLABUS.items():
        assert low * 30 - 1 < counts[category] < high * 30 + 1, category


def test_sending_a_mock_twice_saves_one_result(client):
    exam = client.post("/mock-exam/start?n=3").json()
    answers = [{"item_id": p["item_id"], "user_answer": p["choices"][0]} for p in exam["problems"]]
    body = {"session_id": exam["session_id"], "answers": answers}
    first = client.post("/mock-exam/grade", json=body).json()
    assert client.post("/mock-exam/grade", json=body).json() == first
    assert all(r["concept_name"] for r in first["results"])
    assert len(dao.get_sample_exams()) == 1


def test_a_wrong_answer_cannot_be_sent_as_right(client):
    problem = client.post("/mock-exam/start?n=1").json()["problems"][0]
    key = dao.get_interaction_correct_answer(problem["item_id"])
    wrong = next(c for c in problem["choices"] if c != key)
    assert answer(client, problem["item_id"], user_answer=wrong, grade=4)["is_correct"] is False


def test_answering_twice_moves_the_schedule_once(client):
    problem = client.post("/mock-exam/start?n=1").json()["problems"][0]
    key = dao.get_interaction_correct_answer(problem["item_id"])
    first = answer(client, problem["item_id"], user_answer=key)
    again = answer(client, problem["item_id"], user_answer=key)
    assert json.dumps(again) == json.dumps(first)
    assert store.get_or_create(dao.get_interaction_concept(problem["item_id"])).reps == 1
