# Exam FM Engine

Practice tool for the SOA Exam FM (Financial Mathematics). It writes a new problem each time,
grades the answer, shows the worked solution, and schedules the next review.

The same idea now covers several courses in
[StudyEngine](https://github.com/FernandoLpz0911/StudyEngine), including Exam FM. New work
happens there. This repository is the single-exam version.

![Mock exam screen with a bond convexity question and four answer choices](docs/screenshot.png)

## What it does

- 24 topics: interest, annuities, loans, bonds, duration and immunization, and derivatives.
  Derivatives are no longer on the exam, so they are practice only.
- New numbers every time. Each question comes from a seeded generator, so any question can be
  rebuilt from its seed. The worked solution reads the same saved numbers as the question.
- Review scheduling with FSRS. Topics you are likely to forget come back first, and new topics
  open once their prerequisites have been seen.
- Question difficulty goes up as you review a topic more often.
- Mock exam with 30 questions in 2.5 hours, weighted by the February 2027
  syllabus, and a dashboard with a readiness score.
- Knowledge tracing (optional). A small PyTorch LSTM can be trained on your answer history.
  It is used only after enough answers are logged and it passes a validation check.

## Run it

Needs Python 3.11 or newer and Node 18 or newer.

```bash
git clone https://github.com/FernandoLpz0911/FM-Exam-Practice-Model.git
cd FM-Exam-Practice-Model
python -m venv .venv && source .venv/bin/activate
make install
make seed
make run        # API on http://localhost:8001
make dev        # in a second terminal: app on http://localhost:5174
```

Everything runs on your machine, and progress is saved in `data/app.db`.

## Tests

```bash
make test
make lint
cd frontend && npm test
```

One test file, `tests/test_shipped_concepts.py`, asks every question type in the concept graph
25 times and checks that the worked solution reaches the graded answer.

## Layout

- `engine/generation/`: Question generators, one file per topic group
- `engine/feedback/`: Worked solutions and notes on common mistakes
- `engine/scheduler/`: FSRS scheduling and the choice of the next topic
- `engine/tracing/`: Knowledge tracing model and training
- `engine/analytics/`: Readiness score and charts
- `data/`: Topics, prerequisites and theory notes
- `frontend/`: React and TypeScript app
