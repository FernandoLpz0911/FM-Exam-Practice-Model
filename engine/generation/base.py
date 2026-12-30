"""Problem generation framework: dataclass, registry, and shared MC helpers."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Problem:
    """A fully generated exam problem ready to serve to the frontend."""

    kind: str
    ask: str
    statement: str
    correct_answer: float
    choices: list[str] | None  # None for free-response numeric
    tolerance: float = 1e-4
    params: dict = field(default_factory=dict)
    seed: int = 0


_generators: dict[str, Callable] = {}

_COMPOUNDING_LABELS = {
    1: "annually",
    2: "semiannually",
    4: "quarterly",
    12: "monthly",
    52: "weekly",
    365: "daily",
}


def compounding_label(times_per_year: int) -> str:
    """Return the usual English name for a compounding frequency, e.g. 4 -> 'quarterly'."""
    return _COMPOUNDING_LABELS.get(times_per_year, f"{times_per_year} times a year")


def ordinal(number: int) -> str:
    """Return number with its English suffix, e.g. 2 -> '2nd', 11 -> '11th'."""
    if 11 <= number % 100 <= 13:
        return f"{number}th"
    return f"{number}{({1: 'st', 2: 'nd', 3: 'rd'}).get(number % 10, 'th')}"


def register(kind: str) -> Callable:
    """Decorator that registers a generator function under the given kind key."""

    def decorator(fn: Callable) -> Callable:
        _generators[kind] = fn
        return fn

    return decorator


def generate(kind: str, ask: str, ranges: dict, seed: int) -> Problem:
    """Dispatch to the registered generator for kind. Raises if none found."""
    fn = _generators.get(kind)
    if fn is None:
        raise ValueError(f"No generator registered for kind '{kind}'")
    return fn(ask, ranges, seed)


def list_kinds() -> list[str]:
    """Return all registered generator kinds."""
    return list(_generators.keys())


def pick_ask(ask_list: list[str]) -> tuple[str, int]:
    """Pick an ask type at random. Returns (ask, ask_seed), both must be logged."""
    ask_seed = secrets.randbelow(2**31)
    rng = np.random.default_rng(ask_seed)
    return str(rng.choice(ask_list)), ask_seed


def make_mc_choices(
    correct: float,
    wrongs: list[float],
    rng: np.random.Generator,
    decimals: int = 4,
) -> list[str]:
    """Mix the correct answer with 3 wrong ones and return them in random order.

    Random values near the answer fill in when there are not enough wrong ones. Options are kept
    at least 3 units apart in the last decimal, so rounding a step early cannot land on a
    different option.
    """

    def fmt(x: float) -> str:
        return f"{x:.{decimals}f}"

    def too_close(option: str, other: str) -> bool:
        if option == other:
            return True
        return decimals >= 3 and round(abs(float(option) - float(other)) * 10**decimals) < 3

    options = [fmt(correct)]

    def add(value: float) -> None:
        option = fmt(value)
        if not any(too_close(option, other) for other in options):
            options.append(option)

    for wrong in wrongs:
        if len(options) < 4:
            add(wrong)

    scale = max(abs(correct), 0.01)
    attempts = 0
    while len(options) < 4 and attempts < 200:
        value = correct + rng.uniform(-0.6, 0.6) * scale
        # A probability or a price never has a negative option just because it is small.
        if value * correct >= 0:
            add(value)
        attempts += 1

    return [options[i] for i in rng.permutation(4)]


def answer_key(problem: Problem) -> str:
    """The option that is right, written exactly as it is shown.

    Comparing numbers instead would accept a wrong option close to the answer, like 0.0872 for
    0.0873.
    """
    if not problem.choices:
        return f"{problem.correct_answer:.4f}"
    return min(problem.choices, key=lambda c: abs(float(c) - problem.correct_answer))


# FM submodule imports live in __init__.py to avoid circular imports.
