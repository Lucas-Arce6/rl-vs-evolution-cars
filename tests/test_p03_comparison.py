"""Candidatos y corridas: elegir con la misma regla dentro del presupuesto, y los hitos."""

import math

from rl.comparison import Candidate, elect, first_full_exam, first_lap
from rl.evaluation import Exam


def candidate(point, hours, laps, best_lap=math.inf, ending="time") -> Candidate:
    exam = Exam(laps=laps, best_lap=best_lap, ending=ending, seconds=45.0)
    return Candidate(
        point=point, practice_seconds=hours * 3600, wall_seconds=point, exam=exam, brains=None
    )


CANDIDATES = (
    candidate(1, 1, 0.4, ending="crash"),
    candidate(2, 2, 3.0, 9.0, ending="crash"),
    candidate(3, 3, 3.0, 8.5),
    candidate(4, 4, 3.0, 8.5),  # empata con el 3: se queda el primero
    candidate(5, 5, 5.0, 8.7),
)


def test_elect_respects_budget_and_rule():
    assert elect(CANDIDATES, 0.5 * 3600) is None  # nadie entra en media hora
    assert elect(CANDIDATES, 2 * 3600).point == 2  # el presupuesto incluye al que llega justo
    assert elect(CANDIDATES, 3.5 * 3600).point == 3  # a iguales vueltas, la más rápida
    assert elect(CANDIDATES, 4.5 * 3600).point == 3  # empate total: el primero
    assert elect(CANDIDATES, 100 * 3600).point == 5  # más vueltas gana
    assert elect((), 3600) is None


def test_milestones():
    assert first_lap(CANDIDATES).point == 2
    assert first_full_exam(CANDIDATES).point == 3
    never = (candidate(1, 1, 0.4, ending="crash"), candidate(2, 2, 0.9, ending="stall"))
    assert first_lap(never) is None
    assert first_full_exam(never) is None
    assert first_lap(()) is None
