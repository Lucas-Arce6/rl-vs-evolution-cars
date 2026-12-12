"""La comparación (etapa 3): candidatos, corridas, la regla para elegir y los hitos.

Analogía: dos escuelas de manejo con la misma plata para gastar en horas de pista. Cada vez que
una escuela tiene un alumno listo, lo manda a rendir el examen (45 s en el Parque, sin duda) y se
anota cuántas horas de pista llevaba gastadas. Ese alumno con su examen es un **candidato**. Al
final, cada escuela presenta a su mejor candidato entre los que rindieron **dentro del
presupuesto**, elegido con la misma regla (`better`) para las dos.

- En la evolución, el candidato de cada generación es su mejor auto (su tanda ya es un examen).
- En PPO, cada examen de la libreta.

Sin PyTorch: la comparación se puede rearmar desde las tablas guardadas, sin entrenar nada.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from autos.brain import Brains
from rl.evaluation import Exam, better

METHODS = ("evolucion", "ppo")  # los nombres de los dos métodos (también en los archivos)


@dataclass(frozen=True)
class Candidate:
    """Un piloto examinado en algún momento de una corrida.

    point: la generación (evolución) o la ronda (PPO) en que se lo examinó.
    practice_seconds: segundos de manejo gastados hasta ahí, contando este examen.
    wall_seconds: segundos de reloj desde que empezó la corrida.
    exam: cómo le fue en el examen de 45 s en el Parque, sin duda.
    brains: el cerebro (N = 1), o None si se leyó de una tabla.
    """

    point: int
    practice_seconds: float
    wall_seconds: float
    exam: Exam
    brains: Brains | None


@dataclass(frozen=True)
class Run:
    """Una corrida de un método con una semilla: sus candidatos, en orden de práctica.

    budget_seconds: el presupuesto de manejo; ningún candidato lo pasa.
    wall_seconds: segundos de reloj de toda la corrida (la evolución cuenta también la
        generación que no entró; PPO termina con su examen final).
    knobs: las perillas cambiadas con `--set` (las mismas para los dos métodos).
    """

    method: str
    seed: int
    budget_seconds: float
    candidates: tuple[Candidate, ...]
    wall_seconds: float
    knobs: tuple[str, ...] = ()


def elect(candidates: Iterable[Candidate], budget_seconds: float) -> Candidate | None:
    """El mejor candidato con `better`, entre los que entran en el presupuesto (None si nadie)."""
    chosen = None
    for c in candidates:
        if c.practice_seconds <= budget_seconds and better(
            c.exam, None if chosen is None else chosen.exam
        ):
            chosen = c
    return chosen


def first_lap(candidates: Iterable[Candidate]) -> Candidate | None:
    """El primer candidato que completó una vuelta entera en su examen (None si ninguno)."""
    return next((c for c in candidates if c.exam.laps >= 1), None)


def first_full_exam(candidates: Iterable[Candidate]) -> Candidate | None:
    """El primero que aguantó los 45 s sin chocar ni que lo saque el comisario (None si ninguno)."""
    return next((c for c in candidates if c.exam.ending == "time"), None)
