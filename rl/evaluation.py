"""El examen: el piloto maneja solo, sin duda, en una tanda del Proyecto 1.

Analogía: el examen de manejo después de las clases. En la práctica el piloto maneja "dudando"
(a lo que decide le suma un poco de ruido, para probar cosas nuevas). En el examen no: maneja
exactamente lo que aprendió, como un cerebro del P1, en la tanda del P1 (`Race`), 45 s.

Siempre se examina al piloto **exportado** (un `Brains`, con las cuentas del P1), nunca con
`model.predict` de SB3: ese da números de menos precisión (float32) y recorta las decisiones a
±10, y el piloto de verdad no recorta nada. Así, lo que dice el examen es lo que va a pasar en
el cara a cara y en la demo.

La regla para elegir al mejor (`better`) también vive acá: la usan la libreta de PPO, el mejor
auto de cada generación de la evolución y la comparación (etapa 3). Una sola regla para los dos.

Sin PyTorch: se puede examinar a un piloto guardado sin tener SB3 instalado.
"""

from dataclasses import dataclass

import numpy as np

from autos.brain import Brains
from autos.config import Config
from autos.race import Race, RaceResult
from autos.track import Track

ENDINGS = ("crash", "stall", "time")  # chocó, lo sacó el comisario, o se acabó el tiempo


@dataclass(frozen=True)
class Exam:
    """Cómo le fue al piloto en su examen.

    laps: hasta dónde llegó, en vueltas (la regla del P1: lo más lejos en orden).
    best_lap: su vuelta más rápida, en segundos (infinito si no completó ninguna).
    ending: cómo terminó: "crash", "stall" o "time" (aguantó los 45 s).
    seconds: cuánto duró.
    """

    laps: float
    best_lap: float
    ending: str
    seconds: float


def better(exam: Exam, than: Exam | None) -> bool:
    """¿Este examen es mejor que `than`? La regla para elegir, la misma para los dos métodos.

    1. Más vueltas en el examen (llegó más lejos en orden, la regla del P1).
    2. A iguales vueltas, la vuelta más rápida (una cronometrada le gana a ninguna).
    3. Empate total: no es mejor (se queda el que estaba, el primero).
    Contra nadie (`than` None), cualquiera es mejor.
    """
    if than is None:
        return True
    return (exam.laps, -exam.best_lap) > (than.laps, -than.best_lap)


def exam_of(result: RaceResult, on_track: np.ndarray, i: int, track: Track) -> Exam:
    """El examen del auto `i` sacado de una tanda ya corrida (la tanda de una generación).

    Los autos de una tanda no se chocan entre sí y manejan sin duda: lo que hizo el auto `i`
    ahí es exactamente lo que haría solo en su examen (hay un test).
    on_track: (N,) cuántos segundos estuvo en pista cada auto (ver `rl.evolution_run`).
    """
    if result.crashed[i]:
        ending = "crash"
    elif result.stalled[i]:
        ending = "stall"
    else:
        ending = "time"
    return Exam(
        laps=float(result.progress[i]) / track.n_samples,
        best_lap=float(result.best_lap[i]),
        ending=ending,
        seconds=float(on_track[i]),
    )


def take_exam(brains: Brains, cfg: Config, track: Track | None = None) -> Exam:
    """Corre una tanda del P1 con este cerebro solo y devuelve cómo le fue.

    brains: un solo cerebro (Brains con N = 1).
    track: la pista ya armada, si se tiene (si no, la de `cfg.track_name`).
    """
    if len(brains) != 1:
        raise ValueError(f"el examen es de a un piloto, y llegaron {len(brains)}")
    track = track or Track.from_name(cfg.track_name, cfg)
    race = Race(brains, track, cfg)
    race.run()
    # Solo, la tanda dura lo mismo que el auto en pista.
    return exam_of(race.result(), np.array([race.time]), 0, track)
