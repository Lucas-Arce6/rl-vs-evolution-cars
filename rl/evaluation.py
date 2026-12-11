"""El examen: el piloto maneja solo, sin duda, en una tanda del Proyecto 1.

Analogía: el examen de manejo después de las clases. En la práctica el piloto maneja "dudando"
(a lo que decide le suma un poco de ruido, para probar cosas nuevas). En el examen no: maneja
exactamente lo que aprendió, como un cerebro del P1, en la tanda del P1 (`Race`), 45 s.

Siempre se examina al piloto **exportado** (un `Brains`, con las cuentas del P1), nunca con
`model.predict` de SB3: ese da números de menos precisión (float32) y recorta las decisiones a
±10, y el piloto de verdad no recorta nada. Así, lo que dice el examen es lo que va a pasar en
el cara a cara y en la demo.

Sin PyTorch: se puede examinar a un piloto guardado sin tener SB3 instalado.
"""

from dataclasses import dataclass

from autos.brain import Brains
from autos.config import Config
from autos.race import Race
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
    result = race.result()
    if result.crashed[0]:
        ending = "crash"
    elif result.stalled[0]:
        ending = "stall"
    else:
        ending = "time"
    return Exam(
        laps=float(result.progress[0]) / track.n_samples,
        best_lap=float(result.best_lap[0]),
        ending=ending,
        seconds=race.time,
    )
