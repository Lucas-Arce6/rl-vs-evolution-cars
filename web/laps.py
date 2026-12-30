r"""La vuelta anotada: lo que la página dibuja en la tira sin esperar a que cargue Python.

Analogía: el plano de la etapa que reparten antes de largar. De cada pista guarda por dónde va (el
centro, muestra por muestra), dónde están las curvas y lo que esperaba cobrar el piloto de PPO en
cada punto de su primera vuelta, con el auto que conoce. La página lo dibuja en gris desde el primer
segundo, y la carrera escribe encima lo que espera ahora.

Es una cuenta que da siempre lo mismo: hay un test que la rehace y la compara con lo anotado.

Volver a escribirlo (desde la carpeta del repo, con .venv; tarda unos segundos):
    python web/laps.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autos.render import kerb_sides
from autos.storage import load_champion
from autos.tracks import TRACKS
from rl.duel import Duel, duel_config, rival_from_champion, rival_from_pilot
from rl.storage import load_pilot

NOTES = HERE / "page" / "laps.json"


def corners(track) -> list[list[float]]:
    """Dónde hay curvas con pianito: (empieza, termina), en parte de la vuelta (de 0 a 1)."""
    left, right = kerb_sides(track)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], left | right, [0]])))
    n = track.n_samples
    return [[round(a / n, 4), round(b / n, 4)] for a, b in edges.reshape(-1, 2).tolist()]


def first_lap(duel: Duel) -> list[float]:
    """Lo que espera cobrar PPO en cada punto de su primera vuelta. (S,)"""
    while not duel.done and duel.commentator.lap == 0:
        duel.tick()
    if duel.commentator.lap == 0:
        raise ValueError(f"PPO no completó una vuelta en {duel.track_name}")
    return [round(float(value), 1) for value in duel.commentator.previous]


def record() -> dict:
    """Lo que va en el archivo: una entrada por pista."""
    champions = ROOT / "champions"
    rivals = (
        rival_from_champion(load_champion(champions / "duelo-evolucion.npz")),
        rival_from_pilot(load_pilot(champions / "duelo-ppo.npz")),
    )
    notes = {}
    for name in sorted(TRACKS):
        duel = Duel(rivals, duel_config(*rivals, []), name)
        notes[name] = {
            "path": np.round(duel.track.center).astype(int).tolist(),
            "corners": corners(duel.track),
            "usual": first_lap(duel),
        }
    return notes


def main() -> None:
    lines = [f'"{name}":{json.dumps(lap, separators=(",", ":"))}' for name, lap in record().items()]
    text = "{" + ",\n".join(lines) + "}\n"
    NOTES.write_text(text, encoding="utf-8", newline="\n")
    print(f"Listo: {NOTES} ({len(text) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
