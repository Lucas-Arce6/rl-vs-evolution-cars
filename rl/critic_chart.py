"""La vuelta del comentarista, en un gráfico: con el auto de siempre y con uno más rápido.

Analogía: el copiloto de rally que canta las curvas. Con el auto de siempre, en la curva difícil
del Parque (a los tres cuartos de vuelta) baja la voz un poco ("ojo acá") y sigue tranquilo. Con
el auto más rápido, en esa misma curva su número cae de 68 a 26 en medio segundo, y los dos autos
chocan ahí. El comentarista no decide nada (el que maneja es el piloto): solo dice cuánto espera
cobrar desde donde está. Es lo que pasó en una carrera, no una alarma probada: para decir que
"avisa" los choques habría que medirlo en muchas.

Es el cara a cara de siempre (`Duel`), sin dibujar: solo se anota lo que dice el comentarista
en cada punto de la primera vuelta. `duel.py --chart` guarda el gráfico.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from autos.render import kerb_sides
from autos.report import INK, PANEL, SOFT, _hex, _pyplot, _quiet_axes
from autos.theme import AVERAGE
from autos.track import Track
from rl.duel import Duel, Rival
from rl.theme import CURVE_BAND, PPO


@dataclass(frozen=True)
class Trace:
    """Lo que dijo el comentarista en la primera vuelta.

    position: (T,) dónde estaba el piloto de PPO, de 0 (la largada) a 1 (una vuelta).
    expected: (T,) cuántas monedas esperaba cobrar desde ahí.
    crashed_at: dónde chocó (de 0 a 1), o None si dio la vuelta entera.
    seconds: cuándo terminó la traza (al chocar, o al completar la vuelta).
    both_crashed: si cuando terminó la traza ya habían chocado los dos autos (para que el
        gráfico no diga "los dos chocan" cuando chocó solo PPO).
    """

    position: np.ndarray
    expected: np.ndarray
    crashed_at: float | None
    seconds: float
    both_crashed: bool = False


def commentator_trace(rivals: tuple[Rival, Rival], cfg, track_name: str) -> Trace:
    """El cara a cara hasta que PPO completa la primera vuelta o sale de carrera.

    La posición es el punto más lejano que pasó en orden (`best_progress`, la regla del P1): no
    retrocede aunque el auto se mueva para atrás.
    """
    duel = Duel(rivals, cfg, track_name)
    cars, n = duel.race.cars, duel.track.n_samples
    position, expected = [0.0], [duel.expected]
    while not duel.done and cars.alive[1] and cars.best_progress[1] < n:
        duel.tick()
        if cars.alive[1]:  # el comentarista solo habla mientras su auto corre
            position.append(min(cars.best_progress[1] / n, 1.0))
            expected.append(duel.expected)
    crashed_at = position[-1] if duel.race.crashed[1] else None
    both = bool(duel.race.crashed.all())
    return Trace(np.array(position), np.array(expected), crashed_at, duel.race.time, both)


SCARE = 60  # monedas: por debajo de esto, con el auto ya lanzado, es un susto de verdad
TEXTS = {
    "es": {
        "title": "El comentarista de PPO cae antes del choque",
        "calm": "La vuelta del comentarista de PPO",
        "subtitle": "Lo que espera cobrar desde cada punto de la primera vuelta, en el circuito "
        "{track}, con el auto con el que aprendió y con uno más rápido.",
        "x": "posición en la primera vuelta",
        "y": "monedas que espera cobrar",
        "ticks": ["largada", "1/4", "1/2", "3/4", "una vuelta"],
        "normal": "el auto con el que aprendió ({speed} px/s)",
        "faster": "auto más rápido ({speed} px/s)",
        "corners": "curvas con pianito",
        "both": "los dos chocan ({seconds} s)",
        "alone": "PPO choca ({seconds} s)",
        "dip": "a {speed} px/s baja a {low} y sigue",
        "scare": "un susto que pasa ({low})",
        "decimal": ",",
    },
    "en": {
        "title": "PPO's critic drops before the crash",
        "calm": "PPO's critic along one lap",
        "subtitle": "What it expects to earn from each point of the first lap on the {track} "
        "track, with the car it learned with and with a faster one.",
        "x": "position along the first lap",
        "y": "coins it expects to earn",
        "ticks": ["start", "1/4", "1/2", "3/4", "one lap"],
        "normal": "the car it learned with ({speed} px/s)",
        "faster": "faster car ({speed} px/s)",
        "corners": "corners with kerbs",
        "both": "both cars crash ({seconds} s)",
        "alone": "PPO crashes ({seconds} s)",
        "dip": "at {speed} px/s it dips to {low} and recovers",
        "scare": "a scare it gets through ({low})",
        "decimal": ".",
    },
}


def _number(value: float, decimals: int, mark: str) -> str:
    return f"{value:.{decimals}f}".replace(".", mark)


def _corner_spans(track: Track) -> list[tuple[float, float]]:
    """Las curvas con pianito (de cualquier lado), como tramos de 0 a 1 de la vuelta."""
    left, right = kerb_sides(track)
    curve = left | right
    n = track.n_samples
    spans, k = [], 0
    while k < n:
        if curve[k]:
            end = k
            while end + 1 < n and curve[end + 1]:
                end += 1
            spans.append((k / n, (end + 1) / n))
            k = end + 1
        else:
            k += 1
    return spans


def chart_texts(
    normal: Trace, faster: Trace, lang: str, track_name: str, speeds: tuple[float, float]
) -> dict:
    """Los textos del gráfico, sacados de lo que pasó: el título habla de un choque solo si
    PPO chocó con el auto más rápido, y la etiqueta dice si chocaron los dos o solo PPO.

    Devuelve "title", "subtitle", "crash" (None si no hubo choque), "normal" y "faster".
    """
    text = TEXTS[lang]
    mark = text["decimal"]
    crash = None
    if faster.crashed_at is not None:
        seconds = _number(faster.seconds, 1, mark)
        crash = text["both" if faster.both_crashed else "alone"].format(seconds=seconds)
    return {
        "title": text["title"] if crash else text["calm"],
        "subtitle": text["subtitle"].format(track=track_name.capitalize()),
        "crash": crash,
        "normal": text["normal"].format(speed=f"{speeds[0]:g}"),
        "faster": text["faster"].format(speed=f"{speeds[1]:g}"),
    }


def save_critic_chart(
    normal: Trace,
    faster: Trace,
    track: Track,
    path: Path,
    lang: str = "es",
    speeds: tuple[float, float] = (320, 360),
    track_name: str = "parque",
) -> None:
    """La primera vuelta del comentarista con el auto de siempre (gris) y con el más rápido
    (naranja, el color de PPO), con las curvas sombreadas como en el panel del cara a cara.

    `speeds`: las velocidades de las dos trazas, para los nombres de las líneas.
    `track_name`: la pista, para el subtítulo.
    """
    plt = _pyplot()
    text = TEXTS[lang]
    mark = text["decimal"]
    said = chart_texts(normal, faster, lang, track_name, speeds)
    gray, orange = _hex(AVERAGE), _hex(PPO)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    fig.patch.set_facecolor(PANEL)
    _quiet_axes(ax)

    for start, end in _corner_spans(track):
        ax.axvspan(start, end, color=_hex(CURVE_BAND), linewidth=0, zorder=0)

    # El auto de siempre: gris, de contexto (como "la anterior" en el panel). El más rápido:
    # naranja y arriba, es lo que se mira.
    ax.plot(normal.position, normal.expected, color=gray, linewidth=2, zorder=2,
            solid_joinstyle="round")  # fmt: skip
    ax.plot(faster.position, faster.expected, color=orange, linewidth=2.4, zorder=3,
            solid_joinstyle="round", solid_capstyle="round")  # fmt: skip

    # Donde chocan: una cruz en tinta (no en rojo: el rojo es de los pianitos) y la frase.
    if said["crash"]:
        x, y = faster.crashed_at, faster.expected[-1]
        ax.plot(x, y, marker="X", markersize=11, color=INK, markeredgecolor=PANEL,
                markeredgewidth=1.5, zorder=4, clip_on=False)  # fmt: skip
        ax.annotate(
            said["crash"],
            (x, y),
            xytext=(12, -2),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=10,
        )

    # Con el auto más rápido, antes del choque, un susto que pasa: si cayó de verdad (menos de
    # SCARE monedas) lejos de donde chocó, se marca, así el gráfico no parece un choque sin aviso
    # previo.
    if faster.crashed_at is not None:
        before = (faster.position > 0.1) & (faster.position < faster.crashed_at - 0.05)
        if before.any() and faster.expected[before].min() < SCARE:
            k = np.flatnonzero(before)[np.argmin(faster.expected[before])]
            ax.annotate(
                text["scare"].format(low=_number(faster.expected[k], 0, mark)),
                (faster.position[k], faster.expected[k]),
                xytext=(-10, -4),
                textcoords="offset points",
                ha="right",
                va="center",
                color=SOFT,
                fontsize=9,
            )

    # El pozo del auto de siempre en la segunda mitad de la vuelta, si la dio entera (con la
    # pista angosta puede chocar antes de la mitad, y ahí no hay "y sigue" que contar).
    late = normal.position > 0.5
    if normal.crashed_at is None and late.any():
        low_at = np.flatnonzero(late)[np.argmin(normal.expected[late])]
        low = _number(normal.expected[low_at], 0, mark)
        ax.annotate(
            text["dip"].format(speed=f"{speeds[0]:g}", low=low),
            (normal.position[low_at], normal.expected[low_at]),
            xytext=(0, 26),
            textcoords="offset points",
            ha="center",
            color=SOFT,
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": SOFT, "linewidth": 0.8},
        )

    top = max(normal.expected.max(), faster.expected.max())
    ax.set_ylim(0, top * 1.18)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], text["ticks"])
    ax.set_xlabel(text["x"], color=SOFT)
    ax.set_ylabel(text["y"], color=SOFT)

    handles = [
        Line2D([0], [0], color=gray, linewidth=2),
        Line2D([0], [0], color=orange, linewidth=2.4),
        Patch(facecolor=_hex(CURVE_BAND), edgecolor="none"),
    ]
    names = [said["normal"], said["faster"], text["corners"]]
    ax.legend(handles, names, frameon=False, loc="lower left", labelcolor=SOFT, fontsize=9)

    fig.text(0.012, 0.965, said["title"], ha="left", va="top", color=INK, fontsize=14)
    fig.text(0.012, 0.905, said["subtitle"], ha="left", va="top", color=SOFT, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PANEL)
    plt.close(fig)
