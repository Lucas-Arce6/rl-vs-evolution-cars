"""La libreta del entrenamiento, guardada para mirarla después: la tabla (CSV) y el gráfico (PNG).

El gráfico muestra cómo aprende el piloto, con la regla del P1 (vueltas por intento de 45 s)
contra cuánto lleva practicado (horas de manejo, sumando todos los autos de la planilla):
- en gris, practicando con duda: el promedio de los últimos 100 intentos;
- en azul, con puntos, el examen sin duda: el piloto manejando solo lo que aprendió.

El azul va por arriba del gris: la duda (el ruido para probar cosas nuevas) le cuesta vueltas.
El último punto azul es el examen final, después del último estudio (en la tabla, la fila
"final").
El eje de abajo es el mismo que va a usar la comparación con la evolución (etapa 3).
Los textos están en castellano y en inglés (`lang="en"`, para el README).
"""

import csv
import math
from pathlib import Path
from typing import TYPE_CHECKING

from autos import theme
from autos.report import INK, PANEL, SOFT, _end_label, _hex, _pyplot, _quiet_axes

if TYPE_CHECKING:  # solo para los tipos: así la tabla y el gráfico no cargan PyTorch
    from rl.training import Round

COLUMNS = [
    "ronda",
    "pasos",
    "horas_de_manejo",
    "reloj_s",
    "intentos",
    "monedas_por_intento",
    "vueltas_por_intento",
    "duda_volante",
    "duda_pedal",
    "examen_vueltas",
    "examen_mejor_vuelta_s",
    "examen_termino",
]

TEXTS = {
    "es": {
        "hours": "horas de manejo (todos los autos sumados)",
        "laps": "vueltas por intento de 45 s",
        "practice": "practicando, con duda",
        "exam": "examen, sin duda",
    },
    "en": {
        "hours": "hours of driving (all cars added up)",
        "laps": "laps per 45 s attempt",
        "practice": "practicing, with noise",
        "exam": "exam, no noise",
    },
}


def save_rounds_csv(rounds: list["Round"], path: Path, final: "Round | None" = None) -> None:
    """Una fila por ronda y, al final, la fila "final" (después del último estudio).

    Sin examen (o sin intentos todavía), las celdas quedan vacías.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(str(r.number), r) for r in rounds]
    if final is not None:
        rows.append(("final", final))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for name, r in rows:
            exam = r.exam
            writer.writerow(
                [
                    name,
                    r.steps,
                    f"{r.driving_seconds / 3600:.3f}",
                    f"{r.wall_seconds:.1f}",
                    r.attempts,
                    _cell(r.mean_coins, 1),
                    _cell(r.mean_laps, 3),
                    f"{r.doubt[0]:.3f}",
                    f"{r.doubt[1]:.3f}",
                    "" if exam is None else f"{exam.laps:.3f}",
                    "" if exam is None else _cell(exam.best_lap, 2),
                    "" if exam is None else exam.ending,
                ]
            )


def _cell(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}" if math.isfinite(value) else ""


def save_practice_chart(
    rounds: list["Round"], path: Path, title: str, lang: str = "es", final: "Round | None" = None
) -> None:
    """El gráfico de cómo aprende: vueltas por intento contra horas de manejo.

    final: cómo quedó después del último estudio; su examen es el último punto azul.
    """
    plt = _pyplot()
    text = TEXTS[lang]
    practice = [
        (r.driving_seconds / 3600, r.mean_laps) for r in rounds if math.isfinite(r.mean_laps)
    ]
    everything = [*rounds, final] if final is not None else rounds
    exams = [(r.driving_seconds / 3600, r.exam) for r in everything if r.exam is not None]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(PANEL)
    _quiet_axes(ax)
    gray, blue = _hex(theme.AVERAGE), _hex(theme.LEADER)
    if practice:
        xs, ys = zip(*practice, strict=True)
        ax.plot(xs, ys, color=gray, linewidth=2, label=text["practice"], solid_capstyle="round")
        _end_label(ax, xs[-1], ys[-1], gray, f"{ys[-1]:.1f}")
    if exams:
        xs = [x for x, _ in exams]
        ys = [e.laps for _, e in exams]
        ax.plot(
            xs,
            ys,
            color=blue,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=PANEL,
            markeredgewidth=1.5,
            label=text["exam"],
            solid_capstyle="round",
        )
        _end_label(ax, xs[-1], ys[-1], blue, f"{ys[-1]:.1f}")

    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=12)
    ax.set_xlabel(text["hours"], color=SOFT)
    ax.set_ylabel(text["laps"], color=SOFT)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # El examen primero en la leyenda (se dibuja último para quedar arriba).
        ax.legend(handles[::-1], labels[::-1], frameon=False, loc="lower right", labelcolor=SOFT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PANEL)
    plt.close(fig)
