"""El informe de la comparación (etapa 3): la tabla de cada corrida, el resumen y el gráfico.

Cada corrida se guarda en su tabla (`evolucion-s0.csv`, `ppo-s2.csv`...): un renglón por
candidato y un último renglón "fin" con el presupuesto, el reloj total y las perillas. Los
números van con todos sus decimales: elegir desde la tabla tiene que dar el mismo elegido que
eligió la corrida (si se redondeara, dos exámenes distintos podrían empatar).

El resumen (`resumen.md`) tiene dos tablas: cada corrida, y la mediana de las semillas de cada
método con su rango y el veredicto de cada medida. **El veredicto se fijó antes de ver los
resultados:** un método gana una medida solo si todas sus semillas están mejor que todas las del
otro (los rangos no se tocan); si no, empate. Con una sola semilla, no hay veredicto.

El gráfico pone a los dos métodos en el mismo eje (vueltas en el examen de 45 s): a la izquierda
contra horas de manejo (la práctica, la misma vara para los dos) y a la derecha contra minutos de
reloj (lo que tarda en la compu). Sin PyTorch.
"""

import csv
import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from autos.report import INK, PANEL, RULE, SOFT, _hex, _pyplot, _quiet_axes
from rl.comparison import METHODS, Candidate, Run, elect, first_full_exam, first_lap
from rl.evaluation import Exam
from rl.theme import METHOD_COLORS

AT_HOUR = 3600.0  # la foto temprana: el mejor con una hora de manejo
MIN_SEEDS = 3  # con menos semillas por método no hay veredicto (el diseño pide 3)
COLUMNS = [
    "punto",
    "segundos_de_manejo",
    "reloj_s",
    "vueltas",
    "mejor_vuelta_s",
    "termino",
    "examen_s",
    "presupuesto_s",
    "reloj_total_s",
    "perillas",
]
END_ROW = "fin"
NAME = re.compile(rf"^({'|'.join(METHODS)})-s(\d+)$")
METHOD_NAMES = {"evolucion": "evolución", "ppo": "PPO"}
ENDINGS = {"time": "aguantó", "crash": "chocó", "stall": "lo sacó el comisario"}


def run_stem(method: str, seed: int) -> str:
    """El nombre de los archivos de una corrida, sin la extensión: `evolucion-s0`."""
    return f"{method}-s{seed}"


# --- La tabla de cada corrida --------------------------------------------------------------


def save_run_csv(run: Run, path: Path) -> None:
    """Un renglón por candidato y el renglón "fin" (presupuesto, reloj total y perillas)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for c in run.candidates:
            e = c.exam
            lap = repr(e.best_lap) if math.isfinite(e.best_lap) else ""
            writer.writerow(
                [c.point, repr(c.practice_seconds), repr(c.wall_seconds), repr(e.laps), lap]
                + [e.ending, repr(e.seconds), "", "", ""]
            )
        writer.writerow(
            [END_ROW, "", "", "", "", "", ""]
            + [repr(run.budget_seconds), repr(run.wall_seconds), " ".join(run.knobs)]
        )


def load_run(path: Path) -> Run:
    """Lee la tabla de una corrida. El método y la semilla salen del nombre del archivo."""
    match = NAME.match(path.stem)
    if match is None:
        raise ValueError(
            f'"{path.name}" no es una tabla de corrida: se llaman como evolucion-s0.csv o ppo-s2.csv'
        )
    candidates, end = [], None
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["punto"] == END_ROW:
                end = row
                continue
            exam = Exam(
                laps=float(row["vueltas"]),
                best_lap=float(row["mejor_vuelta_s"]) if row["mejor_vuelta_s"] else math.inf,
                ending=row["termino"],
                seconds=float(row["examen_s"]),
            )
            candidates.append(
                Candidate(
                    point=int(row["punto"]),
                    practice_seconds=float(row["segundos_de_manejo"]),
                    wall_seconds=float(row["reloj_s"]),
                    exam=exam,
                    brains=None,
                )
            )
    if end is None:
        raise ValueError(f'a "{path.name}" le falta el renglón "fin": la corrida no terminó')
    return Run(
        method=match.group(1),
        seed=int(match.group(2)),
        budget_seconds=float(end["presupuesto_s"]),
        candidates=tuple(candidates),
        wall_seconds=float(end["reloj_total_s"]),
        knobs=tuple(end["perillas"].split()),
    )


# --- El resumen ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """Una corrida en el resumen. None: no hubo (sin candidato, o nunca llegó al hito).

    at_hour: las vueltas del mejor con una hora de manejo.
    laps, best_lap, ending, point: el elegido con el presupuesto entero.
    first_lap_*, full_exam_*: cuándo llegó a la primera vuelta y a aguantar los 45 s, en horas
        de manejo y en minutos de reloj.
    wall_minutes: el reloj de toda la corrida.
    spent_hours: las horas de manejo gastadas de verdad (las del último candidato). Ninguno
        gasta el presupuesto exacto: la evolución descarta la generación que no entra y PPO deja
        libre la reserva de su último examen.
    away_laps, away_ending: el examen del elegido en la pista que nunca vio (la Costanera).
    """

    method: str
    seed: int
    at_hour: float | None
    laps: float | None
    best_lap: float | None
    ending: str | None
    point: int | None
    first_lap_hours: float | None
    first_lap_minutes: float | None
    full_exam_hours: float | None
    full_exam_minutes: float | None
    wall_minutes: float
    spent_hours: float | None
    away_laps: float | None
    away_ending: str | None


def check_runs(runs: list[Run], budget_seconds: float) -> None:
    """Que todas las corridas sean comparables: el mismo presupuesto y las mismas perillas."""
    for run in runs:
        if not math.isclose(run.budget_seconds, budget_seconds, rel_tol=1e-12):
            raise ValueError(
                f"{run_stem(run.method, run.seed)} tiene otro presupuesto "
                f"({run.budget_seconds / 3600:g} h, no {budget_seconds / 3600:g} h): usá otra "
                "carpeta (--out) o borrá de esa carpeta las tablas viejas"
            )
    knobs = {tuple(sorted(run.knobs)) for run in runs}
    if len(knobs) > 1:
        raise ValueError(
            "las corridas de la carpeta tienen distintas perillas "
            f"({' / '.join(' '.join(k) or 'de fábrica' for k in sorted(knobs))}): "
            "usá otra carpeta (--out) para cada experimento"
        )


def summarize(
    runs: list[Run], budget_seconds: float, away: dict[tuple[str, int], Exam]
) -> list[Row]:
    """Una fila por corrida, en orden: primero la evolución, después PPO, y por semilla.

    away: el examen en la Costanera del elegido de cada corrida, por (método, semilla).
    """
    check_runs(runs, budget_seconds)
    rows = []
    for run in sorted(runs, key=lambda r: (METHODS.index(r.method), r.seed)):
        early = elect(run.candidates, AT_HOUR)
        chosen = elect(run.candidates, budget_seconds)
        lap, full = first_lap(run.candidates), first_full_exam(run.candidates)
        trip = away.get((run.method, run.seed))
        rows.append(
            Row(
                method=run.method,
                seed=run.seed,
                at_hour=None if early is None else early.exam.laps,
                laps=None if chosen is None else chosen.exam.laps,
                best_lap=None if chosen is None else chosen.exam.best_lap,
                ending=None if chosen is None else chosen.exam.ending,
                point=None if chosen is None else chosen.point,
                first_lap_hours=None if lap is None else lap.practice_seconds / 3600,
                first_lap_minutes=None if lap is None else lap.wall_seconds / 60,
                full_exam_hours=None if full is None else full.practice_seconds / 3600,
                full_exam_minutes=None if full is None else full.wall_seconds / 60,
                wall_minutes=run.wall_seconds / 60,
                spent_hours=(
                    run.candidates[-1].practice_seconds / 3600 if run.candidates else None
                ),
                away_laps=None if trip is None else trip.laps,
                away_ending=None if trip is None else trip.ending,
            )
        )
    return rows


def verdict(evolution: list[float], ppo: list[float], higher_is_better: bool) -> str:
    """Quién gana una medida: "evolucion", "ppo", "empate" o "sin veredicto".

    Gana un método solo si todas sus semillas están mejor que todas las del otro, y cada uno
    tiene al menos `MIN_SEEDS` semillas.
    """
    if len(evolution) < MIN_SEEDS or len(ppo) < MIN_SEEDS:
        return "sin veredicto"
    if not higher_is_better:
        evolution, ppo = [-v for v in evolution], [-v for v in ppo]
    if min(evolution) > max(ppo):
        return "evolucion"
    if min(ppo) > max(evolution):
        return "ppo"
    return "empate"


def _number(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def _cell(value: float | None, decimals: int = 2, missing: str = "nunca") -> str:
    return missing if value is None or not math.isfinite(value) else _number(value, decimals)


@dataclass(frozen=True)
class Measure:
    """Una medida del resumen: cómo sacarla de una fila y qué es mejor."""

    label: str
    value: Callable[[Row], float | None]
    higher_is_better: bool
    missing: str  # cómo se dice que no hubo (sin vuelta, nunca, sin candidato)
    decimals: int = 2
    # Sin veredicto: se muestra para entender, pero no mide al método (el reloj depende de
    # cuántos núcleos usa cada uno; las horas gastadas, de dónde corta cada uno).
    informative: str | None = None


CORES = "informativo: la evolución usa varios núcleos y PPO uno"


MEASURES = (
    Measure(
        "Horas de manejo gastadas",
        lambda r: r.spent_hours,
        False,
        "nada",
        informative="informativo",
    ),
    Measure("Vueltas con una hora de manejo", lambda r: r.at_hour, True, "sin candidato"),
    Measure("Vueltas del elegido (presupuesto entero)", lambda r: r.laps, True, "sin candidato"),
    Measure("Mejor vuelta del elegido (s)", lambda r: r.best_lap, False, "sin vuelta"),
    Measure("Horas hasta la primera vuelta", lambda r: r.first_lap_hours, False, "nunca"),
    Measure("Horas hasta aguantar los 45 s", lambda r: r.full_exam_hours, False, "nunca"),
    Measure(
        "Minutos de reloj hasta aguantar los 45 s",
        lambda r: r.full_exam_minutes,
        False,
        "nunca",
        1,
        CORES,
    ),
    Measure("Minutos de reloj en total", lambda r: r.wall_minutes, False, "nunca", 1, CORES),
    Measure("Vueltas en la Costanera (nunca la vio)", lambda r: r.away_laps, True, "sin candidato"),
)


def _values(rows: list[Row], method: str, measure: Measure) -> list[float]:
    """Los valores de un método, con lo que no hubo como lo peor (0 vueltas, o infinito)."""
    worst = 0.0 if measure.higher_is_better else math.inf
    values = [measure.value(r) for r in rows if r.method == method]
    return [worst if v is None else v for v in values]


def _median_cell(values: list[float], measure: Measure) -> str:
    if not values:
        return "—"
    median = _cell(statistics.median(values), measure.decimals, measure.missing)
    if len(values) == 1:
        return median
    low = _cell(min(values), measure.decimals, measure.missing)
    high = _cell(max(values), measure.decimals, measure.missing)
    return f"{median} (de {low} a {high})"


def _timed(row: Row) -> bool:
    """¿El elegido tiene una vuelta cronometrada? (para escribir "s" solo si hay segundos)"""
    return row.best_lap is not None and math.isfinite(row.best_lap)


def _away(row: Row) -> str:
    if row.away_laps is None:
        return "sin candidato"
    return f"{_number(row.away_laps)} ({ENDINGS[row.away_ending]})"


def save_summary_md(rows: list[Row], path: Path) -> None:
    """Las dos tablas del resumen, en castellano (van a `docs/experiments/p03_comparacion.md`)."""
    lines = [
        "## Cada corrida",
        "",
        (
            "| Método | Semilla | Con 1 h | Elegido: vueltas | Mejor vuelta | Cómo terminó "
            "| Gen. o ronda | Horas hasta la 1.ª vuelta | Horas hasta aguantar 45 s "
            "| Reloj hasta aguantar 45 s | Horas gastadas | Reloj total | Costanera |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        chosen = r.laps is not None
        lines.append(
            "| "
            + " | ".join(
                [
                    METHOD_NAMES[r.method],
                    str(r.seed),
                    _cell(r.at_hour, missing="sin candidato"),
                    _cell(r.laps, missing="sin candidato"),
                    _cell(r.best_lap, missing="sin vuelta") + (" s" if _timed(r) else ""),
                    ENDINGS[r.ending] if chosen else "—",
                    str(r.point) if chosen else "—",
                    _cell(r.first_lap_hours),
                    _cell(r.full_exam_hours),
                    _cell(r.full_exam_minutes, 1) + (" min" if r.full_exam_minutes else ""),
                    _cell(r.spent_hours, missing="nada"),
                    f"{_number(r.wall_minutes, 1)} min",
                    _away(r),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Mediana de las semillas (y su rango)",
        "",
        "| Medida | Evolución | PPO | Veredicto |",
        "|---|---|---|---|",
    ]
    for m in MEASURES:
        evolution, ppo = _values(rows, "evolucion", m), _values(rows, "ppo", m)
        if m.informative is not None:
            shown = m.informative
        else:
            winner = verdict(evolution, ppo, m.higher_is_better)
            shown = METHOD_NAMES.get(winner, winner)
        lines.append(
            f"| {m.label} | {_median_cell(evolution, m)} | {_median_cell(ppo, m)} | {shown} |"
        )
    lines += [
        "",
        (
            "Veredicto (fijado antes de ver los resultados): un método gana una medida solo si todas "
            "sus semillas están mejor que todas las del otro; si los rangos se tocan, empate. Con "
            "menos de 3 semillas por método, sin veredicto. Lo que no hubo cuenta como lo peor (0 "
            "vueltas, o nunca). El reloj es informativo: la evolución reparte sus tandas en varios "
            "núcleos (`workers`) y PPO corre en un solo proceso, así que mide la compu tanto como al "
            "método. Ninguno gasta el presupuesto exacto: la evolución descarta la generación que no "
            "entra y PPO deja libre la reserva de su último examen (ver las horas gastadas)."
        ),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --- El gráfico ----------------------------------------------------------------------------

TEXTS = {
    "es": {
        "title": "Evolución contra PPO, con el mismo presupuesto de manejo",
        "subtitle": "Cada escalón es un examen de 45 s sin duda en el Parque. "
        "Línea gruesa: semilla 0; finas: las otras semillas.",
        "hours": "horas de manejo (todos los autos sumados)",
        "minutes": "minutos de reloj en la compu",
        "laps": "vueltas en el examen de 45 s",
        "hour_mark": "1 h",
    },
    "en": {
        "title": "Evolution vs PPO, with the same driving budget",
        "subtitle": "Each step is a 45 s noise-free exam on the Parque track. "
        "Thick line: seed 0; thin lines: the other seeds.",
        "hours": "hours of driving (all cars added up)",
        "minutes": "minutes of wall-clock time on the PC",
        "laps": "laps in the 45 s exam",
        "hour_mark": "1 h",
    },
}
LEGEND_NAMES = {"es": METHOD_NAMES, "en": {"evolucion": "evolution", "ppo": "PPO"}}


def save_comparison_chart(
    runs: list[Run], path: Path, budget_seconds: float, lang: str = "es"
) -> None:
    """Los dos métodos aprendiendo: vueltas del examen contra horas de manejo y contra reloj.

    Una línea por corrida, en escalones: cada examen vale hasta el siguiente. Color por método;
    la semilla 0 (la oficial, la del cara a cara) gruesa y encima, las otras finas y claras.
    """
    plt = _pyplot()
    text = TEXTS[lang]
    fig, (by_hours, by_clock) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(PANEL)
    for ax in (by_hours, by_clock):
        _quiet_axes(ax)

    budget_hours = budget_seconds / 3600
    top, longest = 1.0, 1.0
    # La semilla 0 se dibuja al final: queda arriba de las otras.
    for run in sorted(runs, key=lambda r: (r.seed == 0, METHODS.index(r.method), r.seed)):
        if not run.candidates:
            continue
        main = run.seed == 0
        style = {
            "color": _hex(METHOD_COLORS[run.method]),
            "linewidth": 2.2 if main else 1.2,
            "alpha": 1.0 if main else 0.45,
            "drawstyle": "steps-post",
            "solid_joinstyle": "round",
        }
        laps = [c.exam.laps for c in run.candidates]
        hours = [c.practice_seconds / 3600 for c in run.candidates]
        minutes = [c.wall_seconds / 60 for c in run.candidates]
        # El último examen vale hasta el final del presupuesto.
        by_hours.plot([*hours, budget_hours], [*laps, laps[-1]], **style)
        by_clock.plot(minutes, laps, **style)
        top, longest = max(top, *laps), max(longest, minutes[-1])

    # La foto temprana: la marca de una hora de manejo.
    if budget_hours > 1:
        by_hours.axvline(1.0, color=RULE, linewidth=1, zorder=0)
        by_hours.annotate(
            text["hour_mark"],
            (1.0, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -2),
            textcoords="offset points",
            va="top",
            color=SOFT,
            fontsize=9,
        )
    by_hours.set_xlim(0, budget_hours)
    by_hours.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))  # horas enteras
    by_clock.set_xlim(0, longest * 1.03)
    by_hours.set_ylim(0, top * 1.08)
    by_hours.set_xlabel(text["hours"], color=SOFT)
    by_clock.set_xlabel(text["minutes"], color=SOFT)
    by_hours.set_ylabel(text["laps"], color=SOFT)

    present = [m for m in METHODS if any(r.method == m for r in runs)]
    handles = [Line2D([0], [0], color=_hex(METHOD_COLORS[m]), linewidth=2.2) for m in present]
    names = [LEGEND_NAMES[lang][m] for m in present]
    by_clock.legend(handles, names, frameon=False, loc="lower right", labelcolor=SOFT)

    fig.text(0.012, 0.965, text["title"], ha="left", va="top", color=INK, fontsize=14)
    fig.text(0.012, 0.905, text["subtitle"], ha="left", va="top", color=SOFT, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PANEL)
    plt.close(fig)
