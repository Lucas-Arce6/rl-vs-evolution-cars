"""El informe de la comparación: las tablas de cada corrida, el resumen, el veredicto y el gráfico."""

import math
from dataclasses import replace

import pytest

from rl.compare_report import (
    load_run,
    save_comparison_chart,
    save_run_csv,
    save_summary_md,
    summarize,
    verdict,
)
from rl.comparison import Candidate, Run
from rl.evaluation import Exam

BUDGET = 3 * 3600.0


def candidate(point, hours, laps, best_lap=math.inf, ending="time", wall=None) -> Candidate:
    exam = Exam(
        laps=laps, best_lap=best_lap, ending=ending, seconds=45.0 if ending == "time" else 7.25
    )
    wall = point * 1.5 if wall is None else wall
    return Candidate(
        point=point, practice_seconds=hours * 3600, wall_seconds=wall, exam=exam, brains=None
    )


def a_run(method="evolucion", seed=0, candidates=None, knobs=()) -> Run:
    if candidates is None:
        candidates = (
            candidate(1, 0.2, 0.7, ending="crash"),
            candidate(2, 0.9, 4.8611111111111111, 8.9),
            candidate(3, 2.6, 5.0805555555555556, 8.7),
        )
    wall = candidates[-1].wall_seconds if candidates else 0.0
    return Run(method, seed, BUDGET, tuple(candidates), wall, knobs)


def test_run_csv_round_trip(tmp_path):
    run = a_run(knobs=("hidden_neurons=16", "gamma=0.995"))
    path = tmp_path / "evolucion-s0.csv"
    save_run_csv(run, path)
    assert load_run(path) == run  # exacto: elegir desde la tabla da el mismo elegido


def test_load_run_needs_a_known_name(tmp_path):
    path = tmp_path / "otra-cosa.csv"
    save_run_csv(a_run(), path)
    with pytest.raises(ValueError, match="evolucion-s0.csv"):
        load_run(path)


def test_verdict():
    assert verdict([5.1, 5.2, 5.3], [4.9, 5.0, 5.05], higher_is_better=True) == "evolucion"
    assert verdict([5.1, 5.2, 5.3], [4.9, 5.0, 5.05], higher_is_better=False) == "ppo"
    assert verdict([5.1, 5.2, 5.3], [5.0, 5.1, 5.4], higher_is_better=True) == "empate"
    assert verdict([1.0, 1.5, 2.0], [2.0, 2.5, 3.0], higher_is_better=False) == "empate"  # se tocan
    assert verdict([5.2], [5.0], higher_is_better=True) == "sin veredicto"  # una sola semilla
    assert verdict([5.2, 5.3], [5.0, 5.1], higher_is_better=True) == "sin veredicto"  # pide 3


def test_summary_rows():
    runs = [a_run(), a_run("ppo", 0)]
    away = {
        ("evolucion", 0): Exam(4.84, 8.5, "time", 45.0),
        ("ppo", 0): Exam(0.4, math.inf, "crash", 6.0),
    }
    rows = summarize(runs, BUDGET, away)
    evo = rows[0]
    assert (evo.method, evo.seed) == ("evolucion", 0)
    assert evo.at_hour == pytest.approx(4.8611111111111111)  # el mejor con 1 h: el punto 2
    assert evo.laps == pytest.approx(5.0805555555555556) and evo.point == 3
    assert evo.first_lap_hours == pytest.approx(0.9)
    assert evo.full_exam_hours == pytest.approx(0.9)
    assert evo.full_exam_minutes == pytest.approx(3.0 / 60)
    assert evo.away_laps == 4.84 and evo.away_ending == "time"
    assert evo.spent_hours == pytest.approx(2.6)  # lo gastado de verdad: el último candidato
    assert rows[1].away_ending == "crash"


def test_summary_without_laps(tmp_path):
    never = a_run(
        "evolucion",
        1,
        (candidate(1, 0.5, 0.3, ending="crash"), candidate(2, 1.0, 0.8, ending="stall")),
    )
    empty = a_run("ppo", 1, ())
    rows = summarize([never, empty], BUDGET, {("evolucion", 1): Exam(0.1, math.inf, "crash", 2.0)})
    assert rows[0].first_lap_hours is None and rows[0].full_exam_hours is None
    assert math.isinf(rows[0].best_lap)
    assert rows[1].laps is None and rows[1].point is None and rows[1].away_laps is None
    assert rows[1].spent_hours is None
    save_summary_md(rows, tmp_path / "resumen.md")
    text = (tmp_path / "resumen.md").read_text(encoding="utf-8")
    assert "nunca" in text and "sin candidato" in text
    assert "sin vuelta s" not in text  # sin vuelta cronometrada no hay segundos
    save_comparison_chart([never, empty], tmp_path / "comparacion.png", BUDGET)
    assert (tmp_path / "comparacion.png").stat().st_size > 0


def test_report_rejects_mixed_runs():
    with pytest.raises(ValueError, match="presupuesto"):
        summarize([a_run(), replace(a_run("ppo"), budget_seconds=2 * 3600.0)], BUDGET, {})
    with pytest.raises(ValueError, match="perillas"):
        summarize([a_run(), a_run("ppo", knobs=("hidden_neurons=32",))], BUDGET, {})
    with pytest.raises(ValueError, match="presupuesto"):
        summarize([a_run()], 20 * 3600.0, {})  # la carpeta es de otro presupuesto


def test_summary_md_has_medians_and_verdicts(tmp_path):
    runs = [a_run(seed=s) for s in range(3)] + [
        a_run("ppo", s, (candidate(1, 2.8, 4.9 + s / 100, 8.7),)) for s in range(3)
    ]
    path = tmp_path / "resumen.md"
    save_summary_md(summarize(runs, BUDGET, {}), path)
    text = path.read_text(encoding="utf-8")
    assert "Mediana" in text and "evolución" in text.lower()
    assert (
        "| Horas hasta la primera vuelta | 0,90 (de 0,90 a 0,90) | 2,80 (de 2,80 a 2,80) | evolución |"
        in text
    )
    # El reloj depende de cuántos núcleos usa cada uno: se muestra, pero sin veredicto.
    clock = [line for line in text.splitlines() if line.startswith("| Minutos de reloj")]
    assert len(clock) == 2 and all("informativo" in line for line in clock)
    spent = (
        "| Horas de manejo gastadas | 2,60 (de 2,60 a 2,60) | 2,80 (de 2,80 a 2,80) | informativo"
    )
    assert spent in text


@pytest.mark.parametrize("lang", ["es", "en"])
def test_chart_both_languages(tmp_path, lang):
    runs = [a_run(seed=s) for s in range(3)] + [a_run("ppo", s) for s in range(3)]
    path = tmp_path / f"comparacion-{lang}.png"
    save_comparison_chart(runs, path, BUDGET, lang)
    assert path.stat().st_size > 10_000
