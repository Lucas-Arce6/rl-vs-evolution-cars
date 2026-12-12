"""La evolución del P1 contando horas de manejo: la misma vara que PPO y la misma regla."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autos.brain import Brains
from autos.config import Config
from autos.evolution import Evolution
from autos.race import RaceResult
from autos.storage import load_champion
from autos.track import Track
from rl.comparison import elect
from rl.config import EnvConfig
from rl.episodes import Episodes
from rl.evaluation import Exam, better, exam_of, take_exam
from rl.evolution_run import CountedRaces, evolve, run_counted_race
from rl.pilot import raw_outputs

CHAMPION = Path(__file__).resolve().parents[1] / "champions" / "parque-gen29.npz"
CFG = Config(race_seconds=10, workers=1)
TRACK = Track.from_name(CFG.track_name, CFG)


def mixed_brains(n_random: int = 7) -> Brains:
    """El campeón de la gen. 29 (aguanta) y cerebros al azar (chocan o los saca el comisario)."""
    champion = load_champion(CHAMPION).brains
    return Brains.concat([champion, Brains.random(n_random, CFG, np.random.default_rng(3))])


# --- La misma vara -------------------------------------------------------------------------


def test_same_yardstick():
    """Los segundos en pista de la evolución son los mismos que cuenta PPO (Episodes)."""
    brains = mixed_brains()
    _, on_track = run_counted_race(brains, CFG)

    eps = Episodes(len(brains), TRACK, CFG, EnvConfig(), np.random.default_rng(0))
    obs = eps.observe()
    while eps.active.any():
        obs = eps.step(raw_outputs(brains, obs)).obs

    assert np.array_equal(on_track, eps.time)  # auto por auto, el mismo tiempo en pista
    assert on_track.sum() == pytest.approx(eps.driving_seconds, abs=1e-9)
    assert on_track[0] == pytest.approx(CFG.race_seconds)  # el campeón aguanta la tanda
    assert (on_track[1:] < CFG.race_seconds).any()  # y algún cerebro al azar no


def test_exam_of_matches_take_exam():
    """El examen de cada auto sacado de la tanda es el mismo que correrlo solo."""
    brains = mixed_brains()
    result, on_track = run_counted_race(brains, CFG)
    endings = set()
    for i in range(len(brains)):
        solo = take_exam(brains.select(np.array([i])), CFG, TRACK)
        assert exam_of(result, on_track, i, TRACK) == solo, i
        endings.add(solo.ending)
    assert "time" in endings and len(endings) > 1  # el test mira más de un final


def test_counted_races_split_is_the_same():
    """Repartir los autos en 2 núcleos da exactamente lo mismo que correrlos acá."""
    brains = mixed_brains()
    here = CountedRaces(CFG)
    split = CountedRaces(replace(CFG, workers=2))
    try:
        split.warm_up()  # abrir los núcleos antes, como hace evolve
        (result_1, on_track_1), (result_2, on_track_2) = here.run(brains), split.run(brains)
    finally:
        here.close()
        split.close()
    assert np.array_equal(on_track_1, on_track_2)
    for name in ("progress", "crashed", "stalled", "best_lap"):
        assert np.array_equal(getattr(result_1, name), getattr(result_2, name)), name
    assert result_1.time == result_2.time


# --- La misma regla ------------------------------------------------------------------------


def exam(laps: float, best_lap: float = np.inf) -> Exam:
    return Exam(laps=laps, best_lap=best_lap, ending="time", seconds=45.0)


def test_better_rule():
    assert better(exam(3.0), exam(2.9))  # más vueltas gana
    assert not better(exam(2.9), exam(3.0))
    assert better(exam(3.0, 8.5), exam(3.0, 8.7))  # a iguales vueltas, la vuelta más rápida
    assert not better(exam(3.0, 8.7), exam(3.0, 8.5))
    assert better(exam(3.0, 8.5), exam(3.0))  # una vuelta cronometrada le gana a ninguna
    assert not better(exam(3.0, 8.5), exam(3.0, 8.5))  # empate total: se queda el primero
    assert better(exam(0.1), None)  # contra nadie, gana cualquiera


# --- La evolución con presupuesto ----------------------------------------------------------

TOY = Config(n_cars=20, elite=2, race_seconds=3, workers=1, seed=4)
TOY_TRACK = Track.from_name(TOY.track_name, TOY)


def p01_generations(n: int) -> list[tuple[Brains, RaceResult, np.ndarray]]:
    """Las primeras n generaciones de la evolución del P1, sin tocarla: cada población, su
    tanda y los segundos en pista de cada auto."""
    evolution = Evolution(TOY_TRACK, TOY)
    generations = []
    for _ in range(n):
        brains = evolution.race.brains
        result, on_track = run_counted_race(brains, TOY)
        generations.append((brains, result, on_track))
        evolution.close_generation(result)
    return generations


def test_evolve_is_the_p01_evolution():
    run = evolve(TOY, budget_seconds=150.0)
    n = len(run.candidates)
    assert n >= 3, "el juguete tiene que llegar a varias generaciones"
    assert run.method == "evolucion" and run.seed == TOY.seed
    for c, (brains, result, _) in zip(run.candidates, p01_generations(n), strict=True):
        best = int(np.argmax(result.progress))
        assert c.exam.laps == result.progress[best] / TOY_TRACK.n_samples
        assert c.brains.hidden_w.shape == (1, TOY.hidden_neurons, brains.hidden_w.shape[2])
        assert any(np.array_equal(c.brains.hidden_w[0], w) for w in brains.hidden_w)


def test_evolution_never_exceeds_budget():
    budget = 150.0
    run = evolve(TOY, budget_seconds=budget)
    n = len(run.candidates)
    spent = np.cumsum([on_track.sum() for _, _, on_track in p01_generations(n + 1)])
    for c, total in zip(run.candidates, spent[:n], strict=True):
        assert c.practice_seconds == pytest.approx(total)
    assert run.candidates[-1].practice_seconds <= budget
    assert spent[n] > budget  # la generación siguiente se habría pasado: se descartó
    # El reloj total incluye la generación descartada: se corrió igual.
    assert run.wall_seconds > run.candidates[-1].wall_seconds


def test_generation_candidate_is_its_best_car():
    run = evolve(TOY, budget_seconds=150.0)
    generations = p01_generations(len(run.candidates))
    for c, (brains, result, on_track) in zip(run.candidates, generations, strict=True):
        assert take_exam(c.brains, TOY, TOY_TRACK) == c.exam
        for i in range(len(brains)):
            assert not better(exam_of(result, on_track, i, TOY_TRACK), c.exam)


def test_budget_smaller_than_first_generation():
    run = evolve(TOY, budget_seconds=0.5)
    assert run.candidates == ()
    assert elect(run.candidates, run.budget_seconds) is None
    assert run.wall_seconds > 0  # la tanda que no entró también gastó reloj


def test_workers_start_before_the_clock(monkeypatch):
    """Abrir los núcleos (en Windows, cada uno vuelve a importar todo) no cuenta en el reloj."""
    warmed = []

    def slow_warm_up(self):
        time.sleep(0.6)
        warmed.append(True)

    monkeypatch.setattr(CountedRaces, "warm_up", slow_warm_up)
    run = evolve(TOY, budget_seconds=150.0)
    assert warmed == [True]
    assert run.candidates[0].wall_seconds < 0.6
