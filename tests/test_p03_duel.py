"""El cara a cara: los dos rivales en la misma tanda, sus vueltas, el intervalo y el veredicto.

Corre con los rivales de verdad (`champions/duelo-*.npz`): una tanda de 45 s de dos autos tarda
menos de un segundo.
"""

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from autos.brain import Brains, brain_inputs
from autos.config import PEDAL_ACTIVATIONS, Config
from autos.storage import load_champion
from rl.critic import expected_top
from rl.duel import (
    DRIVING_FREE,
    CommentatorLap,
    Duel,
    duel_config,
    rival_from_champion,
    rival_from_pilot,
    run_duel,
)
from rl.evaluation import take_exam
from rl.storage import load_pilot

CHAMPIONS = Path(__file__).resolve().parents[1] / "champions"
EVOLUTION = rival_from_champion(load_champion(CHAMPIONS / "duelo-evolucion.npz"))
PPO = rival_from_pilot(load_pilot(CHAMPIONS / "duelo-ppo.npz"))
RIVALS = (EVOLUTION, PPO)
CFG = duel_config(EVOLUTION, PPO, [])


def run_to_the_end(duel: Duel) -> list:
    """Corre la tanda entera y devuelve la posición de cada tic."""
    standings = []
    while not duel.done:
        duel.tick()
        standings.append(duel.standing())
    return standings


@pytest.fixture(scope="module")
def parque():
    """Una tanda entera en el Parque, corrida una vez para varios tests: (duel, posiciones)."""
    duel = Duel(RIVALS, CFG, "parque")
    return duel, run_to_the_end(duel)


# --- El mismo mundo ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("track_name", "knobs", "endings"),
    [
        ("parque", [], {"time"}),
        ("costanera", [], {"time"}),
        ("costanera", ["track_width=50"], {"time", "crash"}),  # PPO choca a los 3,3 s
        ("parque", ["stall_seconds=0.5"], {"stall"}),  # nadie llega al checkpoint a tiempo
    ],
)
def test_same_world(track_name, knobs, endings):
    """Cada auto del cara a cara hace exactamente lo mismo que solo en su examen, con su propia
    Config: terminando la tanda, chocando (pista angosta) o sacado por el comisario."""
    knobs = ["race_seconds=15", *knobs]  # con 15 s alcanza: pasan curvas y la largada
    verdict, _ = run_duel(RIVALS, duel_config(*RIVALS, knobs), track_name)
    for rival, exam in zip(RIVALS, verdict.exams, strict=True):
        own = Config.with_overrides(knobs, base=replace(rival.cfg, track_name=track_name))
        assert exam == take_exam(rival.brains, own)
    assert {exam.ending for exam in verdict.exams} == endings


def test_lap_times(parque):
    """Cada vuelta cronometrada: la más rápida es la mejor vuelta de la tanda."""
    duel, _ = parque
    for i in range(2):
        assert len(duel.lap_times[i]) == 5
        assert min(duel.lap_times[i]) == pytest.approx(duel.race.best_lap[i])
    assert duel.lap_times[0][0] == pytest.approx(9.48, abs=0.02)  # la primera larga parado


# --- Quién va adelante ---------------------------------------------------------------------


def test_start_is_even():
    """Largan del mismo punto: nadie va primero hasta que uno se adelanta."""
    duel = Duel(RIVALS, CFG, "parque")
    assert duel.standing().even
    assert duel.standing().interval is None
    duel.tick()
    assert duel.standing().even
    assert duel.standing().interval is None


def test_interval_is_stable(parque):
    """En el Parque la evolución nunca va atrás; el intervalo final, unos 0,4 s."""
    _, standings = parque
    for s in standings:
        assert s.even or s.order == (0, 1)
        assert s.interval is None or s.interval >= 0
    assert 0.3 <= standings[-1].interval <= 0.5


def test_crashed_rival_is_passed():
    """Pista angosta en la Costanera: PPO choca, queda segundo y sin intervalo."""
    cfg = duel_config(EVOLUTION, PPO, ["track_width=50"])
    duel = Duel(RIVALS, cfg, "costanera")
    run_to_the_end(duel)
    assert duel.race.crashed[1] and not duel.race.crashed[0]
    standing = duel.standing()
    assert standing.order == (0, 1)
    assert standing.interval is None
    verdict = duel.verdict()
    assert verdict.winner == 0
    assert verdict.interval is None
    assert duel.ended_at[1] < duel.ended_at[0]


def test_twins_tie():
    """El piloto contra sí mismo: parejos toda la tanda y empate."""
    duel = Duel((PPO, PPO), CFG, "parque")
    assert all(s.even for s in run_to_the_end(duel))
    assert duel.verdict().winner is None
    assert duel.verdict().interval is None


def test_verdict_only_at_the_end(parque):
    running = Duel(RIVALS, CFG, "parque")
    running.tick()
    assert running.verdict() is None
    verdict = parque[0].verdict()
    assert verdict.winner == 0
    assert 0.3 <= verdict.interval <= 0.5


# --- Rivales que no encajan ----------------------------------------------------------------


def changed(name: str, value):
    """Otro valor válido para la perilla `name` (para armar un rival distinto)."""
    if name == "pedal_activation":
        return next(p for p in PEDAL_ACTIVATIONS if p != value)
    if name == "track_name":
        return "costanera" if value != "costanera" else "parque"
    if name == "mutation_rate":  # es una parte, de 0 a 1
        return value / 2
    return value + 1


@pytest.mark.parametrize("name", [f.name for f in fields(Config)])
def test_every_knob_is_compared(name):
    """Toda perilla fuera de DRIVING_FREE tiene que ser igual en los dos; las de adentro no."""
    other = replace(PPO, cfg=replace(PPO.cfg, **{name: changed(name, getattr(PPO.cfg, name))}))
    if name in DRIVING_FREE:
        duel_config(EVOLUTION, other, [])
    else:
        with pytest.raises(ValueError, match=name):
            duel_config(EVOLUTION, other, [])


def test_rejects_mismatched_rivals():
    faster = replace(PPO, cfg=replace(PPO.cfg, max_speed=400.0))
    with pytest.raises(ValueError, match="max_speed"):
        duel_config(EVOLUTION, faster, [])

    cfg4 = replace(PPO.cfg, hidden_neurons=4)
    small = replace(PPO, cfg=cfg4, brains=Brains.random(1, cfg4, np.random.default_rng(0)))
    with pytest.raises(ValueError, match="hidden_neurons"):
        duel_config(EVOLUTION, small, [])

    with pytest.raises(ValueError, match="hidden_neurons"):
        duel_config(EVOLUTION, PPO, ["hidden_neurons=4"])
    with pytest.raises(ValueError, match="--track"):
        duel_config(EVOLUTION, PPO, ["track_name=costanera"])
    with pytest.raises(ValueError, match="nope"):
        duel_config(EVOLUTION, PPO, ["nope=1"])


def test_world_knobs_change_both():
    cfg = duel_config(EVOLUTION, PPO, ["max_speed=360", "seed=7"])
    assert cfg.max_speed == 360.0
    assert cfg.hidden_neurons == EVOLUTION.cfg.hidden_neurons


def test_rival_details():
    assert (EVOLUTION.key, EVOLUTION.name, EVOLUTION.detail) == (
        "evolucion",
        "Evolución",
        "generación 15",
    )
    assert (PPO.key, PPO.name, PPO.detail) == ("ppo", "PPO", "ronda 293")
    assert EVOLUTION.critic is None and PPO.critic is not None


# --- De nuevo y otra pista -----------------------------------------------------------------


def test_restart_and_next_track():
    duel = Duel(RIVALS, CFG, "parque")
    for _ in range(700):
        duel.tick()
    assert duel.lap_times[0]  # ya dio una vuelta
    duel.start()
    assert duel.race.time == 0
    assert duel.lap_times == [[], []]
    assert duel.standing().even
    assert duel.track_name == "parque"
    duel.next_track()
    assert duel.track_name == "costanera"
    assert duel.race.time == 0
    duel.next_track()
    assert duel.track_name == "parque"


def test_pause_stops_the_clock():
    duel = Duel(RIVALS, CFG, "parque")
    duel.paused = True
    duel.tick()
    assert duel.race.time == 0


# --- El comentarista de la vuelta ----------------------------------------------------------


def test_commentator_sees_what_the_pilot_sees():
    """Lo que espera cobrar sale de lo mismo que ve el piloto: sus rayos y su velocidad."""
    duel = Duel(RIVALS, CFG, "parque")
    for _ in range(4):
        for _ in range(97):
            duel.tick()
        race = duel.race
        seen = brain_inputs(race.readings[1:2], race.cars.speed[1:2], CFG)
        assert duel.expected == pytest.approx(PPO.critic.value(seen)[0])


def test_commentator_scale_comes_from_the_pilot():
    pilot = load_pilot(CHAMPIONS / "duelo-ppo.npz")
    top = expected_top(pilot.cfg, pilot.env_cfg, pilot.ppo_cfg)
    assert PPO.expected_top == pytest.approx(top)
    assert Duel(RIVALS, CFG, "parque").expected_top == pytest.approx(top)
    assert EVOLUTION.expected_top is None


def test_duel_needs_a_commentator():
    with pytest.raises(ValueError, match="comentarista"):
        Duel((EVOLUTION, EVOLUTION), CFG, "parque")


def test_commentator_lap_rolls_over():
    """Al cruzar la largada, la vuelta de ahora pasa a ser la anterior y empieza una vacía."""
    lap = CommentatorLap(10)
    for progress, value in ((0, 1.0), (5, 2.0), (9, 3.0)):
        lap.add(progress, value)
    assert np.isnan(lap.previous).all()
    lap.add(10, 4.0)
    # los puntitos que saltó llevan el valor del siguiente que anotó
    assert lap.previous.tolist() == [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    assert lap.current[0] == 4.0
    assert np.isnan(lap.current[1:]).all()


def test_commentator_lap_fills_skipped_points():
    """En una curva el auto puede pasar más de un puntito por tic: no quedan agujeros. Y si
    retrocede detrás de la largada, eso es la vuelta anterior y no se anota en la de ahora."""
    lap = CommentatorLap(10)
    lap.add(0, 1.0)
    lap.add(3, 2.0)
    assert lap.current[:4].tolist() == [1.0, 2.0, 2.0, 2.0]
    lap.add(8, 3.0)
    lap.add(11, 4.0)  # cruza la largada salteando el 9 y el 10
    assert lap.previous[8:].tolist() == [3.0, 4.0]
    assert lap.current[:2].tolist() == [4.0, 4.0]
    lap.add(9, 5.0)  # retrocedió detrás de la largada
    assert lap.lap == 1 and lap.point == 1
    assert np.isnan(lap.current[2:]).all() and lap.previous[9] == 4.0


def test_commentator_dips_in_the_curve(parque):
    """En el Parque se preocupa en un solo lugar: la curva a tres cuartos de vuelta."""
    duel, _ = parque
    previous = duel.commentator.previous
    n = len(previous)
    assert np.isfinite(previous).all()  # la vuelta anterior, entera y sin agujeros
    low = int(np.nanargmin(previous))
    assert 0.65 * n <= low <= 0.85 * n
    assert np.nanmin(previous) <= np.nanmedian(previous) - 3


def test_expected_top_moved():
    """La escala del comentarista vive en rl/critic.py; train_ppo usa la misma."""
    import rl.critic
    import train_ppo

    assert train_ppo.expected_top is rl.critic.expected_top
