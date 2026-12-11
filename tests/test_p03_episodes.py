"""Tests de los intentos: el mismo mundo que el P1, el premio, y cómo termina cada intento."""

from pathlib import Path

import numpy as np
import pytest

from autos.autopilot import autopilot
from autos.brain import PEDAL, Brains
from autos.config import Config
from autos.race import Race
from autos.storage import load_champion
from autos.track import Track
from rl.config import EnvConfig
from rl.episodes import Episodes
from rl.pilot import raw_outputs

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)
CHAMPION = Path(__file__).resolve().parents[1] / "champions" / "parque-gen29.npz"


def episodes(n=1, cfg=CFG, env_cfg=None, track=TRACK, seed=0) -> Episodes:
    env_cfg = env_cfg or EnvConfig()
    return Episodes(n, track, cfg, env_cfg, np.random.default_rng(seed))


def drive_with_autopilot(eps: Episodes):
    steer, pedal = autopilot(eps.cars, eps.track, eps.cfg)
    return eps.step_controls(steer, pedal)


def test_starts_at_the_line_like_p01():
    eps = episodes(3)
    x, y, heading = TRACK.start_pose()
    assert np.array_equal(eps.cars.x, np.full(3, x))
    assert np.array_equal(eps.cars.y, np.full(3, y))
    assert np.array_equal(eps.cars.heading, np.full(3, heading))
    obs = eps.observe()
    assert obs.shape == (3, CFG.n_rays + 1)
    assert (obs >= 0).all() and (obs <= 1).all()
    assert eps.active.all() and (eps.coins == 0).all() and (eps.time == 0).all()


def run_both(brains: Brains, track: Track, cfg: Config):
    """Corre el mismo cerebro en una tanda del P1 y en los intentos del P3, tic a tic."""
    race = Race(brains, track, cfg)
    eps = Episodes(1, track, cfg, EnvConfig(), np.random.default_rng(0))
    obs = eps.observe()
    ticks = 0
    while True:
        result = eps.step(raw_outputs(brains, obs))
        obs = result.obs
        race.step()
        ticks += 1
        # El mismo lugar en cada tic, bit a bit.
        assert race.cars.x[0] == eps.cars.x[0] and race.cars.y[0] == eps.cars.y[0], ticks
        if result.terminated[0] or result.truncated[0]:
            break
    assert race.done, "el intento terminó antes (o después) que la tanda del P1"
    return race.result(), eps, result


@pytest.mark.parametrize("track_name", ["parque", "costanera"])
def test_same_world_as_p01_race(track_name):
    champion = load_champion(CHAMPION)
    track = Track.from_name(track_name, champion.cfg)
    p01, eps, last = run_both(champion.brains, track, champion.cfg)
    assert eps.cars.best_progress[0] == p01.progress[0]
    assert bool(last.crashed[0]) == bool(p01.crashed[0])
    assert bool(last.stalled[0]) == bool(p01.stalled[0])
    assert eps.time[0] == p01.time
    assert eps.best_lap[0] == p01.best_lap[0]
    if track_name == "costanera":
        assert last.crashed[0] and last.terminated[0]  # el campeón de la gen. 29 choca ahí
    else:
        assert last.truncated[0] and not last.terminated[0]  # da vueltas hasta el final


def test_same_world_when_marshal_retires():
    brains = Brains.zeros(1, CFG)
    brains.output_b[:, PEDAL] = -20.0  # pedal en 0: no se mueve
    p01, eps, last = run_both(brains, TRACK, CFG)
    assert p01.stalled[0] and last.stalled[0] and last.terminated[0]
    assert eps.time[0] == p01.time == pytest.approx(CFG.stall_seconds)


def test_coins_add_up_to_p01_score():
    champion = load_champion(CHAMPION)
    eps = Episodes(1, TRACK, champion.cfg, EnvConfig(), np.random.default_rng(0))
    obs, total = eps.observe(), 0.0
    while True:
        result = eps.step(raw_outputs(champion.brains, obs))
        obs, total = result.obs, total + result.reward[0]
        if result.terminated[0] or result.truncated[0]:
            break
    assert total == eps.cars.best_progress[0] == eps.coins[0]
    assert total > 4 * TRACK.n_samples  # más de 4 vueltas en 45 s


def head_into_the_wall(eps: Episodes, row: int = 0) -> None:
    eps.cars.heading[row] += np.pi / 2


def test_crash_is_terminated_and_pays_penalty():
    eps = episodes(env_cfg=EnvConfig(crash_penalty=50.0))
    head_into_the_wall(eps)
    for _ in range(600):
        result = eps.step_controls(np.zeros(1), np.ones(1))
        if result.terminated[0]:
            break
    assert result.crashed[0] and result.terminated[0] and not result.truncated[0]
    assert not result.stalled[0]
    assert result.reward[0] < 0  # la multa pesa más que lo poco que avanzó en ese tic


def test_time_limit_is_truncated_with_real_observation():
    eps = episodes(cfg=Config(race_seconds=1.0))
    for tick in range(1, 61):
        result = drive_with_autopilot(eps)
        if tick < 60:
            assert not result.truncated[0]
    assert result.truncated[0] and not result.terminated[0]
    # Lo que ve de verdad al cortarse el tiempo, no los sensores apagados de un auto chocado.
    assert result.obs[0, -1] > 0  # velocidad
    assert (result.obs[0, :-1] > 0).all()  # rayos


def test_finished_rows_stay_still_until_reset():
    eps = episodes()
    head_into_the_wall(eps)
    while not eps.step_controls(np.zeros(1), np.ones(1)).terminated[0]:
        pass
    x, time, coins = eps.cars.x.copy(), eps.time.copy(), eps.coins.copy()
    result = eps.step_controls(np.zeros(1), np.ones(1))
    assert result.reward[0] == 0
    assert not (result.terminated[0] or result.truncated[0] or result.crashed[0])
    assert np.array_equal(eps.cars.x, x) and np.array_equal(eps.time, time)
    assert np.array_equal(eps.coins, coins) and not eps.active[0]


def test_reset_rows_only_touches_those_rows():
    eps = episodes(3)
    for _ in range(90):
        drive_with_autopilot(eps)
    before = (eps.cars.x.copy(), eps.time.copy(), eps.coins.copy())
    eps.reset_rows(np.array([False, True, False]))
    x, y, _ = TRACK.start_pose()
    assert eps.cars.x[1] == x and eps.cars.y[1] == y and eps.cars.speed[1] == 0
    assert eps.time[1] == 0 and eps.coins[1] == 0 and eps.cars.best_progress[1] == 0
    for row in (0, 2):
        assert eps.cars.x[row] == before[0][row]
        assert eps.time[row] == before[1][row] and eps.coins[row] == before[2][row]


def test_random_start_is_on_track_and_does_not_pay_the_jump():
    eps = episodes(50, env_cfg=EnvConfig(random_start=True))
    starts = eps.cars.progress.copy()
    assert len(np.unique(starts)) > 10  # largadas distintas
    assert np.array_equal(eps.cars.best_progress, starts)
    corners = eps.cars.corners(CFG)
    assert TRACK.on_track_near(corners, eps.cars.progress).all()
    assert (eps.coins == 0).all()
    result = drive_with_autopilot(eps)
    # El primer paso paga solo lo nuevo: casi nada, porque largan parados.
    assert (result.reward <= 1).all()
    assert np.array_equal(result.reward, eps.cars.best_progress - starts)


def test_random_start_first_lap_not_timed():
    eps = episodes()
    eps.reset_rows(np.array([True]), start_at=np.array([TRACK.n_samples - 5]))
    while eps.cars.laps(TRACK)[0] < 1:
        drive_with_autopilot(eps)
    assert eps.best_lap[0] == np.inf  # media vuelta no es una vuelta
    while eps.cars.laps(TRACK)[0] < 2:
        drive_with_autopilot(eps)
    assert np.isfinite(eps.best_lap[0])


def test_action_repeat_repeats_and_stops_at_the_end():
    eps = episodes(env_cfg=EnvConfig(action_repeat=4))
    eps.step_controls(np.zeros(1), np.ones(1))
    assert eps.time[0] == pytest.approx(4 * CFG.dt)

    # Un auto que choca en el segundo tic de los cuatro: el tiempo queda en 2 tics.
    crash = episodes(env_cfg=EnvConfig(action_repeat=4))
    head_into_the_wall(crash)
    gap = TRACK.width / 2 - CFG.car_length / 2  # cuánto le falta a la trompa para tocar
    step = CFG.max_speed * CFG.dt  # lo que avanza en un tic a fondo (unos 5 px)
    ahead = gap - 1.5 * step  # lo acerca a la pared: la toca a mitad del segundo tic
    crash.cars.x[0] += np.cos(crash.cars.heading[0]) * ahead
    crash.cars.y[0] += np.sin(crash.cars.heading[0]) * ahead
    crash.cars.speed[0] = CFG.max_speed
    result = crash.step_controls(np.zeros(1), np.zeros(1))
    assert result.crashed[0]
    assert crash.time[0] == pytest.approx(2 * CFG.dt)


def test_driving_seconds_counts_only_cars_on_track():
    eps = episodes(2)
    head_into_the_wall(eps, row=1)
    crash_ticks = None
    for tick in range(1, 121):
        steer, pedal = autopilot(eps.cars, TRACK, CFG)  # el 0 maneja bien
        steer[1], pedal[1] = 0.0, 1.0  # el 1 va derecho a la pared
        result = eps.step_controls(steer, pedal)
        if result.crashed[1]:
            crash_ticks = tick
    assert crash_ticks is not None and eps.active[0]
    assert eps.driving_seconds == pytest.approx((120 + crash_ticks) * CFG.dt)


@pytest.fixture
def looked_at(monkeypatch):
    """Cuenta a cuántos autos en pista se les calculan los rayos (lo más caro de cada tic)."""
    import rl.episodes

    counts = []
    original = rl.episodes.read_sensors

    def spy(cars, track, cfg):
        counts.append(int(cars.alive.sum()))
        return original(cars, track, cfg)

    monkeypatch.setattr(rl.episodes, "read_sensors", spy)
    return counts


def test_reset_rows_only_looks_at_those_rows(looked_at):
    eps = episodes(5)
    for _ in range(30):
        drive_with_autopilot(eps)
    looked_at.clear()
    obs = eps.reset_rows(np.array([False, True, False, True, False]))
    assert sum(looked_at) == 2  # los otros 3 no cambiaron: no hace falta volver a mirarlos
    assert obs.shape == (2, CFG.n_rays + 1)
    assert np.array_equal(obs, eps.observe()[[1, 3]])


def test_time_limit_looks_at_each_car_once(looked_at):
    eps = episodes(3)
    eps.time[0] = CFG.race_seconds - CFG.dt  # al auto 0 se le acaba el tiempo en este paso
    looked_at.clear()
    result = drive_with_autopilot(eps)
    assert result.truncated.tolist() == [True, False, False]
    assert sum(looked_at) == 3  # el 0 al cortarse, y los otros dos al final del paso


def test_parked_car_survival_vs_progress():
    # Parado 60 tics (1 s): el premio mal puesto paga 60 monedas; el bueno, ninguna.
    for reward, expected in (("survival", 60.0), ("progress", 0.0)):
        eps = episodes(env_cfg=EnvConfig(reward=reward))
        for _ in range(60):
            eps.step_controls(np.zeros(1), np.zeros(1))
        assert eps.coins[0] == expected, reward
        assert eps.laps[0] == 0.0


def test_laps_count_from_start():
    eps = episodes()
    eps.reset_rows(np.ones(1, dtype=bool), start_at=np.array([100]))
    assert eps.start[0] == 100 and eps.laps[0] == 0.0
    eps.cars.best_progress[0] = 100 + TRACK.n_samples // 10
    assert eps.laps[0] == pytest.approx(0.1, abs=1 / TRACK.n_samples)
