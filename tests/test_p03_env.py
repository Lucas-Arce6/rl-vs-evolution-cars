"""Tests del entorno de un auto: pasa los chequeos de Gymnasium y de SB3, y no recorta nada."""

import warnings

import numpy as np
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env as gymnasium_check
from stable_baselines3.common.env_checker import check_env as sb3_check

from autos.config import Config
from rl.config import EnvConfig
from rl.env import CarEnv

# Gymnasium y SB3 recomiendan acciones de -1 a 1 (así el ruido de exploración de PPO, que
# arranca en 1, tiene sentido). Acá el piloto decide las salidas crudas del cerebro del P1 a
# propósito: la activación del P1 las aplasta, y un ruido de 1 en crudo mueve el volante de forma
# razonable. Ese es el único aviso permitido.
ALLOWED = "symmetric and normalized"


def warnings_besides_the_allowed(check) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check(CarEnv())
    return [str(w.message) for w in caught if ALLOWED not in str(w.message)]


def test_passes_gymnasium_check():
    other = warnings_besides_the_allowed(lambda env: gymnasium_check(env, skip_render_check=True))
    assert not other, other


def test_passes_sb3_check():
    other = warnings_besides_the_allowed(sb3_check)
    assert not other, other


def test_spaces():
    env = CarEnv(Config(n_rays=7), EnvConfig(action_limit=4.0))
    assert env.observation_space == spaces.Box(0.0, 1.0, (8,), np.float32)
    assert env.action_space == spaces.Box(-4.0, 4.0, (2,), np.float32)
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and obs.dtype == np.float32 and info == {}


def test_reset_with_seed_is_repeatable():
    env = CarEnv(env_cfg=EnvConfig(random_start=True))
    first, _ = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    other, _ = env.reset(seed=4)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_step_reports_how_it_ended():
    env = CarEnv()
    env.reset(seed=0)
    env.episodes.cars.heading[0] += np.pi / 2  # mirando a la pared
    for _ in range(600):
        _, reward, terminated, truncated, info = env.step(np.array([0.0, 10.0], np.float32))
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info["crashed"] and not info["stalled"]
    assert isinstance(reward, float) and isinstance(terminated, bool)
    assert info["coins"] == env.episodes.coins[0] and info["best_lap"] == np.inf


def test_env_passes_raw_actions_unclipped(monkeypatch):
    env = CarEnv()
    env.reset(seed=0)
    received = []
    original = env.episodes.step

    def spy(raw):
        received.append(np.array(raw))
        return original(raw)

    monkeypatch.setattr(env.episodes, "step", spy)
    env.step(np.array([0.0, 20.0], np.float32))  # 20 está fuera del rango de ±10
    assert received[0].tolist() == [[0.0, 20.0]]
