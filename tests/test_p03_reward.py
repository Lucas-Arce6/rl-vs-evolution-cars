"""Tests del premio: se paga la pista nueva, nada más (y la multa, solo al chocar)."""

import numpy as np

from rl.config import EnvConfig
from rl.reward import coins_for


def test_new_track_pays():
    coins = coins_for(np.array([10]), np.array([13]), np.array([False]), EnvConfig())
    assert coins.tolist() == [3.0]


def test_coin_value_scales_the_pay():
    coins = coins_for(np.array([10]), np.array([13]), np.array([False]), EnvConfig(coin_value=0.5))
    assert coins.tolist() == [1.5]


def test_going_back_or_repeating_pays_nothing():
    # best_progress no baja nunca: ir para atrás o volver a pasar por lo ya pasado deja 13 en 13.
    coins = coins_for(np.array([13]), np.array([13]), np.array([False]), EnvConfig())
    assert coins.tolist() == [0.0]


def test_crash_penalty_only_on_crash():
    cfg = EnvConfig(crash_penalty=50.0)
    coins = coins_for(np.array([10, 10]), np.array([13, 13]), np.array([True, False]), cfg)
    assert coins.tolist() == [3.0 - 50.0, 3.0]
