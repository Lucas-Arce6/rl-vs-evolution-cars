"""Tests del piloto: sus salidas crudas, activadas como en el P1, dan lo mismo que un cerebro del P1."""

import numpy as np
import pytest

from autos.brain import Brains
from autos.config import Config
from rl.pilot import controls, raw_outputs


@pytest.mark.parametrize("pedal", ["sigmoid", "tanh"])
def test_controls_match_p01_think(pedal):
    cfg = Config(pedal_activation=pedal)
    rng = np.random.default_rng(0)
    brains = Brains.random(20, cfg, rng)
    inputs = rng.random((20, cfg.n_rays + 1))
    steer, pedal_out = controls(raw_outputs(brains, inputs), cfg)
    # Bit a bit: el piloto de PPO tiene que manejar exactamente igual que un cerebro del P1.
    assert np.array_equal(np.column_stack([steer, pedal_out]), brains.think(inputs, cfg)[1])


def test_raw_outputs_shape():
    cfg = Config()
    brains = Brains.random(7, cfg, np.random.default_rng(1))
    raw = raw_outputs(brains, np.full((7, cfg.n_rays + 1), 0.5))
    assert raw.shape == (7, 2)


def test_raw_outputs_are_not_squashed():
    # Las crudas pueden pasar de 1: la activación recién se aplica en `controls`.
    cfg = Config()
    brains = Brains.zeros(1, cfg)
    brains.output_b[:] = [5.0, -7.0]
    raw = raw_outputs(brains, np.zeros((1, cfg.n_rays + 1)))
    assert raw.tolist() == [[5.0, -7.0]]
