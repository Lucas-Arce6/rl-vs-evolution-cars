"""Tests del comentarista de NumPy y de guardar el piloto (con el formato del campeón del P1)."""

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from autos.brain import Brains
from autos.config import Config
from autos.storage import load_champion
from rl.config import EnvConfig, PPOConfig
from rl.critic import Critic
from rl.storage import Pilot, load_pilot, save_pilot

CHAMPION = Path(__file__).resolve().parents[1] / "champions" / "parque-gen29.npz"


def make_critic(rng: np.random.Generator, sizes=(6, 64, 64, 1)) -> Critic:
    weights = [rng.normal(size=(b, a)) for a, b in pairwise(sizes)]
    biases = [rng.normal(size=b) for b in sizes[1:]]
    return Critic(weights, biases)


def make_pilot(best_lap: float = 8.25) -> Pilot:
    rng = np.random.default_rng(3)
    cfg = Config(seed=4)
    return Pilot(
        brains=Brains.random(1, cfg, rng),
        critic=make_critic(rng),
        cfg=cfg,
        env_cfg=EnvConfig(crash_penalty=5.0),
        ppo_cfg=PPOConfig(gamma=0.995),
        round=12,
        steps=98_304,
        driving_seconds=1234.5,
        laps=4.75,
        best_lap=best_lap,
    )


def test_critic_value_by_hand():
    # Una neurona en el medio: tanh(1*0.5 + 2*0.25 + 0) = tanh(1); después 3 * eso + 1.
    critic = Critic(
        weights=[np.array([[1.0, 2.0]]), np.array([[3.0]])],
        biases=[np.array([0.0]), np.array([1.0])],
    )
    value = critic.value(np.array([[0.5, 0.25], [0.0, 0.0]]))
    assert value.shape == (2,)
    assert value[0] == pytest.approx(3 * math.tanh(1.0) + 1)
    assert value[1] == pytest.approx(1.0)
    assert critic.n_weights == 2 + 1 + 1 + 1


def test_critic_rejects_layers_that_do_not_fit():
    with pytest.raises(ValueError, match="encaja"):
        Critic(weights=[np.zeros((4, 6)), np.zeros((1, 5))], biases=[np.zeros(4), np.zeros(1)])


@pytest.mark.parametrize("best_lap", [8.25, math.inf])
def test_pilot_round_trip(tmp_path, best_lap):
    pilot = make_pilot(best_lap)
    path = tmp_path / "sub" / "piloto.npz"
    save_pilot(path, pilot)
    loaded = load_pilot(path)
    for name in ("hidden_w", "hidden_b", "output_w", "output_b"):
        assert np.array_equal(getattr(loaded.brains, name), getattr(pilot.brains, name))
    for a, b in zip(loaded.critic.weights + loaded.critic.biases,
                    pilot.critic.weights + pilot.critic.biases, strict=True):  # fmt: skip
        assert np.array_equal(a, b)
    assert loaded.cfg == pilot.cfg and loaded.env_cfg == pilot.env_cfg
    assert loaded.ppo_cfg == pilot.ppo_cfg
    assert (loaded.round, loaded.steps) == (12, 98_304)
    assert loaded.driving_seconds == 1234.5 and loaded.laps == 4.75
    assert loaded.best_lap == best_lap
    assert not path.with_name("piloto.npz.tmp").exists()


def test_p01_loader_reads_the_pilot(tmp_path):
    # El champion.py del P1 tiene que poder abrir al piloto sin cambiarle nada.
    pilot = make_pilot()
    path = tmp_path / "piloto.npz"
    save_pilot(path, pilot)
    champion = load_champion(path)
    assert np.array_equal(champion.brains.output_w, pilot.brains.output_w)
    assert champion.cfg == pilot.cfg
    assert champion.generation == 12 and champion.score == 4.75 and champion.best_lap == 8.25


def test_load_pilot_of_a_p01_champion_fails_clearly():
    with pytest.raises(ValueError, match="evolución"):
        load_pilot(CHAMPION)


def test_missing_pilot_says_how_to_train(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_ppo.py"):
        load_pilot(tmp_path / "no-hay.npz")
