"""Tests de las perillas del entorno y de PPO: de fábrica, sí o no, errores y a quién va cada una."""

from dataclasses import fields

import pytest

from autos.config import Config
from rl.config import EnvConfig, PPOConfig, split_overrides


def test_defaults():
    cfg = EnvConfig()
    assert cfg.coin_value == 1.0
    assert cfg.crash_penalty == 0.0
    assert cfg.random_start is False
    assert cfg.action_repeat == 1
    assert cfg.action_limit == 10.0


def test_bool_knobs_parse_words():
    # En Python, bool("false") da True: por eso las perillas de sí o no se leen con palabras.
    assert EnvConfig.with_overrides(["random_start=false"]).random_start is False
    assert EnvConfig.with_overrides(["random_start=Sí"]).random_start is True
    assert EnvConfig.with_overrides(["random_start=1"]).random_start is True
    assert EnvConfig.with_overrides(["random_start=NO"]).random_start is False
    with pytest.raises(ValueError, match="true o false"):
        EnvConfig.with_overrides(["random_start=quizás"])


def test_overrides_convert_types_and_keep_base():
    base = EnvConfig(crash_penalty=5.0)
    cfg = EnvConfig.with_overrides(["action_repeat=4"], base=base)
    assert cfg.action_repeat == 4 and isinstance(cfg.action_repeat, int)
    assert cfg.crash_penalty == 5.0  # la que no se nombra queda como en la base


def test_invalid_values_explain():
    with pytest.raises(ValueError, match="action_repeat"):
        EnvConfig(action_repeat=0)
    with pytest.raises(ValueError, match="coin_value"):
        EnvConfig.with_overrides(["coin_value=-1"])
    with pytest.raises(ValueError, match="crash_penalty"):
        EnvConfig(crash_penalty=-1.0)
    with pytest.raises(ValueError, match="action_limit"):
        EnvConfig(action_limit=0.0)
    with pytest.raises(ValueError, match="un número"):
        EnvConfig.with_overrides(["coin_value=mucho"])


def test_split_sends_each_knob_home():
    car, env = split_overrides(["max_speed=400", "random_start=true"])
    assert car == ["max_speed=400"]
    assert env == ["random_start=true"]


def test_unknown_knob_lists_both():
    with pytest.raises(ValueError) as error:
        split_overrides(["nope=1"])
    message = str(error.value)
    assert '"nope"' in message
    assert "max_speed" in message and "random_start" in message


def test_split_needs_field_equals_value():
    with pytest.raises(ValueError, match="campo=valor"):
        split_overrides(["random_start"])


def test_action_repeat_must_be_whole():
    # Un 2.0 escrito en el código pasaba la validación y rompía el `range` más tarde.
    with pytest.raises(ValueError, match="action_repeat"):
        EnvConfig(action_repeat=2.0)
    with pytest.raises(ValueError, match="action_repeat"):
        EnvConfig(action_repeat=True)


def test_ppo_defaults_are_valid():
    cfg = PPOConfig()
    assert cfg.n_envs == 64
    assert cfg.batch_size <= cfg.n_envs * cfg.n_steps
    assert cfg.device == "cpu"
    assert cfg.critic_neurons == 64 and cfg.critic_layers == 2


@pytest.mark.parametrize(
    "change",
    [
        {"batch_size": 10**9},
        {"gamma": 0.0},
        {"gamma": 1.5},
        {"gae_lambda": -0.1},
        {"gae_lambda": 1.1},
        {"clip_range": 0.0},
        {"ent_coef": -0.01},
        {"device": "tpu"},
        {"critic_layers": 0},
        {"learning_rate": 0.0},
        {"n_envs": 0},
        {"total_steps": 0},
    ],
)
def test_ppo_rejects_bad_values(change):
    name = next(iter(change))
    with pytest.raises(ValueError, match=name):
        PPOConfig(**change)


def test_ppo_overrides():
    cfg = PPOConfig.with_overrides(["gamma=0.995", "n_envs=16"])
    assert cfg.gamma == 0.995 and cfg.n_envs == 16 and isinstance(cfg.n_envs, int)
    assert cfg.device == "cpu"  # la que no se nombra queda de fábrica


def test_split_overrides_three_ways():
    car, env, ppo = split_overrides(
        ["seed=3", "crash_penalty=5", "gamma=0.995"], kinds=(Config, EnvConfig, PPOConfig)
    )
    assert (car, env, ppo) == (["seed=3"], ["crash_penalty=5"], ["gamma=0.995"])


def test_no_knob_name_repeats():
    # Si dos clases tuvieran la misma perilla, --set no sabría a cuál mandarla.
    names = [f.name for kind in (Config, EnvConfig, PPOConfig) for f in fields(kind)]
    assert len(names) == len(set(names))
