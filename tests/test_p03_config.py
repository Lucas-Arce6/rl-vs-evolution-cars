"""Tests de las perillas del entorno: valores de fábrica, sí o no, errores y a quién va cada una."""

import pytest

from rl.config import EnvConfig, split_overrides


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
