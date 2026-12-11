"""Tests de manejar vos y ver el premio: monedas, cómo termina cada intento y la captura."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

from pathlib import Path

import numpy as np
import pytest

import drive_reward
from autos.config import Config
from autos.track import Track
from rl.config import EnvConfig

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)


def session(cfg=CFG, use_autopilot=False, env_cfg=None) -> drive_reward.RewardDrive:
    track = TRACK if cfg.track_name == CFG.track_name else Track.from_name(cfg.track_name, cfg)
    return drive_reward.RewardDrive(track, cfg, env_cfg or EnvConfig(), use_autopilot)


def drive_for(s: drive_reward.RewardDrive, seconds: float, steer=0.0, pedal=0.0) -> None:
    for _ in range(round(seconds / s.cfg.dt)):
        s.tick(steer, pedal)


def test_autopilot_collects_coins():
    s = session(use_autopilot=True)
    drive_for(s, 5.0)
    hud = s.hud()
    assert hud.coins > 0
    assert hud.coins == s.episodes.cars.best_progress[0]  # una moneda por muestra de pista nueva
    assert hud.ending is None and hud.attempt == 1
    assert hud.coins_per_second > 0
    assert hud.recent_rate.shape == (round(drive_reward.RATE_SECONDS / CFG.dt),)
    assert hud.speed_kmh > 0 and hud.elapsed == pytest.approx(5.0)


def test_crash_ends_attempt_and_freezes():
    s = session()
    s.episodes.cars.heading[0] += np.pi / 2  # mirando a la pared
    drive_for(s, 3.0, pedal=1.0)
    hud = s.hud()
    assert hud.ending == "crash"
    x, coins, elapsed = s.episodes.cars.x[0], hud.coins, hud.elapsed
    drive_for(s, 1.0, pedal=1.0)  # con el intento terminado, nada se mueve
    assert s.episodes.cars.x[0] == x
    assert s.hud().coins == coins and s.hud().elapsed == elapsed
    assert (s.hud().sensors == 0).all()  # chocado: los sensores se apagan


def test_stall_ending():
    s = session()
    drive_for(s, CFG.stall_seconds + 0.1)  # sin pedal: no llega a ningún checkpoint
    hud = s.hud()
    assert hud.ending == "stall"
    assert hud.elapsed == pytest.approx(CFG.stall_seconds)


def test_time_ending():
    s = session(cfg=Config(race_seconds=2.0), use_autopilot=True)
    drive_for(s, 3.0)
    hud = s.hud()
    assert hud.ending == "time" and hud.race_seconds == 2.0
    assert hud.elapsed == pytest.approx(2.0)
    assert (hud.sensors > 0).all()  # se cortó el tiempo: ve lo que veía, no está chocado


def test_reset_starts_new_attempt_keeps_best():
    s = session(use_autopilot=True)
    drive_for(s, 2.0)
    first = s.hud().coins
    assert s.hud().best_coins is None  # todavía no terminó ningún intento
    s.reset()
    hud = s.hud()
    assert hud.attempt == 2 and hud.coins == 0 and hud.elapsed == 0 and hud.ending is None
    assert hud.best_coins == first
    assert (hud.recent_rate == 0).all()
    drive_for(s, 1.0)
    s.reset()
    assert s.hud().best_coins == first  # el de 1 s juntó menos: el mejor sigue siendo el otro


def test_best_counts_the_attempt_that_just_ended():
    s = session(cfg=Config(race_seconds=1.0), use_autopilot=True)
    drive_for(s, 1.5)
    hud = s.hud()
    assert hud.ending == "time" and hud.best_coins == hud.coins


def test_screenshot_headless():
    drive_reward.main(["--screenshot", "runs/p03/etapa1.png", "--seconds", "3"])
    out = Path("runs/p03/etapa1.png")
    assert out.exists() and out.stat().st_size > 10_000


@pytest.mark.parametrize(
    ("knob", "message"), [("coin_value=0", "coin_value"), ("nope=1", "no existe")]
)
def test_bad_knob_exits_cleanly(knob, message):
    with pytest.raises(SystemExit, match=message) as error:
        drive_reward.main(["--set", knob])
    assert str(error.value).startswith("No pude arrancar")


def test_knobs_go_to_car_and_env():
    args = ["--screenshot", "runs/p03/x.png", "--seconds", "0.5"]
    drive_reward.main([*args, "--set", "max_speed=400", "--set", "crash_penalty=50"])
    assert Path("runs/p03/x.png").exists()
