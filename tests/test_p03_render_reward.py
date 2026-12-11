"""Tests del dibujo del premio: cada final se dibuja, y el panel no pisa la lista de teclas."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # dibujar sin abrir ventana

import numpy as np
import pygame
import pytest

from autos.car import Cars
from autos.config import Config
from autos.render import PAD, CarSprites, RayMarkers, SensorFan, keys_top
from autos.track import Track
from rl.render_reward import REWARD_KEYS, RewardHud, RewardRenderer, draw_reward_panel

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)


def make_hud(ending=None, best=None, coins=1234.0) -> RewardHud:
    rate = np.linspace(0, 45, 180)  # pasa del máximo a propósito: tiene que quedar adentro
    rate[60:90] = 0  # frenó: se ve como un hueco
    return RewardHud(
        coins=coins,
        coins_per_second=float(rate[-1]),
        recent_rate=rate,
        best_coins=best,
        attempt=12,
        elapsed=44.98,
        race_seconds=CFG.race_seconds,
        since_checkpoint=4.2,
        stall_seconds=CFG.stall_seconds,
        ending=ending,
        autopilot=False,
        speed_kmh=231.0,
        speed_reading=0.62,
        sensors=np.array([0.1, 0.5, 1.0, 0.5, 0.25]),
    )


@pytest.mark.parametrize("ending", [None, "crash", "stall", "time"])
def test_panel_draws_each_ending(ending):
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    renderer = RewardRenderer(surface, TRACK, CFG)
    cars = Cars.at_start(1, TRACK)
    if ending in ("crash", "stall"):
        cars.alive[0] = False
    renderer.draw(cars, make_hud(ending, best=987.0), show_checkpoints=True, show_sensors=True)
    renderer.draw(cars, make_hud(ending), show_checkpoints=False, show_sensors=False)


def test_panel_content_stays_above_keys():
    pygame.font.init()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    car = CarSprites(CFG, (0, 0, 255))
    fan = SensorFan(CFG, car, car, RayMarkers())
    limit = keys_top(REWARD_KEYS, CFG.window_height - PAD)
    for ending in [None, "crash", "stall", "time"]:
        bottom = draw_reward_panel(surface, make_hud(ending, best=99999.0, coins=99999.0), CFG, fan)
        assert bottom < limit, ending
