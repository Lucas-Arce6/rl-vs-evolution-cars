"""Tests de la ventana de práctica: cada estado se dibuja, el panel no pisa las teclas, y salir
corta el entrenamiento y guarda igual."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pygame
import pytest

import rl.critic
import train_ppo
from autos import theme
from autos.config import Config
from autos.render import PAD
from autos.track import Track
from rl.config import EnvConfig, PPOConfig
from rl.evaluation import Exam
from rl.render_practice import (
    PAUSED,
    PRACTICING,
    STUDYING,
    TURBO,
    PracticeChart,
    PracticeHud,
    PracticeRenderer,
    draw_practice_panel,
    practice_keys_top,
    subtitle,
)
from rl.storage import load_pilot
from rl.training import Round, train

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)
TOY_CFG = Config(race_seconds=0.5)
TOY_PPO = PPOConfig(n_envs=4, n_steps=32, batch_size=64, total_steps=512, exam_every=128)


def make_rounds(n: int) -> list[Round]:
    rounds = []
    for k in range(1, n + 1):
        exam = Exam(laps=5.25 * k / n, best_lap=8.4, ending="time", seconds=45.0)
        rounds.append(
            Round(
                k,
                k * 8192,
                k * 136.5,
                k * 1.0,
                k * 50,
                1800.0 * k / n,
                5.0 * k / n,
                (0.5, 0.7),
                exam if k % 3 == 0 else None,
            )
        )
    return rounds


def make_hud(state=PRACTICING, rounds=30, best=True) -> PracticeHud:
    history = np.linspace(10, 80, 180)  # pasa del techo a propósito: tiene que quedar adentro
    history[60:90] = 5  # antes de una curva espera poco
    made = make_rounds(rounds)
    return PracticeHud(
        state=state,
        round_number=244,
        total_rounds=245,
        round_fraction=0.4,
        n_cars=64,
        n_epochs=10,
        round_steps=8192,
        driving_seconds=33_333.0,
        attempts=123_456,
        doubt=(0.25, 0.53),
        rounds=made,
        best_exam=made[-1].exam if best else None,
        leader=3,
        sensors=np.array([0.1, 0.5, 1.0, 0.5, 0.25]),
        leader_coins=1888.0,
        expected=66.0,
        expected_history=history,
        expected_top=66.7,
    )


@pytest.mark.parametrize("state", [PRACTICING, STUDYING, PAUSED, TURBO])
def test_draws_every_state(state):
    pygame.init()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    renderer = PracticeRenderer(surface, TRACK, CFG)
    from autos.car import Cars

    cars = Cars.at_start(8, TRACK)
    renderer.draw(cars, make_hud(state))
    renderer.draw(cars, make_hud(state, rounds=0, best=False))  # antes de la primera ronda


def test_panel_does_not_cover_keys():
    pygame.init()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    chart = PracticeChart(CFG.panel_width - 56, 150)
    for state in (PRACTICING, STUDYING):
        bottom = draw_practice_panel(surface, make_hud(state), CFG, chart)
        assert bottom <= practice_keys_top(CFG) - 8, state


def test_chart_with_only_practice():
    pygame.init()
    chart = PracticeChart(284, 132)
    only = [Round(1, 8192, 136.5, 1.0, 0, math.nan, math.nan, (1.0, 1.0), None)]
    chart.draw(pygame.Surface((284, 132)), 0, 0, only)  # sin intentos ni exámenes: no rompe


def test_quit_stops_training_and_saves(tmp_path):
    pygame.init()
    screen = pygame.display.set_mode((CFG.window_width, CFG.window_height))
    renderer = PracticeRenderer(screen, Track.from_name(TOY_CFG.track_name, TOY_CFG), TOY_CFG)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    coach = train(
        TOY_CFG,
        EnvConfig(),
        TOY_PPO,
        tmp_path / "piloto.npz",
        tmp_path / "piloto.zip",
        watchers=lambda coach: [train_ppo.PracticeWindow(renderer, coach)],
    )
    assert coach.model.num_timesteps < TOY_PPO.total_steps  # cortó al primer paso
    assert load_pilot(tmp_path / "piloto.npz").steps == coach.model.num_timesteps
    assert (tmp_path / "piloto.zip").exists()
    pygame.quit()


def test_screenshot():
    args = ["--screenshot", "captura.png", "--seconds", "1", "--skip", "1"]
    for pair in ("n_envs=4", "n_steps=32", "batch_size=64", "total_steps=4096", "race_seconds=5"):
        args += ["--set", pair]
    train_ppo.main(args)
    assert Path("captura.png").stat().st_size > 0
    assert not Path("checkpoints").exists()  # la captura no guarda pilotos


def test_expected_top_is_full_speed_without_stopping():
    top = train_ppo.expected_top(CFG, EnvConfig(), PPOConfig())
    # A fondo, 320 px/s son 2/3 de moneda por tic; con gamma 0,99 mira ~100 tics adelante.
    margin = rl.critic.TOP_MARGIN  # vive con expected_top, en rl/critic.py
    assert top == pytest.approx(2 / 3 * 100 * margin, rel=0.01)
    survival = train_ppo.expected_top(CFG, EnvConfig(reward="survival"), PPOConfig())
    assert survival == pytest.approx(100 * margin, rel=0.01)


def test_expected_top_counts_decisions_not_ticks():
    # Sin descuento, el total de un intento no depende de cuántos tics dura cada decisión.
    flat = PPOConfig(gamma=1.0)
    one = train_ppo.expected_top(CFG, EnvConfig(), flat)
    four = train_ppo.expected_top(CFG, EnvConfig(action_repeat=4), flat)
    assert four == pytest.approx(one)
    # Con descuento por decisión, cada decisión cubre más pista antes de descontar: sube.
    assert train_ppo.expected_top(CFG, EnvConfig(action_repeat=4), PPOConfig()) > 2 * (
        train_ppo.expected_top(CFG, EnvConfig(), PPOConfig())
    )


@pytest.mark.parametrize("state", [PRACTICING, STUDYING])
def test_subtitle_fits_in_the_panel(state):
    pygame.init()
    big = PPOConfig(n_envs=256, n_steps=2048, batch_size=1024)
    hud = replace(
        make_hud(state),
        round_number=9999,
        total_rounds=9999,
        n_cars=big.n_envs,
        round_steps=big.round_steps,
    )
    width = theme.font(16).size(subtitle(hud))[0]
    assert width <= CFG.panel_width - 2 * PAD, subtitle(hud)
