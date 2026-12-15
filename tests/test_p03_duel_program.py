"""Tests de duel.py: sin ventana, la captura, el GIF y cómo avisa los errores."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import shutil
from pathlib import Path

import pygame
import pytest

import duel
import rl.recording

CHAMPIONS = Path(__file__).resolve().parents[1] / "champions"


@pytest.fixture(autouse=True)
def in_tmp(tmp_path, monkeypatch):
    """Cada test escribe sus archivos (captura, GIF) en una carpeta temporal."""
    monkeypatch.chdir(tmp_path)


def test_headless_prints_both_tracks(capsys):
    duel.main(["--headless"])
    out = capsys.readouterr().out
    assert "Parque" in out and "Costanera" in out
    assert "Ganó la evolución" in out
    assert "5.12" in out and "5.08" in out
    assert out.index("Parque") < out.index("Costanera")  # primero donde aprendieron


def test_screenshot():
    duel.main(["--screenshot", "shot.png", "--seconds", "2"])
    pygame.init()
    try:
        assert pygame.image.load("shot.png").get_size() == (1280, 800)
    finally:
        pygame.quit()


@pytest.mark.parametrize(
    "args",
    [
        ["--ppo", str(CHAMPIONS / "duelo-evolucion.npz")],
        ["--evolution", "no-existe.npz"],
        ["--set", "nope=1"],
        ["--set", "hidden_neurons=4"],
    ],
)
def test_bad_rival_exits_clearly(args):
    with pytest.raises(SystemExit, match="No pude arrancar"):
        duel.main([*args, "--headless"])


def test_record_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(rl.recording.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="winget install ffmpeg"):
        duel.main(["--record", "duelo.gif"])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="sin ffmpeg no se puede grabar")
def test_record_gif():
    duel.main(["--record", "duelo.gif", "--set", "race_seconds=1"])
    assert Path("duelo.gif").read_bytes()[:6] == b"GIF89a"


def test_chart_writes_the_commentator_lap():
    duel.main(["--chart", "graficos/comentarista.png", "--lang", "en"])
    assert Path("graficos/comentarista.png").stat().st_size > 10_000


def test_note_says_when_the_world_changed():
    """Con --set, el panel no puede decir que corren como los eligieron: dice qué se cambió."""
    assert duel.note_for(duel.EVOLUTION_PATH, duel.PPO_PATH) == duel.SHIPPED_NOTE
    note = duel.note_for(duel.EVOLUTION_PATH, duel.PPO_PATH, ["max_speed=360"])
    assert "max_speed=360" in note and note != duel.SHIPPED_NOTE


def test_the_window_and_the_web_say_the_same_note():
    import importlib.util

    web = Path(__file__).resolve().parents[1] / "web" / "main.py"
    spec = importlib.util.spec_from_file_location("p03_web_main_note", web)
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    assert duel.SHIPPED_NOTE == main.SHIPPED_NOTE
