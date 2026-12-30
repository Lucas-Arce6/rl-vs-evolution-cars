"""Tests del idioma: en inglés no queda ningún cartel en castellano y nada se sale de su lugar."""

import os
import re
import string

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pygame
import pytest

import duel as program
from autos import lang as subtitles
from autos import theme
from autos.track import Track
from rl import lang, render_duel, render_practice
from rl.duel import Duel, duel_config
from rl.evaluation import Exam
from rl.theme import ROOM

SAME = {"PPO", "Esc"}  # se escriben igual en los dos idiomas


@pytest.fixture(autouse=True)
def window():
    pygame.init()
    pygame.display.set_mode((64, 64))
    yield
    pygame.quit()


@pytest.fixture
def written(monkeypatch):
    """Todo lo que se escribe en la pantalla."""
    texts = []
    original = theme.Font.render

    def spy(self, text, *args, **kwargs):
        texts.append(text)
        return original(self, text, *args, **kwargs)

    monkeypatch.setattr(theme.Font, "render", spy)
    return texts


def draw_the_duel(overrides=()) -> None:
    """La tanda entera, mirada cada tanto: parejos, uno adelante, afuera, en pausa y el final."""
    rivals = program.load_rivals(program.EVOLUTION_PATH, program.PPO_PATH)
    cfg = duel_config(*rivals, list(overrides))
    note = program.note_for(program.EVOLUTION_PATH, program.PPO_PATH, list(overrides))
    for track_name in ("parque", "costanera"):
        duel = Duel(rivals, cfg, track_name)
        surface = pygame.Surface((cfg.window_width, cfg.window_height))
        renderer = render_duel.DuelRenderer(surface, duel.track, cfg)
        renderer.draw(duel, note)
        while not duel.done:
            for _ in range(300):
                duel.tick()
            renderer.draw(duel, note)
        duel.paused = True
        renderer.draw(duel, note)


def draw_the_practice() -> None:
    from autos.car import Cars
    from autos.config import Config

    cfg = Config(n_cars=4, elite=1)
    track = Track.from_name(cfg.track_name, cfg)
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = render_practice.PracticeRenderer(surface, track, cfg)
    for state in render_practice.TITLES:
        for exam in (None, Exam(laps=5.0, best_lap=8.7, ending="time", seconds=45.0)):
            hud = render_practice.PracticeHud(
                state=state, round_number=1200, total_rounds=2400, round_fraction=0.5, n_cars=64,
                n_epochs=10, round_steps=8192, driving_seconds=7200.0, attempts=12345,
                doubt=(0.5, 0.4), rounds=[], best_exam=exam, leader=0,
                sensors=np.full(cfg.n_rays, 0.5), leader_coins=1234.0, expected=68.0,
                expected_history=np.linspace(60, 68, 20), expected_top=76.0,
            )  # fmt: skip
            renderer.draw(Cars.at_start(4, track), hud)


def words(texts) -> set[str]:
    """Los que tienen alguna palabra: "+0.18 s" o la tecla "P" son iguales en los dos idiomas."""
    return {t for t in texts if re.search("[A-Za-z]{2}", t)}


@pytest.mark.parametrize(
    "draw",
    [draw_the_duel, lambda: draw_the_duel(["max_speed=360"]), draw_the_practice],
    ids=["cara a cara", "auto más rápido", "práctica"],
)
def test_in_english_nothing_stays_in_spanish(draw, written):
    draw()
    spanish = words(written)
    written.clear()
    lang.use("en")
    draw()
    assert len(spanish) > 15
    assert words(written) & spanish <= SAME


def test_every_result_reads_well_in_english():
    lang.use("en")
    rivals = program.load_rivals(program.EVOLUTION_PATH, program.PPO_PATH)

    def result(winner, evolution, ppo, interval=None):
        exams = tuple(
            Exam(laps=a, best_lap=8.6, ending=b, seconds=c) for a, b, c in (evolution, ppo)
        )
        verdict = render_duel.Verdict(exams, winner, interval)
        return render_duel.verdict_lines(verdict, rivals)

    full, crash, stall = (5.12, "time", 45.0), (0.7, "crash", 7.1), (0.4, "stall", 9.0)
    assert result(0, full, (5.08, "time", 45.0), 0.37) == (
        "Evolution won",
        "5.12 laps against 5.08, 0.37 s ahead",
    )
    assert result(1, crash, full) == ("PPO won", "Evolution crashed at 7.1 s")
    assert result(0, full, stall) == ("Evolution won", "PPO got stuck and was out at 9.0 s")
    assert result(0, crash, stall) == ("Evolution won", "Both went out, evolution got further")
    assert result(None, full, full) == ("Tie", "Both got to the same point")


def test_the_result_card_fits_its_longest_english_line():
    lang.use("en")
    width = render_duel.CARD_WIDTH - render_duel.CARD_STRIPE - 2 * render_duel.CARD_PAD
    for line in (
        "5.12 laps against 5.08, but it got stuck at 40.2 s",
        "Evolution got stuck and was out at 40.2 s",
        "Both went out, evolution had the best lap",
    ):
        assert theme.font(16).size(line)[0] <= width


def test_the_new_phrases_do_not_change_the_ones_from_the_first_project():
    """Sumar renglones está bien; pisar uno del P1 cambiaría su ventana."""
    source = (program.HERE / "autos" / "lang.py").read_text(encoding="utf-8")
    for phrase in lang.EN:
        assert f'    "{phrase}": ' not in source, phrase
        assert subtitles.EN[phrase] == lang.EN[phrase]


def test_both_versions_of_a_phrase_take_the_same_values():
    def holes(text: str) -> set[str]:
        return {name for _, name, _, _ in string.Formatter().parse(text) if name}

    for spanish, english in lang.EN.items():
        assert holes(spanish) == holes(english), spanish


def test_thousands_follow_the_language():
    assert lang.count(12345) == "12.345"
    lang.use("en")
    assert lang.count(12345) == "12,345"


def test_headless_talks_in_spanish_even_with_lang_en(capsys):
    program.main(["--headless", "--lang", "en"])
    out = capsys.readouterr().out
    assert "Ganó la evolución" in out and "Evolution" not in out


def test_the_preview_has_the_size_link_previews_ask_for_and_its_text_fits():
    rivals = program.load_rivals(program.EVOLUTION_PATH, program.PPO_PATH)
    image = program.preview_image(rivals, duel_config(*rivals, []), "parque", 1.0)
    assert image.get_size() == program.PREVIEW_SIZE == (1200, 630)
    # Contra el borde derecho solo hay plano: ningún renglón se sale de la imagen.
    edge = np.array([image.get_at((1190, y))[:3] for y in range(630)])
    assert (
        np.abs(edge - ROOM).max() <= 4
    )  # al achicarla, Pygame redondea y el tono se corre un poco
    assert theme.GRASS != ROOM  # la ventana de duel.py sigue teniendo pasto
