"""Tests del dibujo del cara a cara: una tanda entera se dibuja, el panel no pisa las teclas,
los cartelitos no se tapan y el resultado se dice bien en palabras."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

from dataclasses import replace
from pathlib import Path

import pygame
import pytest

from autos.storage import load_champion
from rl.duel import Duel, Verdict, duel_config, rival_from_champion, rival_from_pilot
from rl.evaluation import Exam
from rl.render_duel import (
    DuelRenderer,
    draw_duel_panel,
    duel_keys_top,
    format_split,
    track_words,
    verdict_lines,
)
from rl.storage import load_pilot

CHAMPIONS = Path(__file__).resolve().parents[1] / "champions"
EVOLUTION = rival_from_champion(load_champion(CHAMPIONS / "duelo-evolucion.npz"))
PPO = rival_from_pilot(load_pilot(CHAMPIONS / "duelo-ppo.npz"))
RIVALS = (EVOLUTION, PPO)
NOTE = "Los elegidos de la comparación"


@pytest.fixture
def screen():
    pygame.init()
    cfg = duel_config(EVOLUTION, PPO, [])
    yield pygame.Surface((cfg.window_width, cfg.window_height))
    pygame.quit()


def finished(knobs: list[str], track_name: str) -> Duel:
    duel = Duel(RIVALS, duel_config(EVOLUTION, PPO, knobs), track_name)
    while not duel.done:
        duel.tick()
    return duel


def test_draws_a_whole_race(screen):
    cfg = duel_config(EVOLUTION, PPO, [])
    duel = Duel(RIVALS, cfg, "parque")
    renderer = DuelRenderer(screen, duel.track, cfg)
    frames = 0
    while not duel.done:
        for _ in range(30):
            duel.tick()
        renderer.draw(duel, NOTE, show_checkpoints=frames % 2 == 0, show_sensors=frames % 3 > 0)
        frames += 1
    renderer.draw(duel, NOTE)  # con la tarjeta del resultado
    duel.paused = True
    renderer.draw(duel, NOTE)
    assert frames == 90


def test_panel_fits_long_race(screen):
    """8 vueltas: la tabla muestra las últimas y no pisa al comentarista ni las teclas."""
    duel = finished(["race_seconds=70"], "parque")
    assert len(duel.lap_times[0]) >= 7
    assert draw_duel_panel(screen, duel, duel.cfg, NOTE) <= duel_keys_top(duel.cfg)


def test_panel_fits_crash(screen):
    duel = finished(["track_width=50"], "costanera")
    assert duel.race.crashed[1]
    assert draw_duel_panel(screen, duel, duel.cfg, NOTE) <= duel_keys_top(duel.cfg)
    DuelRenderer(screen, duel.track, duel.cfg).draw(duel, NOTE)


def test_panel_fits_at_the_start(screen):
    duel = Duel(RIVALS, duel_config(EVOLUTION, PPO, []), "costanera")
    assert draw_duel_panel(screen, duel, duel.cfg, NOTE) <= duel_keys_top(duel.cfg)


SIX_KEYS = [
    (["P"], "otra pista"),
    (["R"], "largar de nuevo"),
    (["F"], "auto más rápido"),
    (["Espacio"], "pausa"),
    (["V", "C"], "rayos y checkpoints"),
    (["H"], "una tecla de más"),
]


def test_the_panel_draws_the_keys_it_is_given(screen):
    """La demo web tiene otras teclas: el panel dibuja las que le pasan y no las pisa."""
    cfg = duel_config(EVOLUTION, PPO, [])
    duel = finished(["race_seconds=70"], "parque")
    assert duel_keys_top(cfg, SIX_KEYS) < duel_keys_top(cfg)  # una fila más: empiezan más arriba
    assert draw_duel_panel(screen, duel, cfg, NOTE, keys=SIX_KEYS) <= duel_keys_top(cfg, SIX_KEYS)
    # El renderer se las pasa al panel: el cuadro sale distinto que con las de fábrica.
    DuelRenderer(screen, duel.track, cfg).draw(duel, NOTE)
    stock = pygame.image.tobytes(screen, "RGB")
    DuelRenderer(screen, duel.track, cfg, keys=SIX_KEYS).draw(duel, NOTE)
    assert pygame.image.tobytes(screen, "RGB") != stock


def test_tags_do_not_overlap_at_start(screen):
    """Largan uno encima del otro: los cartelitos van uno arriba y otro abajo."""
    cfg = duel_config(EVOLUTION, PPO, [])
    duel = Duel(RIVALS, cfg, "parque")
    evolution_tag, ppo_tag = DuelRenderer(screen, duel.track, cfg).tag_rects(duel)
    assert not evolution_tag.colliderect(ppo_tag)
    assert evolution_tag.bottom < ppo_tag.top  # la evolución arriba


def test_tags_never_overlap_in_a_whole_race(screen):
    """También cuando suben por la pantalla y la evolución, adelante o atrás, va por debajo."""
    cfg = duel_config(EVOLUTION, PPO, [])
    for track_name in ("parque", "costanera"):
        duel = Duel(RIVALS, cfg, track_name)
        renderer = DuelRenderer(screen, duel.track, cfg)
        swaps, above = 0, True
        while not duel.done:
            duel.tick()
            evolution_tag, ppo_tag = renderer.tag_rects(duel)
            assert not evolution_tag.colliderect(ppo_tag), f"{track_name}, {duel.race.time:.2f} s"
            swaps += above != (evolution_tag.centery < ppo_tag.centery)
            above = evolution_tag.centery < ppo_tag.centery
        assert swaps < 60  # cambian de lado al dar vuelta la curva, no titilan


def exam(laps: float, ending: str = "time", seconds: float = 45.0) -> Exam:
    return Exam(laps=laps, best_lap=8.62, ending=ending, seconds=seconds)


def test_verdict_lines():
    won = Verdict(exams=(exam(5.1194), exam(5.075)), winner=0, interval=0.4167)
    assert verdict_lines(won, RIVALS) == (
        "Ganó la evolución",
        "5.12 contra 5.08 vueltas, 0.42 s adelante",
    )
    crashed = Verdict(exams=(exam(4.65), exam(0.25, "crash", 2.13)), winner=0, interval=None)
    assert verdict_lines(crashed, RIVALS) == ("Ganó la evolución", "PPO chocó a los 2.1 s")
    stalled = Verdict(exams=(exam(0.4, "stall", 7.0), exam(5.0)), winner=1, interval=None)
    assert verdict_lines(stalled, RIVALS) == (
        "Ganó PPO",
        "A la evolución la sacó el comisario a los 7.0 s",
    )
    tie = Verdict(exams=(exam(0.76, "crash", 8.0), exam(0.76, "crash", 8.0)), winner=None,
                  interval=None)  # fmt: skip
    assert verdict_lines(tie, RIVALS) == ("Empate", "Los dos llegaron al mismo punto")
    by_lap = Verdict(exams=(exam(5.0), exam(5.0)), winner=1, interval=None)
    assert verdict_lines(by_lap, RIVALS) == ("Ganó PPO", "5.00 contra 5.00 vueltas")


def test_format_split():
    assert format_split(8.6166) == "8.62"
    assert format_split(9.48) == "9.48"
    assert format_split(62.351) == "1:02.35"


def test_both_out_says_so():
    """Si chocaron los dos, el resultado no puede sonar a que el ganador terminó entero."""

    def exam(ending, laps, seconds):
        return Exam(laps=laps, best_lap=float("inf"), ending=ending, seconds=seconds)

    both = Verdict(exams=(exam("crash", 0.75, 6.9), exam("crash", 0.76, 7.1)), winner=1,
                   interval=None)  # fmt: skip
    assert verdict_lines(both, RIVALS) == ("Ganó PPO", "Los dos chocaron y PPO llegó más lejos")
    mixed = Verdict(exams=(exam("crash", 1.3, 11.6), exam("stall", 1.2, 12.0)), winner=0,
                    interval=None)  # fmt: skip
    assert verdict_lines(mixed, RIVALS) == (
        "Ganó la evolución",
        "Los dos quedaron afuera y la evolución llegó más lejos",
    )
    # El ganador chocó tarde, pero el otro aguantó hasta el final con menos vueltas.
    late = Verdict(exams=(exam("crash", 4.9, 40.2), exam("time", 4.8, 45.0)), winner=0,
                   interval=None)  # fmt: skip
    assert verdict_lines(late, RIVALS) == (
        "Ganó la evolución",
        "4.90 contra 4.80 vueltas, aunque chocó a los 40.2 s",
    )


def test_track_words():
    """ "Donde aprendieron" solo si aprendieron ahí los dos."""
    assert track_words(RIVALS, "parque") == "donde aprendieron"
    assert track_words(RIVALS, "costanera") == "pista nueva"
    other = replace(PPO, cfg=replace(PPO.cfg, track_name="costanera"))
    assert track_words((EVOLUTION, other), "parque") == "pista nueva para PPO"
    assert track_words((EVOLUTION, other), "costanera") == "pista nueva para la evolución"
