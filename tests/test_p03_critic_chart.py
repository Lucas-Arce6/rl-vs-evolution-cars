"""Tests de la vuelta del comentarista: con el auto de siempre no choca, con el más rápido choca
donde el comentarista ya se preocupaba, y el gráfico se guarda en castellano y en inglés."""

from pathlib import Path

import numpy as np
import pytest

from autos.storage import load_champion
from rl.critic_chart import Trace, chart_texts, commentator_trace, save_critic_chart
from rl.duel import Duel, duel_config, rival_from_champion, rival_from_pilot
from rl.storage import load_pilot

CHAMPIONS = Path(__file__).resolve().parents[1] / "champions"
RIVALS = (
    rival_from_champion(load_champion(CHAMPIONS / "duelo-evolucion.npz")),
    rival_from_pilot(load_pilot(CHAMPIONS / "duelo-ppo.npz")),
)
NORMAL = commentator_trace(RIVALS, duel_config(*RIVALS, []), "parque")
FASTER = commentator_trace(RIVALS, duel_config(*RIVALS, ["max_speed=360"]), "parque")


def test_at_normal_speed_the_first_lap_has_no_crash():
    assert NORMAL.crashed_at is None
    assert NORMAL.position[-1] >= 0.99  # la vuelta entera
    assert NORMAL.expected[NORMAL.position > 0.1].min() > 60  # ya lanzado, nunca se asusta
    assert np.all(np.diff(NORMAL.position) >= 0)  # de la largada hacia adelante


def test_the_faster_car_crashes_where_the_commentator_worried():
    assert 0.70 < FASTER.crashed_at < 0.80  # medido: 0,758
    assert FASTER.expected[-1] < 40  # lo último que dijo antes de chocar (medido: 26)
    # A la velocidad de siempre, su pozo de la segunda mitad cae en el mismo lugar.
    late = (NORMAL.position > 0.6) & (NORMAL.position < 0.9)
    worry = NORMAL.position[late][np.argmin(NORMAL.expected[late])]
    assert worry == pytest.approx(FASTER.crashed_at, abs=0.05)


@pytest.mark.parametrize("lang", ["es", "en"])
def test_the_chart_is_saved(tmp_path, lang):
    track = Duel(RIVALS, duel_config(*RIVALS, []), "parque").track
    path = tmp_path / "graficos" / f"comentarista-{lang}.png"
    save_critic_chart(NORMAL, FASTER, track, path, lang=lang)
    assert path.stat().st_size > 10_000


# --- Lo que dice el gráfico sale de los datos (revisión de la etapa 5) ----------------------


def fake(crashed_at=None, both=False, seconds=7.08) -> Trace:
    position = np.linspace(0, crashed_at or 1.0, 50)
    return Trace(position, np.full(50, 69.0), crashed_at, seconds, both)


def test_the_title_only_talks_about_a_crash_when_there_was_one():
    crash = chart_texts(fake(), fake(0.758, both=True), "es", "parque", (320, 360))
    assert crash["title"] == "El comentarista de PPO cae antes del choque"
    assert crash["crash"] == "los dos chocan (7,1 s)"
    calm = chart_texts(fake(), fake(), "en", "costanera", (320, 360))
    assert "crash" not in calm["title"] and calm["crash"] is None
    assert "Costanera" in calm["subtitle"]


def test_when_only_ppo_crashes_the_label_says_so():
    texts = chart_texts(fake(), fake(0.4, both=False, seconds=3.3), "en", "parque", (320, 360))
    assert texts["crash"] == "PPO crashes (3.3 s)"


def test_a_crash_before_half_a_lap_still_draws(tmp_path):
    """Con la pista angosta en la Costanera, PPO choca a un cuarto de vuelta también con el auto
    de siempre: el gráfico no tiene "segunda mitad" donde buscar el pozo, y no se rompe."""
    narrow = duel_config(*RIVALS, ["track_width=50"])
    normal = commentator_trace(RIVALS, narrow, "costanera")
    assert normal.crashed_at is not None and normal.crashed_at < 0.5
    faster = commentator_trace(RIVALS, duel_config(*RIVALS, ["track_width=50", "max_speed=360"]),
                               "costanera")  # fmt: skip
    track = Duel(RIVALS, narrow, "costanera").track
    save_critic_chart(normal, faster, track, tmp_path / "angosta.png", track_name="costanera")
    assert (tmp_path / "angosta.png").is_file()


def test_the_trace_knows_whether_both_crashed():
    assert FASTER.both_crashed  # a 360 en el Parque chocan los dos (6,9 y 7,1 s)
    assert not NORMAL.both_crashed
