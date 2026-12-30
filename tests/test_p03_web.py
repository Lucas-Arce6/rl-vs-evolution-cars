"""Tests de la demo web: el reloj de la carrera, lo que hace la demo sola y lo que se elige, lo que le
cuenta a la página, y lo que se empaqueta para el navegador (sin PyTorch y legible como Python 3.12, el
de pygbag). La página, en un navegador de verdad, está en test_p03_page.py."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pygame
import pytest

from autos import theme

WEB = Path(__file__).resolve().parent.parent / "web"


def load(name: str):
    """Importa web/<name>.py (web/ no es un paquete: son programas sueltos)."""
    spec = importlib.util.spec_from_file_location(f"p03_web_{name}", WEB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


main = load("main")
build = load("build")
laps = load("laps")
DT = 1 / 60
RIVALS = main.load_shipped_rivals(main.CHAMPIONS)


# --- El reloj de la carrera (el mismo del P1) ---------------------------------------------


def test_at_60_frames_per_second_each_frame_is_one_step():
    clock = main.SimClock(DT)
    assert [clock.steps(DT) for _ in range(120)] == [1] * 120


def test_a_slow_frame_catches_up_with_more_steps():
    clock = main.SimClock(DT)
    assert clock.steps(2 * DT) == 2  # la pantalla a 30 cuadros: dos pasos por cuadro
    assert clock.steps(1.5 * DT) == 1  # sobra medio paso...
    assert clock.steps(1.5 * DT) == 2  # ...que se suma al siguiente


def test_the_race_keeps_real_time_when_frames_are_slow():
    clock = main.SimClock(DT)
    steps = sum(clock.steps(1 / 25) for _ in range(25 * 45))  # 45 s a 25 cuadros por segundo
    assert steps == pytest.approx(45 * 60, abs=1)


def test_a_fast_screen_gets_frames_without_steps():
    clock = main.SimClock(DT)
    steps = [clock.steps(1 / 144) for _ in range(144)]  # un segundo en una pantalla de 144 Hz
    assert 0 in steps and sum(steps) == pytest.approx(60, abs=1)


def test_a_long_freeze_does_not_pile_up_steps_forever():
    clock = main.SimClock(DT, max_steps=3)
    assert clock.steps(5.0) == 3  # la pestaña estuvo 5 s en segundo plano
    assert clock.owed <= DT  # no quedan 297 pasos debidos para después
    assert clock.steps(DT) <= 2


# --- Lo que hace la demo sola, y lo que se elige --------------------------------------------


def run_to_the_end(demo) -> None:
    while not demo.duel.done:
        demo.step()


def test_the_result_stays_then_the_other_track_starts():
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)
    hold = round(main.HOLD_RESULT / DT)
    for _ in range(hold - 1):
        demo.step()
    assert demo.duel.track_name == "parque" and demo.duel.done  # el resultado, todavía
    demo.step()
    assert demo.duel.track_name == "costanera" and demo.number == 2
    assert demo.duel.race.time == 0 and not demo.duel.done


def test_pause_freezes_the_result_countdown():
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)
    demo.duel.paused = True
    for _ in range(2 * round(main.HOLD_RESULT / DT)):
        demo.step()
    assert demo.duel.track_name == "parque"


def test_choosing_the_one_that_runs_starts_it_again():
    """También con el resultado en pantalla: larga de nuevo y la cuenta de 8 s vuelve a cero."""
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)
    for _ in range(round(main.HOLD_RESULT / DT) - 1):
        demo.step()
    demo.choose("parque")
    assert demo.duel.track_name == "parque" and demo.duel.race.time == 0 and demo.number == 2
    run_to_the_end(demo)
    demo.step()  # si la cuenta no volvió a cero, este paso la cambiaría de pista
    assert demo.duel.track_name == "parque"


def test_the_faster_car_is_360_and_back_to_320():
    demo = main.DuelDemo(RIVALS, "costanera")
    for _ in range(100):
        demo.step()
    demo.choose(faster=True)
    assert demo.faster and demo.duel.cfg.max_speed == 360
    assert demo.duel.race.time == 0 and demo.duel.track_name == "costanera"
    demo.choose("parque")  # otra pista, con el mismo auto
    assert demo.faster and demo.duel.cfg.max_speed == 360 and demo.duel.track_name == "parque"
    demo.choose(faster=False)
    assert not demo.faster and demo.duel.cfg.max_speed == 320
    assert demo.duel.track_name == "parque"


def test_choosing_a_race_in_pause_starts_it():
    demo = main.DuelDemo(RIVALS)
    for choice in ({"track_name": "costanera"}, {"faster": True}):
        demo.duel.paused = True
        demo.choose(**choice)
        demo.step()
        assert demo.duel.race.time > 0


# --- La demo y la página, por teléfono ------------------------------------------------------


@pytest.fixture
def play():
    """La demo con una página de mentira. `play(segundos, "pedidos")` devuelve lo que contó."""
    lawn = theme.GRASS, theme.GRASS_STRIPE
    window = SimpleNamespace()
    pygame.display.init()
    demo = main.Demo(pygame.display.set_mode((940, 800)), main.Page(window))

    def run(seconds: float = DT, actions: str = ""):
        window.demoActions = actions
        for _ in range(max(1, round(seconds / DT))):
            demo.frame(DT)
        assert window.demoReady is True and window.demoActions == ""
        return SimpleNamespace(demo=demo, **json.loads(window.demoState))

    yield run
    theme.GRASS, theme.GRASS_STRIPE = lawn


def test_the_demo_tells_the_page_how_the_race_goes(play):
    seen = play(12.0)
    assert (seen.race, seen.track, seen.faster, seen.time, seen.over) == (
        1,
        "parque",
        False,
        12,
        False,
    )
    evolution, ppo = seen.cars
    assert evolution["times"] == [9.48] and ppo["times"] == [9.6]  # la primera vuelta del README
    assert evolution["laps"] > ppo["laps"] > 1 and seen.first == 0
    assert 0 < seen.interval < 0.4 and evolution["out"] is ppo["out"] is None
    assert seen.spot[0] == 1 and seen.spot[1] == pytest.approx(ppo["laps"] - 1, abs=0.01)
    assert 60 < seen.expects < 75 and seen.winner is None


def test_at_the_start_nobody_leads(play):
    seen = play()
    assert seen.first is None and seen.interval is None
    assert [car["times"] for car in seen.cars] == [[], []]


# (pista, auto) -> quién gana, por cuánto, y cómo terminó cada uno. Los números del README y, con el auto
# más rápido, los de docs/experiments.
RACES = {
    ("parque", "usual"): (0, 0.37, [(5.12, None), (5.08, None)]),
    ("costanera", "usual"): (0, 0.17, [(4.81, None), (4.79, None)]),
    ("parque", "faster"): (1, None, [(0.76, "crash"), (0.76, "crash")]),
    ("costanera", "faster"): (0, None, [(1.26, "crash"), (1.26, "crash")]),
}


@pytest.mark.parametrize(("track", "car"), RACES)
def test_the_four_races_end_like_in_the_experiments(play, track, car):
    demo = play(DT, f"{track} {car}").demo
    run_to_the_end(demo.bout)
    seen = play()
    winner, interval, ends = RACES[track, car]
    assert seen.over and (seen.track, seen.faster) == (track, car == "faster")
    assert (seen.winner, seen.interval) == (winner, interval)
    assert [(round(one["laps"], 2), one["out"]) for one in seen.cars] == ends


def test_what_ppo_expects_falls_before_the_two_crashes(play):
    # Lo que cuenta la página ("Qué medí"): en el Parque cae de 68 a 26 en el último medio segundo, y en la
    # Costanera termina 31 monedas por debajo de cero.
    seen = play(6.6, "parque faster")
    assert not seen.over and seen.expects == pytest.approx(68, abs=1)
    seen = play(0.6)
    assert seen.over and round(seen.expects) == 26
    assert [one["seconds"] for one in seen.cars] == [6.9, 7.08]
    assert round(play(12.0, "costanera faster").expects) == -31


def test_the_page_gets_exactly_what_it_reads(play):
    # page.js lee estos nombres: si acá cambia uno, allá falta un dato sin que nada avise.
    demo = play(1.0).demo
    seen, cars = json.loads(demo.page.window.demoState), demo.bout.duel.race.cars
    names = "race track faster paused sensors time cars first interval spot expects over winner"
    assert set(seen) == set(names.split())
    assert {name for car in seen["cars"] for name in car} == {
        "at",
        "laps",
        "times",
        "out",
        "seconds",
    }
    # Dónde está cada auto, en el dibujo: ahí van los cartelitos.
    assert [car["at"] for car in seen["cars"]] == [
        pytest.approx([cars.x[i], cars.y[i]], abs=0.06) for i in (0, 1)
    ]


def test_what_is_not_a_race_does_nothing(play):
    before = play(1.0)
    after = play(DT, "monza 7 hola")
    assert after.race == before.race and after.time > before.time


def test_pause_stops_the_clock_and_sensors_come_and_go(play):
    before = play(0.5)
    assert not before.sensors
    paused = play(0.5, "pause sensors")
    assert paused.paused and paused.time == before.time and paused.sensors
    going = play(0.5, "pause sensors")
    assert not going.paused and going.time > before.time and not going.sensors


def test_the_keys_ask_for_the_race_that_is_not_running(play):
    demo = play().demo
    assert main.key_action(pygame.K_p, demo) == "costanera"
    assert main.key_action(pygame.K_f, demo) == "faster"
    demo = play(DT, "costanera faster").demo
    assert main.key_action(pygame.K_p, demo) == "parque"
    assert main.key_action(pygame.K_f, demo) == "usual"
    assert main.key_action(pygame.K_SPACE, demo) == "pause"
    assert main.key_action(pygame.K_q, demo) is None


def test_the_track_is_drawn_on_the_color_of_the_page_with_nothing_written(play, monkeypatch):
    written = []
    monkeypatch.setattr(
        theme.Font, "render", lambda self, text, *rest, **more: written.append(text)
    )
    css = (build.PAGE / "page.css").read_text(encoding="utf-8")
    assert f"--room: #{bytes(main.ROOM).hex()};" in css
    screen = play(DT).demo.screen
    for spot in ((10, 10), (100, 10), (930, 790)):  # sin franjas de pasto
        assert tuple(screen.get_at(spot))[:3] == main.ROOM
    demo = play(DT, "faster").demo
    run_to_the_end(demo.bout)
    play(DT)
    assert written == []  # ni los nombres ni el resultado: los escribe la página


def test_without_a_page_nobody_presses_buttons():
    page = main.Page()
    assert page.actions() == []
    page.tell("demoState", {})
    page.ready()  # no hay página a quién avisarle: no hace nada


# --- La vuelta anotada, que la página dibuja antes de que cargue Python -----------------------


def test_the_noted_lap_is_what_comes_out_of_the_race():
    noted = json.loads(laps.NOTES.read_text(encoding="utf-8"))
    raced = laps.record()
    assert noted.keys() == raced.keys() == {"parque", "costanera"}
    for name, lap in raced.items():
        assert noted[name]["path"] == lap["path"] and noted[name]["corners"] == lap["corners"]
        assert len(lap["usual"]) == len(lap["path"])
        # En otra compu puede cambiar la última cifra.
        assert noted[name]["usual"] == pytest.approx(lap["usual"], abs=0.5)


def test_the_noted_lap_dips_in_the_corner_of_the_readme():
    parque = json.loads(laps.NOTES.read_text(encoding="utf-8"))["parque"]
    launched = parque["usual"][100:]  # al largar todavía va despacio
    lowest = (launched.index(min(launched)) + 100) / len(parque["usual"])
    assert min(launched) == pytest.approx(65, abs=0.5) and 0.7 < lowest < 0.77
    assert any(start <= lowest <= end for start, end in parque["corners"])


# --- Lo que se empaqueta para el navegador -------------------------------------------------


def test_the_web_package_has_only_what_the_browser_runs(tmp_path):
    copied = build.stage(tmp_path / "app")
    for needed in (
        "main.py",
        "autos/fonts/Barlow-Medium.ttf",
        "autos/brain.py",
        "rl/render_duel.py",
        "champions/duelo-evolucion.npz",
        "champions/duelo-ppo.npz",
    ):
        assert needed in copied
    for heavy in ("rl/training.py", "rl/env.py", "rl/vec_env.py", "train_ppo.py", "duel.py"):
        assert heavy not in copied  # PyTorch, SB3 y Gymnasium no viajan al navegador
    assert not any(name.startswith(("tests/", "docs/")) for name in copied)
    assert not any("__pycache__" in name for name in copied)


def test_the_staged_code_reads_as_python_3_12(tmp_path):
    """pygbag 0.9.3 corre CPython 3.12 en el navegador: nada de sintaxis de la 3.13."""
    app = tmp_path / "app"
    build.stage(app)
    for path in app.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 12))


def test_the_staged_demo_runs_without_torch_sb3_or_gymnasium(tmp_path):
    """La demo armada, sola en su carpeta, con PyTorch, SB3 y Gymnasium bloqueados: si alguien
    suma uno de esos imports al cara a cara, este test lo agarra (en el navegador no están)."""
    app = tmp_path / "app"
    build.stage(app)
    code = f"""
import sys
sys.path.insert(0, {str(app)!r})
for name in ("torch", "stable_baselines3", "gymnasium"):
    sys.modules[name] = None  # "import torch" da ImportError
import pygame
import main
pygame.init()
demo = main.Demo(pygame.display.set_mode((940, 800)), main.Page())
for _ in range(120):
    demo.frame(1 / 60)
print("anduvo", round(demo.bout.duel.race.time, 2))
"""
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1"}
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=app,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "anduvo 2.0" in done.stdout


def test_staging_again_keeps_pygbag_cache_and_drops_old_files(tmp_path):
    app = tmp_path / "app"
    (app / "build" / "web-cache").mkdir(parents=True)
    (app / "main.py").write_text("# la demo armada la vez anterior\n")
    (app / "viejo.py").write_text("ya no está en el proyecto\n")
    build.stage(app)
    assert (app / "build" / "web-cache").is_dir()
    assert not (app / "viejo.py").exists()


def test_staging_never_empties_a_folder_that_is_not_a_demo(tmp_path):
    other = tmp_path / "mis-cosas"
    other.mkdir()
    (other / "importante.txt").write_text("no borrar\n")
    with pytest.raises(ValueError, match="no es una demo armada"):
        build.stage(other)
    assert (other / "importante.txt").exists()


# --- La página que rodea la carrera ------------------------------------------------------------


def test_the_page_and_the_race_end_up_in_one_folder(tmp_path):
    play = tmp_path / "pygbag"
    play.mkdir()
    (play / "index.html").write_text("la carrera")
    files = build.assemble(play, tmp_path / "site")
    assert {"index.html", "page.css", "page.js", "preview.png", "play/index.html"} <= set(files)
    assert {"fonts/Barlow-Medium.ttf", "fonts/Archivo.woff2", "laps.json"} <= set(files)
    assert build.assemble(play, tmp_path / "site") == files  # se rearma sin quejarse


def test_the_page_is_not_assembled_over_a_foreign_folder_or_without_a_race(tmp_path):
    mine = tmp_path / "mis-cosas"
    mine.mkdir()
    (mine / "index.html").write_text("no borrar")
    with pytest.raises(ValueError, match="no es una demo armada"):
        build.assemble(mine, mine)
    with pytest.raises(FileNotFoundError, match="no dejó la carrera"):
        build.assemble(tmp_path / "vacia", tmp_path / "site")
    assert (mine / "index.html").read_text() == "no borrar"
