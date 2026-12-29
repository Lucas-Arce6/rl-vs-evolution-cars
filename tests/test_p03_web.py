"""Tests de la demo web: el reloj de la carrera, lo que hace la demo sola (y con F), y lo que se
empaqueta para el navegador (sin PyTorch y legible como Python 3.12, el de pygbag)."""

import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pygame
import pytest

from autos import theme
from rl import lang
from rl.render_duel import KEYS, PAD, draw_duel_panel, duel_keys_top

WEB = Path(__file__).resolve().parent.parent / "web"


def load(name: str):
    """Importa web/<name>.py (web/ no es un paquete: son programas sueltos)."""
    spec = importlib.util.spec_from_file_location(f"p03_web_{name}", WEB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


main = load("main")
build = load("build")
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


# --- Lo que hace la demo sola, y con las teclas --------------------------------------------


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
    assert demo.duel.track_name == "costanera"
    assert demo.duel.race.time == 0 and not demo.duel.done


def test_pause_freezes_the_result_countdown():
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)
    demo.toggle_pause()
    for _ in range(2 * round(main.HOLD_RESULT / DT)):
        demo.step()
    assert demo.duel.track_name == "parque"


def test_restart_resets_the_countdown():
    """R con el resultado en pantalla: larga de nuevo y la cuenta de 8 s vuelve a cero."""
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)
    for _ in range(round(main.HOLD_RESULT / DT) - 1):
        demo.step()
    demo.restart()
    assert demo.duel.track_name == "parque" and demo.duel.race.time == 0
    run_to_the_end(demo)
    demo.step()  # si la cuenta no volvió a cero, este paso la cambiaría de pista
    assert demo.duel.track_name == "parque"


def test_faster_car_is_360_and_back_to_320():
    demo = main.DuelDemo(RIVALS, "costanera")
    for _ in range(100):
        demo.step()
    demo.toggle_faster()
    assert demo.faster and demo.duel.cfg.max_speed == 360
    assert demo.duel.race.time == 0 and demo.duel.track_name == "costanera"
    assert "360" in demo.note
    demo.toggle_faster()
    assert not demo.faster and demo.duel.cfg.max_speed == 320
    assert demo.note == main.SHIPPED_NOTE


def test_faster_keeps_the_pause():
    demo = main.DuelDemo(RIVALS)
    demo.toggle_pause()
    demo.toggle_faster()
    assert demo.duel.paused
    demo.step()
    assert demo.duel.race.time == 0  # en pausa no corre


def test_with_the_faster_car_both_crash_early_in_the_parque():
    """La perilla de la tecla F: los dos chocan en la primera vuelta (en la compu, 7,08 s)."""
    demo = main.DuelDemo(RIVALS)
    demo.toggle_faster()
    run_to_the_end(demo)
    assert demo.duel.race.crashed.all() and demo.duel.race.time < 8


def test_the_faster_note_fits_the_panel():
    demo = main.DuelDemo(RIVALS)
    demo.toggle_faster()
    cfg = demo.duel.cfg
    pygame.font.init()
    assert theme.font(14).size(demo.note)[0] <= cfg.panel_width - 2 * PAD


def test_web_keys_fit_in_the_panel():
    pygame.init()
    demo = main.DuelDemo(RIVALS)
    demo.toggle_faster()
    run_to_the_end(demo)
    cfg = demo.duel.cfg
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    bottom = draw_duel_panel(surface, demo.duel, cfg, demo.note, keys=main.WEB_KEYS)
    assert bottom <= duel_keys_top(cfg, main.WEB_KEYS)
    pygame.quit()


def test_the_web_panel_does_not_offer_esc_and_offers_f():
    assert ["Esc"] not in [caps for caps, _ in main.WEB_KEYS]
    assert ["F"] in [caps for caps, _ in main.WEB_KEYS]
    assert len(main.WEB_KEYS) == len(KEYS)  # una menos (Esc) y una más (F)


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
demo = main.DuelDemo(main.load_shipped_rivals(main.CHAMPIONS))
for _ in range(120):
    demo.step()
pygame.init()
cfg = demo.duel.cfg
surface = pygame.Surface((cfg.window_width, cfg.window_height))
main.DuelRenderer(surface, demo.duel.track, cfg, main.WEB_KEYS).draw(demo.duel, demo.note)
print("anduvo", round(demo.duel.race.time, 2))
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


def test_the_shipped_note_says_they_come_from_20_hour_runs():
    """Los elegidos aparecieron a las 17,1 h (evolución) y 11,1 h (PPO) de corridas de 20 h:
    "con 20 h cada uno" no es exacto (revisión de la etapa 5)."""
    assert "corridas de 20 h" in main.SHIPPED_NOTE
    pygame.font.init()
    cfg = main.DuelDemo(RIVALS).duel.cfg
    assert theme.font(14).size(main.SHIPPED_NOTE)[0] <= cfg.panel_width - 2 * PAD


# --- La página que rodea la carrera ------------------------------------------------------------


def test_the_page_and_the_race_end_up_in_one_folder(tmp_path):
    play = tmp_path / "pygbag"
    play.mkdir()
    (play / "index.html").write_text("la carrera")
    files = build.assemble(play, tmp_path / "site")
    assert {"index.html", "page.css", "page.js", "preview.png", "play/index.html"} <= set(files)
    assert "Barlow-Medium.ttf" in files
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


def test_the_page_says_who_made_it_and_where_the_code_is():
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html and "Lucas Arce" in html
    assert "https://github.com/Lucas-Arce6/rl-vs-evolution-cars" in html
    assert "https://www.linkedin.com/in/arce-lucas" in html
    for tag in ("og:title", "og:description", "og:image", "og:url"):
        assert f'property="{tag}"' in html


def test_every_button_of_the_page_does_something_in_the_demo():
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    buttons = set(re.findall(r'data-action="(.)"', html))
    assert buttons and buttons <= set(main.KEY_ACTIONS.values())


def test_online_the_page_wears_the_frame_of_the_portfolio():
    # /frame.js lo publica el portfolio, en el mismo dominio: la barra de arriba y la espera. Va
    # primero, para que la barra aparezca con la página. Si no está (en la compu, o en la copia de
    # otro), queda el encabezado de siempre.
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    project = re.search(r'property="og:url" content="https://[^/]+/([^/]+)/"', html)[1]
    body = html[html.index("<body") :]
    frame = f'<script src="/frame.js" data-project="{project}"></script>'
    assert body.splitlines()[1].strip() == frame
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    assert 'demoFrame?.wait($("stage"), "python")' in script
    assert 'addEventListener("demo:lang", (event) => chooseLanguage(event.detail));' in script
    css = (build.PAGE / "page.css").read_text(encoding="utf-8")
    assert "[data-framed] .links," in css and "[data-framed] .loading" in css


def test_the_language_button_speaks_to_the_demo():
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    sent = re.search(r'press\(next === "es" \? "(.)" : "(.)"\)', script)
    assert [main.LANGUAGE_ACTIONS[letter] for letter in sent.groups()] == ["es", "en"]
    assert not set(main.LANGUAGE_ACTIONS) & set(main.KEY_ACTIONS.values())


def test_the_page_fixes_the_shape_of_the_race_once_it_is_drawn():
    # pygbag mide la carrera una sola vez al arrancar. Si el juego todavía no abrió su ventana, la
    # deja cuadrada (franjas grises a los costados) hasta que alguien agranda el navegador.
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    fit = script[script.index("function fitRace") :].split("\n}\n")[0]
    assert 'dispatchEvent(new Event("resize"))' in fit
    assert "fitRace(inside);" in script[script.index("function everyFrame") :]


def test_without_a_page_the_demo_speaks_english_and_nobody_presses_buttons():
    page = main.Page()
    assert page.language() == "en" and page.actions() == ""
    page.ready()  # no hay página a quién avisarle: no hace nada


def test_changing_the_language_does_not_restart_the_race():
    lang.use("en")
    demo = main.DuelDemo(main.load_shipped_rivals(main.CHAMPIONS))
    for _ in range(120):
        demo.step()
    race, seconds = demo.duel.race, demo.duel.race.time
    demo.speak("es")
    assert demo.duel.race is race and race.time == seconds
    assert demo.duel.rivals[0].name == "Evolución"
    demo.speak("en")
    assert demo.duel.rivals[0].name == "Evolution"


def test_in_english_the_notes_fit_the_panel():
    lang.use("en")
    demo = main.DuelDemo(main.load_shipped_rivals(main.CHAMPIONS))
    pygame.font.init()
    for _ in range(2):
        assert theme.font(14).size(demo.note)[0] <= demo.duel.cfg.panel_width - 2 * PAD
        demo.toggle_faster()


def test_on_a_phone_the_panel_is_cut_between_the_chart_and_the_keys():
    """En el celular se copia el panel hasta data-panel-height: con el gráfico entero y sin teclas."""
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    shown = int(re.search(r'data-panel-height="(\d+)"', html)[1])
    pygame.init()
    demo = main.DuelDemo(RIVALS)
    run_to_the_end(demo)  # con todas las vueltas en la tabla, el panel más largo
    cfg = demo.duel.cfg
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    bottom = draw_duel_panel(surface, demo.duel, cfg, demo.note, keys=main.WEB_KEYS)
    assert bottom <= shown <= duel_keys_top(cfg, main.WEB_KEYS)
    pygame.quit()
