r"""Etapa 4: el cara a cara. El campeón de la evolución contra el piloto de PPO, en la misma pista.

Corren juntos, como fantasmas que no se chocan: es una tanda del Proyecto 1 con dos cerebros. El
panel dice quién va adelante y por cuánto, el tiempo de cada vuelta de cada uno y lo que espera
cobrar el piloto de PPO según su comentarista. De fábrica corren los elegidos de la comparación
de la etapa 3 (semilla 0, elegidos de corridas de 20 h de manejo), que vienen en champions/.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Premios: el cara a cara". En PowerShell:
    .venv\Scripts\python.exe proyectos\p03_refuerzo\duel.py
En Git Bash, con el entorno activado:
    python proyectos/p03_refuerzo/duel.py                          # en el Parque
    python proyectos/p03_refuerzo/duel.py --track costanera        # en la pista que no vieron
    python proyectos/p03_refuerzo/duel.py --headless               # las dos pistas, sin ventana
    python proyectos/p03_refuerzo/duel.py --set max_speed=360      # otro mundo, para los dos
    python proyectos/p03_refuerzo/duel.py --ppo checkpoints/p03/piloto.npz   # tu piloto

Guardar una captura o grabar el GIF sin abrir ventana (el GIF necesita ffmpeg):
    SDL_VIDEODRIVER=dummy python proyectos/p03_refuerzo/duel.py --screenshot runs/p03/etapa4.png
    SDL_VIDEODRIVER=dummy python proyectos/p03_refuerzo/duel.py --record runs/p03/duelo.gif

Con --lang en, la ventana, la captura y el GIF salen en inglés (los del README):
    python proyectos/p03_refuerzo/duel.py --lang en
La imagen que se ve al compartir el link de la demo:
    python proyectos/p03_refuerzo/duel.py --lang en --preview docs/media/preview.png --seconds 41

El gráfico de la vuelta del comentarista, con el auto de siempre y con uno más rápido:
    python proyectos/p03_refuerzo/duel.py --chart runs/p03/comentarista.png            # castellano
    python proyectos/p03_refuerzo/duel.py --chart docs/media/critic-lap.png --lang en  # inglés
"""

import argparse
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from autos import theme
from autos.config import Config
from autos.storage import load_champion
from autos.tracks import TRACKS
from rl.duel import Duel, Rival, duel_config, rival_from_champion, rival_from_pilot, run_duel
from rl.lang import tr, use
from rl.recording import find_ffmpeg, write
from rl.render_duel import DuelRenderer, format_split, track_words, verdict_lines
from rl.storage import load_pilot

HERE = Path(__file__).parent
EVOLUTION_PATH = HERE / "champions" / "duelo-evolucion.npz"  # los elegidos de la etapa 3
PPO_PATH = HERE / "champions" / "duelo-ppo.npz"
SHIPPED_NOTE = "Elegidos de corridas de 20 h de manejo"
RECORD_FPS = 20  # cuadros por segundo del GIF (la tanda siempre corre a 60 tics por segundo)
RECORD_WIDTH = 1100  # ancho del GIF, en píxeles
HOLD_SECONDS = 3.0  # el último cuadro (con el resultado) queda quieto este tiempo
PREVIEW_SIZE = (1200, 630)  # la medida que piden las vistas previas de los links
PREVIEW_MARGIN = 36  # aire entre la pista y el texto de la vista previa
PREVIEW_TEXT = (  # (renglón, tamaño de letra, color, espacio que deja arriba)
    ("Evolution races", 54, theme.INK, 0),
    ("reinforcement", 54, theme.INK, 2),
    ("learning", 54, theme.INK, 2),
    ("The same car and the same tiny", 27, theme.INK_SOFT, 32),
    ("neural network, trained two", 27, theme.INK_SOFT, 8),
    ("ways: by evolution and by PPO.", 27, theme.INK_SOFT, 8),
    ("Lucas Arce", 27, theme.INK, 32),
)
FASTER_SPEED = 360  # el auto más rápido del gráfico del comentarista (aprendieron con 320)


# --- Los rivales -----------------------------------------------------------------------------


def load_rivals(evolution: Path, ppo: Path) -> tuple[Rival, Rival]:
    """El campeón de la evolución (un .npz del P1) y el piloto de PPO (con su comentarista)."""
    return rival_from_champion(load_champion(evolution)), rival_from_pilot(load_pilot(ppo))


def note_for(evolution: Path, ppo: Path, overrides: list[str] | None = None) -> str:
    """El renglón del panel que dice de dónde salen los rivales o, con --set, qué se cambió del
    mundo (si no, la captura de un choque con max_speed=360 diría que corren como siempre)."""
    if overrides:
        return tr("Perillas: {knobs}", knobs=", ".join(overrides))
    if (evolution, ppo) == (EVOLUTION_PATH, PPO_PATH):
        return tr(SHIPPED_NOTE)
    return tr("{a} contra {b}", a=evolution.name, b=ppo.name)


# --- Sin ventana -----------------------------------------------------------------------------


def print_duel(rivals: tuple[Rival, Rival], cfg: Config, note: str) -> None:
    """El cara a cara en cada pista (primero donde aprendieron): vuelta por vuelta y el resultado."""
    homes = {rival.cfg.track_name for rival in rivals}
    evolution, ppo = rivals
    print(
        f"Cara a cara de {cfg.race_seconds:g} s: {evolution.name.lower()} ({evolution.detail}) "
        f"contra {ppo.name} ({ppo.detail}). {note}."
    )
    for name in sorted(TRACKS, key=lambda n: (n not in homes, n)):
        verdict, laps = run_duel(rivals, cfg, name)
        print(f"\n{name.capitalize()} ({track_words(rivals, name)})")
        print(f"{'Vuelta':<8}{evolution.name:>12}{ppo.name:>10}")
        for k in range(max(len(t) for t in laps)):
            cells = [format_split(t[k]) if k < len(t) else "-" for t in laps]
            print(f"{k + 1:<8}{cells[0]:>12}{cells[1]:>10}")
        best = [format_split(min(t)) if t else "-" for t in laps]
        print(f"{'Mejor':<8}{best[0]:>12}{best[1]:>10}")
        total = [f"{e.laps:.2f}" for e in verdict.exams]
        print(f"{'Vueltas':<8}{total[0]:>12}{total[1]:>10}")
        title, detail = verdict_lines(verdict, rivals)
        print(f"{title}. {detail}.")


# --- Con ventana, captura y GIF --------------------------------------------------------------


def watch_duel(rivals, cfg: Config, track_name: str, note: str) -> None:
    """La ventana: los dos en la pista y la hoja de tiempos, a 60 cuadros por segundo."""
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Aprendiendo por premios: el cara a cara")
    duel = Duel(rivals, cfg, track_name)
    renderers: dict[str, DuelRenderer] = {}  # uno por pista: cada uno dibuja su fondo una vez
    clock = pygame.time.Clock()
    show_checkpoints, show_sensors = False, False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    duel.next_track()
                elif event.key == pygame.K_r:
                    duel.start()
                elif event.key == pygame.K_SPACE:
                    duel.paused = not duel.paused
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        duel.tick()
        if duel.track_name not in renderers:
            renderers[duel.track_name] = DuelRenderer(screen, duel.track, cfg)
        renderers[duel.track_name].draw(duel, note, show_checkpoints, show_sensors)
        pygame.display.flip()
        clock.tick(cfg.fps)


def save_screenshot(rivals, cfg: Config, track_name: str, note: str, path: Path, seconds: float):
    """Corre unos segundos de cara a cara sin ventana y guarda el último cuadro."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    duel = Duel(rivals, cfg, track_name)
    renderer = DuelRenderer(surface, duel.track, cfg)
    for _ in range(round(seconds / cfg.dt)):
        duel.tick()
    renderer.draw(duel, note)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


def preview_image(rivals, cfg: Config, track_name: str, seconds: float) -> pygame.Surface:
    """La imagen que muestran LinkedIn y compañía al compartir el link de la demo: los dos autos en
    la pista y, al lado, qué es y quién lo hizo. En inglés: el link se manda a gente de afuera."""
    window = pygame.Surface((cfg.window_width, cfg.window_height))
    duel = Duel(rivals, cfg, track_name)
    renderer = DuelRenderer(window, duel.track, cfg)
    for _ in range(round(seconds / cfg.dt)):
        duel.tick()
    renderer.draw(duel, "", show_sensors=True)
    track = window.subsurface((0, 0, cfg.window_width - cfg.panel_width, cfg.window_height))
    height = PREVIEW_SIZE[1]
    width = round(track.get_width() * height / track.get_height())
    image = pygame.Surface(PREVIEW_SIZE)
    image.fill(theme.PANEL)
    image.blit(pygame.transform.smoothscale(track, (width, height)), (0, 0))
    lines = [
        (theme.font(size).render(text, True, ink), gap) for text, size, ink, gap in PREVIEW_TEXT
    ]
    y = (height - sum(line.get_height() + gap for line, gap in lines)) // 2
    for line, gap in lines:
        image.blit(line, (width + PREVIEW_MARGIN, y + gap))
        y += gap + line.get_height()
    return image


def record_frames(
    rivals, cfg: Config, track_name: str, note: str, speed: float
) -> Iterator[pygame.Surface]:
    """Los cuadros del GIF: la tanda entera a `speed` veces la velocidad real y, al final, el
    resultado quieto `HOLD_SECONDS`."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    duel = Duel(rivals, cfg, track_name)
    renderer = DuelRenderer(surface, duel.track, cfg)
    ticks_per_frame = max(1, round(speed / (RECORD_FPS * cfg.dt)))  # 2x: 6 tics por cuadro
    renderer.draw(duel, note)
    yield surface
    while not duel.done:
        for _ in range(ticks_per_frame):
            duel.tick()
        renderer.draw(duel, note)
        yield surface
    for _ in range(round(HOLD_SECONDS * RECORD_FPS)):
        yield surface


def record_duel(rivals, cfg: Config, track_name: str, note: str, path: Path, speed: float):
    ffmpeg = find_ffmpeg()
    frames = write(record_frames(rivals, cfg, track_name, note, speed), path, RECORD_FPS,
                   RECORD_WIDTH, ffmpeg)  # fmt: skip
    size = path.stat().st_size / 1e6
    print(f"Guardado {path}: {frames} cuadros, {size:.1f} MB")


# --- El gráfico del comentarista -------------------------------------------------------------


def save_chart(rivals, overrides: list[str], track_name: str, path: Path, lang: str) -> None:
    """La primera vuelta del comentarista con el auto de siempre y con el más rápido."""
    from rl.critic_chart import commentator_trace, save_critic_chart  # trae matplotlib: solo acá

    normal_cfg = duel_config(*rivals, overrides)
    faster_cfg = duel_config(*rivals, [*overrides, f"max_speed={FASTER_SPEED}"])
    normal = commentator_trace(rivals, normal_cfg, track_name)
    faster = commentator_trace(rivals, faster_cfg, track_name)
    track = Duel(rivals, normal_cfg, track_name).track
    speeds = (normal_cfg.max_speed, faster_cfg.max_speed)
    save_critic_chart(normal, faster, track, path, lang, speeds, track_name)
    print(f"Gráfico guardado en {path}")


# --- El programa -----------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="El cara a cara: la evolución contra PPO en la misma pista (etapa 4)."
    )
    parser.add_argument("--track", choices=sorted(TRACKS), help="la pista (de fábrica, la suya)")
    parser.add_argument("--evolution", type=Path, default=EVOLUTION_PATH,
                        help="el campeón de la evolución (un .npz del P1)")  # fmt: skip
    parser.add_argument("--ppo", type=Path, default=PPO_PATH,
                        help="el piloto de PPO (un .npz de train_ppo.py o compare.py)")  # fmt: skip
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla del mundo para los dos, por ejemplo --set max_speed=360",
    )
    parser.add_argument("--headless", action="store_true", help="las dos pistas, sin ventana")
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=8.0, help="segundos de tanda antes de la captura"
    )
    parser.add_argument("--record", type=Path, help="grabar la tanda entera en este .gif o .mp4")
    parser.add_argument(
        "--preview", type=Path, help="guardar en este PNG la imagen que se ve al compartir el link"
    )
    parser.add_argument(
        "--chart", type=Path, help="guardar el gráfico de la vuelta del comentarista en este PNG"
    )
    parser.add_argument("--lang", choices=["es", "en"], default="es",
                        help="idioma de la ventana, del GIF y del gráfico")  # fmt: skip
    parser.add_argument(
        "--speed",
        type=float,
        default=2.0,
        help="cuántas veces más rápido va el GIF (de fábrica, 2)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    use("es" if args.headless else args.lang)  # antes de cargar los rivales: llevan su nombre
    try:
        rivals = load_rivals(args.evolution, args.ppo)
        cfg = duel_config(*rivals, args.set)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"No pude arrancar: {error}") from None
    note = note_for(args.evolution, args.ppo, args.set)
    track_name = args.track or rivals[0].cfg.track_name

    if args.headless:
        print_duel(rivals, cfg, note)
        return
    if args.chart:
        save_chart(rivals, args.set, track_name, args.chart, args.lang)
        return

    pygame.init()
    try:
        if args.screenshot:
            save_screenshot(rivals, cfg, track_name, note, args.screenshot, args.seconds)
        elif args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(preview_image(rivals, cfg, track_name, args.seconds), args.preview)
            print(f"Vista previa guardada en {args.preview}")
        elif args.record:
            record_duel(rivals, cfg, track_name, note, args.record, args.speed)
        else:
            watch_duel(rivals, cfg, track_name, note)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
