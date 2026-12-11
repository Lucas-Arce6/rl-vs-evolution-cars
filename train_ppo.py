r"""Etapa 2: el piloto aprende a manejar con PPO, practicando y estudiando.

64 copias del mismo piloto practican a la vez en el Parque, dudando (a lo que deciden le suman
un poco de ruido para probar cosas nuevas). Cada tanto paran a estudiar lo que practicaron y el
piloto se corrige un poco. En la ventana: el cartel de si está practicando o estudiando, el
gráfico de cómo viene (vueltas por intento contra horas de manejo) y el comentarista del que va
primero (lo que espera cobrar desde donde está).

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Premios: entrenar con PPO". En PowerShell:
    .venv\Scripts\python.exe proyectos\p03_refuerzo\train_ppo.py
En Git Bash, con el entorno activado:
    python proyectos/p03_refuerzo/train_ppo.py                      # mirarlo practicar
    python proyectos/p03_refuerzo/train_ppo.py --headless           # sin ventana (unos 3 min)
    python proyectos/p03_refuerzo/train_ppo.py --set gamma=0.995    # tocar perillas
    python proyectos/p03_refuerzo/train_ppo.py --set reward=survival --set stall_seconds=1000

Las perillas del auto (Config del P1), del premio (EnvConfig) y de PPO (PPOConfig) se cambian
igual, con --set: cada una va sola a donde corresponde. El tamaño del piloto es hidden_neurons.

Con o sin ventana, cada vez que el examen sin duda mejora guarda al piloto en
checkpoints/p03/piloto.npz (un cerebro del P1: se abre con el champion.py del P1). Al final
guarda el modelo entero de SB3 (piloto.zip), la tabla y el gráfico en runs/p03/.

Guardar una captura sin abrir ventana (después de unos segundos de práctica):
    SDL_VIDEODRIVER=dummy python proyectos/p03_refuerzo/train_ppo.py --screenshot runs/p03/etapa2.png
"""

import argparse
import math
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
from stable_baselines3.common.callbacks import BaseCallback

from autos.config import Config
from autos.race import LEADER_MARGIN
from autos.render import format_lap_time
from autos.track import Track
from rl.config import EnvConfig, PPOConfig, split_overrides
from rl.render_practice import (
    PAUSED,
    PRACTICING,
    STUDYING,
    TURBO,
    PracticeHud,
    PracticeRenderer,
    format_count,
)
from rl.report import save_practice_chart, save_rounds_csv
from rl.training import Coach, Round, cars_env, doubt, train

OUT_DIR = Path("runs/p03")  # dónde guarda la tabla y el gráfico (fuera de git)
PILOT_PATH = Path("checkpoints/p03/piloto.npz")  # dónde guarda al piloto (fuera de git)
LANGUAGES = ("es", "en")
STUDY_SECONDS = 0.6  # el cartel de estudiar queda al menos esto en pantalla (si no, ni se ve)
TURBO_FRAME = 0.1  # en turbo se dibuja un cuadro cada 0,1 s de reloj
STRIP_SECONDS = 3.0  # la tira del comentarista muestra los últimos 3 s
TOP_MARGIN = 1.15  # la escala de la tira, un 15% arriba de lo que espera yendo a fondo


# --- Sin ventana: una línea por examen ------------------------------------------------------

HEADER = (
    "Ronda   Horas de manejo   Monedas   Vueltas   Duda (volante/pedal)   "
    "Examen sin duda             Reloj"
)


def format_row(r: Round) -> str:
    """Cómo viene el piloto en una ronda con examen, en una línea alineada con HEADER."""
    coins = "-" if math.isnan(r.mean_coins) else f"{r.mean_coins:.0f}"
    laps = "-" if math.isnan(r.mean_laps) else f"{r.mean_laps:.2f}"
    exam = "-"
    if r.exam is not None:
        lap = format_lap_time(r.exam.best_lap) if math.isfinite(r.exam.best_lap) else "sin vuelta"
        exam = f"{r.exam.laps:.2f} vueltas ({lap})"
    return (
        f"{r.number:>5}   {r.driving_seconds / 3600:>13.1f} h   {coins:>7}   {laps:>7}   "
        f"{r.doubt[0]:>9.2f} / {r.doubt[1]:<9.2f}   {exam:<26}  {r.wall_seconds:>4.0f} s"
    )


def print_if_examined(r: Round) -> None:
    if r.exam is not None:
        print(format_row(r), flush=True)


def save_results(coach: Coach, cfg: Config, out_dir: Path, lang: str) -> None:
    """La tabla y el gráfico de todas las rondas."""
    save_rounds_csv(coach.rounds, out_dir / "ppo.csv", coach.final)
    track = cfg.track_name.capitalize()
    title = {
        "es": f"Circuito {track}: el piloto de PPO aprendiendo",
        "en": f"{track} circuit: the PPO driver learning",
    }[lang]
    save_practice_chart(coach.rounds, out_dir / "ppo.png", title, lang, coach.final)


def report_best(coach: Coach, save_path: Path) -> None:
    best = coach.best
    lap = format_lap_time(best.best_lap) if math.isfinite(best.best_lap) else "sin vuelta completa"
    print(
        f"El mejor examen: ronda {best.round}, {best.laps:.2f} vueltas en 45 s "
        f"(mejor vuelta {lap}), con {best.driving_seconds / 3600:.1f} horas de manejo. "
        f"Guardado en {save_path}"
    )


def train_headless(
    cfg: Config, env_cfg: EnvConfig, ppo_cfg: PPOConfig, out_dir: Path, save_path: Path, lang: str
) -> Coach:
    """Entrena `total_steps` pasos sin ventana y guarda el piloto, el modelo, la tabla y el gráfico."""
    where = "el procesador" if ppo_cfg.device == "cpu" else ppo_cfg.device
    print(
        f"Entrenando {format_count(ppo_cfg.total_steps)} pasos con {ppo_cfg.n_envs} autos sin "
        f"ventana, en {where}. Una línea cada {format_count(ppo_cfg.exam_every)} pasos "
        "(examen sin duda: 45 s en la tanda del P1)."
    )
    print(HEADER)
    coach = train(
        cfg,
        env_cfg,
        ppo_cfg,
        save_path,
        save_path.with_suffix(".zip"),
        on_round=print_if_examined,
    )
    print(f"Examen final, después del último estudio:\n{format_row(coach.final)}")
    save_results(coach, cfg, out_dir, lang)
    print(f"Tabla y gráfico en {out_dir}")
    report_best(coach, save_path)
    return coach


# --- El programa ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="El auto del Proyecto 1 aprende a manejar con PPO (etapa 2)."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla del auto, del premio o de PPO, por ejemplo --set gamma=0.995",
    )
    parser.add_argument(
        "--headless", action="store_true", help="entrenar sin ventana los pasos de total_steps"
    )
    parser.add_argument(
        "--out", type=Path, default=OUT_DIR, help="carpeta de la tabla y el gráfico"
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=PILOT_PATH,
        help="dónde guardar al piloto (y, al lado, el .zip de SB3)",
    )
    parser.add_argument(
        "--lang", choices=LANGUAGES, default="es", help="idioma del gráfico (es o en)"
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        metavar="N",
        help="practicar N rondas sin dibujar y después mirar",
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=4.0, help="segundos de práctica antes de la captura"
    )
    return parser.parse_args(argv)


def read_knobs(pairs: list[str]) -> tuple[Config, EnvConfig, PPOConfig]:
    """Las tres clases de perillas desde los --set (o SystemExit con el motivo)."""
    try:
        car, env, ppo = split_overrides(pairs, (Config, EnvConfig, PPOConfig))
        cfg = Config.with_overrides(car)
        env_cfg = EnvConfig.with_overrides(env)
        ppo_cfg = PPOConfig.with_overrides(ppo)
        Track.from_name(cfg.track_name, cfg)  # que la pista exista antes de arrancar
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None
    return cfg, env_cfg, ppo_cfg


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg, env_cfg, ppo_cfg = read_knobs(args.set)
    if args.headless:
        train_headless(cfg, env_cfg, ppo_cfg, args.out, args.save, args.lang)
        return

    pygame.init()
    try:
        if args.screenshot:
            save_screenshot(cfg, env_cfg, ppo_cfg, args.screenshot, args.skip, args.seconds)
        else:
            watch_live(cfg, env_cfg, ppo_cfg, args.out, args.save, args.lang, args.skip)
    finally:
        pygame.quit()


def watch_live(
    cfg: Config,
    env_cfg: EnvConfig,
    ppo_cfg: PPOConfig,
    out_dir: Path,
    save_path: Path,
    lang: str,
    skip: int = 0,
) -> Coach:
    """La ventana: practicar y estudiar en vivo. Al salir (Esc) guarda todo, como sin ventana."""
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("El auto que aprende por premios: práctica con PPO")
    renderer = PracticeRenderer(screen, cars_track(cfg), cfg)
    if skip:
        print(f"Practicando {skip} rondas sin dibujar antes de mirar...")
    coach = train(
        cfg,
        env_cfg,
        ppo_cfg,
        save_path,
        save_path.with_suffix(".zip"),
        watchers=lambda coach: [PracticeWindow(renderer, coach, skip_rounds=skip)],
    )
    save_results(coach, cfg, out_dir, lang)
    report_best(coach, save_path)
    return coach


def cars_track(cfg: Config) -> Track:
    return Track.from_name(cfg.track_name, cfg)


def save_screenshot(
    cfg: Config, env_cfg: EnvConfig, ppo_cfg: PPOConfig, path: Path, skip: int, seconds: float
) -> None:
    """Practica `skip` rondas sin dibujar, mira unos segundos y guarda el último cuadro.

    No guarda ningún piloto: la captura no tiene que pisar al piloto de verdad.
    """
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = PracticeRenderer(surface, cars_track(cfg), cfg)
    train(
        cfg,
        env_cfg,
        ppo_cfg,
        watchers=lambda coach: [
            PracticeWindow(
                renderer,
                coach,
                skip_rounds=skip,
                stop_after=round(seconds / cfg.dt),
                realtime=False,
            )
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


# --- La ventana de práctica ----------------------------------------------------------------


class PracticeWindow(BaseCallback):
    """La ventana de práctica, como callback de SB3: PPO le avisa en cada paso y ella dibuja.

    - En cada paso de práctica dibuja un cuadro a 60 por segundo: la práctica se ve en tiempo
      real (cada paso es un tic de 1/60 s para cada uno de los autos).
    - Al terminar la práctica de una ronda muestra el cartel de estudiar, quieto, al menos
      `STUDY_SECONDS`. El estudio de verdad lo hace PPO después, con la ventana quieta.
    - Espacio pausa, T turbo (dibuja un cuadro cada 0,1 s), V y C como en el P1. Esc o cerrar
      la ventana cortan el entrenamiento: `_on_step` devuelve False y PPO para (y se guarda).

    coach: la libreta del entrenamiento (de ahí salen las rondas, el examen y la práctica).
    skip_rounds: practicar tantas rondas sin dibujar antes de mirar.
    stop_after: cortar después de tantos pasos dibujados (para la captura), o None.
    realtime: False para no esperar entre cuadros ni mirar el teclado (la captura).
    """

    def __init__(
        self,
        renderer: PracticeRenderer,
        coach: Coach,
        skip_rounds: int = 0,
        stop_after: int | None = None,
        realtime: bool = True,
    ):
        super().__init__()
        self.renderer = renderer
        self.coach = coach
        self.skip_rounds = skip_rounds
        self.stop_after = stop_after
        self.realtime = realtime
        self.paused = False
        self.turbo = False
        self.quit = False
        self.show_checkpoints = True
        self.show_sensors = True
        self.leader = 0
        self.expected = 0.0
        self.history: deque[float] = deque()
        self.drawn = 0  # cuántos pasos se dibujaron
        self._last_frame = 0.0
        self._clock = pygame.time.Clock()

    def _init_callback(self) -> None:
        self.history = deque(maxlen=round(STRIP_SECONDS / self.renderer.cfg.dt))

    # Lo que pasa en cada paso de práctica.

    def _on_step(self) -> bool:
        self._follow_leader(self.locals["values"])
        if len(self.coach.rounds) < self.skip_rounds:
            return self._keep_going(pump=self.realtime)
        if not self.realtime:
            self.drawn += 1
            if self.drawn >= self.stop_after:
                self._draw(PRACTICING)
                return False
            return True
        self._events()
        while self.paused and not self.quit:
            self._draw(PAUSED)
            self._clock.tick(30)
            self._events()
        if self.turbo:
            now = time.perf_counter()
            if now - self._last_frame >= TURBO_FRAME:
                self._last_frame = now
                self._draw(TURBO)
        else:
            self._draw(PRACTICING)
            self._clock.tick(self.renderer.cfg.fps)
        return not self.quit

    def _on_rollout_end(self) -> None:
        """Terminó la práctica de la ronda: el cartel de estudiar, quieto un ratito."""
        if not self.realtime or self.turbo or len(self.coach.rounds) < self.skip_rounds:
            return
        start = time.perf_counter()
        while time.perf_counter() - start < STUDY_SECONDS and not self.quit:
            self._draw(STUDYING)
            self._clock.tick(30)
            self._events()

    def _keep_going(self, pump: bool) -> bool:
        """Mientras practica sin dibujar (--skip), igual escucha Esc y cerrar la ventana."""
        if pump and self.n_calls % 500 == 0:
            self._events()
        return not self.quit

    def _events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.quit = True
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_t:
                    self.turbo = not self.turbo
                elif event.key == pygame.K_c:
                    self.show_checkpoints = not self.show_checkpoints
                elif event.key == pygame.K_v:
                    self.show_sensors = not self.show_sensors

    # El que va primero y su comentarista.

    def _follow_leader(self, values) -> None:
        """Elige al que va primero (el que más avanzó en su intento) y anota lo que espera cobrar.

        Como en el P1: va primero el que más muestras de pista pasó, y cambia solo si otro lo
        pasa por más de `LEADER_MARGIN` muestras, así la cámara no salta de un auto a otro. Se
        mide en pista y no en monedas: con el premio mal puesto las monedas son tiempo, y con
        multa por chocar no dicen quién va adelante. `values` es lo que SB3 ya le preguntó al
        comentarista para todos los autos en este paso: no hay cuentas extra.
        """
        episodes = cars_env(self.model).episodes
        advanced = episodes.cars.best_progress - episodes.start
        ahead = int(np.argmax(advanced))
        if advanced[ahead] > advanced[self.leader] + LEADER_MARGIN:
            self.leader = ahead
            self.history.clear()  # la tira es de un solo auto
        self.expected = float(values[self.leader, 0])
        self.history.append(self.expected)

    def hud(self, state: str) -> PracticeHud:
        coach, cfg = self.coach, self.renderer.cfg
        ppo_cfg, env = coach.ppo_cfg, cars_env(self.model)
        round_steps = ppo_cfg.round_steps
        done = len(coach.rounds)
        steps_in = self.num_timesteps - done * round_steps
        exams = [r.exam for r in coach.rounds if r.exam is not None]
        best = max(exams, key=lambda e: (e.laps, -e.best_lap), default=None)
        obs = env.episodes.observe(np.array([self.leader]))[0]
        steer, pedal = doubt(self.model)
        return PracticeHud(
            state=state,
            round_number=done + (0 if state == STUDYING and steps_in <= 0 else 1),
            total_rounds=math.ceil(ppo_cfg.total_steps / round_steps),
            round_fraction=steps_in / round_steps,
            n_cars=ppo_cfg.n_envs,
            n_epochs=ppo_cfg.n_epochs,
            round_steps=round_steps,
            driving_seconds=coach.driving_seconds,
            attempts=coach.attempts,
            doubt=(float(steer), float(pedal)),
            rounds=coach.rounds,
            best_exam=best,
            leader=self.leader,
            sensors=obs[:-1],
            leader_coins=float(env.episodes.coins[self.leader]),
            expected=self.expected,
            expected_history=np.array(self.history),
            expected_top=expected_top(cfg, env.env_cfg, ppo_cfg),
        )

    def _draw(self, state: str) -> None:
        cars = cars_env(self.model).episodes.cars
        self.renderer.draw(cars, self.hud(state), self.show_checkpoints, self.show_sensors)
        if self.realtime:
            pygame.display.flip()


def expected_top(cfg: Config, env_cfg: EnvConfig, ppo_cfg: PPOConfig) -> float:
    """La escala fija de la tira del comentarista: un poco más de lo que esperaría a fondo.

    Cada tic a fondo sobre la línea del medio paga `max_speed × dt / sample_spacing` monedas
    (con el premio bueno; con el mal puesto, una por tic). Cada decisión dura `action_repeat`
    tics, y las monedas de las decisiones que vienen valen cada vez menos (`gamma`, que se
    aplica por decisión, no por tic). Cortando por adentro de las curvas se pasan muestras más
    rápido que eso: por eso el margen de `TOP_MARGIN`. La escala es fija para que un hueco en
    la tira sea de verdad.
    """
    per_tick = env_cfg.coin_value * (
        1.0 if env_cfg.reward == "survival" else cfg.max_speed * cfg.dt / cfg.sample_spacing
    )
    per_decision = per_tick * env_cfg.action_repeat
    decisions = cfg.race_seconds / cfg.dt / env_cfg.action_repeat
    gamma = ppo_cfg.gamma
    horizon = decisions if gamma >= 1 else (1 - gamma**decisions) / (1 - gamma)
    return per_decision * horizon * TOP_MARGIN


if __name__ == "__main__":
    main()
