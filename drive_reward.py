r"""Etapa 1: manejar vos (o mirar al piloto automático) y ver el premio que cobraría el piloto.

Es el mismo auto y la misma pista del Proyecto 1, pero el panel muestra lo que va a mirar PPO
para aprender: las monedas. Una por cada pedacito de pista nueva; frenar, ir para atrás o dar
vueltas por donde ya pasaste no paga. El intento termina si chocás, si el comisario te saca o
si se acaba el tiempo.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Premios: manejar y ver el premio". En PowerShell:
    .venv\Scripts\python.exe proyectos\p03_refuerzo\drive_reward.py
En Git Bash, con el entorno activado:
    python proyectos/p03_refuerzo/drive_reward.py
    python proyectos/p03_refuerzo/drive_reward.py --autopilot
    python proyectos/p03_refuerzo/drive_reward.py --set crash_penalty=50 --set max_speed=400

Las perillas del auto (las del Proyecto 1) y las del premio (rl/config.py) se cambian igual,
con --set: cada una va sola a donde corresponde.

Guardar una captura sin abrir ventana (con el piloto automático):
    SDL_VIDEODRIVER=dummy python proyectos/p03_refuerzo/drive_reward.py --screenshot runs/p03/etapa1.png
"""

import argparse
from pathlib import Path

import numpy as np
import pygame

from autos.autopilot import autopilot
from autos.config import Config
from autos.track import Track
from rl.config import EnvConfig, split_overrides
from rl.episodes import Episodes
from rl.render_reward import RewardHud, RewardRenderer

RATE_SECONDS = 3.0  # la tira del panel muestra los últimos 3 s
RATE_WINDOW = 1.0  # cada punto de la tira: las monedas del último segundo


class RewardDrive:
    """Una sesión de manejo con un solo auto, contando monedas como las contaría PPO.

    Por dentro es `Episodes` (los intentos del P3) con un auto: las mismas reglas con las que
    va a practicar el piloto. Acá solo se lleva la cuenta de lo que muestra el panel.
    """

    def __init__(self, track: Track, cfg: Config, env_cfg: EnvConfig, use_autopilot: bool):
        self.track = track
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.use_autopilot = use_autopilot
        self.episodes = Episodes(1, track, cfg, env_cfg, np.random.default_rng(cfg.seed))
        self.step_seconds = cfg.dt * env_cfg.action_repeat  # cuánto dura cada paso
        self.attempt = 0
        self.best_coins: float | None = None
        self.reset()

    def reset(self) -> None:
        """Otro intento. El que termina (o se abandona) cuenta para el mejor."""
        if self.attempt > 0:
            self.best_coins = self._best_with(float(self.episodes.coins[0]))
        self.attempt += 1
        self.obs = self.episodes.reset_rows(np.ones(1, dtype=bool))[0]
        self.ending: str | None = None
        # Las monedas de cada paso, para la tira (3 s más la ventana de 1 s).
        window = round(RATE_WINDOW / self.step_seconds)
        self._window = max(1, window)
        self._log = np.zeros(round(RATE_SECONDS / self.step_seconds) + self._window - 1)

    def tick(self, steer: float, pedal: float) -> None:
        """Un paso. Con el intento terminado no pasa nada hasta el próximo (`reset`)."""
        if self.ending is not None:
            return
        if self.use_autopilot:
            steer_arr, pedal_arr = autopilot(self.episodes.cars, self.track, self.cfg)
        else:
            steer_arr, pedal_arr = np.array([steer]), np.array([pedal])
        result = self.episodes.step_controls(steer_arr, pedal_arr)
        self.obs = result.obs[0]
        self._log = np.roll(self._log, -1)
        self._log[-1] = result.reward[0]
        if result.crashed[0]:
            self.ending = "crash"
        elif result.stalled[0]:
            self.ending = "stall"
        elif result.truncated[0]:
            self.ending = "time"

    def hud(self) -> RewardHud:
        """Lo que tiene que mostrar el panel ahora."""
        episodes = self.episodes
        # Cada punto de la tira: lo cobrado en la ventana que termina ahí, por segundo.
        rates = np.convolve(self._log, np.ones(self._window), mode="valid") / (
            self._window * self.step_seconds
        )
        coins = float(episodes.coins[0])
        speed = float(episodes.cars.speed[0])
        return RewardHud(
            coins=coins,
            coins_per_second=float(rates[-1]),
            recent_rate=rates,
            best_coins=self._best_with(coins) if self.ending is not None else self.best_coins,
            attempt=self.attempt,
            elapsed=float(episodes.time[0]),
            race_seconds=self.cfg.race_seconds,
            since_checkpoint=float(episodes.since_checkpoint[0]),
            stall_seconds=self.cfg.stall_seconds,
            ending=self.ending,
            autopilot=self.use_autopilot,
            speed_kmh=speed * self.cfg.meters_per_pixel * 3.6,  # px/s -> m/s -> km/h
            speed_reading=float(self.obs[-1]),
            sensors=self.obs[:-1].copy(),
            coin_value=self.env_cfg.coin_value,
        )

    def _best_with(self, coins: float) -> float:
        return coins if self.best_coins is None else max(self.best_coins, coins)


def keyboard_controls() -> tuple[float, float]:
    """Lee las flechas (o WASD): devuelve (volante, pedal), cada uno -1, 0 o 1."""
    keys = pygame.key.get_pressed()
    steer = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(
        keys[pygame.K_LEFT] or keys[pygame.K_a]
    )
    pedal = float(keys[pygame.K_UP] or keys[pygame.K_w]) - float(
        keys[pygame.K_DOWN] or keys[pygame.K_s]
    )
    return steer, pedal


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manejar el auto del Proyecto 1 y ver las monedas que cobraría (etapa 1)."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla del auto o del premio, por ejemplo --set crash_penalty=50",
    )
    parser.add_argument(
        "--autopilot", action="store_true", help="arrancar con el piloto automático"
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=8.0, help="segundos de juego antes de la captura"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        car_pairs, env_pairs = split_overrides(args.set)
        cfg = Config.with_overrides(car_pairs)
        env_cfg = EnvConfig.with_overrides(env_pairs)
        track = Track.from_name(cfg.track_name, cfg)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None

    pygame.init()
    if args.screenshot:
        save_screenshot(track, cfg, env_cfg, args.screenshot, args.seconds)
        pygame.quit()
        return

    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("El auto que aprende por premios")
    renderer = RewardRenderer(screen, track, cfg)
    session = RewardDrive(track, cfg, env_cfg, use_autopilot=args.autopilot)
    clock = pygame.time.Clock()
    show_checkpoints = True
    show_sensors = True

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    session.reset()
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors
                elif event.key == pygame.K_p:
                    session.use_autopilot = not session.use_autopilot

        session.tick(*keyboard_controls())
        renderer.draw(session.episodes.cars, session.hud(), show_checkpoints, show_sensors)
        pygame.display.flip()
        # Cada paso dura action_repeat tics: así el juego va a tiempo real con cualquier perilla.
        clock.tick(cfg.fps / env_cfg.action_repeat)

    pygame.quit()


def save_screenshot(
    track: Track, cfg: Config, env_cfg: EnvConfig, path: Path, seconds: float
) -> None:
    """Corre el piloto automático unos segundos sin ventana y guarda el último cuadro."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = RewardRenderer(surface, track, cfg)
    session = RewardDrive(track, cfg, env_cfg, use_autopilot=True)
    for _ in range(round(seconds / session.step_seconds)):
        session.tick(0.0, 0.0)
    renderer.draw(session.episodes.cars, session.hud(), show_checkpoints=True, show_sensors=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


if __name__ == "__main__":
    main()
