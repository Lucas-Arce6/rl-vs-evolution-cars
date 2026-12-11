"""El dibujo de "manejar vos y ver el premio": la pista del Proyecto 1 y la hoja de monedas.

Todo lo de la pista (pasto, asfalto, pianitos, el auto, los rayos, el abanico de sensores, las
teclas) es del Proyecto 1, sin cambios. Lo nuevo es el panel: en vez de la hoja de tiempos,
la hoja de **monedas**, que es lo que va a mirar PPO para aprender.

El panel, de arriba abajo:
- cómo se maneja (vos o el piloto automático), el circuito y el número de intento;
- las monedas del intento, grandes, y el mejor intento;
- la tira de los últimos 3 s: cuántas monedas por segundo iba cobrando. Frenar, ir para atrás o
  dar vueltas por donde ya pasó se ve como un hueco: ahí no se cobra nada;
- el comisario (segundos sin un checkpoint nuevo) y el tiempo del intento, con sus barras;
- lo que ve el piloto: el abanico de sensores del Proyecto 1 y la velocidad;
- cuando el intento termina, el cartel: por culpa del auto (chocó o lo sacó el comisario) o
  porque se cortó el tiempo, que no es lo mismo para PPO.
"""

from dataclasses import dataclass

import numpy as np
import pygame

from autos import theme
from autos.car import Cars
from autos.config import Config
from autos.render import (
    PAD,
    SUPERSAMPLE,
    CarSprites,
    RayMarkers,
    SensorFan,
    build_gates_layer,
    build_track_surface,
    draw_keys,
    draw_next_gate,
    draw_rays,
    draw_text,
)
from autos.track import Track

STRIP_HEIGHT = 40  # alto de la tira de los últimos 3 s
METER_HEIGHT = 6  # alto de las barras del comisario y del tiempo
STALL_WARNING = 0.6  # la barra del comisario se pone roja pasado el 60% (siempre con su número)
BANNER_STRIPE = 4  # ancho de la rayita de color a la izquierda del cartel de final
RIGHT_COLUMN = 168  # dónde arranca la columna de la derecha (mejor intento, tiempo)

# Cómo terminó el intento: (título, color de la rayita). Rojo: terminó por culpa del auto
# (para PPO, "terminated"). Gris: se cortó el tiempo, no fue culpa suya ("truncated").
ENDINGS = {
    "crash": ("Chocaste: el intento terminó.", theme.ALERT),
    "stall": ("El comisario te sacó.", theme.ALERT),
    "time": ("Se acabó el tiempo.", theme.AVERAGE),
}

REWARD_KEYS = [
    (["up", "down"], "acelerar y frenar"),
    (["left", "right"], "girar"),
    (["R"], "otro intento"),
    (["C"], "mostrar checkpoints"),
    (["V"], "mostrar sensores"),
    (["P"], "piloto automático"),
    (["Esc"], "salir"),
]


@dataclass
class RewardHud:
    """Lo que muestra la hoja de monedas."""

    coins: float  # monedas juntadas en este intento
    coins_per_second: float  # a cuánto venía cobrando (el último valor de la tira)
    recent_rate: np.ndarray  # monedas por segundo de los últimos 3 s, una por tic (la tira)
    best_coins: float | None  # el mejor intento terminado (None: todavía ninguno)
    attempt: int  # 1 = el primero
    elapsed: float  # segundos del intento
    race_seconds: float  # el tiempo máximo de un intento
    since_checkpoint: float  # segundos sin un checkpoint nuevo (el reloj del comisario)
    stall_seconds: float  # a los cuántos segundos saca el comisario
    ending: str | None  # None (sigue), "crash", "stall" o "time"
    autopilot: bool
    speed_kmh: float
    speed_reading: float  # la velocidad como la lee el piloto: de 0 a 1
    sensors: np.ndarray  # (R,) lo que ve cada rayo, de 0 (pared encima) a 1 (libre)
    coin_value: float = 1.0  # cuánto vale una moneda (perilla): para la escala de la tira


class RewardRenderer:
    """Dibuja un cuadro completo: pista, checkpoints, el auto, sus rayos y la hoja de monedas."""

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config):
        pygame.font.init()
        self.surface = surface
        self.track = track
        self.cfg = cfg
        self.background = build_track_surface(track, cfg)
        self.gates_layer = build_gates_layer(track, cfg)
        self.car_alive = CarSprites(cfg, theme.LEADER)
        self.car_crashed = CarSprites(cfg, theme.CAR_CRASHED)
        self.markers = RayMarkers()
        self.fan = SensorFan(cfg, self.car_alive, self.car_crashed, self.markers)

    def draw(self, cars: Cars, hud: RewardHud, show_checkpoints: bool, show_sensors: bool) -> None:
        self.surface.blit(self.background, (0, 0))
        if show_checkpoints:
            self.surface.blit(self.gates_layer, (0, 0))
            draw_next_gate(self.surface, self.track, cars, 0, self.cfg)
        if show_sensors and hud.ending in (None, "time"):
            draw_rays(self.surface, cars, 0, hud.sensors, self.cfg, self.markers)
        # Al cortarse el tiempo el auto sale de pista, pero no chocó: se sigue viendo en azul.
        sprites = self.car_alive if hud.ending in (None, "time") else self.car_crashed
        sprite = sprites.facing(cars.heading[0])
        self.surface.blit(sprite, sprite.get_rect(center=(cars.x[0], cars.y[0])))
        draw_reward_panel(self.surface, hud, self.cfg, self.fan)


def format_coins(coins: float) -> str:
    """1234.0 -> "1234". Con monedas de valor fraccionario (perilla coin_value), un decimal."""
    return f"{coins:.0f}" if float(coins).is_integer() else f"{coins:.1f}"


def draw_reward_panel(
    surface: pygame.Surface, hud: RewardHud, cfg: Config, fan: SensorFan
) -> float:
    """El panel de la derecha. Devuelve dónde termina lo de arriba (para no pisar las teclas)."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD
    right = x + RIGHT_COLUMN

    y = PAD
    title = "Piloto automático" if hud.autopilot else "Manejo manual"
    y = draw_text(surface, title, 28, theme.INK, x, y)
    subtitle = f"Circuito {cfg.track_name.capitalize()}, intento {hud.attempt}"
    y = draw_text(surface, subtitle, 16, theme.INK_SOFT, x, y + 2)

    # Las monedas: lo que el piloto quiere juntar. A la derecha, el mejor intento.
    y += 22
    label_end = draw_text(surface, "Monedas del intento", 16, theme.INK_SOFT, x, y)
    bottom = draw_text(surface, format_coins(hud.coins), 44, theme.INK, x, label_end)
    draw_text(surface, "Mejor intento", 16, theme.INK_SOFT, right, y)
    best = "todavía no" if hud.best_coins is None else format_coins(hud.best_coins)
    ink = theme.INK_SOFT if hud.best_coins is None else theme.INK
    value = theme.font(26).render(best, True, ink, theme.PANEL)
    surface.blit(value, (right, bottom - value.get_height() - 4))  # sobre la misma línea de base
    y = bottom + 8

    # La tira de los últimos 3 s: a cuánto venía cobrando. La escala es fija (lo que cobra a
    # velocidad máxima sobre la línea del medio), así un hueco es un hueco de verdad.
    top_speed_rate = cfg.max_speed / cfg.sample_spacing * hud.coin_value
    draw_rate_strip(surface, x, y, inner_width, STRIP_HEIGHT, hud.recent_rate, top_speed_rate)
    y += STRIP_HEIGHT + 4
    draw_text(surface, "últimos 3 s", 14, theme.INK_SOFT, x, y)
    rate = theme.font(14).render(
        f"{hud.coins_per_second:.0f} monedas por segundo", True, theme.INK, theme.PANEL
    )
    surface.blit(rate, (x + inner_width - rate.get_width(), y))
    y += rate.get_height() + 14

    # El comisario y el tiempo: las dos formas de que el intento se corte sin chocar.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 16
    column = RIGHT_COLUMN - 24  # ancho de cada barra, con aire entre las dos
    stall = hud.since_checkpoint / hud.stall_seconds
    stall_ink = theme.ALERT if stall >= STALL_WARNING and hud.ending is None else theme.INK_SOFT
    bottoms = [
        _gauge(
            surface, x, y, column, "Comisario", hud.since_checkpoint, hud.stall_seconds, stall_ink
        ),
        _gauge(
            surface,
            right,
            y,
            inner_width - RIGHT_COLUMN,
            "Tiempo",
            hud.elapsed,
            hud.race_seconds,
            theme.AVERAGE,
        ),
    ]
    y = max(bottoms) + 14
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 16

    # Lo que ve el piloto: los rayos (el abanico del Proyecto 1) y la velocidad.
    y = draw_text(surface, "Lo que ve el piloto", 16, theme.INK_SOFT, x, y)
    crashed = hud.ending in ("crash", "stall")
    y = fan.draw(surface, x, y + 8, hud.sensors, crashed) + 10

    if hud.ending is None:
        line = f"Velocidad {hud.speed_kmh:.0f} km/h: lee {hud.speed_reading:.2f}"
        y = draw_text(surface, line, 16, theme.INK, x, y)
        hint = f"0 es la pared encima; 1, nada en {cfg.ray_length:.0f} px"
        y = draw_text(surface, hint, 16, theme.INK_SOFT, x, y + 2)
    else:
        y = _ending_banner(surface, hud, x, y)

    draw_keys(surface, REWARD_KEYS, x, cfg.window_height - PAD)
    return y


def draw_rate_strip(
    surface: pygame.Surface,
    x: float,
    y: float,
    width: float,
    height: float,
    rates: np.ndarray,
    top: float,
) -> None:
    """La tira: un área azul, alta si venía cobrando rápido y en cero si no cobraba nada.

    rates: monedas por segundo, la más vieja a la izquierda y la de ahora a la derecha.
    top: el valor que llena el alto (más alto que eso se dibuja hasta el techo).
    """
    k = SUPERSAMPLE
    big = pygame.Surface((round(width * k), round(height * k)))
    # El fondo es el mismo azul, mucho más claro (como la barra de velocidad del Proyecto 1):
    # muestra todo lo que se podría estar cobrando.
    big.fill(theme.METER_TRACK)
    w, h = big.get_size()
    fraction = np.clip(np.asarray(rates, dtype=float) / top, 0.0, 1.0)
    if len(fraction) >= 2 and fraction.any():
        xs = np.linspace(0, w - 1, len(fraction))
        ys = h - fraction * h
        points = [(0, h), *zip(xs, ys, strict=True), (w - 1, h)]
        pygame.draw.polygon(big, theme.LEADER, points)
    surface.blit(pygame.transform.smoothscale(big, (round(width), round(height))), (x, y))


def _gauge(
    surface, x: float, y: float, width: float, label: str, value: float, limit: float, ink
) -> float:
    """Un reloj con su barra: "4.2 s", y al lado, más chico, "de 5". Devuelve dónde termina."""
    y = draw_text(surface, label, 16, theme.INK_SOFT, x, y)
    number = theme.font(26).render(f"{value:.1f} s", True, theme.INK, theme.PANEL)
    surface.blit(number, (x, y))
    of = theme.font(16).render(f"de {limit:g}", True, theme.INK_SOFT, theme.PANEL)
    baseline = y + theme.font(26).get_ascent()  # el "de 5" se apoya en la misma línea
    surface.blit(of, (x + number.get_width() + 6, baseline - theme.font(16).get_ascent()))
    y += number.get_height() + 6
    pygame.draw.rect(surface, theme.RULE, (x, y, width, METER_HEIGHT), border_radius=3)
    filled = round(width * min(max(value / limit, 0.0), 1.0))
    if filled >= METER_HEIGHT:
        pygame.draw.rect(surface, ink, (x, y, filled, METER_HEIGHT), border_radius=3)
    return y + METER_HEIGHT


def _ending_banner(surface, hud: RewardHud, x: float, y: float) -> float:
    """El cartel de final, con una rayita de color a la izquierda. Devuelve dónde termina."""
    title, stripe = ENDINGS[hud.ending]
    coins = format_coins(hud.coins)
    detail = (
        f"Juntaste {coins} monedas sin chocar."
        if hud.ending == "time"
        else f"Juntaste {coins} monedas."
    )
    top = y
    y = draw_text(surface, title, 16, theme.INK, x + 14, y)
    y = draw_text(surface, detail, 16, theme.INK_SOFT, x + 14, y + 2)
    y = draw_text(surface, "Apretá R para otro intento.", 16, theme.INK_SOFT, x + 14, y + 2)
    pygame.draw.rect(surface, stripe, (x, top + 2, BANNER_STRIPE, y - top - 2), border_radius=2)
    return y
