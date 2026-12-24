"""El dibujo de la ventana de práctica: los autos practicando y, en el panel, cómo viene PPO.

La pista es la del Proyecto 1, con todos los autos de la planilla practicando a la vez (el que va
primero en azul, con sus rayos). El panel, de arriba abajo:
- el cartel: **Practicando** (con una barrita que se llena hasta que le toca estudiar) o
  **Estudiando** (los autos se quedan quietos mientras PPO repasa lo que practicó);
- cuánto lleva practicado (horas de manejo de todos los autos sumados), el mejor examen sin
  duda y cuánto duda todavía al volante y al pedal;
- el gráfico: vueltas por intento contra horas de manejo, practicando con duda (gris) y en el
  examen sin duda (azul);
- **el comentarista** del que va primero: lo que espera cobrar en los próximos segundos, con la
  tira de los últimos 3 s. Sube en la recta y baja antes de cada curva.

Como el resto del dibujo, este archivo solo mira y pinta: PPO entrena igual sin él.
"""

import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pygame

from autos import theme
from autos.config import Config
from autos.render import PAD, draw_keys, draw_text, format_lap_time, keys_top, thick_line
from autos.render_evolution import CHART_DETAIL, END_DOT, END_RING, LEGEND_KEY, LINE_WIDTH
from autos.render_race import RaceRenderer
from autos.track import Track
from rl.evaluation import Exam
from rl.lang import count, tr
from rl.render_reward import draw_rate_strip

PRACTICING, STUDYING, PAUSED, TURBO = "practicing", "studying", "paused", "turbo"

CHART_HEIGHT = 150  # el gráfico entero: leyenda, curvas y números de abajo
METER_HEIGHT = 6  # la barrita de la ronda
STRIP_HEIGHT = 56  # la tira del comentarista
MAX_GRIDLINES = 4
EXAM_DOT = 3.0  # radio de los puntos de cada examen
VEIL_ALPHA = 170  # qué tan tapada queda la pista en turbo

KEYS = [
    (["Espacio"], "pausa"),
    (["T"], "turbo: practicar sin dibujar"),
    (["V", "C"], "rayos y checkpoints"),
    (["Esc"], "terminar y guardar"),
]

TITLES = {
    PRACTICING: "Practicando",
    STUDYING: "Estudiando",
    PAUSED: "En pausa",
    TURBO: "Practicando rápido",
}


@dataclass
class PracticeHud:
    """Lo que muestra el panel de la ventana de práctica."""

    state: str  # PRACTICING, STUDYING, PAUSED o TURBO
    round_number: int  # la ronda que se ve: la que practica o la que estudia
    total_rounds: int
    round_fraction: float  # cuánto de la práctica de esta ronda ya pasó, de 0 a 1
    n_cars: int
    n_epochs: int  # cuántas veces repasa cada práctica (para el cartel de estudiar)
    round_steps: int  # cuántos pasos practica cada ronda, sumando los autos
    driving_seconds: float
    attempts: int
    doubt: tuple[float, float]  # la duda de volante y pedal
    rounds: list  # las rondas terminadas (rl.training.Round), para el gráfico
    best_exam: Exam | None  # el mejor examen sin duda hasta ahora
    leader: int
    sensors: np.ndarray  # (R,) lo que ven los rayos del primero
    leader_coins: float  # lo que lleva cobrado el primero en este intento
    expected: float  # lo que espera cobrar el primero, según el comentarista
    expected_history: np.ndarray = field(default_factory=lambda: np.zeros(0))  # últimos 3 s
    expected_top: float = 1.0  # la escala fija de la tira (ver train_ppo.expected_top)


class PracticeRenderer(RaceRenderer):
    """Dibuja un cuadro: la pista con los autos practicando y el panel de PPO."""

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config):
        super().__init__(surface, track, cfg)
        self.chart = PracticeChart(cfg.panel_width - 2 * PAD, CHART_HEIGHT)
        veil = pygame.Surface((cfg.window_width - cfg.panel_width, cfg.window_height))
        veil.fill(theme.PANEL)
        veil.set_alpha(VEIL_ALPHA)
        self.veil = veil

    def draw(
        self, cars, hud: PracticeHud, show_checkpoints: bool = True, show_sensors: bool = True
    ) -> None:
        self.draw_scene(cars, hud.leader, hud.sensors, show_checkpoints, show_sensors)
        if hud.state == TURBO:
            self._draw_turbo(hud)
        draw_practice_panel(self.surface, hud, self.cfg, self.chart)

    def _draw_turbo(self, hud: PracticeHud) -> None:
        """En turbo la pista queda tapada: se practica sin dibujar cada paso."""
        width = self.cfg.window_width - self.cfg.panel_width
        self.surface.blit(self.veil, (0, 0))
        center = width / 2, self.cfg.window_height / 2
        for text, size, ink, dy in (
            (tr("Practicando sin dibujar"), 28, theme.INK, -18),
            (
                tr("Ronda {n} de {total}", n=hud.round_number, total=hud.total_rounds),
                16,
                theme.INK_SOFT,
                18,
            ),
        ):
            image = theme.font(size).render(text, True, ink)
            self.surface.blit(image, image.get_rect(center=(center[0], center[1] + dy)))


# --- El gráfico ----------------------------------------------------------------------------


class PracticeChart:
    """Vueltas por intento contra horas de manejo: practicando (gris) y el examen (azul).

    Cambia solo cuando termina una ronda, así que se dibuja una vez por ronda.
    """

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        small = theme.font(14)
        self.text_height = small.get_height()
        self.plot_left = small.size("10")[0] + 8
        self.plot_right = width - (2 * (END_DOT + END_RING) + 4 + small.size("10.0")[0])
        self.plot_top = self.text_height + 14
        self.plot_bottom = height - self.text_height - 8
        self._for: tuple | None = None
        self._image: pygame.Surface | None = None

    def draw(self, surface: pygame.Surface, x: float, y: float, rounds: list) -> float:
        """Dibuja el gráfico con la esquina de arriba en (x, y). Devuelve dónde termina."""
        key = (len(rounds), rounds[-1].exam if rounds else None)
        if key != self._for:
            self._image = self._draw(rounds)
            self._for = key
        surface.blit(self._image, (x, y))
        return y + self.height

    def _series(self, rounds: list) -> tuple[np.ndarray, np.ndarray]:
        """(horas, vueltas) practicando y en los exámenes."""
        practice = [(r.driving_seconds / 3600, r.mean_laps) for r in rounds]
        practice = np.array([p for p in practice if math.isfinite(p[1])]).reshape(-1, 2)
        exams = [(r.driving_seconds / 3600, r.exam.laps) for r in rounds if r.exam is not None]
        return practice, np.array(exams).reshape(-1, 2)

    def _draw(self, rounds: list) -> pygame.Surface:
        small = theme.font(14)
        image = pygame.Surface((self.width, self.height))
        image.fill(theme.PANEL)
        practice, exams = self._series(rounds)

        # Leyenda: la del examen con su punto, la de la práctica con su raya.
        x, middle = 0, self.text_height / 2
        for color, word, dot in ((theme.LEADER, tr("examen sin duda"), True),
                                 (theme.AVERAGE, tr("practicando"), False)):  # fmt: skip
            thick_line(image, color, (x, middle), (x + LEGEND_KEY, middle), LINE_WIDTH)
            if dot:
                pygame.draw.circle(image, color, (x + LEGEND_KEY / 2, middle), EXAM_DOT)
            x += LEGEND_KEY + 6
            label = small.render(word, True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, (x, 0))
            x += label.get_width() + 16

        # Grilla: una línea por vuelta (o cada 2...), con su número.
        values = np.concatenate([practice[:, 1], exams[:, 1]])
        top_value = max([1.0, *values.tolist()])
        step = max(1, math.ceil(math.ceil(top_value) / MAX_GRIDLINES))
        top = math.ceil(top_value / step) * step
        for laps in np.arange(0, top + step / 2, step):
            gy = round(self.plot_bottom - laps / top * (self.plot_bottom - self.plot_top))
            pygame.draw.line(image, theme.RULE, (self.plot_left, gy), (self.plot_right, gy))
            label = small.render(f"{laps:.0f}", True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, label.get_rect(midright=(self.plot_left - 6, gy)))

        # Abajo: de 0 a las horas de manejo de ahora.
        bottom = self.height - self.text_height
        mid = (self.plot_left + self.plot_right) / 2
        word = small.render(tr("horas de manejo"), True, theme.INK_SOFT, theme.PANEL)
        image.blit(word, word.get_rect(midtop=(mid, bottom)))
        if len(practice) + len(exams) == 0:
            note = small.render(tr("Aparece al terminar la primera ronda"), True, theme.INK_SOFT)
            image.blit(note, note.get_rect(center=(mid, (self.plot_top + self.plot_bottom) / 2)))
            return image
        hours = rounds[-1].driving_seconds / 3600
        image.blit(small.render("0", True, theme.INK_SOFT, theme.PANEL), (self.plot_left, bottom))
        end = small.render(f"{hours:.1f}", True, theme.INK_SOFT, theme.PANEL)
        image.blit(end, end.get_rect(topright=(self.plot_right, bottom)))

        def to_pixels(series: np.ndarray) -> np.ndarray:
            span = self.plot_right - self.plot_left
            x = self.plot_left + series[:, 0] / max(hours, 1e-9) * span
            y = self.plot_bottom - series[:, 1] / top * (self.plot_bottom - self.plot_top)
            return np.stack([x, y], axis=1)

        layers = []
        if len(practice):
            layers.append((to_pixels(practice), theme.AVERAGE, False))
        if len(exams):
            layers.append((to_pixels(exams), theme.LEADER, True))
        image.blit(self._curves(layers), (0, 0))

        # El valor al final de la curva del examen (la de la práctica la dice la leyenda).
        if len(exams):
            ex, ey = layers[-1][0][-1]
            label = small.render(f"{exams[-1, 1]:.1f}", True, theme.INK, theme.PANEL)
            image.blit(
                label, label.get_rect(midleft=(round(ex + END_DOT + END_RING + 4), round(ey)))
            )
        return image

    def _curves(self, layers: list) -> pygame.Surface:
        """Las curvas con bordes suaves; el examen, con un punto en cada examen."""
        k = CHART_DETAIL
        big = pygame.Surface((self.width * k, self.height * k), pygame.SRCALPHA)
        big.fill((*theme.PANEL, 0))
        for points, color, dots in layers:
            scaled = points * k
            for start, end in pairwise(scaled):
                thick_line(big, color, start, end, LINE_WIDTH * k)
            for point in scaled[1:-1]:
                pygame.draw.circle(big, color, point, (EXAM_DOT if dots else LINE_WIDTH / 2) * k)
            pygame.draw.circle(big, theme.PANEL, scaled[-1], (END_DOT + END_RING) * k)
            pygame.draw.circle(big, color, scaled[-1], END_DOT * k)
            if dots and len(scaled) > 0:
                pygame.draw.circle(big, color, scaled[0], EXAM_DOT * k)
        return pygame.transform.smoothscale(big, (self.width, self.height))


# --- El panel ------------------------------------------------------------------------------


def draw_practice_panel(
    surface: pygame.Surface, hud: PracticeHud, cfg: Config, chart: PracticeChart
) -> float:
    """El panel de la derecha. Devuelve dónde termina lo de arriba (no pisa las teclas)."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD
    half = inner_width // 2

    # El cartel: qué está haciendo PPO ahora.
    y = PAD
    y = draw_text(surface, tr(TITLES[hud.state]), 28, theme.INK, x, y)
    y = draw_text(surface, subtitle(hud), 16, theme.INK_SOFT, x, y + 2)
    y += 8
    _round_meter(surface, x, y, inner_width, hud)
    y += METER_HEIGHT + 14

    # Cuánto practicó, el mejor examen y la duda.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    draw_text(surface, tr("Práctica"), 16, theme.INK_SOFT, x, y)
    label_end = draw_text(surface, tr("Mejor examen"), 16, theme.INK_SOFT, x + half, y)
    hours = f"{hud.driving_seconds / 3600:.1f} h"
    bottom = draw_text(surface, hours, 26, theme.INK, x, label_end)
    exam = hud.best_exam
    best = tr("todavía no") if exam is None else tr("{n} vueltas", n=f"{exam.laps:.1f}")
    bottom = max(
        bottom,
        draw_text(surface, best, 26, theme.INK if exam else theme.INK_SOFT, x + half, label_end),
    )
    attempts = tr("{n} intentos", n=count(hud.attempts))
    draw_text(surface, attempts, 14, theme.INK_SOFT, x, bottom)
    if exam is not None and math.isfinite(exam.best_lap):
        lap = tr("mejor vuelta {t}", t=format_lap_time(exam.best_lap))
        draw_text(surface, lap, 14, theme.INK_SOFT, x + half, bottom)
    steer, pedal = hud.doubt
    doubt = tr("Duda: volante {steer:.2f}, pedal {pedal:.2f}", steer=steer, pedal=pedal)
    y = draw_text(surface, doubt, 14, theme.INK_SOFT, x, bottom + 18)

    # El gráfico.
    y += 12
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    y = draw_text(surface, tr("Vueltas por intento de 45 s"), 16, theme.INK_SOFT, x, y)
    y = chart.draw(surface, x, y + 8, hud.rounds) + 12

    # El comentarista del que va primero.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    who = tr("El comentarista, sobre el que va primero")
    y = draw_text(surface, who, 16, theme.INK_SOFT, x, y)
    y = _commentator(surface, x, y + 2, inner_width, hud)

    draw_keys(surface, KEYS, x, cfg.window_height - PAD)
    return y


def _round_meter(surface, x: float, y: float, width: float, hud: PracticeHud) -> None:
    """La barrita de la ronda: se llena practicando; estudiando queda llena y gris."""
    pygame.draw.rect(surface, theme.RULE, (x, y, width, METER_HEIGHT), border_radius=3)
    fraction = 1.0 if hud.state == STUDYING else min(max(hud.round_fraction, 0.0), 1.0)
    ink = theme.AVERAGE if hud.state == STUDYING else theme.LEADER
    filled = round(width * fraction)
    if filled >= METER_HEIGHT:
        pygame.draw.rect(surface, ink, (x, y, filled, METER_HEIGHT), border_radius=3)


def _commentator(surface, x: float, y: float, width: float, hud: PracticeHud) -> float:
    """Lo que espera cobrar (grande), lo que lleva cobrado y la tira de los últimos 3 s."""
    half = width // 2
    draw_text(surface, tr("Espera cobrar"), 14, theme.INK_SOFT, x, y)
    label_end = draw_text(surface, tr("Lleva en el intento"), 14, theme.INK_SOFT, x + half, y)
    big = theme.font(44).render(f"{hud.expected:.0f}", True, theme.INK, theme.PANEL)
    surface.blit(big, (x, label_end))
    baseline = label_end + theme.font(44).get_ascent()
    unit = theme.font(16).render(tr("monedas"), True, theme.INK_SOFT, theme.PANEL)
    surface.blit(unit, (x + big.get_width() + 6, baseline - theme.font(16).get_ascent()))
    coins = theme.font(26).render(count(round(hud.leader_coins)), True, theme.INK, theme.PANEL)
    surface.blit(coins, (x + half, baseline - theme.font(26).get_ascent()))
    y = label_end + big.get_height() + 2

    draw_rate_strip(surface, x, y, width, STRIP_HEIGHT, hud.expected_history, hud.expected_top)
    y += STRIP_HEIGHT + 4
    draw_text(surface, tr("últimos 3 s"), 14, theme.INK_SOFT, x, y)
    scale = tr("escala de 0 a {top:.0f}", top=hud.expected_top)
    note = theme.font(14).render(scale, True, theme.INK_SOFT, theme.PANEL)
    surface.blit(note, (x + width - note.get_width(), y))
    return y + note.get_height()


def subtitle(hud: PracticeHud) -> str:
    """La línea de abajo del cartel: qué ronda practica o qué repasa al estudiar."""
    if hud.state == STUDYING:
        return tr("Repasa {n} veces {steps} pasos", n=hud.n_epochs, steps=count(hud.round_steps))
    return tr(
        "Ronda {n} de {total}, con {cars} autos",
        n=count(hud.round_number),
        total=count(hud.total_rounds),
        cars=hud.n_cars,
    )


def practice_keys_top(cfg: Config) -> float:
    """Dónde empieza la lista de teclas del panel de práctica."""
    return keys_top(KEYS, cfg.window_height - PAD)
