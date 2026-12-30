"""El dibujo del cara a cara: los dos autos en la pista y, en el panel, la hoja de tiempos.

En la pista, el circuito de día del P1 con los dos rivales: cada uno en su color (azul la
evolución, naranja PPO), con borde claro y un cartelito con su nombre (el de la evolución arriba
del auto y el de PPO abajo, o al revés, así no se tapan cuando van pegados). Con la V, los rayos de los dos.
Al terminar, una tarjeta en el medio con el resultado.

El panel, de arriba abajo:
- el título, la pista y de dónde salen los rivales;
- **las posiciones**, como la torre de la Fórmula 1: quién va primero, sus vueltas, y cuántos
  segundos atrás viene el otro;
- **vuelta por vuelta**: el tiempo de cada vuelta de cada uno; la más rápida de cada vuelta en
  tinta oscura con un punto del color del que la ganó;
- **el comentarista de PPO**: lo que espera cobrar ahora (grande) y la vuelta entera del
  comentarista (ver `CommentatorChart`).

Como el resto del dibujo, solo mira el `Duel` y lo pinta: el cara a cara corre igual sin esto.
"""

import math
from itertools import pairwise

import numpy as np
import pygame

from autos import theme
from autos.config import Config
from autos.render import (
    PAD,
    RAY_WIDTH,
    CarSprites,
    build_gates_layer,
    build_track_surface,
    dot_sprite,
    draw_keys,
    draw_text,
    format_lap_time,
    kerb_sides,
    keys_top,
    thick_line,
)
from autos.render_evolution import CHART_DETAIL, END_DOT, END_RING, LEGEND_KEY, LINE_WIDTH
from autos.sensors import ray_angles
from autos.track import Track
from rl.duel import CommentatorLap, Duel, Rival, Verdict
from rl.evaluation import Exam
from rl.lang import sentence, tr
from rl.theme import CURVE_BAND, METHOD_COLORS, PPO, RAY_COLORS

# --- Medidas ---------------------------------------------------------------------------------
TAG_OFFSET = 24  # el cartelito va 24 px arriba (evolución) o abajo (PPO) del centro del auto
TAG_SWAP = 20  # si la evolución va más de 20 px por debajo de PPO, los cartelitos cambian de lado
TAG_SIZE = 14  # letra del cartelito
TAG_PAD = (7, 3)  # margen interno del cartelito (horizontal, vertical)
TAG_STRIPE = 3  # la rayita del color del auto, a la izquierda del nombre
TAG_ALPHA = 235  # el cartelito deja ver apenas la pista de abajo
CRASH_RING = 16  # radio del anillo rojo donde chocó (como en el examen del P1)
CARD_WIDTH = 440  # la tarjeta del resultado, en el medio de la pista
CARD_PAD = 22
CARD_STRIPE = 6
TOWER_ROW = 44  # alto de cada renglón de las posiciones
LAP_ROW = 18  # alto de cada renglón de vuelta por vuelta
MAX_LAP_ROWS = 5  # se ven las últimas 5 vueltas (y la mejor de cada uno)
LAP_COLUMN = 0.64  # dónde termina la columna de la evolución, como parte del ancho
WINNER_DOT = 3.0  # el punto del color del que ganó cada vuelta
CHART_HEIGHT = 120  # el gráfico del comentarista entero: leyenda, curvas y largada
# La escala del gráfico va del 65% de lo máximo a lo máximo: a fondo espera ~90% y en la curva
# que lo preocupa baja unos puntos; con la escala desde 0, ese pozo no se vería.
PROFILE_FLOOR = 0.65
GRID_STEP = 10  # las líneas de la grilla caen en múltiplos de 10 monedas

KEYS = [
    (["P"], "otra pista"),
    (["R"], "largar de nuevo"),
    (["Espacio"], "pausa"),
    (["V", "C"], "rayos y checkpoints"),
    (["Esc"], "salir"),
]

# Cómo se nombra a cada uno en una frase, y el pronombre que le toca ("la sacó", "lo sacó").
SPOKEN = {"evolucion": ("la evolución", "la"), "ppo": ("PPO", "lo")}


def format_split(seconds: float) -> str:
    """El tiempo de una vuelta con centésimas: 8.6166 -> "8.62"; 62.351 -> "1:02.35".

    Las vueltas de los dos se separan por centésimas (8.62 contra 8.68): con décimas, como el
    reloj del P1, parecerían iguales.
    """
    if seconds < 60:
        return f"{seconds:.2f}"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:05.2f}"


def spoken(rival: Rival) -> str:
    return tr(SPOKEN.get(rival.key, (rival.name, "lo"))[0])


def verdict_lines(verdict: Verdict, rivals: tuple[Rival, Rival]) -> tuple[str, str]:
    """El resultado en dos renglones: quién ganó y por cuánto (o qué le pasó al otro)."""
    if verdict.winner is None:
        return tr("Empate"), tr("Los dos llegaron al mismo punto")
    winner, loser = rivals[verdict.winner], rivals[1 - verdict.winner]
    won, lost = verdict.exams[verdict.winner], verdict.exams[1 - verdict.winner]
    return sentence(tr("Ganó {who}", who=spoken(winner))), sentence(
        _verdict_detail(winner, loser, won, lost, verdict.interval)
    )


def _verdict_detail(winner: Rival, loser: Rival, won: Exam, lost: Exam, interval) -> str:
    if won.ending != "time" and lost.ending != "time":  # quedaron afuera los dos
        crashed = won.ending == lost.ending == "crash"
        both = tr("Los dos chocaron") if crashed else tr("Los dos quedaron afuera")
        if won.laps > lost.laps:
            return tr("{both} y {who} llegó más lejos", both=both, who=spoken(winner))
        return tr("{both} y {who} hizo la mejor vuelta", both=both, who=spoken(winner))
    if lost.ending == "crash":
        return tr("{who} chocó a los {t:.1f} s", who=spoken(loser), t=lost.seconds)
    if lost.ending == "stall":
        phrase = f"A {{who}} {pronoun(loser)} sacó el comisario a los {{t:.1f}} s"
        return tr(phrase, who=spoken(loser), t=lost.seconds)
    score = tr("{a:.2f} contra {b:.2f} vueltas", a=won.laps, b=lost.laps)
    if won.ending == "crash":  # llegó más lejos y después chocó: que no suene a que terminó
        return tr("{score}, aunque chocó a los {t:.1f} s", score=score, t=won.seconds)
    if won.ending == "stall":
        phrase = f"{{score}}, aunque {pronoun(winner)} sacó el comisario a los {{t:.1f}} s"
        return tr(phrase, score=score, t=won.seconds)
    if interval is not None:
        return tr("{score}, {t:.2f} s adelante", score=score, t=interval)
    return score


def pronoun(rival: Rival) -> str:
    """ "la sacó" (la evolución) o "lo sacó" (PPO). En inglés no cambia nada."""
    return SPOKEN.get(rival.key, (rival.name, "lo"))[1]


def track_words(rivals: tuple[Rival, Rival], track_name: str) -> str:
    """Qué es esta pista para los rivales: "donde aprendieron", "pista nueva" o, si aprendieron
    en pistas distintas, para quién es nueva."""
    new = [rival for rival in rivals if rival.cfg.track_name != track_name]
    if not new:
        return tr("donde aprendieron")
    if len(new) == len(rivals):
        return tr("pista nueva")
    return tr("pista nueva para {who}", who=spoken(new[0]))


# --- La pista --------------------------------------------------------------------------------


class DuelRenderer:
    """Dibuja un cuadro del cara a cara: la pista con los dos autos y el panel."""

    def __init__(
        self,
        surface: pygame.Surface,
        track: Track,
        cfg: Config,
        keys: list[tuple[list[str], str]] = KEYS,
    ):
        """`keys`: las teclas que lista el panel."""
        pygame.font.init()
        self.surface = surface
        self.track = track
        self.cfg = cfg
        self.keys = keys
        self.background = build_track_surface(track, cfg)
        self.gates_layer = build_gates_layer(track, cfg)
        self.racing = {k: CarSprites(cfg, c) for k, c in METHOD_COLORS.items()}
        self.out = {
            k: CarSprites(cfg, c, alpha=theme.GHOST_ALPHA) for k, c in METHOD_COLORS.items()
        }
        self.hit = {k: dot_sprite(c, ring=theme.PAINT) for k, c in METHOD_COLORS.items()}
        self.free = {k: dot_sprite(None, ring=c) for k, c in RAY_COLORS.items()}
        self.crash_ring = dot_sprite(None, ring=theme.ALERT, radius=CRASH_RING, ring_width=2.0)
        self.chart = CommentatorChart(cfg.panel_width - 2 * PAD, CHART_HEIGHT)
        self._tags: dict[str, pygame.Surface] = {}

    def draw(
        self,
        duel: Duel,
        note: str,
        show_checkpoints: bool = False,
        show_sensors: bool = False,
    ) -> None:
        self.draw_track(duel, show_checkpoints, show_sensors)
        for rect, image in self._placed_tags(duel):
            self.surface.blit(image, rect)
        if duel.done:
            self._result_card(duel)
        draw_duel_panel(self.surface, duel, self.cfg, note, self.chart, self.keys)

    def draw_track(
        self, duel: Duel, show_checkpoints: bool = False, show_sensors: bool = False
    ) -> None:
        """Solo la pista con los dos autos, sin nada escrito. Es lo que usa la demo web: ahí los
        nombres, el resultado y los tiempos los escribe la página."""
        surface, race = self.surface, duel.race
        surface.blit(self.background, (0, 0))
        if show_checkpoints:
            surface.blit(self.gates_layer, (0, 0))
        back_to_front = duel.standing().order[::-1]  # el que va primero queda arriba
        if show_sensors:
            for i in back_to_front:
                if race.cars.alive[i]:
                    self._rays(duel, i)
        for i in back_to_front:
            key = duel.rivals[i].key
            sprites = self.racing[key] if race.cars.alive[i] else self.out[key]
            center = (round(race.cars.x[i]), round(race.cars.y[i]))
            sprite = sprites.facing(race.cars.heading[i])
            surface.blit(sprite, sprite.get_rect(center=center))
            if race.crashed[i]:  # un anillo rojo alrededor del auto: acá chocó
                surface.blit(self.crash_ring, self.crash_ring.get_rect(center=center))

    def tag_rects(self, duel: Duel) -> list[pygame.Rect]:
        """Dónde va el cartelito de cada uno (para los tests)."""
        return [rect for rect, _ in self._placed_tags(duel)]

    def _placed_tags(self, duel: Duel) -> list[tuple[pygame.Rect, pygame.Surface]]:
        """El de la evolución arriba de su auto y el de PPO abajo, adentro del área de pista.

        Si en la pantalla la evolución va por debajo de PPO, al revés: si no, los dos cartelitos
        caen entre los dos autos y se tapan.
        """
        cars = duel.race.cars
        area = pygame.Rect(
            0, 0, self.cfg.window_width - self.cfg.panel_width, self.cfg.window_height
        )
        swapped = cars.y[0] - cars.y[1] > TAG_SWAP
        placed = []
        for i, rival in enumerate(duel.rivals):
            image = self._tag(rival)
            dy = -TAG_OFFSET if (i == 0) != swapped else TAG_OFFSET
            rect = image.get_rect(center=(round(cars.x[i]), round(cars.y[i] + dy)))
            placed.append((rect.clamp(area), image))
        return placed

    def _tag(self, rival: Rival) -> pygame.Surface:
        """El cartelito con el nombre: fondo del panel, rayita de su color y el nombre en tinta."""
        if rival.name not in self._tags:
            text = theme.font(TAG_SIZE).render(rival.name, True, theme.INK)
            pad_x, pad_y = TAG_PAD
            size = (TAG_STRIPE + 2 * pad_x + text.get_width(), text.get_height() + 2 * pad_y)
            tag = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.rect(tag, (*theme.PANEL, TAG_ALPHA), tag.get_rect(), border_radius=4)
            stripe = pygame.Rect(0, 0, TAG_STRIPE, size[1])
            pygame.draw.rect(
                tag,
                METHOD_COLORS.get(rival.key, theme.INK),
                stripe,
                border_top_left_radius=4,
                border_bottom_left_radius=4,
            )
            tag.blit(text, (TAG_STRIPE + pad_x, pad_y))
            self._tags[rival.name] = tag
        return self._tags[rival.name]

    def _rays(self, duel: Duel, i: int) -> None:
        """Los rayos del auto i, en un tono claro de su color, con la marca en la punta."""
        race, cfg, key = duel.race, self.cfg, duel.rivals[i].key
        cars, readings = race.cars, race.readings[i]
        origin = (cars.x[i], cars.y[i])
        angle = cars.heading[i] + ray_angles(cfg)
        length = readings * cfg.ray_length
        ends = np.stack([cars.x[i] + np.cos(angle) * length, cars.y[i] + np.sin(angle) * length], 1)
        for end in ends:
            thick_line(self.surface, RAY_COLORS[key], origin, end, RAY_WIDTH)
        for end, reading in zip(ends, readings, strict=True):
            marker = self.free[key] if reading >= 1 else self.hit[key]
            self.surface.blit(marker, marker.get_rect(center=(round(end[0]), round(end[1]))))

    def _result_card(self, duel: Duel) -> None:
        """La tarjeta del final, en el medio de la pista: quién ganó y por cuánto."""
        verdict = duel.verdict()
        title, detail = verdict_lines(verdict, duel.rivals)
        hint = tr("R para largar de nuevo, P para otra pista")
        lines = [(title, 28, theme.INK), (detail, 16, theme.INK_SOFT), (hint, 14, theme.INK_SOFT)]
        images = [theme.font(size).render(text, True, ink) for text, size, ink in lines]
        height = 2 * CARD_PAD + sum(im.get_height() for im in images) + 6 + 10
        card = pygame.Surface((CARD_WIDTH, height), pygame.SRCALPHA)
        pygame.draw.rect(card, (*theme.PANEL, 245), card.get_rect(), border_radius=10)
        winner = verdict.winner
        stripe = theme.AVERAGE if winner is None else METHOD_COLORS[duel.rivals[winner].key]
        pygame.draw.rect(
            card,
            stripe,
            (0, 0, CARD_STRIPE, height),
            border_top_left_radius=10,
            border_bottom_left_radius=10,
        )
        y = CARD_PAD
        for image, gap in zip(images, (6, 10, 0), strict=True):
            card.blit(image, (CARD_STRIPE + CARD_PAD, y))
            y += image.get_height() + gap
        middle = ((self.cfg.window_width - self.cfg.panel_width) / 2, self.cfg.window_height / 2)
        self.surface.blit(card, card.get_rect(center=middle))


# --- El panel --------------------------------------------------------------------------------


def draw_duel_panel(
    surface: pygame.Surface,
    duel: Duel,
    cfg: Config,
    note: str,
    chart: "CommentatorChart | None" = None,
    keys: list[tuple[list[str], str]] = KEYS,
) -> float:
    """El panel de la derecha. Devuelve dónde termina lo de arriba (no pisa las teclas)."""
    chart = chart or CommentatorChart(cfg.panel_width - 2 * PAD, CHART_HEIGHT)
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    width = cfg.panel_width - 2 * PAD

    y = PAD
    y = draw_text(surface, tr("Cara a cara"), 28, theme.INK, x, y)
    where = track_words(duel.rivals, duel.track_name)
    circuit = tr("Circuito {track}, {where}", track=duel.track_name.capitalize(), where=where)
    y = draw_text(surface, circuit, 16, theme.INK_SOFT, x, y + 2)
    y = draw_text(surface, note, 14, theme.INK_SOFT, x, y + 2)

    # Las posiciones y el reloj.
    y = _rule(surface, x, y + 12, width)
    draw_text(surface, tr("Posiciones"), 16, theme.INK_SOFT, x, y)
    now, total = format_lap_time(duel.race.time), format_lap_time(cfg.race_seconds)
    clock = tr("{t} de {total}", t=now, total=total)
    if duel.paused:
        clock = tr("En pausa, {clock}", clock=clock)
    y = _right_text(surface, clock, 16, theme.INK_SOFT, x + width, y) + 8
    y = _tower(surface, duel, x, y, width)

    # Vuelta por vuelta.
    y = _rule(surface, x, y + 4, width)
    y = _lap_table(surface, duel, x, y, width)

    # El comentarista.
    y = _rule(surface, x, y + 10, width)
    y = _commentator(surface, duel, x, y, width, chart)

    draw_keys(surface, keys, x, cfg.window_height - PAD)
    return y


def duel_keys_top(cfg: Config, keys: list[tuple[list[str], str]] = KEYS) -> float:
    """Dónde empieza la lista de teclas del panel del cara a cara."""
    return keys_top(keys, cfg.window_height - PAD)


def _rule(surface, x: float, y: float, width: float) -> float:
    """Una rayita fina que separa bloques. Devuelve dónde sigue lo de abajo."""
    pygame.draw.line(surface, theme.RULE, (x, round(y)), (x + width, round(y)))
    return y + 12


def _right_text(surface, text: str, size: int, color, right: float, y: float) -> float:
    """Un texto pegado a la derecha en `right`. Devuelve dónde termina abajo."""
    image = theme.font(size).render(text, True, color, theme.PANEL)
    surface.blit(image, (round(right - image.get_width()), round(y)))
    return y + image.get_height()


def _out_word(duel: Duel, i: int) -> str | None:
    """Si el auto i ya no corre, qué le pasó y cuándo (None si sigue o terminó entero)."""
    race = duel.race
    if race.crashed[i]:
        return tr("chocó a los {t:.1f} s", t=duel.ended_at[i])
    if race.stalled[i]:
        return tr("comisario a los {t:.1f} s", t=duel.ended_at[i])
    return None


def _tower(surface, duel: Duel, x: float, y: float, width: float) -> float:
    """Las posiciones: el primero con sus vueltas y el segundo con cuánto viene atrás."""
    standing = duel.standing()
    exams = duel.exams()
    for place, i in enumerate(standing.order, start=1):
        rival = duel.rivals[i]
        top = y
        number = theme.font(26).render(str(place), True, theme.INK, theme.PANEL)
        surface.blit(number, (x, top))
        bar = pygame.Rect(round(x + 22), round(top + 3), 4, TOWER_ROW - 14)
        pygame.draw.rect(surface, METHOD_COLORS.get(rival.key, theme.INK), bar, border_radius=2)
        name_end = draw_text(surface, rival.name, 20, theme.INK, x + 36, top)
        out = _out_word(duel, i)
        draw_text(surface, out or rival.detail, 14, theme.INK_SOFT, x + 36, name_end + 1)

        laps = f"{exams[i].laps:.2f}"
        if place == 1:
            big, ink, caption = laps, theme.INK, tr("vueltas")
        elif standing.even:
            big, ink, caption = tr("parejos"), theme.INK_SOFT, tr("{n} vueltas", n=laps)
        elif standing.interval is None:
            big, ink, caption = tr("afuera"), theme.INK_SOFT, tr("{n} vueltas", n=laps)
        else:
            big, ink = f"+{standing.interval:.2f} s", theme.INK
            caption = tr("{n} vueltas", n=laps)
        value_end = _right_text(surface, big, 22, ink, x + width, top)
        _right_text(surface, caption, 14, theme.INK_SOFT, x + width, value_end)
        y = top + TOWER_ROW
    return y


def _lap_table(surface, duel: Duel, x: float, y: float, width: float) -> float:
    """Vuelta por vuelta: una fila por vuelta terminada y una columna por auto; abajo, la mejor
    de cada uno. Con muchas vueltas se ven las últimas."""
    y = draw_text(surface, tr("Vuelta por vuelta"), 16, theme.INK_SOFT, x, y) + 4
    rights = (x + width * LAP_COLUMN, x + width)
    small = theme.font(14)
    draw_text(surface, tr("Vuelta"), 14, theme.INK_SOFT, x, y)
    for rival, right in zip(duel.rivals, rights, strict=True):  # los nombres de las columnas
        name = small.render(rival.name, True, theme.INK_SOFT, theme.PANEL)
        surface.blit(name, (round(right - name.get_width()), round(y)))
    y += LAP_ROW + 2

    times = duel.lap_times
    total = max(len(t) for t in times)
    first = max(1, total - MAX_LAP_ROWS + 1)
    for lap in range(first, total + 1):
        draw_text(surface, str(lap), 16, theme.INK_SOFT, x, y)
        cells = [(t[lap - 1], True) if lap <= len(t) else (None, False) for t in times]
        _time_row(surface, duel, cells, rights, y)
        y += LAP_ROW

    best = [(min(t), True) if t else (None, False) for t in times]
    draw_text(surface, tr("Mejor"), 16, theme.INK_SOFT, x, y)
    _time_row(surface, duel, best, rights, y)
    return y + LAP_ROW


def _time_row(surface, duel: Duel, cells: list, rights: tuple, y: float) -> None:
    """Los dos tiempos de una fila. Si los dos terminaron la vuelta, el más rápido va en tinta
    oscura con un punto de su color; el otro, en gris."""
    done = [seconds is not None and finished for seconds, finished in cells]
    faster = None
    if all(done) and cells[0][0] != cells[1][0]:
        faster = 0 if cells[0][0] < cells[1][0] else 1
    for i, ((seconds, finished), right) in enumerate(zip(cells, rights, strict=True)):
        if seconds is None:
            continue
        ink = theme.INK if finished and faster in (None, i) else theme.INK_SOFT
        image = theme.font(16).render(format_split(seconds), True, ink, theme.PANEL)
        left = round(right - image.get_width())
        surface.blit(image, (left, round(y)))
        if faster == i:
            color = METHOD_COLORS.get(duel.rivals[i].key, theme.INK)
            middle = (left - 8, y + image.get_height() / 2)
            pygame.draw.circle(surface, color, middle, WINNER_DOT)


def _commentator(surface, duel: Duel, x: float, y: float, width: float, chart) -> float:
    """Lo que espera cobrar el piloto de PPO ahora (grande) y la vuelta del comentarista."""
    whose = tr("El comentarista de {who}", who=duel.rivals[1].name)
    y = draw_text(surface, whose, 16, theme.INK_SOFT, x, y)
    big = theme.font(44).render(f"{duel.expected:.0f}", True, theme.INK, theme.PANEL)
    surface.blit(big, (x, y))
    baseline = y + theme.font(44).get_ascent()
    unit = theme.font(16).render(tr("monedas"), True, theme.INK_SOFT, theme.PANEL)
    surface.blit(unit, (x + big.get_width() + 6, baseline - theme.font(16).get_ascent()))
    # A la derecha, qué quiere decir el número.
    # Si el piloto ya no corre, el número es lo último que dijo (si chocó, lo de justo antes).
    words = (tr("espera cobrar"), tr("desde donde está"))
    if not duel.race.cars.alive[1] and not (duel.done and duel.verdict().exams[1].ending == "time"):
        words = (tr("lo último que dijo"), tr("antes de salir"))
    words_top = baseline - 2 * theme.font(14).get_height()
    below = _right_text(surface, words[0], 14, theme.INK_SOFT, x + width, words_top)
    _right_text(surface, words[1], 14, theme.INK_SOFT, x + width, below)
    y += big.get_height() + 6
    return chart.draw(surface, x, y, duel.commentator, duel.expected_top, duel.track)


# --- La vuelta del comentarista --------------------------------------------------------------


class CommentatorChart:
    """La vuelta entera del comentarista: lo que esperaba cobrar en cada punto de la pista.

    De izquierda a derecha, la vuelta (de la largada a la largada); la altura, lo que esperaba
    ahí. Franjas: las curvas con pianito. Naranja, la vuelta de ahora; gris, la anterior. Si
    baja siempre en el mismo lugar, ahí hay una curva que lo preocupa.

    La escala es fija, de la mitad de lo máximo que puede esperar a lo máximo: así un pozo en la
    línea es un pozo de verdad (y no la escala que se movió). Parado en la largada espera poco y
    la línea arranca abajo.

    Lo que no cambia (franjas, grilla, leyenda) se dibuja una vez por pista; la vuelta anterior,
    una vez por vuelta; la de ahora, en cada cuadro.
    """

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        small = theme.font(14)
        self.text_height = small.get_height()
        self.plot_left = small.size("100")[0] + 6
        self.plot_right = width - END_DOT - END_RING
        self.plot_top = self.text_height + 10
        self.plot_bottom = height - self.text_height - 6
        self._static: tuple | None = None  # (clave, imagen)
        self._previous: tuple | None = None

    def draw(
        self,
        surface: pygame.Surface,
        x: float,
        y: float,
        lap: CommentatorLap,
        top: float,
        track: Track,
    ) -> float:
        """Dibuja el gráfico con la esquina de arriba en (x, y). Devuelve dónde termina."""
        static_key = (id(track), top)
        if self._static is None or self._static[0] != static_key:
            self._static = (static_key, self._draw_static(track, top))
            self._previous = None
        surface.blit(self._static[1], (x, y))
        previous_key = (static_key, lap.lap, id(lap))
        if self._previous is None or self._previous[0] != previous_key:
            self._previous = (previous_key, self._line(lap.previous, top, theme.AVERAGE, None))
        surface.blit(self._previous[1], (x, y))
        surface.blit(self._line(lap.current, top, PPO, lap.point), (x, y))
        return y + self.height

    def _x(self, k: np.ndarray | float, n: int) -> np.ndarray | float:
        return self.plot_left + np.asarray(k) / max(n - 1, 1) * (self.plot_right - self.plot_left)

    def _y(self, value: np.ndarray, top: float) -> np.ndarray:
        floor = top * PROFILE_FLOOR
        share = np.clip((np.asarray(value) - floor) / (top - floor), 0.0, 1.0)
        return self.plot_bottom - share * (self.plot_bottom - self.plot_top)

    def _draw_static(self, track: Track, top: float) -> pygame.Surface:
        small = theme.font(14)
        image = pygame.Surface((self.width, self.height))
        image.fill(theme.PANEL)
        n = track.n_samples

        # Leyenda: la vuelta de ahora, la anterior y las franjas de las curvas.
        x, middle = 0, self.text_height / 2
        for color, word in ((PPO, tr("esta vuelta")), (theme.AVERAGE, tr("la anterior"))):
            thick_line(image, color, (x, middle), (x + LEGEND_KEY, middle), LINE_WIDTH)
            x += LEGEND_KEY + 6
            label = small.render(word, True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, (x, 0))
            x += label.get_width() + 14
        pygame.draw.rect(image, CURVE_BAND, (x, middle - 5, 12, 10), border_radius=2)
        image.blit(small.render(tr("curvas"), True, theme.INK_SOFT, theme.PANEL), (x + 18, 0))

        # Las franjas: dónde hay pianito, de cualquier lado.
        left, right = kerb_sides(track)
        curve = left | right
        height = self.plot_bottom - self.plot_top
        k = 0
        while k < n:
            if curve[k]:
                end = k
                while end + 1 < n and curve[end + 1]:
                    end += 1
                x0, x1 = self._x(k, n), self._x(end, n)
                pygame.draw.rect(
                    image, CURVE_BAND, (round(x0), self.plot_top, max(2, round(x1 - x0)), height)
                )
                k = end + 1
            else:
                k += 1

        # La grilla: el primer y el último múltiplo de 10 adentro de la escala, con su número.
        floor = top * PROFILE_FLOOR
        low = math.ceil(floor / GRID_STEP) * GRID_STEP
        high = math.floor(top / GRID_STEP) * GRID_STEP
        for value in sorted({low, high}):
            if not floor <= value <= top:
                continue
            gy = round(float(self._y(np.array(value), top)))
            pygame.draw.line(image, theme.RULE, (self.plot_left, gy), (self.plot_right, gy))
            label = small.render(f"{value}", True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, label.get_rect(midright=(self.plot_left - 6, gy)))

        # Abajo: la vuelta va de la largada a la largada.
        bottom = self.height - self.text_height
        start = small.render(tr("largada"), True, theme.INK_SOFT, theme.PANEL)
        image.blit(start, (self.plot_left, bottom))
        image.blit(start, start.get_rect(topright=(self.plot_right, bottom)))
        mid = small.render(tr("una vuelta"), True, theme.INK_SOFT, theme.PANEL)
        image.blit(mid, mid.get_rect(midtop=((self.plot_left + self.plot_right) / 2, bottom)))
        return image

    def _line(self, values: np.ndarray, top: float, color, here: int | None) -> pygame.Surface:
        """Una vuelta como línea de bordes suaves (cortada donde no hay datos). Con `here`, un
        punto donde está el auto."""
        k = CHART_DETAIL
        big = pygame.Surface((self.width * k, self.height * k), pygame.SRCALPHA)
        big.fill((*theme.PANEL, 0))
        n = len(values)
        xs, ys = self._x(np.arange(n), n) * k, self._y(values, top) * k
        finite = np.isfinite(values)
        for a, b in pairwise(range(n)):
            if finite[a] and finite[b]:
                thick_line(big, color, (xs[a], ys[a]), (xs[b], ys[b]), LINE_WIDTH * k)
        if here is not None and finite[here]:
            point = (xs[here], ys[here])
            pygame.draw.circle(big, theme.PANEL, point, (END_DOT + END_RING) * k)
            pygame.draw.circle(big, color, point, END_DOT * k)
        return pygame.transform.smoothscale(big, (self.width, self.height))
