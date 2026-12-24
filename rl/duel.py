"""El cara a cara: el campeón de la evolución y el piloto de PPO en la misma tanda.

Analogía: una tanda de clasificación con dos autos fantasma. Largan del mismo lugar, en la misma
pista, con el mismo auto, y no se chocan entre sí (en el P1 los autos ya se atraviesan). Es
literalmente una tanda del P1 (`Race`) con dos cerebros: el mismo mundo para los dos.

Lo que la tanda del P1 no anota y el cara a cara necesita:
- **cada vuelta cronometrada** de cada auto (la tanda solo guarda la mejor);
- **el intervalo**, como en la Fórmula 1: cuántos segundos después pasó el de atrás por el
  último punto de la pista que pasaron los dos. Cambia solo cuando el de atrás avanza, así el
  número no titila;
- **el veredicto** al final, con la regla de siempre (`better`: más vueltas, después la mejor
  vuelta).

No importa Pygame: el cara a cara corre igual sin ventana (`duel.py --headless`).
"""

from dataclasses import dataclass, fields, replace

import numpy as np

from autos.brain import Brains
from autos.config import Config
from autos.race import Race
from autos.storage import Champion
from autos.track import Track
from autos.tracks import TRACKS
from rl.critic import Critic, expected_top
from rl.evaluation import Exam, better, exam_of
from rl.lang import tr
from rl.storage import Pilot

# Las perillas que no cambian cómo maneja un auto: la ventana, cómo se criaron los cerebros
# (las de la evolución y la semilla) y la pista (la elige el cara a cara). Todas las demás
# tienen que ser iguales en los dos rivales: si no, no sería el mismo auto.
DRIVING_FREE = (
    "window_width",
    "window_height",
    "panel_width",
    "fps",
    "weight_scale",
    "n_cars",
    "elite",
    "tournament_size",
    "mutation_rate",
    "mutation_strength",
    "generations",
    "workers",
    "seed",
    "track_name",
)
# Lo que es parte del cerebro: con otro valor, sus mismos números significarían otra cosa.
BRAIN_KNOBS = ("n_rays", "hidden_neurons", "pedal_activation")


@dataclass(frozen=True)
class Rival:
    """Uno de los dos autos del cara a cara.

    key: "evolucion" o "ppo" (elige su color, ver rl/theme.py).
    name: cómo se llama en pantalla (en el idioma elegido al cargarlo, ver rl/lang.py).
    detail: de dónde sale ("generación 15", "ronda 293").
    brains: su cerebro (Brains con N = 1).
    cfg: las perillas con las que aprendió.
    critic: el comentarista (solo el piloto de PPO lo tiene).
    expected_top: lo máximo que puede esperar cobrar su comentarista (la escala del gráfico).
    """

    key: str
    name: str
    detail: str
    brains: Brains
    cfg: Config
    critic: Critic | None = None
    expected_top: float | None = None


def rival_from_champion(champion: Champion) -> Rival:
    """El campeón de la evolución (un `.npz` del P1) como rival."""
    return Rival(
        key="evolucion",
        name=tr("Evolución"),
        detail=tr("generación {n}", n=champion.generation),
        brains=champion.brains,
        cfg=champion.cfg,
    )


def rival_from_pilot(pilot: Pilot) -> Rival:
    """El piloto de PPO (con su comentarista) como rival."""
    return Rival(
        key="ppo",
        name="PPO",
        detail=tr("ronda {n}", n=pilot.round),
        brains=pilot.brains,
        cfg=pilot.cfg,
        critic=pilot.critic,
        expected_top=expected_top(pilot.cfg, pilot.env_cfg, pilot.ppo_cfg),
    )


def duel_config(a: Rival, b: Rival, overrides: list[str]) -> Config:
    """Las perillas del cara a cara: el mismo auto para los dos, con `overrides` encima.

    `--set` cambia el mundo para los dos a la vez (otra velocidad, una pista más angosta). No
    puede cambiar lo que es parte del cerebro ni la pista (esa se elige con --track).
    Da ValueError, con la perilla y los dos valores, si los rivales no aprendieron con el mismo
    auto o el mismo cerebro.
    """
    for f in fields(Config):
        if f.name in DRIVING_FREE:
            continue
        mine, theirs = getattr(a.cfg, f.name), getattr(b.cfg, f.name)
        if mine != theirs:
            raise ValueError(
                f"{a.name} aprendió con {f.name}={mine} y {b.name} con {f.name}={theirs}: "
                "no sería el mismo auto. El cara a cara es entre rivales del mismo auto y "
                "del mismo tamaño de cerebro"
            )
    for pair in overrides:
        name = pair.split("=", 1)[0].strip()
        if name == "track_name":
            raise ValueError("la pista del cara a cara se elige con --track, no con --set")
        if name in BRAIN_KNOBS:
            raise ValueError(
                f'"{name}" es parte del cerebro de los dos: con otro valor sus mismos números '
                "significarían otra cosa. Se pueden cambiar las perillas del mundo (max_speed, "
                "track_width, ray_length...)"
            )
    return Config.with_overrides(overrides, base=a.cfg)


class CommentatorLap:
    """Lo que dijo el comentarista en cada punto de la vuelta: la de ahora y la anterior.

    Analogía: el gráfico de altura de una etapa de la vuelta ciclista. De izquierda a derecha,
    la vuelta entera (de la largada a la largada); la altura, lo que esperaba cobrar ahí. Como
    las vueltas se parecen, si baja siempre en el mismo lugar es que ahí hay algo que lo
    preocupa (una curva que pasa cerca de la pared).

    current, previous: (S,) un valor por muestra de pista; NaN donde todavía no pasó.
    point: la última muestra anotada (dónde está el auto en la vuelta).
    """

    def __init__(self, n_samples: int):
        self.n_samples = n_samples
        self.lap = 0
        self.point = 0
        self.current = np.full(n_samples, np.nan)
        self.previous = np.full(n_samples, np.nan)

    def add(self, progress: int, value: float) -> None:
        """Anota lo que espera en este punto. `progress` suma vueltas (como en `Cars`).

        En una curva, por el lado de adentro, el auto puede pasar más de un puntito por tic:
        los que saltó se llenan con este mismo valor, así la línea no queda cortada justo en
        las curvas. Si retrocede detrás de la largada, eso es la vuelta anterior: no se anota.
        """
        lap, point = divmod(int(progress), self.n_samples)
        if lap < self.lap:
            return
        if lap > self.lap:  # cruzó la largada: la de ahora pasa a ser la anterior
            if np.isfinite(self.current[self.point]):
                self.current[self.point + 1 :] = value  # el final de vuelta que saltó
            self.previous = self.current
            self.current = np.full(self.n_samples, np.nan)
            self.current[:point] = value  # desde la largada hasta acá
            self.lap = lap
        elif point > self.point and np.isfinite(self.current[self.point]):
            self.current[self.point + 1 : point] = value  # los que saltó en esta vuelta
        self.current[point] = value
        self.point = point


@dataclass(frozen=True)
class Standing:
    """Quién va adelante.

    order: (primero, segundo), por número de auto (0 = evolución, 1 = PPO).
    interval: cuántos segundos atrás viene el segundo (None si van parejos o si el segundo ya
        está fuera de carrera).
    even: True si van parejos (en la largada, o dos cerebros iguales).
    """

    order: tuple[int, int]
    interval: float | None
    even: bool


@dataclass(frozen=True)
class Verdict:
    """Cómo terminó el cara a cara.

    exams: el examen de cada uno (lo mismo que haría solo, ver `exam_of`).
    winner: 0 o 1 con la regla de siempre (`better`); None si empatan.
    interval: por cuántos segundos ganó (None si empataron o si el que perdió no terminó).
    """

    exams: tuple[Exam, Exam]
    winner: int | None
    interval: float | None


class Duel:
    """Los dos rivales en una tanda del P1, tic por tic. P cambia de pista; R los larga de nuevo.

    rivals[0] es la evolución y rivals[1] el piloto de PPO (el del comentarista): el auto `i` de
    la tanda es `rivals[i]`.
    """

    def __init__(self, rivals: tuple[Rival, Rival], cfg: Config, track_name: str):
        if rivals[1].critic is None or rivals[1].expected_top is None:
            raise ValueError(
                f"el segundo rival ({rivals[1].name}) tiene que ser un piloto de PPO: el cara a "
                "cara muestra a su comentarista, y un campeón de la evolución no tiene"
            )
        self.rivals = rivals
        self.critic = rivals[1].critic
        self.expected_top = rivals[1].expected_top
        self.cfg = cfg
        self.brains = Brains.concat([r.brains for r in rivals])
        self.paused = False
        self._tracks: dict[str, Track] = {}
        self.start(track_name)

    # --- Largar ------------------------------------------------------------------------

    def start(self, track_name: str | None = None) -> None:
        """A la largada, en esta pista (o en la misma de antes), con todo en cero."""
        self.track_name = track_name or self.track_name
        if self.track_name not in self._tracks:
            self._tracks[self.track_name] = Track.from_name(self.track_name, self.cfg)
        self.track = self._tracks[self.track_name]
        self.race = Race(self.brains, self.track, replace(self.cfg, track_name=self.track_name))
        self.lap_times: list[list[float]] = [[], []]
        self._laps = np.zeros(2, dtype=np.int64)  # vueltas completas de cada uno
        self._lap_start = np.zeros(2)  # cuándo empezó la vuelta en curso de cada uno
        self._out_at = np.full(2, np.nan)  # cuándo salió de carrera cada uno (NaN: sigue)
        # El reloj de cada punto: reached[i][k] = el segundo en que el auto i llegó por primera
        # vez a la muestra k de la pista (sumando vueltas). Con esto sale el intervalo.
        self._reached: list[list[float]] = [[0.0], [0.0]]
        self.commentator = CommentatorLap(self.track.n_samples)
        self._listen()

    def next_track(self) -> None:
        """La pista siguiente de TRACKS, en orden alfabético (después de la última, la primera)."""
        names = sorted(TRACKS)
        self.start(names[(names.index(self.track_name) + 1) % len(names)])

    @property
    def done(self) -> bool:
        return self.race.done

    @property
    def lap_clock(self) -> np.ndarray:
        """(2,) cuántos segundos lleva cada uno en la vuelta que está dando."""
        return self.race.time - self._lap_start

    @property
    def ended_at(self) -> np.ndarray:
        """(2,) cuándo salió de carrera cada uno; el que sigue (o terminó entero), el reloj."""
        return np.where(np.isnan(self._out_at), self.race.time, self._out_at)

    # --- Un tic --------------------------------------------------------------------------

    def tick(self) -> None:
        """Un tic de reloj: los dos manejan y se anotan sus vueltas y sus puntos de paso."""
        if self.paused or self.race.done:
            return
        was_alive = self.race.cars.alive.copy()
        self.race.step()
        now = self.race.time
        cars = self.race.cars
        self._out_at = np.where(was_alive & ~cars.alive, now, self._out_at)

        # El cronómetro de cada vuelta, como el de la tanda del P1 (que solo guarda la mejor).
        laps = cars.laps(self.track)
        for i in np.flatnonzero(laps > self._laps):
            self.lap_times[i].append(now - self._lap_start[i])
            self._lap_start[i] = now
        self._laps = laps

        # El reloj de cada punto nuevo de la pista (si pasó varios en un tic, todos ahora).
        for i in range(2):
            reached = self._reached[i]
            while len(reached) <= cars.best_progress[i]:
                reached.append(now)
        if cars.alive[1]:
            self._listen()

    def _listen(self) -> None:
        """El comentarista mira lo mismo que el piloto de PPO (lo que entró a su cerebro en
        este tic: rayos y velocidad, de 0 a 1) y dice cuánto espera cobrar desde ahí."""
        self.expected = float(self.critic.value(self.race.inputs[1:2])[0])
        self.commentator.add(self.race.cars.progress[1], self.expected)

    # --- Quién va adelante y cómo terminó -------------------------------------------------

    def standing(self) -> Standing:
        """Quién va primero y por cuánto.

        Primero, el que llegó más lejos en orden (`best_progress`, la regla del P1); si llegaron
        al mismo punto, el que llegó antes. El intervalo es cuánto después pasó el segundo por
        el último punto que pasaron los dos (su punto más lejano).
        """
        progress = self.race.cars.best_progress
        arrival = [self._reached[i][progress[i]] for i in range(2)]
        if progress[0] == progress[1] and arrival[0] == arrival[1]:
            return Standing(order=(0, 1), interval=None, even=True)
        first = 0 if (progress[0], -arrival[0]) > (progress[1], -arrival[1]) else 1
        second = 1 - first
        if not self.race.cars.alive[second]:
            return Standing(order=(first, second), interval=None, even=False)
        point = progress[second]
        interval = self._reached[second][point] - self._reached[first][point]
        return Standing(order=(first, second), interval=interval, even=False)

    def exams(self) -> tuple[Exam, Exam]:
        """El examen de cada uno hasta ahora (al final, lo mismo que haría solo)."""
        result = self.race.result()
        on_track = self.ended_at
        return tuple(exam_of(result, on_track, i, self.track) for i in range(2))

    def verdict(self) -> Verdict | None:
        """El resultado, con la regla de siempre. None mientras la tanda sigue."""
        if not self.race.done:
            return None
        exams = self.exams()
        if better(exams[0], exams[1]):
            winner = 0
        elif better(exams[1], exams[0]):
            winner = 1
        else:
            return Verdict(exams=exams, winner=None, interval=None)
        # El intervalo, solo si el que perdió terminó la tanda y viene atrás en la pista. Si
        # llegaron al mismo punto y ganó por la mejor vuelta, "por cuánto" no es un intervalo.
        standing = self.standing()
        loser_finished = exams[1 - winner].ending == "time"
        ahead = standing.order[0] == winner and not standing.even
        interval = standing.interval if loser_finished and ahead else None
        return Verdict(exams=exams, winner=winner, interval=interval)


def run_duel(
    rivals: tuple[Rival, Rival], cfg: Config, track_name: str
) -> tuple[Verdict, list[list[float]]]:
    """El cara a cara entero sin dibujar: el veredicto y las vueltas de cada uno."""
    duel = Duel(rivals, cfg, track_name)
    while not duel.done:
        duel.tick()
    return duel.verdict(), duel.lap_times
