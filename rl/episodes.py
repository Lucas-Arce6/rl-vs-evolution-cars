"""Los intentos: N autos del Proyecto 1, cada uno con su intento independiente, a la vez.

Analogía: una pista de práctica con N autos de alquiler. Cada auto hace su intento por su
cuenta: larga, maneja, cobra monedas por la pista nueva y su intento termina cuando choca,
cuando el comisario lo saca (5 s sin un checkpoint nuevo) o cuando se cumple el tiempo. Un auto
que terminó se queda quieto hasta que alguien lo vuelve a largar (`reset_rows`); los demás
siguen como si nada.

Es la tanda del Proyecto 1 (`autos/race.py`) sin cerebros adentro: acá las decisiones llegan de
afuera (de PPO, del teclado o de un cerebro del Proyecto 1). Las reglas y el orden de cada tic
son los mismos, así que es **el mismo mundo**: un cerebro del Proyecto 1 hace exactamente el
mismo recorrido acá y allá (hay un test).

Cada tic, para los autos que siguen en carrera:
    1. moverse con el volante y el pedal (car.py del Proyecto 1)
    2. el reloj, el cronómetro de vuelta y el comisario
    3. cobrar las monedas de la pista nueva (reward.py)
    4. mirar: los rayos y la velocidad, lo que va a ver el piloto para decidir de nuevo
    5. los que llegaron a `race_seconds` quedan "truncados": se cortó el tiempo, no fue culpa suya

Sin Pygame: es lo que usan el entorno de Gymnasium y la planilla de muchos autos para entrenar.
"""

from dataclasses import dataclass, fields

import numpy as np

from autos.brain import brain_inputs, n_inputs
from autos.car import Cars
from autos.config import Config
from autos.sensors import read_sensors
from autos.track import Track
from rl.config import EnvConfig
from rl.pilot import controls
from rl.reward import coins_for

# Sumar 1/60 muchas veces no da exacto (59.99999...): el mismo margen que usa race.py del P1.
TIME_SLACK = 1e-9


@dataclass
class StepResult:
    """Lo que deja un paso, auto por auto. Todos los arrays tienen N casilleros.

    obs: (N, I) lo que ve cada auto después del paso (si se cortó el tiempo, lo que veía al
        cortarse: un auto truncado no apaga los sensores).
    reward: las monedas de este paso.
    terminated: el intento terminó por culpa del auto (chocó o lo sacó el comisario).
    truncated: se cumplió `race_seconds` sin que terminara por otra cosa. Para PPO no es lo
        mismo: el intento podría haber seguido y seguir ganando.
    crashed, stalled: cuál de las dos culpas fue.
    """

    obs: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    crashed: np.ndarray
    stalled: np.ndarray


class Episodes:
    """N intentos a la vez sobre un solo `Cars` del Proyecto 1 (una fila por auto).

    cars: los autos del Proyecto 1 (posición, velocidad, progreso, vivo o no).
    rng: el sorteo de las largadas al azar (se puede reemplazar: lo hace el entorno de Gymnasium).
    time: (N,) segundos desde que largó cada uno.
    since_checkpoint: (N,) segundos desde su último checkpoint nuevo (el reloj del comisario).
    best_lap: (N,) su vuelta más rápida en este intento (infinito si todavía ninguna).
    coins: (N,) las monedas que lleva juntadas en este intento.
    start: (N,) en qué muestra de la pista largó cada uno (0 = la largada).
    driving_seconds: el total de segundos en pista de todos los autos desde que se creó: la
        "práctica" que se compara con la evolución en la etapa 3.
    """

    def __init__(
        self, n: int, track: Track, cfg: Config, env_cfg: EnvConfig, rng: np.random.Generator
    ):
        self.track = track
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.rng = rng
        self.cars = Cars.at_start(n, track)
        self.time = np.zeros(n)
        self.since_checkpoint = np.zeros(n)
        self.best_lap = np.full(n, np.inf)
        self.coins = np.zeros(n)
        self.start = np.zeros(n, dtype=np.int64)
        self.driving_seconds = 0.0
        self._checkpoints = np.zeros(n, dtype=np.int64)  # el mejor checkpoint de cada uno
        self._laps = np.zeros(n, dtype=np.int64)  # vueltas completas de cada uno
        self._lap_start = np.zeros(n)  # cuándo empezó su vuelta (NaN: no cronometrar esta)
        self.reset_rows(np.ones(n, dtype=bool))

    def __len__(self) -> int:
        return len(self.cars)

    @property
    def active(self) -> np.ndarray:
        """(N,) True si el intento de ese auto sigue: está en pista y no se le cortó el tiempo."""
        return self.cars.alive.copy()

    @property
    def laps(self) -> np.ndarray:
        """(N,) cuántas vueltas lleva cada uno en este intento, con la regla del P1.

        Es lo más lejos que llegó en orden desde donde largó, contado en vueltas: no depende de
        lo que pague el premio (con el premio mal puesto, las monedas suben y esto no).
        """
        return (self.cars.best_progress - self.start) / self.track.n_samples

    def observe(self, rows: np.ndarray | None = None) -> np.ndarray:
        """Lo que ve cada auto ahora: (N, I), los rayos y la velocidad, todo de 0 a 1.

        Es exactamente lo que recibe un cerebro del Proyecto 1 (`brain_inputs`). Un auto fuera
        de carrera lee todo 0 (sensores apagados).
        rows: si se da (índices o máscara), mira solo esos autos y devuelve una fila por cada
            uno. Los rayos son lo más caro de cada tic: no se calculan para los que no cambiaron.
        """
        cars = self.cars
        if rows is not None:
            cars = Cars(**{f.name: getattr(cars, f.name)[rows] for f in fields(Cars)})
        readings = read_sensors(cars, self.track, self.cfg)
        return brain_inputs(readings, cars.speed, self.cfg)

    def reset_rows(self, which: np.ndarray, start_at: np.ndarray | None = None) -> np.ndarray:
        """Vuelve a largar los autos marcados y devuelve lo que ven ellos: (marcados, I).

        Con todas las filas marcadas es lo mismo que `observe()`. Las demás no se vuelven a mirar.

        which: (N,) True en las filas que largan de nuevo. Las demás no se tocan.
        start_at: en qué muestra de la pista larga cada fila marcada (una por fila marcada).
            Sin él: en la largada, o en una al azar si la perilla `random_start` está prendida.
        """
        rows = np.flatnonzero(np.asarray(which, dtype=bool))
        n_samples = self.track.n_samples
        if start_at is not None:
            k = np.broadcast_to(np.asarray(start_at, dtype=np.int64) % n_samples, rows.shape)
        elif self.env_cfg.random_start:
            k = self.rng.integers(0, n_samples, size=len(rows))
        else:
            k = np.zeros(len(rows), dtype=np.int64)

        # Parado sobre la línea del medio, mirando para adelante. En la muestra 0 es justo la
        # largada del Proyecto 1 (`track.start_pose`).
        cars = self.cars
        cars.x[rows] = self.track.center[k, 0]
        cars.y[rows] = self.track.center[k, 1]
        cars.heading[rows] = np.arctan2(self.track.tangent[k, 1], self.track.tangent[k, 0])
        cars.speed[rows] = 0.0
        cars.alive[rows] = True
        # Larga "habiendo llegado" hasta la muestra k: así no cobra el salto hasta ahí.
        cars.progress[rows] = k
        cars.best_progress[rows] = k

        self.time[rows] = 0.0
        self.since_checkpoint[rows] = 0.0
        self.best_lap[rows] = np.inf
        self.coins[rows] = 0.0
        self.start[rows] = k
        self._checkpoints[rows] = k // self.cfg.checkpoint_every
        self._laps[rows] = k // n_samples
        # Si no larga en la línea, la primera vuelta que cierra es media vuelta: no se cronometra.
        self._lap_start[rows] = np.where(k == 0, 0.0, np.nan)
        return self.observe(rows)

    def step(self, raw: np.ndarray) -> StepResult:
        """Un paso con las decisiones crudas de los pilotos: (N, 2), volante y pedal sin aplastar.

        Se aplastan como en el Proyecto 1 (`rl.pilot.controls`). No se recorta nada.
        """
        steer, pedal = controls(np.asarray(raw, dtype=float), self.cfg)
        return self.step_controls(steer, pedal)

    def step_controls(self, steer: np.ndarray, pedal: np.ndarray) -> StepResult:
        """Un paso con volante y pedal ya listos, de -1 a 1 (el teclado, el piloto automático).

        Con `action_repeat` mayor que 1, la misma decisión dura varios tics; para cada auto se
        corta antes si su intento termina.
        """
        n = len(self)
        cars = self.cars
        reward = np.zeros(n)
        crashed = np.zeros(n, dtype=bool)
        stalled = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        final_obs = None  # lo que veían los truncados al cortarse el tiempo

        for _ in range(self.env_cfg.action_repeat):
            live = cars.alive.copy()
            if not live.any():
                break
            previous_best = cars.best_progress.copy()

            # 1. Moverse. Los que no están en carrera quedan quietos (así es car.py del P1).
            cars.step(steer, pedal, self.track, self.cfg)
            hit = live & ~cars.alive

            # 2. El reloj, el cronómetro y el comisario, solo para los que corrieron este tic.
            self.time[live] += self.cfg.dt
            self.driving_seconds += int(live.sum()) * self.cfg.dt
            self._time_laps(live)
            stuck = self._marshal(live & cars.alive)

            # 3. Las monedas de la pista nueva (y la multa, si chocó).
            reward += coins_for(
                previous_best, cars.best_progress, hit, self.env_cfg, running=live & ~hit
            )
            crashed |= hit
            stalled |= stuck

            # 5. Se cortó el tiempo: se guarda lo que ven ahora y recién ahí salen de pista.
            timeout = cars.alive & (self.time >= self.cfg.race_seconds - TIME_SLACK)
            if timeout.any():
                if final_obs is None:
                    final_obs = np.zeros((n, n_inputs(self.cfg)))
                final_obs[timeout] = self.observe(timeout)
                truncated |= timeout
                cars.retire(timeout)

        # 4. Mirar: lo que ve cada uno para decidir de nuevo.
        obs = self.observe()
        if final_obs is not None:
            obs[truncated] = final_obs[truncated]
        self.coins += reward
        return StepResult(
            obs=obs,
            reward=reward,
            terminated=crashed | stalled,
            truncated=truncated,
            crashed=crashed,
            stalled=stalled,
        )

    def _time_laps(self, live: np.ndarray) -> None:
        """El cronómetro de `Race._time_laps` del P1, auto por auto.

        Cuando un auto cruza la largada, anota cuánto tardó esa vuelta (salvo la primera
        después de una largada al azar, que es media vuelta).
        """
        laps = self.cars.laps(self.track)
        new_lap = live & (laps > self._laps)
        if new_lap.any():
            timed = new_lap & np.isfinite(self._lap_start)
            lap_time = self.time - np.nan_to_num(self._lap_start)
            self.best_lap = np.where(timed, np.minimum(self.best_lap, lap_time), self.best_lap)
            self._lap_start = np.where(new_lap, self.time, self._lap_start)
            self._laps = np.where(new_lap, laps, self._laps)

    def _marshal(self, running: np.ndarray) -> np.ndarray:
        """El comisario de `Race._marshal` del P1, auto por auto. Devuelve a quién sacó: (N,).

        Afuera el que pasa `stall_seconds` sin llegar a un checkpoint nuevo: dar vueltas en
        círculo o quedarse quieto no paga y, además, termina el intento.
        """
        passed = self.cars.checkpoints_passed(self.cfg)
        new = running & (passed > self._checkpoints)
        self._checkpoints = np.where(
            running, np.maximum(self._checkpoints, passed), self._checkpoints
        )
        self.since_checkpoint = np.where(
            new, 0.0, np.where(running, self.since_checkpoint + self.cfg.dt, self.since_checkpoint)
        )
        stuck = running & (self.since_checkpoint >= self.cfg.stall_seconds - TIME_SLACK)
        if stuck.any():
            self.cars.retire(stuck)
        return stuck
