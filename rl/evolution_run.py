"""La evolución del Proyecto 1 contando horas de manejo, para compararla con PPO (etapa 3).

Analogía: el mismo criadero de pilotos del P1, con un cuentakilómetros en cada auto. La
evolución no cambia en nada (es la `Evolution` del P1, con sus tandas, élite, torneo, cruce y
mutación); lo único nuevo es que cada tanda anota cuántos segundos estuvo en pista cada auto.
Sumados, son las "horas de manejo" de la evolución, contadas con la misma vara que las de PPO
(`Episodes.driving_seconds`): un auto suma 1/60 s por cada tic que arranca en pista. Hay un test
que lo compara auto por auto.

Las tandas sin dibujar se reparten en varios núcleos, como `ParallelRaces` del P1 (ese no lleva
la cuenta de los segundos en pista, y el P1 no se toca).

Sin PyTorch y sin Pygame.
"""

import time
from collections.abc import Callable

import numpy as np

from autos.brain import Brains
from autos.config import Config
from autos.evolution import Evolution, _track
from autos.race import Race, RaceResult
from rl.comparison import Candidate, Run
from rl.evaluation import better, exam_of


def run_counted_race(brains: Brains, cfg: Config) -> tuple[RaceResult, np.ndarray]:
    """Corre una tanda entera del P1 sin dibujar y cuenta los segundos en pista de cada auto.

    Devuelve el resultado de la tanda y `on_track`: (N,) segundos en pista de cada auto. Antes de
    cada tic, cada auto que sigue en carrera suma `dt` (como `Episodes`: el tic en que choca
    también cuenta, porque arrancó en pista).
    """
    race = Race(brains, _track(cfg), cfg)
    on_track = np.zeros(len(brains))
    while not race.done:
        on_track += np.where(race.cars.alive, cfg.dt, 0.0)
        race.step()
    return race.result(), on_track


WARM_UP_SECONDS = 0.3


def _wait(seconds: float) -> None:
    """La tarea de calentamiento de cada núcleo (va afuera de la clase: la manda a otro proceso)."""
    time.sleep(seconds)


class CountedRaces:
    """Corre tandas contadas repartiendo los autos entre `cfg.workers` núcleos.

    Como `ParallelRaces` del P1 (abrir varias cajas en el súper): los autos no se chocan entre
    sí, así que repartirlos da exactamente lo mismo que correrlos todos juntos (hay un test). Con
    un solo núcleo corre acá mismo, sin abrir procesos.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.workers = min(cfg.workers, cfg.n_cars)
        self._pool = None

    def warm_up(self) -> None:
        """Abre los núcleos y espera a que estén listos (con un solo núcleo, nada).

        En Windows cada núcleo nuevo vuelve a importar el programa (con `compare.py`, también
        PyTorch): tarda unos segundos. Se hace antes de largar el reloj de la comparación, como
        PPO, que también larga su reloj después de armar el modelo.
        """
        if self.workers == 1 or self._pool is not None:
            return
        import multiprocessing

        self._pool = multiprocessing.Pool(self.workers)
        # Una tarea que espera un poco por núcleo: así cada uno toma la suya ya importado.
        self._pool.map(_wait, [WARM_UP_SECONDS] * self.workers, chunksize=1)

    def run(self, brains: Brains) -> tuple[RaceResult, np.ndarray]:
        """Corre la tanda de estos cerebros y devuelve el resultado y los segundos en pista."""
        if self.workers == 1:
            return run_counted_race(brains, self.cfg)
        if self._pool is None:
            import multiprocessing

            self._pool = multiprocessing.Pool(self.workers)
        groups = np.array_split(np.arange(len(brains)), self.workers)
        parts = self._pool.starmap(run_counted_race, [(brains.select(g), self.cfg) for g in groups])
        result = RaceResult.concat([result for result, _ in parts])
        return result, np.concatenate([on_track for _, on_track in parts])

    def close(self) -> None:
        """Cierra los procesos (si se abrieron)."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None


def evolve(
    cfg: Config,
    budget_seconds: float,
    on_candidate: Callable[[Candidate], None] | None = None,
) -> Run:
    """La evolución del P1, generación tras generación, hasta gastar el presupuesto de manejo.

    Cada generación corre su tanda (contada) y, si entra en el presupuesto, deja un candidato:
    su mejor auto, elegido con `better`. La generación que se pasaría del presupuesto se
    descarta entera y ahí termina (la evolución gasta un poco menos, nunca más).
    on_candidate: se llama con cada candidato nuevo (para imprimir una línea).
    """
    track = _track(cfg)
    evolution = Evolution(track, cfg)
    races = CountedRaces(cfg)
    candidates: list[Candidate] = []
    practice = 0.0
    try:
        races.warm_up()  # los núcleos, listos antes de largar el reloj
        start = time.perf_counter()
        while True:
            brains = evolution.race.brains
            result, on_track = races.run(brains)
            spent = float(on_track.sum())
            if practice + spent > budget_seconds:
                break
            practice += spent
            best, best_exam = 0, None
            for i in range(len(brains)):
                exam = exam_of(result, on_track, i, track)
                if better(exam, best_exam):
                    best, best_exam = i, exam
            candidate = Candidate(
                point=evolution.generation,
                practice_seconds=practice,
                wall_seconds=time.perf_counter() - start,
                exam=best_exam,
                brains=brains.select(np.array([best])),
            )
            candidates.append(candidate)
            evolution.close_generation(result)
            if on_candidate is not None:
                on_candidate(candidate)
        # El reloj total incluye la generación descartada: se corrió igual.
        wall = time.perf_counter() - start
    finally:
        races.close()
    return Run("evolucion", cfg.seed, budget_seconds, tuple(candidates), wall)
