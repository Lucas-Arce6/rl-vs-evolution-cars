# /// script
# dependencies = ["numpy"]
# ///
r"""La demo web: el cara a cara en el navegador, con pygbag (Python en WebAssembly).

Es la carrera de duel.py. Acá Python corre y dibuja solo la pista; los nombres, los tiempos, el
resultado y lo que espera cobrar PPO los escribe la página que la rodea (web/page/), que así se leen
bien en cualquier pantalla y cambian de idioma sin perder la carrera. Lo propio de la demo:
- **Sin PyTorch:** el cara a cara solo necesita los 74 números de cada rival y el comentarista
  (cuentas de NumPy). Entrenar a PPO sí necesita PyTorch, y eso no corre en el navegador: la demo
  viaja con los dos rivales ya hechos (`champions/`).
- **Sola:** al terminar una tanda, el resultado queda `HOLD_RESULT` segundos y sigue la otra
  pista. Quien abre el link y no toca nada igual ve las dos.
- **Un auto más rápido** (`FASTER`): el mismo mundo para los dos, pero con `max_speed=360` en vez
  de 320. Chocan en la curva donde el comentarista ya se preocupaba.
- **El teléfono con la página** (`Page`): por ahí la página manda los pedidos (una pista, un auto, la
  pausa) y la demo le cuenta cómo viene la carrera.

El bucle es `async` porque el navegador necesita que le devuelvan el control en cada cuadro: el
`await asyncio.sleep(0)` es "dibujá esto y avisame cuando toque el próximo cuadro". El reloj de la
carrera va separado del de la pantalla (SimClock, el mismo de la demo del P1): si un cuadro tardó
el doble, se simulan dos pasos y se dibuja una vez.

Armarla y probarla (desde la carpeta del repo, con .venv):
    python web/build.py           # arma build/site (lo que se sube)
    python web/build.py --serve   # y la sirve en http://127.0.0.1:8000
En la compu, sin navegador (la pista sola; P cambia de pista, F de auto, Espacio es la pausa y V,
los sensores):
    python web/main.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np  # noqa: F401  # primero numpy: pygbag baja cada paquete al ver su import
import pygame

HERE = Path(__file__).resolve().parent
# Armada, main.py vive junto a rl/ y champions/; en el repo, en web/, un piso más abajo.
ROOT = HERE if (HERE / "rl").is_dir() else HERE.parent
if ROOT != HERE:
    sys.path.insert(0, str(ROOT))
CHAMPIONS = ROOT / "champions"

from autos import theme
from autos.storage import load_champion
from autos.tracks import TRACKS
from rl.duel import Duel, Rival, duel_config, rival_from_champion, rival_from_pilot
from rl.render_duel import DuelRenderer
from rl.storage import load_pilot
from rl.theme import ROOM

FASTER = ["max_speed=360"]  # el auto más rápido, para los dos
HOLD_RESULT = 8.0  # segundos que queda el resultado antes de pasar a la otra pista
CARS = {"usual": False, "faster": True}  # los dos pedidos de auto de la página
MAX_STEPS = 3  # como mucho, pasos de carrera por cuadro dibujado (ver SimClock)
REPORT_EVERY = 5.0  # cada cuántos segundos escribe en la consola cómo viene la velocidad
# En el navegador, sleep(0) espera al próximo cuadro de la pantalla. En la compu no espera nada:
# sin una pausa chiquita, el bucle giraría al 100% del procesador.
PAUSE = 0 if sys.platform == "emscripten" else 0.001


def load_shipped_rivals(folder: Path) -> tuple[Rival, Rival]:
    """Los dos rivales que viajan con la demo: los elegidos de la etapa 3 (semilla 0)."""
    evolution = rival_from_champion(load_champion(folder / "duelo-evolucion.npz"))
    ppo = rival_from_pilot(load_pilot(folder / "duelo-ppo.npz"))
    return evolution, ppo


class DuelDemo:
    """El cara a cara que se maneja solo, más lo que elige quien mira.

    Analogía: la pantalla de un bar que pasa una carrera tras otra. Si nadie toca nada, termina,
    deja el resultado un rato y pasa la siguiente. Si alguien agarra el control remoto (otra pista,
    otro auto, la pausa), manda él.

    Perilla: `HOLD_RESULT` (cuánto queda el resultado) y `FASTER` (qué cambia el auto rápido).
    """

    def __init__(self, rivals: tuple[Rival, Rival], track_name: str = "parque"):
        self.rivals = rivals
        self.faster = False
        self.duel = Duel(rivals, self._config(), track_name)
        self.held = 0  # pasos que lleva el resultado en pantalla
        self.number = 1  # cuántas carreras largaron: así la página sabe que empezó otra

    def _config(self):
        return duel_config(*self.rivals, FASTER if self.faster else [])

    def step(self) -> None:
        """Un paso de reloj: la tanda avanza o, si terminó, corre la cuenta del resultado."""
        duel = self.duel
        if duel.paused:
            return
        if not duel.done:
            duel.tick()
            return
        self.held += 1
        if self.held >= round(HOLD_RESULT / duel.cfg.dt):
            names = sorted(TRACKS)
            self.choose(names[(names.index(duel.track_name) + 1) % len(names)])

    def choose(self, track_name: str | None = None, faster: bool | None = None) -> None:
        """Larga una carrera nueva. Lo que no se dice (la pista o el auto) queda como estaba.

        Elegir la que ya corre también la larga de nuevo. Y si estaba en pausa, arranca: quien
        elige una carrera quiere verla correr.
        """
        track_name = track_name or self.duel.track_name
        if faster is not None and faster != self.faster:
            self.faster = faster
            self.duel = Duel(self.rivals, self._config(), track_name)
        else:
            self.duel.start(track_name)
        self.duel.paused = False
        self.held = 0
        self.number += 1


class SimClock:
    """Cuántos pasos de carrera tocan en cada cuadro, para que la carrera vaya a velocidad real.

    Analogía: un relator de radio que se atrasó no relata más lento; resume dos jugadas en una
    frase y sigue al ritmo del partido. Acá, si un cuadro tardó el doble de 1/60 s, tocan dos
    pasos de carrera antes de dibujar. Lo que no alcanza a hacerse queda "debido" para el
    cuadro siguiente.

    Perilla: `max_steps`. Si la compu no da ni para la carrera sola, no se le sigue debiendo
    para siempre: como mucho se ponen al día `max_steps` pasos por cuadro y la carrera va más
    lenta (si no, cada cuadro tardaría más que el anterior y la página se congelaría).
    """

    def __init__(self, dt: float, max_steps: int = MAX_STEPS):
        self.dt = dt
        self.max_steps = max_steps
        self.owed = 0.0  # tiempo de carrera que todavía no se simuló, en segundos

    def steps(self, elapsed: float) -> int:
        """Pasa `elapsed` segundos de reloj: ¿cuántos pasos de carrera hay que dar ahora?"""
        self.owed += elapsed
        due = int(self.owed / self.dt + 1e-6)  # el 1e-6: 1/60 + 1/60 tiene que dar 2, no 1.9999
        steps = min(due, self.max_steps)
        self.owed -= steps * self.dt
        if steps == self.max_steps:
            self.owed = min(self.owed, self.dt)  # lo que no se alcanzó, se pierde
        return steps


class SpeedMeter:
    """El cronómetro de la demo: a qué velocidad va la carrera y cuánto tarda cada parte.

    Escribe una línea en la consola cada REPORT_EVERY segundos (en el navegador: F12,
    Consola). "Carrera al 100%" es tiempo real: 45 segundos de tanda en 45 segundos de reloj.
    """

    def __init__(self, dt: float):
        self.dt = dt
        self.reset()

    def reset(self) -> None:
        self.frames = self.steps = 0
        self.step_time = self.draw_time = 0.0
        self.start = time.perf_counter()

    def add(self, steps: int, step_time: float, draw_time: float) -> None:
        self.frames += 1
        self.steps += steps
        self.step_time += step_time
        self.draw_time += draw_time
        wall = time.perf_counter() - self.start
        if wall >= REPORT_EVERY:
            say(
                f"[demo] carrera al {100 * self.steps * self.dt / wall:3.0f}%   "
                f"{self.frames / wall:4.1f} cuadros/s   "
                f"paso {1000 * self.step_time / max(self.steps, 1):4.1f} ms   "
                f"dibujo {1000 * self.draw_time / self.frames:4.1f} ms"
            )
            self.reset()


def say(text: str) -> None:
    """Escribe en la terminal y, en el navegador, también en su consola (F12)."""
    print(text, flush=True)
    if sys.platform == "emscripten":  # adentro de pygbag
        import platform

        platform.window.console.log(text)


class Page:
    """El teléfono entre la demo y la página que la rodea (web/page/page.js).

    Son variables de la ventana del navegador. La página deja sus pedidos en `demoActions`, separados
    por espacios: una pista ("parque"), un auto ("usual" o "faster"), "pause" o "sensors". La demo deja:
    - `demoReady`: ya dibujó el primer cuadro (la página saca la espera).
    - `demoState`: la carrera en este cuadro (ver `Demo.tell`).

    Viaja como texto (JSON): es lo que se entiende igual de los dos lados. En la compu no hay página
    (`window` es None) y no hace nada.
    """

    def __init__(self, window=None):
        self.window = window
        if window is not None:
            window.demoActions = ""

    def actions(self) -> list[str]:
        """Lo que se pidió con los botones de la página desde el cuadro anterior."""
        asked = str(self.window.demoActions) if self.window else ""
        if asked:
            self.window.demoActions = ""
        return asked.split()

    def tell(self, name: str, what: dict) -> None:
        if self.window:
            setattr(self.window, name, json.dumps(what, separators=(",", ":")))

    def ready(self) -> None:
        if self.window:
            self.window.demoReady = True


class Demo:
    """La demo entera, cuadro por cuadro: el cara a cara, el dibujo y la página.

    Recibe la pantalla donde dibujar y la página (`Page`). `frame(elapsed)` avanza la carrera lo que
    corresponde a esos segundos de reloj, dibuja y le cuenta a la página. No sabe si está en un
    navegador, y por eso se puede probar sin uno.
    """

    def __init__(self, screen: pygame.Surface, page: Page):
        self.screen, self.page = screen, page
        theme.GRASS = theme.GRASS_STRIPE = ROOM
        self.bout = DuelDemo(load_shipped_rivals(CHAMPIONS))
        self.renderers: dict[str, DuelRenderer] = {}  # uno por pista: pinta su fondo una sola vez
        self.clock = SimClock(self.bout.duel.cfg.dt)
        self.show_sensors = False

    def act(self, action: str) -> None:
        """Lo que se pidió. Si no se entiende, no hace nada."""
        if action == "pause":
            self.bout.duel.paused = not self.bout.duel.paused
        elif action == "sensors":
            self.show_sensors = not self.show_sensors
        elif action in CARS:
            self.bout.choose(faster=CARS[action])
        elif action in TRACKS:
            self.bout.choose(action)

    def frame(self, elapsed: float) -> tuple[int, float, float]:
        """Un cuadro. Devuelve cuántos pasos dio y cuánto tardó en correr y en dibujar."""
        actions = self.page.actions()
        for action in actions:
            self.act(action)
        a = time.perf_counter()
        steps = self.clock.steps(elapsed)
        for _ in range(steps):
            self.bout.step()
        b = time.perf_counter()
        # Se dibuja cada cuadro que trajo pasos: con una pantalla de 144 Hz, algunos no traen ninguno.
        if steps or actions:
            self.draw()
        return steps, b - a, time.perf_counter() - b

    def draw(self) -> None:
        duel = self.bout.duel
        if duel.track_name not in self.renderers:
            self.renderers[duel.track_name] = DuelRenderer(self.screen, duel.track, duel.cfg)
        self.renderers[duel.track_name].draw_track(duel, show_sensors=self.show_sensors)
        pygame.display.flip()
        self.tell(duel)
        self.page.ready()

    def tell(self, duel: Duel) -> None:
        """Le cuenta a la página todo lo que escribe alrededor de la pista."""
        cars, n = duel.race.cars, duel.track.n_samples
        standing, verdict = duel.standing(), duel.verdict()
        interval = verdict.interval if verdict else standing.interval
        told = []
        for i, exam in enumerate(duel.exams()):
            car = {
                "at": [round(float(cars.x[i]), 1), round(float(cars.y[i]), 1)],
                "laps": round(exam.laps, 3),
                "times": [round(float(seconds), 2) for seconds in duel.lap_times[i]],
                "out": None if cars.alive[i] or exam.ending == "time" else exam.ending,
                "seconds": round(exam.seconds, 2),  # cuándo salió, si salió
            }
            told.append(car)
        state = {
            "race": self.bout.number,
            "track": duel.track_name,
            "faster": self.bout.faster,
            "paused": duel.paused,
            "sensors": self.show_sensors,
            "time": round(duel.race.time, 2),
            "cars": told,
            "first": None if standing.even else standing.order[0],
            "interval": None if interval is None else round(float(interval), 2),
            # Dónde está el auto de PPO en la vuelta y lo que espera cobrar desde ahí.
            "spot": [duel.commentator.lap, round(duel.commentator.point / n, 4)],
            "expects": round(duel.expected, 1),
            "over": duel.done,
            "winner": verdict.winner if verdict else None,
        }
        self.page.tell("demoState", state)


# Para quien la corre en la compu, sin página: P y F cambian lo que esté.
KEY_ACTIONS = {pygame.K_SPACE: "pause", pygame.K_v: "sensors"}


def key_action(key: int, demo: Demo) -> str | None:
    """Qué pide una tecla. La P y la F piden lo que no está corriendo."""
    if key == pygame.K_p:
        return next(name for name in sorted(TRACKS) if name != demo.bout.duel.track_name)
    if key == pygame.K_f:
        return "usual" if demo.bout.faster else "faster"
    return KEY_ACTIONS.get(key)


def browser_window():
    """La ventana del navegador, o None en la compu."""
    if sys.platform != "emscripten":
        return None
    import platform  # adentro de pygbag, este `platform` es el puente con la página

    return platform.window


async def main() -> None:
    pygame.init()
    cfg = duel_config(*load_shipped_rivals(CHAMPIONS), [])
    # Solo la pista: el panel de la ventana de duel.py acá lo escribe la página.
    screen = pygame.display.set_mode((cfg.window_width - cfg.panel_width, cfg.window_height))
    pygame.display.set_caption("Aprendiendo por premios: el cara a cara")
    demo = Demo(screen, Page(browser_window()))
    meter = SpeedMeter(cfg.dt)
    last = time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN and (action := key_action(event.key, demo)):
                demo.act(action)
        now = time.perf_counter()
        meter.add(*demo.frame(now - last))
        last = now
        await asyncio.sleep(PAUSE)  # le devuelve el control al navegador hasta el próximo cuadro


if __name__ == "__main__":
    asyncio.run(main())
