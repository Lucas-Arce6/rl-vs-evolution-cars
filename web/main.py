# /// script
# dependencies = ["numpy"]
# ///
r"""La demo web: el cara a cara en el navegador, con pygbag (Python en WebAssembly).

Es la ventana de duel.py con lo que el navegador no tiene y una tecla más:
- **Sin PyTorch:** el cara a cara solo necesita los 74 números de cada rival y el comentarista
  (cuentas de NumPy). Entrenar a PPO sí necesita PyTorch, y eso no corre en el navegador: la demo
  viaja con los dos rivales ya hechos (`champions/`).
- **Sola:** al terminar una tanda, el resultado queda `HOLD_RESULT` segundos y sigue la otra
  pista. Quien abre el link y no toca nada igual ve las dos.
- **F = auto más rápido** (`FASTER`): el mismo mundo para los dos, pero con `max_speed=360` en
  vez de 320. Chocan en la curva donde el comentarista ya se preocupaba.
- **Sin Esc** (la pestaña no se cierra) y sin archivos (no graba nada).

El bucle es `async` porque el navegador necesita que le devuelvan el control en cada cuadro: el
`await asyncio.sleep(0)` es "dibujá esto y avisame cuando toque el próximo cuadro". El reloj de la
carrera va separado del de la pantalla (SimClock, el mismo de la demo del P1): si un cuadro tardó
el doble, se simulan dos pasos y se dibuja una vez.

Armarla y probarla (desde neural_networks, con .venv):
    python proyectos/p03_refuerzo/web/build.py           # arma build/web (lo que se sube)
    python proyectos/p03_refuerzo/web/build.py --serve   # y la sirve en http://localhost:8000
En la compu, sin navegador (para comparar):
    python proyectos/p03_refuerzo/web/main.py
"""

import asyncio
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

from autos.storage import load_champion
from rl.duel import Duel, Rival, duel_config, rival_from_champion, rival_from_pilot
from rl.render_duel import DuelRenderer
from rl.storage import load_pilot

FASTER = ["max_speed=360"]  # la tecla F: el auto más rápido, para los dos
HOLD_RESULT = 8.0  # segundos que queda el resultado antes de pasar a la otra pista
SHIPPED_NOTE = "Elegidos de corridas de 20 h de manejo"
WEB_KEYS = [
    (["P"], "otra pista"),
    (["R"], "largar de nuevo"),
    (["F"], "auto más rápido"),
    (["Espacio"], "pausa"),
    (["V", "C"], "rayos y checkpoints"),
]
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
    """El cara a cara que se maneja solo, más lo que hacen las teclas.

    Analogía: la pantalla de un bar que pasa una carrera tras otra. Si nadie toca nada, termina,
    deja el resultado un rato y pasa la siguiente. Si alguien agarra el control remoto (P, R, F,
    Espacio), manda él.

    Perilla: `HOLD_RESULT` (cuánto queda el resultado) y `FASTER` (qué cambia la F).
    """

    def __init__(self, rivals: tuple[Rival, Rival], track_name: str = "parque"):
        self.rivals = rivals
        self.faster = False
        self.duel = Duel(rivals, self._config(), track_name)
        self.held = 0  # pasos que lleva el resultado en pantalla

    def _config(self):
        return duel_config(*self.rivals, FASTER if self.faster else [])

    @property
    def note(self) -> str:
        """El renglón del panel debajo del título: de dónde salen, o con qué auto corren."""
        if not self.faster:
            return SHIPPED_NOTE
        learned = self.rivals[0].cfg.max_speed
        return f"Auto más rápido: {self.duel.cfg.max_speed:g} px/s en vez de {learned:g}"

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
            self.next_track()

    def restart(self) -> None:
        """R: a la largada en la misma pista."""
        self.duel.start()
        self.held = 0

    def next_track(self) -> None:
        """P (o la cuenta del resultado): la otra pista."""
        self.duel.next_track()
        self.held = 0

    def toggle_faster(self) -> None:
        """F: una tanda nueva en la misma pista, con el auto más rápido (o de nuevo el de
        siempre). Si estaba en pausa, sigue en pausa."""
        paused = self.duel.paused
        self.faster = not self.faster
        self.duel = Duel(self.rivals, self._config(), self.duel.track_name)
        self.duel.paused = paused
        self.held = 0

    def toggle_pause(self) -> None:
        self.duel.paused = not self.duel.paused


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


async def main() -> None:
    demo = DuelDemo(load_shipped_rivals(CHAMPIONS))
    cfg = demo.duel.cfg
    pygame.init()
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Aprendiendo por premios: el cara a cara")
    renderers: dict[str, DuelRenderer] = {}  # uno por pista: cada uno pinta su fondo una vez
    clock = SimClock(cfg.dt)
    meter = SpeedMeter(cfg.dt)
    show_checkpoints, show_sensors = False, False

    last = time.perf_counter()
    while True:
        changed = False  # si se tocó una tecla, hay que dibujar aunque no toque ningún paso
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                changed = True
                if event.key == pygame.K_p:
                    demo.next_track()
                elif event.key == pygame.K_r:
                    demo.restart()
                elif event.key == pygame.K_f:
                    demo.toggle_faster()
                elif event.key == pygame.K_SPACE:
                    demo.toggle_pause()
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        now = time.perf_counter()
        steps = clock.steps(now - last)
        last = now
        a = time.perf_counter()
        for _ in range(steps):
            demo.step()
        b = time.perf_counter()
        # Se dibuja cada cuadro que trajo pasos (con una pantalla de 144 Hz, algunos no traen
        # ninguno) o en el que se tocó una tecla.
        if changed or steps:
            duel = demo.duel
            if duel.track_name not in renderers:
                renderers[duel.track_name] = DuelRenderer(screen, duel.track, cfg, WEB_KEYS)
            renderers[duel.track_name].draw(duel, demo.note, show_checkpoints, show_sensors)
            pygame.display.flip()
        c = time.perf_counter()
        meter.add(steps, b - a, c - b)
        await asyncio.sleep(PAUSE)  # le devuelve el control al navegador hasta el próximo cuadro


if __name__ == "__main__":
    asyncio.run(main())
