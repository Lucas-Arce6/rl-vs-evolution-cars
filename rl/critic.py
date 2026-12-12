"""El comentarista, en NumPy: lo que espera cobrar el piloto desde donde está.

Analogía: el comentarista de una carrera. Mira lo mismo que el piloto (los 5 rayos y la
velocidad) y dice cuántas monedas espera que junte en los próximos segundos: mucho en una recta
a fondo, poco frenando antes de una horquilla, casi nada con la pared encima. Las monedas
cercanas pesan más que las lejanas (la perilla `gamma` de PPO).

PPO lo usa para aprender: el piloto aprende de las **sorpresas** (si le fue mejor de lo que
esperaba el comentarista, repite más lo que hizo; si le fue peor, menos). Acá está exportado a
NumPy, para guardarlo con el piloto y mostrarlo en pantalla sin PyTorch.

Por dentro es una red como el cerebro del P1, pero más grande (6 → 64 → 64 → 1): no maneja,
solo opina, así que puede tener más asesores sin romper la comparación con la evolución.
"""

from dataclasses import dataclass

import numpy as np

from autos.config import Config
from rl.config import EnvConfig, PPOConfig

TOP_MARGIN = 1.15  # la escala de la tira, un 15% arriba de lo que espera yendo a fondo


@dataclass(frozen=True, eq=False)
class Critic:
    """Las capas del comentarista. Capa k: `weights[k]` (salidas, entradas) y `biases[k]`.

    Como las planillas del P1: fila = neurona, columna = lo que entra. Todas las capas usan tanh
    menos la última, que da el número tal cual (puede ser cualquiera, no de -1 a 1).
    """

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def __post_init__(self) -> None:
        if not self.weights or len(self.weights) != len(self.biases):
            raise ValueError("el comentarista necesita una planilla y un sesgo por capa")
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            if w.ndim != 2 or b.shape != (w.shape[0],):
                raise ValueError(f"capa {k}: el sesgo no encaja con la planilla {w.shape}")
            if k > 0 and w.shape[1] != self.weights[k - 1].shape[0]:
                raise ValueError(
                    f"capa {k}: recibe {w.shape[1]} números pero la anterior da "
                    f"{self.weights[k - 1].shape[0]}: no encaja"
                )
        if self.weights[-1].shape[0] != 1:
            raise ValueError("la última capa da un solo número: lo que espera cobrar")

    @property
    def n_weights(self) -> int:
        """Cuántos números tiene (pesos y sesgos)."""
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases, strict=True))

    def value(self, obs: np.ndarray) -> np.ndarray:
        """Lo que espera cobrar cada auto desde donde está: (N,).

        obs: (N, I) lo que ve cada auto, como lo recibe el piloto.
        """
        h = np.asarray(obs, dtype=float)
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            h = np.tanh(h @ w.T + b)
        return (h @ self.weights[-1].T + self.biases[-1])[:, 0]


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
