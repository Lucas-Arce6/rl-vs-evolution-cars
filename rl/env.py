"""El entorno de un auto, en el formato estándar de Gymnasium.

Analogía: un enchufe con la forma que usa toda la industria. Gymnasium define cómo se habla con
un "mundo" donde aprende un agente: `reset()` lo larga y devuelve lo que ve; `step(acción)`
avanza un paso y devuelve lo que ve ahora, el premio, si el intento terminó y si se cortó por
tiempo. Cualquier librería de aprendizaje por refuerzo (Stable-Baselines3, entre otras) sabe
enchufarse a algo con esa forma.

Adentro no hay nada nuevo: es `Episodes` (los intentos del Proyecto 1) con un solo auto.
- Ve: los 5 rayos y la velocidad, de 0 a 1, lo mismo que un cerebro del Proyecto 1.
- Decide: volante y pedal "crudos" (antes de aplastarlos). El entorno los aplasta como el
  Proyecto 1 y **no los recorta**: SB3 ya los recorta a ±`action_limit` antes de mandarlos.

No dibuja: para mirarlo está `render_reward.py` (y, desde la etapa 2, la ventana de práctica).
"""

from typing import Any, ClassVar

import gymnasium
import numpy as np
from gymnasium import spaces

from autos.brain import n_inputs
from autos.config import Config
from autos.track import Track
from rl.config import EnvConfig
from rl.episodes import Episodes


def observation_space(cfg: Config) -> spaces.Box:
    """Lo que ve el piloto: un número de 0 a 1 por rayo, más la velocidad."""
    return spaces.Box(0.0, 1.0, (n_inputs(cfg),), np.float32)


def action_space(env_cfg: EnvConfig) -> spaces.Box:
    """Lo que decide el piloto: volante y pedal crudos, de -action_limit a +action_limit."""
    limit = env_cfg.action_limit
    return spaces.Box(-limit, limit, (2,), np.float32)


class CarEnv(gymnasium.Env):
    """Un auto del Proyecto 1 que cobra monedas por avanzar. Ver el docstring del módulo."""

    metadata: ClassVar[dict] = {"render_modes": [], "render_fps": 60}

    def __init__(
        self,
        cfg: Config | None = None,
        env_cfg: EnvConfig | None = None,
        render_mode: str | None = None,
    ):
        if render_mode is not None:
            raise ValueError("este entorno no dibuja: para mirarlo, usá drive_reward.py")
        self.cfg = cfg or Config()
        self.env_cfg = env_cfg or EnvConfig()
        self.render_mode = render_mode
        self.track = Track.from_name(self.cfg.track_name, self.cfg)
        self.observation_space = observation_space(self.cfg)
        self.action_space = action_space(self.env_cfg)
        # El sorteo de las largadas al azar es el de Gymnasium (`np_random`): así `reset(seed=)`
        # da siempre la misma largada para la misma semilla.
        self.episodes = Episodes(1, self.track, self.cfg, self.env_cfg, self.np_random)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.episodes.rng = self.np_random
        obs = self.episodes.reset_rows(np.ones(1, dtype=bool))
        return obs[0].astype(np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        raw = np.asarray(action, dtype=float).reshape(1, 2)  # sin recortar: ver el docstring
        result = self.episodes.step(raw)
        info = {
            "crashed": bool(result.crashed[0]),
            "stalled": bool(result.stalled[0]),
            "coins": float(self.episodes.coins[0]),
            "best_lap": float(self.episodes.best_lap[0]),
            "laps": float(self.episodes.laps[0]),
        }
        return (
            result.obs[0].astype(np.float32),
            float(result.reward[0]),
            bool(result.terminated[0]),
            bool(result.truncated[0]),
            info,
        )
