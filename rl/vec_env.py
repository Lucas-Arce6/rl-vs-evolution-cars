"""La planilla de muchos autos: N intentos a la vez, en el formato que usa Stable-Baselines3.

Analogía: en vez de N alumnos practicando cada uno en su pista (N entornos sueltos, uno detrás
del otro), una sola pista grande con N autos andando a la vez. Las cuentas de todos se hacen
juntas con NumPy, que es lo que el Proyecto 1 ya hacía con la población: 16 autos juntos dan
unas 6 veces más pasos por segundo que 16 sueltos.

Para SB3 es un `VecEnv`: recibe N acciones, devuelve N observaciones, N premios y N "terminó".
Cuando el intento de un auto termina, SB3 espera dos cosas:
- en su `info`, lo último que vio antes de terminar (`terminal_observation`) y si fue por
  tiempo (`TimeLimit.truncated`): no es lo mismo chocar que quedarse sin tiempo;
- que ese auto ya haya largado de nuevo solo: la observación que se devuelve es la de la largada.

Largando en la línea, da exactamente lo mismo que N `CarEnv` sueltos (hay un test que lo compara
paso a paso). Con `random_start`, no: la planilla sortea todas las largadas con una sola semilla,
y cada `CarEnv` con la suya.
"""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from autos.config import Config
from autos.track import Track
from rl.config import EnvConfig
from rl.env import action_space, observation_space
from rl.episodes import Episodes


class CarsVecEnv(VecEnv):
    """N autos del Proyecto 1 cobrando monedas a la vez. Ver el docstring del módulo."""

    def __init__(
        self,
        n_envs: int,
        cfg: Config | None = None,
        env_cfg: EnvConfig | None = None,
        seed: int | None = None,
    ):
        """seed: la del sorteo de las largadas al azar. Sin ella, la `seed` de la Config."""
        self.cfg = cfg or Config()
        self.env_cfg = env_cfg or EnvConfig()
        self.track = Track.from_name(self.cfg.track_name, self.cfg)
        self.episodes = Episodes(
            n_envs,
            self.track,
            self.cfg,
            self.env_cfg,
            np.random.default_rng(self.cfg.seed if seed is None else seed),
        )
        self._actions = np.zeros((n_envs, 2))
        # SB3 pregunta por render_mode al crear la planilla: tiene que existir antes.
        self.render_mode = None
        super().__init__(n_envs, observation_space(self.cfg), action_space(self.env_cfg))

    def reset(self) -> np.ndarray:
        """Larga todos los autos de nuevo. Si SB3 pidió una semilla (`seed`), la usa para el
        sorteo de las largadas al azar: misma semilla, mismas largadas."""
        if self._seeds[0] is not None:
            self.episodes.rng = np.random.default_rng(self._seeds[0])
        self._reset_seeds()
        self._reset_options()
        obs = self.episodes.reset_rows(np.ones(self.num_envs, dtype=bool))
        return obs.astype(np.float32)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=float).reshape(self.num_envs, 2)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Un paso para todos. Los que terminan vuelven a largar solos (ver el docstring)."""
        episodes = self.episodes
        result = episodes.step(self._actions)  # crudas y sin recortar, como CarEnv
        obs = result.obs.astype(np.float32)
        dones = result.terminated | result.truncated
        # Los números de NumPy pasan a números de Python de una vez por array, no uno por uno.
        crashed, stalled = result.crashed.tolist(), result.stalled.tolist()
        coins, best_lap = episodes.coins.tolist(), episodes.best_lap.tolist()
        laps = episodes.laps.tolist()
        infos: list[dict[str, Any]] = [
            {
                "crashed": crashed[i],
                "stalled": stalled[i],
                "coins": coins[i],
                "best_lap": best_lap[i],
                "laps": laps[i],
            }
            for i in range(self.num_envs)
        ]
        if dones.any():
            for i in np.flatnonzero(dones):
                infos[i]["terminal_observation"] = obs[i].copy()
                infos[i]["TimeLimit.truncated"] = bool(
                    result.truncated[i] and not result.terminated[i]
                )
            # Solo los que terminaron vuelven a largar (y solo a ellos se los mira de nuevo).
            obs[dones] = episodes.reset_rows(dones)
        return obs, result.reward.astype(np.float32), dones, infos

    def close(self) -> None:
        """No hay nada que cerrar: ni ventanas ni procesos aparte."""

    # Lo que sigue es lo que SB3 le puede preguntar a cada entorno de la planilla. Acá no hay
    # entornos separados: es una sola planilla, así que se responde por ella.

    def get_attr(self, attr_name: str, indices: Iterable[int] | int | None = None) -> list[Any]:
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(
        self, attr_name: str, value: Any, indices: Iterable[int] | int | None = None
    ) -> None:
        setattr(self, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args,
        indices: Iterable[int] | int | None = None,
        **method_kwargs,
    ) -> list[Any]:
        raise NotImplementedError(
            f'la planilla no tiene entornos separados donde llamar a "{method_name}": '
            "es una sola simulación con todos los autos (usá el atributo episodes)"
        )

    def env_is_wrapped(
        self, wrapper_class: type, indices: Iterable[int] | int | None = None
    ) -> Sequence[bool]:
        return [False for _ in self._get_indices(indices)]
