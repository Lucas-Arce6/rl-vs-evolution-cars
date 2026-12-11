"""Entrenar con PPO: practicar, estudiar, y llevar la libreta de cada ronda.

Es el único lugar del proyecto (junto con `train_ppo.py`) que usa PyTorch y Stable-Baselines3.

Cómo aprende PPO, en criollo: alterna **practicar** y **estudiar**.
1. Practicar: los 64 autos de la planilla manejan `n_steps` pasos cada uno con el piloto de
   ahora, **dudando** (a lo que decide le suma ruido, para probar cosas nuevas). Se anota todo:
   lo que vio, lo que hizo, lo que cobró y lo que esperaba el comentarista.
2. Estudiar: repasa esa práctica `n_epochs` veces. Donde le fue **mejor de lo que esperaba el
   comentarista** (una sorpresa buena), el piloto se corrige para hacer más seguido eso; donde
   le fue peor, menos. Corrige **de a poco** (`clip_range`): no lo deja cambiar mucho de golpe,
   como el `mutation_strength` de la evolución. Y corrige al comentarista para que la próxima
   adivine mejor. Después tira la práctica y vuelve a 1.

Cada vuelta de 1 y 2 es una **ronda**. La libreta (`Coach`) anota cómo viene cada ronda y, cada
tanto, examina al piloto sin duda (en la tanda del P1) y guarda al mejor.
"""

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecMonitor
from torch import nn

from autos.brain import Brains
from autos.config import Config
from autos.track import Track
from rl.config import EnvConfig, PPOConfig
from rl.critic import Critic
from rl.evaluation import Exam, take_exam
from rl.storage import Pilot, save_pilot
from rl.vec_env import CarsVecEnv

RECENT_ATTEMPTS = 100  # el promedio de la libreta mira los últimos 100 intentos (como SB3)


def build_model(cfg: Config, env_cfg: EnvConfig, ppo_cfg: PPOConfig) -> PPO:
    """El PPO de SB3 sobre la planilla de autos, con el piloto del tamaño del cerebro del P1.

    - El piloto: `hidden_neurons` neuronas (8 de fábrica) → volante y pedal crudos.
    - El comentarista: `critic_layers` capas de `critic_neurons` → lo que espera cobrar.
    - `VecMonitor` anota cuánto juntó cada intento (sin él SB3 no ve los intentos).
    - Las observaciones no se normalizan: ya van de 0 a 1, y así el piloto es un cerebro del P1.
    """
    env = VecMonitor(CarsVecEnv(ppo_cfg.n_envs, cfg, env_cfg))
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=ppo_cfg.learning_rate,
        n_steps=ppo_cfg.n_steps,
        batch_size=ppo_cfg.batch_size,
        n_epochs=ppo_cfg.n_epochs,
        gamma=ppo_cfg.gamma,
        gae_lambda=ppo_cfg.gae_lambda,
        clip_range=ppo_cfg.clip_range,
        ent_coef=ppo_cfg.ent_coef,
        policy_kwargs={
            "net_arch": {
                "pi": [cfg.hidden_neurons],
                "vf": [ppo_cfg.critic_neurons] * ppo_cfg.critic_layers,
            },
            "activation_fn": nn.Tanh,  # la de los asesores del cerebro del P1
            "log_std_init": ppo_cfg.log_std_init,
        },
        device=ppo_cfg.device,
        seed=cfg.seed,
        verbose=0,
    )


def cars_env(model: PPO) -> CarsVecEnv:
    """La planilla de autos que hay debajo del VecMonitor."""
    return model.get_env().unwrapped


def _numbers(tensor) -> np.ndarray:
    """De PyTorch a NumPy: una copia en float64, como los cerebros del P1."""
    return tensor.detach().cpu().numpy().astype(np.float64)


def export_pilot(model: PPO) -> Brains:
    """El piloto de PPO como un cerebro del P1 (N = 1): los mismos 74 números, sin la duda."""
    hidden = model.policy.mlp_extractor.policy_net[0]  # Linear(6 → 8), seguida de tanh
    output = model.policy.action_net  # Linear(8 → 2): volante y pedal crudos
    return Brains(
        hidden_w=_numbers(hidden.weight)[None],
        hidden_b=_numbers(hidden.bias)[None],
        output_w=_numbers(output.weight)[None],
        output_b=_numbers(output.bias)[None],
    )


def export_critic(model: PPO) -> Critic:
    """El comentarista de PPO, en NumPy."""
    layers = [m for m in model.policy.mlp_extractor.value_net if isinstance(m, nn.Linear)]
    layers.append(model.policy.value_net)
    return Critic(
        weights=[_numbers(layer.weight) for layer in layers],
        biases=[_numbers(layer.bias) for layer in layers],
    )


def doubt(model: PPO) -> np.ndarray:
    """La duda del piloto: el tamaño del ruido que le suma al volante y al pedal crudos."""
    return np.exp(_numbers(model.policy.log_std))


@dataclass(frozen=True)
class Round:
    """Lo que anota la libreta al final de la práctica de cada ronda.

    number: 1 = la primera.
    steps: pasos de práctica hasta ahora (sumando todos los autos).
    driving_seconds: segundos de manejo hasta ahora (sumando todos los autos en pista).
    wall_seconds: segundos de reloj desde que empezó el entrenamiento.
    attempts: intentos terminados hasta ahora.
    mean_coins, mean_laps: el promedio de los últimos 100 intentos (practicando, con duda). NaN
        si todavía no terminó ninguno.
    doubt: la duda de volante y pedal al final de la ronda.
    exam: el examen sin duda de esta ronda (None si no le tocaba).
    """

    number: int
    steps: int
    driving_seconds: float
    wall_seconds: float
    attempts: int
    mean_coins: float
    mean_laps: float
    doubt: tuple[float, float]
    exam: Exam | None


class Coach(BaseCallback):
    """La libreta del entrenamiento: cuenta los intentos, examina y guarda al mejor piloto.

    Es un callback de SB3: PPO le avisa en cada paso de práctica (`_on_step`), al empezar a
    practicar (`_on_rollout_start`) y al terminar la práctica, justo antes de estudiar
    (`_on_rollout_end`).

    rounds: una `Round` por ronda terminada (su examen es el de antes de estudiar).
    final: cómo quedó al final, después del último estudio (None hasta `final_exam`).
    best: el mejor piloto examinado hasta ahora (más vueltas; a igualdad, vuelta más rápida).
    studying: True mientras estudia (entre el fin de una práctica y el principio de la otra).
    """

    def __init__(
        self,
        cfg: Config,
        env_cfg: EnvConfig,
        ppo_cfg: PPOConfig,
        save_path: Path | None = None,
        on_round: Callable[[Round], None] | None = None,
    ):
        super().__init__()
        self.cfg, self.env_cfg, self.ppo_cfg = cfg, env_cfg, ppo_cfg
        self.save_path = save_path
        self.on_round = on_round
        self.track = Track.from_name(cfg.track_name, cfg)
        self.rounds: list[Round] = []
        self.final: Round | None = None
        self.best: Pilot | None = None
        self.studying = False
        self.attempts = 0
        self._recent: deque[tuple[float, float]] = deque(maxlen=RECENT_ATTEMPTS)
        self._next_exam = ppo_cfg.exam_every
        self._start = time.perf_counter()

    def _on_training_start(self) -> None:
        self._start = time.perf_counter()

    def _on_rollout_start(self) -> None:
        self.studying = False

    def _on_step(self) -> bool:
        """Anota los intentos que terminaron en este paso: monedas y vueltas de cada uno."""
        infos = self.locals["infos"]
        for i in np.flatnonzero(self.locals["dones"]):
            self.attempts += 1
            self._recent.append((infos[i]["coins"], infos[i]["laps"]))
        return True

    def _on_rollout_end(self) -> None:
        """Terminó la práctica de la ronda: se anota y, si le toca, se examina al piloto."""
        self.studying = True
        number = len(self.rounds) + 1
        exam = None
        if self.num_timesteps >= self._next_exam:
            exam = self.examine(number)
            while self._next_exam <= self.num_timesteps:
                self._next_exam += self.ppo_cfg.exam_every
        entry = self._snapshot(number, exam)
        self.rounds.append(entry)
        if self.on_round is not None:
            self.on_round(entry)

    @property
    def driving_seconds(self) -> float:
        """Segundos de manejo hasta ahora: el tiempo en pista de todos los autos sumado."""
        return cars_env(self.model).episodes.driving_seconds

    def examine(self, number: int) -> Exam:
        """Examina al piloto de ahora sin duda y, si es el mejor, lo guarda."""
        brains = export_pilot(self.model)
        exam = take_exam(brains, self.cfg, self.track)
        if self.best is None or (exam.laps, -exam.best_lap) > (self.best.laps, -self.best.best_lap):
            self.best = Pilot(
                brains=brains,
                critic=export_critic(self.model),
                cfg=self.cfg,
                env_cfg=self.env_cfg,
                ppo_cfg=self.ppo_cfg,
                round=number,
                steps=self.num_timesteps,
                driving_seconds=self.driving_seconds,
                laps=exam.laps,
                best_lap=exam.best_lap,
            )
            if self.save_path is not None:
                save_pilot(self.save_path, self.best)
        return exam

    def _snapshot(self, number: int, exam: Exam | None) -> Round:
        """Lo que se anota en la libreta ahora: pasos, horas, intentos, duda y el examen."""
        recent = np.array(self._recent) if self._recent else np.full((1, 2), math.nan)
        steer, pedal = doubt(self.model)
        return Round(
            number=number,
            steps=self.num_timesteps,
            driving_seconds=self.driving_seconds,
            wall_seconds=time.perf_counter() - self._start,
            attempts=self.attempts,
            mean_coins=float(recent[:, 0].mean()),
            mean_laps=float(recent[:, 1].mean()),
            doubt=(float(steer), float(pedal)),
            exam=exam,
        )

    def final_exam(self) -> Round:
        """El examen después del último estudio, anotado aparte en `final`.

        El examen de cada ronda es de antes de estudiar: este es el único del piloto que
        queda. Si la ventana cortó a mitad de una práctica, cuenta también esa práctica.
        """
        number = len(self.rounds)
        self.final = self._snapshot(number, self.examine(number))
        return self.final


def train(
    cfg: Config,
    env_cfg: EnvConfig,
    ppo_cfg: PPOConfig,
    save_path: Path | None = None,
    zip_path: Path | None = None,
    watchers: Callable[[Coach], Sequence[BaseCallback]] | None = None,
    on_round: Callable[[Round], None] | None = None,
) -> Coach:
    """Entrena `total_steps` pasos y devuelve la libreta (con el modelo en `coach.model`).

    save_path: dónde guardar al mejor piloto examinado (cada vez que mejora), o None.
    zip_path: dónde guardar el modelo entero de SB3 al final (para seguir entrenando), o None.
    watchers: arma otros callbacks de SB3 que miran la libreta (la ventana de práctica). Van
        antes que la libreta: el cartel de estudiar aparece antes del examen. Si uno corta el
        entrenamiento, se examina y se guarda igual.
    on_round: se llama con cada ronda terminada (para imprimir una línea).
    """
    model = build_model(cfg, env_cfg, ppo_cfg)
    coach = Coach(cfg, env_cfg, ppo_cfg, save_path, on_round)
    others = list(watchers(coach)) if watchers is not None else []
    model.learn(ppo_cfg.total_steps, callback=CallbackList([*others, coach]))
    coach.final_exam()
    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(zip_path)
    return coach
