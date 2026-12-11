"""Guardar y cargar el piloto de PPO, con el formato del campeón del Proyecto 1.

Analogía: la libreta del campeón del P1 con una hoja más. Tiene lo mismo que la del P1 (los 74
números del cerebro y con qué auto aprendió) y, además, al comentarista, las perillas del premio
y de PPO, y cuánta práctica llevaba. El `champion.py` del P1 la puede abrir sin cambiarle nada:
lee solo lo suyo (en "generación" va la ronda de PPO y en "puntaje", las vueltas del examen).

Formato: un `.npz` de NumPy, sin pickle (`allow_pickle=False`), como el del P1. No necesita
PyTorch: el piloto guardado maneja con el código del P1.
"""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from autos.brain import Brains
from autos.config import Config
from autos.storage import ARRAYS, load_champion
from rl.config import EnvConfig, PPOConfig
from rl.critic import Critic

KIND = "ppo"  # la marca que distingue la libreta de un piloto de la de un campeón del P1


@dataclass(frozen=True)
class Pilot:
    """El piloto de PPO guardado: un cerebro del P1, su comentarista y cómo aprendió.

    brains: el piloto (Brains con N = 1), sin la duda: maneja siempre igual.
    critic: el comentarista, en NumPy.
    cfg, env_cfg, ppo_cfg: las perillas del auto, del premio y de PPO con las que aprendió.
    round: en qué ronda de PPO se lo examinó (la "generación" para el P1).
    steps: cuántos pasos de práctica llevaba (sumando todos los autos de la planilla).
    driving_seconds: cuántos segundos de manejo llevaba (la medida de la etapa 3).
    laps, best_lap: cómo le fue en su examen sin duda (45 s en la Race del P1).
    """

    brains: Brains
    critic: Critic
    cfg: Config
    env_cfg: EnvConfig
    ppo_cfg: PPOConfig
    round: int
    steps: int
    driving_seconds: float
    laps: float
    best_lap: float

    def __post_init__(self) -> None:
        if len(self.brains) != 1:
            raise ValueError(f"un piloto es un solo cerebro, y llegaron {len(self.brains)}")


def save_pilot(path: Path, pilot: Pilot) -> None:
    """Guarda el piloto en `path` (crea la carpeta). Si se corta a mitad, el anterior queda sano."""
    info = {
        "kind": KIND,
        # Lo que lee el P1 (autos/storage.py), con sus mismos nombres.
        "generation": pilot.round,
        "score": pilot.laps,
        "best_lap": pilot.best_lap if math.isfinite(pilot.best_lap) else None,
        "config": asdict(pilot.cfg),
        # Lo nuevo.
        "env_config": asdict(pilot.env_cfg),
        "ppo_config": asdict(pilot.ppo_cfg),
        "steps": pilot.steps,
        "driving_seconds": pilot.driving_seconds,
    }
    arrays = {name: getattr(pilot.brains, name) for name in ARRAYS}
    for k, (w, b) in enumerate(zip(pilot.critic.weights, pilot.critic.biases, strict=True)):
        arrays[f"critic_w{k}"] = w
        arrays[f"critic_b{k}"] = b
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez(file, info=np.array(json.dumps(info, ensure_ascii=False)), **arrays)
    temporary.replace(path)


def load_pilot(path: Path) -> Pilot:
    """Carga un piloto guardado con `save_pilot`. El cerebro lo lee el cargador del P1."""
    if not path.exists():
        raise FileNotFoundError(
            f"no hay ningún piloto en {path}. Entrená uno primero: "
            "python proyectos/p03_refuerzo/train_ppo.py --headless"
        )
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["info"]))
        if info.get("kind") != KIND:
            raise ValueError(
                f"{path} es un campeón de la evolución (Proyecto 1), no un piloto de PPO: "
                "abrilo con autos.storage.load_champion"
            )
        layers = sum(1 for name in data.files if name.startswith("critic_w"))
        critic = Critic(
            weights=[data[f"critic_w{k}"] for k in range(layers)],
            biases=[data[f"critic_b{k}"] for k in range(layers)],
        )
    champion = load_champion(path)  # el cerebro y la Config, exactamente como los lee el P1
    return Pilot(
        brains=champion.brains,
        critic=critic,
        cfg=champion.cfg,
        env_cfg=_known(EnvConfig, info["env_config"]),
        ppo_cfg=_known(PPOConfig, info["ppo_config"]),
        round=champion.generation,
        steps=int(info["steps"]),
        driving_seconds=float(info["driving_seconds"]),
        laps=champion.score,
        best_lap=champion.best_lap,
    )


def _known(cls, saved: dict):
    """Solo las perillas que la clase conoce hoy: si después se suma una, toma la de fábrica."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in saved.items() if k in names})
