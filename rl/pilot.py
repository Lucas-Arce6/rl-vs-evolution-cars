"""El piloto de PPO es un cerebro del Proyecto 1: las mismas cuentas, los mismos 74 números.

Analogía: el comité de asesores del Proyecto 1 (8 asesores que opinan, 2 decisores que mueven
volante y pedal). La única diferencia es dónde se "aplasta" la decisión:
- en el Proyecto 1, el cerebro mismo aplica tanh al volante y la sigmoide al pedal;
- acá, el piloto entrega las decisiones "crudas" (antes de aplastarlas) y el entorno las aplasta
  con las mismas funciones del Proyecto 1.
Así, lo que aprenda PPO se puede guardar como un cerebro del Proyecto 1 y correr con su código.
"""

import numpy as np

from autos.brain import PEDAL, PEDAL_ACTIVATION, STEER, Brains, tanh
from autos.config import Config


def raw_outputs(brains: Brains, inputs: np.ndarray) -> np.ndarray:
    """Las decisiones crudas de cada cerebro, antes de la activación: (N, 2).

    inputs: (N, I) lo que ve cada auto (ver `autos.brain.brain_inputs`).
    Es la misma cuenta que `Brains.think`, escrita igual, para que dé idéntico bit a bit.
    """
    hidden = tanh((brains.hidden_w @ inputs[:, :, None])[:, :, 0] + brains.hidden_b)
    return (brains.output_w @ hidden[:, :, None])[:, :, 0] + brains.output_b


def controls(raw: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """De decisiones crudas a volante y pedal, como lo hace `Brains.think`: (steer, pedal).

    El volante con tanh (-1 a 1) y el pedal con la activación de la perilla
    `pedal_activation` (sigmoide de fábrica: 0 a 1). Nada se recorta: si llega un 50 crudo,
    el pedal queda a fondo, igual que en el Proyecto 1.
    """
    steer = tanh(raw[:, STEER])
    pedal = PEDAL_ACTIVATION[cfg.pedal_activation](raw[:, PEDAL])
    return steer, pedal
