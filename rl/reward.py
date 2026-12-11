"""El premio: una moneda por cada pedacito de pista nueva, pagada en cada tic.

Analogía: la evolución del Proyecto 1 le pone **una nota al final** de cada tanda a cada cerebro
(hasta dónde llegó). Acá se paga lo mismo, pero **de a poquito**: cada vez que el auto pisa una
muestra de pista (8 px) que nunca había pisado en este intento, cobra una moneda. Lo que junta en
un intento entero es su puntaje del Proyecto 1.

Por qué no se puede hacer trampa: se mira `best_progress`, lo más lejos que llegó en orden.
Ir para atrás no lo baja, y volver a pasar por donde ya pasó no lo sube. Dar vueltas en círculo
o quedarse quieto paga 0 (y el comisario lo saca a los 5 s).
"""

import numpy as np

from rl.config import EnvConfig


def coins_for(
    previous_best: np.ndarray, best: np.ndarray, crashed: np.ndarray, env_cfg: EnvConfig
) -> np.ndarray:
    """Las monedas de un tic para cada auto: (N,).

    previous_best, best: lo más lejos que llegó cada auto antes y después del tic (muestras).
    crashed: (N,) True si chocó en este tic: paga la multa `crash_penalty` (0 de fábrica).
    """
    new_track = (best - previous_best) * env_cfg.coin_value
    return new_track - env_cfg.crash_penalty * np.asarray(crashed, dtype=float)
