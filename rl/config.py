"""Las perillas nuevas: las del entorno (cómo se paga el premio) y las de PPO (cómo aprende).

Las perillas del auto (pista, física, sensores, comisario, tiempo de la tanda, semilla) siguen
siendo la `Config` del Proyecto 1. El tamaño del piloto también: es `hidden_neurons`, porque el
piloto es un cerebro del Proyecto 1. Acá van solo las nuevas. Todas se cambian igual, sin tocar
el código, y cada una va sola a su casa:
    python proyectos/p03_refuerzo/drive_reward.py --set max_speed=400 --set crash_penalty=50
    python proyectos/p03_refuerzo/train_ppo.py --set gamma=0.995 --set hidden_neurons=16
"""

import math
from dataclasses import dataclass, fields, replace

from autos.config import Config

# Las palabras que valen para una perilla de sí o no (sin importar mayúsculas).
TRUE_WORDS = ("true", "1", "sí", "si", "yes")
FALSE_WORDS = ("false", "0", "no")

# Qué se paga. "progress": una moneda por pista nueva (el premio bueno). "survival": una por
# cada tic en pista sin chocar, avance o no (el premio mal puesto, para la perilla de la etapa 2).
REWARDS = ("progress", "survival")

# Dónde puede correr PPO: el procesador, la placa de video, o que elija SB3.
DEVICES = ("cpu", "cuda", "auto")
# Las perillas de PPO que cuentan cosas enteras (autos, pasos, capas...): de 1 para arriba.
WHOLE_KNOBS = (
    "n_envs",
    "total_steps",
    "n_steps",
    "batch_size",
    "n_epochs",
    "critic_neurons",
    "critic_layers",
    "exam_every",
)


@dataclass(frozen=True)
class EnvConfig:
    """Las perillas del entorno. frozen=True: nadie puede cambiar una a mitad de un intento."""

    # Cuántas monedas paga cada muestra de pista nueva (8 px). Con 1, lo que junta un auto en un
    # intento es su puntaje del Proyecto 1 contado en muestras: una vuelta al Parque = 360.
    coin_value: float = 1.0
    # Multa extra al chocar. Con 0, chocar igual cuesta: se pierde todo lo que podía seguir ganando.
    crash_penalty: float = 0.0
    # Largar en un punto al azar de la pista en vez de la largada (para probar en la etapa 3).
    random_start: bool = False
    # Cuántos tics de reloj (de 1/60 s) dura cada decisión del piloto. 1 = decide en cada tic,
    # como los cerebros del Proyecto 1.
    action_repeat: int = 1
    # El piloto decide las salidas "crudas" del cerebro (antes de la activación). SB3 las
    # recorta a este rango antes de mandarlas: con 10, tanh y sigmoide ya están a fondo.
    action_limit: float = 10.0
    # Qué se paga (ver REWARDS). Con "survival" el piloto aprende lo que se le paga, no lo que
    # uno quiere: no chocar se logra quedándose quieto.
    reward: str = "progress"

    def __post_init__(self) -> None:
        """Revisa los valores: un 0 o un negativo rompería el premio más tarde y sin avisar."""
        _check_finite(self)
        if self.coin_value <= 0:
            raise ValueError(f'"coin_value" tiene que ser mayor que 0, y llegó {self.coin_value}')
        if self.crash_penalty < 0:
            raise ValueError(
                f'"crash_penalty" no puede ser negativa (sería un premio por chocar), '
                f"y llegó {self.crash_penalty}"
            )
        # bool es un int para Python (True == 1): también se rechaza, igual que un 2.0.
        if type(self.action_repeat) is not int or self.action_repeat < 1:
            raise ValueError(
                f'"action_repeat" es cuántos tics dura cada decisión: un entero de 1 o más, '
                f"y llegó {self.action_repeat!r}"
            )
        if self.action_limit <= 0:
            raise ValueError(
                f'"action_limit" tiene que ser mayor que 0, y llegó {self.action_limit}'
            )
        if self.reward not in REWARDS:
            raise ValueError(
                f'"reward" tiene que ser {" o ".join(REWARDS)}, y llegó "{self.reward}"'
            )

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "EnvConfig | None" = None) -> "EnvConfig":
        """Devuelve una EnvConfig con algunas perillas cambiadas, desde textos "campo=valor".

        Igual que `Config.with_overrides` del Proyecto 1: convierte cada valor al tipo del valor
        de fábrica, y las que no se nombran quedan como en `base`.
        """
        return _with_overrides(cls, pairs, base)


@dataclass(frozen=True)
class PPOConfig:
    """Las perillas de PPO (con los nombres de Stable-Baselines3) y de la práctica.

    Los valores de fábrica son los de SB3, salvo los que se midieron en la etapa 2 (ver
    `experimentos/p03_etapa2.md`): con estos, el piloto de 74 números da vueltas al Parque en
    unos 2 minutos de entrenamiento en el procesador.
    """

    # --- La práctica ---------------------------------------------------------------------
    n_envs: int = 64  # cuántos autos practican juntos en la planilla (64: el punto dulce medido)
    total_steps: int = 2_000_000  # cuántos pasos de práctica en total (sumando todos los autos)
    # Cada ronda: cada auto practica n_steps pasos (64 × 128 = 8.192 pasos en total) y después
    # PPO estudia esa práctica. SB3 trae 2.048, pensado para 1 entorno: con 64 sería una ronda
    # de 131.000 pasos, muy pocas correcciones.
    n_steps: int = 128

    # --- El estudio ----------------------------------------------------------------------
    learning_rate: float = 3e-4  # de qué tamaño es cada corrección (como el `lr` del P2)
    batch_size: int = 1024  # de a cuántos pasos estudia cada corrección (SB3 trae 64)
    n_epochs: int = 10  # cuántas veces repasa la misma práctica antes de tirarla
    clip_range: float = 0.2  # cuánto puede cambiar el piloto en una ronda (de a poco)
    ent_coef: float = 0.0  # premio por seguir dudando (0: la duda baja cuando quiere)
    log_std_init: float = 0.0  # la duda del principio (0 = ruido de tamaño 1 en las salidas crudas)

    # --- Lo que mira hacia adelante ------------------------------------------------------
    # Cuánto valen las monedas que vienen: con 0,99 y 60 decisiones por segundo, mira más o
    # menos 1,5 s adelante. Medido: 0,995 aprende igual de rápido pero se desarma más.
    gamma: float = 0.99
    gae_lambda: float = 0.95  # cuánto confía en el comentarista y cuánto en lo que pasó de verdad

    # --- El comentarista y el examen -----------------------------------------------------
    critic_neurons: int = 64  # neuronas de cada capa del comentarista
    critic_layers: int = 2  # cuántas capas tiene
    exam_every: int = 100_000  # cada cuántos pasos se examina al piloto sin duda (P1, 45 s)
    device: str = "cpu"  # con una red tan chica, el procesador le gana a la placa de video

    def __post_init__(self) -> None:
        _check_finite(self)
        for name in WHOLE_KNOBS:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'"{name}" tiene que ser un entero de 1 o más, y llegó {value!r}')
        for name in ("learning_rate", "clip_range"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f'"{name}" tiene que ser mayor que 0, y llegó {getattr(self, name)}'
                )
        if self.ent_coef < 0:
            raise ValueError(f'"ent_coef" no puede ser negativo, y llegó {self.ent_coef}')
        if not 0 < self.gamma <= 1:
            raise ValueError(f'"gamma" va de 0 (sin incluir) a 1, y llegó {self.gamma}')
        if not 0 <= self.gae_lambda <= 1:
            raise ValueError(f'"gae_lambda" va de 0 a 1, y llegó {self.gae_lambda}')
        if self.batch_size > self.n_envs * self.n_steps:
            raise ValueError(
                f'"batch_size" ({self.batch_size}) no puede ser más que lo que se practica en una '
                f"ronda: n_envs × n_steps = {self.n_envs * self.n_steps}"
            )
        if self.device not in DEVICES:
            raise ValueError(
                f'"device" tiene que ser {", ".join(DEVICES)}, y llegó "{self.device}"'
            )

    @property
    def round_steps(self) -> int:
        """Cuántos pasos se practican en cada ronda, sumando todos los autos."""
        return self.n_envs * self.n_steps

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "PPOConfig | None" = None) -> "PPOConfig":
        """Como `EnvConfig.with_overrides`, para las perillas de PPO."""
        return _with_overrides(cls, pairs, base)


def split_overrides(
    pairs: list[str], kinds: tuple[type, ...] = (Config, EnvConfig)
) -> tuple[list[str], ...]:
    """Reparte los "campo=valor" entre varias clases de perillas, por el nombre.

    Devuelve una lista por clase, en el orden de `kinds`. Así un programa acepta `--set` para
    todas sin que haga falta decir a cuál va cada una (los nombres no se repiten: hay un test).
    """
    names = [{f.name for f in fields(kind)} for kind in kinds]
    split: tuple[list[str], ...] = tuple([] for _ in kinds)
    for pair in pairs:
        name, _ = _split_pair(pair)
        home = next((i for i, known in enumerate(names) if name in known), None)
        if home is None:
            lists = ". ".join(
                f"Las de {kind.__name__}: {', '.join(sorted(known))}"
                for kind, known in zip(kinds, names, strict=True)
            )
            raise ValueError(f'la perilla "{name}" no existe. {lists}')
        split[home].append(pair)
    return split


def _check_finite(cfg) -> None:
    """Que ningún número sea infinito o NaN (los de sí o no y los textos no se miran)."""
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if not math.isfinite(value):
            raise ValueError(f'"{f.name}" tiene que ser un número común, y llegó {value}')


def _with_overrides(cls, pairs: list[str], base):
    """Una copia de `base` (o de la de fábrica) con las perillas de `pairs` cambiadas.

    Convierte cada valor al tipo del valor de fábrica; las que no se nombran quedan como en `base`.
    """
    defaults = cls()
    types = {f.name: type(getattr(defaults, f.name)) for f in fields(cls)}
    changes = {}
    for pair in pairs:
        name, raw = _split_pair(pair)
        if name not in types:
            raise ValueError(f'la perilla "{name}" no existe. Las que hay: {", ".join(types)}')
        changes[name] = _convert(name, raw, types[name])
    return replace(base if base is not None else defaults, **changes)


def _split_pair(pair: str) -> tuple[str, str]:
    if "=" not in pair:
        raise ValueError(f'"{pair}": escribilo como campo=valor, por ejemplo random_start=true')
    name, raw = (part.strip() for part in pair.split("=", 1))
    return name, raw


def _convert(name: str, raw: str, kind: type) -> bool | int | float | str:
    """Convierte el texto al tipo de la perilla. Los sí o no se leen con palabras."""
    if kind is bool:
        word = raw.lower()
        if word in TRUE_WORDS:
            return True
        if word in FALSE_WORDS:
            return False
        raise ValueError(
            f'"{name}" es de sí o no: escribí true o false (o sí y no), y llegó "{raw}"'
        )
    if kind is int:
        # "2_000_000" y "2e6" también valen para los enteros grandes (total_steps).
        try:
            number = float(raw.replace("_", ""))
        except ValueError:
            number = math.nan
        if not number.is_integer():
            raise ValueError(f'"{name}" tiene que ser un número entero, y llegó "{raw}"')
        return int(number)
    try:
        return kind(raw)
    except ValueError:
        what = {float: "un número"}.get(kind, "un texto")
        raise ValueError(f'"{name}" tiene que ser {what}, y llegó "{raw}"') from None
