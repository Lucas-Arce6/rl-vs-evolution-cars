"""Las perillas del entorno: cómo se paga el premio y cómo empieza cada intento.

Las perillas del auto (pista, física, sensores, comisario, tiempo de la tanda) siguen siendo la
`Config` del Proyecto 1. Acá van solo las nuevas, las del aprendizaje por premios. Las dos se
cambian igual, sin tocar el código:
    python proyectos/p03_refuerzo/drive_reward.py --set max_speed=400 --set crash_penalty=50
"""

import math
from dataclasses import dataclass, fields, replace

from autos.config import Config

# Las palabras que valen para una perilla de sí o no (sin importar mayúsculas).
TRUE_WORDS = ("true", "1", "sí", "si", "yes")
FALSE_WORDS = ("false", "0", "no")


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

    def __post_init__(self) -> None:
        """Revisa los valores: un 0 o un negativo rompería el premio más tarde y sin avisar."""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool):
                continue
            if not math.isfinite(value):
                raise ValueError(f'"{f.name}" tiene que ser un número común, y llegó {value}')
        if self.coin_value <= 0:
            raise ValueError(f'"coin_value" tiene que ser mayor que 0, y llegó {self.coin_value}')
        if self.crash_penalty < 0:
            raise ValueError(
                f'"crash_penalty" no puede ser negativa (sería un premio por chocar), '
                f"y llegó {self.crash_penalty}"
            )
        if self.action_repeat < 1:
            raise ValueError(
                f'"action_repeat" es cuántos tics dura cada decisión: 1 o más, '
                f"y llegó {self.action_repeat}"
            )
        if self.action_limit <= 0:
            raise ValueError(
                f'"action_limit" tiene que ser mayor que 0, y llegó {self.action_limit}'
            )

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "EnvConfig | None" = None) -> "EnvConfig":
        """Devuelve una EnvConfig con algunas perillas cambiadas, desde textos "campo=valor".

        Igual que `Config.with_overrides` del Proyecto 1: convierte cada valor al tipo del valor
        de fábrica, y las que no se nombran quedan como en `base`.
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


def split_overrides(pairs: list[str]) -> tuple[list[str], list[str]]:
    """Reparte los "campo=valor": los de la Config del auto y los de EnvConfig, por el nombre.

    Así un programa acepta `--set` para las dos sin que haga falta decir a cuál va cada una.
    """
    car_names = {f.name for f in fields(Config)}
    env_names = {f.name for f in fields(EnvConfig)}
    car, env = [], []
    for pair in pairs:
        name, _ = _split_pair(pair)
        if name in car_names:
            car.append(pair)
        elif name in env_names:
            env.append(pair)
        else:
            raise ValueError(
                f'la perilla "{name}" no existe. Las del auto: {", ".join(sorted(car_names))}. '
                f"Las del entorno: {', '.join(sorted(env_names))}"
            )
    return car, env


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
    try:
        return kind(raw)
    except ValueError:
        what = {int: "un número entero", float: "un número"}.get(kind, "un texto")
        raise ValueError(f'"{name}" tiene que ser {what}, y llegó "{raw}"') from None
