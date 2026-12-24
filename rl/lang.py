"""Los carteles nuevos del P3 en inglés: el cara a cara y la ventana de práctica.

Es la hoja de subtítulos de `autos/lang.py` (la copia del P1, que no se toca) con los renglones que
faltan. Los dibujos de `rl/` toman `tr` de acá: así, al importarlos, sus frases ya están sumadas.

Un texto que cambia de orden en inglés va entero, con sus huecos: "Ganó {who}" → "{who} won".
Perilla: `use("en")` antes de cargar los rivales y de dibujar.
Síntoma si anda mal: un cartel en castellano con el resto en inglés (hay un test que lo busca).
"""

from autos import lang
from autos.lang import current, tr, use

__all__ = ["EN", "count", "current", "sentence", "tr", "use"]

EN = {
    # Las teclas
    "otra pista": "other track",
    "largar de nuevo": "restart",
    "auto más rápido": "faster car",
    "turbo: practicar sin dibujar": "turbo: skip the drawing",
    "terminar y guardar": "finish and save",
    # Los rivales (duel.py)
    "Evolución": "Evolution",
    "la evolución": "evolution",
    "generación {n}": "generation {n}",
    "ronda {n}": "round {n}",
    # El resultado
    "Empate": "Tie",
    "Los dos llegaron al mismo punto": "Both got to the same point",
    "Ganó {who}": "{who} won",
    "Los dos chocaron": "Both crashed",
    "Los dos quedaron afuera": "Both went out",
    "{both} y {who} llegó más lejos": "{both}, {who} got further",
    "{both} y {who} hizo la mejor vuelta": "{both}, {who} had the best lap",
    "{who} chocó a los {t:.1f} s": "{who} crashed at {t:.1f} s",
    "A {who} lo sacó el comisario a los {t:.1f} s": "{who} got stuck and was out at {t:.1f} s",
    "A {who} la sacó el comisario a los {t:.1f} s": "{who} got stuck and was out at {t:.1f} s",
    "{a:.2f} contra {b:.2f} vueltas": "{a:.2f} laps against {b:.2f}",
    "{score}, aunque chocó a los {t:.1f} s": "{score}, but it crashed at {t:.1f} s",
    "{score}, aunque lo sacó el comisario a los {t:.1f} s": "{score}, but it got stuck at {t:.1f} s",
    "{score}, aunque la sacó el comisario a los {t:.1f} s": "{score}, but it got stuck at {t:.1f} s",
    "{score}, {t:.2f} s adelante": "{score}, {t:.2f} s ahead",
    "R para largar de nuevo, P para otra pista": "R to restart, P for the other track",
    # El panel del cara a cara
    "Cara a cara": "Head to head",
    "Circuito {track}, {where}": "{track} circuit, {where}",
    "donde aprendieron": "where they learned",
    "pista nueva": "a new track",
    "pista nueva para {who}": "new for {who}",
    "Posiciones": "Positions",
    "{t} de {total}": "{t} of {total}",
    "En pausa, {clock}": "Paused, {clock}",
    "chocó a los {t:.1f} s": "crashed at {t:.1f} s",
    "comisario a los {t:.1f} s": "stuck, out at {t:.1f} s",
    "vueltas": "laps",
    "{n} vueltas": "{n} laps",
    "parejos": "level",
    "afuera": "out",
    "Vuelta por vuelta": "Lap by lap",
    "Vuelta": "Lap",
    "Mejor": "Best",
    # El comentarista
    "El comentarista de {who}": "{who}'s critic",
    "monedas": "coins",
    "espera cobrar": "expects to earn",
    "desde donde está": "from here on",
    "lo último que dijo": "its last guess",
    "antes de salir": "before going out",
    "esta vuelta": "this lap",
    "la anterior": "the last one",
    "curvas": "corners",
    "largada": "start",
    "una vuelta": "one lap",
    # De dónde salen los rivales
    "Elegidos de corridas de 20 h de manejo": "Picked from runs of 20 h of driving",
    "Auto más rápido: {v:g} px/s en vez de {old:g}": "Faster car: {v:g} px/s instead of {old:g}",
    "Perillas: {knobs}": "Settings: {knobs}",
    "{a} contra {b}": "{a} against {b}",
    # La ventana de práctica
    "Practicando": "Practicing",
    "Estudiando": "Studying",
    "En pausa": "Paused",
    "Practicando rápido": "Fast practice",
    "Practicando sin dibujar": "Practicing without drawing",
    "Ronda {n} de {total}": "Round {n} of {total}",
    "Ronda {n} de {total}, con {cars} autos": "Round {n} of {total}, with {cars} cars",
    "Repasa {n} veces {steps} pasos": "Goes over {steps} steps {n} times",
    "Práctica": "Practice",
    "Mejor examen": "Best exam",
    "{n} intentos": "{n} attempts",
    "mejor vuelta {t}": "best lap {t}",
    "Duda: volante {steer:.2f}, pedal {pedal:.2f}": (
        "Noise: steering {steer:.2f}, throttle {pedal:.2f}"
    ),
    "Vueltas por intento de 45 s": "Laps per 45 s attempt",
    "examen sin duda": "exam, no noise",
    "practicando": "practicing",
    "horas de manejo": "hours of driving",
    "Aparece al terminar la primera ronda": "Starts after the first round",
    "El comentarista, sobre el que va primero": "The critic, about the leading car",
    "Espera cobrar": "Expects to earn",
    "Lleva en el intento": "Earned so far",
    "últimos 3 s": "last 3 s",
    "escala de 0 a {top:.0f}": "scale from 0 to {top:.0f}",
}
lang.EN.update(EN)


def sentence(text: str) -> str:
    """La primera letra en mayúscula: en inglés "evolution" a veces abre la frase."""
    return text[:1].upper() + text[1:]


def count(n: int) -> str:
    """Los miles, como los escribe cada idioma: 12345 -> "12.345" o "12,345"."""
    text = f"{n:,}"
    return text if current() == "en" else text.replace(",", ".")
