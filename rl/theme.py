"""Los colores nuevos del Proyecto 3: la pareja de la comparación y del cara a cara.

Los demás colores siguen saliendo de `autos/theme.py` (la copia del P1, que no se toca).

- La evolución: el azul del P1, su color de siempre.
- PPO: un naranja.

Par validado con el script de dataviz (`validate_palette.js`): sobre el panel claro (#ECEFF1)
pasan todos los chequeos (los dos con contraste de 3:1 o más; con daltonismo se separan por
ΔE 26, muy por encima del mínimo de 8). Sobre el asfalto (#4F5357) y el pasto (#5A7A48) se
distinguen igual entre sí, pero el contraste contra el fondo es bajo (1,2 a 2,2): en la pista
(etapa 4) cada auto lleva borde claro y su nombre en la hoja de tiempos, nunca solo el color.
"""

from autos import theme

EVOLUTION = theme.LEADER  # #257DE0
PPO = (0xD9, 0x69, 0x2A)  # #D9692A (el naranja de la red, #C8661A, queda para pesos negativos)

METHOD_COLORS = {"evolucion": EVOLUTION, "ppo": PPO}
