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

# Etapa 4, los rayos de cada uno en el cara a cara: un tono claro de su color. Es el par de las
# trazadas del P1 (acelerador y freno), ya validado sobre el asfalto: contraste de 3:1 y se
# distinguen con daltonismo.
RAY_COLORS = {"evolucion": theme.TRAIL_GAS, "ppo": theme.TRAIL_BRAKE}

# Etapa 4, las franjas de las curvas en el gráfico del comentarista: entre el panel y las rayitas
# que separan bloques (RULE), para que se vean sin tapar las líneas.
CURVE_BAND = (0xDF, 0xE3, 0xE6)
