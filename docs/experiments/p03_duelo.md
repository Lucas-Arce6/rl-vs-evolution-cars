# P3 etapa 4: el cara a cara

Fecha: 2026-12-11. Script: `proyectos/p03_refuerzo/duel.py --headless` (las dos pistas, sin
ventana). Rivales: los elegidos de la semilla 0 de la etapa 3 (`champions/duelo-*.npz`): la
evolución en la generación 15 y PPO en la ronda 293, elegidos de corridas de 20 h de manejo. Tanda de 45 s,
sin duda: es determinista, así que una corrida alcanza (sale igual siempre).

## De fábrica

| | Evolución | PPO |
|---|---|---|
| **Parque** (donde aprendieron) | **5,12 vueltas** | 5,08 vueltas |
| Primera vuelta (larga parado) | 9,48 s | 9,60 s |
| Las demás | 8,62 s todas | 8,68 s todas |
| Al final | adelante por 0,37 s | |
| **Costanera** (nunca la vieron) | **4,81 vueltas** | 4,79 vueltas |
| Mejor vuelta | 9,18 s | 9,20 s |
| Al final | adelante por 0,17 s | |

La evolución va adelante toda la tanda en las dos pistas. Las trazadas son casi la misma: se
separan 2 px en promedio y 7 px como mucho (el auto mide 22 de largo), por eso en la pantalla van
pegados y no hacen falta las estelas.

**El comentarista de PPO** espera cobrar unas 69 monedas mientras va a fondo y unas 43 parado
en la largada (le falta acelerar). En el Parque baja a 65 a los tres cuartos de vuelta (la
horquilla de arriba a la izquierda); en la Costanera baja a 56 en la primera horquilla (a un
cuarto de vuelta). Son los dos lugares donde más se juega.

## Las perillas (`--set`, cambian el mundo para los dos)

| Perilla | Parque | Costanera | Qué muestra |
|---|---|---|---|
| `max_speed=360` (de 320) | los dos chocan a las 0,76 vueltas (7 s); gana PPO por 16 px (llegó 2 puntitos de pista más lejos) | los dos chocan a las 1,26 vueltas (11,6 s); gana la evolución por 8 px | chocan **donde se preocupaba el comentarista**: la horquilla de los tres cuartos en el Parque y la de un cuarto en la Costanera. Antes de chocar, el comentarista cae a 26 y a -29 monedas. |
| `track_width=50` (de 80) | los dos chocan a las 0,75 vueltas | la evolución aguanta (4,65 vueltas); PPO choca a los 3,3 s (0,25 vueltas) | con la pista angosta, en el Parque ninguno sirve; en la Costanera la evolución tiene más margen en la primera horquilla. |
| `ray_length=100` (de 200) | 5,07 contra 5,06 vueltas | 4,81 contra 4,79 | casi nada cambia: los dos doblan con lo que tienen cerca. La evolución pierde 0,05 vueltas y PPO 0,02; la distancia entre los dos baja a 0,07 s. |

Cómo correrlas (en Git Bash con el entorno activado):

```
python proyectos/p03_refuerzo/duel.py --headless --set max_speed=360
python proyectos/p03_refuerzo/duel.py --track costanera --set track_width=50
python proyectos/p03_refuerzo/duel.py --headless --set ray_length=100
```

## Lo que se lleva

- Con el mismo presupuesto, los dos llegan a pilotos casi iguales: misma trazada, 6 centésimas
  por vuelta de diferencia. Lo que cambió la etapa 3 (cuánto manejo necesita cada uno) no se ve
  en el cara a cara: se ve en el gráfico de la comparación.
- En estas carreras, los pozos de la vuelta del comentarista cayeron en las curvas donde los dos
  chocan cuando se sube la velocidad. Son dos pistas y una velocidad: una pista para mirar, no
  una alarma probada.
- Ninguno de los dos generaliza a un auto más rápido o a una pista más angosta: aprendieron
  para este auto y este ancho.
