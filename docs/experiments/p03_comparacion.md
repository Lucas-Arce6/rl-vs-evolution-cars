# P3 etapa 3: la evolución contra PPO, con el mismo presupuesto de manejo

Fecha: 2026-12-11. Script: `proyectos/p03_refuerzo/compare.py` (perillas de fábrica de los dos).
Corridas, tablas y elegidos en `runs/p03/comparacion/`; salida completa en
`runs/p03/comparacion.log` (PPO) y `runs/p03/comparacion-evolucion.log` (la evolución, vuelta a
correr después de los arreglos del reloj). Corrió sola, sin otra cosa en la compu.

**Las reglas, fijadas antes de ver los resultados:** cada método tiene 20 horas de manejo (todos
los autos sumados, contando los exámenes de PPO), 3 semillas (0, 1 y 2). Cada vez que un método
tiene un piloto, lo examinan 45 s sin duda en el Parque. Se elige con una sola regla (más vueltas;
si empatan, la mejor vuelta más rápida). Un método gana una medida solo si sus 3 semillas están
mejor que las 3 del otro; si los rangos se tocan, es empate.

El gráfico (vueltas en cada examen contra horas de manejo y contra minutos de reloj) quedó
en `runs/p03/comparacion/comparacion.png`, copiado a `proyectos/p03_refuerzo/docs/comparacion.png`
(y en inglés, `comparacion-en.png`).

## El resultado

| Medida | Evolución | PPO | Veredicto |
|---|---|---|---|
| Vueltas con una hora de manejo | 4,93 (de 3,82 a 4,95) | 0,59 (de 0,30 a 3,96) | empate |
| Vueltas del elegido (20 h) | 5,11 (de 5,10 a 5,12) | 5,08 (de 5,06 a 5,08) | evolución |
| Mejor vuelta del elegido | 8,63 s (de 8,62 a 8,63) | 8,68 s (de 8,68 a 8,70) | evolución |
| Horas hasta la primera vuelta | 0,15 (de 0,14 a 0,33) | 1,42 (de 0,96 a 1,87) | evolución |
| Horas hasta aguantar los 45 s | 0,15 (de 0,14 a 0,33) | 1,42 (de 0,96 a 1,87) | evolución |
| Vueltas en la Costanera (nunca la vio) | 4,81 (de 4,78 a 4,81) | 4,79 (de 4,79 a 4,80) | empate |
| *Horas gastadas de verdad* | *19,19 (de 18,94 a 19,20)* | *19,99* | *informativo* |
| *Reloj total* | *0,8 min (6 núcleos)* | *6,5 min (1 proceso)* | *informativo* |

Las mismas cuentas por semilla, con la generación o ronda de cada elegido, en
`runs/p03/comparacion/resumen.md`.

## Lectura en criollo

1. **La evolución aprende con mucho menos manejo.** Da su primera vuelta entera con 9 a 20
   minutos de manejo; PPO necesita entre 1 y 2 horas. En la semilla 0, la generación 2 de la
   evolución ya hace 4,86 vueltas con 0,33 h. Es lo que esperábamos: el cerebro es chico (74
   números) y probar 200 cerebros enteros a la vez es muy buen negocio cuando hay pocos números.
2. **PPO se desarma en el camino.** En la semilla 0 el examen sube a 4,3 vueltas (1,4 h), se cae
   a 1,8 y a 0,8 (1,9 y 2,4 h) y se recupera solo a 4,9 (2,9 h). Las otras dos semillas también
   tienen escalones para atrás (se ven en el gráfico). La evolución no se cae nunca: el mejor de
   cada generación pasa intacto a la siguiente (los elite).
3. **Al final llegan casi al mismo lugar.** Con las 20 h, 5,11 contra 5,08 vueltas y 8,63 contra
   8,68 s por vuelta. La evolución gana las dos con la regla que pusimos (sus 3 semillas están
   arriba de las 3 de PPO), pero la diferencia es chica: 0,6% en vueltas, 5 centésimas en la vuelta.
   Y eso que la evolución gastó un 4% menos de manejo (descarta la generación que no entra).
4. **En la pista nueva empatan.** En la Costanera, que ninguno vio, los dos hacen ~4,8 vueltas y
   aguantan los 45 s. Lo que aprendieron sirve fuera del Parque igual de bien.
5. **El reloj no se juzga.** La evolución tardó 0,8 min y PPO 6,5 min, pero la evolución reparte
   sus tandas en los 6 núcleos y PPO corre en uno. Eso mide la compu tanto como al método, así
   que queda como dato, sin veredicto.
6. **Comparado con el P1:** el campeón de la generación 29 (44 h de manejo) hace 5,25 vueltas.
   Con 20 h, ninguno de los dos llega ahí todavía.

**En una línea:** con un cerebro chico y un simulador barato, la evolución gana en eficiencia
(aprende con un décimo del manejo y sin caídas); PPO llega al mismo nivel más tarde. Para la
etapa 4 (el cara a cara), los rivales son los elegidos de la semilla 0:
`champions/duelo-evolucion.npz` (gen. 15: 5,12 vueltas, 8,62 s) y `champions/duelo-ppo.npz`
(ronda 293: 5,08 vueltas, 8,68 s).

## Cómo se midió (lo que cuidamos para que sea justo)

- **La misma vara:** las horas de manejo son los segundos que cada auto pasa en pista, sumados.
  La evolución cuenta todos los autos de cada tanda; PPO, los de la práctica y además sus
  exámenes (el examen también es manejar).
- **Nadie se pasa del presupuesto:** la generación que lo cruzaría no entra; PPO frena con una
  reserva (un paso de los 64 autos y dos exámenes) para que el último examen entre.
- **Una sola regla para elegir:** la misma en la libreta de PPO, en el mejor auto de cada
  generación y al elegir al final.
- **El reloj de la evolución larga con los núcleos ya abiertos** (abrirlos tarda unos segundos
  porque cada uno vuelve a importar PyTorch) y cuenta también la generación descartada.

## Perillas (una semilla, la 0: orientativo)

Cada una con `compare.py --seeds 0 --set ... --out runs/p03/perilla_<nombre>`, 20 h, sola en la
compu. Logs en `runs/p03/perilla_<nombre>.log`.

| Configuración | Método | Con 1 h | Primera vuelta | Elegido (20 h) | Mejor vuelta | Costanera | Reloj |
|---|---|---|---|---|---|---|---|
| Fábrica (8 neuronas) | evolución | 4,93 | 0,33 h | 5,12 | 8,62 s | 4,81 | 0,8 min |
| | PPO | 3,96 | 0,96 h | 5,08 | 8,68 s | 4,79 | 6,5 min |
| `hidden_neurons=32` (290 números) | evolución | 4,97 | 0,16 h | 5,13 | 8,60 s | 4,81 | 0,8 min |
| | PPO | 4,30 | 0,96 h | 5,06 | 8,72 s | 4,80 | 7,4 min |
| `random_start=true` (solo PPO) | evolución | 4,93 | 0,33 h | 5,12 | 8,62 s | 4,81 | 0,8 min |
| | PPO | 3,75 | 0,96 h | 5,07 | 8,70 s | 4,79 | 7,2 min |

Lectura:

- **El cerebro grande** casi no cambia el final (los dos siguen en ~5,1 vueltas y ~8,6-8,7 s),
  pero cambia el camino. En la evolución, entre 200 cerebros grandes al azar ya hay uno que hace
  4,6 vueltas en la generación 1. En PPO, la semilla 0 **no se desarma**: llega a 4,9 vueltas con
  1,4 h (con 8 neuronas, con 2,9 h, después de caerse). Como en la etapa 2: el tamaño cambia
  qué tan rápido, no hasta dónde. Para el cara a cara seguimos con 8 (el tamaño del P1).
- **Largar en cualquier lado** no le cambia nada a la evolución (es una perilla del entorno de
  PPO: la evolución sale igual, lo que confirma que no se cuela). A PPO tampoco lo ayuda en la
  Costanera (4,79 igual), pero en esta semilla **no se desarma**: 4,98 vueltas con 1,9 h. Una
  sola semilla: puede ser suerte. Sería la primera perilla a probar con 3 semillas.
- **La foto de 1 hora contra la de 20** (sale del informe principal, sin correr nada): con 1 h
  la evolución ya está en 4,93 (mediana) y PPO en 0,59; con 20 h, 5,11 contra 5,08. La ventaja
  de la evolución es casi toda al principio.
