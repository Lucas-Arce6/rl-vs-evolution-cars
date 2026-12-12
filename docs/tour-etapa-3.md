# Tour de la etapa 3: la evolución contra PPO, con el mismo presupuesto

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Evolución contra PPO: vueltas en el examen contra horas de manejo y contra minutos de reloj](comparacion.png)

**La idea de la etapa:** una carrera justa entre los dos métodos. Los dos aprenden en el Parque
con el mismo auto, los mismos sensores y el mismo cerebro (74 números). Cada uno tiene **20 horas
de manejo** para gastar (todos los autos sumados), como una nafta que se carga una sola vez. Cada
vez que tiene un piloto, lo examinan 45 s sin duda. Al final se elige al mejor de cada uno con la
misma regla y se lo lleva a la Costanera, una pista que nunca vio. Se repite con 3 semillas,
porque con una sola podría ser suerte.

Lo que salió (detalle en `experimentos/p03_comparacion.md`):

| | Evolución | PPO |
|---|---|---|
| Primera vuelta entera | con 0,15 h de manejo | con 1,42 h |
| Con 1 hora de manejo | 4,93 vueltas | 0,59 vueltas |
| El elegido, con las 20 h | **5,11 vueltas**, 8,63 s | 5,08 vueltas, 8,68 s |
| En la Costanera | 4,81 | 4,79 (empate) |

La evolución aprende con un décimo del manejo y no se cae nunca; PPO se desarma un rato entre la
hora 1,5 y la 2,5 y después llega casi al mismo lugar.

## 1. La misma vara (`rl/evolution_run.py`, `run_counted_race`, y `Coach.practice_seconds`)
- **Qué hace:** cuenta las horas de manejo igual para los dos. Es un cuentakilómetros en cada
  auto: suma tiempo mientras el auto está en pista y se para cuando choca. En la evolución, se
  suman los 200 autos de cada tanda. En PPO, los 64 autos de la práctica **y además sus
  exámenes** (examinar también es manejar).
- **Recibe → devuelve:** los cerebros de una tanda → cómo le fue a cada uno y cuántos segundos
  manejó cada uno.
- **Perilla:** ninguna; es la regla del juego.
- **Síntoma si anda mal:** si los dos midieran distinto, uno gastaría más nafta que el otro sin
  que se note. Hay un test: la tanda contada da lo mismo que la del P1, y el examen hecho con la
  tanda da lo mismo que `take_exam`.

## 2. La regla para elegir (`rl/evaluation.py`, `better`)
- **Qué hace:** decide cuál de dos exámenes es mejor: más vueltas; si empatan, la mejor vuelta
  más rápida; si empatan en todo, se queda el primero. Es **la única regla**: la usan la libreta
  de PPO, la evolución para elegir el mejor auto de cada generación y la elección final.
- **Recibe → devuelve:** dos exámenes → sí o no.
- **Perilla:** ninguna (cambiarla sería cambiar qué es "mejor piloto").
- **Síntoma si anda mal:** si un método eligiera con otra regla, podría ganar por elegir mejor y
  no por aprender mejor.

## 3. El candidato y la corrida (`rl/comparison.py`)
- **Qué hace:** un **candidato** es una foto: en qué generación o ronda, cuántas horas de manejo
  llevaba, cuánto reloj, el examen y el cerebro. Una **corrida** es la lista de candidatos de un
  método con una semilla. `elect` elige al mejor que entró en un presupuesto: con las 20 h es el
  elegido; con 1 h, la foto temprana.
- **Recibe → devuelve:** los candidatos y un presupuesto → el elegido (o nada, si no hubo).
- **Perilla:** el presupuesto (`--hours`).
- **Síntoma si anda mal:** si la foto de 1 h mirara candidatos de más tarde, la evolución o PPO
  parecerían más rápidos de lo que son. Hay un test.

## 4. La evolución con presupuesto (`evolve` y `CountedRaces`)
- **Qué hace:** la misma evolución del P1 (elite, torneo, cruce, mutación), sin tocar nada, pero
  con cuentakilómetros. Antes de cada generación mira la nafta: si la tanda no entra entera en
  lo que queda, **no se corre** (una generación a medias no tiene ganador). Cada generación, su
  mejor auto es un candidato: la tanda misma es su examen, porque es la misma pista y los mismos
  45 s sin duda.
- **Recibe → devuelve:** las perillas del P1 y el presupuesto → la corrida.
- **Perillas:** las del P1 (`n_cars`, `elite`, `mutation_rate`...) y `workers` (cuántos núcleos).
- **Síntoma si anda mal:** si la evolución gastara más de 20 h, le estaríamos regalando nafta.
  Hay un test. El reloj arranca con los núcleos ya abiertos (abrir cada uno tarda unos segundos,
  porque en Windows vuelve a cargar PyTorch); eso lo encontró la revisión.

## 5. PPO con presupuesto (`Budget`, `reserve_seconds` y `ppo_run`)
- **Qué hace:** un **taxímetro con tope**. Antes de cada paso de práctica mira cuánto gastó y
  frena si, en el peor caso, se pasaría: un paso más de los 64 autos y los dos exámenes que
  quedan (el de la ronda y el final). Esa reserva son unos 1,5 minutos de manejo, y por eso PPO
  termina en 19,99 h y no en 20.
- **Recibe → devuelve:** las tres clases de perillas y el presupuesto → la corrida y el piloto.
- **Perilla:** `exam_every` (cada cuánto se examina: cada examen gasta 45 s de la nafta).
- **Síntoma si anda mal:** con un presupuesto más chico que la reserva no arranca y dice por qué.
  Si el último examen quedara afuera del presupuesto, PPO tendría un piloto que no pagó.

## 6. La tabla de cada corrida (`rl/compare_report.py`, `save_run_csv` y `load_run`)
- **Qué hace:** guarda cada corrida en `runs/p03/comparacion/` (por ejemplo `ppo-s0.csv`): una fila
  por candidato y una fila `fin` con el presupuesto, el reloj total y las perillas. Los números
  van con todos sus decimales, así que elegir desde la tabla da exactamente el mismo elegido que
  quedó guardado en el `.npz`.
- **Recibe → devuelve:** la corrida → la tabla, y la tabla → la corrida.
- **Perilla:** `--out` (la carpeta).
- **Síntoma si anda mal:** si en la carpeta hay corridas con otro presupuesto u otras perillas,
  no las mezcla: avisa antes de gastar nada y te dice que uses otra carpeta.

## 7. El resumen y el veredicto (`summarize`, `verdict` y `save_summary_md`)
- **Qué hace:** arma `resumen.md` con dos tablas: cada corrida, y la mediana de las 3 semillas
  con su rango. El **veredicto** se fijó antes de ver los resultados: un método gana una medida
  solo si sus 3 semillas están todas mejor que las 3 del otro; si los rangos se tocan, empate.
  El reloj y las horas gastadas se muestran pero **no se juzgan**: la evolución usa 6 núcleos y
  PPO uno, así que el reloj mide la compu tanto como al método.
- **Recibe → devuelve:** las corridas y los exámenes en la Costanera → las filas y el archivo.
- **Perilla:** `--seeds` (con menos de 3 semillas por método, "sin veredicto").
- **Síntoma si anda mal:** si una corrida nunca da la vuelta, dice "nunca" o "sin vuelta" y la
  cuenta como lo peor, en vez de romperse. Hay tests.

## 8. El gráfico (`save_comparison_chart`)
- **Qué hace:** dos paneles con las mismas curvas: vueltas en cada examen contra **horas de
  manejo** (la carrera justa) y contra **minutos de reloj** (lo que esperaste vos). Línea gruesa,
  la semilla 0; finas, las otras. Azul la evolución (el color del P1), naranja PPO. La raya de 1 h
  marca la foto temprana.
- **Recibe → devuelve:** las corridas → `comparacion.png`.
- **Perilla:** `--lang en` (en inglés, para el README).
- **Síntoma si anda mal:** los escalones para abajo de PPO no son un error del gráfico: son los
  exámenes en que se desarmó. La evolución no los tiene porque sus mejores pasan intactos.

## 9. El programa (`compare.py`)
- **Qué hace:** corre, de a una, las corridas que falten en la carpeta (una línea por candidato)
  y después arma el informe con todas: examina a cada elegido en la Costanera, imprime el
  resumen y guarda `resumen.md` y `comparacion.png`. **Si se corta, se vuelve a correr igual y
  sigue donde quedó:** la tabla de una corrida se escribe al final, así que si está, terminó.
- **Perillas:** `--hours`, `--seeds`, `--only evolucion|ppo`, `--fresh` (volver a correr todo),
  `--set` (para los dos), `--out` y `--lang`.
- En VS Code: "Premios: comparar con la evolución" (20 h, 3 semillas, unos 25 minutos) y
  "Premios: comparar rápido (2 h, una semilla)".
- Los elegidos de la semilla 0 quedan en `champions/duelo-evolucion.npz` y
  `champions/duelo-ppo.npz`: son los rivales del cara a cara de la etapa 4.

## Perillas para tocar
En Git Bash con el entorno activado (o "Premios: comparar rápido" en VS Code y le agregás los
`--set`). Las tres están medidas con la semilla 0 (`experimentos/p03_comparacion.md`): cada
una tarda unos 8 minutos y va a su propia carpeta, para no mezclarse con la comparación buena.

1. **El cerebro grande para los dos:**
   ```
   python proyectos/p03_refuerzo/compare.py --seeds 0 --set hidden_neurons=32 --out runs/p03/perilla_cerebro32
   ```
   El final casi no cambia (5,13 y 5,06 vueltas), pero PPO deja de desarmarse: llega a 4,9
   vueltas con 1,4 h en vez de 2,9 h. Y la evolución arranca con un auto de 4,6 vueltas en la
   generación 1: entre 200 cerebros grandes al azar, alguno ya maneja.
2. **Largar en cualquier lado (solo PPO):**
   ```
   python proyectos/p03_refuerzo/compare.py --seeds 0 --set random_start=true --out runs/p03/perilla_arranque
   ```
   La evolución sale idéntica (la perilla es del entorno de PPO, no se cuela). En la Costanera,
   PPO no mejora (4,79 igual), pero en esta semilla no se desarma. Con una sola semilla puede ser
   suerte: para afirmarlo hay que correrlo con 3.
3. **La foto de 1 hora contra la de 20:** no hay que correr nada, está en
   `runs/p03/comparacion/resumen.md`. Con 1 h: 4,93 contra 0,59 vueltas. Con 20 h: 5,11 contra
   5,08. La ventaja de la evolución es casi toda al principio.

Si querés una comparación de reloj más pareja, probá `--set workers=1`: la evolución corre en un
solo núcleo, como PPO (es más lenta, pero el reloj queda en las mismas condiciones).

## Chequeo
Respondé con la letra, por ejemplo 1a 2c 3b.

1. ¿Por qué los exámenes de PPO cuentan en sus 20 horas y los de la evolución no se suman aparte?
   - a) Porque PPO es más lento y hay que emparejar.
   - b) Porque examinar es manejar. A PPO lo examinan aparte de su práctica (45 s extra cada
     vez); la evolución no necesita examen aparte: su tanda ya es en la misma pista, 45 s y sin
     duda, y esos segundos ya están contados.
   - c) Porque la evolución no tiene examen.
2. La evolución gana "vueltas del elegido" 5,11 contra 5,08. ¿Qué decís si te preguntan en una
   entrevista?
   - a) Que la evolución es mucho mejor que PPO.
   - b) Que con este cerebro chico y este simulador, la evolución aprende con un décimo del
     manejo y sin caídas; al final la diferencia es chica (0,6%), aunque las 3 semillas están
     arriba. Y en la pista nueva empatan.
   - c) Que no se puede decir nada porque son pocas semillas.
3. Corrés `compare.py --hours 10` en la misma carpeta de la comparación buena y no arranca.
   ¿Por qué y qué tocás?
   - a) Se rompió: hay que borrar todo `runs/`.
   - b) En la carpeta hay corridas de 20 h y no las mezcla con una de 10 h. Usás otra carpeta
     con `--out`.
   - c) Falta poner `--fresh`.
4. ¿Por qué el reloj dice "informativo" y no tiene veredicto?
   - a) Porque la evolución usa 6 núcleos y PPO uno: el reloj mide la compu tanto como al
     método.
   - b) Porque el reloj no importa.
   - c) Porque es muy corto para medirlo.
