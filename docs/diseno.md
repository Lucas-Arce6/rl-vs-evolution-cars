# Proyecto 3: el mismo auto, aprendiendo por premios (diseño)

Aprobado por Lucas el 11/12/2026. Plan de cada etapa: `docs/plan-etapa-N.md`.

Lo que eligió Lucas: la "foto" del proyecto es el **cara a cara** (el auto de PPO contra el
campeón de la evolución en la misma pista), con **el comentarista en el panel lateral**. Lo que
decidió Claude (revisalo): copiar el simulador del P1 tal cual, un entorno de un auto más una
planilla de muchos autos para entrenar, el piloto del mismo tamaño que el cerebro del P1, PPO en
el procesador, cinco etapas en vez de cuatro, manejar vos y ver el premio en la etapa 1, quiénes
corren el cara a cara, qué pasa si el piloto chico no aprende, y el nombre provisorio del repo.
Las decisiones de Claude están marcadas "(decisión de Claude)".

## Para qué
El auto del Proyecto 1 (la misma pista, los mismos 5 rayos, la misma física, el mismo volante y
pedal), pero en vez de criar 200 cerebros generación tras generación, **un solo cerebro aprende
por premios**: maneja, cobra monedas cuando avanza por la pista y aprende qué movidas le hicieron
ganar más. El algoritmo es PPO, de la librería Stable-Baselines3. Al final se lo compara con la
evolución en las mismas pistas. Dos objetivos, como siempre:
1. Que Lucas entienda el aprendizaje por refuerzo a nivel "buen mecánico", sin matemática: el
   entorno, el premio, el piloto y el comentarista, practicar y estudiar, la duda (exploración),
   y qué tocar si "el premio no sube" o "el auto aprende a quedarse quieto".
2. Que quede como ejemplo real para empleadores: Gymnasium (el formato estándar de entornos de
   la industria), Stable-Baselines3 con PyTorch, una comparación honesta con números y un repo
   con un PR revisado por etapa.

**La foto del proyecto (elegida por Lucas): cara a cara.** El piloto de PPO y el campeón de la
evolución corren juntos en la misma pista, como fantasmas que no chocan entre sí, en el Parque
(donde aprendieron) y en la Costanera (que ninguno vio). La hoja de tiempos los compara vuelta a
vuelta. En el panel lateral, **el comentarista**: lo que espera ganar el auto de PPO desde donde
está, en vivo (sube en la recta, baja antes de una horquilla). Es la pantalla del GIF, del README
y de la demo web.

**La idea central, en criollo:** la evolución le pone **una nota al final** de cada tanda a cada
cerebro (hasta dónde llegó) y cría a los mejores. El aprendizaje por refuerzo le paga **monedas
en cada instante** a un solo cerebro y él tiene que descubrir cuáles de sus movidas le hicieron
ganarlas. Para eso tiene un comentarista que adivina cuánto va a ganar desde cada lugar: el
piloto aprende de las **sorpresas** (si le fue mejor de lo que esperaba el comentarista, repite
más lo que hizo; si le fue peor, menos).

## Objetivos, no-objetivos y lo que sería un fracaso
**Objetivos**
- Un entorno de Gymnasium que pasa el chequeo oficial y es **el mismo mundo** que el P1: el
  campeón del P1 manejando adentro del entorno hace exactamente el mismo recorrido que en la
  tanda del P1 (hay un test).
- Un piloto de PPO, del mismo tamaño que el cerebro del P1 (74 números), que da vueltas al
  Parque sin chocar.
- La comparación medida con números y varias semillas: cuánta práctica necesita cada uno,
  cuánto tarda en tu compu, vueltas y mejor vuelta, y el examen en la Costanera.
- El cara a cara en ventana, con el comentarista; GIF, demo web y post (con OK, en la última etapa).

**No es**
- Escribir PPO a mano: se usa Stable-Baselines3 y se explica qué hace cada pieza.
- Otros algoritmos (DQN, SAC) ni aprender de la imagen de la pista: solo los 5 rayos y la
  velocidad, como el P1.
- Cambiar la física, las pistas o los sensores del P1, ni tocar el repo público del P1.
- Autos que chocan entre sí o carreras con tráfico.
- TensorBoard: los gráficos se hacen con matplotlib, como en el P1 (una dependencia menos).

**Sería un fracaso aunque ande**
- Una comparación injusta: que PPO vea más que la evolución, maneje con un cerebro más grande,
  practique más, o que se compare la mejor semilla de uno contra una cualquiera del otro.
- Decir "PPO es mejor" (o peor) con una sola corrida.
- Un premio que se gane girando en círculos o quedándose quieto.
- Que el comentarista sea decoración: un número que se mueve sin que se entienda qué dice.
- Que parezca "IA genérica": fondo negro con neón, HUD de plantilla.
- Que Lucas no sepa qué tocar si el premio no sube o si el auto aprende algo raro.

## Restricciones
- Python 3.13 del `.venv`, Windows 11. Todo corre en la compu de Lucas.
- **Dependencias nuevas** (aprobar este diseño es el OK para agregarlas, con versión fija):
  `gymnasium==1.4.0` y `stable-baselines3==2.9.2` (las que ya nombra el ROADMAP). SB3 2.9 pide
  PyTorch 2.8 o más (está la 2.15) y acepta Gymnasium hasta antes de la 2.0. Nada más: ni
  TensorBoard ni barras de progreso.
- **PPO corre en el procesador** (`device="cpu"`). Con una red tan chica la GPU no ayuda: la
  documentación de SB3 lo dice para PPO sin red convolucional. Se mide una vez como perilla (la
  carrera CPU contra GPU del P2, al revés).
- **La carpeta `proyectos/p03_refuerzo/` es autocontenida.** El paquete `autos/` del P1 (lógica,
  dibujo y fuentes) se copia **tal cual** y no se edita acá: lo nuevo va en otro paquete. Un test
  compara la copia con el original y avisa si se separan (se saltea solo en el repo público,
  donde no está la carpeta del P1).
- **Correr todos los tests del taller juntos tiene que andar:** el P1 y el P3 tienen un paquete
  llamado `autos` y Python carga uno solo (por eso tiene que ser idéntico). Los programas del P3
  no se llaman como los del P1 ni los del P2 (`train.py`, `drive.py`...): cada uno tiene nombre
  propio (ver Estructura).
- La lógica nunca importa Pygame. Paso de tiempo fijo (1/60 s), como el P1.
- Perillas en dataclasses: las del auto siguen siendo la `Config` del P1; las de PPO van en una
  `PPOConfig` aparte. Semillas fijas: la misma semilla da el mismo piloto en la misma compu.
- **Manejar no necesita PyTorch:** el piloto entrenado se guarda como un cerebro del P1 (NumPy) y
  el comentarista también se exporta a NumPy. El cara a cara, el examen y la demo web andan sin
  PyTorch ni Stable-Baselines3. Entrenar sí los necesita.
- Checkpoints en `checkpoints/p03/`, corridas en `runs/p03/`, resúmenes en `experimentos/p03_*.md`.
- **Tests rápidos** (todo el P3 en menos de un minuto, en CPU): entrenamientos de juguete de
  pocos pasos; nada de entrenar de verdad en los tests.
- **Git y pull requests**, como en el P2: se trabaja en el taller, en la rama del hilo. El
  proyecto tiene su repo propio, **privado hasta la etapa de publicar**: `Lucas-Arce6/rl-vs-evolution-cars`
  (nombre provisorio, se puede renombrar), con su copia en `publico/rl-vs-evolution-cars`. Se
  crea privado apenas Lucas aprueba este diseño (aprobarlo es el OK), como `digit-lens`. Al
  cerrar cada etapa: `herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars` en una rama
  `etapa-N`, un PR con la revisión como comentarios (plugin code-review y el agente `revisor`) y
  merge con el OK de Lucas. En el taller, la rama del hilo pasa a `main` con el mismo OK.

## Enfoques considerados
**1. De dónde sale el simulador**

| Enfoque | A favor | En contra |
|---|---|---|
| **Copiar `autos/` del P1 tal cual, con un test que avisa si se separan** (elegido) | La carpeta se copia sola a su repo; el mundo es el mismo, garantizado; no toca el repo público del P1 | Código repetido en el taller (pero vigilado por el test) |
| Instalar el P1 como librería desde su repo público | Sin código repetido | Hay que cambiar el repo público del P1 para empaquetarlo y los dos repos quedan atados |
| Importarlo desde la carpeta del P1 | Nada que copiar | La carpeta del P3 no se puede copiar limpia a su repo |

**2. Cómo practica el que aprende**

| Enfoque | A favor | En contra |
|---|---|---|
| **Un entorno de Gymnasium de un auto (el oficial) y una planilla de muchos autos para entrenar, con el mismo código** (elegido) | Medido: 16 autos juntos simulan 19.000 pasos por segundo contra 3.200 de uno solo; la ventana de "muchas copias practicando" sale casi gratis | Hay que probar que la planilla da lo mismo que muchos entornos sueltos (hay un test) |
| Solo el entorno de un auto, repartido en 6 núcleos (`SubprocVecEnv`) | Lo estándar de los tutoriales | Cada núcleo va 6 veces más lento y los procesos se pasan mensajes en cada paso |

**3. Qué tamaño tiene el cerebro que maneja**

| Enfoque | A favor | En contra |
|---|---|---|
| **El mismo que el del P1: 6 entradas, 8 neuronas, volante y pedal (74 números)** (elegido) | Comparación pareja; el piloto se guarda como un campeón del P1 y maneja con el código del P1; la demo web no necesita PyTorch | Puede aprender más lento que una red grande: se mide |
| El de fábrica de SB3 (dos capas de 64, unos 5.000 números) | Aprende más seguro | Compite con 70 veces más números; queda como perilla para probar |

## Cómo funciona (decidido)
- **El premio** (`rl/reward.py`): una moneda por cada muestra de pista nueva que el auto pasa en
  orden, lo mismo que mide el puntaje del P1 pero pagado tic a tic (usa `best_progress`:
  retroceder no paga y volver a pasar por donde ya pasó tampoco). Así, lo que junta un auto en
  una tanda es su puntaje del P1 (en otra escala). Dar vueltas en círculo o quedarse quieto no
  paga nada.
- **Cómo termina un intento** (un "episodio", que es una tanda de un solo auto): al chocar (se
  pierde todo lo que podía seguir ganando; una multa extra por chocar queda como perilla), cuando
  el comisario lo saca por pasar `stall_seconds` sin un checkpoint nuevo, o cuando se cumple
  `race_seconds`. Las mismas reglas que el P1. Para PPO no es lo mismo terminar por culpa propia
  (chocar, el comisario) que porque se acabó el tiempo: el entorno lo distingue, como pide
  Gymnasium.
- **El entorno de un auto** (`rl/env.py`, un `gymnasium.Env`):
  - **Ve** lo mismo que el cerebro del P1: los 5 rayos y la velocidad, de 0 a 1.
  - **Decide** las mismas 2 salidas que el cerebro del P1, pero "crudas" (antes de la activación):
    el entorno les aplica la misma activación que `Brains.think` (tanh al volante, la del pedal
    de la `Config`, sigmoide de fábrica). Así **un piloto de PPO es literalmente un cerebro del
    P1**: las mismas cuentas, los mismos 74 números.
  - Larga parado en la largada, como el P1. Perilla `random_start` (largar en un punto al azar)
    para probar en la etapa 3 si ayuda en la pista nueva.
  - Decide 60 veces por segundo, como el P1. Perilla `action_repeat` (repetir cada decisión
    varios tics) por si aprender así cuesta demasiado.
  - Pasa el chequeo de Gymnasium (`gymnasium.utils.env_checker.check_env`) y el de SB3.
  - La prueba de "el mismo mundo" usa el campeón de la generación 29 del P1
    (`parque-gen29.npz`, copiado a `champions/`), que además es el rival provisorio del cara a
    cara hasta que la etapa 3 deje el definitivo (decisión de Claude).
- **La planilla de muchos autos** (`rl/vec_env.py`, un `VecEnv` de SB3): N autos en un solo
  `Cars` del P1, cada uno con su intento independiente. Cuando uno termina, vuelve solo a la
  largada mientras los otros siguen (como pide SB3). Un test comprueba que, con las mismas
  decisiones, da exactamente lo mismo que N entornos de un auto. Las filas de `Cars` se reinician
  desde afuera, sin tocar el código del P1.
- **El piloto y el comentarista** (PPO de SB3 con `MlpPolicy`, activación tanh):
  - **El piloto** (en la jerga, *actor*): 6 → 8 → 2, el cerebro del P1. Mientras practica
    maneja con **duda**: a lo que decide le suma un poco de ruido, y cuánto ruido lo aprende él
    (empieza dudando mucho y va dudando menos). En el cara a cara maneja sin ruido.
  - **El comentarista** (*critic*): 6 → 64 → 64 → 1. Mira lo mismo que el piloto y adivina
    cuántas monedas va a juntar desde ahí (las cercanas valen más que las lejanas). Puede ser más
    grande porque no maneja: solo se usa para aprender y para el panel.
  - **Practicar y estudiar:** PPO alterna. Junta un rato de práctica de todos los autos de la
    planilla (`n_steps` tics cada uno), después estudia esa práctica varias veces (`n_epochs`) y
    la tira. Al estudiar compara lo que pasó con lo que esperaba el comentarista (la sorpresa) y
    corrige al piloto **de a poco** (`clip_range`: no lo deja cambiar mucho de golpe, como el
    `mutation_strength` de la evolución) y al comentarista para que la próxima adivine mejor.
  - Las perillas de PPO van en `PPOConfig` con los nombres de SB3 (`learning_rate`, `n_steps`,
    `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `clip_range`, `ent_coef`) más
    `pilot_neurons`, `critic_neurons`, `n_envs`, `total_steps`, `device` y `seed`. De fábrica,
    los valores de SB3, salvo los que se decidan midiendo en la etapa 2.
- **Si el piloto de 74 números no aprende** (decisión de Claude): primero más práctica (sin
  apuro: un entrenamiento de la etapa 2 debería tardar minutos; la comparación de la etapa 3
  puede tardar horas, sin ventana) y después las perillas de PPO. El piloto grande queda solo
  como experimento y no va al cara a cara, porque rompería la comparación pareja. Si aun así no
  aprende, se frena y se decide con Lucas. Por eso guardar, el cara a cara y la demo se arman con
  la forma del P1 (un cerebro de 74 números que decide en cada tic), sin generalizar de entrada.
- **Guardar el piloto** (`rl/storage.py`): un `.npz` con el formato del campeón del P1 (los 4
  arrays del cerebro y la ficha con la `Config`) más los pesos del comentarista y cuánta práctica
  llevaba. **Se puede examinar con el `champion.py` del P1 sin cambiarle nada** (lee solo lo
  suyo). Aparte se guarda el `.zip` de SB3, para seguir entrenando.
- **Cuánta práctica, medida igual para los dos:** "segundos de manejo" = la suma, auto por auto,
  del tiempo que estuvo en pista (vivo). Para la evolución, de todas sus tandas; para PPO, de
  todos sus pasos. Además, el reloj de pared en la compu de Lucas.
- **La comparación** (etapa 3, `compare.py`): la evolución del P1 y PPO aprenden en el Parque,
  con el mismo presupuesto de segundos de manejo y 3 semillas cada uno. Se mide: práctica hasta
  la primera vuelta completa y hasta dar vueltas seguido, vueltas y mejor vuelta en 45 s, reloj, y
  el examen en la Costanera. Al campeón de la evolución y al piloto de PPO se los elige con la
  misma regla. Un gráfico con los dos aprendiendo en el mismo eje (segundos de manejo) y el
  resumen en `experimentos/p03_comparacion.md`. Para correr la evolución con su conteo de
  segundos de manejo, el P3 tiene su propio lazo de tandas en varios núcleos (el del P1 no lleva
  ese conteo).
- **El cara a cara** (etapa 4, `duel.py`): los dos autos en una tanda del P1 (`Race` con
  `Brains.concat([campeón, piloto])`: en el P1 los autos ya no chocan entre sí). Tecla para
  cambiar de pista (Parque o Costanera) y para largar de nuevo. Con o sin ventana; graba el GIF.
  **Quiénes corren** (decisión de Claude): el campeón de la evolución y el piloto de PPO que
  salen de la comparación de la etapa 3 (mismo presupuesto de práctica, misma regla para
  elegirlos), los dos de la semilla 0, fijada antes de ver resultados (la oficial, como en el
  P1). Así la pantalla estrella también es una pelea pareja, y por eso el cara a cara va después
  de la comparación. Los campeones del P1 (generación 29 y 17) no sirven de rival final: nadie
  midió con cuánta práctica se entrenaron.
- **La ventana de práctica** (etapa 2, `train_ppo.py`): las N copias del piloto practicando con
  duda en el Parque (la planilla), un cartel que dice si está **practicando** o **estudiando**
  (mientras estudia, la pista se queda quieta), el gráfico de monedas por intento contra segundos
  de manejo, y el comentarista del auto que va primero. Sin ventana (`--headless`) para entrenar
  rápido.
- **Manejar vos y ver el premio** (etapa 1, `drive_reward.py`): como el `drive.py` del P1, pero
  el panel muestra las monedas que vas juntando, cómo termina el intento (choque, comisario,
  tiempo) y lo que el entorno le pasaría al piloto. Es la forma de entender el entorno antes de
  entrenar nada.

## Etapas (reemplazan las del ROADMAP)
1. **El simulador como entorno de Gymnasium:** el premio, el entorno de un auto con el chequeo de
   Gymnasium, la planilla de muchos autos, la prueba de "el mismo mundo" con el campeón del P1 y
   manejar vos con el teclado viendo el premio.
2. **Entrenar con PPO y mirar cómo aprende:** la ventana de práctica, entrenar sin ventana,
   guardar el piloto. Perillas: el tamaño del piloto, un premio mal puesto (para ver que el auto
   aprende lo que se paga y no lo que uno quiere) y CPU contra GPU.
3. **La comparación con números:** mismas pistas, mismo presupuesto de práctica, 3 semillas,
   examen en la Costanera.
4. **El cara a cara:** la pantalla estrella con el comentarista en el panel, y el GIF.
5. **Publicarlo:** repo público, README en inglés con resumen en español, GIF, demo web (pygbag,
   solo NumPy, como la del P1), post de LinkedIn y práctica de entrevista. Nada público sin el OK
   de Lucas.

## Estructura
```
proyectos/p03_refuerzo/
  autos/            copia exacta del paquete del P1 (no se edita acá)
  rl/               lo nuevo: premio, entornos, PPOConfig, guardar, dibujo del P3
  champions/        el campeón de la evolución y el piloto de PPO del cara a cara (y la demo)
  tests/            test_p03_<tema>.py
  docs/             este diseño, los planes y los tours por etapa
  drive_reward.py   etapa 1: manejar vos y ver el premio
  train_ppo.py      etapa 2: entrenar con PPO (con o sin ventana)
  compare.py        etapa 3: la comparación
  duel.py           etapa 4: el cara a cara
  conftest.py       cada test en su carpeta temporal, como en el P1 y el P2
```
Con su `pyproject.toml`, `requirements.txt` (versiones fijas), `README.md`, `LICENSE` (MIT, Lucas
Arce) y `.gitignore`, porque `exportar.py` reemplaza todo el repo menos `.git`. Nombres de
código en inglés; comentarios y docstrings en español. Cada programa nuevo suma su botón en
`.vscode/launch.json`.

## Dirección visual (para que no parezca IA genérica)
**La misma del P1:** un circuito de día visto desde un dron y, al costado, la hoja de tiempos del
ingeniero de pista (Barlow Medium, pasto con franjas, pianitos, panel claro). Lo nuevo:
- **Los dos autos del cara a cara** con colores que se distinguen bien sobre el asfalto y el
  pasto, también para daltónicos, validados con el script de dataviz. La misma pareja de colores
  en la pista, la hoja de tiempos y los gráficos de la comparación.
- **La hoja de tiempos del cara a cara:** vuelta por vuelta, una columna por auto, quién va
  adelante y por cuánto. Sobria, como la del P1.
- **El comentarista:** un medidor de "lo que espera ganar desde acá" y una tira con los últimos
  segundos, para ver cómo baja antes de las curvas. Con palabras de pista, no de jerga.
- **El cartel de practicar y estudiar** en la ventana de práctica.
- Se diseña con los skills frontend-design y dataviz, y cada pantalla se revisa con una captura.

## Lo que queda para quien construye
- Los valores de PPO que entrenen bien en minutos (se miden en la etapa 2), cuántos autos tiene
  la planilla (entre 16 y 200, según lo que mida más rápido y se vea bien) y el rango de las
  salidas crudas del piloto.
- La escala de las monedas, si hay multa por chocar y cuánto.
- Qué "premio mal puesto" muestra mejor un atajo (por ejemplo, pagar por velocidad sin comisario).
- El presupuesto exacto de práctica de la comparación y la regla para elegir al campeón y al
  piloto.
- El diseño fino del medidor del comentarista y de la hoja de tiempos.
