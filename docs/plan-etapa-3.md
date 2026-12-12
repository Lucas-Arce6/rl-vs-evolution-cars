# Etapa 3: la comparación con la evolución, con números (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en las etapas 1 y 2)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** que la evolución del P1 y PPO aprendan en el Parque con **el mismo presupuesto de
horas de manejo**, contadas con la misma vara, 3 semillas cada uno; elegir al mejor de cada
corrida con la misma regla; examinarlos en la Costanera; y dejar un gráfico, una tabla y el
resumen en `experimentos/p03_comparacion.md`. Los elegidos de la semilla 0 quedan en
`champions/` como los rivales del cara a cara (etapa 4).

**Arquitectura:** una **corrida** (`Run`) es una lista de **candidatos** (`Candidate`): cada vez
que un método tiene un piloto para examinar, se anotan las horas de manejo gastadas hasta ahí, el
reloj y su examen sin duda (45 s en el Parque, la `Race` del P1). En la evolución, el candidato
de cada generación es su mejor auto (su tanda ya es un examen: sin duda y largando en la línea).
En PPO, cada examen de la libreta. Las dos corridas se cortan en el presupuesto y se elige con la
misma función (`elect`). La evolución corre con su propio lazo de tandas en varios núcleos que
cuenta los segundos en pista de cada auto (`rl/evolution_run.py`); PPO, con `train` de la etapa 2
más un tope de horas (`Budget`). `compare.py` corre lo que falta, guarda cada corrida (tabla y
elegido) y arma el informe desde la carpeta: si se corta, se vuelve a correr y sigue.

**Stack:** Python 3.13, NumPy 2.5.5, gymnasium 1.4.0, stable-baselines3 2.9.2, PyTorch 2.15
(CPU), matplotlib 3.11, pytest, ruff. Sin dependencias nuevas.

**Spec:** `proyectos/p03_refuerzo/docs/diseno.md` (secciones "Cómo funciona", la comparación;
"Sería un fracaso aunque ande"; "Dirección visual"; "Etapas", 3).

## Lo que ya se midió (antes de escribir este plan)
La evolución del P1 (semilla 0, perillas de fábrica, 6 núcleos), contando segundos en pista de
cada auto: la generación 1 gasta 0,13 h (casi todos chocan enseguida); la 2 ya tiene un auto de
4,86 vueltas con 0,33 h; 5,08 vueltas con 2,65 h (gen. 6); 5,12 con 8 h (gen. 10); 5,15 con 21 h
(gen. 17); el campeón de la gen. 29 (5,25) llevaba 44,5 h. Ya madura, cada generación gasta ~1,9
h y tarda ~4 s de reloj. PPO (etapa 2): 5,07 vueltas con 9,3 h, ~10.700 pasos por segundo (1 h
de manejo = 216.000 pasos, unos 20 s de reloj).

## Decisiones de Claude (revisalas)
- **Presupuesto: 20 horas de manejo** por corrida (`--hours`, perilla). Alcanza para ver
  madurar a los dos y cuesta ~1 min por corrida de evolución y ~8 min por corrida de PPO: unos
  30 min las 6 corridas. El informe también lee la foto **a la hora** (`elect` con 1 h), sin
  correr nada más: quién va adelante al principio y quién al final.
- **La vara: segundos en pista**, auto por auto, sumados (lo que ya cuenta `Episodes` para
  PPO). A PPO se le suman también **los segundos de sus exámenes** (también son manejo en pista
  y le sirven para elegir). A la evolución no hace falta: su tanda ya es su examen.
- **Nadie se pasa del presupuesto:** la generación que lo cruzaría se descarta (la evolución
  usa un poco menos); PPO frena 45 s antes del tope para que su examen final también entre.
- **La regla para elegir** (una sola función, `better`): más vueltas en el examen de 45 s en el
  Parque; a igualdad, la vuelta más rápida; a igualdad, el primero. La usan la libreta de PPO, el
  mejor auto de cada generación y `elect`.
- **Hitos:** "primera vuelta" = primer candidato con 1 vuelta o más; "aguanta los 45 s" = primer
  candidato que termina el examen por tiempo (sin chocar ni comisario).
- **Veredicto, fijado antes de ver resultados:** en cada medida, un método gana solo si sus 3
  semillas están todas mejor que las 3 del otro (los rangos no se tocan); si no, "empate". Con
  una sola semilla, "sin veredicto". Se informa la mediana y el rango ("5,10 (de 5,05 a 5,15)").
- **Semillas 0, 1 y 2**, de a una (nunca dos corridas a la vez: ensucia el reloj). La 0 es la
  oficial y sus elegidos van al cara a cara.
- **Reloj:** la evolución usa los 6 núcleos (`workers=6`, como el P1) y PPO un proceso (medido
  en la etapa 2: más hilos de torch no lo apuran). Se dice en el resumen.
- **Colores de la pareja:** evolución = el azul del P1 (`theme.LEADER`, su color de siempre);
  PPO = un naranja que pase el validador de dataviz contra el panel, el asfalto y el pasto
  (empezar por `#E07B39`). Van en `rl/theme.py` y se usan igual en el cara a cara. La ventana de
  práctica de la etapa 2 sigue azul hasta la etapa 4.
- **Archivos de una corrida:** `runs/p03/comparacion/<metodo>-s<semilla>.csv` (los candidatos)
  y `.npz` (el elegido: campeón del P1 para la evolución, piloto con comentarista para PPO).
  `<metodo>` es `evolucion` o `ppo`.

## Restricciones globales
- Todo dentro de `proyectos/p03_refuerzo/`. `autos/` es copia exacta del P1 y **no se edita**.
- Solo `rl/training.py`, `train_ppo.py`, `compare.py` y sus tests importan torch o SB3. La
  evolución, la regla, el informe y el gráfico andan sin PyTorch.
- Las perillas de `--set` valen para los dos métodos a la vez (`Config`, `EnvConfig`,
  `PPOConfig`): mismo cerebro (`hidden_neurons`), misma pista, mismo auto. Las de la evolución
  (`n_cars`, `elite`...) son de la `Config` del P1, de fábrica.
- Tests `tests/test_p03_<tema>.py`, en CPU, sin ventana, con corridas de juguete: todo el P3 en
  menos de un minuto. `python -m pytest -q` del taller sigue pasando. Ruff limpio.
- Código en inglés; comentarios, docstrings y mensajes en castellano. Commits en castellano con
  la línea `Co-Authored-By` de la sesión.
- Gráficos con la dirección visual del P1 (panel claro, Barlow, `_quiet_axes`, etiquetas al final
  de cada línea) y el skill dataviz; se revisan con una captura.

## Lo que más puede fallar sin que lo pruebe un test obvio (Review Focus)
1. **Contar distinto las horas de cada uno:** si la evolución y PPO no miden con la misma vara,
   la comparación entera miente. Test en la tarea 1 (`test_same_yardstick`).
2. **Pasarse del presupuesto:** la generación que lo cruza, o el examen final de PPO, quedan
   afuera de la cuenta. Tests en la tarea 2 (`test_evolution_never_exceeds_budget`) y en la 3
   (`test_ppo_fits_budget_with_final_exam`).
3. **Elegir con dos reglas distintas:** que la libreta de PPO guarde un piloto y `elect` diga
   otro. Test en la tarea 3 (`test_coach_best_is_elected`).
4. **Mezclar corridas distintas en la misma carpeta** (otro presupuesto u otras perillas):
   el informe tiene que negarse con un mensaje claro. Test en la tarea 4
   (`test_report_rejects_mixed_runs`).
5. **Una corrida que nunca da la vuelta** (presupuesto chico, perilla mala): hitos vacíos,
   mejor vuelta infinita, sin candidato. Ni el resumen ni el gráfico se rompen. Test en la tarea 4
   (`test_summary_without_laps`).

---

### Task 1: la misma vara y la misma regla

**Archivos:**
- Crear: `rl/evolution_run.py` (la parte de contar)
- Modificar: `rl/evaluation.py`
- Test: `tests/test_p03_evolution_run.py`, `tests/test_p03_training.py` (solo `better`)

**Interfaces:**
- Produce (`rl/evaluation.py`): `better(exam: Exam, than: Exam | None) -> bool` (la regla de
  arriba; `than=None` → True) y `exam_of(result: RaceResult, on_track: np.ndarray, i: int,
  track: Track) -> Exam` (el examen del auto `i` sacado de una tanda: vueltas, mejor vuelta,
  cómo terminó y `seconds = on_track[i]`).
- Produce (`rl/evolution_run.py`): `run_counted_race(brains: Brains, cfg: Config) ->
  tuple[RaceResult, np.ndarray]`: la tanda del P1 entera y los segundos en pista de cada auto
  (N,), sumando `cfg.dt` por tic a los vivos antes de moverse (como `Episodes`).
- Produce: `CountedRaces(cfg)`, como `ParallelRaces` del P1: `run(brains) -> tuple[RaceResult,
  np.ndarray]` (reparte los autos en `cfg.workers` núcleos; con 1, acá mismo) y `close()`.

- [ ] **Paso 1: tests:** `test_same_yardstick` (el campeón gen 29 y 7 cerebros al azar: la suma
  de `on_track` es igual a `Episodes.driving_seconds` manejando esos mismos cerebros hasta que
  terminan todos, con tolerancia 1e-9), `test_exam_of_matches_take_exam` (en una tanda de 8
  cerebros, para cada auto `exam_of(...) == take_exam(brains.select([i]), cfg)`, todos los
  campos), `test_counted_races_split_is_the_same` (`workers=2` da lo mismo que `workers=1`),
  `test_better_rule` (más vueltas gana; a igual vuelta, la más rápida; empate total → False;
  contra None → True).
- [ ] **Paso 2:** implementar. `run_counted_race` usa `Race` del P1 tic por tic (`race.step()`).
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 3: la misma vara para los dos".

### Task 2: candidatos, corridas y la evolución con presupuesto

**Archivos:**
- Crear: `rl/comparison.py`; completar `rl/evolution_run.py`
- Test: `tests/test_p03_comparison.py`, `tests/test_p03_evolution_run.py`

**Interfaces:**
- Produce (`rl/comparison.py`, sin torch): `METHODS = ("evolucion", "ppo")`;
  `Candidate` (frozen): `point: int` (generación o ronda), `practice_seconds: float`,
  `wall_seconds: float`, `exam: Exam`, `brains: Brains | None` (None si se leyó de la tabla);
  `Run` (frozen): `method: str`, `seed: int`, `budget_seconds: float`, `candidates:
  tuple[Candidate, ...]`, `wall_seconds: float`, `knobs: tuple[str, ...] = ()` (los `--set`
  de la corrida; `compare.py` los completa con `dataclasses.replace` antes de guardar).
- Produce: `elect(candidates, budget_seconds) -> Candidate | None` (el mejor con `better` entre
  los de `practice_seconds <= budget_seconds`), `first_lap(candidates) -> Candidate | None` y
  `first_full_exam(candidates) -> Candidate | None` (los hitos, en orden de práctica).
- Produce (`rl/evolution_run.py`): `evolve(cfg: Config, budget_seconds: float, on_candidate:
  Callable[[Candidate], None] | None = None) -> Run`: la `Evolution` del P1 sin tocarla
  (`close_generation(result)` con el resultado de `CountedRaces`). Por generación: si sumar sus
  segundos pasa el presupuesto, se descarta y termina; si no, candidato = su mejor auto con
  `better` y `exam_of`, con las horas acumuladas y el reloj.

- [ ] **Paso 1: tests** (evolución de juguete: `n_cars=20, elite=2, race_seconds=3, workers=1`):
  `test_elect_respects_budget_and_rule`, `test_milestones` (candidatos armados a mano, también
  sin ninguno que llegue), `test_evolve_is_the_p01_evolution` (las mismas generaciones y puntajes
  que `Evolution.run_generations` con la misma semilla), `test_evolution_never_exceeds_budget`
  (el último candidato tiene `practice_seconds <= budget` y la generación siguiente se habría
  pasado), `test_generation_candidate_is_its_best_car` (su examen es el de `take_exam` del mejor
  auto de esa generación), `test_budget_smaller_than_first_generation` (Run sin candidatos;
  `elect` da None).
- [ ] **Paso 2:** implementar.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 3: la evolución con presupuesto".

### Task 3: PPO con presupuesto

**Archivos:**
- Modificar: `rl/training.py`
- Test: `tests/test_p03_training.py`

**Interfaces:**
- Consume: `Candidate`, `Run`, `elect` (tarea 2); `better` (tarea 1).
- Produce: `Coach.exam_seconds: float` (suma de los exámenes), `Coach.practice_seconds`
  (manejo de la planilla + exámenes) y `Coach.candidates: list[Candidate]` (uno por examen,
  incluido el final, con `point` = la ronda). `Coach.examine` usa `better`.
- Produce: `Budget(BaseCallback)`: `Budget(coach, budget_seconds)`: corta (`_on_step` devuelve
  False) cuando `coach.practice_seconds + cfg.race_seconds >= budget_seconds` (la reserva del
  examen final).
- Produce: `train(..., budget_seconds: float | None = None)`: con presupuesto, `total_steps` deja
  de mandar (se pasa un tope holgado: `ceil(budget_seconds / cfg.dt) + round_steps`) y `Budget`
  va después de la libreta.
- Produce: `ppo_run(cfg, env_cfg, ppo_cfg, budget_seconds, save_path=None) -> tuple[Run,
  Pilot]`: entrena con presupuesto y devuelve la corrida y el mejor piloto (`coach.best`).

- [ ] **Paso 1: tests** (juguete de la etapa 2, `race_seconds=3`, presupuesto de unos 40 s de
  manejo): `test_ppo_fits_budget_with_final_exam` (`coach.practice_seconds <= budget` y el
  último candidato es el examen final), `test_exam_seconds_count` (`practice_seconds ==
  driving_seconds + exam_seconds`), `test_coach_best_is_elected` (`coach.best.brains` igual a
  `elect(run.candidates, budget).brains`), `test_without_budget_nothing_changes` (sin
  presupuesto, la misma semilla da los mismos 74 números que antes de este cambio).
- [ ] **Paso 2:** implementar.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 3: PPO con presupuesto".

### Task 4: guardar las corridas, el resumen y el gráfico

**Archivos:**
- Crear: `rl/theme.py`, `rl/compare_report.py`
- Test: `tests/test_p03_compare_report.py`

**Interfaces:**
- Produce (`rl/theme.py`): `EVOLUTION` (= `autos.theme.LEADER`) y `PPO` (el naranja validado;
  el docstring anota los contrastes que dio el validador).
- Produce (`rl/compare_report.py`, sin torch): `save_run_csv(run, path)` (columnas `punto,
  horas_de_manejo, reloj_s, vueltas, mejor_vuelta_s, termino, presupuesto_h, reloj_total_s,
  perillas`; `perillas` es `run.knobs` unidas con espacios) y `load_run(path) -> Run` (método y
  semilla salen del nombre del archivo; `brains=None`).
- Produce: `Row` (frozen): una fila por corrida: método, semilla, vueltas del elegido a la hora,
  elegido al presupuesto (vueltas, mejor vuelta, cómo terminó, punto), horas y minutos de reloj
  hasta la primera vuelta y hasta aguantar los 45 s, reloj total, y el examen en la Costanera
  (vueltas, cómo terminó). `summarize(runs, budget_seconds, away: dict[tuple[str, int], Exam])
  -> list[Row]`.
- Produce: `verdict(evolution: list[float], ppo: list[float], higher_is_better: bool) -> str`
  ("evolucion", "ppo", "empate" o "sin veredicto") y `save_summary_md(rows, path)`: la tabla por
  semilla y la de medianas con rango y veredicto por medida.
- Produce: `save_comparison_chart(runs, path, budget_seconds, lang="es")`: dos paneles con el
  mismo eje de vueltas en el examen de 45 s; izquierda contra horas de manejo, derecha contra
  minutos de reloj. Una línea por corrida en escalones (`drawstyle="steps-post"`: lo que vale
  cada candidato hasta el próximo), color por método, semilla 0 gruesa y las otras finas y más
  claras, etiqueta al final en vez de leyenda. Textos en castellano e inglés.

- [ ] **Paso 1: tests:** `test_run_csv_round_trip`, `test_verdict` (rangos separados gana el
  mejor según `higher_is_better`; rangos que se tocan → empate; una semilla → sin veredicto),
  `test_summary_without_laps` (una corrida sin candidatos y otra que nunca da la vuelta: `Row`
  con celdas vacías, el md y el gráfico se guardan), `test_report_rejects_mixed_runs` (dos CSV
  con distinto `presupuesto_h` o distintas `perillas` → ValueError que lo dice),
  `test_chart_both_languages` (guarda el PNG en `es` y en `en`).
- [ ] **Paso 2:** implementar; elegir el naranja con el validador de dataviz.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 3: el informe de la comparación".

### Task 5: `compare.py`, la corrida de verdad y el resumen

**Archivos:**
- Crear: `compare.py`, `experimentos/p03_comparacion.md` (en el taller),
  `champions/duelo-evolucion.npz`, `champions/duelo-ppo.npz`, `docs/comparacion.png`
- Modificar: `.vscode/launch.json` del taller ("Premios: comparar con la evolución" y "Premios:
  comparar rápido (2 h, una semilla)")
- Test: `tests/test_p03_compare.py`

**Interfaces:**
- Produce: `compare.py [--hours 20] [--seeds 0 1 2] [--only evolucion|ppo] [--fresh] [--set
  CAMPO=VALOR] [--out runs/p03/comparacion] [--lang es|en]`. Corre, de a una, las corridas que
  no estén en `--out` (con `--fresh`, todas): una línea por candidato nuevo (método, semilla,
  punto, horas, vueltas, reloj). Guarda `<metodo>-s<semilla>.csv` y `.npz` (evolución:
  `save_champion` con `generation` = punto; PPO: `save_pilot` del elegido). Después arma el
  informe con todo lo que hay en `--out`: examina a cada elegido en la Costanera (`take_exam` con
  `track_name="costanera"`), imprime la tabla y guarda `resumen.md` y `comparacion.png`.

- [ ] **Paso 1: tests:** `test_compare_writes_everything` (juguete: `--hours` de unos segundos,
  `--seeds 0`, perillas chicas: deja los 2 CSV, los 2 `.npz`, `resumen.md` y el PNG; el `.npz`
  de la evolución lo abre `load_champion` y el de PPO `load_pilot`), `test_compare_resumes`
  (con los archivos de la evolución ya hechos y `--only ppo`, no vuelve a correr la evolución y el
  informe tiene las dos), `test_bad_knob_exits_clearly` (`--set nope=1` → `SystemExit` con "No
  pude arrancar").
- [ ] **Paso 2:** implementar. Correr de verdad `python proyectos/p03_refuerzo/compare.py` (20 h,
  3 semillas, solo, sin otra cosa corriendo) y guardar la salida para el tour.
- [ ] **Paso 3:** mirar el gráfico y corregir lo que se vea mal; copiarlo a
  `docs/comparacion.png` (y en inglés a `docs/comparacion-en.png`, para el README). Copiar los
  elegidos de la semilla 0 a `champions/duelo-evolucion.npz` y `champions/duelo-ppo.npz`.
  Escribir `experimentos/p03_comparacion.md`: la tabla, el veredicto y la lectura en criollo.
- [ ] **Paso 4:** tests y ruff; commit "P3 etapa 3: la comparación de verdad".

### Task 6: revisión, tour, perillas y PR
- [ ] Agente `revisor` y plugin code-review sobre el diff de la etapa; arreglar lo importante.
- [ ] `python -m pytest -q` del taller entero y ruff.
- [ ] Tour en `docs/tour-etapa-3.md` (una ficha por pieza: la vara, la regla, el candidato, el
  presupuesto, el veredicto, el gráfico). Perillas medidas con `--out` aparte, una semilla
  (orientativo): el cerebro grande para los dos (`hidden_neurons=32`), largar en cualquier lado
  para PPO (`random_start=true`, ¿ayuda en la Costanera?) y la foto a la hora contra a las 20 h
  (sale del informe, sin correr nada). Se suman a `experimentos/p03_comparacion.md`.
- [ ] `herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars`, rama `etapa-3`, PR en el
  repo privado con la revisión y las decisiones como comentarios (entra también
  `docs/tour-etapa-2.md` si no estaba). Merge solo con el OK de Lucas.
