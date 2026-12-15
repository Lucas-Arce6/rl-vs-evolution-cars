# Etapa 4: el cara a cara (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en las etapas 1 a 3)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** la pantalla estrella del proyecto. El campeón de la evolución y el piloto de PPO
(los elegidos de la semilla 0 de la etapa 3) corren juntos en la misma tanda, como fantasmas que
no chocan entre sí, en el Parque o en la Costanera. El panel muestra quién va adelante y por
cuánto, los tiempos vuelta por vuelta y **el comentarista** del auto de PPO. Con ventana, sin
ventana (`--headless`), captura y GIF.

**Arquitectura:** `duel.py` (el programa) arma un `Duel` (`rl/duel.py`, sin Pygame): una tanda
del P1 (`Race` con `Brains.concat([evolución, PPO])`) más lo que la tanda no anota: cada vuelta
cronometrada, el intervalo entre los dos y la vuelta del comentarista. `rl/render_duel.py` solo
mira el `Duel` y lo pinta. `rl/recording.py` le pasa los cuadros a ffmpeg (GIF o MP4), como el
`record.py` del P1.

**Stack:** Python 3.13, NumPy 2.5.5, Pygame 2.6.1, pytest, ruff. ffmpeg (ya instalado, no es una
dependencia de Python) solo para el GIF. Sin dependencias nuevas. Ni torch ni SB3: el cara a cara
anda con NumPy.

**Spec:** `proyectos/p03_refuerzo/docs/diseno.md` (secciones "La foto del proyecto", "El cara a
cara", "Dirección visual", "Etapas", 4).

## Lo que ya se midió (antes de escribir este plan)
Los dos rivales, juntos en una tanda de 45 s (`champions/duelo-*.npz`):
- **Parque:** evolución 5,12 vueltas (9,48 la primera y 8,62 las otras) contra PPO 5,08 (9,60 y
  8,68). La evolución va adelante toda la tanda y la diferencia crece sola: al final le saca 17
  muestras de pista (unos 0,4 s).
- **Costanera** (ninguno la vio): 4,81 contra 4,79. En la 4.ª vuelta PPO es más rápido (9,20
  contra 9,23).
- **Doblan por el mismo lugar:** a 2 px de distancia en promedio y 7 como mucho (la pista mide
  80). Los dos van siempre a fondo (pedal sigmoide): la diferencia está en milímetros de trazada.
- **El comentarista** dice ~69 monedas casi toda la vuelta y ~43 parado en la largada. Baja en
  un solo lugar de cada pista: a 65 en la curva del Parque donde el auto pasa a 10 px de la pared
  (a 3/4 de vuelta) y a 56 en la primera horquilla de la Costanera.
- **Perillas del mundo:** con `max_speed=360` los dos chocan **en esa misma curva** del Parque
  (0,76 vueltas). Con `track_width=50` en la Costanera la evolución aguanta (4,65 vueltas) y PPO
  choca a las 0,25. Con `ray_length=100` casi nada cambia (5,07 contra 5,06).

## Decisiones de Claude (revisalas)
- **Una sola tanda del P1** para los dos (`Brains.concat`), como dice el diseño: el mismo mundo,
  literal. Por eso los rivales tienen que haber aprendido con el mismo auto y el mismo cerebro
  (forma y pedal); si no, el programa se niega y dice por qué.
- **Quién gana:** la regla de siempre (`better`: más vueltas, después la mejor vuelta). Empate si
  ninguno es mejor (por ejemplo, los dos chocan en el mismo punto).
- **El intervalo**, como en la Fórmula 1: cuántos segundos después pasó el de atrás por **el
  último punto de la pista que pasaron los dos**. Cambia solo cuando el de atrás avanza, así el
  número no titila. Largan del mismo punto: hasta que uno se adelanta, "parejos".
- **El comentarista en el panel:** un número grande ("espera cobrar 69 monedas") y **la vuelta
  del comentarista**: un gráfico con la vuelta entera de izquierda a derecha (de largada a
  largada), franjas suaves donde hay curvas con pianito, la vuelta de ahora en naranja y la
  anterior en gris. Así se ve que baja siempre en el mismo lugar. Escala fija: de la mitad a lo
  máximo que puede esperar (`expected_top`, que pasa de `train_ppo.py` a `rl/critic.py` para no
  necesitar SB3).
- **En la pista:** los dos autos con borde claro y un cartelito con su nombre (el de la
  evolución arriba del auto, el de PPO abajo, para que no se pisen cuando van pegados). Rayos de
  los dos con la V, cada uno en un tono claro de su color (el par ya validado de las trazadas del
  P1: `TRAIL_GAS` y `TRAIL_BRAKE`). Checkpoints apagados de fábrica (C). Al terminar, una tarjeta
  en el medio de la pista con el resultado.
- **Sin trazadas:** doblan por el mismo lugar; una línea arriba de la otra no diría nada.
- **El panel, de arriba abajo:** título, pista y tiempo; la torre de posiciones (1 y 2, nombre,
  generación o ronda, vueltas del primero e intervalo del segundo, o "chocó"); vuelta por vuelta
  (la más rápida de cada vuelta en tinta oscura con un punto del color del que la ganó, la otra
  en gris; se ven las últimas 5 y la mejor); el comentarista. Teclas abajo.
- **Rivales:** de fábrica, `champions/duelo-evolucion.npz` y `champions/duelo-ppo.npz` (el
  panel dice "los elegidos de la comparación, 20 h de manejo cada uno"). Con `--evolution` y
  `--ppo` se cargan otros; el de PPO tiene que ser un piloto (trae comentarista).
- **`--set`** cambia el mundo para los dos a la vez. No se puede tocar lo que es parte del
  cerebro (`n_rays`, `hidden_neurons`, `pedal_activation`) ni la pista (va con `--track`), como
  en el `champion.py` del P1.
- **El GIF:** la tanda entera del Parque al doble de velocidad (20 cuadros por segundo, uno cada
  6 tics), 1100 px de ancho y el final quieto 3 s. Si pasa de 5 MB, menos cuadros o menos ancho.
  Va a `docs/duelo-parque.gif` (para el README de la etapa 5).

## Restricciones globales
- Todo dentro de `proyectos/p03_refuerzo/`. `autos/` es copia exacta del P1 y **no se edita**.
- `rl/duel.py`, `rl/render_duel.py`, `rl/recording.py` y `duel.py` no importan torch ni SB3.
  La lógica (`rl/duel.py`) tampoco importa Pygame.
- Paso fijo de 1/60 s: con ventana, sin ventana y en el GIF, la misma tanda da lo mismo.
- Colores solo desde `autos/theme.py` y `rl/theme.py`; Barlow; panel claro de la hoja de tiempos.
  Cada pantalla se revisa con una captura (skills frontend-design y dataviz).
- Tests `tests/test_p03_<tema>.py`, en CPU, sin ventana (`SDL_VIDEODRIVER=dummy`), rápidos.
  `python -m pytest -q` del taller sigue pasando. Ruff limpio.
- Código en inglés; comentarios, docstrings y mensajes en castellano. Commits en castellano con
  la línea `Co-Authored-By` de la sesión.

## Lo que más puede fallar sin que lo pruebe un test obvio (Review Focus)
1. **Un rival que choca o lo saca el comisario** (con perillas): posiciones, intervalo y tarjeta
   final no se rompen, y el que sigue lo pasa. Test en la tarea 1 (`test_crashed_rival_is_passed`,
   Costanera con `track_width=50`).
2. **La largada:** los dos en el mismo punto. Nadie va primero ni hay intervalo hasta que uno se
   adelanta. Test en la tarea 1 (`test_start_is_even`).
3. **Una tanda larga** (`race_seconds=120`, 13 vueltas): la tabla de vueltas no pisa al
   comentarista ni a las teclas. Test en la tarea 3 (`test_panel_fits_long_race`).
4. **Rivales que no encajan** (otro auto, otro tamaño de cerebro, un campeón sin comentarista en
   `--ppo`): mensaje claro, sin traceback. Tests en la tarea 1 (`test_rejects_mismatched_rivals`)
   y en la 4 (`test_bad_rival_exits_clearly`).
5. **Sin ffmpeg:** `--record` dice cómo instalarlo; la ventana y `--headless` andan igual. Test
   en la tarea 4 (`test_record_without_ffmpeg`).

---

### Task 1: la tanda del cara a cara

**Archivos:**
- Crear: `rl/duel.py`
- Test: `tests/test_p03_duel.py`

**Interfaces:**
- Produce: `Rival` (frozen): `key: str` ("evolucion" o "ppo"), `name: str` ("Evolución",
  "PPO"), `detail: str` ("generación 15", "ronda 293"), `brains: Brains` (N = 1), `cfg: Config`,
  `critic: Critic | None`. `rival_from_champion(champion) -> Rival` y `rival_from_pilot(pilot) ->
  Rival`.
- Produce: `duel_config(a: Rival, b: Rival, overrides: list[str]) -> Config`: ValueError si los
  dos no tienen el mismo mundo (todas las perillas iguales salvo `DRIVING_FREE` = ventana, `fps`,
  `weight_scale`, las de la evolución, `workers`, `seed` y `track_name`), si los cerebros no
  tienen la misma forma o pedal, o si `overrides` toca `n_rays`, `hidden_neurons`,
  `pedal_activation` o `track_name`. El mensaje nombra la perilla y los dos valores.
- Produce: `Duel(rivals: tuple[Rival, Rival], cfg: Config, track_name: str)` (`rivals[0]` es la
  evolución y `rivals[1]` el de PPO, el del comentarista; el auto `i` de la tanda es `rivals[i]`):
  `start(track_name
  | None)`, `next_track()`, `tick()` (no hace nada en pausa o terminada), `paused: bool`,
  `race: Race`, `track: Track`, `done: bool`, `lap_times: list[list[float]]` (cada vuelta de
  cada auto, en segundos), `ended_at: np.ndarray` (2,) (cuándo salió de carrera, o el tiempo
  actual si sigue), `standing() -> Standing` y `verdict() -> Verdict | None` (None mientras
  corre).
- Produce: `Standing` (frozen): `order: tuple[int, int]` (primero, segundo), `interval: float |
  None` (None si van parejos o si el segundo está fuera de carrera), `even: bool`.
- Produce: `Verdict` (frozen): `exams: tuple[Exam, Exam]` (con `exam_of`), `winner: int | None`
  (None = empate), `interval: float | None` (el final, None si el que perdió no terminó).
- Produce: `run_duel(rivals, cfg, track_name) -> tuple[Verdict, list[list[float]]]`: la tanda
  entera sin dibujar.

- [ ] **Paso 1: tests** (con los rivales de `champions/`): `test_same_world` (para cada auto, el
  `Exam` del veredicto es igual, todos los campos, a `take_exam` del rival solo, en el Parque y
  en la Costanera), `test_lap_times` (el mínimo de `lap_times[i]` es `race.best_lap[i]`; Parque:
  5 vueltas cada uno; la primera de la evolución 9,48 s ± 0,02), `test_start_is_even` (antes del
  primer tic y en el primero: `standing().even`, `interval` None), `test_interval_is_stable`
  (en el Parque, tic a tic: o van parejos o la evolución va primera; el intervalo nunca baja de
  0 y al final está entre 0,3 y 0,5 s), `test_crashed_rival_is_passed` (Costanera con
  `track_width=50`: PPO choca, `standing()` lo pone segundo con `interval` None, `verdict().winner
  == 0` e `interval` None), `test_twins_tie` (el piloto de PPO contra sí mismo: parejos toda la
  tanda y `winner` None), `test_rejects_mismatched_rivals` (otro
  `max_speed`, otro `hidden_neurons`, `--set hidden_neurons=4`, `--set track_name=costanera`:
  ValueError con el nombre de la perilla), `test_restart_and_next_track` (R deja todo en cero;
  P va de Parque a Costanera y vuelve).
- [ ] **Paso 2:** implementar. El intervalo guarda, por auto, en qué segundo llegó por primera
  vez a cada muestra de pista (`best_progress`); si salta varias en un tic, todas con ese
  segundo. Intervalo del segundo = su llegada al punto `p` (su `best_progress`) menos la del
  primero al mismo `p`. Orden: más `best_progress`; a igualdad, el que llegó antes.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 4: la tanda del cara a cara".

### Task 2: el comentarista de la vuelta

**Archivos:**
- Modificar: `rl/critic.py` (recibe `expected_top` y `TOP_MARGIN`), `train_ppo.py` (los importa
  de ahí), `rl/duel.py`
- Test: `tests/test_p03_duel.py`

**Interfaces:**
- Produce (`rl/critic.py`): `expected_top(cfg, env_cfg, ppo_cfg) -> float`, igual que hoy.
  `train_ppo.expected_top` sigue existiendo (importado), así los tests de la etapa 2 no cambian.
- Produce (`rl/duel.py`): `CommentatorLap(n_samples: int)`: `add(progress: int, value: float)`,
  `current: np.ndarray` y `previous: np.ndarray` (S,) con NaN donde todavía no pasó; al cruzar la
  largada, la de ahora pasa a ser la anterior.
- Produce: `Duel.expected: float` (lo que espera cobrar el auto de PPO ahora, `critic.value`
  sobre `race.inputs` de ese auto), `Duel.commentator: CommentatorLap` y `Duel.expected_top:
  float` (del piloto: `expected_top(pilot.cfg, pilot.env_cfg, pilot.ppo_cfg)`; `Rival` suma
  `expected_top: float | None`). Si el rival de PPO no tiene comentarista, `Duel` da ValueError.

- [ ] **Paso 1: tests:** `test_commentator_sees_what_the_pilot_sees` (en varios tics,
  `duel.expected == critic.value(brain_inputs(readings, speed, cfg))` del auto de PPO),
  `test_commentator_lap_rolls_over` (con `add` a mano: al pasar de la muestra S-1 de la vuelta 0
  a la 0 de la vuelta 1, `previous` es la vuelta 0 y `current` empieza vacía),
  `test_commentator_dips_in_the_curve` (Parque, vuelta completa: el mínimo de `previous` cae
  entre 0,65 y 0,85 de la vuelta y es al menos 3 monedas menor que la mediana),
  `test_expected_top_moved` (`train_ppo.expected_top is rl.critic.expected_top`).
- [ ] **Paso 2:** implementar.
- [ ] **Paso 3:** tests (los de la etapa 2 también) y ruff; commit "P3 etapa 4: el comentarista
  de la vuelta".

### Task 3: el dibujo del cara a cara

**Archivos:**
- Crear: `rl/render_duel.py`
- Modificar: `rl/theme.py` (suma `RAY_COLORS = {"evolucion": theme.TRAIL_GAS, "ppo":
  theme.TRAIL_BRAKE}`; el color de cada auto sale de `METHOD_COLORS[rival.key]`)
- Test: `tests/test_p03_render_duel.py`

**Interfaces:**
- Consume: `Duel`, `Standing`, `Verdict`, `CommentatorLap` (tareas 1 y 2).
- Produce: `DuelRenderer(surface, track, cfg)` (hereda `RaceRenderer`): `draw(duel: Duel,
  show_checkpoints=False, show_sensors=True)`. Dibuja: fondo, los dos autos (el de atrás primero)
  con su color y borde, sus cartelitos (`TAG_OFFSET = 20` px, evolución arriba y PPO abajo), sus
  rayos con V, el anillo rojo del P1 donde chocó cada uno y, al terminar, la tarjeta del
  resultado en el medio de la pista.
- Produce: `draw_duel_panel(surface, duel, cfg, note: str) -> float` (dónde termina lo de arriba,
  para el test de las teclas) y `duel_keys_top(cfg) -> float`. `KEYS`: P otra pista, R largar
  de nuevo, Espacio pausa, V/C rayos y checkpoints, Esc salir.
- Produce: `verdict_lines(verdict, rivals) -> tuple[str, str]`: "Ganó la evolución" / "5.12
  contra 5.08 vueltas, 0.42 s adelante"; si el otro no terminó, "PPO chocó a los 2.1 s" (o "lo
  sacó el comisario"); empate: "Empate" / "Los dos llegaron al mismo punto".
- Produce: `CommentatorChart(width, height)`: `draw(surface, x, y, lap: CommentatorLap, top:
  float, curves: np.ndarray) -> float`. Escala de `top / 2` a `top` (`PROFILE_FLOOR = 0.5`),
  dos líneas de grilla con su número (el primer y el último múltiplo de 10 adentro), franjas de
  `kerb_sides(track)` (izquierda o derecha), la vuelta anterior en `AVERAGE`, la de ahora en
  `PPO` con un punto donde está el auto, y abajo "largada … largada".

- [ ] **Paso 1: tests** (`SDL_VIDEODRIVER=dummy`, ventana de 1280 × 800):
  `test_draws_a_whole_race` (Parque entero, un cuadro cada 30 tics, sin errores),
  `test_panel_fits_long_race` (`race_seconds=120`, al final: `draw_duel_panel(...) <=
  duel_keys_top(cfg)`), `test_panel_fits_crash` (Costanera con `track_width=50`, al final, lo
  mismo), `test_verdict_lines` (los tres casos con veredictos armados a mano),
  `test_tags_do_not_overlap_at_start` (los rectángulos de los dos cartelitos no se tocan en la
  largada, con los dos autos en el mismo punto).
- [ ] **Paso 2:** implementar. Mirar capturas de tres momentos (largada, mitad, final) en las
  dos pistas y corregir lo que se vea mal antes de seguir.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 4: el dibujo del cara a cara".

### Task 4: `duel.py` y el GIF

**Archivos:**
- Crear: `duel.py`, `rl/recording.py`
- Modificar: `.vscode/launch.json` del taller ("Premios: el cara a cara" y "Premios: el cara a
  cara sin ventana")
- Test: `tests/test_p03_duel_program.py`, `tests/test_p03_recording.py`

**Interfaces:**
- Produce (`rl/recording.py`, adaptado del `record.py` del P1): `ffmpeg_command(path, size,
  fps, ffmpeg="ffmpeg") -> list[str]` (GIF con paleta de toda la toma y solo el rectángulo que
  cambia; MP4 H.264 yuv420p; otra extensión → ValueError), `find_ffmpeg() -> str` (SystemExit con
  "winget install ffmpeg" si no está), `scaled_size(size, width)`, `write(frames, path, fps,
  width, ffmpeg) -> int`.
- Produce: `duel.py [--track parque|costanera] [--evolution PATH] [--ppo PATH] [--set
  CAMPO=VALOR] [--headless] [--screenshot PNG] [--seconds 8] [--record GIF|MP4] [--speed 2]`.
  `--headless`: por pista (primero la de casa), la tabla vuelta por vuelta, las vueltas de cada
  uno y el veredicto en palabras (`verdict_lines`). `--screenshot`: corre `--seconds` y guarda el
  cuadro. `--record`: la tanda entera, un cuadro cada `3 * speed` tics a 20 por segundo, 1100 px,
  el último cuadro repetido 3 s. Errores de rivales o perillas: SystemExit "No pude arrancar: …".

- [ ] **Paso 1: tests:** `test_headless_prints_both_tracks` (salida con "Parque", "Costanera",
  "Ganó la evolución" y "5.12"), `test_screenshot` (deja un PNG de 1280 × 800),
  `test_bad_rival_exits_clearly` (`--ppo champions/duelo-evolucion.npz` y `--set nope=1` →
  SystemExit con "No pude arrancar"), `test_ffmpeg_command` (GIF y MP4 llevan sus filtros;
  `.avi` → ValueError), `test_record_without_ffmpeg` (con `shutil.which` devolviendo None:
  SystemExit con "winget install ffmpeg"), `test_record_gif` (si hay ffmpeg, si no se saltea:
  `--record` con `--set race_seconds=1` deja un GIF que empieza con `GIF89a`).
- [ ] **Paso 2:** implementar. La ventana, como `watch_exam` del P1: un `DuelRenderer` por
  pista, 60 cuadros por segundo, teclas del panel.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 4: duel.py y el GIF".

### Task 5: las imágenes, revisión, tour, perillas y PR
- [ ] `docs/etapa4.png` (captura a mitad de tanda en el Parque) y `docs/duelo-parque.gif`;
  mirarlas, medir el GIF (menos de 5 MB) y corregir lo que haga falta.
- [ ] Agente `revisor` y plugin code-review sobre el diff de la etapa; arreglar lo importante.
- [ ] `python -m pytest -q` del taller entero y ruff.
- [ ] Tour en `docs/tour-etapa-4.md` (una ficha por pieza: la tanda de dos, el intervalo, el
  veredicto, la vuelta del comentarista, los cartelitos, el GIF). Perillas para tocar con Lucas
  (ya medidas arriba): `max_speed=360` (los dos chocan donde se preocupa el comentarista),
  `track_width=50` en la Costanera (la evolución aguanta, PPO no) y `ray_length=100` (casi nada
  cambia: van a fondo y doblan con lo que tienen cerca). Resultados en
  `experimentos/p03_duelo.md`.
- [ ] `herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars`, rama `etapa-4`, PR en el
  repo privado con la revisión y las decisiones como comentarios (entra también
  `docs/tour-etapa-3.md` si no estaba). Merge solo con el OK de Lucas.
