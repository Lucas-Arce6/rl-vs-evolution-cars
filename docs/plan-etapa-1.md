# Etapa 1: el simulador del P1 como entorno de Gymnasium (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en el P1 y el P2)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** el mundo del Proyecto 1 convertido en un entorno de Gymnasium que paga monedas por
avanzar, en dos formas que usan el mismo código (un auto, y muchos autos juntos para entrenar), y
un programa para manejar con el teclado viendo el premio.

**Arquitectura:** el paquete `autos/` es una copia exacta del P1. Lo nuevo va en `rl/`:
`Episodes` lleva N intentos a la vez sobre un solo `Cars` del P1 (premio, choque, comisario,
tiempo). `CarEnv` (Gymnasium, un auto) y `CarsVecEnv` (SB3, N autos) son dos envolturas finitas de
`Episodes`. El piloto decide las salidas "crudas" del cerebro del P1 y el entorno les aplica la
activación del P1, así un piloto es un `Brains` del P1.

**Stack:** Python 3.13, NumPy 2.5.5, Pygame 2.6.1, gymnasium 1.4.0, stable-baselines3 2.9.2
(PyTorch 2.15 ya instalado), pytest, ruff.

**Spec:** `proyectos/p03_refuerzo/docs/diseno.md`

## Restricciones globales
- Todo dentro de `proyectos/p03_refuerzo/`. `autos/` es copia exacta del P1 y **no se edita**.
- La lógica (`rl/` salvo `render_reward.py` y `theme.py`) no importa Pygame.
- Perillas del auto: la `Config` del P1. Perillas del entorno: `EnvConfig` (tarea 2). `--set
  campo=valor` sirve para las dos.
- Paso fijo de 1/60 s. Semillas con `np.random.default_rng`. Rutas con `pathlib`.
- Tests `tests/test_p03_<tema>.py`, en CPU, sin ventana (`SDL_VIDEODRIVER=dummy`); todo el P3 en
  menos de un minuto. `python -m pytest -q` del taller entero tiene que seguir pasando.
- Los programas del P3 no se llaman como los del P1 ni los del P2.
- Código en inglés; comentarios, docstrings y mensajes en castellano. Ruff limpio. Commits en
  castellano, terminados con la línea `Co-Authored-By` de la sesión.
- Dirección visual del P1 (circuito de día y hoja de tiempos, Barlow, colores de `autos/theme.py`).
  Un color nuevo va en `rl/theme.py`, validado con el script del skill dataviz.

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **Fin por tiempo con los sensores apagados:** si el intento se corta por `race_seconds` y la
   observación final sale en 0 (como un auto chocado), PPO aprende "se acaba el tiempo = pared
   encima". La observación final de un auto truncado es lo que ve de verdad. Test en la tarea 4
   (`test_time_limit_is_truncated_with_real_observation`) y en la 6 (`test_truncation_flags`).
2. **Recortar las salidas crudas en el entorno:** SB3 ya las recorta a `±action_limit` antes de
   mandarlas; si el entorno también recorta, el campeón del P1 (que puede dar más de 10) ya no hace
   el mismo recorrido. El entorno no recorta nada. Test en la tarea 5
   (`test_env_passes_raw_actions_unclipped`).
3. **El reinicio automático de la planilla:** cuando un auto termina, solo esa fila vuelve a la
   largada (monedas, tiempo y comisario en 0), la observación que se devuelve es la nueva y la
   final viaja en `infos[i]["terminal_observation"]`. Test en la tarea 6
   (`test_same_as_separate_envs`).
4. **Largada al azar que paga el salto:** si un auto larga en la muestra 200 y cobra 200 monedas
   al primer paso, o larga ya "vencido" para el comisario, o cronometra media vuelta como vuelta
   entera. Tests en la tarea 4 (`test_random_start_*`).
5. **Perillas de sí o no:** en Python `bool("false")` da `True`. `--set random_start=false` tiene
   que dar `False`. Test en la tarea 2 (`test_bool_knobs_parse_words`).

---

### Task 1: la carpeta del proyecto y la copia exacta del simulador

**Archivos:**
- Crear: `proyectos/p03_refuerzo/{pyproject.toml, requirements.txt, conftest.py}` (README,
  LICENSE y `.gitignore` ya existen)
- Copiar: `proyectos/p01_autos/autos/` → `proyectos/p03_refuerzo/autos/` (sin `__pycache__`)
- Copiar: `proyectos/p01_autos/champions/parque-gen29.npz` → `proyectos/p03_refuerzo/champions/`
- Crear: `proyectos/p03_refuerzo/rl/__init__.py` (docstring: qué hay en el paquete)
- Test: `proyectos/p03_refuerzo/tests/test_p03_copy.py`

**Interfaces:**
- Produce: `import autos` (el del P1) y `import rl` desde los tests y los programas del P3.

- [ ] **Paso 1:** copiar `autos/` y el campeón; `pyproject.toml` como el del P1 (`name =
  "rl-vs-evolution-cars"`, `version = "0.1.0"`, `requires-python = ">=3.13"`, ruff
  `line-length = 100`, pytest `testpaths = ["tests"]`); `requirements.txt` con versiones fijas:
  numpy 2.5.5, pygame 2.6.1, matplotlib 3.11.2, gymnasium 1.4.0, stable-baselines3 2.9.2,
  torch 2.15.0 (comentario: el de CPU alcanza, PPO corre en el procesador), pytest 9.2.0, ruff
  0.17.6; `conftest.py` igual al del P1 (cada test en su carpeta temporal).
- [ ] **Paso 2: tests:** `test_autos_is_an_exact_copy_of_p01` (mismos archivos relativos, sin
  `__pycache__` ni `.pyc`, y mismos bytes), `test_champion_is_the_p01_one` (mismos bytes). Los dos
  se saltean con `pytest.skip` si no existe `Path(__file__).resolve().parents[2] / "p01_autos"`
  (el repo público no lo tiene). Mensaje de falla: qué archivo difiere y "los cambios al
  simulador se hacen en el P1 y se vuelven a copiar".
- [ ] **Paso 3:** `python -m pytest proyectos/p03_refuerzo -q` pasa y `python -m pytest -q` (el
  taller entero, con dos paquetes `autos`) también. **Commit:** "P3 etapa 1: carpeta del
  proyecto y copia exacta del simulador del P1".

### Task 2: las perillas del entorno

**Archivos:** crear `rl/config.py`; test `tests/test_p03_config.py`

**Interfaces:**
- Produce: `EnvConfig` (dataclass `frozen=True`): `coin_value: float = 1.0` (monedas por muestra
  de pista nueva), `crash_penalty: float = 0.0` (multa extra al chocar), `random_start: bool =
  False`, `action_repeat: int = 1` (tics que dura cada decisión), `action_limit: float = 10.0`
  (rango de las salidas crudas: SB3 recorta a `±action_limit`). Valida: `coin_value > 0`,
  `crash_penalty >= 0`, `action_repeat >= 1`, `action_limit > 0`, mensajes como los de la
  `Config` del P1.
- Produce: `EnvConfig.with_overrides(pairs: list[str], base: EnvConfig | None = None) ->
  EnvConfig`, como la del P1, más los `bool` (acepta `true/false`, `1/0`, `sí/si/no`, sin
  importar mayúsculas).
- Produce: `split_overrides(pairs: list[str]) -> tuple[list[str], list[str]]`: reparte los
  `campo=valor` entre la `Config` del P1 y `EnvConfig` por el nombre del campo. Un nombre que no
  está en ninguna da `ValueError` con las perillas de las dos.

- [ ] **Paso 1: tests que fallan:** `test_defaults` (los valores de arriba),
  `test_bool_knobs_parse_words` (`random_start=false` → `False`, `=Sí` → `True`, `=quizás` →
  error que dice cómo escribirlo), `test_invalid_values_explain` (`action_repeat=0`,
  `coin_value=-1`), `test_split_sends_each_knob_home` (`["max_speed=400", "random_start=true"]` →
  `(["max_speed=400"], ["random_start=true"])`), `test_unknown_knob_lists_both`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P3 etapa 1:
  perillas del entorno".

### Task 3: el piloto es un cerebro del P1

**Archivos:** crear `rl/pilot.py`; test `tests/test_p03_pilot.py`

**Interfaces:**
- Produce: `raw_outputs(brains: Brains, inputs: np.ndarray) -> np.ndarray`: `(N, 2)`, las
  salidas antes de la activación, con **la misma expresión** que `Brains.think` (para que dé
  idéntico, bit a bit).
- Produce: `controls(raw: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]`: `(steer,
  pedal)`, con `autos.brain.tanh` para el volante y `PEDAL_ACTIVATION[cfg.pedal_activation]` para
  el pedal (las mismas funciones del P1, no copias).

- [ ] **Paso 1: tests que fallan:** `test_controls_match_p01_think` (20 cerebros al azar, entradas
  al azar de 0 a 1, con `sigmoid` y con `tanh`: `np.array_equal(np.column_stack(controls(raw,
  cfg)), brains.think(x, cfg)[1])`), `test_raw_outputs_shape`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P3 etapa 1:
  el piloto como cerebro del P1".

### Task 4: el premio y los intentos

**Archivos:** crear `rl/reward.py`, `rl/episodes.py`; tests `tests/test_p03_reward.py`,
`tests/test_p03_episodes.py`

**Interfaces:**
- Consume: `EnvConfig`, `controls`, `raw_outputs` (tests); del P1: `Cars`, `Track`,
  `read_sensors`, `brain_inputs`, `n_inputs`, `Race`, `load_champion`, `autopilot` (tests).
- Produce: `coins_for(previous_best: np.ndarray, best: np.ndarray, crashed: np.ndarray, env_cfg:
  EnvConfig) -> np.ndarray`: `(best - previous_best) * coin_value - crash_penalty * crashed`.
- Produce: `StepResult` (dataclass, todo con N filas): `obs` `(N, I)` float64, `reward`,
  `terminated` (choque o comisario), `truncated` (se cumplió `race_seconds` sin terminar por
  otra cosa), `crashed`, `stalled`.
- Produce: `Episodes(n: int, track: Track, cfg: Config, env_cfg: EnvConfig, rng:
  np.random.Generator)`, con atributos `cars: Cars`, `rng` (se puede reemplazar), `time`,
  `since_checkpoint`, `best_lap`, `coins` (todos `(N,)`), `active` (`(N,)` bool: el intento sigue)
  y `driving_seconds: float` (suma del tiempo en pista de todos los autos desde que se creó).
  Métodos:
  - `observe() -> np.ndarray`: `(N, I)` float64, `brain_inputs(read_sensors(...), speed, cfg)`.
  - `reset_rows(which: np.ndarray, start_at: np.ndarray | None = None) -> np.ndarray`: vuelve a
    largar las filas marcadas (`start_at`: la muestra de largada de cada una; sin él, la largada o
    una al azar según `random_start`) y devuelve `observe()`.
  - `step(raw: np.ndarray) -> StepResult`: `(N, 2)` salidas crudas → `controls` →
    `step_controls`. Sin recortar nada.
  - `step_controls(steer: np.ndarray, pedal: np.ndarray) -> StepResult`: volante y pedal ya
    listos (teclado, piloto automático).
- El orden de cada tic es el de `Race.step`: `cars.step`, tiempo, cronómetro, comisario y recién
  después mirar. Después de mirar, los que llegaron a `race_seconds` quedan truncados (y se los
  saca de pista con `cars.retire`, ya con su observación guardada). Las filas no activas no se
  mueven, no suman tiempo ni monedas y devuelven sus banderas en `False`.
- Largada en la muestra `k`: posición `track.center[k]`, rumbo de `track.tangent[k]`, `progress =
  best_progress = k`, la cuenta del comisario arranca en `k // checkpoint_every` y la primera
  vuelta después de una largada que no es la línea no se cronometra.

- [ ] **Paso 1: tests que fallan** (`test_p03_reward.py`): `test_new_track_pays` (10 → 13: 3
  monedas), `test_going_back_or_repeating_pays_nothing` (13 → 13: 0),
  `test_crash_penalty_only_on_crash` (`crash_penalty=50`: 3 - 50 con choque, 3 sin).
- [ ] **Paso 2: tests que fallan** (`test_p03_episodes.py`):
  - `test_starts_at_the_line_like_p01` (pose igual a `track.start_pose()`, `obs` de forma
    `(N, 6)` y entre 0 y 1).
  - `test_same_world_as_p01_race` (parametrizado: Parque y Costanera; en la Costanera el campeón
    choca y así se prueba el choque): el campeón `champions/parque-gen29.npz` con
    `Race(brains, track, cfg)` paso a paso, y con `Episodes(1, ...)` usando `raw_outputs` sobre
    `observe()`. En cada tic, `x` e `y` iguales (`np.array_equal`); al final, mismo
    `best_progress`, choque, comisario, tiempo y mejor vuelta.
  - `test_same_world_when_marshal_retires` (un cerebro con el pedal en 0, `output_b[:, PEDAL] =
    -20`: los dos lo sacan por el comisario en el mismo tic).
  - `test_coins_add_up_to_p01_score` (con el campeón en el Parque: monedas = `best_progress`).
  - `test_crash_is_terminated_and_pays_penalty` (rumbo +90°, pedal a fondo, `crash_penalty=50`).
  - `test_time_limit_is_truncated_with_real_observation` (`race_seconds=1`, piloto automático: en
    el tic 60 `truncated` y no `terminated`, y esa fila de `obs` con velocidad > 0 y rayos > 0).
  - `test_finished_rows_stay_still_until_reset` (después del choque: premio 0, banderas en
    `False`, mismo `x`, mismo `time`).
  - `test_reset_rows_only_touches_those_rows` (N = 3, reiniciar la fila 1).
  - `test_random_start_is_on_track_and_does_not_pay_the_jump` (`random_start=True`, N = 50,
    semilla 0: largadas distintas, las 4 esquinas en el asfalto, monedas 0 al largar y el primer
    paso paga solo lo nuevo).
  - `test_random_start_first_lap_not_timed` (`start_at` = 5 muestras antes de la línea, piloto
    automático: al cruzar, `best_lap` sigue infinito; al cruzar de nuevo, ya no).
  - `test_action_repeat_repeats_and_stops_at_the_end` (`action_repeat=4`: un paso suma 4 tics; si
    choca en el segundo tic, el tiempo queda en 2 tics).
  - `test_driving_seconds_counts_only_cars_on_track` (N = 2, uno choca enseguida).
- [ ] **Paso 3:** fallan. **Paso 4:** implementar. El cronómetro y el comisario son los de
  `Race._time_laps` y `Race._marshal`, por auto. **Paso 5:** pasan. **Commit:** "P3 etapa 1: el
  premio y los intentos, el mismo mundo que el P1".

### Task 5: el entorno de un auto (Gymnasium)

**Archivos:** crear `rl/env.py`; test `tests/test_p03_env.py`

**Interfaces:**
- Consume: `Episodes`, `EnvConfig`.
- Produce: `observation_space(cfg: Config) -> spaces.Box` (`low=0`, `high=1`, forma `(n_rays +
  1,)`, `float32`) y `action_space(env_cfg: EnvConfig) -> spaces.Box` (`±action_limit`, forma
  `(2,)`, `float32`). Los usan las dos envolturas.
- Produce: `CarEnv(cfg: Config | None = None, env_cfg: EnvConfig | None = None, render_mode: str
  | None = None)`, un `gymnasium.Env` con `metadata = {"render_modes": [], "render_fps": 60}` y
  atributo `episodes: Episodes` (N = 1). `reset(*, seed=None, options=None) -> (obs float32,
  {})`: llama a `super().reset(seed=seed)` y usa `self.np_random` para la largada al azar.
  `step(action) -> (obs float32, reward float, terminated bool, truncated bool, info)`, con
  `info` = `crashed`, `stalled`, `coins` (del intento) y `best_lap`. No dibuja: el dibujo es de
  `render_reward.py`.

- [ ] **Paso 1: tests que fallan:** `test_passes_gymnasium_check`
  (`gymnasium.utils.env_checker.check_env(CarEnv(), skip_render_check=True)`),
  `test_passes_sb3_check` (`stable_baselines3.common.env_checker.check_env(CarEnv())`; el único
  aviso permitido es el de "symmetric and normalized Box", con un comentario: las salidas son
  crudas a propósito y la activación del P1 las aplasta), `test_spaces`,
  `test_reset_with_seed_is_repeatable` (`random_start=True`: misma semilla, misma `obs`; otra
  semilla, otra), `test_env_passes_raw_actions_unclipped` (con `monkeypatch` sobre
  `env.episodes.step`: le llega exactamente `[[0, 20]]`).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P3 etapa 1:
  el entorno de un auto pasa el chequeo de Gymnasium".

### Task 6: la planilla de muchos autos (VecEnv de SB3)

**Archivos:** crear `rl/vec_env.py`; test `tests/test_p03_vec_env.py`

**Interfaces:**
- Consume: `Episodes`, `observation_space`, `action_space`.
- Produce: `CarsVecEnv(n_envs: int, cfg: Config | None = None, env_cfg: EnvConfig | None = None,
  seed: int = 0)`, subclase de `stable_baselines3.common.vec_env.VecEnv`, con atributo `episodes`.
  `reset() -> np.ndarray` (`(n, I)` float32; si SB3 llamó a `seed(s)`, usa `self._seeds[0]` para
  sembrar el sorteo y después `_reset_seeds()`). `step_async(actions)` guarda; `step_wait() ->
  (obs, rewards float32, dones bool, infos)`: las filas que terminan llevan en su `info`
  `terminal_observation` (float32), `TimeLimit.truncated` (`truncated` y no `terminated`),
  `crashed`, `stalled`, `coins` y `best_lap`, y vuelven solas a largar (`reset_rows`).
  `get_attr` y `set_attr` leen y escriben en la planilla misma (`render_mode` es `None`, y hay
  que fijarlo antes de `super().__init__`, que lo pide); `env_method` da `NotImplementedError` con
  mensaje en castellano; `env_is_wrapped` da `[False] * n`; `close` no hace nada.

- [ ] **Paso 1: tests que fallan:** `test_same_as_separate_envs` (N = 4 contra 4 `CarEnv`, 400
  pasos con acciones al azar `normal(0, 2)` de una semilla fija: en cada paso `obs`, premios y
  `dones` iguales con `np.array_equal`; cuando uno termina, su `terminal_observation` es la `obs`
  del suelto, y después de `reset()` del suelto las `obs` siguen iguales), `test_truncation_flags`
  (`race_seconds=0.5`, volante 0 y pedal crudo 5 en la recta de largada: `TimeLimit.truncated`,
  velocidad > 0 en la observación final), `test_sb3_seed_is_used` (`seed(7)` dos veces con
  `random_start`: mismas `obs`), `test_sb3_ppo_runs_on_it` (PPO `MlpPolicy` con
  `net_arch=dict(pi=[8], vf=[64, 64])`, `n_steps=32`, `batch_size=64`, `n_epochs=1`,
  `device="cpu"`, `seed=0`, `learn(128)` sin error, y `policy.action_net.out_features == 2`).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P3 etapa 1:
  la planilla de muchos autos para SB3".

### Task 7: manejar vos y ver el premio

**Archivos:** crear `drive_reward.py`, `rl/render_reward.py` (y `rl/theme.py` si hace falta un
color nuevo); modificar `.vscode/launch.json` (raíz); tests `tests/test_p03_drive_reward.py`,
`tests/test_p03_render_reward.py`

**Interfaces:**
- Consume: `Episodes.step_controls`, `split_overrides`, `EnvConfig.with_overrides`; del P1:
  `autopilot`, `build_track_surface`, `build_gates_layer`, `CarSprites`, `RayMarkers`,
  `SensorFan`, `draw_rays`, `draw_next_gate`, `draw_text`, `draw_meter`, `draw_keys`, `keys_top`,
  `PAD`, `theme`.
- Produce: `RewardHud` (dataclass): `coins: float`, `coins_per_second: float`, `recent_rate:
  np.ndarray` (monedas por segundo de los últimos 3 s, una por tic, para la tira),
  `best_coins: float | None`, `attempt: int`, `elapsed: float`, `race_seconds: float`,
  `since_checkpoint: float`, `stall_seconds: float`, `ending: str | None` (`None`, `"crash"`,
  `"stall"` o `"time"`), `autopilot: bool`, `speed_kmh: float`, `sensors: np.ndarray`.
- Produce: `RewardRenderer(surface, track, cfg)` con `draw(cars, hud, show_checkpoints,
  show_sensors) -> None`, y `draw_reward_panel(surface, hud, cfg, fan) -> float` (devuelve dónde
  termina lo de arriba, para probar que no pisa las teclas).
- Produce: `drive_reward.RewardDrive(track, cfg, env_cfg, use_autopilot)` con `reset()` (otro
  intento: guarda `best_coins`), `tick(steer, pedal)` (con el intento terminado no hace nada) y
  `hud() -> RewardHud`; `drive_reward.main(argv=None)` con `--set`, `--autopilot`, `--screenshot
  PNG` y `--seconds`, como el `drive.py` del P1. Teclas: flechas, R (otro intento), C, V, P
  (piloto automático), Esc.
- El panel muestra, de arriba abajo: cómo se maneja y el circuito; **las monedas** del intento
  (grande) y por segundo, con la tira de los últimos 3 s (frenar o ir para atrás se ve como 0);
  el mejor intento; **el comisario** (segundos sin checkpoint nuevo contra `stall_seconds`, con
  barra) y el tiempo contra `race_seconds`; lo que ven los sensores (el abanico del P1); y,
  cuando el intento termina, el cartel: "Chocaste" o "El comisario te sacó" (el intento terminó
  por culpa del auto: *terminated*) o "Se acabó el tiempo" (no fue culpa del auto: *truncated*),
  con las monedas juntadas y "R para otro intento". Se diseña con los skills frontend-design y
  dataviz, y se revisa con una captura.

- [ ] **Paso 1: tests que fallan** (`test_p03_drive_reward.py`, con `SDL_VIDEODRIVER=dummy`):
  `test_autopilot_collects_coins` (5 s: monedas > 0 e iguales a `best_progress`),
  `test_crash_ends_attempt_and_freezes`, `test_stall_ending` (5 s sin pedal: `"stall"`),
  `test_time_ending` (`race_seconds=2` con piloto automático: `"time"`),
  `test_reset_starts_new_attempt_keeps_best`, `test_screenshot_headless` (`main(["--screenshot",
  "runs/p03/etapa1.png", "--seconds", "3"])` deja el PNG), `test_bad_knob_exits_cleanly`
  (`coin_value=0` y `nope=1`: `SystemExit` con mensaje, sin traceback).
- [ ] **Paso 2: tests que fallan** (`test_p03_render_reward.py`): `test_panel_draws_each_ending`
  (`None`, `"crash"`, `"stall"`, `"time"` sin error), `test_panel_content_stays_above_keys`
  (`draw_reward_panel(...)` devuelve menos que `keys_top(KEYS, cfg.window_height - PAD)` en el
  peor caso: con cartel de final).
- [ ] **Paso 3:** fallan. **Paso 4:** implementar. **Paso 5:** pasan. Captura con
  `SDL_VIDEODRIVER=dummy python proyectos/p03_refuerzo/drive_reward.py --screenshot
  runs/p03/etapa1.png` (y otra con un final), mirarla y corregir hasta que se vea como el P1.
  Botones en `launch.json`: "Premios: manejar y ver el premio" y "Premios: manejar con perillas
  (--set)". **Commit:** "P3 etapa 1: manejar vos y ver el premio".

### Task 8: verificación
- [ ] `ruff check .` y `ruff format --check .` limpios en `proyectos/p03_refuerzo`;
  `python -m pytest proyectos/p03_refuerzo -q` en menos de un minuto; `python -m pytest -q` (el
  taller entero) pasa.
- [ ] Medir y anotar para el tour: pasos por segundo de `CarsVecEnv` con 1, 16, 64 y 200 autos y
  acciones al azar (se esperan del orden de 3.000 a 29.000, como en el diseño).
- [ ] La captura final queda en `proyectos/p03_refuerzo/docs/etapa1.png`. **Commit:** "P3 etapa 1:
  verificación y captura".

### Task 9: el PR de la etapa en `rl-vs-evolution-cars`
- [ ] `python herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars`; en
  `publico/rl-vs-evolution-cars`, rama `etapa-1`, commit "Stage 1: the P1 simulator as a
  Gymnasium environment", push y PR en inglés (qué trae, cómo probarlo, resultado de los tests).
- [ ] Revisión con el plugin code-review y el agente `revisor`, como comentarios del PR; lo que
  encuentren se arregla en el taller y se vuelve a exportar. El merge espera el OK de Lucas,
  después del chequeo de la etapa.
