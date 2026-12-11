# Etapa 2: entrenar el piloto con PPO y mirar cómo aprende (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en la etapa 1)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** que el piloto de 74 números aprenda con PPO a dar vueltas al Parque, sin ventana
(rápido) o mirándolo en la ventana de práctica (los 64 autos practicando con duda, el cartel de
practicar y estudiar, el gráfico y el comentarista), y que quede guardado como un cerebro del P1.

**Arquitectura:** las perillas de PPO van en `PPOConfig` (`rl/config.py`). `rl/training.py` es
lo único que toca PyTorch y SB3: arma el PPO sobre `VecMonitor(CarsVecEnv)`, exporta el piloto
(un `Brains`) y el comentarista (un `Critic` de NumPy) y lleva la libreta de cada ronda
(`Coach`, un callback de SB3). Al piloto se lo examina siempre exportado, en la `Race` del P1
(`rl/evaluation.py`). Se guarda con el formato del campeón del P1 más el comentarista
(`rl/storage.py`). La ventana (`rl/render_practice.py`) es otro callback que dibuja en cada paso.

**Stack:** Python 3.13, NumPy 2.5.5, Pygame 2.6.1, gymnasium 1.4.0, stable-baselines3 2.9.2,
PyTorch 2.15 (CPU), matplotlib 3.11, pytest, ruff. Sin dependencias nuevas.

**Spec:** `proyectos/p03_refuerzo/docs/diseno.md` (secciones "Cómo funciona" y "Etapas", 2).

## Restricciones globales
- Todo dentro de `proyectos/p03_refuerzo/`. `autos/` es copia exacta del P1 y **no se edita**.
- Solo `rl/training.py`, `train_ppo.py` y sus tests importan torch o stable_baselines3. Guardar,
  cargar, el examen y el comentarista exportado andan sin PyTorch.
- Perillas: la `Config` del P1 (auto y `seed`), `EnvConfig` (premio) y `PPOConfig` (PPO). `--set
  campo=valor` sirve para las tres; ningún nombre se repite entre las tres (hay un test).
- **El tamaño del piloto es `hidden_neurons` de la `Config` del P1** (el `pilot_neurons` del
  diseño): así el piloto guardado es un cerebro del P1 sin traducir nada. **La semilla es `seed`
  de la `Config`** (una sola para el entorno y PPO).
- **No se normalizan las observaciones** (`VecNormalize` no): ya van de 0 a 1 y el piloto dejaría
  de ser un cerebro del P1. PPO corre con `device="cpu"` de fábrica.
- Checkpoints en `checkpoints/p03/`, corridas en `runs/p03/`, resúmenes en `experimentos/p03_*.md`.
- Tests `tests/test_p03_<tema>.py`, en CPU, sin ventana; entrenamientos de juguete (unos cientos
  de pasos): todo el P3 en menos de un minuto. `python -m pytest -q` del taller sigue pasando.
- Código en inglés; comentarios, docstrings y mensajes en castellano. Ruff limpio. Commits en
  castellano con la línea `Co-Authored-By` de la sesión.
- Dirección visual del P1 (circuito de día, hoja de tiempos, Barlow, colores de `autos/theme.py`).
  Cada pantalla se revisa con una captura.

## Lo que más puede fallar sin que lo pruebe un test obvio (Review Focus)
1. **Examinar al piloto con `model.predict`:** da float32 y recorta a ±10; el piloto de verdad es
   el `Brains` exportado (float64, sin recorte). Test en la tarea 4
   (`test_exported_pilot_drives_like_the_policy_mean`) y el examen usa siempre la `Race` del P1.
2. **Leer el premio sin `VecMonitor`:** sin él, `ep_info_buffer` queda vacío y la libreta dice
   "0 intentos" aunque se entrene bien. Test en la tarea 4 (`test_coach_counts_attempts`).
3. **Un piloto guardado que el P1 no puede abrir:** si el `.npz` cambia el nombre de un array o
   la ficha, `champion.py` del P1 falla. Test en la tarea 3 (`test_p01_loader_reads_the_pilot`).
4. **Medir el progreso con el premio:** con el premio mal puesto (`reward=survival`) las monedas
   suben y las vueltas no. Las vueltas se miden aparte, con la regla del P1. Test en la tarea 2
   (`test_survival_pays_time_not_track`) y en la 4 (`test_round_laps_are_not_coins`).
5. **La ventana que se congela o no deja salir:** Esc y cerrar la ventana tienen que cortar el
   entrenamiento y guardar igual. Test en la tarea 7 (`test_quit_stops_training_and_saves`).

---

### Task 1: las perillas de PPO y los arreglos menores de la etapa 1

**Archivos:**
- Modificar: `rl/config.py`, `rl/vec_env.py`, `drive_reward.py`
- Test: `tests/test_p03_config.py`, `tests/test_p03_vec_env.py`

**Interfaces:**
- Produce: `PPOConfig` (frozen) con, en este orden: `n_envs: int = 64`, `total_steps: int`,
  `learning_rate: float = 3e-4`, `n_steps: int`, `batch_size: int`, `n_epochs: int = 10`,
  `gamma: float`, `gae_lambda: float = 0.95`, `clip_range: float = 0.2`, `ent_coef: float = 0.0`,
  `log_std_init: float = 0.0` (la duda del principio), `critic_neurons: int = 64`,
  `critic_layers: int = 2`, `exam_every: int = 100_000` (pasos entre exámenes), `device: str =
  "cpu"`. Los de fábrica sin valor acá salen de la medición (tarea 0, ver abajo).
- Produce: `PPOConfig.with_overrides(pairs, base=None)`, igual que la de `EnvConfig` (el código
  común pasa a una función del módulo).
- Produce: `split_overrides(pairs, kinds=(Config, EnvConfig)) -> tuple[list[str], ...]`: una
  lista por clase, en el orden de `kinds`. `drive_reward.py` sigue llamándola con dos.
- Produce: `CarsVecEnv(n_envs, cfg=None, env_cfg=None, seed=None)`: sin `seed`, usa `cfg.seed`.

- [ ] **Paso 1: tests:** `test_ppo_defaults_are_valid`, `test_ppo_rejects_bad_values` (batch
  mayor que `n_envs*n_steps`, `gamma` fuera de (0, 1], `gae_lambda` fuera de [0, 1],
  `clip_range<=0`, `ent_coef<0`, `device` que no es cpu/cuda/auto, `critic_layers<1`: cada uno con
  `pytest.raises(ValueError)`), `test_split_overrides_three_ways` (`["seed=3",
  "crash_penalty=5", "gamma=0.995"]` con `kinds=(Config, EnvConfig, PPOConfig)` → una a cada una),
  `test_no_knob_name_repeats` (los nombres de las tres clases no se pisan),
  `test_action_repeat_must_be_whole` (`EnvConfig(action_repeat=2.0)` y `True` dan ValueError),
  `test_vec_env_uses_cfg_seed` (con `random_start`, `CarsVecEnv(8, Config(seed=5), ...)` larga
  igual que con `seed=5` y distinto que con `seed=6`).
- [ ] **Paso 2:** implementar. `drive_reward.py` usa `np.random.default_rng(cfg.seed)`. El
  docstring de `vec_env.py` aclara que la igualdad con N `CarEnv` es largando en la línea (con
  `random_start` cada uno sortea con su semilla).
- [ ] **Paso 3:** `python -m pytest proyectos/p03_refuerzo -q` pasa; ruff limpio; commit
  "P3 etapa 2: las perillas de PPO".

### Task 2: el premio mal puesto y las vueltas de cada intento

**Archivos:**
- Modificar: `rl/config.py` (`EnvConfig.reward: str = "progress"`, `REWARDS = ("progress",
  "survival")`), `rl/reward.py`, `rl/episodes.py`, `rl/env.py`, `rl/vec_env.py`
- Test: `tests/test_p03_reward.py`, `tests/test_p03_episodes.py`, `tests/test_p03_vec_env.py`

**Interfaces:**
- Produce: `coins_for(previous_best, best, crashed, env_cfg, running=None)`: con
  `reward="survival"` paga `coin_value` por cada auto de `running` (corrió este tic y no chocó)
  y nada por la pista; con `"progress"`, lo de siempre (`running` no se usa).
- Produce: `Episodes.start: (N,) int` (en qué muestra largó cada uno) y la propiedad
  `Episodes.laps -> (N,)`: `(best_progress - start) / n_samples`, las vueltas del intento con la
  regla del P1, pague lo que pague el premio.
- Produce: `info["laps"]` en `CarEnv.step` y en cada `info` de `CarsVecEnv.step_wait` (el del
  intento que terminó, antes de volver a largar).

- [ ] **Paso 1: tests:** `test_survival_pays_time_not_track` (parado 60 tics: 60 monedas con
  `survival`, 0 con `progress`), `test_survival_unknown_reward_rejected`
  (`EnvConfig(reward="speed")` → ValueError), `test_laps_count_from_start` (largando en la muestra
  100 con `start_at`, tras avanzar 36 muestras `laps == 0.1`), `test_vec_env_reports_laps` (el
  `info["laps"]` del intento que termina es el de antes de volver a largar).
- [ ] **Paso 2:** implementar; los tests de la etapa 1 siguen pasando sin cambios.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 2: el premio mal puesto y las vueltas".

### Task 3: el comentarista de NumPy y guardar el piloto

**Archivos:**
- Crear: `rl/critic.py`, `rl/storage.py`
- Test: `tests/test_p03_storage.py`

**Interfaces:**
- Produce: `Critic(weights: list[np.ndarray], biases: list[np.ndarray])` (frozen dataclass; capa
  k: `weights[k]` de forma (salidas, entradas), como las planillas del P1), `Critic.value(obs:
  (N, I)) -> (N,)` (tanh en todas las capas menos la última) y `Critic.n_weights`.
- Produce: `Pilot` (frozen dataclass): `brains: Brains` (N = 1), `critic: Critic`, `cfg: Config`,
  `env_cfg: EnvConfig`, `ppo_cfg: PPOConfig`, `round: int`, `steps: int`, `driving_seconds:
  float`, `laps: float` (las del examen), `best_lap: float`.
- Produce: `save_pilot(path: Path, pilot: Pilot) -> None` y `load_pilot(path: Path) -> Pilot`.
  Formato: los 4 arrays del cerebro con los nombres de `autos.storage.ARRAYS`, `critic_w0`,
  `critic_b0`, ... y la ficha `info` en JSON con lo que lee el P1 (`generation` = la ronda,
  `score` = las vueltas del examen, `best_lap` con `null` si no hubo, `config`) más `kind:
  "ppo"`, `env_config`, `ppo_config`, `steps` y `driving_seconds`. Escritura atómica (`.tmp` y
  `replace`), `allow_pickle=False`, como el P1.

- [ ] **Paso 1: tests:** `test_critic_value_by_hand` (una capa de 1 neurona con pesos conocidos:
  `value` da la cuenta a mano), `test_pilot_round_trip` (guardar y cargar da los mismos arrays,
  perillas y números, también con `best_lap = inf`), `test_p01_loader_reads_the_pilot`
  (`autos.storage.load_champion` abre el `.npz` y su `brains` es idéntico), `test_load_pilot_of_
  a_p01_champion_fails_clearly` (cargar `champions/parque-gen29.npz` con `load_pilot` da
  ValueError que dice que es un campeón de la evolución, no un piloto de PPO).
- [ ] **Paso 2:** implementar sin importar torch.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 2: guardar el piloto y el comentarista".

### Task 4: el examen, PPO y la libreta de cada ronda

**Archivos:**
- Crear: `rl/evaluation.py`, `rl/training.py`
- Test: `tests/test_p03_training.py`

**Interfaces:**
- Produce (`rl/evaluation.py`, sin torch): `Exam` (frozen): `laps: float`, `best_lap: float`,
  `ending: str` ("crash", "stall" o "time"), `seconds: float`; `take_exam(brains: Brains, cfg:
  Config) -> Exam`: una tanda del P1 (`Race`) de un auto, sin duda, en la pista de `cfg`.
- Produce (`rl/training.py`): `build_model(cfg, env_cfg, ppo_cfg) -> PPO` (sobre
  `VecMonitor(CarsVecEnv(ppo_cfg.n_envs, cfg, env_cfg))`, `MlpPolicy` con `net_arch=dict(pi=
  [cfg.hidden_neurons], vf=[critic_neurons] * critic_layers)`, `activation_fn=nn.Tanh`,
  `log_std_init`, semilla `cfg.seed` y las perillas de SB3 de `PPOConfig`); `cars_env(model) ->
  CarsVecEnv`; `export_pilot(model) -> Brains` (float64, copias); `export_critic(model) ->
  Critic`; `doubt(model) -> np.ndarray` (la duda de volante y pedal: el desvío del ruido).
- Produce: `Round` (frozen): `number`, `steps`, `driving_seconds`, `wall_seconds`, `attempts`
  (intentos terminados hasta ahora), `mean_coins`, `mean_laps` (promedio de los últimos 100
  intentos, con duda), `doubt: tuple[float, float]`, `exam: Exam | None`.
- Produce: `Coach(BaseCallback)`: `Coach(cfg, env_cfg, ppo_cfg, save_path: Path | None,
  on_round: Callable[[Round], None] | None = None)`. Lleva `rounds: list[Round]`, `best:
  Pilot | None`, `studying: bool` (True entre el fin de una práctica y el principio de la
  siguiente). Examina al piloto exportado cada `exam_every` pasos y en la última ronda; guarda el
  `Pilot` cuando el examen mejora (más vueltas; a igualdad, mejor vuelta más rápida).
- Produce: `train(cfg, env_cfg, ppo_cfg, save_path, zip_path, watchers=None, on_round=None) ->
  Coach`: arma el modelo, `model.learn(total_steps, callback=[*watchers(coach), coach])` (la
  ventana mira la libreta, así que se arma con ella y va antes: el cartel de estudiar aparece
  antes del examen) y al final examina una última vez (`coach.final`, aparte de las rondas) y
  guarda el `.zip` de SB3. *(Cambió al construirlo: el plan decía `callbacks=()` y la libreta
  primero; el examen final pisaba el de la última ronda.)*

- [ ] **Paso 1: tests** (entrenamiento de juguete: `n_envs=4, n_steps=32, batch_size=64,
  total_steps=256, exam_every=128`, `race_seconds=3`): `test_exported_pilot_drives_like_the_
  policy_mean` (`raw_outputs(export_pilot(m), obs)` igual a la media de la política con
  tolerancia 1e-5), `test_exported_critic_matches_sb3` (igual a `policy.predict_values`, 1e-5),
  `test_coach_counts_attempts` (con intentos cortos, `rounds[-1].attempts > 0`),
  `test_round_laps_are_not_coins` (con `reward=survival`, `mean_coins > 0` y `mean_laps` medido
  aparte), `test_same_seed_same_pilot` (dos entrenamientos de juguete con la misma semilla dan
  los mismos 74 números; con otra, distintos), `test_train_saves_pilot_and_zip` (los dos
  archivos existen y `load_pilot` abre el piloto), `test_exam_matches_p01_race` (el campeón de la
  generación 29: 5 vueltas y algo, `ending == "time"`, como en el tour de la etapa 1).
- [ ] **Paso 2:** implementar. La libreta cuenta los intentos con los `dones` y `infos` de cada
  paso (`self.locals`), no con `ep_info_buffer`.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 2: PPO, el examen y la libreta".

### Task 5: entrenar sin ventana, la tabla y el gráfico

**Archivos:**
- Crear: `rl/report.py`, `train_ppo.py` (la parte sin ventana)
- Test: `tests/test_p03_train_ppo.py`

**Interfaces:**
- Produce: `save_rounds_csv(rounds, path)` (una fila por ronda; examen vacío si no hubo) y
  `save_practice_chart(rounds, path, title, lang="es")`: vueltas por intento contra horas de
  manejo; gris = practicando con duda (promedio), azul con puntos = examen sin duda. Con
  `_pyplot`, `_quiet_axes`, `_end_label` y `_hex` de `autos/report.py`.
- Produce: `train_ppo.py --headless`: una línea por ronda con examen (ronda, horas de manejo,
  monedas y vueltas por intento, duda, examen, reloj), y al final `runs/p03/ppo.csv`,
  `runs/p03/ppo.png`, `checkpoints/p03/piloto.npz` y `checkpoints/p03/piloto.zip` (con `--out`,
  `--save`, `--lang` y `--set` como el `train.py` del P1).

- [ ] **Paso 1: tests:** `test_headless_writes_everything` (`main(["--headless", "--set",
  "total_steps=256", ...juguete])` deja los 4 archivos), `test_bad_knob_exits_clearly`
  (`--set nope=1` → `SystemExit` con "No pude arrancar"), `test_chart_without_exams` (una sola
  ronda sin examen no rompe el gráfico).
- [ ] **Paso 2:** implementar; `python proyectos/p03_refuerzo/train_ppo.py --headless` de verdad
  (con los valores de fábrica) da vueltas al Parque. Guardar la salida para el tour.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 2: entrenar sin ventana".

### Task 6: la ventana de práctica

**Archivos:**
- Crear: `rl/render_practice.py`; completar `train_ppo.py` (ventana, `--screenshot`)
- Modificar: `.vscode/launch.json` del taller ("Premios: entrenar con PPO", "Premios: entrenar
  sin ventana", "Premios: entrenar con perillas (--set)")
- Test: `tests/test_p03_render_practice.py`

**Interfaces:**
- Produce: `PracticeHud` (lo que muestra el panel: estado `PRACTICING`/`STUDYING`/`PAUSED`/
  `TURBO`, ronda, autos, horas de manejo, intentos, monedas y vueltas por intento, duda, las
  rondas para el gráfico, el que va primero, sus sensores, lo que espera el comentarista y la
  tira de sus últimos 3 s) y `PracticeRenderer(surface, track, cfg)` con `draw(cars, hud,
  show_checkpoints, show_sensors)`; `draw_practice_panel(...) -> float` (dónde termina lo de
  arriba).
- Produce: `PracticeWindow(BaseCallback)` en `train_ppo.py`: dibuja en cada paso a 60 cuadros por
  segundo (la práctica en tiempo real), muestra el cartel de estudiar al menos `STUDY_SECONDS`
  (0,6 s) por ronda, Espacio pausa, T turbo (dibuja cada 0,1 s), V y C como el P1, Esc o cerrar
  la ventana cortan (`on_step` devuelve False). El comentarista es el `values` que SB3 ya calculó
  para el auto que va primero (`self.locals`), sin cuentas extra.
- El que va primero: el de más monedas en su intento, con el mismo margen que el P1
  (`LEADER_MARGIN`) para que la cámara no salte.

- [ ] **Paso 1: tests:** `test_panel_does_not_cover_keys` (peor caso: estado largo, números
  grandes, 30 rondas), `test_draws_every_state` (los 4 estados con el video `dummy`),
  `test_quit_stops_training_and_saves` (un `PracticeWindow` con un evento QUIT encolado corta el
  `train` y el piloto queda guardado), `test_screenshot` (`main(["--screenshot", ...])` guarda el
  PNG).
- [ ] **Paso 2:** implementar; mirar la captura (`--screenshot runs/p03/etapa2.png` tras unos
  segundos de práctica) y corregir lo que se vea mal. Copiarla a `docs/etapa2.png`.
- [ ] **Paso 3:** tests y ruff; commit "P3 etapa 2: la ventana de práctica".

### Task 7: revisión y PR
- [ ] Agente `revisor` y plugin code-review sobre el diff de la etapa; arreglar lo importante.
- [ ] `python -m pytest -q` del taller entero y ruff.
- [ ] `herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars`, rama `etapa-2`, PR en el repo
  privado con la revisión y las decisiones como comentarios (entra también `docs/tour-etapa-1.md`).
