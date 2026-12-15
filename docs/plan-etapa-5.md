# Etapa 5: publicarlo (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en las etapas 1 a 4)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** dejar el proyecto listo para mostrar: el cara a cara corriendo en el navegador (sin
instalar nada), un README en inglés con resumen en español, el GIF y el video del cara a cara, un
gráfico nuevo del comentarista ("vio venir el choque"), los tests en GitHub Actions y el PR de la
etapa en `rl-vs-evolution-cars`. Hacer público el repo y prender la demo, **solo con el OK de
Lucas**.

**Arquitectura:** la demo web es `duel.py` sin lo que el navegador no tiene, como la del P1:
`web/main.py` (bucle `async`, reloj de carrera aparte del de la pantalla) y `web/build.py` (junta
solo lo que corre en el navegador y lo empaqueta con pygbag). El cara a cara ya anda con NumPy y
Pygame: ni PyTorch ni SB3 ni Gymnasium viajan al navegador. El gráfico nuevo vive en
`rl/critic_chart.py` (sin Pygame) y lo dibuja `duel.py --chart`.

**Stack:** Python 3.13 (en la compu), NumPy 2.5.5, Pygame 2.6.1, Matplotlib 3.11.2, pytest, ruff.
pygbag 0.9.3 (ya instalado desde el P1; en el navegador corre CPython 3.12 + NumPy 2.0.2 +
pygame-ce). ffmpeg (ya instalado) para GIF y MP4. GitHub Actions y GitHub Pages.

**Spec:** `docs/diseno.md` (etapa 5: "repo público, README en inglés con resumen en español, GIF,
demo web (pygbag, solo NumPy, como la del P1), post de LinkedIn y práctica de entrevista. Nada
público sin el OK de Lucas") y `ROADMAP.md` ("Cómo se publica cada proyecto").

## Lo que ya se midió (antes de escribir este plan)
- **El código del cara a cara entra en el Python del navegador:** `autos/` y los módulos de `rl/`
  que usa el cara a cara se leen sin errores como Python 3.12 (`ast.parse(feature_version=(3,
  12))`) y no usan nada de NumPy posterior a la 2.0.
- **El comentarista con el auto más rápido** (`max_speed=360`, Parque, los rivales de fábrica):
  los dos chocan a los 7,08 s, a 0,758 de la primera vuelta. En el último medio segundo, lo que
  espera cobrar PPO cae de 69 a 26 monedas (68,5 → 65,3 → 64,1 → 57,9 → 30,5, cada 0,1 s). A la
  velocidad de siempre, en ese mismo lugar baja solo a ~65 y sigue. Largando parado dice 43.

## Decisiones de Claude (revisalas)
- **La demo web es el cara a cara, no el entrenamiento.** Entrenar PPO necesita PyTorch, que no
  corre en pygbag; el cara a cara solo necesita los 74 números de cada uno y el comentarista
  (NumPy). Es la foto del proyecto, y viaja con los dos rivales de `champions/`.
- **En la web, una tecla más: F = auto más rápido** (`max_speed=360` para los dos, de nuevo a
  320 con otra F). Es la perilla que mejor muestra al comentarista: chocan donde él se
  preocupaba. El renglón de abajo del título lo dice ("Auto más rápido: 360 px/s; aprendieron con
  320").
- **La demo no se queda quieta:** al terminar una tanda, el resultado queda 8 s y sigue la otra
  pista sola (Parque, Costanera, Parque...). Con pausa, la cuenta se congela. P, R y Espacio
  andan como en la compu; Esc no está (la pestaña no se cierra).
- **El gráfico nuevo: "la vuelta del comentarista"** con el auto de siempre y con el más rápido,
  en la primera vuelta del Parque, con las curvas sombreadas como en el panel y una cruz donde
  chocan. Es el resultado que mejor explica qué es el crítico de PPO, y es lo que quedó para
  repasar del chequeo de la etapa 4.
- **Las palabras:** "critic" en inglés, "el comentarista" en castellano, como en todo el proyecto.
  En el README el crítico "cae antes del choque"; no "predice choques" (es lo que mide, nada más).
- **CI:** `tests.yml` corre ruff y pytest con PyTorch de CPU (`requirements-ci.txt`, como
  digit-lens; un test vigila que las versiones coincidan con `requirements.txt`). `demo.yml` arma
  la demo y la sube a Pages en cada push a `main`, **solo si el repo es público** (Pages gratis
  no anda en repos privados).
- **El README sigue el formato de los dos anteriores** (qué hace, GIF, demo, resultados, cómo
  funciona, cómo correrlo, estructura, stack, cómo lo hice, resumen en español, licencia). Los
  medios van a `docs/media/` (el GIF de la etapa 4 se muda ahí).

## Global Constraints
- Nombres de código en inglés; comentarios, docstrings y textos de la ventana en castellano.
- Sin dependencias nuevas: pygbag 0.9.3 ya está en el `.venv` (P1); se suma a `requirements.txt`
  del P3 como herramienta de desarrollo, igual que en el P1.
- Lo que viaja al navegador tiene que andar en CPython 3.12 y NumPy 2.0.2.
- Colores: la evolución en el azul del P1, PPO en #D9692A (`rl/theme.py`), en pantalla y gráficos.
- Rutas con `pathlib`; perillas en `Config` (la del auto más rápido es `max_speed`).
- Gráficos con el método de dataviz y revisados con una captura. Nada con pinta de IA genérica.
- `autos/` no se edita (es copia del P1, `test_p03_copy.py` lo vigila).
- Nada público (repo, Pages, post) sin el OK explícito de Lucas.

## Review Focus
1. **La pestaña en segundo plano** varios segundos: al volver, la carrera no se pone al día de
   golpe ni congela la página (`SimClock` con tope de pasos; test copiado del P1).
2. **F o R en medio del resultado:** se larga de nuevo y la cuenta de 8 s vuelve a cero; nunca
   salta de pista justo después de apretar R.
3. **F en pausa:** la tanda nueva larga en pausa igual (no se despausa sola) y el renglón dice la
   velocidad que corre de verdad.
4. **Un archivo que no está en el paquete** (los rivales, la fuente): el armado falla al juntar,
   en la compu, no con una página en blanco (el test de armado los pide por nombre).
5. **El paquete de la web sin PyTorch:** si alguien suma un `import torch` a un módulo del cara a
   cara, un test lo agarra (corre la demo armada con torch, SB3 y Gymnasium bloqueados).

---

### Task 1: Las teclas del panel, a elección

**Files:**
- Modify: `rl/render_duel.py`
- Test: `tests/test_p03_render_duel.py`

**Interfaces:**
- Produces: `DuelRenderer(surface, track, cfg, keys=KEYS)`,
  `draw_duel_panel(surface, duel, cfg, note, chart=None, keys=KEYS) -> float`,
  `duel_keys_top(cfg, keys=KEYS) -> float`. `KEYS` sigue igual (lo usa `duel.py`).

- [ ] **Step 1: Test que falla:** `test_the_panel_draws_the_keys_it_is_given`: con una lista de
  6 teclas, `duel_keys_top(cfg, six) < duel_keys_top(cfg)` y `draw_duel_panel(..., keys=six)`
  devuelve un `y <= duel_keys_top(cfg, six)` (lo de arriba no pisa las teclas).
- [ ] **Step 2:** correrlo: falla (`keys` no existe).
- [ ] **Step 3:** sumar el parámetro `keys` a las tres funciones (el renderer lo guarda y se lo
  pasa al panel).
- [ ] **Step 4:** `python -m pytest proyectos/p03_refuerzo/tests/test_p03_render_duel.py -q`: pasa.
- [ ] **Step 5:** commit.

### Task 2: La demo web del cara a cara

**Files:**
- Create: `web/main.py`, `web/build.py`
- Modify: `requirements.txt` (`pygbag==0.9.3`), `.gitignore` (ya ignora `build/`)
- Test: `tests/test_p03_web.py`

**Interfaces:**
- Consumes: `rl.duel.Duel`, `duel_config`, `rival_from_champion`, `rival_from_pilot`;
  `autos.storage.load_champion`; `rl.storage.load_pilot`; Task 1 (`keys=`).
- Produces (en `web/main.py`): `SimClock(dt, max_steps=3)` con `.steps(elapsed) -> int` (copia
  del P1); `FASTER = ["max_speed=360"]`; `HOLD_RESULT = 8.0`; `WEB_KEYS` (P otra pista, R largar
  de nuevo, F auto más rápido, Espacio pausa, V C rayos y checkpoints);
  `load_shipped_rivals(folder: Path) -> tuple[Rival, Rival]`;
  `class DuelDemo(rivals, track_name="parque")` con `.duel`, `.faster: bool`, `.note: str`,
  `.step()` (un tic; con la tanda terminada y sin pausa, suma `dt` a la cuenta del resultado y a
  los `HOLD_RESULT` s pasa a `duel.next_track()`), `.restart()` (R: misma pista, cuenta a cero),
  `.next_track()` (P), `.toggle_faster()` (F: tanda nueva en la misma pista con
  `duel_config(*rivals, FASTER o [])`, conserva la pausa), `.toggle_pause()`.
  En `web/build.py`: `stage(into=APP) -> list[str]`, con `RL_MODULES = ("__init__", "config",
  "critic", "duel", "evaluation", "pilot", "storage", "theme", "render_duel")` y los dos
  `champions/duelo-*.npz`; `APP = build/duelo-web`; `TITLE = "RL vs evolution cars"`.

- [ ] **Step 1: Tests que fallan** (en `tests/test_p03_web.py`, cargando `web/main.py` y
  `web/build.py` por ruta, como el P1):
  - los 5 de `SimClock` del P1 (60 cuadros = 1 paso; cuadro lento = 2; tiempo real a 25 cuadros;
    pantalla de 144 Hz; congelada 5 s no apila más de `max_steps`);
  - `test_the_web_package_has_only_what_the_browser_runs`: están `main.py`,
    `autos/fonts/Barlow-Medium.ttf`, `rl/render_duel.py`, `champions/duelo-ppo.npz` y
    `champions/duelo-evolucion.npz`; no están `rl/training.py`, `rl/env.py`, `rl/vec_env.py`,
    nada de `tests/` ni `docs/`, ni `__pycache__`;
  - `test_the_staged_code_reads_as_python_3_12`: cada `.py` armado pasa
    `ast.parse(..., feature_version=(3, 12))`;
  - `test_the_staged_demo_runs_without_torch_sb3_or_gymnasium`: en un subproceso con
    `cwd` = la carpeta armada y `sys.modules[x] = None` para `torch`, `stable_baselines3` y
    `gymnasium`, importa `main`, arma un `DuelDemo`, da 120 pasos y dibuja un cuadro (video
    `dummy`); sale con código 0;
  - `test_the_result_stays_then_the_other_track_starts`: hasta `duel.done`, después
    `HOLD_RESULT / dt - 1` pasos sigue en el Parque y uno más pasa a la Costanera con el reloj
    en 0;
  - `test_pause_freezes_the_result_countdown` y `test_restart_resets_the_countdown`;
  - `test_faster_car_is_360_and_back_to_320`: F → `duel.cfg.max_speed == 360`, reloj en 0,
    misma pista, `"360" in demo.note`; F otra vez → 320 y la nota de fábrica;
    `test_faster_keeps_the_pause`;
  - `test_web_keys_fit_in_the_panel` y `test_the_web_panel_does_not_offer_esc`;
  - los 2 de seguridad del armado del P1 (no vacía una carpeta que no es una demo; conserva el
    caché de pygbag y borra lo viejo).
- [ ] **Step 2:** correrlos: fallan (no existe `web/`).
- [ ] **Step 3:** escribir `web/main.py` (el bucle como el del P1: eventos, `SimClock`, un
  `DuelRenderer` por pista con `WEB_KEYS`, `SpeedMeter` que escribe `[demo] carrera al X%` en la
  consola) y `web/build.py` (como el del P1, con la lista de arriba).
- [ ] **Step 4:** `python -m pytest proyectos/p03_refuerzo -q` y `ruff check`: pasan.
- [ ] **Step 5:** probarla de verdad: `python proyectos/p03_refuerzo/web/build.py --serve` y el
  Chromium de Playwright sin ventana (ver la memoria del P1): la consola tiene que decir
  `carrera al ~100%`, y una captura del navegador tiene que verse igual que la ventana de la compu.
  Anotar los ms de paso y de dibujo para el README.
- [ ] **Step 6:** botón "Premios: la demo web" en `.vscode/launch.json` (taller) y commit.

### Task 3: El gráfico del comentarista

**Files:**
- Create: `rl/critic_chart.py`
- Modify: `duel.py` (`--chart PATH`, `--lang es|en`)
- Test: `tests/test_p03_critic_chart.py`, `tests/test_p03_duel_program.py`

**Interfaces:**
- Consumes: `rl.duel.Duel`, `duel_config`; `rl.theme.METHOD_COLORS`, `CURVE_BAND`; los textos y
  la fuente de los gráficos de `rl/compare_report.py`.
- Produces: `@dataclass Trace(position: np.ndarray, expected: np.ndarray, crashed_at: float |
  None)` (posición en la primera vuelta de 0 a 1, lo que espera cobrar ahí, dónde chocó);
  `commentator_trace(rivals, cfg, track_name) -> Trace`;
  `save_critic_chart(normal: Trace, faster: Trace, track: Track, path: Path, lang: str = "es")`.

- [ ] **Step 1: Tests que fallan:** `test_at_normal_speed_the_first_lap_has_no_crash` (la traza
  llega a 1 sin `crashed_at` y lo mínimo pasada la largada es más de 60);
  `test_the_faster_car_crashes_where_the_commentator_worried` (`crashed_at` entre 0,70 y 0,80, el
  último valor por debajo de 40, y a la velocidad de siempre lo mínimo entre 0,6 y 0,9 de vuelta
  cae en el mismo lugar ±0,05); `test_the_chart_is_saved` (PNG en `tmp_path`, `lang` es y en);
  en `test_p03_duel_program.py`, `--chart` escribe el archivo.
- [ ] **Step 2:** correrlos: fallan.
- [ ] **Step 3:** escribir `rl/critic_chart.py` (antes, leer el skill de dataviz; mismo estilo
  que `comparacion.png`: fondo del panel, Barlow, títulos que dicen el hallazgo) y la opción en
  `duel.py`.
- [ ] **Step 4:** tests y ruff pasan; generar `docs/media/critic-lap.png` (en) y
  `docs/media/comentarista.png` (es) y mirarlos con una captura.
- [ ] **Step 5:** commit.

### Task 4: README, medios, CI y tour

**Files:**
- Create: `docs/media/` (`duel-parque.gif` mudado de `docs/duelo-parque.gif`, `duel-parque.mp4`,
  `faster-car.gif`, `critic-lap.png`, `comentarista.png`), `.github/workflows/tests.yml`,
  `.github/workflows/demo.yml`, `requirements-ci.txt`, `docs/tour-etapa-5.md`
- Modify: `README.md`, `tests/test_p03_copy.py` o un test nuevo de versiones
- Test: `tests/test_p03_publish.py`

- [ ] **Step 1: Tests que fallan** (`tests/test_p03_publish.py`):
  `test_ci_requirements_pin_the_same_versions` (cada paquete de `requirements-ci.txt` tiene la
  versión de `requirements.txt`; torch como `2.15.0+cpu`); `test_readme_media_exist` (cada
  imagen o link relativo del README apunta a un archivo que está).
- [ ] **Step 2:** grabar los medios con el programa de siempre:
  `duel.py --record docs/media/duel-parque.gif` (y `.mp4` para LinkedIn, que no anima GIF) y
  `duel.py --set max_speed=360 --speed 1 --record docs/media/faster-car.gif`. Mirar un cuadro de
  cada uno.
- [ ] **Step 3:** escribir el README (resultados de `experimentos/p03_comparacion.md`,
  `p03_duelo.md` y `p03_ppo.md`, con los números tal cual), `tests.yml`, `demo.yml` (con
  `if: ${{ !github.event.repository.private }}`), `requirements-ci.txt` y el tour de la etapa.
- [ ] **Step 4:** `python -m pytest -q` (taller entero) y `ruff check . && ruff format --check .`.
- [ ] **Step 5:** commit.

### Task 5: Revisión y PR de la etapa

- [ ] **Step 1:** agente `revisor` sobre lo nuevo (web, gráfico, README contra los números de
  `experimentos/`); arreglar lo importante con un test cada uno.
- [ ] **Step 2:** `herramientas/exportar.py p03_refuerzo rl-vs-evolution-cars`, rama `etapa-5` en
  `publico/rl-vs-evolution-cars`, tests ahí, push y PR #5 con dos comentarios (revisión y
  decisiones), como en las etapas anteriores. Plugin code-review sobre el PR.
- [ ] **Step 3:** pedirle a Lucas, en un solo mensaje, el OK para: mergear el PR #5, hacer
  público el repo (con descripción, homepage y topics como el P1 y el P2) y prender Pages desde
  Actions. Después de publicar, medir la demo online con el Chromium sin ventana.

## Después del código (con Lucas, sin plan)
Perillas en la demo (F en la Costanera; `--set track_width=50` en la Costanera, el repaso de la
etapa 4), chequeo en criollo, práctica de entrevista (`publicacion/p03_entrevista.md`) y
borrador del post (`publicacion/p03_linkedin.md`, con el MP4 y el gráfico del comentarista).
