# Tour de la etapa 5: publicarlo

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![El comentarista de PPO en la primera vuelta del Parque, con el auto de siempre y con uno más rápido: con el más rápido chocan en la curva donde ya se preocupaba](media/comentarista.png)

**La idea de la etapa:** dejar el proyecto listo para mostrar. El cara a cara corre en el
navegador sin instalar nada, el README cuenta qué salió con los números medidos, y un gráfico
nuevo explica el comentarista mejor que cualquier frase: con un auto más rápido (360 en vez de
320), los dos chocan en la curva donde él ya bajaba la voz.

Lo que salió:

| | Auto de siempre (320) | Auto más rápido (360) |
|---|---|---|
| Primera vuelta del Parque | entera, sin chocar | los dos chocan a los 7,1 s, a 0,76 de vuelta |
| Lo que espera cobrar, ya lanzado | ~69; baja a 65 a los 3/4 de vuelta | cae a 48 a 0,63 (pasa) y a 26 antes de chocar |
| Demo web (Chromium, i7-8700) | paso 1 ms, dibujo 3 a 9 ms: tiempo real | |

Correrlo: en VS Code, "Premios: demo web (localhost:8000)" y abrir http://localhost:8000. Teclas:
P otra pista, R largar de nuevo, **F auto más rápido**, Espacio pausa, V y C rayos y checkpoints.
El gráfico: `python proyectos/p03_refuerzo/duel.py --chart runs/p03/comentarista.png`.

## 1. La demo que se maneja sola (`web/main.py`, `DuelDemo`)
- **Qué hace:** es la pantalla de un bar que pasa una carrera tras otra. Si nadie toca nada,
  termina la tanda, deja el resultado 8 segundos y pasa a la otra pista. Si alguien agarra el
  control remoto (P, R, F, Espacio), manda él.
- **Recibe → devuelve:** los dos rivales de `champions/` → un cara a cara que avanza un paso por
  vez (`step`), más lo que hace cada tecla (`restart`, `next_track`, `toggle_faster`,
  `toggle_pause`) y el renglón del panel (`note`).
- **Perilla:** `HOLD_RESULT` (cuánto queda el resultado) y `FASTER` (qué cambia la F: de
  fábrica, `max_speed=360` para los dos).
- **Síntoma si anda mal:** si la cuenta del resultado no volviera a cero con R, apretarías R y la
  demo saltaría de pista enseguida. Si la F despausara, apretarla en pausa largaría la carrera.
  Hay un test para cada uno.

## 2. El reloj de la carrera (`web/main.py`, `SimClock`)
- **Qué hace:** el mismo de la demo del P1. Un relator de radio que se atrasó no relata más
  lento: resume dos jugadas en una frase. Si un cuadro tardó el doble, tocan dos pasos de
  carrera antes de dibujar, así la tanda dura 45 segundos de verdad en cualquier compu.
- **Recibe → devuelve:** cuánto tiempo pasó desde el cuadro anterior → cuántos pasos de 1/60 s
  hay que dar ahora.
- **Perilla:** `MAX_STEPS` (como mucho, 3 pasos por cuadro).
- **Síntoma si anda mal:** la carrera en cámara lenta en una compu lenta, o la página congelada
  al volver de otra pestaña (por eso el tope: no se apilan cientos de pasos debidos).

## 3. El paquete para el navegador (`web/build.py`, `stage`)
- **Qué hace:** arma la valija para un viaje donde no hay enchufe de PyTorch. Mete solo lo que
  usa el cara a cara: el simulador (`autos/`), nueve módulos de `rl/`, los dos rivales y la
  demo. Después pygbag la convierte en una página (un index.html y un .apk con el código).
- **Recibe → devuelve:** nada → la carpeta `build/duelo-web/` armada, y la lista de lo copiado.
- **Perilla:** `RL_MODULES` (qué módulos viajan) y `RIVALS` (qué pilotos).
- **Síntoma si anda mal:** si alguien suma un `import torch` a un módulo del cara a cara, la
  página queda en blanco. No llega a pasar: un test arma la valija y la corre con PyTorch, SB3 y
  Gymnasium bloqueados, y otro la lee como Python 3.12 (el que corre pygbag en el navegador).

## 4. La vuelta del comentarista, en un gráfico (`rl/critic_chart.py`)
- **Qué hace:** el copiloto de rally que canta las curvas. Con el auto de siempre, en la curva
  difícil del Parque baja la voz un poco y sigue. Con el auto más rápido, se asusta antes (a 48
  monedas, y pasa) y después, en esa misma curva difícil, cae a 26 y los dos chocan. El
  comentarista no maneja: solo dice cuánto espera cobrar desde donde está. Ojo con lo que se
  dice: es una carrera, así que "cae antes del choque" es lo medido; "avisa los choques" habría
  que probarlo en muchas. Por eso el título sale de los datos (`chart_texts`): si nadie choca, no
  habla de un choque, y si choca solo PPO, no dice "los dos".
- **Recibe → devuelve:** los rivales y dos mundos (el de siempre y el más rápido) → dos trazas
  (`commentator_trace`: dónde estaba y cuánto esperaba, de la largada hasta una vuelta o el
  choque, y si ya chocaron los dos) → los textos (`chart_texts`) → el PNG (`save_critic_chart`),
  en castellano o en inglés.
- **Perilla:** `FASTER_SPEED` en `duel.py` (360) y `--set` (cambia los dos mundos), `--track` y
  `--lang`.
- **Síntoma si anda mal:** si el gráfico usara `progress` en vez de `best_progress`, un auto que
  retrocede haría que la línea vuelva para atrás. Si el comentarista se escuchara después del
  choque, la línea terminaría con un valor que ya no dijo. Con la pista angosta PPO choca antes
  de la mitad de la vuelta: si el pozo "de la segunda mitad" se buscara igual, el programa se
  caería (por eso solo se marca si dio la vuelta entera).

## 5. El renglón de las perillas (`duel.py`, `note_for`)
- **Qué hace:** con `--set`, el panel dice qué se cambió ("Perillas: max_speed=360"). Antes decía
  "Elegidos de corridas de 20 h de manejo" aunque corrieran en otro mundo, y un GIF del choque
  iba a mentir. (Y "de corridas de 20 h", no "con 20 h cada uno": la evolución encontró a su
  elegido a las 17,1 h y PPO a las 11,1 h.)
- **Recibe → devuelve:** los archivos de los rivales y las perillas → el renglón.
- **Perilla:** ninguna.
- **Síntoma si anda mal:** una captura con `--set` que parece la tanda de fábrica.

## 6. GitHub Actions (`.github/workflows/`, `requirements-ci.txt`)
- **Qué hace:** el control de calidad de la fábrica. En cada PR, una compu de GitHub instala
  todo (PyTorch solo CPU: 200 MB en vez de 3 GB), corre ruff y los tests. En cada push a `main`
  con el repo público, otra arma la demo y la sube a GitHub Pages.
- **Recibe → devuelve:** el código del repo → una tilde verde (o roja) en el PR, y la página.
- **Perilla:** `requirements-ci.txt` (un test vigila que tenga las mismas versiones que
  `requirements.txt`).
- **Síntoma si anda mal:** la tilde roja en el PR. Mientras el repo es privado, la demo no se
  arma (GitHub Pages gratis es solo para repos públicos): no es un error.
