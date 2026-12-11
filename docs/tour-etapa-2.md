# Tour de la etapa 2: el piloto aprende con PPO

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La ventana de práctica: 64 autos aprendiendo a la vez y el comentarista en el panel](etapa2.png)

**La idea de la etapa:** en la etapa 1 armamos la pista de práctica y la forma de pagarle al
piloto (una moneda por cada pedacito de pista nueva). Ahora el piloto aprende. PPO trabaja en
**rondas**, como un alumno que alterna práctica y estudio:

1. **Practicar:** 64 autos manejan a la vez, cada uno 128 decisiones (8.192 en total, unos 2
   minutos y medio de manejo sumados). Manejan **con duda**: a cada decisión le suman un poco de
   ruido, para probar cosas que no harían.
2. **Estudiar:** repasa 10 veces esas 8.192 jugadas. En cada una se pregunta: "¿esto salió mejor
   o peor de lo que esperaba el comentarista?". Si salió mejor, la vuelve un poco más probable;
   si salió peor, menos.

Cada tanto lo **examinan**: el mismo cerebro, sin duda, en la tanda de 45 s del P1. Esa es la
nota honesta, la que vamos a comparar con la evolución. Lo medido en tu compu (2 millones de
pasos, en el procesador):

| Horas de manejo (sumando los 64 autos) | Reloj | Examen sin duda | Mejor vuelta |
|---|---|---|---|
| 0,5 h | 10 s | 0,3 vueltas | no completa ninguna |
| 1,4 h | 31 s | 4,3 vueltas | 10,1 s |
| 2,4 h | 50 s | **0,8 vueltas** (se desarma) | no completa ninguna |
| 2,8 h | 60 s | 4,9 vueltas | 8,8 s |
| 9,3 h | 3 min 25 s | **5,1 vueltas** | **8,7 s** |
| *El campeón de la gen. 29 del P1* | | *5,25 vueltas* | *8,4 s* |

![Cómo aprende: vueltas por intento contra horas de manejo](ppo-etapa2.png)

El gris (practicando con duda) sube despacio y sin saltos: es el promedio de los últimos 100
intentos. El azul (el examen) salta: un examen es un solo piloto en un solo intento, y entre las
horas 1,8 y 2,4 el piloto sin duda cayó en una mala costumbre que con duda no se notaba. Se
recuperó solo. Por eso se guarda **al mejor examinado**, no al último.

## 1. Las perillas de PPO (`rl/config.py`, `PPOConfig`)
- **Qué hace:** junta las perillas del entrenamiento. Las del auto siguen en la `Config` del P1 y
  las del premio en `EnvConfig`: con `--set` se cambian las tres igual y `split_overrides` manda
  cada una a su casa. Si una no tiene sentido (un lote más grande que la práctica, una duda
  negativa), avisa antes de arrancar.
- **Recibe → devuelve:** textos `campo=valor` → la `PPOConfig` (o un error claro).
- **Perillas (las de fábrica, medidas en esta etapa):**
  - `n_envs=64`: cuántos autos practican a la vez (el punto dulce de la etapa 1).
  - `n_steps=128`: cuántas decisiones maneja cada auto por ronda.
  - `n_epochs=10` y `batch_size=1024`: cuántas veces repasa la práctica y en grupos de cuántas.
  - `learning_rate=0.0003`: qué tan grande es cada corrección al estudiar.
  - `clip_range=0.2`: el freno de mano del estudio. Cuando una decisión ya se volvió un 20% más
    (o menos) probable que antes de estudiar, deja de empujarla en esa ronda: así el piloto no
    se desarma de golpe por una práctica con suerte.
  - `gamma=0.99`: cuánto le importan las monedas que vienen. Con 0,99 mira unas 100 decisiones
    adelante (1,7 s). Probado: con 0,995 aprende igual pero se desarma al final.
  - `log_std_init=0`: la duda con la que arranca (ruido de tamaño 1, mucho).
  - `total_steps=2.000.000` y `exam_every=100.000`: cuánto entrena y cada cuánto lo examinan.
- **Síntoma si anda mal:** un `batch_size` más grande que la práctica de una ronda (`n_envs ×
  n_steps`) no tiene sentido: no arranca y dice por qué.

## 2. El premio mal puesto y las vueltas (`rl/reward.py` y `rl/episodes.py`)
- **Qué hace:** trae un segundo premio para comparar, `reward=survival`: una moneda por cada tic
  que el auto sigue en pista, avance o no. Es el clásico premio mal puesto: paga por **durar**,
  no por **avanzar**. Para darse cuenta, las vueltas se miden aparte, con la regla del P1 (cuánto
  avanzó desde donde largó), sin importar cómo se pague.
- **Recibe → devuelve:** lo mismo que en la etapa 1; además, cada intento que termina informa sus
  vueltas.
- **Perilla:** `reward` (`progress` de fábrica, o `survival`).
- **Síntoma si anda mal:** con el premio mal puesto las monedas suben y las vueltas no. Si
  mirás solo las monedas, parece que aprende. Por eso la tabla y el gráfico muestran vueltas.

## 3. El piloto y el comentarista (`build_model`, `export_pilot`, `export_critic`)
- **Qué hace:** arma el PPO de Stable-Baselines3 con dos redes:
  - **El piloto** tiene la forma exacta del cerebro del P1: 6 entradas, 8 asesores, 2 decisores
    (74 números). `export_pilot` lo saca de PyTorch y lo guarda como un `Brains` del P1: el
    mismo tipo de cerebro que sale de la evolución.
  - **El comentarista** (el *critic*) es una red aparte, más grande (64 y 64 neuronas): mira lo
    mismo que el piloto y dice **cuántas monedas espera cobrar desde acá**. No maneja: sirve
    para estudiar ("¿salió mejor o peor de lo esperado?"). `export_critic` lo pasa a NumPy para
    mostrarlo en el panel y guardarlo con el piloto.
- **Recibe → devuelve:** las perillas → el modelo de PPO; el modelo → el cerebro del P1 y el
  comentarista en NumPy.
- **Perillas:** `hidden_neurons` (de la `Config` del P1, 8), `critic_neurons` y `critic_layers`.
- **Síntoma si anda mal:** si el cerebro exportado no manejara igual que PPO, el examen mediría a
  otro piloto. Hay un test que compara las decisiones de los dos (iguales hasta el quinto
  decimal) y otro igual para el comentarista.

## 4. La duda (`doubt`)
- **Qué hace:** es el tamaño del ruido que el piloto le suma al volante y al pedal mientras
  practica. Arranca en 1 (mucho: maneja casi al azar) y PPO la va achicando a medida que se
  convence de lo que hace. Medido: al final, 0,36 en el volante y 0,65 en el pedal.
- **Recibe → devuelve:** el modelo → dos números, volante y pedal.
- **Perilla:** `log_std_init` (la duda inicial) y `ent_coef` (un premio por seguir dudando, 0 de
  fábrica).
- **Síntoma si anda mal:** si la duda baja a casi 0 muy temprano, el piloto deja de probar cosas
  y se queda con lo primero que funcionó. El pedal duda más que el volante porque da igual: el
  piloto aprendió a ir siempre a fondo (el pedal del P1 no frena), así que un poco de ruido no
  cambia nada.

## 5. El examen (`rl/evaluation.py`, `take_exam`)
- **Qué hace:** saca al piloto, sin duda, a la tanda de 45 s del P1: el mismo código con el que
  se medía al campeón de la evolución. Es la nota honesta. Nunca se usa el `predict` de PPO,
  que maneja en otra precisión y recorta las decisiones.
- **Recibe → devuelve:** un cerebro del P1 → vueltas, mejor vuelta, cómo terminó y cuánto duró.
- **Perilla:** `exam_every` (cada cuántos pasos de práctica).
- **Síntoma si anda mal:** si el examen del campeón de la generación 29 no diera sus 5,25
  vueltas (1.889 muestras), el examen estaría midiendo otra cosa. Hay un test.

## 6. La libreta (`rl/training.py`, `Coach` y `train`)
- **Qué hace:** PPO le avisa en cada paso de práctica y al terminar cada práctica (justo antes
  de estudiar). La libreta cuenta los intentos que terminan (monedas y vueltas de los últimos
  100), anota una fila por ronda, examina cuando toca y guarda al mejor piloto examinado. Al
  final lo examina una vez más (después del último estudio) y lo anota aparte.
- **Recibe → devuelve:** las tres perillas → la libreta llena (con el modelo adentro).
- **Perillas:** `total_steps` y `exam_every`.
- **Síntoma si anda mal:** si el último examen pisara al anterior, se perdería un dato (pasó y
  lo encontró la revisión: ahora el final va aparte).

## 7. Guardar al piloto (`rl/storage.py`)
- **Qué hace:** guarda al mejor como un campeón del P1 (`checkpoints/p03/piloto.npz`, que se
  abre con el `champion.py` del P1), más el comentarista y una ficha: que es de PPO, en qué
  ronda, con cuántas horas de manejo y con qué perillas. Aparte, el modelo entero de SB3
  (`piloto.zip`), por si querés seguir entrenándolo.
- **Recibe → devuelve:** el piloto → el archivo, y el archivo → el piloto.
- **Perilla:** `--save` (dónde).
- **Síntoma si anda mal:** si abrís un campeón de la evolución como si fuera de PPO, avisa que es
  de la evolución en vez de romperse.

## 8. La tabla y el gráfico (`rl/report.py`)
- **Qué hace:** la libreta en `runs/p03/`: `ppo.csv` (una fila por ronda y la fila `final`) y
  `ppo.png` (el gráfico de arriba). El eje de abajo son **horas de manejo**: el mismo que va a
  usar la comparación con la evolución en la etapa 3.
- **Recibe → devuelve:** las rondas → los dos archivos.
- **Perillas:** `--out` (la carpeta) y `--lang en` (el gráfico en inglés, para el README).
- **Síntoma si anda mal:** con una sola ronda y sin examen, el gráfico no se rompe (hay un test).

## 9. La ventana de práctica (`rl/render_practice.py` y `PracticeWindow`)
- **Qué hace:** mirás a los 64 autos practicando. La cámara sigue al que más avanzó en su
  intento (como en el P1). El panel muestra:
  - el cartel: **Practicando** (con la ronda) o **Estudiando** (cuando repasa);
  - la práctica acumulada, los intentos, el mejor examen y la duda;
  - el gráfico chico de vueltas por intento;
  - **el comentarista**: lo que espera cobrar el que va primero, lo que lleva cobrado en su
    intento y la tira de los últimos 3 s.
- **Recibe → devuelve:** la libreta y los autos → un cuadro de 1280×800 por paso.
- **Teclas:** Espacio pausa, T turbo (practica sin dibujar, mucho más rápido), V y C rayos y
  checkpoints, Esc termina y guarda todo, igual que sin ventana.
- **Síntoma si anda mal:** el comentarista dice casi siempre 69: el piloto va siempre a fondo y
  espera lo mismo en todos lados. Baja a 60 en las curvas y a 42 si está parado. Si dijera lo
  mismo con el auto contra la pared, no habría aprendido a mirar.

## 10. El programa (`train_ppo.py`)
- **Qué hace:** junta todo. Con ventana o sin ella (`--headless`, que imprime una línea por
  examen), guarda el piloto, el modelo, la tabla y el gráfico.
- **Perillas:** `--set` (todas las de arriba), `--headless`, `--out`, `--save`, `--lang`, y
  `--skip N` (practica N rondas sin dibujar antes de mirar).
- En VS Code: "Premios: entrenar con PPO", "Premios: entrenar sin ventana" y "Premios: entrenar
  con perillas (--set)".

## Perillas para tocar
En VS Code: "Premios: entrenar con perillas (--set)", o en Git Bash con el entorno activado.
Las tres están medidas (`experimentos/p03_ppo.md`); sin ventana tardan unos 3 a 6 minutos.
Cada una guarda aparte (`--out` y `--save`), para no pisar al piloto bueno de
`checkpoints/p03/piloto.npz`. Cada perilla lleva su propio `--set`.

1. **El premio mal puesto:**
   ```
   python proyectos/p03_refuerzo/train_ppo.py --headless --set reward=survival --out runs/p03/mal --save checkpoints/p03/mal.npz
   ```
   Las monedas llegan al tope (2.700 por intento, **más** que las ~1.800 del premio bueno) pero
   el examen da 3,7 vueltas y la mejor vuelta 11,7 s. Aprendió lo que se le pagó: durar, no
   avanzar. Va más despacio para no chocar.
2. **El tamaño del piloto:**
   ```
   python proyectos/p03_refuerzo/train_ppo.py --headless --set hidden_neurons=32 --out runs/p03/n32 --save checkpoints/p03/n32.npz
   ```
   (o con `=4`). Con 32 llega a 4,9 vueltas en 1,4 h de manejo; con 8, en 2,8 h; con 4, en
   3,3 h. Pero los tres terminan en 5,05 vueltas y 8,7 s: el tamaño cambia qué tan rápido
   aprende, no hasta dónde llega. Ojo: con 32 ya no es un cerebro del tamaño del P1, y el cara a
   cara de la etapa 4 tiene que ser parejo.
3. **La placa de video contra el procesador:**
   ```
   python proyectos/p03_refuerzo/train_ppo.py --headless --set device=cuda --set total_steps=300000 --out runs/p03/gpu --save checkpoints/p03/gpu.npz
   ```
   y después lo mismo con `device=cpu`. La RTX 2060 tarda 46 s y el procesador 34 s: con una
   red tan chica, mandar los números a la placa y traerlos cuesta más que la cuenta. SB3 lo
   avisa con un cartel al arrancar.

## Chequeo
Respondé con la letra, por ejemplo 1a 2c 3b.

1. A las 2,4 horas el examen da 0,8 vueltas y el gris (practicando) sigue subiendo. ¿Qué pasó?
   - a) Se rompió el simulador y hay que volver a entrenar.
   - b) El piloto sin duda cayó por un rato en una mala costumbre. El gris es el promedio de 100
     intentos con duda y no lo muestra. Por eso se guarda al mejor examinado, no al último.
   - c) El comentarista le pagó de menos en esa ronda.
2. Con `reward=survival` las monedas llegan a 2.700 (más que con el premio bueno). ¿Qué te avisa
   que algo anda mal y qué tocás?
   - a) Nada anda mal: más monedas es mejor piloto.
   - b) La duda: la subo con `log_std_init` para que pruebe más cosas.
   - c) Las vueltas, medidas aparte en la tabla, el gráfico y el examen: 3,7 en vez de 5. El
     premio paga durar y no avanzar. Vuelvo a `reward=progress`.
3. ¿Para qué sirve el comentarista, si no maneja?
   - a) Para estudiar: dice cuántas monedas esperaba cobrar desde ahí. Si una decisión salió
     mejor de lo que esperaba, PPO la vuelve más probable; si salió peor, menos.
   - b) Maneja él cuando el piloto tiene mucha duda.
   - c) Es el que le paga las monedas al auto.
