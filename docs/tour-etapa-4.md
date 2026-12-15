# Tour de la etapa 4: el cara a cara

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![El cara a cara en el Parque: la evolución y PPO pegados, la hoja de tiempos y el comentarista](etapa4.png)

**La idea de la etapa:** la foto del proyecto. Los dos elegidos de la etapa 3 (20 h de manejo
cada uno) corren juntos en la misma pista, como fantasmas que no se chocan. El panel es la torre
de la Fórmula 1: quién va primero, cuánto atrás viene el otro, el tiempo de cada vuelta. Abajo,
el comentarista de PPO dice cuánto espera cobrar desde donde está, y dibuja su vuelta entera.

Lo que salió (detalle en `experimentos/p03_duelo.md`):

| | Evolución | PPO |
|---|---|---|
| Parque (donde aprendieron) | **5,12 vueltas**, 8,62 s por vuelta | 5,08 vueltas, 8,68 s |
| Costanera (nunca la vieron) | **4,81 vueltas**, mejor 9,18 s | 4,79 vueltas, mejor 9,20 s |

La evolución va adelante toda la tanda y termina 0,37 s adelante en el Parque. Van tan pegados
que las trazadas se separan 2 px en promedio: aprendieron casi el mismo manejo.

Correrlo: en VS Code, "Premios: el cara a cara" (con ventana) o "Premios: el cara a cara sin
ventana" (las dos pistas, vuelta por vuelta). Teclas: P otra pista, R largar de nuevo, Espacio
pausa, V los rayos, C los checkpoints.

## 1. La tanda de dos (`rl/duel.py`, `Duel` y `duel_config`)
- **Qué hace:** pone los dos cerebros en una sola tanda del P1, como dos autos de la población.
  En el P1 los autos ya no se chocaban entre sí, así que es como el modo fantasma de un juego de
  carreras: cada uno corre su carrera y los ves juntos.
- **Recibe → devuelve:** los dos rivales (el campeón de la evolución y el piloto de PPO, cada
  uno con la Config con la que aprendió) y las perillas de `--set` → una tanda lista para
  correr, cuadro a cuadro (`tick`).
- **Perilla:** `--set` cambia el mundo **para los dos** (velocidad, ancho de pista, largo de los
  rayos); `--track` elige la pista. No deja tocar el cerebro (`n_rays`, `hidden_neurons`,
  `pedal_activation`): un cerebro aprendido con 5 rayos no sabe leer 7.
- **Síntoma si anda mal:** si uno corriera en otro mundo (otro `dt`, otros sensores), ganaría
  por trampa. Por eso `duel_config` compara las dos Config y se niega si difieren en algo que
  cambia la física o lo que ven. Hay un test: lo que hace cada uno en el cara a cara es
  exactamente su examen solo.

## 2. El intervalo (`Duel.standing`)
- **Qué hace:** dice quién va primero y **cuántos segundos atrás** viene el otro. Cada auto
  anota a qué hora pasó por cada puntito de la pista (hay uno cada 8 px). El intervalo es
  cuánto más tarde pasó el segundo por el último puntito al que llegaron los dos. Es como poner
  un cronómetro en cada poste de luz: no importa cuántos píxeles los separan, importa cuánto
  tarda el de atrás en llegar a donde ya estuvo el de adelante. Es lo que muestra la tele en la
  Fórmula 1.
- **Recibe → devuelve:** nada (mira la tanda) → el orden, el intervalo y si van parejos.
- **Perilla:** ninguna.
- **Síntoma si anda mal:** si se midiera con la distancia en píxeles, el número saltaría en
  cada curva (en una curva lenta los mismos píxeles son más segundos). Hay un test: el
  intervalo final está entre 0,3 y 0,5 s y no salta.

## 3. El veredicto (`Duel.verdict` y `verdict_lines`)
- **Qué hace:** al terminar la tanda decide quién ganó con **la misma regla de la etapa 3**
  (`better`): más vueltas y, si empatan, la mejor vuelta. Después lo dice en criollo: "Ganó la
  evolución, 5.12 contra 5.08 vueltas, 0.37 s adelante", "PPO chocó a los 3.3 s", "Los dos
  chocaron y PPO llegó más lejos" o "Empate".
- **Recibe → devuelve:** la tanda terminada → el ganador (o nadie, si empatan), los dos
  exámenes y el intervalo final.
- **Perilla:** ninguna (cambiar la regla sería cambiar qué es ganar).
- **Síntoma si anda mal:** un veredicto que diga "ganó" por algo distinto de lo que dice la
  comparación de la etapa 3. El intervalo solo aparece si el que perdió terminó la tanda y viene
  atrás: si chocó, "por cuánto" no tiene sentido.

## 4. Vuelta por vuelta (`Duel.lap_times` y la tabla del panel)
- **Qué hace:** anota el tiempo de cada vuelta de cada uno. En el panel, una fila por vuelta;
  la más rápida va en negro con un puntito del color del que la ganó, la otra en gris. Abajo,
  la mejor de cada uno. Con muchas vueltas se ven las últimas 5.
- **Recibe → devuelve:** los pasos por la largada → la lista de tiempos.
- **Perilla:** `MAX_LAP_ROWS` en `rl/render_duel.py` (cuántas filas se ven).
- **Síntoma si anda mal:** con décimas (como el reloj del P1) las vueltas de los dos
  parecerían iguales: 8,6 y 8,7. Por eso van con centésimas (8,62 y 8,68).

## 5. La vuelta del comentarista (`CommentatorLap` y `CommentatorChart`)
- **Qué hace:** el comentarista de PPO (la red que aprendió a predecir cuánto va a cobrar el
  piloto) mira lo mismo que el piloto, en cada cuadro. El número grande es lo que espera cobrar
  desde donde está. El gráfico es su vuelta entera: de izquierda a derecha la vuelta, la altura
  lo que esperaba ahí. Naranja la vuelta de ahora, gris la anterior, y franjas donde hay curvas.
  En el Parque baja de 69 a 65 a los tres cuartos de vuelta: es la horquilla que lo preocupa.
- **Recibe → devuelve:** dónde está el auto de PPO y lo que espera el comentarista → la vuelta
  de ahora y la anterior, una por cada puntito de pista.
- **Perilla:** `PROFILE_FLOOR` (dónde empieza la escala: 65% de lo máximo). La escala es fija,
  así un pozo en la línea es un pozo de verdad y no la escala que se movió.
- **Síntoma si anda mal:** una línea que salta de arriba a abajo sin relación con la pista
  quiere decir que el comentarista mira otra cosa que el piloto. Hay un test: lo que dice en el
  cara a cara es lo mismo que dice mirando las entradas del auto de PPO.

## 6. El dibujo (`rl/render_duel.py`, `DuelRenderer`)
- **Qué hace:** pinta la pista del P1, los dos autos (azul la evolución, naranja PPO) con un
  cartelito con el nombre: el de la evolución arriba del auto y el de PPO abajo, así no se tapan
  cuando van pegados. El que va primero se dibuja arriba. Si uno choca, queda transparente con
  un anillo rojo. Al final, una tarjeta en el medio con el resultado.
- **Recibe → devuelve:** la tanda → un cuadro en pantalla.
- **Perilla:** las teclas V (rayos de los dos, apagados de fábrica para que no ensucien) y C
  (checkpoints).
- **Síntoma si anda mal:** el dibujo solo mira la tanda; si algo se ve raro, la tanda corre
  igual (el modo `--headless` no dibuja nada y da los mismos números).

## 7. El GIF (`rl/recording.py` y `duel.py --record`)
- **Qué hace:** graba la tanda entera del Parque a 2x (un cuadro cada 6 tics, 20 por segundo),
  con el resultado quieto 3 s al final. Los cuadros salen del **mismo dibujo** de la ventana y
  ffmpeg solo los junta: no hay edición. Para que pese poco, ffmpeg arma una paleta para toda la
  toma y en cada cuadro guarda solo lo que cambió (la pista no se mueve).
- **Recibe → devuelve:** los cuadros → `docs/media/duel-parque.gif` (2,9 MB, 1100 px de ancho; hasta la etapa 4 estaba en `docs/duelo-parque.gif`).
- **Perilla:** `--speed` (cuántas veces más rápido), `RECORD_FPS` y `RECORD_WIDTH`.
- **Síntoma si anda mal:** sin ffmpeg instalado, avisa con cómo instalarlo
  (`winget install ffmpeg`). Si ffmpeg se corta a mitad de camino, avisa en vez de dejar un
  archivo roto.

## Perillas para tocar
En Git Bash con el entorno activado (o "Premios: el cara a cara" en VS Code y le agregás los
`--set`). Están medidas en `experimentos/p03_duelo.md`; cada una tarda unos segundos.

1. **Un auto más rápido para los dos:**
   ```
   python proyectos/p03_refuerzo/duel.py --set max_speed=360
   ```
   Los dos chocan a los 7 s, en la horquilla de los tres cuartos: **justo donde el comentarista
   se preocupaba**. Mirá el gráfico: antes de chocar cae a 26 monedas. En la
   Costanera chocan en la primera horquilla, también su pozo.
2. **Una pista más angosta, en la pista nueva:**
   ```
   python proyectos/p03_refuerzo/duel.py --track costanera --set track_width=50
   ```
   La evolución aguanta las 45 s (4,65 vueltas); PPO choca a los 3,3 s en la primera
   horquilla. En el Parque, con este ancho, chocan los dos.
3. **Rayos más cortos:**
   ```
   python proyectos/p03_refuerzo/duel.py --set ray_length=100
   ```
   Casi nada cambia (5,07 contra 5,06 vueltas): con la mitad de vista doblan igual, porque se
   guían por lo que tienen cerca. Apretá V para ver los rayos.

## Chequeo
Respondé con la letra, por ejemplo 1a 2c 3b.

1. ¿Por qué los dos autos pueden correr juntos sin molestarse?
   - a) Porque PPO aprendió a esquivar a la evolución.
   - b) Porque en la tanda del P1 los autos no se chocan entre sí: cada uno corre como si
     estuviera solo, y lo que hace es exactamente su examen.
   - c) Porque van por carriles distintos.
2. El panel dice "+0.37 s" al lado de PPO. ¿Qué quiere decir?
   - a) Que PPO va 0,37 vueltas atrás.
   - b) Que PPO pasó 0,37 s más tarde por el último punto de la pista al que llegaron los dos.
   - c) Que la vuelta de PPO es 0,37 s más lenta.
3. Con `--set max_speed=360` chocan los dos a los tres cuartos de vuelta. ¿Qué pieza te avisaba
   que ese lugar era peligroso, antes de tocar la perilla?
   - a) La tabla de vuelta por vuelta.
   - b) El cartelito de PPO.
   - c) La vuelta del comentarista: ahí tenía su pozo.
4. Corrés el cara a cara con tu propio piloto (`--ppo checkpoints/p03/piloto.npz`) y dice "No
   pude arrancar: Evolución aprendió con n_rays=5 y PPO con n_rays=7…". ¿Qué pasa y qué
   tocás?
   - a) Tu piloto aprendió con otro cerebro o con otros sensores que el campeón: no es una
     carrera justa. Hay que entrenarlo con las mismas perillas o elegir otro rival.
   - b) Hay que borrar el checkpoint.
   - c) Falta instalar ffmpeg.
