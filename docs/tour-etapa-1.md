# Tour de la etapa 1: el auto del P1 como entorno de Gymnasium

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Manejar viendo las monedas que cobraría el piloto](etapa1.png)

**La idea de la etapa:** en el Proyecto 1 los cerebros mejoraban por evolución, con **una nota al
final** de cada tanda (hasta dónde llegó cada uno). En el aprendizaje por refuerzo el piloto
aprende **mientras maneja**, y para eso necesita que le paguen de a poquito: una moneda por cada
pedacito de pista nueva. Esta etapa no entrena nada todavía: arma el mundo donde va a practicar
(el mismo del P1, comprobado bit a bit) y la forma de pagarle. Lo medido en tu compu:

| Quién maneja (Parque, 45 s) | Monedas | Cómo termina |
|---|---|---|
| El campeón de la generación 29 del P1 | 1.889 (5 vueltas, la mejor en 8,4 s) | se acaba el tiempo |
| El piloto automático de reglas | 1.024 | se acaba el tiempo |
| El campeón en la Costanera (pista que no vio) | 232 en 6,5 s | choca |

## 1. La copia exacta del simulador (`autos/` y `tests/test_p03_copy.py`)
- **Qué hace:** el P3 trae su propia copia del simulador del P1 (pista, física, sensores,
  cerebro, dibujo), sin tocar una coma. Es como llevar al examen la misma calculadora con la que
  estudiaste: si el auto, la pista o los sensores cambiaran, la comparación con la evolución
  (etapa 3) no sería pareja.
- **Recibe → devuelve:** nada: es una carpeta. El test compara archivo por archivo, byte por
  byte, con `proyectos/p01_autos/autos/` (y el campeón de la generación 29).
- **Perilla:** ninguna. Los cambios al simulador se hacen en el P1 y se vuelven a copiar.
- **Síntoma si anda mal:** el test dice qué archivo difiere. En el repo público del P3 no está
  la carpeta del P1: ahí el test se saltea solo.

## 2. Las perillas del premio (`rl/config.py`, `EnvConfig` y `split_overrides`)
- **Qué hace:** las perillas nuevas, las del aprendizaje por premios. Las del auto siguen siendo
  la `Config` del P1. Con `--set` se cambian las dos igual: `split_overrides` mira el nombre y
  manda cada una a su casa, como un cartero que separa cartas por dirección.
- **Recibe → devuelve:** textos `campo=valor` → la `EnvConfig` con esos cambios (y un error claro
  si la perilla no existe o el valor no sirve).
- **Perillas:** `coin_value` (cuánto vale cada moneda, 1), `crash_penalty` (multa extra al chocar,
  0), `random_start` (largar en cualquier punto, no), `action_repeat` (cuántos tics dura cada
  decisión, 1), `action_limit` (el rango de las salidas crudas, ±10).
- **Síntoma si anda mal:** en Python `bool("false")` da `True` (cualquier texto no vacío es
  "verdadero"). Por eso las de sí o no se leen con palabras: `random_start=false`, `=no` o `=0`
  la apagan. Hay un test que lo vigila.

## 3. El piloto es un cerebro del P1 (`rl/pilot.py`, `raw_outputs` y `controls`)
- **Qué hace:** el piloto de PPO va a tener exactamente la forma del cerebro del P1: el comité de
  8 asesores que opinan y 2 decisores que mueven volante y pedal (74 números). La única
  diferencia es dónde se "aplasta" la decisión: PPO entrega las decisiones **crudas** (un número
  cualquiera) y el entorno las aplasta con las mismas funciones del P1 (volante de -1 a 1, pedal
  de 0 a 1). Así, lo que aprenda PPO se guarda como un cerebro del P1 y corre con su código: el
  cara a cara de la etapa 4 es entre dos cerebros iguales por fuera.
- **Recibe → devuelve:** `raw_outputs`: cerebros y lo que ven → 2 decisiones crudas por auto.
  `controls`: decisiones crudas → volante y pedal.
- **Perilla:** `pedal_activation` (de la `Config` del P1: sigmoide de fábrica, sin freno).
- **Síntoma si anda mal:** si las cuentas no fueran las mismas, el campeón del P1 manejaría
  distinto acá. El test lo compara bit a bit con `Brains.think` del P1.

## 4. El premio (`rl/reward.py`, `coins_for`)
- **Qué hace:** paga una moneda por cada muestra de pista (8 px) que el auto pisa **por primera
  vez** en el intento. Mira "lo más lejos que llegó en orden" (`best_progress`): ir para atrás no
  lo baja y volver a pasar por donde ya pasó no lo sube. Dar vueltas en círculo o quedarse quieto
  paga 0. En un intento entero, las monedas suman justo el puntaje del P1 (hay un test).
- **Recibe → devuelve:** lo más lejos que llegó cada auto antes y después del tic, y si chocó →
  las monedas de ese tic.
- **Perillas:** `coin_value` y `crash_penalty`.
- **Síntoma si anda mal:** si pagara la posición en vez de "lo más lejos", ir y volver cobraría
  dos veces y el piloto aprendería a hacer zigzag en vez de avanzar (el "hackeo del fitness" que
  ya vimos en el P1).

## 5. Los intentos (`rl/episodes.py`, `Episodes`)
- **Qué hace:** una pista de práctica con N autos de alquiler, cada uno con su intento por su
  cuenta. Cada tic, en el mismo orden que la tanda del P1: moverse, el reloj, el cronómetro de
  vuelta, el comisario, cobrar y recién después mirar (lo que va a ver el piloto para decidir de
  nuevo). Un auto que terminó se queda quieto hasta que lo vuelven a largar; los demás siguen.
- **Cómo termina un intento (lo más importante de la etapa):**
  - **Terminado por culpa del auto** (*terminated*): chocó o lo sacó el comisario. Lo que venía
    después vale 0.
  - **Cortado por tiempo** (*truncated*): se cumplieron los 45 s. No fue culpa suya: podría
    haber seguido ganando. Por eso el entorno le saca una "foto" a lo que ve **antes** de bajarlo
    de la pista, y esa foto viaja con la etiqueta "fue por tiempo".
- **Recibe → devuelve:** volante y pedal de cada auto → lo que ve cada uno, las monedas del paso
  y cómo terminó cada intento (si terminó).
- **Perillas:** `race_seconds` y `stall_seconds` (del P1), `random_start` y `action_repeat`.
- **Síntoma si anda mal:** si al cortarse el tiempo la foto saliera con los sensores apagados
  (como un auto chocado), PPO aprendería "se acaba el tiempo = pared encima". Hay un test.
  El test grande: el campeón del P1 corre en la tanda del P1 y acá, tic a tic, en el Parque y en
  la Costanera: mismo lugar, mismo tiempo, misma vuelta más rápida, mismo final.

## 6. El enchufe estándar (`rl/env.py`, `CarEnv`)
- **Qué hace:** Gymnasium es el enchufe con la forma que usa toda la industria: `reset()` larga y
  devuelve lo que ve; `step(acción)` avanza un paso y devuelve lo que ve, el premio, si terminó y
  si se cortó por tiempo. Cualquier librería de refuerzo sabe enchufarse ahí. Adentro es
  `Episodes` con un solo auto.
- **Recibe → devuelve:** 2 decisiones crudas → 6 números que ve (5 rayos y la velocidad, de 0 a
  1), las monedas, y las dos banderas de final.
- **Perilla:** `action_limit` (el rango de las decisiones crudas).
- **Síntoma si anda mal:** los chequeos oficiales de Gymnasium y de Stable-Baselines3 fallarían.
  Pasan los dos; el único aviso es a propósito: recomiendan decisiones de -1 a 1 y acá son crudas.

## 7. La planilla de muchos autos (`rl/vec_env.py`, `CarsVecEnv`)
- **Qué hace:** en vez de N alumnos practicando cada uno en su pista (uno detrás del otro), una
  pista grande con N autos a la vez: NumPy hace las cuentas de todos juntas, como la población
  del P1. Cuando un auto termina, vuelve a largar solo y su "foto" final viaja aparte.
- **Recibe → devuelve:** N pares de decisiones → N de todo lo anterior.
- **Perilla:** cuántos autos (`n_envs`). Medido con decisiones al azar:

  | Autos juntos | Pasos por segundo |
  |---|---|
  | 1 | 2.567 |
  | 16 | 19.941 |
  | 64 | 31.860 (12 veces más que uno solo) |
  | 200 | 26.732 |

  Con 200 rinde menos que con 64: pesa armar 200 fichitas de información por paso. 64 es el
  punto dulce para la etapa 2.
- **Síntoma si anda mal:** si un auto que termina no volviera a largar, quedaría quieto
  cobrando 0 para siempre y PPO aprendería de un auto parado. Hay un test que compara la planilla
  con 4 entornos sueltos paso a paso, durante 400 pasos.

## 8. La hoja de monedas (`drive_reward.py` y `rl/render_reward.py`)
- **Qué hace:** manejás vos (o mirás al piloto automático) y el panel muestra lo que va a mirar
  PPO: las monedas del intento y el mejor; **la tira** de los últimos 3 s (monedas por segundo:
  frenar o dar vueltas por donde ya pasaste se ve como un hueco); el comisario y el tiempo, con
  sus barras; lo que ve el piloto (el abanico del P1 y la velocidad como la lee, de 0 a 1); y el
  cartel de final: rojo si fue culpa del auto, gris si se cortó el tiempo.
- **Recibe → devuelve:** las flechas (o el piloto automático) → un cuadro de 1280×800.
- **Perillas:** todas las de arriba, con `--set`. Teclas: R otro intento, C checkpoints, V
  sensores, P piloto automático.
- **Síntoma si anda mal:** si el panel pisara la lista de teclas con el cartel de final, hay un
  test que lo mide en el peor caso.

## Perillas para tocar
En VS Code: "Premios: manejar con perillas (--set)", o en Git Bash con el entorno activado:

1. **La multa por chocar:** `python proyectos/p03_refuerzo/drive_reward.py --set crash_penalty=50`.
   Chocá a propósito al principio: el cartel dice que juntaste monedas negativas. Es la perilla
   que la etapa 2 va a probar para ver si el piloto aprende más prudente.
2. **Decidir menos seguido:** `--set action_repeat=8 --autopilot`. Cada decisión dura 8 tics
   (0,13 s): la pantalla se ve a saltos y el piloto automático junta 911 monedas en vez de 1.024
   (con 16, 808). Manejando vos se siente el retraso. Para PPO es lo contrario: con menos
   decisiones por segundo, "mira" más lejos hacia adelante.
3. **El final que no es culpa tuya:** `--set race_seconds=10 --autopilot`. A los 10 s aparece el
   cartel gris "Se acabó el tiempo" y el abanico sigue mostrando lo que veía: no está chocado.

## Chequeo
1. Si en la etapa 2 el piloto aprende a dar vueltas en círculo en la largada, ¿cobra monedas?
   ¿Qué pieza lo impide y qué le pasa a los 5 s?
2. ¿Por qué no es lo mismo que un intento termine porque chocó que porque se acabó el tiempo?
