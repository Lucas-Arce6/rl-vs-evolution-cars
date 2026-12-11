# P3 etapa 2: experimentos de PPO (perillas de fábrica, piloto, premio y dispositivo)

Fecha: 2026-12-11. Script: `proyectos/p03_refuerzo/train_ppo.py --headless`. Logs crudos y tablas en `runs/p03/exp_<nombre>/`. Pesos en `checkpoints/p03/exp_<nombre>/piloto.npz`. Una semilla por configuración. Nota: las corridas de A y B se hicieron de a 2-3 en paralelo, así que el reloj no es comparable entre ellas (cuentan más como orden de magnitud). Las de C corrieron solas.

## Antes: elegir las perillas de fábrica

Pruebas de 3 millones de pasos con 64 autos, `n_steps=128` y `batch_size=1024` (el resto, lo de
fábrica de SB3), mirando las monedas por intento practicando con duda:

| Configuración | Monedas por intento | Qué pasó |
|---|---|---|
| `gamma=0.99` | ~1.820 a 1,3 M pasos | estable hasta el final: queda de fábrica |
| `gamma=0.995` | parecido | se desarma al final |
| `action_repeat=4` | ~1.790 | aprende, pero tarda más de reloj |

Con eso, la corrida de fábrica (`train_ppo.py --headless`, 2 M pasos, 9,3 h de manejo):
3 min 25 s, examen final 5,07 vueltas en 45 s, mejor vuelta 8,7 s (el campeón de la generación
29 del P1: 5,25 y 8,4 s). El examen se cae a 1,8 y 0,8 vueltas entre las horas 1,8 y 2,4 y se
recupera solo desde la 2,8. Los hilos de torch no cambian la velocidad (~10.700 pasos/s).

## A. Tamaño del piloto (hidden_neurons)

| Configuración | Examen final (vueltas) | Mejor vuelta | Horas del primer examen >= 4,9 | Reloj total |
|---|---|---|---|---|
| 4 neuronas (38 números) | 5,06 | 8,7 s | 3,3 h (4,90) | 262 s |
| 8 neuronas (fábrica, referencia) | 5,07 | 8,7 s | 2,8 h | 205 s |
| 32 neuronas (290 números) | 5,05 | 8,7 s | 1,4 h (4,94) | 355 s |

Lectura: los tres llegan al mismo techo (~5,05 vueltas) y la mejor vuelta es igual (8,7 s). El tamaño cambia la velocidad de aprendizaje, no el techo. Con 32 neuronas se llega a 4,9 vueltas en la mitad de horas que con 4, pero el reloj sube un 70%.

## B. Premio mal puesto (reward=survival)

| Configuración | Monedas por intento (final) | Vueltas por intento (final) | Examen final (vueltas) | Mejor vuelta | Cómo terminó el examen |
|---|---|---|---|---|---|
| survival, sin comisario (stall_seconds=1000) | 2700 (tope) | 3,43 | 3,69 | 11,7 s | time |
| survival, con comisario (5 s) | 2700 (tope) | 3,43 | 3,69 | 11,7 s | time |

Lectura: ninguna se quedó quieta. Ambas aprendieron a sobrevivir sin chocar todo el tiempo, yendo más despacio (3,7 vueltas contra 5,05 con el premio de vueltas). Las dos corridas dan exactamente lo mismo en el último examen, así que el comisario nunca llegó a disparar: el auto nunca se quedó parado 5 s.

## C. Procesador contra placa de video (300.000 pasos, solos)

| Dispositivo | Reloj total | Pasos por segundo (300.000 / reloj) | Examen final (vueltas) | Mejor vuelta |
|---|---|---|---|---|
| CPU | 34,4 s | 8.721 | 4,43 | 9,8 s |
| CUDA (RTX 2060) | 46,3 s | 6.479 | 4,04 | 10,7 s |

Lectura: para esta red chica (MLP, 64 autos) la CPU es más rápida que la GPU, un 35% menos de tiempo. Es lo que avisa SB3. Los exámenes difieren porque son solo 1,4 h de manejo y no hay semilla común entre dispositivos.

Aviso de SB3 copiado textual (corrida cuda, `runs/p03/exp_gpu_cuda/log.txt`):
`UserWarning: You are trying to run PPO on the GPU, but it is primarily intended to run on the CPU when not using a CNN policy (you are using ActorCriticPolicy which should be a MlpPolicy). See https://github.com/DLR-RM/stable-baselines3/issues/1245 for more info. You can pass device='cpu' or export CUDA_VISIBLE_DEVICES= to force using the CPU.Note: The model will train, but the GPU utilization will be poor and the training might take longer than on CPU.`
