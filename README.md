# RL vs evolution cars

**The same car and the same 74-number brain, trained two ways: by reward with PPO
(reinforcement learning) and by a genetic algorithm. Same tracks, same driving budget. Then they
race.**

By **Lucas Arce** · [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [Live demo](https://lucas-arce6.github.io/rl-vs-evolution-cars/) · [Resumen en español](#resumen-en-español)

- **Evolution learns with a tenth of the driving:** its first full lap comes after 0.15 hours, adding
  up all its cars; PPO's, after 1.42.
- **After 20 hours each, they almost tie:** 5.11 laps against 5.08 in a 45-second exam (medians of
  three runs of each method).
- **Neither copes with a car it doesn't know:** with a higher top speed, both crash on the first lap of
  their own track, in the same corner (one race, not a general rule).

![Head to head on the Parque circuit: the evolved champion (blue) and the PPO driver (orange) lap together as ghosts; the side panel shows the gap, every lap time and PPO's critic, a line that dips before the hardest corner](docs/media/duel-parque.gif)

*A full 45 s race on Parque at 2× speed. Blue: the best car of a genetic algorithm. Orange: a
PPO agent. Each was picked from a 20-hour run of its method on this track (seed 0). The side
panel shows the gap, lap by lap, and what PPO's critic expects to earn from where the car is.*

**[▶ Watch them race in your browser](https://lucas-arce6.github.io/rl-vs-evolution-cars/)**:
the real Python code, running in WebAssembly. Nothing to install. Give them a faster car and watch
where they crash, and what PPO expected just before.

This is the sequel to [neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars),
where 200 cars learn to drive with a genetic algorithm written from scratch in NumPy. Here the
same car learns by reward instead, and the two methods are compared on equal terms.

## What it does

- **The same world, untouched.** The simulator of neuroevolution-cars is copied as is (in my
  workshop repo, a test fails if the two copies drift apart): same physics, same 5 distance
  rays, same tracks.
- **A reward that pays for progress.** One coin for every new piece of track the car covers in
  order. Going backwards, circling or standing still pays nothing; crashing ends the attempt.
- **PPO with the same brain.** [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
  trains a policy with exactly the shape of the evolved brain: 6 inputs, 8 hidden neurons, steering
  and throttle (74 numbers). It learns with a separate critic (two layers of 64) that estimates how
  many coins are still to come. 64 copies of the car practice at once inside one vectorized
  simulation.
- **A fair fight.** Both methods get the same driving budget (20 hours of driving, adding up
  every car), three seeds each, one rule to pick the best driver (more laps, then the fastest lap)
  and the same exam: 45 s alone on the track, without exploration noise.
- **Head to head.** The two winners race as ghosts on the same track: lap times, the gap at the
  last point both cars passed (like the timing screens in Formula 1) and PPO's critic, live.
- **In your browser.** The race needs only NumPy and Pygame, so it runs in the page with
  [pygbag](https://github.com/pygame-web/pygbag). Training needs PyTorch and stays on the desktop.

![The PPO training window: 64 cars practicing on the track; on the right, practicing or studying, the best exam so far, a chart of laps per attempt against hours of driving and the critic of the leading car](docs/media/ppo-training-window.png)

*PPO practicing: 64 copies of the driver with a little noise on their decisions, to try new
things. Every 128 steps they stop and the driver studies what happened.*

## Results

All numbers come from the programs in this repo, run on my desktop (Intel i7-8700, 6 cores).
The full write-ups, in Spanish, are in [`docs/experiments/`](docs/experiments/).

### Evolution learns with a tenth of the driving; at the end they almost tie

![Laps in the 45 s exam against hours of driving and against minutes of wall-clock time, for evolution and PPO, three seeds each: evolution completes a lap within the first half hour; PPO needs more than an hour and drops back twice before it recovers](docs/comparacion-en.png)

| Medians of 3 seeds | Evolution | PPO | Verdict |
|---|---|---|---|
| Hours of driving until the first full lap | 0.15 h | 1.42 h | evolution |
| Laps in the exam after 1 hour of driving | 4.93 | 0.59 | tie (the seeds' ranges overlap) |
| Laps in the exam after 20 hours | 5.11 | 5.08 | evolution |
| Best lap after 20 hours | 8.63 s | 8.68 s | evolution |
| Laps on Costanera, a track neither saw | 4.81 | 4.79 | tie |
| *Wall-clock time for 20 hours of driving* | *0.8 min (6 cores)* | *6.5 min (1 process)* | *not judged* |

A method wins a measure only if all three of its seeds beat all three of the other's. With a
small brain and a cheap simulator, trying 200 whole brains per generation is a good deal:
evolution completes a lap with 8 to 20 minutes of driving. PPO needs 1 to 2 hours, then catches
up almost entirely (0.6% fewer laps, 5 hundredths slower per lap). Wall-clock time isn't judged:
evolution races its generations on 6 cores and PPO runs in one process, so that number measures
my computer as much as the methods.

**PPO forgets on the way.** With seed 0 the exam climbs to 4.3 laps (1.4 h of driving), falls
to 1.8 and then 0.8 (1.9 and 2.4 h) and recovers on its own to 4.9 (2.9 h). The other seeds step
back too. Evolution never does: the best brains pass unchanged to the next generation. With a
bigger brain (32 neurons) or random starting points along the track, seed 0 didn't collapse, and
the final result didn't change (one seed: a hint, not a verdict).

### Head to head: the same line, six hundredths apart

The two drivers are the winners of seed 0 in the comparison above.

| | Evolution (generation 15) | PPO (round 293) |
|---|---|---|
| **Parque**, where they learned | **5.12 laps** | 5.08 laps |
| First lap (standing start) / the rest | 9.48 s / 8.62 s | 9.60 s / 8.68 s |
| **Costanera**, never seen | **4.81 laps** | 4.79 laps |
| Gap at the end | ahead by 0.37 s (Parque), 0.17 s (Costanera) | |

Evolution leads from start to finish on both tracks. In this pair, two different methods found
almost the same driver: their racing lines are 2 px apart on average and 7 px at most (the car
is 22 px long, the track 80 px wide). The race is deterministic, so one run is the result.

### PPO's critic drops before the crash

![What PPO's critic expects to earn along the first lap of Parque, with the car it learned with and with a faster one: with the usual car it dips to 65 in one corner and recovers; with the faster car it drops to 48 earlier, recovers, and then falls to 26 in that same corner, where both cars crash at 7.1 s](docs/media/critic-lap.png)

The critic is the part of PPO that only learns to estimate how many coins are still to come
from where the car is. It never drives. At normal speed it says about 69 all lap long and dips
to 65 in one corner, three quarters into the lap. With a faster car (360 px/s instead of 320,
for both drivers) **both cars crash in that corner**, 7.1 s in, and in the last half second
before the crash its estimate falls from 68 to 26 coins. Earlier, inside another corner, it
drops to 48 and climbs back as the car comes out of it. This is one race on one track, not a
tested alarm: to say the critic warns of crashes I'd have to measure it over many. What it does
show is what a critic is: a guess about the future that you can watch rise and fall along the
lap.

![The faster car on Parque: both drivers crash in the same corner at 7 seconds; the critic's line on the panel falls just before](docs/media/faster-car.gif)

*Same race with `max_speed=360`, at real speed. In the web demo, pick "One 12.5% faster" to try it.*

### What the knobs showed

| Change | What happened | Lesson |
|---|---|---|
| Reward for surviving instead of progress (`reward=survival`) | Earns every coin available (2,700) and drives slowly: 3.7 laps in the exam against 5.05 | The reward is the specification. Reward survival and you get survival |
| Driver with 4, 8 or 32 hidden neurons | Same ceiling (about 5.05 laps, 8.7 s per lap); the first exam over 4.9 laps came after 3.3, 2.8 and 1.4 hours of driving | Size changed how fast, not how far |
| Narrow track (`track_width=50` instead of 80) | Parque: both crash three quarters into the first lap. Costanera: evolution survives (4.65 laps) and PPO crashes after 3.3 s in the first hairpin, the corner where its critic dips the most at the usual width | They learned this car and this width. On Parque neither copes; on Costanera evolution has more margin |
| Training PPO on the GPU (RTX 2060) | 46 s for 300,000 steps against 34 s on the CPU | A network this small doesn't keep a GPU busy |

## How it works

| Decision | Why |
|---|---|
| The driver is exported as a brain of the first project and always examined that way, never with `model.predict` | The exam, the race and the browser use the same NumPy forward pass, so what the exam says is what you see (`predict` uses float32 and clips the actions) |
| One vectorized environment holding 64 cars, instead of 64 separate environments on 6 processes | Measured: 64 cars together simulate 31,860 steps per second, against 2,567 for one car alone, with no messages between processes |
| Budget = hours of driving, adding up every car, PPO's exams included | It's what both methods spend in common. Steps or generations would favor one of them |
| One rule to pick the best driver everywhere (more laps, then the fastest lap) | The same rule picks the best car of each generation, PPO's best checkpoint and the winners of the comparison |
| A verdict only if the three seeds of one method beat the three of the other | With overlapping ranges, "it won" would be luck |
| No observation normalization (`VecNormalize`) on the inputs | The rays and the speed already go from 0 to 1, and the driver has to stay a plain brain of the first project |
| PPO trains on the CPU | Measured: faster than the GPU for this network (and the Stable-Baselines3 docs say the same) |
| The head to head is one race of the first project with both brains concatenated | The same world for both, literally: same physics step, same marshal, same timer |

### The web demo: no PyTorch in the browser

The [web demo](https://lucas-arce6.github.io/rl-vs-evolution-cars/) runs the same race as `duel.py`
in the browser with pygbag, which ships CPython 3.12 and Pygame compiled to WebAssembly. Training PPO
needs PyTorch, which doesn't run there, but racing doesn't: the evolved brain and PPO's driver
are 74 numbers each, and the critic is a small NumPy network. So the build packs only the
simulator, the modules the race uses and the two drivers. A test rebuilds that package and runs
it with PyTorch, Stable-Baselines3 and Gymnasium blocked, so an accidental import can't break
the page. Measured in Chromium: a physics step takes about 1 ms and drawing a frame 2 to 3 ms, so the
race runs in real time. The demo plays by itself: after each race it shows the result for 8 seconds
and moves to the other track.

Python only draws the track, on the same blue as the page, and tells the page what is going on. The
page around it (`web/page/`, in English and Spanish) writes the rest: the lap times, the gap, the
choice of track and car, and the lap stretched out from start to start with what PPO's critic
expects at each point. The grey line there is PPO's first lap with the car it knows, noted
beforehand (`web/laps.py`), so there is something to read while Python loads and something to compare
with when the car is faster. Point at the strip and the page shows where on the track that is.

## Run it

Python 3.13.

```bash
git clone https://github.com/Lucas-Arce6/rl-vs-evolution-cars.git
cd rl-vs-evolution-cars
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python duel.py --lang en        # the head to head (P: other track, V: rays)
python duel.py --headless       # both tracks without a window: lap by lap and the winner
python duel.py --set max_speed=360           # a faster car for both
python duel.py --chart critic.png --lang en  # the critic chart above
python train_ppo.py --lang en   # watch PPO learn (T: turbo)
python train_ppo.py --headless  # train without a window: about 3 minutes
python compare.py               # evolution vs PPO, 20 h of driving, 3 seeds (about 30 minutes)
python drive_reward.py          # drive it yourself and see the coins PPO would earn
python -m pytest -q             # the tests
python web/build.py --serve     # the web demo, on http://127.0.0.1:8000
```

Every setting of the car, the reward and PPO lives in a dataclass and can be changed from the
command line, for example `python train_ppo.py --set gamma=0.995 --set hidden_neurons=32`.

## Project structure

| File | What it does |
|---|---|
| `autos/` | The simulator and the genetic algorithm of neuroevolution-cars, copied unchanged |
| `rl/reward.py`, `rl/episodes.py` | The coins and how an attempt ends (crash, marshal, time) |
| `rl/env.py`, `rl/vec_env.py` | The car as a Gymnasium environment, and 64 cars in one vectorized environment for Stable-Baselines3 |
| `rl/training.py`, `rl/evaluation.py` | PPO training, the noise-free exam and the rule that picks the best |
| `rl/pilot.py`, `rl/critic.py`, `rl/storage.py` | The driver as a brain of the first project, its critic in NumPy, saving and loading |
| `rl/comparison.py`, `rl/evolution_run.py`, `rl/compare_report.py` | The comparison with the same budget, its table and chart |
| `rl/duel.py`, `rl/critic_chart.py` | The head to head (gap, lap times, verdict) and the critic chart |
| `rl/render_*.py`, `rl/theme.py`, `rl/recording.py` | Everything that draws, and the GIFs |
| `rl/lang.py` | The texts on screen, in English |
| `drive_reward.py`, `train_ppo.py`, `compare.py`, `duel.py` | The programs, one per stage |
| `web/` | The browser version (`main.py`), the reference lap (`laps.py`), the page around it (`page/`) and the build with pygbag (`build.py`) |
| `champions/` | The two finalists of the head to head, and generation 29 of the first project |
| `docs/` | Design document, the plan and a code tour of each stage (in Spanish) |
| `tests/` | The tests, with pytest |

## Stack

Python 3.13 · Stable-Baselines3 (PPO) · Gymnasium · PyTorch · NumPy · Pygame · Matplotlib ·
pytest · ruff · GitHub Actions · pygbag (WebAssembly) on GitHub Pages.

## How I built it

I built this with [Claude Code](https://claude.com/claude-code) as my pair programmer, the way
I'd run a project in a team: I set the question (can a reward teach the same car as well as
evolution did?) and the design, made the decisions (the fair budget, one rule to pick winners,
the head to head with the critic on screen), ran the experiments and read the results. Claude
Code wrote the code from that design, test first; an independent review agent checked every
stage, and each stage was merged as a reviewed pull request. The design document, the plans and
a tour of the code are in [`docs/`](docs/).

What I learned:

- Reinforcement learning splits the job in two: an actor that decides and a critic that only
  estimates what's coming. The critic never drives, but you can watch its guess along the lap.
- The reward is the specification. Paying for survival made a careful, slow driver.
- A fair comparison has to fix the budget before seeing the results, in a unit both methods
  spend (here, hours of driving), and needs more than one seed.
- PPO can get worse before it gets better. Keeping the best checkpoint, judged by a noise-free
  exam, is what protects you.
- For 74 numbers and a cheap simulator, evolution is hard to beat. Gradients pay off as the
  network grows, which is what my previous project,
  [digit-lens](https://github.com/Lucas-Arce6/digit-lens), measured.

## Author

Lucas Arce, from Argentina. [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [GitHub](https://github.com/Lucas-Arce6)

My other projects:

- [neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars): 200 cars learn to drive with a genetic algorithm, in plain NumPy
- [digit-lens](https://github.com/Lucas-Arce6/digit-lens): draw a digit and see what a convolutional network sees (PyTorch, FastAPI, SQL)
- [quixote-gpt](https://github.com/Lucas-Arce6/quixote-gpt): a small GPT written from scratch that learned to write from *Don Quixote*

## Resumen en español

**El mismo auto, aprendiendo de dos maneras.** El auto de
[neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars), con el mismo cerebro
de 74 números, aprende por premios con PPO (aprendizaje por refuerzo, Stable-Baselines3): cobra
una moneda por cada pedacito de pista nueva. Lo comparo con la evolución del primer proyecto con
el mismo presupuesto (20 horas de manejo cada uno, tres semillas) y después corren cara a cara.

**Qué salió.** La evolución da su primera vuelta con un décimo del manejo (0,15 h contra 1,42 h)
y nunca retrocede; PPO se desarma en el camino y se recupera solo. Con las 20 horas llegan casi
al mismo lugar: 5,11 contra 5,08 vueltas, y en el cara a cara (los elegidos de la semilla 0)
doblan por la misma trazada, a 2 px en promedio. Lo más lindo: el comentarista de PPO (el
crítico, que solo estima cuánto le queda por cobrar) baja en una curva del Parque, y con un auto
más rápido los dos chocan en esa curva; en el último medio segundo cae de 68 a 26 monedas. Es una
carrera, no una alarma probada, pero se ve qué es un crítico: una apuesta sobre el futuro que
sube y baja a lo largo de la vuelta.

**Probalo sin instalar nada:** en [la demo web](https://lucas-arce6.github.io/rl-vs-evolution-cars/)
corre el mismo código de Python en el navegador, en castellano o en inglés. Elegí el auto más rápido
y mirá, en la vuelta desenrollada de abajo, cómo cae lo que PPO espera cobrar antes de chocar.

**Cómo correrlo.** Los mismos comandos de [Run it](#run-it). Las ventanas, los comentarios del
código y los documentos de `docs/` (diseño, planes y un tour del código por etapa) están en
castellano.

**Cómo lo hice.** Con Claude Code como compañero de programación: yo definí la pregunta, el
diseño y las decisiones, corrí los experimentos y leí los resultados; Claude Code escribió el
código con tests, un agente revisor independiente revisó cada etapa y cada una entró como un
pull request revisado.

## License

[MIT](LICENSE). The bundled fonts, Barlow (`autos/fonts/`) by The Barlow Project Authors and
Archivo (`web/page/fonts/`) by The Archivo Project Authors, are under the
[SIL Open Font License 1.1](autos/fonts/OFL.txt).
