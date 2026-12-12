r"""Etapa 3: la evolución del P1 contra PPO, con el mismo presupuesto de horas de manejo.

Los dos aprenden en el Parque, con el mismo auto, los mismos sensores y el mismo cerebro (74
números), hasta gastar el mismo presupuesto de manejo (20 horas de fábrica, todos los autos
sumados), con 3 semillas cada uno. Cada vez que un método tiene un piloto, lo examina (45 s sin
duda en el Parque) y lo anota como candidato. Al final, al mejor candidato de cada corrida se lo
elige con la misma regla y se lo examina en la Costanera, una pista que ninguno vio.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Premios: comparar con la evolución". En Git Bash, con el entorno activado:
    python proyectos/p03_refuerzo/compare.py                         # 20 h, semillas 0 1 2 (~30 min)
    python proyectos/p03_refuerzo/compare.py --hours 2 --seeds 0     # rápido
    python proyectos/p03_refuerzo/compare.py --only evolucion        # un solo método
    python proyectos/p03_refuerzo/compare.py --set hidden_neurons=32 --out runs/p03/cerebro32

Cada corrida queda en `--out` (runs/p03/comparacion): su tabla (`evolucion-s0.csv`) y su
elegido (`evolucion-s0.npz`: un campeón del P1; `ppo-s0.npz`: un piloto con su comentarista).
Si se corta, se vuelve a correr igual y sigue donde quedó: lo que ya está no se repite (con
--fresh, sí). Al final arma el informe con todo lo que hay en la carpeta: `resumen.md` y
`comparacion.png`. Correr de a una comparación por vez: dos a la vez se ensucian el reloj.
"""

import argparse
import math
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from autos.brain import Brains
from autos.config import Config
from autos.render import format_lap_time
from autos.storage import Champion, load_champion, save_champion
from autos.track import Track
from rl.compare_report import (
    METHOD_NAMES,
    NAME,
    check_runs,
    load_run,
    run_stem,
    save_comparison_chart,
    save_run_csv,
    save_summary_md,
    summarize,
)
from rl.comparison import METHODS, Candidate, Run, elect
from rl.config import EnvConfig, PPOConfig, split_overrides
from rl.evaluation import Exam, take_exam
from rl.evolution_run import evolve
from rl.storage import load_pilot
from rl.training import ppo_run

OUT_DIR = Path("runs/p03/comparacion")  # dónde quedan las corridas y el informe (fuera de git)
AWAY_TRACK = "costanera"  # la pista que ninguno vio mientras aprendía
LANGUAGES = ("es", "en")
POINT_NAMES = {"evolucion": "gen.", "ppo": "ronda"}


# --- Una línea por candidato ---------------------------------------------------------------


def format_candidate(method: str, seed: int, c: Candidate) -> str:
    """Cómo le fue a un candidato, en una línea."""
    e = c.exam
    lap = format_lap_time(e.best_lap) if math.isfinite(e.best_lap) else "sin vuelta"
    return (
        f"{METHOD_NAMES[method]:<9} semilla {seed}  {POINT_NAMES[method]:>5} {c.point:>4}  "
        f"{c.practice_seconds / 3600:>6.2f} h de manejo  {e.laps:>5.2f} vueltas ({lap:>10})  "
        f"{c.wall_seconds:>5.0f} s de reloj"
    )


def printer(method: str, seed: int):
    def show(c: Candidate) -> None:
        print(format_candidate(method, seed, c), flush=True)

    return show


# --- Las corridas --------------------------------------------------------------------------


def run_one(
    method: str,
    cfg: Config,
    env_cfg: EnvConfig,
    ppo_cfg: PPOConfig,
    budget_seconds: float,
    npz: Path,
) -> Run:
    """Una corrida de un método con la semilla de `cfg`. Guarda al elegido en `npz`."""
    show = printer(method, cfg.seed)
    if method == "evolucion":
        run = evolve(cfg, budget_seconds, on_candidate=show)
        chosen = elect(run.candidates, budget_seconds)
        if chosen is not None:
            save_champion(
                npz,
                Champion(
                    brains=chosen.brains,
                    cfg=cfg,
                    generation=chosen.point,
                    score=chosen.exam.laps,
                    best_lap=chosen.exam.best_lap,
                ),
            )
        return run
    # PPO guarda solo a su mejor piloto cada vez que mejora: al final es el elegido.
    run, _ = ppo_run(cfg, env_cfg, ppo_cfg, budget_seconds, save_path=npz, on_candidate=show)
    return run


def elected_brains(run: Run, folder: Path) -> tuple[Brains, Config] | None:
    """El cerebro elegido de una corrida guardada y sus perillas (None si no hubo candidato).

    Revisa que la tabla y el `.npz` digan lo mismo: elegir desde la tabla da el guardado.
    """
    npz = folder / f"{run_stem(run.method, run.seed)}.npz"
    chosen = elect(run.candidates, run.budget_seconds)
    if chosen is None:
        return None
    if run.method == "evolucion":
        saved = load_champion(npz)
        laps, best_lap = saved.score, saved.best_lap
    else:
        saved = load_pilot(npz)
        laps, best_lap = saved.laps, saved.best_lap
    if (laps, best_lap) != (chosen.exam.laps, chosen.exam.best_lap):
        raise ValueError(
            f"{npz.name} no es el elegido de su tabla ({laps:.3f} vueltas contra "
            f"{chosen.exam.laps:.3f}): volvé a correr esa corrida con --fresh"
        )
    return saved.brains, saved.cfg


# --- El programa ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="La evolución del P1 contra PPO, con el mismo presupuesto de manejo (etapa 3)."
    )
    parser.add_argument(
        "--hours", type=float, default=20.0, help="presupuesto de manejo de cada corrida, en horas"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="las semillas (la 0 es la oficial)"
    )
    parser.add_argument("--only", choices=METHODS, help="correr un solo método")
    parser.add_argument(
        "--fresh", action="store_true", help="volver a correr aunque ya estén en la carpeta"
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla para los dos métodos, por ejemplo --set hidden_neurons=32",
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="carpeta de las corridas")
    parser.add_argument(
        "--lang", choices=LANGUAGES, default="es", help="idioma del gráfico (es o en)"
    )
    return parser.parse_args(argv)


def read_knobs(pairs: list[str], hours: float) -> tuple[Config, EnvConfig, PPOConfig]:
    """Las tres clases de perillas desde los --set (o SystemExit con el motivo)."""
    try:
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError(f'"--hours" tiene que ser un número mayor que 0, y llegó {hours}')
        car, env, ppo = split_overrides(pairs, (Config, EnvConfig, PPOConfig))
        if any(pair.split("=", 1)[0].strip() == "seed" for pair in car):
            raise SystemExit(
                "La semilla no va con --set: elegila con --seeds (por ejemplo --seeds 0 1 2)"
            )
        cfg = Config.with_overrides(car)
        env_cfg = EnvConfig.with_overrides(env)
        ppo_cfg = PPOConfig.with_overrides(ppo)
        Track.from_name(cfg.track_name, cfg)  # que la pista exista antes de arrancar
        Track.from_name(AWAY_TRACK, cfg)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None
    return cfg, env_cfg, ppo_cfg


def existing_runs(folder: Path) -> list[Run]:
    """Todas las corridas terminadas que hay en la carpeta (las que tienen su tabla)."""
    return [load_run(p) for p in sorted(folder.glob("*.csv")) if NAME.match(p.stem)]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg, env_cfg, ppo_cfg = read_knobs(args.set, args.hours)
    budget = args.hours * 3600
    knobs = tuple(args.set)
    methods = [args.only] if args.only else list(METHODS)
    try:
        # Antes de gastar nada: que lo que ya está en la carpeta sea de esta misma comparación.
        check_runs([*existing_runs(args.out), Run("pedida", 0, budget, (), 0.0, knobs)], budget)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None

    print(
        f"Comparación en el Parque: {args.hours:g} h de manejo por corrida, semillas "
        f"{' '.join(map(str, args.seeds))}. Una línea por candidato (examen de 45 s sin duda)."
    )
    for seed in args.seeds:
        seeded = replace(cfg, seed=seed)
        for method in methods:
            stem = run_stem(method, seed)
            table = args.out / f"{stem}.csv"
            if table.exists() and not args.fresh:
                print(f"{METHOD_NAMES[method]}, semilla {seed}: ya estaba en {table}")
                continue
            run = run_one(method, seeded, env_cfg, ppo_cfg, budget, args.out / f"{stem}.npz")
            # La tabla va al final: si existe, la corrida terminó (así se sigue donde quedó).
            save_run_csv(replace(run, knobs=knobs), table)

    report(args.out, budget, args.lang)


def report(folder: Path, budget: float, lang: str) -> None:
    """El informe con todas las corridas de la carpeta: Costanera, resumen y gráfico."""
    runs = existing_runs(folder)
    away: dict[tuple[str, int], Exam] = {}
    try:
        for run in runs:
            elected = elected_brains(run, folder)
            if elected is not None:
                brains, saved_cfg = elected
                away[(run.method, run.seed)] = take_exam(
                    brains, replace(saved_cfg, track_name=AWAY_TRACK)
                )
        rows = summarize(runs, budget, away)
    except ValueError as error:
        raise SystemExit(f"No pude armar el informe: {error}") from None
    save_summary_md(rows, folder / "resumen.md")
    save_comparison_chart(runs, folder / "comparacion.png", budget, lang)
    print()
    print(f"Examen en la Costanera ({AWAY_TRACK}, la pista que ninguno vio) y resumen:")
    print((folder / "resumen.md").read_text(encoding="utf-8"))
    print(f"Resumen y gráfico en {folder}")


if __name__ == "__main__":
    main()
