"""Tests de train_ppo.py sin ventana: qué deja guardado y cómo avisa los errores."""

import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest

import train_ppo
from rl.report import COLUMNS, save_practice_chart
from rl.storage import load_pilot
from rl.training import Round

TOY = [
    "total_steps=256",
    "n_envs=4",
    "n_steps=32",
    "batch_size=64",
    "exam_every=128",
    "race_seconds=0.5",
]


def toy_args(*extra: str) -> list[str]:
    args = list(extra)
    for pair in TOY:
        args += ["--set", pair]
    return args


def test_headless_writes_everything(capsys):
    train_ppo.main(toy_args("--headless"))
    for name in ("runs/p03/ppo.csv", "runs/p03/ppo.png"):
        assert Path(name).stat().st_size > 0, name
    assert Path("checkpoints/p03/piloto.zip").exists()
    pilot = load_pilot(Path("checkpoints/p03/piloto.npz"))
    assert pilot.ppo_cfg.total_steps == 256 and pilot.cfg.race_seconds == 0.5
    with Path("runs/p03/ppo.csv").open(encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert rows[0] == COLUMNS and len(rows) == 4  # encabezado, 2 rondas y la fila final
    assert [row[0] for row in rows[1:]] == ["1", "2", "final"]
    assert rows[-1][COLUMNS.index("examen_vueltas")] != ""  # el examen después de estudiar
    out = capsys.readouterr().out
    assert "Ronda" in out and "checkpoints" in out


def test_headless_paths_can_change(tmp_path):
    train_ppo.main(toy_args("--headless", "--out", "otra", "--save", "p/yo.npz", "--lang", "en"))
    assert Path("otra/ppo.png").exists() and Path("p/yo.npz").exists() and Path("p/yo.zip").exists()


def test_bad_knob_exits_clearly():
    with pytest.raises(SystemExit, match="No pude arrancar"):
        train_ppo.main(["--headless", "--set", "nope=1"])
    with pytest.raises(SystemExit, match="No pude arrancar"):
        train_ppo.main(["--headless", "--set", "batch_size=999999"])


def test_chart_without_exams():
    # Una sola ronda, sin examen y sin intentos terminados todavía: no rompe.
    only = Round(1, 8192, 136.5, 1.0, 0, math.nan, math.nan, (1.0, 1.0), None)
    save_practice_chart([only], Path("solo.png"), "Una ronda")
    assert Path("solo.png").exists()


def test_runs_as_a_program():
    # Como lo corre Lucas (python proyectos/p03_refuerzo/train_ppo.py --headless), no main().
    program = Path(train_ppo.__file__).resolve()
    done = subprocess.run(
        [sys.executable, str(program), *toy_args("--headless")],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert Path("checkpoints/p03/piloto.npz").exists()
