"""Tests de compare.py: qué deja guardado, que sigue donde quedó y cómo avisa los errores.

Corridas de juguete (unos segundos de manejo): prueban las piezas, no quién gana.
"""

from pathlib import Path

import pytest

import compare
from autos.storage import load_champion
from rl.storage import load_pilot

OUT = Path("runs/p03/comparacion")
TOY = [
    "n_cars=20",
    "elite=2",
    "workers=1",
    "race_seconds=1",
    "n_envs=4",
    "n_steps=32",
    "batch_size=64",
    "exam_every=128",
]


def toy_args(*extra: str) -> list[str]:
    args = ["--hours", "0.005", "--seeds", "0", *extra]
    for pair in TOY:
        args += ["--set", pair]
    return args


def test_compare_writes_everything(capsys):
    compare.main(toy_args())
    for name in ("evolucion-s0.csv", "evolucion-s0.npz", "ppo-s0.csv", "ppo-s0.npz"):
        assert (OUT / name).stat().st_size > 0, name
    assert load_champion(OUT / "evolucion-s0.npz").cfg.race_seconds == 1
    assert load_pilot(OUT / "ppo-s0.npz").ppo_cfg.n_envs == 4
    summary = (OUT / "resumen.md").read_text(encoding="utf-8")
    assert "| evolución | 0 |" in summary and "| PPO | 0 |" in summary
    assert (OUT / "comparacion.png").stat().st_size > 0
    out = capsys.readouterr().out
    assert "evolución" in out and "PPO" in out and "Costanera" in out


def boom(*args, **kwargs):
    raise AssertionError("no tenía que volver a correr")


def test_compare_resumes(monkeypatch):
    compare.main(toy_args("--only", "evolucion"))
    assert not (OUT / "ppo-s0.csv").exists()
    monkeypatch.setattr(compare, "evolve", boom)  # la evolución ya está: no se vuelve a correr
    compare.main(toy_args("--only", "ppo"))
    monkeypatch.setattr(compare, "ppo_run", boom)
    compare.main(toy_args())  # las dos están: solo arma el informe
    summary = (OUT / "resumen.md").read_text(encoding="utf-8")
    assert "| evolución | 0 |" in summary and "| PPO | 0 |" in summary


def test_bad_knob_exits_clearly():
    with pytest.raises(SystemExit, match="No pude arrancar"):
        compare.main(["--set", "nope=1"])
    with pytest.raises(SystemExit, match="--seeds"):
        compare.main(["--set", "seed=3"])
    with pytest.raises(SystemExit, match="No pude arrancar"):
        compare.main(["--hours", "0"])


def test_other_budget_in_the_folder_exits_clearly():
    compare.main(toy_args("--only", "evolucion"))
    with pytest.raises(SystemExit, match="presupuesto"):
        compare.main(["--hours", "0.006", *toy_args()[4:]])
