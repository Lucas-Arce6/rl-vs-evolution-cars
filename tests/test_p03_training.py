"""Tests de PPO: el piloto y el comentarista exportados, el examen y la libreta de cada ronda.

Entrenamientos de juguete (4 autos, 256 pasos): prueban las piezas, no que aprenda a manejar.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from autos.config import Config
from autos.storage import ARRAYS, load_champion
from rl.comparison import elect
from rl.config import EnvConfig, PPOConfig
from rl.evaluation import take_exam
from rl.pilot import raw_outputs
from rl.storage import load_pilot
from rl.training import (
    Coach,
    build_model,
    cars_env,
    doubt,
    export_critic,
    export_pilot,
    ppo_run,
    train,
)

CHAMPION = Path(__file__).resolve().parents[1] / "champions" / "parque-gen29.npz"
TOY_CFG = Config(race_seconds=0.5)  # intentos cortos: en 64 pasos termina alguno
TOY_PPO = PPOConfig(n_envs=4, n_steps=32, batch_size=64, total_steps=256, exam_every=128)


def toy_train(cfg=TOY_CFG, env_cfg=None, tmp: Path | None = None):
    save = tmp / "piloto.npz" if tmp else None
    zip_path = tmp / "piloto.zip" if tmp else None
    return train(cfg, env_cfg or EnvConfig(), TOY_PPO, save, zip_path)


def some_observations(n: int = 32) -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.uniform(0, 1, (n, TOY_CFG.n_rays + 1)).astype(np.float32)


def test_exported_pilot_drives_like_the_policy_mean():
    model = build_model(TOY_CFG, EnvConfig(), TOY_PPO)
    model.learn(128)  # que los pesos ya no sean los del principio
    obs = some_observations()
    with torch.no_grad():
        mean = model.policy.get_distribution(torch.as_tensor(obs)).distribution.mean.numpy()
    brains = export_pilot(model)
    assert brains.hidden_w.shape == (1, TOY_CFG.hidden_neurons, TOY_CFG.n_rays + 1)
    assert brains.hidden_w.dtype == np.float64
    # Un cerebro por auto: se repite el piloto para cada observación.
    many = brains.select(np.zeros(len(obs), dtype=int))
    assert np.allclose(raw_outputs(many, obs.astype(float)), mean, atol=1e-5)


def test_exported_critic_matches_sb3():
    model = build_model(TOY_CFG, EnvConfig(), TOY_PPO)
    obs = some_observations()
    with torch.no_grad():
        expected = model.policy.predict_values(torch.as_tensor(obs)).numpy()[:, 0]
    critic = export_critic(model)
    assert [w.shape for w in critic.weights] == [(64, 6), (64, 64), (1, 64)]
    assert np.allclose(critic.value(obs), expected, atol=1e-5)


def test_doubt_starts_at_one():
    model = build_model(TOY_CFG, EnvConfig(), TOY_PPO)
    assert np.allclose(doubt(model), [1.0, 1.0])  # log_std_init = 0: ruido de tamaño 1


def test_model_uses_the_planilla_with_monitor():
    model = build_model(TOY_CFG, EnvConfig(), TOY_PPO)
    assert cars_env(model).num_envs == 4
    assert type(model.get_env()).__name__ == "VecMonitor"


def test_coach_counts_attempts():
    coach = toy_train()
    assert [r.number for r in coach.rounds] == [1, 2]
    last = coach.rounds[-1]
    assert last.steps == 256
    assert last.attempts >= 8  # intentos de 0,5 s: cada auto termina 2 en 64 pasos
    assert last.driving_seconds > 0
    assert np.isfinite(last.mean_coins) and np.isfinite(last.mean_laps)
    assert len(coach.model.ep_info_buffer) > 0  # VecMonitor: SB3 también ve los intentos
    assert all(r.exam is not None for r in coach.rounds)  # exam_every = una ronda


def test_final_exam_goes_apart():
    # El examen de cada ronda es de antes de estudiar; el final, del piloto que quedó.
    coach = toy_train()
    assert coach.rounds[-1].exam is not None  # no lo pisa el final
    assert coach.final is not None and coach.final.exam is not None
    assert coach.final.number == 2 and coach.final.steps == 256


def test_round_laps_are_not_coins():
    # Con el premio bueno, las monedas son las vueltas contadas en muestras (360 por vuelta).
    # Con el mal puesto, las monedas cuentan tics en pista y las vueltas se miden aparte.
    good = toy_train().rounds[-1]
    assert good.mean_coins == pytest.approx(good.mean_laps * 360)
    bad = toy_train(env_cfg=EnvConfig(reward="survival")).rounds[-1]
    assert bad.mean_coins == pytest.approx(30.0)  # 0,5 s a 60 tics por segundo
    assert bad.mean_laps * 360 < 10


def test_same_seed_same_pilot():
    first = export_pilot(toy_train().model)
    again = export_pilot(toy_train().model)
    other = export_pilot(toy_train(cfg=Config(race_seconds=0.5, seed=1)).model)
    assert np.array_equal(first.output_w, again.output_w)
    assert not np.array_equal(first.output_w, other.output_w)


def test_train_saves_pilot_and_zip(tmp_path):
    coach = toy_train(tmp=tmp_path)
    assert (tmp_path / "piloto.zip").exists()
    pilot = load_pilot(tmp_path / "piloto.npz")
    assert pilot.ppo_cfg == TOY_PPO and pilot.cfg == TOY_CFG
    assert pilot.laps == coach.best.laps and pilot.steps > 0
    assert load_champion(tmp_path / "piloto.npz").score == pilot.laps


def test_exam_matches_p01_race():
    # El campeón de la generación 29 del P1, como en el tour de la etapa 1: 1.889 muestras.
    champion = load_champion(CHAMPION)
    exam = take_exam(champion.brains, champion.cfg)
    assert exam.laps == pytest.approx(1889 / 360)
    assert exam.ending == "time" and exam.seconds == pytest.approx(45.0)
    assert exam.best_lap == pytest.approx(champion.best_lap)


# --- Con presupuesto de manejo (etapa 3) ---------------------------------------------------

BUDGET = 40.0  # segundos de manejo: unas 5 rondas del juguete (4 autos × 32 pasos por ronda)


def budget_train(budget=BUDGET):
    return train(TOY_CFG, EnvConfig(), TOY_PPO, budget_seconds=budget)


def same_brains(a, b) -> bool:
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ARRAYS)


def test_ppo_fits_budget_with_final_exam():
    coach = budget_train()
    assert coach.practice_seconds <= BUDGET
    assert coach.practice_seconds > BUDGET - 2 * TOY_CFG.race_seconds - 1  # gasta casi todo
    last = coach.candidates[-1]
    assert last.exam == coach.final.exam  # el último candidato es el examen final
    assert last.practice_seconds == coach.practice_seconds
    hours = [c.practice_seconds for c in coach.candidates]
    assert hours == sorted(hours) and len(coach.candidates) == len(coach.rounds) + 1


def test_exam_seconds_count():
    coach = budget_train()
    exams = [c.exam.seconds for c in coach.candidates]
    assert coach.exam_seconds == pytest.approx(sum(exams))
    assert coach.practice_seconds == coach.driving_seconds + coach.exam_seconds


def test_coach_best_is_elected():
    coach = budget_train()
    elected = elect(coach.candidates, BUDGET)
    assert same_brains(coach.best.brains, elected.brains)
    assert coach.best.laps == elected.exam.laps


def test_budget_too_small_is_rejected():
    with pytest.raises(ValueError, match="presupuesto"):
        budget_train(budget=0.5)


def test_without_budget_nothing_changes():
    # Sin presupuesto, train es lo de la etapa 2: aprender total_steps con la libreta.
    reference = build_model(TOY_CFG, EnvConfig(), TOY_PPO)
    reference.learn(TOY_PPO.total_steps, callback=Coach(TOY_CFG, EnvConfig(), TOY_PPO))
    assert same_brains(export_pilot(toy_train().model), export_pilot(reference))


def test_ppo_run():
    run, pilot = ppo_run(TOY_CFG, EnvConfig(), TOY_PPO, BUDGET)
    assert run.method == "ppo" and run.seed == TOY_CFG.seed and run.budget_seconds == BUDGET
    assert all(c.practice_seconds <= BUDGET for c in run.candidates)
    assert run.wall_seconds == run.candidates[-1].wall_seconds
    assert same_brains(pilot.brains, elect(run.candidates, BUDGET).brains)
