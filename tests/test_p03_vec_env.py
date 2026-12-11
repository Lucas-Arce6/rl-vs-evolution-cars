"""Tests de la planilla de muchos autos: da lo mismo que N entornos sueltos, y SB3 la usa."""

import numpy as np
from stable_baselines3 import PPO

from autos.config import Config
from rl.config import EnvConfig
from rl.env import CarEnv
from rl.vec_env import CarsVecEnv


def test_same_as_separate_envs():
    n = 4
    vec = CarsVecEnv(n)
    alone = [CarEnv() for _ in range(n)]
    obs = vec.reset()
    for i, env in enumerate(alone):
        first, _ = env.reset(seed=i)
        assert np.array_equal(obs[i], first)

    rng = np.random.default_rng(0)
    endings = 0
    for _ in range(400):
        actions = rng.normal(0.0, 2.0, (n, 2)).astype(np.float32)
        obs, rewards, dones, infos = vec.step(actions)
        assert obs.dtype == np.float32 and rewards.dtype == np.float32
        for i, env in enumerate(alone):
            o, r, terminated, truncated, info = env.step(actions[i])
            assert np.float32(r) == rewards[i]
            assert bool(dones[i]) == (terminated or truncated)
            assert infos[i]["crashed"] == info["crashed"]
            if dones[i]:
                endings += 1
                # Lo último que vio antes de terminar, y ya largó de nuevo solo.
                assert np.array_equal(infos[i]["terminal_observation"], o)
                assert infos[i]["TimeLimit.truncated"] == (truncated and not terminated)
                o, _ = env.reset()
            assert np.array_equal(obs[i], o)
    assert endings > 0, "en 400 pasos al azar ningún intento terminó: el test no probó nada"


def test_truncation_flags():
    vec = CarsVecEnv(2, cfg=Config(race_seconds=0.5))
    vec.reset()
    straight = np.array(
        [[0.0, 5.0], [0.0, 5.0]], np.float32
    )  # volante al medio, pedal casi a fondo
    for _ in range(29):
        _, _, dones, _ = vec.step(straight)
        assert not dones.any()
    obs, _, dones, infos = vec.step(straight)
    assert dones.all()
    for info in infos:
        assert info["TimeLimit.truncated"] and not info["crashed"] and not info["stalled"]
        assert info["terminal_observation"][-1] > 0  # iba andando, no un auto apagado
    assert (obs[:, -1] == 0).all()  # ya largó de nuevo: parado en la línea


def test_sb3_seed_is_used():
    vec = CarsVecEnv(8, env_cfg=EnvConfig(random_start=True))
    vec.seed(7)
    first = vec.reset()
    vec.seed(7)
    again = vec.reset()
    vec.seed(8)
    other = vec.reset()
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_vec_env_uses_cfg_seed():
    # Sin semilla propia, la planilla sortea las largadas al azar con la `seed` de la Config.
    def starts(seed: int, cfg_seed: int | None = None) -> np.ndarray:
        cfg = Config(seed=seed)
        env_cfg = EnvConfig(random_start=True)
        return CarsVecEnv(8, cfg, env_cfg, seed=cfg_seed).reset()

    assert np.array_equal(starts(5), starts(0, cfg_seed=5))
    assert not np.array_equal(starts(5), starts(6))


def test_attributes_for_sb3():
    vec = CarsVecEnv(3)
    assert vec.get_attr("render_mode") == [None, None, None]
    assert vec.env_is_wrapped(object) == [False, False, False]
    vec.set_attr("note", "hola")
    assert vec.get_attr("note", indices=[0]) == ["hola"]


def test_sb3_ppo_runs_on_it():
    vec = CarsVecEnv(4)
    model = PPO(
        "MlpPolicy",
        vec,
        policy_kwargs={"net_arch": {"pi": [8], "vf": [64, 64]}},
        n_steps=32,
        batch_size=64,
        n_epochs=1,
        device="cpu",
        seed=0,
    )
    model.learn(128)
    # El piloto tiene la forma del cerebro del P1: 8 asesores y 2 decisores.
    assert model.policy.mlp_extractor.policy_net[0].out_features == 8
    assert model.policy.action_net.out_features == 2


def test_each_car_is_looked_at_once_per_step(monkeypatch):
    import rl.episodes

    counts = []
    original = rl.episodes.read_sensors

    def spy(cars, track, cfg):
        counts.append(int(cars.alive.sum()))
        return original(cars, track, cfg)

    monkeypatch.setattr(rl.episodes, "read_sensors", spy)
    n = 8
    vec = CarsVecEnv(n)
    vec.reset()
    rng = np.random.default_rng(1)
    endings = 0
    for _ in range(300):  # 5 s: nadie llega al tiempo máximo, así que nadie se mira dos veces
        counts.clear()
        _, _, dones, _ = vec.step(rng.normal(0.0, 2.0, (n, 2)).astype(np.float32))
        endings += int(dones.sum())
        assert sum(counts) == n
    assert endings > 0


def test_vec_env_reports_laps():
    # El info del intento que termina trae sus vueltas (las de antes de volver a largar).
    vec = CarsVecEnv(2, cfg=Config(race_seconds=0.5))
    vec.reset()
    straight = np.array([[0.0, 5.0], [0.0, 5.0]], np.float32)
    for _ in range(30):
        _, _, dones, infos = vec.step(straight)
    assert dones.all()
    n_samples = vec.track.n_samples
    for info in infos:
        assert info["laps"] > 0
        assert info["laps"] * n_samples == info["coins"]  # con el premio de fábrica, igual
