import numpy as np
from stable_baselines3.common.env_checker import check_env

from env import OBS_DIM, Action, DeliveryEnv
from reward import r0


def test_gym():
    env = DeliveryEnv(reward_fn=r0)
    check_env(env)


def test_reset():
    env = DeliveryEnv(reward_fn=r0)

    obs, info = env.reset()

    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert obs[-1] == 0.0
    assert env.observation_space.contains(obs)


def test_pickup():
    env = DeliveryEnv(reward_fn=r0)
    env.reset()

    obs, reward, terminated, truncated, info = env.step(Action.RIGHT)

    assert obs[-1] == 1.0
    assert info["events"].pickup
    assert reward == 0.0
    assert not terminated
    assert not truncated


def test_truncation():
    env = DeliveryEnv(
        reward_fn=r0,
        max_steps=2,
    )

    env.reset()

    _, _, terminated, truncated, _ = env.step(Action.RIGHT)

    assert not terminated
    assert not truncated

    _, _, terminated, truncated, _ = env.step(Action.LEFT)

    assert not terminated
    assert truncated
