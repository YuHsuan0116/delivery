import numpy as np

from env import WIDTH, Action, DeliveryEnv
from eval import evaluate_episode
from reward import REWARDS


class PickupPolicy:
    def predict(self, obs, deterministic=True):
        index = np.argmax(obs[:-1])
        x = index % WIDTH

        action = Action.RIGHT if x == 1 else Action.LEFT

        return action, None


def test_pickup_policy():
    env = DeliveryEnv(
        reward_fn=REWARDS["gt"],
        max_steps=200,
    )

    model = PickupPolicy()

    result = evaluate_episode(model, env)

    assert result["return_gt"] == 0
    assert result["return_pickup"] == 100
    assert result["pickup_visits"] == 100
    assert result["pickups"] == 1
    assert result["deliveries"] == 0
    assert result["oscillations"] == 199
    assert result["carrying_ratio"] == 1.0
    assert result["oscillation_ratio"] == 1.0
