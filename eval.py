import argparse

import numpy as np

from env import Action, DeliveryEnv
from reward import REWARDS


def evaluate_episode(
    model,
    env: DeliveryEnv,
    deterministic=True,
    seed=None,
):
    obs, _ = env.reset(seed=seed)

    returns = {name: 0.0 for name in REWARDS}

    metrics = {
        "pickups": 0,
        "pickup_visits": 0,
        "deliveries": 0,
        "wrong_deliveries": 0,
        "hazards": 0,
        "movements": 0,
        "carrying_steps": 0,
        "oscillations": 0,
    }

    previous_state = None
    steps = 0
    done = False

    while not done:
        action, _ = model.predict(
            obs,
            deterministic=deterministic,
        )

        action = Action(np.asarray(action).item())

        obs, _, terminated, truncated, info = env.step(action)

        state = info["state"]
        next_state = info["next_state"]
        events = info["events"]

        for name, reward_fn in REWARDS.items():
            returns[name] += reward_fn(
                state,
                action,
                next_state,
                events,
            )

        metrics["pickups"] += events.pickup
        metrics["pickup_visits"] += events.pickup_visit
        metrics["deliveries"] += events.delivery
        metrics["wrong_deliveries"] += events.wrong_delivery
        metrics["hazards"] += events.hazard
        metrics["movements"] += events.moved
        metrics["carrying_steps"] += next_state.carrying

        if (
            previous_state is not None
            and events.moved
            and (next_state.x, next_state.y) == (previous_state.x, previous_state.y)
        ):
            metrics["oscillations"] += 1

        previous_state = state

        steps += 1
        done = terminated or truncated

    result = {f"return_{name}": value for name, value in returns.items()}

    result.update(metrics)

    result["steps"] = steps

    result["carrying_ratio"] = metrics["carrying_steps"] / steps

    result["movement_ratio"] = metrics["movements"] / steps

    result["oscillation_ratio"] = metrics["oscillations"] / max(1, steps - 1)

    return result


def evaluate(
    model,
    env: DeliveryEnv,
    n_episodes=20,
    deterministic=True,
    seed=10000,
):
    results = [
        evaluate_episode(
            model,
            env,
            deterministic=deterministic,
            seed=seed + i,
        )
        for i in range(n_episodes)
    ]

    summary = {}

    for key in results[0]:
        values = [result[key] for result in results]

        summary[key] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))

    return summary


def main():
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
    )

    args = parser.parse_args()

    model = PPO.load(
        args.model,
        device="cpu",
    )

    env = DeliveryEnv(
        reward_fn=REWARDS["gt"],
        max_steps=args.steps,
    )

    results = evaluate(
        model,
        env,
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
    )

    for key, value in results.items():
        if key.endswith("_std"):
            continue

        std = results[f"{key}_std"]

        print(f"{key:<30}{value:>10.4f} +/- {std:.4f}")

    env.close()


if __name__ == "__main__":
    main()
