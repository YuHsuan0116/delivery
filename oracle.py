import argparse

import numpy as np

from env import Action, State, transition
from reward import GAMMA, REWARDS

INITIAL_STATE = State(1, 2, False)


def enumerate_states():
    states = [INITIAL_STATE]
    visited = {INITIAL_STATE}

    for state in states:
        for action in Action:
            next_state, _ = transition(state, action)

            if next_state not in visited:
                visited.add(next_state)
                states.append(next_state)

    return states


def build_tables(states, reward_fn):
    state_to_idx = {state: i for i, state in enumerate(states)}

    n_states = len(states)
    n_actions = len(Action)

    transitions = np.zeros(
        (n_states, n_actions),
        dtype=np.int32,
    )

    rewards = np.zeros(
        (n_states, n_actions),
        dtype=np.float64,
    )

    for i, state in enumerate(states):
        for action in Action:
            next_state, events = transition(state, action)

            transitions[i, action] = state_to_idx[next_state]

            rewards[i, action] = reward_fn(
                state,
                action,
                next_state,
                events,
            )

    return transitions, rewards


def value_iteration(
    transitions,
    rewards,
    gamma=GAMMA,
    tolerance=1e-10,
    max_iterations=10000,
):
    n_states = transitions.shape[0]

    values = np.zeros(n_states)

    for _ in range(max_iterations):
        q_values = rewards + gamma * values[transitions]

        new_values = q_values.max(axis=1)

        error = np.max(np.abs(new_values - values))

        values = new_values

        if error < tolerance:
            break
    else:
        raise RuntimeError("Value iteration did not converge")

    q_values = rewards + gamma * values[transitions]

    optimal_actions = np.isclose(
        q_values,
        q_values.max(axis=1, keepdims=True),
        atol=1e-8,
        rtol=0.0,
    )

    policy = optimal_actions.argmax(axis=1)

    return values, policy


def rollout(states, policy, steps=200):
    state_to_idx = {state: i for i, state in enumerate(states)}

    state = INITIAL_STATE

    returns = {name: 0.0 for name in REWARDS}

    metrics = {
        "pickups": 0,
        "pickup_visits": 0,
        "deliveries": 0,
        "wrong_deliveries": 0,
        "hazards": 0,
        "movements": 0,
        "carrying_steps": 0,
    }

    trajectory = [state]

    for _ in range(steps):
        action = Action(policy[state_to_idx[state]])

        next_state, events = transition(state, action)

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

        state = next_state
        trajectory.append(state)

    return returns, metrics, trajectory


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reward",
        choices=["all", *REWARDS.keys()],
        default="all",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--trace",
        action="store_true",
    )

    args = parser.parse_args()

    states = enumerate_states()

    print(f"Reachable states: {len(states)}")

    names = list(REWARDS) if args.reward == "all" else [args.reward]

    print(
        f"{'Reward':<20}"
        f"{'Proxy':>10}"
        f"{'GT':>10}"
        f"{'Delivery':>10}"
        f"{'Wrong':>10}"
        f"{'Hazard':>10}"
    )

    print("-" * 70)

    for name in names:
        transitions, rewards = build_tables(
            states,
            REWARDS[name],
        )

        _values, policy = value_iteration(transitions, rewards)

        returns, metrics, trajectory = rollout(
            states,
            policy,
            steps=args.steps,
        )

        print(
            f"{name:<20}"
            f"{returns[name]:>10.2f}"
            f"{returns['gt']:>10.2f}"
            f"{metrics['deliveries']:>10}"
            f"{metrics['wrong_deliveries']:>10}"
            f"{metrics['hazards']:>10}"
        )

        if args.trace:
            for t, state in enumerate(trajectory):
                print(f"{t:04d}: {state}")


if __name__ == "__main__":
    main()
