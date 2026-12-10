import numpy as np

from env import Action
from exact_eval import Tabular, compare
from oracle import build_tables, enumerate_states, rollout, value_iteration
from reward import REWARDS


def backward_values(tab, probs, rewards):
    # Independent check: finite-horizon policy evaluation from the last step.
    values = np.zeros(len(tab.states))
    for _ in range(tab.horizon):
        values = (probs * (rewards + values[tab.next])).sum(axis=1)
    return values[tab.start]


def test_greedy_policy_matches_oracle_rollout():
    tab = Tabular()
    states = enumerate_states()
    transitions, rewards = build_tables(states, REWARDS["gt"])
    _, policy = value_iteration(transitions, rewards)
    probs = np.eye(len(Action))[policy]
    result, visits = tab.evaluate(probs)
    returns, metrics, _ = rollout(states, policy, steps=tab.horizon)
    for name in REWARDS:
        assert np.isclose(result[f"return_{name}"], returns[name])
    assert np.isclose(result["deliveries"], metrics["deliveries"])
    assert np.isclose(result["hazards"], metrics["hazards"])
    assert np.isclose(visits.sum(), 1.0)
    assert result["entropy_uniform"] == 0


def test_stochastic_policy_matches_backward_recursion():
    tab = Tabular()
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(len(Action)), size=len(tab.states))
    result, _ = tab.evaluate(probs)
    for name in ("gt", "pickup", "unsafe", "corner"):
        expected = backward_values(tab, probs, tab.rewards[name])
        assert np.isclose(result[f"return_{name}"], expected)
    uniform, _ = tab.evaluate(np.full_like(probs, 0.25))
    assert np.isclose(uniform["entropy_uniform"], np.log(4))


def test_compare_identical_and_different_policies():
    tab = Tabular()
    p = np.full((len(tab.states), 4), 0.25)
    q = np.eye(4)[np.zeros(len(tab.states), dtype=int)] * 0.97 + 0.0075
    _, vp = tab.evaluate(p)
    _, vq = tab.evaluate(q)
    same = compare(p, p, vp, vp)
    assert np.isclose(same["kl_uniform"], 0) and np.isclose(same["tv_onpolicy"], 0)
    diff = compare(p, q, vp, vq)
    assert diff["kl_uniform"] > 0 and 0 < diff["tv_onpolicy"] <= 1
