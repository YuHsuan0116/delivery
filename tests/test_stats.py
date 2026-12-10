import numpy as np
import pandas as pd

from stats import (
    binomial_p,
    difficulty_tables,
    detour_tests,
    fisher_exact,
    history_table,
    holm,
    sign_flip_p,
    stratified_trend_p,
)


def test_sign_flip_exact_and_monte_carlo():
    rng = np.random.default_rng(0)
    # All five values positive: only the two all-same-sign flips are as extreme.
    assert np.isclose(sign_flip_p([1, 2, 3, 4, 5], rng), 2 / 32)
    assert sign_flip_p(np.full(30, 1.0) + rng.normal(0, 0.1, 30), rng) < 0.001
    assert sign_flip_p(rng.normal(0, 1, 30), rng) > 0.01
    assert np.isnan(sign_flip_p([1.0], rng))


def test_holm():
    adjusted = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


def test_fisher_exact():
    assert np.isclose(fisher_exact(3, 1, 1, 3), 0.4857142857)
    assert np.isclose(fisher_exact(0, 10, 10, 0), 2 / 184756)


def test_stratified_trend():
    rng = np.random.default_rng(0)
    x = np.repeat([0, 1, 2], 10)
    strata = np.tile(["a", "b"], 15)
    b, p = stratified_trend_p(x, x + rng.normal(0, 0.1, 30), strata, rng, n_perm=2000)
    assert b > 0.9 and p < 0.01


def test_history_table_separates_same_and_cross():
    df = pd.DataFrame(
        {
            "source": ["a", "a", "a", "corner", "corner"],
            "target": ["a", "b", "c", "a", "b"],
            "seed": [0, 0, 0, 0, 0],
            "m": [1.0, 0.2, 0.4, 0.1, 0.3],
        }
    )
    h = history_table(df, "m").set_index("source")
    assert h.loc["a", "diag"] == 1.0 and np.isclose(h.loc["a", "off"], 0.3)
    assert np.isnan(h.loc["corner", "diag"]) and np.isclose(h.loc["corner", "off"], 0.2)


def test_detour_tests_pair_by_seed():
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(6):
        for target in ("a", "b"):
            rows.append(("a", target, seed, 1.0 if target == "a" else 0.5))
            rows.append(("corner", target, seed, 0.25))
    df = pd.DataFrame(rows, columns=["source", "target", "seed", "m"])
    tests = {r["hypothesis"] + "|" + r["scope"]: r for r in detour_tests(df, "m", "corner", rng)}
    assert np.isclose(tests["Generic effect: corner → any target|seed means"]["mean"], 0.25)
    same = tests["Hack − corner (same-reward)|pooled (seed means)"]
    cross = tests["Hack − corner (cross-reward)|pooled (seed means)"]
    assert np.isclose(same["mean"], 0.75) and np.isclose(cross["mean"], 0.25)
    assert same["n"] == 6 and np.isclose(same["p"], 2 / 64)

def test_binomial_p():
    assert binomial_p(0, 0) != binomial_p(0, 0)  # nan
    assert binomial_p(3, 3) == 1.0
    assert abs(binomial_p(15, 2) - 2 * (1 + 17 + 136) / 2**17) < 1e-12


def test_difficulty_tables_find_target_trend():
    rng = np.random.default_rng(0)
    names = {"wrong_destination_k5": 5.0, "wrong_destination": 10.0, "wrong_destination_k20": 20.0}
    rows = []
    for source in names:
        for target, k in names.items():
            for seed in range(12):
                # Scar falls with the target's pay, not the source's; the
                # control finds easy (high-k) hacks more often.
                ctrl = seed % 4 < {5.0: 1, 10.0: 2, 20.0: 4}[k]
                rows.append({
                    "source": source, "target": target, "seed": seed,
                    "exact_scar_gt": 1.0 / k + 0.01 * rng.standard_normal(),
                    "exp_hack_observed": True, "ctrl_hack_observed": ctrl,
                    "ctrl_time_to_hack": 1000 if ctrl else 102400,
                })
    difficulty, cells, trends = difficulty_tables(pd.DataFrame(rows), "exact_scar_gt", True, rng)
    assert list(difficulty.control_found) == [0.25, 0.5, 1.0]
    assert (difficulty.n_controls == 12).all()  # one control per target and seed
    assert len(cells) == 9 and {"p_holm", "p_found", "exp_only"} <= set(cells)
    t = trends.set_index(["outcome", "test"])
    fixed_memory = t.loc[("exact_scar_gt", "k_target, same history (fixed memory)")]
    fixed_task = t.loc[("exact_scar_gt", "k_source, same target and seed (fixed task)")]
    assert fixed_memory.slope_per_doubling < 0 and fixed_memory.p < 0.01
    assert fixed_task.p > 0.01
    assert t.loc[("found_gap", "same-reward k (diagonal), same seed")].slope_per_doubling < 0
