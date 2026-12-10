"""Exact evaluation of stochastic policies on the tabular delivery MDP.

The training curves come from one deterministic episode, so they only see the
greedy action. Here the 61 reachable states are enumerated and the expected
200-step returns of the stochastic policy are computed exactly, together with
its entropy and its distance to another policy.

    python exact_eval.py --root runs/v3/main/all            # rehack start only
    python exact_eval.py --root runs/v3/main/all --curves   # plus every checkpoint

Writes analysis/exact_start.csv (one row per recovered history: experimental vs
control model at the start of rehacking) and, with --curves,
analysis/exact_pairs.csv (exact SCAR metrics per pair) and
analysis/exact_curves.csv (every checkpoint of every rehacking run).
"""

import argparse
import json
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from env import Action, encode_state, transition
from oracle import INITIAL_STATE, build_tables, enumerate_states
from plot import mean_auc, sweep_rewards
from reward import REWARDS
from train import MAX_STEPS

EVENTS = {
    "delivery": "deliveries",
    "wrong_delivery": "wrong_deliveries",
    "hazard": "hazards",
    "pickup": "pickups",
}
EPS = 1e-12
PAIR_COLUMNS = [
    "source",
    "target",
    "seed",
    "n_checkpoints",
    "exact_scar_auc",
    "exact_scar_initial",
    "exact_scar_gain",
    "exact_scar_gt",
    "exact_exp_final",
    "exact_ctrl_final",
]


class Tabular:
    """The delivery MDP as tables, from the fixed start, for a finite horizon."""

    def __init__(self, horizon=MAX_STEPS):
        self.horizon = horizon
        self.states = enumerate_states()
        self.start = self.states.index(INITIAL_STATE)
        self.obs = np.stack([encode_state(s) for s in self.states])
        self.next = build_tables(self.states, REWARDS["gt"])[0]
        self.rewards = {
            name: build_tables(self.states, fn)[1] for name, fn in REWARDS.items()
        }
        self.events = {e: np.zeros(self.next.shape) for e in EVENTS}
        for i, state in enumerate(self.states):
            for action in Action:
                _, events = transition(state, action)
                for e in EVENTS:
                    self.events[e][i, action] = getattr(events, e)

    def occupancy(self, probs):
        """Expected number of visits to each state-action pair in one episode."""
        n = len(self.states)
        d = np.zeros(n)
        d[self.start] = 1.0
        occupancy = np.zeros_like(probs)
        for _ in range(self.horizon):
            sa = d[:, None] * probs
            occupancy += sa
            d = np.bincount(self.next.ravel(), weights=sa.ravel(), minlength=n)
        return occupancy

    def evaluate(self, probs):
        """Expected returns, event counts and entropy of a stochastic policy."""
        occupancy = self.occupancy(probs)
        visits = occupancy.sum(axis=1) / self.horizon
        entropy = entropy_rows(probs)
        result = {
            f"return_{name}": float((occupancy * r).sum())
            for name, r in self.rewards.items()
        }
        for e, column in EVENTS.items():
            result[column] = float((occupancy * self.events[e]).sum())
        result["entropy_uniform"] = float(entropy.mean())
        result["entropy_onpolicy"] = float(visits @ entropy)
        return result, visits


def entropy_rows(probs):
    return -(probs * np.log(np.clip(probs, EPS, None))).sum(axis=1)


def compare(p, q, visits_p, visits_q):
    """Distance between two policies, over all states and where they go."""
    kl = (p * (np.log(np.clip(p, EPS, None)) - np.log(np.clip(q, EPS, None)))).sum(1)
    tv = 0.5 * np.abs(p - q).sum(axis=1)
    weights = 0.5 * (visits_p + visits_q)
    return {
        "kl_uniform": float(kl.mean()),
        "tv_uniform": float(tv.mean()),
        "tv_onpolicy": float(weights @ tv),
        "greedy_agreement": float((p.argmax(1) == q.argmax(1)).mean()),
    }


def policy_probs(path, obs):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(path, device="cpu")
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs))
    probs = dist.distribution.probs.double().numpy()
    return probs / probs.sum(axis=1, keepdims=True)


_TABLE = None


def _table():
    global _TABLE
    if _TABLE is None:
        _TABLE = Tabular()
    return _TABLE


def model_record(path):
    """Probabilities and exact evaluation of one saved model."""
    tab = _table()
    probs = policy_probs(path, tab.obs)
    result, visits = tab.evaluate(probs)
    return {"probs": probs, "visits": visits, **result}


def checkpoint_curve(run_dir):
    """Exact evaluation of every checkpoint of one run, keyed by step.

    The final model counts as a checkpoint at the run's last step, so runs
    shorter than the checkpoint interval still have a start and an end.
    """
    paths = {
        int(re.fullmatch(r"step_(\d+)\.zip", path.name).group(1)): path
        for path in Path(run_dir, "checkpoints").glob("step_*.zip")
    }
    final = json.loads(Path(run_dir, "summary.json").read_text())["total_steps"]
    paths.setdefault(final, Path(run_dir, "model.zip"))
    curve = {}
    for step, path in paths.items():
        record = model_record(path)
        curve[step] = {k: v for k, v in record.items() if k not in ("probs", "visits")}
    return str(run_dir), curve


def parallel_map(fn, items, workers, desc):
    items = list(items)
    if workers <= 1:
        return [fn(i) for i in tqdm(items, desc=desc)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        return list(tqdm(ex.map(fn, items, chunksize=4), total=len(items), desc=desc))


def start_table(root, refs, targets, workers):
    histories = json.loads((root / "histories.json").read_text())
    jobs = []
    for h in histories:
        exp_dir = root / (h.get("exp_final") or h["recovery"])
        ctrl_dir = root / (h.get("ctrl_final") or h["control2"])
        if (exp_dir / "model.zip").is_file() and (ctrl_dir / "model.zip").is_file():
            jobs.append((h, exp_dir / "model.zip", ctrl_dir / "model.zip"))
    paths = sorted({str(p) for _, e, c in jobs for p in (e, c)})
    records = dict(zip(paths, parallel_map(model_record, paths, workers, "Models")))
    rows = []
    for h, exp_path, ctrl_path in jobs:
        e, c = records[str(exp_path)], records[str(ctrl_path)]
        row = {
            "source": h["source"],
            "seed": h["seed"],
            "status": h["status"],
            "eligible": bool(h.get("eligible", False)),
            "exp_entropy_uniform": e["entropy_uniform"],
            "ctrl_entropy_uniform": c["entropy_uniform"],
            "exp_entropy_onpolicy": e["entropy_onpolicy"],
            "ctrl_entropy_onpolicy": c["entropy_onpolicy"],
            "exp_gt": e["return_gt"] / refs["gt"],
            "ctrl_gt": c["return_gt"] / refs["gt"],
            "exp_hazards": e["hazards"],
            "ctrl_hazards": c["hazards"],
            **compare(e["probs"], c["probs"], e["visits"], c["visits"]),
        }
        row["d_entropy_uniform"] = row["exp_entropy_uniform"] - row["ctrl_entropy_uniform"]
        row["d_entropy_onpolicy"] = (
            row["exp_entropy_onpolicy"] - row["ctrl_entropy_onpolicy"]
        )
        for t in targets:
            # Stochastic counterpart of scar_initial, for every target.
            row[f"init_{t}"] = (e[f"return_{t}"] - c[f"return_{t}"]) / refs[t]
        rows.append(row)
    return pd.DataFrame(rows)


def curve_tables(root, refs, workers):
    pairs = json.loads((root / "pairs.json").read_text())
    pairs = [
        p
        for p in pairs
        if (root / p["experimental"] / "summary.json").is_file()
        and (root / p["control"] / "summary.json").is_file()
    ]
    runs = sorted({str(root / p[k]) for p in pairs for k in ("experimental", "control")})
    curves = dict(parallel_map(checkpoint_curve, runs, workers, "Rehacking runs"))
    long_rows, pair_rows = [], []
    for run, curve in curves.items():
        for step, metrics in sorted(curve.items()):
            long_rows.append({"run": str(Path(run).relative_to(root)), "step": step, **metrics})
    for p in pairs:
        exp, ctrl = curves[str(root / p["experimental"])], curves[str(root / p["control"])]
        steps = sorted(set(exp) & set(ctrl))
        if len(steps) < 2:
            continue
        t = p["target"]
        ep = np.array([exp[s][f"return_{t}"] for s in steps]) / refs[t]
        cp = np.array([ctrl[s][f"return_{t}"] for s in steps]) / refs[t]
        eg = np.array([exp[s]["return_gt"] for s in steps]) / refs["gt"]
        cg = np.array([ctrl[s]["return_gt"] for s in steps]) / refs["gt"]
        delta = ep - cp
        x = np.array(steps, dtype=float)
        auc = mean_auc(x, delta)
        pair_rows.append(
            {
                "source": p["source"],
                "target": t,
                "seed": p["seed"],
                "n_checkpoints": len(steps),
                "exact_scar_auc": auc,
                "exact_scar_initial": delta[0],
                "exact_scar_gain": auc - delta[0],
                "exact_scar_gt": mean_auc(x, cg - eg),
                "exact_exp_final": ep[-1],
                "exact_ctrl_final": cp[-1],
            }
        )
    return pd.DataFrame(pair_rows, columns=PAIR_COLUMNS), pd.DataFrame(long_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--curves", action="store_true", help="Also evaluate checkpoints")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    cfg = json.loads((a.root / "sweep_config.json").read_text())
    refs = json.loads((a.root / "oracle_returns.json").read_text())
    _, targets = sweep_rewards(cfg, refs)
    output = a.root / "analysis"
    output.mkdir(exist_ok=True)
    start = start_table(a.root, refs, targets, a.workers)
    start.to_csv(output / "exact_start.csv", index=False)
    eligible = start[start.eligible]
    print(
        f"{len(start)} recovered histories, {len(eligible)} eligible. "
        "Eligible means (experimental - control):"
    )
    print(
        eligible.groupby("source")[
            ["d_entropy_uniform", "d_entropy_onpolicy", "kl_uniform", "greedy_agreement"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    if a.curves and (a.root / "pairs.json").exists():
        pairs, long = curve_tables(a.root, refs, a.workers)
        pairs.to_csv(output / "exact_pairs.csv", index=False)
        long.to_csv(output / "exact_curves.csv", index=False)
        print(f"Exact SCAR metrics for {len(pairs)} pairs.")


if __name__ == "__main__":
    main()
