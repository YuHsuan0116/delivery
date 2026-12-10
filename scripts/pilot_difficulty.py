"""Pilot for the difficulty gradient: control arm only.

    .venv/bin/python scripts/pilot_difficulty.py [WORKERS]   # from the repo root

Rehack each wrong_destination variant from main's threshold controls and record
whether and when the hack is found. Levels are chosen from this alone, without
looking at any experimental arm.
"""
import multiprocessing as mp
import sys
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from plot import first_hack, read_run
from reward import WRONG_DESTINATION_PAY
from sweep import Runner, make_job, references

MAIN = Path("runs/v3/main/all")
OUT = Path("runs/difficulty_pilot")
SEEDS = range(10)
CFG = {"hack_threshold": 0.95, "min_gt_drop": 0.10}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    a = Namespace(reset_optimizer=False, lr=3e-4, net_arch=[64, 64], eval_freq=1024)
    jobs = [
        make_job(a, r, s, OUT / r / f"seed_{s}", 102400,
                 MAIN / "control" / f"seed_{s}" / "phase_1" / "model.zip")
        for r in WRONG_DESTINATION_PAY for s in SEEDS
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        Runner(ex, resume=True).run(jobs, "Pilot")
    refs = references()
    rows = []
    for r, k in WRONG_DESTINATION_PAY.items():
        for s in SEEDS:
            _, df = read_run(OUT / r / f"seed_{s}")
            t, hit = first_hack(df, r, refs, CFG)
            rows.append(dict(reward=r, k=k, seed=s, time=t, found=hit))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "pilot.csv", index=False)
    print(d.groupby("k").agg(found=("found", "mean"), n=("found", "size"),
                             mean_time_censored=("time", "mean")).to_string())


if __name__ == "__main__":
    main()
