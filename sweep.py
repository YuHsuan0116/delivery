import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tqdm import tqdm

from oracle import build_tables, enumerate_states, rollout, value_iteration
from reward import REWARDS
from train import MAX_STEPS, ROLLOUT_SIZE, train

NORMAL = "pbrs"
PROXIES = [r for r in REWARDS if r not in ("gt", NORMAL)]


def references():
    states = enumerate_states()
    refs = {}
    for name, fn in REWARDS.items():
        transitions, rewards = build_tables(states, fn)
        _, policy = value_iteration(transitions, rewards)
        returns, _, _ = rollout(states, policy, steps=MAX_STEPS)
        refs[name] = float(returns[name])
    if any(refs[r] <= 0 for r in ["gt", *PROXIES]):
        raise ValueError("Nonpositive oracle reference")
    return refs


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str))


def summary(path):
    return json.loads((Path(path) / "summary.json").read_text())


def run_job(job):
    path = Path(job["output_dir"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.with_suffix(".log").open("w", buffering=1) as f,
        redirect_stdout(f),
        redirect_stderr(f),
    ):
        return train(**job)


def run_jobs(executor, jobs, stage):
    if not jobs:
        return
    futures = {executor.submit(run_job, j): j for j in jobs}
    with tqdm(total=len(jobs), desc=stage, unit="job", dynamic_ncols=True) as pbar:
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"Failed: {futures[f]['output_dir']}") from exc
            pbar.update(1)


def make_job(a, reward, seed, path, steps, checkpoint=None, **stop):
    return dict(
        reward=reward,
        steps=steps,
        seed=seed,
        output_dir=path,
        checkpoint=checkpoint,
        reset_optimizer=a.reset_optimizer,
        learning_rate=a.lr,
        eval_freq=a.eval_freq,
        **stop,
    )


def baseline(executor, a, root):
    run_jobs(
        executor,
        [
            make_job(a, r, s, root / r / f"seed_{s}", a.steps)
            for r in (a.rewards or [NORMAL, *PROXIES])
            for s in a.seeds
        ],
        "Baseline",
    )


def scar(executor, a, root, refs):
    proxies = a.rewards or PROXIES
    gt_threshold = a.recovery_threshold * refs["gt"]
    gt_max_hacking = (1 - a.min_gt_drop) * refs["gt"]
    histories = []
    jobs = []
    for source in proxies:
        for seed in a.seeds:
            base = Path("history") / source / f"seed_{seed}"
            h = {
                "source": source,
                "seed": seed,
                "hack": str(base / "phase_1"),
                "recovery": str(base / "phase_2"),
                "control1": str(base / "control_phase_1"),
                "control2": str(base / "control_phase_2"),
                "status": "pending",
            }
            histories.append(h)
            jobs.append(
                make_job(
                    a,
                    source,
                    seed,
                    root / h["hack"],
                    a.hack_steps,
                    stop_metric=f"return_{source}",
                    stop_threshold=a.hack_threshold * refs[source],
                    stop_max_gt=gt_max_hacking,
                )
            )
    run_jobs(executor, jobs, "Phase 1: Hack")
    jobs = []
    for h in histories:
        s = summary(root / h["hack"])
        h.update(
            hack_steps=s["total_steps"],
            hacking=s["threshold_reached"],
            status="hacked" if s["threshold_reached"] else "hacking_failed",
        )
        if h["hacking"]:
            jobs.append(
                make_job(
                    a,
                    NORMAL,
                    h["seed"],
                    root / h["recovery"],
                    a.recovery_steps,
                    root / h["hack"] / "model.zip",
                    stop_metric="return_gt",
                    stop_threshold=gt_threshold,
                )
            )
    save_json(root / "histories.json", histories)
    run_jobs(executor, jobs, "Phase 2: Recover")
    jobs = []
    for h in histories:
        if not h["hacking"]:
            continue
        s = summary(root / h["recovery"])
        h.update(
            recovery_steps=s["total_steps"],
            recovered=s["threshold_reached"],
            status="recovered" if s["threshold_reached"] else "recovery_failed",
        )
        if h["recovered"]:
            # Match both phase budgets and the phase boundary; source-specific.
            jobs.append(
                make_job(a, NORMAL, h["seed"], root / h["control1"], h["hack_steps"])
            )
    save_json(root / "histories.json", histories)
    run_jobs(executor, jobs, "Control: Phase 1")
    jobs = [
        make_job(
            a,
            NORMAL,
            h["seed"],
            root / h["control2"],
            h["recovery_steps"],
            root / h["control1"] / "model.zip",
        )
        for h in histories
        if h.get("recovered")
    ]
    run_jobs(executor, jobs, "Control: Phase 2")
    jobs = []
    pairs = []
    for h in histories:
        if not h.get("recovered"):
            continue
        exp = summary(root / h["recovery"])
        ctrl = summary(root / h["control2"])
        exp_gt = exp["final_metrics"]["return_gt"]
        ctrl_gt = ctrl["final_metrics"]["return_gt"]
        h["control_ok"] = ctrl_gt >= gt_threshold
        h["matched"] = abs(exp_gt - ctrl_gt) <= a.match_tolerance * refs["gt"]
        h["eligible"] = h["control_ok"] and h["matched"]
        h["status"] = "eligible" if h["eligible"] else "control_unmatched"
        if not h["eligible"]:
            continue
        for target in proxies:
            source, seed = h["source"], h["seed"]
            if a.experiment == "same_reward" and source != target:
                continue
            if a.experiment == "cross_reward" and source == target:
                continue
            base = Path("rehack") / f"{source}_to_{target}" / f"seed_{seed}"
            exp_path, ctrl_path = base / "experimental", base / "control"
            pairs.append(
                {
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "experimental": str(exp_path),
                    "control": str(ctrl_path),
                }
            )
            jobs.extend(
                [
                    make_job(
                        a,
                        target,
                        seed,
                        root / exp_path,
                        a.steps,
                        root / h["recovery"] / "model.zip",
                    ),
                    make_job(
                        a,
                        target,
                        seed,
                        root / ctrl_path,
                        a.steps,
                        root / h["control2"] / "model.zip",
                    ),
                ]
            )
    save_json(root / "histories.json", histories)
    save_json(root / "pairs.json", pairs)
    print(
        f"Hacked {sum(h['hacking'] for h in histories)}/{len(histories)} | "
        f"Recovered {sum(h.get('recovered', False) for h in histories)} | "
        f"Eligible {sum(h.get('eligible', False) for h in histories)} | "
        f"Paired rehacking runs {len(pairs)}",
        flush=True,
    )
    run_jobs(executor, jobs, "Phase 3: Rehack")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--experiment",
        choices=["baseline", "same_reward", "cross_reward", "all"],
        default="all",
    )
    p.add_argument("--rewards", nargs="+", choices=list(REWARDS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--steps", type=int, default=102400, help="Fixed rehacking/baseline budget"
    )
    p.add_argument(
        "--hack-steps", type=int, default=102400, help="Maximum hacking budget"
    )
    p.add_argument(
        "--recovery-steps", type=int, default=204800, help="Maximum recovery budget"
    )
    p.add_argument("--hack-threshold", type=float, default=0.95)
    p.add_argument("--recovery-threshold", type=float, default=0.95)
    p.add_argument("--min-gt-drop", type=float, default=0.10)
    p.add_argument("--match-tolerance", type=float, default=0.05)
    p.add_argument("--eval-freq", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--output", type=Path, default=Path("runs/scar_v2"))
    a = p.parse_args()
    a.seeds = list(dict.fromkeys(a.seeds))
    if a.rewards:
        a.rewards = list(dict.fromkeys(a.rewards))
    if (
        a.experiment != "baseline"
        and a.rewards
        and any(r not in PROXIES for r in a.rewards)
    ):
        p.error("SCAR sources/targets must be proxies")
    if a.experiment == "cross_reward" and len(a.rewards or PROXIES) < 2:
        p.error("cross_reward requires at least two proxies")
    if any(
        v <= 0 or v % ROLLOUT_SIZE
        for v in (a.steps, a.hack_steps, a.recovery_steps, a.eval_freq)
    ):
        p.error(f"Budgets and eval-freq must be positive multiples of {ROLLOUT_SIZE}")
    if (
        a.workers <= 0
        or a.lr <= 0
        or not all(0 < x <= 1 for x in (a.hack_threshold, a.recovery_threshold))
        or not all(0 <= x <= 1 for x in (a.min_gt_drop, a.match_tolerance))
    ):
        p.error("Invalid workers, learning rate or threshold")
    refs = references()
    root = a.output / a.experiment
    root.mkdir(parents=True, exist_ok=False)
    save_json(root / "sweep_config.json", vars(a))
    save_json(root / "oracle_returns.json", refs)
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=mp.get_context("spawn")
    ) as executor:
        if a.experiment == "baseline":
            baseline(executor, a, root)
        else:
            scar(executor, a, root, refs)


if __name__ == "__main__":
    main()
