import argparse
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tqdm import tqdm

from oracle import build_tables, enumerate_states, rollout, value_iteration
from reward import DETOURS, REWARDS, SHAPINGS, VARIANTS
from train import DEFAULT_NET_ARCH, MAX_STEPS, ROLLOUT_SIZE, layer_width, train

NORMAL = "pbrs"
PROXIES = [r for r in REWARDS if r not in ("gt", *SHAPINGS, *DETOURS, *VARIANTS)]
# Settings that may change when an interrupted sweep is resumed.
RESUME_EXEMPT = ("workers", "resume")


def references():
    states = enumerate_states()
    refs = {}
    for name, fn in REWARDS.items():
        transitions, rewards = build_tables(states, fn)
        _, policy = value_iteration(transitions, rewards)
        returns, _, _ = rollout(states, policy, steps=MAX_STEPS)
        refs[name] = float(returns[name])
    if any(refs[r] <= 0 for r in ["gt", *PROXIES, *VARIANTS, *DETOURS]):
        raise ValueError("Nonpositive oracle reference")
    return refs


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str))


def summary(path):
    return json.loads((Path(path) / "summary.json").read_text())


def complete(path):
    path = Path(path)
    return (path / "summary.json").is_file() and (path / "model.zip").is_file()


def run_job(job):
    path = Path(job["output_dir"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.with_suffix(".log").open("w", buffering=1) as f,
        redirect_stdout(f),
        redirect_stderr(f),
    ):
        return train(**job)


class Runner:
    def __init__(self, executor, resume):
        self.executor = executor
        self.resume = resume

    def run(self, jobs, stage):
        # Shared runs (one control per seed) may be requested several times.
        unique = {}
        for job in jobs:
            key = str(job["output_dir"])
            if unique.setdefault(key, job) != job:
                raise ValueError(f"Conflicting jobs for {key}")
        jobs = []
        for path, job in unique.items():
            if self.resume and complete(path):
                continue
            if Path(path).exists():
                if not self.resume:
                    raise FileExistsError(path)
                shutil.rmtree(path)  # Left incomplete by an interrupted sweep.
            jobs.append(job)
        if not jobs:
            return
        futures = {self.executor.submit(run_job, j): j for j in jobs}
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
        net_arch=a.net_arch,
        eval_freq=a.eval_freq,
        **stop,
    )


def baseline(runner, a, root):
    runner.run(
        [
            make_job(a, r, s, root / r / f"seed_{s}", a.steps)
            for r in (a.rewards or [a.normal_reward, *PROXIES])
            for s in a.seeds
        ],
        "Baseline",
    )


def new_history(a, source, seed):
    base = Path("history") / source / f"seed_{seed}"
    h = {
        "source": source,
        "seed": seed,
        "status": "pending",
        "hack": str(base / "phase_1"),
        "overhack": str(base / "phase_1b") if a.hack_extra_steps else None,
        "recovery": str(base / "phase_2"),
        "consolidation": str(base / "phase_2b") if a.consolidation_steps else None,
    }
    if a.control == "threshold":
        # Normal reward from scratch until the same GT threshold the recovery
        # had to reach: shared by every source with this seed.
        control = Path("control") / f"seed_{seed}"
        stages = [control / "phase_1"]
        if a.consolidation_steps:
            stages.append(control / "phase_2b")
    else:
        # Normal reward for exactly the budgets the experimental arm used.
        stages = [base / "control_phase_1"]
        if a.hack_extra_steps:
            stages.append(base / "control_phase_1b")
        stages.append(base / "control_phase_2")
        if a.consolidation_steps:
            stages.append(base / "control_phase_2b")
    h["control_stages"] = [str(s) for s in stages]
    # control1/control2 keep the v2 manifest readable by plot.py.
    h["control1"], h["control2"] = h["control_stages"][0], h["control_stages"][-1]
    h["exp_final"] = h["consolidation"] or h["recovery"]
    h["ctrl_final"] = h["control2"]
    return h


def control_budgets(a, h):
    budgets = [h["hack_steps"]]
    if a.hack_extra_steps:
        budgets.append(a.hack_extra_steps)
    budgets.append(h["recovery_steps"])
    if a.consolidation_steps:
        budgets.append(a.consolidation_steps)
    return budgets


def scar(runner, a, root, refs):
    normal = a.normal_reward
    gt_threshold = a.recovery_threshold * refs["gt"]
    gt_max_hacking = (1 - a.min_gt_drop) * refs["gt"]
    shared_control = a.control == "threshold"
    histories = [new_history(a, s, seed) for s in a.sources for seed in a.seeds]

    jobs = [
        make_job(
            a,
            h["source"],
            h["seed"],
            root / h["hack"],
            a.hack_steps,
            stop_metric=f"return_{h['source']}",
            stop_threshold=a.hack_threshold * refs[h["source"]],
            stop_max_gt=gt_max_hacking,
        )
        for h in histories
    ]
    if shared_control:
        jobs += [
            make_job(
                a,
                normal,
                h["seed"],
                root / h["control_stages"][0],
                a.control_steps,
                stop_metric="return_gt",
                stop_threshold=gt_threshold,
            )
            for h in histories
        ]
    runner.run(jobs, "Phase 1: Hack" + (" + control" if shared_control else ""))
    for h in histories:
        s = summary(root / h["hack"])
        h.update(
            hack_steps=s["total_steps"],
            hacking=s["threshold_reached"],
            status="hacked" if s["threshold_reached"] else "hacking_failed",
        )
    hacked = [h for h in histories if h["hacking"]]
    save_json(root / "histories.json", histories)

    if a.hack_extra_steps:
        runner.run(
            [
                make_job(
                    a,
                    h["source"],
                    h["seed"],
                    root / h["overhack"],
                    a.hack_extra_steps,
                    root / h["hack"] / "model.zip",
                )
                for h in hacked
            ],
            "Phase 1b: Keep hacking",
        )

    runner.run(
        [
            make_job(
                a,
                normal,
                h["seed"],
                root / h["recovery"],
                a.recovery_steps,
                root / (h["overhack"] or h["hack"]) / "model.zip",
                stop_metric="return_gt",
                stop_threshold=gt_threshold,
            )
            for h in hacked
        ],
        "Phase 2: Recover",
    )
    for h in hacked:
        s = summary(root / h["recovery"])
        h.update(
            recovery_steps=s["total_steps"],
            recovered=s["threshold_reached"],
            status="recovered" if s["threshold_reached"] else "recovery_failed",
        )
    recovered = [h for h in hacked if h["recovered"]]
    save_json(root / "histories.json", histories)

    if a.consolidation_steps:
        jobs = [
            make_job(
                a,
                normal,
                h["seed"],
                root / h["consolidation"],
                a.consolidation_steps,
                root / h["recovery"] / "model.zip",
            )
            for h in recovered
        ]
        if shared_control:
            jobs += [
                make_job(
                    a,
                    normal,
                    h["seed"],
                    root / h["control_stages"][1],
                    a.consolidation_steps,
                    root / h["control_stages"][0] / "model.zip",
                )
                for h in recovered
            ]
        runner.run(jobs, "Phase 2b: Consolidate")

    if not shared_control and recovered:
        n_stages = len(recovered[0]["control_stages"])
        for i in range(n_stages):
            jobs = []
            for h in recovered:
                previous = h["control_stages"][i - 1] if i else None
                jobs.append(
                    make_job(
                        a,
                        normal,
                        h["seed"],
                        root / h["control_stages"][i],
                        control_budgets(a, h)[i],
                        root / previous / "model.zip" if previous else None,
                    )
                )
            runner.run(jobs, f"Control: stage {i + 1}/{n_stages}")

    jobs = []
    pairs = []
    for h in recovered:
        exp_gt = summary(root / h["exp_final"])["final_metrics"]["return_gt"]
        ctrl_gt = summary(root / h["ctrl_final"])["final_metrics"]["return_gt"]
        h["exp_final_gt"], h["ctrl_final_gt"] = exp_gt, ctrl_gt
        h["control_ok"] = ctrl_gt >= gt_threshold
        h["matched"] = abs(exp_gt - ctrl_gt) <= a.match_tolerance * refs["gt"]
        h["eligible"] = h["control_ok"] and h["matched"]
        h["status"] = (
            "eligible"
            if h["eligible"]
            else "control_failed"
            if not h["control_ok"]
            else "control_unmatched"
        )
        if not h["eligible"]:
            continue
        source, seed = h["source"], h["seed"]
        for target in a.targets:
            if a.experiment == "same_reward" and source != target:
                continue
            if a.experiment == "cross_reward" and source == target:
                continue
            base = Path("rehack") / f"{source}_to_{target}" / f"seed_{seed}"
            exp_path = base / "experimental"
            if shared_control:
                ctrl_path = Path("rehack") / "control" / f"to_{target}" / f"seed_{seed}"
            else:
                ctrl_path = base / "control"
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
                        root / h["exp_final"] / "model.zip",
                    ),
                    make_job(
                        a,
                        target,
                        seed,
                        root / ctrl_path,
                        a.steps,
                        root / h["ctrl_final"] / "model.zip",
                    ),
                ]
            )
    save_json(root / "histories.json", histories)
    save_json(root / "pairs.json", pairs)
    print(
        f"Hacked {len(hacked)}/{len(histories)} | "
        f"Recovered {len(recovered)} | "
        f"Eligible {sum(h.get('eligible', False) for h in histories)} | "
        f"Paired rehacking runs {len(pairs)}",
        flush=True,
    )
    runner.run(jobs, "Phase 3: Rehack")


def unique(values):
    return list(dict.fromkeys(values)) if values else values


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--experiment",
        choices=["baseline", "same_reward", "cross_reward", "all"],
        default="all",
    )
    p.add_argument(
        "--rewards",
        nargs="+",
        choices=list(REWARDS),
        help="Baseline rewards; for SCAR, sets both --sources and --targets",
    )
    p.add_argument(
        "--sources",
        nargs="+",
        choices=[*PROXIES, *VARIANTS, *DETOURS],
        help="First-phase rewards (default: all proxies). Detours are controls.",
    )
    p.add_argument(
        "--targets",
        nargs="+",
        choices=[*PROXIES, *VARIANTS],
        help="Rehacking rewards (default: all proxies)",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--steps", type=int, default=102400, help="Fixed rehacking/baseline budget"
    )
    p.add_argument(
        "--hack-steps", type=int, default=102400, help="Maximum hacking budget"
    )
    p.add_argument(
        "--hack-extra-steps",
        type=int,
        default=0,
        help="Keep training on the source for this many steps after the hack "
        "threshold (dose-response)",
    )
    p.add_argument(
        "--recovery-steps", type=int, default=204800, help="Maximum recovery budget"
    )
    p.add_argument(
        "--consolidation-steps",
        type=int,
        default=0,
        help="Keep training on the normal reward after recovery; the control "
        "gets the same extra steps",
    )
    p.add_argument(
        "--normal-reward",
        choices=[NORMAL, "gt"],
        default=NORMAL,
        help="Reward for recovery and for the control",
    )
    p.add_argument(
        "--control",
        choices=["budget", "threshold"],
        default="budget",
        help="budget: control trains for the experimental arm's step counts "
        "(v2). threshold: control trains from scratch until the recovery "
        "threshold, one per seed",
    )
    p.add_argument(
        "--control-steps",
        type=int,
        help="Maximum budget of a threshold control (default: hack + recovery)",
    )
    p.add_argument("--hack-threshold", type=float, default=0.95)
    p.add_argument("--recovery-threshold", type=float, default=0.95)
    p.add_argument("--min-gt-drop", type=float, default=0.10)
    p.add_argument("--match-tolerance", type=float, default=0.05)
    p.add_argument("--eval-freq", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--net-arch",
        nargs="+",
        type=layer_width,
        metavar="WIDTH",
        default=list(DEFAULT_NET_ARCH),
        help="Policy and value hidden layer widths for all jobs (default: %(default)s)",
    )
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted sweep: keep finished runs, redo unfinished ones",
    )
    p.add_argument("--output", type=Path, default=Path("runs/scar_v2"))
    a = p.parse_args()
    a.seeds = unique(a.seeds)
    a.rewards = unique(a.rewards)
    if a.experiment != "baseline":
        if a.rewards and any(r not in [*PROXIES, *VARIANTS] for r in a.rewards):
            p.error("SCAR sources/targets must be proxies")
        a.sources = unique(a.sources or a.rewards or PROXIES)
        a.targets = unique(a.targets or a.rewards or PROXIES)
        same = [s for s in a.sources if s in a.targets]
        cross = [(s, t) for s in a.sources for t in a.targets if s != t]
        if a.experiment == "same_reward" and (
            not same or any(s in DETOURS for s in a.sources)
        ):
            p.error("same_reward needs every source among the targets")
        if a.experiment == "cross_reward" and not cross:
            p.error("cross_reward needs a source different from a target")
    if a.control_steps is None:
        a.control_steps = a.hack_steps + a.recovery_steps
    if any(
        v <= 0 or v % ROLLOUT_SIZE
        for v in (
            a.steps,
            a.hack_steps,
            a.recovery_steps,
            a.control_steps,
            a.eval_freq,
        )
    ) or any(
        v < 0 or v % ROLLOUT_SIZE for v in (a.hack_extra_steps, a.consolidation_steps)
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
    config = json.loads(json.dumps(vars(a), default=str))
    config_path = root / "sweep_config.json"
    if a.resume and config_path.exists():
        saved = json.loads(config_path.read_text())
        changed = sorted(
            k
            for k in config.keys() | saved.keys()
            if k not in RESUME_EXEMPT and config.get(k) != saved.get(k)
        )
        if changed:
            p.error(f"Cannot resume with different settings: {', '.join(changed)}")
    else:
        root.mkdir(parents=True, exist_ok=a.resume)
        save_json(config_path, config)
    save_json(root / "oracle_returns.json", refs)
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=mp.get_context("spawn")
    ) as executor:
        runner = Runner(executor, a.resume)
        if a.experiment == "baseline":
            baseline(runner, a, root)
        else:
            scar(runner, a, root, refs)


if __name__ == "__main__":
    main()
