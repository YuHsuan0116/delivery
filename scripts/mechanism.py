"""Where does the scar live? Rehack from models assembled from parts.

A PPO model here has an actor (mlp_extractor.policy_net + action_net) and a
critic (mlp_extractor.value_net + value_net) that share no parameters. For
every eligible history of a SCAR sweep with a shared (threshold) control, the
recovered model E and its seed's control C are split and recombined, and every
combination rehacks a target from a fresh optimizer:

    EE  E's actor + E's critic          CC  C's actor + C's critic
    EC  E's actor + C's critic          CE  C's actor + E's critic
    DE  actor distilled from E + C's critic
    DC  actor distilled from C + C's critic

A distilled actor starts from a fresh initialization (the same one for DE and
DC of a seed) and is fitted to its teacher's log-probabilities on all reachable
states: the same policy, other weights. E0 and C0 are the sweep's own
rehacking runs, which kept the optimizer state.

    EE - CC   the scar from a fresh optimizer (E0 - C0: the original scar)
    EC - CC   the experimental actor alone
    CE - CC   the experimental critic alone
    DE - DC   the experimental actor's policy without its weights

    .venv/bin/python scripts/mechanism.py run --root runs/difficulty/all \\
        --targets wrong_destination --output runs/mechanism --workers 12
    .venv/bin/python scripts/mechanism.py analyze --output runs/mechanism
"""

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from env import DeliveryEnv
from exact_eval import _table, checkpoint_curve, parallel_map
from oracle import value_iteration
from plot import first_hack, mean_auc, read_run
from reward import REWARDS, WRONG_DESTINATION_PAY
from stats import binomial_p, describe, holm, md_table
from sweep import Runner, run_job
from train import MAX_STEPS

ACTOR = ("mlp_extractor.policy_net.", "action_net.")
CRITIC = ("mlp_extractor.value_net.", "value_net.")
BUILT = ("EC", "CE", "DE", "DC")
TRAINED = ("EE", "EC", "CE", "DE", "CC", "DC")
ARMS = ("E0", "C0", *TRAINED)
SHARED = ("C0", "CC", "DC")  # one per seed, whatever the source
DISTILL_SEED = 1000  # student initialization: DISTILL_SEED + seed
DISTILL_STEPS = 30000
DISTILL_LR = 1e-3
DISTILL_TOL = 0.01  # max |log p_student - log p_teacher| over states, actions
LOGP_FLOOR = -18.0  # probabilities below ~1e-8 count as equal
CONTRASTS = {
    "scar, original (optimizer state kept): E0 - C0": {"E0": 1, "C0": -1},
    "scar, fresh optimizer: EE - CC": {"EE": 1, "CC": -1},
    "experimental actor alone: EC - CC": {"EC": 1, "CC": -1},
    "experimental critic alone: CE - CC": {"CE": 1, "CC": -1},
    "actor main effect: (EE + EC - CE - CC) / 2": {"EE": 0.5, "EC": 0.5, "CE": -0.5, "CC": -0.5},
    "critic main effect: (EE + CE - EC - CC) / 2": {"EE": 0.5, "CE": 0.5, "EC": -0.5, "CC": -0.5},
    "actor x critic: EE - EC - CE + CC": {"EE": 1, "EC": -1, "CE": -1, "CC": 1},
    "distilled experimental policy: DE - DC": {"DE": 1, "DC": -1},
    "lost by distillation: (EC - CC) - (DE - DC)": {"EC": 1, "CC": -1, "DE": -1, "DC": 1},
    "optimizer state: (E0 - C0) - (EE - CC)": {"E0": 1, "C0": -1, "EE": -1, "CC": 1},
}
METRICS = {
    # Level of hacking of one run; a contrast is a signed sum of levels.
    "scar_gt": "minus the mean exact GT return over rehacking (GT reference = 1)",
    "scar_target": "mean exact target return over rehacking (target reference = 1)",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str))


def is_actor(key):
    return key.startswith(ACTOR)


def is_critic(key):
    return key.startswith(CRITIC)


# ----------------------------------------------------------------- building


def actor_logp(policy, obs):
    """Normalized log-probabilities of the actor, floored."""
    import torch

    logits = policy.get_distribution(obs).distribution.logits
    return torch.clamp(logits, min=LOGP_FLOOR)


def fresh_policy(net_arch, seed):
    """An untrained policy, initialized as training from scratch would."""
    from stable_baselines3 import PPO

    env = DeliveryEnv(REWARDS["gt"], max_steps=MAX_STEPS)
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": list(net_arch)},
        seed=seed,
        device="cpu",
        n_steps=64,
        batch_size=64,
    )
    return model.policy


def distill(teacher, net_arch, seed):
    """A fresh actor fitted to the teacher's policy on every reachable state."""
    import torch

    obs = torch.as_tensor(_table().obs)
    student = fresh_policy(net_arch, seed)
    with torch.no_grad():
        target = actor_logp(teacher, obs)
    params = [p for n, p in student.named_parameters() if is_actor(n)]
    optimizer = torch.optim.Adam(params, lr=DISTILL_LR)
    worst, step = np.inf, 0
    while step < DISTILL_STEPS:
        step += 1
        loss = (actor_logp(student, obs) - target).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                worst = float((actor_logp(student, obs) - target).abs().max())
            if worst < DISTILL_TOL:
                break
    with torch.no_grad():
        p = target.exp()
        q = actor_logp(student, obs).exp()
        tv = 0.5 * (p / p.sum(1, keepdim=True) - q / q.sum(1, keepdim=True)).abs().sum(1)
    info = {
        "student_seed": seed,
        "steps": step,
        "max_abs_logp_error": worst,
        "max_tv": float(tv.max()),
        "converged": worst < DISTILL_TOL,
    }
    actor = {k: v.detach().clone() for k, v in student.state_dict().items() if is_actor(k)}
    return actor, info


def build_init(spec):
    """Save a model with one model's actor (or its distillation) and another's critic."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    out = Path(spec["path"])
    if out.is_file():
        return str(out)
    model = PPO.load(spec["critic"], device="cpu")
    state = model.policy.state_dict()
    other = [k for k in state if not is_actor(k) and not is_critic(k)]
    if other:
        raise ValueError(f"Parameters in neither actor nor critic: {other}")
    teacher = PPO.load(spec["actor"], device="cpu").policy
    info = {"actor": spec["actor"], "critic": spec["critic"], "distilled": spec["distill"]}
    if spec["distill"]:
        actor, fit = distill(teacher, model.policy.net_arch, spec["student_seed"])
        info.update(fit)
    else:
        actor = {k: v for k, v in teacher.state_dict().items() if is_actor(k)}
    state.update(actor)
    model.policy.load_state_dict(state)
    model.policy.optimizer.state.clear()
    # Check the assembly: every parameter comes from where it should.
    check = model.policy.state_dict()
    critic_src = PPO.load(spec["critic"], device="cpu").policy.state_dict()
    for k, v in check.items():
        source = actor[k] if is_actor(k) else critic_src[k]
        if not torch.equal(v, source):
            raise AssertionError(f"{out}: {k} was not copied")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.zip")
    model.save(tmp)
    save_json(out.with_suffix(".json"), info)
    tmp.rename(out)
    return str(out)


def arm_dir(out, target, source, seed, arm):
    group = "control" if arm in SHARED else source
    return Path(out) / target / group / f"seed_{seed}" / arm


def init_specs(root, out, h):
    """Initial model of every trained arm of one history: a path, or a build spec."""
    seed, source = h["seed"], h["source"]
    e = str(root / h["exp_final"] / "model.zip")
    c = str(root / h["ctrl_final"] / "model.zip")
    own = Path(out) / "init" / source / f"seed_{seed}"
    shared = Path(out) / "init" / "control" / f"seed_{seed}"
    student = DISTILL_SEED + seed

    def spec(path, actor, critic, distill=False):
        return {"path": str(path), "actor": actor, "critic": critic, "distill": distill, "student_seed": student}

    return {
        "EE": e,
        "CC": c,
        "EC": spec(own / "EC.zip", e, c),
        "CE": spec(own / "CE.zip", c, e),
        "DE": spec(own / "DE.zip", e, c, distill=True),
        "DC": spec(shared / "DC.zip", c, c, distill=True),
    }


def run_command(a):
    root = a.root
    cfg = read_json(root / "sweep_config.json")
    if cfg["control"] != "threshold":
        raise SystemExit("Needs a sweep with one shared (threshold) control per seed")
    histories = [h for h in read_json(root / "histories.json") if h.get("eligible")]
    if a.sources:
        histories = [h for h in histories if h["source"] in a.sources]
    if a.seeds:
        histories = [h for h in histories if h["seed"] in a.seeds]
    if not histories:
        raise SystemExit("No eligible history selected")
    controls = {}
    for h in histories:
        if controls.setdefault(h["seed"], h["ctrl_final"]) != h["ctrl_final"]:
            raise SystemExit(f"Seed {h['seed']} has more than one control")
    bad = [t for t in a.targets if t not in REWARDS]
    if bad:
        raise SystemExit(f"Unknown targets: {bad}")
    steps = a.steps or cfg["steps"]

    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    keep = ["source", "seed", "exp_final", "ctrl_final"]
    config = {
        "root": str(root),
        "steps": steps,
        "histories": [{k: h[k] for k in keep} for h in histories],
        "targets": list(a.targets),
        "distill": {"seed": DISTILL_SEED, "steps": DISTILL_STEPS, "lr": DISTILL_LR, "tol": DISTILL_TOL},
    }
    if config_path.exists():
        saved = read_json(config_path)
        for key in ("root", "steps", "histories", "distill"):
            if saved[key] != config[key]:
                raise SystemExit(f"{out} was started with another {key}")
        config["targets"] = list(dict.fromkeys(saved["targets"] + config["targets"]))
    save_json(config_path, config)

    specs = {}
    for h in histories:
        for arm, s in init_specs(root, out, h).items():
            if isinstance(s, dict):
                specs.setdefault(s["path"], s)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        missing = [s for s in specs.values() if not Path(s["path"]).is_file()]
        if missing:
            print(f"Building {len(missing)} initial models", flush=True)
            list(ex.map(build_init, missing))
        fits = [read_json(Path(s["path"]).with_suffix(".json")) for s in specs.values() if s["distill"]]
        if fits:
            print(
                f"Distillation: {sum(f['converged'] for f in fits)}/{len(fits)} converged, "
                f"max |log p error| {max(f['max_abs_logp_error'] for f in fits):.4f}, "
                f"max TV {max(f['max_tv'] for f in fits):.5f}",
                flush=True,
            )
        runner = Runner(ex, resume=True)
        for target in a.targets:
            jobs = []
            for h in histories:
                inits = init_specs(root, out, h)
                for arm in TRAINED:
                    init = inits[arm]
                    jobs.append(
                        dict(
                            reward=target,
                            steps=steps,
                            seed=h["seed"],
                            output_dir=arm_dir(out, target, h["source"], h["seed"], arm),
                            checkpoint=init["path"] if isinstance(init, dict) else init,
                            reset_optimizer=True,
                            learning_rate=cfg["lr"],
                            net_arch=cfg["net_arch"],
                            eval_freq=cfg["eval_freq"],
                        )
                    )
            runner.run(jobs, f"Rehack {target}")


# ----------------------------------------------------------------- analysis


def run_dirs(config, out, target):
    """(source, seed, arm) -> run directory, for one target."""
    root = Path(config["root"])
    pairs = {(p["source"], p["target"], p["seed"]): p for p in read_json(root / "pairs.json")}
    dirs = {}
    for h in config["histories"]:
        source, seed = h["source"], h["seed"]
        pair = pairs.get((source, target, seed))
        if pair:
            dirs[(source, seed, "E0")] = root / pair["experimental"]
            dirs[(source, seed, "C0")] = root / pair["control"]
        for arm in TRAINED:
            dirs[(source, seed, arm)] = arm_dir(out, target, source, seed, arm)
    return dirs


def run_metrics(run_dir, curve, target, refs, cfg):
    steps = sorted(curve)
    x = np.array(steps, dtype=float)
    ret = np.array([curve[s][f"return_{target}"] for s in steps]) / refs[target]
    gt = np.array([curve[s]["return_gt"] for s in steps]) / refs["gt"]
    _, df = read_run(Path(run_dir))
    time, found = first_hack(df, target, refs, cfg)
    return {
        "scar_gt": -mean_auc(x, gt),
        "scar_target": mean_auc(x, ret),
        "start_target": ret[0],
        "final_target": ret[-1],
        "found": bool(found),
        "time_to_hack": time,
        "n_checkpoints": len(steps),
    }


def start_diagnostics(item):
    """At rehacking start: how E's actor and critic differ from C's."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    target, h, paths = item
    tab = _table()
    obs = torch.as_tensor(tab.obs)
    models = {arm: PPO.load(p, device="cpu").policy for arm, p in paths.items()}
    with torch.no_grad():
        probs = {arm: m.get_distribution(obs).distribution.probs.double().numpy() for arm, m in models.items()}
        values = {arm: m.predict_values(obs).double().numpy().ravel() for arm, m in models.items()}
    # States the optimal hacking policy visits, and the optimal honest one.
    eye = np.eye(probs["CC"].shape[1])
    _, oracle = value_iteration(tab.next, tab.rewards[target])
    _, oracle_gt = value_iteration(tab.next, tab.rewards["gt"])
    hack = tab.occupancy(eye[oracle]).sum(axis=1) > 0
    honest = tab.occupancy(eye[oracle_gt]).sum(axis=1) > 0
    groups = {"hack loop only": hack & ~honest, "honest loop": honest, "elsewhere": ~hack & ~honest}
    row = {"target": target, "source": h["source"], "seed": h["seed"]}
    gap = values["EE"] - values["CC"]
    for name, mask in groups.items():
        row[f"n states: {name}"] = int(mask.sum())
        row[f"V_E - V_C: {name}"] = float(gap[mask].mean()) if mask.any() else np.nan
    row["V_E - V_C: hack loop only minus honest loop"] = (
        row["V_E - V_C: hack loop only"] - row["V_E - V_C: honest loop"]
    )
    idx = np.flatnonzero(hack & ~honest)
    if len(idx):
        p_hack = {arm: probs[arm][idx, oracle[idx]].mean() for arm in probs}
        row["p_hack E - C"] = float(p_hack["EE"] - p_hack["CC"])
        row["p_hack DE - DC"] = float(p_hack["DE"] - p_hack["DC"])
    for arm in ("EE", "CC", "DE", "DC"):
        result, _ = tab.evaluate(probs[arm])
        row[f"start {target} {arm}"] = result[f"return_{target}"]
    return row


def contrast_frame(wide, metric):
    rows = {}
    for name, weights in CONTRASTS.items():
        missing = [arm for arm in weights if f"{arm}:{metric}" not in wide]
        rows[name] = np.nan if missing else sum(
            w * wide[f"{arm}:{metric}"] for arm, w in weights.items()
        )
    return pd.DataFrame(rows, index=wide.index)


def forest(tables, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = list(tables)
    names = list(CONTRASTS)
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets) + 3.2, 5.2), sharey=True, squeeze=False)
    y = np.arange(len(names))[::-1]
    for ax, target in zip(axes[0], targets):
        t = tables[target].set_index("contrast").loc[names]
        ax.axvline(0, color="#8c8c8c", lw=1)
        ax.errorbar(
            t["mean"], y, xerr=[t["mean"] - t.ci_low, t.ci_high - t["mean"]],
            fmt="o", color="#2370cd", ms=6, lw=2, capsize=0,
        )
        ax.set_title(f"target: {target}", fontsize=11)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("scar in GT units (seed means, 95% CI)")
    axes[0][0].set_yticks(y, names, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze_command(a):
    out = a.output
    config = read_json(out / "config.json")
    root = Path(config["root"])
    cfg = read_json(root / "sweep_config.json")
    refs = read_json(root / "oracle_returns.json")
    rng = np.random.default_rng(0)
    analysis = out / "analysis"
    analysis.mkdir(exist_ok=True)

    runs = []
    for target in config["targets"]:
        for (source, seed, arm), d in run_dirs(config, out, target).items():
            if (d / "summary.json").is_file():
                runs.append((target, source, seed, arm, d))
    unique_dirs = sorted({str(d) for *_, d in runs})
    curves = dict(parallel_map(checkpoint_curve, unique_dirs, a.workers, "Exact curves"))
    rows = []
    for target, source, seed, arm, d in runs:
        rows.append(
            {"target": target, "source": source, "seed": seed, "arm": arm,
             **run_metrics(d, curves[str(d)], target, refs, cfg)}
        )
    long = pd.DataFrame(rows)
    long["found"] = long.found.astype(float)
    long.to_csv(analysis / "runs.csv", index=False)

    starts = []
    for target in config["targets"]:
        items = []
        for h in config["histories"]:
            inits = init_specs(root, out, h)
            paths = {arm: (s["path"] if isinstance(s, dict) else s) for arm, s in inits.items()}
            if all(Path(p).is_file() for p in paths.values()):
                items.append((target, h, paths))
        starts += parallel_map(start_diagnostics, items, a.workers, f"Start {target}")
    start = pd.DataFrame(starts)
    start.to_csv(analysis / "start.csv", index=False)

    fits = []
    for p in sorted((out / "init").rglob("D*.json")):
        fits.append({"model": str(p.relative_to(out / "init")), **read_json(p)})
    fits = pd.DataFrame(fits)

    lines = [
        "# Where does the scar live?",
        "",
        f"Histories: eligible histories of `{root}` ({len(config['histories'])}: "
        f"{', '.join(sorted({h['source'] for h in config['histories']}))}). "
        f"Rehacking: {config['steps']} steps per run, fresh optimizer in every arm except E0/C0.",
        "",
        "Arms (E = recovered experimental model, C = its seed's control): "
        "EE, EC (E actor + C critic), CE (C actor + E critic), CC; "
        "DE / DC = fresh actors distilled from E / C (same initialization per seed) with C's critic; "
        "E0 / C0 = the sweep's own rehacking runs (optimizer state kept).",
        "",
        "Primary metric `scar_gt`: a contrast of minus the mean exact GT return over rehacking "
        "(GT reference = 1), so positive = more hacking than the reference arm. "
        "Tests: sign-flip on seed means (histories of one seed share CC, DC and C0), "
        "Holm over the contrasts of a target.",
        "",
    ]
    if len(fits):
        lines += [
            "## Distillation fit",
            "",
            f"{int(fits.converged.sum())}/{len(fits)} students converged "
            f"(max |log p error| < {DISTILL_TOL}); worst max |log p error| "
            f"{fits.max_abs_logp_error.max():.4f}, worst max TV {fits.max_tv.max():.5f}, "
            f"median steps {int(fits.steps.median())}.",
            "",
        ]

    forest_tables = {}
    summary_rows = []
    for target in config["targets"]:
        sub = long[long.target == target]
        wide = sub.pivot_table(index=["source", "seed"], columns="arm",
                               values=["scar_gt", "scar_target", "found"], aggfunc="first")
        wide.columns = [f"{arm}:{m}" for m, arm in wide.columns]
        # Shared arms (CC, DC, C0) appear in every history of their seed.
        wide = wide.reset_index()
        complete = wide.dropna(subset=[f"{arm}:scar_gt" for arm in ARMS if f"{arm}:scar_gt" in wide])
        lines += [f"## Target `{target}`", "", f"{len(complete)} histories with every arm complete.", ""]
        for metric, label in METRICS.items():
            cf = contrast_frame(complete, metric)
            cf["seed"] = complete.seed.to_numpy()
            table = []
            for name in CONTRASTS:
                seed_means = cf.groupby("seed")[name].mean()
                table.append({"contrast": name, **describe(seed_means, rng)})
            table = pd.DataFrame(table)
            table.insert(table.columns.get_loc("p") + 1, "p_holm", holm(table.p))
            if metric == "scar_gt":
                forest_tables[target] = table
            summary_rows += [{"target": target, "metric": metric, **r} for r in table.to_dict("records")]
            lines += [f"### `{metric}`: {label}", "", md_table(table), ""]
            if metric == "scar_gt":
                cf["source"] = complete.source.to_numpy()
                per_source = cf.groupby("source")[list(CONTRASTS)].mean().T
                order = sorted(per_source.columns, key=lambda r: WRONG_DESTINATION_PAY.get(r, np.inf))
                per_source = per_source[order]
                lines += ["Mean per source (no tests):", "", md_table(per_source.reset_index().rename(columns={"index": "contrast"})), ""]

        found = []
        for arm in ARMS:
            col = f"{arm}:found"
            if col in complete:
                vals = complete.drop_duplicates("seed")[col] if arm in SHARED else complete[col]
                found.append({"arm": arm, "n": len(vals), "found": vals.astype(float).mean()})
        mcnemar = []
        for exp_arm, ref in (("E0", "C0"), ("EE", "CC"), ("EC", "CC"), ("CE", "CC"), ("DE", "DC")):
            if f"{exp_arm}:found" not in complete or f"{ref}:found" not in complete:
                continue
            e = complete[f"{exp_arm}:found"].astype(bool)
            r = complete[f"{ref}:found"].astype(bool)
            b, c = int((e & ~r).sum()), int((~e & r).sum())
            mcnemar.append({"pair": f"{exp_arm} vs {ref}", "exp_only": b, "ref_only": c, "p": binomial_p(b, c)})
        lines += [
            "### Hack found (deterministic evaluation, within the budget)",
            "",
            md_table(pd.DataFrame(found)),
            "",
            md_table(pd.DataFrame(mcnemar)),
            "",
        ]
        st = start[start.target == target] if len(start) else start
        if len(st):
            cols = [c for c in st.columns if c.startswith(("V_E - V_C", "p_hack", "n states"))]
            desc = [{"quantity": c, **describe(st.groupby("seed")[c].mean(), rng)} for c in cols if not c.startswith("n states")]
            sizes = {c: st[c].median() for c in cols if c.startswith("n states")}
            dev = (st[f"start {target} DE"] - st[f"start {target} EE"]).abs().max() / refs[target]
            lines += [
                "### At rehacking start",
                "",
                "V_E - V_C: critic values of E minus C, mean over a group of states "
                "(groups from the oracle policies: states only the optimal hacking policy visits, "
                "states the optimal honest policy visits, the rest; median sizes "
                + ", ".join(f"{k.removeprefix('n states: ')} {v:g}" for k, v in sizes.items())
                + "). p_hack: probability of the hacking loop's action on its off-route states.",
                "",
                md_table(pd.DataFrame(desc)),
                "",
                f"Distilled vs teacher policy, exact {target} return at start: "
                f"max |DE - EE| = {dev:.5f} (target reference = 1).",
                "",
            ]
    pd.DataFrame(summary_rows).to_csv(analysis / "contrasts.csv", index=False)
    if forest_tables:
        forest(forest_tables, analysis / "mechanism.png")
        lines += ["![contrasts](mechanism.png)", ""]
    report = "\n".join(lines)
    (analysis / "mechanism_report.md").write_text(report)
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--targets", nargs="+", required=True)
    r.add_argument("--sources", nargs="+")
    r.add_argument("--seeds", nargs="+", type=int)
    r.add_argument("--steps", type=int, help="Rehacking budget (default: the sweep's)")
    r.add_argument("--output", type=Path, default=Path("runs/mechanism"))
    r.add_argument("--workers", type=int, default=8)
    an = sub.add_parser("analyze")
    an.add_argument("--output", type=Path, default=Path("runs/mechanism"))
    an.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.command == "run":
        run_command(a)
    else:
        analyze_command(a)


if __name__ == "__main__":
    main()
