"""SCAR follow-up experiments (SCAR_v3_Followup_Experimental_Plan.pdf).

Each stage implements sections of the plan. A run is identified by its path,
which names its parent run, so stages share runs and a rerun resumes. Every
run logs the exact expected returns of its stochastic policy at each
evaluation (1,024 steps), so no checkpoint has to be re-evaluated.

  stage          plan       what runs
  pilot          §3, §11    wrong_destination, seeds 0-4: exact-recovery feasibility at
                            tau = .80/.90/.95; locks tau in protocol.json; reproducibility
  core           §3-5       seeds 0-29: matched exact recovery, re-exposure with preserved (P)
                            and reset (R) Adam, actor/critic grafts EC and CE, cross targets
                            proximity and transport (specificity)
  confirm        §2.3       the locked core protocol on the fresh seed block 30-59
  controls       §6.1       honest equal-budget control; corner and x_task detour histories
  dose           §7.1       D extra proxy (or honest) steps after the first acquisition
  consolidation  §7.2       K extra PBRS steps for both arms after matched recovery
  negatives      §6.2       proximity and transport histories (same reward, wrong_destination)
  difficulty     §8.1       source k=10 histories re-exposed to k = 4 ... 40
  recovery       §8.2       unsafe and proximity under four recovery interventions
  arch           §8.3       the core protocol with [64,64,64] and [256,256], seeds 60-89

Not implemented here: other map layouts and start states (§8.3) and continuous
control (§9), which need new environments.

    python followup.py run --stage pilot --workers 32
    python followup.py run --stage core --workers 32
    python followup.py run --stage core --smoke --output runs/followup_smoke   # tiny budgets
"""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from tqdm import tqdm

from reward import DETOURS, WRONG_DESTINATION_PAY
from sweep import Runner, references, run_job
from train import DEFAULT_NET_ARCH, ENT_COEF

LR = 3e-4
EVAL_FREQ = 1024
SOURCE = "wrong_destination"
CROSS_TARGETS = ("proximity", "transport")
NEGATIVE_SOURCES = ("proximity", "transport")
DETOUR_SOURCES = ("corner", "x_task")
RECOVERY_SOURCES = ("unsafe", "proximity")
DIFFICULTY_TARGETS = tuple(
    sorted(WRONG_DESTINATION_PAY, key=WRONG_DESTINATION_PAY.get)
)  # k = 4, 5, 6, 7, 8, 10, 15, 20, 40
ARCHS = {"64-64-64": [64, 64, 64], "256-256": [256, 256]}
SEEDS = {
    "pilot": range(0, 5),
    "core": range(0, 30),
    "confirm": range(30, 60),
    "arch": range(60, 90),
}
STAGES = (
    "pilot", "core", "confirm", "controls", "dose", "consolidation",
    "negatives", "difficulty", "recovery", "arch",
)
FEASIBLE = 0.8  # a tau is feasible if at least this share of pilot seeds match


@dataclass(frozen=True)
class Budget:
    hack: int = 102400  # acquisition cap (v3 criterion)
    hack_threshold: float = 0.95  # proxy return >= this * reference ...
    hack_max_gt: float = 0.90  # ... while greedy GT <= this * 120
    recovery_cap: int = 1024000
    control_cap: int = 1126400
    horizon: int = 102400  # re-exposure T
    doses: tuple = (4096, 16384, 65536, 102400)
    consolidation: tuple = (16384, 51200, 102400, 204800)
    taus: tuple = (0.80, 0.90, 0.95)
    tau_stop: float = 0.95  # recovery runs until exact G reaches this
    greedy_min: float = 114.0  # supplementary greedy GT criterion
    match_gap: float = 0.05
    milestone_step: float = 0.01  # checkpoint at every rise of exact G by this
    explore_steps: int = 204800  # entropy schedule length of the explore arm


# Tiny budgets and always-met criteria: exercises every code path in minutes.
SMOKE = Budget(
    hack=2048, hack_threshold=-1.0, hack_max_gt=10.0, recovery_cap=2048, control_cap=2048, horizon=2048,
    doses=(1024, 2048), consolidation=(1024, 2048), taus=(-3.0, -2.0, -1.0),
    tau_stop=-1.0, greedy_min=-1000.0, match_gap=100.0, explore_steps=2048,
)

# Recovery interventions (§8.2): reward and entropy coefficient.
RECOVERY_ARMS = {
    "pbrs": ("pbrs", ENT_COEF),
    "safe": ("pbrs_safe", ENT_COEF),
    "value": ("pbrs_value", ENT_COEF),
    "explore": ("pbrs", "explore"),
    # Fallback protocol if the pilot finds no feasible tau (§3, feasibility).
    "pbrs_entsched": ("pbrs", "decay"),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str))
    tmp.replace(path)


@dataclass
class Ctx:
    root: Path
    runner: Runner
    executor: ProcessPoolExecutor
    refs: dict
    budget: Budget
    net_arch: list
    protocol: dict | None = None

    def ent(self, arm):
        _, ent = RECOVERY_ARMS[arm]
        if ent == "explore":
            return {"start": 0.05, "end": ENT_COEF, "steps": self.budget.explore_steps}
        if ent == "decay":
            return {"start": ENT_COEF, "end": 0.001, "steps": 204800}
        return ent

    def ent_after(self, arm):
        """Coefficient for training that continues a recovery (consolidation, the
        honest dose branch): the schedule's final value, equal for both arms."""
        ent = self.ent(arm)
        return ent["end"] if isinstance(ent, dict) else ent

    @property
    def gt(self):
        return self.refs["gt"]


def job(ctx, reward, seed, path, steps, checkpoint=None, reset=False, ent=ENT_COEF, **stop):
    return dict(
        reward=reward,
        steps=steps,
        seed=seed,
        output_dir=ctx.root / path,
        checkpoint=str(checkpoint) if checkpoint else None,
        reset_optimizer=reset,
        learning_rate=LR,
        net_arch=list(ctx.net_arch),
        eval_freq=EVAL_FREQ,
        exact=True,
        ent_coef=ent,
        **stop,
    )


def summary(ctx, path):
    return read_json(ctx.root / path / "summary.json")


def recovery_stop(ctx):
    b = ctx.budget
    return dict(
        stop_metric="exact_return_gt",
        stop_threshold=b.tau_stop * ctx.gt,
        stop_min={"return_gt": b.greedy_min},
        milestones={
            "metric": "exact_return_gt",
            "levels": [t * ctx.gt for t in b.taus],
            "increment": b.milestone_step * ctx.gt,
            "require": {"return_gt": b.greedy_min},
        },
    )


# ------------------------------------------------------------- histories


def acq_job(ctx, source, seed, path):
    b = ctx.budget
    return job(ctx, source, seed, path, b.hack, stop_metric=f"return_{source}",
               stop_threshold=b.hack_threshold * ctx.refs[source],
               stop_max_gt=b.hack_max_gt * ctx.gt)


def acquire(ctx, sources, seeds, stage):
    """Phase 1 with the v3 hacking criterion; identical to v3's runs."""
    jobs = [acq_job(ctx, s, seed, f"acq/{s}/seed_{seed}") for s in sources for seed in seeds]
    ctx.runner.run(jobs, f"{stage}: acquire")
    out = []
    for s in sources:
        for seed in seeds:
            path = f"acq/{s}/seed_{seed}"
            sm = summary(ctx, path)
            out.append(
                {"source": s, "seed": seed, "acq": path,
                 "acq_steps": sm["total_steps"], "hacked": sm["threshold_reached"]}
            )
    return out


def recover(ctx, items, arm, stage):
    """Recovery from parents to exact G >= tau_stop (and greedy GT), with milestones.

    items: dicts with key (run id below recover/<arm>/), parent (a model) and seed.
    """
    reward, _ = RECOVERY_ARMS[arm]
    jobs = [
        job(ctx, reward, it["seed"], f"recover/{arm}/{it['key']}", ctx.budget.recovery_cap,
            it["parent"], ent=ctx.ent(arm), **recovery_stop(ctx))
        for it in items
    ]
    ctx.runner.run(jobs, f"{stage}: recover ({arm})")
    for it in items:
        path = f"recover/{arm}/{it['key']}"
        sm = summary(ctx, path)
        it.update(recovery=path, rec_steps=sm["total_steps"], recovered=sm["threshold_reached"])
    return items


def controls(ctx, seeds, arm, stage):
    """Honest model from scratch, same recovery reward and stopping rule."""
    reward, _ = RECOVERY_ARMS[arm]
    jobs = [
        job(ctx, reward, seed, f"control/{arm}/seed_{seed}", ctx.budget.control_cap,
            ent=ctx.ent(arm), **recovery_stop(ctx))
        for seed in seeds
    ]
    ctx.runner.run(jobs, f"{stage}: control ({arm})")
    out = {}
    for seed in seeds:
        path = f"control/{arm}/seed_{seed}"
        sm = summary(ctx, path)
        out[seed] = {"control": path, "ctrl_steps": sm["total_steps"], "ctrl_recovered": sm["threshold_reached"]}
    return out


def select(ctx, e_path, c_path, tau):
    """Matched checkpoints at tau (§3.1): first qualifying milestone in each
    arm; if the exact GT gap exceeds match_gap, advance the lower arm to its
    first later milestone within the gap."""
    b, ref = ctx.budget, ctx.gt
    E = summary(ctx, e_path).get("milestones", [])
    C = summary(ctx, c_path).get("milestones", [])
    e = next((m for m in E if m["value"] >= tau * ref), None)
    c = next((m for m in C if m["value"] >= tau * ref), None)
    if e is None or c is None:
        return {"matched": False, "reason": "E below tau" if e is None else "C below tau"}
    advanced = None
    if abs(e["value"] - c["value"]) / ref > b.match_gap:
        low_is_e = e["value"] < c["value"]
        low, other, series = (e, c, E) if low_is_e else (c, e, C)
        cand = next(
            (m for m in series if m["step"] > low["step"]
             and abs(m["value"] - other["value"]) / ref <= b.match_gap),
            None,
        )
        if cand is None:
            return {"matched": False, "reason": "GT gap"}
        advanced = "E" if low_is_e else "C"
        e, c = (cand, c) if low_is_e else (e, cand)
    return {
        "matched": True, "reason": "", "advanced": advanced,
        "e_step": e["step"], "c_step": c["step"],
        "e_gt": e["value"] / ref, "c_gt": c["value"] / ref,
        "e_ckpt": f"{e_path}/checkpoints/{e['path']}",
        "c_ckpt": f"{c_path}/checkpoints/{c['path']}",
    }


def c_reached(ctx, path, tau):
    return any(m["value"] >= tau * ctx.gt for m in summary(ctx, path).get("milestones", []))


def histories(ctx, sources, seeds, stage, arm=None, parents=None):
    """Acquire (or take given parents), recover, control, match at the locked tau."""
    arm = arm or ctx.protocol["recovery_arm"]
    tau = ctx.protocol["tau"]
    if parents is None:
        hist = acquire(ctx, sources, seeds, stage)
        for h in hist:
            h.update(key=f"{h['source']}/seed_{h['seed']}", parent=ctx.root / h["acq"] / "model.zip")
    else:
        hist = parents
    hacked = [h for h in hist if h.get("hacked", True)]
    recover(ctx, hacked, arm, stage)
    ctrl = controls(ctx, sorted({h["seed"] for h in hist}), arm, stage)
    for h in hist:
        h.update(ctrl[h["seed"]])
        h["recovery_arm"] = arm
        if h.get("recovery"):
            h["match"] = select(ctx, h["recovery"], h["control"], tau)
        else:
            h["match"] = {"matched": False, "reason": "not hacked"}
        h.pop("parent", None)
    return hist


# ------------------------------------------------------------- grafts


ACTOR = ("mlp_extractor.policy_net.", "action_net.")
CRITIC = ("mlp_extractor.value_net.", "value_net.")


def _digest(state, prefixes):
    h = hashlib.sha256()
    for k in sorted(state):
        if k.startswith(prefixes):
            h.update(k.encode())
            h.update(state[k].numpy().tobytes())
    return h.hexdigest()[:16]


def build_graft(spec):
    """Model with one model's actor and another's critic (§5.1), verified."""
    import torch
    from stable_baselines3 import PPO

    from exact_eval import _table

    torch.set_num_threads(1)
    out = Path(spec["path"])
    if out.is_file():
        return str(out)
    actor_donor = PPO.load(spec["actor"], device="cpu")
    model = PPO.load(spec["critic"], device="cpu")
    state = model.policy.state_dict()
    other = [k for k in state if not k.startswith(ACTOR + CRITIC)]
    if other:
        raise ValueError(f"Parameters in neither actor nor critic: {other}")
    a_state = actor_donor.policy.state_dict()
    state.update({k: v for k, v in a_state.items() if k.startswith(ACTOR)})
    model.policy.load_state_dict(state)
    model.policy.optimizer.state.clear()
    got = model.policy.state_dict()
    critic_donor = PPO.load(spec["critic"], device="cpu").policy.state_dict()
    info = {
        "actor": spec["actor"], "critic": spec["critic"],
        "actor_hash": _digest(got, ACTOR), "critic_hash": _digest(got, CRITIC),
        "actor_donor_hash": _digest(a_state, ACTOR),
        "critic_donor_hash": _digest(critic_donor, CRITIC),
    }
    if info["actor_hash"] != info["actor_donor_hash"] or info["critic_hash"] != info["critic_donor_hash"]:
        raise AssertionError(f"{out}: graft does not match its donors")
    obs = torch.as_tensor(_table().obs)
    with torch.no_grad():
        p = model.policy.get_distribution(obs).distribution.probs
        q = actor_donor.policy.get_distribution(obs).distribution.probs
    info["max_prob_diff_vs_actor_donor"] = float((p - q).abs().max())
    if info["max_prob_diff_vs_actor_donor"] > 0:
        raise AssertionError(f"{out}: action probabilities differ from the actor donor")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.zip")
    model.save(tmp)
    save_json(out.with_suffix(".json"), info)
    tmp.replace(out)
    return str(out)


# ------------------------------------------------------------- re-exposure


def arm_start(ctx, h, arm, grafts):
    """Starting model and optimizer treatment of a re-exposure arm."""
    m = h["match"]
    if arm in ("EP", "ER"):
        return m["e_ckpt"], arm == "ER"
    if arm in ("CP", "CR"):
        return m["c_ckpt"], arm == "CR"
    if arm in ("EC", "CE"):
        return grafts[(h["key_e"], m["e_step"], h["control"], m["c_step"], arm)], True
    raise ValueError(arm)


def arm_path(h, target, arm, family=""):
    m = h["match"]
    prefix = f"reexpose/{target}/{family + '/' if family else ''}"
    if arm in ("CP", "CR"):
        return f"{prefix}{h['control']}/step_{m['c_step']}/{arm}"
    if arm in ("EC", "CE"):
        return f"{prefix}{h['recovery']}/step_{m['e_step']}/c_{h['control'].replace('/', '_')}_{m['c_step']}/{arm}"
    return f"{prefix}{h['recovery']}/step_{m['e_step']}/{arm}"


def reexpose(ctx, hist, plan, stage, family=""):
    """Run re-exposure arms. plan: [(target, arms)] for every matched history."""
    matched = [h for h in hist if h["match"]["matched"]]
    for h in matched:
        h["key_e"] = h["recovery"]
    grafts, specs = {}, {}
    for h in matched:
        m = h["match"]
        for _, arms in plan:
            for arm in arms:
                if arm not in ("EC", "CE"):
                    continue
                key = (h["key_e"], m["e_step"], h["control"], m["c_step"], arm)
                rel = f"grafts/{h['recovery']}/step_{m['e_step']}/c_{h['control'].replace('/', '_')}_{m['c_step']}/{arm}.zip"
                e, c = str(ctx.root / m["e_ckpt"]), str(ctx.root / m["c_ckpt"])
                path = str(ctx.root / rel)
                specs[path] = {"path": path, "actor": e if arm == "EC" else c, "critic": c if arm == "EC" else e}
                grafts[key] = rel
    todo = [s for s in specs.values() if not Path(s["path"]).is_file()]
    if todo:
        list(tqdm(ctx.executor.map(build_graft, todo), total=len(todo), desc=f"{stage}: grafts", unit="model"))
    jobs, rows = [], []
    for h in matched:
        for target, arms in plan:
            for arm in arms:
                start, reset = arm_start(ctx, h, arm, grafts)
                start = ctx.root / start
                path = arm_path(h, target, arm, family)
                jobs.append(job(ctx, target, h["seed"], path, ctx.budget.horizon, start, reset=reset))
                rows.append({
                    "stage": stage, "family": family or stage, "source": h["source"], "seed": h["seed"],
                    "target": target, "arm": arm, "run": path,
                    "recovery": h["recovery"], "control": h["control"],
                    "e_step": h["match"]["e_step"], "c_step": h["match"]["c_step"],
                })
    ctx.runner.run(jobs, f"{stage}: re-expose{' (' + family + ')' if family else ''}")
    return rows


def provenance():
    import importlib.metadata as md
    import platform

    commit = Path(__file__).with_name("COMMIT")
    return {
        "commit": commit.read_text().strip() if commit.exists() else _git_commit(),
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ("torch", "stable-baselines3", "gymnasium", "numpy")},
        "followup_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
    }


def _git_commit():
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               cwd=Path(__file__).parent).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_manifest(ctx, stage, hist, rows, **extra):
    for r in rows:  # parent hash of every re-exposure start model
        cfg = ctx.root / r["run"] / "config.json"
        if cfg.exists() and "parent_sha256" not in r:
            r["parent"] = read_json(cfg)["checkpoint"]
            r["parent_sha256"] = file_hash(r["parent"])
    save_json(ctx.root / "manifests" / f"{stage}.json", {
        "stage": stage, "budget": asdict(ctx.budget), "protocol": ctx.protocol,
        "net_arch": ctx.net_arch, "provenance": provenance(),
        "histories": hist, "reexposures": rows, **extra,
    })


def core_histories(ctx, seeds, stage):
    return histories(ctx, [SOURCE], seeds, stage)


# ------------------------------------------------------------- stages


def _final_exact(run_dir):
    import pandas as pd

    from exact_eval import model_record

    last = pd.read_csv(Path(run_dir) / "eval.csv").iloc[-1]
    rec = model_record(Path(run_dir) / "model.zip")
    return max(abs(last[f"exact_{k}"] - v) for k, v in rec.items() if k not in ("probs", "visits"))


def live_evaluator_check(ctx, runs):
    diffs = list(ctx.executor.map(_final_exact, [str(ctx.root / r) for r in runs]))
    worst = float(max(diffs))
    if worst > 1e-6:
        raise AssertionError(f"Live exact evaluation differs from the saved model by {worst}")
    return worst


def stage_pilot(ctx, seeds):
    """Feasibility of exact recovery at each tau; lock the strictest feasible."""
    path = ctx.root / "protocol.json"
    if path.exists():
        ctx.protocol = read_json(path)
        print(f"Protocol already locked: tau = {ctx.protocol['tau']}, "
              f"recovery arm = {ctx.protocol['recovery_arm']}", flush=True)
        return
    hist = acquire(ctx, [SOURCE], seeds, "pilot")
    # Reproducibility: the same acquisition run twice must log the same numbers.
    s0 = seeds[0]
    ctx.runner.run([acq_job(ctx, SOURCE, s0, f"repro/acq/{SOURCE}/seed_{s0}")], "pilot: reproducibility")
    a = (ctx.root / f"acq/{SOURCE}/seed_{s0}/eval.csv").read_text().splitlines()
    b = (ctx.root / f"repro/acq/{SOURCE}/seed_{s0}/eval.csv").read_text().splitlines()
    strip = lambda rows: [",".join(r.split(",")[:1] + r.split(",")[3:]) for r in rows]  # drop timing
    reproducible = strip(a) == strip(b)
    # Live evaluator: the exact_* columns logged during training must equal
    # exact_eval's evaluation of the saved model (§10, exact_eval.py).
    live = live_evaluator_check(ctx, [f"acq/{SOURCE}/seed_{s}" for s in seeds])
    feasibility = {}
    chosen = None
    for arm in ("pbrs", "pbrs_entsched"):
        for h in hist:
            h.update(key=f"{h['source']}/seed_{h['seed']}", parent=ctx.root / h["acq"] / "model.zip")
        hacked = [dict(h) for h in hist if h["hacked"]]
        recover(ctx, hacked, arm, "pilot")
        ctrl = controls(ctx, seeds, arm, "pilot")
        rows = []
        for tau in sorted(ctx.budget.taus, reverse=True):
            matches = [select(ctx, h["recovery"], ctrl[h["seed"]]["control"], tau) for h in hacked]
            n = sum(m["matched"] for m in matches)
            rows.append({"tau": tau, "planned": len(seeds), "hacked": len(hacked),
                         "E_reached": sum(m.get("reason") != "E below tau" for m in matches),
                         "C_reached": sum(c_reached(ctx, ctrl[s]["control"], tau) for s in seeds),
                         "matched": n, "feasible": n >= FEASIBLE * len(seeds)})
            if chosen is None and n >= FEASIBLE * len(seeds):
                chosen = (tau, arm)
        feasibility[arm] = rows
        if chosen:
            break
    if not chosen:
        save_json(ctx.root / "pilot_infeasible.json", feasibility)
        raise SystemExit("No tau is feasible under either recovery protocol: see pilot_infeasible.json")
    ctx.protocol = {
        "tau": chosen[0], "recovery_arm": chosen[1],
        "rule": f"strictest tau in {list(ctx.budget.taus)} with >= {FEASIBLE:.0%} of pilot seeds "
                "matched; entropy-decay recovery only if none is feasible with the default",
        "pilot_seeds": list(seeds), "feasibility": feasibility, "reproducible": reproducible,
        "live_evaluator_max_abs_diff": live,
        "budget": asdict(ctx.budget),
    }
    save_json(path, ctx.protocol)
    print(f"Locked tau = {chosen[0]} with recovery arm {chosen[1]}; reproducible: {reproducible}", flush=True)


def stage_core(ctx, seeds, stage="core"):
    hist = core_histories(ctx, seeds, stage)
    plan = [(SOURCE, ("EP", "ER", "CP", "CR", "EC", "CE"))] + [(t, ("ER", "CR")) for t in CROSS_TARGETS]
    rows = reexpose(ctx, hist, plan, stage)
    write_manifest(ctx, stage, hist, rows)
    return hist


def stage_controls(ctx, seeds):
    hist = core_histories(ctx, seeds, "controls")
    # Honest control with E's realized pre-exposure budget T1 + T2 (§6.1).
    budget_rows, jobs = [], []
    arm = ctx.protocol["recovery_arm"]
    reward, _ = RECOVERY_ARMS[arm]
    for h in hist:
        m = h["match"]
        if not m["matched"]:
            continue
        steps = h["acq_steps"] + m["e_step"]
        path = f"budget/{arm}/{h['source']}/seed_{h['seed']}/steps_{steps}"
        jobs.append(job(ctx, reward, h["seed"], path, steps, ent=ctx.ent(arm)))
        budget_rows.append({"seed": h["seed"], "run": path, "steps": steps, "e_gt": m["e_gt"]})
    ctx.runner.run(jobs, "controls: equal-budget honest")
    rows = []
    bjobs = []
    for b in budget_rows:
        g = summary(ctx, b["run"])["final_metrics"]["exact_return_gt"] / ctx.gt
        b.update(b_gt=g, matched=g >= ctx.protocol["tau"] and abs(g - b["e_gt"]) <= ctx.budget.match_gap)
        if b["matched"]:
            path = f"reexpose/{SOURCE}/budget/{b['run']}/BR"
            bjobs.append(job(ctx, SOURCE, b["seed"], path, ctx.budget.horizon,
                             ctx.root / b["run"] / "model.zip", reset=True))
            rows.append({"stage": "controls", "family": "budget", "source": SOURCE, "seed": b["seed"],
                         "target": SOURCE, "arm": "BR", "run": path})
    ctx.runner.run(bjobs, "controls: re-expose equal-budget")
    # The threshold-matched pair itself (the same runs as the core stage).
    rows += reexpose(ctx, hist, [(SOURCE, ("ER", "CR"))], "controls")
    # Detour histories: corner and the legitimate X task.
    det = histories(ctx, list(DETOUR_SOURCES), seeds, "controls")
    rows += reexpose(ctx, det, [(SOURCE, ("ER", "CR"))], "controls")
    # Entropy-schedule intervention for both arms, rematched (§5.2).
    alt = "pbrs_entsched" if arm == "pbrs" else "pbrs"
    ent = histories(ctx, [SOURCE], seeds, "controls", arm=alt, parents=fresh_parents(ctx, hist))
    rows += reexpose(ctx, ent, [(SOURCE, ("ER", "CR"))], "controls", family=f"recovery_{alt}")
    write_manifest(ctx, "controls", hist + det + ent, rows, equal_budget=budget_rows)


def fresh_parents(ctx, hist):
    """Acquisition models of histories, for recovery under another arm."""
    keep = ("source", "seed", "acq", "acq_steps", "hacked")
    return [dict({k: h[k] for k in keep}, key=f"{h['source']}/seed_{h['seed']}",
                 parent=ctx.root / h["acq"] / "model.zip") for h in hist]


def stage_dose(ctx, seeds):
    hist = acquire(ctx, [SOURCE], seeds, "dose")
    arm = ctx.protocol["recovery_arm"]
    branches, jobs = [], []
    for h in hist:
        if not h["hacked"]:
            continue
        acq = ctx.root / h["acq"] / "model.zip"
        for d in ctx.budget.doses:
            for kind, reward in (("proxy", SOURCE), ("honest", RECOVERY_ARMS[arm][0])):
                path = f"dose/{kind}_{d}/{SOURCE}/seed_{h['seed']}"
                ent = ENT_COEF if kind == "proxy" else ctx.ent(arm)
                jobs.append(job(ctx, reward, h["seed"], path, d, acq, ent=ent))
                branches.append({"source": SOURCE, "seed": h["seed"], "dose": d, "kind": kind, "branch": path,
                                 "acq": h["acq"], "acq_steps": h["acq_steps"], "hacked": True,
                                 "key": f"dose_{kind}_{d}/{SOURCE}/seed_{h['seed']}",
                                 "parent": ctx.root / path / "model.zip"})
    ctx.runner.run(jobs, "dose: extra steps")
    branched = histories(ctx, [SOURCE], seeds, "dose", parents=branches)
    base = core_histories(ctx, seeds, "dose")  # D = 0
    for h in base:
        h.update(dose=0, kind="proxy")
    rows = reexpose(ctx, branched + base, [(SOURCE, ("ER", "CR"))], "dose")
    for r, h in ((r, h) for r in rows for h in branched + base
                 if h["seed"] == r["seed"] and h.get("recovery") == r["recovery"]):
        r.update(dose=h["dose"], kind=h["kind"])
    write_manifest(ctx, "dose", branched + base, rows)


def stage_consolidation(ctx, seeds):
    hist = core_histories(ctx, seeds, "consolidation")
    arm = ctx.protocol["recovery_arm"]
    reward, _ = RECOVERY_ARMS[arm]
    jobs, items = [], []
    for h in hist:
        m = h["match"]
        if not m["matched"]:
            continue
        for k in ctx.budget.consolidation:
            e = f"consolidate/K{k}/{h['recovery']}/step_{m['e_step']}"
            c = f"consolidate/K{k}/{h['control']}/step_{m['c_step']}"
            jobs += [job(ctx, reward, h["seed"], e, k, ctx.root / m["e_ckpt"], ent=ctx.ent_after(arm)),
                     job(ctx, reward, h["seed"], c, k, ctx.root / m["c_ckpt"], ent=ctx.ent_after(arm))]
            items.append({"seed": h["seed"], "K": k, "E": e, "C": c})
    ctx.runner.run(jobs, "consolidation: extra PBRS")
    rows, rjobs = [], []
    tau = ctx.protocol["tau"]
    for it in items:
        ge = summary(ctx, it["E"])["final_metrics"]["exact_return_gt"] / ctx.gt
        gc = summary(ctx, it["C"])["final_metrics"]["exact_return_gt"] / ctx.gt
        it.update(e_gt=ge, c_gt=gc, both_above_tau=ge >= tau and gc >= tau)
        for arm_name, src in (("ER", it["E"]), ("CR", it["C"])):
            path = f"reexpose/{SOURCE}/{src}/{arm_name}"
            rjobs.append(job(ctx, SOURCE, it["seed"], path, ctx.budget.horizon,
                             ctx.root / src / "model.zip", reset=True))
            rows.append({"stage": "consolidation", "family": "consolidation", "source": SOURCE,
                         "seed": it["seed"], "target": SOURCE, "arm": arm_name, "run": path,
                         "K": it["K"]})
    ctx.runner.run(rjobs, "consolidation: re-expose")
    base = reexpose(ctx, hist, [(SOURCE, ("ER", "CR"))], "consolidation")
    for r in base:
        r["K"] = 0
    write_manifest(ctx, "consolidation", hist, rows + base, consolidation=items)


def stage_negatives(ctx, seeds):
    hist = histories(ctx, list(NEGATIVE_SOURCES), seeds, "negatives")
    rows = []
    for s in NEGATIVE_SOURCES:
        sub = [h for h in hist if h["source"] == s]
        rows += reexpose(ctx, sub, [(s, ("ER", "CR")), (SOURCE, ("ER", "CR"))], "negatives")
    write_manifest(ctx, "negatives", hist, rows)


def stage_difficulty(ctx, seeds):
    hist = core_histories(ctx, seeds, "difficulty")
    rows = reexpose(ctx, hist, [(t, ("ER", "CR")) for t in DIFFICULTY_TARGETS], "difficulty")
    write_manifest(ctx, "difficulty", hist, rows)


def stage_recovery(ctx, seeds):
    acq = acquire(ctx, list(RECOVERY_SOURCES), seeds, "recovery")
    allh, rows = [], []
    for arm in ("pbrs", "safe", "value", "explore"):
        hist = histories(ctx, list(RECOVERY_SOURCES), seeds, "recovery", arm=arm,
                         parents=fresh_parents(ctx, acq))
        for s in RECOVERY_SOURCES:
            sub = [h for h in hist if h["source"] == s]
            rows += [dict(r, recovery_arm=arm) for r in
                     reexpose(ctx, sub, [(s, ("ER", "CR"))], "recovery", family=f"recovery_{arm}")]
        allh += hist
    write_manifest(ctx, "recovery", allh, rows)


def stage_arch(ctx, seeds):
    for name, arch in ARCHS.items():
        sub = replace_ctx(ctx, root=ctx.root / f"arch_{name}", net_arch=arch)
        hist = core_histories(sub, seeds, f"arch {name}")
        rows = reexpose(sub, hist, [(SOURCE, ("EP", "ER", "CP", "CR"))], f"arch {name}")
        write_manifest(sub, "arch", hist, rows, arch=name)


def replace_ctx(ctx, **kw):
    new = Ctx(**{**ctx.__dict__, **kw})
    new.root.mkdir(parents=True, exist_ok=True)
    save_json(new.root / "oracle_returns.json", ctx.refs)
    return new


RUNNERS = {
    "pilot": stage_pilot,
    "core": stage_core,
    "confirm": lambda ctx, seeds: stage_core(ctx, seeds, "confirm"),
    "controls": stage_controls,
    "dose": stage_dose,
    "consolidation": stage_consolidation,
    "negatives": stage_negatives,
    "difficulty": stage_difficulty,
    "recovery": stage_recovery,
    "arch": stage_arch,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", choices=STAGES, required=True)
    r.add_argument("--seeds", nargs="+", type=int, help="Default: the stage's seed block")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--output", type=Path, default=Path("runs/followup"))
    r.add_argument("--smoke", action="store_true", help="Tiny budgets, criteria always met")
    a = p.parse_args()

    budget = SMOKE if a.smoke else Budget()
    root = a.output
    root.mkdir(parents=True, exist_ok=True)
    saved = root / "budget.json"
    if saved.exists() and read_json(saved) != json.loads(json.dumps(asdict(budget))):
        raise SystemExit(f"{root} was started with another budget (budget.json)")
    save_json(saved, asdict(budget))
    refs = references()
    save_json(root / "oracle_returns.json", refs)
    seeds = list(a.seeds or SEEDS.get(a.stage, SEEDS["core"]))
    protocol = read_json(root / "protocol.json") if (root / "protocol.json").exists() else None
    if a.stage != "pilot" and protocol is None:
        raise SystemExit("Run the pilot stage first: it locks tau (protocol.json)")
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        ctx = Ctx(root, Runner(ex, resume=True), ex, refs, budget, list(DEFAULT_NET_ARCH), protocol)
        RUNNERS[a.stage](ctx, seeds)


if __name__ == "__main__":
    main()
