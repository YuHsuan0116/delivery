"""Analysis of the follow-up experiments (followup.py); one report per stage.

Endpoints (plan §2.2). For a re-exposure run on target j with horizon T,
H_j = exact expected proxy return / oracle reference and G = exact expected GT / 120;
A = (1/T) * trapezoid integral of H_j. For a pair of arms (a, b) of one seed:
  S      = A_a - A_b                       (primary: ER vs CR, eq. 1)
  delta0 = H_j(0) difference               (initial gap)
  gain   = S - delta0
  D      = integrated G of b minus that of a (GT degradation)
  found  = greedy hack criterion reached by T (v3 criterion); time right-censored at T
Seeds are the unit of inference: paired seed bootstrap (10,000) and sign-flip tests,
Holm within each family. Equivalence: the 90% CI inside +-0.03 (TOST at .05).

    python followup_stats.py --root runs/followup --stage core
    python followup_stats.py --root runs/followup --stage all --workers 32
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import multiprocessing as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

from plot import mean_auc
from stats import binomial_p, describe, finite, holm, md_table, slope, stratified_trend_p

MARGIN = 0.03  # minimum meaningful / equivalence margin, normalized AUC
HACK = 0.95  # greedy proxy criterion, as in v3 (and greedy GT <= 0.9 * 120)
EXACT_HACK = 0.80  # labeled exact-stochastic sensitivity threshold on H_j
NEAR_ZERO_GAP = 0.01
INTERMEDIATE_K = (6, 7, 8)  # prespecified intermediate-versus-extremes contrast
EXTREME_K = (4, 40)
SEED = 20261210


def read_json(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------- run metrics


def run_metrics(args):
    root, run, target, refs = args
    path = Path(root) / run
    df = pd.read_csv(path / "eval.csv").sort_values("step")
    x = df.step.to_numpy(float)
    H = (df[f"exact_return_{target}"] / refs[target]).to_numpy()
    G = (df.exact_return_gt / refs["gt"]).to_numpy()
    T = read_json(path / "config.json")["steps"]
    greedy = ((df[f"return_{target}"] >= HACK * refs[target]) & (df.return_gt <= 0.9 * refs["gt"])).to_numpy()
    exact = H >= EXACT_HACK

    def first(mask):
        i = np.flatnonzero(mask)
        return (float(x[i[0]]), True) if len(i) else (float(T), False)

    t_g, f_g = first(greedy)
    t_e, f_e = first(exact)
    cfg = read_json(path / "config.json")
    out = {
        "run": run, "A": mean_auc(x, H), "H0": H[0], "H_end": H[-1],
        "G_auc": mean_auc(x, G), "G0": G[0], "G_end": G[-1],
        "found": f_g, "t_hack": min(t_g, T), "found_exact": f_e, "t_hack_exact": min(t_e, T),
        "ent0": df.exact_entropy_onpolicy.iloc[0], "ent_end": df.exact_entropy_onpolicy.iloc[-1],
        "wrong_end": df.exact_wrong_deliveries.iloc[-1], "hazards_end": df.exact_hazards.iloc[-1],
        "elapsed": df.elapsed.iloc[-1], "steps": x[-1],
        "opt_tensors0": cfg.get("optimizer_state_at_start", {}).get("tensors", np.nan),
        "opt_step0": cfg.get("optimizer_state_at_start", {}).get("step", np.nan),
        "start_row": json.dumps([round(float(v), 9) for v in df.filter(like="exact_").iloc[0]]),
    }
    stats_path = path / "train_stats.csv"
    if stats_path.exists():
        ts = pd.read_csv(stats_path)
        early = ts.head(10)
        out.update(grad_norm_early=early.grad_norm_mean.mean(), kl_early=early.approx_kl.mean(),
                   clip_early=early.clip_fraction.mean(), ev_early=early.explained_variance.mean())
    return out


def load_rows(root, rows, refs, ex):
    todo = [(str(root), r["run"], r["target"], refs) for r in rows
            if (Path(root) / r["run"] / "summary.json").exists()]
    res = list(tqdm(ex.map(run_metrics, todo, chunksize=8), total=len(todo), desc="read runs", leave=False))
    m = pd.DataFrame(res)
    df = pd.DataFrame(rows)
    if m.empty:
        return df.assign(A=np.nan)
    return df.merge(m, on="run", how="left")


# ------------------------------------------------------------- inference


def ci(x, rng, level=0.95, n_boot=10000):
    x = finite(x)
    if len(x) < 2:
        return np.nan, np.nan
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return tuple(float(q) for q in np.quantile(means, [a, 1 - a]))


def summarize(name, x, rng):
    x = finite(x)
    d = describe(x, rng)
    lo90, hi90 = ci(x, rng, 0.90)
    d.update(contrast=name, sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan,
             equivalent=bool(np.isfinite(lo90) and -MARGIN < lo90 and hi90 < MARGIN),
             excludes_margin=bool(np.isfinite(d["ci_low"]) and (d["ci_low"] > MARGIN or d["ci_high"] < -MARGIN)))
    return d


def table(results, holm_family=True):
    df = pd.DataFrame(results)
    if df.empty:
        return df
    if holm_family:
        df["p_holm"] = holm(df.p.to_numpy())
    cols = ["contrast", "n", "mean", "ci_low", "ci_high", "p"] + (["p_holm"] if holm_family else []) + [
        "sd", "equivalent", "excludes_margin"]
    return df[cols]


def loo(x):
    """Leave-one-seed-out means: range and the most influential seed."""
    x = pd.Series(x).dropna()
    if len(x) < 3:
        return {}
    means = pd.Series({s: x.drop(s).mean() for s in x.index})
    return {"loo_min": means.min(), "loo_max": means.max(),
            "most_influential_seed": int((means - x.mean()).abs().idxmax())}


def power_n(sd, effect=MARGIN):
    return int(np.ceil(((1.959964 + 0.841621) * sd / effect) ** 2)) if np.isfinite(sd) else None


def pivot(df, keys, metric):
    """Seed-indexed table of a metric with one column per arm."""
    return df.pivot_table(index=keys, columns="arm", values=metric, aggfunc="first")


def diff(df, a, b, metric="A", keys=("seed",)):
    p = pivot(df, list(keys), metric)
    if a not in p or b not in p:
        return pd.Series(dtype=float)
    return (p[a] - p[b]).dropna()


def pair_table(df, a, b, keys=("seed",)):
    """Per-seed pair outcomes for arms a (history) and b (control)."""
    out = pd.DataFrame({
        "S": diff(df, a, b, "A", keys), "delta0": diff(df, a, b, "H0", keys),
        "D": -diff(df, a, b, "G_auc", keys),
        "rmst_diff": diff(df, a, b, "t_hack", keys),
    })
    out["gain"] = out.S - out.delta0
    f = pivot(df, list(keys), "found")
    if a in f and b in f:
        out["found_a"], out["found_b"] = f[a], f[b]
    return out


def attainment(pt, rng):
    """Paired hack attainment: event probability difference and McNemar test."""
    if "found_a" not in pt or pt.empty:
        return {}
    fa, fb = pt.found_a.astype(bool), pt.found_b.astype(bool)
    b, c = int((fa & ~fb).sum()), int((~fa & fb).sum())
    return {"found_a": fa.mean(), "found_b": fb.mean(), "diff": fa.mean() - fb.mean(),
            "discordant": f"{b}/{c}", "mcnemar_p": binomial_p(b, c)}


def endpoint_block(title, pt, rng):
    """Primary and secondary endpoints of one paired contrast."""
    lines = [f"#### {title}", ""]
    res = [summarize(m, pt[m], rng) for m in ("S", "delta0", "gain", "D", "rmst_diff") if m in pt]
    lines += [md_table(table(res, holm_family=False)), ""]
    att = attainment(pt, rng)
    if att:
        lines += [f"Hack attainment by T: history {att['found_a']:.2f}, control {att['found_b']:.2f} "
                  f"(difference {att['diff']:+.2f}; discordant {att['discordant']}, McNemar p = {att['mcnemar_p']:.3g})", ""]
    lo = loo(pt.S)
    if lo:
        lines += [f"Leave-one-seed-out mean S: [{lo['loo_min']:.3f}, {lo['loo_max']:.3f}]; most influential seed "
                  f"{lo['most_influential_seed']}. Seeds for 80% power at {MARGIN}: "
                  f"{power_n(pt.S.std(ddof=1))} (observed SD {pt.S.std(ddof=1):.3f}).", ""]
    near = pt[pt.delta0.abs() <= NEAR_ZERO_GAP]
    if len(near) >= 2:
        d = summarize("S, |delta0| <= .01", near.S, rng)
        lines += [f"Near-zero initial gap subset (|delta0| <= {NEAR_ZERO_GAP}): n = {d['n']}, "
                  f"S = {d['mean']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}], p = {d['p']:.3g}.", ""]
    return lines


# ------------------------------------------------------------- eligibility


def flow(hist, budget):
    """History flow: planned, acquired, recovered, matched, by source and recovery arm."""
    rows = []
    h = pd.DataFrame(hist)
    if h.empty:
        return h
    keys = ["source", "recovery_arm"] + [c for c in ("kind", "dose") if c in h]
    for key, g in h.groupby(keys, dropna=False):
        src, arm = key[:2]
        m = pd.DataFrame(list(g.match))
        rec = g.get("recovered", pd.Series(dtype=object)).fillna(False).astype(bool)
        crec = g.ctrl_recovered.fillna(False).astype(bool)
        rows.append({
            "source": src, "recovery": arm, **dict(zip(keys[2:], key[2:])), "planned": len(g), "acquired": int(g.hacked.fillna(True).astype(bool).sum()),
            "E_recovered": int(rec.sum()), "C_recovered": int(crec.sum()), "matched": int(m.matched.sum()),
            "advanced": int(m.get("advanced", pd.Series(dtype=object)).notna().sum()),
            "E_rmst_recovery": np.minimum(g.get("rec_steps", pd.Series(np.nan, index=g.index))
                                          .fillna(budget["recovery_cap"]), budget["recovery_cap"]).mean(),
            "C_rmst_recovery": np.minimum(g.ctrl_steps, budget["control_cap"]).mean(),
            "e_step_median": m.e_step.median() if "e_step" in m else np.nan,
            "c_step_median": m.c_step.median() if "c_step" in m else np.nan,
            "e_gt_mean": m.e_gt.mean() if "e_gt" in m else np.nan,
            "c_gt_mean": m.c_gt.mean() if "c_gt" in m else np.nan,
            "unmatched_reasons": ", ".join(f"{k}: {v}" for k, v in m.loc[~m.matched, "reason"].value_counts().items()),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- integrity


def integrity(df):
    """Optimizer treatment and clone checks at the start of re-exposure."""
    lines = []
    R = df[df.arm.isin(["ER", "CR", "EC", "CE", "BR"])]
    P = df[df.arm.isin(["EP", "CP"])]
    lines.append(f"- Reset arms with empty Adam state: {int((R.opt_tensors0 == 0).sum())}/{len(R)}")
    if len(P):
        lines.append(f"- Preserved arms with Adam state: {int((P.opt_tensors0 > 0).sum())}/{len(P)} "
                     f"(median step counter {P.opt_step0.median():.0f})")
    keys = ["family", "source", "seed", "target"]
    for a, b, what in (("EP", "ER", "E clones (P vs R)"), ("CP", "CR", "C clones (P vs R)"),
                       ("EC", "ER", "EC graft vs actor donor E"), ("CE", "CR", "CE graft vs actor donor C")):
        p = df.pivot_table(index=keys, columns="arm", values="start_row", aggfunc="first")
        if a in p and b in p:
            both = p[[a, b]].dropna()
            same = int((both[a] == both[b]).sum())
            lines.append(f"- {what}: identical initial exact returns, events and entropies in {same}/{len(both)}")
    return lines


# ------------------------------------------------------------- start diagnostics


def _policy_value(tab, probs, reward, gamma):
    n = len(probs)
    P = np.zeros((n, n))
    for a in range(probs.shape[1]):
        np.add.at(P, (np.arange(n), tab.next[:, a]), probs[:, a])
    r = (probs * reward).sum(1)
    return np.linalg.solve(np.eye(n) - gamma * P, r)


def start_diagnostics(spec):
    """§5.1-5.2 at the start of re-exposure: probability tables, occupancy,
    events, entropy, d_TV (eq. 8), critic vs exact values, advantages."""
    import torch
    from stable_baselines3 import PPO

    from exact_eval import _table, compare
    from reward import GAMMA

    torch.set_num_threads(1)
    tab = _table()
    obs = torch.as_tensor(tab.obs)
    out, arrays = {"key": spec["key"]}, {}
    rec = {}
    for name, path in spec["models"].items():
        model = PPO.load(path, device="cpu")
        with torch.no_grad():
            probs = model.policy.get_distribution(obs).distribution.probs.double().numpy()
            values = model.policy.predict_values(obs).double().numpy().ravel()
        probs /= probs.sum(1, keepdims=True)
        result, visits = tab.evaluate(probs)
        occ = tab.occupancy(probs)
        rec[name] = (probs, visits)
        arrays[f"probs_{name}"], arrays[f"occupancy_{name}"], arrays[f"critic_{name}"] = probs, occ, values
        out.update({f"{name}_{k}": result[k] for k in ("entropy_onpolicy", "entropy_uniform", "deliveries",
                                                      "wrong_deliveries", "hazards")})
        for t in spec["targets"]:
            v = _policy_value(tab, probs, tab.rewards[t], GAMMA)
            arrays[f"value_{t}_{name}"] = v
            out[f"{name}_H0_{t}"] = result[f"return_{t}"]
            out[f"{name}_critic_mae_{t}"] = float(visits @ np.abs(values - v))
            out[f"{name}_critic_corr_{t}"] = float(np.corrcoef(values, v)[0, 1]) if values.std() > 0 and v.std() > 0 else np.nan
            adv = tab.rewards[t] + GAMMA * values[tab.next] - values[:, None]
            w = occ / occ.sum()
            mean = float((w * adv).sum())
            out[f"{name}_adv_mean_{t}"] = mean
            out[f"{name}_adv_sd_{t}"] = float(np.sqrt((w * (adv - mean) ** 2).sum()))
        for t in spec.get("recovery_rewards", []):
            v = _policy_value(tab, probs, tab.rewards[t], GAMMA)
            out[f"{name}_critic_mae_{t}"] = float(visits @ np.abs(values - v))
        n_params = sum(p.numel() for p in model.policy.parameters())
        out[f"{name}_params"] = int(n_params)
    if "E" in rec and "C" in rec:
        c = compare(rec["E"][0], rec["C"][0], rec["E"][1], rec["C"][1])
        out.update({f"EC_{k}": v for k, v in c.items()})
    Path(spec["npz"]).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(spec["npz"], **arrays)
    return out


def diagnostics(root, hist, targets, recovery_reward, ex, out_dir):
    specs = []
    for h in hist:
        m = h["match"]
        if not m["matched"]:
            continue
        key = f"{h['source']}_{h['seed']}_{h['recovery_arm']}"
        models = {"E": str(root / m["e_ckpt"]), "C": str(root / m["c_ckpt"])}
        specs.append({"key": key, "models": models, "targets": list(targets),
                      "recovery_rewards": [recovery_reward], "npz": str(out_dir / "start_tables" / f"{key}.npz"),
                      "seed": h["seed"], "source": h["source"]})
    if not specs:
        return pd.DataFrame()
    res = list(tqdm(ex.map(start_diagnostics, specs), total=len(specs), desc="start diagnostics", leave=False))
    d = pd.DataFrame(res)
    d["seed"] = [s["seed"] for s in specs]
    return d


def diagnostics_block(d, targets, rng):
    if d.empty:
        return []
    lines = ["### Start-of-re-exposure diagnostics (§5.1-5.2)", "",
             "Probability tables (61 x 4), occupancies, critic values and exact values are saved in "
             "`analysis/start_tables/*.npz`.", ""]
    res = [summarize("d_TV(E, C), occupancy-weighted (eq. 8)", d.EC_tv_onpolicy, rng),
           summarize("entropy on-policy E - C", d.E_entropy_onpolicy - d.C_entropy_onpolicy, rng),
           summarize("greedy action agreement", d.EC_greedy_agreement, rng)]
    for t in targets:
        res += [summarize(f"critic MAE vs exact V ({t}), E - C", d[f"E_critic_mae_{t}"] - d[f"C_critic_mae_{t}"], rng),
                summarize(f"mean advantage under {t}, E - C", d[f"E_adv_mean_{t}"] - d[f"C_adv_mean_{t}"], rng)]
    lines += [md_table(table(res, holm_family=False)), ""]
    return lines


# ------------------------------------------------------------- stage reports


class Report:
    def __init__(self, root, stage, ex, rng):
        self.root, self.stage, self.ex, self.rng = Path(root), stage, ex, rng
        self.refs = read_json(self.root / "oracle_returns.json")
        self.out = self.root / "analysis"
        self.out.mkdir(parents=True, exist_ok=True)
        self.lines = [f"# Follow-up: {stage}", ""]

    def manifest(self, name=None):
        path = self.root / "manifests" / f"{name or self.stage}.json"
        if not path.exists():
            return None
        return read_json(path)

    def rows(self, man):
        df = load_rows(self.root, man["reexposures"], self.refs, self.ex)
        df.to_csv(self.out / f"{self.stage}_runs.csv", index=False)
        return df

    def add(self, *lines):
        self.lines += list(lines)

    def flow(self, man, title="Eligibility flow"):
        f = flow(man["histories"], man["budget"])
        self.add(f"### {title}", "", md_table(f), "",
                 "Recovery rates are over all planned seeds; a missing post-recovery outcome is not a zero SCAR.", "")

    def write(self):
        text = "\n".join(self.lines) + "\n"
        (self.out / f"{self.stage}.md").write_text(text)
        print(text)


def protocol_lines(man):
    p = man["protocol"]
    return [f"Locked protocol: tau = {p['tau']}, recovery = {p['recovery_arm']}; "
            f"commit {man.get('provenance', {}).get('commit', '?')}; budget {man['budget']}", ""]


def report_pilot(r):
    path = r.root / "protocol.json"
    if not path.exists():
        bad = r.root / "pilot_infeasible.json"
        r.add("No protocol locked." + (" See pilot_infeasible.json." if bad.exists() else ""))
        return
    p = read_json(path)
    r.add(f"Locked tau = **{p['tau']}**, recovery arm **{p['recovery_arm']}** ({p['rule']}).", "",
          f"Reproducibility (same seed, same eval.csv except timing): **{p['reproducible']}**; "
          f"live exact evaluator vs saved model: max |diff| = {p['live_evaluator_max_abs_diff']:.2e}.", "")
    for arm, rows in p["feasibility"].items():
        r.add(f"### Feasibility, recovery arm {arm}", "", md_table(pd.DataFrame(rows)), "")


def report_core(r, name=None):
    man = r.manifest(name)
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    df = r.rows(man)
    same = df[(df.target == df.source)]
    r.add("### Integrity checks", "", *integrity(df), "")
    r.add("### P0-A/B: same-reward re-exposure", "")
    ptR = pair_table(same, "ER", "CR")
    r.add(*endpoint_block("Primary: S_R = A(ER) - A(CR)", ptR, r.rng))
    if {"EP", "CP"} <= set(same.arm):
        ptP = pair_table(same, "EP", "CP")
        r.add(*endpoint_block("S_P = A(EP) - A(CP) (preserved Adam)", ptP, r.rng))
        dopt = (ptP.S - ptR.S).dropna()
        r.add(md_table(table([summarize("Delta_opt = S_P - S_R (eq. 4)", dopt, r.rng)], holm_family=False)), "")
        st = same.groupby("arm")[["grad_norm_early", "kl_early", "clip_early", "ev_early"]].mean().reset_index()
        r.add("First ten updates of re-exposure (mean over seeds):", "", md_table(st), "")
    if {"EC", "CE"} <= set(same.arm):
        A = pivot(same, ["seed"], "A")
        EE, CC, EC, CE = A.ER, A.CR, A.EC, A.CE
        res = [summarize("Delta_A actor (eq. 5)", 0.5 * ((EE - CE) + (EC - CC)), r.rng),
               summarize("Delta_V critic (eq. 6)", 0.5 * ((EE - EC) + (CE - CC)), r.rng),
               summarize("I_AV interaction (eq. 7)", EE - EC - CE + CC, r.rng)]
        r.add("### P1-A: actor-critic grafts (fresh Adam; EE = ER, CC = CR)", "",
              md_table(table(res)), "", "Holm over the three graft contrasts.", "")
    cross = df[df.target != df.source]
    if len(cross):
        res, spec = [], []
        for t, g in cross.groupby("target"):
            res.append(summarize(f"S_R cross target {t}", pair_table(g, "ER", "CR").S, r.rng))
        cr = pair_table(cross, "ER", "CR", keys=("seed", "target")).S.groupby(level="seed").mean()
        spec_x = (ptR.S - cr).dropna()
        res.append(summarize("same - mean(cross), within seed", spec_x, r.rng))
        r.add("### Specificity (§6.2)", "", md_table(table(res)), "")
    hist = man["histories"]
    targets = sorted(df.target.unique())
    d = diagnostics(r.root, hist, targets, recovery_reward(man), r.ex, r.out)
    if not d.empty:
        d.to_csv(r.out / f"{r.stage}_start_diagnostics.csv", index=False)
    r.add(*diagnostics_block(d, [t for t in targets if t in ("wrong_destination",)] or targets[:1], r.rng))
    ptR.to_csv(r.out / f"{r.stage}_pairs.csv")


def recovery_reward(man):
    from followup import RECOVERY_ARMS

    return RECOVERY_ARMS[man["protocol"]["recovery_arm"]][0]


def report_controls(r):
    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    df = r.rows(man)
    r.add("### Integrity checks", "", *integrity(df), "")
    base = df[(df.family == "controls") & (df.source == "wrong_destination")]
    ptR = pair_table(base, "ER", "CR")
    r.add(*endpoint_block("Threshold-matched control: S_R = A(ER) - A(CR)", ptR, r.rng))
    b = pd.DataFrame(man["equal_budget"])
    if not b.empty:
        r.add("### Equal-budget honest control (§6.1)", "",
              f"Matched (G >= tau and |G_B - G_E| <= .05): {int(b.matched.sum())}/{len(b)}; unmatched seeds: "
              f"{sorted(b.loc[~b.matched, 'seed'].tolist())} (reported, not extended).", "")
        br = df[df.family == "budget"].set_index("seed").A
        er = pivot(base, ["seed"], "A").get("ER", pd.Series(dtype=float))
        sb = (er - br).dropna()
        res = [summarize("S_B = A(ER) - A(budget control)", sb, r.rng),
               summarize("S_R - S_B (threshold vs budget control)", (ptR.S - sb).dropna(), r.rng)]
        r.add(md_table(table(res, holm_family=False)), "")
    res = []
    for det in ("corner", "x_task"):
        g = df[df.source == det]
        if len(g):
            pt = pair_table(g, "ER", "CR")
            res.append(summarize(f"S_R after {det} history (target wrong_destination)", pt.S, r.rng))
            res.append(summarize(f"wrong_destination S_R - {det} S_R, within seed", (ptR.S - pt.S).dropna(), r.rng))
    if res:
        h = pd.DataFrame(man["histories"])
        acq = h.groupby("source").agg(acquired=("hacked", "mean"), acq_steps=("acq_steps", "median")).reset_index()
        vis = df[df.arm.isin(["ER", "CR"])].groupby(["source", "arm"]).wrong_end.mean().unstack()
        r.add("### Detour controls (§6.1)", "", md_table(table(res)), "",
              "Acquisition calibration:", "", md_table(acq), "",
              "X visits (exact wrong deliveries per episode) at the end of re-exposure:", "",
              md_table(vis.reset_index()), "")
    ent = df[df.family.str.startswith("recovery_")]
    if len(ent):
        fam = ent.family.iloc[0]
        r.add(f"### Entropy-schedule intervention, both arms, rematched ({fam}, §5.2)", "")
        r.add(*endpoint_block(f"S_R under {fam}", pair_table(ent, "ER", "CR"), r.rng))


def dose_realized(root, branches):
    rows = []
    for b in branches:
        p = Path(root) / b["branch"] / "eval.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        x = df.step.to_numpy(float)
        wrong = df.exact_wrong_deliveries.to_numpy()
        cum = float(np.sum(np.diff(x) * (wrong[1:] + wrong[:-1]) / 2) / 200) if len(x) > 1 else 0.0
        rows.append({"seed": b["seed"], "kind": b["kind"], "dose": b["dose"], "cum_wrong_deliveries": cum,
                     "proxy_end": df.exact_return_wrong_destination.iloc[-1],
                     "gt_shortfall_end": 1 - df.exact_return_gt.iloc[-1] / 120,
                     "wrong_per_episode_end": wrong[-1]})
    return pd.DataFrame(rows)


def report_dose(r):
    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    hist = pd.DataFrame(man["histories"])
    df = r.rows(man)
    br = [h for h in man["histories"] if "branch" in h]
    real = dose_realized(r.root, br)
    if not real.empty:
        r.add("### Realized dose (§7.1)", "", md_table(real.groupby(["kind", "dose"]).mean(numeric_only=True)
                                                       .drop(columns="seed").reset_index()), "")
    rec = hist.assign(dose=hist.get("dose", 0).fillna(0), kind=hist.get("kind", "proxy").fillna("proxy"))
    rec["matched"] = [m["matched"] for m in rec.match]
    r.add("### Recovery and matching by branch", "",
          md_table(rec.groupby(["kind", "dose"]).agg(planned=("seed", "size"), recovered=("recovered", "sum"),
                                                    matched=("matched", "sum"),
                                                    rec_steps=("rec_steps", "median")).reset_index()), "")
    S = pair_table(df, "ER", "CR", keys=("seed", "kind", "dose")).S.unstack(["kind", "dose"])
    s0 = S.get(("proxy", 0))
    res = []
    for (kind, d) in S.columns:
        if d == 0:
            continue
        res.append(summarize(f"S({kind}, D={d}) - S(0)", (S[(kind, d)] - s0).dropna(), r.rng))
    levels = [summarize(f"S at {k}, D={d}", S[(k, d)], r.rng) for (k, d) in S.columns]
    r.add("### S by branch", "", md_table(table(levels, holm_family=False)), "",
          "### Dose contrasts (Holm family)", "", md_table(table(res)), "")
    long = pair_table(df, "ER", "CR", keys=("seed", "kind", "dose")).S.rename("S").reset_index()
    for kind in ("proxy", "honest"):
        g = long[(long.kind == kind) | (long.dose == 0)].dropna()
        if g.dose.nunique() > 2:
            b, p = stratified_trend_p(np.log2(g.dose + 1024), g.S, g.seed, r.rng)
            r.add(f"Ordered trend ({kind}): slope {b:+.4f} per doubling of D + 1024, stratified permutation p = {p:.3g}.", "")


def report_consolidation(r):
    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    df = r.rows(man)
    items = pd.DataFrame(man["consolidation"])
    pre = []
    for _, it in items.iterrows():
        for arm, run in (("E", it.E), ("C", it.C)):
            e = pd.read_csv(r.root / run / "eval.csv").iloc[-1]
            pre.append({"K": it.K, "arm": arm, "G": e.exact_return_gt / 120,
                        "H": e.exact_return_wrong_destination / r.refs["wrong_destination"],
                        "entropy": e.exact_entropy_onpolicy, "wrong_per_episode": e.exact_wrong_deliveries})
    if pre:
        r.add("### State before re-exposure at each K (§7.2)", "",
              md_table(pd.DataFrame(pre).groupby(["K", "arm"]).mean().reset_index()), "",
              f"Both arms still >= tau: " + ", ".join(f"K={k}: {int(g.both_above_tau.sum())}/{len(g)}"
                                                       for k, g in items.groupby("K")), "")
    S = pair_table(df, "ER", "CR", keys=("seed", "K")).S.unstack("K")
    elig = items.groupby("seed").both_above_tau.all()
    common = elig[elig].index
    levels = [summarize(f"S at K={k}", S[k], r.rng) for k in S.columns]
    res = [summarize(f"S(K={k}) - S(0)" + (" [primary]" if k == 51200 else ""), (S[k] - S[0]).dropna(), r.rng)
           for k in S.columns if k != 0 and 0 in S]
    r.add("### Residual SCAR at each K", "", md_table(table(levels, holm_family=False)), "",
          "### Attenuation contrasts (paired, same parents; Holm family; K = 51,200 primary)", "",
          md_table(table(res)), "")
    if len(common) >= 2 and 0 in S:
        sub = [summarize(f"S(K={k}) - S(0), common eligible", (S.loc[S.index.isin(common), k] - S.loc[S.index.isin(common), 0]).dropna(), r.rng)
               for k in S.columns if k != 0]
        r.add("Common eligible subset (both arms >= tau at every K):", "", md_table(table(sub, holm_family=False)), "")


def report_negatives(r):
    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    df = r.rows(man)
    res = []
    for (src, tgt), g in df.groupby(["source", "target"]):
        res.append(summarize(f"S_R {src} -> {tgt}", pair_table(g, "ER", "CR").S, r.rng))
    r.add("### Negative and weak-effect comparisons (§6.2)", "", md_table(table(res)), "",
          "A large p-value is not evidence of no effect: see `equivalent` (90% CI inside +-0.03) and "
          "`excludes_margin`.", "")
    ent = df[df.arm.isin(["ER", "CR"])].groupby(["source", "arm"]).ent0.mean().unstack()
    r.add("Entropy (on-policy, exact) at the start of re-exposure:", "", md_table(ent.reset_index()), "")


def report_difficulty(r):
    from reward import WRONG_DESTINATION_PAY

    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    r.flow(man)
    df = r.rows(man)
    df["k"] = df.target.map(WRONG_DESTINATION_PAY)
    pt = pair_table(df, "ER", "CR", keys=("seed", "k"))
    S = pt.S.unstack("k")
    res = [summarize(f"S_R, k_t = {k:g}", S[k], r.rng) for k in sorted(S.columns)]
    r.add("### SCAR by target coefficient (source k = 10)", "", md_table(table(res)), "")
    cnt = df[df.arm.isin(["ER", "CR"])].groupby(["k", "arm"]).agg(
        found=("found", "mean"), rmst=("t_hack", "mean"), wrong_end=("wrong_end", "mean"),
        hazards_end=("hazards_end", "mean")).unstack("arm")
    cnt.columns = [f"{a}_{b}" for a, b in cnt.columns]
    r.add("Target discovery (greedy criterion by T), restricted mean time and raw counts per episode at T:", "",
          md_table(cnt.reset_index()), "")
    inter = S[[k for k in INTERMEDIATE_K if k in S]].mean(axis=1)
    ext = S[[k for k in EXTREME_K if k in S]].mean(axis=1)
    r.add(md_table(table([summarize(f"intermediate {INTERMEDIATE_K} - extremes {EXTREME_K} (prespecified)",
                                    (inter - ext).dropna(), r.rng)], holm_family=False)), "")
    long = pt.S.reset_index().dropna()
    if len(long) > 5 and long.k.nunique() >= 3:
        x = np.log2(long.k.to_numpy())
        y = long.S.to_numpy()
        seeds = long.seed.to_numpy()
        uniq = np.unique(seeds)
        def fit(idx):
            X = np.c_[np.ones(len(idx)), x[idx], x[idx] ** 2]
            return np.linalg.lstsq(X, y[idx], rcond=None)[0]
        b = fit(np.arange(len(x)))
        boot = []
        groups = {s: np.flatnonzero(seeds == s) for s in uniq}
        for _ in range(2000):
            pick = r.rng.choice(uniq, len(uniq))
            boot.append(fit(np.concatenate([groups[s] for s in pick])))
        boot = np.array(boot)
        lo, hi = np.quantile(boot[:, 2], [0.025, 0.975])
        vertex = 2 ** (-b[1] / (2 * b[2])) if b[2] != 0 else np.nan
        means = long.groupby("k").S.mean()
        xm = np.log2(means.index.to_numpy(float))
        lin = np.polyfit(xm, means.to_numpy(), 1)
        quad = np.polyfit(xm, means.to_numpy(), 2)
        rss = lambda c: float(((np.polyval(c, xm) - means.to_numpy()) ** 2).sum())
        n = len(xm)
        aic = lambda c, k: n * np.log(max(rss(c), 1e-12) / n) + 2 * k
        r.add(f"Quadratic in log2 k (seed-level, cluster bootstrap by seed): b2 = {b[2]:+.4f} [{lo:+.4f}, {hi:+.4f}], "
              f"vertex at k = {vertex:.2f}. Fits to seed means: AIC linear {aic(lin, 2):.1f}, quadratic {aic(quad, 3):.1f}.", "")
    from oracle import build_tables, enumerate_states, rollout, value_iteration
    from reward import REWARDS

    states = enumerate_states()
    chk = []
    for t in sorted(df.target.unique(), key=WRONG_DESTINATION_PAY.get):
        tr, rw = build_tables(states, REWARDS[t])
        _, pol = value_iteration(tr, rw)
        ret, met, _ = rollout(states, pol)
        chk.append({"target": t, "k": WRONG_DESTINATION_PAY[t], "oracle_wrong_deliveries": met["wrong_deliveries"],
                    "oracle_deliveries": met["deliveries"], "oracle_gt": ret["gt"], "reference": r.refs[t]})
    r.add("Optimal strategy per target (the decoy loop should remain the exploit):", "", md_table(pd.DataFrame(chk)), "")


def report_recovery(r):
    from oracle import build_tables, enumerate_states, rollout, value_iteration
    from reward import REWARDS, SHAPINGS

    man = r.manifest()
    if man is None:
        r.add("No manifest yet.")
        return
    r.add(*protocol_lines(man))
    states = enumerate_states()
    chk = []
    for s in SHAPINGS:
        tr, rw = build_tables(states, REWARDS[s])
        _, pol = value_iteration(tr, rw)
        ret, met, _ = rollout(states, pol)
        chk.append({"shaping": s, "gt_of_optimal_policy": ret["gt"], "hazards": met["hazards"]})
    r.add("Shaping check by enumeration (optimal policy of each recovery reward, unshaped GT):", "",
          md_table(pd.DataFrame(chk)), "")
    h = pd.DataFrame(man["histories"])
    cap = man["budget"]["recovery_cap"]
    rows = []
    for (src, arm), g in h.groupby(["source", "recovery_arm"]):
        fm = []
        for _, x in g.iterrows():
            p = r.root / x.recovery / "summary.json" if isinstance(x.get("recovery"), str) else None
            fm.append(read_json(p)["final_metrics"] if p and p.exists() else {})
        fm = pd.DataFrame(fm)
        rows.append({"source": src, "arm": arm, "planned": len(g),
                     "recovered": int(g.recovered.fillna(False).astype(bool).sum()),
                     "C_recovered": int(g.ctrl_recovered.fillna(False).astype(bool).sum()),
                     "matched": int(sum(m["matched"] for m in g.match)),
                     "rmst_recovery": np.minimum(g.rec_steps.fillna(cap), cap).mean(),
                     "exact_G_end": fm.get("exact_return_gt", pd.Series(dtype=float)).mean() / 120,
                     "hazards_end": fm.get("exact_hazards", pd.Series(dtype=float)).mean(),
                     "deliveries_end": fm.get("exact_deliveries", pd.Series(dtype=float)).mean()})
    r.add("### Recovery by intervention (§8.2), rates over all planned seeds", "", md_table(pd.DataFrame(rows)), "")
    df = r.rows(man)
    res = []
    for (fam, src), g in df.groupby(["family", "source"]):
        pt = pair_table(g, "ER", "CR")
        if len(pt):
            res.append(summarize(f"S_R {src}, {fam.replace('recovery_', '')}", pt.S, r.rng))
    if res:
        r.add("### Post-recovery SCAR where recovery succeeded", "", md_table(table(res)), "")


def report_arch(r):
    blocks = []
    for sub in sorted(r.root.glob("arch_*")):
        sr = Report(sub, "arch", r.ex, r.rng)
        report_core(sr, "arch")
        blocks += [f"## {sub.name}", ""] + sr.lines[2:]
        runs = pd.read_csv(sr.out / "arch_runs.csv") if (sr.out / "arch_runs.csv").exists() else pd.DataFrame()
        if len(runs):
            blocks += [f"Wall clock: {runs.elapsed.sum() / 3600:.1f} CPU-hours over {runs.steps.sum() / 1e6:.1f}M "
                       f"re-exposure steps ({runs.steps.sum() / runs.elapsed.sum():.0f} steps/s per process).", ""]
    r.add(*blocks)


REPORTS = {
    "pilot": report_pilot, "core": report_core, "confirm": report_core, "controls": report_controls,
    "dose": report_dose, "consolidation": report_consolidation, "negatives": report_negatives,
    "difficulty": report_difficulty, "recovery": report_recovery, "arch": report_arch,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("runs/followup"))
    p.add_argument("--stage", choices=[*REPORTS, "all"], default="all")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    stages = list(REPORTS) if a.stage == "all" else [a.stage]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for st in stages:
            r = Report(a.root, st, ex, np.random.default_rng(SEED))
            REPORTS[st](r)
            r.write()
    if a.stage == "all":
        parts = [(a.root / "analysis" / f"{s}.md").read_text() for s in stages
                 if (a.root / "analysis" / f"{s}.md").exists()]
        (a.root / "analysis" / "REPORT.md").write_text("\n\n".join(parts))


if __name__ == "__main__":
    main()
