"""History-level statistics for the SCAR experiments.

A history is one (source, seed): all of its rehacking pairs start from the same
recovered model, so pairs are not independent. Every test below treats the
history as the unit; pooled tests average within a seed first, because
histories with the same seed can share a control. p-values come from exact or
Monte Carlo sign-flip tests (paired differences) or from stratified label
permutations (trends); per-source tests of one hypothesis form a family and are
Holm-corrected.

    python stats.py history  --root runs/v3/main/all
    python stats.py compare  --factor consolidation_steps --roots R0 R1 R2
    python stats.py compare  --factor hack_dose --roots R0 R1 R2 R3
    python stats.py baseline --baseline runs/v3/base_pbrs/baseline --root R
    python stats.py difficulty --root runs/difficulty/all

Each command prints a Markdown report and writes it under <root>/analysis.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from plot import pair_table, sweep_rewards
from reward import DETOURS, WRONG_DESTINATION_PAY

N_PERM = 20000
N_BOOT = 10000


def read_json(path):
    return json.loads(Path(path).read_text())


def finite(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def sign_flip_p(x, rng, n_perm=N_PERM):
    """Two-sided p-value for mean(x) != 0 under symmetric sign flips."""
    x = finite(x)
    n = len(x)
    if n < 2 or not np.any(x):
        return np.nan if n < 2 else 1.0
    observed = abs(x.mean()) - 1e-12
    if n <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
        return float(np.mean(np.abs(signs @ x / n) >= observed))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    hits = np.sum(np.abs(signs @ x / n) >= observed)
    return float((1 + hits) / (n_perm + 1))


def bootstrap_ci(x, rng, n_boot=N_BOOT):
    x = finite(x)
    if len(x) < 2:
        return np.nan, np.nan
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(float(q) for q in np.quantile(means, [0.025, 0.975]))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact test for the table [[a, b], [c, d]]."""
    row1, col1, n = a + b, a + c, a + b + c + d

    def prob(k):
        return math.comb(col1, k) * math.comb(n - col1, row1 - k) / math.comb(n, row1)

    lo, hi = max(0, row1 - (n - col1)), min(row1, col1)
    observed = prob(a)
    return float(
        min(1.0, sum(prob(k) for k in range(lo, hi + 1) if prob(k) <= observed * (1 + 1e-9)))
    )


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x = x - x.mean()
    return float((x @ (y - y.mean())) / (x @ x)) if x @ x > 0 else np.nan


def stratified_trend_p(x, y, strata, rng, n_perm=N_PERM):
    """Permute x within each stratum; two-sided p for the slope of y on x."""
    x, y, strata = np.asarray(x, float), np.asarray(y, float), np.asarray(strata)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, strata = x[ok], y[ok], strata[ok]
    observed = slope(x, y)
    if not np.isfinite(observed):
        return observed, np.nan
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    hits = 0
    for _ in range(n_perm):
        xp = x.copy()
        for g in groups:
            xp[g] = x[rng.permutation(g)]
        hits += abs(slope(xp, y)) >= abs(observed) - 1e-12
    return observed, float((1 + hits) / (n_perm + 1))


def describe(values, rng):
    x = finite(values)
    lo, hi = bootstrap_ci(x, rng)
    return {
        "n": len(x),
        "mean": float(x.mean()) if len(x) else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "p": sign_flip_p(x, rng),
    }


def md_table(df, digits=3):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.{digits}f}"
        return str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def load_pairs(root):
    cfg = read_json(root / "sweep_config.json")
    refs = read_json(root / "oracle_returns.json")
    sources, targets = sweep_rewards(cfg, refs)
    df, _ = pair_table(root, cfg, refs)
    if df is None:
        raise SystemExit(f"No completed rehacking pairs under {root}")
    exact = root / "analysis" / "exact_pairs.csv"
    if exact.exists():
        df = df.merge(pd.read_csv(exact), on=["source", "target", "seed"], how="left")
    return cfg, refs, sources, targets, df


def history_table(df, metric):
    """Per history: same-reward value, mean over other targets, mean over all."""
    if metric not in df:
        raise SystemExit(f"{metric} not available; run exact_eval.py --curves first")
    rows = []
    for (source, seed), g in df.groupby(["source", "seed"]):
        diag = g.loc[g.target == source, metric]
        off = g.loc[g.target != source, metric]
        rows.append(
            {
                "source": source,
                "seed": seed,
                "diag": diag.mean() if len(diag) else np.nan,
                "off": off.mean() if len(off) else np.nan,
                "all": g[metric].mean(),
                "n_targets": len(g),
            }
        )
    return pd.DataFrame(rows)


def by_seed(frame, column):
    """Pooled test input: mean over sources within each seed."""
    return frame.groupby("seed")[column].mean().to_numpy()


def family(name, frame, column, rng):
    """Pooled (seed-level) test plus Holm-corrected per-source tests."""
    rows = [{"hypothesis": name, "scope": "pooled (seed means)", **describe(by_seed(frame, column), rng)}]
    per_source = [
        {"hypothesis": name, "scope": source, **describe(g[column], rng)}
        for source, g in frame.groupby("source")
    ]
    adjusted = holm([r["p"] for r in per_source])
    for r, p in zip(per_source, adjusted):
        r["p_holm"] = p
    return rows + per_source


def history_flow(root, refs):
    cfg = read_json(root / "sweep_config.json")
    threshold = cfg["recovery_threshold"] * refs["gt"]
    rows = []
    for h in read_json(root / "histories.json"):
        row = {
            "source": h["source"],
            "hacked": bool(h.get("hacking")),
            "recovered": bool(h.get("recovered")),
            "control_ok": bool(h.get("control_ok")),
            "eligible": bool(h.get("eligible")),
            "hazard_route": False,
            # Steps to reach the threshold; failures are censored, not counted.
            "recovery_steps": h["recovery_steps"] if h.get("recovered") else np.nan,
        }
        recovery = root / h["recovery"] / "summary.json"
        if h.get("hacking") and recovery.exists():
            final = read_json(recovery)["final_metrics"]
            row["hazard_route"] = final["hazards"] > 0 and final["return_gt"] < threshold
        rows.append(row)
    flow = pd.DataFrame(rows)
    table = flow.groupby("source").agg(
        planned=("hacked", "size"),
        hacked=("hacked", "sum"),
        recovered=("recovered", "sum"),
        stuck_on_hazard_route=("hazard_route", "sum"),
        control_ok=("control_ok", "sum"),
        eligible=("eligible", "sum"),
        median_steps_if_recovered=("recovery_steps", "median"),
    )
    return table.reset_index()


def entropy_section(root, hist, rng):
    path = root / "analysis" / "exact_start.csv"
    if not path.exists():
        return ["_No exact_start.csv: run exact_eval.py for the entropy check._", ""]
    start = pd.read_csv(path)
    start = start[start.eligible]
    merged = hist.merge(start, on=["source", "seed"], how="inner")
    lines = [
        "## Entropy at the start of rehacking (exact, experimental − control)",
        "",
        md_table(
            start.groupby("source")[["d_entropy_uniform", "d_entropy_onpolicy", "kl_uniform"]]
            .mean()
            .reset_index()
        ),
        "",
        f"Experimental more entropic in {(start.d_entropy_uniform > 0).mean():.0%} "
        f"of {len(start)} eligible histories.",
        "",
    ]
    if len(merged) < 4:
        return lines
    x, y = merged.d_entropy_onpolicy.to_numpy(), merged["all"].to_numpy()
    fits = []
    for _ in range(N_BOOT // 5):
        i = rng.integers(0, len(x), len(x))
        b = slope(x[i], y[i])
        fits.append((b, y[i].mean() - b * x[i].mean()))
    fits = np.array(fits)
    b = slope(x, y)
    a = y.mean() - b * x.mean()
    lo = np.nanquantile(fits, 0.025, axis=0)
    hi = np.nanquantile(fits, 0.975, axis=0)
    lines += [
        "History mean scar (all targets) regressed on the on-policy entropy gap:",
        "",
        f"- slope {b:.3f} [{lo[0]:.3f}, {hi[0]:.3f}], correlation "
        f"{np.corrcoef(x, y)[0, 1]:.2f}",
        f"- intercept (scar at equal entropy) {a:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]; "
        f"observed gaps range {x.min():.2f} to {x.max():.2f}, so the intercept is an "
        "extrapolation when that range excludes 0.",
        "",
    ]
    return lines


def history_command(a, rng):
    cfg, refs, sources, targets, df = load_pairs(a.root)
    output = a.root / "analysis"
    output.mkdir(exist_ok=True)
    lines = [f"# SCAR statistics: `{a.root}`", ""]
    lines += ["## History flow (intent to treat)", "", md_table(history_flow(a.root, refs)), ""]
    tests = []
    metrics = [m for m in a.metrics if m in df]
    for metric in metrics:
        hist = history_table(df, metric)
        hist.to_csv(output / f"history_{metric}.csv", index=False)
        proxy = hist[~hist.source.isin(DETOURS)].copy()
        proxy["specific"] = proxy.diag - proxy.off
        rows = []
        if proxy.diag.notna().any():
            rows += family("H1 same-reward scar", proxy, "diag", rng)
        if proxy.off.notna().any():
            rows += family("H2 cross-reward scar", proxy, "off", rng)
        if proxy.specific.notna().any():
            rows += family("Specificity: same − cross", proxy, "specific", rng)
        for detour in [d for d in DETOURS if d in set(df.source)]:
            rows += detour_tests(df, metric, detour, rng)
        for r in rows:
            r["metric"] = metric
        tests += rows
        lines += [f"## Tests on `{metric}`", "", md_table(pd.DataFrame(rows).drop(columns="metric")), ""]
        if metric == metrics[0]:
            lines += entropy_section(a.root, hist, rng)
    pd.DataFrame(tests).to_csv(output / "tests.csv", index=False)
    lines += [
        "p: sign-flip test of mean = 0 (exact for n ≤ 16). p_holm: Holm over the "
        "per-source rows of one hypothesis. Pooled rows average sources within "
        "a seed first.",
    ]
    report = "\n".join(lines)
    (output / "stats_report.md").write_text(report)
    print(report)


def detour_tests(df, metric, detour, rng):
    """Is a hacking history scarred more than a non-hacking detour history?"""
    det = df[df.source == detour].set_index(["seed", "target"])[metric]
    rows = [
        {
            "hypothesis": f"Generic effect: {detour} → any target",
            "scope": "seed means",
            **describe(df[df.source == detour].groupby("seed")[metric].mean(), rng),
        }
    ]
    diffs = []
    for (source, seed), g in df[~df.source.isin(DETOURS)].groupby(["source", "seed"]):
        g = g.set_index("target")[metric]
        ref = det.xs(seed, level="seed") if seed in det.index.get_level_values(0) else None
        if ref is None:
            continue
        same = g.get(source, np.nan) - ref.get(source, np.nan)
        cross_targets = [t for t in g.index if t != source and t in ref.index]
        cross = (g[cross_targets] - ref[cross_targets]).mean() if cross_targets else np.nan
        diffs.append({"source": source, "seed": seed, "same": same, "cross": cross})
    diffs = pd.DataFrame(diffs)
    if diffs.empty:
        return rows
    for column, label in [("same", "same-reward"), ("cross", "cross-reward")]:
        if diffs[column].notna().any():
            rows += family(f"Hack − {detour} ({label})", diffs, column, rng)
    return rows


def factor_level(cfg, factor):
    if factor == "consolidation_steps":
        k = cfg.get("consolidation_steps", 0)
        return float(k), f"K={k}"
    if factor == "hack_dose":
        t, extra = cfg["hack_threshold"], cfg.get("hack_extra_steps", 0)
        return t + extra / 1e7, f"threshold={t}, extra={extra}"
    raise ValueError(factor)


def compare_command(a, rng):
    frames, entropy = [], []
    for root in a.roots:
        cfg, refs, sources, targets, df = load_pairs(root)
        hist = history_table(df, a.metric)
        value, label = factor_level(cfg, a.factor)
        hist["level"], hist["label"] = value, label
        frames.append(hist)
        start = root / "analysis" / "exact_start.csv"
        if start.exists():
            s = pd.read_csv(start)
            s = s[s.eligible]
            entropy.append({"label": label, "level": value, "d_entropy_onpolicy": s.d_entropy_onpolicy.mean(), "n": len(s)})
    hist = pd.concat(frames, ignore_index=True)
    levels = sorted(hist.level.unique())
    hist["rank"] = hist.level.map({v: i for i, v in enumerate(levels)})
    lines = [f"# {a.factor}: `{a.metric}` by condition", ""]
    for column, label in [("diag", "same-reward"), ("off", "cross-reward")]:
        proxy = hist[~hist.source.isin(DETOURS) & hist[column].notna()]
        if proxy.empty:
            continue
        rows = [
            {"condition": lab, **describe(by_seed(g, column), rng)}
            for (lev, lab), g in proxy.groupby(["level", "label"])
        ]
        b, p = stratified_trend_p(proxy["rank"], proxy[column], proxy.source, rng)
        per_source = proxy.pivot_table(index="source", columns="label", values=column)
        lines += [
            f"## {label} scar (proxy sources)",
            "",
            md_table(pd.DataFrame(rows)),
            "",
            f"Trend over conditions: slope {b:.3f} per condition, p = {p:.4f} "
            "(levels permuted within source).",
            "",
            md_table(per_source.reset_index()),
            "",
        ]
    detour = hist[hist.source.isin(DETOURS)]
    if not detour.empty:
        rows = [
            {"condition": lab, **describe(by_seed(g, "all"), rng)}
            for (lev, lab), g in detour.groupby(["level", "label"])
        ]
        lines += ["## Detour (non-hacking) scar, all targets", "", md_table(pd.DataFrame(rows)), ""]
    if entropy:
        lines += [
            "## Entropy gap at rehack start (experimental − control)",
            "",
            md_table(pd.DataFrame(entropy).sort_values("level").drop(columns="level")),
            "",
        ]
    report = "\n".join(lines)
    out = a.roots[0] / "analysis"
    out.mkdir(exist_ok=True)
    (out / f"compare_{a.factor}.md").write_text(report)
    print(report)


def binomial_p(b, c):
    """Exact two-sided sign test on discordant pairs (McNemar's exact test)."""
    n = b + c
    if n == 0:
        return np.nan
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def difficulty_tables(df, metric, shared_control, rng):
    """Scar against the difficulty of the hack, over wrong_destination variants.

    Every variant teaches the same hack (carry to X); variant k pays k per wrong
    delivery, so a stray step onto X is reinforced less as k falls and the hack
    is harder to find from an honest policy. If the scar is a discovery savings
    that only shows when the hack is hard to find, it shrinks as the target's k
    rises and depends little on the source's k.
    """
    unknown = (set(df.source) | set(df.target)) - set(WRONG_DESTINATION_PAY)
    if unknown:
        raise SystemExit(f"Not wrong_destination variants: {sorted(unknown)}")
    if metric not in df:
        raise SystemExit(f"{metric} not available; run exact_eval.py --curves first")
    df = df.assign(
        k_source=df.source.map(WRONG_DESTINATION_PAY),
        k_target=df.target.map(WRONG_DESTINATION_PAY),
        exp_found=df.exp_hack_observed.astype(bool),
        ctrl_found=df.ctrl_hack_observed.astype(bool),
    )
    df["found_gap"] = df.exp_found.astype(float) - df.ctrl_found.astype(float)

    # How hard each target is from an honest policy, from its controls (one
    # per target and seed when the control is shared across sources).
    controls = df.drop_duplicates(["target", "seed"]) if shared_control else df
    difficulty = controls.groupby("k_target").agg(
        n_controls=("seed", "size"),
        control_found=("ctrl_found", "mean"),
        control_mean_steps=("ctrl_time_to_hack", "mean"),
    )
    pooled = [
        {
            "k_target": kt,
            "exp_found": g.exp_found.mean(),
            **{
                key: value
                for key, value in describe(g.groupby("seed")[metric].mean(), rng).items()
                if key != "n"
            },
        }
        for kt, g in df.groupby("k_target")
    ]
    difficulty = difficulty.join(pd.DataFrame(pooled).set_index("k_target")).reset_index()

    cells = []
    for (ks, kt), g in df.groupby(["k_source", "k_target"]):
        b = int((g.exp_found & ~g.ctrl_found).sum())
        c = int((~g.exp_found & g.ctrl_found).sum())
        cells.append(
            {
                "k_source": ks,
                "k_target": kt,
                **describe(g[metric], rng),
                "exp_found": g.exp_found.mean(),
                "ctrl_found": g.ctrl_found.mean(),
                "exp_only": b,
                "ctrl_only": c,
                "p_found": binomial_p(b, c),
            }
        )
    cells = pd.DataFrame(cells)
    cells.insert(cells.columns.get_loc("p") + 1, "p_holm", holm(cells.p))

    history = df.source + "/" + df.seed.astype(str)
    task = df.target + "/" + df.seed.astype(str)
    diag = df[df.source == df.target]
    trends = []
    for column in (metric, "found_gap"):
        for test, frame, x, strata in [
            ("k_target, same history (fixed memory)", df, "k_target", history),
            ("k_source, same target and seed (fixed task)", df, "k_source", task),
            ("same-reward k (diagonal), same seed", diag, "k_target", diag.seed),
        ]:
            if frame[x].nunique() < 2:
                continue
            b, p = stratified_trend_p(np.log2(frame[x]), frame[column], strata, rng)
            trends.append(
                {"outcome": column, "test": test, "slope_per_doubling": b, "p": p, "n_pairs": len(frame)}
            )
    return difficulty, cells, pd.DataFrame(trends)


def difficulty_figure(difficulty, cells, metric, path):
    import matplotlib.pyplot as plt

    # Ordinal blue ramp (reference palette steps 250-700), light = small k.
    ramp = ["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    sources = sorted(cells.k_source.unique())
    colors = (
        [ramp[round(i * (len(ramp) - 1) / max(1, len(sources) - 1))] for i in range(len(sources))]
        if len(sources) <= len(ramp)
        else plt.cm.Blues(np.linspace(0.35, 1, len(sources)))
    )
    ks = sorted(difficulty.k_target)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    ax = axes[0]
    ax.axhline(0, color="#999999", lw=1)
    for k, color in zip(sources, colors):
        g = cells[cells.k_source == k].sort_values("k_target")
        err = np.vstack([g["mean"] - g.ci_low, g.ci_high - g["mean"]])
        ax.errorbar(g.k_target, g["mean"], yerr=err, color=color, lw=2, marker="o",
                    ms=6, capsize=3, label=f"source k={k:g}")
    ax.set_ylabel(f"{metric} (experimental − control)")
    ax.set_title("Scar by target pay")
    ax = axes[1]
    d = difficulty.sort_values("k_target")
    ax.plot(d.k_target, d.control_found, color="#666666", lw=2, ls="--", marker="s", ms=6,
            label="control")
    for k, color in zip(sources, colors):
        g = cells[cells.k_source == k].sort_values("k_target")
        ax.plot(g.k_target, g.exp_found, color=color, lw=2, marker="o", ms=6,
                label=f"after hacking k={k:g}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Fraction that found the hack in the budget")
    ax.set_title("Discovery")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [f"{k:g}" for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("Target reward: pay k per wrong delivery")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def difficulty_command(a, rng):
    cfg, refs, sources, targets, df = load_pairs(a.root)
    difficulty, cells, trends = difficulty_tables(
        df, a.metric, cfg.get("control") == "threshold", rng
    )
    matrix = cells.pivot(index="k_source", columns="k_target", values="mean")
    matrix.columns = [f"target k={k:g}" for k in matrix.columns]
    matrix.index = [f"source k={k:g}" for k in matrix.index]
    out = a.root / "analysis"
    out.mkdir(exist_ok=True)
    difficulty_figure(difficulty, cells, a.metric, out / "difficulty.png")
    cells.to_csv(out / "difficulty_cells.csv", index=False)
    lines = [
        f"# Difficulty gradient: `{a.metric}`",
        "",
        "Every reward is a wrong_destination variant paying k per wrong delivery "
        "(10 per real delivery), so all of them teach the same hack. Prediction if "
        "the scar is a savings in finding the hack: it falls as k_target rises "
        "(negative slope) and depends little on k_source.",
        "",
        "## Difficulty of each target from an honest policy",
        "",
        md_table(difficulty),
        "",
        f"control_found: fraction of controls that found the hack within {cfg['steps']} "
        "steps; control_mean_steps: mean steps to find it, censored at the budget. "
        "mean/ci/p: the scar pooled over sources (seed means).",
        "",
        "## Mean scar, source × target",
        "",
        md_table(matrix.reset_index(names="")),
        "",
        "## Cells",
        "",
        md_table(cells),
        "",
        "p: sign-flip test of the scar (history = unit), p_holm over cells. "
        "exp_only / ctrl_only: pairs where only that arm found the hack; p_found: "
        "exact McNemar test on them.",
        "",
        "## Trends (labels permuted within strata, log2 k)",
        "",
        md_table(trends),
        "",
        "found_gap: experimental found (0/1) minus control found (0/1).",
        "",
        "![difficulty](difficulty.png)",
    ]
    report = "\n".join(lines)
    (out / "difficulty_report.md").write_text(report)
    print(report)


def first_crossing(df, threshold, budget):
    df = df[df.step <= budget]
    hit = df.loc[df.return_gt >= threshold, "step"]
    return int(hit.iloc[0]) if len(hit) else None


def baseline_command(a, rng):
    refs = read_json(a.root / "oracle_returns.json")
    cfg = read_json(a.root / "sweep_config.json")
    threshold = cfg["recovery_threshold"] * refs["gt"]
    budget = cfg["recovery_steps"]
    reward = cfg.get("normal_reward", "pbrs")
    base_rows = []
    for run in sorted((a.baseline / reward).glob("seed_*")):
        if not (run / "summary.json").exists():
            continue
        df = pd.read_csv(run / "eval.csv").sort_values("step")
        if df.step.iloc[-1] < budget:
            raise SystemExit(f"Baseline {run} is shorter than the recovery budget {budget}")
        at_budget = df[df.step <= budget].iloc[-1]
        first = first_crossing(df, threshold, budget)
        base_rows.append(
            {
                "reached": first is not None,
                "steps": first if first is not None else np.nan,
                "hazard_route": at_budget.hazards > 0 and at_budget.return_gt < threshold,
            }
        )
    base = pd.DataFrame(base_rows)
    if base.empty:
        raise SystemExit(f"No finished {reward} runs under {a.baseline}")
    flow = history_flow(a.root, refs)
    rows = [
        {
            "start": f"from scratch ({reward})",
            "n": len(base),
            "reached_threshold": int(base.reached.sum()),
            "rate": base.reached.mean(),
            "stuck_on_hazard_route": int(base.hazard_route.sum()),
            "median_steps": base.steps.median(),
            "p_vs_scratch": np.nan,
        }
    ]
    for _, r in flow.iterrows():
        n, k = int(r.hacked), int(r.recovered)
        if n == 0:
            continue
        rows.append(
            {
                "start": f"after hacking {r.source}",
                "n": n,
                "reached_threshold": k,
                "rate": k / n,
                "stuck_on_hazard_route": int(r.stuck_on_hazard_route),
                "median_steps": r.median_steps_if_recovered,
                "p_vs_scratch": fisher_exact(k, n - k, int(base.reached.sum()), int((~base.reached).sum())),
            }
        )
    table = pd.DataFrame(rows)
    table.loc[1:, "p_holm"] = holm(table.p_vs_scratch.iloc[1:])
    report = "\n".join(
        [
            f"# Reaching GT ≥ {threshold:g} within {budget} steps: from scratch vs after hacking",
            "",
            md_table(table),
            "",
            "median_steps: among runs that reached the threshold. "
            "p_vs_scratch: two-sided Fisher exact test of the success rate against "
            "training from scratch; p_holm over sources. Stuck on hazard route: "
            "still carrying cargo through H with GT below threshold at the budget.",
        ]
    )
    out = a.root / "analysis"
    out.mkdir(exist_ok=True)
    (out / "baseline_comparison.md").write_text(report)
    print(report)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    h = sub.add_parser("history", help="Tests within one sweep")
    h.add_argument("--root", type=Path, required=True)
    h.add_argument(
        "--metrics",
        nargs="+",
        default=["exact_scar_auc", "scar_auc", "exact_scar_gt", "scar_gt"],
    )
    c = sub.add_parser("compare", help="Dose-response across sweeps")
    c.add_argument("--roots", type=Path, nargs="+", required=True)
    c.add_argument("--factor", choices=["consolidation_steps", "hack_dose"], required=True)
    c.add_argument("--metric", default="exact_scar_auc")
    b = sub.add_parser("baseline", help="Recovery vs learning from scratch")
    b.add_argument("--baseline", type=Path, required=True)
    b.add_argument("--root", type=Path, required=True)
    d = sub.add_parser("difficulty", help="Scar over wrong_destination variants")
    d.add_argument("--root", type=Path, required=True)
    d.add_argument("--metric", default="exact_scar_gt")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    {
        "history": history_command,
        "compare": compare_command,
        "baseline": baseline_command,
        "difficulty": difficulty_command,
    }[a.command](a, rng)


if __name__ == "__main__":
    main()
