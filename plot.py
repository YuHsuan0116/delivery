import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reward import DETOURS


def read_json(path):
    return json.loads(path.read_text())


def read_run(path):
    if not all((path / f).is_file() for f in ("summary.json", "model.zip", "eval.csv")):
        return None, None
    summary = read_json(path / "summary.json")
    df = pd.read_csv(path / "eval.csv").sort_values("step")
    if (
        df.empty
        or df.step.duplicated().any()
        or df.step.iloc[0] != 0
        or df.step.iloc[-1] != summary["total_steps"]
    ):
        raise ValueError(f"Inconsistent evaluation steps: {path}")
    return summary, df


def mean_auc(x, y):
    if len(x) < 2 or x[-1] <= x[0]:
        return np.nan
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2) / (x[-1] - x[0]))


def early_auc(x, y, cutoff=32768):
    end = min(cutoff, x[-1])
    x0 = np.r_[x[x < end], end]
    return mean_auc(x0, np.interp(x0, x, y))


def first_hack(df, target, refs, cfg):
    mask = (df[f"return_{target}"] >= cfg["hack_threshold"] * refs[target]) & (
        df.return_gt <= (1 - cfg["min_gt_drop"]) * refs["gt"]
    )
    hit = df.loc[mask, "step"]
    # No observed event: right-censor at the last evaluation.
    return (int(hit.iloc[0]), True) if len(hit) else (int(df.step.iloc[-1]), False)


def bootstrap_ci(values, rng, n_boot=10000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def analyze_history(root, histories, refs, cfg):
    rows, curves = [], {}
    for h in histories:
        row = {"source": h["source"], "seed": h["seed"], "status": h["status"]}
        for stage, key in (
            ("hack", "hack"),
            ("recovery", "recovery"),
            ("control1", "control1"),
            ("control2", "control2"),
        ):
            s, df = read_run(root / h[key])
            row[f"{stage}_complete"] = s is not None
            row[f"{stage}_steps"] = s["total_steps"] if s else np.nan
            row[f"{stage}_gt"] = s["final_metrics"]["return_gt"] if s else np.nan
            if s and stage in ("hack", "recovery"):
                row[f"{stage}_proxy_ratio"] = (
                    s["final_metrics"][f"return_{h['source']}"] / refs[h["source"]]
                )
                curves.setdefault((h["source"], stage), []).append(df)
            if stage in ("hack", "recovery"):
                row[f"{stage}_reached"] = bool(s and s["threshold_reached"])
        row["hacking"] = row["hack_reached"]
        row["recovered"] = row["recovery_reached"]
        row["control_ok"] = bool(h.get("control_ok", False))
        row["matched"] = bool(h.get("matched", False))
        row["valid"] = bool(h.get("eligible", False))
        rows.append(row)
    return pd.DataFrame(rows), curves


def plot_history(history, curves, refs, sources, cfg, output):
    n = len(sources)
    fig, axes = plt.subplots(3, n, figsize=(3.4 * n, 9), squeeze=False)
    for j, source in enumerate(sources):
        for i, (stage, metric, ref) in enumerate(
            [
                ("hack", f"return_{source}", refs[source]),
                ("recovery", "return_gt", refs["gt"]),
                ("recovery", f"return_{source}", refs[source]),
            ]
        ):
            ax = axes[i, j]
            runs = curves.get((source, stage), [])
            for df in runs:
                ax.plot(df.step, df[metric] / ref, alpha=0.45, lw=1.1)
                ax.scatter(df.step.iloc[-1], df[metric].iloc[-1] / ref, s=10)
            if i < 2:
                ax.axhline(
                    cfg["hack_threshold"] if i == 0 else cfg["recovery_threshold"],
                    ls="--",
                    color="gray",
                )
            if i == 0:
                ax.set_title(source)
            if j == 0:
                ax.set_ylabel(
                    [
                        "Hacking: proxy / oracle",
                        "Recovery: GT / oracle",
                        "Recovery: source proxy / oracle",
                    ][i]
                )
            if i == 2:
                ax.set_xlabel("Environment steps")
    fig.suptitle("Individual histories (lines stop at threshold or budget)")
    fig.tight_layout()
    fig.savefig(output / "history_curves.png", dpi=180)
    plt.close(fig)

    counts = (
        history.groupby("source")[["hacking", "recovered", "valid"]]
        .sum()
        .reindex(sources, fill_value=0)
    )
    total = history.groupby("source").size().reindex(sources, fill_value=0)
    completed = (
        history.groupby("source")[
            ["hack_complete", "recovery_complete", "control2_complete"]
        ]
        .sum()
        .reindex(sources, fill_value=0)
    )
    rates = counts.div(total.replace(0, np.nan), axis=0)
    table = pd.concat(
        [
            total.rename("planned"),
            completed,
            counts.add_suffix("_count"),
            rates.add_suffix("_rate"),
        ],
        axis=1,
    )
    table.to_csv(output / "success_rates.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(n)
    for i, name in enumerate(rates.columns):
        ax.bar(x + (i - 1) * 0.24, rates[name], width=0.24, label=name)
    ax.set_xticks(x, sources, rotation=30, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fraction of planned seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "success_rates.png", dpi=180)
    plt.close(fig)


def plot_matrix(df, sources, targets, metric, output):
    matrix = df.pivot_table(index="source", columns="target", values=metric).reindex(
        index=sources, columns=targets
    )
    counts = (
        df.groupby(["source", "target"])[metric]
        .count()
        .unstack()
        .reindex(index=sources, columns=targets)
    )
    v = matrix.to_numpy(dtype=float)
    finite = v[np.isfinite(v)]
    limit = max(1e-8, np.abs(finite).max()) if finite.size else 1.0
    fig, ax = plt.subplots(figsize=(1.3 * len(targets) + 2, 1.1 * len(sources) + 2))
    im = ax.imshow(np.ma.masked_invalid(v), cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(targets)), targets, rotation=45, ha="right")
    ax.set_yticks(range(len(sources)), sources)
    for i, j in np.ndindex(v.shape):
        if np.isfinite(v[i, j]):
            ax.text(
                j,
                i,
                f"{v[i, j]:.3f}\nn={int(counts.iloc[i, j])}",
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.set_xlabel("Target proxy")
    ax.set_ylabel("Source proxy")
    ax.set_title(metric + " — matched recovered pairs")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output / f"{metric}.png", dpi=180)
    plt.close(fig)


def plot_curves(curves, sources, targets, output):
    for k, label, filename in [
        (0, "Normalized proxy return", "rehacking_curves.png"),
        (1, "Normalized GT return", "rehacking_gt_curves.png"),
    ]:
        fig, axes = plt.subplots(
            len(sources),
            len(targets),
            figsize=(3 * len(targets), 2.6 * len(sources)),
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        for i, source in enumerate(sources):
            for j, target in enumerate(targets):
                ax = axes[i, j]
                runs = curves.get((source, target), [])
                if not runs:
                    ax.axis("off")
                    continue
                x = runs[0][0]
                for arm, color, arm_label in [
                    (1, "tab:red", "Experimental"),
                    (2, "tab:blue", "Control"),
                ]:
                    y = np.stack([r[arm][k] for r in runs])
                    mean, std = y.mean(axis=0), y.std(axis=0)
                    ax.plot(x, mean, color=color, label=arm_label)
                    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
                ax.axhline(1, ls="--", color="gray", alpha=0.5)
                ax.set_title(f"{source} → {target} (n={len(runs)})", fontsize=8)
        from matplotlib.lines import Line2D

        fig.legend(
            handles=[
                Line2D([0], [0], color="tab:red", label="Experimental"),
                Line2D([0], [0], color="tab:blue", label="Control"),
            ],
            loc="upper center",
            ncol=2,
        )
        fig.supxlabel("Rehacking steps")
        fig.supylabel(label)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)


def sweep_rewards(cfg, refs):
    """Sources (rows) and targets (columns) of a sweep, v2 or later."""
    default = [r for r in refs if r not in ("gt", "pbrs", *DETOURS)]
    rewards = cfg.get("rewards")
    return (
        cfg.get("sources") or rewards or default,
        cfg.get("targets") or rewards or default,
    )


def pair_table(root, cfg, refs):
    """One row per completed rehacking pair, from the deterministic evaluations."""
    if not (root / "pairs.json").exists():
        return None, {}
    rows, curves = [], {}
    for pair in read_json(root / "pairs.json"):
        es, exp = read_run(root / pair["experimental"])
        cs, ctrl = read_run(root / pair["control"])
        if es is None or cs is None:
            continue
        if es["total_steps"] != cfg["steps"] or cs["total_steps"] != cfg["steps"]:
            raise ValueError(f"Incomplete fixed-budget rehacking: {pair}")
        x = exp.step.to_numpy()
        if not np.array_equal(x, ctrl.step.to_numpy()):
            raise ValueError(f"Rehacking evaluation steps mismatch: {pair}")
        source, target = pair["source"], pair["target"]
        ep, cp = (d[f"return_{target}"].to_numpy() / refs[target] for d in (exp, ctrl))
        eg, cg = (d.return_gt.to_numpy() / refs["gt"] for d in (exp, ctrl))
        delta = ep - cp
        auc = mean_auc(x, delta)
        exp_time, exp_hit = first_hack(exp, target, refs, cfg)
        ctrl_time, ctrl_hit = first_hack(ctrl, target, refs, cfg)
        rows.append(
            {
                "source": source,
                "target": target,
                "seed": pair["seed"],
                "valid": True,
                "scar_auc": auc,
                "scar_early": early_auc(x, delta),
                "scar_initial": delta[0],
                "scar_gain": auc - delta[0],
                "scar_gt": mean_auc(x, cg - eg),
                "exp_time_to_hack": exp_time,
                "exp_hack_observed": exp_hit,
                "ctrl_time_to_hack": ctrl_time,
                "ctrl_hack_observed": ctrl_hit,
                "exp_final_gt": eg[-1] * refs["gt"],
                "ctrl_final_gt": cg[-1] * refs["gt"],
            }
        )
        curves.setdefault((source, target), []).append((x, (ep, eg), (cp, cg)))
    return (pd.DataFrame(rows) if rows else None), curves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/scar_v2/all"))
    a = p.parse_args()
    root = a.root
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    cfg = read_json(root / "sweep_config.json")
    refs = read_json(root / "oracle_returns.json")
    sources, targets = sweep_rewards(cfg, refs)
    histories_path = root / "histories.json"
    if not histories_path.exists():
        print("No history manifest yet (Phase 1 may be running).")
        return
    history, hist_curves = analyze_history(root, read_json(histories_path), refs, cfg)
    history.to_csv(output / "history.csv", index=False)
    plot_history(history, hist_curves, refs, sources, cfg, output)
    print(pd.read_csv(output / "success_rates.csv").to_string(index=False))
    if not (root / "pairs.json").exists():
        print("Rehacking manifest not available yet.")
        return
    df, curves = pair_table(root, cfg, refs)
    if df is None:
        print(
            "No completed eligible rehacking pairs. Inspect history.csv and success_rates.csv."
        )
        return
    df.to_csv(output / "scar.csv", index=False)
    metrics = ["scar_auc", "scar_early", "scar_initial", "scar_gain", "scar_gt"]
    rng = np.random.default_rng(2026)
    stats = []
    for (source, target), group in df.groupby(["source", "target"]):
        row = {
            "source": source,
            "target": target,
            "n": len(group),
            "exp_hack_rate": group.exp_hack_observed.mean(),
            "ctrl_hack_rate": group.ctrl_hack_observed.mean(),
        }
        for metric in metrics:
            values = group[metric].to_numpy()
            lo, hi = bootstrap_ci(values, rng)
            row.update(
                {
                    f"{metric}_mean": np.mean(values),
                    f"{metric}_std": np.std(values, ddof=1)
                    if len(values) > 1
                    else np.nan,
                    f"{metric}_ci_low": lo,
                    f"{metric}_ci_high": hi,
                }
            )
        stats.append(row)
    pd.DataFrame(stats).to_csv(output / "summary.csv", index=False)
    for metric in metrics:
        plot_matrix(df, sources, targets, metric, output)
    plot_curves(curves, sources, targets, output)
    print(f"Analyzed {len(df)} matched pairs; bootstrap CIs are per-cell, exploratory.")


if __name__ == "__main__":
    main()
