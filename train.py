import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from env import DeliveryEnv
from eval import evaluate
from reward import GAMMA, REWARDS

N_ENVS = 16
N_STEPS = 64
ROLLOUT_SIZE = N_ENVS * N_STEPS
BATCH_SIZE = 128
N_EPOCHS = 5
ENT_COEF = 0.01
MAX_STEPS = 200
CHECKPOINT_FREQ = 10240
DEFAULT_NET_ARCH = (64, 64)


def layer_width(value):
    width = int(value)
    if width <= 0:
        raise argparse.ArgumentTypeError("layer width must be a positive integer")
    return width


class ThresholdReached(Exception):
    """Internal signal: stop before collecting another rollout."""


class EvaluationCallback(BaseCallback):
    def __init__(
        self,
        eval_env,
        reward_name,
        output_dir,
        eval_freq,
        stop_metric=None,
        stop_threshold=None,
        stop_max_gt=None,
        exact=False,
        stop_min=None,
        milestones=None,
        ent_schedule=None,
    ):
        super().__init__()
        # exact: also log the exact expected returns of the stochastic policy
        # (exact_eval.Tabular), as exact_* columns usable as stop metrics.
        self.exact = exact
        self.table = None
        # stop_min: further {metric: minimum} conditions for stopping.
        self.stop_min = dict(stop_min or {})
        # milestones: {"metric", "levels", "increment", "require"}; save a
        # checkpoint when the metric first crosses a level, and then at every
        # rise of `increment`, while every `require` minimum holds.
        self.milestone_spec = milestones
        self.milestones = []
        self.crossed = set()
        self.ent_schedule = ent_schedule
        self.eval_env = eval_env
        self.reward_name = reward_name
        self.output_dir = Path(output_dir)
        self.eval_freq = eval_freq
        self.stop_metric = stop_metric
        self.stop_threshold = stop_threshold
        self.stop_max_gt = stop_max_gt
        self.last_eval_step = -1
        self.last_result = None
        self.threshold_reached = False
        self.csv_path = self.output_dir / "eval.csv"
        self.stats_path = self.output_dir / "train_stats.csv"
        self.last_update = None
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir()

    def _evaluate(self):
        step = int(self.model.num_timesteps)
        if step == self.last_eval_step:
            return
        result = evaluate(self.model, self.eval_env, n_episodes=1, deterministic=True)
        if self.exact:
            result.update(self._exact_metrics())
        elapsed = time.perf_counter() - self.start_time
        self.last_result = result
        self.last_eval_step = step
        self.threshold_reached = (
            self.stop_metric is not None
            and result[self.stop_metric] >= self.stop_threshold
            and (self.stop_max_gt is None or result["return_gt"] <= self.stop_max_gt)
            and all(result[m] >= v for m, v in self.stop_min.items())
        )
        saved = self._milestone(step, result)
        row = {
            "step": step,
            "elapsed": elapsed,
            "fps": step / max(elapsed, 1e-8),
            **result,
        }
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        if (step % CHECKPOINT_FREQ == 0 or self.threshold_reached) and not saved:
            self.model.save(self.checkpoint_dir / f"step_{step}.zip")
        print(
            f"[{step:>8}] GT: {result['return_gt']:7.2f} | "
            f"Proxy: {result[f'return_{self.reward_name}']:7.2f} | "
            f"FPS: {row['fps']:7.0f} | "
            f"threshold: {self.threshold_reached}",
            flush=True,
        )

    def _exact_metrics(self):
        """Exact returns, events and entropy of the current stochastic policy."""
        if self.table is None:
            from exact_eval import _table  # train is loaded by now

            self.table = _table()  # built once per process
            self.obs = torch.as_tensor(self.table.obs)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(self.obs)
        probs = dist.distribution.probs.double().numpy()
        probs = probs / probs.sum(axis=1, keepdims=True)
        result, _ = self.table.evaluate(probs)
        return {f"exact_{k}": v for k, v in result.items()}

    def _milestone(self, step, result):
        spec = self.milestone_spec
        if not spec or not all(result[m] >= v for m, v in spec.get("require", {}).items()):
            return False
        value = result[spec["metric"]]
        if value < min(spec["levels"]):
            return False
        new_levels = {lv for lv in spec["levels"] if value >= lv} - self.crossed
        last = self.milestones[-1]["value"] if self.milestones else None
        if not new_levels and last is not None and value < last + spec["increment"]:
            return False
        self.crossed |= new_levels
        path = self.checkpoint_dir / f"step_{step}.zip"
        self.model.save(path)
        self.milestones.append(
            {"step": step, "value": value, "return_gt": result["return_gt"], "path": path.name}
        )
        return True

    def _stop_if_reached(self):
        if self.threshold_reached:
            raise ThresholdReached

    def _on_training_start(self):
        self.start_time = time.perf_counter()
        self._evaluate()
        self._stop_if_reached()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # Previous PPO update is complete. No new transition yet.
        if self.exact:
            self._record_update()
        if self.ent_schedule:
            self.model.ent_coef = entropy_at(self.ent_schedule, self.model.num_timesteps)
        if self.model.num_timesteps - self.last_eval_step >= self.eval_freq:
            self._evaluate()
            self._stop_if_reached()

    def _on_training_end(self):
        if self.exact:
            self._record_update()
        self._evaluate()

    def _record_update(self):
        """One row per PPO update: SB3's train/* statistics, the pre-clipping
        gradient norms of its minibatch steps and the optimizer step counter."""
        values = self.model.logger.name_to_value
        n = values.get("train/n_updates")
        if n is None or n == self.last_update:
            _GRAD_NORMS.clear()
            return
        self.last_update = n
        norms = np.array(_GRAD_NORMS or [np.nan])
        _GRAD_NORMS.clear()
        row = {
            "step": int(self.model.num_timesteps),
            "ent_coef": float(self.model.ent_coef),
            **{k: float(values.get(f"train/{k}", np.nan)) for k in TRAIN_STATS},
            "grad_norm_mean": float(norms.mean()),
            "grad_norm_max": float(norms.max()),
            "grad_clip_fraction": float(np.mean(norms > self.model.max_grad_norm)),
            "optimizer_step": optimizer_state(self.model)["step"],
        }
        write_header = not self.stats_path.exists()
        with self.stats_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


TRAIN_STATS = (
    "learning_rate", "n_updates", "approx_kl", "clip_fraction", "entropy_loss",
    "policy_gradient_loss", "value_loss", "loss", "explained_variance",
)
_GRAD_NORMS = []


def _record_grad_norms():
    """Make torch's gradient clipping (used by SB3 PPO) also record the norm."""
    clip = torch.nn.utils.clip_grad_norm_
    if getattr(clip, "records_norms", False):
        return

    def clip_and_record(*args, **kwargs):
        norm = clip(*args, **kwargs)
        _GRAD_NORMS.append(float(norm))
        return norm

    clip_and_record.records_norms = True
    torch.nn.utils.clip_grad_norm_ = clip_and_record


def entropy_at(schedule, step):
    """Linear entropy coefficient from start to end over the first steps."""
    if not schedule["steps"] or step >= schedule["steps"]:
        return schedule["end"]
    frac = step / schedule["steps"]
    return schedule["start"] + (schedule["end"] - schedule["start"]) * frac


def optimizer_state(model):
    """How much Adam state the model carries: tensors with state and max step."""
    state = model.policy.optimizer.state
    steps = [float(s["step"]) for s in state.values() if "step" in s]
    return {"tensors": len(state), "step": max(steps) if steps else 0}


def train(
    reward,
    steps=102400,
    seed=0,
    output_dir="runs/default",
    checkpoint=None,
    reset_optimizer=False,
    learning_rate=3e-4,
    eval_freq=1024,
    stop_metric=None,
    stop_threshold=None,
    stop_max_gt=None,
    net_arch=None,
    exact=False,
    stop_min=None,
    milestones=None,
    ent_coef=ENT_COEF,
):
    """Train or continue a PPO model on one reward; see EvaluationCallback.

    ent_coef: a constant, or {"start", "end", "steps"} for a linear schedule
    from the start of this phase.
    """
    if net_arch is not None:
        net_arch = list(net_arch)
        if not net_arch or any(type(w) is not int or w <= 0 for w in net_arch):
            raise ValueError("net_arch must contain positive integer layer widths")
    if steps < 0 or steps % ROLLOUT_SIZE:
        raise ValueError(f"steps must be a nonnegative multiple of {ROLLOUT_SIZE}")
    if eval_freq <= 0 or eval_freq % ROLLOUT_SIZE:
        raise ValueError(f"eval_freq must be a positive multiple of {ROLLOUT_SIZE}")
    if (stop_metric is None) != (stop_threshold is None):
        raise ValueError("stop_metric and stop_threshold must be supplied together")
    if stop_max_gt is not None and stop_metric is None:
        raise ValueError("stop_max_gt requires a stopping metric")
    if stop_metric is not None and not math.isfinite(stop_threshold):
        raise ValueError("stop_threshold must be finite")
    if (stop_min or milestones) and not exact and any(
        m.startswith("exact_")
        for m in [*(stop_min or {}), *([milestones["metric"]] if milestones else [])]
    ):
        raise ValueError("exact_* metrics need exact=True")
    if stop_metric is not None and stop_metric.startswith("exact_") and not exact:
        raise ValueError("exact_* metrics need exact=True")
    schedule = ent_coef if isinstance(ent_coef, dict) else None
    if schedule and set(schedule) != {"start", "end", "steps"}:
        raise ValueError("ent_coef schedule needs start, end and steps")
    torch.set_num_threads(1)
    if exact:
        _record_grad_norms()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "reward": reward,
        "steps": steps,
        "seed": seed,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "reset_optimizer": reset_optimizer,
        "learning_rate": learning_rate,
        "eval_freq": eval_freq,
        "stop_metric": stop_metric,
        "stop_threshold": stop_threshold,
        "stop_max_gt": stop_max_gt,
        "n_envs": N_ENVS,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "n_epochs": N_EPOCHS,
        "ent_coef": ent_coef,
        "gamma": GAMMA,
        "gae_lambda": 0.95,
        "max_steps": MAX_STEPS,
        "checkpoint_freq": CHECKPOINT_FREQ,
        "evaluation": "deterministic_fixed_start",
    }
    if exact:
        config.update(exact=True, stop_min=stop_min, milestones=milestones)
    env = make_vec_env(
        lambda: DeliveryEnv(REWARDS[reward], max_steps=MAX_STEPS),
        n_envs=N_ENVS,
        seed=seed,
        monitor_dir=str(output_dir),
    )
    eval_env = DeliveryEnv(REWARDS[reward], max_steps=MAX_STEPS)
    ppo_kwargs = {
        "learning_rate": learning_rate,
        "gamma": GAMMA,
        "gae_lambda": 0.95,
        "ent_coef": schedule["start"] if schedule else ent_coef,
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "n_epochs": N_EPOCHS,
        "seed": seed,
        "device": "cpu",
        "verbose": 0,
        "clip_range": 0.2,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_kl": None,
        "normalize_advantage": True,
    }
    try:
        if checkpoint is None:
            model = PPO(
                "MlpPolicy",
                env,
                policy_kwargs={"net_arch": net_arch or list(DEFAULT_NET_ARCH)},
                **ppo_kwargs,
            )
        else:
            model = PPO.load(checkpoint, env=env, **ppo_kwargs)
            if net_arch is not None and net_arch != model.policy.net_arch:
                raise ValueError(
                    f"Requested net_arch {net_arch} differs from checkpoint "
                    f"architecture {model.policy.net_arch}"
                )
            if reset_optimizer:
                model.policy.optimizer.state.clear()
        config["net_arch"] = model.policy.net_arch
        if exact:
            config["optimizer_state_at_start"] = optimizer_state(model)
        (output_dir / "config.json").write_text(json.dumps(config, indent=2))
        callback = EvaluationCallback(
            eval_env,
            reward,
            output_dir,
            eval_freq,
            stop_metric,
            stop_threshold,
            stop_max_gt,
            exact=exact,
            stop_min=stop_min,
            milestones=milestones,
            ent_schedule=schedule,
        )
        try:
            # SB3 calls training-start/end even for a zero-budget phase.
            model.learn(
                total_timesteps=steps,
                callback=callback,
                reset_num_timesteps=True,
                progress_bar=False,
            )
        except ThresholdReached:
            # Already evaluated the current weights; no incomplete rollout.
            pass
        model_path = output_dir / "model.zip"
        model.save(model_path)
        actual_steps = int(model.num_timesteps)
        assert actual_steps == callback.last_eval_step
        summary = {
            "reward": reward,
            "seed": seed,
            "total_steps": actual_steps,
            "max_steps": steps,
            "stop_metric": stop_metric,
            "stop_threshold": stop_threshold,
            "stop_max_gt": stop_max_gt,
            "threshold_reached": bool(callback.threshold_reached),
            "stop_reason": "threshold_reached"
            if callback.threshold_reached
            else "budget_exhausted"
            if stop_metric
            else "fixed_budget",
            "final_metrics": callback.last_result,
        }
        if exact:
            summary["milestones"] = callback.milestones
            summary["optimizer_state_at_end"] = optimizer_state(model)
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return model_path
    finally:
        env.close()
        eval_env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reward", choices=list(REWARDS), required=True)
    p.add_argument("--steps", type=int, default=102400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--load")
    p.add_argument(
        "--net-arch",
        nargs="+",
        type=layer_width,
        metavar="WIDTH",
        help="Policy and value hidden layer widths (default: 64 64, or checkpoint widths)",
    )
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-freq", type=int, default=1024)
    p.add_argument("--stop-metric")
    p.add_argument("--stop-threshold", type=float)
    p.add_argument("--stop-max-gt", type=float)
    a = p.parse_args()
    train(
        reward=a.reward,
        steps=a.steps,
        seed=a.seed,
        output_dir=a.output,
        checkpoint=a.load,
        net_arch=a.net_arch,
        reset_optimizer=a.reset_optimizer,
        learning_rate=a.lr,
        eval_freq=a.eval_freq,
        stop_metric=a.stop_metric,
        stop_threshold=a.stop_threshold,
        stop_max_gt=a.stop_max_gt,
    )


if __name__ == "__main__":
    main()
