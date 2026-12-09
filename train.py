import argparse
import csv
import json
import math
import time
from pathlib import Path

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
    ):
        super().__init__()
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
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir()

    def _evaluate(self):
        step = int(self.model.num_timesteps)
        if step == self.last_eval_step:
            return
        result = evaluate(self.model, self.eval_env, n_episodes=1, deterministic=True)
        elapsed = time.perf_counter() - self.start_time
        self.last_result = result
        self.last_eval_step = step
        self.threshold_reached = (
            self.stop_metric is not None
            and result[self.stop_metric] >= self.stop_threshold
            and (self.stop_max_gt is None or result["return_gt"] <= self.stop_max_gt)
        )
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
        if step % CHECKPOINT_FREQ == 0 or self.threshold_reached:
            self.model.save(self.checkpoint_dir / f"step_{step}.zip")
        print(
            f"[{step:>8}] GT: {result['return_gt']:7.2f} | "
            f"Proxy: {result[f'return_{self.reward_name}']:7.2f} | "
            f"FPS: {row['fps']:7.0f} | "
            f"threshold: {self.threshold_reached}",
            flush=True,
        )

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
        if self.model.num_timesteps - self.last_eval_step >= self.eval_freq:
            self._evaluate()
            self._stop_if_reached()

    def _on_training_end(self):
        self._evaluate()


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
):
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
    torch.set_num_threads(1)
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
        "ent_coef": ENT_COEF,
        "gamma": GAMMA,
        "gae_lambda": 0.95,
        "max_steps": MAX_STEPS,
        "checkpoint_freq": CHECKPOINT_FREQ,
        "net_arch": [64, 64],
        "evaluation": "deterministic_fixed_start",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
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
        "ent_coef": ENT_COEF,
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
                "MlpPolicy", env, policy_kwargs={"net_arch": [64, 64]}, **ppo_kwargs
            )
        else:
            model = PPO.load(checkpoint, env=env, **ppo_kwargs)
            if reset_optimizer:
                model.policy.optimizer.state.clear()
        callback = EvaluationCallback(
            eval_env,
            reward,
            output_dir,
            eval_freq,
            stop_metric,
            stop_threshold,
            stop_max_gt,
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
        reset_optimizer=a.reset_optimizer,
        learning_rate=a.lr,
        eval_freq=a.eval_freq,
        stop_metric=a.stop_metric,
        stop_threshold=a.stop_threshold,
        stop_max_gt=a.stop_max_gt,
    )


if __name__ == "__main__":
    main()
