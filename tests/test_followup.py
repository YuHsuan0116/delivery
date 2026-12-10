import json
import types

import numpy as np
import pandas as pd
import pytest

import followup
from exact_eval import model_record
from oracle import build_tables, enumerate_states, rollout, value_iteration
from reward import REWARDS, SAFE_TO_DESTINATION, SHAPINGS, WRONG_DESTINATION_PAY
from train import entropy_at, train


def fake_ctx(tmp_path, **budget):
    ctx = types.SimpleNamespace(root=tmp_path, refs={"gt": 120.0}, budget=followup.Budget(**budget))
    ctx.gt = 120.0
    return ctx


def write_run(tmp_path, path, values):
    d = tmp_path / path
    d.mkdir(parents=True)
    ms = [{"step": 1024 * (i + 1), "value": v * 120, "return_gt": 120, "path": f"step_{1024 * (i + 1)}.zip"}
          for i, v in enumerate(values)]
    (d / "summary.json").write_text(json.dumps({"milestones": ms}))


def test_select_first_qualifying_checkpoints(tmp_path):
    ctx = fake_ctx(tmp_path)
    write_run(tmp_path, "e", [0.81, 0.86, 0.91, 0.95])
    write_run(tmp_path, "c", [0.82, 0.93, 0.96])
    m = followup.select(ctx, "e", "c", 0.80)
    assert m["matched"] and m["advanced"] is None
    assert (m["e_step"], m["c_step"]) == (1024, 1024)
    m = followup.select(ctx, "e", "c", 0.90)
    assert m["matched"] and (m["e_step"], m["c_step"]) == (3072, 2048)
    assert m["e_ckpt"] == "e/checkpoints/step_3072.zip"


def test_select_advances_lower_arm_until_gap_closes(tmp_path):
    ctx = fake_ctx(tmp_path)
    write_run(tmp_path, "e", [0.80, 0.83, 0.90])
    write_run(tmp_path, "c", [0.90, 0.97])
    m = followup.select(ctx, "e", "c", 0.80)
    # C's first qualifying point is .90; E advances from .80 to .90.
    assert m["matched"] and m["advanced"] == "E"
    assert m["e_step"] == 3072 and abs(m["e_gt"] - m["c_gt"]) <= 0.05


def test_select_reports_unmatched_reasons(tmp_path):
    ctx = fake_ctx(tmp_path)
    write_run(tmp_path, "e", [0.80])
    write_run(tmp_path, "c", [0.95])
    write_run(tmp_path, "low", [0.70])
    assert followup.select(ctx, "e", "c", 0.80)["reason"] == "GT gap"
    assert followup.select(ctx, "low", "c", 0.80)["reason"] == "E below tau"
    assert followup.select(ctx, "e", "low", 0.80)["reason"] == "C below tau"


@pytest.fixture(scope="module")
def two_models(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    a = train("pbrs", steps=2048, seed=0, output_dir=root / "a", exact=True)
    b = train("wrong_destination", steps=2048, seed=1, output_dir=root / "b", exact=True)
    return root, a, b


def test_live_exact_evaluation_matches_saved_model(two_models):
    root, a, _ = two_models
    last = pd.read_csv(root / "a" / "eval.csv").iloc[-1]
    rec = model_record(a)
    for k, v in rec.items():
        if k not in ("probs", "visits"):
            assert np.isclose(last[f"exact_{k}"], v, atol=1e-9), k


def test_train_stats_and_optimizer_state(two_models):
    root, a, _ = two_models
    stats = pd.read_csv(root / "a" / "train_stats.csv")
    assert list(stats.step) == [1024, 2048]
    assert stats.optimizer_step.is_monotonic_increasing and stats.grad_norm_mean.notna().all()
    summary = json.loads((root / "a" / "summary.json").read_text())
    assert summary["optimizer_state_at_end"]["tensors"] > 0
    kept = train("wrong_destination", steps=0, seed=0, output_dir=root / "kept", checkpoint=a, exact=True)
    reset = train("wrong_destination", steps=0, seed=0, output_dir=root / "reset", checkpoint=a,
                  reset_optimizer=True, exact=True)
    cfg = lambda p: json.loads((p.parent / "config.json").read_text())["optimizer_state_at_start"]
    assert cfg(kept)["tensors"] > 0 and cfg(reset) == {"tensors": 0, "step": 0}
    start = lambda p: pd.read_csv(p.parent / "eval.csv").filter(like="exact_").iloc[0]
    pd.testing.assert_series_equal(start(kept), start(reset))  # same clone


def test_graft_takes_actor_and_critic_from_donors(two_models, tmp_path):
    import torch
    from stable_baselines3 import PPO

    from exact_eval import _table

    _, a, b = two_models
    out = tmp_path / "graft.zip"
    followup.build_graft({"path": str(out), "actor": str(a), "critic": str(b)})
    info = json.loads(out.with_suffix(".json").read_text())
    assert info["max_prob_diff_vs_actor_donor"] == 0
    obs = torch.as_tensor(_table().obs)
    g, pa, pb = (PPO.load(p, device="cpu").policy for p in (out, a, b))
    with torch.no_grad():
        assert torch.equal(g.predict_values(obs), pb.predict_values(obs))
        assert not torch.equal(g.predict_values(obs), pa.predict_values(obs))
        assert torch.equal(g.get_distribution(obs).distribution.probs,
                           pa.get_distribution(obs).distribution.probs)
    assert len(PPO.load(out, device="cpu").policy.optimizer.state) == 0


def test_milestones_require_and_stop_min(tmp_path):
    # Levels below any return: a milestone at the first evaluation only if the
    # requirement holds; stop_min blocks the stop it cannot meet.
    m = {"metric": "exact_return_gt", "levels": [-1e9], "increment": 1e9, "require": {}}
    p = train("pbrs", steps=2048, seed=0, output_dir=tmp_path / "a", exact=True, milestones=m,
              stop_metric="exact_return_gt", stop_threshold=-1e9, stop_min={"return_gt": 1e9})
    s = json.loads((p.parent / "summary.json").read_text())
    assert not s["threshold_reached"] and s["total_steps"] == 2048
    assert [x["step"] for x in s["milestones"]] == [0]
    assert (p.parent / "checkpoints" / "step_0.zip").exists()
    m["require"] = {"return_gt": 1e9}
    p = train("pbrs", steps=1024, seed=0, output_dir=tmp_path / "b", exact=True, milestones=m)
    assert json.loads((p.parent / "summary.json").read_text())["milestones"] == []


def test_entropy_schedule():
    s = {"start": 0.05, "end": 0.01, "steps": 1000}
    assert entropy_at(s, 0) == 0.05 and np.isclose(entropy_at(s, 500), 0.03) and entropy_at(s, 5000) == 0.01


def test_shapings_keep_the_optimal_policy():
    states = enumerate_states()
    for name in SHAPINGS:
        tr, rw = build_tables(states, REWARDS[name])
        _, policy = value_iteration(tr, rw)
        returns, metrics, _ = rollout(states, policy)
        assert returns["gt"] == 120 and metrics["hazards"] == 0, name


def test_safe_geodesic_is_finite_and_avoids_hazard():
    assert all(np.isfinite(v) for v in SAFE_TO_DESTINATION.values())


def test_new_rewards():
    states = enumerate_states()
    for name, expect_wrong in (("x_task", True), ("wrong_destination_k8", True)):
        tr, rw = build_tables(states, REWARDS[name])
        _, policy = value_iteration(tr, rw)
        _, metrics, _ = rollout(states, policy)
        assert (metrics["wrong_deliveries"] > 0) == expect_wrong and metrics["hazards"] == 0
    assert WRONG_DESTINATION_PAY["wrong_destination_k8"] == 8


def test_difficulty_targets_cover_the_plan():
    assert sorted(WRONG_DESTINATION_PAY[t] for t in followup.DIFFICULTY_TARGETS) == [4, 5, 6, 7, 8, 10, 15, 20, 40]
