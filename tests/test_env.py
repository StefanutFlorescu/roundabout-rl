"""Teste pentru partea comuna (mediu, wrapper-e, evaluare, baseline-uri).

    pytest -q
"""
import numpy as np
import pytest

from agents import RandomAgent, RuleBasedAgent
from env_config import TEST_SEEDS, make_env, on_north_exit
from evaluate import evaluate
from utils.logger import TrainingLogger

FASTER, SLOWER = 3, 4


def run(env, action, seed):
    obs, info = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(action)
        total += r
        steps += 1
        done = term or trunc
    return total, steps, info


def test_observation_and_actions():
    env = make_env("v1")
    obs, info = env.reset(seed=0)
    assert obs.shape == (5, 5)
    assert env.action_space.n == 5
    assert obs[0, 0] == 1.0  # primul rand = ego-vehicle, prezent
    assert env.unwrapped.config["duration"] == 11


def test_info_fields_present():
    env = make_env("v1")
    _, _, info = run(env, FASTER, seed=2)
    for key in ("exited", "crashed", "success", "mean_speed"):
        assert key in info


def test_full_speed_can_reach_north_exit():
    # seed 2: la viteza maxima, ego ajunge pe iesirea de nord fara accident (verificat manual)
    env = make_env("v1")
    total, steps, info = run(env, FASTER, seed=2)
    assert info["success"] and info["exited"] and not info["crashed"]
    assert steps == 11
    assert on_north_exit(env.unwrapped.vehicle)
    assert total == pytest.approx(11.0, abs=1e-6)


def test_standing_still_reward_trap():
    # „stau pe loc”: 11 pasi * ~0.833 = ~9.17, fara accident, dar fara succes
    env = make_env("v1")
    total, steps, info = run(env, SLOWER, seed=0)
    assert not info["crashed"] and not info["success"]
    assert total == pytest.approx(9.17, abs=0.01)


def test_shaped_reward_penalizes_standing_still():
    orig, _, _ = run(make_env("v1"), SLOWER, seed=0)
    shaped, _, _ = run(make_env("v1", reward="shaped"), SLOWER, seed=0)
    assert shaped < orig


def test_shaped_reward_gives_exit_bonus():
    orig, _, _ = run(make_env("v1"), FASTER, seed=2)
    shaped, _, info = run(make_env("v1", reward="shaped", shaping={"exit_bonus": 5.0}), FASTER, seed=2)
    assert info["success"]
    assert shaped == pytest.approx(orig + 5.0, abs=1e-6)


def test_dense_variant_vehicle_count():
    env = make_env("dense", vehicles_count=10)
    env.reset(seed=0)
    assert len(env.unwrapped.road.vehicles) == 11  # 10 + ego


def test_same_seed_is_reproducible():
    a = run(make_env("v1"), FASTER, seed=5)[0]
    b = run(make_env("v1"), FASTER, seed=5)[0]
    assert a == b


def test_evaluate_summary_keys_and_ranges():
    summary, episodes = evaluate(RandomAgent(seed=0), n_episodes=5)
    assert len(episodes) == 5
    assert [e["seed"] for e in episodes] == TEST_SEEDS[:5]
    for k in ("return_mean", "crash_rate", "success_rate", "mean_speed"):
        assert k in summary
    assert 0.0 <= summary["crash_rate"] <= 1.0
    assert 0.0 <= summary["success_rate"] <= 1.0


def test_rule_based_returns_valid_actions():
    env = make_env("v1")
    obs, _ = env.reset(seed=0)
    agent = RuleBasedAgent()
    assert agent.act(obs) in (FASTER, SLOWER)


def test_logger_writes_csv(tmp_path, monkeypatch):
    import utils.logger as lg
    monkeypatch.setattr(lg, "RESULTS_DIR", tmp_path)
    log = TrainingLogger("test", seed=0)
    log.log_episode(global_step=11, ep_return=9.5, length=11, info={"crashed": False, "success": True, "mean_speed": 12.0}, epsilon=0.5)
    log.close()
    lines = log.path.read_text().strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("episode,")
