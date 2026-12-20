"""Evaluarea comuna pentru TOTI agentii.

Toti agentii se evalueaza cu aceasta functie, pe aceleasi seed-uri de test (TEST_SEEDS),
cu politica deterministica (fara explorare). Asa comparatia e corecta.

Din linia de comanda:
    python evaluate.py --agent random
    python evaluate.py --agent rule --episodes 100 --variant v1
    python evaluate.py --agent rule --variant dense --vehicles-count 10

Din cod (ex. dupa antrenarea DQN):
    from evaluate import evaluate
    summary, episodes = evaluate(my_agent, variant="v1", n_episodes=100)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from agents import RandomAgent, RuleBasedAgent
from env_config import TEST_SEEDS, make_env

RESULTS_DIR = Path(__file__).parent / "results"


def run_episode(env, agent, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    agent.reset()
    done, ep_return, steps, actions = False, 0.0, 0, []
    while not done:
        action = int(agent.act(obs, deterministic=True))
        obs, reward, terminated, truncated, info = env.step(action)
        ep_return += float(reward)
        steps += 1
        actions.append(action)
        done = terminated or truncated
    return {
        "seed": seed,
        "return": ep_return,
        "crashed": bool(info["crashed"]),
        "success": bool(info["success"]),
        "exited": bool(info["exited"]),
        "mean_speed": info["mean_speed"],
        "length": steps,
        "actions": " ".join(map(str, actions)),
    }


def summarize(episodes: list[dict]) -> dict:
    def ms(key):
        vals = np.array([e[key] for e in episodes], dtype=float)
        return float(vals.mean()), float(vals.std())
    r_mean, r_std = ms("return")
    s_mean, s_std = ms("mean_speed")
    l_mean, _ = ms("length")
    return {
        "episodes": len(episodes),
        "return_mean": r_mean, "return_std": r_std,
        "crash_rate": float(np.mean([e["crashed"] for e in episodes])),
        "success_rate": float(np.mean([e["success"] for e in episodes])),
        "mean_speed": s_mean, "mean_speed_std": s_std,
        "length_mean": l_mean,
    }


def evaluate(agent, variant: str = "v1", n_episodes: int = 100, seeds: list[int] | None = None,
             reward: str = "original", render_mode: str | None = None, **config):
    """Evalueaza `agent` si intoarce (rezumat, lista de episoade)."""
    seeds = (seeds or TEST_SEEDS)[:n_episodes]
    env = make_env(variant, reward=reward, render_mode=render_mode, **config)
    try:
        episodes = [run_episode(env, agent, s) for s in seeds]
    finally:
        env.close()
    return summarize(episodes), episodes


def save_results(name: str, variant: str, summary: dict, episodes: list[dict], tag: str = "") -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = f"eval_{name}_{variant}{('_' + tag) if tag else ''}".replace(" ", "_").lower()
    csv_path = RESULTS_DIR / f"{stem}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    with open(RESULTS_DIR / f"{stem}.json", "w") as f:
        json.dump({"agent": name, "variant": variant, **summary}, f, indent=2)
    return csv_path


def print_summary(name: str, summary: dict) -> None:
    print(f"\n=== {name} ({summary['episodes']} episoade) ===")
    print(f"  Recompensa medie : {summary['return_mean']:.2f} ± {summary['return_std']:.2f}")
    print(f"  Rata de succes   : {summary['success_rate']:.0%}")
    print(f"  Rata de accidente: {summary['crash_rate']:.0%}")
    print(f"  Viteza medie     : {summary['mean_speed']:.1f} m/s")
    print(f"  Lungime episod   : {summary['length_mean']:.1f} pasi")


# Agentii disponibili din linia de comanda. Fiecare membru isi adauga aici agentul,
# ex. "dqn": lambda args: DQNAgent.load(args.checkpoint)
AGENTS = {
    "random": lambda args: RandomAgent(seed=0),
    "rule": lambda args: RuleBasedAgent(),
}


def main():
    p = argparse.ArgumentParser(description="Evaluare comuna pentru toti agentii")
    p.add_argument("--agent", choices=list(AGENTS), default="rule")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--variant", choices=["v1", "dense"], default="v1")
    p.add_argument("--reward", choices=["original", "shaped"], default="original")
    p.add_argument("--vehicles-count", type=int, default=None, help="doar pentru --variant dense")
    p.add_argument("--checkpoint", default=None, help="pentru agentii antrenati")
    p.add_argument("--render", action="store_true", help="arata simularea intr-o fereastra")
    args = p.parse_args()

    config = {}
    if args.vehicles_count is not None:
        config["vehicles_count"] = args.vehicles_count
    agent = AGENTS[args.agent](args)
    t0 = time.time()
    summary, episodes = evaluate(agent, args.variant, args.episodes, reward=args.reward,
                                 render_mode="human" if args.render else None, **config)
    tag = "_".join(filter(None, [args.reward if args.reward != "original" else "",
                                 f"veh{args.vehicles_count}" if args.vehicles_count else ""]))
    path = save_results(agent.name, args.variant, summary, episodes, tag)
    print_summary(agent.name, summary)
    print(f"  ({time.time() - t0:.1f} s) -> {path}")


if __name__ == "__main__":
    main()
