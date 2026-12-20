"""Explorarea mediului: raspunde la intrebarile de baza despre roundabout-v1.

    python explore_env.py            # tabel text
    python explore_env.py --render   # vezi simularea intr-o fereastra

1. Cum arata observatia si config-ul?
2. Pe ce benzi trece ego-vehicle (lane_index) -> cum detectam iesirea de nord?
3. Ajunge ego pe iesirea de nord in 11 s la viteza maxima?
4. Ce recompensa primeste daca sta pe loc? (capcana „stau pe loc”)
"""
from __future__ import annotations

import argparse

import numpy as np

from env_config import ACTIONS, make_env

POLICIES = {
    "mereu FASTER": lambda env: 3,
    "mereu SLOWER (sta pe loc)": lambda env: 4,
    "mereu IDLE": lambda env: 1,
    "aleator": lambda env: env.action_space.sample(),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()

    env = make_env("v1", render_mode="human" if args.render else None)
    cfg = env.unwrapped.config
    print("=== 1. Config si observatie ===")
    for k in ("observation", "action", "duration", "policy_frequency", "collision_reward",
              "high_speed_reward", "lane_change_reward", "normalize_reward"):
        print(f"  {k:20} = {cfg[k]}")
    obs, _ = env.reset(seed=args.seeds[0])
    print(f"  actiuni: {ACTIONS}")
    print("  observatia initiala (randuri: ego + 4 vecini; coloane: presence, x, y, vx, vy):")
    print(np.round(obs, 3))

    print("\n=== 2-4. Episoade cu politici fixe ===")
    for name, policy in POLICIES.items():
        for seed in args.seeds:
            obs, info = env.reset(seed=seed)
            env.action_space.seed(seed)
            done, total, steps, path = False, 0.0, 0, []
            while not done:
                obs, r, term, trunc, info = env.step(policy(env))
                total += r
                steps += 1
                lane = env.unwrapped.vehicle.lane_index[:2]
                if not path or path[-1] != lane:
                    path.append(lane)
                done = term or trunc
            route = " -> ".join(f"{a}>{b}" for a, b in path)
            print(f"  {name:26} seed {seed}: return={total:5.2f} pasi={steps:2d} "
                  f"accident={info['crashed']!s:5} succes={info['success']!s:5} "
                  f"viteza medie={info['mean_speed']:4.1f}")
            print(f"  {'':26} traseu: {route}")
    env.close()


if __name__ == "__main__":
    main()
