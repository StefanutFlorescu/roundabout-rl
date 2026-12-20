"""Inregistreaza episoade cu un agent, ca fisiere .mp4 in videos/<agent>/.

    python record_video.py --agent rule --episodes 3
    python record_video.py --agent random --episodes 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gymnasium.wrappers import RecordVideo

from env_config import TEST_SEEDS, make_env
from evaluate import AGENTS

VIDEOS_DIR = Path(__file__).parent / "videos"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=list(AGENTS), default="rule")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--variant", choices=["v1", "dense"], default="v1")
    p.add_argument("--checkpoint", default=None)
    args = p.parse_args()

    agent = AGENTS[args.agent](args)
    out = VIDEOS_DIR / agent.name.replace(" ", "_").lower()
    env = make_env(args.variant, render_mode="rgb_array")
    env.unwrapped.config["real_time_rendering"] = False
    env = RecordVideo(env, video_folder=str(out), episode_trigger=lambda e: True, name_prefix=args.variant,
                      disable_logger=True)
    env.unwrapped.set_record_video_wrapper(env)   # highway-env: inregistreaza si cadrele intermediare

    for seed in TEST_SEEDS[: args.episodes]:
        obs, info = env.reset(seed=seed)
        agent.reset()
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(agent.act(obs))
            done = term or trunc
        print(f"seed {seed}: success={info['success']} crashed={info['crashed']}")
    env.close()
    print(f"Video-uri salvate in {out}")


if __name__ == "__main__":
    main()
