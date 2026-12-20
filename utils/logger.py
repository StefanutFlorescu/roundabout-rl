"""Logger comun pentru antrenare: scrie un CSV cu cate un rand per episod.

Toti agentii logheaza aceleasi coloane, ca graficele sa poata fi facute la fel.

    from utils.logger import TrainingLogger
    log = TrainingLogger("dqn", seed=0)
    ...
    log.log_episode(global_step=step, ep_return=G, info=info, epsilon=eps, loss=loss)
    log.close()
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
COLUMNS = ["episode", "global_step", "return", "length", "crashed", "success", "mean_speed",
           "epsilon", "loss", "wall_time"]


class TrainingLogger:
    def __init__(self, agent_name: str, seed: int, variant: str = "v1", tag: str = ""):
        RESULTS_DIR.mkdir(exist_ok=True)
        stem = f"train_{agent_name}_{variant}_seed{seed}{('_' + tag) if tag else ''}"
        self.path = RESULTS_DIR / f"{stem}.csv"
        self.file = open(self.path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.episode = 0
        self.t0 = time.time()

    def log_episode(self, global_step: int, ep_return: float, length: int, info: dict,
                    epsilon: float | None = None, loss: float | None = None) -> None:
        self.episode += 1
        self.writer.writerow({
            "episode": self.episode,
            "global_step": global_step,
            "return": round(float(ep_return), 4),
            "length": length,
            "crashed": int(bool(info.get("crashed"))),
            "success": int(bool(info.get("success"))),
            "mean_speed": round(float(info.get("mean_speed", 0.0)), 3),
            "epsilon": "" if epsilon is None else round(float(epsilon), 4),
            "loss": "" if loss is None else round(float(loss), 6),
            "wall_time": round(time.time() - self.t0, 2),
        })
        if self.episode % 50 == 0:
            self.file.flush()

    def close(self) -> None:
        self.file.close()
