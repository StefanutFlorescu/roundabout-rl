"""Agenti de referinta (baseline-uri), fara invatare.

- RandomAgent:    alege actiuni aleatoare -> limita de jos.
- RuleBasedAgent: regula de „bun-simt” scrisa de mana -> ce ar trebui sa bata RL-ul.
"""
from __future__ import annotations

import numpy as np

from agents.base import Agent

# Observatia Kinematics e normalizata: x, y in [-100, 100] m -> [-1, 1]; vx, vy in [-15, 15] m/s -> [-1, 1]
POS_SCALE, VEL_SCALE = 100.0, 15.0
FASTER, SLOWER = 3, 4


def decode_obs(obs: np.ndarray):
    """Intoarce (pozitia ego, viteza ego, lista de (pozitie, viteza) pentru vecinii prezenti), in metri si m/s."""
    obs = np.asarray(obs, dtype=float)
    ego_p, ego_v = obs[0, 1:3] * POS_SCALE, obs[0, 3:5] * VEL_SCALE
    others = [(row[1:3] * POS_SCALE, row[3:5] * VEL_SCALE) for row in obs[1:] if row[0] > 0.5]
    return ego_p, ego_v, others


class RandomAgent(Agent):
    name = "Random"

    def __init__(self, n_actions: int = 5, seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs, deterministic=True):
        return int(self.rng.integers(self.n_actions))


class RuleBasedAgent(Agent):
    """Frâneaza daca un vehicul din fata e prea aproape sau se apropie periculos, altfel accelereaza.

    safe_distance: distanta minima [m] fata de un vehicul din fata
    ttc_threshold: timp pana la coliziune [s] sub care franeaza
    look_ahead:    raza [m] in care conteaza vehiculele care se apropie
    """
    name = "Rule-based"

    def __init__(self, safe_distance: float = 12.0, ttc_threshold: float = 3.0, look_ahead: float = 30.0):
        self.safe_distance, self.ttc_threshold, self.look_ahead = safe_distance, ttc_threshold, look_ahead

    def danger(self, obs) -> bool:
        ego_p, ego_v, others = decode_obs(obs)
        speed = np.linalg.norm(ego_v)
        heading = ego_v / speed if speed > 0.5 else None
        for p, v in others:
            rel = p - ego_p
            dist = np.linalg.norm(rel)
            if heading is not None and np.dot(rel, heading) < -2.0:
                continue  # vehicul in spate: franatul nu ajuta
            if dist < self.safe_distance:
                return True
            closing = -np.dot(rel, v - ego_v) / max(dist, 1e-6)  # >0 daca ne apropiem
            if closing > 0 and dist < self.look_ahead and dist / closing < self.ttc_threshold:
                return True
        return False

    def act(self, obs, deterministic=True):
        return SLOWER if self.danger(obs) else FASTER
