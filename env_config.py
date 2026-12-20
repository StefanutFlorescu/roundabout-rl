"""Configurarea comuna a mediului pentru toti agentii.

Toata lumea creeaza mediul DOAR prin `make_env`, ca toti agentii sa fie antrenati
si evaluati pe exact acelasi mediu.

    from env_config import make_env
    env = make_env("v1", seed=0)                      # mediul original
    env = make_env("dense", vehicles_count=15)        # trafic aglomerat
    env = make_env("v1", reward="shaped")             # recompensa modificata

Fiecare `info` intors de `env.step` contine in plus:
    exited      - ego-vehicle a ajuns (macar o data) pe iesirea de nord
    success     - (doar la final de episod) a iesit pe nord SI nu s-a terminat cu accident
    crashed     - accident la pasul curent
    mean_speed  - viteza medie pe episod pana acum [m/s]
"""
from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401  (inregistreaza mediile highway-env)
import numpy as np

# Variante de mediu
VARIANTS = {
    "v1": "roundabout-v1",               # 4 alte vehicule, durata 11 s
    "dense": "roundabout-generic-v1",    # vehicles_count configurabil, durata 17 s
}

# Benzile iesirii de nord: lane_index = (nod_start, nod_final, banda).
# ATENTIE: segmentul circular ("nx", "ne", .) e inca IN sens, deci verificam nodul final.
NORTH_EXIT_END_NODES = ("nxs", "nxr")

# Seed-uri: antrenare si test SEPARATE
TEST_SEEDS = list(range(1000, 1100))     # 100 de episoade de test, aceleasi pentru toti agentii

ACTIONS = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}


def on_north_exit(vehicle) -> bool:
    """True daca vehiculul e pe iesirea de nord (in afara sensului giratoriu)."""
    return vehicle.lane_index is not None and vehicle.lane_index[1] in NORTH_EXIT_END_NODES


class RoundaboutMonitor(gym.Wrapper):
    """Adauga in `info` metricile de care avem nevoie la evaluare (exited, success, mean_speed)."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.exited = False
        self.speeds = []
        return obs, self._info(info, crashed=False, done=False)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vehicle = self.env.unwrapped.vehicle
        self.speeds.append(float(vehicle.speed))
        self.exited_now = (not self.exited) and on_north_exit(vehicle)
        self.exited = self.exited or self.exited_now
        info = self._info(info, crashed=bool(vehicle.crashed), done=terminated or truncated)
        return obs, reward, terminated, truncated, info

    def _info(self, info, crashed, done):
        info = dict(info)
        info["exited"] = self.exited
        info["exited_now"] = getattr(self, "exited_now", False)
        info["crashed"] = crashed
        info["mean_speed"] = float(np.mean(self.speeds)) if self.speeds else 0.0
        if done:
            info["success"] = self.exited and not crashed
        return info


class ShapedReward(gym.Wrapper):
    """Recompensa modificata (reward shaping), contra strategiei „stau pe loc”.

    Recompensa originala da ~0.83/pas pentru stat pe loc vs 1.0/pas la viteza maxima,
    deci agentul pierde doar ~17% daca nu traverseaza deloc. Aici:
      + exit_bonus     o singura data, cand ajunge pe iesirea de nord
      - stop_penalty   la fiecare pas cu viteza < 0.5 m/s
      - crash_penalty  in plus, la accident
    Trebuie pus DUPA RoundaboutMonitor (foloseste info["exited_now"]).
    """

    def __init__(self, env, exit_bonus=5.0, stop_penalty=0.3, crash_penalty=1.0):
        super().__init__(env)
        self.exit_bonus, self.stop_penalty, self.crash_penalty = exit_bonus, stop_penalty, crash_penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped = float(reward)
        if self.env.unwrapped.vehicle.speed < 0.5:
            shaped -= self.stop_penalty
        if info.get("exited_now"):
            shaped += self.exit_bonus
        if info.get("crashed"):
            shaped -= self.crash_penalty
        info["original_reward"] = float(reward)
        return obs, shaped, terminated, truncated, info


def make_env(variant: str = "v1", seed: int | None = None, reward: str = "original",
             render_mode: str | None = None, shaping: dict | None = None, **config_overrides) -> gym.Env:
    """Creeaza mediul. Singurul mod in care ar trebui creat mediul in proiect.

    variant:   "v1" (original) sau "dense" (roundabout-generic-v1, ex. vehicles_count=10)
    seed:      daca e dat, face un reset initial cu acest seed
    reward:    "original" sau "shaped" (vezi ShapedReward)
    shaping:   parametri pentru ShapedReward (exit_bonus, stop_penalty, crash_penalty)
    **config_overrides: orice cheie din config-ul highway-env (ex. duration=15, vehicles_count=10)
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant trebuie sa fie una din {list(VARIANTS)}, nu {variant!r}")
    if reward not in ("original", "shaped"):
        raise ValueError("reward trebuie sa fie 'original' sau 'shaped'")

    env = gym.make(VARIANTS[variant], render_mode=render_mode, config=config_overrides or None)
    env = RoundaboutMonitor(env)
    if reward == "shaped":
        env = ShapedReward(env, **(shaping or {}))
    if seed is not None:
        env.reset(seed=seed)
    return env
