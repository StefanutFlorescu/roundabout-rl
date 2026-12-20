"""Interfata comuna pentru toti agentii.

Orice agent (Q-Learning, DQN, PPO, baseline-uri) trebuie sa aiba:

    agent.act(obs, deterministic=True) -> int     # actiunea 0..4
    agent.reset()                                 # apelat la inceputul fiecarui episod (optional)
    agent.name                                    # nume afisat in tabele/grafice

`evaluate.py` foloseste doar aceste metode, deci orice agent care le respecta
poate fi evaluat la fel ca ceilalti.
"""
from __future__ import annotations

import numpy as np


class Agent:
    name = "agent"

    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        """Apelat la inceputul fiecarui episod. Suprascrie daca agentul are stare interna."""
        pass
