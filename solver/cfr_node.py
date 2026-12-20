"""CFR Information Set Node."""

from typing import List, Optional
import numpy as np


class CFRNode:
    """Represents an Information Set in the game tree, maintaining regret and strategy sums."""

    __slots__ = ("key", "num_actions", "regret_sum", "strategy_sum")

    def __init__(self, key: str, num_actions: int = 2):
        self.key = key
        self.num_actions = num_actions
        self.regret_sum = np.zeros(num_actions, dtype=np.float64)
        self.strategy_sum = np.zeros(num_actions, dtype=np.float64)

    def get_current_strategy(self, realization_weight: float = 1.0) -> np.ndarray:
        """Returns the current behavioral strategy using Regret Matching."""
        positive_regret = np.maximum(self.regret_sum, 0.0)
        normalizing_sum = np.sum(positive_regret)

        if normalizing_sum > 0.0:
            strategy = positive_regret / normalizing_sum
        else:
            strategy = np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

        return strategy

    def get_average_strategy(self) -> np.ndarray:
        """Returns the normalized average strategy across all iterations.
        This time-averaged strategy mathematically converges to the Nash Equilibrium."""
        normalizing_sum = np.sum(self.strategy_sum)
        if normalizing_sum > 0.0:
            return self.strategy_sum / normalizing_sum
        return np.full(self.num_actions, 1.0 / self.num_actions, dtype=np.float64)

    def __repr__(self) -> str:
        avg_strat = self.get_average_strategy()
        strat_str = ", ".join(f"{p:.3f}" for p in avg_strat)
        return f"CFRNode({self.key}: [{strat_str}])"
