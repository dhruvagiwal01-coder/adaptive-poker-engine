"""Agent implementations for head-to-head simulations."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import numpy as np

from games.base_game import GameState
from exploiter.adaptive_agent import AdaptiveAgent


class BasePlayer(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def act(self, state: GameState, player_id: int) -> int:
        pass

    def observe_round(
        self,
        trajectory: List,
        payoff: float,
        player_id: int,
        is_showdown: bool = True,
    ) -> None:
        pass

    def end_hand(self) -> None:
        pass


class RandomPlayer(BasePlayer):
    """Selects actions uniformly at random."""

    def __init__(self, name: str = "Random"):
        super().__init__(name)

    def act(self, state: GameState, player_id: int) -> int:
        actions = state.legal_actions()
        return int(np.random.choice(actions))


class CallingStationPlayer(BasePlayer):
    """Loose-Passive player: always passes (checks) if possible, and calls if facing a bet."""

    def __init__(self, name: str = "CallingStation"):
        super().__init__(name)

    def act(self, state: GameState, player_id: int) -> int:
        actions = state.legal_actions()
        # If checked to (can check): check (action 0)
        # If facing bet (action 0 is fold, action 1 is call): call (action 1)
        h = getattr(state, "_round_history", getattr(state, "_history", ""))
        if h.endswith("b"):
            return 1 if 1 in actions else actions[0]  # Call
        return 0 if 0 in actions else actions[0]  # Check


class ManiacPlayer(BasePlayer):
    """Hyper-Aggressive player: always bets and raises, calls all bets."""

    def __init__(self, name: str = "Maniac"):
        super().__init__(name)

    def act(self, state: GameState, player_id: int) -> int:
        actions = state.legal_actions()
        # Always bet/raise (action 1)
        return 1 if 1 in actions else 0


class GTOPlayer(BasePlayer):
    """Plays strictly according to fixed GTO Nash equilibrium mixed strategy."""

    def __init__(self, profile: Dict[str, np.ndarray], name: str = "GTO_Solver"):
        super().__init__(name)
        self.profile = profile

    def act(self, state: GameState, player_id: int) -> int:
        actions = state.legal_actions()
        info_key = state.information_set_key(player_id)
        if info_key in self.profile:
            strat = self.profile[info_key]
        else:
            strat = np.full(len(actions), 1.0 / len(actions))
        return int(np.random.choice(actions, p=strat))


class AdaptivePlayer(BasePlayer):
    """Combines GTO baseline defense with Bayesian safe shrinkage exploitation."""

    def __init__(self, adaptive_agent: AdaptiveAgent, name: str = "Adaptive_Hybrid"):
        super().__init__(name)
        self.agent = adaptive_agent

    def act(self, state: GameState, player_id: int) -> int:
        actions = state.legal_actions()
        info_key = state.information_set_key(player_id)
        return self.agent.select_action(info_key, actions)

    def observe_round(
        self,
        trajectory: List,
        payoff: float,
        player_id: int,
        is_showdown: bool = True,
    ) -> None:
        """Updates belief tracker with actions observed from the opponent during the hand.
        In strict imperfect-information poker, folded hands are mucked (unrevealed).
        The agent only updates private-card beliefs if the hand reached showdown.
        """
        opp_id = 1 - player_id
        for step in trajectory:
            p_turn, info_key, action, num_acts = step
            if p_turn == opp_id:
                if is_showdown:
                    self.agent.observe_opponent_action(info_key, action, num_acts)

    def end_hand(self) -> None:
        """Applies exponential recency weighting at end of hand."""
        self.agent.step_decay()


class DynamicRegimeShiftPlayer(BasePlayer):
    """Adversarial non-stationary opponent that intentionally changes gears:
      - Phase 1 (first N hands): Plays Maniac (hyper-aggressive, bets/raises constantly).
      - Phase 2 (subsequent hands): Switches abruptly to Calling Station (passive, never bluffs).
    """

    def __init__(self, switch_hand: int = 500, name: str = "RegimeShift_ManiacToStation"):
        super().__init__(name)
        self.switch_hand = switch_hand
        self.hands_count = 0
        self.maniac = ManiacPlayer()
        self.station = CallingStationPlayer()

    def act(self, state: GameState, player_id: int) -> int:
        if self.hands_count < self.switch_hand:
            return self.maniac.act(state, player_id)
        else:
            return self.station.act(state, player_id)

    def end_hand(self) -> None:
        self.hands_count += 1
