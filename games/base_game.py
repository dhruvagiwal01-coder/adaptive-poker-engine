"""Abstract Base Class for Extensive-Form Imperfect-Information Games."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

CHANCE_PLAYER = -1


class GameState(ABC):
    """Immutable state node in an extensive-form game tree."""

    @abstractmethod
    def current_player(self) -> int:
        """Returns player whose turn it is: 0, 1, or CHANCE_PLAYER (-1)."""
        pass

    @abstractmethod
    def legal_actions(self) -> List[Any]:
        """Returns list of legal actions available from this state."""
        pass

    @abstractmethod
    def apply_action(self, action: Any) -> "GameState":
        """Returns the successor GameState after taking `action`."""
        pass

    @abstractmethod
    def is_terminal(self) -> bool:
        """Returns True if this is an end-state / terminal node."""
        pass

    @abstractmethod
    def returns(self) -> List[float]:
        """Returns list of payoffs [payoff_player_0, payoff_player_1] at terminal node.
        Must be zero-sum: returns()[0] + returns()[1] == 0."""
        pass

    @abstractmethod
    def information_set_key(self, player: int) -> str:
        """Returns canonical string representation of player's information set.
        Includes only player's private knowledge and public action/card history."""
        pass

    @abstractmethod
    def chance_outcomes(self) -> List[Tuple[Any, float]]:
        """If current_player() == CHANCE_PLAYER, returns list of (outcome, probability)."""
        pass
