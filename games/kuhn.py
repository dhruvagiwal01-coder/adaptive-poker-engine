"""Kuhn Poker Implementation.

Kuhn Poker is a simplified zero-sum two-player poker game introduced by Harold W. Kuhn in 1950:
  - 3-card deck: Jack (J=0), Queen (Q=1), King (K=2).
  - Each player antes 1 chip.
  - One card is dealt face-down to each player (1 remains unseen in the deck).
  - One round of betting (limit = 1 chip).
  - Actions: 0 = Pass / Check / Fold ('p'), 1 = Bet / Call ('b').

Terminal outcomes:
  - pp:  Showdown, winner gets +1, loser -1.
  - pbp: Player 1 folds to Player 2's bet. Player 2 gets +1, Player 1 -1.
  - pbb: Showdown for pot of 4 (ante 1 + bet 1 each). Winner gets +2, loser -2.
  - bp:  Player 2 folds to Player 1's bet. Player 1 gets +1, Player 2 -1.
  - bb:  Showdown for pot of 4. Winner gets +2, loser -2.

Analytical Nash Value:
  Expected utility for Player 1 = -1/18 ≈ -0.05555 chips per game.
"""

from typing import Any, List, Optional, Tuple
from .base_game import GameState, CHANCE_PLAYER

CARD_NAMES = ["J", "Q", "K"]
ACTION_NAMES = {0: "p", 1: "b"}


class KuhnState(GameState):
    def __init__(
        self,
        cards: Optional[Tuple[int, int]] = None,
        history: str = "",
    ):
        self._cards = cards  # (card_p0, card_p1)
        self._history = history  # sequence of 'p' and 'b'

    def current_player(self) -> int:
        if self._cards is None:
            return CHANCE_PLAYER
        if self.is_terminal():
            return -2  # Finished
        # Turn depends on length of history
        # P0 starts, then P1, then P0 if history == 'pb'
        return 0 if len(self._history) % 2 == 0 else 1

    def legal_actions(self) -> List[int]:
        if self.is_terminal() or self.current_player() == CHANCE_PLAYER:
            return []
        return [0, 1]  # 0: Pass/Check/Fold, 1: Bet/Call

    def apply_action(self, action: int) -> "KuhnState":
        act_char = ACTION_NAMES[action]
        return KuhnState(cards=self._cards, history=self._history + act_char)

    def is_terminal(self) -> bool:
        if self._cards is None:
            return False
        h = self._history
        # Terminal sequences: pp, pbp, pbb, bp, bb
        return h in ("pp", "pbp", "pbb", "bp", "bb")

    def is_showdown(self) -> bool:
        """Returns True if terminal outcome was a showdown (cards revealed).
        Returns False if a player folded (mucked hidden cards).
        """
        return self._history in ("pp", "pbb", "bb")

    def returns(self) -> List[float]:
        if not self.is_terminal():
            return [0.0, 0.0]

        h = self._history
        c0, c1 = self._cards
        p0_higher = c0 > c1

        if h == "pp":
            # Showdown for 1 chip ante
            return [1.0, -1.0] if p0_higher else [-1.0, 1.0]
        elif h == "pbp":
            # P0 folds to P1's bet
            return [-1.0, 1.0]
        elif h == "pbb":
            # Showdown for 2 chips (ante 1 + bet 1)
            return [2.0, -2.0] if p0_higher else [-2.0, 2.0]
        elif h == "bp":
            # P1 folds to P0's bet
            return [1.0, -1.0]
        elif h == "bb":
            # Showdown for 2 chips
            return [2.0, -2.0] if p0_higher else [-2.0, 2.0]

        raise RuntimeError(f"Unexpected terminal history: {h}")

    def information_set_key(self, player: int) -> str:
        """Returns string key e.g. 'K' or 'J:p' or 'Q:pb'."""
        card_str = CARD_NAMES[self._cards[player]]
        return f"{card_str}:{self._history}" if self._history else card_str

    def chance_outcomes(self) -> List[Tuple[Any, float]]:
        if self._cards is not None:
            return []
        # 6 possible card deals, each with probability 1/6
        deals = []
        prob = 1.0 / 6.0
        for c0 in range(3):
            for c1 in range(3):
                if c0 != c1:
                    deals.append(((c0, c1), prob))
        return deals

    def apply_chance_outcome(self, outcome: Tuple[int, int]) -> "KuhnState":
        return KuhnState(cards=outcome, history="")


def new_kuhn_game() -> KuhnState:
    """Returns root node of Kuhn Poker."""
    return KuhnState(cards=None, history="")
