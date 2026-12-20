"""Classic Heads-Up Texas Hold'em Game Engine.

Features:
  - Full 52-card deck with standard card suits and ranks.
  - Standard street progression: Preflop -> Flop (3 cards) -> Turn (1 card) -> River (1 card) -> Showdown.
  - Blind structure: Small Blind (1 chip) and Big Blind (2 chips).
  - Chip stack tracking (default 100 BB / 200 chips) with No-Limit or Pot-Limit betting.
  - 5-of-7 hand evaluation with category ranking (Royal Flush down to High Card).
"""

from enum import IntEnum
import random
from typing import Dict, List, Optional, Tuple

from core.card import Card, Rank, Suit, get_full_deck
from core.evaluator import Evaluator, HandCategory


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4


STREET_NAMES = {
    Street.PREFLOP: "PREFLOP",
    Street.FLOP: "FLOP",
    Street.TURN: "TURN",
    Street.RIVER: "RIVER",
    Street.SHOWDOWN: "SHOWDOWN",
}

SUIT_SYMBOLS = {
    Suit.SPADES: "♠",
    Suit.HEARTS: "♥",
    Suit.DIAMONDS: "♦",
    Suit.CLUBS: "♣",
}

RANK_SYMBOLS = {
    Rank.TWO: "2",
    Rank.THREE: "3",
    Rank.FOUR: "4",
    Rank.FIVE: "5",
    Rank.SIX: "6",
    Rank.SEVEN: "7",
    Rank.EIGHT: "8",
    Rank.NINE: "9",
    Rank.TEN: "T",
    Rank.JACK: "J",
    Rank.QUEEN: "Q",
    Rank.KING: "K",
    Rank.ACE: "A",
}


def pretty_card(card: Card) -> str:
    """Returns colored/styled string representation of card e.g. 'A♠'."""
    sym = SUIT_SYMBOLS.get(card.suit, "?")
    r_sym = RANK_SYMBOLS.get(card.rank, "?")
    is_red = card.suit in (Suit.HEARTS, Suit.DIAMONDS)
    color = "\033[91m" if is_red else "\033[97m"
    reset = "\033[0m"
    return f"{color}{r_sym}{sym}{reset}"


def pretty_cards(cards: List[Card]) -> str:
    return " ".join(f"[{pretty_card(c)}]" for c in cards)


class TexasHoldemGame:
    """Manages the state of a single Heads-Up Texas Hold'em hand."""

    def __init__(
        self,
        sb: int = 1,
        bb: int = 2,
        stack_p0: int = 200,
        stack_p1: int = 200,
        sb_player: int = 0,  # Player who posts small blind (acts first preflop, second postflop)
    ):
        self.sb = sb
        self.bb = bb
        self.stacks = [stack_p0, stack_p1]
        self.sb_player = sb_player
        self.bb_player = 1 - sb_player

        # Deck & Hands
        self.deck = get_full_deck()
        random.shuffle(self.deck)

        self.hole_cards: List[List[Card]] = [
            [self.deck.pop(), self.deck.pop()],
            [self.deck.pop(), self.deck.pop()],
        ]
        self.board: List[Card] = []

        # Betting State
        self.street = Street.PREFLOP
        self.bets = [0, 0]  # Current street contribution
        self.total_invested = [0, 0]  # Total chips put in pot across hand
        self.folded = [False, False]
        self.hand_ended = False

        # Preflop Blinds Posting
        sb_amt = min(self.sb, self.stacks[self.sb_player])
        bb_amt = min(self.bb, self.stacks[self.bb_player])

        self.stacks[self.sb_player] -= sb_amt
        self.stacks[self.bb_player] -= bb_amt
        self.bets[self.sb_player] = sb_amt
        self.bets[self.bb_player] = bb_amt
        self.total_invested[self.sb_player] = sb_amt
        self.total_invested[self.bb_player] = bb_amt

        # In Heads-Up, Small Blind acts first preflop
        self.current_player = self.sb_player
        self.min_raise = self.bb
        self.street_actions = 0
        self.history: List[str] = []

    @property
    def pot(self) -> int:
        return sum(self.total_invested)

    def legal_actions(self) -> List[str]:
        """Returns legal actions: 'fold', 'check', 'call', 'raise'."""
        if self.hand_ended or self.street == Street.SHOWDOWN:
            return []

        p = self.current_player
        opp = 1 - p
        to_call = self.bets[opp] - self.bets[p]
        actions = []

        if to_call > 0:
            actions.append("fold")
            actions.append("call")
        else:
            actions.append("check")

        # Raise / Bet possible if player has chips left
        if self.stacks[p] > to_call:
            actions.append("raise")

        return actions

    def call_amount(self) -> int:
        p = self.current_player
        opp = 1 - p
        return min(self.bets[opp] - self.bets[p], self.stacks[p])

    def min_raise_amount(self) -> int:
        p = self.current_player
        opp = 1 - p
        to_call = self.bets[opp] - self.bets[p]
        min_tot_raise = to_call + self.min_raise
        return min(min_tot_raise, self.stacks[p])

    def max_raise_amount(self) -> int:
        """All-in cap."""
        return self.stacks[self.current_player]

    def apply_action(self, action: str, raise_amount: int = 0) -> None:
        """Executes action for self.current_player."""
        p = self.current_player
        opp = 1 - p
        to_call = self.bets[opp] - self.bets[p]

        if action == "fold":
            self.folded[p] = True
            self.hand_ended = True
            self.history.append(f"P{p}:fold")
            return

        elif action == "check":
            if to_call > 0:
                raise ValueError("Cannot check when facing a bet.")
            self.history.append(f"P{p}:check")
            self.street_actions += 1

        elif action == "call":
            amt = min(to_call, self.stacks[p])
            self.stacks[p] -= amt
            self.bets[p] += amt
            self.total_invested[p] += amt
            self.history.append(f"P{p}:call {amt}")
            self.street_actions += 1

        elif action == "raise":
            # raise_amount is the additional chips the player puts in
            if raise_amount < to_call + self.min_raise and raise_amount < self.stacks[p]:
                raise_amount = min(to_call + self.min_raise, self.stacks[p])
            actual_put_in = min(raise_amount, self.stacks[p])
            self.stacks[p] -= actual_put_in
            self.bets[p] += actual_put_in
            self.total_invested[p] += actual_put_in
            diff = self.bets[p] - self.bets[opp]
            self.min_raise = max(self.bb, diff)
            self.history.append(f"P{p}:raise {actual_put_in}")
            self.street_actions += 1
        else:
            raise ValueError(f"Unknown action: {action}")

        # Check if betting round ends
        round_closed = False
        both_acted = self.street_actions >= 2
        bets_equal = self.bets[0] == self.bets[1]
        someone_all_in = self.stacks[0] == 0 or self.stacks[1] == 0

        if bets_equal and (both_acted or (self.street == Street.PREFLOP and self.bets[0] >= self.bb and self.street_actions >= 2)):
            round_closed = True

        if round_closed or (someone_all_in and bets_equal):
            self._advance_street(someone_all_in)
        else:
            # Alternate turn within current street
            self.current_player = opp

    def _advance_street(self, someone_all_in: bool) -> None:
        """Transitions to next street or deals remaining cards if all-in."""
        if someone_all_in:
            # Deal out all remaining board cards directly to showdown
            while len(self.board) < 5:
                if len(self.board) == 0:
                    self.board.extend([self.deck.pop(), self.deck.pop(), self.deck.pop()])
                else:
                    self.board.append(self.deck.pop())
            self.street = Street.SHOWDOWN
            self.hand_ended = True
            return

        if self.street == Street.PREFLOP:
            # Deal Flop (3 cards)
            self.board = [self.deck.pop(), self.deck.pop(), self.deck.pop()]
            self.street = Street.FLOP
        elif self.street == Street.FLOP:
            # Deal Turn (1 card)
            self.board.append(self.deck.pop())
            self.street = Street.TURN
        elif self.street == Street.TURN:
            # Deal River (1 card)
            self.board.append(self.deck.pop())
            self.street = Street.RIVER
        elif self.street == Street.RIVER:
            self.street = Street.SHOWDOWN
            self.hand_ended = True
            return

        # Reset street betting counters
        self.bets = [0, 0]
        self.street_actions = 0
        self.min_raise = self.bb
        # Postflop: Big Blind acts first in Heads-Up
        self.current_player = self.bb_player

    def showdown_result(self) -> Tuple[int, int, str]:
        """Evaluates hands at showdown.
        Returns (winner_id, win_amount, description).
        winner_id: 0, 1, or -1 (tie).
        """
        if self.folded[0]:
            return 1, self.total_invested[0], "Player 0 Folded"
        if self.folded[1]:
            return 0, self.total_invested[1], "Player 1 Folded"

        if len(self.board) < 5:
            while len(self.board) < 5:
                self.board.append(self.deck.pop())

        score_0 = Evaluator.evaluate_7(self.hole_cards[0] + self.board)
        score_1 = Evaluator.evaluate_7(self.hole_cards[1] + self.board)

        desc_0 = Evaluator.describe_rank(score_0)
        desc_1 = Evaluator.describe_rank(score_1)

        if score_0 < score_1:
            return 0, self.total_invested[1], f"P0 wins with {desc_0} vs {desc_1}"
        elif score_1 < score_0:
            return 1, self.total_invested[0], f"P1 wins with {desc_1} vs {desc_0}"
        else:
            return -1, 0, f"Tie (Both hold {desc_0})"
