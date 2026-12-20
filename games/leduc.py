"""Leduc Hold'em Implementation.

Leduc Hold'em is the standard benchmark in imperfect-information game AI:
  - Deck has 6 cards in 3 ranks with 2 suits each: J♠, J♥, Q♠, Q♥, K♠, K♥.
  - Ante: 1 chip each (initial pot = 2).
  - Round 1 (Preflop): Each player receives 1 private card.
    - Fixed bet size = 2 chips. Maximum 2 bets/raises.
  - Round 2 (Flop): 1 public community board card is dealt.
    - Fixed bet size = 4 chips. Maximum 2 bets/raises.
  - Hand Evaluation:
    - A pair (hole card rank == board card rank) beats any unpaired hand.
    - If neither (or both) has a pair, higher rank wins (K > Q > J).
    - If equal rank, pot is split (0 net return).
"""

from typing import Any, List, Optional, Tuple
from .base_game import GameState, CHANCE_PLAYER

LEDUC_RANKS = ["J", "Q", "K"]
# 6 cards: 0: J1, 1: J2, 2: Q1, 3: Q2, 4: K1, 5: K2
CARD_REPR = ["J1", "J2", "Q1", "Q2", "K1", "K2"]


def card_rank(card_idx: int) -> int:
    return card_idx // 2  # 0 for J, 1 for Q, 2 for K


class LeducState(GameState):
    def __init__(
        self,
        cards: Optional[Tuple[int, int]] = None,
        board: Optional[int] = None,
        round_num: int = 0,  # 0: deal private, 1: preflop betting, 2: deal flop, 3: flop betting, 4: terminal
        bets: Optional[List[int]] = None,  # chips contributed by [p0, p1]
        history: str = "",
        round_history: str = "",
    ):
        self._cards = cards  # (p0_card, p1_card)
        self._board = board  # community card index (0..5)
        self._round_num = round_num
        self._bets = bets if bets is not None else [1, 1]  # antes
        self._history = history  # full action string
        self._round_history = round_history  # actions in current round ('p', 'b')

    def current_player(self) -> int:
        if self._round_num == 0 or self._round_num == 2:
            return CHANCE_PLAYER
        if self.is_terminal():
            return -2
        # Round 1 or 3 betting:
        # P0 acts first in each betting round, then alternate
        return 0 if len(self._round_history) % 2 == 0 else 1

    def legal_actions(self) -> List[int]:
        if self.is_terminal() or self.current_player() == CHANCE_PLAYER:
            return []
        # Action 0: Pass/Check/Fold
        # Action 1: Bet/Call/Raise
        # Maximum 2 bets/raises per round (e.g. bet, raise)
        num_bets = self._round_history.count("b")
        if num_bets >= 2 and self._round_history.endswith("b"):
            # Can only fold (0) or call (1) - calling does not raise again
            return [0, 1]
        return [0, 1]

    def is_terminal(self) -> bool:
        if self._round_num == 4:
            return True
        # Check if someone folded in round 1 or round 3
        # Folding occurs when a player passes facing a bet ('bp' or 'pbp' or 'bbp')
        h = self._round_history
        if h in ("bp", "pbp", "bbp"):
            return True
        return False

    def is_showdown(self) -> bool:
        """Returns True if hand reached showdown at round 4 without folding."""
        return self._round_num == 4 and self._round_history not in ("bp", "pbp", "bbp")

    def returns(self) -> List[float]:
        if not self.is_terminal():
            return [0.0, 0.0]

        h = self._round_history
        # Case 1: Fold
        if h == "bp":
            # Current player (P1) folded facing P0's bet
            # P0 wins P1's contributed chips
            p0_win = float(self._bets[1])
            return [p0_win, -p0_win]
        elif h in ("pbp", "bbp"):
            # Player who faced bet folded
            folder = 0 if len(h) % 2 != 0 else 1
            winner = 1 - folder
            win_amount = float(self._bets[folder])
            return [win_amount, -win_amount] if winner == 0 else [-win_amount, win_amount]

        # Case 2: Showdown at end of round 3
        c0, c1, b = self._cards[0], self._cards[1], self._board
        r0, r1, rb = card_rank(c0), card_rank(c1), card_rank(b)

        p0_pair = (r0 == rb)
        p1_pair = (r1 == rb)

        if p0_pair and not p1_pair:
            winner = 0
        elif p1_pair and not p0_pair:
            winner = 1
        elif r0 > r1:
            winner = 0
        elif r1 > r0:
            winner = 1
        else:
            # Tie: split pot, 0 net return
            return [0.0, 0.0]

        win_amount = float(self._bets[1 - winner])
        return [win_amount, -win_amount] if winner == 0 else [-win_amount, win_amount]

    def apply_action(self, action: int) -> "LeducState":
        act_char = "p" if action == 0 else "b"
        new_hist = self._history + act_char
        new_round_hist = self._round_history + act_char
        new_bets = list(self._bets)

        bet_size = 2 if self._round_num == 1 else 4
        player = self.current_player()

        if action == 1:
            # Bet or Call
            # Bring player's contribution up to the opponent's plus bet_size if raising,
            # or match opponent's if calling
            opp = 1 - player
            if new_bets[player] < new_bets[opp]:
                # Calling
                new_bets[player] = new_bets[opp]
            else:
                # Opening bet or raising
                new_bets[player] = new_bets[opp] + bet_size

        # Check if round ends
        # Round ends on:
        # - Fold: 'bp', 'pbp', 'bbp' -> terminal
        if new_round_hist in ("bp", "pbp", "bbp"):
            return LeducState(
                cards=self._cards,
                board=self._board,
                round_num=4,  # Terminal
                bets=new_bets,
                history=new_hist,
                round_history=new_round_hist,
            )

        # Round transitions to next round on:
        # - 'pp' (check-check)
        # - 'pb' followed by call: 'pbb'
        # - 'bb' (bet-call)
        # - 'bbb' (bet-raise-call)
        round_complete = new_round_hist in ("pp", "pbb", "bb", "bbb")

        if round_complete:
            if self._round_num == 1:
                # Move to flop dealing (chance node)
                return LeducState(
                    cards=self._cards,
                    board=None,
                    round_num=2,  # Chance node for flop
                    bets=new_bets,
                    history=new_hist + "/",
                    round_history="",
                )
            elif self._round_num == 3:
                # Flop betting completed -> showdown
                return LeducState(
                    cards=self._cards,
                    board=self._board,
                    round_num=4,  # Terminal
                    bets=new_bets,
                    history=new_hist,
                    round_history=new_round_hist,
                )

        return LeducState(
            cards=self._cards,
            board=self._board,
            round_num=self._round_num,
            bets=new_bets,
            history=new_hist,
            round_history=new_round_hist,
        )

    def chance_outcomes(self) -> List[Tuple[Any, float]]:
        if self._round_num == 0:
            # Deal 2 cards out of 6: 30 ordered pairs, each prob 1/30
            outcomes = []
            prob = 1.0 / 30.0
            for c0 in range(6):
                for c1 in range(6):
                    if c0 != c1:
                        outcomes.append(((c0, c1), prob))
            return outcomes
        elif self._round_num == 2:
            # Deal 1 board card out of 4 remaining cards, each prob 1/4
            c0, c1 = self._cards
            remaining = [c for c in range(6) if c != c0 and c != c1]
            prob = 1.0 / float(len(remaining))
            return [(c, prob) for c in remaining]
        return []

    def apply_chance_outcome(self, outcome: Any) -> "LeducState":
        if self._round_num == 0:
            return LeducState(
                cards=outcome,
                board=None,
                round_num=1,
                bets=[1, 1],
                history="",
                round_history="",
            )
        elif self._round_num == 2:
            return LeducState(
                cards=self._cards,
                board=outcome,
                round_num=3,
                bets=list(self._bets),
                history=self._history + CARD_REPR[outcome],
                round_history="",
            )
        raise RuntimeError("Invalid chance state")

    def information_set_key(self, player: int) -> str:
        """Constructs canonical information set key for player.
        Contains:
          - Player's private card rank (J, Q, K)
          - Board card rank if revealed
          - History of public actions and board card
        """
        private_rank = LEDUC_RANKS[card_rank(self._cards[player])]
        if self._round_num <= 1:
            # Preflop: only sees own card and history
            return f"{private_rank}:{self._history}"
        else:
            # Flop: sees own card, board card rank, and history
            board_rank = LEDUC_RANKS[card_rank(self._board)]
            return f"{private_rank}|{board_rank}:{self._history}"


def new_leduc_game() -> LeducState:
    return LeducState(cards=None, board=None, round_num=0)
