"""Match simulator and performance benchmarking arena."""

from typing import Callable, Dict, List, Tuple
import numpy as np

from games.base_game import GameState, CHANCE_PLAYER
from .players import BasePlayer


class MatchResult:
    def __init__(
        self,
        player_a_name: str,
        player_b_name: str,
        num_hands: int,
        p_a_payoffs: np.ndarray,
    ):
        self.player_a_name = player_a_name
        self.player_b_name = player_b_name
        self.num_hands = num_hands
        self.p_a_payoffs = p_a_payoffs
        self.cumulative_profit = np.cumsum(p_a_payoffs)

    @property
    def total_profit(self) -> float:
        return float(np.sum(self.p_a_payoffs))

    @property
    def bb_per_100(self) -> float:
        """Standard poker metric: Big Blinds won per 100 hands (assuming 1 chip = 1 BB)."""
        return float((self.total_profit / self.num_hands) * 100.0)

    @property
    def standard_error(self) -> float:
        """Standard error of winrate in BB/100."""
        std_dev = float(np.std(self.p_a_payoffs))
        return float((std_dev / np.sqrt(self.num_hands)) * 100.0)

    @property
    def sharpe_ratio(self) -> float:
        """Risk-adjusted edge: mean / std_dev per hand."""
        std = np.std(self.p_a_payoffs)
        return float(np.mean(self.p_a_payoffs) / std) if std > 0 else 0.0

    def summary(self) -> str:
        return (
            f"=== Match Result: {self.player_a_name} vs {self.player_b_name} ===\n"
            f"Hands Played:    {self.num_hands:,}\n"
            f"Net Profit:      {self.total_profit:+.2f} chips\n"
            f"Win Rate:        {self.bb_per_100:+.2f} ± {self.standard_error:.2f} BB/100\n"
            f"Sharpe Ratio:    {self.sharpe_ratio:+.4f}"
        )


class Arena:
    """Simulates matches between two agents with position alternation."""

    def __init__(self, game_factory: Callable[[], GameState]):
        self.game_factory = game_factory

    def play_hand(
        self,
        player_0: BasePlayer,
        player_1: BasePlayer,
    ) -> Tuple[float, float]:
        """Plays one complete hand from chance deal to terminal showdown."""
        state = self.game_factory()
        trajectory: List[Tuple[int, str, int, int]] = []

        while not state.is_terminal():
            curr = state.current_player()
            if curr == CHANCE_PLAYER:
                outcomes = state.chance_outcomes()
                probs = [p for _, p in outcomes]
                idx = np.random.choice(len(outcomes), p=probs)
                state = state.apply_chance_outcome(outcomes[idx][0])
            else:
                actions = state.legal_actions()
                info_key = state.information_set_key(curr)
                agent = player_0 if curr == 0 else player_1

                action = agent.act(state, curr)
                trajectory.append((curr, info_key, action, len(actions)))
                state = state.apply_action(action)

        payoffs = state.returns()
        is_sd = getattr(state, "is_showdown", lambda: True)()
        player_0.observe_round(trajectory, payoffs[0], 0, is_showdown=is_sd)
        player_1.observe_round(trajectory, payoffs[1], 1, is_showdown=is_sd)
        player_0.end_hand()
        player_1.end_hand()

        return payoffs[0], payoffs[1]

    def run_match(
        self,
        player_a: BasePlayer,
        player_b: BasePlayer,
        num_hands: int = 1000,
    ) -> MatchResult:
        """Plays `num_hands`, strictly alternating seating to remove position bias."""
        payoffs_a = np.zeros(num_hands, dtype=np.float64)

        for h in range(num_hands):
            if h % 2 == 0:
                # Player A is P0, Player B is P1
                p0_ret, _ = self.play_hand(player_a, player_b)
                payoffs_a[h] = p0_ret
            else:
                # Player B is P0, Player A is P1
                p0_ret, p1_ret = self.play_hand(player_b, player_a)
                payoffs_a[h] = p1_ret

        return MatchResult(
            player_a_name=player_a.name,
            player_b_name=player_b.name,
            num_hands=num_hands,
            p_a_payoffs=payoffs_a,
        )
