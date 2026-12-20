"""CFR and CFR+ Solver for Two-Player Zero-Sum Extensive-Form Games."""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from games.base_game import GameState, CHANCE_PLAYER
from .cfr_node import CFRNode
from .exploitability import compute_nash_exploitability


class CFRSolver:
    """Counterfactual Regret Minimization Solver supporting Vanilla CFR and CFR+.

    In Vanilla CFR:
      - Regret accumulates without bounds: R(a) += pi_{-i} * (u(a) - u(sigma))
      - Strategy sums accumulate with reach probability: s(a) += pi_i * sigma(a)
      - Convergence rate is O(1 / sqrt(T))

    In CFR+ (Tammelin et al., 2014):
      - Negative cumulative regrets are clipped to 0 at every step: R(a) = max(0, R(a) + ...)
      - Linear weighting is applied to strategy accumulation (iteration t weighted by t)
      - Convergence rate is significantly faster: empirically O(1 / T)
    """

    def __init__(self, game_factory: Callable[[], GameState], use_cfr_plus: bool = True):
        self.game_factory = game_factory
        self.use_cfr_plus = use_cfr_plus
        self.nodes: Dict[str, CFRNode] = {}
        self.iterations = 0

    def get_or_create_node(self, key: str, num_actions: int) -> CFRNode:
        if key not in self.nodes:
            self.nodes[key] = CFRNode(key, num_actions)
        return self.nodes[key]

    def train(self, num_iterations: int) -> None:
        """Runs CFR/CFR+ for the specified number of iterations."""
        for _ in range(num_iterations):
            self.iterations += 1
            # Run traversal for both players
            for player in (0, 1):
                root = self.game_factory()
                self._cfr(
                    state=root,
                    traversing_player=player,
                    pi_0=1.0,
                    pi_1=1.0,
                    pi_chance=1.0,
                    iteration=self.iterations,
                )

    def _cfr(
        self,
        state: GameState,
        traversing_player: int,
        pi_0: float,
        pi_1: float,
        pi_chance: float,
        iteration: int,
    ) -> float:
        """Recursive CFR tree traversal."""
        if state.is_terminal():
            payoffs = state.returns()
            return payoffs[traversing_player]

        curr_player = state.current_player()

        # Chance node
        if curr_player == CHANCE_PLAYER:
            outcomes = state.chance_outcomes()
            expected_util = 0.0
            for outcome, prob in outcomes:
                next_state = state.apply_chance_outcome(outcome)
                util = self._cfr(
                    state=next_state,
                    traversing_player=traversing_player,
                    pi_0=pi_0,
                    pi_1=pi_1,
                    pi_chance=pi_chance * prob,
                    iteration=iteration,
                )
                expected_util += prob * util
            return expected_util

        # Player decision node
        actions = state.legal_actions()
        num_actions = len(actions)
        info_key = state.information_set_key(curr_player)
        node = self.get_or_create_node(info_key, num_actions)

        # Get current strategy via regret matching
        current_strategy = node.get_current_strategy()
        action_utils = np.zeros(num_actions, dtype=np.float64)
        node_util = 0.0

        for a_idx, action in enumerate(actions):
            next_state = state.apply_action(action)
            action_prob = current_strategy[a_idx]

            if curr_player == 0:
                child_pi_0 = pi_0 * action_prob
                child_pi_1 = pi_1
            else:
                child_pi_0 = pi_0
                child_pi_1 = pi_1 * action_prob

            util = self._cfr(
                state=next_state,
                traversing_player=traversing_player,
                pi_0=child_pi_0,
                pi_1=child_pi_1,
                pi_chance=pi_chance,
                iteration=iteration,
            )
            action_utils[a_idx] = util
            node_util += action_prob * util

        # Update regrets and strategy if this is the traversing player
        if curr_player == traversing_player:
            opp_reach = pi_1 if traversing_player == 0 else pi_0
            my_reach = pi_0 if traversing_player == 0 else pi_1
            cf_reach = opp_reach * pi_chance

            for a_idx in range(num_actions):
                regret = action_utils[a_idx] - node_util
                if self.use_cfr_plus:
                    # CFR+: clip cumulative regret at 0
                    node.regret_sum[a_idx] = max(0.0, node.regret_sum[a_idx] + cf_reach * regret)
                else:
                    # Vanilla CFR
                    node.regret_sum[a_idx] += cf_reach * regret

            # Accumulate average strategy
            # For CFR+, use linear iteration weighting: iteration * my_reach
            weight = (iteration if self.use_cfr_plus else 1.0) * my_reach
            for a_idx in range(num_actions):
                node.strategy_sum[a_idx] += weight * current_strategy[a_idx]

        return node_util

    def get_average_strategy_profile(self) -> Dict[str, np.ndarray]:
        """Returns map from information set keys to their converged average strategy."""
        return {key: node.get_average_strategy() for key, node in self.nodes.items()}

    def compute_exploitability(self) -> float:
        """Computes the game-theoretic exploitability of the current average strategy profile.
        Exploitability = 0.5 * (BestResponse_0_vs_Strategy_1 + BestResponse_1_vs_Strategy_0).
        At exact Nash equilibrium, exploitability = 0.
        """
        avg_profile = self.get_average_strategy_profile()
        return compute_nash_exploitability(self.game_factory, avg_profile)


