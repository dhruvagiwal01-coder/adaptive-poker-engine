"""Tests for CFR+ on Kuhn Poker."""

import numpy as np
import pytest
from games.kuhn import new_kuhn_game
from solver.cfr_solver import CFRSolver


def test_kuhn_cfr_plus_convergence():
    solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    solver.train(1000)

    exploitability = solver.compute_exploitability()
    # Exploitability should be very small (sub-0.01) after 1000 iterations of CFR+
    assert exploitability < 0.01, f"Exploitability {exploitability} is too high"

    profile = solver.get_average_strategy_profile()

    # In Kuhn Poker, P0 with Queen ('Q') should virtually NEVER bet initially
    # actions: 0: pass (check), 1: bet
    q_strat = profile["Q"]
    assert q_strat[0] > 0.95, f"P0 Queen should check: got check={q_strat[0]}, bet={q_strat[1]}"

    # P1 with King facing bet ('K:b') should ALWAYS call (action 1)
    k_face_bet = profile["K:b"]
    assert k_face_bet[1] > 0.95, f"P1 King facing bet should call: got {k_face_bet}"

    # P1 with Jack facing bet ('J:b') should ALWAYS fold (action 0)
    j_face_bet = profile["J:b"]
    assert j_face_bet[0] > 0.95, f"P1 Jack facing bet should fold: got {j_face_bet}"


def test_cfr_plus_faster_than_vanilla():
    # Verify CFR+ converges faster than vanilla CFR in 200 iterations
    vanilla = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=False)
    vanilla.train(200)
    vanilla_exp = vanilla.compute_exploitability()

    cfr_plus = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    cfr_plus.train(200)
    cfr_plus_exp = cfr_plus.compute_exploitability()

    assert cfr_plus_exp < vanilla_exp, f"CFR+ ({cfr_plus_exp}) should have lower exploitability than vanilla ({vanilla_exp})"
