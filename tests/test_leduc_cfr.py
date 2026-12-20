"""Tests for CFR+ on Leduc Hold'em."""

import pytest
from games.leduc import new_leduc_game
from solver.cfr_solver import CFRSolver


def test_leduc_cfr_plus_training():
    solver = CFRSolver(game_factory=new_leduc_game, use_cfr_plus=True)
    # Train for 200 iterations
    solver.train(200)

    profile = solver.get_average_strategy_profile()
    # Leduc has hundreds of information sets
    assert len(profile) > 50, f"Expected >50 infosets, found {len(profile)}"

    # In Leduc, preflop:
    # J: should have higher fold/check tendency than K
    # K: should have higher bet/call tendency
    k_preflop = profile.get("K:")
    j_preflop = profile.get("J:")

    assert k_preflop is not None
    assert j_preflop is not None
    # Action 1 is bet/call
    assert k_preflop[1] > j_preflop[1], "King should bet/call more often than Jack preflop"


def test_leduc_pair_aggression():
    solver = CFRSolver(game_factory=new_leduc_game, use_cfr_plus=True)
    solver.train(300)
    profile = solver.get_average_strategy_profile()

    # On flop when player hits pair, e.g. K with board K -> 'K|K:/'
    # Player should strongly bet/call (action 1) compared to a missed flop like J with board K -> 'J|K:/'
    pair_strat = profile.get("K|K:/")
    miss_strat = profile.get("J|K:/")

    if pair_strat is not None and miss_strat is not None:
        assert pair_strat[1] > miss_strat[1], "Paired hand should be more aggressive than missed hand"
