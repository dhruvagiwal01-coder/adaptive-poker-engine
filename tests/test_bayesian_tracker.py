"""Tests for Bayesian Opponent Tracker and Adaptive Exploiter."""

import numpy as np
import pytest
from games.kuhn import new_kuhn_game
from solver.cfr_solver import CFRSolver
from exploiter.bayesian_model import DirichletBelief, BayesianOpponentTracker
from exploiter.adaptive_agent import AdaptiveAgent
from arena.players import CallingStationPlayer, GTOPlayer, AdaptivePlayer
from arena.simulator import Arena


def test_dirichlet_belief_conjugate_update():
    prior = np.array([0.5, 0.5])
    # Test standard conjugate updating without decay
    belief_static = DirichletBelief(num_actions=2, prior_probs=prior, prior_pseudocount=10.0, decay_factor=1.0)
    assert np.allclose(belief_static.posterior_mean, [0.5, 0.5])
    initial_var = belief_static.posterior_variance[0]

    for _ in range(40):
        belief_static.observe(1)

    assert belief_static.posterior_mean[1] > 0.85
    assert belief_static.posterior_variance[0] < initial_var

    # Test dynamic updating with exponential decay
    belief_decay = DirichletBelief(num_actions=2, prior_probs=prior, prior_pseudocount=6.0, decay_factor=0.95)
    for _ in range(30):
        belief_decay.observe(1)
    assert belief_decay.posterior_mean[1] > 0.80

    # Opponent shifts style: plays action 0 for 15 rounds
    for _ in range(15):
        belief_decay.observe(0)
    # The decayed belief should quickly unlearn action 1 and favor action 0
    assert belief_decay.posterior_mean[0] > belief_decay.posterior_mean[1]


def test_kl_divergence_detection():
    gto_profile = {"K": np.array([0.7, 0.3])}
    tracker = BayesianOpponentTracker(gto_profile=gto_profile, prior_pseudocount=10.0)

    # Before observations, KL divergence is very close to 0
    kl_initial = tracker.kl_divergence("K")
    assert kl_initial < 1e-4

    # Opponent exhibits strong bias (always takes action 1)
    for _ in range(50):
        tracker.record_action("K", 1)

    kl_after = tracker.kl_divergence("K")
    assert kl_after > 0.3, f"KL divergence should detect strong bias: got {kl_after}"


def test_adaptive_agent_in_arena():
    # 1. Train quick GTO solver on Kuhn
    solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    solver.train(500)
    gto_profile = solver.get_average_strategy_profile()

    # 2. Instantiate agents
    gto_agent = GTOPlayer(profile=gto_profile)
    adaptive_core = AdaptiveAgent(
        player_id=0,
        game_factory=new_kuhn_game,
        gto_profile=gto_profile,
        lambda_max=0.8,
    )
    adaptive_player = AdaptivePlayer(adaptive_agent=adaptive_core)
    calling_station = CallingStationPlayer()

    # 3. Simulate match
    arena = Arena(game_factory=new_kuhn_game)
    match_result = arena.run_match(adaptive_player, calling_station, num_hands=200)

    # Verify simulation completed and tracked statistics
    assert match_result.num_hands == 200
    assert len(match_result.cumulative_profit) == 200
    assert isinstance(match_result.bb_per_100, float)
