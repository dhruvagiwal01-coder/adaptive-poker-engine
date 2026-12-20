"""Unit tests for Texas Hold'em game engine and AI bot."""

import pytest
from games.texas_holdem import TexasHoldemGame, Street
from exploiter.texas_bot import TexasHoldemBot
from core.card import Card, cards_from_str


def test_texas_holdem_initialization():
    game = TexasHoldemGame(sb=1, bb=2, stack_p0=200, stack_p1=200, sb_player=0)
    assert len(game.hole_cards[0]) == 2
    assert len(game.hole_cards[1]) == 2
    assert len(game.board) == 0
    assert game.street == Street.PREFLOP
    assert game.pot == 3  # SB (1) + BB (2)
    assert game.stacks[0] == 199
    assert game.stacks[1] == 198


def test_texas_holdem_street_progression():
    game = TexasHoldemGame(sb=1, bb=2, stack_p0=200, stack_p1=200, sb_player=0)
    # Preflop: P0 calls 1, P1 checks
    game.apply_action("call")
    assert game.pot == 4
    game.apply_action("check")

    # Flop dealt
    assert game.street == Street.FLOP
    assert len(game.board) == 3

    # Flop: P1 checks, P0 checks
    game.apply_action("check")
    game.apply_action("check")

    # Turn dealt
    assert game.street == Street.TURN
    assert len(game.board) == 4

    # Turn: P1 checks, P0 checks
    game.apply_action("check")
    game.apply_action("check")

    # River dealt
    assert game.street == Street.RIVER
    assert len(game.board) == 5

    # River: P1 checks, P0 checks
    game.apply_action("check")
    game.apply_action("check")

    # Showdown
    assert game.hand_ended is True
    winner, amt, desc = game.showdown_result()
    assert winner in (0, 1, -1)


def test_texas_bot_equity_estimation():
    bot = TexasHoldemBot(bot_id=1, num_simulations=500)
    # Pocket Aces vs random hand on dry board
    my_hole = cards_from_str("As Ah")
    board = cards_from_str("2c 7d Kh")
    equity = bot.estimate_equity(my_hole, board)
    # Pocket Aces on K-7-2 rainbow should have very high equity (>80%)
    assert equity > 0.80, f"Expected equity > 80%, got {equity:.2f}"
