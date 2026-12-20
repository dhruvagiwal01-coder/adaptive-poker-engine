"""Unit tests for Card and Evaluator."""

import pytest
from core.card import Card, Rank, Suit, cards_from_str
from core.evaluator import Evaluator, HandCategory


def test_card_creation_and_parsing():
    c = Card.from_str("As")
    assert c.rank == Rank.ACE
    assert c.suit == Suit.SPADES
    assert str(c) == "As"

    c2 = Card.from_str("7h")
    assert c2.rank == Rank.SEVEN
    assert c2.suit == Suit.HEARTS
    assert str(c2) == "7h"

    cards = cards_from_str("As Kh Qd Jc Th")
    assert len(cards) == 5
    assert str(cards[0]) == "As"
    assert str(cards[4]) == "Th"


def test_royal_flush():
    cards = cards_from_str("As Ks Qs Js Ts")
    score = Evaluator.evaluate_5(*cards)
    assert score == 1
    assert Evaluator.get_rank_class(score) == HandCategory.STRAIGHT_FLUSH


def test_steel_wheel():
    # 5-4-3-2-A of spades
    cards = cards_from_str("5s 4s 3s 2s As")
    score = Evaluator.evaluate_5(*cards)
    assert score == 10
    assert Evaluator.get_rank_class(score) == HandCategory.STRAIGHT_FLUSH


def test_four_of_a_kind():
    cards = cards_from_str("Ac As Ah Ad Kd")
    score = Evaluator.evaluate_5(*cards)
    assert Evaluator.get_rank_class(score) == HandCategory.FOUR_OF_A_KIND
    assert score == 11  # Quad Aces, King kicker is top quads


def test_full_house_vs_flush():
    fh = cards_from_str("As Ah Ad Ks Kh")
    flush = cards_from_str("As 9s 7s 4s 2s")
    score_fh = Evaluator.evaluate_5(*fh)
    score_flush = Evaluator.evaluate_5(*flush)

    assert Evaluator.get_rank_class(score_fh) == HandCategory.FULL_HOUSE
    assert Evaluator.get_rank_class(score_flush) == HandCategory.FLUSH
    # Lower score is better
    assert score_fh < score_flush


def test_seven_card_eval():
    # Hole: As Ks, Board: Qs Js Ts 2c 3d -> Royal Flush
    cards = cards_from_str("As Ks Qs Js Ts 2c 3d")
    score = Evaluator.evaluate_7(cards)
    assert score == 1
    assert Evaluator.get_rank_class(score) == HandCategory.STRAIGHT_FLUSH


def test_pairs_comparison():
    pair_aces = cards_from_str("As Ah Kd Qd Jd")
    pair_kings = cards_from_str("Ks Kh Ad Qd Jd")
    score_aces = Evaluator.evaluate_5(*pair_aces)
    score_kings = Evaluator.evaluate_5(*pair_kings)

    assert Evaluator.get_rank_class(score_aces) == HandCategory.ONE_PAIR
    assert Evaluator.get_rank_class(score_kings) == HandCategory.ONE_PAIR
    assert score_aces < score_kings
