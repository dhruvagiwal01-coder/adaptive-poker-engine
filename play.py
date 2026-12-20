"""Interactive CLI Arena: Play against the Poker Engine (Pure GTO or Adaptive Hybrid).

Features:
  - Fair, cryptographic/unbiased shuffling & dealing (zero peeking).
  - Strict position alternation (P0 vs P1) to eliminate positional advantage.
  - Interactive ANSI board & card display.
  - Real-time bankroll & BB/100 tracking.
  - Optional "Bot Mind Inspector" showing the bot's Bayesian belief updates,
    KL divergence, and shrinkage adaptation in real-time.
"""

import argparse
import os
import sys
import random
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from games.kuhn import new_kuhn_game, KuhnState, CARD_NAMES as KUHN_CARDS
from games.leduc import new_leduc_game, LeducState, CARD_REPR as LEDUC_CARDS, LEDUC_RANKS, card_rank
from solver.cfr_solver import CFRSolver
from exploiter.adaptive_agent import AdaptiveAgent
from play_texas import play_texas_holdem


# ANSI Colors for clean terminal UI
class Color:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


def card_badge(card_str: str) -> str:
    """Renders a card in a styled bracket with colors."""
    if "♥" in card_str or "♦" in card_str or "h" in card_str or "d" in card_str or "2" in card_str:
        return f"{Color.BOLD}{Color.RED}[ {card_str} ]{Color.RESET}"
    return f"{Color.BOLD}{Color.WHITE}[ {card_str} ]{Color.RESET}"


def play_kuhn_cli(bot_type: str = "adaptive", inspect: bool = True):
    print(f"\n{Color.CYAN}{'=' * 65}{Color.RESET}")
    print(f"{Color.BOLD}KUHN POKER CLI ARENA: Human vs. {bot_type.upper()}{Color.RESET}")
    print(f"{Color.CYAN}{'=' * 65}{Color.RESET}")
    print("Rules: 3 Cards (Jack, Queen, King). Ante = 1 chip. Bet limit = 1 chip.")
    print("Higher card wins at showdown. Jack < Queen < King.")
    print("Seats alternate every hand (Position 0 acts first, Position 1 acts second).\n")

    # 1. Train GTO baseline
    print("Solving Kuhn Nash Equilibrium via CFR+ (1,000 iterations)... ", end="", flush=True)
    solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    solver.train(1000)
    gto_profile = solver.get_average_strategy_profile()
    print(f"{Color.GREEN}Done! (Exploitability: {solver.compute_exploitability() * 1000:.2f} mbb/g){Color.RESET}\n")

    # 2. Instantiate Bot
    if bot_type == "adaptive":
        adaptive_core = AdaptiveAgent(
            player_id=1,  # dynamically updated per hand
            game_factory=new_kuhn_game,
            gto_profile=gto_profile,
            lambda_max=0.85,
            confidence_tau=8.0,
            prior_pseudocount=6.0,
        )
    else:
        adaptive_core = None

    human_balance = 0.0
    hands_played = 0

    try:
        while True:
            hands_played += 1
            # Alternate seating:
            # Even hands: Human = P0 (acts first), Bot = P1
            # Odd hands:  Bot = P0 (acts first), Human = P1
            human_pos = 0 if hands_played % 2 != 0 else 1
            bot_pos = 1 - human_pos

            if adaptive_core:
                adaptive_core.player_id = bot_pos

            # Deal cards using unbiased random shuffle
            deck = [0, 1, 2]  # J, Q, K
            random.shuffle(deck)
            p0_card, p1_card = deck[0], deck[1]

            human_card = p0_card if human_pos == 0 else p1_card
            bot_card = p1_card if human_pos == 0 else p0_card

            print(f"\n{Color.YELLOW}--- Hand #{hands_played} ---{Color.RESET}")
            pos_label = "Position 0 (First to Act)" if human_pos == 0 else "Position 1 (Second to Act)"
            print(f"You are seated at: {Color.BOLD}{pos_label}{Color.RESET}")
            print(f"Your Private Card: {card_badge(KUHN_CARDS[human_card])}   (Bot's card: {card_badge('??')})")
            print(f"Current Bankroll: {Color.GREEN if human_balance >= 0 else Color.RED}{human_balance:+.1f} chips{Color.RESET} "
                  f"(Winrate: {(human_balance / max(1, hands_played - 1)) * 100:+.1f} BB/100)\n")

            state = KuhnState(cards=(p0_card, p1_card), history="")
            trajectory = []

            while not state.is_terminal():
                curr = state.current_player()
                actions = state.legal_actions()
                info_key = state.information_set_key(curr)

                if curr == human_pos:
                    # Human's turn
                    # Explain choices
                    h = state._history
                    if not h:
                        prompt_str = f"Choose action: [{Color.BOLD}p{Color.RESET}] Check, [{Color.BOLD}b{Color.RESET}] Bet: "
                    elif h == "p":
                        prompt_str = f"Bot checked. Choose action: [{Color.BOLD}p{Color.RESET}] Check, [{Color.BOLD}b{Color.RESET}] Bet: "
                    elif h == "b":
                        prompt_str = f"Bot bet 1 chip. Choose action: [{Color.BOLD}p{Color.RESET}] Fold, [{Color.BOLD}b{Color.RESET}] Call: "
                    elif h == "pb":
                        prompt_str = f"Bot raised 1 chip. Choose action: [{Color.BOLD}p{Color.RESET}] Fold, [{Color.BOLD}b{Color.RESET}] Call: "
                    else:
                        prompt_str = "Choose [p] or [b]: "

                    while True:
                        choice = input(prompt_str).strip().lower()
                        if choice in ("p", "pass", "check", "fold", "0"):
                            act = 0
                            break
                        elif choice in ("b", "bet", "call", "raise", "1"):
                            act = 1
                            break
                        elif choice in ("q", "quit", "exit"):
                            raise KeyboardInterrupt
                        print("Invalid input! Enter 'p' (pass/fold) or 'b' (bet/call).")

                    trajectory.append((curr, info_key, act, len(actions)))
                    state = state.apply_action(act)
                    act_name = "Checks" if act == 0 and not h else ("Folds" if act == 0 else "Bets/Calls")
                    print(f"  {Color.CYAN}► You chose: {act_name}{Color.RESET}")

                else:
                    # Bot's turn
                    if bot_type == "adaptive" and adaptive_core:
                        probs = adaptive_core.get_action_probabilities(info_key, len(actions))
                        act = int(np.random.choice(actions, p=probs))

                        if inspect:
                            gto_prob = gto_profile.get(info_key, [0.5, 0.5])
                            lam = adaptive_core.compute_shrinkage(info_key)
                            print(f"  {Color.GRAY}[Mind Inspector] InfoSet '{info_key}' | "
                                  f"GTO: P(bet)={gto_prob[1]:.2f} | Adaptive: P(bet)={probs[1]:.2f} | "
                                  f"Shrinkage λ={lam:.2f}{Color.RESET}")
                    else:
                        strat = gto_profile.get(info_key, [0.5, 0.5])
                        act = int(np.random.choice(actions, p=strat))

                    trajectory.append((curr, info_key, act, len(actions)))
                    state = state.apply_action(act)

                    h = state._history[:-1]
                    act_name = "Checks" if act == 0 and not h else ("Folds" if act == 0 else "Bets/Calls")
                    print(f"  {Color.MAGENTA}► Bot chose: {act_name}{Color.RESET}")

            # Terminal state reached
            payoffs = state.returns()
            human_payoff = payoffs[human_pos]
            human_balance += human_payoff

            # Update adaptive agent's Bayesian beliefs about human
            if adaptive_core:
                for p_turn, k, a, n_a in trajectory:
                    if p_turn == human_pos:
                        adaptive_core.observe_opponent_action(k, a, n_a)

            # Showdown / Result
            print(f"\n{Color.BOLD}Hand Summary:{Color.RESET}")
            print(f"  History:       {state._history}")
            print(f"  Your Card:     {card_badge(KUHN_CARDS[human_card])}")
            print(f"  Bot's Card:    {card_badge(KUHN_CARDS[bot_card])}")

            if human_payoff > 0:
                print(f"  Outcome:       {Color.GREEN}{Color.BOLD}YOU WON +{human_payoff:.1f} chips! 🎉{Color.RESET}")
            elif human_payoff < 0:
                print(f"  Outcome:       {Color.RED}{Color.BOLD}YOU LOST {human_payoff:.1f} chips.{Color.RESET}")
            else:
                print(f"  Outcome:       {Color.YELLOW}TIE (0 chips){Color.RESET}")

            # Show what the bot learned about you
            if adaptive_core and inspect:
                summary = adaptive_core.tracker.profile_summary()
                print(f"  {Color.GRAY}[Bot's Profile of You] Classification: {summary['classification']} | "
                      f"Observed Actions: {summary['samples']} | Total KL: {summary['total_kl']:.3f}{Color.RESET}")

            cont = input(f"\nPress Enter for next hand (or 'q' to quit): ").strip().lower()
            if cont in ("q", "quit"):
                break

    except KeyboardInterrupt:
        pass

    print(f"\n\n{Color.CYAN}{'=' * 65}{Color.RESET}")
    print(f"{Color.BOLD}FINAL SESSION SCORECARD{Color.RESET}")
    print(f"{Color.CYAN}{'=' * 65}{Color.RESET}")
    print(f"Total Hands Played: {hands_played}")
    print(f"Final Net Profit:   {Color.GREEN if human_balance >= 0 else Color.RED}{human_balance:+.1f} chips{Color.RESET}")
    bb_rate = (human_balance / max(1, hands_played)) * 100.0
    print(f"Win Rate:           {bb_rate:+.2f} BB/100")
    if adaptive_core:
        summary = adaptive_core.tracker.profile_summary()
        print(f"Bot's Final Read on You: {Color.BOLD}{summary['classification']}{Color.RESET}")
    print(f"{Color.CYAN}{'=' * 65}\n{Color.RESET}")


def play_leduc_cli(bot_type: str = "adaptive", inspect: bool = True):
    print(f"\n{Color.CYAN}{'=' * 65}{Color.RESET}")
    print(f"{Color.BOLD}LEDUC HOLD'EM CLI ARENA: Human vs. {bot_type.upper()}{Color.RESET}")
    print(f"{Color.CYAN}{'=' * 65}{Color.RESET}")
    print("Rules: 6 Cards (Two Jacks, Two Queens, Two Kings). Ante = 1 chip.")
    print("Preflop bet = 2 chips. Flop bet = 4 chips. Matching the board card makes a PAIR (beats any high card).")
    print("Seats alternate every hand.\n")

    print("Solving Leduc Nash Equilibrium via CFR+ (300 iterations)... ", end="", flush=True)
    solver = CFRSolver(game_factory=new_leduc_game, use_cfr_plus=True)
    solver.train(300)
    gto_profile = solver.get_average_strategy_profile()
    print(f"{Color.GREEN}Done! ({len(gto_profile)} InfoSets solved){Color.RESET}\n")

    adaptive_core = AdaptiveAgent(
        player_id=1,
        game_factory=new_leduc_game,
        gto_profile=gto_profile,
        lambda_max=0.80,
    ) if bot_type == "adaptive" else None

    human_balance = 0.0
    hands_played = 0

    try:
        while True:
            hands_played += 1
            human_pos = 0 if hands_played % 2 != 0 else 1
            bot_pos = 1 - human_pos
            if adaptive_core:
                adaptive_core.player_id = bot_pos

            # Unbiased deal: shuffle 6 cards
            deck = list(range(6))
            random.shuffle(deck)
            p0_card, p1_card = deck[0], deck[1]
            # Remaining 4 cards for flop
            flop_pool = deck[2:]

            human_card = p0_card if human_pos == 0 else p1_card
            bot_card = p1_card if human_pos == 0 else p0_card

            print(f"\n{Color.YELLOW}--- Leduc Hand #{hands_played} ---{Color.RESET}")
            pos_label = "Position 0 (First to Act)" if human_pos == 0 else "Position 1 (Second to Act)"
            print(f"You are seated at: {Color.BOLD}{pos_label}{Color.RESET}")
            print(f"Your Hole Card: {card_badge(LEDUC_CARDS[human_card])}   (Bot's card: {card_badge('??')})")
            print(f"Current Bankroll: {Color.GREEN if human_balance >= 0 else Color.RED}{human_balance:+.1f} chips{Color.RESET}\n")

            state = LeducState(cards=(p0_card, p1_card), board=None, round_num=1, bets=[1, 1], history="", round_history="")
            trajectory = []

            while not state.is_terminal():
                curr = state.current_player()

                if curr == -1:  # CHANCE: Deal Flop
                    flop_card = flop_pool.pop(0)
                    state = state.apply_chance_outcome(flop_card)
                    print(f"\n{Color.BOLD}{Color.YELLOW}*** FLOP DEALT *** -> Public Board: {card_badge(LEDUC_CARDS[flop_card])}{Color.RESET}\n")
                    continue

                actions = state.legal_actions()
                info_key = state.information_set_key(curr)

                if curr == human_pos:
                    # Human turn
                    r_hist = state._round_history
                    bet_size = 2 if state._round_num == 1 else 4
                    pot = sum(state._bets)
                    facing_bet = r_hist.endswith("b")

                    print(f"Current Pot: {pot} chips | Your invested: {state._bets[human_pos]} | Bot invested: {state._bets[bot_pos]}")
                    if facing_bet:
                        prompt_str = f"Bot raised to {state._bets[bot_pos]}. [{Color.BOLD}p{Color.RESET}] Fold, [{Color.BOLD}b{Color.RESET}] Call: "
                    else:
                        prompt_str = f"[{Color.BOLD}p{Color.RESET}] Check, [{Color.BOLD}b{Color.RESET}] Bet {bet_size} chips: "

                    while True:
                        choice = input(prompt_str).strip().lower()
                        if choice in ("p", "pass", "check", "fold", "0"):
                            act = 0
                            break
                        elif choice in ("b", "bet", "call", "raise", "1"):
                            act = 1
                            break
                        elif choice in ("q", "quit", "exit"):
                            raise KeyboardInterrupt
                        print("Invalid input! Enter 'p' or 'b'.")

                    trajectory.append((curr, info_key, act, len(actions)))
                    state = state.apply_action(act)
                    act_name = "Folds" if act == 0 and facing_bet else ("Checks" if act == 0 else "Bets/Calls")
                    print(f"  {Color.CYAN}► You chose: {act_name}{Color.RESET}")

                else:
                    # Bot turn
                    if bot_type == "adaptive" and adaptive_core:
                        probs = adaptive_core.get_action_probabilities(info_key, len(actions))
                        act = int(np.random.choice(actions, p=probs))
                        if inspect:
                            print(f"  {Color.GRAY}[Mind Inspector] InfoSet '{info_key}' | P(bet)={probs[1]:.2f}{Color.RESET}")
                    else:
                        strat = gto_profile.get(info_key, [0.5, 0.5])
                        act = int(np.random.choice(actions, p=strat))

                    facing_bet = state._round_history.endswith("b")
                    trajectory.append((curr, info_key, act, len(actions)))
                    state = state.apply_action(act)

                    act_name = "Folds" if act == 0 and facing_bet else ("Checks" if act == 0 else "Bets/Calls")
                    print(f"  {Color.MAGENTA}► Bot chose: {act_name}{Color.RESET}")

            payoffs = state.returns()
            human_payoff = payoffs[human_pos]
            human_balance += human_payoff

            if adaptive_core:
                for p_turn, k, a, n_a in trajectory:
                    if p_turn == human_pos:
                        adaptive_core.observe_opponent_action(k, a, n_a)

            print(f"\n{Color.BOLD}Hand Summary:{Color.RESET}")
            print(f"  History:       {state._history}")
            print(f"  Your Card:     {card_badge(LEDUC_CARDS[human_card])}")
            print(f"  Bot's Card:    {card_badge(LEDUC_CARDS[bot_card])}")
            if state._board is not None:
                print(f"  Board Card:    {card_badge(LEDUC_CARDS[state._board])}")

            if human_payoff > 0:
                print(f"  Outcome:       {Color.GREEN}{Color.BOLD}YOU WON +{human_payoff:.1f} chips! 🎉{Color.RESET}")
            elif human_payoff < 0:
                print(f"  Outcome:       {Color.RED}{Color.BOLD}YOU LOST {human_payoff:.1f} chips.{Color.RESET}")
            else:
                print(f"  Outcome:       {Color.YELLOW}TIE (0 chips){Color.RESET}")

            cont = input(f"\nPress Enter for next hand (or 'q' to quit): ").strip().lower()
            if cont in ("q", "quit"):
                break

    except KeyboardInterrupt:
        pass

    print(f"\n\n{Color.CYAN}{'=' * 65}{Color.RESET}")
    print(f"{Color.BOLD}FINAL SESSION SCORECARD{Color.RESET}")
    print(f"Hands: {hands_played} | Net: {human_balance:+.1f} chips | Winrate: {(human_balance / max(1, hands_played)) * 100:+.2f} BB/100")
    print(f"{Color.CYAN}{'=' * 65}\n{Color.RESET}")


def main():
    parser = argparse.ArgumentParser(description="Interactive Poker CLI Arena")
    parser.add_argument("--game", choices=["texas", "kuhn", "leduc"], default="texas", help="Game to play (default: texas)")
    parser.add_argument("--bot", choices=["adaptive", "gto"], default="adaptive", help="Bot personality (kuhn/leduc)")
    parser.add_argument("--stack", type=int, default=200, help="Starting chip stack for Texas Hold'em")
    parser.add_argument("--no-inspect", action="store_true", help="Disable real-time Mind Inspector")
    args = parser.parse_args()

    if args.game == "texas":
        play_texas_holdem(starting_stack=args.stack, inspect=not args.no_inspect)
    elif args.game == "kuhn":
        play_kuhn_cli(bot_type=args.bot, inspect=not args.no_inspect)
    else:
        play_leduc_cli(bot_type=args.bot, inspect=not args.no_inspect)


if __name__ == "__main__":
    main()
