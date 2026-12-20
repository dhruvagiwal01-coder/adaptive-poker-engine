"""Interactive Heads-Up Texas Hold'em Arena: Human vs. Adaptive Monte Carlo Bot.

Features:
  - 52-card standard deck with fair, unbiased random dealing.
  - Strict position alternation (Dealer / Small Blind rotates every hand).
  - Real-time 5-of-7 hand strength evaluation with descriptive names.
  - Live Monte Carlo Equity & Pot Odds calculation in Bot Inspector mode.
  - Bayesian profiling of the human player (VPIP, PFR, Aggression Factor).
"""

import argparse
import os
import sys
import time

# Ensure project root in path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.card import Card, Rank, Suit
from core.evaluator import Evaluator
from games.texas_holdem import (
    TexasHoldemGame,
    Street,
    STREET_NAMES,
    pretty_card,
    pretty_cards,
)
from exploiter.texas_bot import TexasHoldemBot


# ANSI Colors
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_MAGENTA = "\033[95m"
C_GRAY = "\033[90m"


def describe_current_hand(hole: list, board: list) -> str:
    """Returns descriptive ranking of currently held cards (e.g. 'Two Pair (Kings and Jacks)')."""
    all_cards = hole + board
    if len(all_cards) < 5:
        # Preflop or Flop with <5 cards
        r0 = hole[0].rank
        r1 = hole[1].rank
        if r0 == r1:
            return f"Pocket Pair ({hole[0].rank.name.title()}s)"
        is_suited = hole[0].suit == hole[1].suit
        suit_str = "Suited" if is_suited else "Offsuit"
        return f"{hole[0].rank.name.title()}-{hole[1].rank.name.title()} {suit_str}"

    score = Evaluator.evaluate_cards(all_cards)
    return Evaluator.describe_rank(score)


def play_texas_holdem(starting_stack: int = 200, inspect: bool = True):
    print(f"\n{C_CYAN}{'=' * 75}{C_RESET}")
    print(f"{C_BOLD}HEADS-UP TEXAS HOLD'EM ARENA: Human vs. Monte Carlo AI{C_RESET}")
    print(f"{C_CYAN}{'=' * 75}{C_RESET}")
    print("Rules: Standard 52-card deck. 2 Hole Cards + 5 Community Cards.")
    print("Blinds: Small Blind = 1 chip, Big Blind = 2 chips. Starting Stacks = 200 chips (100 BB).")
    print("Seating: Button (Small Blind) rotates every hand to eliminate position bias.\n")

    human_id = 0
    bot_id = 1
    bot = TexasHoldemBot(bot_id=bot_id, num_simulations=1500)

    human_stack = starting_stack
    bot_stack = starting_stack
    hands_played = 0

    try:
        while human_stack > 0 and bot_stack > 0:
            hands_played += 1
            # In Heads-Up, Dealer/Button posts Small Blind and acts first preflop, second postflop.
            # Rotate SB every hand
            sb_player = 0 if hands_played % 2 != 0 else 1
            bb_player = 1 - sb_player

            game = TexasHoldemGame(
                sb=1,
                bb=2,
                stack_p0=human_stack,
                stack_p1=bot_stack,
                sb_player=sb_player,
            )

            # Record preflop participation for human
            human_invested_preflop = False
            human_raised_preflop = False

            print(f"\n{C_YELLOW}{'=' * 75}{C_RESET}")
            pos_label = "Dealer / Small Blind (Acts First Preflop)" if sb_player == human_id else "Big Blind (Acts Second Preflop)"
            print(f"{C_BOLD}HAND #{hands_played} | You are {pos_label}{C_RESET}")
            print(f"Chip Stacks: You ({C_GREEN}{game.stacks[human_id]} chips{C_RESET}) | "
                  f"Bot ({C_MAGENTA}{game.stacks[bot_id]} chips{C_RESET})")
            print(f"{C_YELLOW}{'=' * 75}{C_RESET}")

            last_street = None

            while not game.hand_ended and game.street != Street.SHOWDOWN:
                curr_street = game.street

                # Print board transition
                if curr_street != last_street:
                    print(f"\n{C_BOLD}--- {STREET_NAMES[curr_street]} ---{C_RESET}")
                    if len(game.board) > 0:
                        print(f"Community Board:  {pretty_cards(game.board)}")
                    else:
                        print(f"Community Board:  [Waiting for Flop...]")

                    my_hand_str = pretty_cards(game.hole_cards[human_id])
                    desc = describe_current_hand(game.hole_cards[human_id], game.board)
                    print(f"Your Hole Cards:  {my_hand_str}  ({C_CYAN}{desc}{C_RESET})")
                    print(f"Current Pot:      {C_BOLD}{game.pot} chips{C_RESET} "
                          f"(You put in: {game.bets[human_id]} | Bot put in: {game.bets[bot_id]})")
                    last_street = curr_street

                curr_p = game.current_player
                legal = game.legal_actions()
                to_call = game.call_amount()

                if curr_p == human_id:
                    # Human's Turn
                    print(f"\n{C_GREEN}>> Your Turn:{C_RESET}")
                    options_str = []
                    if "fold" in legal:
                        options_str.append(f"[{C_BOLD}f{C_RESET}] Fold")
                    if "check" in legal:
                        options_str.append(f"[{C_BOLD}x{C_RESET}] Check")
                    if "call" in legal:
                        options_str.append(f"[{C_BOLD}c{C_RESET}] Call ({to_call} chips)")
                    if "raise" in legal:
                        min_r = game.min_raise_amount()
                        max_r = game.max_raise_amount()
                        half_pot = min(max_r, max(min_r, int(game.pot * 0.5)))
                        pot_size = min(max_r, max(min_r, game.pot))
                        options_str.append(f"[{C_BOLD}r <amt>{C_RESET}] Raise (min {min_r}, max {max_r})")
                        options_str.append(f"Presets: [h] Half-Pot ({half_pot}), [p] Pot ({pot_size}), [all] All-In ({max_r})")

                    for opt in options_str:
                        print(f"   {opt}")

                    while True:
                        raw = input("Enter action: ").strip().lower()
                        parts = raw.split()
                        cmd = parts[0] if parts else ""

                        if cmd in ("f", "fold") and "fold" in legal:
                            bot.stats.record_postflop_action("fold", facing_bet=to_call > 0)
                            game.apply_action("fold")
                            print(f"{C_RED}You folded.{C_RESET}")
                            break
                        elif cmd in ("x", "check") and "check" in legal:
                            if curr_street == Street.PREFLOP:
                                human_invested_preflop = True
                            bot.stats.record_postflop_action("check", facing_bet=False)
                            game.apply_action("check")
                            print(f"You checked.")
                            break
                        elif cmd in ("c", "call") and "call" in legal:
                            if curr_street == Street.PREFLOP:
                                human_invested_preflop = True
                            bot.stats.record_postflop_action("call", facing_bet=True)
                            game.apply_action("call")
                            print(f"You called {to_call} chips.")
                            break
                        elif (cmd in ("r", "raise", "h", "p", "all")) and "raise" in legal:
                            min_r = game.min_raise_amount()
                            max_r = game.max_raise_amount()
                            if cmd == "h":
                                amt = min(max_r, max(min_r, int(game.pot * 0.5)))
                            elif cmd == "p":
                                amt = min(max_r, max(min_r, game.pot))
                            elif cmd == "all":
                                amt = max_r
                            else:
                                if len(parts) > 1 and parts[1].isdigit():
                                    amt = int(parts[1])
                                else:
                                    amt = min_r
                            amt = min(max_r, max(min_r, amt))

                            if curr_street == Street.PREFLOP:
                                human_invested_preflop = True
                                human_raised_preflop = True
                            bot.stats.record_postflop_action("raise", facing_bet=to_call > 0)
                            game.apply_action("raise", raise_amount=amt)
                            print(f"You raised to {game.bets[human_id]} chips (+{amt} chips)!")
                            break
                        elif cmd in ("q", "quit", "exit"):
                            raise KeyboardInterrupt
                        print("Invalid input! Try again.")

                else:
                    # Bot's Turn
                    print(f"\n{C_MAGENTA}>> Bot is thinking...{C_RESET}")
                    act, raise_amt, meta = bot.decide_action(game)

                    if inspect:
                        eq = meta["equity"]
                        po = meta["pot_odds"]
                        reason = meta["reason"]
                        prof = meta["profile"]
                        print(f"  {C_GRAY}[Mind Inspector] Hand Equity: {eq:.1%} | Pot Odds: {po:.1%} | "
                              f"Bot Read on You: {prof}")
                        print(f"  [Strategy Logic] {reason}{C_RESET}")

                    if act == "fold":
                        game.apply_action("fold")
                        print(f"{C_MAGENTA}Bot Folds!{C_RESET}")
                    elif act == "check":
                        game.apply_action("check")
                        print(f"{C_MAGENTA}Bot Checks.{C_RESET}")
                    elif act == "call":
                        game.apply_action("call")
                        print(f"{C_MAGENTA}Bot Calls {to_call} chips.{C_RESET}")
                    elif act == "raise":
                        game.apply_action("raise", raise_amount=raise_amt)
                        print(f"{C_MAGENTA}{C_BOLD}Bot Raises by {raise_amt} chips! (Total bet: {game.bets[bot_id]}){C_RESET}")

            # Record preflop stats for human and apply exponential recency decay
            bot.stats.record_preflop(human_invested_preflop, human_raised_preflop)
            bot.stats.decay(0.95)

            # Showdown & Pot Resolution
            print(f"\n{C_BOLD}{'=' * 75}{C_RESET}")
            print(f"{C_BOLD}*** HAND RESULT ***{C_RESET}")
            if len(game.board) > 0:
                print(f"Final Board:  {pretty_cards(game.board)}")
            print(f"Your Cards:   {pretty_cards(game.hole_cards[human_id])} -> {describe_current_hand(game.hole_cards[human_id], game.board)}")
            print(f"Bot's Cards:  {pretty_cards(game.hole_cards[bot_id])} -> {describe_current_hand(game.hole_cards[bot_id], game.board)}")

            winner, win_amt, desc = game.showdown_result()
            if winner == human_id:
                print(f"\n{C_GREEN}{C_BOLD}🏆 YOU WON THE POT! (+{win_amt} chips){C_RESET}")
                print(f"Reason: {desc}")
                human_stack += win_amt
                bot_stack -= win_amt
            elif winner == bot_id:
                print(f"\n{C_RED}{C_BOLD}💀 BOT WON THE POT! (-{win_amt} chips){C_RESET}")
                print(f"Reason: {desc}")
                human_stack -= win_amt
                bot_stack += win_amt
            else:
                print(f"\n{C_YELLOW}🤝 TIE POT (Split: 0 chips net){C_RESET}")

            print(f"\nUpdated Stacks: You ({C_GREEN}{human_stack}{C_RESET}) | Bot ({C_MAGENTA}{bot_stack}{C_RESET})")
            print(f"Bot's Live Stats on You: VPIP={bot.stats.vpip:.1f}% | PFR={bot.stats.pfr:.1f}% | "
                  f"Fold-to-Bet={bot.stats.fold_to_bet_rate:.1f}% | Profile: {C_BOLD}{bot.stats.profile_name()}{C_RESET}")

            if human_stack <= 0:
                print(f"\n{C_RED}{C_BOLD}Game Over! You were felted.{C_RESET}")
                break
            elif bot_stack <= 0:
                print(f"\n{C_GREEN}{C_BOLD}Congratulations! You felted the bot! 🎉{C_RESET}")
                break

            nxt = input(f"\nPress Enter for next hand (or 'q' to quit): ").strip().lower()
            if nxt in ("q", "quit"):
                break

    except KeyboardInterrupt:
        pass

    print(f"\n\n{C_CYAN}{'=' * 75}{C_RESET}")
    print(f"{C_BOLD}FINAL SCORECARD{C_RESET}")
    print(f"Hands Played: {hands_played}")
    print(f"Final Stacks: You = {human_stack} chips | Bot = {bot_stack} chips")
    net = human_stack - starting_stack
    print(f"Net Profit:   {C_GREEN if net >= 0 else C_RED}{net:+.1f} chips{C_RESET}")
    print(f"Opponent Classification: {bot.stats.profile_name()}")
    print(f"{C_CYAN}{'=' * 75}\n{C_RESET}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classic Heads-Up Texas Hold'em Arena")
    parser.add_argument("--stack", type=int, default=200, help="Starting chip stack (default: 200)")
    parser.add_argument("--no-inspect", action="store_true", help="Disable bot mind inspector")
    args = parser.parse_args()

    play_texas_holdem(starting_stack=args.stack, inspect=not args.no_inspect)
