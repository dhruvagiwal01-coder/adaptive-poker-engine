"""Full 52-Card Texas Hold'em Head-to-Head Tournament Benchmark.

Evaluates the Texas Hold'em Monte Carlo & Bayesian AI Bot against:
  1. Calling Station (Loose-Passive: calls all bets, never folds)
  2. Maniac (Hyper-Aggressive: bets/raises every street)
  3. Nit (Tight-Passive: folds easily to bets, only continues with strong hands)
"""

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import numpy as np
import matplotlib.pyplot as plt

from games.texas_holdem import TexasHoldemGame, Street
from exploiter.texas_bot import TexasHoldemBot
from core.evaluator import Evaluator


class OpponentPolicy:
    @staticmethod
    def calling_station(game: TexasHoldemGame) -> tuple:
        legal = game.legal_actions()
        if "call" in legal:
            return "call", 0
        return "check", 0

    @staticmethod
    def maniac(game: TexasHoldemGame) -> tuple:
        legal = game.legal_actions()
        if "raise" in legal:
            min_r = game.min_raise_amount()
            # Bet half pot or min raise
            amt = min(game.max_raise_amount(), max(min_r, int(game.pot * 0.5)))
            return "raise", amt
        if "call" in legal:
            return "call", 0
        return "check", 0

    @staticmethod
    def nit(game: TexasHoldemGame) -> tuple:
        legal = game.legal_actions()
        to_call = game.call_amount()
        hole = game.hole_cards[0]
        board = game.board

        # Evaluate rough hand strength
        if len(board) >= 3:
            score = Evaluator.evaluate_cards(hole + board)
            cat = Evaluator.get_rank_class(score)
            # Continues only with a Pair (<=8) or better
            has_made_hand = cat <= 8
        else:
            # Preflop: continues only with pairs or high cards
            has_made_hand = hole[0].rank == hole[1].rank or (hole[0].rank >= 9 and hole[1].rank >= 9)

        if to_call > 0:
            if has_made_hand and "call" in legal:
                return "call", 0
            return "fold", 0
        else:
            return "check", 0


def run_texas_holdem_benchmark(num_hands: int = 500, output_dir: str = "benchmarks"):
    print("\n" + "=" * 75)
    print("52-CARD HEADS-UP TEXAS HOLD'EM TOURNAMENT BENCHMARK")
    print("=" * 75)
    print(f"Simulating {num_hands} hands per match with strict Button/Dealer rotation...")
    print("Bot uses: 500 Monte Carlo rollouts/decision + Bayesian VPIP/PFR adaptation.\n")

    opponents = [
        ("Calling Station (Passive)", OpponentPolicy.calling_station, "#2ecc71"),
        ("Maniac (Hyper-Aggressive)", OpponentPolicy.maniac, "#e74c3c"),
        ("Nit (Tight-Passive)", OpponentPolicy.nit, "#9b59b6"),
    ]

    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    print(f"{'Opponent Archetype':<28} | {'Win Rate (BB/100)':<20} | {'Sharpe':<10} | {'Net Profit':<10}")
    print("-" * 75)

    for opp_name, opp_policy, color in opponents:
        bot = TexasHoldemBot(bot_id=1, num_simulations=400)
        payoffs = np.zeros(num_hands, dtype=np.float64)

        t0 = time.time()
        for h in range(num_hands):
            sb = h % 2  # Rotate dealer button every hand
            game = TexasHoldemGame(sb=1, bb=2, stack_p0=200, stack_p1=200, sb_player=sb)

            while not game.hand_ended and game.street != Street.SHOWDOWN:
                curr = game.current_player
                legal = game.legal_actions()

                if curr == 0:
                    # Opponent
                    act, r_amt = opp_policy(game)
                    if act == "raise" and "raise" in legal:
                        game.apply_action("raise", raise_amount=r_amt)
                    elif act == "call" and "call" in legal:
                        game.apply_action("call")
                    elif act == "check" and "check" in legal:
                        game.apply_action("check")
                    else:
                        game.apply_action("fold")
                else:
                    # Bot
                    act, r_amt, _ = bot.decide_action(game)
                    if act == "raise" and "raise" in legal:
                        game.apply_action("raise", raise_amount=r_amt)
                    elif act == "call" and "call" in legal:
                        game.apply_action("call")
                    elif act == "check" and "check" in legal:
                        game.apply_action("check")
                    else:
                        game.apply_action("fold")

            w, amt, _ = game.showdown_result()
            if w == 1:
                payoffs[h] = amt
            elif w == 0:
                payoffs[h] = -amt
            else:
                payoffs[h] = 0.0

            # Decay bot stats
            bot.stats.decay(0.96)

        dt = time.time() - t0
        cum_profit = np.cumsum(payoffs)
        total_profit = float(np.sum(payoffs))
        bb_100 = float((total_profit / num_hands) * 50.0)  # 2 chips = 1 BB
        std_err = float((np.std(payoffs) / np.sqrt(num_hands)) * 50.0)
        std = np.std(payoffs)
        sharpe = float(np.mean(payoffs) / std) if std > 0 else 0.0

        print(f"{opp_name:<28} | {bb_100:>+7.2f} ± {std_err:<5.2f}   | {sharpe:>+7.4f}  | {total_profit:>+7.0f} chips ({dt:.1f}s)")

        ax.plot(cum_profit, label=f"vs {opp_name} ({bb_100:+.1f} BB/100)", color=color, linewidth=2)

    ax.set_title("52-Card Texas Hold'em AI: Cumulative Profit vs Standard Archetypes", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hands Played (Strict Button Rotation)", fontsize=11)
    ax.set_ylabel("Cumulative Profit (Chips)", fontsize=11)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=9)
    fig.tight_layout()

    out_plot = os.path.join(output_dir, "texas_holdem_profit.png")
    fig.savefig(out_plot, dpi=200)
    plt.close(fig)
    print(f"\n[Saved] Texas Hold'em tournament plot saved to: {out_plot}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="52-Card Texas Hold'em Benchmark")
    parser.add_argument("--hands", type=int, default=500, help="Number of hands per match")
    args = parser.parse_args()

    run_texas_holdem_benchmark(num_hands=args.hands)
