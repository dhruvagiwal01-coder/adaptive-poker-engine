"""Comprehensive Benchmarks: Convergence Analysis & Head-to-Head Performance Tournament."""

import argparse
import os
import sys

# Ensure project root is in sys.path and matplotlib config dir is writable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import numpy as np
import matplotlib.pyplot as plt

from games.kuhn import new_kuhn_game
from games.leduc import new_leduc_game
from solver.cfr_solver import CFRSolver
from exploiter.adaptive_agent import AdaptiveAgent
from arena.players import (
    CallingStationPlayer,
    ManiacPlayer,
    RandomPlayer,
    GTOPlayer,
    AdaptivePlayer,
    DynamicRegimeShiftPlayer,
)
from arena.simulator import Arena


def run_convergence_benchmark(output_dir: str = "benchmarks"):
    print("\n" + "=" * 70)
    print("BENCHMARK 1: CFR vs. CFR+ Convergence & Exploitability Analysis")
    print("=" * 70)

    iterations_list = [10, 25, 50, 100, 200, 400, 800, 1500]
    vanilla_exp = []
    cfr_plus_exp = []

    print(f"{'Iterations':<12} | {'Vanilla CFR (mbb/g)':<22} | {'CFR+ (mbb/g)':<18}")
    print("-" * 60)

    for iters in iterations_list:
        # Vanilla CFR
        v_solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=False)
        v_solver.train(iters)
        v_mbb = v_solver.compute_exploitability() * 1000.0
        vanilla_exp.append(v_mbb)

        # CFR+
        cp_solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
        cp_solver.train(iters)
        cp_mbb = cp_solver.compute_exploitability() * 1000.0
        cfr_plus_exp.append(cp_mbb)

        print(f"{iters:<12} | {v_mbb:<22.2f} | {cp_mbb:<18.2f}")

    # Plot convergence
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iterations_list, vanilla_exp, "o--", label="Vanilla CFR (O(1/√T))", color="#e74c3c", linewidth=2)
    ax.plot(iterations_list, cfr_plus_exp, "s-", label="CFR+ with Regret Clipping (O(1/T))", color="#2ecc71", linewidth=2.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Iterations (log scale)", fontsize=12)
    ax.set_ylabel("Exploitability in mbb/game (log scale)", fontsize=12)
    ax.set_title("Equilibrium Convergence: Vanilla CFR vs. CFR+ on Kuhn Poker", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(fontsize=11)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "cfr_convergence.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"\n[Saved] Convergence curve saved to: {plot_path}")


def run_tournament_benchmark(num_hands: int = 2000, output_dir: str = "benchmarks"):
    print("\n" + "=" * 70)
    print("BENCHMARK 2: Multi-Agent Arena Tournament (Pure GTO vs. Adaptive Hybrid)")
    print("=" * 70)

    # 1. Pre-solve GTO equilibrium baseline
    print("Computing Nash Equilibrium baseline via CFR+ (1,500 iterations)...")
    solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    solver.train(1500)
    gto_profile = solver.get_average_strategy_profile()
    exp_mbb = solver.compute_exploitability() * 1000.0
    print(f"Solved Kuhn Poker Nash Baseline. Final Exploitability: {exp_mbb:.3f} mbb/game\n")

    arena = Arena(game_factory=new_kuhn_game)

    opponents = [
        ("Calling Station", CallingStationPlayer()),
        ("Maniac", ManiacPlayer()),
        ("Random", RandomPlayer()),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"GTO": "#3498db", "Adaptive": "#e67e22"}

    print(f"{'Opponent':<18} | {'Agent':<16} | {'Win Rate (BB/100)':<22} | {'Sharpe':<10} | {'Net Profit':<12}")
    print("-" * 88)

    results_data = []

    for opp_name, opp_player in opponents:
        # Match 1: Pure GTO vs Opponent
        gto_agent = GTOPlayer(profile=gto_profile, name=f"GTO vs {opp_name}")
        res_gto = arena.run_match(gto_agent, opp_player, num_hands=num_hands)

        # Match 2: Adaptive Hybrid vs Opponent
        adaptive_core = AdaptiveAgent(
            player_id=0,
            game_factory=new_kuhn_game,
            gto_profile=gto_profile,
            lambda_max=0.80,
            confidence_tau=12.0,
        )
        adaptive_agent = AdaptivePlayer(adaptive_agent=adaptive_core, name=f"Adaptive vs {opp_name}")
        res_adaptive = arena.run_match(adaptive_agent, opp_player, num_hands=num_hands)

        print(
            f"{opp_name:<18} | {'Pure GTO':<16} | {res_gto.bb_per_100:>+7.2f} ± {res_gto.standard_error:<6.2f} | "
            f"{res_gto.sharpe_ratio:>+7.4f}  | {res_gto.total_profit:>+8.1f}"
        )
        print(
            f"{'':<18} | {'Adaptive Hybrid':<16} | {res_adaptive.bb_per_100:>+7.2f} ± {res_adaptive.standard_error:<6.2f} | "
            f"{res_adaptive.sharpe_ratio:>+7.4f}  | {res_adaptive.total_profit:>+8.1f}"
        )
        print("-" * 88)

        # Plot cumulative profit for Calling Station and Maniac
        if opp_name == "Calling Station":
            ax = axes[0]
            ax.plot(res_gto.cumulative_profit, label="Pure GTO Baseline", color=colors["GTO"], linewidth=2)
            ax.plot(res_adaptive.cumulative_profit, label="Adaptive Hybrid (Bayesian Shrinkage)", color=colors["Adaptive"], linewidth=2.5)
            ax.set_title("vs. Calling Station (Passive Opponent)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Hands Played", fontsize=10)
            ax.set_ylabel("Cumulative Profit (BB)", fontsize=10)
            ax.grid(True, ls=":", alpha=0.6)
            ax.legend(fontsize=9)

        elif opp_name == "Maniac":
            ax = axes[1]
            ax.plot(res_gto.cumulative_profit, label="Pure GTO Baseline", color=colors["GTO"], linewidth=2)
            ax.plot(res_adaptive.cumulative_profit, label="Adaptive Hybrid (Bayesian Shrinkage)", color=colors["Adaptive"], linewidth=2.5)
            ax.set_title("vs. Maniac (Hyper-Aggressive Opponent)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Hands Played", fontsize=10)
            ax.set_ylabel("Cumulative Profit (BB)", fontsize=10)
            ax.grid(True, ls=":", alpha=0.6)
            ax.legend(fontsize=9)

    fig.suptitle("Cumulative Profit Trajectories: Adaptive Bayesian Exploitation vs. Pure GTO", fontsize=13, fontweight="bold")
    fig.tight_layout()
    profit_plot_path = os.path.join(output_dir, "cumulative_profit.png")
    fig.savefig(profit_plot_path, dpi=200)
    plt.close(fig)
    print(f"\n[Saved] Cumulative profit plots saved to: {profit_plot_path}")


def run_regime_shift_benchmark(num_hands: int = 1500, output_dir: str = "benchmarks"):
    print("\n" + "=" * 70)
    print("BENCHMARK 3: Non-Stationary Opponent & Adversarial Regime Shifts")
    print("=" * 70)
    print("Simulating an opponent that intentionally shifts gears halfway:")
    print(f"  - Phase 1 (Hands 1 to {num_hands // 2}): Maniac (Hyper-Aggressive)")
    print(f"  - Phase 2 (Hands {num_hands // 2 + 1} to {num_hands}): Calling Station (Passive Trap)\n")

    solver = CFRSolver(game_factory=new_kuhn_game, use_cfr_plus=True)
    solver.train(1500)
    gto_profile = solver.get_average_strategy_profile()
    arena = Arena(game_factory=new_kuhn_game)

    switch_point = num_hands // 2

    # 1. Pure GTO baseline
    opp_1 = DynamicRegimeShiftPlayer(switch_hand=switch_point)
    gto_agent = GTOPlayer(profile=gto_profile, name="Pure GTO Baseline")
    res_gto = arena.run_match(gto_agent, opp_1, num_hands=num_hands)

    # 2. Static / No-Decay Adaptive Agent (decay_factor = 1.0)
    opp_2 = DynamicRegimeShiftPlayer(switch_hand=switch_point)
    static_core = AdaptiveAgent(
        player_id=0,
        game_factory=new_kuhn_game,
        gto_profile=gto_profile,
        lambda_max=0.85,
        decay_factor=1.0,  # Infinite memory (no decay)
    )
    static_agent = AdaptivePlayer(adaptive_agent=static_core, name="Static (No Decay)")
    res_static = arena.run_match(static_agent, opp_2, num_hands=num_hands)

    # 3. Dynamic Exponential Decay Adaptive Agent (decay_factor = 0.96)
    opp_3 = DynamicRegimeShiftPlayer(switch_hand=switch_point)
    decay_core = AdaptiveAgent(
        player_id=0,
        game_factory=new_kuhn_game,
        gto_profile=gto_profile,
        lambda_max=0.85,
        decay_factor=0.96,  # Exponential recency weighting (half-life ~17 hands)
    )
    decay_agent = AdaptivePlayer(adaptive_agent=decay_core, name="Adaptive + Exponential Decay")
    res_decay = arena.run_match(decay_agent, opp_3, num_hands=num_hands)

    print(f"{'Agent Architecture':<30} | {'Win Rate (BB/100)':<20} | {'Sharpe':<10} | {'Net Profit':<10}")
    print("-" * 75)
    print(f"{'Pure GTO (Invariant)':<30} | {res_gto.bb_per_100:>+7.2f} ± {res_gto.standard_error:<5.2f}   | {res_gto.sharpe_ratio:>+7.4f}  | {res_gto.total_profit:>+7.1f}")
    print(f"{'Static Memory (No Decay)':<30} | {res_static.bb_per_100:>+7.2f} ± {res_static.standard_error:<5.2f}   | {res_static.sharpe_ratio:>+7.4f}  | {res_static.total_profit:>+7.1f}")
    print(f"{'Adaptive + Exponential Decay':<30} | {res_decay.bb_per_100:>+7.2f} ± {res_decay.standard_error:<5.2f}   | {res_decay.sharpe_ratio:>+7.4f}  | {res_decay.total_profit:>+7.1f}")
    print("-" * 75)

    # Plot trajectories
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvline(x=switch_point, color="gray", linestyle="--", linewidth=1.5, label="Opponent Shifts Gear (Maniac -> Calling Station)")
    ax.plot(res_gto.cumulative_profit, label="Pure GTO Baseline", color="#3498db", linewidth=2)
    ax.plot(res_static.cumulative_profit, label="Static Adaptive (No Decay - Gets Trapped)", color="#e74c3c", linewidth=2, linestyle=":")
    ax.plot(res_decay.cumulative_profit, label="Adaptive with Exponential Decay (γ=0.96)", color="#2ecc71", linewidth=2.5)

    ax.set_title("Performance Under Adversarial Non-Stationary Opponent (Regime Shift)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hands Played", fontsize=11)
    ax.set_ylabel("Cumulative Profit (BB)", fontsize=11)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()

    regime_plot_path = os.path.join(output_dir, "regime_shift_adaptation.png")
    fig.savefig(regime_plot_path, dpi=200)
    plt.close(fig)
    print(f"\n[Saved] Regime shift adaptation plot saved to: {regime_plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Poker Engine Benchmarks")
    parser.add_argument("--hands", type=int, default=2000, help="Number of hands per match")
    parser.add_argument("--outdir", type=str, default="benchmarks", help="Output directory for plots")
    args = parser.parse_args()

    run_convergence_benchmark(output_dir=args.outdir)
    run_tournament_benchmark(num_hands=args.hands, output_dir=args.outdir)
    run_regime_shift_benchmark(num_hands=args.hands, output_dir=args.outdir)


if __name__ == "__main__":
    main()
