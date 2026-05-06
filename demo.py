#!/usr/bin/env python3
"""Run cachevict benchmark and generate the before/after results chart.

This script:
  1. Simulates autoregressive decoding under six eviction strategies
  2. Sweeps cache budgets from 10% to 90% of sequence length
  3. Measures attention recall at each configuration
  4. Generates docs/before_after.png with the results
  5. Prints a summary table to stdout
"""

import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow running from the repo root
sys.path.insert(0, os.path.dirname(__file__))

from cachevict.patterns import AttentionConfig
from cachevict.simulator import run_benchmark
from cachevict.strategies import ALL_STRATEGIES


COLORS = {
    "FIFO": "#e74c3c",
    "Random": "#95a5a6",
    "LRU": "#3498db",
    "Heavy Hitter (H2O)": "#2ecc71",
    "Sliding Window + Sink": "#f39c12",
    "Adaptive Entropy": "#9b59b6",
}

CACHE_BUDGETS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEQ_LEN = 1024
SEED = 42


def generate_chart(results, cache_budgets, seq_len):
    os.makedirs("docs", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [3, 2]})

    # Left panel: recall vs cache budget
    for name in results:
        recalls = [results[name][b]["attention_recall_mean"] for b in cache_budgets]
        ax1.plot(
            [b * 100 for b in cache_budgets],
            recalls,
            marker="o",
            markersize=5,
            label=name,
            color=COLORS.get(name, "gray"),
            linewidth=2,
        )

    ax1.axhline(y=1.0, color="black", linestyle="--", alpha=0.3, label="Full Cache (baseline)")
    ax1.set_xlabel("Cache Budget (% of sequence length)", fontsize=12)
    ax1.set_ylabel("Attention Recall", fontsize=12)
    ax1.set_title(f"Attention Recall vs Cache Budget (seq_len={seq_len})", fontsize=13)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.set_ylim(0.55, 1.02)
    ax1.set_xlim(5, 95)
    ax1.grid(True, alpha=0.3)

    # Right panel: bar chart at 30% budget showing memory saved vs quality retained
    budget_key = 0.3
    names = list(results.keys())
    recalls_30 = [results[n][budget_key]["attention_recall_mean"] for n in names]

    x = np.arange(len(names))
    bars = ax2.bar(x, recalls_30, color=[COLORS.get(n, "gray") for n in names], width=0.6)
    ax2.axhline(y=1.0, color="black", linestyle="--", alpha=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax2.set_ylabel("Attention Recall", fontsize=12)
    ax2.set_title("Recall at 30% Budget (70% memory saved)", fontsize=13)
    ax2.set_ylim(0.55, 1.02)
    ax2.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, recalls_30):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    chart_path = os.path.join("docs", "before_after.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nChart saved to {chart_path}")
    return chart_path


def print_summary(results, cache_budgets):
    header_budgets = [0.1, 0.3, 0.5, 0.7]
    print(f"\n{'Strategy':<25s}", end="")
    for b in header_budgets:
        print(f" {'@' + f'{b:.0%}':>8s}", end="")
    print()
    print("-" * 60)
    for name in results:
        print(f"{name:<25s}", end="")
        for b in header_budgets:
            recall = results[name][b]["attention_recall_mean"]
            print(f" {recall:>8.4f}", end="")
        print()

    # Highlight key finding
    best_30 = max(results.keys(), key=lambda n: results[n][0.3]["attention_recall_mean"])
    best_val = results[best_30][0.3]["attention_recall_mean"]
    worst_30 = min(results.keys(), key=lambda n: results[n][0.3]["attention_recall_mean"])
    worst_val = results[worst_30][0.3]["attention_recall_mean"]
    print(f"\nAt 30% cache budget (70% memory savings):")
    print(f"  Best:  {best_30} (recall={best_val:.4f})")
    print(f"  Worst: {worst_30} (recall={worst_val:.4f})")
    print(f"  Gap: {best_val - worst_val:.4f} recall points")


def main():
    config = AttentionConfig()

    head_styles = ["mixed", "local", "sparse", "retrieval"]

    print(f"cachevict benchmark")
    print(f"  Sequence length: {SEQ_LEN}")
    print(f"  Attention heads: {len(head_styles)} ({', '.join(head_styles)})")
    print(f"  Cache budgets: {len(CACHE_BUDGETS)} points from {CACHE_BUDGETS[0]:.0%} to {CACHE_BUDGETS[-1]:.0%}")
    print(f"  Strategies: {len(ALL_STRATEGIES)}")
    print()

    start = time.time()
    results = run_benchmark(
        seq_len=SEQ_LEN,
        cache_budgets=CACHE_BUDGETS,
        config=config,
        head_styles=head_styles,
        seed=SEED,
        verbose=True,
    )
    elapsed = time.time() - start
    print(f"\nBenchmark completed in {elapsed:.1f}s")

    print_summary(results, CACHE_BUDGETS)
    generate_chart(results, CACHE_BUDGETS, SEQ_LEN)

    return results


if __name__ == "__main__":
    main()
