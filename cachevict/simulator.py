"""Simulation engine for KV cache eviction benchmarks.

Simulates autoregressive decoding by stepping through a sequence one token
at a time. At each step, generates attention weights from multiple synthetic
heads (local, sparse, broad, mixed) and measures how much of the ideal
attention distribution is captured by the tokens remaining in the cache
after eviction.

The multi-head approach is key: different heads have different attention
patterns, so strategies that only optimize for one pattern type (e.g.,
only local, or only global) will underperform strategies that adapt to
the mixture.
"""

import numpy as np
from .patterns import AttentionConfig, generate_step_attention
from .strategies import EvictionStrategy, RandomEviction, ALL_STRATEGIES

DEFAULT_HEAD_STYLES = ["mixed", "local", "sparse", "retrieval"]


def simulate_decoding(
    strategy: EvictionStrategy,
    seq_len: int,
    config: AttentionConfig,
    head_styles: list[str] | None = None,
    seed: int = 42,
) -> dict:
    """Run a full decoding simulation with multi-head attention.

    At each step t (1 <= t < seq_len):
      1. Generate attention weights for each head (different patterns per head)
      2. Measure recall: average fraction of attention captured across all heads
      3. Feed the head-averaged attention to the eviction strategy
      4. Add position t to the cache, triggering eviction if the cache is full

    Returns a dict with:
      - attention_recall_mean: average recall across all steps and heads
      - attention_recall_std: standard deviation of per-step recall
      - attention_recall_min: worst-case recall at any single step
      - attention_recall_p5: 5th percentile recall
      - final_cache_size: number of tokens in cache after the last step
      - sequence_length: the input seq_len
    """
    if head_styles is None:
        head_styles = DEFAULT_HEAD_STYLES

    rng = np.random.default_rng(seed)
    strategy.reset()
    recalls = []

    for t in range(seq_len):
        if t == 0:
            strategy.step(t, np.array([], dtype=np.float64))
            continue

        # Generate attention for each head
        head_attns = []
        for style in head_styles:
            attn = generate_step_attention(t, config, rng, style)
            head_attns.append(attn)

        # Average attention across heads for the eviction decision
        avg_attn = np.mean(head_attns, axis=0)

        # Measure recall per head, then average
        cached = strategy.get_cached_positions()
        if cached:
            cached_arr = np.array([p for p in cached if p < t], dtype=np.intp)
            if len(cached_arr) > 0:
                head_recalls = [float(a[cached_arr].sum()) for a in head_attns]
                recall = float(np.mean(head_recalls))
            else:
                recall = 0.0
        else:
            recall = 0.0
        recalls.append(recall)

        strategy.step(t, avg_attn)

    recalls_arr = np.array(recalls) if recalls else np.array([1.0])
    return {
        "attention_recall_mean": float(recalls_arr.mean()),
        "attention_recall_std": float(recalls_arr.std()),
        "attention_recall_min": float(recalls_arr.min()),
        "attention_recall_p5": float(np.percentile(recalls_arr, 5)),
        "final_cache_size": len(strategy.cache),
        "sequence_length": seq_len,
    }


def run_benchmark(
    seq_len: int = 1024,
    cache_budgets: list[float] | None = None,
    strategies: dict | None = None,
    config: AttentionConfig | None = None,
    head_styles: list[str] | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Run a full benchmark across strategies and cache budgets.

    Returns a nested dict: results[strategy_name][budget] = metrics_dict
    """
    if cache_budgets is None:
        cache_budgets = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    if strategies is None:
        strategies = ALL_STRATEGIES
    if config is None:
        config = AttentionConfig()

    results = {}
    for name, cls in strategies.items():
        results[name] = {}
        for budget in cache_budgets:
            cache_size = max(config.num_sink_tokens + 1, int(budget * seq_len))
            if issubclass(cls, RandomEviction):
                strategy = cls(max_cache_size=cache_size, seed=seed)
            else:
                strategy = cls(max_cache_size=cache_size)
            metrics = simulate_decoding(
                strategy, seq_len, config, head_styles=head_styles, seed=seed
            )
            results[name][budget] = metrics
            if verbose:
                recall = metrics["attention_recall_mean"]
                print(f"  {name:<25s} @ {budget:>3.0%} budget: recall={recall:.4f}")
    return results
