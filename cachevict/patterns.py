"""Synthetic attention pattern generation for KV cache simulation.

Generates realistic attention weight distributions that model the key
behaviors observed in real transformer attention: sink tokens, local
bias, persistent structural attention, sparse global attention, and
per-head specialization.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class AttentionConfig:
    """Parameters controlling synthetic attention patterns."""

    num_sink_tokens: int = 4
    sink_weight: float = 5.0
    local_window: int = 128
    local_decay: float = 0.02
    sparse_ratio: float = 0.05
    noise_scale: float = 0.1
    anchor_interval: int = 32


def generate_step_attention(
    query_pos: int,
    config: AttentionConfig,
    rng: np.random.Generator,
    head_style: str = "mixed",
) -> np.ndarray:
    """Generate attention weights from query_pos to all keys at 0..query_pos-1.

    Returns a normalized probability distribution of shape (query_pos,).
    Head styles model different attention patterns seen in real transformers:

      - "local": strong local window with weak sinks (induction-style heads)
      - "sparse": persistent structural anchors + random sparse global
      - "retrieval": strong attention to fixed distant positions, weak local
      - "mixed": blend of sink, local, and sparse patterns (most common)
    """
    n = query_pos
    if n <= 0:
        return np.array([], dtype=np.float64)

    positions = np.arange(n, dtype=np.float64)
    distances = float(query_pos) - positions
    scores = np.zeros(n, dtype=np.float64)

    sink_end = min(config.num_sink_tokens, n)

    if head_style == "local":
        # Induction-style head: strong recency bias, weak sinks
        scores[:sink_end] += config.sink_weight * 0.3
        scores += np.exp(-distances * config.local_decay * 3) * 2.0

    elif head_style == "sparse":
        # Structural attention: persistent anchors at fixed intervals
        # (models punctuation, sentence boundaries, structural tokens)
        scores[:sink_end] += config.sink_weight
        anchors = np.arange(config.anchor_interval, n, config.anchor_interval)
        if len(anchors) > 0:
            scores[anchors] += 3.0 + rng.uniform(0, 1.0, size=len(anchors))
        # Plus random sparse
        num_sparse = max(1, int(n * config.sparse_ratio * 0.3))
        sparse_idx = rng.choice(n, size=min(num_sparse, n), replace=False)
        scores[sparse_idx] += rng.exponential(1.0, size=len(sparse_idx))
        # Weak baseline
        scores += 0.05

    elif head_style == "retrieval":
        # Long-range retrieval head: few critical distant positions
        # (models cross-attention or RAG-style retrieval)
        scores[:sink_end] += config.sink_weight * 0.3
        critical = np.arange(24, n, 48)
        if len(critical) > 0:
            scores[critical] += 5.0 + rng.uniform(0, 0.5, size=len(critical))
        # Very weak local fallback
        scores += np.exp(-distances * config.local_decay * 0.3) * 0.1
        scores += 0.02

    else:  # "mixed"
        scores[:sink_end] += config.sink_weight
        scores += np.exp(-distances * config.local_decay)
        # Some persistent anchors
        anchors = np.arange(config.anchor_interval * 2, n, config.anchor_interval * 2)
        if len(anchors) > 0:
            scores[anchors] += 1.5
        # Random sparse
        num_sparse = max(1, int(n * config.sparse_ratio * 0.3))
        sparse_idx = rng.choice(n, size=min(num_sparse, n), replace=False)
        scores[sparse_idx] += rng.exponential(1.0, size=len(sparse_idx))
        scores += rng.uniform(0, config.noise_scale, size=n)

    # Stable softmax
    scores -= scores.max()
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum()
