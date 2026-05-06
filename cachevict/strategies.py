"""KV cache eviction strategies for transformer inference.

Each strategy maintains a bounded-size cache of token positions and
decides which tokens to evict when the cache is full. Strategies
range from simple baselines (FIFO, Random) to attention-aware
approaches (H2O, Adaptive Entropy).
"""

from abc import ABC, abstractmethod
import numpy as np


class EvictionStrategy(ABC):
    """Base class for all KV cache eviction strategies."""

    name: str = "base"

    def __init__(self, max_cache_size: int, num_sink_tokens: int = 4):
        self.max_cache_size = max_cache_size
        self.num_sink_tokens = num_sink_tokens
        self.cache: list[int] = []

    @abstractmethod
    def step(self, token_pos: int, attention_weights: np.ndarray) -> None:
        """Process a new token: add it to cache and evict if needed."""

    def get_cached_positions(self) -> set[int]:
        return set(self.cache)

    def reset(self) -> None:
        self.cache = []


class FullCache(EvictionStrategy):
    """Baseline: keep all tokens, no eviction. Memory grows with sequence length."""

    name = "Full Cache"

    def step(self, token_pos, attention_weights):
        self.cache.append(token_pos)


class FIFOEviction(EvictionStrategy):
    """Evict oldest non-sink tokens first."""

    name = "FIFO"

    def step(self, token_pos, attention_weights):
        self.cache.append(token_pos)
        while len(self.cache) > self.max_cache_size:
            evicted = False
            for i, pos in enumerate(self.cache):
                if pos >= self.num_sink_tokens and pos != token_pos:
                    self.cache.pop(i)
                    evicted = True
                    break
            if not evicted:
                self.cache.pop(0)


class RandomEviction(EvictionStrategy):
    """Evict a random non-sink token. Simple but surprisingly competitive baseline."""

    name = "Random"

    def __init__(self, max_cache_size, num_sink_tokens=4, seed=0):
        super().__init__(max_cache_size, num_sink_tokens)
        self._rng = np.random.default_rng(seed)

    def step(self, token_pos, attention_weights):
        self.cache.append(token_pos)
        while len(self.cache) > self.max_cache_size:
            candidates = [
                i for i, p in enumerate(self.cache)
                if p >= self.num_sink_tokens and p != token_pos
            ]
            if candidates:
                idx = self._rng.choice(candidates)
                self.cache.pop(idx)
            else:
                self.cache.pop(0)

    def reset(self):
        super().reset()


class LRUEviction(EvictionStrategy):
    """Evict least-recently-used tokens based on attention access patterns."""

    name = "LRU"

    def __init__(self, max_cache_size, num_sink_tokens=4):
        super().__init__(max_cache_size, num_sink_tokens)
        self.last_accessed: dict[int, int] = {}

    def step(self, token_pos, attention_weights):
        for pos in self.cache:
            if pos < len(attention_weights) and attention_weights[pos] > 0.01:
                self.last_accessed[pos] = token_pos
        self.cache.append(token_pos)
        self.last_accessed[token_pos] = token_pos

        while len(self.cache) > self.max_cache_size:
            candidates = [
                (self.last_accessed.get(p, -1), i, p)
                for i, p in enumerate(self.cache)
                if p >= self.num_sink_tokens and p != token_pos
            ]
            if candidates:
                _, idx, pos = min(candidates)
                self.cache.pop(idx)
                self.last_accessed.pop(pos, None)
            else:
                self.cache.pop(0)

    def reset(self):
        super().reset()
        self.last_accessed = {}


class HeavyHitterEviction(EvictionStrategy):
    """H2O-style: retain tokens with highest cumulative attention (Heavy Hitters).

    Based on the observation that a small set of tokens accumulate most of the
    attention mass across decoding steps. Evicts the token with the lowest
    cumulative attention score.

    Reference: Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative
    Inference of Large Language Models" (NeurIPS 2023).
    """

    name = "Heavy Hitter (H2O)"

    def __init__(self, max_cache_size, num_sink_tokens=4):
        super().__init__(max_cache_size, num_sink_tokens)
        self.cumulative_attn: dict[int, float] = {}

    def step(self, token_pos, attention_weights):
        for pos in self.cache:
            if pos < len(attention_weights):
                self.cumulative_attn[pos] = (
                    self.cumulative_attn.get(pos, 0.0) + attention_weights[pos]
                )
        self.cache.append(token_pos)
        self.cumulative_attn[token_pos] = 0.0

        while len(self.cache) > self.max_cache_size:
            candidates = [
                (self.cumulative_attn.get(p, 0.0), i, p)
                for i, p in enumerate(self.cache)
                if p >= self.num_sink_tokens and p != token_pos
            ]
            if candidates:
                _, idx, pos = min(candidates)
                self.cache.pop(idx)
                self.cumulative_attn.pop(pos, None)
            else:
                self.cache.pop(0)

    def reset(self):
        super().reset()
        self.cumulative_attn = {}


class SlidingWindowSink(EvictionStrategy):
    """Sink tokens plus a sliding window of the most recent tokens.

    Keeps the first num_sink_tokens positions (which receive disproportionate
    attention regardless of content) plus a contiguous window of the most
    recent tokens. Simple and effective for tasks dominated by local attention.

    Reference: Xiao et al., "Efficient Streaming Language Models with
    Attention Sinks" (ICLR 2024).
    """

    name = "Sliding Window + Sink"

    def step(self, token_pos, attention_weights):
        window_size = max(1, self.max_cache_size - self.num_sink_tokens)
        sinks = list(range(min(self.num_sink_tokens, token_pos + 1)))
        recent_start = max(self.num_sink_tokens, token_pos - window_size + 1)
        recent = list(range(recent_start, token_pos + 1))
        self.cache = sinks + recent


class AdaptiveEntropyEviction(EvictionStrategy):
    """Entropy-guided adaptive eviction (novel).

    Monitors the entropy of the attention distribution over a moving window.
    When attention is concentrated (low entropy), the model is focusing on
    specific tokens, so we prioritize keeping high-attention tokens. When
    attention is diffuse (high entropy), the model needs broad context, so
    we prioritize keeping a diverse spread of recent tokens.

    The eviction score for each candidate token blends cumulative attention
    importance and recency, with the blend ratio controlled by the running
    entropy estimate.
    """

    name = "Adaptive Entropy"

    def __init__(self, max_cache_size, num_sink_tokens=4, ema_alpha=0.1):
        super().__init__(max_cache_size, num_sink_tokens)
        self.cumulative_attn: dict[int, float] = {}
        self.last_access: dict[int, int] = {}
        self.entropy_ema: float = 0.5
        self.ema_alpha = ema_alpha

    def step(self, token_pos, attention_weights):
        # Compute normalized entropy of the current attention distribution
        attn_positive = attention_weights[attention_weights > 1e-10]
        if len(attn_positive) > 1:
            entropy = -np.sum(attn_positive * np.log(attn_positive))
            max_entropy = np.log(len(attention_weights)) if len(attention_weights) > 0 else 1.0
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        else:
            norm_entropy = 0.0
        self.entropy_ema = (1 - self.ema_alpha) * self.entropy_ema + self.ema_alpha * norm_entropy

        # Accumulate attention for cached tokens
        for pos in self.cache:
            if pos < len(attention_weights):
                self.cumulative_attn[pos] = (
                    self.cumulative_attn.get(pos, 0.0) + attention_weights[pos]
                )
                if attention_weights[pos] > 0.01:
                    self.last_access[pos] = token_pos

        self.cache.append(token_pos)
        self.cumulative_attn[token_pos] = 0.0
        self.last_access[token_pos] = token_pos

        while len(self.cache) > self.max_cache_size:
            candidates = [
                (p, i) for i, p in enumerate(self.cache)
                if p >= self.num_sink_tokens and p != token_pos
            ]
            if not candidates:
                self.cache.pop(0)
                continue

            # Score each candidate: higher = more worth keeping
            worst_pos = None
            worst_idx = None
            worst_score = float("inf")
            for pos, idx in candidates:
                attn_score = self.cumulative_attn.get(pos, 0.0)
                recency = (self.last_access.get(pos, 0) + 1) / (token_pos + 1)
                # High entropy: weight recency (keep diverse recent tokens)
                # Low entropy: weight attention (keep important tokens)
                score = (1.0 - self.entropy_ema) * attn_score + self.entropy_ema * recency
                if score < worst_score:
                    worst_score = score
                    worst_pos = pos
                    worst_idx = idx

            if worst_idx is not None:
                self.cache.pop(worst_idx)
                self.cumulative_attn.pop(worst_pos, None)
                self.last_access.pop(worst_pos, None)

    def reset(self):
        super().reset()
        self.cumulative_attn = {}
        self.last_access = {}
        self.entropy_ema = 0.5


ALL_STRATEGIES = {
    "FIFO": FIFOEviction,
    "Random": RandomEviction,
    "LRU": LRUEviction,
    "Heavy Hitter (H2O)": HeavyHitterEviction,
    "Sliding Window + Sink": SlidingWindowSink,
    "Adaptive Entropy": AdaptiveEntropyEviction,
}
