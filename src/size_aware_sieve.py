from collections import OrderedDict
import math
from typing import Any, List, Optional, Set, Tuple
from src.sieve import SieveCache


class SizeAwareSieveCache(SieveCache):
    """
    Size-Aware SIEVE (O(1) amortized per request).

    Extends SIEVE (Zhang et al., NSDI 2024) with three O(1) mechanisms:

    1. Distribution-aware size threshold:
       Tracks the workload's typical object size in log2-bytes using an O(1)
       streaming median estimator (one float updated by +/- median_step per
       request, robust to outliers and scan bursts). An object is "large" when
       its size exceeds:
           T = max(1, min(size_multiplier * running_median, size_threshold_ratio * C))
       Unlike a fixed fraction of C alone, T stays active even when cache capacity
       C is 5-20% of footprint or when objects are small (e.g. KV caches). Passing
       size_multiplier=None disables the median tracker and uses fixed T = ratio * C.

    2. Ghost admission gate:
       An object with size > T is not admitted on its first miss. Only its key is
       recorded in a bounded FIFO ghost list (OrderedDict, O(1) operations). If it
       returns while still in the ghost list, it is admitted.

    3. Logarithmic size-tiered survival (eviction):
       Small objects (size <= T) need 1 hit to survive a hand pass (plain SIEVE).
       Large objects (size > T) need more hits as they grow further above T:
           need(size) = min(large_protect_hits, 2 + floor(log2(size / T)) // 2)
       With default large_protect_hits=3, counters stay in {0, 1, 2, 3} (2 bits).

    Amortized complexity:
       Potential Phi = sum_{x in cache} x.visited + |cache| >= 0.
       Each hit increases Phi by <= 1; each hand step resets a node with
       visited >= need >= 1 (decreasing Phi by >= 1); each eviction decreases
       |cache| by 1. Thus amortized time per request is O(1).
    """

    def __init__(
        self,
        capacity_bytes: int,
        size_threshold_ratio: float = 0.05,
        ghost_max_entries: int = 4096,
        large_protect_hits: int = 3,
        size_multiplier: Optional[float] = 4.0,
        median_step: float = 0.005,
        track_deferred_keys: bool = False,
        name: str = "Size-Aware SIEVE",
    ):
        super().__init__(capacity_bytes, name=name)
        if not (0.0 < size_threshold_ratio <= 1.0):
            raise ValueError("size_threshold_ratio must be in (0, 1]")
        if large_protect_hits < 1:
            raise ValueError("large_protect_hits must be >= 1")
        if size_multiplier is not None and size_multiplier <= 0:
            raise ValueError("size_multiplier must be positive or None")

        self.ratio = size_threshold_ratio
        self.cap_threshold_bytes = max(1, int(capacity_bytes * size_threshold_ratio))
        self.size_multiplier = size_multiplier
        self.median_step = median_step
        self._step_up = 2.0 ** median_step
        self._step_down = 2.0 ** (-median_step)
        self._median_est: Optional[float] = None
        self.threshold_bytes = self.cap_threshold_bytes

        self.ghost_max_entries = max(1, ghost_max_entries)
        self.ghost: "OrderedDict[Any, None]" = OrderedDict()
        self.large_protect_hits = large_protect_hits

        # O(1) integer counters (always available)
        self.ghost_bypasses = 0
        self.ghost_admissions = 0

        # Optional per-key telemetry (disabled by default so cache memory stays O(n + G))
        self.track_deferred_keys = track_deferred_keys
        self._deferred_keys: Set[Any] = set()
        self._deferred_returned: Set[Any] = set()

    # ---- O(1) streaming object-size scale (multiplicative running median) ----
    def _recompute_threshold(self) -> None:
        if self.size_multiplier is None or self._median_est is None:
            self.threshold_bytes = self.cap_threshold_bytes
            return
        dist_threshold = int(self._median_est * self.size_multiplier)
        self.threshold_bytes = max(1, min(dist_threshold, self.cap_threshold_bytes))

    def _update_size_scale(self, size: int) -> None:
        if self.size_multiplier is None:
            return
        med = self._median_est
        if med is None:
            self._median_est = float(max(1, size))
        elif size > med:
            self._median_est = med * self._step_up
        elif size < med:
            self._median_est = max(1.0, med * self._step_down)
        else:
            return
        dist_threshold = int(self._median_est * self.size_multiplier)
        cap_t = self.cap_threshold_bytes
        self.threshold_bytes = 1 if dist_threshold < 1 else (dist_threshold if dist_threshold < cap_t else cap_t)

    @property
    def estimated_median_bytes(self) -> float:
        return self._median_est if self._median_est is not None else 0.0

    # ---- ghost list (bounded FIFO of keys, O(1) each) ----
    def _ghost_contains(self, key: Any) -> bool:
        self.ops += 1
        return key in self.ghost

    def _ghost_add(self, key: Any) -> None:
        self.ops += 1
        if key in self.ghost:
            return
        if len(self.ghost) >= self.ghost_max_entries:
            self.ghost.popitem(last=False)
        self.ghost[key] = None

    def _ghost_remove(self, key: Any) -> None:
        self.ops += 1
        self.ghost.pop(key, None)

    # ---- size-aware survival ----
    def _is_large(self, size: int) -> bool:
        return size > self.threshold_bytes

    def need_hits(self, size: int) -> int:
        """Number of hits required for an object of `size` to survive one hand pass."""
        if size <= self.threshold_bytes or self.large_protect_hits == 1:
            return 1
        # Integer bit_length avoids floating-point log2: floor(log2(size // T)) = bit_length - 1
        q = size // self.threshold_bytes
        tier = 2 + ((q.bit_length() - 1) >> 1)
        return self.large_protect_hits if tier > self.large_protect_hits else tier

    def _on_hit(self, node) -> None:
        need = self.need_hits(node.size)
        node.visited = min(node.visited + 1, need)

    def _evict_one(self) -> None:
        o = self.hand if self.hand is not None else self.tail
        if o is None:
            return
        while True:
            need = self.need_hits(o.size)
            if o.visited >= need:
                o.visited = 0  # survives this pass; must prove reuse again for the next
                self.hand_steps += 1
                self.ops += 1
                o = o.prev if o.prev is not None else self.tail
                continue
            break
        self.hand = o.prev
        self._remove_node(o)
        del self.map[o.key]
        self.used_bytes -= o.size
        self.evictions += 1

    # ---- analysis helpers ----
    @property
    def deferred_never_returned(self) -> int:
        if self.track_deferred_keys:
            return len(self._deferred_keys) - len(self._deferred_returned)
        return max(0, self.ghost_bypasses - self.ghost_admissions)

    @property
    def deferred_returned(self) -> int:
        if self.track_deferred_keys:
            return len(self._deferred_returned)
        return self.ghost_admissions

    def _admission_gate(self, key: Any, size: int) -> bool:
        """Return True if the object may be inserted now."""
        if not self._is_large(size):
            return True
        if self.track_deferred_keys and key in self._deferred_keys:
            self._deferred_returned.add(key)
        if not self._ghost_contains(key):
            self._ghost_add(key)
            self.ghost_bypasses += 1
            if self.track_deferred_keys:
                self._deferred_keys.add(key)
            return False
        self._ghost_remove(key)
        self.ghost_admissions += 1
        return True

    def access(self, key: Any, size: int) -> bool:
        self._update_size_scale(size)
        self.ops += 1
        node = self.map.get(key)
        if node is not None and node.size == size:
            self._on_hit(node)
            self._record_hit(size)
            return True
        if node is not None:
            self._drop_stale(key, node)

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False
        if not self._admission_gate(key, size):
            return False
        self._insert(key, size)
        return False


class AdaptiveSizeAwareSieveCache(SizeAwareSieveCache):
    """
    Adaptive Size-Aware SIEVE (O(1) amortized, anti-latch controller).

    Adapts `size_multiplier` (alpha) based on observed large-object reuse:
      - Per window of `adapt_window` large misses:
          reuse_rate > 0.35 -> large objects are reused; relax gate (alpha *= 1.25)
          reuse_rate < 0.15 -> mostly one-hit wonders; tighten gate (alpha *= 0.80)
      - Anti-latch safeguard:
          Also counts total misses in the window. If `miss_window` misses pass
          with fewer than `min_large_sample` large misses while alpha > min_multiplier,
          alpha gently decays (alpha *= 0.85) so the gate can never permanently
          latch open after a temporary burst of hot large objects.
    """

    def __init__(
        self,
        capacity_bytes: int,
        initial_ratio: float = 0.05,
        initial_multiplier: float = 4.0,
        min_multiplier: float = 2.0,
        max_multiplier: float = 64.0,
        adapt_window: int = 50,
        miss_window: int = 400,
        ghost_max_entries: int = 4096,
        large_protect_hits: int = 3,
        track_deferred_keys: bool = False,
    ):
        super().__init__(
            capacity_bytes=capacity_bytes,
            size_threshold_ratio=1.0,  # allow adaptive multiplier to relax up to C if warranted
            ghost_max_entries=ghost_max_entries,
            large_protect_hits=large_protect_hits,
            size_multiplier=initial_multiplier,
            track_deferred_keys=track_deferred_keys,
            name="Adaptive SA-SIEVE",
        )
        self.initial_ratio = initial_ratio
        self.min_multiplier = min_multiplier
        self.max_multiplier = max_multiplier
        self.adapt_window = max(10, adapt_window)
        self.miss_window = max(self.adapt_window, miss_window)
        self._win_total_misses = 0
        self._win_large_misses = 0
        self._win_ghost_hits = 0
        self.multiplier_history: List[Tuple[int, float]] = [(0, initial_multiplier)]

    def _maybe_adapt(self) -> None:
        if self._win_large_misses >= self.adapt_window:
            reuse_rate = self._win_ghost_hits / self._win_large_misses
            assert self.size_multiplier is not None
            if reuse_rate > 0.35:
                self.size_multiplier = min(self.max_multiplier, self.size_multiplier * 1.25)
            elif reuse_rate < 0.15:
                self.size_multiplier = max(self.min_multiplier, self.size_multiplier * 0.80)
            self._recompute_threshold()
            self.multiplier_history.append((self.total_requests, self.size_multiplier))
            self._win_total_misses = 0
            self._win_large_misses = 0
            self._win_ghost_hits = 0
        elif self._win_total_misses >= self.miss_window:
            # Anti-latch decay: recover if alpha drifted above all incoming objects.
            assert self.size_multiplier is not None
            if self._win_large_misses < 10 and self.size_multiplier > self.min_multiplier:
                self.size_multiplier = max(self.min_multiplier, self.size_multiplier * 0.85)
                self._recompute_threshold()
                self.multiplier_history.append((self.total_requests, self.size_multiplier))
            self._win_total_misses = 0
            self._win_large_misses = 0
            self._win_ghost_hits = 0

    def _admission_gate(self, key: Any, size: int) -> bool:
        self._win_total_misses += 1
        if not self._is_large(size):
            self._maybe_adapt()
            return True

        self._win_large_misses += 1
        if self.track_deferred_keys and key in self._deferred_keys:
            self._deferred_returned.add(key)

        if not self._ghost_contains(key):
            self._ghost_add(key)
            self.ghost_bypasses += 1
            if self.track_deferred_keys:
                self._deferred_keys.add(key)
            self._maybe_adapt()
            return False

        self._ghost_remove(key)
        self.ghost_admissions += 1
        self._win_ghost_hits += 1
        self._maybe_adapt()
        return True
