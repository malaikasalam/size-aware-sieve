from collections import OrderedDict
from typing import Any, Set
from src.sieve import SieveCache


class SizeAwareSieveCache(SieveCache):
    """
    Size-Aware SIEVE.

    Admission (ghost gate): an object larger than T = ratio * C is not admitted on its
    first miss. Only its key is remembered in a bounded FIFO ghost list. If it is
    requested again while its key is still in the ghost list, it is admitted.

    Eviction (size-aware survival): a small object survives one pass of the hand per
    hit (1-bit, exactly like SIEVE). A large object needs `large_protect_hits` hits
    since the last pass of the hand before the hand will skip it. With the default of 2,
    a large object that was hit only once is evicted on the next pass, so a single
    reuse cannot keep a large object occupying many small objects' worth of space.

    Every step is O(1) amortized: the ghost list is an OrderedDict (O(1) insert,
    delete, pop oldest) and the hand argument from SIEVE still holds because each
    hand step either decrements a bounded counter or evicts.
    """

    def __init__(
        self,
        capacity_bytes: int,
        size_threshold_ratio: float = 0.05,
        ghost_max_entries: int = 4096,
        large_protect_hits: int = 2,
        name: str = "Size-Aware SIEVE",
    ):
        super().__init__(capacity_bytes, name=name)
        if not (0.0 < size_threshold_ratio <= 1.0):
            raise ValueError("size_threshold_ratio must be in (0, 1]")
        if large_protect_hits < 1:
            raise ValueError("large_protect_hits must be >= 1")
        self.ratio = size_threshold_ratio
        self.threshold_bytes = max(1, int(capacity_bytes * size_threshold_ratio))
        self.ghost_max_entries = max(1, ghost_max_entries)
        self.ghost: "OrderedDict[Any, None]" = OrderedDict()
        self.large_protect_hits = large_protect_hits
        self.ghost_bypasses = 0      # large first-time misses that were deferred
        self.ghost_admissions = 0    # deferred objects that came back while remembered
        # Analysis only (not part of the algorithm's memory budget):
        self._deferred_keys: Set[Any] = set()
        self._deferred_returned: Set[Any] = set()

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

    def _on_hit(self, node) -> None:
        if self._is_large(node.size):
            node.visited = min(node.visited + 1, self.large_protect_hits)
        else:
            node.visited = 1

    def _evict_one(self) -> None:
        o = self.hand if self.hand is not None else self.tail
        if o is None:
            return
        while True:
            need = self.large_protect_hits if self._is_large(o.size) else 1
            if o.visited >= need:
                o.visited = 0  # survives this pass, must be reused again to survive the next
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
        return len(self._deferred_keys) - len(self._deferred_returned)

    @property
    def deferred_returned(self) -> int:
        return len(self._deferred_returned)

    def _admission_gate(self, key: Any, size: int) -> bool:
        """Return True if the object may be inserted now."""
        if not self._is_large(size):
            return True
        if key in self._deferred_keys:
            self._deferred_returned.add(key)
        if not self._ghost_contains(key):
            self._ghost_add(key)
            self.ghost_bypasses += 1
            self._deferred_keys.add(key)
            return False
        self._ghost_remove(key)
        self.ghost_admissions += 1
        return True

    def access(self, key: Any, size: int) -> bool:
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
    Adaptive Size-Aware SIEVE.

    The gate has a price: every large object that IS reused pays one extra miss before
    admission. The adaptive version measures, per window of W deferred decisions, the
    fraction r of large misses that were ghost hits (returning objects).

      r > 0.35  -> the gate mostly delays useful objects  -> raise T (ratio *= 1.25)
      r < 0.10  -> the gate mostly blocks one-hit objects -> lower T (ratio *= 0.80)

    The ratio is clamped to [min_ratio, max_ratio]. max_ratio = 1.0 means the gate can
    switch itself off completely (pure SIEVE behaviour). O(1) per request.
    """

    def __init__(
        self,
        capacity_bytes: int,
        initial_ratio: float = 0.05,
        min_ratio: float = 0.005,
        max_ratio: float = 1.0,
        adapt_window: int = 50,
        ghost_max_entries: int = 4096,
        large_protect_hits: int = 2,
    ):
        super().__init__(
            capacity_bytes=capacity_bytes,
            size_threshold_ratio=initial_ratio,
            ghost_max_entries=ghost_max_entries,
            large_protect_hits=large_protect_hits,
            name="Adaptive SA-SIEVE",
        )
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.adapt_window = max(10, adapt_window)
        self._win_large_misses = 0
        self._win_ghost_hits = 0
        self.ratio_history = [(0, self.ratio)]

    def _maybe_adapt(self) -> None:
        if self._win_large_misses < self.adapt_window:
            return
        reuse_rate = self._win_ghost_hits / self._win_large_misses
        if reuse_rate > 0.35:
            self.ratio = min(self.max_ratio, self.ratio * 1.25)
        elif reuse_rate < 0.10:
            self.ratio = max(self.min_ratio, self.ratio * 0.80)
        self.threshold_bytes = max(1, int(self.capacity_bytes * self.ratio))
        self.ratio_history.append((self.total_requests, self.ratio))
        self._win_large_misses = 0
        self._win_ghost_hits = 0

    def _admission_gate(self, key: Any, size: int) -> bool:
        if not self._is_large(size):
            return True
        self._win_large_misses += 1
        if self._ghost_contains(key):
            self._win_ghost_hits += 1
        admitted = super()._admission_gate(key, size)
        self._maybe_adapt()
        return admitted
