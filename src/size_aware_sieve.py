from collections import deque
from typing import Any, Deque, Set
from src.sieve import SieveCache, _SieveNode


class SizeAwareSieveCache(SieveCache):
    def __init__(
        self,
        capacity_bytes: int,
        size_threshold_ratio: float = 0.05,
        ghost_max_entries: int = 4096,
    ):
        super().__init__(capacity_bytes, name="Size-Aware SIEVE")
        if not (0.0 < size_threshold_ratio <= 1.0):
            raise ValueError("size_threshold_ratio must be in (0, 1]")
        self.threshold_bytes = max(1, int(capacity_bytes * size_threshold_ratio))
        self.ghost_max_entries = max(1, ghost_max_entries)
        self.ghost_queue: Deque[Any] = deque()
        self.ghost_set: Set[Any] = set()
        self.ghost_bypasses = 0
        self.ghost_admissions = 0

    def _ghost_contains(self, key: Any) -> bool:
        return key in self.ghost_set

    def _ghost_add(self, key: Any) -> None:
        if key in self.ghost_set:
            return
        if len(self.ghost_queue) >= self.ghost_max_entries:
            oldest = self.ghost_queue.popleft()
            self.ghost_set.discard(oldest)
        self.ghost_queue.append(key)
        self.ghost_set.add(key)

    def _ghost_remove(self, key: Any) -> None:
        self.ghost_set.discard(key)

    def access(self, key: Any, size: int) -> bool:
        node = self.map.get(key)
        if node is not None:
            node.visited = True
            self._record_hit(size)
            return True

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        if size > self.threshold_bytes:
            if not self._ghost_contains(key):
                self._ghost_add(key)
                self.ghost_bypasses += 1
                return False
            self._ghost_remove(key)
            self.ghost_admissions += 1

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_one()

        new_node = _SieveNode(key, size)
        self._insert_head(new_node)
        self.map[key] = new_node
        self.used_bytes += size
        return False
class AdaptiveSizeAwareSieveCache(SizeAwareSieveCache):
    """
    Adaptive Size-Aware SIEVE:
    Dynamically tunes the size threshold ratio in O(1) based on the recent
    ghost-hit (large-object reuse) rate:
      - High large-object reuse -> raise threshold to admit large files faster (better BMR).
      - Low large-object reuse  -> lower threshold to block one-hit wonders (better OMR).
    """

    def __init__(
        self,
        capacity_bytes: int,
        initial_ratio: float = 0.05,
        min_ratio: float = 0.01,
        max_ratio: float = 0.25,
        adapt_window: int = 100,
        ghost_max_entries: int = 4096,
    ):
        super().__init__(
            capacity_bytes=capacity_bytes,
            size_threshold_ratio=initial_ratio,
            ghost_max_entries=ghost_max_entries,
        )
        self.name = "Adaptive SA-SIEVE"
        self.ratio = initial_ratio
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.adapt_window = max(10, adapt_window)
        self._win_large_misses = 0
        self._win_ghost_hits = 0

    def _maybe_adapt(self) -> None:
        if self._win_large_misses < self.adapt_window:
            return
        reuse_rate = self._win_ghost_hits / self._win_large_misses
        if reuse_rate > 0.35:
            self.ratio = min(self.max_ratio, self.ratio * 1.25)
        elif reuse_rate < 0.10:
            self.ratio = max(self.min_ratio, self.ratio * 0.80)
        self.threshold_bytes = max(1, int(self.capacity_bytes * self.ratio))
        self._win_large_misses = 0
        self._win_ghost_hits = 0

    def access(self, key: Any, size: int) -> bool:
        node = self.map.get(key)
        if node is not None:
            node.visited = True
            self._record_hit(size)
            return True

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        if size > self.threshold_bytes:
            self._win_large_misses += 1
            if not self._ghost_contains(key):
                self._ghost_add(key)
                self.ghost_bypasses += 1
                self._maybe_adapt()
                return False
            self._ghost_remove(key)
            self.ghost_admissions += 1
            self._win_ghost_hits += 1
            self._maybe_adapt()

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_one()

        new_node = _SieveNode(key, size)
        self._insert_head(new_node)
        self.map[key] = new_node
        self.used_bytes += size
        return False