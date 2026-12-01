import heapq
from typing import Any, Dict, List, Tuple
from src.base_cache import BaseCache


class GreedyDualSizeCache(BaseCache):
    """
    GreedyDual-Size (GDS) with unit cost (c = 1):
    Priority H(p) = L + 1 / size(p), maintained via a min-heap in O(log n).
    """

    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes, name="GreedyDual-Size")
        self.inflation_L: float = 0.0
        self.in_cache: Dict[Any, int] = {}         # key -> size
        self.priorities: Dict[Any, float] = {}     # key -> current H(p)
        self.heap: List[Tuple[float, int, Any]] = []
        self._seq: int = 0

    def _push(self, key: Any, priority: float) -> None:
        self.priorities[key] = priority
        heapq.heappush(self.heap, (priority, self._seq, key))
        self._seq += 1

    def _evict_min(self) -> None:
        while self.heap:
            prio, _, victim_key = heapq.heappop(self.heap)
            # Skip stale heap entries (lazy deletion)
            if victim_key in self.in_cache and self.priorities.get(victim_key) == prio:
                victim_size = self.in_cache.pop(victim_key)
                del self.priorities[victim_key]
                self.inflation_L = prio
                self.used_bytes -= victim_size
                self.evictions += 1
                return

    def access(self, key: Any, size: int) -> bool:
        if key in self.in_cache:
            # Hit: refresh priority in O(log n)
            self._push(key, self.inflation_L + (1.0 / size))
            self._record_hit(size)
            return True

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_min()

        self.in_cache[key] = size
        self.used_bytes += size
        self._push(key, self.inflation_L + (1.0 / size))
        return False