import heapq
import time
from typing import Any, Dict, Iterable, List, Tuple
from src.base_cache import BaseCache, CacheStats


class BeladyMinCache(BaseCache):
    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes, name="Belady's MIN")
        self.in_cache: Dict[Any, int] = {}

    def access(self, key: Any, size: int) -> bool:
        raise NotImplementedError("Call run_trace(trace) for BeladyMinCache.")

    def run_trace(self, trace: Iterable[Tuple[Any, int]]) -> CacheStats:
        requests: List[Tuple[Any, int]] = list(trace)
        n = len(requests)
        inf_idx = n + 1

        next_use = [inf_idx] * n
        last_seen: Dict[Any, int] = {}
        for i in range(n - 1, -1, -1):
            key = requests[i][0]
            if key in last_seen:
                next_use[i] = last_seen[key]
            last_seen[key] = i

        start = time.perf_counter()
        heap: List[Tuple[int, int, int, Any]] = []
        current_next_use: Dict[Any, int] = {}
        seq = 0

        for i, (key, size) in enumerate(requests):
            nxt = next_use[i]
            if key in self.in_cache:
                self._record_hit(size)
                current_next_use[key] = nxt
                heapq.heappush(heap, (-nxt, -size, seq, key))
                seq += 1
                continue

            self._record_miss(size)
            if size > self.capacity_bytes:
                continue

            while self.used_bytes + size > self.capacity_bytes:
                while heap:
                    neg_nxt, _, _, victim_key = heapq.heappop(heap)
                    if (
                        victim_key in self.in_cache
                        and current_next_use.get(victim_key) == -neg_nxt
                    ):
                        victim_size = self.in_cache.pop(victim_key)
                        del current_next_use[victim_key]
                        self.used_bytes -= victim_size
                        self.evictions += 1
                        break

            self.in_cache[key] = size
            current_next_use[key] = nxt
            self.used_bytes += size
            heapq.heappush(heap, (-nxt, -size, seq, key))
            seq += 1

        self.elapsed_sec += time.perf_counter() - start
        return self.get_stats()
