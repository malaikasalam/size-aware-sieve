"""
Offline reference policies (they see the whole trace in advance).

Important: with variable object sizes, computing the true optimum is NP-hard
(generalized caching; Chrobak et al., 2012). Belady's MIN is only provably optimal
when every object has the same size. We therefore report the BEST of two offline
heuristics as the "offline bound". It is a strong reference point, not a proof of
optimality, and the report should call it that.

1. BeladyMinCache   : evict the object whose next request is furthest in the future.
                      With bypass: if the incoming object itself is needed later than
                      every candidate victim, it is not admitted at all.
                      Provably optimal for equal-size objects (object misses).
2. BeladySizeCache  : evict the object with the largest (time to next use) x (size),
                      i.e. the object that wastes the most byte-time. With bypass.
                      Much stronger for Object Miss Ratio when sizes vary.

Object identity is (key, size), which matches the online policies' rule that a
size change is a new version of the object.
"""
import heapq
import time
from typing import Any, Dict, Iterable, List, Tuple
from src.base_cache import BaseCache, CacheStats


def _next_use(requests: List[Tuple[Any, int]]) -> List[int]:
    n = len(requests)
    nxt = [n + 1] * n
    last: Dict[Any, int] = {}
    for i in range(n - 1, -1, -1):
        ident = requests[i]
        if ident in last:
            nxt[i] = last[ident]
        last[ident] = i
    return nxt


class BeladyMinCache(BaseCache):
    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes, name="Belady MIN")
        self.in_cache: Dict[Any, int] = {}

    def __len__(self) -> int:
        return len(self.in_cache)

    def access(self, key: Any, size: int) -> bool:
        raise NotImplementedError("Offline policy: call run_trace(trace).")

    def run_trace(self, trace: Iterable[Tuple[Any, int]]) -> CacheStats:
        start = time.perf_counter()
        requests = list(trace)
        n = len(requests)
        never = n + 1
        nxt_all = _next_use(requests)

        heap: List[Tuple[int, int, Any]] = []   # (-next_use, seq, ident)
        cur: Dict[Any, int] = {}                # ident -> current next_use
        seq = 0

        for i, ident in enumerate(requests):
            size = ident[1]
            nxt = nxt_all[i]
            if ident in self.in_cache:
                self._record_hit(size)
                cur[ident] = nxt
                heapq.heappush(heap, (-nxt, seq, ident))
                seq += 1
                continue

            self._record_miss(size)
            if size > self.capacity_bytes or nxt == never:
                continue  # never requested again: caching it cannot help

            # Collect victims needed later than the incoming object.
            victims = []
            freed = 0
            while self.used_bytes - freed + size > self.capacity_bytes and heap:
                neg, s, v = heapq.heappop(heap)
                if v not in self.in_cache or cur.get(v) != -neg:
                    continue  # stale entry
                if -neg <= nxt:
                    heapq.heappush(heap, (neg, s, v))
                    break
                victims.append((neg, s, v))
                freed += self.in_cache[v]

            if self.used_bytes - freed + size > self.capacity_bytes:
                for item in victims:  # bypass: restore candidates
                    heapq.heappush(heap, item)
                continue

            for _, _, v in victims:
                self.used_bytes -= self.in_cache.pop(v)
                del cur[v]
                self.evictions += 1
            self.in_cache[ident] = size
            cur[ident] = nxt
            self.used_bytes += size
            heapq.heappush(heap, (-nxt, seq, ident))
            seq += 1

        self.elapsed_sec += time.perf_counter() - start  # includes the next-use pass
        return self.get_stats()


class BeladySizeCache(BaseCache):
    def __init__(self, capacity_bytes: int):
        super().__init__(capacity_bytes, name="Belady-Size")
        self.in_cache: Dict[Any, int] = {}

    def __len__(self) -> int:
        return len(self.in_cache)

    def access(self, key: Any, size: int) -> bool:
        raise NotImplementedError("Offline policy: call run_trace(trace).")

    def run_trace(self, trace: Iterable[Tuple[Any, int]]) -> CacheStats:
        start = time.perf_counter()
        requests = list(trace)
        n = len(requests)
        never = n + 1
        nxt_all = _next_use(requests)
        cur: Dict[Any, int] = {}  # ident -> next use index

        for i, ident in enumerate(requests):
            size = ident[1]
            nxt = nxt_all[i]
            if ident in self.in_cache:
                self._record_hit(size)
                cur[ident] = nxt
                continue

            self._record_miss(size)
            if size > self.capacity_bytes or nxt == never:
                continue

            need = self.used_bytes + size - self.capacity_bytes
            if need > 0:
                new_score = (nxt - i) * size
                # Score every cached object at the current time (O(n), offline only).
                scored = [((cur[v] - i) * s, v) for v, s in self.in_cache.items()]
                k = 8
                while True:
                    top = heapq.nlargest(k, scored)
                    victims, freed = [], 0
                    for sc, v in top:
                        if sc <= new_score or freed >= need:
                            break
                        victims.append(v)
                        freed += self.in_cache[v]
                    if freed >= need or len(top) < k or top[-1][0] <= new_score:
                        break
                    k *= 4
                if freed < need:
                    continue  # bypass: the incoming object is the worst use of space
                for v in victims:
                    self.used_bytes -= self.in_cache.pop(v)
                    del cur[v]
                    self.evictions += 1

            self.in_cache[ident] = size
            cur[ident] = nxt
            self.used_bytes += size

        self.elapsed_sec += time.perf_counter() - start
        return self.get_stats()


def offline_bound(trace: List[Tuple[Any, int]], capacity_bytes: int) -> Dict[str, float]:
    """Best of the offline heuristics, per metric."""
    a = BeladyMinCache(capacity_bytes).run_trace(trace)
    b = BeladySizeCache(capacity_bytes).run_trace(trace)
    return {
        "object_miss_ratio": min(a.object_miss_ratio, b.object_miss_ratio),
        "byte_miss_ratio": min(a.byte_miss_ratio, b.byte_miss_ratio),
        "omr_source": a.name if a.object_miss_ratio <= b.object_miss_ratio else b.name,
        "bmr_source": a.name if a.byte_miss_ratio <= b.byte_miss_ratio else b.name,
    }
