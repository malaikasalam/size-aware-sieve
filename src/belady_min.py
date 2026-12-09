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

Versioning rule (matches online caches): cache residency is keyed by `key`. If a
cached key is requested with a different size, the stale copy is invalidated first
and the request is a miss; an object that will be overwritten before being reused
has no usable next hit (`nxt = never`).
"""
import heapq
import time
from typing import Any, Dict, Iterable, List, Tuple
from src.base_cache import BaseCache, CacheStats


def _next_use(requests: List[Tuple[Any, int]]) -> List[int]:
    """
    Next index where `key` is requested with the same `size` before any
    intervening size change invalidates the cached version.
    """
    n = len(requests)
    nxt = [n + 1] * n
    last_by_key: Dict[Any, Tuple[int, int]] = {}  # key -> (next_idx, next_size)
    for i in range(n - 1, -1, -1):
        key, size = requests[i]
        next_info = last_by_key.get(key)
        if next_info is not None and next_info[1] == size:
            nxt[i] = next_info[0]
        last_by_key[key] = (i, size)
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

        heap: List[Tuple[int, int, Any]] = []   # (-next_use, seq, key)
        live_seq: Dict[Any, int] = {}           # key -> seq of its only valid heap entry
        seq = 0

        for i, (key, size) in enumerate(requests):
            nxt = nxt_all[i]
            cached_size = self.in_cache.get(key)
            if cached_size is not None and cached_size == size:
                self._record_hit(size)
                live_seq[key] = seq
                heapq.heappush(heap, (-nxt, seq, key))
                seq += 1
                continue
            if cached_size is not None:  # size changed: invalidate stale version
                self.used_bytes -= self.in_cache.pop(key)
                live_seq.pop(key, None)

            self._record_miss(size)
            if size > self.capacity_bytes or nxt == never:
                continue  # never requested again before overwrite: caching cannot help

            # Collect victims needed later than the incoming object.
            victims = []
            freed = 0
            while self.used_bytes - freed + size > self.capacity_bytes and heap:
                neg, s, v = heapq.heappop(heap)
                if live_seq.get(v) != s:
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
                live_seq.pop(v, None)
                self.evictions += 1
            self.in_cache[key] = size
            live_seq[key] = seq
            self.used_bytes += size
            heapq.heappush(heap, (-nxt, seq, key))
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
        cur: Dict[Any, int] = {}  # key -> next usable hit index

        for i, (key, size) in enumerate(requests):
            nxt = nxt_all[i]
            cached_size = self.in_cache.get(key)
            if cached_size is not None and cached_size == size:
                self._record_hit(size)
                cur[key] = nxt
                continue
            if cached_size is not None:  # size changed: invalidate stale version
                self.used_bytes -= self.in_cache.pop(key)
                cur.pop(key, None)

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
                    cur.pop(v, None)
                    self.evictions += 1

            self.in_cache[key] = size
            cur[key] = nxt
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
