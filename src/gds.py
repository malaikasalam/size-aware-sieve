from typing import Any, Dict, List, Tuple
from src.base_cache import BaseCache


class CountingHeap:
    """
    Binary min-heap written out in full so every key comparison is counted.
    push and pop each do at most about log2(n) comparisons, so `comparisons`
    is direct, measured evidence for the O(log n) cost (not an assumed charge).
    """

    __slots__ = ("a", "comparisons", "pop_comparisons", "pops")

    def __init__(self, items=None):
        self.a: List[Tuple[float, int, Any]] = list(items or [])
        self.comparisons = 0
        self.pop_comparisons = 0  # comparisons made inside pop (sift-down), the log n part
        self.pops = 0
        for i in range(len(self.a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def __len__(self) -> int:
        return len(self.a)

    def __iter__(self):
        return iter(self.a)

    def _less(self, x, y) -> bool:
        self.comparisons += 1
        return x < y

    def push(self, item) -> None:
        a = self.a
        a.append(item)
        i = len(a) - 1
        while i > 0:
            parent = (i - 1) >> 1
            if self._less(a[i], a[parent]):
                a[i], a[parent] = a[parent], a[i]
                i = parent
            else:
                break

    def pop(self):
        a = self.a
        last = a.pop()
        if not a:
            return last
        top, a[0] = a[0], last
        before = self.comparisons
        self._sift_down(0)
        self.pop_comparisons += self.comparisons - before
        self.pops += 1
        return top

    def _sift_down(self, i: int) -> None:
        a = self.a
        n = len(a)
        while True:
            left = 2 * i + 1
            if left >= n:
                return
            child = left
            right = left + 1
            if right < n and self._less(a[right], a[left]):
                child = right
            if self._less(a[child], a[i]):
                a[i], a[child] = a[child], a[i]
                i = child
            else:
                return


class GreedyDualSizeCache(BaseCache):
    """
    GreedyDual-Size (Cao and Irani, 1997) with unit cost:  H(p) = L + 1 / size(p)
    GreedyDual-Size-Frequency (Jin and Bestavros, 2000):   H(p) = L + freq(p) / size(p)

    L is the inflation value (the H of the last evicted object). A binary min-heap with
    lazy deletion gives O(log n) per request. Stale heap entries are compacted whenever
    they outnumber live entries, so the heap stays O(n) in size (amortized O(1) extra
    per operation for the rebuild).
    """

    def __init__(self, capacity_bytes: int, use_frequency: bool = False):
        super().__init__(capacity_bytes, name="GDSF" if use_frequency else "GreedyDual-Size")
        self.use_frequency = use_frequency
        self.inflation_L: float = 0.0
        self.in_cache: Dict[Any, int] = {}       # key -> size
        self.freq: Dict[Any, int] = {}           # key -> hit count while cached
        self.priorities: Dict[Any, float] = {}   # key -> current H(p)
        self.live_seq: Dict[Any, int] = {}       # key -> seq of its only valid heap entry
        self.heap = CountingHeap()
        self._seq: int = 0
        self._carried_comparisons = 0
        self.heap_pushes = 0
        self.heap_pops = 0

    def __len__(self) -> int:
        return len(self.in_cache)

    @property
    def comparisons(self) -> int:
        return self.heap.comparisons + self._carried_comparisons

    def _priority(self, key: Any, size: int) -> float:
        f = self.freq.get(key, 1) if self.use_frequency else 1
        return self.inflation_L + f / size

    def _push(self, key: Any, priority: float) -> None:
        self.priorities[key] = priority
        self.live_seq[key] = self._seq
        before = self.heap.comparisons
        self.heap.push((priority, self._seq, key))
        self._seq += 1
        self.heap_pushes += 1
        self.ops += 1 + self.heap.comparisons - before
        if len(self.heap) > 2 * len(self.in_cache) + 64:
            self._compact()

    def _compact(self) -> None:
        live = [e for e in self.heap if self.live_seq.get(e[2]) == e[1]]
        self.ops += len(self.heap)
        self._carried_comparisons += self.heap.comparisons
        self.heap = CountingHeap(live)  # O(n) bottom-up heapify

    def _evict_min(self) -> None:
        while self.heap:
            before = self.heap.comparisons
            prio, seq, victim_key = self.heap.pop()
            self.heap_pops += 1
            self.ops += 1 + self.heap.comparisons - before
            if self.live_seq.get(victim_key) == seq:  # exact lazy-deletion check
                victim_size = self.in_cache.pop(victim_key)
                del self.priorities[victim_key]
                del self.live_seq[victim_key]
                self.freq.pop(victim_key, None)
                self.inflation_L = prio
                self.used_bytes -= victim_size
                self.evictions += 1
                return

    def access(self, key: Any, size: int) -> bool:
        self.ops += 1
        cached_size = self.in_cache.get(key)
        if cached_size is not None and cached_size == size:
            self.freq[key] = self.freq.get(key, 1) + 1
            self._push(key, self._priority(key, size))
            self._record_hit(size)
            return True
        if cached_size is not None:  # size changed: drop stale version (heap entry becomes stale)
            del self.in_cache[key]
            del self.priorities[key]
            del self.live_seq[key]
            self.freq.pop(key, None)
            self.used_bytes -= cached_size

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_min()

        self.in_cache[key] = size
        self.freq[key] = 1
        self.used_bytes += size
        self._push(key, self._priority(key, size))
        return False
