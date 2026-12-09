from typing import Any, Dict, List, Tuple
from src.base_cache import BaseCache


class CountingHeap:
    """
    Indexed binary min-heap written out in full so every key comparison is counted.

    Maintains `pos[key] -> index` so priority updates (on cache hits) and removals
    (on object size changes) run in O(log n) in-place with zero stale entries:
    heap size always equals the exact number of cached objects n.
    """

    __slots__ = ("a", "pos", "comparisons", "pop_comparisons", "pops")

    def __init__(self, items=None):
        self.a: List[Tuple[float, int, Any]] = list(items or [])
        self.pos: Dict[Any, int] = {item[2]: i for i, item in enumerate(self.a)}
        self.comparisons = 0
        self.pop_comparisons = 0  # comparisons inside pop (sift-down), the ~2 log2(n) part
        self.pops = 0
        for i in range(len(self.a) // 2 - 1, -1, -1):
            self._sift_down(i)

    def __len__(self) -> int:
        return len(self.a)

    def __iter__(self):
        return iter(self.a)

    def _less(self, x: Tuple[float, int, Any], y: Tuple[float, int, Any]) -> bool:
        self.comparisons += 1
        return x < y

    def _swap(self, i: int, j: int) -> None:
        a = self.a
        a[i], a[j] = a[j], a[i]
        self.pos[a[i][2]] = i
        self.pos[a[j][2]] = j

    def _sift_up(self, i: int) -> None:
        a = self.a
        while i > 0:
            parent = (i - 1) >> 1
            if self._less(a[i], a[parent]):
                self._swap(i, parent)
                i = parent
            else:
                break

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
                self._swap(i, child)
                i = child
            else:
                return

    def push_or_update(self, item: Tuple[float, int, Any]) -> None:
        key = item[2]
        if key in self.pos:
            i = self.pos[key]
            old = self.a[i]
            self.a[i] = item
            if self._less(item, old):
                self._sift_up(i)
            else:
                self._sift_down(i)
            return
        i = len(self.a)
        self.a.append(item)
        self.pos[key] = i
        self._sift_up(i)

    def push(self, item: Tuple[float, int, Any]) -> None:
        self.push_or_update(item)

    def remove(self, key: Any) -> None:
        i = self.pos.pop(key, None)
        if i is None:
            return
        last = self.a.pop()
        if i < len(self.a):
            self.a[i] = last
            self.pos[last[2]] = i
            parent = (i - 1) >> 1
            if i > 0 and self._less(self.a[i], self.a[parent]):
                self._sift_up(i)
            else:
                self._sift_down(i)

    def pop(self) -> Tuple[float, int, Any]:
        a = self.a
        top = a[0]
        del self.pos[top[2]]
        last = a.pop()
        if not a:
            return top
        a[0] = last
        self.pos[last[2]] = 0
        before = self.comparisons
        self._sift_down(0)
        self.pop_comparisons += self.comparisons - before
        self.pops += 1
        return top


class GreedyDualSizeCache(BaseCache):
    """
    GreedyDual-Size (Cao and Irani, 1997) with unit cost:  H(p) = L + 1 / size(p)
    GreedyDual-Size-Frequency (Jin and Bestavros, 2000):   H(p) = L + freq(p) / size(p)

    L is the inflation value (the H of the last evicted object). Backed by an
    indexed binary min-heap (CountingHeap), giving exact O(log n) updates and
    evictions with O(n) space and zero stale heap entries.
    """

    def __init__(self, capacity_bytes: int, use_frequency: bool = False):
        super().__init__(capacity_bytes, name="GDSF" if use_frequency else "GreedyDual-Size")
        self.use_frequency = use_frequency
        self.inflation_L: float = 0.0
        self.in_cache: Dict[Any, int] = {}       # key -> size
        self.freq: Dict[Any, int] = {}           # key -> hit count while cached
        self.priorities: Dict[Any, float] = {}   # key -> current H(p)
        self.heap = CountingHeap()
        self._seq: int = 0
        self.heap_pushes = 0
        self.heap_pops = 0

    def __len__(self) -> int:
        return len(self.in_cache)

    @property
    def comparisons(self) -> int:
        return self.heap.comparisons

    @property
    def comparisons_per_pop(self) -> float:
        return self.heap.pop_comparisons / self.heap.pops if self.heap.pops else 0.0

    def _priority(self, key: Any, size: int) -> float:
        f = self.freq.get(key, 1) if self.use_frequency else 1
        return self.inflation_L + f / size

    def _push_or_update(self, key: Any, priority: float) -> None:
        self.priorities[key] = priority
        before = self.heap.comparisons
        self.heap.push_or_update((priority, self._seq, key))
        self._seq += 1
        self.heap_pushes += 1
        self.ops += 1 + (self.heap.comparisons - before)

    def _compact(self) -> None:
        # No-op: the indexed heap has no stale entries (kept for API compatibility).
        return

    def _evict_min(self) -> None:
        if not self.heap:
            return
        before = self.heap.comparisons
        prio, _seq, victim_key = self.heap.pop()
        self.heap_pops += 1
        self.ops += 1 + (self.heap.comparisons - before)
        victim_size = self.in_cache.pop(victim_key)
        del self.priorities[victim_key]
        self.freq.pop(victim_key, None)
        self.inflation_L = prio
        self.used_bytes -= victim_size
        self.evictions += 1

    def access(self, key: Any, size: int) -> bool:
        self.ops += 1
        cached_size = self.in_cache.get(key)
        if cached_size is not None and cached_size == size:
            if self.use_frequency:
                self.freq[key] = self.freq.get(key, 1) + 1
            self._push_or_update(key, self._priority(key, size))
            self._record_hit(size)
            return True
        if cached_size is not None:  # size changed: drop stale version from cache & heap
            before = self.heap.comparisons
            self.heap.remove(key)
            self.ops += 1 + (self.heap.comparisons - before)
            del self.in_cache[key]
            del self.priorities[key]
            self.freq.pop(key, None)
            self.used_bytes -= cached_size

        self._record_miss(size)
        if size > self.capacity_bytes:
            return False

        while self.used_bytes + size > self.capacity_bytes:
            self._evict_min()

        self.in_cache[key] = size
        if self.use_frequency:
            self.freq[key] = 1
        self.used_bytes += size
        self._push_or_update(key, self._priority(key, size))
        return False
