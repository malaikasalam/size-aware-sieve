"""
Empirical check of the time-complexity claims, using operation counts.

Wall-clock time in Python is noisy (interpreter, GC, cache effects), so the primary
measure is `ops`: hash lookups, list pointer updates, hand steps, and heap operations
(each heap push/pop is charged ceil(log2 heap size), its real cost).

Expected shape as the number of cached objects n grows:
  LRU, SIEVE, Size-Aware SIEVE : flat (O(1) amortized per request)
  GreedyDual-Size              : grows like log n
For GDS we also record comparisons per heap pop, counted inside our own heap
(src/gds.py CountingHeap). A sift-down makes about 2 log2 n comparisons, so this
column should track 2 log2 n.

Also verifies the amortized argument for SIEVE: the hand can never clear more bits
than hits set them, so total hand steps <= total hits.

Output: benchmarks/complexity.csv
"""
import csv
import math
import random
import time
from pathlib import Path

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.workloads import _zipf_cdf, _sample_zipf

SIZES_N = [1_000, 4_000, 16_000, 64_000, 128_000]  # n_max limited by Python run time
OUT = Path("benchmarks/complexity.csv")


def zipf_trace(n_cache: int, seed: int = 1):
    rng = random.Random(seed)
    universe = 4 * n_cache
    cdf = _zipf_cdf(universe, 0.8)
    length = 3 * n_cache + 100_000
    # Unit-size objects: capacity n_cache bytes holds exactly n_cache objects.
    return [(f"k{_sample_zipf(cdf, rng)}", 1) for _ in range(length)]


def main() -> None:
    rows = []
    for n in SIZES_N:
        trace = zipf_trace(n)
        warm = 2 * n  # measure only after the cache is full
        for make in (
            lambda: LRUCache(n),
            lambda: SieveCache(n),
            lambda: SizeAwareSieveCache(n, size_threshold_ratio=0.05),
            lambda: GreedyDualSizeCache(n),
        ):
            times = []
            for rep in range(3):
                p = make()
                for k, s in trace[:warm]:
                    p.access(k, s)
                ops0, req0, ev0 = p.ops, p.total_requests, p.evictions
                hits0 = p.object_hits
                hs0 = getattr(p, "hand_steps", 0)
                t = time.perf_counter()
                for k, s in trace[warm:]:
                    p.access(k, s)
                times.append(time.perf_counter() - t)
            reqs = p.total_requests - req0
            evs = p.evictions - ev0
            hand = getattr(p, "hand_steps", 0) - hs0
            rows.append({
                "cached_objects": n,
                "algorithm": p.name,
                "ops_per_request": round((p.ops - ops0) / reqs, 4),
                "ns_per_request_median": round(sorted(times)[1] / reqs * 1e9, 1),
                "evictions": evs,
                "hand_steps": hand,
                "hand_steps_per_eviction": round(hand / evs, 4) if evs else 0.0,
                "hits_in_window": p.object_hits - hits0,
                "amortized_bound_holds": hand <= (p.object_hits - hits0) + n,
                "heap_size": len(getattr(p, "heap", [])),
                "comparisons_per_pop": round(p.heap.pop_comparisons / p.heap.pops, 3)
                if hasattr(p, "heap") and p.heap.pops else "",
                "log2_n": round(math.log2(n), 3),
            })
            r = rows[-1]
            print(f"n={n:>7,}  {p.name:<18} ops/req={r['ops_per_request']:7.3f}  "
                  f"ns/req={r['ns_per_request_median']:8.1f}  hand/evict={r['hand_steps_per_eviction']:.3f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
