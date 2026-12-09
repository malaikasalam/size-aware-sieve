"""
Empirical check of the time-complexity claims, using counted elementary operations.

Wall-clock time in Python is noisy (interpreter, GC, CPU caches), so the primary
measure is `ops`: hash lookups, list pointer updates, ghost-list ops, SIEVE hand
steps, and actual binary-heap key comparisons (counted inside CountingHeap in
src/gds.py — never assumed).

Workload: variable-size Zipf stream (90% small objects of size 1, 5% medium-large
objects of size 8, 5% very large objects of size 20) so Size-Aware SIEVE genuinely
exercises its O(1) running-median tracker, ghost admission gate, multi-eviction
loops, and 2-bit tiered survival (need = 1, 2, 3) at every cache scale n.

Steady-state warm-up: every policy is first filled with an initial pass of distinct
objects plus random warm-up accesses until it is actively evicting, so every data
point n measures true full-cache steady state with identical post-warmup length.

Expected scaling as cache size n grows (1k to 64k objects):
  LRU, SIEVE, Size-Aware SIEVE : flat O(1) amortized per request
  GreedyDual-Size              : grows linearly with log2(n)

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

SIZES_N = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000]
MEASURE_REQS = 60_000
OUT = Path("benchmarks/complexity.csv")


def variable_size_zipf_trace(n_cache: int, seed: int = 1):
    """
    Generate (warmup_trace, measure_trace) on a variable-size Zipf universe.
    Warmup deterministically fills the cache with distinct objects first, followed
    by Zipf traffic so every policy begins the measurement window 100% full.
    """
    rng = random.Random(seed)
    universe = 4 * n_cache
    cdf = _zipf_cdf(universe, 0.8)
    sizes = []
    for _ in range(universe):
        r = rng.random()
        if r < 0.90:
            sizes.append(1)
        elif r < 0.95:
            sizes.append(8)
        else:
            sizes.append(20)

    # Deterministic fill pass guarantees every policy reaches full capacity before measuring.
    fill = [(f"k{i}", sizes[i]) for i in range(min(universe, int(n_cache * 2.2)))]
    warm_zipf = []
    for _ in range(max(10_000, n_cache)):
        idx = _sample_zipf(cdf, rng)
        warm_zipf.append((f"k{idx}", sizes[idx]))
    measure = []
    for _ in range(MEASURE_REQS):
        idx = _sample_zipf(cdf, rng)
        measure.append((f"k{idx}", sizes[idx]))
    return fill + warm_zipf, measure


def main() -> None:
    rows = []
    for n in SIZES_N:
        warm_trace, measure_trace = variable_size_zipf_trace(n)
        cap = int(n * 1.6)
        for make in (
            lambda: LRUCache(cap),
            lambda: SieveCache(cap),
            lambda: SizeAwareSieveCache(cap, size_threshold_ratio=0.05, size_multiplier=4.0),
            lambda: GreedyDualSizeCache(cap),
        ):
            times = []
            for _rep in range(3):
                p = make()
                for k, s in warm_trace:
                    p.access(k, s)
                ops0, req0, ev0 = p.ops, p.total_requests, p.evictions
                hits0 = p.object_hits
                hs0 = getattr(p, "hand_steps", 0)
                gb0 = getattr(p, "ghost_bypasses", 0)
                ga0 = getattr(p, "ghost_admissions", 0)
                if hasattr(p, "heap"):
                    pop_cmp0 = p.heap.pop_comparisons
                    pops0 = p.heap.pops
                t = time.perf_counter()
                for k, s in measure_trace:
                    p.access(k, s)
                times.append(time.perf_counter() - t)

            reqs = p.total_requests - req0
            evs = p.evictions - ev0
            hand = getattr(p, "hand_steps", 0) - hs0
            hits_w = p.object_hits - hits0
            cmp_per_pop = ""
            if hasattr(p, "heap"):
                dpops = p.heap.pops - pops0
                dcmp = p.heap.pop_comparisons - pop_cmp0
                if dpops:
                    cmp_per_pop = round(dcmp / dpops, 3)

            n_live = len(p)
            rows.append({
                "target_n": n,
                "cached_objects": n_live,
                "algorithm": p.name,
                "ops_per_request": round((p.ops - ops0) / reqs, 4),
                "ns_per_request_median": round(sorted(times)[1] / reqs * 1e9, 1),
                "evictions": evs,
                "hand_steps": hand,
                "hand_steps_per_eviction": round(hand / evs, 4) if evs else 0.0,
                "hits_in_window": hits_w,
                "ghost_bypasses": getattr(p, "ghost_bypasses", 0) - gb0,
                "ghost_admissions": getattr(p, "ghost_admissions", 0) - ga0,
                "amortized_bound_holds": hand <= hits_w + n_live,
                "heap_size": len(getattr(p, "heap", [])),
                "comparisons_per_pop": cmp_per_pop,
                "log2_n": round(math.log2(max(1, n_live)), 3),
            })
            r = rows[-1]
            print(
                f"target={n:>6,} live={n_live:>6,}  {p.name:<18} ops/req={r['ops_per_request']:7.3f}  "
                f"ns/req={r['ns_per_request_median']:8.1f}  cmp/pop={str(r['comparisons_per_pop']):>6}  "
                f"byp={r['ghost_bypasses']:>5}"
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
