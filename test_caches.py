import random
import unittest

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache, AdaptiveSizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.belady_min import BeladyMinCache, BeladySizeCache, offline_bound
from src.policies import make_online_policies
from src.workloads import (
    generate_adversarial_twice,
    generate_cdn_mixed_workload,
    generate_lognormal_web_workload,
)


def all_online(cap):
    return make_online_policies(cap, threshold_ratio=0.1)


class TestInvariants(unittest.TestCase):
    def test_capacity_never_exceeded(self):
        rng = random.Random(42)
        trace = [(f"obj_{rng.randint(1, 40)}", rng.choice([5, 10, 50, 200])) for _ in range(500)]
        cap = 300
        for cache in all_online(cap):
            for k, s in trace:  # check the invariant after EVERY request, not only at the end
                cache.access(k, s)
                self.assertLessEqual(cache.used_bytes, cap, cache.name)
            self.assertEqual(cache.object_hits + cache.object_misses, len(trace))
        for off in (BeladyMinCache(cap), BeladySizeCache(cap)):
            st = off.run_trace(trace)
            self.assertLessEqual(off.used_bytes, cap)
            self.assertEqual(st.object_hits + st.object_misses, len(trace))

    def test_used_bytes_matches_contents(self):
        trace = generate_cdn_mixed_workload(num_requests=3000, seed=3)
        for cache in all_online(5 * 1024 * 1024):
            cache.run_trace(trace)
            contents = cache.in_cache.values() if hasattr(cache, "in_cache") else [n.size for n in cache.map.values()]
            self.assertEqual(sum(contents), cache.used_bytes, cache.name)

    def test_oversized_object_rejected(self):
        for cache in all_online(100):
            self.assertFalse(cache.access("huge", 150))
            self.assertEqual(cache.used_bytes, 0)

    def test_size_change_is_new_version(self):
        for cache in all_online(1000):
            cache.access("a", 10)
            self.assertTrue(cache.access("a", 10))
            self.assertFalse(cache.access("a", 20), cache.name)  # new version -> miss
            self.assertLessEqual(cache.used_bytes, 20)


class TestSieve(unittest.TestCase):
    def test_hand_example(self):
        # Unit sizes, capacity 3. A B C, hit A, then D must evict B:
        # hand starts at tail A (visited) -> clear, move to B (unvisited) -> evict B.
        c = SieveCache(3)
        for k in "ABCA":
            c.access(k, 1)
        c.access("D", 1)
        self.assertEqual(set(c.map), {"A", "C", "D"})
        self.assertEqual(c.map["A"].visited, 0)

    def test_amortized_hand_bound(self):
        # Every hand step clears a bit that a hit set, so hand_steps <= hits.
        rng = random.Random(5)
        trace = [(f"k{int(rng.paretovariate(1.2))}", 1) for _ in range(20000)]
        c = SieveCache(50)
        c.run_trace(trace)
        self.assertLessEqual(c.hand_steps, c.object_hits)


class TestSizeAwareSieve(unittest.TestCase):
    def test_blocks_large_one_hit_wonders(self):
        cache = SizeAwareSieveCache(capacity_bytes=1000, size_threshold_ratio=0.10)
        for i in range(10):
            cache.access(f"small_{i}", 80)
        for i in range(5):
            cache.access(f"large_once_{i}", 500)
        hits = sum(cache.access(f"small_{i}", 80) for i in range(10))
        self.assertEqual(hits, 10)
        self.assertEqual(cache.ghost_bypasses, 5)
        self.assertEqual(cache.deferred_never_returned, 5)
        cache.access("large_once_0", 500)
        self.assertEqual(cache.ghost_admissions, 1)
        self.assertTrue(cache.access("large_once_0", 500))

    def test_ghost_readd_regression(self):
        # Old bug: a removed key left a stale copy in the deque; popping that copy later
        # dropped the live, re-added key from the ghost set.
        g = SizeAwareSieveCache(1000, 0.1, ghost_max_entries=3)
        g._ghost_add("A")
        g._ghost_remove("A")
        g._ghost_add("B")
        g._ghost_add("A")
        g._ghost_add("C")
        self.assertIn("A", g.ghost)
        self.assertEqual(len(g.ghost), 3)
        g._ghost_add("D")  # evicts the oldest live key, B
        self.assertNotIn("B", g.ghost)
        self.assertIn("A", g.ghost)

    def test_large_needs_two_hits_to_survive(self):
        c = SizeAwareSieveCache(100, size_threshold_ratio=0.35, large_protect_hits=2)  # T = 35
        c.access("L", 40)
        c.access("L", 40)          # admitted through the ghost
        c.access("L", 40)          # one hit: count = 1 (< 2)
        c.access("s1", 30)
        c.access("s1", 30)         # small, visited
        c.access("s2", 35)         # small (= T), needs space: hand starts at tail L, count 1 < 2 -> evict L
        self.assertNotIn("L", c.map)
        self.assertIn("s1", c.map)

    def test_adversary_costs_two_misses(self):
        cap = 4 * 1024 * 1024
        t = generate_adversarial_twice(cap, rounds=200)
        sa = SizeAwareSieveCache(cap, 0.05).run_trace(t).object_misses
        sv = SieveCache(cap).run_trace(t).object_misses
        self.assertGreater(sa / sv, 1.8)

    def test_adaptive_multiplier_stays_in_bounds(self):
        a = AdaptiveSizeAwareSieveCache(10 * 1024 * 1024, initial_multiplier=4.0)
        a.run_trace(generate_cdn_mixed_workload(num_requests=10000))
        self.assertTrue(a.min_multiplier <= a.size_multiplier <= a.max_multiplier)


class TestGDS(unittest.TestCase):
    def test_heap_stays_bounded(self):
        rng = random.Random(1)
        trace = [(f"k{rng.randint(0, 300)}", 1) for _ in range(50000)]
        g = GreedyDualSizeCache(100)
        g.run_trace(trace)
        self.assertLessEqual(len(g.heap), 2 * len(g.in_cache) + 65)

    def test_prefers_evicting_large(self):
        g = GreedyDualSizeCache(100)
        g.access("big", 60)
        g.access("small", 20)
        g.access("new", 30)  # must evict: big has the lowest 1/size
        self.assertNotIn("big", g.in_cache)
        self.assertIn("small", g.in_cache)


class TestOffline(unittest.TestCase):
    def test_min_is_optimal_for_equal_sizes(self):
        # Belady's MIN (with bypass) is optimal when all sizes are equal, so no online
        # policy may ever beat it. Checked on many random traces.
        for seed in range(15):
            rng = random.Random(seed)
            n_obj = rng.randint(5, 40)
            trace = [(f"o{rng.randint(0, n_obj)}", 1) for _ in range(800)]
            cap = rng.randint(2, 12)
            opt = BeladyMinCache(cap).run_trace(trace).object_misses
            for p in all_online(cap):
                self.assertLessEqual(opt, p.run_trace(trace).object_misses, (seed, p.name))

    def test_bound_below_online_variable_sizes(self):
        for seed in (1, 2, 3):
            trace = generate_lognormal_web_workload(num_requests=4000, seed=seed)
            cap = 2 * 1024 * 1024
            b = offline_bound(trace, cap)
            for p in all_online(cap):
                self.assertLessEqual(b["object_miss_ratio"], p.run_trace(trace).object_miss_ratio + 1e-12)


def run_smoke_benchmark():
    rng = random.Random(7)
    trace = []
    large_id = 0
    for step in range(4000):
        if step % 20 == 0:
            trace.append((f"pdf_{large_id}", 200_000))
            large_id += 1
        elif step % 150 == 0:
            trace.append((f"hot_video_{rng.randint(1, 3)}", 200_000))
        else:
            trace.append((f"api_{rng.randint(1, 90)}", 10_000))

    cap = 1_000_000
    print(f"\n{'Algorithm':<20} | {'OMR':>8} | {'BMR':>8} | {'Evictions':>10} | {'Ops/req':>8}")
    print("-" * 66)
    for c in make_online_policies(cap, 0.05) + [BeladyMinCache(cap), BeladySizeCache(cap)]:
        s = c.run_trace(trace)
        print(f"{s.name:<20} | {s.object_miss_ratio:>7.2%} | {s.byte_miss_ratio:>7.2%} "
              f"| {s.evictions:>10} | {s.ops_per_request:>8.2f}")


if __name__ == "__main__":
    run_smoke_benchmark()
    unittest.main()
