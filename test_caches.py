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
    load_wiki_cdn_trace,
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
        cache = SizeAwareSieveCache(capacity_bytes=1000, size_threshold_ratio=0.10, track_deferred_keys=True)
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

    def test_running_median_stays_active_at_large_capacity(self):
        # Proposal Section 2 scenario: 1 GB cache with 15 KB small files and 15 MB PDFs.
        # Under fixed T = 0.05 * C = 51.2 MB, 15 MB PDFs were never gated.
        # Under the O(1) running-median threshold, T tracks ~4 * 15 KB = 60 KB,
        # so 15 MB one-hit PDFs are reliably blocked even in a 1 GB cache.
        cap = 1024 * 1024 * 1024  # 1 GB
        c = SizeAwareSieveCache(capacity_bytes=cap, size_threshold_ratio=0.05, size_multiplier=4.0)
        for i in range(200):
            c.access(f"api_{i % 50}", 15 * 1024)
        for i in range(10):
            c.access(f"lecture_pdf_{i}", 15 * 1024 * 1024)
        self.assertEqual(c.ghost_bypasses, 10)
        self.assertNotIn("lecture_pdf_0", c.map)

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

    def test_tiered_survival_three_levels(self):
        # With T = 100 and large_protect_hits = 3:
        #   size <= 100 -> need 1;  100 < size < 400 -> need 2;  size >= 400 -> need 3.
        c = SizeAwareSieveCache(500, size_threshold_ratio=0.20, size_multiplier=None, large_protect_hits=3)
        self.assertEqual(c.need_hits(80), 1)
        self.assertEqual(c.need_hits(200), 2)
        self.assertEqual(c.need_hits(400), 3)
        # Admit huge (400B) via ghost, hit it twice (visited = 2 < 3), then trigger eviction
        c.access("H", 400)
        c.access("H", 400)
        c.access("H", 400)
        c.access("H", 400)
        self.assertEqual(c.map["H"].visited, 2)
        c.access("s1", 80)
        c.access("s1", 80)  # small, visited = 1 == need(80)
        c.access("s2", 80)  # forces eviction: H has 2 < 3 -> evicted; s1 survives
        self.assertNotIn("H", c.map)
        self.assertIn("s1", c.map)

    def test_bounded_default_metadata(self):
        # By default, unbounded diagnostic sets are disabled; O(1) counters remain accurate.
        c = SizeAwareSieveCache(1000, size_threshold_ratio=0.10)
        for i in range(100):
            c.access(f"small_{i % 5}", 50)
        for i in range(50):
            c.access(f"big_{i}", 500)
        self.assertEqual(len(c._deferred_keys), 0)
        self.assertEqual(len(c._deferred_returned), 0)
        self.assertEqual(c.ghost_bypasses, 50)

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

    def test_adaptive_recovers_from_hot_large_phase(self):
        # Regression test for the old latch-open bug: after hot large objects push
        # size_multiplier above 10x, a cold large phase must decay it back down.
        mixed_hot = []
        for i in range(600):
            mixed_hot.extend([(f"s{i % 20}", 50), (f"s{(i + 1) % 20}", 50), (f"H{i % 8}", 500)])
        mixed_cold = []
        for i in range(1200):
            mixed_cold.extend([(f"s{i % 20}", 50), (f"s{(i + 1) % 20}", 50), (f"C{i}", 500)])

        a = AdaptiveSizeAwareSieveCache(2000, initial_multiplier=4.0)
        a.run_trace(mixed_hot)
        after_hot = a.size_multiplier
        self.assertGreater(after_hot, 4.0)

        byp_before = a.ghost_bypasses
        a.run_trace(mixed_cold)
        self.assertLess(a.size_multiplier, after_hot)
        self.assertGreater(a.ghost_bypasses - byp_before, 200)

    def test_adaptive_does_not_double_count_ghost_ops(self):
        a = AdaptiveSizeAwareSieveCache(1000, initial_multiplier=4.0)
        for i in range(20):
            a.access(f"s{i % 5}", 20)
        ops_before = a.ops
        a.access("big_once", 500)  # 1 cache lookup + 1 ghost contains + 1 ghost add = 3 ops
        self.assertEqual(a.ops - ops_before, 3)


class TestGDS(unittest.TestCase):
    def test_heap_stays_bounded(self):
        rng = random.Random(1)
        trace = [(f"k{rng.randint(0, 300)}", 1) for _ in range(50000)]
        g = GreedyDualSizeCache(100)
        g.run_trace(trace)
        self.assertEqual(len(g.heap), len(g.in_cache))

    def test_indexed_heap_invariants_with_size_changes(self):
        rng = random.Random(9)
        trace = [(f"k{rng.randint(0, 50)}", rng.choice([10, 25, 60, 120])) for _ in range(4000)]
        for use_f in (False, True):
            g = GreedyDualSizeCache(500, use_frequency=use_f)
            g.run_trace(trace)
            self.assertEqual(len(g.heap), len(g.in_cache))
            self.assertEqual(len(g.heap.pos), len(g.in_cache))
            a = g.heap.a
            for i, item in enumerate(a):
                self.assertEqual(g.heap.pos[item[2]], i)
                l, r = 2 * i + 1, 2 * i + 2
                if l < len(a):
                    self.assertLessEqual(a[i], a[l])
                if r < len(a):
                    self.assertLessEqual(a[i], a[r])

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

    def test_wiki_cdn_trace_loader(self):
        trace = load_wiki_cdn_trace(max_requests=500)
        self.assertEqual(len(trace), 500)
        sizes = [s for _, s in trace]
        self.assertGreater(max(sizes), 100_000)  # real CDN trace has >100 KB objects
        self.assertGreater(min(sizes), 0)

    def test_belady_versioning_on_size_change(self):
        # Regression test: (a, 10) overwritten by (a, 20) must NOT remain cached for a later (a, 10).
        overwrite_trace = [("a", 10), ("a", 20), ("a", 10)]
        for cls in (BeladyMinCache, BeladySizeCache):
            c = cls(100)
            st = c.run_trace(overwrite_trace)
            self.assertEqual(st.object_hits, 0, cls.__name__)
            self.assertLessEqual(c.used_bytes, 10, cls.__name__)

        same_version_trace = [("a", 10), ("a", 10), ("a", 20), ("a", 20)]
        for cls in (BeladyMinCache, BeladySizeCache):
            st = cls(100).run_trace(same_version_trace)
            self.assertEqual(st.object_hits, 2, cls.__name__)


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
