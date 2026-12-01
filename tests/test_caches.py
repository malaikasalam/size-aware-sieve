import random
import unittest
from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache, AdaptiveSizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.belady_min import BeladyMinCache


class TestCachePolicies(unittest.TestCase):
    def test_capacity_never_exceeded(self):
        rng = random.Random(42)
        trace = [(f"obj_{rng.randint(1, 40)}", rng.choice([5, 10, 50, 200])) for _ in range(500)]
        cap = 300
        for cache in [
            LRUCache(cap),
            SieveCache(cap),
            SizeAwareSieveCache(cap, size_threshold_ratio=0.1),
            AdaptiveSizeAwareSieveCache(cap, initial_ratio=0.1),
            GreedyDualSizeCache(cap),
            BeladyMinCache(cap),
        ]:
            stats = cache.run_trace(trace)
            self.assertLessEqual(cache.used_bytes, cap)
            self.assertEqual(stats.object_hits + stats.object_misses, len(trace))

    def test_oversized_object_rejected(self):
        for cache in [
            LRUCache(100),
            SieveCache(100),
            SizeAwareSieveCache(100),
            AdaptiveSizeAwareSieveCache(100),
            GreedyDualSizeCache(100),
        ]:
            self.assertFalse(cache.access("huge", 150))
            self.assertEqual(cache.used_bytes, 0)

    def test_size_aware_sieve_blocks_large_one_hit_wonders(self):
        cache = SizeAwareSieveCache(capacity_bytes=1000, size_threshold_ratio=0.10)
        for i in range(10):
            cache.access(f"small_{i}", 80)
        for i in range(5):
            cache.access(f"large_once_{i}", 500)
        hits = sum(cache.access(f"small_{i}", 80) for i in range(10))
        self.assertEqual(hits, 10)
        self.assertEqual(cache.ghost_bypasses, 5)
        cache.access("large_once_0", 500)
        self.assertEqual(cache.ghost_admissions, 1)
        self.assertTrue(cache.access("large_once_0", 500))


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
    caches = [
        LRUCache(cap),
        SieveCache(cap),
        SizeAwareSieveCache(cap, size_threshold_ratio=0.05),
        AdaptiveSizeAwareSieveCache(cap, initial_ratio=0.05),
        GreedyDualSizeCache(cap),
        BeladyMinCache(cap),
    ]
    print(f"\n{'Algorithm':<20} | {'OMR':>8} | {'BMR':>8} | {'Evictions':>10} | {'Time (ms)':>10}")
    print("-" * 68)
    for c in caches:
        s = c.run_trace(trace)
        print(
            f"{s.name:<20} | {s.object_miss_ratio:>7.2%} | {s.byte_miss_ratio:>7.2%} "
            f"| {s.evictions:>10} | {s.elapsed_sec * 1000:>9.2f}"
        )


if __name__ == "__main__":
    run_smoke_benchmark()
    unittest.main()