# Size-Aware SIEVE: Cache Eviction for Modern Web Workloads

CS-332 Design and Analysis of Algorithms, Group 3.

Size-Aware SIEVE extends SIEVE (NSDI 2024) with two O(1) amortized changes:

1. **Admission gate.** An object larger than `T = ratio × C` is not cached on its first miss. Only its key goes into a small FIFO ghost list. If it comes back while still remembered, it is admitted.
2. **Size-aware survival.** A small object survives the eviction hand after one reuse, as in SIEVE. A large object needs two reuses.

## Layout

```
src/
  base_cache.py         common stats, size-change rule, operation counter
  lru.py, sieve.py      baselines
  size_aware_sieve.py   Size-Aware SIEVE and Adaptive SA-SIEVE
  gds.py                GreedyDual-Size and GDSF (comparison-counting binary heap)
  belady_min.py         offline references: Belady MIN and Belady-Size, both with bypass
  policies.py           one registry of policies, colours and markers for every script
  workloads.py          5 synthetic generators, adversarial trace, real-trace loaders
data/
  twitter_cluster52_100k.csv   first 100k requests of a Twitter production trace
app/simulator_app.py    Streamlit visual simulator
run_experiments.py      main evaluation (5 seeds, capacity as % of footprint, offline bound)
sensitivity_analysis.py threshold sweep, ghost size sweep, metadata overhead
complexity_analysis.py  operation counts versus cache size (O(1) vs O(log n))
competitive_analysis.py lower-bound sequence, gate adversary, empirical ratios
plot_results.py         all report figures -> benchmarks/plots/
test_caches.py          15 unit and property tests
```

## Run

```bash
pip install -r requirements.txt
python -m unittest test_caches          # 15 tests
python run_experiments.py               # about 1 to 6 minutes
python sensitivity_analysis.py
python complexity_analysis.py           # about 5 minutes (n up to 128k)
python competitive_analysis.py          # after run_experiments.py
python plot_results.py
streamlit run app/simulator_app.py
```

All scripts run from the project root and write to `benchmarks/`.

## What changed from the first version

| Area | Before | Now |
| --- | --- | --- |
| Offline reference | Plain MIN called "optimal"; GreedyDual-Size beat it | Best of MIN and Belady-Size, both with bypass, reported as a bound (exact OPT is NP-hard with variable sizes) |
| Ghost list | deque + set; a re-added key could be silently dropped | OrderedDict, O(1), regression test |
| Eviction | Size-unaware (admission only) | Large objects need 2 hits to survive the hand |
| GreedyDual-Size | Heap grew without limit; float-equality stale check | Exact lazy deletion by sequence number, compaction keeps heap at most 2n + 64; GDSF added |
| Size change on hit | Ignored | Treated as a new version (miss) |
| Capacity | Fixed MB | Percentage of each trace's footprint |
| Seeds | 1 | 5 for synthetic workloads, with std bands |
| Real data | Loader never used | Twitter cluster52 trace included and evaluated |
| Speed evidence | Single-run Python wall time | Counted operations; heap comparisons measured, not assumed |
| Adaptive variant | Identical to static on every workload | Wider range; documented that it trades OMR for BMR |

## Data source

`data/twitter_cluster52_100k.csv` is taken from the sample traces in libCacheSim (https://github.com/1a1a11a/libCacheSim, Apache-2.0). The original trace is from Yang, Yue and Rashmi, "A Large Scale Analysis of Hundreds of In-Memory Cache Clusters at Twitter", OSDI 2020.
