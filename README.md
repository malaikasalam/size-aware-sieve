# Size-Aware SIEVE: Cache Eviction for Modern Web Workloads

CS-332 Design and Analysis of Algorithms, Group 3.

Size-Aware SIEVE extends SIEVE (USENIX NSDI 2024) with three strictly **O(1) amortized** mechanisms:

1. **Distribution-aware threshold (O(1) running median).** Tracks the workload's typical object size in log2-bytes using a single streaming float (robust to outliers and scan bursts). An object is classified as large when `size > T = min(α × median, β × C)` (default `α = 4`, `β = 0.05`). Unlike a fixed percentage of `C` alone, this stays active on 5–20% caches, on 1 GB CDN caches with 15 MB PDFs, and on byte-sized KV caches like Twitter `cluster52`.
2. **Bounded FIFO ghost admission gate.** A large object (`size > T`) is not admitted on its first miss; only its key enters a small `OrderedDict` ghost list (`O(1)` lookup/insert/evict). If it returns while remembered, it is admitted.
3. **2-bit logarithmic size-tiered survival.** Small objects (`size <= T`) need 1 hit to survive a hand pass (plain SIEVE). Large objects need `min(3, 2 + floor(log2(size / T)) // 2)` hits (2 hits for moderately large objects, 3 hits for huge objects ≥ 4T), fitting in a 2-bit counter per object.

An **Adaptive SA-SIEVE** variant adjusts `α` from the ghost return rate and includes a total-miss anti-latch decay so the gate can never stay permanently open after a temporary burst of hot large objects.

## Quick Visual Demo (Zero Install)

- **Offline standalone demo:** double-click [`demo.html`](demo.html) in any browser (works with zero Python setup and no internet; includes the animated step-by-step cache + synchronized pseudocode, interactive 6-workload benchmark explorer, complexity scaling, and competitive heatmap).
- **Full interactive Streamlit app (live sliders + custom CSV upload):**
  ```bash
  pip install -r requirements.txt
  streamlit run app/simulator_app.py
  ```
  (Can also be deployed in 1 click on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing to `app/simulator_app.py`.)

## Layout

```
src/
  base_cache.py         common stats, size-change versioning rule, operation counter
  lru.py, sieve.py      O(1) / O(1)-amortized baselines
  size_aware_sieve.py   Size-Aware SIEVE (running median + ghost gate + tiered survival) & Adaptive SA-SIEVE
  gds.py                GreedyDual-Size and GDSF (indexed comparison-counting binary min-heap)
  belady_min.py         offline references: Belady MIN and Belady-Size (bypass + key versioning)
  policies.py           single registry of policies, colours and markers for every script
  workloads.py          5 synthetic generators, adversarial trace, real-trace loaders
data/
  twitter_cluster52_100k.csv   first 100k requests of Twitter KV production trace (12 B–4.5 KB)
  wiki_cdn_100k.csv            first 100k requests of Wikimedia 2019 Upload CDN trace (42 B–27.3 MB)
app/simulator_app.py    Streamlit interactive visual simulator
export_demo.py          generates standalone offline demo.html
demo.html               zero-install interactive browser demo
run_experiments.py      main evaluation (5 seeds, capacity as % of footprint, offline bound)
sensitivity_analysis.py multiplier sweep (α), ghost size sweep, metadata overhead
complexity_analysis.py  variable-size operation counts vs cache size (O(1) vs O(log n))
competitive_analysis.py lower-bound sequence, gate adversary, empirical ratios
plot_results.py         all report figures -> benchmarks/plots/
test_caches.py          22 unit and regression tests
```

## Reproduce Everything

```bash
pip install -r requirements.txt
python -m unittest test_caches          # 22 unit & regression tests
python run_experiments.py               # main 6-workload evaluation
python sensitivity_analysis.py          # multiplier α sweep, ghost sweep, metadata
python complexity_analysis.py           # variable-size O(1) vs O(log n) scaling
python competitive_analysis.py          # lower bound, gate adversary, empirical ratios
python plot_results.py                  # publication PNGs -> benchmarks/plots/
python export_demo.py                   # standalone offline demo -> demo.html
```

All scripts run from the repository root and write to `benchmarks/`.

## Data Sources

- `data/twitter_cluster52_100k.csv` is taken from the sample traces in libCacheSim (https://github.com/1a1a11a/libCacheSim, Apache-2.0). Original trace: Yang, Yue and Rashmi, *"A Large Scale Analysis of Hundreds of In-Memory Cache Clusters at Twitter"*, OSDI 2020.
- `data/wiki_cdn_100k.csv` is extracted from the first 100,000 requests of `wiki_2019u.oracleGeneral.zst` (Wikimedia 2019 Upload CDN production trace, hosted at Carnegie Mellon University PDL / libCacheSim cache datasets).
