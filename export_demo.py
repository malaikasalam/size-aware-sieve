"""
Export a self-contained, zero-install interactive HTML visual demo (`demo.html`).

Why: When submitting a project without a live presentation, an instructor may not
install packages or start a local Streamlit server. `demo.html` works by double-
clicking in any browser with zero Python setup and zero internet access, while
running the real Python policies from `src/` to generate the animated walkthrough
and embedding the verified CSV results from `benchmarks/`.

Usage:
    python export_demo.py
"""
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.policies import ONLINE_ORDER, STYLES, COMPLEXITY

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmarks"
OUT_HTML = ROOT / "demo.html"

PSEUDO = [
    "ACCESS(x, size):",
    "  update O(1) running median; T ← min(α·med, β·C)",
    "  if x in cache:                         ▸ HIT",
    "      x.count ← min(x.count + 1, need(x))",
    "      return HIT",
    "  if size > T and x ∉ ghost:             ▸ GATE",
    "      ghost.add(x); return MISS (deferred)",
    "  if size > T: ghost.remove(x)           ▸ verified",
    "  while used + size > C:                 ▸ EVICT",
    "      o ← hand; while o.count ≥ need(o):",
    "          o.count ← 0; o ← o.prev",
    "      remove o; hand ← o.prev",
    "  insert x at head; return MISS",
]

LINES_FOR = {
    "start": [],
    "hit": [0, 1, 2, 3, 4],
    "deferred": [0, 1, 2, 5, 6],
    "admit_small": [0, 1, 2, 5, 12],
    "admit_small_evict": [0, 1, 2, 5, 8, 9, 10, 11, 12],
    "admit_verified": [0, 1, 2, 5, 7, 12],
    "admit_verified_evict": [0, 1, 2, 5, 7, 8, 9, 10, 11, 12],
}


def build_walkthrough_frames() -> List[Dict[str, Any]]:
    """Run the real cache policies on a 16-step CDN trace and capture every state."""
    trace = [
        ("css_main", 20), ("api_user", 20), ("js_app", 20), ("img_logo", 20),
        ("css_main", 20), ("pdf_once_1", 60), ("pdf_once_2", 60), ("api_user", 20),
        ("js_app", 20), ("video_hot", 50), ("video_hot", 50), ("video_hot", 50),
        ("video_hot", 50), ("css_main", 20), ("pdf_once_3", 70), ("api_user", 20),
    ]
    cap, threshold = 100, 30
    sa = SizeAwareSieveCache(
        capacity_bytes=cap,
        size_threshold_ratio=0.30,
        size_multiplier=None,
        large_protect_hits=3,
        ghost_max_entries=6,
    )
    sv = SieveCache(capacity_bytes=cap)
    lru = LRUCache(capacity_bytes=cap)

    def serialize_cache(cache, kind: str) -> Dict[str, Any]:
        items = []
        hand_idx = None
        curr = cache.head
        idx = 0
        while curr is not None:
            visited = getattr(curr, "visited", 0)
            need = cache.need_hits(curr.size) if kind == "sa" else 1
            large = curr.size > threshold
            if kind != "lru" and curr is cache.hand:
                hand_idx = idx
            if kind != "lru" and visited >= need:
                state = "protected"
            elif kind == "sa" and large and visited > 0:
                state = "partial"
            elif large:
                state = "large"
            else:
                state = "small"
            items.append({
                "key": curr.key,
                "size": curr.size,
                "visited": visited,
                "need": need,
                "state": state,
            })
            curr = curr.next
            idx += 1
        if kind != "lru" and hand_idx is None and items:
            hand_idx = len(items) - 1  # SIEVE hand wraps to tail when None
        return {
            "items": items,
            "used": cache.used_bytes,
            "hits": cache.object_hits,
            "misses": cache.object_misses,
            "evictions": cache.evictions,
            "hand_idx": hand_idx,
        }

    frames = [{
        "step": 0,
        "req": None,
        "title": "Step 0: Empty caches (Capacity C = 100 KB, Threshold T = 30 KB)",
        "detail": "Small objects (≤ 30 KB) enter immediately and need 1 hit to survive. Large objects (> 30 KB) must pass the ghost gate first and need 2+ hits to survive.",
        "lines": LINES_FOR["start"],
        "ghost": [],
        "sa": serialize_cache(sa, "sa"),
        "sv": serialize_cache(sv, "sv"),
        "lru": serialize_cache(lru, "lru"),
    }]

    for step, (key, size) in enumerate(trace, start=1):
        pb, pa, pe = sa.ghost_bypasses, sa.ghost_admissions, sa.evictions
        sa_hit = sa.access(key, size)
        sv_hit = sv.access(key, size)
        lru_hit = lru.access(key, size)
        evicted = sa.evictions > pe

        if sa_hit:
            nd = sa.need_hits(size)
            v = sa.map[key].visited
            action = f"HIT ({v}/{nd} hits)"
            detail = (
                f"{key} is now protected (will survive the next hand sweep)."
                if v >= nd
                else f"{key} is large and has {v}/{nd} hits — needs 1 more hit before it is protected."
            )
            lines = LINES_FOR["hit"]
        elif sa.ghost_bypasses > pb:
            action = "DEFERRED by ghost gate (> T)"
            detail = f"{key} ({size} KB > 30 KB) was never seen before: only its key enters the ghost list. Small cached files stay untouched!"
            lines = LINES_FOR["deferred"]
        elif sa.ghost_admissions > pa:
            action = "GHOST-VERIFIED admission" + (" + eviction" if evicted else "")
            detail = f"{key} returned while remembered in the ghost list, proving reuse — now admitted to RAM."
            lines = LINES_FOR["admit_verified_evict" if evicted else "admit_verified"]
        else:
            action = "ADMITTED (≤ T)" + (" + eviction" if evicted else "")
            detail = f"Small object {key} ({size} KB ≤ 30 KB) enters at head immediately."
            lines = LINES_FOR["admit_small_evict" if evicted else "admit_small"]

        frames.append({
            "step": step,
            "req": {"key": key, "size": size},
            "title": f"Step {step}: Request {key} ({size} KB) — SA-SIEVE: {action}",
            "detail": f"{detail} (Plain SIEVE: {'HIT' if sv_hit else 'MISS'} · LRU: {'HIT' if lru_hit else 'MISS'})",
            "lines": lines,
            "ghost": list(sa.ghost.keys()),
            "sa": serialize_cache(sa, "sa"),
            "sv": serialize_cache(sv, "sv"),
            "lru": serialize_cache(lru, "lru"),
        })
    return frames


def _read_csv(name: str) -> List[Dict[str, Any]]:
    path = BENCH / name
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if v == "":
                    parsed[k] = None
                else:
                    try:
                        fv = float(v)
                        parsed[k] = int(fv) if fv.is_integer() and "." not in v else fv
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
    return rows


def export_html() -> Path:
    payload = {
        "pseudo": PSEUDO,
        "frames": build_walkthrough_frames(),
        "online_order": ONLINE_ORDER,
        "colors": {k: v["color"] for k, v in STYLES.items()},
        "complexity_labels": COMPLEXITY,
        "summary": _read_csv("results_summary.csv"),
        "complexity": _read_csv("complexity.csv"),
        "comp_lb": _read_csv("competitive_lower_bound.csv"),
        "comp_adv": _read_csv("competitive_adversarial.csv"),
        "comp_emp": _read_csv("competitive_empirical.csv"),
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Size-Aware SIEVE — Interactive Visual Demo (CS-332 DAA)</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
    --text: #191919; --muted: #64748b; --accent: #00b894; --blue: #257de0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: #0f172a; color: #f8fafc; padding: 18px 28px;
    border-bottom: 3px solid var(--accent);
  }}
  header h1 {{ margin: 0 0 4px; font-size: 1.35rem; font-weight: 700; }}
  header p {{ margin: 0; font-size: 0.88rem; color: #cbd5e1; }}
  .container {{ max-width: 1260px; margin: 0 auto; padding: 18px 22px 40px; }}
  .tabs {{ display: flex; gap: 8px; border-bottom: 1px solid var(--border); margin-bottom: 18px; flex-wrap: wrap; }}
  .tab-btn {{
    border: none; background: transparent; padding: 10px 16px; cursor: pointer;
    font-size: 0.93rem; font-weight: 600; color: var(--muted); border-bottom: 3px solid transparent;
  }}
  .tab-btn.active {{ color: var(--text); border-bottom-color: var(--accent); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
  .grid-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 920px) {{ .grid-2, .grid-eq {{ grid-template-columns: 1fr; }} }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }}
  button.ctrl {{
    background: #0f172a; color: #fff; border: none; border-radius: 6px;
    padding: 7px 13px; cursor: pointer; font-size: 0.86rem; font-weight: 600;
  }}
  button.ctrl.sec {{ background: #e2e8f0; color: #0f172a; }}
  button.ctrl:hover {{ opacity: 0.9; }}
  select, input[type=range] {{ font-size: 0.9rem; }}
  select {{ padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px; background: #fff; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); margin: 6px 0 12px; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 5px; }}
  .cache-row {{ margin-bottom: 16px; }}
  .cache-header {{ display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; font-weight: 600; }}
  .cache-track {{
    position: relative; height: 52px; background: #f1f5f9; border: 1px solid #cbd5e1;
    border-radius: 6px; display: flex; overflow: visible;
  }}
  .slot {{
    height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center;
    font-size: 0.74rem; font-weight: 600; border-right: 2px solid #fff; position: relative;
    transition: width 0.25s ease; overflow: hidden; white-space: nowrap; padding: 0 3px;
  }}
  .slot.small {{ background: #257de0; color: #fff; }}
  .slot.large {{ background: #f2a600; color: #191919; }}
  .slot.partial {{ background: #e67e22; color: #fff; }}
  .slot.protected {{ background: #008a17; color: #fff; }}
  .hand-marker {{
    position: absolute; top: -18px; left: 50%; transform: translateX(-50%);
    font-size: 13px; color: #0f172a; font-weight: 900; pointer-events: none;
  }}
  .ghost-bar {{
    background: #fefce8; border: 1px dashed #eab308; border-radius: 6px;
    padding: 8px 12px; font-size: 0.84rem; margin-top: 8px;
  }}
  .pill {{
    display: inline-block; background: #fef08a; color: #713f12; border-radius: 99px;
    padding: 2px 9px; font-family: monospace; font-size: 0.8rem; margin: 0 4px;
  }}
  pre.pseudo {{
    margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem;
    line-height: 1.55; background: #f8fafc; border-radius: 8px; padding: 10px 12px; overflow-x: auto;
  }}
  .pline {{ display: block; padding: 1px 6px; border-radius: 4px; color: #94a3b8; }}
  .pline.on {{ background: #dbeafe; color: #0f172a; font-weight: 700; }}
  .event-banner {{
    background: #f0fdf4; border-left: 4px solid var(--accent); padding: 10px 14px;
    border-radius: 6px; margin-bottom: 14px;
  }}
  .event-banner .t {{ font-weight: 700; font-size: 0.96rem; }}
  .event-banner .d {{ font-size: 0.85rem; color: #334155; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; }}
  tr.hl {{ background: #ecfdf5; font-weight: 600; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }}
  @media (max-width: 720px) {{ .kpi-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 0.78rem; color: var(--muted); }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; margin-top: 2px; }}
  .kpi .sub {{ font-size: 0.76rem; color: #0f766e; margin-top: 2px; }}
  .heat-cell {{ text-align: center; font-weight: 700; border-radius: 4px; }}
  .note {{ font-size: 0.82rem; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>Size-Aware SIEVE — Interactive Visual Demo</h1>
  <p>CS-332 Design and Analysis of Algorithms (Group 3) · Standalone offline demo (no Python or server required)</p>
</header>
<div class="container">
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('anim', this)">1. Animated Algorithm</button>
    <button class="tab-btn" onclick="showTab('bench', this)">2. Benchmark Explorer (6 Workloads)</button>
    <button class="tab-btn" onclick="showTab('complex', this)">3. Complexity &amp; Competitive Analysis</button>
    <button class="tab-btn" onclick="showTab('guide', this)">4. How It Works</button>
  </div>

  <!-- TAB 1: ANIMATED WALKTHROUGH -->
  <div id="tab-anim" class="panel active">
    <div class="card">
      <div class="controls">
        <button class="ctrl" id="playBtn" onclick="togglePlay()">▶ Play</button>
        <button class="ctrl sec" onclick="stepBy(-1)">◀ Prev</button>
        <button class="ctrl sec" onclick="stepBy(1)">Next ▶</button>
        <button class="ctrl sec" onclick="goStep(0)">↺ Reset</button>
        <input type="range" id="stepSlider" min="0" max="16" value="0" style="flex:1; min-width:160px;" oninput="goStep(+this.value)">
        <span id="stepLabel" style="font-weight:700; font-size:0.88rem;">Step 0 / 16</span>
      </div>
      <div class="legend">
        <span><span class="swatch" style="background:#257de0"></span>Small (≤ T, 0/1 hits)</span>
        <span><span class="swatch" style="background:#f2a600"></span>Large (&gt; T, 0 hits)</span>
        <span><span class="swatch" style="background:#e67e22"></span>Large partially reused (1/2 hits, still evictable)</span>
        <span><span class="swatch" style="background:#008a17"></span>Protected (hits ≥ need, survives hand)</span>
        <span><b>▼</b> = SIEVE eviction hand</span>
      </div>
      <div class="event-banner">
        <div class="t" id="evTitle"></div>
        <div class="d" id="evDetail"></div>
      </div>
      <div class="grid-2">
        <div>
          <div class="cache-row">
            <div class="cache-header"><span>Size-Aware SIEVE (Ours)</span><span id="saMeta"></span></div>
            <div class="cache-track" id="saTrack"></div>
          </div>
          <div class="cache-row">
            <div class="cache-header"><span>Plain SIEVE (NSDI 2024)</span><span id="svMeta"></span></div>
            <div class="cache-track" id="svTrack"></div>
          </div>
          <div class="cache-row">
            <div class="cache-header"><span>LRU (Classic Baseline)</span><span id="lruMeta"></span></div>
            <div class="cache-track" id="lruTrack"></div>
          </div>
          <div class="ghost-bar">
            <b>SA-SIEVE Ghost List (keys only, zero payload RAM):</b> <span id="ghostBox"></span>
          </div>
        </div>
        <div>
          <div style="font-weight:700; font-size:0.88rem; margin-bottom:6px;">Size-Aware SIEVE Pseudocode (executed lines highlighted)</div>
          <pre class="pseudo" id="pseudoBox"></pre>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: BENCHMARK EXPLORER -->
  <div id="tab-bench" class="panel">
    <div class="card">
      <div class="controls">
        <label><b>Workload:</b> <select id="wlSelect" onchange="renderBench()"></select></label>
        <label><b>Table / Trade-off Capacity:</b> <select id="capSelect" onchange="renderBench()"></select></label>
      </div>
      <div class="kpi-row" id="benchKpis"></div>
      <div class="grid-eq">
        <div><div style="font-weight:700; margin-bottom:6px;">Object Miss Ratio (OMR) vs Cache Size (lower is better)</div><div id="omrSvg"></div></div>
        <div><div style="font-weight:700; margin-bottom:6px;">Byte Miss Ratio (BMR) vs Cache Size (lower is better)</div><div id="bmrSvg"></div></div>
      </div>
      <div class="legend" id="benchLegend" style="margin-top:10px;"></div>
    </div>
    <div class="card">
      <div style="font-weight:700; margin-bottom:8px;" id="tblTitle">Policy Comparison</div>
      <div style="overflow-x:auto;"><table id="benchTable"></table></div>
      <p class="note" style="margin-top:8px;">Offline bound = best of Belady MIN and Belady-Size (both with bypass). Synthetic workloads report mean ± std over 5 random seeds; Twitter cluster52 is a 100,000-request real production trace.</p>
    </div>
  </div>

  <!-- TAB 3: COMPLEXITY & COMPETITIVE -->
  <div id="tab-complex" class="panel">
    <div class="grid-eq">
      <div class="card">
        <div style="font-weight:700; margin-bottom:6px;">Counted Operations per Request vs Cache Size n (Variable-Size Zipf)</div>
        <div id="cxOpsSvg"></div>
        <p class="note">LRU, SIEVE, and Size-Aware SIEVE stay flat at O(1) amortized while Size-Aware SIEVE actively runs its median tracker, ghost gate, and tiered hand. GreedyDual-Size grows with log₂(n).</p>
      </div>
      <div class="card">
        <div style="font-weight:700; margin-bottom:6px;">GreedyDual-Size: Measured Heap Comparisons per Eviction Pop</div>
        <div id="cxHeapSvg"></div>
        <p class="note">Directly counted inside our indexed binary min-heap (src/gds.py), tracking the theoretical 2·log₂(n) sift-down cost.</p>
      </div>
    </div>
    <div class="card">
      <div style="font-weight:700; margin-bottom:8px;">Empirical Competitive Ratio (Object Misses ÷ Offline Bound · 1.00 = matches bound, lower is better)</div>
      <div style="overflow-x:auto;"><table id="empHeatTable"></table></div>
    </div>
  </div>

  <!-- TAB 4: GUIDE -->
  <div id="tab-guide" class="panel">
    <div class="card">
      <h3 style="margin-top:0;">How Size-Aware SIEVE Extends SIEVE in O(1) Amortized Time</h3>
      <ol>
        <li><b>O(1) Running-Median Size Threshold:</b> Instead of a fixed fraction of cache RAM (which disables itself when cache capacity grows), we track the workload’s median object size in log₂-bytes with a single floating-point update (±0.005 per request). An object is classified as large when <code>size &gt; min(4 × median, 5% × C)</code>. This adapts seamlessly from 54-byte Twitter KV caches to 1 GB CDN caches with 15 MB PDFs.</li>
        <li><b>Bounded FIFO Ghost Admission Gate:</b> First-time large misses do not enter RAM; only their key enters a small <code>OrderedDict</code> ghost list (O(1) lookup/insert/evict). One-hit wonders are filtered out without evicting hot small files.</li>
        <li><b>2-Bit Logarithmic Size-Tiered Survival:</b> Small objects need 1 hit to survive a hand pass (plain SIEVE). Large objects need <code>min(3, 2 + floor(log₂(size / T)) // 2)</code> hits (up to 3, fitting in a 2-bit counter). Because each hand step clears a counter incremented only by hits, the potential function Φ = Σ visited + |cache| proves strict O(1) amortized time per request.</li>
        <li><b>Anti-Latch Adaptive Variant:</b> Monitors large-object ghost return rate to relax the multiplier when large objects turn popular, and uses a total-miss decay safeguard so the gate can never permanently latch open.</li>
      </ol>
      <p class="note">To run the full interactive Python + Streamlit simulator (including custom CSV trace uploads and live parameter sliders): <code>pip install -r requirements.txt &amp;&amp; streamlit run app/simulator_app.py</code>.</p>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
let curStep = 0;
let timer = null;

function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}

function renderTrack(elId, metaId, state, kind) {{
  const el = document.getElementById(elId);
  const meta = document.getElementById(metaId);
  meta.textContent = `${{state.used}} / 100 KB used · ${{state.hits}} hits · ${{state.evictions}} evictions`;
  el.innerHTML = '';
  state.items.forEach((it, idx) => {{
    const div = document.createElement('div');
    div.className = 'slot ' + it.state;
    div.style.width = it.size + '%';
    const sub = kind === 'sa' ? `${{it.size}}K · ${{it.visited}}/${{it.need}}` :
                kind === 'sv' ? `${{it.size}}K · c=${{it.visited}}` : `${{it.size}}K`;
    div.innerHTML = `<span>${{it.key}}</span><span style="font-size:0.68rem;opacity:0.92;">${{sub}}</span>`;
    if (kind !== 'lru' && state.hand_idx === idx) {{
      const h = document.createElement('div');
      h.className = 'hand-marker';
      h.textContent = '▼';
      h.title = 'SIEVE eviction hand';
      div.appendChild(h);
    }}
    el.appendChild(div);
  }});
}}

function goStep(s) {{
  curStep = Math.max(0, Math.min(DATA.frames.length - 1, s));
  document.getElementById('stepSlider').value = curStep;
  document.getElementById('stepLabel').textContent = `Step ${{curStep}} / ${{DATA.frames.length - 1}}`;
  const f = DATA.frames[curStep];
  document.getElementById('evTitle').textContent = f.title;
  document.getElementById('evDetail').textContent = f.detail;
  renderTrack('saTrack', 'saMeta', f.sa, 'sa');
  renderTrack('svTrack', 'svMeta', f.sv, 'sv');
  renderTrack('lruTrack', 'lruMeta', f.lru, 'lru');
  const gb = document.getElementById('ghostBox');
  gb.innerHTML = f.ghost.length ? f.ghost.map(k => `<span class="pill">${{k}}</span>`).join('') : '<span style="color:#64748b">empty</span>';
  const pb = document.getElementById('pseudoBox');
  const active = new Set(f.lines);
  pb.innerHTML = DATA.pseudo.map((line, i) => `<span class="pline ${{active.has(i) ? 'on' : ''}}">${{line.replace(/</g,'&lt;')}}</span>`).join('');
}}

function stepBy(d) {{ stopPlay(); goStep(curStep + d); }}
function stopPlay() {{
  if (timer) {{ clearInterval(timer); timer = null; }}
  document.getElementById('playBtn').textContent = '▶ Play';
}}
function togglePlay() {{
  if (timer) {{ stopPlay(); return; }}
  if (curStep >= DATA.frames.length - 1) goStep(0);
  document.getElementById('playBtn').textContent = '⏸ Pause';
  timer = setInterval(() => {{
    if (curStep >= DATA.frames.length - 1) {{ stopPlay(); return; }}
    goStep(curStep + 1);
  }}, 1100);
}}

function makeLineSvg(seriesList, xTicks, yLabel, xFmt, yFmt, boundSeries) {{
  const W = 540, H = 290, padL = 52, padR = 16, padT = 16, padB = 40;
  const xs = xTicks.map(v => Math.log10(v));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMax = 0;
  seriesList.forEach(s => s.pts.forEach(p => {{ if (p.y > yMax) yMax = p.y; }}));
  if (boundSeries) boundSeries.forEach(p => {{ if (p.y > yMax) yMax = p.y; }});
  yMax = yMax > 0 ? yMax * 1.1 : 1;
  const sx = v => padL + ((Math.log10(v) - xMin) / (xMax - xMin || 1)) * (W - padL - padR);
  const sy = v => padT + (1 - v / yMax) * (H - padT - padB);
  let out = `<svg viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const yv = (yMax * i) / 4, py = sy(yv);
    out += `<line x1="${{padL}}" y1="${{py}}" x2="${{W - padR}}" y2="${{py}}" stroke="#e2e8f0" stroke-width="1"/>`;
    out += `<text x="${{padL - 8}}" y="${{py + 4}}" text-anchor="end" font-size="11" fill="#64748b">${{yFmt(yv)}}</text>`;
  }}
  xTicks.forEach(xv => {{
    const px = sx(xv);
    out += `<line x1="${{px}}" y1="${{padT}}" x2="${{px}}" y2="${{H - padB}}" stroke="#f1f5f9" stroke-width="1"/>`;
    out += `<text x="${{px}}" y="${{H - padB + 18}}" text-anchor="middle" font-size="11" fill="#64748b">${{xFmt(xv)}}</text>`;
  }});
  if (boundSeries && boundSeries.length) {{
    const pts = boundSeries.map(p => `${{sx(p.x)}},${{sy(p.y)}}`).join(' ');
    const poly = `${{sx(boundSeries[0].x)}},${{H - padB}} ${{pts}} ${{sx(boundSeries[boundSeries.length-1].x)}},${{H - padB}}`;
    out += `<polygon points="${{poly}}" fill="#e2e8f0" opacity="0.55"/>`;
    out += `<polyline points="${{pts}}" fill="none" stroke="#666666" stroke-width="1.8" stroke-dasharray="4,3"/>`;
  }}
  seriesList.forEach(s => {{
    const pts = s.pts.map(p => `${{sx(p.x)}},${{sy(p.y)}}`).join(' ');
    const lw = s.name === 'Size-Aware SIEVE' ? 2.8 : 1.9;
    const dash = s.dash ? `stroke-dasharray="${{s.dash}}"` : '';
    out += `<polyline points="${{pts}}" fill="none" stroke="${{s.color}}" stroke-width="${{lw}}" ${{dash}}/>`;
    s.pts.forEach(p => {{
      out += `<circle cx="${{sx(p.x)}}" cy="${{sy(p.y)}}" r="3.8" fill="${{s.color}}" stroke="#fff" stroke-width="1.2"><title>${{s.name}}: ${{xFmt(p.x)}} → ${{yFmt(p.y)}}</title></circle>`;
    }});
  }});
  out += `<text x="${{W/2}}" y="${{H - 4}}" text-anchor="middle" font-size="11" fill="#475569">${{yLabel}}</text></svg>`;
  return out;
}}

function initBench() {{
  const wls = [...new Set(DATA.summary.map(r => r.workload))];
  const sel = document.getElementById('wlSelect');
  sel.innerHTML = wls.map(w => `<option value="${{w}}">${{w}}</option>`).join('');
  renderBench();
}}

function renderBench() {{
  const wl = document.getElementById('wlSelect').value;
  const rows = DATA.summary.filter(r => r.workload === wl);
  const fracs = [...new Set(rows.map(r => r.capacity_fraction))].sort((a,b) => a - b);
  const capSel = document.getElementById('capSelect');
  const prevCap = capSel.value;
  capSel.innerHTML = fracs.map(f => `<option value="${{f}}">${{(f*100).toFixed(f < 0.01 ? 1 : 0)}}% of footprint</option>`).join('');
  capSel.value = fracs.includes(Number(prevCap)) ? prevCap : (fracs.includes(0.05) ? 0.05 : fracs[0]);
  const selFrac = Number(capSel.value);

  const omrSeries = [], bmrSeries = [];
  DATA.online_order.forEach(algo => {{
    const sub = rows.filter(r => r.algorithm === algo).sort((a,b) => a.capacity_fraction - b.capacity_fraction);
    if (!sub.length) return;
    omrSeries.push({{ name: algo, color: DATA.colors[algo] || '#555', pts: sub.map(r => ({{x: r.capacity_fraction, y: r.omr_mean * 100}})) }});
    bmrSeries.push({{ name: algo, color: DATA.colors[algo] || '#555', pts: sub.map(r => ({{x: r.capacity_fraction, y: r.bmr_mean * 100}})) }});
  }});
  const lruRows = rows.filter(r => r.algorithm === 'LRU').sort((a,b) => a.capacity_fraction - b.capacity_fraction);
  const omrBound = lruRows.map(r => ({{x: r.capacity_fraction, y: r.bound_omr * 100}}));
  const bmrBound = lruRows.map(r => ({{x: r.capacity_fraction, y: r.bound_bmr * 100}}));

  document.getElementById('omrSvg').innerHTML = makeLineSvg(omrSeries, fracs, 'Cache size (% of trace footprint, log scale)', v => (v*100)+'%', v => v.toFixed(0)+'%', omrBound);
  document.getElementById('bmrSvg').innerHTML = makeLineSvg(bmrSeries, fracs, 'Cache size (% of trace footprint, log scale)', v => (v*100)+'%', v => v.toFixed(0)+'%', bmrBound);
  document.getElementById('benchLegend').innerHTML =
    DATA.online_order.map(a => `<span><span class="swatch" style="background:${{DATA.colors[a]}}"></span>${{a}}</span>`).join('') +
    `<span><span class="swatch" style="background:#666666"></span>Offline bound (shaded = unreachable)</span>`;

  const slice = rows.filter(r => r.capacity_fraction === selFrac);
  const byAlgo = Object.fromEntries(slice.map(r => [r.algorithm, r]));
  const sa = byAlgo['Size-Aware SIEVE'], sv = byAlgo['SIEVE'], lru = byAlgo['LRU'];
  if (sa && sv && lru) {{
    const dOmr = ((sa.omr_mean - sv.omr_mean)*100).toFixed(2);
    const dLru = ((sa.omr_mean - lru.omr_mean)*100).toFixed(2);
    const dBmr = ((sa.bmr_mean - sv.bmr_mean)*100).toFixed(2);
    document.getElementById('benchKpis').innerHTML = `
      <div class="kpi"><div class="lbl">SA-SIEVE Object Miss</div><div class="val">${{(sa.omr_mean*100).toFixed(2)}}%</div><div class="sub">${{dOmr > 0 ? '+' : ''}}${{dOmr}} pp vs SIEVE</div></div>
      <div class="kpi"><div class="lbl">SA-SIEVE vs LRU (OMR)</div><div class="val">${{dLru > 0 ? '+' : ''}}${{dLru}} pp</div><div class="sub">LRU = ${{(lru.omr_mean*100).toFixed(2)}}%</div></div>
      <div class="kpi"><div class="lbl">SA-SIEVE Byte Miss</div><div class="val">${{(sa.bmr_mean*100).toFixed(2)}}%</div><div class="sub">${{dBmr > 0 ? '+' : ''}}${{dBmr}} pp vs SIEVE</div></div>
      <div class="kpi"><div class="lbl">Offline Bound (OMR)</div><div class="val">${{(sa.bound_omr*100).toFixed(2)}}%</div><div class="sub">Emp. ratio = ${{sa.competitive_ratio_obj.toFixed(2)}}×</div></div>`;
  }}

  document.getElementById('tblTitle').textContent = `${{wl}} at ${{(selFrac*100).toFixed(selFrac < 0.01 ? 1 : 0)}}% of Footprint`;
  const tbl = document.getElementById('benchTable');
  let html = '<tr><th>Algorithm</th><th>Time Complexity</th><th>Object Miss Ratio</th><th>Byte Miss Ratio</th><th>Competitive Ratio (vs Bound)</th><th>Ops / Request</th></tr>';
  DATA.online_order.forEach(a => {{
    const r = byAlgo[a]; if (!r) return;
    const hl = a === 'Size-Aware SIEVE' ? ' class="hl"' : '';
    html += `<tr${{hl}}><td><span class="swatch" style="background:${{DATA.colors[a]}}"></span>${{a}}</td><td>${{DATA.complexity_labels[a]||''}}</td><td>${{(r.omr_mean*100).toFixed(2)}}%</td><td>${{(r.bmr_mean*100).toFixed(2)}}%</td><td>${{r.competitive_ratio_obj.toFixed(2)}}×</td><td>${{r.ops_per_request.toFixed(2)}}</td></tr>`;
  }});
  tbl.innerHTML = html;
}}

function renderComplexity() {{
  if (!DATA.complexity.length) return;
  const algos = [...new Set(DATA.complexity.map(r => r.algorithm))];
  const xKey = DATA.complexity[0].target_n !== undefined ? 'target_n' : 'cached_objects';
  const ticks = [...new Set(DATA.complexity.map(r => r[xKey]))].sort((a,b) => a - b);
  const opsSeries = algos.map(a => ({{
    name: a, color: DATA.colors[a] || '#555',
    pts: DATA.complexity.filter(r => r.algorithm === a).sort((u,v) => u[xKey] - v[xKey]).map(r => ({{x: r[xKey], y: r.ops_per_request}}))
  }}));
  document.getElementById('cxOpsSvg').innerHTML = makeLineSvg(opsSeries, ticks, 'Target cache size n (objects, log scale)', v => (v>=1000?(v/1000)+'k':v), v => v.toFixed(0));

  const gds = DATA.complexity.filter(r => r.algorithm === 'GreedyDual-Size' && r.comparisons_per_pop !== null).sort((u,v) => u[xKey] - v[xKey]);
  const heapSeries = [
    {{ name: 'GDS measured cmp/pop', color: DATA.colors['GreedyDual-Size'], pts: gds.map(r => ({{x: r[xKey], y: r.comparisons_per_pop}})) }},
    {{ name: '2 · log₂(n) theory', color: '#64748b', dash: '4,3', pts: gds.map(r => ({{x: r[xKey], y: 2 * r.log2_n}})) }},
  ];
  document.getElementById('cxHeapSvg').innerHTML = makeLineSvg(heapSeries, ticks, 'Target cache size n (objects, log scale)', v => (v>=1000?(v/1000)+'k':v), v => v.toFixed(0));

  const wls = [...new Set(DATA.comp_emp.map(r => r.workload))];
  const map = {{}};
  DATA.comp_emp.forEach(r => {{ map[r.workload + '|' + r.algorithm] = r.mean_ratio; }});
  const vals = DATA.comp_emp.map(r => r.mean_ratio);
  const mn = Math.min(...vals), mx = Math.max(...vals);
  let html = '<tr><th>Workload</th>' + DATA.online_order.map(a => `<th style="text-align:center">${{a}}</th>`).join('') + '</tr>';
  wls.forEach(w => {{
    html += `<tr><td><b>${{w}}</b></td>`;
    DATA.online_order.forEach(a => {{
      const v = map[w + '|' + a];
      if (v === undefined) {{ html += '<td>-</td>'; return; }}
      const t = (v - mn) / (mx - mn || 1);
      const bg = `rgba(37, 125, 224, ${{(0.12 + 0.78 * t).toFixed(2)}})`;
      const fg = t > 0.48 ? '#ffffff' : '#0f172a';
      html += `<td class="heat-cell" style="background:${{bg}};color:${{fg}}">${{v.toFixed(2)}}×</td>`;
    }});
    html += '</tr>';
  }});
  document.getElementById('empHeatTable').innerHTML = html;
}}

goStep(0);
initBench();
renderComplexity();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Exported standalone offline demo to {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    return OUT_HTML


if __name__ == "__main__":
    export_html()
