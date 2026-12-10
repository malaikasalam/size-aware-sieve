"""
Export a minimalist, self-contained offline HTML visual demo (`demo.html`).

Zero Python install and zero internet required — double-click `demo.html` in any
browser. Runs the real Python cache implementations in `src/` for the animated
walkthrough and embeds verified benchmark CSVs from `benchmarks/`.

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
    "  update running median; T = min(a * med, b * C)",
    "  if x in cache:",
    "    x.hits = min(x.hits + 1, need(x))",
    "    return HIT",
    "  if size > T and x not in ghost:",
    "    ghost.add(x); return MISS",
    "  if size > T: ghost.remove(x)",
    "  while used + size > C:",
    "    while hand.hits >= need(hand):",
    "      hand.hits = 0; hand = hand.prev",
    "    evict(hand); hand = hand.prev",
    "  insert(x at head); return MISS",
]

LINES_FOR = {
    "start": [],
    "hit": [2, 3, 4],
    "deferred": [5, 6],
    "admit_small": [12],
    "admit_small_evict": [8, 9, 10, 11, 12],
    "admit_verified": [7, 12],
    "admit_verified_evict": [7, 8, 9, 10, 11, 12],
}

WORKLOAD_NOTES = {
    "CDN Mixed (Small Hot + Large One-Hits)":
        "Simulates a web portal: 95% small popular files (5–20 KB), 4% giant one-time downloads (0.5–2 MB), 1% popular big files.",
    "Zipfian Variable-Size":
        "Classic 80/20 popularity skew with a mix of small (4–32 KB) and large (256 KB–2 MB) objects.",
    "Sequential Scan Bursts":
        "Popular small traffic interrupted periodically by sudden 400-file bursts of large one-time scan/crawler downloads.",
    "Lognormal Web Sizes":
        "Realistic continuous heavy-tailed web file sizes from 256 B up to 8 MB, with popularity independent of size.",
    "Phase Shift (Large Objects Turn Hot)":
        "First half: large files are one-time downloads. Second half: a small set of large files suddenly becomes popular.",
    "Twitter cluster52 (real)":
        "100,000 real production cache requests from Twitter (tiny 12 B–4.5 KB key-value objects).",
    "Wikipedia 2019 CDN (real)":
        "100,000 real production requests from Wikimedia's 2019 Upload CDN (9.5 KB median up to 27.3 MB media files, 91% one-hit wonders).",
}


def build_walkthrough_frames() -> List[Dict[str, Any]]:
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
            hand_idx = len(items) - 1
        return {
            "items": items,
            "used": cache.used_bytes,
            "hits": cache.object_hits,
            "evictions": cache.evictions,
            "hand_idx": hand_idx,
        }

    frames = [{
        "step": 0,
        "headline": "Empty caches — 100 KB capacity, 30 KB threshold",
        "summary": "Press Play or Next to watch how Size-Aware SIEVE blocks large one-time files from wiping out small files.",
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
            status = "Hit (protected)" if v >= nd else f"Hit ({v}/{nd} — needs 1 more)"
            lines = LINES_FOR["hit"]
        elif sa.ghost_bypasses > pb:
            status = "Deferred to ghost list"
            lines = LINES_FOR["deferred"]
        elif sa.ghost_admissions > pa:
            status = "Verified via ghost & admitted" + (" (evicted)" if evicted else "")
            lines = LINES_FOR["admit_verified_evict" if evicted else "admit_verified"]
        else:
            status = "Admitted" + (" (evicted)" if evicted else "")
            lines = LINES_FOR["admit_small_evict" if evicted else "admit_small"]

        frames.append({
            "step": step,
            "headline": f"{key} ({size} KB) — {status}",
            "summary": f"Plain SIEVE: {'Hit' if sv_hit else 'Miss'} · LRU: {'Hit' if lru_hit else 'Miss'}",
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
        "workload_notes": WORKLOAD_NOTES,
        "summary": _read_csv("results_summary.csv"),
        "complexity": _read_csv("complexity.csv"),
        "comp_emp": _read_csv("competitive_empirical.csv"),
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Size-Aware SIEVE</title>
<style>
  :root {{
    --bg: #fafaf8;
    --surface: #ffffff;
    --subtle: #f4f4f0;
    --border: #e5e5e0;
    --ink: #18181b;
    --muted: #71717a;
    --accent: #0d9488;
    --mono: "DejaVu Sans Mono", "Liberation Mono", "Fira Code", Consolas, "Courier New", monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 28px 24px 64px; }}

  /* Minimal editorial top bar */
  .topbar {{
    display: flex; align-items: baseline; justify-content: space-between;
    flex-wrap: wrap; gap: 16px;
    padding-bottom: 18px; margin-bottom: 28px;
    border-bottom: 1px solid var(--border);
  }}
  .brand h1 {{ margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.02em; }}
  .brand span {{ font-size: 13px; color: var(--muted); }}
  nav {{ display: flex; gap: 4px; background: var(--subtle); padding: 3px; border-radius: 8px; }}
  nav button {{
    border: none; background: transparent; color: var(--muted);
    padding: 6px 14px; border-radius: 6px; cursor: pointer;
    font-family: var(--sans); font-size: 13px; font-weight: 500;
  }}
  nav button.active {{
    background: var(--surface); color: var(--ink);
    box-shadow: 0 1px 2px rgba(0,0,0,0.06);
  }}

  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  .surface {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 20px;
  }}

  /* Walkthrough controls */
  .bar {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    margin-bottom: 18px;
  }}
  .btn {{
    display: inline-flex; align-items: center; gap: 6px;
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    padding: 6px 12px; border-radius: 6px; cursor: pointer;
    font-family: var(--sans); font-size: 13px; font-weight: 500;
  }}
  .btn:hover {{ background: var(--subtle); }}
  .btn.primary {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .btn.primary:hover {{ opacity: 0.88; }}
  .btn svg {{ width: 13px; height: 13px; fill: currentColor; }}
  input[type=range] {{ flex: 1; min-width: 140px; accent-color: var(--ink); cursor: pointer; }}
  .step-count {{ font-family: var(--mono); font-size: 12px; color: var(--muted); min-width: 58px; text-align: right; }}

  .status-line {{ margin-bottom: 20px; }}
  .status-line .head {{ font-size: 15px; font-weight: 600; color: var(--ink); }}
  .status-line .sub {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}

  .split {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 28px; align-items: start; }}
  .split-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  @media (max-width: 820px) {{ .split, .split-eq {{ grid-template-columns: 1fr; }} }}

  .row-block {{ margin-bottom: 16px; }}
  .row-head {{
    display: flex; justify-content: space-between; align-items: baseline;
    font-size: 13px; margin-bottom: 6px;
  }}
  .row-head b {{ font-weight: 600; }}
  .row-head span {{ font-family: var(--mono); font-size: 12px; color: var(--muted); }}
  .track {{
    position: relative; height: 46px; background: var(--subtle);
    border: 1px solid var(--border); border-radius: 6px; display: flex;
  }}
  .slot {{
    height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center;
    font-size: 11px; font-weight: 600; border-right: 1.5px solid #fff;
    position: relative; overflow: hidden; white-space: nowrap; padding: 0 4px;
    transition: width 0.22s ease;
  }}
  .slot small {{ font-family: var(--mono); font-size: 10px; font-weight: 400; opacity: 0.9; }}
  .slot.small {{ background: #3b82f6; color: #fff; }}
  .slot.large {{ background: #eab308; color: #18181b; }}
  .slot.partial {{ background: #ea580c; color: #fff; }}
  .slot.protected {{ background: #15803d; color: #fff; }}
  .hand {{
    position: absolute; top: -16px; left: 50%; transform: translateX(-50%);
    font-size: 11px; color: var(--ink); line-height: 1;
  }}

  .ghost-row {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding-top: 12px; margin-top: 4px; border-top: 1px solid var(--border);
    font-size: 12px; color: var(--muted);
  }}
  .pill {{
    font-family: var(--mono); font-size: 11.5px; color: var(--ink);
    background: var(--subtle); border: 1px solid var(--border);
    padding: 2px 8px; border-radius: 99px;
  }}

  .code-title {{ font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }}
  pre.code {{
    margin: 0; padding: 12px 14px; background: var(--subtle);
    border: 1px solid var(--border); border-radius: 8px;
    font-family: var(--mono); font-size: 12px; line-height: 1.65; overflow-x: auto;
  }}
  .cl {{ display: block; padding: 0 6px; border-left: 2px solid transparent; color: #a1a1aa; }}
  .cl.on {{ color: var(--ink); border-left-color: var(--accent); background: rgba(13,148,136,0.08); }}

  .legend {{
    display: flex; gap: 16px; flex-wrap: wrap;
    margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--border);
    font-size: 12px; color: var(--muted);
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; vertical-align: 0; }}

  /* Benchmarks */
  .controls-row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 10px; }}
  select {{
    font-family: var(--sans); font-size: 13px; color: var(--ink);
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; cursor: pointer;
  }}
  .cap-pills {{ display: flex; gap: 4px; flex-wrap: wrap; }}
  .cap-pills button {{
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
    padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; font-family: var(--mono);
  }}
  .cap-pills button.active {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .wl-desc {{ font-size: 13px; color: var(--muted); margin: 0 0 18px; }}

  .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 22px; }}
  @media (max-width: 640px) {{ .stats {{ grid-template-columns: 1fr; }} }}
  .stat {{ padding: 12px 14px; background: var(--subtle); border-radius: 8px; }}
  .stat .k {{ font-size: 12px; color: var(--muted); }}
  .stat .v {{ font-size: 20px; font-weight: 650; margin-top: 2px; font-family: var(--mono); }}
  .stat .d {{ font-size: 12px; color: var(--accent); margin-top: 2px; }}

  .chart-title {{ font-size: 13px; font-weight: 600; margin-bottom: 8px; }}
  .chart-sub {{ font-size: 12px; color: var(--muted); font-weight: 400; margin-left: 6px; }}
  svg.chart {{ width: 100%; height: auto; display: block; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ font-size: 12px; font-weight: 600; color: var(--muted); }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); }}
  tr.hl td {{ background: rgba(13,148,136,0.06); font-weight: 600; }}
  .heat {{ text-align: center; font-family: var(--mono); font-size: 12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1>Size-Aware SIEVE</h1>
      <span>O(1) amortized cache eviction for variable-size workloads</span>
    </div>
    <nav>
      <button class="active" onclick="showTab('anim', this)">Walkthrough</button>
      <button onclick="showTab('bench', this)">Benchmarks</button>
      <button onclick="showTab('complex', this)">Complexity</button>
    </nav>
  </div>

  <!-- TAB 1: WALKTHROUGH -->
  <section id="tab-anim" class="panel active">
    <div class="surface">
      <div class="bar">
        <button class="btn primary" id="playBtn" onclick="togglePlay()">
          <svg viewBox="0 0 16 16"><path d="M4 3l9 5-9 5V3z"/></svg><span id="playTxt">Play</span>
        </button>
        <button class="btn" onclick="stepBy(-1)">Prev</button>
        <button class="btn" onclick="stepBy(1)">Next</button>
        <button class="btn" onclick="goStep(0)">Reset</button>
        <input type="range" id="stepSlider" min="0" max="16" value="0" oninput="goStep(+this.value)">
        <span class="step-count" id="stepLabel">0 / 16</span>
      </div>

      <div class="status-line">
        <div class="head" id="evHead"></div>
        <div class="sub" id="evSub"></div>
      </div>

      <div class="split">
        <div>
          <div class="row-block">
            <div class="row-head"><b>Size-Aware SIEVE</b><span id="saMeta"></span></div>
            <div class="track" id="saTrack"></div>
          </div>
          <div class="row-block">
            <div class="row-head"><b>Plain SIEVE</b><span id="svMeta"></span></div>
            <div class="track" id="svTrack"></div>
          </div>
          <div class="row-block">
            <div class="row-head"><b>LRU</b><span id="lruMeta"></span></div>
            <div class="track" id="lruTrack"></div>
          </div>
          <div class="ghost-row">
            <span>Ghost list:</span>
            <span id="ghostBox"></span>
          </div>
        </div>

        <div>
          <div class="code-title">Pseudocode</div>
          <pre class="code" id="pseudoBox"></pre>
        </div>
      </div>

      <div class="legend">
        <span><span class="dot" style="background:#3b82f6"></span>Small (0/1)</span>
        <span><span class="dot" style="background:#eab308"></span>Large (0 hits)</span>
        <span><span class="dot" style="background:#ea580c"></span>Large (1/2 hits)</span>
        <span><span class="dot" style="background:#15803d"></span>Protected</span>
        <span><b>&#9660;</b> Eviction hand</span>
      </div>
    </div>
  </section>

  <!-- TAB 2: BENCHMARKS -->
  <section id="tab-bench" class="panel">
    <div class="surface">
      <div class="controls-row">
        <select id="wlSelect" onchange="renderBench()"></select>
        <div class="cap-pills" id="capPills"></div>
      </div>
      <p class="wl-desc" id="wlDesc"></p>

      <div class="stats" id="benchStats"></div>

      <div class="split-eq">
        <div>
          <div class="chart-title">Object Miss Ratio <span class="chart-sub">lower is better</span></div>
          <div id="omrSvg"></div>
        </div>
        <div>
          <div class="chart-title">Byte Miss Ratio <span class="chart-sub">lower is better</span></div>
          <div id="bmrSvg"></div>
        </div>
      </div>
      <div class="legend" id="benchLegend"></div>
    </div>

    <div class="surface">
      <div class="chart-title" id="tblTitle" style="margin-bottom:12px;"></div>
      <div style="overflow-x:auto;"><table id="benchTable"></table></div>
    </div>
  </section>

  <!-- TAB 3: COMPLEXITY -->
  <section id="tab-complex" class="panel">
    <div class="surface">
      <div class="split-eq">
        <div>
          <div class="chart-title">Operations per Request <span class="chart-sub">O(1) flat vs O(log n)</span></div>
          <div id="cxOpsSvg"></div>
        </div>
        <div>
          <div class="chart-title">GDS Heap Comparisons / Pop <span class="chart-sub">tracks 2 log&#8322; n</span></div>
          <div id="cxHeapSvg"></div>
        </div>
      </div>
      <div class="legend" id="cxLegend"></div>
    </div>

    <div class="surface">
      <div class="chart-title" style="margin-bottom:12px;">Competitive Ratio vs Offline Bound <span class="chart-sub">1.00 = matches bound, lower is better</span></div>
      <div style="overflow-x:auto;"><table id="empTable"></table></div>
    </div>
  </section>
</div>

<script>
const DATA = {data_json};
let curStep = 0;
let timer = null;
let selectedCap = 0.05;

function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}

function renderTrack(elId, metaId, st, kind) {{
  document.getElementById(metaId).textContent = `${{st.used}}/100 KB · ${{st.hits}} hits`;
  const el = document.getElementById(elId);
  el.innerHTML = '';
  st.items.forEach((it, idx) => {{
    const div = document.createElement('div');
    div.className = 'slot ' + it.state;
    div.style.width = it.size + '%';
    const sub = kind === 'sa' ? `${{it.size}}K · ${{it.visited}}/${{it.need}}` :
                kind === 'sv' ? `${{it.size}}K · ${{it.visited}}` : `${{it.size}}K`;
    div.innerHTML = `<span>${{it.key}}</span><small>${{sub}}</small>`;
    if (kind !== 'lru' && st.hand_idx === idx) {{
      const h = document.createElement('div');
      h.className = 'hand';
      h.innerHTML = '&#9660;';
      div.appendChild(h);
    }}
    el.appendChild(div);
  }});
}}

function goStep(s) {{
  curStep = Math.max(0, Math.min(DATA.frames.length - 1, s));
  document.getElementById('stepSlider').value = curStep;
  document.getElementById('stepLabel').textContent = `${{curStep}} / ${{DATA.frames.length - 1}}`;
  const f = DATA.frames[curStep];
  document.getElementById('evHead').textContent = f.headline;
  document.getElementById('evSub').textContent = f.summary;
  renderTrack('saTrack', 'saMeta', f.sa, 'sa');
  renderTrack('svTrack', 'svMeta', f.sv, 'sv');
  renderTrack('lruTrack', 'lruMeta', f.lru, 'lru');
  document.getElementById('ghostBox').innerHTML = f.ghost.length
    ? f.ghost.map(k => `<span class="pill">${{k}}</span>`).join('')
    : '<span>empty</span>';
  const on = new Set(f.lines);
  document.getElementById('pseudoBox').innerHTML = DATA.pseudo
    .map((ln, i) => `<span class="cl ${{on.has(i) ? 'on' : ''}}">${{ln.replace(/</g,'&lt;')}}</span>`)
    .join('');
}}

function stepBy(d) {{ stopPlay(); goStep(curStep + d); }}
function stopPlay() {{
  if (timer) {{ clearInterval(timer); timer = null; }}
  document.getElementById('playTxt').textContent = 'Play';
}}
function togglePlay() {{
  if (timer) {{ stopPlay(); return; }}
  if (curStep >= DATA.frames.length - 1) goStep(0);
  document.getElementById('playTxt').textContent = 'Pause';
  timer = setInterval(() => {{
    if (curStep >= DATA.frames.length - 1) {{ stopPlay(); return; }}
    goStep(curStep + 1);
  }}, 1100);
}}

function makeLineSvg(seriesList, xTicks, xLabel, xFmt, yFmt, boundSeries) {{
  const W = 480, H = 250, pL = 46, pR = 14, pT = 12, pB = 36;
  const xs = xTicks.map(v => Math.log10(v));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMax = 0;
  seriesList.forEach(s => s.pts.forEach(p => {{ if (p.y > yMax) yMax = p.y; }}));
  if (boundSeries) boundSeries.forEach(p => {{ if (p.y > yMax) yMax = p.y; }});
  yMax = yMax > 0 ? yMax * 1.12 : 1;
  const sx = v => pL + ((Math.log10(v) - xMin) / (xMax - xMin || 1)) * (W - pL - pR);
  const sy = v => pT + (1 - v / yMax) * (H - pT - pB);
  let out = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  for (let i = 0; i <= 4; i++) {{
    const yv = (yMax * i) / 4, py = sy(yv);
    out += `<line x1="${{pL}}" y1="${{py}}" x2="${{W - pR}}" y2="${{py}}" stroke="#ecece7" stroke-width="1"/>`;
    out += `<text x="${{pL - 8}}" y="${{py + 3.5}}" text-anchor="end" font-size="10.5" fill="#71717a" font-family="DejaVu Sans Mono, monospace">${{yFmt(yv)}}</text>`;
  }}
  xTicks.forEach(xv => {{
    const px = sx(xv);
    out += `<text x="${{px}}" y="${{H - pB + 16}}" text-anchor="middle" font-size="10.5" fill="#71717a" font-family="DejaVu Sans Mono, monospace">${{xFmt(xv)}}</text>`;
  }});
  if (boundSeries && boundSeries.length) {{
    const pts = boundSeries.map(p => `${{sx(p.x)}},${{sy(p.y)}}`).join(' ');
    const poly = `${{sx(boundSeries[0].x)}},${{H - pB}} ${{pts}} ${{sx(boundSeries[boundSeries.length-1].x)}},${{H - pB}}`;
    out += `<polygon points="${{poly}}" fill="#e5e5e0" opacity="0.5"/>`;
    out += `<polyline points="${{pts}}" fill="none" stroke="#71717a" stroke-width="1.4" stroke-dasharray="4,3"/>`;
  }}
  seriesList.forEach(s => {{
    const pts = s.pts.map(p => `${{sx(p.x)}},${{sy(p.y)}}`).join(' ');
    const lw = s.name === 'Size-Aware SIEVE' ? 2.5 : 1.6;
    const dash = s.dash ? `stroke-dasharray="${{s.dash}}"` : '';
    out += `<polyline points="${{pts}}" fill="none" stroke="${{s.color}}" stroke-width="${{lw}}" ${{dash}}/>`;
    s.pts.forEach(p => {{
      out += `<circle cx="${{sx(p.x)}}" cy="${{sy(p.y)}}" r="3.3" fill="${{s.color}}" stroke="#fff" stroke-width="1"><title>${{s.name}}: ${{xFmt(p.x)}} → ${{yFmt(p.y)}}</title></circle>`;
    }});
  }});
  out += `<text x="${{W/2}}" y="${{H - 3}}" text-anchor="middle" font-size="10.5" fill="#71717a">${{xLabel}}</text></svg>`;
  return out;
}}

function initBench() {{
  const wls = [...new Set(DATA.summary.map(r => r.workload))];
  document.getElementById('wlSelect').innerHTML = wls.map(w => `<option value="${{w}}">${{w}}</option>`).join('');
  renderBench();
}}

function setCap(f) {{ selectedCap = f; renderBench(); }}

function renderBench() {{
  const wl = document.getElementById('wlSelect').value;
  document.getElementById('wlDesc').textContent = DATA.workload_notes[wl] || '';
  const rows = DATA.summary.filter(r => r.workload === wl);
  const fracs = [...new Set(rows.map(r => r.capacity_fraction))].sort((a,b) => a - b);
  if (!fracs.includes(selectedCap)) selectedCap = fracs.includes(0.05) ? 0.05 : fracs[0];

  document.getElementById('capPills').innerHTML = fracs.map(f =>
    `<button class="${{f === selectedCap ? 'active' : ''}}" onclick="setCap(${{f}})">${{(f*100).toFixed(f < 0.01 ? 1 : 0)}}%</button>`
  ).join('');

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

  document.getElementById('omrSvg').innerHTML = makeLineSvg(omrSeries, fracs, 'Cache size (% of footprint)', v => (v*100)+'%', v => v.toFixed(0)+'%', omrBound);
  document.getElementById('bmrSvg').innerHTML = makeLineSvg(bmrSeries, fracs, 'Cache size (% of footprint)', v => (v*100)+'%', v => v.toFixed(0)+'%', bmrBound);
  document.getElementById('benchLegend').innerHTML =
    DATA.online_order.map(a => `<span><span class="dot" style="background:${{DATA.colors[a]}}"></span>${{a}}</span>`).join('') +
    `<span><span class="dot" style="background:#a1a1aa"></span>Offline bound</span>`;

  const slice = rows.filter(r => r.capacity_fraction === selectedCap);
  const byAlgo = Object.fromEntries(slice.map(r => [r.algorithm, r]));
  const sa = byAlgo['Size-Aware SIEVE'], sv = byAlgo['SIEVE'];
  if (sa && sv) {{
    const dOmr = ((sa.omr_mean - sv.omr_mean)*100).toFixed(2);
    const dBmr = ((sa.bmr_mean - sv.bmr_mean)*100).toFixed(2);
    document.getElementById('benchStats').innerHTML = `
      <div class="stat"><div class="k">SA-SIEVE Object Miss</div><div class="v">${{(sa.omr_mean*100).toFixed(1)}}%</div><div class="d">${{dOmr > 0 ? '+' : ''}}${{dOmr}} pp vs SIEVE</div></div>
      <div class="stat"><div class="k">SA-SIEVE Byte Miss</div><div class="v">${{(sa.bmr_mean*100).toFixed(1)}}%</div><div class="d">${{dBmr > 0 ? '+' : ''}}${{dBmr}} pp vs SIEVE</div></div>
      <div class="stat"><div class="k">Ratio to Offline Bound</div><div class="v">${{sa.competitive_ratio_obj.toFixed(2)}}x</div><div class="d">Bound = ${{(sa.bound_omr*100).toFixed(1)}}% OMR</div></div>`;
  }}

  const pctLabel = (selectedCap*100).toFixed(selectedCap < 0.01 ? 1 : 0);
  document.getElementById('tblTitle').textContent = `Comparison at ${{pctLabel}}% cache capacity`;
  let html = '<tr><th>Algorithm</th><th>Time</th><th class="num">Object Miss</th><th class="num">Byte Miss</th><th class="num">Ratio</th><th class="num">Ops/Req</th></tr>';
  DATA.online_order.forEach(a => {{
    const r = byAlgo[a]; if (!r) return;
    html += `<tr class="${{a === 'Size-Aware SIEVE' ? 'hl' : ''}}"><td><span class="dot" style="background:${{DATA.colors[a]}}"></span>${{a}}</td><td>${{DATA.complexity_labels[a]||''}}</td><td class="num">${{(r.omr_mean*100).toFixed(2)}}%</td><td class="num">${{(r.bmr_mean*100).toFixed(2)}}%</td><td class="num">${{r.competitive_ratio_obj.toFixed(2)}}x</td><td class="num">${{r.ops_per_request.toFixed(2)}}</td></tr>`;
  }});
  document.getElementById('benchTable').innerHTML = html;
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
  document.getElementById('cxOpsSvg').innerHTML = makeLineSvg(opsSeries, ticks, 'Cache size n (objects)', v => (v>=1000?(v/1000)+'k':v), v => v.toFixed(0));

  const gds = DATA.complexity.filter(r => r.algorithm === 'GreedyDual-Size' && r.comparisons_per_pop !== null).sort((u,v) => u[xKey] - v[xKey]);
  const heapSeries = [
    {{ name: 'GDS measured', color: DATA.colors['GreedyDual-Size'], pts: gds.map(r => ({{x: r[xKey], y: r.comparisons_per_pop}})) }},
    {{ name: '2 log2(n) theory', color: '#71717a', dash: '4,3', pts: gds.map(r => ({{x: r[xKey], y: 2 * r.log2_n}})) }},
  ];
  document.getElementById('cxHeapSvg').innerHTML = makeLineSvg(heapSeries, ticks, 'Cache size n (objects)', v => (v>=1000?(v/1000)+'k':v), v => v.toFixed(0));
  document.getElementById('cxLegend').innerHTML = algos.map(a => `<span><span class="dot" style="background:${{DATA.colors[a]}}"></span>${{a}}</span>`).join('');

  const wls = [...new Set(DATA.comp_emp.map(r => r.workload))];
  const map = {{}};
  DATA.comp_emp.forEach(r => {{ map[r.workload + '|' + r.algorithm] = r.mean_ratio; }});
  const vals = DATA.comp_emp.map(r => r.mean_ratio);
  const mn = Math.min(...vals), mx = Math.max(...vals);
  let html = '<tr><th>Workload</th>' + DATA.online_order.map(a => `<th style="text-align:center">${{a}}</th>`).join('') + '</tr>';
  wls.forEach(w => {{
    html += `<tr><td>${{w}}</td>`;
    DATA.online_order.forEach(a => {{
      const v = map[w + '|' + a];
      if (v === undefined) {{ html += '<td>-</td>'; return; }}
      const t = (v - mn) / (mx - mn || 1);
      const bg = `rgba(24, 24, 27, ${{(0.03 + 0.22 * t).toFixed(2)}})`;
      html += `<td class="heat" style="background:${{bg}}">${{v.toFixed(2)}}x</td>`;
    }});
    html += '</tr>';
  }});
  document.getElementById('empTable').innerHTML = html;
}}

goStep(0);
initBench();
renderComplexity();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Exported minimalist offline demo to {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    return OUT_HTML


if __name__ == "__main__":
    export_html()
