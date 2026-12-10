"""
Build a print-ready two-column IEEE conference PDF (`report/Size_Aware_SIEVE_IEEE_Report.pdf`)
from the verified benchmark CSVs and plots, using Chrome headless print-to-PDF.

Uses Times New Roman, clickable mailto hyperlinks, zero em dashes, no automatic
hyphenation, and credits CS-332 / Dr. Qurat-ul-Ain cleanly in IEEE format.
"""
import base64
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
PLOTS = BENCH / "plots"
REPORT_DIR = Path(__file__).resolve().parent
OUT_HTML = REPORT_DIR / "size_aware_sieve_ieee.html"


def _img_b64(filename: str) -> str:
    data = (PLOTS / filename).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _load_summary():
    with (BENCH / "results_summary.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_emp():
    with (BENCH / "competitive_empirical.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_html() -> Path:
    summary = _load_summary()
    emp = _load_emp()

    def get_row(wl, frac, algo):
        for r in summary:
            if r["workload"] == wl and abs(float(r["capacity_fraction"]) - frac) < 1e-6 and r["algorithm"] == algo:
                return r
        return None

    def get_emp(wl, algo):
        for r in emp:
            if r["workload"] == wl and r["algorithm"] == algo:
                return float(r["mean_ratio"])
        return None

    # Build Table II (5% footprint comparison across key workloads)
    key_wls = [
        ("CDN Mixed (Small Hot + Large One-Hits)", "CDN Mixed"),
        ("Phase Shift (Large Objects Turn Hot)", "Phase Shift"),
        ("Sequential Scan Bursts", "Scan Bursts"),
        ("Twitter cluster52 (real)", "Twitter KV"),
        ("Wikipedia 2019 CDN (real)", "Wiki 2019 CDN"),
    ]
    t2_rows = []
    for wl_full, wl_short in key_wls:
        algos = ["LRU", "SIEVE", "Size-Aware SIEVE", "Adaptive SA-SIEVE", "GDSF"]
        for i, a in enumerate(algos):
            r = get_row(wl_full, 0.05, a)
            if not r:
                continue
            wl_cell = f'<td rowspan="{len(algos) + 1}"><b>{wl_short}</b></td>' if i == 0 else ""
            cls = ' class="hl"' if a in ("Size-Aware SIEVE", "Adaptive SA-SIEVE") else ""
            t2_rows.append(
                f"<tr{cls}>{wl_cell}<td>{a}</td>"
                f"<td class='num'>{float(r['omr_mean'])*100:.2f}</td>"
                f"<td class='num'>{float(r['bmr_mean'])*100:.2f}</td>"
                f"<td class='num'>{float(r['ops_per_request']):.2f}</td></tr>"
            )
        r0 = get_row(wl_full, 0.05, "LRU")
        t2_rows.append(
            f"<tr class='bound'><td>Offline Bound</td>"
            f"<td class='num'>{float(r0['bound_omr'])*100:.2f}</td>"
            f"<td class='num'>{float(r0['bound_bmr'])*100:.2f}</td>"
            f"<td class='num'>N/A</td></tr>"
        )

    # Build Table III (Wikipedia 2019 CDN full scaling)
    wiki_fracs = [0.005, 0.01, 0.02, 0.05, 0.10]
    t3_rows = []
    for a in ["LRU", "SIEVE", "Size-Aware SIEVE", "Adaptive SA-SIEVE", "GreedyDual-Size", "GDSF"]:
        cls = ' class="hl"' if a in ("Size-Aware SIEVE", "Adaptive SA-SIEVE") else ""
        cells = "".join(f"<td class='num'>{float(get_row('Wikipedia 2019 CDN (real)', f, a)['omr_mean'])*100:.2f}</td>" for f in wiki_fracs)
        t3_rows.append(f"<tr{cls}><td>{a}</td>{cells}</tr>")
    bcells = "".join(f"<td class='num'>{float(get_row('Wikipedia 2019 CDN (real)', f, 'LRU')['bound_omr'])*100:.2f}</td>" for f in wiki_fracs)
    t3_rows.append(f"<tr class='bound'><td>Offline Bound</td>{bcells}</tr>")

    # Build Table IV (Mean Empirical Competitive Ratio across all 7 workloads)
    all_wls = [
        ("CDN Mixed (Small Hot + Large One-Hits)", "CDN Mixed"),
        ("Zipfian Variable-Size", "Zipfian Variable Size"),
        ("Sequential Scan Bursts", "Scan Bursts"),
        ("Lognormal Web Sizes", "Lognormal Web"),
        ("Phase Shift (Large Objects Turn Hot)", "Phase Shift"),
        ("Twitter cluster52 (real)", "Twitter cluster52 (real)"),
        ("Wikipedia 2019 CDN (real)", "Wiki 2019 CDN (real)"),
    ]
    t4_algos = ["LRU", "SIEVE", "Size-Aware SIEVE", "Adaptive SA-SIEVE", "GreedyDual-Size", "GDSF"]
    t4_rows = []
    for wl_full, wl_short in all_wls:
        vals = [get_emp(wl_full, a) for a in t4_algos]
        best = min(v for v in vals if v is not None)
        cells = []
        for v in vals:
            s = f"{v:.2f}&times;" if v is not None else "N/A"
            if v is not None and abs(v - best) < 1e-6:
                s = f"<b>{s}</b>"
            cells.append(f"<td class='num'>{s}</td>")
        t4_rows.append(f"<tr><td>{wl_short}</td>{''.join(cells)}</tr>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Size-Aware Cache Eviction for Modern Web Workloads (IEEE Report)</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.58in 0.68in 0.58in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 9.5pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
    background: #fff;
  }}
  .course-bar {{
    text-align: center;
    font-size: 8.6pt;
    color: #333;
    letter-spacing: 0.02em;
    border-bottom: 0.8px solid #bbb;
    padding-bottom: 5px;
    margin-bottom: 10px;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 14px;
    padding-bottom: 6px;
  }}
  .title-block h1 {{
    font-size: 17.5pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 10px;
  }}
  .authors {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    font-size: 9.2pt;
    line-height: 1.32;
    margin-top: 6px;
  }}
  .authors .name {{ font-weight: 700; font-size: 10pt; }}
  .authors .affil {{ font-style: italic; color: #333; font-size: 8.8pt; }}
  .authors .email a {{
    font-family: "Times New Roman", Times, serif;
    font-size: 8.6pt;
    color: #0b57d0;
    text-decoration: underline;
  }}

  .two-col {{
    column-count: 2;
    column-gap: 0.25in;
    text-align: justify;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .span-all {{
    column-span: all;
    margin: 10px 0 12px;
  }}
  .abstract {{
    font-size: 8.9pt;
    line-height: 1.31;
    margin-bottom: 8px;
  }}
  .abstract b {{ font-style: italic; }}
  .keywords {{
    font-size: 8.7pt;
    margin-bottom: 10px;
  }}
  .keywords b {{ font-style: italic; }}

  h2 {{
    font-size: 10pt;
    font-weight: 700;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.03em;
    margin: 12px 0 6px;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.5pt;
    font-weight: 700;
    font-style: italic;
    margin: 8px 0 4px;
    break-after: avoid;
  }}
  p {{ margin: 0 0 6px; text-indent: 1.1em; }}
  p.noindent {{ text-indent: 0; }}
  ul, ol {{ margin: 4px 0 6px; padding-left: 16px; }}
  li {{ margin-bottom: 3px; }}

  .eq {{
    text-align: center;
    font-style: italic;
    margin: 6px 0;
    padding-right: 26px;
    position: relative;
    break-inside: avoid;
  }}
  .eq .num {{
    position: absolute;
    right: 0;
    font-style: normal;
  }}
  code {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 8pt;
  }}

  .algo {{
    border-top: 1.4px solid #111;
    border-bottom: 1.4px solid #111;
    margin: 8px 0 10px;
    padding: 4px 0 5px;
    break-inside: avoid;
    text-align: left;
  }}
  .algo-head {{
    font-weight: 700;
    font-size: 8.8pt;
    border-bottom: 0.8px solid #555;
    padding-bottom: 3px;
    margin-bottom: 4px;
  }}
  .algo pre {{
    margin: 0;
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 7.3pt;
    line-height: 1.36;
    white-space: pre-wrap;
  }}

  .theorem {{
    margin: 6px 0;
    break-inside: avoid;
  }}
  .proof {{
    margin: 0 0 7px;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.9pt;
    margin: 6px 0 10px;
    break-inside: avoid;
  }}
  caption {{
    caption-side: top;
    font-size: 8.2pt;
    text-align: center;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }}
  th, td {{
    padding: 3px 4px;
    text-align: left;
    border-bottom: 0.5px solid #ddd;
  }}
  th {{
    border-top: 1.2px solid #111;
    border-bottom: 0.9px solid #111;
    font-weight: 700;
  }}
  tbody tr:last-child td {{ border-bottom: 1.2px solid #111; }}
  td.num, th.num {{ text-align: right; font-family: "Times New Roman", Times, serif; font-size: 7.9pt; }}
  tr.hl td {{ background: #eef9f6; font-weight: 700; }}
  tr.bound td {{ color: #444; font-style: italic; border-bottom: 0.9px solid #888; }}

  figure {{
    margin: 8px 0 10px;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    font-size: 8.1pt;
    color: #222;
    text-align: left;
    margin-top: 4px;
    line-height: 1.26;
  }}

  .refs {{
    font-size: 8pt;
    line-height: 1.28;
    padding-left: 18px;
  }}
  .refs li {{ margin-bottom: 3.5px; text-align: left; }}
</style>
</head>
<body>

<div class="course-bar">
  CS-332 Design and Analysis of Algorithms &nbsp;|&nbsp; Final Project Report &nbsp;|&nbsp; Submitted to: Dr. Qurat-ul-Ain &nbsp;|&nbsp; Group No. 3
</div>

<div class="title-block">
  <h1>Size-Aware Cache Eviction for Modern Web Workloads:<br>Algorithmic Analysis and Evaluation of an Extended SIEVE Policy</h1>
  <div class="authors">
    <div>
      <div class="name">Muhammad Ali Hassan (242852)</div>
      <div class="affil">Dept. of Creative Technologies<br>Air University, Islamabad</div>
      <div class="email"><a href="mailto:242852@students.au.edu.pk">242852@students.au.edu.pk</a></div>
    </div>
    <div>
      <div class="name">Malaika Salam (241963)</div>
      <div class="affil">Dept. of Creative Technologies<br>Air University, Islamabad</div>
      <div class="email"><a href="mailto:241963@students.au.edu.pk">241963@students.au.edu.pk</a></div>
    </div>
    <div>
      <div class="name">Ayesha Saleh (242893)</div>
      <div class="affil">Dept. of Creative Technologies<br>Air University, Islamabad</div>
      <div class="email"><a href="mailto:242893@students.au.edu.pk">242893@students.au.edu.pk</a></div>
    </div>
  </div>
</div>

<div class="two-col">

<div class="abstract">
  <b>Abstract:</b> Modern web caches and Content Delivery Networks (CDNs) serve workloads dominated by single use objects and extreme size skew spanning bytes to tens of megabytes. While SIEVE (USENIX NSDI 2024) achieves strong scan resistance in O(1) amortized time using a single FIFO queue, a 1 bit visited flag, and a moving eviction hand, standard SIEVE ignores object sizes: a single unverified large file enters immediately and displaces hundreds of popular small files. Conversely, classical size aware policies such as GreedyDual-Size (GDS) and GDSF maintain priority queues at O(log <i>n</i>) time per operation and often degrade Byte Miss Ratio (BMR). We design, formally analyze, and experimentally evaluate <b>Size-Aware SIEVE</b> and its <b>Adaptive</b> variant, extending SIEVE with three O(1) mechanisms: (i) a single float multiplicative running median scale estimator that prevents capacity threshold collapse across arbitrary cache sizes, (ii) a bounded FIFO ghost admission gate, and (iii) 2 bit logarithmic tiered survival inside SIEVE's eviction hand, paired with an adaptive controller that avoids latching open. Using the potential method, we prove strict O(1) amortized runtime alongside inductive capacity and termination invariants, and establish both the <i>k</i> competitive uniform lower bound and a 2 competitive adversarial lower bound on deferred admission. Across five synthetic workloads (five seeds each) and two 100k request real production traces (Twitter <code>cluster52</code> and Wikimedia 2019 Upload CDN), Size-Aware SIEVE lowers mean competitive ratio relative to plain SIEVE from 2.43&times; to 1.34&times; on CDN Mixed, 2.75&times; to 1.37&times; on Phase Shift, and 1.25&times; to 1.08&times; on Scan Bursts (outperforming GDSF), while cutting misses on real Wikimedia 2019 CDN traffic by up to 3.92 percentage points over SIEVE and 7.00 percentage points over LRU at 6 to 8&times; fewer elementary operations per request than GDS and GDSF.
</div>

<div class="keywords">
  <b>Index Terms:</b> Cache eviction, SIEVE, variable size caching, amortized analysis, competitive analysis, GreedyDual-Size, CDN workloads.
</div>

<h2>I. Introduction</h2>
<p class="noindent">Fast RAM caches sit in front of slower disks and backend origin servers across web portals, key value stores, and Content Delivery Networks (CDNs). Because RAM capacity is tightly limited, an online cache eviction algorithm must decide in real time which objects to admit and evict with no knowledge of future requests.</p>
<p>For decades, Least Recently Used (LRU) served as the default policy. Empirical studies show that LRU degrades severely on modern web traffic for two compounding reasons. First, <b>single use object pollution</b>: across 6,594 production traces, Yang et al. [11] found that 72% to 78% of cached objects at 1% to 10% footprint are never reused before eviction (exceeding 91% on media CDNs such as Wikimedia), and LRU promotes every single arrival to the head of its queue. Second, <b>variable object sizes</b>: while SIEVE [12] addresses scan pollution in O(1) amortized time via a lazy 1 bit visited flag and a moving eviction hand, standard SIEVE ignores object byte sizes. On a 1 GB university web portal or CDN cache serving thousands of 5 to 20 KB API and stylesheet responses alongside occasional 15 MB lecture PDFs, admitting one unverified 15 MB download immediately evicts hundreds of hot small files before SIEVE's hand ever inspects reuse.</p>
<p>Classical size aware policies, notably GreedyDual-Size (GDS) [3] and GDSF [4], prioritize small frequent objects using a binary min heap, but incur O(log <i>n</i>) per operation overhead and frequently hurt Byte Miss Ratio (BMR) by evicting popular large files prematurely. In this CS-332 Design and Analysis of Algorithms project, submitted to Dr. Qurat-ul-Ain, we bridge this gap with three contributions: (i) an O(1) amortized distribution aware extension of SIEVE plus an adaptive variant; (ii) formal pseudocode, inductive correctness proofs, potential method complexity derivations, and competitive lower bounds; and (iii) an open source benchmark across five synthetic and two real production traces (Twitter <code>cluster52</code> and Wikimedia 2019 Upload CDN) paired with both a Streamlit simulator and a standalone offline interactive browser demo.</p>

<h2>II. Literature Review</h2>
<p class="noindent"><b>Offline Bounds and NP Hardness.</b> Belady's MIN algorithm [1] evicts the cached object whose next request lies furthest in the future and is provably optimal for equal size caching. Under variable object sizes (generalized caching), computing the exact offline optimum is NP hard [5]. We therefore compute the per metric minimum of two offline heuristics with admission bypass, <code>Belady MIN</code> and <code>Belady-Size</code> (which evicts the object maximizing (next_use &minus; <i>t</i>)&middot;size), as an empirical offline bound.</p>
<p><b>Classical Heap Policies.</b> Cao and Irani [3] proposed GDS with priority <i>H</i>(<i>p</i>) = <i>L</i> + 1/size(<i>p</i>), where inflation clock <i>L</i> equals the last evicted priority. Jin and Bestavros [4] extended this to GDSF via <i>H</i>(<i>p</i>) = <i>L</i> + freq(<i>p</i>)/size(<i>p</i>). Using an indexed binary min heap, both require O(log <i>n</i>) comparisons per hit update and eviction.</p>
<p><b>Modern CDN and O(1) Policies.</b> AdaptSize [7] applies probabilistic size based admission <i>e</i><sup>&minus;<i>s</i>/<i>c</i></sup> tuned via Markov modeling; LHD [8] estimates conditional hit density; LRB [9] uses gradient boosted trees to approximate Belady. In contrast, S3-FIFO [11] and SIEVE [12] showed that lightweight O(1) FIFO queues rival complex policies without lock contention on hits. Concurrently, Tanvir and Kesidis [13] initiated working set analytical models for length aware SIEVE. Table I summarizes the algorithmic landscape.</p>

<table>
  <caption>Table I: Algorithmic Comparison of Caching Policies</caption>
  <thead>
    <tr><th>Policy</th><th>Time / Req</th><th>C Meta / Obj</th><th>Size</th><th>Scan</th></tr>
  </thead>
  <tbody>
    <tr><td>LRU</td><td>O(1)</td><td>32 B</td><td>No</td><td>No</td></tr>
    <tr><td>SIEVE [12]</td><td>O(1) amort.</td><td>33 B</td><td>No</td><td>Partial</td></tr>
    <tr class="hl"><td>SA-SIEVE (Ours)</td><td>O(1) amort.</td><td>33 B + 8G</td><td>Yes</td><td>Yes</td></tr>
    <tr class="hl"><td>Adaptive SA-SIEVE</td><td>O(1) amort.</td><td>33 B + 8G</td><td>Auto</td><td>Yes</td></tr>
    <tr><td>GDS / GDSF [3, 4]</td><td>O(log <i>n</i>)</td><td>36 B</td><td>Yes</td><td>Mod.</td></tr>
    <tr><td>Belady MIN / Size</td><td>Offline</td><td>N/A</td><td>No / Yes</td><td>Oracle</td></tr>
  </tbody>
</table>

<h2>III. Proposed Algorithm: Size-Aware SIEVE</h2>
<h3>A. Why Fixed Capacity Thresholds Fail</h3>
<p class="noindent">Classifying objects as large whenever <i>s</i> &gt; &beta;<i>C</i> (for example, &beta; = 0.05) fails in two ways. First, <i>scale collapse</i>: in a 1 GB cache with 15 MB PDFs, &beta;<i>C</i> = 51.2 MB exceeds every object, silently disabling size awareness (and similarly on Twitter <code>cluster52</code> where objects are at most 4.5 KB). Second, <i>non monotonicity</i>: increasing RAM can raise &beta;<i>C</i> above the workload's large objects, causing miss ratio to jump <i>upward</i> when more RAM is added.</p>

<h3>B. Three O(1) Extensions to SIEVE</h3>
<p class="noindent"><b>1) O(1) Multiplicative Running Median Threshold:</b> Inspired by frugal streaming quantiles [6], we maintain one scalar estimate <i>m</i> of the workload's median object size. On each request of size <i>s</i> &ge; 1, with step &eta; = 0.005 (<i>u</i> = 2<sup>&eta;</sup> &approx; 1.00347, <i>d</i> = 2<sup>&minus;&eta;</sup> &approx; 0.99654):</p>
<div class="eq"><i>m</i> &larr; <i>m</i> &middot; <i>u</i> &nbsp;(if <i>s</i> &gt; <i>m</i>), &nbsp;&nbsp; <i>m</i> &larr; max(1, <i>m</i> &middot; <i>d</i>) &nbsp;(if <i>s</i> &lt; <i>m</i>) <span class="num">(1)</span></div>
<p class="noindent">Because updates use only the sign of <i>s</i> &minus; <i>m</i>, <i>m</i> is immune to huge outliers and resistant to sequential scan bursts. The active threshold is:</p>
<div class="eq"><i>T</i> = max(1, min(&lfloor;&alpha; &middot; <i>m</i>&rfloor;, &lfloor;&beta; &middot; <i>C</i>&rfloor;)), &nbsp;&nbsp; &alpha; = 4, &beta; = 0.05 <span class="num">(2)</span></div>

<p><b>2) Bounded FIFO Ghost Admission Gate:</b> A missed object with <i>s</i> &gt; <i>T</i> (and <i>s</i> &le; <i>C</i>) is not admitted on first arrival. Only its 8 byte key enters a bounded FIFO ghost table (<code>OrderedDict</code>, capacity <i>G</i> = 4096, O(1) lookup, insert, and evict). If the key returns while remembered, it is removed from the ghost table and admitted to RAM.</p>

<p><b>3) 2 Bit Logarithmic Tiered Survival:</b> Instead of SIEVE's uniform 1 bit flag, required hits before surviving an eviction hand sweep scale logarithmically with <i>s</i>/<i>T</i>:</p>
<div class="eq">need(<i>s</i>) = 1 (<i>s</i> &le; <i>T</i>), &nbsp; min(<i>k</i><sub>max</sub>, 2 + &lfloor;log<sub>2</sub>(<i>s</i>/<i>T</i>)&rfloor; // 2) (<i>s</i> &gt; <i>T</i>) <span class="num">(3)</span></div>
<p class="noindent">Computed in O(1) via integer <code>bit_length</code> with default <i>k</i><sub>max</sub> = 3, small objects (<i>s</i> &le; <i>T</i>) need 1 hit, large objects (<i>T</i> &lt; <i>s</i> &lt; 4<i>T</i>) need 2 hits, and very large objects (<i>s</i> &ge; 4<i>T</i>) need 3 hits. Counters stay in {0, 1, 2, 3}, requiring exactly 2 bits per node.</p>

<p><b>4) Adaptive Controller with Latch Recovery:</b> Adaptive SA-SIEVE adjusts &alpha; &isin; [2, 64] every <i>W</i><sub>L</sub> = 50 large misses: if ghost return rate <i>r</i> &gt; 0.35, relax &alpha; &larr; min(64, 1.25&alpha;); if <i>r</i> &lt; 0.15, tighten &alpha; &larr; max(2, 0.80&alpha;). To prevent permanent latching open when <i>T</i> rises above all incoming objects, if <i>W</i><sub>all</sub> = 400 total misses occur with fewer than 10 large misses while &alpha; &gt; 2, we decay &alpha; &larr; max(2, 0.85&alpha;).</p>

<div class="algo">
  <div class="algo-head">Algorithm 1: SizeAwareSIEVE.Access(key, s) &amp; EvictOne()</div>
  <pre>1: update median m via (1); T &larr; min(&lfloor;&alpha;&middot;m&rfloor;, &lfloor;&beta;&middot;C&rfloor;)
2: node &larr; map.get(key)
3: if node &ne; NIL and node.size == s:      // Hit
4:   node.visited &larr; min(node.visited+1, need(s))
5:   return HIT
6: if node &ne; NIL: RemoveNode(node); used -= node.size
7: if s &gt; C: return MISS                  // Oversized
8: if s &gt; T:                              // Ghost gate
9:   if key &notin; ghost:
10:    if |ghost| &ge; G: ghost.popOldest()
11:    ghost.add(key); return MISS        // Deferred
12:  else: ghost.remove(key)              // Verified
13: while used + s &gt; C: EvictOne()
14: x &larr; NewNode(key, s, 0); InsertHead(x)
15: map[key] &larr; x; used += s; return MISS
....................................................
EvictOne():
1: o &larr; (hand &ne; NIL) ? hand : tail
2: while o.visited &ge; need(o.size):
3:   o.visited &larr; 0; o &larr; (o.prev &ne; NIL) ? o.prev : tail
4: hand &larr; o.prev; RemoveNode(o); delete map[o.key]
5: used -= o.size</pre>
</div>

<h2>IV. Formal Algorithmic Analysis</h2>

<div class="theorem">
  <p class="noindent"><b>Theorem 1 (Correctness &amp; Termination).</b> <i>For any finite request sequence (k<sub>i</sub>, s<sub>i</sub>) with s<sub>i</sub> &gt; 0 and C &gt; 0, Size-Aware SIEVE preserves: (a) Capacity Invariant &sum;<sub>x&isin;map</sub> x.size = used &le; C, (b) termination of every eviction loop, and (c) ghost bound |ghost| &le; G.</i></p>
</div>
<div class="proof">
  <p class="noindent"><i>Proof:</i> (a) By induction on request index <i>t</i>: initially <code>used = 0 &le; C</code>. Hits and deferred or oversized misses never increase <code>used</code>. Before admitting <i>s</i> &le; <i>C</i>, line 13 exits only when <code>used + s &le; C</code>, preserving <code>used &le; C</code> after insertion. (b) Whenever <code>used + s &gt; C</code> with <i>s</i> &le; <i>C</i>, we have <code>used &gt; 0</code> and <code>|map| &ge; 1</code>. Each iteration of <code>EvictOne</code>'s loop visits a node with <code>o.visited &ge; need(o.size) &ge; 1</code> and resets it to 0, strictly reducing the nonnegative sum &sum;<code>x.visited</code>; at most <i>n</i> nodes can be cleared before halting on a zeroed node. Removing that node reduces <code>used</code> by at least 1, so the outer loop halts in at most <i>n</i> evictions. (c) Line 10 pops the oldest ghost key whenever <code>|ghost| &ge; G</code>. &#9632;</p>
</div>

<div class="theorem">
  <p class="noindent"><b>Theorem 2 (O(1) Amortized Time Complexity).</b> <i>Over any sequence of m requests, Size-Aware SIEVE runs in O(m) total expected time, or O(1) amortized time per request.</i></p>
</div>
<div class="proof">
  <p class="noindent"><i>Proof (Potential Method):</i> Define potential &Phi;(<i>D</i><sub>i</sub>) = &sum;<sub><i>x</i>&isin;map<sub>i</sub></sub> <i>x</i>.visited + |map<sub>i</sub>|. Clearly &Phi;(<i>D</i><sub>0</sub>) = 0 and &Phi;(<i>D</i><sub>i</sub>) &ge; 0 for all <i>i</i>. Assuming O(1) expected hash map and <code>OrderedDict</code> lookups:
  (1) <b>Hit:</b> actual cost <i>c</i><sub>i</sub> = O(1); at most one counter increases by 1, so &Delta;&Phi;<sub>i</sub> &le; 1 and amortized cost <i>&ccirc;</i><sub>i</sub> = <i>c</i><sub>i</sub> + &Delta;&Phi;<sub>i</sub> = O(1).
  (2) <b>Oversized or Deferred Miss:</b> <i>c</i><sub>i</sub> = O(1), &Delta;&Phi;<sub>i</sub> &le; 0 &rArr; <i>&ccirc;</i><sub>i</sub> = O(1).
  (3) <b>Admitted Miss</b> with <i>h</i> hand skip steps and <i>e</i> evictions: actual cost <i>c</i><sub>i</sub> = O(1) + <i>h</i> + <i>e</i>. Each hand skip zeroes a counter &ge; 1 (&Delta;&Phi; &le; &minus;1); each eviction removes one node (&Delta;&Phi; &le; &minus;1); inserting the new node with <code>visited = 0</code> adds +1. Thus &Delta;&Phi;<sub>i</sub> &le; &minus;<i>h</i> &minus; <i>e</i> + 1, yielding <i>&ccirc;</i><sub>i</sub> = O(1) + <i>h</i> + <i>e</i> + (&minus;<i>h</i> &minus; <i>e</i> + 1) = O(1). Summing over <i>m</i> requests gives &sum;<i>c</i><sub>i</sub> = &sum;<i>&ccirc;</i><sub>i</sub> &minus; &Phi;(<i>D</i><sub>m</sub>) &le; O(<i>m</i>). &#9632;</p>
</div>

<p><b>Space &amp; Metadata Overhead.</b> In 64 bit C (16 B hash entry plus 16 B list pointers), LRU uses 32 B/object, plain SIEVE uses 33 B/object, and Size-Aware SIEVE uses the same <b>33 B/object</b> (the 2 bit counter fits in the padded byte) plus 8 B for <i>m</i> and 8<i>G</i> bytes for the ghost table (<i>G</i> = 4096 gives 32 KB, or 0.003% of a 1 GB cache). Indexed heap GDS uses 36 B/object.</p>

<div class="theorem">
  <p class="noindent"><b>Theorem 3 (Uniform Lower Bound [2]).</b> <i>No deterministic online policy achieves competitive ratio better than k (or k+1 against an offline optimum with bypass) on equal size cache capacity k.</i></p>
</div>
<p class="noindent">On a cyclic sequence of <i>k</i>+1 unit objects, LRU, SIEVE, Size-Aware SIEVE, and GDS miss on every request (<i>k</i>+1 misses per cycle), while offline Belady MIN with bypass pins <i>k</i> objects permanently and misses once per cycle (ratio approaching <i>k</i>+1).</p>

<div class="theorem">
  <p class="noindent"><b>Theorem 4 (Admission Gate Lower Bound).</b> <i>Any policy with a 2 hit ghost gate above threshold T has adversarial miss ratio at least 2&times; plain SIEVE and offline OPT.</i></p>
</div>
<p class="noindent"><i>Proof:</i> Interleave a tiny always cached hot set (8 &times; 4 KB) with <i>R</i> distinct objects of size 1.2<i>T</i> each requested <i>exactly twice</i> consecutively. SIEVE, LRU, and OPT incur 1 miss and 1 hit per large object; Size-Aware SIEVE defers the first request (miss 1) and admits on the second (miss 2, never reused), giving ratio (2<i>R</i>+8)/(<i>R</i>+8) &rarr; 2 as <i>R</i> &rarr; &infin;. &#9632;</p>

<h2>V. Experimental Evaluation</h2>
<p class="noindent">All policies are implemented from scratch in Python and verified by 23 unit and regression tests (<code>test_caches.py</code>). We evaluate seven workloads at 0.5% to 20% of footprint: five synthetic traces (5 seeds each, mean &plusmn; std, 25k requests), namely <i>CDN Mixed</i>, <i>Zipfian Variable Size</i>, <i>Sequential Scan Bursts</i>, <i>Lognormal Web Sizes</i>, and <i>Phase Shift</i>, plus two 100k request real production traces: <i>Twitter cluster52</i> [10] (12 B to 4.5 KB, 54 B median, 4.59 MB footprint) and <i>Wikimedia 2019 Upload CDN</i> (<code>wiki_2019u</code>, CMU PDL; 42 B to 27.3 MB, 9.5 KB median, 3.87 GB footprint, 91.4% single use objects).</p>

<table>
  <caption>Table II: Performance at 5% Footprint Capacity</caption>
  <thead>
    <tr><th>Workload</th><th>Algorithm</th><th class="num">OMR%</th><th class="num">BMR%</th><th class="num">Ops/Req</th></tr>
  </thead>
  <tbody>
    {''.join(t2_rows)}
  </tbody>
</table>

<table>
  <caption>Table III: Wikimedia 2019 Upload CDN (100k Real Reqs): OMR (%)</caption>
  <thead>
    <tr><th>Algorithm</th><th class="num">0.5%</th><th class="num">1.0%</th><th class="num">2.0%</th><th class="num">5.0%</th><th class="num">10.0%</th></tr>
  </thead>
  <tbody>
    {''.join(t3_rows)}
  </tbody>
</table>

<p><b>Synthetic &amp; Real CDN Findings (Tables II to IV, Figs. 1 to 3).</b> On <i>CDN Mixed</i> (5%), Size-Aware SIEVE cuts OMR from 15.39% (SIEVE) and 30.31% (LRU) down to <b>8.16%</b>, within 0.06 pp of the 8.10% offline bound while <b>beating GDSF on both OMR (8.36%) and BMR (74.67% vs. 70.22%)</b> at 3.9&times; fewer ops/req. On <i>Sequential Scan Bursts</i>, Adaptive SA-SIEVE achieves the best mean competitive ratio of all policies (<b>1.07&times;</b>, ahead of GDSF's 1.12&times;). On <i>Phase Shift</i> (Fig. 2), our running median threshold removes non monotonicity and tracks GDSF closely from 2% to 20% capacity.</p>
<p>On the real <b>Wikimedia 2019 Upload CDN</b> trace (Table III, Fig. 1), Adaptive SA-SIEVE automatically tightens its threshold to 22.5 KB, blocking roughly 27k large single use media downloads and cutting OMR by <b>3.51 to 3.92 pp over plain SIEVE</b> and <b>5.52 to 7.00 pp over LRU</b> across 1% to 10% capacity, while running <b>6.4 to 8.2&times; fewer ops/req than GDSF</b> and maintaining better BMR than GDS and GDSF. On byte scale <i>Twitter cluster52</i>, our distribution aware threshold remains active (unlike fixed 0.05<i>C</i>), reducing OMR below plain SIEVE across all capacities.</p>

<figure>
  <img src="{_img_b64('mrc_wikipedia_2019_cdn_real.png')}" alt="Wikimedia 2019 CDN">
  <figcaption><b>Fig. 1.</b> Miss ratio curves on the real Wikimedia 2019 Upload CDN trace (100k requests, 3.87 GB footprint). Adaptive SA-SIEVE cuts OMR by up to 3.92 pp vs. SIEVE at O(1) cost.</figcaption>
</figure>

<figure>
  <img src="{_img_b64('mrc_phase_shift_large_objects_turn_hot.png')}" alt="Phase Shift">
  <figcaption><b>Fig. 2.</b> Phase Shift workload (5 seeds, &plusmn;1 std). Smooth monotonic OMR scaling closely tracking O(log <i>n</i>) GDSF.</figcaption>
</figure>

<div class="span-all">
  <figure>
    <img src="{_img_b64('tradeoff_omr_vs_bmr.png')}" alt="OMR vs BMR Tradeoff">
    <figcaption><b>Fig. 3.</b> Object vs. Byte Miss Ratio Pareto comparison at 5% footprint across all seven workloads (lower left is better; star denotes the offline bound). Size-Aware SIEVE eliminates plain SIEVE's OMR weakness while avoiding GDS and GDSF's heavy BMR inflation.</figcaption>
  </figure>
</div>

<div class="span-all">
  <figure>
    <img src="{_img_b64('complexity_ops_per_request.png')}" alt="Complexity Scaling">
    <figcaption><b>Fig. 4.</b> Empirical time complexity on a variable size Zipf workload (<i>n</i> up to 64k, exercising ghost bypasses and tiered evictions). LRU, SIEVE, and Size-Aware SIEVE remain flat at O(1) amortized, while indexed heap GDS tracks 2 log<sub>2</sub>(<i>n</i>) comparisons per pop (18.8 to 30.6).</figcaption>
  </figure>
</div>

<div class="span-all">
  <figure>
    <img src="{_img_b64('sensitivity_threshold.png')}" alt="Sensitivity">
    <figcaption><b>Fig. 5.</b> Multiplier &alpha; sensitivity and ablation on Lognormal Web Sizes (5% capacity, paired difference vs. plain SIEVE, 5 seeds). The ghost gate alone (<i>k</i><sub>max</sub> = 1) improves both OMR (&minus;4.23 pp) and BMR (&minus;0.64 pp); adding 2 bit tiered survival (<i>k</i><sub>max</sub> = 3) doubles the OMR gain to &minus;7.54 pp.</figcaption>
  </figure>
</div>

<table>
  <caption>Table IV: Mean Empirical Competitive Ratio (OMR &divide; Offline Bound)</caption>
  <thead>
    <tr><th>Workload</th><th class="num">LRU</th><th class="num">SIEVE</th><th class="num">SA-SV</th><th class="num">Adp-SV</th><th class="num">GDS</th><th class="num">GDSF</th></tr>
  </thead>
  <tbody>
    {''.join(t4_rows)}
  </tbody>
</table>

<figure>
  <img src="{_img_b64('competitive_analysis.png')}" alt="Competitive Analysis">
  <figcaption><b>Fig. 6.</b> Empirical verification of Theorem 3 (cyclic <i>k</i>+1 lower bound) and Theorem 4 (1.98&times; twice requested gate adversary).</figcaption>
</figure>

<p><b>Complexity, Sensitivity &amp; Visual Demo (Figs. 4 to 6).</b> On variable size Zipf traffic up to 64k cached objects (Fig. 4), Size-Aware SIEVE stays flat at 1.68 to 2.12 ops/req (about 3.5 to 4&times; faster than GDS in Python wall time), while GDS's measured comparisons per pop track 2 log<sub>2</sub>(<i>n</i>) closely. Fig. 5 confirms that the ghost gate alone improves both OMR and BMR, while 2 bit tiered survival doubles the OMR reduction. Fig. 6 confirms both theoretical competitive lower bounds. For interactive demonstration, we provide both a live Streamlit app (<code>app/simulator_app.py</code>) and a standalone offline browser demo (<code>demo.html</code>) with animated cache states and synchronized pseudocode.</p>

<p><b>Limitations.</b> On continuous heavy tailed workloads (Lognormal, Zipfian, Twitter), O(log <i>n</i>) GDSF still achieves lower OMR because exact priority sorting exploits continuous size ratios, whereas 2 bit counters discretize sizes into three tiers. Twice requested large streams trigger our 2&times; gate bound. Production C++ benchmarking inside <code>libCacheSim</code> against AdaptSize, LHD, and S3-FIFO is natural future work.</p>

<h2>VI. Conclusion</h2>
<p class="noindent">We designed, formally proved, and empirically evaluated Size-Aware SIEVE and Adaptive SA-SIEVE, bringing variable size awareness to SIEVE while strictly preserving O(1) amortized runtime and 33 B/object metadata. Combining a single float O(1) running median, a bounded FIFO ghost gate, 2 bit logarithmic tiered survival, and an adaptive controller with latch recovery eliminates fixed threshold collapse, matches or outperforms O(log <i>n</i>) GDSF on CDN Mixed and Scan Bursts, and reduces misses on real Wikimedia 2019 CDN traffic by up to 3.92 pp over plain SIEVE at 6 to 8&times; fewer operations per request than heap based policies.</p>

<h2>References</h2>
<ol class="refs">
  <li>L. A. Belady, &ldquo;A study of replacement algorithms for a virtual storage computer,&rdquo; <i>IBM Systems Journal</i>, vol. 5, no. 2, pp. 78 to 101, 1966.</li>
  <li>D. D. Sleator and R. E. Tarjan, &ldquo;Amortized efficiency of list update and paging rules,&rdquo; <i>Commun. ACM</i>, vol. 28, no. 2, pp. 202 to 208, 1985.</li>
  <li>P. Cao and S. Irani, &ldquo;Cost aware WWW proxy caching algorithms,&rdquo; in <i>Proc. USENIX USITS</i>, 1997, pp. 193 to 206.</li>
  <li>S. Jin and A. Bestavros, &ldquo;Popularity aware GreedyDual-Size web proxy caching algorithms,&rdquo; in <i>Proc. IEEE ICDCS</i>, 2000, pp. 254 to 261.</li>
  <li>M. Chrobak, G. J. Woeginger, K. Makino, and H. Xu, &ldquo;Caching is hard even in the fault model,&rdquo; <i>Algorithmica</i>, vol. 63, no. 4, pp. 781 to 794, 2012.</li>
  <li>Q. Ma, S. Muthukrishnan, and M. Sandler, &ldquo;Frugal streaming for estimating quantiles,&rdquo; <i>LNCS 8066</i>, Springer, 2013, pp. 77 to 96.</li>
  <li>D. S. Berger, R. K. Sitaraman, and M. Harchol-Balter, &ldquo;AdaptSize: Orchestrating the hot object memory cache in a content delivery network,&rdquo; in <i>Proc. USENIX NSDI</i>, 2017, pp. 483 to 498.</li>
  <li>N. Beckmann, H. Chen, and A. Cidon, &ldquo;LHD: Improving cache hit rate by maximizing hit density,&rdquo; in <i>Proc. USENIX NSDI</i>, 2018, pp. 389 to 403.</li>
  <li>Z. Song, D. S. Berger, K. Li, and W. Lloyd, &ldquo;Learning relaxed Belady for content distribution network caching,&rdquo; in <i>Proc. USENIX NSDI</i>, 2020, pp. 529 to 544.</li>
  <li>J. Yang, Y. Yue, and K. V. Rashmi, &ldquo;A large scale analysis of hundreds of in memory cache clusters at Twitter,&rdquo; in <i>Proc. USENIX OSDI</i>, 2020, pp. 191 to 208.</li>
  <li>J. Yang, Y. Zhang, Z. Qiu, Y. Yue, and K. V. Rashmi, &ldquo;FIFO queues are all you need for cache eviction,&rdquo; in <i>Proc. ACM SOSP</i>, 2023, pp. 130 to 149.</li>
  <li>Y. Zhang, J. Yang, Y. Yue, Y. Vigfusson, and K. V. Rashmi, &ldquo;SIEVE is simpler than LRU: An efficient turn key eviction algorithm for web caches,&rdquo; in <i>Proc. USENIX NSDI</i>, 2024, pp. 1229 to 1246.</li>
  <li>R. H. Tanvir and G. Kesidis, &ldquo;Caching policies based on object sizes,&rdquo; <i>arXiv preprint arXiv:2610.21035</i>, Oct. 2026.</li>
</ol>

</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Built IEEE HTML report at {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    return OUT_HTML


if __name__ == "__main__":
    build_html()
