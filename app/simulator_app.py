import csv
import inspect
import io
import sys
import time
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lru import LRUCache
from src.sieve import SieveCache
from src.size_aware_sieve import SizeAwareSieveCache
from src.belady_min import BeladyMinCache, BeladySizeCache
from src.policies import (
    ONLINE_ORDER, STYLES, OFFLINE_LABEL, COMPLEXITY,
    make_online_policies, plotly_dash, plotly_marker,
)
from src.workloads import (
    WORKLOADS, footprint_bytes, one_hit_wonder_ratio,
    load_twitter_trace, load_wiki_cdn_trace,
)

st.set_page_config(
    page_title="Size-Aware SIEVE Visual Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"

st.markdown(
    """
    <style>
        header[data-testid="stHeader"] { height: 2rem; background: transparent; }
        .block-container {
            padding-top: 1.2rem !important; padding-bottom: 0.5rem !important;
            padding-left: 1.4rem !important; padding-right: 1.4rem !important;
            max-width: 100% !important;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc; border: 1px solid #e2e8f0;
            border-radius: 6px; padding: 6px 12px;
        }
        div[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.30rem !important; }
        div[data-testid="stTabs"] button { padding-top: 6px; padding-bottom: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

REAL_TRACES = {
    "Wikipedia 2019 CDN (real production trace)": load_wiki_cdn_trace,
    "Twitter cluster52 (real production trace)": load_twitter_trace,
}

_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show_chart(fig) -> None:
    """Full-width chart on both newer (width=) and older (use_container_width=) Streamlit."""
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)

def show_table(data, **kw) -> None:
    try:
        st.dataframe(data, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True, **kw)


def _base_layout(fig: go.Figure, title: str, height: int) -> None:
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.97, font=dict(size=14, color=TEXT)),
        template="plotly_white",
        height=height,
        font=dict(color=TEXT),
        margin=dict(l=40, r=20, t=70, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_trace(source: str, num_requests: int, seed: int) -> List[Tuple[str, int]]:
    if source in REAL_TRACES:
        return REAL_TRACES[source](max_requests=num_requests)
    return WORKLOADS[source](num_requests=num_requests, seed=seed)


@st.cache_data(show_spinner=False)
def parse_uploaded_csv(file_bytes: bytes, max_requests: int) -> List[Tuple[str, int]]:
    text = file_bytes.decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    trace: List[Tuple[str, int]] = []
    for i, row in enumerate(reader):
        if len(row) < 2:
            continue
        try:
            size = int(float(row[1].strip()))
        except ValueError:
            continue  # header or malformed row
        if size > 0:
            trace.append((row[0].strip(), size))
        if len(trace) >= max_requests:
            break
    return trace


@st.cache_data(show_spinner=False)
def run_simulation(trace, cap_bytes: int, size_multiplier: float, protect_hits: int, include_offline: bool):
    online = make_online_policies(
        cap_bytes,
        threshold_ratio=0.05,
        large_protect_hits=protect_hits,
        size_multiplier=size_multiplier,
        track_deferred_keys=True,
    )
    n = len(trace)
    window = max(200, n // 40)
    step = max(1, n // 120)
    timeline_rows = []

    for p in online:
        cum = [0] * (n + 1)
        t0 = time.perf_counter()
        for idx, (k, sz) in enumerate(trace, start=1):
            hit = p.access(k, sz)
            cum[idx] = cum[idx - 1] + (0 if hit else 1)
        p.elapsed_sec = time.perf_counter() - t0
        for idx in range(window, n + 1, step):
            timeline_rows.append({
                "Request": idx,
                "Algorithm": p.name,
                "Windowed OMR (%)": round((cum[idx] - cum[idx - window]) / window * 100, 2),
            })

    rows = []
    for p in online:
        s = p.get_stats()
        extra = {}
        if hasattr(p, "hand_steps"):
            extra["Hand steps / eviction"] = round(p.hand_steps / p.evictions, 3) if p.evictions else 0.0
        if hasattr(p, "heap"):
            extra["Heap comparisons / pop"] = round(p.heap.pop_comparisons / p.heap.pops, 2) if p.heap.pops else 0.0
        rows.append({
            "Algorithm": s.name,
            "Complexity": COMPLEXITY.get(s.name, ""),
            "Object Miss Ratio (%)": round(s.object_miss_ratio * 100, 2),
            "Byte Miss Ratio (%)": round(s.byte_miss_ratio * 100, 2),
            "Evictions": s.evictions,
            "Ops / request": round(s.ops_per_request, 2),
            "Runtime (ms)": round(s.elapsed_sec * 1000, 1),
            **extra,
        })

    offline = None
    if include_offline:
        a = BeladyMinCache(cap_bytes).run_trace(trace)
        b = BeladySizeCache(cap_bytes).run_trace(trace)
        offline = {
            "omr": round(min(a.object_miss_ratio, b.object_miss_ratio) * 100, 2),
            "bmr": round(min(a.byte_miss_ratio, b.byte_miss_ratio) * 100, 2),
            "omr_src": a.name if a.object_miss_ratio <= b.object_miss_ratio else b.name,
            "bmr_src": a.name if a.byte_miss_ratio <= b.byte_miss_ratio else b.name,
        }

    sa = next(p for p in online if type(p) is SizeAwareSieveCache)
    ghost = {
        "deferred_unique": len(sa._deferred_keys),
        "never_returned": sa.deferred_never_returned,
        "returned": sa.deferred_returned,
        "threshold_kb": round(sa.threshold_bytes / 1024, 1),
        "median_kb": round(sa.estimated_median_bytes / 1024, 1),
    }
    return pd.DataFrame(rows), pd.DataFrame(timeline_rows), offline, ghost, window


# ---------------------------------------------------------------------------
# Animated algorithm demo with synchronized pseudocode
# ---------------------------------------------------------------------------
PSEUDO = [
    "ACCESS(x, size):",
    "  update O(1) median; T ← min(α·med, β·C)",
    "  if x in cache:                      ▸ HIT",
    "      x.count ← min(x.count+1, need(x))",
    "      return HIT",
    "  if size > T and x ∉ ghost:          ▸ GATE",
    "      ghost.add(x); return MISS (deferred)",
    "  if size > T: ghost.remove(x)        ▸ verified",
    "  while used + size > C:              ▸ EVICT",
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

COL_SMALL = "#257de0"     # unvisited small object (need = 1)
COL_VISITED = "#008a17"   # protected (count >= need, survives the hand)
COL_PARTIAL = "#e67e22"   # large object partially hit (0 < count < need, still vulnerable)
COL_LARGE = "#f2a600"     # large object (> T), 0 hits
COL_EMPTY = "rgba(0,0,0,0)"


def _pseudo_annotations(active: List[int]):
    anns = []
    for i, line in enumerate(PSEUDO):
        on = i in active
        anns.append(dict(
            xref="paper", yref="paper", x=0.765, y=0.98 - i * 0.052, xanchor="left", yanchor="top",
            text=line.replace(" ", "&nbsp;"), showarrow=False, align="left",
            font=dict(family="monospace", size=11.5, color=TEXT if on else "#9c9c9c"),
            bgcolor="#d9ecff" if on else "rgba(0,0,0,0)",
        ))
    anns.append(dict(xref="paper", yref="paper", x=0.765, y=1.06, xanchor="left", yanchor="bottom",
                     text="<b>Size-Aware SIEVE pseudocode</b> (executed lines highlighted)",
                     showarrow=False, font=dict(size=12, color=TEXT)))
    return anns


@st.cache_data(show_spinner=False)
def build_animated_algorithm_figure() -> go.Figure:
    trace = [
        ("css_main", 20), ("api_user", 20), ("js_app", 20), ("img_logo", 20),
        ("css_main", 20), ("pdf_once_1", 60), ("pdf_once_2", 60), ("api_user", 20),
        ("js_app", 20), ("video_hot", 50), ("video_hot", 50), ("video_hot", 50),
        ("video_hot", 50), ("css_main", 20), ("pdf_once_3", 70), ("api_user", 20),
    ]
    cap, threshold, max_slots = 100, 30, 6
    sa = SizeAwareSieveCache(
        capacity_bytes=cap,
        size_threshold_ratio=0.30,
        size_multiplier=None,
        large_protect_hits=3,
        ghost_max_entries=6,
    )
    sv = SieveCache(capacity_bytes=cap)
    lru = LRUCache(capacity_bytes=cap)
    rows_y = {"sa": 2.0, "sv": 1.0, "lru": 0.0}

    def slots_of(cache, kind):
        out, hand_x, cursor = [], None, 0
        curr = cache.head
        while curr is not None and len(out) < max_slots:
            visited = getattr(curr, "visited", 0)
            if kind != "lru" and curr is cache.hand:
                hand_x = cursor + curr.size / 2.0
            large = curr.size > threshold
            need = cache.need_hits(curr.size) if kind == "sa" else 1
            if kind != "lru" and visited >= need:
                color, fcol = COL_VISITED, "white"
            elif kind == "sa" and large and visited > 0:
                color, fcol = COL_PARTIAL, "white"
            elif large:
                color, fcol = COL_LARGE, TEXT
            else:
                color, fcol = COL_SMALL, "white"
            if kind == "sa":
                lab = f"<b>{curr.key}</b><br>{curr.size}K · {visited}/{need}"
                hov = f"{curr.key} | {curr.size} KB | hits {visited}/{need} ({'protected' if visited >= need else 'evictable'})"
            elif kind == "sv":
                lab = f"<b>{curr.key}</b><br>{curr.size}K · c={visited}"
                hov = f"{curr.key} | {curr.size} KB | visited={visited}"
            else:
                lab = f"<b>{curr.key}</b><br>{curr.size}K"
                hov = f"{curr.key} | {curr.size} KB"
            out.append({"base": cursor, "width": curr.size, "label": lab, "color": color, "fcol": fcol, "hover": hov})
            cursor += curr.size
            curr = curr.next
        if kind != "lru" and hand_x is None and out:
            hand_x = out[-1]["base"] + out[-1]["width"] / 2.0  # hand at tail when unset
        while len(out) < max_slots:
            out.append({"base": 0, "width": 0, "label": "", "color": COL_EMPTY, "fcol": "white", "hover": ""})
        return out, hand_x

    def snapshot(step_idx, event, lines):
        s_sa, h_sa = slots_of(sa, "sa")
        s_sv, h_sv = slots_of(sv, "sv")
        s_lru, _ = slots_of(lru, "lru")
        ghost = ", ".join(sa.ghost.keys()) or "empty"
        return {"step": step_idx, "event": event, "lines": lines, "slots": [s_sa, s_sv, s_lru],
                "hands": [h_sa, h_sv], "ghost": ghost,
                "hits": [lru.object_hits, sv.object_hits, sa.object_hits]}

    snaps = [snapshot(0, "Step 0: empty caches  ·  capacity C = 100 KB, size threshold T = 30 KB", LINES_FOR["start"])]
    for idx, (key, size) in enumerate(trace, start=1):
        pb, pa, pe = sa.ghost_bypasses, sa.ghost_admissions, sa.evictions
        sa_hit = sa.access(key, size)
        sv_hit = sv.access(key, size)
        lru_hit = lru.access(key, size)
        evicted = sa.evictions > pe
        if sa_hit:
            msg, lines = "HIT (count +1)", LINES_FOR["hit"]
        elif sa.ghost_bypasses > pb:
            msg, lines = "DEFERRED by ghost gate (> T)", LINES_FOR["deferred"]
        elif sa.ghost_admissions > pa:
            msg = "GHOST-VERIFIED admission" + (" + eviction" if evicted else "")
            lines = LINES_FOR["admit_verified_evict" if evicted else "admit_verified"]
        else:
            msg = "ADMITTED (≤ T)" + (" + eviction" if evicted else "")
            lines = LINES_FOR["admit_small_evict" if evicted else "admit_small"]
        ev = (f"Step {idx}: <b>{key} ({size} KB)</b>  ·  SA-SIEVE: <b>{msg}</b>  ·  "
              f"SIEVE: {'HIT' if sv_hit else 'MISS'}  ·  LRU: {'HIT' if lru_hit else 'MISS'}")
        snaps.append(snapshot(idx, ev, lines))

    max_hits = max(max(s["hits"]) for s in snaps)
    fig = make_subplots(rows=2, cols=1, row_heights=[0.68, 0.32], vertical_spacing=0.26)
    s0 = snaps[0]
    names = ["sa", "sv", "lru"]
    for r, kind in enumerate(names):
        for i in range(max_slots):
            sl = s0["slots"][r][i]
            fig.add_trace(go.Bar(
                y=[rows_y[kind]], x=[sl["width"]], base=[sl["base"]], width=0.62, orientation="h",
                marker=dict(color=sl["color"], line=dict(color="#ffffff", width=2)),
                text=[sl["label"]], hovertext=[sl["hover"]], hoverinfo="text",
                textposition="inside", insidetextanchor="middle", textangle=0, constraintext="none",
                textfont=dict(color=sl["fcol"], size=11), showlegend=False,
            ), row=1, col=1)
    for j, kind in enumerate(["sa", "sv"]):
        hx = s0["hands"][j]
        fig.add_trace(go.Scatter(
            x=[hx if hx is not None else -20], y=[rows_y[kind] + 0.40], mode="markers",
            marker=dict(symbol="triangle-down", size=11, color=TEXT),
            showlegend=False, hovertext="SIEVE hand", hoverinfo="text"), row=1, col=1)
    fig.add_trace(go.Bar(
        y=["LRU", "SIEVE", "Size-Aware SIEVE"], x=s0["hits"], width=0.55, orientation="h",
        marker=dict(color=[STYLES["LRU"]["color"], STYLES["SIEVE"]["color"], STYLES["Size-Aware SIEVE"]["color"]]),
        text=[str(h) for h in s0["hits"]], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=TEXT), showlegend=False), row=2, col=1)

    def title_for(s):
        return (f"{s['event']}<br><span style='font-size:11.5px;color:{TEXT_2};'>"
                f"Ghost list (keys only, no data): [{s['ghost']}]</span>")

    frames, steps = [], []
    for s in snaps:
        data = []
        for r in range(3):
            for i in range(max_slots):
                sl = s["slots"][r][i]
                data.append(go.Bar(x=[sl["width"]], base=[sl["base"]],
                                   marker=dict(color=sl["color"], line=dict(color="#ffffff", width=2)),
                                   text=[sl["label"]], hovertext=[sl["hover"]],
                                   textfont=dict(color=sl["fcol"], size=11)))
        for j in range(2):
            hx = s["hands"][j]
            data.append(go.Scatter(x=[hx if hx is not None else -20]))
        data.append(go.Bar(x=s["hits"], text=[str(h) for h in s["hits"]]))
        name = str(s["step"])
        frames.append(go.Frame(name=name, data=data, layout=go.Layout(
            title_text=title_for(s), annotations=_pseudo_annotations(s["lines"]) + SUBPLOT_TITLES)))
        steps.append({"args": [[name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                      "label": str(s["step"]), "method": "animate"})
    fig.frames = frames

    fig.update_layout(
        template="plotly_white", height=600, barmode="overlay",
        margin=dict(l=130, r=20, t=95, b=95),
        title=dict(text=title_for(s0), x=0.01, y=0.975, xanchor="left", font=dict(size=13)),
        annotations=_pseudo_annotations(s0["lines"]) + SUBPLOT_TITLES,
        xaxis=dict(domain=[0, 0.74], range=[0, 102], title="KB used", gridcolor=GRID),
        yaxis=dict(tickmode="array", tickvals=[0, 1, 2], ticktext=["LRU", "SIEVE", "Size-Aware SIEVE"],
                   range=[-0.5, 2.85], showgrid=False),
        xaxis2=dict(domain=[0, 0.74], range=[0, max_hits + 2], title="Hits", gridcolor=GRID),
        yaxis2=dict(showgrid=False),
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0.0, "y": -0.2, "showactive": False,
                      "buttons": [
                          {"label": "▶ Play", "method": "animate",
                           "args": [None, {"frame": {"duration": 1100, "redraw": True}, "fromcurrent": True,
                                           "transition": {"duration": 250}}]},
                          {"label": "⏸ Pause", "method": "animate",
                           "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                      ]}],
        sliders=[{"active": 0, "x": 0.14, "len": 0.6, "y": -0.17,
                  "currentvalue": {"prefix": "Step ", "visible": True, "xanchor": "right"},
                  "steps": steps}],
    )
    return fig


# Subplot titles must survive frame updates that replace the annotation list.
SUBPLOT_TITLES = [
    dict(xref="paper", yref="paper", x=0.0, y=1.0, xanchor="left", yanchor="bottom", showarrow=False,
         text="Cache contents (0 to 100 KB), newest object on the left", font=dict(size=12, color=TEXT)),
    dict(xref="paper", yref="paper", x=0.0, y=0.24, xanchor="left", yanchor="bottom", showarrow=False,
         text="Cumulative hits", font=dict(size=12, color=TEXT)),
]


# ---------------------------------------------------------------------------
# Header and controls
# ---------------------------------------------------------------------------
st.markdown("<h3 style='margin: 0 0 0.4rem 0;'>Size-Aware SIEVE — Cache Eviction Visual Analytics</h3>",
            unsafe_allow_html=True)

c1, c2, c3, c4, c5, c6, c7 = st.columns([1.1, 2.2, 1.2, 1.3, 1.1, 1.1, 1.0])
with c1:
    source_mode = st.selectbox("Source", ["Synthetic", "Real trace", "CSV upload"])
uploaded_file = None
source = None
with c2:
    if source_mode == "Synthetic":
        source = st.selectbox("Workload", list(WORKLOADS.keys()))
    elif source_mode == "Real trace":
        source = st.selectbox("Trace", list(REAL_TRACES.keys()))
    else:
        uploaded_file = st.file_uploader("CSV (key, size_bytes)", type=["csv"])
with c3:
    num_requests = st.slider("Requests", 2_000, 25_000, 10_000, step=1_000)
with c4:
    cap_pct = st.select_slider("Cache (% of footprint)", options=[0.5, 1, 2, 5, 10, 20], value=5)
with c5:
    size_multiplier = st.select_slider(
        "Size multiplier (α × median)",
        options=[2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0],
        value=4.0,
        format_func=lambda v: f"{v:g}×",
    )
with c6:
    protect_hits = st.radio("Max survival hits", [3, 2, 1], format_func=lambda v: f"{v} hit{'s' if v > 1 else ''}",
                            horizontal=False)
with c7:
    st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
    include_offline = st.checkbox("Offline bound", value=True)

if source_mode == "CSV upload":
    if uploaded_file is None:
        st.info("Select a CSV file (`object_key, size_bytes`) to run the simulation.")
        st.stop()
    trace = parse_uploaded_csv(uploaded_file.getvalue(), num_requests)
    if not trace:
        st.error("Could not parse valid `(key, size_bytes)` rows from the uploaded CSV.")
        st.stop()
else:
    trace = get_trace(source, num_requests, seed=42)

fp = footprint_bytes(trace)
cap_bytes = max(1, int(fp * cap_pct / 100))

with st.spinner("Simulating..."):
    df, timeline_df, offline, ghost, window = run_simulation(
        trace, cap_bytes, float(size_multiplier), int(protect_hits), include_offline)

st.caption(
    f"{len(trace):,} requests · footprint {fp / 2**20:,.2f} MB · cache {cap_bytes / 2**20:,.3f} MB "
    f"({cap_pct}% of footprint) · one-hit-wonder objects {one_hit_wonder_ratio(trace):.0%} · "
    f"running median ≈ {ghost['median_kb']:,} KB · active T = {ghost['threshold_kb']:,} KB"
)

# KPI strip
row = lambda a: df[df["Algorithm"] == a].iloc[0]
sa_r, sv_r, lru_r = row("Size-Aware SIEVE"), row("SIEVE"), row("LRU")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("SA-SIEVE object miss", f"{sa_r['Object Miss Ratio (%)']}%",
          f"{sa_r['Object Miss Ratio (%)'] - sv_r['Object Miss Ratio (%)']:+.2f} pp vs SIEVE", delta_color="inverse")
k2.metric("SA-SIEVE byte miss", f"{sa_r['Byte Miss Ratio (%)']}%",
          f"{sa_r['Byte Miss Ratio (%)'] - sv_r['Byte Miss Ratio (%)']:+.2f} pp vs SIEVE", delta_color="inverse")
if offline:
    k3.metric("Gap to offline bound (OMR)", f"{sa_r['Object Miss Ratio (%)'] - offline['omr']:.2f} pp",
              f"bound {offline['omr']}% ({offline['omr_src']})", delta_color="off")
else:
    k3.metric("SA-SIEVE vs LRU (OMR)", f"{sa_r['Object Miss Ratio (%)'] - lru_r['Object Miss Ratio (%)']:+.2f} pp",
              "", delta_color="off")
k4.metric("Deferred, never returned", f"{ghost['never_returned']:,}", "correctly blocked one-hit objects",
          delta_color="off")
k5.metric("Deferred, came back", f"{ghost['returned']:,}", "each paid one extra miss", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["Benchmark", "Over time & trade-off", "Complexity", "Animated algorithm"])

# ---------------------------------------------------------------------------
with tab1:
    left, right = st.columns(2)
    for col, metric, key in ((left, "Object Miss Ratio (%)", "omr"), (right, "Byte Miss Ratio (%)", "bmr")):
        with col:
            d = df.set_index("Algorithm").loc[[a for a in ONLINE_ORDER if a in set(df.Algorithm)]].reset_index()
            fig = go.Figure(go.Bar(
                x=d["Algorithm"], y=d[metric],
                marker=dict(color=[STYLES[a]["color"] for a in d["Algorithm"]], line=dict(color="white", width=2)),
                text=[f"{v:.2f}%" for v in d[metric]], textposition="outside", cliponaxis=False,
                textfont=dict(color=TEXT), hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
            if offline:
                fig.add_hline(y=offline[key], line=dict(color=STYLES[OFFLINE_LABEL]["color"], dash="dash", width=1.5))
            ymax = max(d[metric].max(), offline[key] if offline else 0) * 1.18
            ttl = f"{metric.replace(' (%)', '')} (lower is better)"
            if offline:
                ttl += f"<br><span style='font-size:11px;color:{TEXT_2}'>dashed line = offline bound {offline[key]}%</span>"
            _base_layout(fig, ttl, 330)
            fig.update_yaxes(range=[0, ymax], ticksuffix="%")
            fig.update_xaxes(tickangle=-12)
            show_chart(fig)

    tbl, btn = st.columns([6, 1])
    with tbl:
        show_table(df, height=250)
    with btn:
        st.download_button("Export CSV", df.to_csv(index=False).encode("utf-8"),
                           "cache_simulation_results.csv", "text/csv")
    st.caption("Runtime is Python wall time for this one run and is noisy; use the Complexity tab "
               "(operation counts) for speed claims.")

# ---------------------------------------------------------------------------
with tab2:
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for algo in ONLINE_ORDER:
            sub = timeline_df[timeline_df["Algorithm"] == algo]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["Request"], y=sub["Windowed OMR (%)"], mode="lines", name=algo,
                line=dict(color=STYLES[algo]["color"], dash=plotly_dash(algo),
                          width=3 if algo == "Size-Aware SIEVE" else 2)))
        _base_layout(fig, f"Object miss ratio over a sliding window of {window:,} requests", 430)
        fig.update_layout(hovermode="x unified", margin=dict(t=95))
        fig.update_xaxes(title="Request number")
        fig.update_yaxes(title="Windowed OMR", ticksuffix="%")
        show_chart(fig)
    with right:
        fig = go.Figure()
        pts = {a: (r["Byte Miss Ratio (%)"], r["Object Miss Ratio (%)"])
               for a, r in df.set_index("Algorithm").iterrows() if a in ONLINE_ORDER}
        xr = (max(v[0] for v in pts.values()) - min(v[0] for v in pts.values())) or 1
        yr = (max(v[1] for v in pts.values()) - min(v[1] for v in pts.values())) or 1
        labels, owner = {}, {}
        for a in ONLINE_ORDER:
            if a not in pts:
                continue
            for b in owner:
                if abs(pts[a][0] - pts[b][0]) < 0.03 * xr and abs(pts[a][1] - pts[b][1]) < 0.03 * yr:
                    labels[b] += " = " + a
                    labels[a] = ""
                    break
            else:
                owner[a] = True
                labels[a] = a
        for algo in ONLINE_ORDER:
            r = df[df["Algorithm"] == algo]
            if r.empty:
                continue
            r = r.iloc[0]
            fig.add_trace(go.Scatter(
                x=[r["Byte Miss Ratio (%)"]], y=[r["Object Miss Ratio (%)"]], mode="markers+text", name=algo,
                text=[labels.get(algo, algo)], textposition="middle right", textfont=dict(size=11, color=TEXT),
                marker=dict(size=13, color=STYLES[algo]["color"], symbol=plotly_marker(algo),
                            line=dict(width=1.5, color="white")),
                hovertemplate=f"{algo}<br>BMR %{{x:.2f}}%<br>OMR %{{y:.2f}}%<extra></extra>"))
        if offline:
            fig.add_trace(go.Scatter(
                x=[offline["bmr"]], y=[offline["omr"]], mode="markers+text", name=OFFLINE_LABEL,
                text=[OFFLINE_LABEL], textposition="bottom right", textfont=dict(size=11, color=TEXT_2),
                marker=dict(size=16, symbol="star", color=STYLES[OFFLINE_LABEL]["color"])))
        _base_layout(fig, "Object vs byte miss trade-off (bottom-left is better)", 430)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Byte miss ratio", ticksuffix="%")
        fig.update_yaxes(title="Object miss ratio", ticksuffix="%")
        show_chart(fig)

# ---------------------------------------------------------------------------
with tab3:
    left, right = st.columns([1.2, 1])
    with left:
        d = df.set_index("Algorithm").loc[[a for a in ONLINE_ORDER if a in set(df.Algorithm)]].reset_index()
        fig = go.Figure(go.Bar(
            x=d["Algorithm"], y=d["Ops / request"],
            marker=dict(color=[STYLES[a]["color"] for a in d["Algorithm"]], line=dict(color="white", width=2)),
            text=[f"{v:.2f}" for v in d["Ops / request"]], textposition="outside", cliponaxis=False,
            textfont=dict(color=TEXT)))
        _base_layout(fig, "Elementary operations per request (this run)", 360)
        fig.update_yaxes(title="Operations / request", range=[0, d["Ops / request"].max() * 1.2])
        fig.update_xaxes(tickangle=-12)
        show_chart(fig)
        st.caption("Operations = hash lookups, list pointer updates, SIEVE hand steps, and heap comparisons "
                   "(counted inside GreedyDual-Size's own binary heap). See complexity_analysis.py for the "
                   "growth with cache size.")
    with right:
        st.markdown("**Theoretical cost per request**")
        show_table(pd.DataFrame([
            {"Algorithm": "LRU", "Time": "O(1)", "Why": "hash map + move node to head"},
            {"Algorithm": "SIEVE", "Time": "O(1) amortized", "Why": "each hand step clears a bit set by an earlier hit, or evicts"},
            {"Algorithm": "Size-Aware SIEVE", "Time": "O(1) amortized", "Why": "O(1) running-median threshold, O(1) ghost FIFO, 2-bit tiered hand"},
            {"Algorithm": "GreedyDual-Size / GDSF", "Time": "O(log n)", "Why": "indexed binary min-heap update & pop"},
            {"Algorithm": "Offline bound", "Time": "offline", "Why": "needs the future; reference only"},
        ]))
        extra_cols = [c for c in ["Hand steps / eviction", "Heap comparisons / pop"] if c in df.columns]
        if extra_cols:
            st.markdown("**Measured in this run**")
            show_table(df[["Algorithm"] + extra_cols])

# ---------------------------------------------------------------------------
with tab4:
    st.caption(
        "Blue = small object (0/1 hits) · Yellow = large (> T, 0 hits) · "
        "Orange = large partially reused (1/2 hits, still evictable) · "
        "Green = protected (hits ≥ need, survives the hand) · ▼ = SIEVE eviction hand. "
        "Watch pdf_once_* (blocked by the ghost gate) and video_hot (needs 2 hits after admission to turn green)."
    )
    show_chart(build_animated_algorithm_figure())
