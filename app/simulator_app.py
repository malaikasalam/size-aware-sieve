import csv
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
from src.size_aware_sieve import SizeAwareSieveCache, AdaptiveSizeAwareSieveCache
from src.gds import GreedyDualSizeCache
from src.belady_min import BeladyMinCache
from src.workloads import (
    generate_cdn_mixed_workload,
    generate_zipf_variable_size,
    generate_scan_burst_workload,
)

st.set_page_config(
    page_title="Size-Aware SIEVE Visual Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        header[data-testid="stHeader"] { height: 2rem; background: transparent; }
        .block-container {
            padding-top: 1.2rem !important;
            padding-bottom: 0.5rem !important;
            padding-left: 1.4rem !important;
            padding-right: 1.4rem !important;
            max-width: 100% !important;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 6px 12px;
        }
        div[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.35rem !important; }
        div[data-testid="stTabs"] button {
            padding-top: 6px;
            padding-bottom: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_synthetic_trace(workload_choice: str, num_requests: int, seed: int) -> List[Tuple[str, int]]:
    if workload_choice == "CDN Mixed (Small Hot + Large One-Hits)":
        return generate_cdn_mixed_workload(num_requests=num_requests, seed=seed)
    if workload_choice == "Zipfian Variable-Size":
        return generate_zipf_variable_size(num_requests=num_requests, seed=seed)
    return generate_scan_burst_workload(num_requests=num_requests, seed=seed)


@st.cache_data(show_spinner=False)
def parse_uploaded_csv(file_bytes: bytes, max_requests: int) -> List[Tuple[str, int]]:
    text = file_bytes.decode("utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(text))
    trace: List[Tuple[str, int]] = []
    for i, row in enumerate(reader):
        if len(row) < 2:
            continue
        if i == 0:
            try:
                int(float(row[1].strip()))
            except ValueError:
                continue
        try:
            size = int(float(row[1].strip()))
            if size > 0:
                trace.append((row[0].strip(), size))
        except ValueError:
            continue
        if len(trace) >= max_requests:
            break
    return trace


@st.cache_data(show_spinner=False)
def run_simulation(
    trace: List[Tuple[str, int]],
    capacity_mb: int,
    threshold_pct: int,
    include_belady: bool,
):
    cap_bytes = capacity_mb * 1024 * 1024
    online_policies = [
        LRUCache(cap_bytes),
        SieveCache(cap_bytes),
        SizeAwareSieveCache(cap_bytes, size_threshold_ratio=threshold_pct / 100.0),
        AdaptiveSizeAwareSieveCache(cap_bytes, initial_ratio=threshold_pct / 100.0),
        GreedyDualSizeCache(cap_bytes),
    ]

    n = len(trace)
    step = max(1, n // 50)
    timeline_rows = []

    for p in online_policies:
        t0 = time.perf_counter()
        for idx, (k, sz) in enumerate(trace, start=1):
            p.access(k, sz)
            if idx % step == 0 or idx == n:
                timeline_rows.append(
                    {
                        "Request": idx,
                        "Algorithm": p.name,
                        "Object Miss Ratio (%)": round(p.object_misses / idx * 100, 2),
                        "Byte Miss Ratio (%)": round(p.byte_misses / p.total_bytes_requested * 100, 2),
                    }
                )
        p.elapsed_sec = time.perf_counter() - t0

    all_policies = list(online_policies)
    if include_belady:
        belady = BeladyMinCache(cap_bytes)
        belady.run_trace(trace)
        all_policies.append(belady)

    rows = []
    ghost_info = {"bypasses": 0, "admissions": 0, "threshold_kb": 0}
    for p in all_policies:
        s = p.get_stats()
        rows.append(
            {
                "Algorithm": s.name,
                "Object Miss Ratio (%)": round(s.object_miss_ratio * 100, 2),
                "Byte Miss Ratio (%)": round(s.byte_miss_ratio * 100, 2),
                "Object Hit Ratio (%)": round(s.object_hit_ratio * 100, 2),
                "Byte Hit Ratio (%)": round(s.byte_hit_ratio * 100, 2),
                "Evictions": s.evictions,
                "Runtime (ms)": round(s.elapsed_sec * 1000, 2),
                "Throughput (ops/s)": int(s.throughput_ops_sec),
            }
        )
        if type(p) is SizeAwareSieveCache:
            ghost_info = {
                "bypasses": p.ghost_bypasses,
                "admissions": p.ghost_admissions,
                "threshold_kb": round(p.threshold_bytes / 1024, 1),
            }

    return pd.DataFrame(rows), pd.DataFrame(timeline_rows), ghost_info


@st.cache_data(show_spinner=False)
def build_animated_algorithm_figure() -> go.Figure:
    trace = [
        ("css_main", 20),
        ("api_user", 20),
        ("js_app", 20),
        ("img_logo", 20),
        ("css_main", 20),
        ("pdf_once_1", 60),
        ("pdf_once_2", 60),
        ("api_user", 20),
        ("js_app", 20),
        ("video_hot", 50),
        ("video_hot", 50),
        ("video_hot", 50),
        ("css_main", 20),
        ("pdf_once_3", 70),
        ("api_user", 20),
    ]

    cap = 100
    threshold = 30
    max_slots = 6

    sa = SizeAwareSieveCache(capacity_bytes=cap, size_threshold_ratio=0.30, ghost_max_entries=6)
    lru = LRUCache(capacity_bytes=cap)

    def extract_state(step_idx: int, event_text: str):
        sa_slots = []
        hand_x = None
        cursor = 0
        curr = sa.head
        while curr is not None and len(sa_slots) < max_slots:
            if curr is sa.hand:
                hand_x = cursor + curr.size / 2.0
            color = "#16a34a" if curr.visited else ("#f59e0b" if curr.size > threshold else "#2563eb")
            sa_slots.append(
                {
                    "base": cursor,
                    "width": curr.size,
                    "label": f"<b>{curr.key}</b><br>{curr.size}K · v={int(curr.visited)}",
                    "hover": f"{curr.key} | Size: {curr.size} KB | Visited: {int(curr.visited)}",
                    "color": color,
                }
            )
            cursor += curr.size
            curr = curr.next

        if hand_x is None and sa_slots:
            last = sa_slots[-1]
            hand_x = last["base"] + last["width"] / 2.0

        while len(sa_slots) < max_slots:
            sa_slots.append({"base": 0, "width": 0, "label": "", "hover": "", "color": "rgba(0,0,0,0)"})

        lru_slots = []
        cursor = 0
        curr = lru.head
        while curr is not None and len(lru_slots) < max_slots:
            color = "#dc2626" if curr.size > threshold else "#64748b"
            lru_slots.append(
                {
                    "base": cursor,
                    "width": curr.size,
                    "label": f"<b>{curr.key}</b><br>{curr.size}K",
                    "hover": f"{curr.key} | Size: {curr.size} KB",
                    "color": color,
                }
            )
            cursor += curr.size
            curr = curr.next

        while len(lru_slots) < max_slots:
            lru_slots.append({"base": 0, "width": 0, "label": "", "hover": "", "color": "rgba(0,0,0,0)"})

        ghost_list = [k for k in sa.ghost_queue if k in sa.ghost_set]
        ghost_str = ", ".join(ghost_list) if ghost_list else "Empty"

        return {
            "step": step_idx,
            "event": event_text,
            "sa_slots": sa_slots,
            "lru_slots": lru_slots,
            "hand_x": hand_x if hand_x is not None else -20,
            "hand_visible": hand_x is not None,
            "ghost_str": ghost_str,
            "sa_hits": sa.object_hits,
            "lru_hits": lru.object_hits,
            "sa_evictions": sa.evictions,
            "lru_evictions": lru.evictions,
        }

    snapshots = [extract_state(0, "Step 0: Empty Cache (Capacity = 100 KB | Size Threshold = 30 KB)")]

    for idx, (key, size) in enumerate(trace, start=1):
        prev_byp = sa.ghost_bypasses
        prev_adm = sa.ghost_admissions

        sa_hit = sa.access(key, size)
        lru_hit = lru.access(key, size)

        if sa_hit:
            sa_msg = "HIT (visited = 1)"
        elif sa.ghost_bypasses > prev_byp:
            sa_msg = "BLOCKED BY GHOST GATE (>30 KB)"
        elif sa.ghost_admissions > prev_adm:
            sa_msg = "GHOST-VERIFIED ADMISSION"
        else:
            sa_msg = "ADMITTED (≤30 KB)"

        lru_msg = "HIT" if lru_hit else "MISS (Placed at Front)"
        event = f"Step {idx}: <b>{key} ({size} KB)</b> — SA-SIEVE: <b>{sa_msg}</b> | LRU: <b>{lru_msg}</b>"
        snapshots.append(extract_state(idx, event))

    max_hits = max(s["sa_hits"] for s in snapshots)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.60, 0.40],
        vertical_spacing=0.38,
        subplot_titles=(
            "Live RAM Buffer Allocation (0 – 100 KB)",
            "Cumulative Cache Hits & Evictions Race",
        ),
    )

    s0 = snapshots[0]

    for i in range(max_slots):
        sl = s0["sa_slots"][i]
        fig.add_trace(
            go.Bar(
                y=[1.0],
                x=[sl["width"]],
                base=[sl["base"]],
                width=0.62,
                orientation="h",
                marker=dict(color=sl["color"], line=dict(color="#ffffff", width=1.5)),
                text=[sl["label"]],
                hovertext=[sl["hover"]],
                hoverinfo="text",
                textposition="inside",
                insidetextanchor="middle",
                textangle=0,
                constraintext="none",
                textfont=dict(color="white", size=12),
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    for i in range(max_slots):
        sl = s0["lru_slots"][i]
        fig.add_trace(
            go.Bar(
                y=[0.0],
                x=[sl["width"]],
                base=[sl["base"]],
                width=0.62,
                orientation="h",
                marker=dict(color=sl["color"], line=dict(color="#ffffff", width=1.5)),
                text=[sl["label"]],
                hovertext=[sl["hover"]],
                hoverinfo="text",
                textposition="inside",
                insidetextanchor="middle",
                textangle=0,
                constraintext="none",
                textfont=dict(color="white", size=12),
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[s0["hand_x"]],
            y=[1.40],
            mode="markers+text",
            marker=dict(symbol="triangle-down", size=12, color="#dc2626"),
            text=["HAND"],
            textposition="top center",
            textfont=dict(color="#dc2626", size=10, family="monospace"),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=["Classic LRU", "Size-Aware SIEVE"],
            x=[s0["lru_hits"], s0["sa_hits"]],
            width=0.52,
            orientation="h",
            marker=dict(color=["#64748b", "#2563eb"]),
            text=[
                f"{s0['lru_hits']} hits · {s0['lru_evictions']} evict",
                f"{s0['sa_hits']} hits · {s0['sa_evictions']} evict",
            ],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    frames = []
    slider_steps = []

    for snap in snapshots:
        frame_data = []
        for i in range(max_slots):
            sl = snap["sa_slots"][i]
            frame_data.append(
                go.Bar(
                    x=[sl["width"]],
                    base=[sl["base"]],
                    marker=dict(color=sl["color"], line=dict(color="#ffffff", width=1.5)),
                    text=[sl["label"]],
                    hovertext=[sl["hover"]],
                )
            )
        for i in range(max_slots):
            sl = snap["lru_slots"][i]
            frame_data.append(
                go.Bar(
                    x=[sl["width"]],
                    base=[sl["base"]],
                    marker=dict(color=sl["color"], line=dict(color="#ffffff", width=1.5)),
                    text=[sl["label"]],
                    hovertext=[sl["hover"]],
                )
            )
        frame_data.append(
            go.Scatter(
                x=[snap["hand_x"] if snap["hand_visible"] else -20],
                y=[1.40],
            )
        )
        frame_data.append(
            go.Bar(
                x=[snap["lru_hits"], snap["sa_hits"]],
                text=[
                    f"{snap['lru_hits']} hits · {snap['lru_evictions']} evict",
                    f"{snap['sa_hits']} hits · {snap['sa_evictions']} evict",
                ],
            )
        )

        frame_name = str(snap["step"])
        frames.append(
            go.Frame(
                name=frame_name,
                data=frame_data,
                layout=go.Layout(
                    title_text=(
                        f"{snap['event']} &nbsp;|&nbsp; "
                        f"<span style='font-size:12px;color:#475569;'>"
                        f"Ghost Gate Keys (0 KB RAM): [{snap['ghost_str']}]</span>"
                    )
                ),
            )
        )

        slider_steps.append(
            {
                "args": [[frame_name], {"frame": {"duration": 500, "redraw": True}, "mode": "immediate"}],
                "label": f"S{snap['step']}",
                "method": "animate",
            }
        )

    fig.frames = frames

    fig.update_layout(
        template="plotly_white",
        height=550,
        barmode="overlay",
        margin=dict(l=135, r=40, t=75, b=95),
        title=dict(
            text=(
                f"{s0['event']} &nbsp;|&nbsp; "
                f"<span style='font-size:12px;color:#475569;'>"
                f"Ghost Gate Keys (0 KB RAM): [{s0['ghost_str']}]</span>"
            ),
            y=0.96,
            x=0.01,
            xanchor="left",
            font=dict(size=13.5),
        ),
        xaxis=dict(range=[0, 102], title="Cache Memory Used (KB)", showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(
            tickmode="array",
            tickvals=[0.0, 1.0],
            ticktext=["Classic LRU", "Size-Aware SIEVE"],
            range=[-0.48, 1.92],
            showgrid=False,
        ),
        xaxis2=dict(
            range=[0, max_hits + 3.0],
            title="Total Object Hits",
            showgrid=True,
            gridcolor="#f1f5f9",
        ),
        yaxis2=dict(showgrid=False),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": -0.22,
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 950, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 300},
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.16,
                "len": 0.84,
                "y": -0.20,
                "currentvalue": {"prefix": "Step: ", "visible": True, "xanchor": "right"},
                "steps": slider_steps,
            }
        ],
    )
    return fig


# --- Top Compact Header & Full-Width Control Bar ---
st.markdown(
    "<h3 style='margin: 0 0 0.4rem 0;'>Size-Aware SIEVE — Cache Eviction Visual Analytics</h3>",
    unsafe_allow_html=True,
)

ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([1.25, 2.1, 1.25, 1.25, 1.25, 1.1])

with ctrl1:
    source_mode = st.selectbox("Source", ["Synthetic", "CSV Upload"])

uploaded_file = None
workload_choice = "CDN Mixed (Small Hot + Large One-Hits)"
with ctrl2:
    if source_mode == "Synthetic":
        workload_choice = st.selectbox(
            "Workload Scenario",
            [
                "CDN Mixed (Small Hot + Large One-Hits)",
                "Zipfian Variable-Size",
                "Sequential Scan Bursts",
            ],
        )
    else:
        uploaded_file = st.file_uploader("Upload CSV (key, size_bytes)", type=["csv"], label_visibility="collapsed")

with ctrl3:
    num_requests = st.slider("Requests", 2_000, 25_000, 5_000, step=1_000)

with ctrl4:
    capacity_mb = st.slider("Cache (MB)", 1, 50, 10)

with ctrl5:
    threshold_pct = st.slider("Threshold (%)", 1, 20, 5)

with ctrl6:
    st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
    include_belady = st.checkbox("Belady's MIN", value=True)

if source_mode == "CSV Upload":
    if uploaded_file is None:
        st.info("Select a CSV file (`object_key, size_bytes`) in the top bar to run the simulation.")
        st.stop()
    trace = parse_uploaded_csv(uploaded_file.getvalue(), num_requests)
    if not trace:
        st.error("Could not parse valid `(key, size_bytes)` rows from the uploaded CSV.")
        st.stop()
else:
    trace = get_synthetic_trace(workload_choice, num_requests, seed=42)

with st.spinner("Computing analytics..."):
    df, timeline_df, ghost_info = run_simulation(trace, capacity_mb, threshold_pct, include_belady)

# Compact KPI Strip
lru_row = df[df["Algorithm"] == "LRU"].iloc[0]
sa_row = df[df["Algorithm"] == "Size-Aware SIEVE"].iloc[0]
omr_diff = round(sa_row["Object Miss Ratio (%)"] - lru_row["Object Miss Ratio (%)"], 2)
bmr_diff = round(sa_row["Byte Miss Ratio (%)"] - lru_row["Byte Miss Ratio (%)"], 2)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Size-Aware OMR", f"{sa_row['Object Miss Ratio (%)']}%", f"{omr_diff:+}% vs LRU", delta_color="inverse")
k2.metric("Size-Aware BMR", f"{sa_row['Byte Miss Ratio (%)']}%", f"{bmr_diff:+}% vs LRU", delta_color="inverse")
k3.metric("Large One-Hits Blocked", f"{ghost_info['bypasses']:,}", f"Threshold: {ghost_info['threshold_kb']} KB", delta_color="off")
k4.metric("Ghost-Verified Admissions", f"{ghost_info['admissions']:,}", f"{len(trace):,} requests", delta_color="off")

tab1, tab2, tab3 = st.tabs([
    "Interactive Benchmark Charts",
    "Miss Ratio & Frontier Analysis",
    "Animated Algorithm Demo",
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        max_miss = max(df["Object Miss Ratio (%)"].max(), df["Byte Miss Ratio (%)"].max(), 10)
        fig_miss = go.Figure()
        fig_miss.add_trace(
            go.Bar(
                name="Object Miss (%)",
                x=df["Algorithm"],
                y=df["Object Miss Ratio (%)"],
                marker_color="#2563eb",
                text=df["Object Miss Ratio (%)"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_miss.add_trace(
            go.Bar(
                name="Byte Miss (%)",
                x=df["Algorithm"],
                y=df["Byte Miss Ratio (%)"],
                marker_color="#0ea5e9",
                text=df["Byte Miss Ratio (%)"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_miss.update_layout(
            title=dict(text="Object vs. Byte Miss Ratio (Lower is Better)", y=0.95, x=0.01),
            barmode="group",
            template="plotly_white",
            height=290,
            margin=dict(l=30, r=20, t=60, b=45),
            xaxis=dict(tickangle=-12),
            yaxis=dict(range=[0, max_miss * 1.25], title="Miss Ratio (%)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_miss, use_container_width=True)

    with c2:
        max_evict = max(df["Evictions"].max(), 10)
        fig_evict = go.Figure(
            go.Bar(
                x=df["Algorithm"],
                y=df["Evictions"],
                marker_color=[
                    "#dc2626" if a == "LRU" else "#16a34a" if "Size-Aware" in a or "Adaptive" in a else "#64748b"
                    for a in df["Algorithm"]
                ],
                text=df["Evictions"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_evict.update_layout(
            title=dict(text="Total Cache Evictions / RAM Churn (Lower is Better)", y=0.95, x=0.01),
            template="plotly_white",
            height=290,
            margin=dict(l=30, r=20, t=60, b=45),
            xaxis=dict(tickangle=-12),
            yaxis=dict(range=[0, max_evict * 1.25], title="Evictions"),
        )
        st.plotly_chart(fig_evict, use_container_width=True)

    tbl_col, btn_col = st.columns([6, 1])
    with tbl_col:
        st.dataframe(df, use_container_width=True, hide_index=True, height=215)
    with btn_col:
        st.download_button(
            label="Export CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cache_simulation_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab2:
    c_left, c_right = st.columns(2)
    with c_left:
        fig_line = go.Figure()
        for algo in timeline_df["Algorithm"].unique():
            sub = timeline_df[timeline_df["Algorithm"] == algo]
            fig_line.add_trace(
                go.Scatter(
                    x=sub["Request"],
                    y=sub["Object Miss Ratio (%)"],
                    mode="lines",
                    name=algo,
                    line=dict(width=3 if "Size-Aware" in algo else 2),
                )
            )
        fig_line.update_layout(
            title=dict(text="Rolling Object Miss Ratio (%) Over Time", y=0.96, x=0.01),
            xaxis_title="Request Number",
            yaxis_title="Object Miss Ratio (%)",
            template="plotly_white",
            height=410,
            margin=dict(l=35, r=20, t=80, b=45),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with c_right:
        online_df = df[df["Algorithm"] != "Belady's MIN"].sort_values("Throughput (ops/s)").reset_index(drop=True)
        staggered_positions = ["top right", "bottom center", "top left", "bottom right", "top center"]
        positions = [staggered_positions[i % len(staggered_positions)] for i in range(len(online_df))]

        min_tp = online_df["Throughput (ops/s)"].min()
        max_tp = online_df["Throughput (ops/s)"].max()
        min_omr = online_df["Object Miss Ratio (%)"].min()
        max_omr = online_df["Object Miss Ratio (%)"].max()

        fig_scatter = go.Figure(
            go.Scatter(
                x=online_df["Throughput (ops/s)"],
                y=online_df["Object Miss Ratio (%)"],
                mode="markers+text",
                text=online_df["Algorithm"],
                textposition=positions,
                textfont=dict(size=11),
                marker=dict(
                    size=online_df["Byte Hit Ratio (%)"] * 0.45 + 14,
                    color=[
                        "#2563eb" if "SIEVE" in a else "#dc2626" if a == "LRU" else "#f59e0b"
                        for a in online_df["Algorithm"]
                    ],
                    line=dict(width=1.5, color="#1e293b"),
                ),
            )
        )
        fig_scatter.update_layout(
            title=dict(text="Speed vs. Accuracy Frontier (Bottom-Right = Ideal)", y=0.96, x=0.01),
            xaxis=dict(
                title="Throughput (Requests / Sec — Faster →)",
                range=[min_tp * 0.72, max_tp * 1.24],
            ),
            yaxis=dict(
                title="Object Miss Ratio (% — Lower is Better ↓)",
                range=[max(0, min_omr - 8), max_omr + 10],
            ),
            template="plotly_white",
            height=410,
            margin=dict(l=35, r=25, t=80, b=45),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.caption(
        "Color Legend: Blue = Unvisited (v=0) | Green = Reused (v=1) | Amber = Ghost-Verified Large File | "
        "Red = Large One-Hit Pollution in LRU | Red Triangle = SIEVE Eviction Hand"
    )
    anim_fig = build_animated_algorithm_figure()
    st.plotly_chart(anim_fig, use_container_width=True)
