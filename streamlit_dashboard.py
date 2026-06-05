"""
ISESS — Smart Examination Surveillance Dashboard (Demo / Env B)
================================================================
Standalone Streamlit app with fake data for presentations.
No camera or database required. All state lives in st.session_state.

Run:  streamlit run streamlit_dashboard.py

Dependencies: streamlit, pandas, plotly
"""

from __future__ import annotations

import datetime as dt
import random
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ISESS — Surveillance Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "ISESS Demo — Integrated Smart Examination Surveillance System (Monitoring / Env B).",
    },
)

# ---------------------------------------------------------------------------
# Constants & fake master data
# ---------------------------------------------------------------------------
SESSION_ID_DEFAULT = "ISESS-MON-20260411-ENVB"
SUBJECT_DEFAULT = "CS401 — Design & Analysis of Algorithms (End Semester)"

EVENT_DEFS: dict[str, tuple[str, str]] = {
    "PHONE_DETECTED": ("High", "📱"),
    "HEAD_TURN_LONG": ("Medium", "↔️"),
    "LAP_LOOK": ("Low", "👀"),
    "HEAD_TURN_PATTERN": ("Medium", "🔁"),
    "LAPTOP_DETECTED":  ("High", "📱"),
}

SEVERITY_ORDER = {"High": 3, "Medium": 2, "Low": 1}

STUDENTS_RAW: list[dict[str, str]] = [
    {"roll_no": "CS2101", "name": "Arjun Mehta", "seat_no": "A1"},
    {"roll_no": "CS2102", "name": "Priya Sharma", "seat_no": "A3"},
    {"roll_no": "CS2103", "name": "Rahul Verma", "seat_no": "A5"},
    {"roll_no": "CS2104", "name": "Ananya Iyer", "seat_no": "B2"},
    {"roll_no": "CS2105", "name": "Karan Singh", "seat_no": "B4"},
    {"roll_no": "CS2106", "name": "Neha Kapoor", "seat_no": "C1"},
    {"roll_no": "CS2107", "name": "Dev Patel", "seat_no": "C3"},
    {"roll_no": "CS2108", "name": "Sneha Reddy", "seat_no": "D2"},
    {"roll_no": "CS2109", "name": "Aditya Nair", "seat_no": "D5"},
    {"roll_no": "CS2110", "name": "Ishita Bose", "seat_no": "E3"},
]

# 5×5 grid: rows A–E, cols 1–5
GRID_ROWS = list("ABCDE")
GRID_COLS = list(range(1, 6))

PLACEHOLDER_CAM = (
    "https://images.unsplash.com/photo-1587825140708-dfaf72ae4b04?"
    "w=800&q=80"
)  # still frame — server / NOC aesthetic
# Short looping clip (public CDN); if it fails to load, swap to PLACEHOLDER_CAM only.
PLACEHOLDER_CAM_GIF = (
    ""
)
PLACEHOLDER_HEADER = (
    "https://images.unsplash.com/photo-1451187580459-43490279c0fa?"
    "w=1600&q=80"
)


def _now() -> dt.datetime:
    return dt.datetime.now()


def _fmt_ts(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


def severity_color(sev: str) -> str:
    return {"High": "#e53935", "Medium": "#fb8c00", "Low": "#fdd835"}.get(sev, "#9e9e9e")


def severity_badge_html(sev: str) -> str:
    """Inline HTML badge for incident cards."""
    colors = {
        "High": ("#ffebee", "#c62828", "HIGH"),
        "Medium": ("#fff3e0", "#ef6c00", "MED"),
        "Low": ("#fffde7", "#f9a825", "LOW"),
    }
    bg, fg, short = colors.get(sev, ("#f5f5f5", "#616161", sev[:3].upper()))
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 10px;border-radius:999px;'
        f'font-size:0.72rem;font-weight:700;letter-spacing:0.06em;border:1px solid {fg}33;">'
        f"{short}</span>"
    )


def fake_confidence() -> float:
    return round(random.uniform(0.86, 0.995), 3)


def fake_liveness_ok() -> bool:
    return random.random() > 0.07


def build_initial_incidents(students: list[dict[str, str]], n: int = 28) -> list[dict[str, Any]]:
    """Generate a realistic mix of past incidents for demo."""
    events = list(EVENT_DEFS.keys())
    weights = [0.20, 0.20, 0.22, 0.22, 0.16]  # sums ~1
    base = _now() - dt.timedelta(hours=2, minutes=40)
    out: list[dict[str, Any]] = []
    for i in range(n):
        stu = random.choice(students)
        ev = random.choices(events, weights=weights, k=1)[0]
        sev = EVENT_DEFS[ev][0]
        # Risk score correlates somewhat with severity
        if sev == "High":
            score = random.uniform(72, 96)
        elif sev == "Medium":
            score = random.uniform(45, 78)
        else:
            score = random.uniform(18, 52)
        ts = base + dt.timedelta(minutes=random.randint(0, 160), seconds=random.randint(0, 59))
        out.append(
            {
                "roll_no": stu["roll_no"],
                "name": stu["name"],
                "seat_no": stu["seat_no"],
                "event_type": ev,
                "severity": sev,
                "total_score": round(score, 1),
                "timestamp": ts,
                "confidence": fake_confidence(),
                "liveness_ok": fake_liveness_ok(),
            }
        )
    out.sort(key=lambda x: x["timestamp"], reverse=True)
    return out


def incidents_to_df(incidents: list[dict[str, Any]]) -> pd.DataFrame:
    if not incidents:
        return pd.DataFrame(
            columns=[
                "roll_no",
                "name",
                "seat_no",
                "event_type",
                "severity",
                "total_score",
                "timestamp",
                "confidence",
                "liveness_ok",
            ]
        )
    df = pd.DataFrame(incidents)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def attendance_df(students: list[dict[str, str]], present_rolls: set[str]) -> pd.DataFrame:
    rows = []
    for s in students:
        rows.append(
            {
                "roll_no": s["roll_no"],
                "name": s["name"],
                "seat_no": s["seat_no"],
                "status": "Present" if s["roll_no"] in present_rolls else "Absent",
                "check_in": _fmt_ts(_now() - dt.timedelta(minutes=random.randint(30, 120)))
                if s["roll_no"] in present_rolls
                else "—",
            }
        )
    return pd.DataFrame(rows)


def seat_risk_map(incidents: list[dict[str, Any]]) -> dict[str, str]:
    """
    Map seat_no -> risk level for grid coloring.
    Priority: any High -> red; else Medium -> orange; else Low -> yellow; else green.
    """
    df = incidents_to_df(incidents)
    if df.empty:
        return {}
    seat_level: dict[str, int] = {}
    for _, row in df.iterrows():
        seat = str(row["seat_no"])
        sev = str(row["severity"])
        lvl = SEVERITY_ORDER.get(sev, 0)
        seat_level[seat] = max(seat_level.get(seat, 0), lvl)
    risk_label: dict[str, str] = {}
    for seat, lvl in seat_level.items():
        if lvl >= 3:
            risk_label[seat] = "high"
        elif lvl == 2:
            risk_label[seat] = "medium"
        else:
            risk_label[seat] = "low"
    return risk_label


def apply_theme_css(theme: str) -> None:
    """Inject variables + component overrides for light/dark."""
    if theme == "dark":
        bg = "#0e1117"
        card = "#161b22"
        text = "#e6edf3"
        muted = "#8b949e"
        border = "#30363d"
        accent = "#58a6ff"
    else:
        bg = "#f6f8fb"
        card = "#ffffff"
        text = "#1a1a2e"
        muted = "#5c6370"
        border = "#e1e4e8"
        accent = "#0969da"

    st.markdown(
        f"""
        <style>
        :root {{
            --isess-bg: {bg};
            --isess-card: {card};
            --isess-text: {text};
            --isess-muted: {muted};
            --isess-border: {border};
            --isess-accent: {accent};
        }}
        html, body, [data-testid="stAppViewContainer"] {{
            background-color: var(--isess-bg) !important;
            color: var(--isess-text);
        }}
        [data-testid="stHeader"] {{
            background: rgba(0,0,0,0) !important;
        }}
        .isess-hero {{
            position: relative;
            border-radius: 14px;
            overflow: hidden;
            margin-bottom: 1rem;
            border: 1px solid var(--isess-border);
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
        }}
        .isess-hero img {{
            width: 100%;
            height: 140px;
            object-fit: cover;
            opacity: 0.35;
            display: block;
        }}
        .isess-hero-overlay {{
            position: absolute;
            inset: 0;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: 1rem 1.5rem;
            background: linear-gradient(105deg, var(--isess-card)ee 0%, var(--isess-card)99 55%, transparent 100%);
        }}
        .isess-title {{
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: var(--isess-text);
        }}
        .isess-sub {{
            color: var(--isess-muted);
            font-size: 0.95rem;
            margin-top: 0.35rem;
        }}
        .isess-metric-box {{
            background: var(--isess-card);
            border: 1px solid var(--isess-border);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        .isess-card-incident {{
            background: var(--isess-card);
            border: 1px solid var(--isess-border);
            border-left: 4px solid var(--bar, #ccc);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }}
        div[data-testid="stMetricValue"] {{
            color: var(--isess-text) !important;
        }}
        .footer-demo {{
            text-align: center;
            color: var(--isess-muted);
            font-size: 0.8rem;
            padding: 1.5rem 0 0.5rem;
            border-top: 1px solid var(--isess-border);
            margin-top: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "initialized" not in st.session_state:
        st.session_state.initialized = True
        st.session_state.theme = "dark"
        st.session_state.session_id = SESSION_ID_DEFAULT
        st.session_state.subject = SUBJECT_DEFAULT
        st.session_state.students = [dict(s) for s in STUDENTS_RAW]
        # 8–9 present: leave 1–2 absent for realism
        rolls = [s["roll_no"] for s in st.session_state.students]
        absent = random.sample(rolls, k=2)
        st.session_state.present_rolls = set(r for r in rolls if r not in absent)
        st.session_state.incidents = build_initial_incidents(st.session_state.students)
        st.session_state.selected_seat = None
        st.session_state.auto_refresh = False
        st.session_state.search_query = ""
        st.session_state._refresh_nonce = 0


def reset_demo_data() -> None:
    st.session_state.students = [dict(s) for s in STUDENTS_RAW]
    rolls = [s["roll_no"] for s in st.session_state.students]
    absent = random.sample(rolls, k=2)
    st.session_state.present_rolls = set(r for r in rolls if r not in absent)
    st.session_state.incidents = build_initial_incidents(st.session_state.students)
    st.session_state.selected_seat = None
    st.session_state._refresh_nonce = st.session_state.get("_refresh_nonce", 0) + 1


def add_fake_incident(roll_no: str, event_type: str) -> None:
    students = st.session_state.students
    stu = next((s for s in students if s["roll_no"] == roll_no), None)
    if not stu:
        return
    sev = EVENT_DEFS[event_type][0]
    if sev == "High":
        score = random.uniform(78, 98)
    elif sev == "Medium":
        score = random.uniform(48, 82)
    else:
        score = random.uniform(22, 55)
    new = {
        "roll_no": stu["roll_no"],
        "name": stu["name"],
        "seat_no": stu["seat_no"],
        "event_type": event_type,
        "severity": sev,
        "total_score": round(score, 1),
        "timestamp": _now(),
        "confidence": fake_confidence(),
        "liveness_ok": fake_liveness_ok(),
    }
    st.session_state.incidents.insert(0, new)
    # Keep session list bounded for smooth UI during long demos
    if len(st.session_state.incidents) > 220:
        st.session_state.incidents = st.session_state.incidents[:220]


def maybe_inject_ambient_incident() -> None:
    """Rare low-severity tick for ‘live’ feel on auto-refresh."""
    if random.random() < 0.35:
        roll = random.choice([s["roll_no"] for s in st.session_state.students])
        ev = random.choice(["LAP_LOOK", "SUSPICIOUS_PAPER", "HEAD_TURN_LONG"])
        add_fake_incident(roll, ev)


# ---------------------------------------------------------------------------
# Fragment support (Streamlit >= 1.33): smoother auto-refresh
# ---------------------------------------------------------------------------
_HAS_FRAGMENT = hasattr(st, "fragment")


def _fragment_run_every_sec() -> int:
    """4–8s cadence; stable per ‘cycle’ using session nonce hash."""
    n = st.session_state.get("_refresh_nonce", 0)
    rng = random.Random(n + int(time.time()) // 30)
    return rng.randint(4, 8)


def render_sidebar() -> None:
    st.sidebar.markdown("### 🎛️ Control Room")
    st.session_state.theme = st.sidebar.radio(
        "Theme",
        options=["dark", "light"],
        horizontal=True,
        index=0 if st.session_state.theme == "dark" else 1,
    )
    st.session_state.session_id = st.sidebar.text_input(
        "Session ID",
        value=st.session_state.session_id,
        help="Displayed on the dashboard header.",
    )
    st.session_state.subject = st.sidebar.text_input(
        "Subject",
        value=st.session_state.subject,
    )

    st.sidebar.divider()
    st.sidebar.markdown("#### 🔍 Search")
    st.session_state.search_query = st.sidebar.text_input(
        "Filter students / incidents",
        value=st.session_state.search_query,
        placeholder="Name, roll, seat, event…",
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("#### ⚡ Simulate event")
    student_labels = [f"{s['name']} ({s['roll_no']})" for s in st.session_state.students]
    roll_by_label = {lbl: s["roll_no"] for lbl, s in zip(student_labels, st.session_state.students)}
    pick_lbl = st.sidebar.selectbox("Student", options=student_labels)
    ev_pick = st.sidebar.selectbox("Event type", options=list(EVENT_DEFS.keys()))
    if st.sidebar.button("Trigger fake incident", type="primary", use_container_width=True):
        add_fake_incident(roll_by_label[pick_lbl], ev_pick)
        st.toast("Incident logged to feed & analytics.", icon="✅")
        st.rerun()

    st.sidebar.divider()
    st.session_state.auto_refresh = st.sidebar.toggle(
        "Auto-refresh (live simulation)",
        value=st.session_state.auto_refresh,
        help="Refreshes the dashboard every 4–8 seconds. Turn off to interact without interruption.",
    )
    if st.sidebar.button("Reset demo data", use_container_width=True):
        reset_demo_data()
        st.toast("Demo data reset.", icon="🔄")
        st.rerun()

    st.sidebar.caption(
        "ISESS Env B · Monitoring · Demo dataset only."
    )


def filter_incidents(incidents: list[dict[str, Any]], q: str) -> list[dict[str, Any]]:
    q = (q or "").strip().lower()
    if not q:
        return incidents
    out = []
    for inc in incidents:
        blob = " ".join(
            str(inc.get(k, ""))
            for k in ("roll_no", "name", "seat_no", "event_type", "severity")
        ).lower()
        if q in blob:
            out.append(inc)
    return out


def render_metrics(df_inc: pd.DataFrame, present_n: int) -> None:
    high_n = int((df_inc["severity"] == "High").sum()) if not df_inc.empty else 0
    total_inc = len(df_inc)
    avg_risk = float(df_inc["total_score"].mean()) if not df_inc.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="isess-metric-box">', unsafe_allow_html=True)
        st.metric("Total students present", present_n, delta=None)
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="isess-metric-box">', unsafe_allow_html=True)
        st.metric("Total incidents today", total_inc)
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="isess-metric-box">', unsafe_allow_html=True)
        st.metric(
            "High severity alerts",
            high_n,
            delta=None,
            delta_color="inverse",
        )
        st.markdown(
            f"<p style='color:#e53935;font-size:0.8rem;margin-top:-8px;font-weight:600;'>🔴 Live priority</p>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="isess-metric-box">', unsafe_allow_html=True)
        st.metric("Average risk score", f"{avg_risk:.1f}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_incident_feed(incidents: list[dict[str, Any]]) -> None:
    st.markdown("### 📡 Live incidents feed")
    st.caption(
        "Latest 10 events · 🔴 High · 🟠 Medium · 🟡 Low · model confidence & liveness"
    )

    top = incidents[:10]
    if not top:
        st.info("No incidents match your filter.")
        return

    for inc in top:
        bar = severity_color(inc["severity"])
        emoji = EVENT_DEFS.get(inc["event_type"], ("", "⚠️"))[1]
        liv = inc.get("liveness_ok", True)
        liv_html = (
            "<span style='color:#2e7d32;font-weight:600;'>● Liveness OK</span>"
            if liv
            else "<span style='color:#c62828;font-weight:600;'>● Liveness review</span>"
        )
        conf = inc.get("confidence", 0.0)
        ts = inc["timestamp"]
        ts_str = ts.strftime("%H:%M:%S") if hasattr(ts, "strftime") else str(ts)

        st.markdown(
            f"""
            <div class="isess-card-incident" style="--bar: {bar};">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;">
                    <div>
                        <strong style="font-size:1.05rem;">{inc['name']}</strong>
                        <span style="color:var(--isess-muted,#888);"> · {inc['roll_no']}</span>
                        <div style="margin-top:4px;font-size:0.88rem;">
                            Seat <b>{inc['seat_no']}</b> · {emoji} <b>{inc['event_type'].replace('_', ' ')}</b>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        {severity_badge_html(inc['severity'])}
                        <div style="margin-top:6px;font-size:0.85rem;">Risk: <b>{inc['total_score']}</b></div>
                        <div style="font-size:0.78rem;opacity:0.9;">{ts_str}</div>
                    </div>
                </div>
                <div style="margin-top:8px;font-size:0.78rem;display:flex;gap:12px;flex-wrap:wrap;">
                    <span>Confidence: <b>{conf:.1%}</b></span>
                    <span>{liv_html}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def plotly_template(theme: str) -> str:
    return "plotly_dark" if theme == "dark" else "plotly_white"


def render_charts(df_inc: pd.DataFrame, theme: str) -> None:
    tpl = plotly_template(theme)
    trans = dict(duration=450, easing="cubic-in-out")

    if df_inc.empty:
        st.info("No incident data for charts.")
        return

    # Pie: incidents by severity
    sev_counts = df_inc["severity"].value_counts().reset_index()
    sev_counts.columns = ["severity", "count"]
    fig_pie = px.pie(
        sev_counts,
        names="severity",
        values="count",
        title="Incidents by severity",
        color="severity",
        color_discrete_map={"High": "#e53935", "Medium": "#fb8c00", "Low": "#fdd835"},
        hole=0.45,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(
        template=tpl,
        margin=dict(t=40, b=20, l=20, r=20),
        height=320,
        transition=trans,
        title_font_size=15,
    )
    st.plotly_chart(fig_pie, use_container_width=True, key="pie_sev")

    # Bar: top students by risk (max score)
    by_student = (
        df_inc.groupby(["name", "roll_no"], as_index=False)["total_score"]
        .max()
        .sort_values("total_score", ascending=False)
        .head(8)
    )
    fig_bar = px.bar(
        by_student,
        x="total_score",
        y="name",
        orientation="h",
        title="Top students by peak risk score",
        labels={"total_score": "Peak risk", "name": "Student"},
        color="total_score",
        color_continuous_scale=["#43a047", "#fdd835", "#e53935"],
    )
    fig_bar.update_layout(
        template=tpl,
        margin=dict(t=40, b=40, l=20, r=20),
        height=360,
        yaxis=dict(autorange="reversed"),
        transition=trans,
        title_font_size=15,
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True, key="bar_risk")

    # Histogram: distribution of scores
    fig_hist = px.histogram(
        df_inc,
        x="total_score",
        nbins=18,
        title="Distribution of risk scores",
        labels={"total_score": "Risk score", "count": "Count"},
        color_discrete_sequence=["#1e88e5"],
    )
    fig_hist.update_layout(
        template=tpl,
        margin=dict(t=40, b=40, l=20, r=20),
        height=300,
        bargap=0.08,
        transition=trans,
        title_font_size=15,
    )
    st.plotly_chart(fig_hist, use_container_width=True, key="hist_risk")


def render_attendance_table(att_df: pd.DataFrame, q: str) -> None:
    st.markdown("### 📋 Full attendance")
    st.caption("Sort via column headers in the table · combine with sidebar search")
    if q:
        mask = (
            att_df["roll_no"].str.lower().str.contains(q)
            | att_df["name"].str.lower().str.contains(q)
            | att_df["seat_no"].str.lower().str.contains(q)
        )
        show = att_df[mask].copy()
    else:
        show = att_df.copy()
    df_kwargs: dict[str, Any] = dict(
        use_container_width=True,
        hide_index=True,
        height=min(380, 42 + 36 * max(1, len(show))),
    )
    try:
        df_kwargs["column_config"] = {
            "roll_no": st.column_config.TextColumn("Roll No."),
            "name": st.column_config.TextColumn("Student"),
            "seat_no": st.column_config.TextColumn("Seat"),
            "status": st.column_config.TextColumn("Status"),
            "check_in": st.column_config.TextColumn("Check-in"),
        }
    except AttributeError:
        pass
    st.dataframe(show, **df_kwargs)


def render_seat_map(
    students: list[dict[str, str]],
    risk_map: dict[str, str],
    incidents: list[dict[str, Any]],
    theme: str,
) -> None:
    st.markdown("### 🪑 Seat map (5×5)")
    st.caption(
        "Green = normal · Yellow = low · Orange = medium · Red = high · Gray = empty. "
        "Use box or lasso select on the heatmap, or the seat picker below."
    )

    roll_by_seat = {s["seat_no"]: s for s in students}

    def seat_risk_code(seat_id: str) -> int:
        if seat_id not in roll_by_seat:
            return 0
        r = risk_map.get(seat_id)
        if r == "high":
            return 4
        if r == "medium":
            return 3
        if r == "low":
            return 2
        return 1

    z: list[list[int]] = []
    labels: list[list[str]] = []
    hover: list[list[str]] = []
    for row in GRID_ROWS:
        zr, lr, hr = [], [], []
        for col_num in GRID_COLS:
            seat_id = f"{row}{col_num}"
            code = seat_risk_code(seat_id)
            stu = roll_by_seat.get(seat_id)
            zr.append(code)
            lr.append(f"{seat_id}\n{stu['roll_no'] if stu else '—'}")
            nm = stu["name"] if stu else "Empty"
            band = {0: "empty", 1: "normal", 2: "low", 3: "medium", 4: "high"}[code]
            hr.append(f"{seat_id}<br>{nm}<br>Risk: {band}")
        z.append(zr)
        labels.append(lr)
        hover.append(hr)

    colorscale = [
        [0.0, "#455a64"],
        [0.2, "#455a64"],
        [0.2, "#2e7d32"],
        [0.4, "#2e7d32"],
        [0.4, "#f9a825"],
        [0.6, "#f9a825"],
        [0.6, "#fb8c00"],
        [0.8, "#fb8c00"],
        [0.8, "#c62828"],
        [1.0, "#c62828"],
    ]
    text_color = "#f8f9fa" if theme == "dark" else "#1a1a2e"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[str(c) for c in GRID_COLS],
            y=list(GRID_ROWS),
            text=labels,
            texttemplate="%{text}",
            hovertext=hover,
            hoverinfo="text",
            colorscale=colorscale,
            zmin=0,
            zmax=4,
            showscale=False,
            xgap=3,
            ygap=3,
        )
    )
    fig.update_xaxes(side="top", tickfont=dict(size=12, color=text_color))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=12, color=text_color))
    fig.update_layout(
        height=400,
        margin=dict(l=40, r=20, t=50, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color),
        uirevision=st.session_state.get("_refresh_nonce", 0),
        transition=dict(duration=400, easing="cubic-in-out"),
    )

    try:
        chart_event = st.plotly_chart(
            fig,
            use_container_width=True,
            key="seat_heatmap",
            on_select="rerun",
            selection_mode="points",
        )
    except TypeError:
        chart_event = st.plotly_chart(fig, use_container_width=True, key="seat_heatmap")

    if chart_event is not None:
        state = getattr(chart_event, "selection", None)
        if state:
            pts = state.get("points", []) if isinstance(state, dict) else getattr(state, "points", None)
            if pts:
                p0 = pts[0]
                col = p0.get("x") if isinstance(p0, dict) else getattr(p0, "x", None)
                row = p0.get("y") if isinstance(p0, dict) else getattr(p0, "y", None)
                if col is not None and row is not None:
                    st.session_state.selected_seat = f"{row}{col}"

    all_seats = [f"{r}{c}" for r in GRID_ROWS for c in GRID_COLS]
    default_seat = st.session_state.get("selected_seat") or all_seats[0]
    si = all_seats.index(default_seat) if default_seat in all_seats else 0
    picked = st.selectbox(
        "Seat detail (picker)",
        options=all_seats,
        index=si,
        key="isess_seat_picker",
    )
    st.session_state.selected_seat = picked

    sel_seat = st.session_state.selected_seat
    if sel_seat in roll_by_seat:
        stu = roll_by_seat[sel_seat]
        inc_here = [i for i in incidents if i["seat_no"] == sel_seat]
        band = {0: "empty", 1: "normal", 2: "low", 3: "medium", 4: "high"}[seat_risk_code(sel_seat)]
        with st.container(border=True):
            st.markdown(f"**Seat {sel_seat}** — {stu['name']} (`{stu['roll_no']}`)")
            st.caption(f"Risk band: **{band}**")
            if inc_here:
                mini = pd.DataFrame(inc_here[:12])
                if "timestamp" in mini.columns:
                    mini["timestamp"] = pd.to_datetime(mini["timestamp"]).dt.strftime("%H:%M:%S")
                st.dataframe(mini, use_container_width=True, hide_index=True)
            else:
                st.success("No logged incidents for this seat in the current session window.")
    else:
        st.info(f"Seat **{sel_seat}** is empty (no assigned student).")


def render_camera_panel() -> None:
    st.markdown("### 📷 Live camera — CAM-02")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(
            "<p style='font-size:0.85rem;font-weight:700;margin-bottom:0.35rem;'>"
            "CAM-02 · <span style='color:#e53935;'>● LIVE FEED</span> (demo loop)</p>",
            unsafe_allow_html=True,
        )
        try:
            st.image(PLACEHOLDER_CAM_GIF, use_container_width=True)
        except Exception:
            st.image(PLACEHOLDER_CAM, use_container_width=True)
        st.caption("CAM-02 · Hall B · 1080p · Simulated stream (replace with RTSP/WebRTC in production)")
    with c2:
        st.markdown(
            """
            **Stream health**
            - Bitrate: `4.2 Mbps`
            - Latency: `~120 ms`
            - FPS: `29.97`
            """
        )
        live_dot = "🟢" if random.random() > 0.1 else "🟡"
        st.markdown(f"{live_dot} **Encoder:** H.264 · **AES:** enabled (demo)")
        _sig = min(0.85 + random.random() * 0.14, 1.0)
        try:
            st.progress(_sig, text="Signal quality")
        except TypeError:
            st.caption("Signal quality")
            st.progress(_sig)

# ---------------------------------------------------------------------------
# App entry: sidebar + theme outside fragment; body refreshes on a timer
# ---------------------------------------------------------------------------
init_session_state()
apply_theme_css(st.session_state.theme)
render_sidebar()


def render_dashboard_body() -> None:
    if st.session_state.auto_refresh:
        maybe_inject_ambient_incident()

    st.markdown(
        f"""
        <div class="isess-hero">
            <img src="{PLACEHOLDER_HEADER}" alt="header" />
            <div class="isess-hero-overlay">
                <h1 class="isess-title">ISESS — Smart Examination Surveillance Dashboard</h1>
                <div class="isess-sub">
                    <strong>Session ID:</strong> {st.session_state.session_id}
                    &nbsp;·&nbsp;
                    <strong>Subject:</strong> {st.session_state.subject}
                </div>
                <div class="isess-sub" style="margin-top:0.25rem;">
                    Environment: <b>Monitoring (Env B)</b> · Proctoring AI · Demo dataset
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    students = st.session_state.students
    present = st.session_state.present_rolls
    incidents = st.session_state.incidents
    q = st.session_state.search_query
    filtered = filter_incidents(incidents, q)
    df_inc = incidents_to_df(filtered)
    att_df = attendance_df(students, present)

    render_metrics(df_inc, len(present))

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        render_incident_feed(filtered)
    with right:
        st.markdown("### 📊 Analytics")
        render_charts(df_inc, st.session_state.theme)

    st.divider()
    render_camera_panel()
    st.divider()

    b1, b2 = st.columns(2, gap="large")
    with b1:
        render_attendance_table(att_df, q.lower())
    with b2:
        render_seat_map(students, seat_risk_map(incidents), incidents, st.session_state.theme)

    st.markdown(
        '<p class="footer-demo">Demo mode — fake data for presentation · ISESS Integrated Smart Examination Surveillance System</p>',
        unsafe_allow_html=True,
    )


if st.session_state.auto_refresh and _HAS_FRAGMENT:
    _refresh_sec = _fragment_run_every_sec()

    @st.fragment(run_every=dt.timedelta(seconds=_refresh_sec))
    def _dashboard_fragment() -> None:
        render_dashboard_body()

    _dashboard_fragment()
else:
    render_dashboard_body()
    if st.session_state.get("auto_refresh") and not _HAS_FRAGMENT:
        time.sleep(random.randint(4, 8))
        st.rerun()
