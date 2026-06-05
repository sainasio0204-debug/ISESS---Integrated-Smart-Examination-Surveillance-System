"""
ISESS - Streamlit Dashboard
Modern, clean dashboard for the Integrated Smart Examination Surveillance System
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
import time
import os
import sys

# Add project path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import db

st.set_page_config(
    page_title="ISESS Dashboard",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better look
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; color: #1E88E5;}
    .metric-card {background-color: #f8f9fa; padding: 1rem; border-radius: 10px; border: 1px solid #e0e0e0;}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.image("https://via.placeholder.com/150x150/1E88E5/FFFFFF?text=ISESS", width=120)
st.sidebar.title("ISESS Control")
session_id = st.sidebar.text_input("Session ID", value="DEMO_20260411_1234")

if st.sidebar.button("Refresh Data"):
    st.rerun()

auto_refresh = st.sidebar.checkbox("Auto Refresh (every 5s)", value=True)

# Main Title
st.title("📹 ISESS - Examination Surveillance Dashboard")
st.markdown(f"**Session:** `{session_id}` | **Subject:** Exam Monitoring")

# Load data from SQLite
attendance = pd.DataFrame(db.get_attendance(session_id))
incidents = pd.DataFrame(db.get_incidents(session_id))

if incidents.empty:
    incidents = pd.DataFrame(columns=["id", "roll_no", "name", "seat_no", "event_type",
                                      "severity", "score_delta", "total_score", "timestamp"])

# --- Top Metrics ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Students Present", len(attendance))
with col2:
    st.metric("Total Incidents", len(incidents))
with col3:
    high_inc = len(incidents[incidents["severity"] == "HIGH"]) if not incidents.empty else 0
    st.metric("High Severity", high_inc, delta=None, delta_color="inverse")
with col4:
    avg_score = round(incidents["total_score"].mean(), 1) if not incidents.empty else 0
    st.metric("Avg Risk Score", avg_score)

# --- Two Column Layout ---
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Recent Incidents")

    if not incidents.empty:
        # Sort by time (newest first)
        incidents_display = incidents.sort_values("timestamp", ascending=False).head(15)

        # Color coding for severity
        def severity_color(sev):
            if sev == "HIGH": return "🔴"
            elif sev == "MEDIUM": return "🟠"
            else: return "🟡"

        for _, inc in incidents_display.iterrows():
            with st.container():
                cols = st.columns([1, 3, 2, 2])
                with cols[0]:
                    st.markdown(f"**{severity_color(inc['severity'])}**")
                with cols[1]:
                    st.markdown(f"**{inc['name']}** ({inc['roll_no']}) — Seat **{inc['seat_no']}**")
                with cols[2]:
                    st.markdown(f"**{inc['event_type']}**")
                with cols[3]:
                    st.caption(f"{inc['timestamp'][:19]} | Score: **{inc['total_score']}**")
                st.divider()
    else:
        st.info("No incidents recorded yet in this session.")

with right_col:
    st.subheader("Incident by Severity")

    if not incidents.empty:
        severity_counts = incidents["severity"].value_counts()
        fig = px.pie(
            names=severity_counts.index,
            values=severity_counts.values,
            color=severity_counts.index,
            color_discrete_map={"HIGH": "#ef5350", "MEDIUM": "#ffa726", "LOW": "#ffee58"}
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data for pie chart yet.")

    st.subheader("Risk Score Distribution")
    if not incidents.empty:
        fig2 = px.histogram(incidents, x="total_score", nbins=10, color="severity")
        st.plotly_chart(fig2, use_container_width=True)

# Live Attendance Table
st.subheader("Attendance List")
if not attendance.empty:
    st.dataframe(
        attendance[["roll_no", "name", "seat_no", "time_in", "match_confidence"]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No students marked present yet.")

# Auto-refresh logic
if auto_refresh:
    time.sleep(5)
    st.rerun()

# Footer
st.caption(f"ISESS Dashboard • Last updated: {datetime.now().strftime('%H:%M:%S')}")