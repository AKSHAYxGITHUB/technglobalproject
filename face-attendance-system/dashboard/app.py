"""Streamlit dashboard for the attendance records.

Run from the project root:
  python -m streamlit run dashboard/app.py

Reads data/attendance.db directly, so it can run alongside the
recognition scripts and just needs a refresh to pick up new marks.
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DB_FILE = Path(__file__).resolve().parents[1] / "data" / "attendance.db"

# Single-series charts, so one fixed accent color (validated for
# contrast on a light surface) rather than a rotating palette.
ACCENT = "#2a78d6"


@st.cache_data(ttl=30)
def load_data():
    if not DB_FILE.exists():
        return pd.DataFrame(), []
    with sqlite3.connect(DB_FILE) as conn:
        records = pd.read_sql_query(
            "SELECT name, date, time, confidence FROM attendance "
            "ORDER BY date DESC, time", conn)
        students = pd.read_sql_query(
            "SELECT name FROM students ORDER BY name", conn)["name"].tolist()
    return records, students


def bar_chart(df, x, y, x_title, y_title, horizontal=False):
    """Minimal single-hue bar chart with tooltips and a quiet grid."""
    enc_x = alt.X(x, title=x_title, axis=alt.Axis(labelAngle=0, grid=False))
    enc_y = alt.Y(y, title=y_title)
    if horizontal:
        enc_x, enc_y = alt.X(y, title=y_title), alt.Y(x, title=x_title, sort="-x")
    return (
        alt.Chart(df)
        .mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                  size=22)
        .encode(enc_x, enc_y, tooltip=list(df.columns))
        .properties(height=280)
    )


st.set_page_config(page_title="Attendance Dashboard", layout="wide")
st.title("Face Recognition Attendance")

records, students = load_data()

if records.empty:
    st.info("No attendance records yet. Run the recognizer with --mark, "
            "or the live camera script, and refresh this page.")
    st.stop()

records["date"] = pd.to_datetime(records["date"]).dt.date

# --- Overview metrics -------------------------------------------------
today = date.today()
today_rows = records[records["date"] == today]
col1, col2, col3 = st.columns(3)
col1.metric("Students enrolled", len(students))
col2.metric("Present today", len(today_rows))
rate = f"{len(today_rows) / len(students):.0%}" if students else "n/a"
col3.metric("Attendance rate today", rate)

st.subheader("Today")
if today_rows.empty:
    st.caption("Nobody has been marked present today.")
else:
    st.dataframe(today_rows, width="stretch", hide_index=True)

# --- Date-range filter (applies to everything below) ------------------
st.subheader("History")
min_date = records["date"].min()
picked = st.date_input(
    "Date range",
    value=(max(min_date, today - timedelta(days=30)), today),
    min_value=min_date,
    max_value=today,
)
# While the user is mid-selection Streamlit reruns with only the start
# date picked, so wait for a complete range before filtering.
if len(picked) != 2:
    st.caption("Select an end date to complete the range.")
    st.stop()
start, end = picked
filtered = records[(records["date"] >= start) & (records["date"] <= end)]

if filtered.empty:
    st.caption("No records in the selected range.")
    st.stop()

chart_left, chart_right = st.columns(2)

with chart_left:
    st.markdown("**Daily attendance count**")
    daily = (filtered.groupby("date").size()
             .reset_index(name="present")
             .assign(date=lambda d: d["date"].astype(str)))
    st.altair_chart(bar_chart(daily, "date:N", "present:Q", "Date", "Present"),
                    width="stretch")

with chart_right:
    st.markdown("**Attendance percentage by student**")
    # Percentage is relative to the days on which any attendance was
    # taken in the range, so weekends/holidays do not drag scores down.
    active_days = filtered["date"].nunique()
    per_student = (filtered.groupby("name")["date"].nunique()
                   .reindex(students, fill_value=0)
                   .rename("days_present").reset_index()
                   .rename(columns={"index": "name"}))
    per_student["attendance_pct"] = (
        per_student["days_present"] / active_days * 100).round(1)
    st.altair_chart(
        bar_chart(per_student, "name:N", "attendance_pct:Q",
                  "Student", "Attendance %", horizontal=True),
        width="stretch")
    st.caption(f"Based on {active_days} day(s) with attendance activity "
               "in the selected range.")

# --- Full table + export ----------------------------------------------
st.subheader("All records in range")
st.dataframe(filtered, width="stretch", hide_index=True)
st.download_button(
    "Download CSV",
    filtered.to_csv(index=False).encode(),
    file_name=f"attendance_{start}_{end}.csv",
    mime="text/csv",
)
