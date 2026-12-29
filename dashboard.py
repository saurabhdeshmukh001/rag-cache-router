import sqlite3
import pandas as pd
import streamlit as st

from app import config
from app.logdb import Log

Log(config.DB_PATH)  # creates the table on first launch
df = pd.read_sql("select * from requests", sqlite3.connect(config.DB_PATH))
st.title("RAG cost and latency")
if df.empty:
    st.info("No requests logged yet.")
    st.stop()

run = st.selectbox("Run", sorted(df["run"].unique(), reverse=True))
d = df[(df["run"] == run)]
a, b, c, e = st.columns(4)
a.metric("Cost per request", f"${d['cost'].mean():.5f}")
b.metric("Cache hit rate", f"{d['cache_hit'].mean():.0%}")
c.metric("p50 latency", f"{d['latency_ms'].median():.0f} ms")
e.metric("p95 latency", f"{d['latency_ms'].quantile(0.95):.0f} ms")
st.subheader("Route split")
st.bar_chart(d["route"].value_counts())
st.subheader("Quality by route (evaluation runs only)")
st.dataframe(d.groupby("route")["quality"].mean())
st.subheader("Latency and cost over time")
t = d.assign(time=pd.to_datetime(d["ts"], unit="s")).set_index("time")
st.line_chart(t["latency_ms"])
st.line_chart(t["cost"])
