import streamlit as st
import pandas as pd
from config import COLUMN_INFO, DATA_PATH
from data_loader import load_official, load_uploaded, quality_report
from ui import state
from ui.components import page_header, kpi_row, note, chart
import visualization as V


def render():
    state.init()
    page_header("database", "Dataset explorer", "Inspect, validate and profile the UCI Bike Sharing hourly data")
    ss = st.session_state
    c1, c2 = st.columns([1, 1])
    with c1:
        with st.container(key="card_load"):
            st.markdown("**Official dataset**")
            st.caption(f"Source: UCI Machine Learning Repository #275, file `hour.csv` ({DATA_PATH.name} in data/).")
            if st.button("Load official dataset", key="btn_official"):
                ss["df"] = load_official(); ss["source"] = "UCI hour.csv (official)"
                ss["result"] = ss["prep"] = None
                st.rerun()
    with c2:
        with st.container(key="card_upload"):
            st.markdown("**Upload your own copy**")
            up = st.file_uploader("hour.csv", type="csv", label_visibility="collapsed")
            if up is not None and ss.get("uploaded_name") != up.name:
                try:
                    ss["df"] = load_uploaded(up); ss["source"] = f"Uploaded: {up.name}"; ss["uploaded_name"] = up.name
                    ss["result"] = ss["prep"] = None
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not use this file: {e}")
    df = ss["df"]
    q = quality_report(df)
    st.caption(f"Active source: **{ss['source']}**")
    kpi_row([("Rows", f"{q['rows']:,}", "hourly observations"), ("Columns", q["columns"], "16 attributes + target"),
             ("Missing cells", q["missing_total"], "all columns"), ("Duplicate rows", q["duplicate_rows"], "exact duplicates"),
             ("Missing hours", q["missing_hours_in_range"], "gaps inside the date range")])
    note("The 2011–2012 file has some hours with zero rentals that were never recorded, so a few gaps exist. The ESN treats the next recorded row as 'next hour'; the project documentation lists this as a limitation.")
    t = st.tabs(["Preview", "Columns", "Statistics", "Quality", "Correlation", "Target & timeline"])
    with t[0]:
        st.write(f"Shape: **{df.shape[0]:,} × {df.shape[1]}**")
        st.dataframe(df.head(200), width="stretch", height=360)
    with t[1]:
        info = pd.DataFrame([{"Column": c, "Dtype": str(df[c].dtype), "Meaning": COLUMN_INFO.get(c, ("", ""))[0],
                              "Notes": COLUMN_INFO.get(c, ("", ""))[1],
                              "Role": "target" if c == "cnt" else ("excluded (leakage)" if c in ("casual", "registered") else ("dropped" if c in ("instant", "dteday") else "input"))}
                             for c in df.columns])
        st.dataframe(info, hide_index=True, width="stretch", height=640)
        note(f"Leakage check on this file: casual + registered equals cnt for every row = <b>{q['leak_check']}</b>. That is why both columns are never given to the model.")
    with t[2]:
        st.dataframe(df.describe().T.round(3), width="stretch", height=520)
    with t[3]:
        chart(V.missing_bar(df), "Cells with no value in each column.")
        st.write(f"Duplicate rows: **{q['duplicate_rows']}** · duplicate timestamps: **{q['duplicate_timestamps']}** · "
                 f"leak identity cnt = casual + registered holds: **{q['leak_check']}**")
    with t[4]:
        chart(V.corr_heatmap(df), "Temperature and hour of day show the strongest positive link with rentals; humidity is negatively related.")
    with t[5]:
        chart(V.target_hist(df), "Demand is right-skewed: many quiet hours, few very busy ones.")
        chart(V.records_per_month(df), "Records per month. Values below ≈ 720 reveal months with missing hours.")
