import streamlit as st
from ui import state
from ui.components import page_header, chart
import visualization as V


def render():
    state.init()
    df = st.session_state["df"]
    page_header("chart", "Demand analytics", "What drives bicycle demand? Every chart is computed from the loaded data")
    chart(V.demand_timeline(df), "Demand grew year over year and peaks in the warm months. Drag the range slider to zoom.")
    c1, c2 = st.columns(2)
    with c1:
        chart(V.avg_by_hour(df), "Working days show commuting peaks near 8:00 and 17:00–18:00; non-working days peak around midday.")
    with c2:
        chart(V.avg_by_weekday(df), "Average demand per weekday is fairly flat; the hourly shape differs more than the total.")
    c1, c2 = st.columns(2)
    with c1:
        chart(V.seasonal(df), "Summer has the highest average demand, then spring and fall, and winter the lowest. All seasons share the same two-peak daily shape on working days.")
    with c2:
        chart(V.monthly(df), "2012 exceeds 2011 in nearly every month: a trend the ESN must handle through its inputs.")
    c1, c2 = st.columns(2)
    with c1:
        chart(V.weather_box(df), "Rain or snow cuts typical demand sharply. Weather level 4 has very few hours, so read it with care.")
    with c2:
        chart(V.workingday_box(df), "Working days have a wider spread (rush hours) than non-working days.")
    c1, c2 = st.columns(2)
    with c1:
        chart(V.temp_scatter(df), "Demand increases with temperature and levels off in hot weather. Orange = mean per temperature bin.")
    with c2:
        chart(V.hum_scatter(df), "High humidity (often rainy or misty) goes with lower demand.")
    chart(V.target_hist(df), "Distribution of the target variable cnt.")
