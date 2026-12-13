"""CycleSense ESN: entry point.   Run with:  streamlit run app.py"""
import streamlit as st
from config import ROOT
from ui import theme, state
from ui.pages import overview, explorer, analytics, architecture, training_studio, prediction, evaluation_page, math_lab, documentation

st.set_page_config(page_title="CycleSense ESN", page_icon=str(ROOT / "assets" / "icon.svg"), layout="wide", initial_sidebar_state="expanded")
theme.inject()
st.logo(str(ROOT / "assets" / "logo.svg"), size="large")
state.init()

pages = {
    "Workspace": [st.Page(overview.render, title="Executive overview", icon=":material/dashboard:", url_path="overview", default=True),
                  st.Page(explorer.render, title="Dataset explorer", icon=":material/database:", url_path="dataset"),
                  st.Page(analytics.render, title="Demand analytics", icon=":material/bar_chart:", url_path="analytics")],
    "Echo State Network": [st.Page(architecture.render, title="ESN architecture lab", icon=":material/hub:", url_path="architecture"),
                           st.Page(training_studio.render, title="Model training studio", icon=":material/tune:", url_path="training"),
                           st.Page(prediction.render, title="Prediction studio", icon=":material/my_location:", url_path="prediction"),
                           st.Page(evaluation_page.render, title="Model evaluation", icon=":material/monitoring:", url_path="evaluation")],
    "Learn": [st.Page(math_lab.render, title="Mathematical lab", icon=":material/function:", url_path="math"),
              st.Page(documentation.render, title="Project documentation", icon=":material/menu_book:", url_path="docs")],
}
nav = st.navigation(pages)
with st.sidebar:
    res = st.session_state.get("result")
    st.markdown(f"<div class='glass' style='font-size:.82rem'>Model: <span class='pill {'ok' if res else 'warn'}'>{'trained' if res else 'not trained'}</span><br>"
                f"<span style='color:#8A9794'>{st.session_state['source']}</span></div>", unsafe_allow_html=True)
nav.run()
