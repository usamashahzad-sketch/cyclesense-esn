"""Global CSS (dark glassmorphism, deep black, electric teal / emerald) and Lucide icon helpers."""
import streamlit as st
from config import COLORS as C

LUCIDE = {
    "dashboard": '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "network": '<rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3"/><path d="M12 12V8"/>',
    "sliders": '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
    "target": '<circle cx="12" cy="12" r="10"/><line x1="22" x2="18" y1="12" y2="12"/><line x1="6" x2="2" y1="12" y2="12"/><line x1="12" x2="12" y1="6" y2="2"/><line x1="12" x2="12" y1="22" y2="18"/>',
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "sigma": '<path d="M18 7V5a1 1 0 0 0-1-1H6.5a.5.5 0 0 0-.4.8l4.5 6a2 2 0 0 1 0 2.4l-4.5 6a.5.5 0 0 0 .4.8H17a1 1 0 0 0 1-1v-2"/>',
    "book": '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>',
}


def icon(name, size=20, color=None):
    color = color or C["teal"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{LUCIDE[name]}</svg>')


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600&family=Geist+Mono:wght@400;500&display=swap');
:root {{ --teal:{C['teal']}; --emerald:{C['emerald']}; --muted:{C['muted']}; --text:{C['text']}; --border:{C['border']}; }}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{ font-family:'Geist','Segoe UI',system-ui,sans-serif !important; }}
.stApp {{ background: radial-gradient(1100px 520px at 85% -10%, rgba(25,227,208,0.07), transparent 60%),
          radial-gradient(900px 480px at -10% 110%, rgba(16,185,129,0.06), transparent 60%), {C['bg']}; color:var(--text); }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:2.2rem; padding-bottom:4rem; max-width:1280px; }}
h1,h2,h3,h4 {{ color:var(--text); letter-spacing:-0.02em; font-weight:550; }}
h2 {{ font-size:1.3rem !important; margin-top:1.6rem; }} h3 {{ font-size:1.05rem !important; }}
p, li, label, .stMarkdown {{ color:#C9D3D1; line-height:1.6; }}
code {{ font-family:'Geist Mono',Consolas,monospace !important; color:var(--teal); background:rgba(25,227,208,0.08); border-radius:5px; }}
hr {{ border-color:var(--border); }}

/* sidebar */
section[data-testid="stSidebar"] {{ background:rgba(8,10,11,0.82); backdrop-filter:blur(18px); border-right:1px solid var(--border); }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{ border-radius:8px; color:#AEB9B6; transition:background .15s; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{ background:rgba(255,255,255,0.05); }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background:rgba(25,227,208,0.10) !important; color:var(--teal) !important; box-shadow: inset 2px 0 0 var(--teal); }}

/* glass containers (st.container(key="card_*")) */
[class*="st-key-card"] {{ background:{C['panel']}; border:1px solid var(--border); border-radius:14px; padding:1.1rem 1.25rem;
    backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); }}
.glass {{ background:{C['panel']}; border:1px solid var(--border); border-radius:14px; padding:1rem 1.2rem; backdrop-filter:blur(14px); }}

/* kpi */
.kpi {{ background:{C['panel']}; border:1px solid var(--border); border-radius:14px; padding:.95rem 1.1rem; backdrop-filter:blur(14px); height:100%; }}
.kpi .l {{ color:var(--muted); font-size:.78rem; margin-bottom:.35rem; }}
.kpi .v {{ color:var(--text); font-size:1.6rem; font-weight:560; letter-spacing:-0.02em; font-family:'Geist Mono','Geist',monospace; }}
.kpi .s {{ color:var(--muted); font-size:.74rem; margin-top:.25rem; }}
.kpi.accent .v {{ color:var(--teal); }}
.pill {{ display:inline-block; padding:.12rem .6rem; border-radius:99px; font-size:.74rem; border:1px solid var(--border); color:var(--muted); }}
.pill.ok {{ color:var(--emerald); border-color:rgba(16,185,129,.45); background:rgba(16,185,129,.08); }}
.pill.warn {{ color:{C['amber']}; border-color:rgba(245,181,68,.4); background:rgba(245,181,68,.07); }}

/* page header */
.ph {{ display:flex; gap:.9rem; align-items:center; margin-bottom:.4rem; }}
.ph .ic {{ width:40px; height:40px; border-radius:11px; display:flex; align-items:center; justify-content:center;
    background:rgba(25,227,208,0.08); border:1px solid rgba(25,227,208,0.25); }}
.ph h1 {{ margin:0; font-size:1.55rem; }} .ph p {{ margin:0; color:var(--muted); font-size:.92rem; }}
.note {{ color:var(--muted); font-size:.85rem; border-left:2px solid rgba(25,227,208,.45); padding:.15rem 0 .15rem .8rem; margin:.2rem 0 1rem; }}

/* widgets */
.stButton > button, .stDownloadButton > button {{ background:rgba(25,227,208,0.09); border:1px solid rgba(25,227,208,0.4); color:var(--teal);
    border-radius:10px; font-weight:500; transition:all .15s; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background:rgba(25,227,208,0.18); border-color:var(--teal); color:#fff; }}
.stButton > button[kind="primary"] {{ background:linear-gradient(135deg,#19E3D0,#10B981); color:#03120F; border:none; font-weight:600; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; border-bottom:1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ color:var(--muted); }} .stTabs [aria-selected="true"] {{ color:var(--teal) !important; }}
[data-baseweb="tab-highlight"] {{ background:var(--teal) !important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
[data-testid="stMetric"] {{ background:{C['panel']}; border:1px solid var(--border); border-radius:12px; padding:.7rem .9rem; }}
[data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:12px; background:{C['panel']}; }}
div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {{ background:rgba(255,255,255,0.04) !important; border-color:var(--border) !important; }}
.stSlider [role="slider"] {{ background:var(--teal) !important; }}
@media (max-width: 900px) {{ .block-container {{ padding-left:1rem; padding-right:1rem; }} .ph h1 {{ font-size:1.25rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; }} }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)
