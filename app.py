import streamlit as st
from p_pages import settings_page, main_analysis_page, validation_page, pdm_page, forecast_page, sharpe_ratio_page, robustness_page
from steps.checkpoint import create_checkpoint

st.set_page_config(page_title="Systematic Trading Framework", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

h1, h2, h3 {
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #0F172A;
}

h1 { border-bottom: 1px solid #E2E8F0; padding-bottom: 0.5rem; }

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
.stMarkdown { color: #334155; }

hr { margin: 1.6rem 0; border-color: #E2E8F0; }

/* Buttons: bigger, centered, no fill - stand out via a clear colored border, not background */
div.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.92rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 0.65rem 1.6rem;
    min-height: 3rem;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1.5px solid #CBD5E1;
    transition: all 0.12s ease;
}
div.stButton > button p,
div.stButton > button div,
div.stButton > button span {
    color: inherit !important;
}
div.stButton > button:hover {
    border-color: #2563EB;
    color: #2563EB !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.08);
}
div.stButton > button[kind="primary"] {
    background-color: #FFFFFF !important;
    color: #2563EB !important;
    border: 2px solid #2563EB;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #EFF6FF !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.20);
}

/* Inputs / selects */
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
    border-radius: 8px !important;
}

/* Expanders read as clean cards */
div[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background-color: #F8FAFC;
}

/* Metrics */
div[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 700;
}

/* Alert boxes */
div[data-testid="stAlert"] {
    border-radius: 8px;
}

/* Dataframes/tables */
div[data-testid="stDataFrame"] {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

if 'startup_checkpoint_done' not in st.session_state:
    create_checkpoint(reason='startup')
    st.session_state.startup_checkpoint_done = True

PAGES = [
    ("Settings", settings_page),
    ("Strategy Analysis", main_analysis_page),
    ("Combined Forecast", validation_page),
    ("PDM (view)", pdm_page),
    ("Position Sizing", forecast_page),
    ("Performance Metrics", sharpe_ratio_page),
    ("Robustness", robustness_page),
]
PAGE_NAMES = [name for name, _ in PAGES]

if 'current_page' not in st.session_state:
    st.session_state.current_page = PAGE_NAMES[0]

st.title("Systematic Trading Framework")
st.write("Use the buttons below to keep each step separate and preserve completed results until you choose to rerun.")


def _go_to(name: str) -> None:
    st.session_state.current_page = name
    st.rerun()


nav_cols = st.columns(len(PAGE_NAMES))
for i, name in enumerate(PAGE_NAMES):
    with nav_cols[i]:
        is_current = name == st.session_state.current_page
        if st.button(name, key=f"nav_top_{name}", type="primary" if is_current else "secondary", use_container_width=True):
            _go_to(name)

st.divider()

current_idx = PAGE_NAMES.index(st.session_state.current_page)
PAGES[current_idx][1].run()

st.divider()
col_back, col_spacer, col_next = st.columns([1, 6, 1])
with col_back:
    if current_idx > 0:
        if st.button("< Back", key="nav_back", use_container_width=True):
            _go_to(PAGE_NAMES[current_idx - 1])
with col_next:
    if current_idx < len(PAGE_NAMES) - 1:
        if st.button("Next >", key="nav_next", use_container_width=True):
            _go_to(PAGE_NAMES[current_idx + 1])
