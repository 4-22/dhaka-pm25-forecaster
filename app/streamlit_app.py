"""Streamlit Community Cloud entry point for the Dhaka forecast dashboard."""

import streamlit as st

from app.pages import get_forecast_context, render_page


def main() -> None:
    st.set_page_config(
        page_title="Dhaka PM₂.₅ Forecast",
        page_icon="🌫️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
          .stApp { background: #f5f7f8; color: #172b35; }
          [data-testid="stSidebar"] { background: #102f3b; }
          [data-testid="stSidebar"] * { color: #f3f8fa; }
          div[data-testid="stAlert"] { color: #263238 !important; }
          div[data-testid="stAlert"] * { color: #263238 !important; }
          .current-card, .forecast-card { background: white; border-radius: 16px; padding: 1.2rem 1.4rem; margin: .6rem 0 1.2rem; box-shadow: 0 4px 18px #102f3b12; }
          .st-key-forecast_24h, .st-key-forecast_48h { background: white; border: 1px solid #e2e8eb; border-radius: 16px; padding: 1rem 1.25rem; margin: .6rem 0 1.2rem; box-shadow: 0 4px 18px #102f3b12; }
          .eyebrow { color: #54707b; font-size: .78rem; font-weight: 700; letter-spacing: .08em; }
          .current-value { color: #152d38; font-size: 2.4rem; font-weight: 750; line-height: 1.15; }
          .current-value span, .forecast-number small { font-size: 1rem; font-weight: 500; }
          .category-label { color: #354e59; margin-top: .25rem; font-weight: 650; }
          .forecast-number { color: #123744; font-size: 2.7rem; font-weight: 750; line-height: 1.2; margin: .2rem 0; }
          h1, h2, h3 { color: #123744; }
          div[data-testid="stMetric"] { background: white; border-radius: 12px; padding: .8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Dhaka Air\n#### Hourly PM₂.₅ outlook")
        page = st.radio(
            "Navigate",
            ["Forecast", "History Explorer", "Model Performance", "About / Data"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("AirNow PM₂.₅ is measured. Open-Meteo weather is modeled.")
        st.session_state["offline_demo"] = st.toggle(
            "Preview with synthetic demo data",
            value=False,
            help="For UI preview only; never represents a live measurement.",
        )

    with st.spinner("Checking the latest inputs…"):
        context = get_forecast_context()
    render_page(page, context)


if __name__ == "__main__":
    main()
