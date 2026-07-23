import os
import sys
import tempfile

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(__file__))

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.db")
if not os.path.exists(DB_PATH):
    import generate_data  # noqa: F401  (running this module builds data/sales.db)

from nlq import answer_question, get_connection
from forecast import backtest_and_forecast, all_categories
from report import build_summary_pdf

st.set_page_config(page_title="AI Sales Analytics Copilot", page_icon="📊", layout="wide")

st.title("📊 AI Sales Analytics Copilot")
st.caption(
    "Ask business questions in plain English, forecast next month's revenue, "
    "and export an executive summary — built on 128K+ synthetic retail transactions "
    "(Jan 2024–Jun 2026)."
)

with st.sidebar:
    st.header("About this build")
    st.markdown(
        "- **Data**: synthetic, seeded, reproducible (`app/generate_data.py`)\n"
        "- **NL → SQL**: rule-based pattern matching by default; set `OPENAI_API_KEY` "
        "as an environment variable to enable free-form GPT-generated SQL for anything "
        "the rules don't cover\n"
        "- **Forecast**: gradient boosting on monthly aggregates, backtested — the "
        "accuracy shown is measured live, not hardcoded\n"
        "- **Export**: one-click PDF executive summary"
    )
    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    st.markdown(f"LLM fallback: {'🟢 enabled' if has_key else '⚪ disabled (no API key set)'}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "💬 Ask a question", "🔮 Forecast", "📄 Export report"])

with tab1:
    conn = get_connection()
    df_month = pd.read_sql_query(
        "SELECT strftime('%Y-%m', order_date) AS month, SUM(revenue) AS revenue, SUM(profit) AS profit "
        "FROM sales GROUP BY month ORDER BY month", conn)
    df_cat = pd.read_sql_query(
        "SELECT category, SUM(revenue) AS revenue FROM sales GROUP BY category ORDER BY revenue DESC", conn)
    df_region = pd.read_sql_query(
        "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY region ORDER BY revenue DESC", conn)
    totals = conn.execute("SELECT ROUND(SUM(revenue),0), ROUND(SUM(profit),0), COUNT(*) FROM sales").fetchone()
    conn.close()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total revenue", f"₹{totals[0]:,.0f}")
    c2.metric("Total profit", f"₹{totals[1]:,.0f}")
    c3.metric("Total orders", f"{totals[2]:,}")

    colA, colB = st.columns(2)
    with colA:
        fig = px.line(df_month, x="month", y=["revenue", "profit"], title="Monthly revenue & profit")
        st.plotly_chart(fig, use_container_width=True)
    with colB:
        fig2 = px.bar(df_cat, x="category", y="revenue", title="Revenue by category")
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.pie(df_region, names="region", values="revenue", title="Revenue share by region")
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.markdown("Try: *\"revenue by region\"*, *\"top 5 products\"*, *\"profit margin by category\"*, "
                "*\"monthly revenue trend\"*, *\"quarterly revenue\"*, *\"revenue by customer segment\"*")
    question = st.text_input("Ask a business question about the sales data")
    if question:
        sql, df, source, explanation = answer_question(question)
        if df is None:
            st.warning(explanation)
        else:
            st.caption(f"{explanation}  ·  source: {source}")
            with st.expander("Generated SQL"):
                st.code(sql, language="sql")
            st.dataframe(df, use_container_width=True)
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if len(df) > 1 and numeric_cols:
                fig = px.bar(df, x=df.columns[0], y=numeric_cols[0])
                st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.markdown("Forecasts next month's revenue per category using a gradient-boosted model "
                "trained on monthly aggregates, with lag and seasonality features.")
    category = st.selectbox("Category", all_categories())
    if st.button("Run forecast"):
        with st.spinner("Backtesting and forecasting..."):
            backtest_df, mape, next_month, forecast = backtest_and_forecast(category)
        st.metric(f"Forecast for {next_month}", f"₹{forecast:,.0f}")
        st.metric("Backtested accuracy (holdout MAPE)", f"{mape*100:.1f}%")
        st.caption("MAPE = mean absolute percentage error on the last 6 held-out months — "
                   "measured live from this run, not a fixed number.")
        fig = px.line(backtest_df, x="month", y=["revenue", "predicted"],
                      title=f"{category}: actual vs. predicted (holdout months)")
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown("Generates a one-page PDF executive summary from the current dataset.")
    if st.button("Generate PDF"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            build_summary_pdf(tmp.name)
            with open(tmp.name, "rb") as f:
                st.download_button("Download executive_summary.pdf", f, file_name="executive_summary.pdf")
