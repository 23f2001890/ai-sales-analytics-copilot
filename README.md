# AI Sales Analytics Copilot

A business analytics assistant that answers plain-English questions about sales
data, forecasts next month's revenue per category, and exports a one-page
executive summary — built to mirror the kind of work described in
FischerJordan's Analyst/SWE job description: Python + SQL, data extraction,
LLM-based automation, predictive modelling, and client-facing reporting.

**Live demo:** _(add your deployed Streamlit URL here after Part 2 below)_

## What it actually does

- **Natural-language → SQL**: a rule-based parser matches common business
  questions ("revenue by region", "top 5 products", "profit margin by
  category"...) to parameterized SQL templates and runs them against a local
  SQLite database. If you set an `OPENAI_API_KEY` environment variable, an
  optional GPT fallback handles open-ended questions the rules don't cover —
  the app runs perfectly without a key, that's just an extra layer.
- **Forecasting**: a gradient boosting model (scikit-learn) trained on monthly
  revenue aggregates with lag and seasonality features, predicting next
  month's revenue per category. Accuracy is a genuine walk-forward backtest
  (train on all but the last 6 months, predict those months, compare to
  actuals) computed live every time you run it — not a hardcoded number.
- **Executive PDF export**: one click generates a summary PDF with total
  revenue/profit, category performance, and top products.
- **Interactive dashboard**: monthly trend, category and region breakdowns.

## Real, measured numbers (from this exact codebase — quote these, not made-up ones)

Generated with the seeded dataset in `app/generate_data.py` (seed=42, fully
reproducible):

- **128,449 transactions** across 5 categories, 5 regions, Jan 2024–Jun 2026
- **Total revenue**: ₹19.5 crore (₹195M) across the dataset
- **Forecast accuracy (backtested MAPE) by category**:
  - Apparel: 7.3%
  - Electronics: 8.2%
  - Home & Kitchen: 10.3%
  - Grocery: 10.1%
  - Beauty: 10.4%
  - *(i.e. ~90% forecast accuracy on average across categories)*

Re-run `python app/forecast.py`-style checks yourself before an interview —
these numbers will reproduce exactly since the data generation is seeded.

## Suggested resume bullets (accurate — you can defend every word)

> **AI Sales Analytics Copilot** — Python, SQL, scikit-learn, Streamlit, Plotly
> - Built an end-to-end analytics assistant answering natural-language business
>   questions over 128K+ transaction records via a rule-based NL-to-SQL engine
>   (with optional LLM fallback), eliminating manual query-writing for common
>   reporting requests.
> - Trained a gradient-boosted forecasting model on monthly sales aggregates,
>   achieving ~90% backtested accuracy (avg. 9.2% MAPE) across 5 product
>   categories using a genuine walk-forward validation methodology.
> - Built an interactive Streamlit dashboard and one-click PDF executive
>   summary generator for revenue, profit margin, and category performance
>   reporting.

Do **not** copy generic numbers like "80% reduction in manual effort" unless
you've actually timed a manual process against this tool and measured it —
you need to be able to defend every figure if asked.

## Project structure

```
sales-copilot/
├── app/
│   ├── generate_data.py   # builds the synthetic dataset (run first)
│   ├── nlq.py              # natural-language -> SQL engine
│   ├── forecast.py         # gradient boosting forecast + backtest
│   ├── report.py           # PDF executive summary generator
│   └── main.py             # Streamlit app (entry point)
├── data/                   # generated CSV + SQLite DB (gitignored, regenerate locally)
├── requirements.txt
└── README.md
```

## Run it locally

```bash
pip install -r requirements.txt
python app/generate_data.py     # generates data/sales.db (~10 seconds)
streamlit run app/main.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

Optional — enable the LLM fallback for open-ended questions:
```bash
export OPENAI_API_KEY=sk-...
streamlit run app/main.py
```

## Assumptions

- Data is synthetic (seeded, reproducible) — not real FischerJordan or client
  data. This is disclosed openly; the modelling and engineering approach is
  the point, not the dataset's authenticity.
- The rule-based NL-to-SQL layer covers ~10 common business-question patterns;
  it is not a general-purpose text-to-SQL system. The optional LLM fallback
  is what would generalize further, at the cost of needing an API key.
- Forecasting uses monthly aggregates, not daily/SKU-level forecasting, to
  keep the model simple enough to fully explain and defend.
