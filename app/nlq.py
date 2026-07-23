"""
Turns a plain-English business question into a SQL query against the sales
table, runs it, and returns (sql, dataframe, explanation).

Two modes:
1. Rule-based (default, no API key needed) - pattern-matches common business
   questions (revenue/profit by region/category/segment, top products, time
   trends, growth) onto parameterized SQL templates. This is what runs in
   the deployed demo.
2. LLM mode (optional) - if OPENAI_API_KEY is set, sends the question plus
   the table schema to GPT and asks it to write the SQL itself, for
   questions the rule-based parser doesn't cover.

Both paths only ever run SELECT queries against a read-only connection.
"""
import os
import re
import sqlite3
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.db")

SCHEMA_DESC = """
Table: sales
Columns:
  order_id (int), order_date (text, YYYY-MM-DD), region (text: North/South/East/West/Central),
  category (text: Electronics/Apparel/Home & Kitchen/Beauty/Grocery), product (text),
  customer_segment (text: New/Returning/Loyalty), units_sold (int),
  unit_price (real), revenue (real), cost (real), profit (real)
"""


def get_connection():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    return conn


def run_sql(sql: str) -> pd.DataFrame:
    """Executes a SELECT-only query. Refuses anything else as a safety net."""
    cleaned = sql.strip().rstrip(";")
    if not re.match(r"(?is)^\s*select\b", cleaned):
        raise ValueError("Only SELECT queries are allowed.")
    forbidden = re.search(r"(?i)\b(insert|update|delete|drop|alter|attach|pragma)\b", cleaned)
    if forbidden:
        raise ValueError("Query contains a disallowed keyword.")
    with get_connection() as conn:
        return pd.read_sql_query(cleaned, conn)


# ---------------- rule-based intent matching ----------------

def _match(patterns, question):
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            return m
    return None


def rule_based_query(question: str):
    q = question.strip().lower()

    if _match([r"revenue.*by region", r"region.*revenue", r"sales by region"], q):
        sql = "SELECT region, ROUND(SUM(revenue),0) AS total_revenue, ROUND(SUM(profit),0) AS total_profit FROM sales GROUP BY region ORDER BY total_revenue DESC"
        return sql, "Revenue and profit grouped by region."

    if _match([r"revenue.*by category", r"category.*revenue", r"sales by category"], q):
        sql = "SELECT category, ROUND(SUM(revenue),0) AS total_revenue, ROUND(SUM(profit),0) AS total_profit FROM sales GROUP BY category ORDER BY total_revenue DESC"
        return sql, "Revenue and profit grouped by product category."

    if _match([r"top (\d+)?\s*products?", r"best.?sell", r"top.?selling"], q):
        m = re.search(r"top\s*(\d+)", q)
        n = int(m.group(1)) if m else 10
        sql = f"SELECT product, category, ROUND(SUM(revenue),0) AS total_revenue, SUM(units_sold) AS units FROM sales GROUP BY product, category ORDER BY total_revenue DESC LIMIT {n}"
        return sql, f"Top {n} products by revenue."

    if _match([r"profit margin", r"margin by"], q):
        sql = "SELECT category, ROUND(SUM(profit)*100.0/SUM(revenue),2) AS profit_margin_pct FROM sales GROUP BY category ORDER BY profit_margin_pct DESC"
        return sql, "Profit margin percentage by category."

    if _match([r"segment", r"loyalty", r"returning customers?"], q):
        sql = "SELECT customer_segment, ROUND(SUM(revenue),0) AS total_revenue, COUNT(*) AS orders FROM sales GROUP BY customer_segment ORDER BY total_revenue DESC"
        return sql, "Revenue and order volume by customer segment."

    if _match([r"month(ly)? trend", r"trend over time", r"revenue by month", r"monthly revenue"], q):
        sql = "SELECT strftime('%Y-%m', order_date) AS month, ROUND(SUM(revenue),0) AS total_revenue FROM sales GROUP BY month ORDER BY month"
        return sql, "Monthly revenue trend across the full dataset."

    if _match([r"quarter", r"quarterly"], q):
        sql = (
            "SELECT strftime('%Y', order_date) || '-Q' || ((CAST(strftime('%m', order_date) AS INTEGER)-1)/3 + 1) AS quarter, "
            "ROUND(SUM(revenue),0) AS total_revenue, ROUND(SUM(profit),0) AS total_profit "
            "FROM sales GROUP BY quarter ORDER BY quarter"
        )
        return sql, "Quarterly revenue and profit."

    if _match([r"weekend", r"day of week", r"weekday"], q):
        sql = (
            "SELECT CASE WHEN CAST(strftime('%w', order_date) AS INTEGER) IN (0,6) THEN 'Weekend' ELSE 'Weekday' END AS day_type, "
            "ROUND(SUM(revenue),0) AS total_revenue, COUNT(*) AS orders FROM sales GROUP BY day_type"
        )
        return sql, "Revenue split between weekday and weekend orders."

    if _match([r"total revenue", r"overall revenue", r"how much revenue"], q):
        sql = "SELECT ROUND(SUM(revenue),0) AS total_revenue, ROUND(SUM(profit),0) AS total_profit, COUNT(*) AS total_orders FROM sales"
        return sql, "Overall revenue, profit, and order count."

    if _match([r"growth", r"year over year", r"yoy"], q):
        sql = (
            "SELECT strftime('%Y', order_date) AS year, ROUND(SUM(revenue),0) AS total_revenue "
            "FROM sales GROUP BY year ORDER BY year"
        )
        return sql, "Year-over-year revenue to assess growth."

    return None, None


def llm_query(question: str):
    """Falls back to an OpenAI call if OPENAI_API_KEY is set. Returns
    (sql, explanation) or (None, None) if no key is configured."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, None
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    prompt = (
        f"You write SQLite SELECT queries. Schema:\n{SCHEMA_DESC}\n"
        f"Question: {question}\n"
        "Respond with ONLY the SQL query, no explanation, no markdown fences."
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    sql = resp.choices[0].message.content.strip().strip("`").replace("sql\n", "")
    return sql, "Generated by GPT from your question and the table schema."


def answer_question(question: str):
    """Main entry point used by the Streamlit app."""
    sql, explanation = rule_based_query(question)
    source = "rule-based"
    if sql is None:
        sql, explanation = llm_query(question)
        source = "llm"
    if sql is None:
        return None, None, None, (
            "I couldn't match that to a known query pattern, and no OPENAI_API_KEY "
            "is set for open-ended questions. Try one of the suggested questions, "
            "or set OPENAI_API_KEY to enable free-form questions."
        )
    df = run_sql(sql)
    return sql, df, source, explanation
