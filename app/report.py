"""Generates a one-page PDF executive summary from the current data."""
import sqlite3
import os
from datetime import datetime
from fpdf import FPDF

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales.db")


def build_summary_pdf(output_path: str):
    conn = sqlite3.connect(DB_PATH)
    totals = conn.execute("SELECT ROUND(SUM(revenue),0), ROUND(SUM(profit),0), COUNT(*) FROM sales").fetchone()
    by_region = conn.execute(
        "SELECT region, ROUND(SUM(revenue),0) FROM sales GROUP BY region ORDER BY 2 DESC"
    ).fetchall()
    by_category = conn.execute(
        "SELECT category, ROUND(SUM(revenue),0), ROUND(SUM(profit)*100.0/SUM(revenue),1) FROM sales GROUP BY category ORDER BY 2 DESC"
    ).fetchall()
    top_products = conn.execute(
        "SELECT product, ROUND(SUM(revenue),0) FROM sales GROUP BY product ORDER BY 2 DESC LIMIT 5"
    ).fetchall()
    conn.close()

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Executive Summary - Sales Performance", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Overview", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Total revenue: Rs {totals[0]:,.0f}", ln=True)
    pdf.cell(0, 6, f"Total profit: Rs {totals[1]:,.0f}", ln=True)
    pdf.cell(0, 6, f"Total orders: {totals[2]:,}", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Revenue by Region", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for region, rev in by_region:
        pdf.cell(0, 6, f"  {region}: Rs {rev:,.0f}", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Category Performance", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for cat, rev, margin in by_category:
        pdf.cell(0, 6, f"  {cat}: Rs {rev:,.0f} revenue, {margin}% margin", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Top 5 Products", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for product, rev in top_products:
        pdf.cell(0, 6, f"  {product}: Rs {rev:,.0f}", ln=True)

    pdf.output(output_path)
    return output_path
