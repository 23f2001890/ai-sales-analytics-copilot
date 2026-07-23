"""
Generates a synthetic but realistic retail transactions dataset and loads it
into a local SQLite database (data/sales.db). Deterministic (seeded) so
results are reproducible - important since you'll need to explain the exact
numbers in an interview.

Run: python app/generate_data.py
"""
import os
import sqlite3
import numpy as np
import pandas as pd
from datetime import date, timedelta

os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

np.random.seed(42)

REGIONS = ["North", "South", "East", "West", "Central"]
CATEGORIES = {
    "Electronics": ["Wireless Earbuds", "Smart Watch", "Bluetooth Speaker", "Power Bank", "Laptop Stand"],
    "Apparel": ["Cotton T-Shirt", "Denim Jacket", "Running Shoes", "Wool Sweater", "Sports Cap"],
    "Home & Kitchen": ["Air Fryer", "Ceramic Mug Set", "LED Desk Lamp", "Non-stick Pan", "Storage Boxes"],
    "Beauty": ["Face Serum", "Sunscreen SPF50", "Hair Dryer", "Lip Balm Set", "Body Lotion"],
    "Grocery": ["Organic Almonds", "Green Tea Pack", "Olive Oil 1L", "Protein Bars", "Instant Coffee"],
}
SEGMENTS = ["New", "Returning", "Loyalty"]

START = date(2024, 1, 1)
END = date(2026, 6, 30)
N_DAYS = (END - START).days

# base demand per category (units/day) with seasonality + weekly pattern
CATEGORY_BASE = {"Electronics": 18, "Apparel": 22, "Home & Kitchen": 15, "Beauty": 20, "Grocery": 30}
CATEGORY_PRICE = {"Electronics": (800, 4500), "Apparel": (400, 2500),
                   "Home & Kitchen": (300, 3000), "Beauty": (150, 1200), "Grocery": (100, 600)}
CATEGORY_MARGIN = {"Electronics": 0.22, "Apparel": 0.35, "Home & Kitchen": 0.28, "Beauty": 0.40, "Grocery": 0.18}

rows = []
order_id = 100000

for d in range(N_DAYS):
    the_date = START + timedelta(days=d)
    month = the_date.month
    dow = the_date.weekday()  # 0=Mon
    # seasonality: Oct-Dec festive boost, weekends busier
    season_mult = 1.35 if month in (10, 11, 12) else (1.15 if month in (3, 4) else 1.0)
    weekend_mult = 1.25 if dow >= 5 else 1.0
    # mild year-over-year growth
    growth_mult = 1.0 + (d / N_DAYS) * 0.28

    for category, products in CATEGORIES.items():
        base = CATEGORY_BASE[category]
        expected_orders = base * season_mult * weekend_mult * growth_mult
        n_orders = np.random.poisson(max(expected_orders, 1))
        for _ in range(n_orders):
            product = np.random.choice(products)
            region = np.random.choice(REGIONS, p=[0.28, 0.22, 0.18, 0.20, 0.12])
            segment = np.random.choice(SEGMENTS, p=[0.35, 0.45, 0.20])
            lo, hi = CATEGORY_PRICE[category]
            unit_price = round(np.random.uniform(lo, hi), 2)
            units = np.random.choice([1, 1, 1, 2, 2, 3], p=[0.45, 0.2, 0.15, 0.1, 0.06, 0.04])
            revenue = round(unit_price * units, 2)
            margin = CATEGORY_MARGIN[category] + np.random.normal(0, 0.03)
            margin = min(max(margin, 0.05), 0.6)
            cost = round(revenue * (1 - margin), 2)
            profit = round(revenue - cost, 2)
            order_id += 1
            rows.append({
                "order_id": order_id,
                "order_date": the_date.isoformat(),
                "region": region,
                "category": category,
                "product": product,
                "customer_segment": segment,
                "units_sold": int(units),
                "unit_price": unit_price,
                "revenue": revenue,
                "cost": cost,
                "profit": profit,
            })

df = pd.DataFrame(rows)
print(f"Generated {len(df):,} transactions from {START} to {END}")
print(df.groupby("category")["revenue"].sum().round(0))

df.to_csv("data/sales_transactions.csv", index=False)

conn = sqlite3.connect("data/sales.db")
df.to_sql("sales", conn, if_exists="replace", index=False)
conn.execute("CREATE INDEX IF NOT EXISTS idx_date ON sales(order_date)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_category ON sales(category)")
conn.commit()
conn.close()
print("Saved data/sales_transactions.csv and data/sales.db")
