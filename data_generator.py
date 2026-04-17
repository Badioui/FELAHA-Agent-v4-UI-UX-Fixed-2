"""
FELAHA-Agent v3 — Synthetic Data Generator
============================================
Generates realistic Moroccan agricultural price data.

Output: 365 days × 5 cities × 5 products = 9,125 data points

Features:
  - Moroccan seasonality (Ramadan, summer drought, harvest cycles)
  - City-specific markups (transport costs, local supply/demand)
  - Realistic noise and volatility
  - Product-specific price ranges based on Moroccan market realities

Author: FELAHA-Agent Team | ENSAO 2026
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta


# ── Configuration ──────────────────────────────────────────────────────

PRODUCTS = {
    "tomate": {
        "name_ar": "طماطم",
        "base_price": 3.50,
        "volatility": 0.06,
        "seasonal_amplitude": 0.70,
    },
    "pomme_de_terre": {
        "name_ar": "بطاطا",
        "base_price": 2.80,
        "volatility": 0.04,
        "seasonal_amplitude": 0.40,
    },
    "oignon": {
        "name_ar": "بصل",
        "base_price": 3.00,
        "volatility": 0.07,
        "seasonal_amplitude": 0.90,
    },
    "carotte": {
        "name_ar": "جزر",
        "base_price": 2.50,
        "volatility": 0.04,
        "seasonal_amplitude": 0.30,
    },
    "courgette": {
        "name_ar": "كوسا",
        "base_price": 3.20,
        "volatility": 0.05,
        "seasonal_amplitude": 0.50,
    },
}

CITIES = {
    "Casablanca": {"markup": 1.00, "noise": 0.03},
    "Rabat": {"markup": 0.98, "noise": 0.03},
    "Marrakech": {"markup": 0.93, "noise": 0.04},
    "Fes": {"markup": 1.03, "noise": 0.04},
    "Oujda": {"markup": 1.08, "noise": 0.05},
}

# Seasonal patterns (month → multiplier)
# Higher = more expensive (demand > supply)
SEASONAL_COEFFICIENTS = {
    1: 1.15,    # January — winter, Ramadan effect
    2: 1.05,    # February
    3: 1.00,    # March — transition
    4: 0.85,    # April — spring harvest begins
    5: 0.78,    # May — peak harvest
    6: 0.85,    # June — summer transition
    7: 1.10,    # July — heat begins
    8: 1.20,    # August — peak heat, drought
    9: 1.05,    # September — recovery
    10: 0.88,   # October — autumn harvest
    11: 0.92,   # November
    12: 1.25,   # December — Ramadan + winter
}


def generate_synthetic_data(days=365, products=None, cities=None, start_date=None):
    """
    Generate synthetic price data with Moroccan market characteristics.

    Args:
        days: Number of days to generate (default: 365)
        products: List of product keys (default: all)
        cities: List of city names (default: all)
        start_date: Start date string (default: 2025-01-01)

    Returns:
        pandas DataFrame with columns: date, ville, produit, prix_gros
    """
    if products is None:
        products = list(PRODUCTS.keys())
    if cities is None:
        cities = list(CITIES.keys())
    if start_date is None:
        start_date = "2025-01-01"

    start = datetime.strptime(start_date, "%Y-%m-%d")
    np.random.seed(42)  # Reproducibility

    records = []

    for city_name, city_config in CITIES.items():
        if city_name not in cities:
            continue

        for product_key, product_config in PRODUCTS.items():
            if product_key not in products:
                continue

            base = product_config["base_price"] * city_config["markup"]
            vol = product_config["volatility"]
            seasonal_amp = product_config["seasonal_amplitude"]

            # Generate daily prices
            prices = []
            for day in range(days):
                date = start + timedelta(days=day)
                month = date.month

                # Seasonal component (sinusoidal + monthly coefficients)
                seasonal_factor = SEASONAL_COEFFICIENTS.get(month, 1.0)
                # Add smooth sinusoidal variation
                day_of_year = date.timetuple().tm_yday
                sinusoidal = np.sin(2 * np.pi * (day_of_year - 80) / 365)  # Peak in August
                seasonal = seasonal_factor + (sinusoidal * seasonal_amp * 0.3)

                # Trend (slight upward trend over time)
                trend = 1.0 + (day / days) * 0.03

                # Random noise (daily fluctuations)
                noise = np.random.normal(0, base * vol)

                # Occasional spikes (market shocks)
                if np.random.random() < 0.02:  # 2% chance of spike
                    spike = np.random.uniform(0.05, 0.15) * base
                else:
                    spike = 0

                # Occasional dips
                if np.random.random() < 0.015:  # 1.5% chance of dip
                    dip = -np.random.uniform(0.05, 0.15) * base
                else:
                    dip = 0

                # Calculate final price
                price = base * seasonal * trend + noise + spike + dip
                price = max(0.5, round(price, 2))  # Minimum 0.5 MAD

                # City-specific noise
                city_noise = np.random.normal(0, base * city_config["noise"])
                price += city_noise
                price = max(0.5, round(price, 2))

                records.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "ville": city_name,
                    "produit": product_key,
                    "prix_gros": price,
                })

    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['date', 'ville', 'produit']).reset_index(drop=True)

    return df


def save_data(df, output_dir="data"):
    """Save DataFrame to JSON and generate statistics."""
    os.makedirs(output_dir, exist_ok=True)

    # Save main data
    prices_path = os.path.join(output_dir, "prices.json")
    df.to_json(prices_path, orient='records', force_ascii=False, indent=2, date_format='iso')

    # Generate and save statistics
    stats = {}
    for product in df['produit'].unique():
        prod_df = df[df['produit'] == product]
        stats[product] = {
            "mean_price": round(prod_df['prix_gros'].mean(), 3),
            "std_price": round(prod_df['prix_gros'].std(), 3),
            "min_price": round(prod_df['prix_gros'].min(), 3),
            "max_price": round(prod_df['prix_gros'].max(), 3),
            "median_price": round(prod_df['prix_gros'].median(), 3),
            "data_points": len(prod_df),
            "cities": list(prod_df['ville'].unique()),
        }

    stats_path = os.path.join(output_dir, "data_statistics.json")
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Data saved to {prices_path}")
    print(f"Statistics saved to {stats_path}")
    print(f"Total records: {len(df):,}")
    print(f"Products: {df['produit'].nunique()}")
    print(f"Cities: {df['ville'].nunique()}")
    print(f"Date range: {df['date'].min().strftime('%Y-%m-%d')} → {df['date'].max().strftime('%Y-%m-%d')}")

    return stats


# ── Self-Test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("FELAHA-Agent v3 — Data Generator Self-Test")
    print("=" * 60)

    df = generate_synthetic_data(days=365)
    stats = save_data(df)

    print("\n--- Data Sample ---")
    print(df.head(10).to_string())

    print("\n--- Statistics ---")
    for product, s in stats.items():
        print(f"  {product}: mean={s['mean_price']:.2f}, std={s['std_price']:.2f}, "
              f"range=[{s['min_price']:.2f}, {s['max_price']:.2f}]")

    # Check seasonality
    print("\n--- Seasonality Check (Tomate in Casablanca) ---")
    tomate_casa = df[(df['produit'] == 'tomate') & (df['ville'] == 'Casablanca')]
    monthly_avg = tomate_casa.groupby(tomate_casa['date'].dt.month)['prix_gros'].mean()
    for month, avg in monthly_avg.items():
        print(f"  Month {month:2d}: {avg:.2f} MAD/kg")

    print("\n" + "=" * 60)
    print("Data generation complete!")
    print("=" * 60)
