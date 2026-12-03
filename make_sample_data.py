"""Create SYNTHETIC demo data. These are not real air traffic records."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
rows = []
for i, d in enumerate(dates):
    season = 1 + 0.2 * np.sin(2 * np.pi * (d.month - 3) / 12)
    for a, airline in enumerate("ABCDEF"):
        for r, route in enumerate(["DEL-BOM", "DEL-BLR", "BOM-GOI", "BLR-HYD", "DEL-CCU", "MAA-DEL"]):
            for f in range(5):
                flights = int(rng.integers(20, 60))
                pax = int(flights * 150 * min(season * rng.normal(0.75, 0.08) + i * 0.001, 1))
                cost = flights * (300000 + 40000 * r) * rng.normal(1, 0.1)
                rows.append((d.date(), f"Airline {airline}", route, flights, pax, round(cost)))
cols = ["date", "airline", "route", "flights", "passengers", "operating_cost"]
pd.DataFrame(rows, columns=cols).to_csv("sample_data.csv", index=False)
