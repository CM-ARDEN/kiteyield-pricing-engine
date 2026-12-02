import numpy as np
import pandas as pd


FLIGHT_PROFILES = {
    "KY-101": {"capacity": 180, "base_price": 2400.0, "elasticity": -1.45, "season_mult": 1.15},
    "KY-204": {"capacity": 150, "base_price": 3200.0, "elasticity": -1.15, "season_mult": 1.05},
    "KY-310": {"capacity": 120, "base_price": 4500.0, "elasticity": -0.85, "season_mult": 1.25},
}

CABIN_CONFIG = {
    "Ekonomi": {"price_mult": 1.00, "elasticity_shift": -0.20, "seat_share": 0.65},
    "Esnek": {"price_mult": 1.35, "elasticity_shift": 0.15, "seat_share": 0.25},
    "Öncelikli": {"price_mult": 1.80, "elasticity_shift": 0.35, "seat_share": 0.10},
}


def generate_historical_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Sentetik sefer fiyatlandirma ve talep veri seti uretir."""
    rng = np.random.default_rng(seed)
    rows = []

    flight_codes = list(FLIGHT_PROFILES.keys())
    cabins = list(CABIN_CONFIG.keys())

    for _ in range(n_samples):
        f_code = rng.choice(flight_codes)
        cabin = rng.choice(cabins, p=[0.6, 0.25, 0.15])

        f_info = FLIGHT_PROFILES[f_code]
        c_info = CABIN_CONFIG[cabin]

        cabin_cap = max(10, int(round(f_info["capacity"] * c_info["seat_share"])))
        days_left = int(rng.integers(1, 91))
        load_factor_sold = float(np.clip(1.0 - (days_left / 95.0) + rng.normal(0, 0.12), 0.05, 0.96))
        seats_left = max(1, int(round(cabin_cap * (1.0 - load_factor_sold))))

        weekend_boost = 1.12 if rng.random() < 0.35 else 1.0
        urgency_boost = 1.0 + 0.45 * np.exp(-days_left / 18.0)
        season_factor = round(float(f_info["season_mult"] * weekend_boost * urgency_boost), 4)

        elasticity = round(float(min(-0.25, f_info["elasticity"] + c_info["elasticity_shift"] + rng.normal(0, 0.08))), 4)

        ref_price = f_info["base_price"] * c_info["price_mult"] * season_factor
        competitor_price = round(float(max(500.0, ref_price * rng.uniform(0.82, 1.22))), 2)
        offered_price = round(float(max(500.0, competitor_price * rng.uniform(0.85, 1.20))), 2)

        price_ratio = offered_price / max(competitor_price, 1.0)
        comp_effect = price_ratio ** elasticity

        expected_demand = max(
            0.2,
            (cabin_cap * 0.14) * season_factor * comp_effect * (1.0 + 0.35 * (seats_left / cabin_cap))
        )
        realized_sales = int(min(seats_left, rng.poisson(lam=expected_demand)))
        revenue = round(realized_sales * offered_price, 2)

        rows.append({
            "flight_code": f_code,
            "cabin_class": cabin,
            "days_to_departure": days_left,
            "cabin_capacity": cabin_cap,
            "seats_left": seats_left,
            "competitor_price": competitor_price,
            "season_factor": season_factor,
            "elasticity": elasticity,
            "offered_price": offered_price,
            "expected_demand": round(float(expected_demand), 2),
            "realized_sales": realized_sales,
            "revenue": revenue,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_historical_dataset()
    print(df.head(5).to_string(index=False))
    print("\nToplam satir:", len(df))