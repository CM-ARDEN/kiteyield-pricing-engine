import numpy as np
import pandas as pd

from demand_model import predict_demand, train_demand_model


def optimize_price(
    pipeline,
    flight_code: str,
    cabin_class: str,
    days_to_departure: int,
    cabin_capacity: int,
    seats_left: int,
    competitor_price: float,
    season_factor: float,
    elasticity: float,
    current_price: float | None = None,
    n_candidates: int = 80,
) -> dict:
    """Kalan koltuk ve kalan gun kosullarina gore beklenen geliri maksimize eden fiyati bulur."""
    ref_price = float(current_price) if current_price is not None else float(competitor_price)
    min_price = max(500.0, round(min(competitor_price, ref_price) * 0.65, 2))
    max_price = max(min_price + 200.0, round(max(competitor_price, ref_price) * 1.45, 2))

    price_grid = np.linspace(min_price, max_price, n_candidates)
    expected_sales = predict_demand(
        pipeline=pipeline,
        flight_code=flight_code,
        cabin_class=cabin_class,
        days_to_departure=days_to_departure,
        cabin_capacity=cabin_capacity,
        seats_left=seats_left,
        competitor_price=competitor_price,
        season_factor=season_factor,
        elasticity=elasticity,
        offered_prices=price_grid,
    )

    # Kalan koltuk az ve kalkisa cok gun varsa erken tuketimi hafif dizginleyen guvenlik katsayisi
    scarcity_ratio = seats_left / max(1, cabin_capacity)
    if days_to_departure > 25 and scarcity_ratio < 0.25:
        scarcity_penalty = 0.92
    else:
        scarcity_penalty = 1.0

    expected_revenue = price_grid * expected_sales * scarcity_penalty
    best_idx = int(np.argmax(expected_revenue))

    optimal_price = round(float(price_grid[best_idx]), 2)
    optimal_sales = round(float(expected_sales[best_idx]), 2)
    optimal_revenue = round(float(expected_revenue[best_idx]), 2)

    if current_price is not None:
        curr_sales = float(
            predict_demand(
                pipeline=pipeline,
                flight_code=flight_code,
                cabin_class=cabin_class,
                days_to_departure=days_to_departure,
                cabin_capacity=cabin_capacity,
                seats_left=seats_left,
                competitor_price=competitor_price,
                season_factor=season_factor,
                elasticity=elasticity,
                offered_prices=np.array([float(current_price)]),
            )[0]
        )
        current_revenue = round(float(current_price) * curr_sales * scarcity_penalty, 2)
    else:
        current_revenue = None

    curve_df = pd.DataFrame({
        "price": np.round(price_grid, 2),
        "expected_sales": np.round(expected_sales, 2),
        "expected_revenue": np.round(expected_revenue, 2),
    })

    return {
        "optimal_price": optimal_price,
        "expected_sales": optimal_sales,
        "expected_revenue": optimal_revenue,
        "current_revenue": current_revenue,
        "revenue_lift": round(optimal_revenue - current_revenue, 2) if current_revenue is not None else None,
        "curve_df": curve_df,
    }


if __name__ == "__main__":
    pipe, _ = train_demand_model()
    result = optimize_price(
        pipeline=pipe,
        flight_code="KY-101",
        cabin_class="Ekonomi",
        days_to_departure=14,
        cabin_capacity=117,
        seats_left=28,
        competitor_price=2850.0,
        season_factor=1.25,
        elasticity=-1.55,
        current_price=2700.0,
    )
    print("En uygun fiyat:", result["optimal_price"])
    print("Beklenen satis:", result["expected_sales"])
    print("Beklenen gelir:", result["expected_revenue"])
    print("Mevcut fiyata gore gelir farki:", result["revenue_lift"])