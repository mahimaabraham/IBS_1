import numpy as np
import pandas as pd

from config import FARES, PERIOD_DAYS, SEED


def make_synthetic_data(n_flights=350, periods=5):
    """Each row represents one non-overlapping five-day booking period."""
    if n_flights < 2 or not 1 <= periods <= 5:
        raise ValueError("Use at least two flights and 1-5 booking periods")
    rng = np.random.default_rng(SEED)
    rows = []
    for flight_id in range(n_flights):
        route_factor = rng.uniform(0.75, 1.35)
        competitor_fare = int(rng.choice([9500, 10000, 10500, 11000]))
        is_weekend = int(rng.integers(0, 2))
        seats_left = int(rng.integers(40, 145))
        for period in range(periods):
            if seats_left == 0:
                break
            days_left = 25 - PERIOD_DAYS * period
            price = int(rng.choice(FARES))
            mean_demand = (
                10 * route_factor
                - 0.0020 * (price - 10000)
                - 0.0010 * (price - competitor_fare)
                + 1.5 * is_weekend
                + 0.05 * days_left
            )
            latent_demand = int(rng.poisson(max(0.5, mean_demand)))
            observed_bookings = min(latent_demand, seats_left)
            rows.append({
                "flight_id": flight_id,
                "days_left": days_left,
                "seats_left": seats_left,
                "is_weekend": is_weekend,
                "competitor_fare": competitor_fare,
                "price": price,
                "latent_demand": latent_demand,
                "observed_bookings": observed_bookings,
            })
            seats_left -= observed_bookings
    return pd.DataFrame(rows)
