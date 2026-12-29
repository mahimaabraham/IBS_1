import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from config import FARES, FEATURES, FlightState


def solve_fare_milp(revenues, fares, current_fare, hold_tie_bonus=1e-6):
    """Binary MILP selector: choose exactly one fare to maximize revenue."""
    n = len(fares)
    weights = np.array(
        [
            rev
            + (hold_tie_bonus if fare == current_fare else 0.0)
            - (1e-9 * fare)
            for rev, fare in zip(revenues, fares)
        ],
        dtype=float,
    )
    res = milp(
        c=-weights,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(np.ones((1, n)), lb=1.0, ub=1.0),
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    chosen_idx = int(np.argmax(res.x))
    return int(fares[chosen_idx])


def recommend_fare(model, flight, candidate_fares=FARES):
    """Forecast demand with XGBoost, then pick a fare via binary MILP."""
    flight.validate()
    if not candidate_fares or len(set(candidate_fares)) != len(candidate_fares):
        raise ValueError("Candidate fares must be nonempty and distinct")
    if any(fare not in FARES for fare in candidate_fares):
        raise ValueError("Candidate fares must belong to the permitted example set")
    if flight.current_fare not in candidate_fares:
        raise ValueError("Include current fare for a meaningful comparison")

    scenarios = pd.DataFrame(
        [
            {
                "days_left": flight.days_left,
                "seats_left": flight.seats_left,
                "is_weekend": flight.is_weekend,
                "competitor_fare": flight.competitor_fare,
                "price": fare,
            }
            for fare in candidate_fares
        ],
        columns=FEATURES,
    )
    scenarios["predicted_demand"] = np.maximum(0.0, model.predict(scenarios))
    scenarios["expected_sales"] = np.minimum(
        scenarios["predicted_demand"], flight.seats_left
    )
    scenarios["expected_revenue"] = scenarios["price"] * scenarios["expected_sales"]

    chosen = solve_fare_milp(
        revenues=scenarios["expected_revenue"].to_numpy(dtype=float),
        fares=candidate_fares,
        current_fare=flight.current_fare,
    )
    scenarios["recommended"] = scenarios["price"].eq(chosen)
    return chosen, scenarios
