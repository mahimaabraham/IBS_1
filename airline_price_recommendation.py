from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

SEED = 42
FARES = (9000, 10000, 11000)
FEATURES = ["days_left", "seats_left", "is_weekend", "competitor_fare", "price"]
PERIOD_DAYS = 5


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
            # Assumed simulation coefficients, not estimated airline relationships.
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


def train_xgboost(data):
    """Train and evaluate on held-out flight IDs (not a time split)."""
    x, y, groups = data[FEATURES], data["latent_demand"], data["flight_id"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(split.split(x, y, groups))
    assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx]))
    model = XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        objective="reg:squarederror",
        monotone_constraints={"price": -1},
        random_state=SEED,
        n_jobs=1,
    )
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    actual = y.iloc[test_idx]
    predicted = np.maximum(0, model.predict(x.iloc[test_idx]))
    mse = mean_squared_error(actual, predicted)
    print("MODEL EVALUATION (SYNTHETIC LATENT DEMAND)")
    print(f"Training rows: {len(train_idx)} | Test rows: {len(test_idx)}")
    print(f"MAE : {mean_absolute_error(actual, predicted):.3f} bookings")
    print(f"MSE : {mse:.3f} bookings squared")
    print(f"RMSE: {np.sqrt(mse):.3f} bookings")
    return model


@dataclass(frozen=True)
class FlightState:
    days_left: int = 10
    seats_left: int = 40
    is_weekend: int = 1
    competitor_fare: int = 10200
    current_fare: int = 10000

    def validate(self):
        if self.days_left not in (5, 10, 15, 20, 25):
            raise ValueError("days_left must match training snapshots: 5, 10, 15, 20, 25")
        if not 0 <= self.seats_left <= 144:
            raise ValueError("seats_left must be between 0 and 144")
        if self.is_weekend not in (0, 1):
            raise ValueError("is_weekend must be 0 or 1")
        if self.competitor_fare <= 0 or self.current_fare not in FARES:
            raise ValueError("Invalid fare")


def solve_fare_milp(revenues, fares, current_fare, hold_tie_bonus=1e-6):
    """Binary MILP selector: choose exactly one fare to maximize revenue."""
    n = len(fares)
    # Tiny tie-breaker keeps current_fare on exact ties, then lower fare.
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


def main():
    print("AIRLINE FARE RECOMMENDATION: XGBOOST + MILP FARE SEARCH")
    print("All data, demand relationships and results are synthetic.\n")
    data = make_synthetic_data()
    model = train_xgboost(data)
    flight = FlightState()
    chosen, table = recommend_fare(model, flight)

    print("\nPRICING DECISION")
    print(f"Current fare: Rs {flight.current_fare:,}")
    print(f"Remaining seats: {flight.seats_left}; days until departure: {flight.days_left}")
    print(f"Prediction horizon: next {PERIOD_DAYS} days")
    print(
        table[
            [
                "price",
                "predicted_demand",
                "expected_sales",
                "expected_revenue",
                "recommended",
            ]
        ].to_string(
            index=False,
            formatters={
                "predicted_demand": "{:.2f}".format,
                "expected_sales": "{:.2f}".format,
                "expected_revenue": "{:,.0f}".format,
            },
        )
    )
    action = (
        "MAINTAIN"
        if chosen == flight.current_fare
        else ("INCREASE" if chosen > flight.current_fare else "DECREASE")
    )
    print(f"\nRecommendation: {action} fare to Rs {chosen:,}")
    print("This maximises estimated immediate revenue among the evaluated fares.")
    print("It does not establish real-world revenue improvement or causal price response.")


if __name__ == "__main__":
    main()
