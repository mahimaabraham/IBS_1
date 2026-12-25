from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from xgboost import XGBRegressor

SEED = 42
CANDIDATE_FARES = (9000, 10000, 11000)
FEATURES = ["days_left", "seats_left", "is_weekend", "competitor_fare", "price"]


# ============================================================================
# 1. Make sample flight data
# ============================================================================
def make_synthetic_data(n_flights: int = 350, snapshots: int = 5) -> pd.DataFrame:
    """Make example flights. Keep demand and actual bookings separate."""
    rng = np.random.default_rng(SEED)
    rows = []
    for flight_id in range(n_flights):
        route_multiplier = rng.uniform(0.75, 1.35)
        competitor_fare = int(rng.choice([9500, 10000, 10500, 11000]))
        is_weekend = int(rng.integers(0, 2))
        seats_left = int(rng.integers(18, 145))
        for step in range(snapshots):
            days_left = max(1, 29 - 5 * step + int(rng.integers(-2, 3)))
            price = int(rng.choice(CANDIDATE_FARES))
            # Higher fares usually mean fewer bookings in this example.
            price_slope = 0.0012 if days_left <= 7 else 0.0028
            expected_demand = (
                10 * route_multiplier
                - price_slope * (price - 10000)
                - 0.0015 * (price - competitor_fare)
                + 1.8 * is_weekend
                + 0.08 * days_left
            )
            expected_demand = float(np.clip(expected_demand, 0.5, 30))
            latent_demand = int(rng.poisson(expected_demand))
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


# ============================================================================
# 2. Train and check the demand model
# ============================================================================
def train_demand_model(data: pd.DataFrame):
    """Train XGBoost using separate flights for training and testing."""
    X, y, groups = data[FEATURES], data["latent_demand"], data["flight_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx]))

    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    model = XGBRegressor(
        objective="reg:squarederror",
        monotone_constraints=(0, 0, 0, 0, -1),  # demand should not rise with price
        random_state=SEED,
        n_jobs=1,
    )
    grid = GridSearchCV(
        model,
        param_grid={
            "max_depth": [2, 3],
            "n_estimators": [80, 140],
            "learning_rate": [0.05, 0.1],
        },
        cv=GroupKFold(n_splits=3),
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    grid.fit(X_train, y_train, groups=groups.iloc[train_idx])
    fitted = grid.best_estimator_

    print("\nMODEL CHECK")
    print(f"Synthetic rows: {len(data):,}; distinct flights: {data.flight_id.nunique()}")
    print(f"Best hyperparameters: {grid.best_params_}")
    print("Predicting demand from sample data")
    for name, predictor in [("Mean baseline", baseline), ("XGBoost", fitted)]:
        pred = np.maximum(0, predictor.predict(X_test))
        print(f"{name:14s} MAE={mean_absolute_error(y_test, pred):.2f}  "
              f"RMSE={np.sqrt(mean_squared_error(y_test, pred)):.2f}  "
              f"R2={r2_score(y_test, pred):.3f}")
    print("Prediction error by fare:")
    predictions = np.maximum(0, fitted.predict(X_test))
    for fare in CANDIDATE_FARES:
        mask = X_test["price"].to_numpy() == fare
        if mask.any():
            print(f"  INR {fare:,}: MAE={mean_absolute_error(y_test.to_numpy()[mask], predictions[mask]):.2f} "
                  f"({mask.sum()} observations)")
    return fitted


@dataclass(frozen=True)
class FlightState:
    days_left: int
    seats_left: int
    is_weekend: int
    competitor_fare: float
    current_fare: int = 10000

    def validate(self):
        if self.days_left < 0 or self.seats_left < 0:
            raise ValueError("days_left and seats_left must be nonnegative")
        if self.is_weekend not in (0, 1):
            raise ValueError("is_weekend must be 0 or 1")
        if self.competitor_fare <= 0 or self.current_fare <= 0:
            raise ValueError("fares must be positive")


# ============================================================================
# 3. Predict bookings at each ticket price
# ============================================================================
def forecast_demand(model, flight: FlightState, fares=CANDIDATE_FARES):
    flight.validate()
    if not fares or any(p <= 0 for p in fares) or len(set(fares)) != len(fares):
        raise ValueError("Candidate fares must be distinct positive values")
    scenarios = pd.DataFrame([
        {"days_left": flight.days_left, "seats_left": flight.seats_left,
         "is_weekend": flight.is_weekend, "competitor_fare": flight.competitor_fare,
         "price": p}
        for p in fares
    ], columns=FEATURES)
    scenarios["predicted_demand"] = np.maximum(0.0, model.predict(scenarios))
    return scenarios


# ============================================================================
# 4. Compare prices and pick the best one
# ============================================================================
def illustrative_bid_price(flight: FlightState, capacity: int = 180) -> float:
    """Estimate what saving a seat might be worth (example values only)."""
    if capacity <= 0 or flight.seats_left > capacity:
        raise ValueError("Capacity must be positive and >= remaining seats")
    load_factor = 1 - flight.seats_left / capacity
    return 8200 + 1400 * load_factor + (700 if flight.days_left <= 7 else 0)


def optimize_fare(forecasts: pd.DataFrame, flight: FlightState,
                  objective: str = "revenue", bid_price: float = 0.0):
    """Compare the three fares using revenue or seat-adjusted value."""
    flight.validate()
    if objective not in ("revenue", "inventory_adjusted"):
        raise ValueError("objective must be 'revenue' or 'inventory_adjusted'")
    if not np.isfinite(bid_price) or bid_price < 0:
        raise ValueError("bid_price must be finite and nonnegative")
    result = forecasts.copy()
    result["expected_sales"] = np.minimum(
        result["predicted_demand"].clip(lower=0), flight.seats_left
    )
    result["expected_revenue"] = result["price"] * result["expected_sales"]
    result["inventory_adjusted_value"] = (
        result["price"] - bid_price
    ) * result["expected_sales"]
    metric = "expected_revenue" if objective == "revenue" else "inventory_adjusted_value"
    result["objective_score"] = result[metric]
    result["is_current_fare"] = result["price"].eq(flight.current_fare)
    result = result.sort_values(
        ["objective_score", "is_current_fare", "price"],
        ascending=[False, False, True], kind="stable"
    ).reset_index(drop=True)
    chosen = int(result.iloc[0]["price"])
    result["recommended"] = result["price"].eq(chosen)
    return chosen, result.sort_values("price").reset_index(drop=True)


# ============================================================================
# 5. Show the result clearly
# ============================================================================
def show_decision(model, label: str, flight: FlightState):
    print(f"\n{label}")
    print("-" * len(label))
    forecasts = forecast_demand(model, flight)
    bid = illustrative_bid_price(flight)
    revenue_choice, revenue_table = optimize_fare(forecasts, flight, "revenue")
    adjusted_choice, adjusted_table = optimize_fare(
        forecasts, flight, "inventory_adjusted", bid_price=bid
    )
    display = revenue_table[["price", "predicted_demand", "expected_sales", "expected_revenue"]].copy()
    display["seat_adjusted"] = adjusted_table["inventory_adjusted_value"]
    print(f"Current: Rs {flight.current_fare:,} | Seats: {flight.seats_left} | "
          f"Days left: {flight.days_left} | Competitor: Rs {flight.competitor_fare:,.0f}")
    print(f"{'Fare':>9} {'Demand':>8} {'Sales':>8} {'Revenue':>13} {'Seat-adjusted':>15}")
    for row in display.itertuples():
        print(f"{row.price:>9,} {row.predicted_demand:>8.1f} "
              f"{row.expected_sales:>8.1f} {row.expected_revenue:>13,.0f} "
              f"{row.seat_adjusted:>15,.0f}")
    print(f"Estimated seat value (example): Rs {bid:,.0f}")
    for objective, choice, table in [
        ("Immediate expected revenue", revenue_choice, revenue_table),
        ("Inventory-adjusted value", adjusted_choice, adjusted_table),
    ]:
        winner = table.loc[table.price.eq(choice)].iloc[0]
        current = table.loc[table.price.eq(flight.current_fare)].iloc[0]
        action = "MAINTAIN" if choice == flight.current_fare else (
            "INCREASE" if choice > flight.current_fare else "DECREASE"
        )
        gain = winner.objective_score - current.objective_score
        print(f"{objective}: {action} to Rs {choice:,} "
              f"(Rs {gain:,.0f} better than keeping Rs {flight.current_fare:,})")
    print("The recommended fare has the highest score for that method.")
    return revenue_choice, adjusted_choice


# ============================================================================
# 6. Try the main question and two other flight situations
# ============================================================================
def main():
    print("AIRLINE TICKET PRICE RECOMMENDATION")
    print("XGBoost predicts demand. A separate calculation chooses the fare.")
    data = make_synthetic_data()
    model = train_demand_model(data)
    scenarios = [
        ("1. Main example", FlightState(7, 18, 1, 10200)),
        ("2. Plenty of seats", FlightState(25, 100, 1, 10200)),
        ("3. Very few seats", FlightState(5, 10, 1, 10200)),
    ]
    for label, flight in scenarios:
        show_decision(model, label, flight)
    print("\nREMEMBER")
    print("XGBoost predicts demand; it does not pick the fare.")
    print("Best means best of these three fares for the chosen goal.")
    print("The data and seat values are examples, not real airline figures.")
    print("Real pricing needs real data, business rules and testing.")


if __name__ == "__main__":
    main()
