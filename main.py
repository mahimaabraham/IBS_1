from config import FlightState, PERIOD_DAYS
from data import make_synthetic_data
from model import train_xgboost
from optimizer import recommend_fare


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
