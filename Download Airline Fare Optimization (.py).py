    )

    print("\n" + "=" * 55)
    print("FLIGHT PRICING SCENARIO")
    print("=" * 55)

    print(f"Current ticket fare : Rs {flight.current_fare:,}")
    print(f"Remaining seats     : {flight.seats_left}")
    print(f"Days until departure: {flight.days_left}")
    print(f"Competitor fare     : Rs {flight.competitor_fare:,}")
    print(f"Prediction horizon  : {PERIOD_DAYS} days")

    print("\nGRID SEARCH RESULTS")

    print(
        results[
            [
                "price",
                "predicted_demand",
                "expected_sales",
                "expected_revenue",
                "recommended"
            ]
        ].to_string(
            index=False,
            formatters={
                "predicted_demand": "{:.2f}".format,
                "expected_sales": "{:.2f}".format,
                "expected_revenue": "{:,.0f}".format
            }
        )
    )

    # Determine the pricing action.

    if recommended_price == flight.current_fare:
        action = "MAINTAIN"

    elif recommended_price > flight.current_fare:
        action = "INCREASE"

    else:
        action = "DECREASE"

    print("\n" + "=" * 55)
    print("FINAL PRICING RECOMMENDATION")
    print("=" * 55)

    print(
        f"Recommended action: {action} the fare"
    )

    print(
        f"Recommended price : Rs {recommended_price:,}"
    )

    print(
        "\nThe recommended fare produces the highest estimated "
        "immediate revenue among the evaluated candidates."
    )

    print(
        "\nLIMITATION: The dataset and demand relationships "
        "are synthetic. This result does not establish "
        "actual airline revenue improvement."
    )


# ============================================================
# 7. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
