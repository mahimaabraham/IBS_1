from dataclasses import dataclass

SEED = 42
FARES = (9000, 10000, 11000)
FEATURES = ["days_left", "seats_left", "is_weekend", "competitor_fare", "price"]
PERIOD_DAYS = 5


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
