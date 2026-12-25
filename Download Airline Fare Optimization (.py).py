"""
AIRLINE DYNAMIC PRICING - PYTHON PROOF OF CONCEPT

Problem Statement:
Given a flight currently priced at Rs 10,000, determine whether
the airline should decrease the fare to Rs 9,000, maintain Rs 10,000,
or increase it to Rs 11,000.

Methodology:
1. Generate synthetic airline booking-demand data.
2. Train an XGBoost regression model.
3. Evaluate predictions using MAE, MSE and RMSE.
4. Predict demand at three candidate fares.
5. Apply remaining-seat inventory constraints.
6. Use discrete Grid Search to maximise estimated revenue.
7. Recommend the best candidate fare.

All data and demand relationships are synthetic.
This program is an educational proof of concept.

Install:
pip install numpy pandas scikit-learn xgboost
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

FARES = (9000, 10000, 11000)

FEATURES = [
    "days_left",
    "seats_left",
    "is_weekend",
    "competitor_fare",
    "price"
]

PERIOD_DAYS = 5


# =====================================
