import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from config import FEATURES, SEED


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