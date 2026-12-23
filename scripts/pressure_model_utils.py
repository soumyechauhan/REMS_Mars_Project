import numpy as np
import pandas as pd

MARS_SOL_SECONDS = 88775.244

BASE_FEATURES = [
    "sol",
    "local_solar_seconds",
    "time_sin",
    "time_cos",
    "solar_longitude",
    "season_sin",
    "season_cos",
]


def build_pressure_features(data):

    seconds = pd.to_numeric(
        data["local_solar_seconds"],
        errors="coerce"
    ).to_numpy(dtype=float)

    longitude = pd.to_numeric(
        data["solar_longitude"],
        errors="coerce"
    ).to_numpy(dtype=float)

    daily_angle = (
        2 * np.pi *
        np.mod(seconds, MARS_SOL_SECONDS)
        / MARS_SOL_SECONDS
    )

    seasonal_angle = np.deg2rad(
        np.mod(longitude, 360)
    )

    features = {}

    for k in range(1, 5):

        features[f"daily_sin_{k}"] = np.sin(
            k * daily_angle
        )

        features[f"daily_cos_{k}"] = np.cos(
            k * daily_angle
        )

    for k in range(1, 5):

        features[f"season_sin_{k}"] = np.sin(
            k * seasonal_angle
        )

        features[f"season_cos_{k}"] = np.cos(
            k * seasonal_angle
        )

    for daily_k in (1, 2):

        for season_k in (1, 2):

            ds = np.sin(daily_k * daily_angle)
            dc = np.cos(daily_k * daily_angle)

            ss = np.sin(season_k * seasonal_angle)
            sc = np.cos(season_k * seasonal_angle)

            prefix = f"interaction_d{daily_k}_s{season_k}"

            features[f"{prefix}_ss"] = ds * ss
            features[f"{prefix}_sc"] = ds * sc
            features[f"{prefix}_cs"] = dc * ss
            features[f"{prefix}_cc"] = dc * sc

    return pd.DataFrame(
        features,
        index=data.index
    ).astype(np.float32)


class PressureModelBundle:

    def __init__(
        self,
        model_type,
        primary_model,
        residual_model=None
    ):

        self.model_type = model_type
        self.primary_model = primary_model
        self.residual_model = residual_model

    def predict(self, data):

        X = build_pressure_features(data)

        if self.model_type == "seasonal_ridge":

            return self.primary_model.predict(X)

        elif self.model_type == "hist_gradient_boosting":

            return self.primary_model.predict(X)

        elif self.model_type == "ridge_residual":

            seasonal_prediction = (
                self.primary_model.predict(X)
            )

            residual_prediction = (
                self.residual_model.predict(X)
            )

            return (
                seasonal_prediction
                + residual_prediction
            )

        raise ValueError(
            f"Unknown model type: {self.model_type}"
        )

