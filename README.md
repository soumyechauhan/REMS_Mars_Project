# Mars Atmospheric Modeling and Prediction Using NASA Curiosity REMS Data

## 1. Project Overview

This project develops machine learning models to estimate and predict atmospheric conditions on Mars using observations collected by NASA's Mars Science Laboratory (MSL) Curiosity rover through the Rover Environmental Monitoring Station (REMS).

The project focuses on three atmospheric parameters:

- Ambient Temperature (K)
- Atmospheric Pressure (Pa)
- Relative Humidity (%)

An additional model forecasts atmospheric pressure change over a 60-minute period.

The prediction system accepts a Martian Sol and Local Mean Solar Time (LMST) as input and generates atmospheric predictions, including for times without corresponding observations in the available REMS dataset.

## 2. Project Objectives

- Develop machine learning models using NASA Curiosity REMS observations.
- Predict Martian atmospheric temperature, pressure and relative humidity.
- Forecast atmospheric pressure changes over the next 60 minutes.
- Incorporate Martian seasonal and daily time variations.
- Enable predictions for unavailable Sol and LMST combinations.
- Provide pretrained models that can be used without repeating the training process.

## 3. Prediction Capabilities

The system accepts:

- Martian Sol number.
- Local Mean Solar Time (LMST).

It generates:

1. Predicted ambient temperature.
2. Predicted current atmospheric pressure.
3. Predicted pressure change over 60 minutes.
4. Predicted atmospheric pressure after 60 minutes.
5. Predicted relative humidity.

Solar longitude is obtained from the included Martian solar longitude reference table.

## 4. Machine Learning Models

Four pretrained machine learning models are used.

| Atmospheric Parameter | Machine Learning Model |
|---|---|
| Temperature | Random Forest Regressor |
| Absolute Pressure | Seasonal Ridge with HistGradientBoosting Residual Model |
| Pressure Change (60 min) | HistGradientBoosting Regressor |
| Relative Humidity | HistGradientBoosting Regressor |

### Model Input Features

The primary atmospheric models use:

- Martian Sol
- Local solar time in seconds
- Daily time sine and cosine features
- Solar longitude
- Seasonal sine and cosine features

The humidity model additionally uses:

- Predicted ambient temperature
- Predicted atmospheric pressure
- Humidity sensor temperature
- Boom 1 air temperature
- Boom 2 air temperature

The pressure model incorporates additional daily, seasonal and interaction features to represent atmospheric variations.

## 5. Model Training and Evaluation

The models were developed using a refined REMS atmospheric modeling dataset.

The chronological data split was:

| Dataset | Sol Range |
|---|---|
| Training | 3903–4384 |
| Testing | 4385–4584 |

The pressure model additionally used a validation interval covering Sols 4285–4384.

### Test Performance

| Parameter | MAE | RMSE | R² |
|---|---:|---:|---:|
| Temperature | 4.334 K | 5.415 K | 0.872 |
| Absolute Pressure | 8.690 Pa | 10.242 Pa | 0.880 |
| Relative Humidity | 2.402% | 5.673% | 0.526 |
| Pressure Change (60 min) | 2.851 Pa | 3.991 Pa | 0.560 |

These metrics represent performance on the evaluated test dataset. They are not guaranteed prediction errors for every Martian Sol or atmospheric condition.

The pressure model showed weaker validation performance than test performance, which should be considered when interpreting its generalization capability.

## 6. Repository Structure

```text
REMS_Mars_Project/
│
├── scripts/
│   ├── predict_mars_atmosphere_public.py
│   └── pressure_model_utils.py
│
├── model_configs/
│   ├── model_config.json
│   ├── pressure_model_config.json
│   ├── pressure_change_60min_config.json
│   └── humidity_model_C_config.json
│
├── MSL_Sol_Solar_Longitude.xlsx
├── requirements.txt
└── README.md
```


