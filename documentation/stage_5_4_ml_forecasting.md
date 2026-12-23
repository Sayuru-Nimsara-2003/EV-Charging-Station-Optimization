
# Stage 5.4 – Machine Learning Forecasting

## 1. Overview

This stage implements the machine learning component of the EV Charging Station Energy Management System.

The purpose of the ML component is to forecast two important operating variables:

1. Solar PV generation.
2. Aggregate EV charging demand.

These forecasts are supplied to the Genetic Algorithm (GA) to support the optimisation of the station's 24-hour energy dispatch schedule.

Two independent Random Forest Regression models are developed and trained using synthetic historical operating data.

The implementation separates model development and training from reusable forecasting functions:

- `ml/forecasting.ipynb` – data exploration, feature engineering experiments, hyperparameter tuning, model evaluation and model saving.
- `ml/forecasting_utils.py` – reusable data processing, feature engineering, model evaluation and forecasting functions.

## 2. ML Architecture

The forecasting pipeline follows this structure:

1. Load historical hourly data.
2. Validate and preprocess the dataset.
3. Generate temporal, weather and historical features.
4. Split the data chronologically.
5. Train and tune the solar generation model.
6. Train and tune the EV demand model.
7. Evaluate both models against a baseline.
8. Save the trained models and evaluation results.
9. Generate 24-hour forecasts for the GA optimisation stage.

The two models operate independently because solar generation and EV charging demand have different underlying patterns.

## 3. Dataset

The historical dataset contains 90 days of synthetic hourly observations.

| Dataset property | Value |
|---|---:|
| Historical duration | 90 days |
| Observation frequency | Hourly |
| Total observations | 2,160 |
| Training period | 60 days |
| Validation period | 15 days |
| Testing period | 15 days |

The dataset contains variables relating to:

- Timestamp and calendar information.
- Hour of the day and day of the week.
- Weekend status.
- Tariff period.
- Solar irradiance.
- Cloud cover.
- Ambient temperature.
- Solar generation.
- EV charging demand.
- EV arrivals and active charging sessions.
- Grid availability.

The dataset was generated using the project's synthetic data generation module.

**Important limitation:** The dataset is synthetic. Consequently, model performance demonstrates the effectiveness of the forecasting approach within the simulated environment rather than verified real-world forecasting accuracy.

## 4. Feature Engineering

Feature engineering was performed separately for the solar and EV demand prediction tasks.

The final implementation uses historical weather and demand information through lagged features. This avoids requiring actual future weather observations when generating operational forecasts.

### 4.1 Temporal Features

Calendar-related features represent recurring operating patterns.

These include:

- Hour of the day.
- Day of the week.
- Day of the year.
- Weekend indicator.

### 4.2 Historical Features

Lagged observations provide information about recent operating conditions.

The implementation uses:

- 1-hour lag.
- 2-hour lag.
- 24-hour lag.
- 24-hour rolling mean.

The rolling mean is shifted to ensure that the current target observation is not included in its own historical feature.

### 4.3 Solar Generation Features

The solar forecasting model uses historical solar generation and weather-related information.

Relevant features include:

- Historical solar generation.
- Historical solar irradiance.
- Historical cloud cover.
- Historical ambient temperature.
- Temporal features.

Weather information is represented using lagged values, including historical observations from the previous hour and corresponding hour of the previous day.

This allows the model to use weather history without depending on actual weather measurements from the future prediction period.

### 4.4 EV Demand Features

The EV demand forecasting model uses historical charging demand and temporal information.

Relevant features include:

- Historical EV demand.
- EV demand lag features.
- Rolling EV demand statistics.
- Temporal features.

These features allow the model to learn recurring charging demand patterns and recent changes in station activity.

### 4.5 Prevention of Temporal Leakage

The feature engineering process is designed to prevent the models from accessing future target information.

Historical features are shifted before being used in model training.

In particular:

- Lagged values only reference previous observations.
- Rolling statistics exclude the current target observation.
- The dataset is split chronologically.
- Future target values are not used to construct prediction features.

The same feature-generation approach is used during model development and operational forecasting.

## 5. Data Splitting Strategy

A chronological split is used instead of random sampling.

This is important because the system predicts future operating conditions using historical observations. Random splitting could introduce temporal leakage and produce an unrealistically optimistic evaluation.

The original 90-day dataset is divided into:

| Dataset | Duration | Raw observations |
|---|---:|---:|
| Training | 60 days | 1,440 |
| Validation | 15 days | 360 |
| Testing | 15 days | 360 |
| Total | 90 days | 2,160 |

Initial observations required for lag and rolling features are excluded during feature generation. Therefore, the resulting feature dataset contains fewer rows than the original dataset.

The training period is used for model fitting and hyperparameter search. The validation period supports model assessment, while the final testing period provides an independent evaluation.

## 6. Model Selection

Random Forest Regression was selected for both forecasting tasks.

The main reasons for selecting Random Forest include:

- Ability to model nonlinear relationships.
- Ability to capture interactions between temporal and environmental variables.
- Limited preprocessing requirements.
- Robustness against individual noisy observations.
- Suitability for relatively small and medium-sized tabular datasets.

Two independent models are developed:

| Model | Prediction target |
|---|---|
| Solar Random Forest | Hourly solar generation (kWh) |
| EV Demand Random Forest | Hourly EV charging demand (kWh) |

## 7. Hyperparameter Optimisation

RandomizedSearchCV is used to tune the Random Forest models.

A TimeSeriesSplit strategy is used for cross-validation to preserve temporal ordering during model selection.

The search configuration is:

| Parameter | Value |
|---|---:|
| Search method | RandomizedSearchCV |
| Candidate configurations | 20 per model |
| Cross-validation folds | 4 |
| Optimisation metric | RMSE |
| Random seed | 42 |

The hyperparameter search considers:

- Number of estimators.
- Maximum tree depth.
- Minimum samples required for a split.
- Minimum samples per leaf.
- Maximum features considered per split.
- Bootstrap sampling.

### 7.1 Solar Model – Best Hyperparameters

The final selected configuration will be recorded after tuning the lagged-feature model.

| Hyperparameter | Selected value |
|---|---|
| `n_estimators` | Pending |
| `min_samples_split` | Pending |
| `min_samples_leaf` | Pending |
| `max_features` | Pending |
| `max_depth` | Pending |
| `bootstrap` | Pending |

Best cross-validation RMSE: Pending.

### 7.2 EV Demand Model – Best Hyperparameters

The final selected configuration will be recorded after tuning the lagged-feature model.

| Hyperparameter | Selected value |
|---|---|
| `n_estimators` | Pending |
| `min_samples_split` | Pending |
| `min_samples_leaf` | Pending |
| `max_features` | Pending |
| `max_depth` | Pending |
| `bootstrap` | Pending |

Best cross-validation RMSE: Pending.

The configurations are selected independently because the two prediction tasks have different characteristics.

## 8. Model Evaluation

Both forecasting models are evaluated against a previous-day-same-hour baseline.

The evaluation uses:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of Determination (R²).

A chronological test dataset is used to evaluate performance on observations that were not used during model training or hyperparameter optimisation.

### 8.1 Test Results

The following table will contain the final results from the lagged-feature models.

| Metric | Solar Random Forest | EV Demand Random Forest |
|---|---:|---:|
| MAE | Pending | Pending |
| RMSE | Pending | Pending |
| R² | Pending | Pending |
| Baseline MAE | Pending | Pending |
| Baseline RMSE | Pending | Pending |
| Baseline R² | Pending | Pending |

### 8.2 Solar Forecasting Performance

The solar forecasting model predicts hourly PV generation using historical weather conditions, solar generation patterns and temporal information.

Its performance is evaluated using the independent test dataset and compared with the previous-day-same-hour baseline.

The final results will be used to determine how effectively the model captures solar generation patterns without depending on actual future weather observations.

The synthetic nature of the dataset must be considered when interpreting the results.

### 8.3 EV Demand Forecasting Performance

The EV demand model predicts aggregate hourly charging demand using historical demand patterns and temporal features.

EV demand is inherently variable because it depends on charging arrivals, energy requirements, parking durations and customer behaviour.

The comparison against the previous-day baseline determines whether the ML model provides a useful improvement over a simple historical forecasting approach.

The model's prediction uncertainty must be considered during GA optimisation.

## 9. Forecast Generation

The forecasting utility generates predictions for the next 24 hours.

It uses:

1. The most recent historical observations.
2. Historical weather and demand patterns.
3. Estimated future weather conditions.
4. Recursive prediction to construct future lagged features.
5. Configured physical capacity limits.

The forecast output contains:

- Future timestamps.
- Predicted solar generation.
- Predicted EV charging demand.

The solar forecast is constrained by the configured PV inverter capacity.

The EV demand forecast is constrained by the station's total EV charging output capacity.

These forecasts are passed to the GA optimisation component.

### 9.1 Future Weather Estimation

Future weather observations are unavailable during operational forecasting.

Therefore, the forecasting utility estimates future weather conditions using historical patterns and an approximate daylight irradiance profile.

The estimation process uses:

- Historical cloud cover.
- Historical ambient temperature.
- Time of day.
- An approximate solar daylight profile.

This provides weather-related inputs for the future prediction horizon without accessing actual future weather observations.

The estimated weather conditions introduce additional uncertainty into solar generation predictions.

### 9.2 Recursive Forecasting

The forecasting utility generates predictions sequentially across the 24-hour horizon.

After each prediction, the predicted value is added to the historical feature sequence so that subsequent predictions can use the newly generated lagged values.

This is necessary because actual future solar generation and EV demand observations are unavailable during operational forecasting.

However, recursive forecasting introduces the possibility of error propagation. Prediction errors from earlier forecast hours can influence later predictions.

### 9.3 Physical Capacity Constraints

Predicted values are constrained using the configured equipment capacities.

- Solar generation cannot exceed the configured PV inverter capacity.
- EV charging demand cannot exceed the station's aggregate EV charging output capacity.
- Solar generation is set to zero during the model's assumed non-daylight hours.

These limits prevent physically implausible forecast values from being passed to the optimisation component.

## 10. Saved Outputs

The ML stage produces the following outputs:

| Output | Purpose |
|---|---|
| Trained solar model | Predict solar generation |
| Trained EV demand model | Predict EV charging demand |
| Model evaluation metrics | Record model performance |
| Best hyperparameters | Record tuning results |
| 24-hour forecast | Supply predictions to the GA |

The trained models and evaluation outputs are stored under the project's configured model and results directories.

The notebook is retained to make the training, tuning and evaluation process reproducible.

## 11. Integration with the Genetic Algorithm

The ML component does not directly control the station's equipment.

Instead, it provides forecasts to the GA optimiser.

The integration process is:

1. The forecasting component predicts the next 24 hours of solar generation.
2. The forecasting component predicts the next 24 hours of EV charging demand.
3. The GA receives these predictions alongside the station configuration and current battery state.
4. The GA generates candidate energy dispatch schedules.
5. The simulation engine evaluates candidate schedules against operating constraints and objective functions.
6. The best schedule is selected for execution in the simulation.

This separation ensures that forecasting and optimisation remain independent modules.

The ML component estimates future conditions, while the GA determines how available energy resources should be scheduled.

The GA therefore uses ML predictions as estimated future inputs rather than treating them as guaranteed actual operating conditions.

## 12. Limitations and Assumptions

The following limitations apply to this implementation:

- Historical data is synthetically generated.
- The models have not been validated using real EV charging station datasets.
- Future weather is estimated rather than obtained from a live weather forecasting service.
- EV demand remains uncertain because future customer arrivals and charging requirements cannot be known exactly.
- Recursive forecasting can cause prediction errors to accumulate across the 24-hour horizon.
- Forecast errors can affect the quality of the GA's resulting dispatch schedule.
- The forecasting models do not independently enforce equipment operating constraints; these are handled by the optimisation and simulation components.
- The solar generation model's performance is dependent on the characteristics of the synthetic data generation process.

These limitations are acknowledged when interpreting the experimental results.

## 13. Stage Completion

The ML forecasting stage establishes the predictive component required by the hybrid ML-GA system.

The implementation includes:

- Synthetic historical data loading.
- Feature engineering using lagged weather and demand information.
- Chronological data splitting.
- Two Random Forest regression models.
- Hyperparameter optimisation using RandomizedSearchCV.
- Time-series cross-validation.
- Baseline comparison.
- Model evaluation using MAE, RMSE and R².
- Generation of 24-hour solar and EV demand forecasts.
- Recursive forecasting using estimated future weather.
- Integration-ready forecasting outputs for the GA.

**Stage 5.4 status: ML implementation completed, subject to final lagged-feature model evaluation results being recorded.**

The trained models provide the forecasting inputs required for the next stage: Genetic Algorithm implementation and optimisation.
