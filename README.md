# 🚴 Bike Traffic Forecasting

A complete end-to-end machine learning project that forecasts bike traffic
across six Munich counting stations using historical counts, weather data,
and station metadata. The project compares multiple forecasting approaches
— from classical statistical models to gradient boosting and deep learning
— across two temporal granularities: daily and 15-minute intervals.

---

## 📊 Live Notebook

If the Jupyter Notebook does not render on GitHub due to size limitations,
access the complete notebook (all code, outputs, and visualizations) on
Google Colab:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_aJDMxDw-dTkDT2zxbLgk2F2aQSK8cTk?usp=sharing)

---

## 🎯 Project Objective

Urban bike traffic forecasting is critical for city planners, infrastructure
managers, and public transport authorities. Accurate predictions enable:

- Optimal allocation of bike lane maintenance resources
- Real-time traffic management at peak hours
- Long-term infrastructure investment planning
- Holiday and event-based resource provisioning

This project builds and evaluates multiple forecasting models across two
granularities to find the most accurate and operationally deployable solution
for Munich's bike counting network.

---

## 📁 Project Structure

```text
bike_traffic_forecasting/
├── data/
│   ├── rad_15min.csv
│   ├── rides_day.csv
│   └── bikestations.csv
├── notebook.ipynb
├── README.md
├── requirements.txt
├── *.png
├── lightning_logs/
└── neuralprophet_env/
```

---

## 📦 Dataset Summary

| Dataset | Records | Columns | Description |
|---|---|---|---|
| `data/rad_15min.csv` | 1,255,766 | 7 | 15-minute bike counts by station |
| `data/rides_day.csv` | 13,146 | 12 | Daily traffic counts with weather |
| `data/bikestations.csv` | 6 | 7 | Station location and direction metadata |

### Key Columns

| Column | Dataset | Description |
|---|---|---|
| `total` | Both | Target variable — total bike count per observation |
| `station` | Both | Counting station identifier |
| `datetime` | Both | Combined datetime index for time-series analysis |
| `max_temp` | Daily | Maximum daily temperature (°C) |
| `sunshine_hours` | Daily | Daily sunshine duration (hours) |
| `precipitation` | Daily | Daily rainfall (mm) |
| `cloud_cover` | Daily | Daily cloud coverage |
| `direction_1/2` | 15-Min | Directional bike counts (inbound/outbound) |
| `latitude/longitude` | Stations | Geographic coordinates for spatial analysis |

---

## 🏙️ Station Overview

| Station | Total Rides | Notes |
|---|---|---|
| Erhardtstr. (Deutsches Museum) | 9.37M | Highest volume station |
| Margaretenstr. (Harras) | — | High correlation with Erhardt |
| Birketweg HLP (Hirschgarten) | — | High correlation cluster |
| Arnulfstr. 9-11 Südseite | — | Data logging error resolved |
| Olympiapark | — | Medium volume |
| Bad-Kreuther-Str. | 1.02M | Lowest volume station |

---

## 🔧 Data Preparation

The preparation pipeline covers:

- Loading all three datasets and converting date/time fields to datetime format
- Creating a combined `datetime` column for time-series analysis
- Checking and resolving missing values via linear interpolation
- Removing negative traffic values from the 15-minute dataset
- Resolving Arnulf station zero-logging error using linear interpolation
- Encoding station IDs for model compatibility

---

## 📈 Exploratory Data Analysis

### Key Findings

**Distribution & Outliers**
- Daily ride counts are highly right-skewed — most days have moderate traffic
  (under 2,000) with a long tail extending to 12,000+ on summer peak days
- IQR method preferred over Z-score for outlier detection — bike traffic has
  asymmetric summer spikes that inflate z-score mean and standard deviation
- Outliers are real high-demand days (perfect weather, events) — retained as
  features rather than removed

**Temporal Patterns**
- Strong yearly seasonality — ridership peaks in June–July and drops to
  minimum in December–January every year
- Clear weekly cycle — Wednesday records highest average (2,261 rides/day)
  and Sunday the lowest (1,449 rides/day) — a 40% difference
- Distinct hourly pattern — weekdays show twin commuter peaks at 8AM and
  5-6PM while weekends show a single leisure peak at 2-3PM
- Steady long-term growth from 2017 to 2022 with a brief 2020 COVID dip
  followed by the strongest recovery on record

**Weather Impact**
- `sunshine_hours` (r=0.39) and `max_temp` (r=0.42) are the strongest
  positive drivers of ridership
- `cloud_cover` (r=-0.26) is the strongest negative driver
- All weather correlations statistically significant (p < 0.0001)
- Rainy days average 1,598 rides vs 2,278 on dry days — a 30% drop

**Time Series Properties**
- ADF test confirmed near-stationarity (p=0.0096)
- STL decomposition: trend strength=0.706, seasonal strength=0.338
- ACF spikes at lag 7, 14, 21 confirm strong weekly autocorrelation

### Exported Visualizations

| File | Description |
|---|---|
| `missing_heatmap.png` | Missing value heatmap across time and stations |
| `outlier_detection.png` | Z-score vs IQR outlier comparison |
| `ts_stl_decomposition.png` | STL trend + seasonal + residual decomposition |
| `ts_acf_pacf.png` | ACF/PACF autocorrelation analysis |
| `weather_correlation.png` | Weather feature correlation matrix |
| `weather_by_season.png` | Seasonal weather impact on ridership |
| `geographic_spread.png` | Station map with volume-scaled bubbles |
| `station_correlation_heatmap.png` | Inter-station correlation clustering |
| `baseline_comparison_both.png` | Baseline model MAE comparison |
| `sarima_sarimax_results.png` | SARIMA vs SARIMAX forecast plots |
| `xgb_lgbm_daily.png` | XGBoost/LightGBM daily results |
| `xgb_lgbm_15min.png` | XGBoost/LightGBM 15-min results |
| `prophet_neuralprophet_results.png` | Prophet/NeuralProphet results |
| `lstm_results.png` | LSTM forecast vs actual |
| `lstm_loss_curves.png` | LSTM training convergence |
| `final_model_comparison.png` | All models side-by-side MAE chart |
| `final_forecast.png` | 30-day and 24-hour final forecast plots |
| `forecast_validation.png` | Predicted vs actual validation plots |

---

## 🧪 Feature Engineering

### Daily Features (32 total)

| Category | Features |
|---|---|
| Lag | `lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_28` |
| Rolling Mean | `roll_mean_7`, `roll_mean_30` |
| Rolling Max/Min | `roll_max_7`, `roll_max_30`, `roll_min_7`, `roll_min_30` |
| EMA | `ema_7`, `ema_30` |
| Momentum | `momentum_1`, `momentum_week` |
| Calendar | `sin/cos dow`, `sin/cos month`, `year`, `quarter` |
| Flags | `is_weekend`, `is_holiday`, `is_bridge_day`, `prev_day_holiday` |
| Weather | `max_temp`, `sunshine_hours`, `precipitation`, `is_rainy`, `is_sunny` |
| Other | `station_id`, `time_idx` |

### 15-Min Features (45 total)

Additional sub-hourly features beyond the daily set:

| Category | Features |
|---|---|
| Sub-hourly Lag | `lag_1int`, `lag_2int`, `lag_4int`, `lag_8int` |
| Cross-day Lag | `lag_96int`, `lag_192int`, `lag_672int` |
| Rolling Std | `roll_std_1hr`, `roll_std_4hr`, `roll_std_1day` |
| EMA | `ema_1hr`, `ema_4hr` |
| Momentum | `momentum_15min`, `momentum_1hr` |
| Time Cyclical | `sin/cos hour` (interval-level encoding) |
| Peak Flags | `is_morning_peak`, `is_evening_peak`, `is_weekend_leisure`, `is_night` |
| Direction | `dir_ratio` — directional flow imbalance (unique to 15-min) |

---

## 🤖 Models

### Baseline Models

| Model | Daily MAE | 15-Min MAE |
|---|---|---|
| Global Mean | 1389.81 | 20.93 |
| Naive (lag_1) | 538.50 | 5.26 |
| Seasonal Naive (lag_7) | 599.35 | 8.68 |
| Rolling Mean | 589.46 | 6.04 |

Simple baselines serve as the reference floor.
Any model that fails to beat Naive (MAE=538 daily, MAE=5.26 15-min)
is not adding value over a trivial prediction.

### Statistical Models — SARIMA / SARIMAX

| Model | Daily MAE | Notes |
|---|---|---|
| SARIMA | 1811.90 | No exogenous variables |
| SARIMAX | 861.79 | + weather + holiday regressors |

SARIMA/SARIMAX were evaluated as classical statistical benchmarks.
Despite SARIMAX incorporating weather and holiday regressors, both models
performed worse than the naive baseline, confirming that non-linear
relationships dominate this dataset and motivating the use of
gradient boosting models.

**Key SARIMAX coefficients:**
- `sunshine_hours`: +179 (strongest positive driver)
- `max_temp`: +133 (second strongest positive)
- `is_holiday`: -1126 (largest single-day suppressor)
- `is_weekend`: statistically insignificant (p=1.000) — seasonal
  component already captures weekday/weekend cycle internally

### Hybrid Models — Prophet / NeuralProphet

| Model | Daily MAE | 15-Min MAE |
|---|---|---|
| Prophet | 1033.59 | 48.93 |
| NeuralProphet | 986.29 | 8.45 |

Prophet failed because it extrapolated the 2017–2021 growth trend into
2022 when actual ridership plateaued. NeuralProphet improved significantly
by adding autoregressive lags. Prophet's component decomposition correctly
identified holiday dips (−30% to −40%), weekly cycles, and summer peaks
but could not overcome the trend extrapolation failure.

### ML Models — XGBoost / LightGBM

| Model | Daily MAE | Daily RMSE | 15-Min MAE | 15-Min RMSE |
|---|---|---|---|---|
| XGBoost | 285.43 | 453.27 | 3.64 | 6.20 |
| LightGBM | 284.17 | 453.97 | 3.63 | 6.17 |

Both models dominated all other approaches by a wide margin.
LightGBM edged XGBoost on both granularities.

**Top daily features (LightGBM):**
`sunshine_hours`, `max_temp`, `time_idx`, `precipitation`, `lag_1`,
`sin_dow`, `momentum_1`, `lag_28`, `roll_max_7`, `station_id`

**Top 15-min features (LightGBM):**
`dir_ratio`, `lag_1int`, `sin_hour`, `cos_hour`, `lag_2int`,
`lag_96int`, `lag_672int`, `momentum_15min`, `roll_mean_1hr`, `station_id`

### Deep Learning — LSTM

| Model | Daily MAE | 15-Min MAE |
|---|---|---|
| LSTM | 877.28 | 7.04 |

LSTM was evaluated as a deep learning benchmark.
Daily LSTM underperformed even SARIMAX because 14-day sequences are
too short to leverage long-term memory. The 15-Min LSTM (96-interval
lookback = 24hr) performed meaningfully better, beating NeuralProphet
and Seasonal Naive. Loss curves showed healthy convergence with no
overfitting on both granularities.

### Hyperparameter Tuning — Optuna

Bayesian optimization (50 trials) applied to LightGBM:

| Parameter | Daily | 15-Min |
|---|---|---|
| `n_estimators` | 1299 | 1608 |
| `learning_rate` | 0.0128 | 0.0492 |
| `max_depth` | 10 | 10 |
| `num_leaves` | 120 | 143 |
| `min_child_samples` | 17 | 93 |
| `reg_alpha` | 0.788 | 1.256 |
| `reg_lambda` | 0.333 | 1.903 |

Tuning improved Daily MAE: 284 → 277 (2.4%) and
15-Min MAE: 3.63 → 3.50 (3.6%).

### Ensemble Model

Weighted average of tuned LightGBM + XGBoost predictions:

| Model | Daily MAE | 15-Min MAE |
|---|---|---|
| Ensemble (LGB+XGB) | 275.57 | 3.51 |
| LightGBM tuned | 276.91 | 3.51 |

Ensemble provided marginal improvement on daily data only.
LightGBM tuned selected as final production model due to equivalent
15-min performance with lower system complexity.

---

## 🏆 Final Results

### Complete Model Leaderboard

**Daily Forecasting**

| Rank | Model | Category | MAE | RMSE |
|---|---|---|---|---|
| 1 | LightGBM (tuned) | ML | 277 | 447 |
| 2 | XGBoost | ML | 285 | 453 |
| 3 | Naive (lag_1) | Baseline | 538 | 860 |
| 4 | Seasonal Naive | Baseline | 599 | 974 |
| 5 | SARIMAX | Statistical | 862 | 1077 |
| 6 | LSTM | Deep Learning | 877 | 1209 |
| 7 | NeuralProphet | Hybrid | 986 | 1349 |
| 8 | Prophet | Hybrid | 1034 | 1268 |
| 9 | Global Mean | Baseline | 1390 | 1866 |

**15-Min Forecasting**

| Rank | Model | Category | MAE | RMSE |
|---|---|---|---|---|
| 1 | LightGBM (tuned) | ML | 3.50 | 6.04 |
| 2 | XGBoost | ML | 3.64 | 6.20 |
| 3 | Naive (lag_1) | Baseline | 5.26 | 8.87 |
| 4 | LSTM | Deep Learning | 7.04 | 10.24 |
| 5 | NeuralProphet | Hybrid | 8.31 | 12.12 |
| 6 | Seasonal Naive | Baseline | 8.68 | 16.70 |
| 7 | Global Mean | Baseline | 20.93 | 30.90 |
| 8 | Prophet | Hybrid | 48.93 | 63.37 |

### Operational Accuracy

| Scenario | Prediction | Error % |
|---|---|---|
| Busy station (1500 rides/day) | 1500 ± 277 | ~18% |
| Rush hour interval (150 rides) | 150 ± 3.50 | ~2-3% |
| Off-peak interval (30 rides) | 30 ± 3.50 | ~11% |

---

## 📉 Evaluation Metrics

| Metric | Formula | Why Used |
|---|---|---|
| MAE | avg\|actual − predicted\| | Average error in actual ride counts |
| RMSE | √avg(actual − predicted)² | Penalises large errors on peak days |

> **Note:** sMAPE was excluded from evaluation because bike traffic
> contains frequent near-zero counts during late-night hours (11PM–5AM).
> Even a 2-ride prediction error produces sMAPE values of 100–200%,
> inflating the metric to meaningless levels. MAE and RMSE remain
> reliable regardless of traffic volume.

---

## 🔮 Final Forecast Output

The tuned LightGBM model generates:

- **30-day daily forecast** for all 6 stations
  → saved to `forecast_daily_30days.csv`

- **24-hour 15-min forecast** for all 6 stations
  → saved to `forecast_15min_24hours.csv`

Forecasts correctly capture:
- Weekly waves with weekend dips
- Morning (8AM) and evening (5-6PM) rush hour peaks
- Station volume hierarchy (Erhardt >> Kreuther)
- January winter baseline levels

---

## ⚠️ Limitations

| Limitation | Impact | Potential Fix |
|---|---|---|
| No event data | Unpredicted demand spikes up to 10,000 city-wide | Add Oktoberfest/marathon/festival calendar |
| Daily weather aggregation | Misses morning rain + afternoon sun effects | Integrate hourly weather API |
| 6-year dataset | Limited seasonal pattern diversity | Collect 10+ years of data |
| No real-time weather | Future forecasts use historical monthly averages | Integrate Open-Meteo API |
| COVID anomaly in 2020 | Distorts 2020 training patterns | Separate pre/post COVID models |

---

## 🚀 Future Work

| Improvement | Expected MAE Gain | Effort |
|---|---|---|
| Hourly weather API (Open-Meteo) | 10-15% | Medium |
| Event calendar database | 5-10% | Low |
| 10+ years of historical data | 15-20% | High |
| Temporal Fusion Transformer | 15-25% | High |
| Real-time dashboard (Streamlit) | Operational | Medium |
| Per-station retraining pipeline | 10-20% | Medium |

---

## ⚙️ Dependencies

```bash
pip install -r requirements.txt
```

Core packages:
```text
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
lightgbm
xgboost
prophet
neuralprophet
torch
optuna
holidays
notebook
```

---

## 🗂️ Reproduction Steps

```bash
# 1. Clone the repository
git clone <repo-url>
cd bike_traffic_forecasting

# 2. Create virtual environment
python -m venv neuralprophet_env
neuralprophet_env\Scripts\activate       # Windows
source neuralprophet_env/bin/activate    # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch notebook
jupyter notebook notebook.ipynb

# Or open directly in Google Colab:
# https://colab.research.google.com/drive/1_aJDMxDw-dTkDT2zxbLgk2F2aQSK8cTk
```

---

## 📌 Key Takeaway

> LightGBM with 32 daily / 45 sub-hourly engineered features achieved
> an **80% MAE reduction** from the global mean baseline on daily data
> and an **83% reduction** on 15-minute data, outperforming all classical
> statistical models, hybrid models, and deep learning approaches tested.
> The remaining ~18-22% error is attributable to irreducible noise from
> unobserved public events and inherent human behavioural unpredictability.

