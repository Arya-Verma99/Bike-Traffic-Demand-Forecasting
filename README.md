# 🚴 Bike Traffic Forecast

This project forecasts bike traffic using historical counts, weather information, and station metadata. The work is centered on a notebook-based analysis of daily and 15-minute bike traffic data, with model comparison focused on time-series forecasting approaches.

## Google Colab Notebook

If the Jupyter Notebook (`notebook.ipynb`) does not open properly on GitHub due to its size or rendering limitations, you can access the complete notebook (including all code, outputs, and visualizations) using Google Colab:

https://colab.research.google.com/drive/1_aJDMxDw-dTkDT2zxbLgk2F2aQSK8cTk?usp=sharing

## Project overview

The repository contains a forecasting study for bike traffic across several counting stations. The main goal was to understand how traffic changes over time and to compare forecasting models using historical observations.

The analysis uses three source files in the data folder:
- rad_15min.csv for 15-minute traffic counts
- rides_day.csv for daily traffic counts and weather variables
- bikestations.csv for station metadata

## Dataset summary

The project uses the following datasets:

| Dataset | Records | Columns | Notes |
| --- | ---: | --- | --- |
| data/rad_15min.csv | 1,255,766 | 7 | 15-minute bike counts by station |
| data/rides_day.csv | 13,146 | 12 | Daily traffic counts with weather features |
| data/bikestations.csv | 6 | 7 | Station location and direction metadata |

The main target variable in the workflow is the traffic total column, which is the total bike count for each observation.

## Data preparation

The notebook and analysis steps in this repository include:
- loading the three datasets
- converting date and time fields to usable datetime/time formats
- creating a combined datetime column for time-series analysis
- checking for missing values and duplicate rows
- removing negative traffic values from the 15-minute dataset because they are inconsistent with observed bike counts

## Exploratory analysis

The project includes visual analysis of the data through several charts saved in the repository root. These include:
- traffic distribution and boxplot analysis
- station-wise traffic comparisons
- outlier detection
- trend and seasonality visuals
- weather correlation and weather-by-season plots
- forecast comparison plots

These visuals were used to understand skewness, station-level differences, time-based patterns, and the relationship between weather and bike counts.

## Models used

The implemented forecasting work in this project includes:

### Baseline models
The notebook compares simple baseline approaches such as naive, seasonal naive, rolling mean, and global mean methods. These were used as reference models to judge whether more complex forecasts improved performance.

### SARIMA and SARIMAX
SARIMA and SARIMAX were used as classical time-series forecasting models. SARIMAX was tested with weather and holiday-related exogenous variables, while SARIMA was evaluated without them. The notebook compares their performance using MAE and RMSE.

### LightGBM
LightGBM was included as a machine-learning-based forecasting model using structured features derived from the data. It was used in the comparison of forecasting approaches alongside the time-series models.

## Evaluation metrics

The project uses the following metrics in the notebook comparison:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)

These metrics are used to compare forecast quality between baseline methods, SARIMA/SARIMAX, and LightGBM.

## Project structure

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

## Dependencies

The project depends on the Python packages listed in requirements.txt, including pandas, numpy, matplotlib, seaborn, scikit-learn, statsmodels, lightgbm, and notebook-related tooling.

## Notes

This repository contains a complete analysis workflow for bike traffic forecasting, including data preparation, exploration, model comparison, and evaluation. The notebook files and exported plots show the implementation path used in this project.


