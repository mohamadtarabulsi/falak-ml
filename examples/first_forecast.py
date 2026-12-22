# SPDX-License-Identifier: SUL-1.0
"""Forecasts next week's sales from daily.csv in the same folder."""

from falak_ml import forecast

sales = forecast.Predictor(horizon=7, freq="D").fit("daily.csv", windows=(3, 2))
print(sales.leaderboard()[["model", "mae", "n_misses"]])
print(sales.predict())
