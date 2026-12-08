## Forecasting CPI and Market Volatility

**Objective:** I diagnosed and repaired an ARIMA forecast of U.S. consumer prices, measured how long volatility shocks last in the S&P 500, and compared CPI forecasters with an expanding-window backtest.

### Methodology

- Pulled monthly CPI (FRED CPIAUCNS, not seasonally adjusted) from January 2000 to June 2026, as published on 9 October 2026, and filled the missing October 2025 value by interpolation.
- Diagnosed three errors in an analyst's ARIMA(2, d, 1) pipeline:
  - **Unit-root decision reversed:** the ADF p-value of 0.9571 cannot reject a unit root, but the code treated it as stationary and set d = 0. The resulting fit sat on the stationarity boundary (ar.L1 + ar.L2 = 1) with a meaningless constant.
  - **Residual check unable to reject:** the first residual, about 200 points from January 2000's undifferenced CPI, swamped the autocorrelations, so the Ljung-Box test returned p = 1.0 even for a random walk.
  - **No seasonal part:** on a series that is not seasonally adjusted, the forecast added the same change every month instead of following CPI's calendar pattern.
- Repaired the pipeline: d = 1, a seasonal part (1, 1, 1, 12), and a Ljung-Box test that drops the start-up residuals and accounts for the estimated ARMA terms. I confirmed the test rejects on a random walk first.
- Fitted a GARCH(1,1) with normal shocks to daily S&P 500 log returns, 2000 to 2024, and converted α + β into the half-life of a volatility shock.
- Wrote an expanding-window backtest that scores a forecaster by MAE and MASE at each origin, using only the data before it. I packaged it in `forecast_evaluation.py` with a seasonal naive forecaster and a SARIMA forecaster builder.
- Backtested three forecasters on CPI at eleven origins, each June from 2015 to 2025, with a 12-month horizon.

### Key Findings

- The repaired SARIMA's Ljung-Box p-values are 0.0144 (lag 12) and 0.0183 (lag 24). It still rejects white noise at 5%, so the model is improved but not finished.
- The S&P 500's GARCH persistence is 0.9826, a half-life of 39.5 trading days: about a third of the March 2020 variance spike would remain three months later.
- Mean MASE over eleven origins: SARIMA 0.4719, ARIMA(2,1,1) 0.6178, seasonal naive 1.6324. The seasonal part lowers mean MASE by about a quarter and wins 8 of 11 origins against the non-seasonal model.
- Every forecaster did worst from the June 2021 origin, when inflation surged. The mean MASE therefore leans heavily on one year, so I report the score at each origin as well.
- Caveat: the backtest is not fully out of sample, because d and the seasonal orders were chosen on the full series.
