# EC306 Vacation Assignment 2026-27: Roadmap

## 1. Data

File: `EC306_2026.xlsx`. Data update date: 2026-11-06. Source: FRED (Federal Reserve Bank of St. Louis), and World Bank Pink Sheet for the two commodity indices.

### Monthly sheet

| Column | What it is | Units | First | Last | Notes |
|---|---|---|---|---|---|
| UNRATE | Unemployment rate | %, SA | 1959m12 | 2026m10 | 2025m10 is missing |
| FEDFUNDS | Effective federal funds rate | % | 1959m12 | 2026m10 | Near zero 2009-2015 and 2020-2022 |
| GS10 | 10-year Treasury yield | % | 1959m12 | 2026m10 | |
| BAA | Moody's Baa corporate bond yield | % | 1959m12 | 2026m10 | |
| M2REAL | Real M2 money stock | bn 1982-84 $, SA | 1959m12 | 2026m09 | 2025m10 is missing |
| TOTRESNS | Total reserves of depository institutions | bn $, NSA | 1959m12 | 2026m09 | Very large after 2008 (QE) |
| NONBORRES | Nonborrowed reserves | bn $, SA | 1959m12 | 2026m09 | Negative 2008m1 to 2008m11 |
| CMOEnergy | World energy commodity price index | index, nominal USD | 1960m1 | 2021m02 | Stops in 2021 |
| CMONonEnergy | World non-energy commodity price index (metals, agriculture) | index, nominal USD | 1960m1 | 2021m02 | Stops in 2021 |

### Quarterly sheet

| Column | What it is | Units | First | Last | Notes |
|---|---|---|---|---|---|
| GDPC1 | Real GDP | bn chained 2017 $, SAAR | 1959q4 | 2026q3 | |
| A191RI1Q225SBEA | GDP implicit price deflator | % change from previous quarter, SAAR | 1959q4 | 2026q3 | Already an inflation rate |
| GPDI | Gross private domestic investment | bn $ (nominal), SAAR | 1959q4 | 2026q3 | |
| Y033RC1Q027SBEA | Nonresidential fixed investment: equipment | bn $ (nominal), SAAR | 1959q4 | 2026q3 | |
| B009RC1Q027SBEA | Nonresidential fixed investment: structures | bn $ (nominal), SAAR | 1959q4 | 2026q3 | |

### Data problems and what to do


UNRATE 2025m10 is missing. BLS did not publish it (federal government shutdown). AR models need a full series.
November 2026 UNRATE is not in the file. Q1(d) needs it. Get the value from the BLS release in early December.
NONBORRES is negative in 2008. You cannot take the log.
Reserves become very large after 2008. Reserve-based identification fails after 2008. Use for Q3 discussion of 2009-2019.
CMO indices stop in 2021m2. Do not use them after 2019.
Investment series are nominal. They mix price and volume changes.Do not use them in the main models. If do use them, ivide by the deflator level first.

### Variables made from Excel fields

| Variable | Formula | Meaning |
|---|---|---|
| GDP growth | 400 x (log GDPC1(t) - log GDPC1(t-1)) | Annualised % growth |
| Change in unemployment | UNRATE(t) - UNRATE(t-1) | Labour market direction |
| Term spread | GS10 - FEDFUNDS | Low or negative values come before recessions (Estrella and Mishkin, 1998) |
| Credit spread | BAA - GS10 | Default risk and financial stress |
| Quarterly average | mean of the 3 months | Puts monthly series on the GDP frequency |

## 2. What to take from other repositories

 `RMSCRV/LPs`. Jorda local projections: one OLS for each horizon, lags of controls, Newey-West errors with h+1 lags, `plot_irf()`
 `RMSCRV/UK-nowcasting`. Exponential Almon MIDAS with an AR term (nonlinear least squares), expanding-window backtest with RMSE, MAE and bias.


## 3. Repository structure

```
README.md                  short summary, "Open in Colab" badge for each notebook
ROADMAP.md                 this file
data/EC306_2026.xlsx       raw data (do not change)
notebooks/
  00_data.ipynb            data checks, the tables in section 1, plots of all series
  q1_unemployment.ipynb
  q2_gdp.ipynb
  q3_monetary_policy.ipynb
  appendix_timestral.ipynb
figures/                   PNG files saved by the notebooks
tables/                    CSV files saved by the notebooks
references.bib
```

## 4. Question 1: Unemployment forecast (30 marks)

### 1(a) Plot and October forecasts (5 marks)

What the question asks: plot UNRATE 1960m1 to 2026m9. Add the November forecasts that I sent to Forms in October. Explain how to read the interval.

Steps:

1. Write my October Forms values in a cell: point, 10% level, 90% level.
2. Plot the full series. Add a second panel for 2023 to 2026, so the forecast is visible.
3. Show the point forecast and the 10% to 90% band at 2026m11.
4. Write the meaning of the band: "There is an 80% probability that November unemployment is between L and U. There is a 10% probability that it is below L, and a 10% probability that it is above U."

Gate G1a: the legend shows the series, the point forecast and the band.

### 1(b) Univariate model for 2-month-ahead forecasts (10 marks)

What the question asks: find the important features of the data, select a model, and show by hand how to make a 2-step forecast.

Features to discuss (with a plot or a test for each):

- High persistence. The ACF decays slowly. Do ADF and KPSS tests. Unemployment has upper and lower limits, so it cannot be a true random walk. The tests often cannot reject a unit root in a finite sample. Discuss this.
- Asymmetry. Unemployment rises fast in recessions and falls slowly in recoveries (Montgomery et al., 1998). A linear AR model cannot capture this. Say what this means for forecasts at turning points.
- The COVID outlier (2020m4 = 14.8%).

Potential models:

- AR(p) on the level. This assumes the series returns to a mean.
- ARIMA(p,1,q). This assumes a unit root, so shocks are permanent.
- ARMA(p,q) on the level.

Selection:

1. Fit p and q from 0 to 4.
2. Keep only models with white-noise residuals (Ljung-Box test at 12 and 24 lags).
3. Rank the models by AIC and BIC. BIC gives smaller models.
4. Compare the best two or three with an expanding-window backtest at h = 2 (RMSE test).
5. State the economic difference between the final model and the second model. For example: an AR in levels pulls the forecast back to the mean, but an ARIMA keeps the last level.

2-step forecast by hand. For an AR(2):

- y(T+1|T) = c + a1 y(T) + a2 y(T-1)
- y(T+2|T) = c + a1 y(T+1|T) + a2 y(T)
- Forecast error variance at h = 2: sigma^2 (1 + psi1^2), with psi1 = a1.

Gate G1b:

- The hand calculation and the statsmodels forecast agree to 1e-6.
- A table gives AIC, BIC, Ljung-Box p-value and backtest RMSE for each admissible model.

### 1(c) Sample choice and forecast from September 2026 (5 marks)

What the question asks: choose the estimation sample [T0, T1]. Explain why the choice is important. Forecast November 2026 from September 2026, with 10% and 90% levels.

Why the sample is important: the mean, the persistence and the shock variance can change over time. A sample with old regimes can give a wrong mean. A short sample gives noisy estimates. COVID gives a very large residual, and this makes sigma and the interval too wide.

Steps:

1. Set T1 = 2026m9. Do not use the October value in the model.
2. Compare three or four samples, for example T0 = 1960m1, 1985m1 and 2010m1.
3. Treat COVID in one of two ways: dummy variables for 2020m4 to 2020m6, or a sample that starts after 2021. Compare the two.
4. Choose the sample with the backtest RMSE and the interval coverage.
5. Give the 10% and 90% levels from the normal distribution. Then give them from the residual quantiles. Explain any difference.
6. Add the new forecast and band to the 1(a) figure.

Gate G1c: one table gives T0, T1, the point forecast and the 10% and 90% levels for each sample. Mark the final choice and give the reason.

### 1(d) November outcome (10 marks)

What the question asks: add the November 2026 value. Compare the two forecasts. Say which method is stronger, and how much one observation tells you.

Steps:

1. Add the November value to the figure.
2. For each forecast, give the error. Say if the value is inside the band.
3. One observation cannot tell you which method is better. A forecast can be close by luck. Use the backtest over many periods for the comparison.
4. Say what the November value tells you: it is one draw. It can only show a very large error (outside the band), and it cannot show calibration.

Gate G1d: the final figure has the actual value, both forecasts and both bands.

## 5. Question 2: GDP forecasts (50 marks)

Setup:

- Target: GDP growth, 400 x log difference of GDPC1.
- Estimation and selection sample: 1960q1 to 2006q4.
- Forecast sample: 2007q1 to 2019q4. This gives 52 one-step forecasts.
- ASSUMPTION: keep the parameters at the 1960-2006 estimates. Add the new data at each step, but do not estimate again. The question says to estimate on 1960-2006. Show a version that estimates again each quarter as a check.

### 2(a) AR(p) and MA(q) (10 marks)

What the question asks: build an AR(p) and an MA(q). Forecast 1 quarter ahead with an 80% interval. Find the better forecast and the more accurate interval.

Steps:

1. Select p and q (0 to 8) with BIC and AIC. Check the residuals.
2. Explain the difference between the models. The AR uses past growth values. The MA uses past forecast errors. A low-order MA forgets a shock after q quarters.
3. Make 52 forecasts with 80% intervals for each model.
4. Point accuracy: RMSE, MAE.
5. Interval accuracy: the share of outcomes inside the interval (target 80%).
6. Plot the actual values, the forecasts and the bands. Mark 2008-2009.

Gate G2a: one table with RMSE, MAE, DM p-value, coverage for each model.

### 2(b) A model that improves the interval (20 marks)

What the question asks: make a model that gives a more accurate interval in 2007-2019, and evaluate it.

The economic reason: GDP volatility fell a lot after about 1984. This is the Great Moderation. A model fitted on 1960-2006 with one constant variance uses the high volatility of the 1970s. Its intervals are too wide in calm years. They are too narrow in the 2008-2009 crisis.

Models (do 1 and 2; 3 is optional):

1. The same AR(p), estimated on 1984q1 to 2006q4. First test for a break in the variance at 1984 (Chow test or a test on the squared residuals). This model says: only the recent regime is relevant.
2. AR(p) with GARCH(1,1) errors (Engle, 1982; Bollerslev, 1986). Use the `arch` package. Volatility clustering. It can make the interval wider during 2008-2009.
3. AR(p) with an extra regressor. Use the credit spread (BAA - GS10) from the previous quarter. This model says: financial stress gives information about the next quarter. 

Evaluation:

- Use the same table as in 2(a).
- Plot the interval width over time for the 2(a) model and the new models.
- Explain the result in words. For example: "The post-1984 AR gives coverage near 80% in calm years, but it misses 2008q4."

Gate G2b: the table and the width figure are complete. The text says if the new model is nearer to 80% coverage, and if the misses still come together in time.

### 2(c) Monthly data in the quarter: MIDAS nowcast (20 marks)

What the question asks: update the forecast inside the quarter with monthly data. Find if this information improves the 1-quarter-ahead forecast.

Monthly indicators (choose two, and explain each choice):

| Indicator | Why it can help |
|---|---|
| Change in UNRATE | Okun's law. Unemployment and output move together in the same quarter. |
| Term spread (GS10 - FEDFUNDS) | A low spread comes before slow growth |
| Credit spread (BAA - GS10) | A high spread shows financial stress. |

ASSUMPTION: report two targets. The nowcast is the current quarter. The forecast is the next quarter. "1-quarter ahead" is the main result. The nowcast shows where the monthly data help most.

Models, from simple to complex:

1. Baseline: the AR(p) from 2(a).
2. Bridge equation: use the quarterly average of the monthly indicator in an OLS.
3. U-MIDAS: a separate OLS coefficient for each month of the quarter. Each coefficient tells you the weight of that month.
4. AR-MIDAS with exponential Almon weights. Use the code from `UK-nowcasting`. Plot the weights and explain the shape.

Steps:

1. Make forecasts with 1, 2 and 3 months of the quarter known.
2. Compare with the AR baseline: RMSE relative to AR, nested models?
3. Explain the result. Does the third month help more than the first? Does the forecast improve in 2008-2009, when the AR is very wrong?

Gate G2c:

- A table gives RMSE relative to AR for each model, each indicator and each number of known months.
- The MIDAS code recovers known weights from simulated data.
- The text says that the data are revised values, not real-time values, and what this means for the result.

## 6. Question 3: Monetary policy shocks (20 marks)

What the question asks: test if contractionary monetary policy shocks reduced US output in 1960-2009. Show how the model respects the time-series properties. Explain the identification and its strengths and weaknesses. Relate the model to the literature. Explain why 2009-2019 can change the result, and look for evidence.

### TO COMPLETE 

## 7. Appendix: Timestral benchmark

Model facts (from the Hugging Face model card):

- Patch-based transformer, 209M parameters, 24 layers. Modified MIT licence.
- Zero-shot forecasts. It gives 21 quantiles from 0.01 to 0.99, so it gives the 10% and 90% levels directly.
- Context up to 32,768 steps. The full unemployment history fits.
- Colab: `!pip install git+https://github.com/mistralai/timestral.git`. It needs Python >= 3.10 and torch >= 2.4. Colab has these. It runs on CPU. A GPU makes it faster but is not necessary.
- There is no paper yet. Cite the model card URL and the access date.

Steps:

1. Q1 task: forecast November 2026 from 2026m9. Do the same backtest as in Q1(b).
2. Q2 task: the 52 one-step GDP growth forecasts with 80% intervals (0.1 and 0.9 quantiles).
3. At each forecast date, give the model only the data up to that date.
4. Use the same metrics and table columns as Q1 and Q2.

Discussion points:

- Data leakage: the model was possibly trained on FRED data, so the backtest is not a true out-of-sample test.
- Interpretation: an AR coefficient has a meaning (persistence). A foundation model has no parameters with an economic meaning.
