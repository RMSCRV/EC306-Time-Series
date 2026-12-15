# EC306 Econometrics II: Time Series, Vacation Assignment 2026-27

This repository holds the code, data and essay for the EC306 vacation assignment. The essay answers three questions:

1. **Unemployment.** Forecast the US unemployment rate for November 2026 two months ahead, from September, and compare that model with the forecast I submitted in October.
2. **GDP.** Forecast quarterly US growth one quarter ahead over 2007q1 to 2019q4, build an 80% interval that is closer to its stated coverage, and test whether monthly data published within the quarter improve the forecast.
3. **Monetary policy.** Test whether contractionary policy shocks lowered US output over 1960 to 2009, and ask whether adding 2009 to 2019 changes the answer.

## Structure

```
data/EC306_2026.xlsx       monthly and quarterly series (FRED; World Bank Pink Sheet for commodities)
notebooks/
  00_data.ipynb            what is in the data
  q1_unemployment.ipynb    Question 1
  q2_gdp.ipynb             Question 2(a): AR and MA forecasts
  q2b_garch.ipynb          Question 2(b): variance break, GARCH and Student-t, tested down
  q2c_umidas.ipynb         Question 2(c): unrestricted MIDAS nowcasts
  q3_monetary.ipynb        Question 3: recursive VAR and local projections
  common.py                paths, data loading and shared helpers (RMSE, interval tests, variance-break test)
  unemployment.py          ARIMA search, two-step forecast, backtest and figure for Question 1
  garch.py                 maximum likelihood for the AR(2) with break, GARCH and t errors
  midas.py                 U-MIDAS estimation and recursive model choice
figures/                   notebook figures
tables/                    notebook tables, as CSV
essay/                     LaTeX source, bibliography and the brief
```

To reproduce the results, install `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib` and `openpyxl`, then run the notebooks in order.

## What I did and what I found

### 1. Unemployment

I model the monthly change in the rate. Among ARIMA$(p,1,q)$ models with $p,q \le 4$ that pass a Ljung-Box test, BIC picks ARIMA(1,1,2), estimated on 1984m1 to 2019m12. That window starts after the fall in volatility, which a sup-LR test dates at 1986m3, and ends before the pandemic, which distorts the dynamics. The model forecasts 4.15% for November, with an 80% range of 3.90 to 4.40. My October forecast was 4.1%, with 4.0 to 4.2.

November came in at 4.0. Both forecasts were too high, and mine was closer, with about half the ARIMA's loss. The backtests say more about the ranges: the ARIMA's 80% range covered 68.5% of outcomes over 2008 to 2019 and 92.7% since 2022, so a constant variance fits neither period. My range is probably too narrow for the current one.

![November forecasts and outcome](figures/q1c_model.png)

### 2. GDP

An AR(2) and an MA(2) give almost the same forecasts, and both 80% intervals cover 90% of outcomes, because one variance pools the volatile years before 1984 with the calm ones after. Testing down from a model with a variance break, GARCH clustering and Student-t errors keeps only the break, which a sup-LR test places at 1984q1. Out of sample, the break model's interval is 42% narrower and its coverage is 86.5%. That figure is right only on average: coverage is 66.7% in the crisis and 92.5% afterwards.

![Intervals with and without the variance break](figures/q2b_intervals.png)

Monthly data do not help before the quarter starts. Once a month of the quarter is published, an unrestricted MIDAS regression on unemployment and the credit spread beats the AR(2), cutting RMSE by 25% by the end of the quarter. The whole gain comes from 2007 to 2009. In 2010 to 2019 no update beats the AR(2).

![Accuracy by months of the quarter known](figures/q2c_accuracy.png)

### 3. Monetary policy

A recursive VAR in output, prices, commodity prices, the funds rate and real M2, as in Christiano, Eichenbaum and Evans (1999), finds that a one-point rise in the funds rate lowers output by about 0.8% after two years. Over quarters 4 to 12 the mean response is -0.67%, with a 90% band of -0.91 to -0.37, and a local projection gives a similar answer. Prices rise for two years before falling, the price puzzle.

![Responses to a funds-rate shock](figures/q3_main.png)

Whether the later years matter depends on where the sample starts. From 1960 the estimate barely moves. From 1984, adding 2010 to 2019 shrinks the response from -1.02% to -0.30%, and its band includes zero. At the zero lower bound the funds rate stopped measuring the stance of policy, and the VAR reads the floor as tightening.
