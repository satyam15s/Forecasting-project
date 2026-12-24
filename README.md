# Black Monday 1987: one-day 1% VaR backtest

What one-day 1% Value-at-Risk did standard volatility and tail models assign to the S&P 500 before Black Monday, and how did those forecasts behave after the crash?

This repository is a student portfolio version of the M2 group project *Heavy Tails & Black Swans* (Forecasting & Predictive Analysis, CentraleSupélec & ESSEC Business School). It is not an official school publication. The comparison uses only information available at previous closes.

**Authors.** Isabella Raevel, Camille Valat, Minttu Mannerkoski, Axel Prouvost, Satyam Singh, Timothee Pommier.  
**Portfolio note.** Axel Prouvost prepared this repository and the rolling VaR comparison for public release. The original group remote is [satyam15s/Forecasting-project](https://github.com/satyam15s/Forecasting-project).

## Main results

On Friday 16 October 1987 the models were fit through that day's close and asked for Monday's downside risk. The S&P 500 then fell **20.47%**.

| Event-study model | Forecast volatility | 1% VaR | Probability of a return ≤ −20.47% |
| --- | ---: | ---: | ---: |
| Gaussian GARCH(1,1) | 1.66% | −3.81% | \(2.51 \times 10^{-35}\) |
| Student-*t* GARCH(1,1) | 1.56% | −3.87% | \(1.48 \times 10^{-7}\) |

Heavier tails raise the crash probability by many orders of magnitude. Both event-study models still treat a −20% day as essentially impossible.

The rolling comparison of six models, 206 one-day forecasts from December 1983 to December 1987, ranks **ARMA-GARCH-t** first on mean pinball loss (**0.045**), ahead of AR-SD-t and EVT, and well ahead of ARMA-N (**0.060**). No pairwise Diebold–Mariano test rejects equal pinball accuracy at 5%. The closest pair is ARMA-N versus ARMA-GARCH-N (\(p \approx 0.052\)).

The practical reading is the one a risk desk can use: none of these models anticipated Black Monday. Time-varying volatility and heavier tails reduce the size of the miss. They do not forecast the next crash.

## Figures

![S&P 500 returns in October 1987](outputs/forecast_timeline.png)

October 1987 already contained a −5.16% Friday session. Monday's −20.47% move is a different order of magnitude.

![Friday forecast probability of the Black Monday return](outputs/black_monday.png)

The event study evaluates the Friday close forecast at the realized Monday return. The Student-*t* fit is less extreme than the Gaussian fit, and still far from a plausible one-day probability.

![One-day 1% VaR paths](outputs/var_1pct.png)

Constant-volatility ARMA VaR barely moves. GARCH, EVT and AR-SD-t widen after large shocks. The chart stops at Black Monday, so the post-crash reaction is reported in the crash-window table below.

![Rolling pinball loss](outputs/pinball_loss.png)

Pinball loss is the main out-of-sample ranking criterion. Lower is better. All six curves jump after the crash enters the evaluation sample.

![Rolling VaR exceedance rate](outputs/exceedance_rate.png)

A well-calibrated 1% VaR should be breached about once every 100 forecasts. After 1987 the rolling hit rate sits well above that target for every model.

![Pre-crash extremogram](outputs/extremogram.png)

The extremogram asks whether large moves cluster. On the 1,000-day window ending 16 October 1987, about 15% of extreme days in the data were followed by another extreme day. AR-SD-t simulates about 46% and has the highest RMSE (0.148). ARMA-GARCH-t is closest to the data (RMSE 0.041). These RMSE values use seed 1987 and 5,000 simulated returns.

## Models

| Label in code and figures | Specification |
| --- | --- |
| ARMA-N | ARMA(1,1), Gaussian, constant variance |
| ARMA-t | ARMA(1,1), Student-*t*, constant variance |
| ARMA-GARCH-N | AR(1)–GARCH(1,1), Gaussian |
| ARMA-GARCH-t | AR(1)–GARCH(1,1), Student-*t* |
| EVT (MF) | McNeil–Frey: Gaussian AR(1)–GARCH filter + GPD on the residual lower tail |
| AR-SD-t | Score-driven AR(1), Student-*t* innovations |

`ARMA-GARCH-*` is the label stored in the CSV files. The mean equation is AR(1), not ARMA. Notation is in [`docs/notation.md`](docs/notation.md) and [`docs/annexe_notations.tex`](docs/annexe_notations.tex). The score weight implemented in `models/score_driven.py` is

\[
w_t = \frac{1+\eta}{1-2\eta+\eta\zeta_t^2}, \qquad \eta = 1/\nu.
\]

## Evaluation protocol

- **Data.** 2,024 S&P 500 price-index closes, 31 December 1979 to 31 December 1987.
- **Returns.** Simple close-to-close returns in percent, \(100 \times (P_t / P_{t-1} - 1)\).
- **Target.** One-day-ahead 1% quantile of the next return. This is a downside VaR forecast, not a price forecast.
- **Window.** Each rolling fit uses the previous 1,000 returns.
- **Refit schedule.** Parameters are re-estimated every 5 trading sessions. Each retained forecast is still a one-day forecast, not a five-day VaR.
- **Information set.** The forecast dated \(t\) uses returns through \(t-1\) only.
- **Primary score.** Pinball loss at \(\alpha = 0.01\). A breach and a near miss are not scored equally.
- **Calibration check.** Breach rate, with a 1% target.
- **In-sample fit.** AIC on the same 1,000-day window. EVT is omitted because the GPD likelihood is not comparable to a full-sample likelihood.
- **Pairwise comparison.** Diebold–Mariano test on pinball loss, Newey–West lag 0 for one-step forecasts, Harvey–Leybourne–Newbold correction, two-sided normal \(p\)-value.

The 5-day grid includes Friday 16 October and 30 November, and skips Monday 19 and Tuesday 20 October. [`crash_window.py`](crash_window.py) re-fits the same six models on those two sessions and writes [`outputs/crash_window.csv`](outputs/crash_window.csv).

| Model | Fri 16 Oct | Mon 19 Oct | Tue 20 Oct | Mon 30 Nov |
| --- | ---: | ---: | ---: | ---: |
| Realized return | −5.16% | −20.47% | +5.33% | −4.18% |
| ARMA-N | −2.04% | −2.50% | −7.86% | −2.50% |
| ARMA-t | −2.23% | −2.62% | −3.87% | −2.74% |
| ARMA-GARCH-N | −2.79% | −4.05% | −20.30% | −3.04% |
| ARMA-GARCH-t | −2.90% | −3.68% | −12.43% | −3.93% |
| EVT (MF) | −3.06% | −4.40% | −22.90% | −3.55% |
| AR-SD-t | −2.77% | −3.07% | −4.40% | −6.77% |

Every model is breached on Friday and on Black Monday. After Monday's close, GARCH and EVT widen sharply. AR-SD-t reacts slowly on Tuesday, then becomes the most cautious model by 30 November, when it is the only forecast that covers the −4.18% return.

## How to read the ranking

ARMA-GARCH-t combines the two features that the Gaussian constant-variance model lacks: volatility that moves after shocks, and tails thicker than the normal. EVT uses the same Gaussian GARCH filter as ARMA-GARCH-N and a separate lower-tail model, so its Monday VaR is wider. AR-SD-t downweights large shocks in the score update, which helps once turbulence persists and hurts at the moment of a sudden crash. Diebold–Mariano \(p\)-values among ARMA-GARCH-t, EVT and AR-SD-t lie between 0.53 and 0.88, so this backtest does not statistically separate those three models.

## Reproduce

Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python download_data.py
python black_monday.py
python compare_models.py
python crash_window.py
```

`compare_models.py` is the slow step. The committed files in `outputs/` already contain the rolling backtest, so the Diebold–Mariano table can be rebuilt with:

```bash
python compare_models.py --dm-only
```

| File | Content |
| --- | --- |
| `outputs/model_comparison.csv` | Friday event-study GARCH forecasts |
| `outputs/rolling_backtest.csv` | 206 origins × 6 models |
| `outputs/diebold_mariano.csv` | Pairwise pinball tests |
| `outputs/crash_window.csv` | VaR on 16, 19, 20 October and 30 November 1987 |
| `outputs/extremogram_rmse.csv` | Pre-crash extremogram RMSE, seed 1987 |

GitHub Actions runs the event study, the crash-window table and the Diebold–Mariano tests on every push. The full rolling backtest is available from **Actions → Reproduce Black Monday analysis → Run workflow**.

## Data

Closes come from a [fixed Yahoo Finance `^GSPC` snapshot](https://github.com/fja05680/dow-sp500-100-years/blob/52a1ddd481fc947e511f709896d4f2b3fb49fb0e/SP500.csv). The 16 and 19 October 1987 closes match Schwert (1989): 282.70 and 224.84.

## Limitations

- Eight years of daily data leave few extremes for the GPD fit. Each 1,000-day window contributes about 100 lower-tail exceedances at the 90% threshold.
- 206 forecasts at the 1% quantile produce only about two expected breaches per model under perfect calibration. Coverage tests would have very little power, which is why the ranking uses pinball loss and reports Diebold–Mariano tests as inconclusive rather than decisive.
- The 5-day evaluation grid is a computational choice. It leaves 11 post-crash origins between 23 October and 31 December 1987.
- The models use past returns only. Portfolio insurance and program trading in October 1987 are outside this information set.
- A long rolling window adapts slowly after a crash. Regime-switching volatility is a natural extension and is left outside this repository.

## Structure

```
download_data.py      # fetch daily closes → data/sp500_daily.csv
black_monday.py       # event study: Gaussian vs Student-t GARCH(1,1)
compare_models.py     # rolling 1000-day comparison of six models
crash_window.py       # Monday/Tuesday VaR forecasts skipped by the 5-day grid
models/               # ARMA, GARCH, EVT (McNeil–Frey), score-driven AR
data/                 # S&P 500 closes (1979-12-31 → 1987-12-31)
outputs/              # figures and CSV results
docs/                 # notation
```

## License

Code is released under the [MIT License](LICENSE).
