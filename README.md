# Black Monday 1987

Downside-risk forecasts for Monday 19 October 1987 on the S&P 500, using only information available at previous closes.

## Structure

```
download_data.py      # fetch daily closes → data/sp500_daily.csv
black_monday.py       # event study: Gaussian vs Student-t GARCH(1,1)
compare_models.py     # rolling 1000-day comparison of six models
models/               # ARMA, GARCH, EVT (McNeil–Frey), score-driven AR
data/                 # S&P 500 closes (1979-12-31 → 1987-12-31)
outputs/              # figures and CSV results
docs/annexe_notations.tex
```

## Models (`compare_models.py`)

| Label | Specification |
| --- | --- |
| ARMA-N | ARMA(1,1), Gaussian, constant variance |
| ARMA-t | ARMA(1,1), Student-t, constant variance |
| ARMA-GARCH-N | AR(1)–GARCH(1,1)–Gaussian |
| ARMA-GARCH-t | AR(1)–GARCH(1,1)–Student-t |
| EVT (MF) | McNeil–Frey: AR(1)–GARCH filter + GPD on residual lower tail |
| AR-SD-t | Score-driven AR(1), Student-t innovations |

Rolling windows of 1000 days, re-estimated every 5 sessions, evaluated at the 1% lower quantile.

## Reproduce

```bash
python -m pip install -r requirements.txt
python download_data.py   # optional if data/sp500_daily.csv is already present
python black_monday.py
python compare_models.py
```

`compare_models.py` is the slow step (rolling backtest). Results land in `outputs/`.

| File | Content |
| --- | --- |
| `forecast_timeline.png`, `black_monday.png` | Event-study charts |
| `model_comparison.csv` | Pre-crash GARCH forecasts |
| `aic_rolling.png` | In-sample AIC (EVT excluded: GPD likelihood not comparable) |
| `var_1pct.png` | 1% VaR paths vs realized returns |
| `exceedance_rate.png` | Rolling VaR hit rate |
| `pinball_loss.png` | Rolling pinball loss (main quantile ranking) |
| `extremogram.png` | Extremogram of \|returns\|, pre-crash window |
| `rolling_backtest.csv` | Full backtest metrics |

## Data

Closes come from a [fixed Yahoo Finance `^GSPC` snapshot](https://github.com/fja05680/dow-sp500-100-years/blob/52a1ddd481fc947e511f709896d4f2b3fb49fb0e/SP500.csv). The 16 and 19 October 1987 closes match Schwert (1989): 282.70 and 224.84.
