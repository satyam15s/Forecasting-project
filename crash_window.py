"""One-day 1% VaR on the sessions around Black Monday that the 5-day grid skips."""

from __future__ import annotations

import csv
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from compare_models import WINDOW, fit_all, load_returns
from download_data import BLACK_MONDAY, DATA_PATH, FRIDAY

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TUESDAY = date(1987, 10, 20)
# Friday and 30 November already sit on the rolling evaluation grid.
GRID_DATES = (FRIDAY, date(1987, 11, 30))
# Monday and Tuesday are one-day-ahead forecasts from the same 1,000-day windows.
REFIT_DATES = (BLACK_MONDAY, TUESDAY)


def _index_of(dates: np.ndarray, day: date) -> int:
    matches = np.where(dates == day)[0]
    if len(matches) != 1:
        raise SystemExit(f"Expected one session on {day.isoformat()} in {DATA_PATH}.")
    return int(matches[0])


def _forecast_rows(dates: np.ndarray, returns: np.ndarray, day: date) -> list[dict]:
    """Fit on the 1,000 returns before `day` and forecast that session."""
    end = _index_of(dates, day)
    if end < WINDOW:
        raise SystemExit(f"Not enough history to forecast {day.isoformat()}.")
    window = np.asarray(returns[end - WINDOW : end], dtype=float)
    realized = float(returns[end])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = fit_all(window)
    rows = []
    for fit in fits:
        quantile = float(fit["var_1pct"])
        rows.append(
            {
                "date": day.isoformat(),
                "model": fit["model"],
                "var_1pct": quantile,
                "realized": realized,
                "hit": float(realized < quantile),
                "source": "refit",
            }
        )
    return rows


def _grid_rows(path: Path, days: tuple[date, ...]) -> list[dict]:
    wanted = {day.isoformat() for day in days}
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["date"] not in wanted:
                continue
            rows.append(
                {
                    "date": row["date"],
                    "model": row["model"],
                    "var_1pct": float(row["var_1pct"]),
                    "realized": float(row["realized"]),
                    "hit": float(row["hit"]),
                    "source": "rolling_backtest",
                }
            )
    if len(rows) != 6 * len(days):
        raise SystemExit(f"Missing rolling forecasts in {path} for {sorted(wanted)}.")
    return rows


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit("Run python download_data.py first.")
    backtest_path = OUTPUT_DIR / "rolling_backtest.csv"
    if not backtest_path.exists():
        raise SystemExit("Run python compare_models.py first.")

    dates, returns = load_returns()
    rows = _grid_rows(backtest_path, GRID_DATES)
    for day in REFIT_DATES:
        print(f"Refitting six models for {day.isoformat()}...")
        rows.extend(_forecast_rows(dates, returns, day))

    order = {day.isoformat(): i for i, day in enumerate((*GRID_DATES[:1], *REFIT_DATES, GRID_DATES[1]))}
    model_order = ["ARMA-N", "ARMA-t", "ARMA-GARCH-N", "ARMA-GARCH-t", "EVT (MF)", "AR-SD-t"]
    rows.sort(key=lambda row: (order[row["date"]], model_order.index(row["model"])))

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "crash_window.csv"
    fieldnames = ["date", "model", "var_1pct", "realized", "hit", "source"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nOne-day 1% VaR around Black Monday")
    print(f"{'date':<12} {'model':<14} {'VaR':>8} {'return':>8} {'hit':>4}  source")
    for row in rows:
        print(
            f"{row['date']:<12} {row['model']:<14} "
            f"{row['var_1pct']:8.2f} {row['realized']:8.2f} {int(row['hit']):4d}  {row['source']}"
        )
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
