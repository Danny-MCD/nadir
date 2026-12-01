import pandas as pd
from pathlib import Path


class HolidayCalendar:
    """
    Stamps bank-holiday / illiquid-session awareness onto a dataset.

    Fully CSV-driven -- no hardcoded dates or "the week around Christmas"
    assumptions baked into the code. Which dates count as holidays, half-days,
    or low-liquidity periods is entirely up to whatever's listed in the CSV,
    so this works for any market/holiday calendar, not just one broker's or
    one country's convention.
    """

    def __init__(self, holiday_csv_path):
        self.holiday_csv_path = Path(holiday_csv_path)

    def _load_holidays(self):
        if not self.holiday_csv_path.exists():
            raise FileNotFoundError(
                f"[Holiday Calendar] No holiday file at {self.holiday_csv_path}. "
                f"See data/calendar/README.md for the expected format."
            )
        hol = pd.read_csv(self.holiday_csv_path)
        hol.columns = [c.lower().strip() for c in hol.columns]
        required = {'date'}
        missing = required - set(hol.columns)
        if missing:
            raise ValueError(f"[Holiday Calendar] CSV is missing required column(s): {missing}")

        hol['date'] = pd.to_datetime(hol['date'], errors='coerce').dt.date
        hol = hol.dropna(subset=['date'])
        for optional_col in ('half_day', 'low_liquidity'):
            if optional_col not in hol.columns:
                hol[optional_col] = False
            else:
                hol[optional_col] = hol[optional_col].astype(str).str.lower().isin(('true', '1', 'yes'))
        return hol.sort_values('date').reset_index(drop=True)

    def enrich(self, df):
        """Adds hol_is_holiday, hol_is_half_day, hol_low_liquidity,
        hol_days_to_next_holiday, hol_days_since_last_holiday."""
        hol = self._load_holidays()
        bar_dates = pd.Series(df.index.date, index=df.index)

        if hol.empty:
            print(f"    [!] Holiday calendar is empty -- holiday features will be all-default.")
            df['hol_is_holiday'] = 0
            df['hol_is_half_day'] = 0
            df['hol_low_liquidity'] = 0
            df['hol_days_to_next_holiday'] = -1
            df['hol_days_since_last_holiday'] = -1
            return df

        by_date = hol.set_index('date')
        df['hol_is_holiday'] = bar_dates.map(lambda d: d in by_date.index).astype(int).to_numpy()
        df['hol_is_half_day'] = bar_dates.map(lambda d: bool(by_date['half_day'].get(d, False))).astype(int).to_numpy()
        df['hol_low_liquidity'] = bar_dates.map(lambda d: bool(by_date['low_liquidity'].get(d, False))).astype(int).to_numpy()

        holiday_dates = pd.Series(pd.to_datetime(hol['date'])).sort_values()
        bar_dates_dt = pd.to_datetime(bar_dates)

        bars = pd.DataFrame({'date': bar_dates_dt}).rename_axis('orig_idx').reset_index()
        bars = bars.sort_values('date')
        next_hol = pd.merge_asof(bars, holiday_dates.to_frame('hol_date'),
                                  left_on='date', right_on='hol_date', direction='forward')
        last_hol = pd.merge_asof(bars, holiday_dates.to_frame('hol_date'),
                                  left_on='date', right_on='hol_date', direction='backward')

        days_to_next = (next_hol['hol_date'] - next_hol['date']).dt.days
        days_since_last = (last_hol['date'] - last_hol['hol_date']).dt.days

        bars['days_to_next_holiday'] = days_to_next.fillna(-1).to_numpy()
        bars['days_since_last_holiday'] = days_since_last.fillna(-1).to_numpy()
        bars = bars.set_index('orig_idx').sort_index()

        df['hol_days_to_next_holiday'] = bars['days_to_next_holiday'].to_numpy()
        df['hol_days_since_last_holiday'] = bars['days_since_last_holiday'].to_numpy()

        print(f"    [✔] Holiday calendar features added: 5 columns ({len(hol)} holiday entries)")
        return df
