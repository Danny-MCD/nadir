import numpy as np


class VolatilityForecast:
    """
    One-step-ahead volatility forecast via exponentially-weighted moving
    average of squared returns (the RiskMetrics approach) -- a simple,
    dependency-free stand-in for a full GARCH(1,1) fit that still gives the
    model a forward-looking risk read, rather than only ATR's trailing one.

    Strictly causal: the forecast attributed to bar t is built from returns
    through bar t-1 only (a genuine forecast made before bar t opens, not an
    in-sample fitted value), so this is safe to use as a live feature.
    """

    def __init__(self, decay=0.94, percentile_window=250):
        self.decay = decay
        self.percentile_window = percentile_window

    def enrich(self, df):
        if 'close' not in df.columns:
            raise ValueError("[Volatility Forecast] Dataset has no 'close' column.")

        returns = df['close'].pct_change()
        squared_return = returns.shift(1) ** 2  # forecast at t uses info through t-1 only

        alpha = 1 - self.decay
        var_ewma = squared_return.ewm(alpha=alpha, adjust=False).mean()

        df['vol_forecast_ewma'] = np.sqrt(var_ewma)
        df['vol_forecast_percentile'] = (
            df['vol_forecast_ewma'].rolling(self.percentile_window, min_periods=10).rank(pct=True)
        )

        print(f"    [✔] Volatility forecast features added: 2 columns (EWMA decay={self.decay})")
        return df
