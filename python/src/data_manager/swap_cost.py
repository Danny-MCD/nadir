import pandas as pd


class SwapCostFeatures:
    """
    Stamps overnight swap/rollover cost awareness onto a dataset -- the piece
    cost_efficiency (spread-only) doesn't cover, which matters for anything
    holding a position through a rollover.

    MT5's bar-level exports don't carry historical per-bar swap (swap is an
    account-level financing rate looked up from the symbol's current
    properties -- mt5.symbol_info(symbol).swap_long / swap_short -- not a
    time series). If your raw export DOES include a SWAP column (data_analyser.py
    now carries it through as 'swap' if present), that real per-bar value is
    used directly. Otherwise this falls back to a static snapshot value you
    supply, applied uniformly -- the same kind of documented simplification
    already used for fixed_spread in Azimuth's model metadata.

    Which weekday carries triple swap (to cover the weekend) is broker-
    configurable, not hardcoded to a specific day.
    """

    def __init__(self, swap_long_points=None, swap_short_points=None, pip_multiplier=0.0001,
                 triple_swap_weekday=2):
        """triple_swap_weekday follows pandas dayofweek (Monday=0 ... Sunday=6);
        default 2 = Wednesday, the most common FX convention, but override per broker."""
        self.swap_long_points = swap_long_points
        self.swap_short_points = swap_short_points
        self.pip_multiplier = pip_multiplier
        self.triple_swap_weekday = triple_swap_weekday

    def enrich(self, df):
        if 'swap' in df.columns:
            # Carried through as-is from the raw export -- same broker-point
            # convention as the existing 'spread' column, no unit conversion
            # invented here since the true units depend on the export tool.
            df['swap_long_cost'] = df['swap']
            df['swap_short_cost'] = -df['swap']
            source = "per-bar 'swap' column from raw export"
        else:
            if self.swap_long_points is None or self.swap_short_points is None:
                print("    [!] No 'swap' column in data and no static swap_long_points/swap_short_points "
                      "supplied -- skipping swap cost features. Pass current values from "
                      "mt5.symbol_info(symbol).swap_long / .swap_short to enable this.")
                return df
            df['swap_long_cost'] = self.swap_long_points * self.pip_multiplier
            df['swap_short_cost'] = self.swap_short_points * self.pip_multiplier
            source = "static snapshot value (not a true historical series)"

        day_of_week = df.index.dayofweek
        df['swap_is_triple_day'] = (day_of_week == self.triple_swap_weekday).astype(int)

        print(f"    [✔] Swap cost features added: 3 columns ({source})")
        return df
