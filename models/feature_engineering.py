"""
Market Feature Engineering Module
Compute market features for dynamic state space modeling
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class MarketFeatureEngineer:
    """Compute market-derived features from OHLCV data"""

    def __init__(self):
        pass

    def compute_returns(self, df: pd.DataFrame) -> pd.Series:
        """Compute daily returns"""
        return df['close'].pct_change()

    def compute_log_returns(self, df: pd.DataFrame) -> pd.Series:
        """Compute log returns"""
        return np.log(df['close'] / df['close'].shift(1))

    def compute_volatility(self, df: pd.DataFrame) -> pd.Series:
        """
        Compute the daily log range-based (Parkinson) volatility (Eq. 7)
        This is the observable risk target Y_t. Days with high == low are missing.
        """
        valid = (df['high'] > df['low']) & (df['low'] > 0)
        log_range = np.log((df['high'] / df['low']).where(valid))
        return np.log(log_range / (2 * np.sqrt(np.log(2))))

    def compute_return_variance(self, df: pd.DataFrame, window: int = 14) -> pd.Series:
        """
        Compute the rolling variance V_t of returns (Eq. 9)
        The window ends on day t and contains no later return
        """
        returns = self.compute_returns(df)
        return returns.rolling(window=window, min_periods=window).var()

    def compute_rolling_mean(self, df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Compute rolling mean price"""
        return df['close'].rolling(window=window, min_periods=1).mean()

    def compute_rolling_std(self, df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Compute rolling standard deviation of price"""
        return df['close'].rolling(window=window, min_periods=1).std()

    def compute_momentum(self, df: pd.DataFrame, window: int = 20) -> pd.Series:
        """Compute momentum (price change over window)"""
        return df['close'].diff(window)

    def compute_price_change_pct(self, df: pd.DataFrame) -> pd.Series:
        """Compute percentage change from previous day"""
        return df['close'].pct_change() * 100

    def compute_moving_average(self, df: pd.DataFrame, window: int = 50) -> pd.Series:
        """Compute exponential moving average"""
        return df['close'].ewm(span=window, adjust=False).mean()

    def compute_rsi(self, df: pd.DataFrame, window: int = 14) -> pd.Series:
        """
        Compute Relative Strength Index
        RSI = 100 - 100/(1 + RS)
        where RS = avg_gain / avg_loss
        """
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(
            window=window, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)
                ).rolling(window=window, min_periods=1).mean()

        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)  # Neutral RSI for initial period

    def compute_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all market features"""
        features = pd.DataFrame(index=df.index)
        features['date'] = df['date']
        features['close'] = df['close']
        features['returns'] = self.compute_returns(df)
        features['log_returns'] = self.compute_log_returns(df)
        features['rolling_mean'] = self.compute_rolling_mean(df)
        features['rolling_std'] = self.compute_rolling_std(df)
        features['momentum'] = self.compute_momentum(df)
        features['price_change_pct'] = self.compute_price_change_pct(df)
        features['sma_50'] = self.compute_moving_average(df, window=50)
        features['rsi'] = self.compute_rsi(df)

        # Fill NaN from rolling calculations
        features = features.bfill().ffill()

        # Never filled: missing ranges are not imputed and no later value is used
        features['volatility'] = self.compute_volatility(df)
        features['return_variance'] = self.compute_return_variance(df)

        return features

    @staticmethod
    def normalize_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """Normalize features to [0, 1] using min-max scaling"""
        df_norm = df.copy()
        for col in feature_cols:
            if col in df_norm.columns:
                min_val = df_norm[col].min()
                max_val = df_norm[col].max()
                if max_val - min_val > 0:
                    df_norm[col] = (df_norm[col] - min_val) / \
                        (max_val - min_val)
        return df_norm


class DataMerger:
    """Merge news sentiment with market data"""

    @staticmethod
    def merge(market_df: pd.DataFrame,
              exposure: pd.DataFrame,
              coin_name: str) -> pd.DataFrame:
        """
        Merge market features with the daily sentiment exposure of a coin

        Args:
            market_df: DataFrame with date and market features
            exposure: DataFrame of weighted daily sentiment (index: date, columns: coins)
            coin_name: Name of cryptocurrency

        Returns:
            Merged DataFrame on calendar days. The column 'shock' holds
            I_t = exposure_t * V_t (Eq. 12). It is 0 on days without news and
            missing before the first article.
        """
        merged = market_df.copy()
        merged['date'] = pd.to_datetime(merged['date']).dt.normalize()
        merged = merged.set_index('date').asfreq('D')

        first_news = exposure.index.min()
        daily = exposure[coin_name].reindex(merged.index).fillna(0.0)
        merged['shock'] = daily * merged['return_variance'].fillna(0.0)
        merged.loc[merged.index < first_news, 'shock'] = np.nan
        merged['coin'] = coin_name
        merged = merged.reset_index()

        return merged
