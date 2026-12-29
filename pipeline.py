"""
Core CRIS DSSM Pipeline
Orchestrates the complete analysis workflow
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from config import (
    NEWS_DATA_PATH, MARKET_DATA_DIR, SENTIMENT_MODEL, STATE_SPACE_HORIZON,
    ROLLING_WINDOW, CRYPTO_ALIASES, EXCLUDED_COINS, TRAIN_SPLIT
)
from utils.data_loader import NewsDataLoader, MarketDataLoader, DataValidator
from utils.text_processor import TextPreprocessor
from models.sentiment_analyzer import FinBERTSentimentAnalyzer, SentimentShockComputer, CoinDetector
from models.feature_engineering import MarketFeatureEngineer, DataMerger
from models.dssm import (
    estimate_state_space, kalman_filter, kalman_forecast, out_of_sample_forecasts,
    standardize_shocks
)
from utils.metrics import RegressionMetrics, RiskMetrics, RiskRanker, evaluate_predictions

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CRISDSSMPipeline:
    """
    Complete CRIS DSSM Pipeline

    Steps:
    1. Load news and market data
    2. Preprocess text
    3. Run sentiment analysis (FinBERT)
    4. Compute sentiment shocks
    5. Detect coin impacts
    6. Load and engineer market features
    7. Merge sentiment and market data
    8. Estimate state space model
    9. Forecast with Kalman filter
    10. Compute risk metrics
    11. Rank and evaluate
    """

    def __init__(self):
        """Initialize pipeline components"""
        logger.info("Initializing CRIS DSSM Pipeline...")

        # Data loaders
        self.news_loader = NewsDataLoader(str(NEWS_DATA_PATH))
        self.market_loader = MarketDataLoader(str(MARKET_DATA_DIR))

        # Text processing
        self.text_preprocessor = TextPreprocessor()

        # Sentiment analysis
        self.sentiment_analyzer = FinBERTSentimentAnalyzer(SENTIMENT_MODEL)
        self.shock_computer = SentimentShockComputer(
            rolling_window=ROLLING_WINDOW)
        self.coin_detector = CoinDetector(CRYPTO_ALIASES)

        # Market features
        self.feature_engineer = MarketFeatureEngineer()

        # Model components
        self.models: Dict[str, Dict] = {}  # Trained models per coin
        self.data_validator = DataValidator()

        # Tracking
        self.progress_log: List[str] = []

    def log_progress(self, message: str):
        """Log progress message"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        msg = f"[{timestamp}] {message}"
        self.progress_log.append(msg)
        logger.info(message)

    def run(self, articles: List[str]) -> Dict:
        """
        Run complete pipeline on articles

        Args:
            articles: List of news articles (can be full text or summaries)

        Returns:
            Dictionary with complete analysis results
        """
        self.progress_log = []
        self.log_progress("Starting CRIS DSSM analysis...")

        try:
            # Step 1: Load data
            self.log_progress("Loading market data...")
            markets = self.market_loader.load_all()
            coin_names = sorted(c for c in markets if c not in EXCLUDED_COINS)

            if not markets:
                self.log_progress("ERROR: No market data loaded")
                return self._empty_results()

            # Step 2: Process sentiment
            self.log_progress(f"Processing {len(articles)} articles...")
            article_df = self._process_sentiment(articles)

            if article_df.empty:
                self.log_progress("WARNING: No articles to process")
                return self._empty_results()

            # Step 3: Detect coin impacts
            self.log_progress("Mapping cryptocurrency impacts...")
            exposure = self._compute_coin_impacts(article_df)

            # Step 4: The shock is formed per coin below, as exposure times return variance
            self.log_progress("Computing sentiment shocks...")
            shock_values = []

            # Step 5: Train models and compute risk
            self.log_progress("Fitting Dynamic State Space Models...")
            results = []
            overall_metrics = {'RMSE': [], 'MAE': [], 'R2': [], 'MAPE': []}

            for coin in coin_names:
                if coin not in markets:
                    continue

                market_df = markets[coin]

                try:
                    # Validate data
                    valid, msg = self.data_validator.validate_market(
                        market_df, coin)
                    if not valid:
                        logger.warning(msg)
                        continue

                    # Engineer features
                    features = self.feature_engineer.compute_all_features(
                        market_df)
                    # Merge with sentiment shocks
                    features = DataMerger.merge(features, exposure, coin)
                    vol_series = features['volatility'].values
                    coin_shocks = features['shock'].values

                    # Articles dated after the last price bar belong to the forecast origin
                    origin_shock = self.shock_computer.compute_shock(
                        float(exposure[coin].iloc[-1]),
                        float(features['return_variance'].dropna().iloc[-1]))
                    shock_values.append(origin_shock)

                    # Fit model
                    if len(vol_series) >= 3:
                        result = self._fit_and_forecast_coin(
                            coin, vol_series, coin_shocks, features, origin_shock
                        )
                        if result:
                            results.append(result)
                            # Aggregate metrics
                            for key in ['RMSE', 'MAE', 'R2', 'MAPE']:
                                if key in result:
                                    overall_metrics[key].append(result[key])

                except Exception as e:
                    logger.warning(f"Error processing {coin}: {e}")
                    continue

            # Step 6: Compute aggregate metrics
            self.log_progress("Computing aggregate metrics...")
            agg_metrics = self._aggregate_metrics(overall_metrics)

            # Step 7: Rank coins
            self.log_progress("Ranking cryptocurrencies...")
            highest_risk, safest = RiskRanker.rank_coins(results)

            # Compile results
            self.log_progress("Analysis complete!")

            return {
                'timestamp': datetime.now().isoformat(),
                'articles_analyzed': len(articles),
                'coins_analyzed': len(results),
                'results': results,
                'highest_risk_coins': highest_risk,
                'safest_coins': safest,
                'model_metrics': agg_metrics,
                'article_sentiment': {
                    'sentiment': article_df['sentiment'].describe().to_dict(),
                    'shock': pd.Series(shock_values, dtype=float).describe().to_dict(),
                },
                'progress_log': self.progress_log,
            }

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            self.log_progress(f"ERROR: {e}")
            return self._empty_results()

    def _process_sentiment(self, articles: List[str]) -> pd.DataFrame:
        """Process sentiment for articles"""
        # Clean text
        cleaned = self.text_preprocessor.preprocess_batch(articles)

        # Analyze sentiment
        sentiment_df = self.sentiment_analyzer.analyze(cleaned)
        sentiment_df['date'] = datetime.now().date()
        
        # Log sentiment results
        for idx, row in sentiment_df.iterrows():
            self.log_progress(f"  Article {idx+1}: Pos={row['positive']:.3f}, Neu={row['neutral']:.3f}, Neg={row['negative']:.3f}, Score={row['sentiment']:.3f}")

        return sentiment_df

    def _compute_coin_impacts(self, article_df: pd.DataFrame) -> pd.DataFrame:
        """Compute weighted daily sentiment per coin (index: date, columns: coins)"""
        all_coins = sorted(self.market_loader.get_all_markets().keys())
        for idx, row in article_df.iterrows():
            detected = self.coin_detector.detect(row['text'])
            self.log_progress(f"  Article {idx+1}: Sentiment={row['sentiment']:.3f}, Detected coins: {detected}")
        return self.coin_detector.daily_exposure(article_df, all_coins)

    def _fit_and_forecast_coin(self, coin: str, vol_series: np.ndarray,
                               shocks: np.ndarray, features: pd.DataFrame,
                               origin_shock: float) -> Optional[Dict]:
        """Fit DSSM and compute risk for a coin"""
        try:
            # Log input statistics
            self.log_progress(f"  {coin}: Shock at forecast origin={origin_shock:.6f}")
            
            # Fit state space model. If the supplied articles do not overlap with the
            # price history, β cannot be estimated and is zero; use train.py and
            # predict.py for a model estimated on the news archive.
            scaled = standardize_shocks(shocks, len(shocks) - 1)
            params = estimate_state_space(vol_series, scaled)
            phi, beta, q, r = params['phi'], params['beta'], params['q'], params['r']
            states, variances_f = kalman_filter(vol_series, scaled, params)
            scale = float(np.sqrt(q / (1 - phi ** 2)))
            known = shocks[~np.isnan(shocks)]
            shock = 0.0
            if len(known) and np.std(known) > 0:
                shock = float((origin_shock - np.mean(known)) / np.std(known))

            # Get last state
            z_last = float(states[-1])
            p_last = float(variances_f[-1])
            
            self.log_progress(f"  {coin}: Hidden state={z_last:.4f}, Variance={p_last:.6f}")
            self.log_progress(f"  {coin}: Model params - φ={phi:.4f}, β={beta:.4f}")

            # Forecast
            forecasts = kalman_forecast(
                z_last, p_last, phi, beta, q, STATE_SPACE_HORIZON, shock)

            # Convert to risk scores
            current_risk = RiskMetrics.sigmoid(z_last, scale)
            future_risks = [RiskMetrics.sigmoid(f[0], scale) for f in forecasts]
            
            self.log_progress(f"  {coin}: Current risk={current_risk:.4f}, {STATE_SPACE_HORIZON[-1]}-day forecast={future_risks[-1]:.4f}")

            # Confidence
            confidence = RiskMetrics.compute_confidence(p_last)

            # Compute metrics from chronological out-of-sample forecasts one day ahead
            split = int(TRAIN_SPLIT * len(vol_series)) - 1
            forecast_1 = out_of_sample_forecasts(vol_series, shocks, split, [1])[1]
            baseline_1 = out_of_sample_forecasts(vol_series, shocks, split, [1], use_shocks=False)[1]
            metrics = evaluate_predictions(forecast_1['y_true'], forecast_1['y_pred'],
                                           baseline_1['y_pred'])

            # Variance across forecast
            variances = {f't+{h}': float(forecasts[i][1])
                         for i, h in enumerate(STATE_SPACE_HORIZON)}

            # Compile result
            result = {
                'coin': coin,
                'current_risk': current_risk,
                'risk_category': RiskRanker.categorize_risk(current_risk),
                'future_risks': {f't+{h}': future_risks[i] for i, h in enumerate(STATE_SPACE_HORIZON)},
                'variance': float(p_last),
                'confidence': confidence,
                'forecast_variances': variances,
                'model_params': {
                    'phi': phi,
                    'beta': beta,
                    'q': q,
                    'r': r,
                },
                'impact': float(origin_shock),
                'max_shock': abs(float(origin_shock)),
            }

            # Add metrics
            for key, value in metrics.items():
                result[key] = value

            return result

        except Exception as e:
            logger.warning(f"Failed to fit model for {coin}: {e}")
            return None

    def _aggregate_metrics(self, metrics_dict: Dict) -> Dict:
        """Aggregate metrics across coins"""
        agg = {}
        for key, values in metrics_dict.items():
            if values:
                agg[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                }
        return agg

    def _empty_results(self) -> Dict:
        """Return empty results structure"""
        return {
            'timestamp': datetime.now().isoformat(),
            'articles_analyzed': 0,
            'coins_analyzed': 0,
            'results': [],
            'highest_risk_coins': [],
            'safest_coins': [],
            'model_metrics': {},
            'article_sentiment': {},
            'progress_log': self.progress_log,
            'error': 'Pipeline failed to complete',
        }


def create_pipeline() -> CRISDSSMPipeline:
    """Factory function"""
    return CRISDSSMPipeline()
