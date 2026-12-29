"""
CRIS-DSSM Prediction Pipeline
Uses trained models for prediction - no training during inference
"""
import logging
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from config import SENTIMENT_MODEL, STATE_SPACE_HORIZON, ROLLING_WINDOW
from utils.text_processor import TextPreprocessor
from models.sentiment_analyzer import FinBERTSentimentAnalyzer, SentimentShockComputer, CoinDetector
from models.dssm import kalman_forecast
from utils.metrics import RiskMetrics, RiskRanker

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model directory
MODEL_DIR = Path(__file__).parent / "models" / "trained"


class CRISDSSMPredictor:
    """
    Prediction pipeline using trained models
    
    Steps:
    1. Load trained models
    2. Process user input (news article)
    3. Generate FinBERT sentiment
    4. Compute sentiment shock
    5. Detect affected trained coins
    6. Load trained DSSM parameters
    7. Read filtered risk at the forecast origin
    8. Apply shock to the next day
    9. Forecast future risk
    10. Generate visualizations
    """

    def __init__(self):
        """Initialize predictor with trained models"""
        logger.info("Initializing CRIS DSSM Predictor...")
        
        # Text processing
        self.text_preprocessor = TextPreprocessor()
        
        # Sentiment analysis
        self.sentiment_analyzer = FinBERTSentimentAnalyzer(SENTIMENT_MODEL)
        self.shock_computer = SentimentShockComputer(rolling_window=ROLLING_WINDOW)
        
        # Coin detection
        self.coin_detector = None  # Will load from trained models
        
        # Load trained models
        self.trained_models: Dict[str, Dict] = {}
        self.trained_coins: List[str] = []
        self.all_coins: List[str] = []
        self.validation_metrics: Dict = {}
        self.coin_aliases: Dict = {}
        
        # Progress tracking
        self.progress_log: List[str] = []
        
        # Load models
        self._load_trained_models()

    def log_progress(self, message: str):
        """Log progress message"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        msg = f"[{timestamp}] {message}"
        self.progress_log.append(msg)
        logger.info(message)

    def _load_trained_models(self):
        """Load trained models from disk"""
        try:
            # Load trained coin list
            coin_list_path = MODEL_DIR / "trained_coin_list.json"
            if not coin_list_path.exists():
                raise FileNotFoundError("Trained models not found. Please run train.py first.")
            
            with open(coin_list_path, 'r') as f:
                self.trained_coins = json.load(f)
            
            self.log_progress(f"Loaded {len(self.trained_coins)} trained coins")
            
            # Load trained models
            models_path = MODEL_DIR / "trained_models.pkl"
            with open(models_path, 'rb') as f:
                self.trained_models = pickle.load(f)
            
            self.log_progress(f"Loaded {len(self.trained_models)} trained models")
            
            # Load validation metrics
            metrics_path = MODEL_DIR / "validation_metrics.json"
            with open(metrics_path, 'r') as f:
                self.validation_metrics = json.load(f)
            
            self.log_progress("Loaded validation metrics")
            
            # Load coin aliases
            aliases_path = MODEL_DIR / "coin_aliases.json"
            with open(aliases_path, 'r') as f:
                self.coin_aliases = json.load(f)
            
            self.log_progress("Loaded coin aliases")
            
            # Load all asset names (needed for the impact weights)
            with open(MODEL_DIR / "all_coins.json", 'r') as f:
                self.all_coins = json.load(f)
            
            # Initialize coin detector with trained aliases
            self.coin_detector = CoinDetector(self.coin_aliases)
            
        except Exception as e:
            logger.error(f"Failed to load trained models: {e}")
            raise

    def predict(self, articles: List[str]) -> Dict:
        """
        Run prediction pipeline on articles
        
        Args:
            articles: List of news articles
            
        Returns:
            Dictionary with prediction results
        """
        self.progress_log = []
        self.log_progress("Starting CRIS DSSM Prediction...")
        
        try:
            # Step 1: Preprocess text
            self.log_progress("Preprocessing text...")
            cleaned = self.text_preprocessor.preprocess_batch(articles)
            
            # Step 2: Generate FinBERT sentiment
            self.log_progress("Running FinBERT sentiment analysis...")
            self.sentiment_analyzer.load()
            sentiment_df = self.sentiment_analyzer.analyze(cleaned)
            
            # Log sentiment results
            for idx, row in sentiment_df.iterrows():
                self.log_progress(f"  Article {idx+1}: Pos={row['positive']:.3f}, Neu={row['neutral']:.3f}, Neg={row['negative']:.3f}, Score={row['sentiment']:.3f}")
            
            # Step 3: Weight sentiment by coin mentions. The shock itself is formed
            # per coin in _predict_coin, because it depends on the coin's variance
            self.log_progress("Computing sentiment shock...")
            sentiment_df['date'] = pd.Timestamp.now().normalize()
            self.exposure = self.coin_detector.daily_exposure(sentiment_df, self.all_coins).iloc[-1]
            
            # Step 4: Detect affected trained coins
            self.log_progress("Detecting affected cryptocurrencies...")
            affected_coins = self._detect_affected_coins(sentiment_df)
            
            if not affected_coins:
                self.log_progress("WARNING: No trained coins detected in articles")
                return self._empty_results()
            
            self.log_progress(f"Affected coins: {affected_coins}")
            
            # Step 5: Load trained parameters and predict
            self.log_progress("Loading trained parameters and predicting...")
            results = []
            
            for coin in affected_coins:
                if coin not in self.trained_models:
                    self.log_progress(f"  {coin}: Not in trained models, skipping")
                    continue
                
                try:
                    result = self._predict_coin(coin, sentiment_df)
                    if result:
                        results.append(result)
                        self.log_progress(f"  {coin}: Predicted successfully")
                except Exception as e:
                    logger.warning(f"Error predicting {coin}: {e}")
                    continue
            
            if not results:
                self.log_progress("ERROR: No predictions generated")
                return self._empty_results()
            
            # Step 6: Rank coins
            self.log_progress("Ranking cryptocurrencies by risk...")
            highest_risk, safest = RiskRanker.rank_coins(results)
            
            # Step 7: Compile results with per-coin validation metrics
            self.log_progress("Prediction complete!")
            
            # Add per-coin validation metrics to results
            for result in results:
                coin = result['coin']
                if coin in self.validation_metrics:
                    result['validation_metrics'] = self.validation_metrics[coin]
            
            return {
                'timestamp': datetime.now().isoformat(),
                'articles_analyzed': len(articles),
                'coins_predicted': len(results),
                'affected_coins': affected_coins,
                'results': results,
                'highest_risk_coins': highest_risk,
                'safest_coins': safest,
                'validation_metrics': self.validation_metrics,
                'progress_log': self.progress_log,
            }
        
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            self.log_progress(f"ERROR: {e}")
            return self._empty_results()

    def _detect_affected_coins(self, sentiment_df: pd.DataFrame) -> List[str]:
        """Detect which trained coins are affected by the articles"""
        detected_coins = set()
        
        for _, row in sentiment_df.iterrows():
            text = row['text']
            detected = self.coin_detector.detect(text)
            
            # Filter to only trained coins
            for coin in detected:
                if coin in self.trained_coins:
                    detected_coins.add(coin)
        
        # If no coins detected, return empty list (will show error)
        if not detected_coins:
            return []
        
        return sorted(list(detected_coins))

    def _predict_coin(self, coin: str, sentiment_df: pd.DataFrame) -> Optional[Dict]:
        """Predict risk for a single coin using trained model"""
        self.log_progress(f"    === Predicting {coin} ===")
        
        # Load trained model parameters
        model = self.trained_models[coin]
        
        phi = model['phi']
        beta = model['beta']
        q = model['q']
        r = model['r']
        z_last = model['final_state']
        p_last = model['final_variance']
        
        self.log_progress(f"    Previous Hidden State: {z_last:.6f}")
        self.log_progress(f"    Previous Variance: {p_last:.6f}")
        self.log_progress(f"    Model Params - φ={phi:.6f}, β={beta:.6f}, q={q:.6f}, r={r:.6f}")
        
        # Sentiment shock of the origin day: weighted average over the articles
        # times the return variance of the coin (Eq. 12), then standardized
        raw_shock = self.shock_computer.compute_shock(
            float(self.exposure[coin]), model['last_return_variance'])
        shock = 0.0
        if model['shock_std'] > 0:
            shock = (raw_shock - model['shock_mean']) / model['shock_std']
            # A few articles are not a full day of news. The shock is limited to the
            # range seen in training, because the model says nothing beyond it
            low, high = model['shock_range']
            if not low <= shock <= high:
                self.log_progress(f"    Shock {shock:.2f} is outside the training range and is limited to [{low:.2f}, {high:.2f}]")
                shock = min(max(shock, low), high)
        
        self.log_progress(f"    Raw shock: {raw_shock:.6f}, Standardized shock: {shock:.4f}")
        
        # The shock of day t affects the state of day t+1, not the current state
        z_next = phi * z_last + beta * shock
        
        # Forecast
        forecasts = kalman_forecast(
            z_last, p_last, phi, beta, q, STATE_SPACE_HORIZON, shock
        )
        
        self.log_progress(f"    Forecasts: {[(f[0], f[1]) for f in forecasts]}")
        
        # Convert to risk scores
        scale = model['state_scale']
        current_risk = RiskMetrics.sigmoid(z_last, scale)
        future_risks = [RiskMetrics.sigmoid(f[0], scale) for f in forecasts]
        
        # The sigmoid is increasing, so 95% intervals for the score are obtained by
        # transforming the endpoints of the intervals for the state (Section 3.8)
        risk_intervals = {
            f't+{h}': (RiskMetrics.sigmoid(z - 1.96 * np.sqrt(p), scale),
                       RiskMetrics.sigmoid(z + 1.96 * np.sqrt(p), scale))
            for h, (z, p) in zip(STATE_SPACE_HORIZON, forecasts)
        }
        
        self.log_progress(f"    Current Risk: {current_risk:.4f}")
        self.log_progress(f"    Future Risks: {future_risks}")
        
        # Confidence
        confidence = RiskMetrics.compute_confidence(p_last)
        self.log_progress(f"    Confidence: {confidence:.2f}%")
        
        # Forecast variances
        forecast_variances = {f't+{h}': float(forecasts[i][1])
                             for i, h in enumerate(STATE_SPACE_HORIZON)}
        
        # Compile result
        result = {
            'coin': coin,
            'current_risk': current_risk,
            'risk_category': RiskRanker.categorize_risk(current_risk),
            'future_risks': {f't+{h}': future_risks[i] for i, h in enumerate(STATE_SPACE_HORIZON)},
            'risk_intervals': risk_intervals,
            'variance': float(p_last),
            'confidence': confidence,
            'forecast_variances': forecast_variances,
            'model_params': {
                'phi': phi,
                'beta': beta,
                'q': q,
                'r': r,
            },
            'hidden_state': float(z_next),
            'previous_state': float(z_last),
            'shock_applied': float(shock),
            'state_change': float(z_next - z_last),
        }
        
        self.log_progress(f"    === {coin} prediction complete ===")
        return result

    def _empty_results(self) -> Dict:
        """Return empty results structure"""
        return {
            'timestamp': datetime.now().isoformat(),
            'articles_analyzed': 0,
            'coins_predicted': 0,
            'affected_coins': [],
            'results': [],
            'highest_risk_coins': [],
            'safest_coins': [],
            'validation_metrics': {},
            'progress_log': self.progress_log,
            'error': 'Prediction failed to complete',
        }


def create_predictor() -> CRISDSSMPredictor:
    """Factory function"""
    return CRISDSSMPredictor()
