"""
Dynamic State Space Model (DSSM) for Cryptocurrency Risk Estimation

Model Specification (Section 3.6):
    State Equation:    Z_t = φ*Z_{t-1} + β*I_{t-1} + η_t    (η_t ~ N(0, Q))
    Observation:       Y_t = μ + Z_t + ε_t                  (ε_t ~ N(0, R))

Where:
    Y_t = Observed log range-based volatility at day t
    Z_t = Deviation of latent log volatility from its long-run mean μ
    I_t = Sentiment shock of day t (known at the end of day t)
    φ = Persistence of risk (state transition coefficient)
    β = Impact of sentiment on risk (shock loading)
    Q = State noise variance
    R = Observation noise variance

The shock of day t enters the state of day t+1, so a forecast never uses
news published after its origin. The observation loading H is fixed at 1
for identification. Only filtered states are used.
"""

import numpy as np
import logging
from typing import Dict, Tuple, List
from statsmodels.tsa.statespace.mlemodel import MLEModel

logger = logging.getLogger(__name__)


class DSSMStateSpaceModel(MLEModel):
    """
    Dynamic State Space Model for risk estimation

    Equation:
        Z_t = φ*Z_{t-1} + β*I_{t-1} + η_t
        Y_t = μ + Z_t + ε_t

    This is a univariate state space model where the hidden state Z_t
    represents the true risk, which is driven by lagged sentiment shocks
    and follows an AR(1) process.
    """

    def __init__(self, endog: np.ndarray, exog_shocks: np.ndarray, use_shocks: bool = True):
        """
        Initialize the state space model

        Args:
            endog: Observed log volatility series (missing values allowed)
            exog_shocks: Standardized sentiment shock series
            use_shocks: If False, β is fixed at zero
        """
        self.use_shocks = use_shocks
        super().__init__(
            endog,
            k_states=1,        # Single hidden state (risk)
            k_posdef=1,        # Single stochastic shock
        )

        # Store shocks as exogenous variable
        self.exog_shocks = np.asarray(exog_shocks, dtype=float).reshape(1, -1)
        self['selection', 0, 0] = 1.0
        self['design', 0, 0] = 1.0  # H = 1

    @property
    def param_names(self) -> List[str]:
        return ['mu', 'phi', 'Q', 'R'] + (['beta'] if self.use_shocks else [])

    def update(self, params: np.ndarray, **kwargs):
        """Update state space matrices with parameters"""
        params = super().update(params, **kwargs)
        mu, phi, q, r = params[:4]
        beta = params[4] if self.use_shocks else 0.0

        self['obs_intercept'] = np.array([mu])
        self['transition', 0, 0] = phi
        self['state_cov', 0, 0] = q
        self['obs_cov', 0, 0] = r

        # In statsmodels the state intercept of day t enters the state of day t+1
        self['state_intercept'] = beta * self.exog_shocks

        # Stationary distribution of the state without shocks
        self.ssm.initialize_known(np.zeros(1), np.array([[q / (1 - phi ** 2)]]))

    @property
    def start_params(self) -> np.ndarray:
        """Reasonable starting parameters"""
        return self.start_params_for(0.9)

    def start_params_for(self, phi: float) -> np.ndarray:
        """Starting parameters for a given persistence"""
        y = self.endog[:, 0]
        var = np.nanvar(y)
        start = [np.nanmean(y), phi, 0.5 * var * (1 - phi ** 2), 0.5 * var]
        return np.array(start + ([0.0] if self.use_shocks else []), dtype=float)

    def transform_params(self, unconstrained: np.ndarray) -> np.ndarray:
        """Map optimizer values to |φ| < 1, Q > 0 and R > 0"""
        params = np.array(unconstrained, ndmin=1)
        params[1] = np.tanh(params[1])
        params[2:4] = np.exp(params[2:4])
        return params

    def untransform_params(self, constrained: np.ndarray) -> np.ndarray:
        """Inverse of transform_params"""
        params = np.array(constrained, ndmin=1)
        params[1] = np.arctanh(params[1])
        params[2:4] = np.log(params[2:4])
        return params


def standardize_shocks(shock_series: np.ndarray, end: int) -> np.ndarray:
    """
    Center and scale shocks with the mean and standard deviation up to day `end`
    (inclusive). Missing shocks (before the first article) become zero.
    """
    shocks = np.asarray(shock_series, dtype=float)
    known = shocks[:end + 1][~np.isnan(shocks[:end + 1])]
    if len(known) == 0 or np.std(known) == 0:
        return np.zeros(len(shocks))
    return np.nan_to_num((shocks - np.mean(known)) / np.std(known))


def estimate_state_space(
    volatility_series: np.ndarray,
    shock_series: np.ndarray,
    maxiter: int = 200,
    use_shocks: bool = True
) -> Dict[str, float]:
    """
    Estimate the state space model parameters using maximum likelihood

    Args:
        volatility_series: Observed log volatility (dependent variable)
        shock_series: Standardized sentiment shocks (exogenous variable)
        maxiter: Maximum iterations for optimization
        use_shocks: If False, β is fixed at zero

    Returns:
        Dictionary with mu, phi, beta, q, r and the log likelihood

    Raises:
        ValueError or RuntimeError if the model cannot be estimated. There is no
        fallback to default parameters.
    """
    y = np.asarray(volatility_series, dtype=float)
    shocks = np.asarray(shock_series, dtype=float)

    if len(y) != len(shocks):
        raise ValueError("Volatility and shock series must have same length")

    if np.sum(~np.isnan(y)) < 60:
        raise ValueError("Need at least 60 observations for estimation")

    # β is not identified if the shock never varies
    use_shocks = use_shocks and np.std(shocks) > 0
    model = DSSMStateSpaceModel(y, shocks, use_shocks=use_shocks)

    best = None
    for phi_start in (0.6, 0.9, 0.98):
        results = model.fit(start_params=model.start_params_for(phi_start),
                            method='lbfgs', maxiter=maxiter, disp=False, cov_type='none')
        if np.isfinite(results.llf) and (best is None or results.llf > best.llf):
            best = results
    if best is None:
        raise RuntimeError("Maximum likelihood estimation did not converge")

    mu, phi, q, r = (float(v) for v in best.params[:4])
    beta = float(best.params[4]) if use_shocks else 0.0
    logger.info(f"DSSM fitted: μ={mu:.4f}, φ={phi:.4f}, β={beta:.4f}, Q={q:.6f}, R={r:.6f}")
    return {'mu': mu, 'phi': phi, 'beta': beta, 'q': q, 'r': r, 'llf': float(best.llf)}


def kalman_filter(
    volatility_series: np.ndarray,
    shock_series: np.ndarray,
    params: Dict[str, float]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filtered states Z_{t|t} and variances P_{t|t} (Eqs. 17-21)
    Each value uses data up to day t only
    """
    y = np.asarray(volatility_series, dtype=float)
    shocks = np.asarray(shock_series, dtype=float)
    phi, q, r = params['phi'], params['q'], params['r']

    states, variances = np.empty(len(y)), np.empty(len(y))
    z, p = 0.0, q / (1 - phi ** 2)
    for t in range(len(y)):
        if t > 0:
            z = phi * z + params['beta'] * shocks[t - 1]
            p = phi * p * phi + q
        if not np.isnan(y[t]):
            gain = p / (p + r)
            z = z + gain * (y[t] - params['mu'] - z)
            p = (1 - gain) * p
        states[t], variances[t] = z, p
    return states, variances


def kalman_forecast(
    z_last: float,
    p_last: float,
    phi: float,
    beta: float,
    q: float,
    horizons: List[int],
    shock: float = 0.0,
    shock_variance: float = 1.0
) -> List[Tuple[float, float]]:
    """
    Forecast hidden state using Kalman filter (Eq. 24)

    Args:
        z_last: Last filtered state estimate
        p_last: Last filtered state variance
        phi: State transition coefficient
        beta: Shock loading
        q: State noise variance
        horizons: Forecast horizons in days, e.g. [1, 3, 7]
        shock: Standardized shock of the forecast origin (known)
        shock_variance: Variance of future shocks, which are unknown and
            replaced by their mean of zero

    Returns:
        List of (state_forecast, state_variance) tuples, one per horizon.
        The variance of the observable target is state_variance + R (Eq. 25).
    """
    path = {}
    z = float(z_last)
    p = float(p_last)

    for step in range(1, max(horizons) + 1):
        z = phi * z + (beta * shock if step == 1 else 0.0)
        p = phi * p * phi + q + (beta ** 2 * shock_variance if step > 1 else 0.0)
        path[step] = (float(z), float(p))

    return [path[h] for h in horizons]


def out_of_sample_forecasts(
    volatility_series: np.ndarray,
    shock_series: np.ndarray,
    split: int,
    horizons: List[int],
    use_shocks: bool = True
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Chronological out-of-sample forecasts of the observable target

    Scaling and parameters use data up to day `split` (the first forecast
    origin) only. Later days are filtered with these fixed parameters.

    Returns:
        For each horizon: realized values, forecasts and forecast variances
    """
    y = np.asarray(volatility_series, dtype=float)
    shocks = standardize_shocks(shock_series, split)
    params = estimate_state_space(y[:split + 1], shocks[:split + 1], use_shocks=use_shocks)
    states, variances = kalman_filter(y, shocks, params)

    out = {h: {'y_true': [], 'y_pred': [], 'variance': []} for h in horizons}
    for origin in range(split, len(y) - 1):
        forecasts = kalman_forecast(states[origin], variances[origin], params['phi'],
                                    params['beta'], params['q'], horizons, shocks[origin])
        for h, (z, p) in zip(horizons, forecasts):
            if origin + h < len(y) and not np.isnan(y[origin + h]):
                out[h]['y_true'].append(y[origin + h])
                out[h]['y_pred'].append(params['mu'] + z)
                out[h]['variance'].append(p + params['r'])
    return {h: {k: np.array(v) for k, v in d.items()} for h, d in out.items()}
