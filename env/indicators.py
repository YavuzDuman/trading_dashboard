"""
Technical Indicators Module

Provides RSI, SMA, and normalized feature calculation for RL agents.
All features are designed to be stationary and bounded where possible.
"""

from typing import List, Tuple, Optional
import numpy as np

from data.candle import Candle


# =============================================================================
# SMA (Simple Moving Average)
# =============================================================================

def SMA(prices: List[float], period: int) -> List[Optional[float]]:
    """
    Compute Simple Moving Average over given period.
    
    Args:
        prices: List of close prices (in chronological order).
        period: Lookback window size.
    
    Returns:
        List of SMA values (None for initial warmup).
    """
    if len(prices) < period:
        return [None] * len(prices)
    
    result = [None] * (period - 1)
    for i in range(period - 1, len(prices)):
        window = prices[i - period + 1 : i + 1]
        result.append(sum(window) / period)
    return result


# =============================================================================
# RSI (Relative Strength Index)
# =============================================================================

def RSI(prices: List[float], period: int = 14) -> List[Optional[float]]:
    """
    Compute Relative Strength Index (RSI).
    
    Formula:
        RS = Average Gain / Average Loss
        RSI = 100 - (100 / (1 + RS))
    
    Args:
        prices: List of close prices.
        period: Lookback period (default 14).
    
    Returns:
        List of RSI values in [0, 100] range (None for warmup).
    """
    if len(prices) < period + 1:
        return [None] * len(prices)
    
    gains = []
    losses = []
    
    for i in range(1, len(prices)):
        change = prices[i] - prices[i - 1]
        gains.append(max(change, 0))
        losses.append(max(-change, 0))
    
    result = [None] * (period)  # Warmup: first 'period' values are None
    
    # Initial average (simple mean for first period)
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    
    if avg_loss == 0:
        result.append(100.0)
    else:
        rs = avg_gain / avg_loss
        result.append(100.0 - (100.0 / (1.0 + rs)))
    
    # Wilder's smoothing for subsequent values
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        
        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - (100.0 / (1.0 + rs)))
    
    return result


# =============================================================================
# Feature Calculation (for RL state)
# =============================================================================

def calculate_features(
    candles: List[Candle],
    sma_period: int = 20,
    rsi_period: int = 14,
) -> dict:
    """
    Compute raw technical features from candle history.
    
    Returns a dictionary with:
        - 'close': list of close prices
        - 'sma': SMA values (raw)
        - 'rsi': RSI values (raw, 0-100)
        - 'returns': log returns (stationary)
    """
    closes = [c.close for c in candles]
    
    sma = SMA(closes, sma_period)
    rsi = RSI(closes, rsi_period)
    
    # Log returns (stationary, good for ML)
    log_returns = [0.0]
    for i in range(1, len(closes)):
        if closes[i - 1] > 0:
            log_returns.append(np.log(closes[i] / closes[i - 1]))
        else:
            log_returns.append(0.0)
    
    return {
        "close": closes,
        "sma": sma,
        "rsi": rsi,
        "returns": log_returns,
    }


def normalize_features(features: dict, lookback: int = 20) -> np.ndarray:
    """
    Normalize features into a bounded state vector for RL agent.
    
    Normalization strategy:
        - RSI: divide by 100 → [0, 1]
        - SMA ratio: price / SMA → typically [0.9, 1.1], clip to [0.5, 1.5]
        - Log returns: already ~[-0.05, 0.05], clip to [-0.1, 0.1], scale to [-1, 1]
    
    Returns:
        A 1D numpy array (flattened state vector) of shape (lookback * num_features,).
    """
    closes = features["close"]
    sma = features["sma"]
    rsi = features["rsi"]
    returns = features["returns"]
    
    n = len(closes)
    if n < lookback:
        # Pad with zeros if not enough history
        pad = lookback - n
        closes = [closes[0]] * pad + closes if closes else [0.0] * lookback
        sma = [None] * pad + sma if sma else [None] * lookback
        rsi = [None] * pad + rsi if rsi else [None] * lookback
        returns = [0.0] * pad + returns if returns else [0.0] * lookback
        n = lookback
    
    # Take last 'lookback' values
    closes = closes[-lookback:]
    sma = sma[-lookback:]
    rsi = rsi[-lookback:]
    returns = returns[-lookback:]
    
    normalized = []
    
    for i in range(lookback):
        c = closes[i]
        s = sma[i]
        r = rsi[i]
        ret = returns[i]
        
        # Normalized RSI: [0, 1]
        rsi_norm = (r / 100.0) if r is not None else 0.5
        
        # SMA ratio: price / SMA, clipped
        if s is not None and s != 0:
            sma_ratio = c / s
        else:
            sma_ratio = 1.0
        sma_ratio = np.clip(sma_ratio, 0.5, 1.5)
        sma_norm = (sma_ratio - 0.5) / 1.0  # map [0.5, 1.5] → [0, 1]
        
        # Log return: clip and scale
        ret_clipped = np.clip(ret, -0.1, 0.1)
        ret_norm = (ret_clipped + 0.1) / 0.2  # map [-0.1, 0.1] → [0, 1]
        
        normalized.extend([rsi_norm, sma_norm, ret_norm])
    
    return np.array(normalized, dtype=np.float32)
