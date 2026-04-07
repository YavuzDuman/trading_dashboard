"""
Data layer: Candle dataclass for OHLC candle representation.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Candle:
    """Represents a single OHLC candlestick with timestamp."""
    
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    
    def __post_init__(self):
        """Validate OHLC relationships."""
        if self.high < max(self.open, self.close):
            self.high = max(self.open, self.close)
        if self.low > min(self.open, self.close):
            self.low = min(self.open, self.close)
    
    @property
    def body_size(self) -> float:
        """Returns the absolute size of the candle body."""
        return abs(self.close - self.open)
    
    @property
    def is_bullish(self) -> bool:
        """Returns True if the candle is bullish (close > open)."""
        return self.close >= self.open
    
    def to_dict(self) -> dict:
        """Convert candle to dictionary for serialization."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
        }
