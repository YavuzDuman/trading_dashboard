"""
Simulation layer: Market simulator using Geometric Brownian Motion (GBM).

GBM formula: S(t+dt) = S(t) * exp((μ - σ²/2) * dt + σ * sqrt(dt) * Z)
Where Z is a standard normal random variable.
"""

import random
import math
from datetime import datetime, timedelta
from typing import List, Optional, Callable

from PyQt6.QtCore import QThread, pyqtSignal

from data.candle import Candle


class MarketSimulator(QThread):
    """
    Simulates market prices using Geometric Brownian Motion.
    Runs in a separate thread to keep UI responsive.
    Emits new candle signals every second.
    """
    
    # Signal emitted when a new candle is generated
    candle_generated = pyqtSignal(Candle)
    
    # Signal emitted when simulation status changes
    status_changed = pyqtSignal(str)
    
    def __init__(
        self,
        initial_price: float = 100.0,
        drift: float = 0.0001,        # μ: expected return per second
        volatility: float = 0.002,    # σ: volatility per second
        candle_interval_seconds: int = 1,
        parent=None
    ):
        super().__init__(parent)
        
        self.initial_price = initial_price
        self.current_price = initial_price
        self.drift = drift
        self.volatility = volatility
        self.candle_interval = candle_interval_seconds
        
        self.running = False
        self._last_candle: Optional[Candle] = None
        
        # Callbacks for additional processing (optional)
        self.on_candle: Optional[Callable[[Candle], None]] = None
    
    def run(self):
        """Main simulation loop - runs in separate thread."""
        self.running = True
        self.status_changed.emit("Market simulation started")
        
        while self.running:
            candle = self._generate_candle()
            self._last_candle = candle
            
            # Emit signal for UI update
            self.candle_generated.emit(candle)
            
            # Optional callback
            if self.on_candle:
                self.on_candle(candle)
            
            # Sleep for candle interval (in milliseconds)
            self.msleep(self.candle_interval * 1000)
        
        self.status_changed.emit("Market simulation stopped")
    
    def stop(self):
        """Stop the simulation."""
        self.running = False
        self.wait()  # Wait for thread to finish
    
    def reset(self, new_price: Optional[float] = None):
        """Reset the simulator to initial state."""
        if new_price is not None:
            self.initial_price = new_price
        self.current_price = self.initial_price
        self._last_candle = None
    
    def _generate_candle(self) -> Candle:
        """
        Generate a single OHLC candle using GBM simulation.
        
        We simulate multiple micro-steps within the candle interval
        to get realistic high/low values.
        """
        num_steps = 10  # Micro-steps within one candle interval
        dt = self.candle_interval / num_steps
        
        prices = [self.current_price]
        
        for _ in range(num_steps):
            # GBM step: S(t+dt) = S(t) * exp((μ - σ²/2)*dt + σ*sqrt(dt)*Z)
            z = random.gauss(0, 1)
            next_price = prices[-1] * math.exp(
                (self.drift - 0.5 * self.volatility ** 2) * dt +
                self.volatility * math.sqrt(dt) * z
            )
            prices.append(next_price)
        
        # Calculate OHLC from simulated prices
        open_price = prices[0]
        close_price = prices[-1]
        high_price = max(prices)
        low_price = min(prices)
        
        # Update current price for next candle
        self.current_price = close_price
        
        return Candle(
            timestamp=datetime.now(),
            open=round(open_price, 2),
            high=round(high_price, 2),
            low=round(low_price, 2),
            close=round(close_price, 2)
        )
    
    @property
    def last_candle(self) -> Optional[Candle]:
        """Get the last generated candle."""
        return self._last_candle
    
    @property
    def is_running(self) -> bool:
        """Check if simulation is running."""
        return self.running
