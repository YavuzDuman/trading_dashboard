"""
Gymnasium Trading Environment

A gym-compatible environment for RL trading agents.
Generates synthetic market data using Geometric Brownian Motion,
computes RSI and SMA indicators, and provides normalized state vectors.
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from data.candle import Candle
from simulation.market_simulator import MarketSimulator
from .actions import TradingAction
from .indicators import calculate_features, normalize_features


class TradingEnv(gym.Env):
    """
    Gymnasium environment for trading on simulated market data.
    
    Observation:
        A normalized feature vector of shape (lookback * 3,) containing:
            - Normalized RSI (0-1)
            - Normalized SMA ratio (0-1)
            - Normalized log return (0-1)
        For each of the last `lookback` candles.
    
    Action Space:
        Discrete(3): HOLD=0, BUY=1, SELL=2 (via TradingAction)
    
    Reward:
        Simple PnL-based reward (can be extended for risk-adjusted metrics).
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 1}
    
    def __init__(
        self,
        initial_price: float = 100.0,
        drift: float = 0.0001,
        volatility: float = 0.002,
        lookback: int = 20,
        sma_period: int = 20,
        rsi_period: int = 14,
        max_steps: int = 500,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.initial_price = initial_price
        self.drift = drift
        self.volatility = volatility
        self.lookback = lookback
        self.sma_period = sma_period
        self.rsi_period = rsi_period
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Action space: Hold, Buy, Sell
        self.action_space = spaces.Discrete(TradingAction.NUM_ACTIONS)
        
        # Observation space: normalized features
        # Each candle contributes 3 features (RSI, SMA ratio, return)
        obs_dim = lookback * 3
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        
        # Internal state
        self.candles: list[Candle] = []
        self.current_step = 0
        self._simulator: Optional[MarketSimulator] = None
        
        # Portfolio state (simple long-only position for now)
        self.position: int = 0  # 0 = flat, 1 = long
        self.entry_price: float = 0.0
        self.portfolio_value: float = 1000.0  # Starting capital
        
        # For reward calculation
        self._prev_portfolio_value: float = 1000.0
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.candles = []
        self.current_step = 0
        self.position = 0
        self.entry_price = 0.0
        self.portfolio_value = 1000.0
        self._prev_portfolio_value = 1000.0
        
        # Generate initial candles to warm up indicators
        warmup = max(self.sma_period, self.rsi_period) + self.lookback
        self._simulator = MarketSimulator(
            initial_price=self.initial_price,
            drift=self.drift,
            volatility=self.volatility,
            candle_interval_seconds=1,
        )
        self._simulator.reset(self.initial_price)
        
        for _ in range(warmup):
            candle = self._simulator._generate_candle()
            self.candles.append(candle)
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one trading step."""
        assert self.action_space.contains(action), f"Invalid action: {action}"
        
        # Generate next candle
        candle = self._simulator._generate_candle()
        self.candles.append(candle)
        
        # Trim history to save memory
        max_history = self.lookback + self.sma_period + self.rsi_period + 10
        if len(self.candles) > max_history:
            self.candles = self.candles[-max_history:]
        
        self.current_step += 1
        
        # Apply action
        reward = self._apply_action(action, candle)
        
        # Compute observation
        obs = self._get_observation()
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _apply_action(self, action: int, candle: Candle) -> float:
        """
        Apply trading action and compute reward.
        
        Reward design:
            - Realized PnL when closing a position (SELL)
            - Unrealized PnL mark-to-market when holding position
            - Transaction cost penalty for each trade (prevents overtrading)
            - Small holding cost to encourage timely exits
        
        Returns:
            Reward (PnL-based with costs).
        """
        price = candle.close
        prev_value = self.portfolio_value
        
        transaction_cost = 0.001  # 0.1% per trade (encourages fewer trades)
        holding_cost = 0.0001     # tiny cost per step when in position
        
        reward = 0.0
        
        if action == TradingAction.BUY and self.position == 0:
            # Open long position
            self.position = 1
            self.entry_price = price
            # Transaction cost for entering
            reward -= transaction_cost * self.portfolio_value
        
        elif action == TradingAction.SELL and self.position == 1:
            # Close long position - realize PnL
            pnl_pct = (price - self.entry_price) / self.entry_price
            realized_pnl = self.portfolio_value * pnl_pct
            self.portfolio_value += realized_pnl
            self.position = 0
            self.entry_price = 0.0
            # Reward = realized profit minus transaction cost
            reward = realized_pnl - transaction_cost * self.portfolio_value
        
        # Holding cost if in position
        if self.position == 1:
            reward -= holding_cost * self.portfolio_value
        
        # Portfolio value if holding (for mark-to-market tracking)
        if self.position == 1:
            unrealized = (price - self.entry_price) / self.entry_price
            current_value = self.portfolio_value * (1 + unrealized)
        else:
            current_value = self.portfolio_value
        
        # Add unrealized mark-to-market to reward (scaled down)
        unrealized_change = current_value - prev_value
        reward += 0.1 * unrealized_change  # small weight to encourage good direction
        
        # Update stored portfolio value
        self.portfolio_value = current_value
        self._prev_portfolio_value = prev_value
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Compute normalized observation vector."""
        if len(self.candles) < self.lookback:
            # Not enough data yet — return zeros
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        
        features = calculate_features(
            self.candles,
            sma_period=self.sma_period,
            rsi_period=self.rsi_period,
        )
        obs = normalize_features(features, lookback=self.lookback)
        return obs
    
    def _get_info(self) -> Dict[str, Any]:
        """Return auxiliary info dictionary."""
        last_candle = self.candles[-1] if self.candles else None
        return {
            "step": self.current_step,
            "price": last_candle.close if last_candle else None,
            "position": self.position,
            "portfolio_value": self.portfolio_value,
        }
    
    def render(self):
        """Simple text render (optional)."""
        if self.render_mode == "human":
            last = self.candles[-1] if self.candles else None
            print(
                f"Step {self.current_step} | Price: {last.close if last else '?'} | "
                f"Pos: {self.position} | Value: ${self.portfolio_value:.2f}"
            )
    
    def close(self):
        """Cleanup."""
        self.candles = []
        self._simulator = None
