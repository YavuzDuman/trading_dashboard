"""
Modular TradingAction class for Hold, Buy, Sell actions.

This class defines discrete actions for a trading strategy.
It can be extended for more complex action spaces (e.g., position sizing).
"""


class TradingAction:
    """
    Modular action space for trading decisions.
    
    Discrete actions:
        HOLD = 0  → Do nothing, hold current position
        BUY  = 1  → Open or add to long position
        SELL = 2  → Close or reduce position
    """
    
    # Action constants
    HOLD: int = 0
    BUY: int = 1
    SELL: int = 2
    
    # Human-readable names
    NAMES: dict = {
        0: "HOLD",
        1: "BUY",
        2: "SELL",
    }
    
    # Total number of discrete actions
    NUM_ACTIONS: int = 3
    
    @classmethod
    def to_name(cls, action: int) -> str:
        """Convert action integer to human-readable name."""
        return cls.NAMES.get(action, "UNKNOWN")
    
    @classmethod
    def is_valid(cls, action: int) -> bool:
        """Check if action is within valid range."""
        return cls.HOLD <= action <= cls.SELL
    
    @classmethod
    def all_actions(cls) -> list:
        """Return all valid action integers."""
        return [cls.HOLD, cls.BUY, cls.SELL]
    
    def __repr__(self) -> str:
        return f"TradingAction(HOLD={self.HOLD}, BUY={self.BUY}, SELL={self.SELL})"
