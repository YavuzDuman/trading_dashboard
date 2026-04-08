"""
Chart layer: PyQtGraph-based candlestick chart widget with RSI and SMA indicators.
"""

from typing import List, Optional
from datetime import datetime

import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor

from data.candle import Candle


def SMA(prices: List[float], period: int) -> List[Optional[float]]:
    """Compute Simple Moving Average over a period."""
    if len(prices) < period:
        return [None] * len(prices)
    result: List[Optional[float]] = [None] * (period - 1)
    for i in range(period - 1, len(prices)):
        window = prices[i - period + 1 : i + 1]
        result.append(sum(window) / period)
    return result


def RSI(prices: List[float], period: int = 14) -> List[Optional[float]]:
    """Compute Relative Strength Index (RSI) values."""
    if len(prices) < period + 1:
        return [None] * len(prices)

    gains: List[float] = []
    losses: List[float] = []
    for i in range(1, len(prices)):
        change = prices[i] - prices[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    result: List[Optional[float]] = [None] * period
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    if avg_loss == 0.0:
        result.append(100.0)
    else:
        rs = avg_gain / avg_loss
        result.append(100.0 - (100.0 / (1.0 + rs)))

    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0.0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - (100.0 / (1.0 + rs)))

    return result


class CandlestickChart(QWidget):
    """
    A real-time candlestick chart using PyQtGraph.
    Supports adding candles dynamically, auto-scrolling,
    and overlaying SMA and RSI indicators.
    """
    
    def __init__(
        self,
        max_candles: int = 100,
        sma_period: int = 20,
        rsi_period: int = 14,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        
        self.max_candles = max_candles
        self.sma_period = sma_period
        self.rsi_period = rsi_period
        self.candles: List[Candle] = []
        
        self._setup_ui()
        self._setup_chart()
    
    def _setup_ui(self):
        """Setup the widget UI with main chart and RSI subplot."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # Main price chart
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#1e1e1e")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        layout.addWidget(self.plot_widget, stretch=3)
        
        # RSI subplot
        self.rsi_widget = pg.PlotWidget()
        self.rsi_widget.setBackground("#1e1e1e")
        self.rsi_widget.showGrid(x=True, y=True, alpha=0.3)
        self.rsi_widget.setFixedHeight(120)
        layout.addWidget(self.rsi_widget, stretch=1)
    
    def _setup_chart(self):
        """Configure chart appearance for price and indicators."""
        # --- Main price plot ---
        plot = self.plot_widget.getPlotItem()
        plot.setTitle("Market Price + SMA", color="#cccccc")
        plot.setLabel("left", "Price", units="USD", color="#cccccc")
        plot.setLabel("bottom", "Time", color="#cccccc")
        
        axis_pen = pg.mkPen(color="#666666")
        plot.getAxis("left").setPen(axis_pen)
        plot.getAxis("bottom").setPen(axis_pen)
        plot.getAxis("left").setTextPen("#aaaaaa")
        plot.getAxis("bottom").setTextPen("#aaaaaa")
        
        plot.enableAutoRange(axis='y', enable=True)
        plot.setAutoVisible(y=True)
        
        # Containers for candle graphics
        self._wick_items: List = []
        self._body_items: List = []
        self._sma_line: Optional[pg.PlotDataItem] = None
        self._arrow_items: List = []  # Buy/sell arrow markers
        
        # --- RSI plot ---
        rsi_plot = self.rsi_widget.getPlotItem()
        rsi_plot.setTitle("RSI", color="#cccccc")
        rsi_plot.setLabel("left", "RSI", color="#cccccc")
        rsi_plot.setLabel("bottom", "", color="#cccccc")
        
        rsi_plot.getAxis("left").setPen(axis_pen)
        rsi_plot.getAxis("bottom").setPen(axis_pen)
        rsi_plot.getAxis("left").setTextPen("#aaaaaa")
        rsi_plot.getAxis("bottom").setTextPen("#aaaaaa")
        
        # RSI horizontal reference lines (30, 50, 70)
        rsi_plot.addLine(y=30, pen=pg.mkPen("#444444", style=Qt.PenStyle.DashLine))
        rsi_plot.addLine(y=50, pen=pg.mkPen("#444444", style=Qt.PenStyle.DashLine))
        rsi_plot.addLine(y=70, pen=pg.mkPen("#444444", style=Qt.PenStyle.DashLine))
        
        rsi_plot.setYRange(0, 100)
        
        self._rsi_line: Optional[pg.PlotDataItem] = None
    
    def add_candle(self, candle: Candle):
        """Add a new candle and update indicators."""
        self.candles.append(candle)
        
        # Trim old candles
        if len(self.candles) > self.max_candles:
            removed = len(self.candles) - self.max_candles
            self.candles = self.candles[removed:]
            self._remove_old_items(removed)
        
        idx = len(self.candles) - 1
        self._draw_candle(idx, candle)
        
        # Update SMA and RSI
        self._update_indicators()
        
        self._auto_scroll()
    
    def _draw_candle(self, index: int, candle: Candle):
        """Draw a single candle at given index."""
        x = index
        
        # Wick (vertical line from low to high)
        wick_pen = pg.mkPen(color="#aaaaaa", width=1)
        wick = self.plot_widget.plot(
            [x, x],
            [candle.low, candle.high],
            pen=wick_pen
        )
        self._wick_items.append(wick)
        
        # Body color based on bullish/bearish
        if candle.is_bullish:
            body_color = "#00ff88"  # Green for up
            body_brush = pg.mkBrush(color=QColor("#00ff88"))
        else:
            body_color = "#ff4444"  # Red for down
            body_brush = pg.mkBrush(color=QColor("#ff4444"))
        
        # Body (rectangle from open to close)
        # Use BarGraphItem for filled rectangles
        body_width = 0.6
        body_height = candle.body_size
        body_bottom = min(candle.open, candle.close)
        
        bar = pg.BarGraphItem(
            x=[x],
            height=[body_height],
            width=body_width,
            y0=[body_bottom],
            brush=body_brush,
            pen=pg.mkPen(color=body_color, width=1)
        )
        self.plot_widget.addItem(bar)
        self._body_items.append(bar)
    
    def _remove_old_items(self, count: int):
        """Remove oldest candle graphics."""
        for _ in range(count):
            if self._wick_items:
                wick = self._wick_items.pop(0)
                self.plot_widget.removeItem(wick)
            if self._body_items:
                body = self._body_items.pop(0)
                self.plot_widget.removeItem(body)
    
    def _update_indicators(self):
        """Compute and draw SMA and RSI overlays."""
        if len(self.candles) < 2:
            return
        
        closes = [c.close for c in self.candles]
        x_vals = list(range(len(self.candles)))
        
        # --- SMA ---
        sma_values = SMA(closes, self.sma_period)
        # Filter out None values for plotting
        sma_x = [i for i, v in enumerate(sma_values) if v is not None]
        sma_y = [v for v in sma_values if v is not None]
        
        if sma_x:
            if self._sma_line is not None:
                self.plot_widget.removeItem(self._sma_line)
            sma_pen = pg.mkPen(color="#00aaff", width=2)
            self._sma_line = self.plot_widget.plot(sma_x, sma_y, pen=sma_pen)
        
        # --- RSI ---
        rsi_values = RSI(closes, self.rsi_period)
        rsi_x = [i for i, v in enumerate(rsi_values) if v is not None]
        rsi_y = [v for v in rsi_values if v is not None]
        
        if rsi_x:
            if self._rsi_line is not None:
                self.rsi_widget.removeItem(self._rsi_line)
            rsi_pen = pg.mkPen(color="#ffaa00", width=1.5)
            self._rsi_line = self.rsi_widget.plot(rsi_x, rsi_y, pen=rsi_pen)
    
    def _auto_scroll(self):
        """Auto-scroll the view to show latest candles."""
        if not self.candles:
            return
        
        plot = self.plot_widget.getPlotItem()
        
        # Show last N candles with some padding
        visible = min(len(self.candles), 30)
        start = max(0, len(self.candles) - visible)
        end = len(self.candles)
        
        plot.setXRange(start - 1, end + 1, padding=0.02)
        
        # Auto range Y to fit candles in view
        visible_candles = self.candles[start:end]
        if visible_candles:
            min_low = min(c.low for c in visible_candles)
            max_high = max(c.high for c in visible_candles)
            padding = (max_high - min_low) * 0.1
            plot.setYRange(min_low - padding, max_high + padding, padding=0)
        
        # RSI x-range follows main chart
        rsi_plot = self.rsi_widget.getPlotItem()
        rsi_plot.setXRange(start - 1, end + 1, padding=0.02)
    
    def clear(self):
        """Clear all candles, indicators, and arrows from the chart."""
        self.candles.clear()
        
        for wick in self._wick_items:
            self.plot_widget.removeItem(wick)
        for body in self._body_items:
            self.plot_widget.removeItem(body)
        
        if self._sma_line is not None:
            self.plot_widget.removeItem(self._sma_line)
            self._sma_line = None
        
        if self._rsi_line is not None:
            self.rsi_widget.removeItem(self._rsi_line)
            self._rsi_line = None
        
        self.clear_arrows()
        
        self._wick_items.clear()
        self._body_items.clear()
        
        self.plot_widget.setXRange(0, 10)
        self.plot_widget.setYRange(0, 100)
        self.rsi_widget.setXRange(0, 10)
    
    def get_last_price(self) -> Optional[float]:
        """Get the close price of the last candle."""
        if self.candles:
            return self.candles[-1].close
        return None
    
    def get_price_range(self) -> tuple:
        """Get the (min, max) price range of all candles."""
        if not self.candles:
            return (0, 100)
        lows = [c.low for c in self.candles]
        highs = [c.high for c in self.candles]
        return (min(lows), max(highs))
    
    def add_arrow(self, index: int, action: str):
        """
        Add a buy or sell arrow marker at the given candle index.
        
        Args:
            index: Candle index (x position)
            action: "buy" for green up arrow, "sell" for red down arrow
        """
        if index < 0 or index >= len(self.candles):
            return
        
        candle = self.candles[index]
        x = index
        
        if action == "buy":
            # Green up arrow above the high
            y = candle.high + (candle.high - candle.low) * 0.15
            color = QColor("#00ff88")
        else:
            # Red down arrow below the low
            y = candle.low - (candle.high - candle.low) * 0.15
            color = QColor("#ff4444")
        
        # Use simple circle symbol with clear color - universally supported
        arrow = pg.ScatterPlotItem(
            [x], [y],
            symbol='o',
            symbolSize=10,
            symbolBrush=pg.mkBrush(color),
            symbolPen=pg.mkPen(color, width=2)
        )
        self.plot_widget.addItem(arrow)
        self._arrow_items.append(arrow)
        
        # Trim old arrows if too many
        if len(self._arrow_items) > 100:
            old = self._arrow_items.pop(0)
            self.plot_widget.removeItem(old)
    
    def clear_arrows(self):
        """Remove all arrow markers from the chart."""
        for arrow in self._arrow_items:
            self.plot_widget.removeItem(arrow)
        self._arrow_items.clear()
