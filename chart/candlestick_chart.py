"""
Chart layer: PyQtGraph-based candlestick chart widget.
"""

from typing import List, Optional

import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget, QVBoxLayout
from PyQt6.QtGui import QColor

from data.candle import Candle


class CandlestickChart(QWidget):
    """
    A real-time candlestick chart using PyQtGraph.
    Supports adding candles dynamically and auto-scrolling.
    """

    def __init__(
        self,
        max_candles: int = 200,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)

        self.max_candles = max_candles
        self.candles: List[Candle] = []

        self._setup_ui()
        self._setup_chart()

    def _setup_ui(self):
        """Setup the widget UI with the main chart."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("#1e1e1e")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        layout.addWidget(self.plot_widget)

    def _setup_chart(self):
        """Configure chart appearance."""
        plot = self.plot_widget.getPlotItem()
        plot.setTitle("GBM Market Simulator", color="#cccccc")
        plot.setLabel("left", "Price", units="USD", color="#cccccc")
        plot.setLabel("bottom", "Candle", color="#cccccc")

        axis_pen = pg.mkPen(color="#666666")
        plot.getAxis("left").setPen(axis_pen)
        plot.getAxis("bottom").setPen(axis_pen)
        plot.getAxis("left").setTextPen("#aaaaaa")
        plot.getAxis("bottom").setTextPen("#aaaaaa")

        plot.enableAutoRange(axis='y', enable=True)
        plot.setAutoVisible(y=True)

        self._wick_items: List = []
        self._body_items: List = []

    def add_candle(self, candle: Candle):
        """Add a new candle to the chart."""
        self.candles.append(candle)

        if len(self.candles) > self.max_candles:
            removed = len(self.candles) - self.max_candles
            self.candles = self.candles[removed:]
            self._remove_old_items(removed)

        idx = len(self.candles) - 1
        self._draw_candle(idx, candle)
        self._auto_scroll()

    def _draw_candle(self, index: int, candle: Candle):
        """Draw a single candle at given index."""
        x = index

        wick_pen = pg.mkPen(color="#aaaaaa", width=1)
        wick = self.plot_widget.plot(
            [x, x],
            [candle.low, candle.high],
            pen=wick_pen
        )
        self._wick_items.append(wick)

        if candle.is_bullish:
            body_color = "#00ff88"
            body_brush = pg.mkBrush(color=QColor("#00ff88"))
        else:
            body_color = "#ff4444"
            body_brush = pg.mkBrush(color=QColor("#ff4444"))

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

    def _auto_scroll(self):
        """Auto-scroll the view to show latest candles."""
        if not self.candles:
            return

        plot = self.plot_widget.getPlotItem()

        visible = min(len(self.candles), 60)
        start = max(0, len(self.candles) - visible)
        end = len(self.candles)

        plot.setXRange(start - 1, end + 1, padding=0.02)

        visible_candles = self.candles[start:end]
        if visible_candles:
            min_low = min(c.low for c in visible_candles)
            max_high = max(c.high for c in visible_candles)
            padding = (max_high - min_low) * 0.1
            plot.setYRange(min_low - padding, max_high + padding, padding=0)

    def clear(self):
        """Clear all candles from the chart."""
        self.candles.clear()

        for wick in self._wick_items:
            self.plot_widget.removeItem(wick)
        for body in self._body_items:
            self.plot_widget.removeItem(body)

        self._wick_items.clear()
        self._body_items.clear()

        self.plot_widget.setXRange(0, 10)
        self.plot_widget.setYRange(0, 100)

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
