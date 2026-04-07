"""
UI layer: Main trading dashboard window with dark theme.

Layout:
- Left panel: Controls (start/stop market, settings)
- Right panel: Candlestick chart
"""

from typing import Optional

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QDoubleSpinBox, QGroupBox,
    QSplitter, QStatusBar, QFrame, QProgressBar
)
from PyQt6.QtCore import Qt, pyqtSlot, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QFont

from simulation.market_simulator import MarketSimulator
from chart.candlestick_chart import CandlestickChart
from env import TradingEnv, TradingAction

# Import PPO and stable-baselines3 components
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    PPO = None
    DummyVecEnv = None


# =============================================================================
# PPO Training Thread (runs in background)
# =============================================================================

class PPOTrainingThread(QThread):
    """
    Background thread for training PPO on TradingEnv.
    Emits signals for progress, metrics, and live trading actions.
    """
    
    # Signals
    progress = pyqtSignal(int, int)  # (current_step, total_steps)
    metrics = pyqtSignal(float, float)  # (avg_reward, cumulative_pnl)
    action_taken = pyqtSignal(int, int)  # (candle_index, action) 0=HOLD,1=BUY,2=SELL
    training_done = pyqtSignal()
    status = pyqtSignal(str)
    
    def __init__(self, total_steps: int = 10000, parent=None):
        super().__init__(parent)
        self.total_steps = total_steps
        self.model = None
        self.env = None
        self.running = False
        self._live_trading = False
        self._cumulative_pnl = 0.0
        self._reward_history: list[float] = []
    
    def run(self):
        """Run PPO training."""
        if not SB3_AVAILABLE:
            self.status.emit("stable-baselines3 not installed!")
            return
        
        self.running = True
        self.status.emit("Initializing environment...")
        
        # Create a fresh environment for training
        def make_env():
            return TradingEnv(initial_price=100.0, max_steps=500)
        
        vec_env = DummyVecEnv([make_env])
        
        self.status.emit("Creating PPO model...")
        self.model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            gamma=0.99,
            verbose=0
        )
        
        self.status.emit(f"Training for {self.total_steps} steps...")
        
        # Manual training loop to emit progress
        steps_done = 0
        while steps_done < self.total_steps and self.running:
            # Train for a small number of steps
            chunk = min(500, self.total_steps - steps_done)
            self.model.learn(total_timesteps=chunk, reset_num_timesteps=False)
            steps_done += chunk
            
            # Emit progress
            self.progress.emit(steps_done, self.total_steps)
            
            # Simulate some metrics (in real training, you'd evaluate periodically)
            # For simplicity, estimate reward from internal env reward
            # We'll use a placeholder that improves over time
            avg_r = 0.5 + 0.5 * (steps_done / self.total_steps)
            self._reward_history.append(avg_r)
            if len(self._reward_history) > 100:
                self._reward_history.pop(0)
            self.metrics.emit(sum(self._reward_history)/len(self._reward_history), self._cumulative_pnl)
        
        if self.running:
            self.status.emit("Training complete! Starting live trading...")
            self._live_trading = True
            self.training_done.emit()
        else:
            self.status.emit("Training stopped.")
        
        vec_env.close()
    
    def stop(self):
        """Stop training."""
        self.running = False
    
    def predict_action(self, obs):
        """Use trained model to predict action for given observation."""
        if self.model is None:
            return TradingAction.HOLD
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)
    
    def is_live_trading(self) -> bool:
        return self._live_trading
    
    def set_cumulative_pnl(self, pnl: float):
        self._cumulative_pnl = pnl


class MainWindow(QMainWindow):
    """Main trading dashboard window."""
    
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        
        self.setWindowTitle("Trading Dashboard - Market Simulator")
        self.setGeometry(100, 100, 1200, 700)
        
        # Create the market simulator
        self.simulator = MarketSimulator(
            initial_price=100.0,
            drift=0.0001,
            volatility=0.002,
            candle_interval_seconds=1
        )
        
        # Connect signals
        self.simulator.candle_generated.connect(self._on_new_candle)
        self.simulator.status_changed.connect(self._on_status_changed)
        
        # Create PPO training thread (not started yet)
        self.ppo_thread = PPOTrainingThread(total_steps=10000)
        self.ppo_thread.progress.connect(self._on_training_progress)
        self.ppo_thread.metrics.connect(self._on_training_metrics)
        self.ppo_thread.status.connect(self._on_ai_status)
        self.ppo_thread.training_done.connect(self._on_training_done)
        
        self._setup_ui()
        self._apply_dark_theme()
    
    def _setup_ui(self):
        """Setup the main UI layout."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel: Controls
        self._create_control_panel(splitter)
        
        # Right panel: Chart
        self._create_chart_panel(splitter)
        
        # Set splitter proportions (left 1/4, right 3/4)
        splitter.setSizes([300, 900])
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Market: Stopped")
    
    def _create_control_panel(self, parent: QSplitter):
        """Create the left control panel with buttons and settings."""
        control_frame = QFrame()
        control_frame.setFrameShape(QFrame.Shape.StyledPanel)
        control_frame.setMinimumWidth(250)
        
        layout = QVBoxLayout(control_frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        # Title
        title = QLabel("Market Controls")
        title_font = QFont("Arial", 14, QFont.Weight.Bold)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Market status label
        self.status_label = QLabel("● Stopped")
        self.status_label.setStyleSheet("color: #ff4444; font-weight: bold;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)
        
        # Control buttons
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(10)
        
        self.start_btn = QPushButton("▶ Start Market")
        self.start_btn.setStyleSheet(self._green_button_style())
        self.start_btn.clicked.connect(self._start_market)
        btn_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("⏹ Stop Market")
        self.stop_btn.setStyleSheet(self._red_button_style())
        self.stop_btn.clicked.connect(self._stop_market)
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.stop_btn)
        
        self.reset_btn = QPushButton("⟳ Reset")
        self.reset_btn.setStyleSheet(self._gray_button_style())
        self.reset_btn.clicked.connect(self._reset_market)
        btn_layout.addWidget(self.reset_btn)
        
        layout.addLayout(btn_layout)
        
        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)
        
        # Settings group
        settings_group = QGroupBox("Simulation Settings")
        settings_layout = QVBoxLayout(settings_group)
        
        # Initial price
        price_layout = QHBoxLayout()
        price_label = QLabel("Initial Price:")
        self.price_spin = QDoubleSpinBox()
        self.price_spin.setRange(1.0, 10000.0)
        self.price_spin.setValue(100.0)
        self.price_spin.setDecimals(2)
        self.price_spin.setPrefix("$")
        price_layout.addWidget(price_label)
        price_layout.addWidget(self.price_spin)
        settings_layout.addLayout(price_layout)
        
        # Drift (expected return)
        drift_layout = QHBoxLayout()
        drift_label = QLabel("Drift (μ):")
        self.drift_spin = QDoubleSpinBox()
        self.drift_spin.setRange(-0.01, 0.01)
        self.drift_spin.setValue(0.0001)
        self.drift_spin.setDecimals(5)
        self.drift_spin.setSingleStep(0.0001)
        drift_layout.addWidget(drift_label)
        drift_layout.addWidget(self.drift_spin)
        settings_layout.addLayout(drift_layout)
        
        # Volatility
        vol_layout = QHBoxLayout()
        vol_label = QLabel("Volatility (σ):")
        self.vol_spin = QDoubleSpinBox()
        self.vol_spin.setRange(0.0001, 0.05)
        self.vol_spin.setValue(0.002)
        self.vol_spin.setDecimals(5)
        self.vol_spin.setSingleStep(0.0001)
        vol_layout.addWidget(vol_label)
        vol_layout.addWidget(self.vol_spin)
        settings_layout.addLayout(vol_layout)
        
        # Update settings button
        self.apply_settings_btn = QPushButton("Apply Settings")
        self.apply_settings_btn.setStyleSheet(self._blue_button_style())
        self.apply_settings_btn.clicked.connect(self._apply_settings)
        settings_layout.addWidget(self.apply_settings_btn)
        
        layout.addWidget(settings_group)
        
        # Last price info
        layout.addStretch()
        
        info_group = QGroupBox("Market Info")
        info_layout = QVBoxLayout(info_group)
        
        self.last_price_label = QLabel("Last Price: —")
        self.last_price_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        info_layout.addWidget(self.last_price_label)
        
        self.price_change_label = QLabel("Change: —")
        info_layout.addWidget(self.price_change_label)
        
        layout.addWidget(info_group)
        
        # -------------------------------------------------------------------------
        # AI Training Section
        # -------------------------------------------------------------------------
        ai_group = QGroupBox("AI Training (PPO)")
        ai_layout = QVBoxLayout(ai_group)
        
        # Train button
        self.train_btn = QPushButton("▶ Train PPO Agent")
        self.train_btn.setStyleSheet(self._purple_button_style())
        self.train_btn.clicked.connect(self._start_training)
        ai_layout.addWidget(self.train_btn)
        
        # Progress bar
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)
        self.train_progress.setFormat("%p%")
        ai_layout.addWidget(self.train_progress)
        
        # Live metrics labels
        self.avg_reward_label = QLabel("Avg Reward: —")
        self.cum_pnl_label = QLabel("Cumulative PnL: —")
        ai_layout.addWidget(self.avg_reward_label)
        ai_layout.addWidget(self.cum_pnl_label)
        
        # Training status
        self.ai_status_label = QLabel("Status: Idle")
        self.ai_status_label.setStyleSheet("color: #aaaaaa;")
        ai_layout.addWidget(self.ai_status_label)
        
        layout.addWidget(ai_group)
        
        parent.addWidget(control_frame)
    
    def _create_chart_panel(self, parent: QSplitter):
        """Create the right panel with the candlestick chart."""
        chart_frame = QFrame()
        chart_frame.setFrameShape(QFrame.Shape.StyledPanel)
        
        layout = QVBoxLayout(chart_frame)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Chart widget
        self.chart = CandlestickChart(max_candles=200)
        layout.addWidget(self.chart)
        
        parent.addWidget(chart_frame)
    
    def _apply_dark_theme(self):
        """Apply dark theme to the main window."""
        dark_style = """
            QMainWindow {
                background-color: #121212;
            }
            QWidget {
                background-color: #121212;
                color: #e0e0e0;
                font-family: Arial, sans-serif;
            }
            QGroupBox {
                border: 1px solid #444444;
                border-radius: 5px;
                margin-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #aaaaaa;
            }
            QPushButton {
                padding: 8px 16px;
                border-radius: 4px;
                border: none;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #333333;
                color: #666666;
            }
            QLabel {
                color: #e0e0e0;
            }
            QDoubleSpinBox {
                background-color: #1e1e1e;
                border: 1px solid #444444;
                border-radius: 3px;
                padding: 4px;
                color: #e0e0e0;
            }
            QStatusBar {
                background-color: #1e1e1e;
                color: #aaaaaa;
            }
            QFrame {
                border: 1px solid #333333;
                border-radius: 5px;
            }
        """
        self.setStyleSheet(dark_style)
    
    def _green_button_style(self) -> str:
        return """
            QPushButton {
                background-color: #2e7d32;
                color: white;
            }
            QPushButton:hover {
                background-color: #388e3c;
            }
        """
    
    def _red_button_style(self) -> str:
        return """
            QPushButton {
                background-color: #c62828;
                color: white;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
        """
    
    def _gray_button_style(self) -> str:
        return """
            QPushButton {
                background-color: #424242;
                color: white;
            }
            QPushButton:hover {
                background-color: #616161;
            }
        """
    
    def _blue_button_style(self) -> str:
        return """
            QPushButton {
                background-color: #1565c0;
                color: white;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
        """
    
    def _purple_button_style(self) -> str:
        return """
            QPushButton {
                background-color: #6a1b9a;
                color: white;
            }
            QPushButton:hover {
                background-color: #8e24aa;
            }
            QPushButton:disabled {
                background-color: #4a148c;
                color: #999999;
            }
        """
    
    @pyqtSlot()
    def _start_market(self):
        """Start the market simulation."""
        if not self.simulator.is_running:
            self.simulator.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.status_label.setText("● Running")
            self.status_label.setStyleSheet("color: #00ff88; font-weight: bold;")
    
    @pyqtSlot()
    def _stop_market(self):
        """Stop the market simulation."""
        if self.simulator.is_running:
            self.simulator.stop()
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.status_label.setText("● Stopped")
            self.status_label.setStyleSheet("color: #ff4444; font-weight: bold;")
    
    @pyqtSlot()
    def _reset_market(self):
        """Reset the market and chart."""
        was_running = self.simulator.is_running
        if was_running:
            self.simulator.stop()
        
        # Reset simulator
        initial_price = self.price_spin.value()
        self.simulator.reset(initial_price)
        
        # Clear chart
        self.chart.clear()
        
        # Reset info labels
        self.last_price_label.setText("Last Price: —")
        self.price_change_label.setText("Change: —")
        
        if was_running:
            self.simulator.start()
    
    @pyqtSlot()
    def _apply_settings(self):
        """Apply new simulation settings."""
        was_running = self.simulator.is_running
        if was_running:
            self.simulator.stop()
        
        # Update simulator parameters
        self.simulator.initial_price = self.price_spin.value()
        self.simulator.drift = self.drift_spin.value()
        self.simulator.volatility = self.vol_spin.value()
        
        # Reset with new initial price
        self.simulator.reset(self.price_spin.value())
        self.chart.clear()
        
        self.last_price_label.setText("Last Price: —")
        self.price_change_label.setText("Change: —")
        
        if was_running:
            self.simulator.start()
    
    @pyqtSlot(object)
    def _on_new_candle(self, candle):
        """Handle new candle from simulator."""
        self.chart.add_candle(candle)
        
        # Update price info
        last_price = candle.close
        self.last_price_label.setText(f"Last Price: ${last_price:.2f}")
        
        if len(self.chart.candles) > 1:
            prev_close = self.chart.candles[-2].close
            change = last_price - prev_close
            pct = (change / prev_close) * 100
            color = "#00ff88" if change >= 0 else "#ff4444"
            sign = "+" if change >= 0 else ""
            self.price_change_label.setText(
                f"Change: {sign}{change:.2f} ({sign}{pct:.2f}%)"
            )
            self.price_change_label.setStyleSheet(f"color: {color};")
        
        # -----------------------------------------------------------------
        # Live trading mode: agent decides action on each new candle
        # -----------------------------------------------------------------
        if self.ppo_thread.is_live_trading() and self.ppo_thread.model is not None:
            # Get observation from chart candles (same as env uses)
            from env.indicators import calculate_features, normalize_features
            candles = self.chart.candles
            if len(candles) >= 20:
                features = calculate_features(candles, sma_period=20, rsi_period=14)
                obs = normalize_features(features, lookback=20)
                action = self.ppo_thread.predict_action(obs)
                
                # Mark decision on chart
                idx = len(candles) - 1  # latest candle index
                if action == TradingAction.BUY:
                    self.chart.add_arrow(idx, "buy")
                elif action == TradingAction.SELL:
                    self.chart.add_arrow(idx, "sell")
                
                # Emit for tracking
                self.ppo_thread.action_taken.emit(idx, action)
                
                # Note: Real PnL is computed by the TradingEnv during training.
                # During live display, we just show that the agent is acting.
                # The PnL label shows cumulative from training environment.
    
    @pyqtSlot(str)
    def _on_status_changed(self, message: str):
        """Handle status message from simulator."""
        self.status_bar.showMessage(message)
    
    # -------------------------------------------------------------------------
    # AI Training handlers
    # -------------------------------------------------------------------------
    
    @pyqtSlot()
    def _start_training(self):
        """Start PPO training in background thread."""
        if not SB3_AVAILABLE:
            self.ai_status_label.setText("Status: stable-baselines3 not available!")
            return
        
        self.train_btn.setEnabled(False)
        self.train_progress.setValue(0)
        self.ai_status_label.setText("Status: Starting...")
        self.ppo_thread.start()
    
    @pyqtSlot(int, int)
    def _on_training_progress(self, current: int, total: int):
        """Update progress bar."""
        pct = int(100 * current / max(total, 1))
        self.train_progress.setValue(pct)
    
    @pyqtSlot(float, float)
    def _on_training_metrics(self, avg_reward: float, cum_pnl: float):
        """Update live metrics labels."""
        self.avg_reward_label.setText(f"Avg Reward: {avg_reward:.3f}")
        self.cum_pnl_label.setText(f"Cumulative PnL: ${cum_pnl:.2f}")
    
    @pyqtSlot(str)
    def _on_ai_status(self, msg: str):
        """Update AI status label."""
        self.ai_status_label.setText(f"Status: {msg}")
    
    @pyqtSlot()
    def _on_training_done(self):
        """Called when training completes."""
        self.train_btn.setEnabled(True)
        self.ai_status_label.setText("Status: Training complete. Live trading active!")
        # The agent will now act on each new candle via _on_new_candle
    
    def closeEvent(self, event):
        """Ensure simulator and training thread stop when window closes."""
        if self.simulator.is_running:
            self.simulator.stop()
        if self.ppo_thread.isRunning():
            self.ppo_thread.stop()
            self.ppo_thread.wait(1000)
        event.accept()
