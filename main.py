"""
Trading Dashboard - Main Entry Point

A PyQt6-based trading dashboard with realistic market simulation
using Geometric Brownian Motion (GBM).
"""

import sys

from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main():
    """Main application entry point."""
    app = QApplication(sys.argv)
    app.setApplicationName("Trading Dashboard")
    app.setApplicationVersion("1.0.0")
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Run the event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
