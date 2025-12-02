"""
Run the Portfolio Management Dashboard
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements_dashboard.txt"])

def run_dashboard():
    """Run the Streamlit dashboard"""
    print("Starting Portfolio Management Dashboard...")
    print("Dashboard will open in your browser at http://localhost:8501")
    print("\nPress Ctrl+C to stop the dashboard")
    
    # Run Streamlit
    subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard.py"])

if __name__ == "__main__":
    # Check if requirements are installed
    try:
        import streamlit
        import plotly
    except ImportError:
        print("Required packages not found. Installing...")
        install_requirements()
    
    # Run the dashboard
    run_dashboard()