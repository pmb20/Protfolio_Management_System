@echo off
echo ========================================
echo PORTFOLIO MANAGEMENT DASHBOARD
echo ========================================
echo.

REM Navigate to project folder
cd /d "C:\Users\user\Desktop\Protfolio"

REM Activate conda environment
call conda activate new_env

REM Check if packages are installed
echo Checking required packages...
python -c "import streamlit, plotly, pandas, numpy, yfinance" 2>nul
if errorlevel 1 (
    echo Installing required packages...
    pip install streamlit==1.28.0 plotly==5.17.0 pandas==2.0.3 numpy==1.24.3 yfinance==0.2.18 matplotlib==3.7.2
) else (
    echo All packages are already installed.
)

echo.
echo ========================================
echo STARTING DASHBOARD...
echo ========================================
echo.
echo Dashboard will open in your browser at:
echo     http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard
echo.

REM Run the dashboard
streamlit run dashboard.py

pause