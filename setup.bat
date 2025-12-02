@echo off
echo ========================================
echo PORTFOLIO DASHBOARD SETUP
echo ========================================
echo.

REM Create project folder
if not exist "C:\Users\user\Desktop\Protfolio" (
    mkdir "C:\Users\user\Desktop\Protfolio"
    echo Created project folder
)

REM Navigate to folder
cd /d "C:\Users\user\Desktop\Protfolio"

REM Create conda environment
echo Creating conda environment...
conda create -n portfolio_dash python=3.9 -y

REM Activate environment
call conda activate portfolio_dash

REM Install packages
echo Installing required packages...
pip install streamlit==1.28.0 plotly==5.17.0 pandas==2.0.3 numpy==1.24.3 yfinance==0.2.18 matplotlib==3.7.2 seaborn==0.12.2

echo.
echo ========================================
echo SETUP COMPLETE!
echo ========================================
echo.
echo To run the dashboard, use:
echo     1. Activate environment: conda activate portfolio_dash
echo     2. Run dashboard: streamlit run dashboard.py
echo.
echo Or simply run: run_dashboard.bat
echo.

pause