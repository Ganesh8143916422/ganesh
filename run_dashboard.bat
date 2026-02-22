@echo off
echo ========================================
echo Crop Disease Detection - Dashboard
echo ========================================
echo.

echo Checking if model exists...
if not exist "models\final_model.h5" (
    echo ERROR: Model not found!
    echo.
    echo Please train the model first by running:
    echo   python train.py
    echo or
    echo   python quick_start.py
    echo.
    pause
    exit /b 1
)

echo Model found!
echo.
echo Starting Streamlit dashboard...
echo.
echo The dashboard will open in your browser automatically.
echo If not, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard.
echo.

streamlit run dashboard.py

pause

