@echo off
echo ========================================
echo Crop Disease Detection - Setup
echo ========================================
echo.

echo Installing Python dependencies...
echo This may take a few minutes...
echo.

pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Failed to install dependencies!
    echo Please check your Python installation and try again.
    pause
    exit /b 1
)

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo Next steps:
echo 1. Train the model: run_training.bat
echo 2. Run the dashboard: run_dashboard.bat
echo.
pause

