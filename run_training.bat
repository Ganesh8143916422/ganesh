@echo off
echo ========================================
echo Crop Disease Detection - Training
echo ========================================
echo.

echo Step 1: Checking dependencies...
pip show tensorflow >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Error installing dependencies!
        pause
        exit /b 1
    )
) else (
    echo Dependencies OK!
)

echo.
echo Step 2: Starting training...
echo.
echo Choose training option:
echo 1. Quick Start (fast, limited samples)
echo 2. Full Training (better accuracy)
echo 3. Custom Training
echo.
set /p choice="Enter choice (1-3): "

if "%choice%"=="1" (
    echo Running quick start...
    python quick_start.py
) else if "%choice%"=="2" (
    echo Running full training with EfficientNet...
    python train.py --model_type efficientnet --epochs 30 --batch_size 32
) else if "%choice%"=="3" (
    echo Running custom training...
    python train.py --model_type mobilenet --epochs 20 --batch_size 16 --max_samples 200
) else (
    echo Invalid choice!
    pause
    exit /b 1
)

if errorlevel 1 (
    echo.
    echo Training failed! Check the error messages above.
    pause
    exit /b 1
)

echo.
echo ========================================
echo Training completed successfully!
echo ========================================
echo.
echo Next step: Run the dashboard with:
echo   streamlit run dashboard.py
echo.
pause

