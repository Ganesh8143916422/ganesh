@echo off
cd /d "%~dp0"
echo Current directory: %CD%
echo.
echo Starting Streamlit Dashboard...
echo.
python -m streamlit run dashboard.py
pause

