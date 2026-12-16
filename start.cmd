@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
start "Churn API" ".venv\Scripts\python.exe" -m uvicorn api.main:app
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.headless false --browser.gatherUsageStats false
exit /b
:fail
echo Setup failed. Check Python and internet access.
pause
