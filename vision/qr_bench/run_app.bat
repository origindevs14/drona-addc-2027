@echo off
REM Double-click to start the Drona QR Bench app.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python app.py
if errorlevel 1 pause
